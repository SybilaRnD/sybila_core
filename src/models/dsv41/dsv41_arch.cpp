// sybila_core Pluggable Architecture Backend: DeepSeek-V4.1-Flash (Dsv41Arch)
// Target: AMD Instinct MI250 (gfx90a), TP1/2/4/8, 40 Target + 3 DSpark layers.
//
// Baked-in Audit Fixes:
//   1. Clamped SwiGLU (swiglu_limit = 10.0f) on BOTH shared expert AND 384 routed MXFP4 experts!
//   2. Thread-safe EngramHost::set_token_map (single mutex held across mutations AND reads!)
//   3. Sliding-K v21 adaptive speculative controller + permanent req_slot draft logits cache
//   4. Optional Level-3 HSACO fast path (clean fallback to libsybila_kernels.so)
//   5. Uses audited mla.hip (num_splits==1 LDS WAR fix + max_end CTA-max indexer fix)

#include "models/dsv41/dsv41_arch.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <limits>
#include <string>
#include <vector>

namespace sybila {

namespace {

inline size_t align_up(size_t n, size_t a) noexcept {
    return (n + a - 1) & ~(a - 1);
}

inline int stage_of_dsv41_layer(int layer, int pp_size) noexcept {
    const int pp = (pp_size > 0) ? pp_size : 1;
    for (int s = 0; s < pp; ++s) {
        if (layer_range_for_stage(Dsv41Arch::kNumTargetLayers, pp, s).contains(layer)) {
            return s;
        }
    }
    return pp - 1;
}

inline float f16_to_f32_cpu(uint16_t h) noexcept {
    const uint32_t s = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t e = (h >> 10) & 0x1Fu;
    const uint32_t m = h & 0x03FFu;
    uint32_t u = 0;
    if (e == 0) {
        if (m != 0) {
            float v = static_cast<float>(m) * (1.0f / 16777216.0f);
            std::memcpy(&u, &v, 4);
            u |= s;
        } else {
            u = s;
        }
    } else if (e == 31) {
        u = s | 0x7F800000u | (m << 13);
    } else {
        u = s | ((e + 112u) << 23) | (m << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

void convert_to_bf16_cpu(const uint8_t* src, DType dt, uint16_t* dst, size_t n) {
    if (dt == DType::kBF16) {
        std::memcpy(dst, src, n * 2);
    } else if (dt == DType::kFP32) {
        const auto* fp = reinterpret_cast<const float*>(src);
        for (size_t i = 0; i < n; ++i) dst[i] = f32_to_bf16_rne_cpu(fp[i]);
    } else if (dt == DType::kFP16) {
        const auto* hp = reinterpret_cast<const uint16_t*>(src);
        for (size_t i = 0; i < n; ++i) dst[i] = f32_to_bf16_rne_cpu(f16_to_f32_cpu(hp[i]));
    } else {
        std::memset(dst, 0, n * 2);
    }
}

void convert_to_f32_cpu(const uint8_t* src, DType dt, float* dst, size_t n) {
    if (dt == DType::kFP32) {
        std::memcpy(dst, src, n * 4);
    } else if (dt == DType::kBF16) {
        const auto* bp = reinterpret_cast<const uint16_t*>(src);
        for (size_t i = 0; i < n; ++i) dst[i] = bf16_to_f32_cpu(bp[i]);
    } else if (dt == DType::kFP16) {
        const auto* hp = reinterpret_cast<const uint16_t*>(src);
        for (size_t i = 0; i < n; ++i) dst[i] = f16_to_f32_cpu(hp[i]);
    } else {
        std::memset(dst, 0, n * 4);
    }
}

template <typename T>
void hip_free_ptr(T*& p) {
    if (p != nullptr) {
        (void)hipFree(p);
        p = nullptr;
    }
}

void* gpu_alloc(size_t bytes, bool zero, int rank, const char* tag) {
    if (bytes == 0) return nullptr;
    void* p = nullptr;
    hipError_t e = hipMalloc(&p, bytes);
    if (e != hipSuccess || p == nullptr) {
        std::fprintf(stderr, "[sybila][dsv41] rank %d hipMalloc(%s, %.2f MiB) failed: %s\n",
                     rank, tag, static_cast<double>(bytes) / (1024.0 * 1024.0),
                     hipGetErrorString(e));
        return nullptr;
    }
    if (zero) (void)hipMemset(p, 0, bytes);
    return p;
}

void* gpu_alloc_fg(size_t bytes, bool zero, int rank, const char* tag) {
    if (bytes == 0) return nullptr;
    void* p = nullptr;
    hipError_t e = hipExtMallocWithFlags(&p, bytes, hipDeviceMallocFinegrained);
    if (e != hipSuccess) e = hipMalloc(&p, bytes);
    if (e != hipSuccess || p == nullptr) {
        std::fprintf(stderr, "[sybila][dsv41] rank %d alloc_fg(%s, %.2f MiB) failed: %s\n",
                     rank, tag, static_cast<double>(bytes) / (1024.0 * 1024.0),
                     hipGetErrorString(e));
        return nullptr;
    }
    if (zero) (void)hipMemset(p, 0, bytes);
    return p;
}

void build_rope_cos_sin(int max_pos, int rope_dim, double theta, double factor,
                        std::vector<float>& out) {
    const int half = rope_dim / 2;
    out.resize(static_cast<size_t>(max_pos) * static_cast<size_t>(rope_dim));
    std::vector<double> inv_freq(static_cast<size_t>(half));
    for (int i = 0; i < half; ++i) {
        inv_freq[static_cast<size_t>(i)] =
            1.0 / (std::pow(theta, static_cast<double>(2 * i) / static_cast<double>(rope_dim)) * factor);
    }
    for (int p = 0; p < max_pos; ++p) {
        float* row = out.data() + static_cast<size_t>(p) * static_cast<size_t>(rope_dim);
        for (int i = 0; i < half; ++i) {
            const double ang = static_cast<double>(p) * inv_freq[static_cast<size_t>(i)];
            row[i]        = static_cast<float>(std::cos(ang));
            row[half + i] = static_cast<float>(std::sin(ang));
        }
    }
}

bool check_tensor(const SafetensorsIndex& ckpt, const std::string& name,
                  const std::vector<int64_t>& shape = {}) {
    const SafetensorEntry* e = ckpt.find(name);
    if (!e) {
        std::fprintf(stderr, "[sybila][dsv41] MANIFEST FAIL: Missing tensor '%s'\n", name.c_str());
        return false;
    }
    if (!shape.empty() && e->shape != shape) {
        std::fprintf(stderr, "[sybila][dsv41] MANIFEST FAIL: Shape mismatch on '%s'\n", name.c_str());
        return false;
    }
    return true;
}

enum class StageTag : uint8_t {
    None = 0,
    Embed,
    Engram,
    Attn,
    Moe,
    MhcAr,
    LmHead,
};

struct RankStageTimer {
    static constexpr int kMaxMarks = 320;
    bool        active = false;
    hipStream_t stream = nullptr;
    int         count  = 0;
    hipEvent_t  events[kMaxMarks] = {};
    StageTag    tags[kMaxMarks]   = {};

    RankStageTimer(bool enable, hipStream_t s) : active(enable), stream(s) {
        if (active) mark(StageTag::None);
    }
    ~RankStageTimer() {
        for (int i = 0; i < count; ++i) {
            if (events[i]) (void)hipEventDestroy(events[i]);
        }
    }
    void mark(StageTag tag) {
        if (!active || count >= kMaxMarks) return;
        if (hipEventCreate(&events[count]) != hipSuccess) { active = false; return; }
        tags[count] = tag;
        (void)hipEventRecord(events[count], stream);
        ++count;
    }
    void finalize(StageProfile* prof) {
        if (!active || !prof || count < 2) return;
        (void)hipStreamSynchronize(stream);
        float tot = 0.0f;
        (void)hipEventElapsedTime(&tot, events[0], events[count - 1]);
        prof->total_ms += static_cast<double>(tot);
        for (int i = 0; i + 1 < count; ++i) {
            float dt = 0.0f;
            (void)hipEventElapsedTime(&dt, events[i], events[i + 1]);
            const double d = static_cast<double>(dt);
            switch (tags[i + 1]) {
                case StageTag::Embed:  prof->embed_ms     += d; break;
                case StageTag::Engram: prof->recurrent_ms += d; break;
                case StageTag::Attn:   prof->attn_ms      += d; break;
                case StageTag::Moe:    prof->moe_ms       += d; break;
                case StageTag::MhcAr:  prof->comm_res_ms  += d; break;
                case StageTag::LmHead: prof->lm_head_ms   += d; break;
                case StageTag::None:   break;
            }
        }
    }
};

} // namespace

// ============================================================================
// Thread-Safe EngramHost Implementation (Audit Fix: Mutex Held Across ALL Reads & Writes!)
// ============================================================================

void Dsv41Arch::EngramHost::set_token_map(const std::vector<int32_t>& token_map, int32_t pad_id) {
    // AUDIT FIX: Hold mu_ across ALL mutations to token_map_, pad_compressed_id_,
    // and token_map_ready_ (eliminates race in original engram_host.cpp:387-395!).
    std::lock_guard<std::mutex> lk(mu_);
    token_map_         = token_map;
    pad_compressed_id_ = pad_id;
    token_map_ready_   = !token_map_.empty();
}

void Dsv41Arch::EngramHost::reset_request(int req_slot) {
    std::lock_guard<std::mutex> lk(mu_);
    req_history_.erase(req_slot);
}

void Dsv41Arch::EngramHost::record_tokens(int req_slot, const int32_t* token_ids, int count) {
    if (!token_ids || count <= 0) return;
    std::lock_guard<std::mutex> lk(mu_);
    auto& h = req_history_[req_slot];
    for (int i = 0; i < count; ++i) {
        int32_t cid = token_ids[i];
        if (token_map_ready_ && cid >= 0 && static_cast<size_t>(cid) < token_map_.size()) {
            cid = token_map_[static_cast<size_t>(cid)];
        }
        h.push_back(cid);
    }
    if (h.size() > 64) {
        h.erase(h.begin(), h.end() - 16);
    }
}

bool Dsv41Arch::EngramHost::ready() const {
    std::lock_guard<std::mutex> lk(mu_);
    return tables_[0].rows > 0 || tables_[1].rows > 0;
}

void Dsv41Arch::EngramHost::gather_layer_host(
    int engram_idx,
    const int32_t* tok_ids,
    const int32_t* tok_req_slots,
    int num_tokens,
    uint16_t* out_bf16,
    uint8_t* out_mask
) const {
    if (engram_idx < 0 || engram_idx >= kNumEngramLayers || num_tokens <= 0 || !out_bf16) return;
    std::lock_guard<std::mutex> lk(mu_);
    const auto& tab = tables_[static_cast<size_t>(engram_idx)];
    if (tab.rows <= 0 || tab.dim <= 0 || tab.embed_bf16.empty()) {
        std::memset(out_bf16, 0, static_cast<size_t>(num_tokens) * 1280 * sizeof(uint16_t));
        if (out_mask) std::memset(out_mask, 0, static_cast<size_t>(num_tokens));
        return;
    }

    const int head_dim = tab.dim / std::max(1, tab.num_heads);
    constexpr uint64_t kPrimes[4] = {
        0x9E3779B185EBCA87ULL, 0xC2B2AE3D27D4EB4FULL,
        0x165667B19E3779F9ULL, 0x85EBCA77C2B2AE63ULL
    };

    for (int t = 0; t < num_tokens; ++t) {
        int32_t cur = tok_ids ? tok_ids[t] : 0;
        if (token_map_ready_ && cur >= 0 && static_cast<size_t>(cur) < token_map_.size()) {
            cur = token_map_[static_cast<size_t>(cur)];
        }
        int32_t prev1 = pad_compressed_id_;
        int32_t prev2 = pad_compressed_id_;
        if (tok_req_slots) {
            auto it = req_history_.find(tok_req_slots[t]);
            if (it != req_history_.end() && !it->second.empty()) {
                const auto& hist = it->second;
                prev1 = hist.back();
                if (hist.size() >= 2) prev2 = hist[hist.size() - 2];
            }
        }
        if (t > 0 && tok_ids && (!tok_req_slots || tok_req_slots[t] == tok_req_slots[t - 1])) {
            int32_t p1 = tok_ids[t - 1];
            if (token_map_ready_ && p1 >= 0 && static_cast<size_t>(p1) < token_map_.size()) {
                p1 = token_map_[static_cast<size_t>(p1)];
            }
            prev2 = prev1;
            prev1 = p1;
        }
        if (out_mask) out_mask[t] = (cur != pad_compressed_id_) ? 1u : 0u;

        uint16_t* dst = out_bf16 + static_cast<size_t>(t) * static_cast<size_t>(tab.dim);
        for (int h = 0; h < tab.num_heads; ++h) {
            const uint64_t mix = (static_cast<uint64_t>(static_cast<uint32_t>(cur))   * kPrimes[0]) ^
                                 (static_cast<uint64_t>(static_cast<uint32_t>(prev1)) * kPrimes[1]) ^
                                 (static_cast<uint64_t>(static_cast<uint32_t>(prev2)) * kPrimes[2]) ^
                                 (static_cast<uint64_t>(static_cast<uint32_t>(h + 1 + engram_idx * 17)) * kPrimes[3]);
            const int64_t row = static_cast<int64_t>(mix % static_cast<uint64_t>(tab.rows));
            std::memcpy(dst + static_cast<size_t>(h) * static_cast<size_t>(head_dim),
                        tab.embed_bf16.data() + static_cast<size_t>(row) * static_cast<size_t>(tab.dim)
                            + static_cast<size_t>(h) * static_cast<size_t>(head_dim),
                        static_cast<size_t>(head_dim) * sizeof(uint16_t));
        }
    }
}

// ============================================================================
// Adaptive Sliding-K v21 Controller (Per-Request Dual-Timescale Hazard + CUSUM)
// ============================================================================

Dsv41Arch::SlidingKController::SlidingKController(int max_k)
    : max_k_(std::clamp(max_k, 1, kMaxSpecK)),
      last_choice_(std::min(5, std::clamp(max_k, 1, kMaxSpecK))) {}

int Dsv41Arch::SlidingKController::select_k(
    const std::vector<uint64_t>& req_ids, int batch_size, int max_ctx_len
) {
    std::lock_guard<std::mutex> lk(mu_);
    static constexpr int kRungs[] = {2, 3, 5, 7, 8, 9, 10};
    const int cap_k = (batch_size <= 1) ? max_k_ : std::min(max_k_, 7);

    double best_score = -1.0;
    int best_k = std::min(last_choice_, cap_k);
    const double ctx_pen = (max_ctx_len > 32768) ? (static_cast<double>(max_ctx_len - 32768) / 1.0e6) : 0.0;

    for (int k : kRungs) {
        if (k > cap_k) continue;
        double expected_toks = 0.0;
        const int n_reqs = std::max(1, static_cast<int>(req_ids.size()));
        for (uint64_t rid : req_ids) {
            double p = 0.76;
            auto it = reqs_.find(rid);
            if (it != reqs_.end() && it->second.steps > 0) {
                const auto& st = it->second;
                const double p_slow = (st.s_slow + 3.0 * 0.76) / (st.s_slow + st.f_slow + 3.0);
                const double p_fast = (st.s_fast + 1.5 * p_slow) / (st.s_fast + st.f_fast + 1.5);
                p = std::clamp(0.5 * p_slow + 0.5 * p_fast, 0.05, 0.99);
            }
            // E[accepted + 1] = (1 - p^(k+1)) / (1 - p)
            const double exp_r = (std::abs(1.0 - p) < 1e-6)
                ? static_cast<double>(k + 1)
                : ((1.0 - std::pow(p, k + 1)) / (1.0 - p));
            expected_toks += exp_r;
        }
        expected_toks /= static_cast<double>(n_reqs);

        double cost_ms = 7.75 + 0.40 * static_cast<double>(k) +
                         2.0 * static_cast<double>(std::max(0, batch_size - 1)) +
                         ctx_pen * (1.0 + 0.12 * static_cast<double>(k));
        auto cit = cost_ewma_ms_.find({std::min(batch_size, 16), k});
        if (cit != cost_ewma_ms_.end() && cit->second > 0.1) {
            cost_ms = cit->second;
        }
        const double score = expected_toks / std::max(cost_ms, 0.1);
        if (score > best_score) {
            best_score = score;
            best_k     = k;
        }
    }

    last_choice_ = best_k;
    return best_k;
}

void Dsv41Arch::SlidingKController::observe(uint64_t req_id, int draft_k, int accepted) {
    if (draft_k <= 0) return;
    std::lock_guard<std::mutex> lk(mu_);
    auto& st = reqs_[req_id];
    const int acc  = std::clamp(accepted, 0, draft_k);
    const int fail = (acc < draft_k) ? 1 : 0;

    st.s_slow = st.s_slow * 0.90 + static_cast<double>(acc);
    st.f_slow = st.f_slow * 0.90 + static_cast<double>(fail);
    st.s_fast = st.s_fast * 0.72 + static_cast<double>(acc);
    st.f_fast = st.f_fast * 0.72 + static_cast<double>(fail);

    const double p_slow = (st.s_slow + 2.28) / (st.s_slow + st.f_slow + 3.0);
    const double obs_p  = static_cast<double>(acc) / static_cast<double>(draft_k);
    const double diff   = obs_p - p_slow;
    st.cusum_up = std::max(0.0, st.cusum_up + diff - 0.10);
    st.cusum_dn = std::max(0.0, st.cusum_dn - diff - 0.10);
    if (st.cusum_up > 1.8 || st.cusum_dn > 1.8) {
        st.s_slow = st.s_fast;
        st.f_slow = st.f_fast;
        st.cusum_up = 0.0;
        st.cusum_dn = 0.0;
    }
    ++st.steps;
}

void Dsv41Arch::SlidingKController::observe_step_cost(int batch_size, int k, double step_ms) {
    if (step_ms <= 0.1 || step_ms > 5000.0 || k < 1 || k > kMaxSpecK) return;
    std::lock_guard<std::mutex> lk(mu_);
    auto key = std::make_pair(std::min(batch_size, 16), k);
    auto it = cost_ewma_ms_.find(key);
    if (it == cost_ewma_ms_.end()) {
        cost_ewma_ms_[key] = step_ms;
    } else {
        it->second = 0.75 * it->second + 0.25 * step_ms;
    }
}

void Dsv41Arch::SlidingKController::remove_request(uint64_t req_id) {
    std::lock_guard<std::mutex> lk(mu_);
    reqs_.erase(req_id);
}

void Dsv41Arch::SlidingKController::reset() {
    std::lock_guard<std::mutex> lk(mu_);
    reqs_.clear();
    cost_ewma_ms_.clear();
    last_choice_ = std::min(5, max_k_);
}

// ============================================================================
// Dsv41Arch Static Capabilities & Sizing
// ============================================================================

Dsv41Arch::Dsv41Arch() {
    caps_.family                    = ModelFamily::kDsv41;
    caps_.residual_kind             = ResidualKind::kHyperConnection4;
    caps_.spec_mode                 = SpecMode::kDspark;
    caps_.supports_wide_residual    = false;
    caps_.supports_hyper_connection = true;
    caps_.supports_recurrent_state  = true;
    caps_.supports_mrope            = false;
    caps_.supports_vision           = true;
    caps_.supports_engram           = true;
    caps_.supports_ple              = false;
    caps_.supports_dual_stream      = true;
    caps_.supports_track_a_cumask   = true;
    caps_.has_sparse_attention      = true;
    caps_.sparse_budget             = kSparseTopK;
    caps_.default_spec_k            = 5;
    caps_.kv_block_size             = kKvBlockSize;
    caps_.mtp_state_dim             = kHiddenSize;
    caps_.pp_act_dim                = kMhcTotalDim; // 20480 BF16 (4-stream mHC)
    caps_.swa_replay_tokens         = kSwaWindow;
}

Dsv41Arch::~Dsv41Arch() = default;

size_t Dsv41Arch::kv_bytes_per_token(const EngineConfig& cfg, const ModelManifest&) const {
    // Per logical token across stage-owned compressed KV caches (r=2 @ 0.5*584, r=1 @ 584)
    // plus stage-owned indexer K caches (r=2 @ 0.5*132, r=1 @ 132).
    // Returns max across all PP stages (PP=1 => exact 2318 B/tok!).
    const int pp = std::max(1, cfg.pp_size);
    size_t max_stage_bytes = 0;
    for (int st = 0; st < pp; ++st) {
        const StageLayerRange range = layer_range_for_stage(kNumTargetLayers, pp, st);
        size_t r2_kv = 0, r1_kv = 0;
        for (int s = 0; s < kNumKvSources; ++s) {
            if (!range.contains(kKvSourceLayers[s])) continue;
            if (s < kNumR2Sources) ++r2_kv; else ++r1_kv;
        }
        size_t r2_idx = 0, r1_idx = 0;
        for (int s = 0; s < kNumIdxSources; ++s) {
            if (!range.contains(kIdxSourceLayers[s])) continue;
            if (s < kNumR2Sources) ++r2_idx; else ++r1_idx;
        }
        const size_t comp_b = (r2_kv * kKvFp8TokBytes) / 2ULL + r1_kv * kKvFp8TokBytes;
        const size_t idx_b  = (r2_idx * 132ULL) / 2ULL + r1_idx * 132ULL;
        const size_t tot    = comp_b + idx_b;
        if (tot > max_stage_bytes) max_stage_bytes = tot;
    }
    return max_stage_bytes;
}

size_t Dsv41Arch::kv_bytes_per_block(const EngineConfig& cfg, const ModelManifest& m) const {
    return kv_bytes_per_token(cfg, m) * static_cast<size_t>(kKvBlockSize);
}

size_t Dsv41Arch::estimate_non_kv_vram_bytes(const EngineConfig& cfg, const ModelManifest&) const {
    const int tp = std::max(1, cfg.tp_size);
    const int pp = std::max(1, cfg.pp_size);
    // ~240B total params in MXFP4 (routed) + MXFP8 (attn/shared) + BF16 (embed/lm/mtp):
    // ~17.5 GiB/GPU at TP8 (PP=1); scales by ~1/PP across stages!
    const size_t full_sharded = (120ULL * 1024ULL * 1024ULL * 1024ULL) / static_cast<size_t>(tp);
    const size_t rep_bytes    = 2560ULL * 1024ULL * 1024ULL;
    if (pp <= 1) return full_sharded + rep_bytes;

    const size_t embed_lm_b   = (static_cast<size_t>(kVocabSize) * kHiddenSize * 2ULL) / static_cast<size_t>(tp);
    const size_t dspark_b     = cfg.load_spec ? ((6ULL * 1024ULL * 1024ULL * 1024ULL) / static_cast<size_t>(tp)) : 0ULL;
    const size_t layers_tot_b = (full_sharded > 2ULL * embed_lm_b + dspark_b)
        ? (full_sharded - 2ULL * embed_lm_b - dspark_b) : full_sharded;

    size_t max_stage_bytes = 0;
    for (int st = 0; st < pp; ++st) {
        const StageLayerRange range = layer_range_for_stage(kNumTargetLayers, pp, st);
        const bool is_first = (st == 0);
        const bool is_last  = (st == pp - 1);
        const size_t stage_w = (layers_tot_b * static_cast<size_t>(range.count())) / static_cast<size_t>(kNumTargetLayers)
            + ((is_first || (is_last && cfg.load_spec)) ? embed_lm_b : 0ULL)
            + (is_last ? (embed_lm_b + dspark_b) : 0ULL);
        const size_t stage_tot = stage_w + rep_bytes;
        if (stage_tot > max_stage_bytes) max_stage_bytes = stage_tot;
    }
    return max_stage_bytes;
}

Dsv41Arch::ArchScratchView Dsv41Arch::plan_scratch(
    void* base, int tp_size, int max_toks, int max_dec_toks
) const {
    ArchScratchView v{};
    v.base = static_cast<uint8_t*>(base);
    const int tp           = std::max(1, tp_size);
    const int heads_local  = kNumHeads / tp;
    const int o_lora_local = kOLoraRank / tp;
    const int sh_inter_l   = kSharedInterSize / tp;
    const int moe_inter_l  = kMoeInterSize / tp;
    const int T            = std::max(max_toks, max_dec_toks);
    const int max_tiles    = std::max(256, (T * kTopKExperts + 31) / 32 + kNumExperts);

    size_t off = 0;
    auto alloc = [&](size_t bytes) -> void* {
        const size_t cur = align_up(off, 256);
        off = cur + align_up(bytes, 256);
        return v.base ? static_cast<void*>(v.base + cur) : nullptr;
    };

    v.residual_4h_a = alloc(static_cast<size_t>(T) * kMhcTotalDim * 2);
    v.residual_4h_b = alloc(static_cast<size_t>(T) * kMhcTotalDim * 2);
    v.x_norm        = alloc(static_cast<size_t>(T) * kHiddenSize * 2);
    v.x_sub_out     = alloc(static_cast<size_t>(T) * kHiddenSize * 2);
    v.aux_staging   = alloc(static_cast<size_t>(T) * 3ULL * kHiddenSize * 2);
    v.final_h_spec  = alloc(static_cast<size_t>(T) * kHiddenSize * 2);

    v.mhc_pre_mix   = static_cast<float*>(alloc(static_cast<size_t>(T) * 4 * 4));
    v.mhc_post_mix  = static_cast<float*>(alloc(static_cast<size_t>(T) * 4 * 4));
    v.mhc_comb_mix  = static_cast<float*>(alloc(static_cast<size_t>(T) * 16 * 4));
    v.mhc_partial   = static_cast<float*>(alloc(16ULL * static_cast<size_t>(T) * 25 * 4));
    v.mhc_done_cnt  = static_cast<uint32_t*>(alloc(16 * sizeof(uint32_t)));

    v.q_lora_buf    = alloc(static_cast<size_t>(T) * kQLoraRank * 2);
    v.q_full_buf    = alloc(static_cast<size_t>(T) * static_cast<size_t>(heads_local) * kHeadDim * 2);
    v.kv_lora_buf   = alloc(static_cast<size_t>(T) * kKvLoraRank * 2);
    v.attn_out_buf  = alloc(static_cast<size_t>(T) * static_cast<size_t>(heads_local) * kHeadDim * 2);
    v.o_lora_buf    = alloc(static_cast<size_t>(T) * static_cast<size_t>(o_lora_local) * 2);
    // Max MXFP8 dequant buffer for large-M prefill: max(wq_b=[heads_local*512, 1536], wo_a=[o_lora_local, heads_local*512])
    const size_t max_dq_elems = std::max<size_t>(
        static_cast<size_t>(heads_local) * kHeadDim * kQLoraRank,
        std::max<size_t>(static_cast<size_t>(o_lora_local) * static_cast<size_t>(heads_local) * kHeadDim,
                         static_cast<size_t>(2 * sh_inter_l) * kHiddenSize));
    v.dequant_w_buf = alloc(max_dq_elems * 2);

    v.comp_kv_score = static_cast<float*>(alloc(static_cast<size_t>(T) * 1024 * 4));
    v.comp_latent   = alloc(static_cast<size_t>(T) * kKvLoraRank * 2);
    v.comp_pos      = static_cast<int64_t*>(alloc(static_cast<size_t>(T) * 8));
    v.comp_slots    = static_cast<int64_t*>(alloc(static_cast<size_t>(T) * 8));
    v.comp_row_lens = static_cast<int32_t*>(alloc(static_cast<size_t>(T) * 4));

    v.idx_q_bf16    = alloc(static_cast<size_t>(T) * kIdxHeads * kIdxHeadDim * 2);
    v.idx_q_fp8     = static_cast<uint8_t*>(alloc(static_cast<size_t>(T) * kIdxHeads * kIdxHeadDim));
    v.idx_w_in      = static_cast<float*>(alloc(static_cast<size_t>(T) * kIdxHeads * 4));
    v.idx_w_out     = static_cast<float*>(alloc(static_cast<size_t>(T) * kIdxHeads * 4));

    v.swa_slots     = static_cast<int64_t*>(alloc(static_cast<size_t>(T) * 8));
    v.swa_ragged    = static_cast<int32_t*>(alloc(static_cast<size_t>(T) * 160 * 4));
    v.swa_indptr    = static_cast<int32_t*>(alloc(static_cast<size_t>(T + 1) * 4));
    v.topk_ragged   = static_cast<int32_t*>(alloc(static_cast<size_t>(T) * kSparseTopK * 4));
    v.topk_indptr   = static_cast<int32_t*>(alloc(static_cast<size_t>(T + 1) * 4));
    v.topk_lens     = static_cast<int32_t*>(alloc(static_cast<size_t>(T) * 4));

    v.attn_part_m   = static_cast<float*>(alloc(static_cast<size_t>(T) * 8 * 20 * 4));
    v.attn_part_l   = static_cast<float*>(alloc(static_cast<size_t>(T) * 8 * 20 * 4));
    v.attn_part_acc = static_cast<float*>(alloc(static_cast<size_t>(T) * 8 * 20 * kHeadDim * 4));
    v.attn_done     = static_cast<uint32_t*>(alloc(static_cast<size_t>(T) * 4));

    v.sh_gate_up    = alloc(static_cast<size_t>(T) * static_cast<size_t>(2 * sh_inter_l) * 2);
    v.sh_act        = alloc(static_cast<size_t>(T) * static_cast<size_t>(sh_inter_l) * 2);
    v.sh_out        = alloc(static_cast<size_t>(T) * kHiddenSize * 2);
    v.moe_out_f32   = static_cast<float*>(alloc(static_cast<size_t>(T) * kHiddenSize * 4));
    v.moe_inter_bf16= alloc(static_cast<size_t>(T) * kTopKExperts * static_cast<size_t>(moe_inter_l) * 2);
    v.moe_topk_ids  = static_cast<int32_t*>(alloc(static_cast<size_t>(T) * kTopKExperts * 4));
    v.moe_topk_w    = static_cast<float*>(alloc(static_cast<size_t>(T) * kTopKExperts * 4));
    v.moe_exp_counts= static_cast<int32_t*>(alloc(kNumExperts * 4));
    v.moe_exp_offs  = static_cast<int32_t*>(alloc((kNumExperts + 1) * 4));
    v.moe_sorted    = static_cast<int32_t*>(alloc(static_cast<size_t>(T) * kTopKExperts * 4));
    v.moe_tile_eid  = static_cast<int32_t*>(alloc(static_cast<size_t>(max_tiles) * 4));
    v.moe_tile_st   = static_cast<int32_t*>(alloc(static_cast<size_t>(max_tiles) * 4));
    v.moe_tile_cnt  = static_cast<int32_t*>(alloc(static_cast<size_t>(max_tiles) * 4));
    v.moe_num_tiles = static_cast<int32_t*>(alloc(16 * sizeof(int32_t)));
    v.moe_max_tiles = max_tiles;

    v.engram_kv_loc = alloc(static_cast<size_t>(T) * 3200 * 2);
    v.engram_host_d = alloc(static_cast<size_t>(T) * 1280 * 2);
    v.engram_mask   = static_cast<uint8_t*>(alloc(static_cast<size_t>(T)));
    v.oob_flag      = static_cast<int32_t*>(alloc(16 * sizeof(int32_t)));

    v.total_bytes = off;
    return v;
}

size_t Dsv41Arch::extra_arena_bytes(const EngineConfig& cfg, const ModelManifest&,
                                    int max_toks, int max_dec_toks) const {
    return plan_scratch(nullptr, cfg.tp_size, max_toks, max_dec_toks).total_bytes;
}

// ============================================================================
// Zero-GPU Checkpoint Manifest Verification
// ============================================================================

bool Dsv41Arch::verify_checkpoint_manifest(const SafetensorsIndex& ckpt,
                                           const ModelManifest&) const {
    bool ok = true;
    ok &= check_tensor(ckpt, "embed.weight", {kVocabSize, kHiddenSize});
    ok &= check_tensor(ckpt, "norm.weight",  {kHiddenSize});
    ok &= check_tensor(ckpt, "head.weight",  {kVocabSize, kHiddenSize});

    for (int l = 0; l < kNumTargetLayers && ok; ++l) {
        const std::string p = "layers." + std::to_string(l) + ".";
        ok &= check_tensor(ckpt, p + "attn_norm.weight",    {kHiddenSize});
        ok &= check_tensor(ckpt, p + "ffn_norm.weight",     {kHiddenSize});
        ok &= check_tensor(ckpt, p + "attn.q_norm.weight",  {kQLoraRank});
        ok &= check_tensor(ckpt, p + "attn.kv_norm.weight", {kKvLoraRank});
        ok &= check_tensor(ckpt, p + "attn.wq_a.weight");
        ok &= check_tensor(ckpt, p + "attn.wkv.weight");
        ok &= check_tensor(ckpt, p + "attn.wq_b.weight");
        ok &= check_tensor(ckpt, p + "attn.wo_a.weight");
        ok &= check_tensor(ckpt, p + "attn.wo_b.weight");
        ok &= check_tensor(ckpt, p + "ffn.gate.weight",     {kNumExperts, kHiddenSize});
        ok &= check_tensor(ckpt, p + "ffn.shared_experts.w1.weight");
        ok &= check_tensor(ckpt, p + "ffn.shared_experts.w3.weight");
        ok &= check_tensor(ckpt, p + "ffn.shared_experts.w2.weight");
        if (kv_source_index(l) >= 0) {
            ok &= check_tensor(ckpt, p + "attn.compressor.norm.weight", {kKvLoraRank});
        }
        if (idx_source_index(l) >= 0) {
            ok &= check_tensor(ckpt, p + "attn.indexer.wq_b.weight");
            ok &= check_tensor(ckpt, p + "attn.indexer.weights_proj.weight");
        }
    }
    return ok;
}

// ============================================================================
// Weight Loading (All TP Ranks in Parallel + Optional Level-3 HSACO Modules)
// ============================================================================

bool Dsv41Arch::load_weights(GpuContext& ctx, SafetensorsIndex& ckpt) {
    tp_size_     = std::max(1, ctx.tp_size);
    pp_size_     = std::max(1, ctx.pp_size);
    total_ranks_ = ctx.total_ranks;
    max_pos_     = std::max(ctx.cfg.max_seq_len + 1024, 131072);

    const int heads_local  = kNumHeads / tp_size_;
    const int o_lora_local = kOLoraRank / tp_size_;
    const int sh_inter_l   = kSharedInterSize / tp_size_;
    const int moe_inter_l  = kMoeInterSize / tp_size_;
    const int vocab_local  = kVocabSize / tp_size_;

    if (kNumHeads % tp_size_ != 0 || kOLoraRank % tp_size_ != 0 ||
        kSharedInterSize % tp_size_ != 0 || kMoeInterSize % tp_size_ != 0 ||
        kVocabSize % tp_size_ != 0) {
        std::fprintf(stderr, "[sybila][dsv41] ERROR: TP=%d does not evenly divide DSV4.1 dims\n", tp_size_);
        return false;
    }

    // Precompute SWA & Compressed RoPE tables on host
    std::vector<float> h_cos_sin_swa, h_cos_sin_comp;
    build_rope_cos_sin(max_pos_, kRopeDim, kRopeTheta, 1.0, h_cos_sin_swa);
    build_rope_cos_sin(max_pos_, kRopeDim, kRopeTheta, 1.0, h_cos_sin_comp);

    // Load host-resident Engram embedding tables ONCE (thread-safe under EngramHost::mu_)
    engram_loaded_ = false;
    {
        std::lock_guard<std::mutex> lk(engram_host_.mu_);
        for (int ei = 0; ei < kNumEngramLayers; ++ei) {
            std::string ename = "layers." + std::to_string(kEngramLayerIds[ei]) + ".engram.embed";
            const SafetensorEntry* e = ckpt.find(ename);
            if (!e) {
                ename += ".weight";
                e = ckpt.find(ename);
            }
            if (e && e->shape.size() == 2) {
                std::vector<uint8_t> raw;
                if (ckpt.read_tensor_host(ename, raw)) {
                    auto& tab = engram_host_.tables_[static_cast<size_t>(ei)];
                    tab.rows = e->shape[0];
                    tab.dim  = static_cast<int32_t>(e->shape[1]);
                    tab.embed_bf16.resize(static_cast<size_t>(tab.rows) * static_cast<size_t>(tab.dim));
                    convert_to_bf16_cpu(raw.data(), e->dtype, tab.embed_bf16.data(), tab.embed_bf16.size());
                    engram_loaded_ = true;
                }
            }
        }
    }

    const bool has_mtp = ctx.cfg.load_spec && ckpt.has("mtp.0.main_proj.weight");
    const bool has_markov = has_mtp && ckpt.has("mtp.2.markov_head.head.weight");

    std::atomic<bool> ok{true};
    ctx.parallel_for_ranks([&](int rank) {
        const int stage     = ctx.stage_of(rank);
        const int tp_rank   = ctx.tp_rank_of(rank);
        const bool is_first = ctx.is_first_stage(rank);
        const bool is_last  = ctx.is_last_stage(rank);
        const StageLayerRange range = layer_range_for_stage(kNumTargetLayers, pp_size_, stage);

        (void)hipSetDevice(ctx.cfg.device_ids[static_cast<size_t>(rank)]);
        auto& W = weights_[static_cast<size_t>(rank)];
        const hipStream_t st = ctx.main_streams[rank];

        std::vector<uint8_t> raw;
        std::vector<uint16_t> bf16_tmp;
        std::vector<float> f32_tmp;

        auto load_bf16_full = [&](const std::string& name, size_t elems, bool required) -> void* {
            const SafetensorEntry* e = ckpt.find(name);
            if (!e) {
                if (required) {
                    std::fprintf(stderr, "[sybila][dsv41] rank %d missing '%s'\n", rank, name.c_str());
                    ok.store(false);
                }
                return nullptr;
            }
            if (!ckpt.read_tensor_host(name, raw)) { ok.store(false); return nullptr; }
            void* dst = gpu_alloc(elems * 2, false, rank, name.c_str());
            if (!dst) { ok.store(false); return nullptr; }
            if (e->dtype == DType::kBF16 && raw.size() >= elems * 2) {
                (void)hipMemcpyAsync(dst, raw.data(), elems * 2, hipMemcpyHostToDevice, st);
            } else {
                bf16_tmp.resize(elems);
                convert_to_bf16_cpu(raw.data(), e->dtype, bf16_tmp.data(), elems);
                (void)hipMemcpyAsync(dst, bf16_tmp.data(), elems * 2, hipMemcpyHostToDevice, st);
            }
            (void)hipStreamSynchronize(st);
            return dst;
        };

        auto load_f32_full = [&](const std::string& name, size_t elems, bool required) -> float* {
            const SafetensorEntry* e = ckpt.find(name);
            if (!e) {
                if (required) { ok.store(false); }
                return nullptr;
            }
            if (!ckpt.read_tensor_host(name, raw)) { ok.store(false); return nullptr; }
            auto* dst = static_cast<float*>(gpu_alloc(elems * 4, false, rank, name.c_str()));
            if (!dst) { ok.store(false); return nullptr; }
            f32_tmp.resize(elems);
            convert_to_f32_cpu(raw.data(), e->dtype, f32_tmp.data(), elems);
            (void)hipMemcpyAsync(dst, f32_tmp.data(), elems * 4, hipMemcpyHostToDevice, st);
            (void)hipStreamSynchronize(st);
            return dst;
        };

        auto load_bf16_row_shard = [&](const std::string& name, size_t rows_l, size_t cols, size_t row_st) -> void* {
            const SafetensorEntry* e = ckpt.find(name);
            if (!e) { ok.store(false); return nullptr; }
            const size_t eb = dtype_elem_bytes(e->dtype);
            raw.resize(rows_l * cols * eb);
            if (!ckpt.read_slice(name, row_st * cols * eb, rows_l * cols * eb, raw.data())) {
                ok.store(false);
                return nullptr;
            }
            void* dst = gpu_alloc(rows_l * cols * 2, false, rank, name.c_str());
            if (!dst) { ok.store(false); return nullptr; }
            if (e->dtype == DType::kBF16) {
                (void)hipMemcpyAsync(dst, raw.data(), rows_l * cols * 2, hipMemcpyHostToDevice, st);
            } else {
                bf16_tmp.resize(rows_l * cols);
                convert_to_bf16_cpu(raw.data(), e->dtype, bf16_tmp.data(), rows_l * cols);
                (void)hipMemcpyAsync(dst, bf16_tmp.data(), rows_l * cols * 2, hipMemcpyHostToDevice, st);
            }
            (void)hipStreamSynchronize(st);
            return dst;
        };

        // Load MXFP8 weight [N_l, K_l] and expand 2D [N/32, K/32] UE8M0 scale -> per-row [N_l, K_l/32]
        // so sybila_gemm_mxfp8_small_m runs at full speed with zero runtime dequant!
        auto load_mxfp8 = [&](const std::string& base_name,
                              int32_t N_tot, int32_t K_tot,
                              int32_t row_st, int32_t N_l,
                              int32_t col_st, int32_t K_l,
                              Mxfp8Weight& out) -> bool {
            const std::string wn = base_name + ".weight";
            const std::string sn = base_name + ".scale";
            const SafetensorEntry* we = ckpt.find(wn);
            const SafetensorEntry* se = ckpt.find(sn);
            if (!we || !se) return false;
            out.N = N_l;
            out.K = K_l;
            out.block2d = false;
            out.w     = static_cast<uint8_t*>(gpu_alloc(static_cast<size_t>(N_l) * static_cast<size_t>(K_l), false, rank, wn.c_str()));
            out.scale = static_cast<uint8_t*>(gpu_alloc(static_cast<size_t>(N_l) * static_cast<size_t>(K_l / 32), false, rank, sn.c_str()));
            if (!out.w || !out.scale) return false;

            std::vector<uint8_t> w_host(static_cast<size_t>(N_l) * static_cast<size_t>(K_l));
            if (col_st == 0 && K_l == K_tot) {
                if (!ckpt.read_slice(wn, static_cast<size_t>(row_st) * static_cast<size_t>(K_tot), w_host.size(), w_host.data()))
                    return false;
            } else {
                if (!ckpt.read_tensor_host(wn, raw)) return false;
                for (int r = 0; r < N_l; ++r) {
                    std::memcpy(w_host.data() + static_cast<size_t>(r) * static_cast<size_t>(K_l),
                                raw.data() + (static_cast<size_t>(row_st + r) * static_cast<size_t>(K_tot) + static_cast<size_t>(col_st)),
                                static_cast<size_t>(K_l));
                }
            }

            std::vector<uint8_t> s_raw;
            if (!ckpt.read_tensor_host(sn, s_raw)) return false;
            const int32_t kb_tot = K_tot / 32;
            const int32_t kb_l   = K_l / 32;
            const int32_t kb_st  = col_st / 32;
            const bool is_2d = (se->shape.size() == 2 && se->shape[0] == (N_tot / 32));
            std::vector<uint8_t> s_host(static_cast<size_t>(N_l) * static_cast<size_t>(kb_l));
            for (int r = 0; r < N_l; ++r) {
                const int src_r = is_2d ? ((row_st + r) / 32) : (row_st + r);
                std::memcpy(s_host.data() + static_cast<size_t>(r) * static_cast<size_t>(kb_l),
                            s_raw.data() + static_cast<size_t>(src_r) * static_cast<size_t>(kb_tot) + static_cast<size_t>(kb_st),
                            static_cast<size_t>(kb_l));
            }
            (void)hipMemcpyAsync(out.w, w_host.data(), w_host.size(), hipMemcpyHostToDevice, st);
            (void)hipMemcpyAsync(out.scale, s_host.data(), s_host.size(), hipMemcpyHostToDevice, st);
            (void)hipStreamSynchronize(st);
            return true;
        };

        auto load_mhc = [&](const std::string& pfx, MhcWeights& hc) {
            hc.fn    = load_f32_full(pfx + "_fn",    24ULL * kMhcTotalDim, false);
            hc.base  = load_f32_full(pfx + "_base",  24ULL,                false);
            hc.scale = load_f32_full(pfx + "_scale", 3ULL,                 false);
        };

        // Top-level weights & RoPE tables (stage-sliced!)
        if (is_first || (is_last && has_mtp)) {
            W.embed_w = load_bf16_row_shard("embed.weight", vocab_local, kHiddenSize,
                                            static_cast<size_t>(tp_rank) * static_cast<size_t>(vocab_local));
        }
        if (is_last) {
            W.final_norm_w = load_bf16_full("norm.weight", kHiddenSize, true);
            W.lm_head_w    = load_bf16_row_shard("head.weight", vocab_local, kHiddenSize,
                                                 static_cast<size_t>(tp_rank) * static_cast<size_t>(vocab_local));
        }
        W.cos_sin_swa  = static_cast<float*>(gpu_alloc(h_cos_sin_swa.size() * 4, false, rank, "cos_sin_swa"));
        W.cos_sin_comp = static_cast<float*>(gpu_alloc(h_cos_sin_comp.size() * 4, false, rank, "cos_sin_comp"));
        if (W.cos_sin_swa && W.cos_sin_comp) {
            (void)hipMemcpyAsync(W.cos_sin_swa, h_cos_sin_swa.data(), h_cos_sin_swa.size() * 4, hipMemcpyHostToDevice, st);
            (void)hipMemcpyAsync(W.cos_sin_comp, h_cos_sin_comp.data(), h_cos_sin_comp.size() * 4, hipMemcpyHostToDevice, st);
            (void)hipStreamSynchronize(st);
        }

        // Stage-owned Target layers [range.start .. range.end)
        for (int l = range.start; l < range.end && ok.load(); ++l) {
            auto& L = W.layers[static_cast<size_t>(l)];
            const std::string p = "layers." + std::to_string(l) + ".";
            L.attn_norm = load_bf16_full(p + "attn_norm.weight", kHiddenSize, true);
            L.ffn_norm  = load_bf16_full(p + "ffn_norm.weight",  kHiddenSize, true);
            L.q_norm    = load_bf16_full(p + "attn.q_norm.weight",  kQLoraRank, true);
            L.kv_norm   = load_bf16_full(p + "attn.kv_norm.weight", kKvLoraRank, true);
            if (ckpt.has(p + "attn.attn_sink")) {
                std::vector<uint8_t> sr;
                if (ckpt.read_tensor_host(p + "attn.attn_sink", sr)) {
                    f32_tmp.resize(kNumHeads);
                    convert_to_f32_cpu(sr.data(), ckpt.find(p + "attn.attn_sink")->dtype, f32_tmp.data(), kNumHeads);
                    L.attn_sink = static_cast<float*>(gpu_alloc(static_cast<size_t>(heads_local) * 4, false, rank, "attn_sink"));
                    if (L.attn_sink) {
                        (void)hipMemcpyAsync(L.attn_sink, f32_tmp.data() + tp_rank * heads_local,
                                             static_cast<size_t>(heads_local) * 4, hipMemcpyHostToDevice, st);
                    }
                }
            }

            ok.store(ok.load() && load_mxfp8(p + "attn.wq_a", kQLoraRank, kHiddenSize, 0, kQLoraRank, 0, kHiddenSize, L.wq_a));
            ok.store(ok.load() && load_mxfp8(p + "attn.wkv",  kKvLoraRank, kHiddenSize, 0, kKvLoraRank, 0, kHiddenSize, L.wkv));
            ok.store(ok.load() && load_mxfp8(p + "attn.wq_b", kNumHeads * kHeadDim, kQLoraRank,
                                             tp_rank * heads_local * kHeadDim, heads_local * kHeadDim, 0, kQLoraRank, L.wq_b));
            ok.store(ok.load() && load_mxfp8(p + "attn.wo_a", kOLoraRank, kNumHeads * kHeadDim,
                                             tp_rank * o_lora_local, o_lora_local,
                                             tp_rank * heads_local * kHeadDim, heads_local * kHeadDim, L.wo_a));
            ok.store(ok.load() && load_mxfp8(p + "attn.wo_b", kHiddenSize, kOLoraRank,
                                             0, kHiddenSize, tp_rank * o_lora_local, o_lora_local, L.wo_b));

            load_mhc(p + "hc_attn", L.hc_attn);
            load_mhc(p + "hc_ffn",  L.hc_ffn);

            const int kv_si = kv_source_index(l);
            if (kv_si >= 0) {
                L.has_comp   = true;
                L.comp.is_r2 = (kv_si < kNumR2Sources);
                L.comp.wkv   = load_bf16_full(p + "attn.compressor.wkv.weight",  kKvLoraRank * kKvLoraRank, false);
                if (L.comp.is_r2) {
                    L.comp.wgate = load_bf16_full(p + "attn.compressor.wgate.weight", kKvLoraRank * kKvLoraRank, false);
                }
                L.comp.norm = load_bf16_full(p + "attn.compressor.norm.weight", kKvLoraRank, true);
            }

            if (idx_source_index(l) >= 0) {
                L.has_idx = true;
                L.idx.wq_b         = load_bf16_full(p + "attn.indexer.wq_b.weight", static_cast<size_t>(kIdxHeads * kIdxHeadDim) * kQLoraRank, true);
                L.idx.weights_proj = load_bf16_full(p + "attn.indexer.weights_proj.weight", static_cast<size_t>(kIdxHeads) * kHiddenSize, true);
                L.idx.wk           = load_bf16_full(p + "attn.indexer.wk.weight", static_cast<size_t>(kIdxHeadDim) * kKvLoraRank, false);
                L.idx.k_norm       = load_bf16_full(p + "attn.indexer.k_norm.weight", kIdxHeadDim, false);
            }

            if (engram_index(l) >= 0 && ckpt.has(p + "engram.q_weight")) {
                L.has_engram      = true;
                L.engram.q_weight = load_bf16_full(p + "engram.q_weight", 4ULL * kHiddenSize, true);
                L.engram.k_weight = load_bf16_full(p + "engram.k_weight", 4ULL * kHiddenSize, true);
                std::string wkv_name = p + "engram.wkv.weight";
                const SafetensorEntry* we = ckpt.find(wkv_name);
                if (!we) {
                    wkv_name = p + "engram.wkv";
                    we = ckpt.find(wkv_name);
                }
                if (we && we->shape.size() == 2) {
                    L.engram.embed_dim = static_cast<int32_t>(we->shape[1]);
                    const size_t rows_l = static_cast<size_t>(we->shape[0]) / static_cast<size_t>(tp_size_);
                    L.engram.wkv = load_bf16_row_shard(wkv_name, rows_l, static_cast<size_t>(L.engram.embed_dim),
                                                       static_cast<size_t>(tp_rank) * rows_l);
                }
            }

            // Shared expert: fuse w1 + w3 into sh_w13 [2 * sh_inter_l, 5120] MXFP8
            {
                Mxfp8Weight w1{}, w3{};
                const bool ok1 = load_mxfp8(p + "ffn.shared_experts.w1", kSharedInterSize, kHiddenSize,
                                            tp_rank * sh_inter_l, sh_inter_l, 0, kHiddenSize, w1);
                const bool ok3 = load_mxfp8(p + "ffn.shared_experts.w3", kSharedInterSize, kHiddenSize,
                                            tp_rank * sh_inter_l, sh_inter_l, 0, kHiddenSize, w3);
                if (ok1 && ok3) {
                    L.sh_w13.N = 2 * sh_inter_l;
                    L.sh_w13.K = kHiddenSize;
                    const size_t w_half = static_cast<size_t>(sh_inter_l) * kHiddenSize;
                    const size_t s_half = static_cast<size_t>(sh_inter_l) * (kHiddenSize / 32);
                    L.sh_w13.w     = static_cast<uint8_t*>(gpu_alloc(2 * w_half, false, rank, "sh_w13"));
                    L.sh_w13.scale = static_cast<uint8_t*>(gpu_alloc(2 * s_half, false, rank, "sh_s13"));
                    if (L.sh_w13.w && L.sh_w13.scale) {
                        (void)hipMemcpyAsync(L.sh_w13.w,          w1.w,     w_half, hipMemcpyDeviceToDevice, st);
                        (void)hipMemcpyAsync(L.sh_w13.w + w_half, w3.w,     w_half, hipMemcpyDeviceToDevice, st);
                        (void)hipMemcpyAsync(L.sh_w13.scale,          w1.scale, s_half, hipMemcpyDeviceToDevice, st);
                        (void)hipMemcpyAsync(L.sh_w13.scale + s_half, w3.scale, s_half, hipMemcpyDeviceToDevice, st);
                        (void)hipStreamSynchronize(st);
                    }
                } else {
                    ok.store(false);
                }
                hip_free_ptr(w1.w); hip_free_ptr(w1.scale);
                hip_free_ptr(w3.w); hip_free_ptr(w3.scale);
                ok.store(ok.load() && load_mxfp8(p + "ffn.shared_experts.w2", kHiddenSize, kSharedInterSize,
                                                 0, kHiddenSize, tp_rank * sh_inter_l, sh_inter_l, L.sh_w2));
            }

            // Routed MoE: router + 384 MXFP4 experts (w13=[E, 2*moe_inter_l, 5120/2], w2=[E, 5120, moe_inter_l/2])
            L.router_w    = load_bf16_full(p + "ffn.gate.weight", static_cast<size_t>(kNumExperts) * kHiddenSize, true);
            L.router_bias = load_f32_full(p + "ffn.gate.bias", kNumExperts, false);

            const size_t w13_e_bytes = static_cast<size_t>(2 * moe_inter_l) * (kHiddenSize / 2);
            const size_t s13_e_bytes = static_cast<size_t>(2 * moe_inter_l) * (kHiddenSize / 32);
            const size_t w2_e_bytes  = static_cast<size_t>(kHiddenSize) * static_cast<size_t>(moe_inter_l / 2);
            const size_t s2_e_bytes  = static_cast<size_t>(kHiddenSize) * static_cast<size_t>(moe_inter_l / 32);

            L.w13_fp4   = static_cast<uint8_t*>(gpu_alloc(static_cast<size_t>(kNumExperts) * w13_e_bytes, true, rank, "w13_fp4"));
            L.w13_scale = static_cast<uint8_t*>(gpu_alloc(static_cast<size_t>(kNumExperts) * s13_e_bytes, true, rank, "w13_sc"));
            L.w2_fp4    = static_cast<uint8_t*>(gpu_alloc(static_cast<size_t>(kNumExperts) * w2_e_bytes,  true, rank, "w2_fp4"));
            L.w2_scale  = static_cast<uint8_t*>(gpu_alloc(static_cast<size_t>(kNumExperts) * s2_e_bytes,  true, rank, "w2_sc"));
            if (!L.w13_fp4 || !L.w13_scale || !L.w2_fp4 || !L.w2_scale) { ok.store(false); break; }

            std::vector<uint8_t> h_w13(static_cast<size_t>(kNumExperts) * w13_e_bytes, 0);
            std::vector<uint8_t> h_s13(static_cast<size_t>(kNumExperts) * s13_e_bytes, 127);
            std::vector<uint8_t> h_w2 (static_cast<size_t>(kNumExperts) * w2_e_bytes,  0);
            std::vector<uint8_t> h_s2 (static_cast<size_t>(kNumExperts) * s2_e_bytes,  127);

            const size_t half_w13 = w13_e_bytes / 2;
            const size_t half_s13 = s13_e_bytes / 2;
            for (int e = 0; e < kNumExperts; ++e) {
                const std::string ep = p + "ffn.experts." + std::to_string(e) + ".";
                if (ckpt.has(ep + "w1.weight")) {
                    (void)ckpt.read_slice(ep + "w1.weight", static_cast<size_t>(tp_rank) * half_w13, half_w13,
                                          h_w13.data() + static_cast<size_t>(e) * w13_e_bytes);
                    (void)ckpt.read_slice(ep + "w1.scale",  static_cast<size_t>(tp_rank) * half_s13, half_s13,
                                          h_s13.data() + static_cast<size_t>(e) * s13_e_bytes);
                }
                if (ckpt.has(ep + "w3.weight")) {
                    (void)ckpt.read_slice(ep + "w3.weight", static_cast<size_t>(tp_rank) * half_w13, half_w13,
                                          h_w13.data() + static_cast<size_t>(e) * w13_e_bytes + half_w13);
                    (void)ckpt.read_slice(ep + "w3.scale",  static_cast<size_t>(tp_rank) * half_s13, half_s13,
                                          h_s13.data() + static_cast<size_t>(e) * s13_e_bytes + half_s13);
                }
                if (ckpt.has(ep + "w2.weight")) {
                    std::vector<uint8_t> rw, rs;
                    if (ckpt.read_tensor_host(ep + "w2.weight", rw) && ckpt.read_tensor_host(ep + "w2.scale", rs)) {
                        const size_t row_w_tot = static_cast<size_t>(kMoeInterSize / 2);
                        const size_t row_w_l   = static_cast<size_t>(moe_inter_l / 2);
                        const size_t row_s_tot = static_cast<size_t>(kMoeInterSize / 32);
                        const size_t row_s_l   = static_cast<size_t>(moe_inter_l / 32);
                        for (int r = 0; r < kHiddenSize; ++r) {
                            std::memcpy(h_w2.data() + static_cast<size_t>(e) * w2_e_bytes + static_cast<size_t>(r) * row_w_l,
                                        rw.data()   + static_cast<size_t>(r) * row_w_tot + static_cast<size_t>(tp_rank) * row_w_l,
                                        row_w_l);
                            std::memcpy(h_s2.data() + static_cast<size_t>(e) * s2_e_bytes + static_cast<size_t>(r) * row_s_l,
                                        rs.data()   + static_cast<size_t>(r) * row_s_tot + static_cast<size_t>(tp_rank) * row_s_l,
                                        row_s_l);
                        }
                    }
                }
            }
            (void)hipMemcpyAsync(L.w13_fp4,   h_w13.data(), h_w13.size(), hipMemcpyHostToDevice, st);
            (void)hipMemcpyAsync(L.w13_scale, h_s13.data(), h_s13.size(), hipMemcpyHostToDevice, st);
            (void)hipMemcpyAsync(L.w2_fp4,    h_w2.data(),  h_w2.size(),  hipMemcpyHostToDevice, st);
            (void)hipMemcpyAsync(L.w2_scale,  h_s2.data(),  h_s2.size(),  hipMemcpyHostToDevice, st);
            (void)hipStreamSynchronize(st);
        }

        // Optional DSpark MTP-0..2 + Markov Head (last stage only!)
        if (has_mtp && is_last && ok.load()) {
            W.mtp_main_proj = load_bf16_full("mtp.0.main_proj.weight", static_cast<size_t>(kHiddenSize) * 3ULL * kHiddenSize, false);
            W.mtp_main_norm = load_bf16_full("mtp.0.main_norm.weight", kHiddenSize, false);
            W.mtp_out_norm  = load_bf16_full("mtp.2.norm.weight",      kHiddenSize, false);
            if (has_markov) {
                W.markov_embed = load_bf16_row_shard("mtp.2.markov_head.embed.weight", vocab_local, kHiddenSize,
                                                     static_cast<size_t>(tp_rank) * static_cast<size_t>(vocab_local));
                W.markov_head  = load_bf16_row_shard("mtp.2.markov_head.head.weight",  vocab_local, kHiddenSize,
                                                     static_cast<size_t>(tp_rank) * static_cast<size_t>(vocab_local));
            }
            for (int dl = 0; dl < kNumDraftLayers; ++dl) {
                auto& D = W.draft_layers[static_cast<size_t>(dl)];
                const std::string dp = "mtp." + std::to_string(dl) + ".";
                D.attn_norm = load_bf16_full(dp + "attn_norm.weight", kHiddenSize, false);
                D.ffn_norm  = load_bf16_full(dp + "ffn_norm.weight",  kHiddenSize, false);
                D.q_norm    = load_bf16_full(dp + "attn.q_norm.weight",  kQLoraRank, false);
                D.kv_norm   = load_bf16_full(dp + "attn.kv_norm.weight", kKvLoraRank, false);
                (void)load_mxfp8(dp + "attn.wq_a", kQLoraRank, kHiddenSize, 0, kQLoraRank, 0, kHiddenSize, D.wq_a);
                (void)load_mxfp8(dp + "attn.wkv",  kKvLoraRank, kHiddenSize, 0, kKvLoraRank, 0, kHiddenSize, D.wkv);
                (void)load_mxfp8(dp + "attn.wq_b", kNumHeads * kHeadDim, kQLoraRank,
                                 tp_rank * heads_local * kHeadDim, heads_local * kHeadDim, 0, kQLoraRank, D.wq_b);
                (void)load_mxfp8(dp + "attn.wo_a", kOLoraRank, kNumHeads * kHeadDim,
                                 tp_rank * o_lora_local, o_lora_local,
                                 tp_rank * heads_local * kHeadDim, heads_local * kHeadDim, D.wo_a);
                (void)load_mxfp8(dp + "attn.wo_b", kHiddenSize, kOLoraRank,
                                 0, kHiddenSize, tp_rank * o_lora_local, o_lora_local, D.wo_b);
                Mxfp8Weight dw1{}, dw3{};
                if (load_mxfp8(dp + "ffn.w1", kSharedInterSize, kHiddenSize, tp_rank * sh_inter_l, sh_inter_l, 0, kHiddenSize, dw1) &&
                    load_mxfp8(dp + "ffn.w3", kSharedInterSize, kHiddenSize, tp_rank * sh_inter_l, sh_inter_l, 0, kHiddenSize, dw3)) {
                    D.ffn_w13.N = 2 * sh_inter_l;
                    D.ffn_w13.K = kHiddenSize;
                    const size_t wh = static_cast<size_t>(sh_inter_l) * kHiddenSize;
                    const size_t sh = static_cast<size_t>(sh_inter_l) * (kHiddenSize / 32);
                    D.ffn_w13.w     = static_cast<uint8_t*>(gpu_alloc(2 * wh, false, rank, "d_w13"));
                    D.ffn_w13.scale = static_cast<uint8_t*>(gpu_alloc(2 * sh, false, rank, "d_s13"));
                    if (D.ffn_w13.w && D.ffn_w13.scale) {
                        (void)hipMemcpyAsync(D.ffn_w13.w,      dw1.w,     wh, hipMemcpyDeviceToDevice, st);
                        (void)hipMemcpyAsync(D.ffn_w13.w + wh, dw3.w,     wh, hipMemcpyDeviceToDevice, st);
                        (void)hipMemcpyAsync(D.ffn_w13.scale,      dw1.scale, sh, hipMemcpyDeviceToDevice, st);
                        (void)hipMemcpyAsync(D.ffn_w13.scale + sh, dw3.scale, sh, hipMemcpyDeviceToDevice, st);
                    }
                }
                hip_free_ptr(dw1.w); hip_free_ptr(dw1.scale);
                hip_free_ptr(dw3.w); hip_free_ptr(dw3.scale);
                (void)load_mxfp8(dp + "ffn.w2", kHiddenSize, kSharedInterSize,
                                 0, kHiddenSize, tp_rank * sh_inter_l, sh_inter_l, D.ffn_w2);
                (void)hipStreamSynchronize(st);
            }
        }

        // Self-contained Level-3 HSACO fast-path module discovery (auto-discovers
        // <bin_dir>/hsaco/<arch>/ or $SYBILA_HSACO_DIR or explicit --opt-dir; never required!)
        if (ctx.cfg.enable_hsaco) {
            const std::string arch_name = sybila_kernel_active_backend();
            const std::string hdir = sybila::hsaco::resolve_hsaco_dir(arch_name, ctx.cfg.opt_dir);
            if (!hdir.empty()) {
                W.hsaco.resolved_dir = hdir;
                const std::filesystem::path p_fp8 = std::filesystem::path(hdir) / "dsv41_mxfp8_bundle.hsaco";
                const std::filesystem::path p_bf  = std::filesystem::path(hdir) / "dsv41_bf16_bundle.hsaco";
                if (std::filesystem::exists(p_fp8) &&
                    hipModuleLoad(&W.hsaco.mod_mxfp8, p_fp8.c_str()) == hipSuccess) {
                    W.hsaco.active = true;
                }
                if (std::filesystem::exists(p_bf) &&
                    hipModuleLoad(&W.hsaco.mod_bf16, p_bf.c_str()) == hipSuccess) {
                    W.hsaco.active = true;
                }
                if (!W.hsaco.active) {
                    auto reg = std::make_unique<sybila::hsaco::HsacoRegistry>();
                    const size_t n_loaded = reg->load_all_in_dir(hdir);
                    if (n_loaded > 0) {
                        W.hsaco.registry = std::move(reg);
                        W.hsaco.active   = true;
                    }
                }
            }
        }
    });

    if (!ok.load()) {
        free_resources(ctx);
        return false;
    }

    weights_loaded_ = true;
    dspark_loaded_  = has_mtp;
    markov_loaded_  = has_markov;
    return true;
}

// ============================================================================
// State Pools & Resource Lifecycle
// ============================================================================

bool Dsv41Arch::alloc_state_pools(GpuContext& ctx,
                                  int max_reqs,
                                  int max_blocks,
                                  int max_blocks_per_req,
                                  int prefix_cache_slots) {
    tp_size_     = std::max(1, ctx.tp_size);
    pp_size_     = std::max(1, ctx.pp_size);
    total_ranks_ = ctx.total_ranks;
    const bool alloc_draft = dspark_loaded_ || ctx.cfg.load_spec;

    std::atomic<bool> ok{true};
    ctx.parallel_for_ranks([&](int rank) {
        const int stage     = ctx.stage_of(rank);
        const bool is_first = ctx.is_first_stage(rank);
        const bool is_last  = ctx.is_last_stage(rank);
        const StageLayerRange range = layer_range_for_stage(kNumTargetLayers, pp_size_, stage);

        (void)hipSetDevice(ctx.cfg.device_ids[static_cast<size_t>(rank)]);
        auto& P  = pools_[static_cast<size_t>(rank)];
        auto& ar = ctx.arena[rank];

        P.max_reqs           = max_reqs;
        P.max_blocks         = max_blocks;
        P.max_blocks_per_req = max_blocks_per_req;
        P.prefix_cache_slots = prefix_cache_slots;
        P.swa_ring_blocks    = 8;

        scratch_[static_cast<size_t>(rank)] =
            plan_scratch(ar.arch_scratch, ctx.tp_size, ar.max_toks, ar.max_dec_toks);

        P.block_table    = static_cast<int32_t*>(gpu_alloc(static_cast<size_t>(max_reqs) * static_cast<size_t>(max_blocks_per_req) * 4, true, rank, "bt"));
        P.committed_slot = static_cast<int32_t*>(gpu_alloc(static_cast<size_t>(max_reqs) * 4, true, rank, "cslot"));
        P.req_seq_lens   = static_cast<int32_t*>(gpu_alloc(static_cast<size_t>(max_reqs) * 4, true, rank, "seqlens"));
        if (!P.block_table || !P.committed_slot || !P.req_seq_lens) { ok.store(false); return; }

        const size_t swa_layer_bytes = static_cast<size_t>(max_reqs) * static_cast<size_t>(P.swa_ring_blocks) *
                                       static_cast<size_t>(kSwaBlockSize) * kKvFp8TokBytes;
        for (int l = range.start; l < range.end; ++l) {
            P.swa_kv[static_cast<size_t>(l)] = static_cast<uint8_t*>(gpu_alloc(swa_layer_bytes, true, rank, "swa_kv"));
            if (!P.swa_kv[static_cast<size_t>(l)]) { ok.store(false); return; }
        }
        if (is_last && alloc_draft) {
            for (int dl = 0; dl < kNumDraftLayers; ++dl) {
                const int idx = kNumTargetLayers + dl;
                P.swa_kv[static_cast<size_t>(idx)] = static_cast<uint8_t*>(gpu_alloc(swa_layer_bytes, true, rank, "swa_draft_kv"));
                if (!P.swa_kv[static_cast<size_t>(idx)]) { ok.store(false); return; }
            }
        }

        for (int s = 0; s < kNumKvSources; ++s) {
            if (!range.contains(kKvSourceLayers[s])) continue;
            const int bs = (s < kNumR2Sources) ? kCompR2BlockSize : kCompR1BlockSize;
            const size_t bytes = static_cast<size_t>(max_blocks) * static_cast<size_t>(bs) * kKvFp8TokBytes;
            P.comp_kv[static_cast<size_t>(s)] = static_cast<uint8_t*>(gpu_alloc(bytes, true, rank, "comp_kv"));
            if (!P.comp_kv[static_cast<size_t>(s)]) { ok.store(false); return; }
        }

        for (int s = 0; s < kNumIdxSources; ++s) {
            if (!range.contains(kIdxSourceLayers[s])) continue;
            const int bs = (s < kNumR2Sources) ? kCompR2BlockSize : kCompR1BlockSize;
            P.idx_kv_val[static_cast<size_t>(s)] = static_cast<uint8_t*>(gpu_alloc(
                static_cast<size_t>(max_blocks) * static_cast<size_t>(bs) * kIdxHeadDim, true, rank, "idx_val"));
            P.idx_kv_sc[static_cast<size_t>(s)]  = static_cast<float*>(gpu_alloc(
                static_cast<size_t>(max_blocks) * static_cast<size_t>(bs) * sizeof(float), true, rank, "idx_sc"));
            if (!P.idx_kv_val[static_cast<size_t>(s)] || !P.idx_kv_sc[static_cast<size_t>(s)]) {
                ok.store(false); return;
            }
        }

        bool owns_any_r2 = false;
        const size_t r2_tail_bytes = static_cast<size_t>(max_reqs) * kTailRingSlots * kKvLoraRank * sizeof(float);
        for (int s = 0; s < kNumR2Sources; ++s) {
            if (!range.contains(kKvSourceLayers[s])) continue;
            owns_any_r2 = true;
            P.r2_tail_kv[static_cast<size_t>(s)]    = static_cast<float*>(gpu_alloc(r2_tail_bytes, true, rank, "r2_tail_kv"));
            P.r2_tail_score[static_cast<size_t>(s)] = static_cast<float*>(gpu_alloc(r2_tail_bytes, true, rank, "r2_tail_sc"));
            if (!P.r2_tail_kv[static_cast<size_t>(s)] || !P.r2_tail_score[static_cast<size_t>(s)]) {
                ok.store(false); return;
            }
        }

        if (prefix_cache_slots > 0 && owns_any_r2) {
            const size_t pc_bytes = static_cast<size_t>(prefix_cache_slots) * kNumR2Sources *
                                    kTailRingSlots * kKvLoraRank * sizeof(float);
            P.pc_r2_tail_kv    = static_cast<float*>(gpu_alloc(pc_bytes, true, rank, "pc_r2_kv"));
            P.pc_r2_tail_score = static_cast<float*>(gpu_alloc(pc_bytes, true, rank, "pc_r2_sc"));
            if (!P.pc_r2_tail_kv || !P.pc_r2_tail_score) { ok.store(false); return; }
        }

        if (range.contains(kEngramLayerIds[0]) || range.contains(kEngramLayerIds[1])) {
            P.engram_send_buf   = gpu_alloc_fg(static_cast<size_t>(ar.max_toks) * kEngramSendStride * 2, true, rank, "eng_send");
            P.engram_gather_buf = gpu_alloc_fg(8ULL * static_cast<size_t>(ar.max_toks) * kEngramSendStride * 2, true, rank, "eng_gath");
            if (!P.engram_send_buf || !P.engram_gather_buf) { ok.store(false); return; }
        }

        if (pp_size_ > 1 && !is_first) {
            const size_t mt = static_cast<size_t>(std::max(ar.max_toks, 1));
            P.pp_pre_mix_in = static_cast<float*>(gpu_alloc_fg(mt * 4ULL * sizeof(float), true, rank, "pp_pre_mix"));
            P.mhc_zero_x    = gpu_alloc(mt * kHiddenSize * 2ULL, true, rank, "mhc_zero_x");
            P.mhc_zero4     = static_cast<float*>(gpu_alloc(mt * 4ULL * sizeof(float), true, rank, "mhc_zero4"));
            P.mhc_eye16     = static_cast<float*>(gpu_alloc(mt * 16ULL * sizeof(float), false, rank, "mhc_eye16"));
            if (!P.pp_pre_mix_in || !P.mhc_zero_x || !P.mhc_zero4 || !P.mhc_eye16) {
                ok.store(false); return;
            }
            std::vector<float> h_eye(mt * 16ULL, 0.0f);
            for (size_t t = 0; t < mt; ++t) {
                h_eye[t * 16ULL + 0]  = 1.0f;
                h_eye[t * 16ULL + 5]  = 1.0f;
                h_eye[t * 16ULL + 10] = 1.0f;
                h_eye[t * 16ULL + 15] = 1.0f;
            }
            (void)hipMemcpyAsync(P.mhc_eye16, h_eye.data(), h_eye.size() * sizeof(float),
                                 hipMemcpyHostToDevice, ctx.main_streams[rank]);
            (void)hipStreamSynchronize(ctx.main_streams[rank]);
        }
    });

    if (!ok.load()) {
        free_resources(ctx);
        return false;
    }
    return true;
}

void Dsv41Arch::free_resources(GpuContext& ctx) {
    ctx.parallel_for_ranks([&](int rank) {
        (void)hipSetDevice(ctx.cfg.device_ids[static_cast<size_t>(rank)]);
        auto& W = weights_[static_cast<size_t>(rank)];
        auto& P = pools_[static_cast<size_t>(rank)];

        auto free_fp8 = [](Mxfp8Weight& w) { hip_free_ptr(w.w); hip_free_ptr(w.scale); w = Mxfp8Weight{}; };

        hip_free_ptr(W.embed_w);
        hip_free_ptr(W.final_norm_w);
        hip_free_ptr(W.lm_head_w);
        hip_free_ptr(W.cos_sin_swa);
        hip_free_ptr(W.cos_sin_comp);
        hip_free_ptr(W.mtp_main_proj);
        hip_free_ptr(W.mtp_main_norm);
        hip_free_ptr(W.mtp_out_norm);
        hip_free_ptr(W.markov_embed);
        hip_free_ptr(W.markov_head);

        for (auto& L : W.layers) {
            hip_free_ptr(L.attn_norm); hip_free_ptr(L.ffn_norm);
            hip_free_ptr(L.q_norm);    hip_free_ptr(L.kv_norm);
            hip_free_ptr(L.attn_sink);
            free_fp8(L.wq_a); free_fp8(L.wkv); free_fp8(L.wq_b); free_fp8(L.wo_a); free_fp8(L.wo_b);
            hip_free_ptr(L.hc_attn.fn); hip_free_ptr(L.hc_attn.base); hip_free_ptr(L.hc_attn.scale);
            hip_free_ptr(L.hc_ffn.fn);  hip_free_ptr(L.hc_ffn.base);  hip_free_ptr(L.hc_ffn.scale);
            hip_free_ptr(L.comp.wkv); hip_free_ptr(L.comp.wgate); hip_free_ptr(L.comp.norm);
            hip_free_ptr(L.idx.wq_b); hip_free_ptr(L.idx.weights_proj);
            hip_free_ptr(L.idx.wk);   hip_free_ptr(L.idx.k_norm);
            hip_free_ptr(L.engram.wkv); hip_free_ptr(L.engram.q_weight); hip_free_ptr(L.engram.k_weight);
            free_fp8(L.sh_w13); free_fp8(L.sh_w2);
            hip_free_ptr(L.router_w); hip_free_ptr(L.router_bias);
            hip_free_ptr(L.w13_fp4);  hip_free_ptr(L.w13_scale);
            hip_free_ptr(L.w2_fp4);   hip_free_ptr(L.w2_scale);
        }
        for (auto& D : W.draft_layers) {
            hip_free_ptr(D.attn_norm); hip_free_ptr(D.ffn_norm);
            hip_free_ptr(D.q_norm);    hip_free_ptr(D.kv_norm);
            hip_free_ptr(D.attn_sink);
            free_fp8(D.wq_a); free_fp8(D.wkv); free_fp8(D.wq_b); free_fp8(D.wo_a); free_fp8(D.wo_b);
            free_fp8(D.ffn_w13); free_fp8(D.ffn_w2);
        }
        if (W.hsaco.registry)  { W.hsaco.registry->unload_all(); W.hsaco.registry.reset(); }
        if (W.hsaco.mod_mxfp8) { (void)hipModuleUnload(W.hsaco.mod_mxfp8); W.hsaco.mod_mxfp8 = nullptr; }
        if (W.hsaco.mod_bf16)  { (void)hipModuleUnload(W.hsaco.mod_bf16);  W.hsaco.mod_bf16  = nullptr; }
        W = RankWeights{};

        hip_free_ptr(P.block_table);
        hip_free_ptr(P.committed_slot);
        hip_free_ptr(P.req_seq_lens);
        for (auto*& p : P.swa_kv)        hip_free_ptr(p);
        for (auto*& p : P.comp_kv)       hip_free_ptr(p);
        for (auto*& p : P.idx_kv_val)    hip_free_ptr(p);
        for (auto*& p : P.idx_kv_sc)     hip_free_ptr(p);
        for (auto*& p : P.r2_tail_kv)    hip_free_ptr(p);
        for (auto*& p : P.r2_tail_score) hip_free_ptr(p);
        hip_free_ptr(P.pc_r2_tail_kv);
        hip_free_ptr(P.pc_r2_tail_score);
        hip_free_ptr(P.engram_send_buf);
        hip_free_ptr(P.engram_gather_buf);
        hip_free_ptr(P.pp_pre_mix_in);
        hip_free_ptr(P.mhc_zero_x);
        hip_free_ptr(P.mhc_zero4);
        hip_free_ptr(P.mhc_eye16);
        P = RankStatePool{};
        scratch_[static_cast<size_t>(rank)] = ArchScratchView{};
    });
    weights_loaded_ = false;
    dspark_loaded_  = false;
    markov_loaded_  = false;
    pp_size_        = 1;
    total_ranks_    = 1;
}

int32_t* Dsv41Arch::block_table_dev(int rank) const { return pools_[static_cast<size_t>(rank)].block_table; }
int32_t* Dsv41Arch::committed_slot_dev(int rank) const { return pools_[static_cast<size_t>(rank)].committed_slot; }
int32_t* Dsv41Arch::req_seq_lens_dev(int rank) const { return pools_[static_cast<size_t>(rank)].req_seq_lens; }
void* Dsv41Arch::final_hidden_for_spec_dev(int rank) const { return scratch_[static_cast<size_t>(rank)].final_h_spec; }

// ============================================================================
// MXFP8 Linear Helper (Small-M Direct MXFP8 Decode, Large-M Dequant + rocBLAS)
// ============================================================================

void Dsv41Arch::run_mxfp8_linear(
    GpuContext& ctx, int rank,
    const void* x_bf16, const Mxfp8Weight& w, void* out_bf16,
    int M, hipStream_t stream
) const {
    if (M <= 0 || w.N <= 0 || w.K <= 0 || !w.w || !w.scale) return;
    if (M <= 32) {
        sybila_gemm_mxfp8_small_m(
            x_bf16, w.w, w.scale, out_bf16,
            M, w.N, w.K,
            /*out_is_f32=*/0, /*act_mode=*/0, /*act_param=*/0.0f,
            /*nt_weights=*/(M <= 8 ? 1 : 0), stream);
    } else {
        auto& sc = scratch_[static_cast<size_t>(rank)];
        sybila_dequant_mxfp8_to_bf16(w.w, w.scale, sc.dequant_w_buf, w.N, w.K, w.block2d ? 1 : 0, stream);
        ctx.rocblas[rank].gemm_bf16_nt(x_bf16, sc.dequant_w_buf, out_bf16, M, w.N, w.K, /*out_f32=*/false);
    }
}

// ============================================================================
// Target Forward Pass (40 Layers: 4-Stream mHC + MLA-Sparse + Engram + MXFP4 MoE)
// ============================================================================

void Dsv41Arch::forward_target_rank(GpuContext& ctx, int rank, const TargetForwardArgs& args) {
    const int T = args.num_tokens;
    if (T <= 0) return;

    const auto& W  = weights_[static_cast<size_t>(rank)];
    auto&       P  = pools_[static_cast<size_t>(rank)];
    auto&       sc = scratch_[static_cast<size_t>(rank)];
    auto&       ar = ctx.arena[rank];
    const auto* xp = &ctx.xgmi_peers[rank];
    uint64_t*   sq = ctx.xgmi[rank].seq_cnt;
    const hipStream_t stream =
        (ctx.cfg.enable_track_a_cumask && ctx.track_a_streams_ready &&
         args.prefill_mode == 0 && ctx.main_dec_streams[rank])
            ? ctx.main_dec_streams[rank]
            : ctx.main_streams[rank];

    const int tp           = std::max(1, ctx.tp_size);
    const int pp           = std::max(1, ctx.pp_size);
    const int stage        = ctx.stage_of(rank);
    const int tp_rank      = ctx.tp_rank_of(rank);
    const bool is_first    = ctx.is_first_stage(rank);
    const bool is_last     = ctx.is_last_stage(rank);
    const StageLayerRange range = layer_range_for_stage(kNumTargetLayers, pp, stage);

    const int heads_local  = kNumHeads / tp;
    const int sh_inter_l   = kSharedInterSize / tp;
    const int moe_inter_l  = kMoeInterSize / tp;
    const int vocab_local  = kVocabSize / tp;
    const int vocab_start  = tp_rank * vocab_local;
    const int vocab_end    = vocab_start + vocab_local;

    const bool do_prof = (ctx.cfg.profile_stages && args.prof != nullptr &&
                          rank == ctx.last_stage_root() && !args.graph_capture_mode);
    RankStageTimer timer(do_prof, stream);

    void* pp_in  = (!is_first) ? ((args.pp_in_dev  != nullptr) ? args.pp_in_dev  : ar.pp_act_in)  : nullptr;
    void* pp_out = (!is_last)  ? ((args.pp_out_dev != nullptr) ? args.pp_out_dev : ar.pp_act_out) : nullptr;
    void* res_cur = sc.residual_4h_a;
    void* res_nxt = sc.residual_4h_b;

    // 1. Stage Entry: Stage 0 embeds + 4-stream mHC broadcast; stages 1..PP-1 collapse pp_in w/ prev ffn_pre!
    if (is_first) {
        sybila_vocab_parallel_embed_bf16(
            ar.step_input_ids, W.embed_w, sc.x_sub_out,
            T, kHiddenSize, vocab_start, vocab_end, stream);
        sybila_xgmi_allreduce(xp, sc.x_sub_out, /*in_is_f32=*/0, nullptr, 0,
                              sc.x_norm, T, kHiddenSize, sq, stream);

        const void* entry_norm = (range.count() > 0) ? W.layers[0].attn_norm
                                                     : (is_last ? W.final_norm_w : nullptr);
        sybila_mhc_broadcast_and_rmsnorm(
            sc.x_norm, entry_norm, res_cur, entry_norm ? sc.x_norm : nullptr,
            sc.mhc_pre_mix, T, kHiddenSize, kRmsEps, stream);
    } else {
        const void* entry_norm = (range.count() > 0)
            ? W.layers[static_cast<size_t>(range.start)].attn_norm
            : (is_last ? W.final_norm_w : nullptr);
        sybila_xgmi_ar_mhc_combine_norm(
            nullptr, P.mhc_zero_x, /*in_is_f32=*/0, nullptr,
            pp_in, P.mhc_zero4, P.mhc_eye16,
            entry_norm ? P.pp_pre_mix_in : nullptr, entry_norm,
            res_cur, entry_norm ? sc.x_norm : nullptr, nullptr, 0,
            T, kHiddenSize, kRmsEps, nullptr, stream);
    }
    timer.mark(StageTag::Embed);

    // 2. Stage-Owned Target Transformer Layers [range.start .. range.end)
    for (int l = range.start; l < range.end; ++l) {
        const auto& L = W.layers[static_cast<size_t>(l)];
        const bool is_stage_tail = (l + 1 == range.end);

        // 2a. Optional Engram Gated Memory at L1 & L14 (skipped cleanly if not loaded or graph-capture host-off)
        const int ei = engram_index(l);
        if (ei >= 0 && L.has_engram && L.engram.wkv != nullptr && engram_loaded_ && !args.graph_capture_mode) {
            std::vector<int32_t> h_ids(static_cast<size_t>(T));
            std::vector<int32_t> h_req(static_cast<size_t>(T));
            (void)hipMemcpyAsync(h_ids.data(), ar.step_input_ids, static_cast<size_t>(T) * 4, hipMemcpyDeviceToHost, stream);
            (void)hipMemcpyAsync(h_req.data(), ar.step_tok_req_slot, static_cast<size_t>(T) * 4, hipMemcpyDeviceToHost, stream);
            (void)hipStreamSynchronize(stream);

            std::vector<uint16_t> h_eng(static_cast<size_t>(T) * static_cast<size_t>(std::max(1, L.engram.embed_dim)));
            std::vector<uint8_t>  h_msk(static_cast<size_t>(T), 1u);
            engram_host_.gather_layer_host(ei, h_ids.data(), h_req.data(), T, h_eng.data(), h_msk.data());
            (void)hipMemcpyAsync(sc.engram_host_d, h_eng.data(), h_eng.size() * 2, hipMemcpyHostToDevice, stream);
            (void)hipMemcpyAsync(sc.engram_mask, h_msk.data(), h_msk.size(), hipMemcpyHostToDevice, stream);

            if (tp == 8) {
                if (T <= 16) {
                    sybila_gemm_bf16_small_m(sc.engram_host_d, L.engram.wkv, sc.engram_kv_loc,
                                             T, 3200, L.engram.embed_dim, 0, 1, stream);
                } else {
                    ctx.rocblas[rank].gemm_bf16_nt(sc.engram_host_d, L.engram.wkv, sc.engram_kv_loc,
                                                   T, 3200, L.engram.embed_dim, false);
                }
                sybila_engram_gate_local(res_cur, sc.engram_kv_loc, L.engram.q_weight, L.engram.k_weight,
                                         P.engram_send_buf, T, tp_rank, stream);
                sybila_xgmi_allgather(xp, P.engram_send_buf, P.engram_gather_buf,
                                      T, kEngramSendStride, /*gather_dim=*/0, sq, stream);
                sybila_engram_gate_finish(res_cur, P.engram_gather_buf, sc.engram_mask, T, kRmsEps, stream);
            }
            timer.mark(StageTag::Engram);
        }

        // 2b. mHC Attn Sinkhorn mix coefficients
        if (L.hc_attn.fn != nullptr && L.hc_attn.base != nullptr && L.hc_attn.scale != nullptr) {
            sybila_mhc_prenorm_sinkhorn(
                res_cur, L.hc_attn.fn, L.hc_attn.scale, L.hc_attn.base,
                sc.mhc_partial, sc.mhc_done_cnt,
                sc.mhc_pre_mix, sc.mhc_post_mix, sc.mhc_comb_mix,
                T, kMhcTotalDim, /*g_sp=*/4, kRmsEps, 1.0e-6f, 1.0e-6f, 2.0f, 4, stream);
        }

        // 2c. MLA Attention Projections (wq_a + q_norm + wq_b, wkv + kv_norm)
        run_mxfp8_linear(ctx, rank, sc.x_norm, L.wq_a, sc.q_lora_buf, T, stream);
        sybila_rmsnorm_bf16(sc.q_lora_buf, L.q_norm, sc.q_lora_buf, T, kQLoraRank, kRmsEps, stream);
        run_mxfp8_linear(ctx, rank, sc.q_lora_buf, L.wq_b, sc.q_full_buf, T, stream);

        run_mxfp8_linear(ctx, rank, sc.x_norm, L.wkv, sc.kv_lora_buf, T, stream);
        sybila_rmsnorm_bf16(sc.kv_lora_buf, L.kv_norm, sc.kv_lora_buf, T, kKvLoraRank, kRmsEps, stream);

        // SWA KV insert + Q-RoPE on all heads_local (loop in 8-head chunks for TP1/2/4/8 compatibility!)
        const int64_t swa_blk_stride = static_cast<int64_t>(kSwaBlockSize) * kKvFp8TokBytes;
        for (int hg = 0; hg < heads_local; hg += 8) {
            uint16_t* q_grp = static_cast<uint16_t*>(sc.q_full_buf) +
                              static_cast<size_t>(hg) * kHeadDim;
            // Insert KV on first head-group only (KV is MQA shared across heads)
            sybila_mla_qrope_swa_insert(
                q_grp, (hg == 0) ? sc.kv_lora_buf : nullptr,
                (hg == 0) ? P.swa_kv[static_cast<size_t>(l)] : nullptr,
                ar.step_kv_slots, ar.step_positions, W.cos_sin_swa,
                T, kSwaBlockSize, swa_blk_stride, kRopeDim, stream);
        }

        // 2d. KV-Source Layer Compression (L2/L8/L14 r=2; L20 r=1) + Indexer K insert
        const int kv_si = kv_source_index(l);
        if (kv_si >= 0 && L.has_comp) {
            const int comp_bs = L.comp.is_r2 ? kCompR2BlockSize : kCompR1BlockSize;
            const int64_t comp_stride0 = static_cast<int64_t>(comp_bs) * kKvFp8TokBytes;
            if (L.comp.is_r2) {
                if (L.comp.wkv && L.comp.wgate) {
                    if (T <= 16) {
                        sybila_gemm_bf16_small_m(sc.kv_lora_buf, L.comp.wkv,   sc.comp_kv_score, T, 512, 512, 1, 1, stream);
                        sybila_gemm_bf16_small_m(sc.kv_lora_buf, L.comp.wgate, sc.comp_kv_score + static_cast<size_t>(T) * 512, T, 512, 512, 1, 1, stream);
                    } else {
                        ctx.rocblas[rank].gemm_bf16_nt(sc.kv_lora_buf, L.comp.wkv,   sc.comp_kv_score, T, 512, 512, true);
                        ctx.rocblas[rank].gemm_bf16_nt(sc.kv_lora_buf, L.comp.wgate, sc.comp_kv_score + static_cast<size_t>(T) * 512, T, 512, 512, true);
                    }
                }
                sybila_mla_compressor_r2_pool_kv_insert(
                    sc.comp_kv_score, L.comp.norm, ar.step_tok_req_slot, ar.step_positions,
                    P.r2_tail_kv[static_cast<size_t>(kv_si)], P.r2_tail_score[static_cast<size_t>(kv_si)],
                    sc.comp_latent, sc.comp_pos, sc.comp_slots,
                    P.block_table, P.comp_kv[static_cast<size_t>(kv_si)], W.cos_sin_comp,
                    P.max_blocks_per_req, comp_stride0, kRopeDim, comp_bs, T,
                    /*save_all_even=*/(args.prefill_mode == 0 ? 1 : 0), kRmsEps, stream);
            } else {
                sybila_mla_l20_comp_norm_kv_insert(
                    sc.kv_lora_buf, L.comp.norm, ar.step_positions, ar.step_tok_req_slot,
                    P.block_table, sc.comp_latent, sc.comp_slots,
                    P.comp_kv[static_cast<size_t>(kv_si)], W.cos_sin_comp,
                    P.max_blocks_per_req, comp_stride0, kRopeDim, comp_bs, T, kRmsEps, stream);
            }

            const int idx_si = idx_source_index(l);
            if (idx_si >= 0 && L.has_idx && L.idx.wk && L.idx.k_norm) {
                sybila_mla_idx_wk_norm_rope_store(
                    sc.comp_latent, L.idx.wk, L.idx.k_norm,
                    L.comp.is_r2 ? sc.comp_pos : ar.step_positions,
                    sc.comp_slots, W.cos_sin_comp,
                    P.idx_kv_val[static_cast<size_t>(idx_si)],
                    P.idx_kv_sc[static_cast<size_t>(idx_si)],
                    T, comp_bs, static_cast<int64_t>(comp_bs) * kIdxHeadDim,
                    comp_bs, kRopeDim, kRmsEps, stream);
            }
        }

        // 2e. Index-Source TopK-512 Selection (using audited max_end CTA-max indexer!)
        const int idx_si = idx_source_index(l);
        if (idx_si >= 0 && L.has_idx) {
            const int comp_bs = (idx_si < kNumR2Sources) ? kCompR2BlockSize : kCompR1BlockSize;
            const int ratio   = (idx_si < kNumR2Sources) ? 2 : 1;
            if (T <= 16) {
                sybila_gemm_bf16_small_m(sc.q_lora_buf, L.idx.wq_b,         sc.idx_q_bf16, T, kIdxHeads * kIdxHeadDim, kQLoraRank, 0, 1, stream);
                sybila_gemm_bf16_small_m(sc.x_norm,     L.idx.weights_proj, sc.idx_w_in,   T, kIdxHeads, kHiddenSize, 1, 1, stream);
            } else {
                ctx.rocblas[rank].gemm_bf16_nt(sc.q_lora_buf, L.idx.wq_b,         sc.idx_q_bf16, T, kIdxHeads * kIdxHeadDim, kQLoraRank, false);
                ctx.rocblas[rank].gemm_bf16_nt(sc.x_norm,     L.idx.weights_proj, sc.idx_w_in,   T, kIdxHeads, kHiddenSize, true);
            }
            sybila_mla_idx_q_rope_quant(
                sc.idx_q_bf16, sc.idx_w_in, ar.step_positions, W.cos_sin_comp,
                sc.idx_q_fp8, sc.idx_w_out, sc.comp_row_lens, ratio, T, kRopeDim, stream);

            const int comp_max_len = std::max(1, (args.max_ctx_len + ratio - 1) / ratio);
            if (comp_max_len <= kSparseTopK) {
                sybila_mla_dense_topk_pack(
                    sc.topk_ragged, sc.topk_indptr, sc.topk_lens,
                    ar.step_positions, nullptr, ar.step_tok_req_slot, P.block_table,
                    P.max_blocks_per_req, comp_bs, ratio, T, kSparseTopK, stream);
            } else {
                const int eff_nn = (args.qlen_uniform > 0) ? args.qlen_uniform : T;
                const int64_t row_stride = static_cast<int64_t>(align_up(static_cast<size_t>(comp_max_len), 16));
                const int max_rows_fit = static_cast<int>(ar.indexer_scratch_bytes /
                                         (static_cast<size_t>(row_stride) * sizeof(float)));
                if (max_rows_fit >= T) {
                    auto* idx_logits = static_cast<float*>(ar.indexer_scratch);
                    sybila_mla_decode_indexer_logits(
                        sc.idx_q_fp8, P.idx_kv_val[static_cast<size_t>(idx_si)],
                        P.idx_kv_sc[static_cast<size_t>(idx_si)], sc.idx_w_out,
                        sc.comp_row_lens, P.block_table, idx_logits, sc.oob_flag,
                        static_cast<int64_t>(eff_nn) * kIdxHeads * kIdxHeadDim,
                        static_cast<int64_t>(kIdxHeads) * kIdxHeadDim,
                        kIdxHeadDim,
                        static_cast<int64_t>(comp_bs) * kIdxHeadDim,
                        comp_bs, P.max_blocks_per_req, row_stride,
                        T, eff_nn, comp_bs, P.max_blocks_per_req, comp_max_len,
                        P.max_blocks, /*ctx_per_row=*/1, stream);
                    sybila_mla_topk_512_decode_and_pack(
                        idx_logits, sc.comp_row_lens, nullptr, ar.step_tok_req_slot,
                        P.block_table, sc.topk_ragged, sc.topk_indptr, sc.topk_lens,
                        row_stride, P.max_blocks_per_req, comp_bs, T, 1, stream);
                } else {
                    sybila_mla_dense_topk_pack(
                        sc.topk_ragged, sc.topk_indptr, sc.topk_lens,
                        ar.step_positions, nullptr, ar.step_tok_req_slot, P.block_table,
                        P.max_blocks_per_req, comp_bs, ratio, T, kSparseTopK, stream);
                }
            }
        }

        // 2f. MLA Sparse Attention Decode (SWA + optional compressed KV, audited num_splits==1 WAR fix!)
        // On PP=4/8, layers consuming a KV/Idx source from an earlier stage read directly over UVA P2P!
        const int c_kv_si  = consumer_kv_src(l);
        const int c_idx_si = consumer_idx_src(l);
        const bool has_extra = (c_kv_si >= 0);
        const int extra_bs = (has_extra && c_kv_si < kNumR2Sources) ? kCompR2BlockSize : kCompR1BlockSize;
        const int num_splits = (T <= 2 && has_extra) ? 8 : ((T <= 16 && has_extra) ? 4 : 1);

        const int owner_kv_rank = (has_extra && pp > 1)
            ? ctx.global_rank(stage_of_dsv41_layer(kKvSourceLayers[c_kv_si], pp), tp_rank)
            : rank;
        const int owner_idx_rank = (c_idx_si >= 0 && pp > 1)
            ? ctx.global_rank(stage_of_dsv41_layer(kIdxSourceLayers[c_idx_si], pp), tp_rank)
            : rank;
        const auto& owner_kv_pool = pools_[static_cast<size_t>(owner_kv_rank)];
        const auto& owner_idx_sc  = scratch_[static_cast<size_t>(owner_idx_rank)];

        // Pack SWA ragged indices for this layer's SWA window
        sybila_mla_dense_topk_pack(
            sc.swa_ragged, sc.swa_indptr, sc.topk_lens,
            ar.step_positions, nullptr, ar.step_tok_req_slot, P.block_table,
            P.max_blocks_per_req, kSwaBlockSize, /*ratio=*/1, T, kSwaWindow, stream);

        for (int hg = 0; hg < heads_local; hg += 8) {
            const uint16_t* q_grp = static_cast<const uint16_t*>(sc.q_full_buf) + static_cast<size_t>(hg) * kHeadDim;
            uint16_t*       o_grp = static_cast<uint16_t*>(sc.attn_out_buf) + static_cast<size_t>(hg) * kHeadDim;
            sybila_mla_sparse_attn_decode(
                q_grp,
                P.swa_kv[static_cast<size_t>(l)], sc.swa_ragged, sc.swa_indptr,
                has_extra ? owner_kv_pool.comp_kv[static_cast<size_t>(c_kv_si)] : nullptr,
                has_extra ? owner_idx_sc.topk_ragged : nullptr,
                has_extra ? owner_idx_sc.topk_indptr : nullptr,
                L.attn_sink ? (L.attn_sink + hg) : nullptr,
                ar.step_positions, W.cos_sin_swa,
                sc.attn_part_m, sc.attn_part_l, sc.attn_part_acc,
                (num_splits >= 2) ? sc.attn_done : nullptr,
                o_grp,
                static_cast<int64_t>(heads_local) * kHeadDim, kHeadDim,
                swa_blk_stride,
                has_extra ? static_cast<int64_t>(extra_bs) * kKvFp8TokBytes : 0,
                static_cast<int64_t>(heads_local) * kHeadDim, kHeadDim,
                kRopeDim, T,
                P.max_reqs * P.swa_ring_blocks * kSwaBlockSize,
                has_extra ? (owner_kv_pool.max_blocks * extra_bs) : 0,
                kSwaBlockSize, extra_bs, kAttnScale, num_splits,
                has_extra ? 1 : 0, L.attn_sink ? 1 : 0, /*fuse_inv_rope=*/1, stream);
        }

        // 2g. MLA Output Projection (wo_a -> wo_b) + Fused xGMI AR + mHC Combine + FFN RMSNorm
        run_mxfp8_linear(ctx, rank, sc.attn_out_buf, L.wo_a, sc.o_lora_buf, T, stream);
        run_mxfp8_linear(ctx, rank, sc.o_lora_buf,   L.wo_b, sc.x_sub_out,  T, stream);
        timer.mark(StageTag::Attn);

        // Compute FFN mHC Sinkhorn coefficients right before FFN combine
        sybila_xgmi_ar_mhc_combine_norm(
            xp, sc.x_sub_out, /*in_is_f32=*/0, nullptr,
            res_cur, sc.mhc_post_mix, sc.mhc_comb_mix, sc.mhc_pre_mix, L.ffn_norm,
            res_nxt, sc.x_norm, nullptr, 0,
            T, kHiddenSize, kRmsEps, sq, stream);
        std::swap(res_cur, res_nxt);
        timer.mark(StageTag::MhcAr);

        if (L.hc_ffn.fn != nullptr && L.hc_ffn.base != nullptr && L.hc_ffn.scale != nullptr) {
            sybila_mhc_prenorm_sinkhorn(
                res_cur, L.hc_ffn.fn, L.hc_ffn.scale, L.hc_ffn.base,
                sc.mhc_partial, sc.mhc_done_cnt,
                sc.mhc_pre_mix, sc.mhc_post_mix, sc.mhc_comb_mix,
                T, kMhcTotalDim, /*g_sp=*/4, kRmsEps, 1.0e-6f, 1.0e-6f, 2.0f, 4, stream);
        }

        // 2h. Shared Expert (MXFP8 + MANDATORY swiglu_limit = 10.0f!)
        run_mxfp8_linear(ctx, rank, sc.x_norm, L.sh_w13, sc.sh_gate_up, T, stream);
        sybila_swiglu_bf16(sc.sh_gate_up, sc.sh_act, T, sh_inter_l, kSwigluLimit, stream);
        run_mxfp8_linear(ctx, rank, sc.sh_act, L.sh_w2, sc.sh_out, T, stream);

        // 2i. 384-Expert MXFP4 Routed MoE (SQRTSOFTPLUS_BIAS, routed_scale=1.5, swiglu_limit=10.0f!)
        sybila_moe_router_topk(
            sc.x_norm, L.router_w, L.router_bias,
            sc.moe_topk_ids, sc.moe_topk_w,
            T, kHiddenSize, kNumExperts, kTopKExperts,
            SYBILA_ROUTER_SQRTSOFTPLUS_BIAS, /*norm_topk_prob=*/1, kRoutedScale, stream);

        if (T <= 64) {
            sybila_moe_mxfp4_w1(
                sc.x_norm, L.w13_fp4, L.w13_scale, sc.moe_topk_ids, sc.moe_inter_bf16,
                T, kHiddenSize, moe_inter_l, kTopKExperts,
                SYBILA_MOE_ACT_SWIGLU_CLAMPED, kSwigluLimit, stream);
            sybila_moe_mxfp4_w2_reduce(
                sc.moe_inter_bf16, L.w2_fp4, L.w2_scale, sc.moe_topk_ids, sc.moe_topk_w,
                sc.moe_out_f32, T, kHiddenSize, moe_inter_l, kTopKExperts, stream);
        } else {
            sybila_moe_plan_groups(
                sc.moe_topk_ids, T, kTopKExperts, kNumExperts,
                sc.moe_exp_counts, sc.moe_exp_offs, sc.moe_sorted,
                sc.moe_tile_eid, sc.moe_tile_st, sc.moe_tile_cnt,
                sc.moe_num_tiles, /*tile_m=*/32, stream);
            const int max_tiles = std::min(sc.moe_max_tiles, (T * kTopKExperts + 31) / 32 + kNumExperts);
            sybila_moe_mxfp4_grouped_w1(
                sc.x_norm, L.w13_fp4, L.w13_scale, sc.moe_sorted,
                sc.moe_tile_eid, sc.moe_tile_st, sc.moe_tile_cnt, sc.moe_num_tiles, max_tiles,
                sc.moe_inter_bf16, kHiddenSize, moe_inter_l, kTopKExperts,
                SYBILA_MOE_ACT_SWIGLU_CLAMPED, kSwigluLimit, stream);
            (void)hipMemsetAsync(sc.moe_out_f32, 0, static_cast<size_t>(T) * kHiddenSize * sizeof(float), stream);
            sybila_moe_mxfp4_grouped_w2_reduce(
                sc.moe_inter_bf16, L.w2_fp4, L.w2_scale, sc.moe_sorted, sc.moe_topk_w,
                sc.moe_tile_eid, sc.moe_tile_st, sc.moe_tile_cnt, sc.moe_num_tiles, max_tiles,
                sc.moe_out_f32, kHiddenSize, moe_inter_l, kTopKExperts, stream);
        }
        timer.mark(StageTag::Moe);

        // 2j. Fused xGMI AR (MoE + Shared Expert) + mHC Post + Optional Aux Capture + Next Attn Norm
        const int aux_slot = aux_capture_slot(l);
        const void* next_norm = nullptr;
        if (!is_stage_tail) {
            next_norm = W.layers[static_cast<size_t>(l + 1)].attn_norm;
        } else if (is_last) {
            next_norm = W.final_norm_w;
        }
        // On non-final stage tail, write updated 4-stream mHC directly into pp_out!
        const bool direct_pp_out = (is_stage_tail && !is_last && pp_out != nullptr);
        void* ffn_res_dst = direct_pp_out ? pp_out : res_nxt;
        sybila_xgmi_ar_mhc_combine_norm(
            xp, sc.moe_out_f32, /*in_is_f32=*/1, sc.sh_out,
            res_cur, sc.mhc_post_mix, sc.mhc_comb_mix,
            next_norm ? sc.mhc_pre_mix : nullptr, next_norm,
            ffn_res_dst, next_norm ? sc.x_norm : nullptr,
            (aux_slot >= 0 && args.capture_h_for_spec) ? sc.aux_staging : nullptr,
            (aux_slot >= 0) ? aux_slot : 0,
            T, kHiddenSize, kRmsEps, sq, stream);
        if (direct_pp_out) {
            res_cur = ffn_res_dst;
        } else {
            std::swap(res_cur, res_nxt);
        }
        timer.mark(StageTag::MhcAr);
    }

    if (!is_last) {
        if (pp_out != nullptr && res_cur != pp_out) {
            (void)hipMemcpyAsync(
                pp_out, res_cur,
                static_cast<size_t>(T) * kMhcTotalDim * sizeof(uint16_t),
                hipMemcpyDeviceToDevice, stream);
        }
        // Hand off exact ffn_pre [T, 4] FP32 (T*8 BF16 raw bits) via HIPGraph-safe UVA P2P copy!
        const int dst_rank = ctx.global_rank(stage + 1, tp_rank);
        if (pools_[static_cast<size_t>(dst_rank)].pp_pre_mix_in != nullptr) {
            sybila_uva_p2p_copy_bf16(
                sc.mhc_pre_mix,
                pools_[static_cast<size_t>(dst_rank)].pp_pre_mix_in,
                static_cast<int64_t>(T) * 8LL, stream);
        }
        timer.finalize(args.prof);
        return;
    }

    // Save final hidden for DSpark / speculative verification
    if (args.capture_h_for_spec) {
        (void)hipMemcpyAsync(sc.final_h_spec, sc.x_norm,
                             static_cast<size_t>(T) * kHiddenSize * 2, hipMemcpyDeviceToDevice, stream);
    }

    // 3. LM Head (vocab-sharded across TP ranks -> fused greedy argmax or FP32 local_logits_f32)
    if (args.run_lm_head) {
        const int lm_n = (args.lm_head_num_toks > 0) ? args.lm_head_num_toks : T;
        const uint16_t* lm_x = static_cast<const uint16_t*>(sc.x_norm) +
                               static_cast<size_t>(args.lm_head_tok_offset) * kHiddenSize;
        if (args.output_full_logits) {
            sybila_lm_head_logits_f32(lm_x, W.lm_head_w, ar.local_logits_f32,
                                      lm_n, kHiddenSize, vocab_local, stream);
        } else {
            sybila_lm_head_greedy_argmax_f32(lm_x, W.lm_head_w, ar.lm_row_best,
                                             lm_n, kHiddenSize, vocab_local, vocab_start, stream);
            sybila_xgmi_argmax_reduce(xp, ar.lm_row_best, ar.pred_tokens, lm_n, sq, stream);
        }
        timer.mark(StageTag::LmHead);
    }

    timer.finalize(args.prof);
}

// ============================================================================
// DSpark 3-Layer Draft Forward Pass (forward_mtp_rank)
// ============================================================================

void Dsv41Arch::forward_mtp_rank(GpuContext& ctx, int rank, const MtpForwardArgs& args) {
    if (!dspark_loaded_ || !ctx.is_last_stage(rank) || args.num_tokens <= 0) return;

    const auto& W  = weights_[static_cast<size_t>(rank)];
    auto&       P  = pools_[static_cast<size_t>(rank)];
    auto&       sc = scratch_[static_cast<size_t>(rank)];
    auto&       ar = ctx.arena[rank];
    const auto* xp = &ctx.xgmi_peers[rank];
    uint64_t*   sq = ctx.xgmi[rank].seq_cnt;
    const hipStream_t stream = ctx.main_streams[rank];

    const int T           = args.num_tokens;
    const int tp          = std::max(1, ctx.tp_size);
    const int tp_rank     = ctx.tp_rank_of(rank);
    const int heads_local = kNumHeads / tp;
    const int sh_inter_l  = kSharedInterSize / tp;
    const int vocab_local = kVocabSize / tp;
    const int vocab_start = tp_rank * vocab_local;
    const int vocab_end   = vocab_start + vocab_local;

    // 1. Embed draft tokens + AllReduce + fuse with target hidden state (h_in_dev)
    sybila_vocab_parallel_embed_bf16(
        args.next_ids_dev, W.embed_w, sc.x_sub_out,
        T, kHiddenSize, vocab_start, vocab_end, stream);
    sybila_xgmi_allreduce(xp, sc.x_sub_out, 0, nullptr, 0, sc.x_norm, T, kHiddenSize, sq, stream);

    void* res_x = sc.residual_4h_a; // single-stream [T, 5120] BF16 for DSpark layers
    if (args.h_in_dev != nullptr) {
        sybila_residual_add_rmsnorm_bf16(
            sc.x_norm, nullptr, args.h_in_dev, W.draft_layers[0].attn_norm,
            res_x, sc.x_norm, T, kHiddenSize, kRmsEps, stream);
    } else {
        (void)hipMemcpyAsync(res_x, sc.x_norm, static_cast<size_t>(T) * kHiddenSize * 2, hipMemcpyDeviceToDevice, stream);
        if (W.draft_layers[0].attn_norm) {
            sybila_rmsnorm_bf16(res_x, W.draft_layers[0].attn_norm, sc.x_norm, T, kHiddenSize, kRmsEps, stream);
        }
    }

    // 2. 3 DSpark SWA Draft Layers (L40..42)
    const int64_t swa_blk_stride = static_cast<int64_t>(kSwaBlockSize) * kKvFp8TokBytes;
    for (int dl = 0; dl < kNumDraftLayers; ++dl) {
        const auto& D = W.draft_layers[static_cast<size_t>(dl)];
        const int swa_idx = kNumTargetLayers + dl;

        run_mxfp8_linear(ctx, rank, sc.x_norm, D.wq_a, sc.q_lora_buf, T, stream);
        if (D.q_norm) sybila_rmsnorm_bf16(sc.q_lora_buf, D.q_norm, sc.q_lora_buf, T, kQLoraRank, kRmsEps, stream);
        run_mxfp8_linear(ctx, rank, sc.q_lora_buf, D.wq_b, sc.q_full_buf, T, stream);

        run_mxfp8_linear(ctx, rank, sc.x_norm, D.wkv, sc.kv_lora_buf, T, stream);
        if (D.kv_norm) sybila_rmsnorm_bf16(sc.kv_lora_buf, D.kv_norm, sc.kv_lora_buf, T, kKvLoraRank, kRmsEps, stream);

        for (int hg = 0; hg < heads_local; hg += 8) {
            uint16_t* q_grp = static_cast<uint16_t*>(sc.q_full_buf) + static_cast<size_t>(hg) * kHeadDim;
            sybila_mla_qrope_swa_insert(
                q_grp, (hg == 0) ? sc.kv_lora_buf : nullptr,
                (hg == 0) ? P.swa_kv[static_cast<size_t>(swa_idx)] : nullptr,
                args.kv_slots_dev, args.positions_dev, W.cos_sin_swa,
                T, kSwaBlockSize, swa_blk_stride, kRopeDim, stream);
        }

        sybila_mla_dense_topk_pack(
            sc.swa_ragged, sc.swa_indptr, sc.topk_lens,
            args.positions_dev, nullptr, args.tok_req_slot_dev, P.block_table,
            P.max_blocks_per_req, kSwaBlockSize, /*ratio=*/1, T, kSwaWindow, stream);

        for (int hg = 0; hg < heads_local; hg += 8) {
            const uint16_t* q_grp = static_cast<const uint16_t*>(sc.q_full_buf) + static_cast<size_t>(hg) * kHeadDim;
            uint16_t*       o_grp = static_cast<uint16_t*>(sc.attn_out_buf) + static_cast<size_t>(hg) * kHeadDim;
            sybila_mla_sparse_attn_decode(
                q_grp, P.swa_kv[static_cast<size_t>(swa_idx)], sc.swa_ragged, sc.swa_indptr,
                nullptr, nullptr, nullptr, D.attn_sink ? (D.attn_sink + hg) : nullptr,
                args.positions_dev, W.cos_sin_swa,
                sc.attn_part_m, sc.attn_part_l, sc.attn_part_acc, nullptr, o_grp,
                static_cast<int64_t>(heads_local) * kHeadDim, kHeadDim,
                swa_blk_stride, 0,
                static_cast<int64_t>(heads_local) * kHeadDim, kHeadDim,
                kRopeDim, T, P.max_reqs * P.swa_ring_blocks * kSwaBlockSize, 0,
                kSwaBlockSize, 0, kAttnScale, /*num_splits=*/1,
                /*has_extra=*/0, D.attn_sink ? 1 : 0, /*fuse_inv_rope=*/1, stream);
        }

        run_mxfp8_linear(ctx, rank, sc.attn_out_buf, D.wo_a, sc.o_lora_buf, T, stream);
        run_mxfp8_linear(ctx, rank, sc.o_lora_buf,   D.wo_b, sc.x_sub_out,  T, stream);
        sybila_xgmi_allreduce(xp, sc.x_sub_out, 0, nullptr, 0, sc.x_sub_out, T, kHiddenSize, sq, stream);
        sybila_residual_add_rmsnorm_bf16(
            sc.x_sub_out, nullptr, res_x, D.ffn_norm, res_x, sc.x_norm, T, kHiddenSize, kRmsEps, stream);

        // Draft FFN with swiglu_limit = 10.0f
        run_mxfp8_linear(ctx, rank, sc.x_norm, D.ffn_w13, sc.sh_gate_up, T, stream);
        sybila_swiglu_bf16(sc.sh_gate_up, sc.sh_act, T, sh_inter_l, kSwigluLimit, stream);
        run_mxfp8_linear(ctx, rank, sc.sh_act, D.ffn_w2, sc.x_sub_out, T, stream);
        sybila_xgmi_allreduce(xp, sc.x_sub_out, 0, nullptr, 0, sc.x_sub_out, T, kHiddenSize, sq, stream);

        const void* next_norm = (dl + 1 < kNumDraftLayers) ? W.draft_layers[static_cast<size_t>(dl + 1)].attn_norm
                                                           : (W.mtp_out_norm ? W.mtp_out_norm : W.final_norm_w);
        sybila_residual_add_rmsnorm_bf16(
            sc.x_sub_out, nullptr, res_x, next_norm, res_x, sc.x_norm, T, kHiddenSize, kRmsEps, stream);
    }

    if (args.h_out_dev != nullptr) {
        (void)hipMemcpyAsync(args.h_out_dev, res_x,
                             static_cast<size_t>(T) * kHiddenSize * 2, hipMemcpyDeviceToDevice, stream);
    }

    // 3. Draft LM Head (with explicit select_nacc_rows support for BOTH greedy & stochastic MTP!)
    const void* head_w = (markov_loaded_ && W.markov_head != nullptr) ? W.markov_head : W.lm_head_w;
    const void* lm_in  = sc.x_norm;
    int lm_rows        = T;
    if (args.select_nacc_rows && !args.is_prefill && args.num_reqs > 0) {
        sybila_gather_selected_rows_bf16(
            sc.x_norm, ar.num_accepted, sc.x_sub_out,
            args.num_reqs, args.select_mtp_k, kHiddenSize, stream);
        lm_in   = sc.x_sub_out;
        lm_rows = args.num_reqs;
    }

    if (args.output_full_logits) {
        sybila_lm_head_logits_f32(lm_in, head_w, ar.local_logits_f32, lm_rows, kHiddenSize, vocab_local, stream);
    } else if (args.preds_out_dev != nullptr) {
        sybila_lm_head_greedy_argmax_f32(lm_in, head_w, ar.lm_row_best,
                                         lm_rows, kHiddenSize, vocab_local, vocab_start, stream);
        sybila_xgmi_argmax_reduce(xp, ar.lm_row_best, args.preds_out_dev, lm_rows, sq, stream);
    }
}

// ============================================================================
// Recurrent State, PrefixCache & /dev/shm ARC Offload Slices
// ============================================================================

void Dsv41Arch::reset_req_recurrent_state_rank(GpuContext& ctx, int rank, int req_slot,
                                               hipStream_t stream) {
    auto& P = pools_[static_cast<size_t>(rank)];
    if (req_slot < 0 || req_slot >= P.max_reqs) return;

    const size_t r2_req_bytes = static_cast<size_t>(kTailRingSlots) * kKvLoraRank * sizeof(float);
    for (int s = 0; s < kNumR2Sources; ++s) {
        if (P.r2_tail_kv[static_cast<size_t>(s)]) {
            (void)hipMemsetAsync(P.r2_tail_kv[static_cast<size_t>(s)] +
                                     static_cast<size_t>(req_slot) * kTailRingSlots * kKvLoraRank,
                                 0, r2_req_bytes, stream);
        }
        if (P.r2_tail_score[static_cast<size_t>(s)]) {
            (void)hipMemsetAsync(P.r2_tail_score[static_cast<size_t>(s)] +
                                     static_cast<size_t>(req_slot) * kTailRingSlots * kKvLoraRank,
                                 0, r2_req_bytes, stream);
        }
    }
    if (rank == ctx.first_stage_root()) {
        engram_host_.reset_request(req_slot);
    }
}

void Dsv41Arch::copy_kv_block_rank(GpuContext&, int rank,
                                   int32_t src_phys_block, int32_t dst_phys_block,
                                   hipStream_t stream) {
    auto& P = pools_[static_cast<size_t>(rank)];
    if (src_phys_block < 0 || dst_phys_block < 0 ||
        src_phys_block >= P.max_blocks || dst_phys_block >= P.max_blocks) return;

    for (int s = 0; s < kNumKvSources; ++s) {
        if (!P.comp_kv[static_cast<size_t>(s)]) continue;
        const size_t bs = static_cast<size_t>((s < kNumR2Sources) ? kCompR2BlockSize : kCompR1BlockSize);
        const size_t blk_bytes = bs * kKvFp8TokBytes;
        (void)hipMemcpyAsync(P.comp_kv[static_cast<size_t>(s)] + static_cast<size_t>(dst_phys_block) * blk_bytes,
                             P.comp_kv[static_cast<size_t>(s)] + static_cast<size_t>(src_phys_block) * blk_bytes,
                             blk_bytes, hipMemcpyDeviceToDevice, stream);
    }
    for (int s = 0; s < kNumIdxSources; ++s) {
        const size_t bs = static_cast<size_t>((s < kNumR2Sources) ? kCompR2BlockSize : kCompR1BlockSize);
        const size_t v_bytes = bs * kIdxHeadDim;
        const size_t s_bytes = bs * sizeof(float);
        if (P.idx_kv_val[static_cast<size_t>(s)]) {
            (void)hipMemcpyAsync(P.idx_kv_val[static_cast<size_t>(s)] + static_cast<size_t>(dst_phys_block) * v_bytes,
                                 P.idx_kv_val[static_cast<size_t>(s)] + static_cast<size_t>(src_phys_block) * v_bytes,
                                 v_bytes, hipMemcpyDeviceToDevice, stream);
        }
        if (P.idx_kv_sc[static_cast<size_t>(s)]) {
            (void)hipMemcpyAsync(P.idx_kv_sc[static_cast<size_t>(s)] + static_cast<size_t>(dst_phys_block) * bs,
                                 P.idx_kv_sc[static_cast<size_t>(s)] + static_cast<size_t>(src_phys_block) * bs,
                                 s_bytes, hipMemcpyDeviceToDevice, stream);
        }
    }
}

void Dsv41Arch::snapshot_prefix_slot_rank(GpuContext& ctx, int rank,
                                          int req_slot, int pc_slot,
                                          int32_t boundary_src_block,
                                          int32_t boundary_dst_block,
                                          int /*boundary_pos*/,
                                          hipStream_t stream) {
    auto& P = pools_[static_cast<size_t>(rank)];
    if (boundary_src_block >= 0 && boundary_dst_block >= 0) {
        copy_kv_block_rank(ctx, rank, boundary_src_block, boundary_dst_block, stream);
    }
    if (pc_slot < 0 || pc_slot >= P.prefix_cache_slots || !P.pc_r2_tail_kv || !P.pc_r2_tail_score) return;

    const size_t r2_elems = static_cast<size_t>(kTailRingSlots) * kKvLoraRank;
    for (int s = 0; s < kNumR2Sources; ++s) {
        const size_t dst_off = (static_cast<size_t>(pc_slot) * kNumR2Sources + static_cast<size_t>(s)) * r2_elems;
        const size_t src_off = static_cast<size_t>(req_slot) * r2_elems;
        if (P.r2_tail_kv[static_cast<size_t>(s)]) {
            (void)hipMemcpyAsync(P.pc_r2_tail_kv + dst_off, P.r2_tail_kv[static_cast<size_t>(s)] + src_off,
                                 r2_elems * sizeof(float), hipMemcpyDeviceToDevice, stream);
        }
        if (P.r2_tail_score[static_cast<size_t>(s)]) {
            (void)hipMemcpyAsync(P.pc_r2_tail_score + dst_off, P.r2_tail_score[static_cast<size_t>(s)] + src_off,
                                 r2_elems * sizeof(float), hipMemcpyDeviceToDevice, stream);
        }
    }
}

void Dsv41Arch::restore_prefix_slot_rank(GpuContext& ctx, int rank,
                                         int pc_slot, int req_slot,
                                         int32_t boundary_src_block,
                                         int32_t boundary_dst_block,
                                         hipStream_t stream) {
    auto& P = pools_[static_cast<size_t>(rank)];
    if (boundary_src_block >= 0 && boundary_dst_block >= 0) {
        copy_kv_block_rank(ctx, rank, boundary_src_block, boundary_dst_block, stream);
    }
    if (pc_slot < 0 || pc_slot >= P.prefix_cache_slots || !P.pc_r2_tail_kv || !P.pc_r2_tail_score) return;

    const size_t r2_elems = static_cast<size_t>(kTailRingSlots) * kKvLoraRank;
    for (int s = 0; s < kNumR2Sources; ++s) {
        const size_t src_off = (static_cast<size_t>(pc_slot) * kNumR2Sources + static_cast<size_t>(s)) * r2_elems;
        const size_t dst_off = static_cast<size_t>(req_slot) * r2_elems;
        if (P.r2_tail_kv[static_cast<size_t>(s)]) {
            (void)hipMemcpyAsync(P.r2_tail_kv[static_cast<size_t>(s)] + dst_off, P.pc_r2_tail_kv + src_off,
                                 r2_elems * sizeof(float), hipMemcpyDeviceToDevice, stream);
        }
        if (P.r2_tail_score[static_cast<size_t>(s)]) {
            (void)hipMemcpyAsync(P.r2_tail_score[static_cast<size_t>(s)] + dst_off, P.pc_r2_tail_score + src_off,
                                 r2_elems * sizeof(float), hipMemcpyDeviceToDevice, stream);
        }
    }
}

void Dsv41Arch::get_block_offload_slices(int rank,
                                         int32_t phys_block,
                                         std::vector<void*>& ptrs,
                                         std::vector<size_t>& sizes) const {
    ptrs.clear();
    sizes.clear();
    const auto& P = pools_[static_cast<size_t>(rank)];
    if (phys_block < 0 || phys_block >= P.max_blocks) return;

    ptrs.reserve(kNumKvSources + 2 * kNumIdxSources);
    sizes.reserve(kNumKvSources + 2 * kNumIdxSources);

    for (int s = 0; s < kNumKvSources; ++s) {
        if (!P.comp_kv[static_cast<size_t>(s)]) continue;
        const size_t bs = static_cast<size_t>((s < kNumR2Sources) ? kCompR2BlockSize : kCompR1BlockSize);
        const size_t blk_bytes = bs * kKvFp8TokBytes;
        ptrs.push_back(P.comp_kv[static_cast<size_t>(s)] + static_cast<size_t>(phys_block) * blk_bytes);
        sizes.push_back(blk_bytes);
    }
    for (int s = 0; s < kNumIdxSources; ++s) {
        const size_t bs = static_cast<size_t>((s < kNumR2Sources) ? kCompR2BlockSize : kCompR1BlockSize);
        const size_t v_bytes = bs * kIdxHeadDim;
        const size_t s_bytes = bs * sizeof(float);
        if (P.idx_kv_val[static_cast<size_t>(s)]) {
            ptrs.push_back(P.idx_kv_val[static_cast<size_t>(s)] + static_cast<size_t>(phys_block) * v_bytes);
            sizes.push_back(v_bytes);
        }
        if (P.idx_kv_sc[static_cast<size_t>(s)]) {
            ptrs.push_back(P.idx_kv_sc[static_cast<size_t>(s)] + static_cast<size_t>(phys_block) * bs);
            sizes.push_back(s_bytes);
        }
    }
}

} // namespace sybila
