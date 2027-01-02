// sybila_core Pluggable Architecture Backend: DeepSeek-V4.1-Flash (Dsv41Arch)
// Target: AMD Instinct MI250 (gfx90a) + Multi-Arch (generic / cdna / chip), TP1/2/4/8 & Hybrid PP x TP.
//
// Verified Architecture & Fixes:
//   - Exact 40 Target layers + 3 DSpark parallel draft layers + Rank-256 Markov head
//   - Exact YaRN compressed RoPE (theta=160000, factor=16) on L2..39; base 10000 on L0..1 & DSpark
//   - Exact grouped wo_a (8 x [1024, 4096] MXFP8) + wo_b ([5120, 8192] MXFP8) for TP1/2/4/8
//   - Exact MXFP8 indexer.wq_b [4096, 1280], engram.wkv (5x640 strided slices), mtp.0.main_proj [5120, 15360]
//   - Exact 4 KV/Index-K sources {2,8,14,20} (L24..36 share L20 idx_kv!) + batch_bt gather for arbitrary req_slots
//   - Zero-copy mmap FP8+UE8M0 EngramHost (0 GiB extra RAM, <1 ms load) + HIPGraph-safe host pre-staging!
//   - Exact 20-iter Sinkhorn mHC + Engram post-only seam + aux capture (L36->37, L37->38, L38->39)
//   - WAR-safe Hybrid PP x TP handoff packing (residual_4h | ffn_pre | topk_ragged | topk_indptr)
//   - Clamped SwiGLU (swiglu_limit = 10.0f) on shared & routed MXFP4 experts (384 target / 128 draft)

#include "models/dsv41/dsv41_arch.hpp"
#include "models/common/gemm_moe_helpers.hpp"
#include "models/common/hip_mem.hpp"
#include "models/common/kv_block_ops.hpp"
#include "models/common/stage_timer.hpp"
#include "sybila/detail/dtype_conv.hpp"
#include "sybila/lora.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <new>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

#ifdef __linux__
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace sybila {

namespace {

using models_common::hip_free_ptr;
using models_common::StageTag;
using models_common::TrackedWeightBuf;
using RankStageTimer = models_common::RankStageTimer<320>;

inline int dsv41_cached_cu_count() noexcept {
    static std::atomic<int> cached{0};
    int cu = cached.load(std::memory_order_relaxed);
    if (cu <= 0) {
        int dev = 0;
        (void)hipGetDevice(&dev);
        int attr = 0;
        if (hipDeviceGetAttribute(&attr, hipDeviceAttributeMultiprocessorCount, dev) == hipSuccess && attr > 0) {
            cu = attr;
        } else {
            cu = 104;
        }
        cached.store(cu, std::memory_order_relaxed);
    }
    return cu;
}

inline int dsv41_max_attn_splits() noexcept {
    // MI250 (104 CU) -> 20, MI350X (256 CU) -> 51, MI300X (304 CU) -> 60
    return std::clamp(dsv41_cached_cu_count() / 5, 20, 64);
}

inline bool dsv41_cu_overlap_disabled() noexcept {
    static const bool disabled = []() {
        const char* v = std::getenv("SYBILA_DISABLE_CU_OVERLAP");
        return (v != nullptr && v[0] == '1');
    }();
    return disabled;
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

inline void convert_to_bf16_cpu(const uint8_t* src, DType dt, uint16_t* dst, size_t n) noexcept {
    convert_raw_to_bf16_cpu(src, dt, dst, n);
}

inline void convert_to_f32_cpu(const uint8_t* src, DType dt, float* dst, size_t n) noexcept {
    convert_raw_to_f32_cpu(src, dt, dst, n);
}

inline void* gpu_alloc(size_t bytes, bool zero, int rank, const char* tag) noexcept {
    return models_common::gpu_alloc(bytes, zero, rank, "dsv41", tag);
}

inline void* gpu_alloc_fg(size_t bytes, bool zero, int rank, const char* tag) noexcept {
    return models_common::gpu_alloc_fg(bytes, zero, rank, "dsv41", tag);
}

// Exact DeepSeek-V4.1 RoPE tables (matching dsv41_native/src/runtime/gpu_context.cpp:749-775)
void build_dsv41_rope_tables(int max_pos,
                             const Dsv41Params& dcfg,
                             std::vector<float>& out_swa,
                             std::vector<float>& out_comp) {
    constexpr int kRopeDim  = Dsv41Arch::kRopeDim; // 64
    constexpr int kHalf     = kRopeDim / 2;        // 32
    constexpr double kPi    = 3.14159265358979323846;

    const double base_swa    = Dsv41Arch::kSwaRopeTheta;
    const double base_comp   = (dcfg.compress_rope_theta > 0.0f)
        ? static_cast<double>(dcfg.compress_rope_theta) : Dsv41Arch::kCompRopeTheta;
    const double orig_len    = static_cast<double>(dcfg.yarn_orig_max_pos);
    const double yarn_factor = static_cast<double>(dcfg.yarn_factor);
    const double beta_fast   = static_cast<double>(dcfg.yarn_beta_fast);
    const double beta_slow   = static_cast<double>(dcfg.yarn_beta_slow);

    auto corrected_dim = [&](double rotations) -> double {
        return static_cast<double>(kRopeDim) *
               std::log(orig_len / (rotations * 2.0 * kPi)) /
               (2.0 * std::log(base_comp));
    };
    const double yarn_low   = std::max(std::floor(corrected_dim(beta_fast)), 0.0);
    const double yarn_high  = std::min(std::ceil(corrected_dim(beta_slow)), static_cast<double>(kRopeDim - 1));
    const double yarn_denom = std::max(yarn_high - yarn_low, 1.0e-3);

    double inv_swa[kHalf];
    double inv_comp[kHalf];
    for (int i = 0; i < kHalf; ++i) {
        inv_swa[i] = 1.0 / std::pow(base_swa, (2.0 * i) / static_cast<double>(kRopeDim));
        double f_c = 1.0 / std::pow(base_comp, (2.0 * i) / static_cast<double>(kRopeDim));
        if (dcfg.yarn_orig_max_pos > 0 && yarn_factor > 1.0) {
            const double ramp   = std::clamp((static_cast<double>(i) - yarn_low) / yarn_denom, 0.0, 1.0);
            const double smooth = 1.0 - ramp;
            f_c = (f_c / yarn_factor) * (1.0 - smooth) + f_c * smooth;
        }
        inv_comp[i] = f_c;
    }

    const size_t total = static_cast<size_t>(max_pos) * static_cast<size_t>(kRopeDim);
    out_swa.resize(total);
    out_comp.resize(total);
    for (int p = 0; p < max_pos; ++p) {
        float* r_swa  = out_swa.data()  + static_cast<size_t>(p) * kRopeDim;
        float* r_comp = out_comp.data() + static_cast<size_t>(p) * kRopeDim;
        const double dp = static_cast<double>(p);
        for (int i = 0; i < kHalf; ++i) {
            const double a_s = dp * inv_swa[i];
            const double a_c = dp * inv_comp[i];
            r_swa[i]          = static_cast<float>(std::cos(a_s));
            r_swa[kHalf + i]  = static_cast<float>(std::sin(a_s));
            r_comp[i]         = static_cast<float>(std::cos(a_c));
            r_comp[kHalf + i] = static_cast<float>(std::sin(a_c));
        }
    }
}

// Miller-Rabin 64-bit exact primality test (for Engram 48-prime table layout)
uint64_t mulmod_u64(uint64_t a, uint64_t b, uint64_t m) noexcept {
#if defined(__SIZEOF_INT128__)
    return static_cast<uint64_t>((static_cast<unsigned __int128>(a) * b) % m);
#else
    uint64_t res = 0;
    a %= m;
    while (b > 0) {
        if (b & 1u) res = (res + a) % m;
        a = (a << 1u) % m;
        b >>= 1u;
    }
    return res;
#endif
}

uint64_t powmod_u64(uint64_t base, uint64_t exp, uint64_t mod) noexcept {
    uint64_t res = 1;
    base %= mod;
    while (exp > 0) {
        if (exp & 1u) res = mulmod_u64(res, base, mod);
        base = mulmod_u64(base, base, mod);
        exp >>= 1u;
    }
    return res;
}

bool is_prime_i64(int64_t n_signed) noexcept {
    if (n_signed < 2) return false;
    const uint64_t n = static_cast<uint64_t>(n_signed);
    static constexpr uint64_t kSmallPrimes[] = {2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37};
    for (uint64_t p : kSmallPrimes) {
        if (n == p) return true;
        if (n % p == 0) return false;
    }
    uint64_t d = n - 1;
    int r = 0;
    while ((d & 1u) == 0) { d >>= 1u; ++r; }
    for (uint64_t a : kSmallPrimes) {
        if (a >= n) break;
        uint64_t x = powmod_u64(a, d, n);
        if (x == 1 || x == n - 1) continue;
        bool comp = true;
        for (int i = 1; i < r; ++i) {
            x = mulmod_u64(x, x, n);
            if (x == n - 1) { comp = false; break; }
        }
        if (comp) return false;
    }
    return true;
}

// Exact OCP FP8 E4M3FN -> FP32 256-entry LUT + UE8M0 helper (for zero-copy mmap Engram gather)
struct Fp8LutInit {
    float table[256];
    Fp8LutInit() {
        for (int b = 0; b < 256; ++b) {
            const int s = (b >> 7) & 1;
            const int e = (b >> 3) & 0xF;
            const int m = b & 0x7;
            float v = 0.0f;
            if (e == 15 && m == 7) {
                const uint32_t nan_bits = 0x7FC00000u;
                std::memcpy(&v, &nan_bits, 4);
            } else if (e == 0) {
                v = std::ldexp(static_cast<float>(m), -9);
                if (s) v = -v;
            } else {
                v = std::ldexp(1.0f + static_cast<float>(m) * 0.125f, e - 7);
                if (s) v = -v;
            }
            table[b] = v;
        }
    }
};
const Fp8LutInit kFp8Lut;

inline float e8m0_to_f32_cpu(uint8_t sb) noexcept {
    const uint32_t bits = (sb == 0u) ? 0x00400000u
                        : (sb == 255u) ? 0x7FC00000u
                        : (static_cast<uint32_t>(sb) << 23);
    float f = 0.0f;
    std::memcpy(&f, &bits, 4);
    return f;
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

// Temporary RAII mmap of all safetensors shards during load_weights() for fast parallel slice memcpy!
struct ShardMmapPool {
    struct Entry {
        void*  base = nullptr;
        size_t size = 0;
    };
    std::vector<Entry> maps;

    void open(const SafetensorsIndex& ckpt) {
        maps.resize(ckpt.num_shards());
#ifdef __linux__
        for (size_t i = 0; i < ckpt.num_shards(); ++i) {
            const SafetensorShard* sh = ckpt.shard(static_cast<int>(i));
            if (!sh || sh->fd < 0 || sh->file_size == 0) continue;
            // Skip giant >32 GiB Engram shards here (mapped lazily by EngramHost::MmapSlice)
            if (sh->file_size > (32ULL << 30)) continue;
            void* p = ::mmap(nullptr, static_cast<size_t>(sh->file_size), PROT_READ, MAP_SHARED, sh->fd, 0);
            if (p != MAP_FAILED) {
                maps[i].base = p;
                maps[i].size = static_cast<size_t>(sh->file_size);
            }
        }
#else
        (void)ckpt;
#endif
    }

    ~ShardMmapPool() {
#ifdef __linux__
        for (auto& m : maps) {
            if (m.base != nullptr && m.size > 0) {
                ::munmap(m.base, m.size);
                m.base = nullptr;
                m.size = 0;
            }
        }
#endif
    }

    const uint8_t* ptr_for(const SafetensorEntry* e, uint64_t rel_off, uint64_t bytes) const noexcept {
        if (!e || e->shard_idx < 0 || static_cast<size_t>(e->shard_idx) >= maps.size()) return nullptr;
        const auto& m = maps[static_cast<size_t>(e->shard_idx)];
        if (!m.base) return nullptr;
        if (rel_off > e->byte_size || bytes > e->byte_size - rel_off) return nullptr;
        const uint64_t foff = e->file_offset + rel_off;
        if (foff > m.size || bytes > m.size - foff) return nullptr;
        return static_cast<const uint8_t*>(m.base) + foff;
    }
};

// Zero-copy mmap helper for a single tensor slice inside a safetensors shard
bool mmap_tensor_slice(const SafetensorsIndex& ckpt,
                       const std::string& name,
                       Dsv41Arch::EngramHost::MmapSlice& out) {
    out.close();
#ifdef __linux__
    const SafetensorEntry* e = ckpt.find(name);
    if (!e || e->shape.size() != 2) return false;
    const SafetensorShard* sh = ckpt.shard(e->shard_idx);
    if (!sh || sh->path.empty() || e->byte_size == 0) return false;

    const int fd = ::open(sh->path.c_str(), O_RDONLY);
    if (fd < 0) return false;
    const long pg_raw = ::sysconf(_SC_PAGESIZE);
    const uint64_t pg = (pg_raw > 0) ? static_cast<uint64_t>(pg_raw) : 4096ULL;
    const uint64_t aligned_off = (e->file_offset / pg) * pg;
    const uint64_t delta       = e->file_offset - aligned_off;
    const uint64_t map_len     = delta + e->byte_size;

    void* p = ::mmap(nullptr, static_cast<size_t>(map_len), PROT_READ, MAP_SHARED, fd,
                     static_cast<off_t>(aligned_off));
    if (p == MAP_FAILED) {
        ::close(fd);
        return false;
    }
    // Disable Linux 128 KB sequential readahead on random 256-byte Engram hash lookups (32x less NVMe I/O!)
    (void)::madvise(p, static_cast<size_t>(map_len), MADV_RANDOM);
    out.fd        = fd;
    out.map_base  = p;
    out.map_bytes = static_cast<size_t>(map_len);
    out.data_off  = delta;
    out.rows      = e->shape[0];
    out.cols      = static_cast<int32_t>(e->shape[1]);
    return true;
#else
    (void)ckpt; (void)name;
    return false;
#endif
}

} // namespace

// ============================================================================
// Zero-Copy mmap FP8+UE8M0 EngramHost Implementation
// ============================================================================

void Dsv41Arch::EngramHost::MmapSlice::close() {
#ifdef __linux__
    if (map_base != nullptr && map_bytes > 0) {
        ::munmap(map_base, map_bytes);
    }
    if (fd >= 0) {
        ::close(fd);
    }
#endif
    fd        = -1;
    map_base  = nullptr;
    map_bytes = 0;
    data_off  = 0;
    rows      = 0;
    cols      = 0;
}

Dsv41Arch::EngramHost::~EngramHost() {
    close_all();
}

void Dsv41Arch::EngramHost::close_all() {
    std::lock_guard<std::mutex> lk(mu_);
    for (auto& tab : tables_) {
        tab.w_fp8.close();
        tab.s_e8m0.close();
        tab.rows = 0;
    }
    req_history_.clear();
    pc_history_.clear();
}

void Dsv41Arch::EngramHost::init_layout(const Dsv41Params& dcfg) {
    std::lock_guard<std::mutex> lk(mu_);
    std::unordered_set<int64_t> seen;
    seen.reserve(64);
    constexpr int64_t kEngramVocabSize = 16000000LL;

    for (int l = 0; l < kNumEngramLayers; ++l) {
        auto& tab = tables_[static_cast<size_t>(l)];
        int col = 0;
        for (int ng = 0; ng < kEngramMaxNgram - 1; ++ng) {
            int64_t cur = kEngramVocabSize - 1;
            for (int h = 0; h < kEngramHeads; ++h) {
                ++cur;
                while (!is_prime_i64(cur) || seen.count(cur) != 0) ++cur;
                seen.insert(cur);
                tab.primes[col++] = cur;
            }
        }
        int64_t acc = 0;
        for (int c = 0; c < kEngramHashCols; ++c) {
            tab.offsets[c] = acc;
            acc += tab.primes[c];
        }
        tab.rows = acc;
    }

    // Exact verified NumPy PCG64 multipliers for DeepSeek-V4.1 (layers 1 & 14, V_c=99092)
    tables_[0].mults[0] = 76632096046245LL;
    tables_[0].mults[1] = 4839876093313LL;
    tables_[0].mults[2] = 35959672319349LL;
    tables_[0].mults[3] = 73987337458391LL;

    tables_[1].mults[0] = 67716810739261LL;
    tables_[1].mults[1] = 51510806800915LL;
    tables_[1].mults[2] = 30921347202721LL;
    tables_[1].mults[3] = 82619226485591LL;

    pad_raw_id_ = dcfg.engram_pad_token_id;
    if (token_map_ready_ && pad_raw_id_ >= 0 &&
        static_cast<size_t>(pad_raw_id_) < token_map_.size()) {
        pad_compressed_id_ = token_map_[static_cast<size_t>(pad_raw_id_)];
    } else {
        pad_compressed_id_ = pad_raw_id_;
    }
}

void Dsv41Arch::EngramHost::set_token_map(const std::vector<int32_t>& token_map, int32_t pad_raw_id) {
    std::lock_guard<std::mutex> lk(mu_);
    token_map_       = token_map;
    pad_raw_id_      = pad_raw_id;
    token_map_ready_ = !token_map_.empty();
    if (token_map_ready_ && pad_raw_id_ >= 0 &&
        static_cast<size_t>(pad_raw_id_) < token_map_.size()) {
        pad_compressed_id_ = token_map_[static_cast<size_t>(pad_raw_id_)];
    } else {
        pad_compressed_id_ = pad_raw_id_;
    }
}

bool Dsv41Arch::EngramHost::load_token_map_file(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) return false;
    const std::streamsize sz = ifs.tellg();
    ifs.seekg(0, std::ios::beg);
    if (sz < 16) return false;

    uint8_t hdr[16];
    if (!ifs.read(reinterpret_cast<char*>(hdr), 16)) return false;
    auto rd_u32 = [](const uint8_t* b) -> uint32_t {
        return static_cast<uint32_t>(b[0]) | (static_cast<uint32_t>(b[1]) << 8) |
               (static_cast<uint32_t>(b[2]) << 16) | (static_cast<uint32_t>(b[3]) << 24);
    };
    if (hdr[0] == 'E' && hdr[1] == 'G' && hdr[2] == 'R' && hdr[3] == 'M') {
        const uint32_t ver        = rd_u32(hdr + 4);
        const uint32_t vocab_sz   = rd_u32(hdr + 8);
        const uint32_t comp_vocab = rd_u32(hdr + 12);
        if (ver != 1 || static_cast<std::streamsize>(16ULL + vocab_sz * 4ULL) != sz) return false;
        if (comp_vocab != 0 && comp_vocab != static_cast<uint32_t>(kEngramCompressedVocabSize)) return false;
        std::vector<int32_t> tmp(vocab_sz);
        if (!ifs.read(reinterpret_cast<char*>(tmp.data()), static_cast<std::streamsize>(vocab_sz * 4ULL))) {
            return false;
        }
        set_token_map(tmp, pad_raw_id_);
        return true;
    }
    if (sz == static_cast<std::streamsize>(kVocabSize * 4ULL)) {
        ifs.seekg(0, std::ios::beg);
        std::vector<int32_t> tmp(kVocabSize);
        if (!ifs.read(reinterpret_cast<char*>(tmp.data()), sz)) return false;
        set_token_map(tmp, pad_raw_id_);
        return true;
    }
    return false;
}

void Dsv41Arch::EngramHost::reset_request(int req_slot) {
    std::lock_guard<std::mutex> lk(mu_);
    req_history_.erase(req_slot);
}

void Dsv41Arch::EngramHost::snapshot_prefix_slot(int req_slot, int pc_slot, int boundary_pos) {
    if (req_slot < 0 || pc_slot < 0 || boundary_pos <= 0) return;
    std::lock_guard<std::mutex> lk(mu_);
    auto it = req_history_.find(req_slot);
    if (it == req_history_.end()) return;
    const auto& hist = it->second;
    const int keep = kSwaWindow + kEngramMaxNgram;
    const int start_pos = std::max(0, boundary_pos - keep);
    PcHistorySnap snap;
    snap.start_pos    = start_pos;
    snap.boundary_pos = boundary_pos;
    snap.tail.assign(static_cast<size_t>(boundary_pos - start_pos), -1);
    for (int p = start_pos; p < boundary_pos; ++p) {
        if (static_cast<size_t>(p) < hist.size()) {
            snap.tail[static_cast<size_t>(p - start_pos)] = hist[static_cast<size_t>(p)];
        }
    }
    pc_history_[pc_slot] = std::move(snap);
}

void Dsv41Arch::EngramHost::restore_prefix_slot(int pc_slot, int req_slot) {
    if (pc_slot < 0 || req_slot < 0) return;
    std::lock_guard<std::mutex> lk(mu_);
    auto it = pc_history_.find(pc_slot);
    if (it == pc_history_.end()) return;
    const auto& snap = it->second;
    auto& hist = req_history_[req_slot];
    hist.assign(static_cast<size_t>(snap.boundary_pos), -1);
    for (size_t i = 0; i < snap.tail.size(); ++i) {
        const size_t pos = static_cast<size_t>(snap.start_pos) + i;
        if (pos < hist.size()) hist[pos] = snap.tail[i];
    }
}

bool Dsv41Arch::EngramHost::ready() const {
    std::lock_guard<std::mutex> lk(mu_);
    return token_map_ready_ &&
           tables_[0].w_fp8.data() != nullptr && tables_[0].s_e8m0.data() != nullptr &&
           tables_[1].w_fp8.data() != nullptr && tables_[1].s_e8m0.data() != nullptr;
}

void Dsv41Arch::EngramHost::gather_layer_host(
    int engram_idx,
    const int32_t* tok_ids,
    const int64_t* positions,
    const int32_t* tok_req_slots,
    int num_tokens,
    uint16_t* out_bf16,
    uint8_t* out_mask
) {
    if (engram_idx < 0 || engram_idx >= kNumEngramLayers || num_tokens <= 0 || !out_bf16) return;

    std::vector<std::array<int32_t, kEngramMaxNgram>> lookbacks(static_cast<size_t>(num_tokens));
    const uint8_t* w_base = nullptr;
    const uint8_t* s_base = nullptr;
    int64_t tab_rows = 0;
    int64_t primes[kEngramHashCols];
    int64_t offsets[kEngramHashCols];
    int64_t mults[kEngramMaxNgram];
    int32_t pad_id = 2;

    {
        std::lock_guard<std::mutex> lk(mu_);
        const auto& tab = tables_[static_cast<size_t>(engram_idx)];
        w_base   = tab.w_fp8.data();
        s_base   = tab.s_e8m0.data();
        tab_rows = std::min(tab.w_fp8.rows, tab.s_e8m0.rows);
        if (!token_map_ready_ || !w_base || !s_base || tab_rows <= 0) {
            std::memset(out_bf16, 0, static_cast<size_t>(num_tokens) * kEngramLookupDim * sizeof(uint16_t));
            if (out_mask) std::memset(out_mask, 0, static_cast<size_t>(num_tokens));
            return;
        }
        std::memcpy(primes,  tab.primes,  sizeof(primes));
        std::memcpy(offsets, tab.offsets, sizeof(offsets));
        std::memcpy(mults,   tab.mults,   sizeof(mults));
        pad_id = pad_compressed_id_;

        const int vocab_sz = static_cast<int>(token_map_.size());
        for (int t = 0; t < num_tokens; ++t) {
            const int slot    = tok_req_slots ? tok_req_slots[t] : 0;
            const int64_t pos = positions ? positions[t] : static_cast<int64_t>(t);
            const int32_t tid = tok_ids ? tok_ids[t] : -1;
            const bool is_text_tok = (tid >= 0 && tid < vocab_sz && tid != kImageTokenId);
            if (out_mask) out_mask[t] = is_text_tok ? 1u : 0u;
            if (slot < 0 || pos < 0) continue;
            auto& hist = req_history_[slot];
            if (static_cast<size_t>(pos) >= hist.size()) {
                hist.resize(static_cast<size_t>(pos) + 1, -1);
            }
            hist[static_cast<size_t>(pos)] = is_text_tok ? token_map_[static_cast<size_t>(tid)] : -1;
        }
        for (int t = 0; t < num_tokens; ++t) {
            const int slot    = tok_req_slots ? tok_req_slots[t] : 0;
            const int64_t pos = positions ? positions[t] : static_cast<int64_t>(t);
            auto& lb = lookbacks[static_cast<size_t>(t)];
            if (slot < 0 || pos < 0) {
                lb.fill(-1);
                continue;
            }
            const auto& hist = req_history_[slot];
            const size_t hsz = hist.size();
            for (int shift = 0; shift < kEngramMaxNgram; ++shift) {
                const int64_t p = pos - shift;
                lb[shift] = (p >= 0 && static_cast<size_t>(p) < hsz) ? hist[static_cast<size_t>(p)] : -1;
            }
        }
    }

    auto process_range = [&](int t_begin, int t_end) {
        int64_t hash_ids[kEngramHashCols];
        for (int t = t_begin; t < t_end; ++t) {
            const auto& lb = lookbacks[static_cast<size_t>(t)];
            bool blocked = false;
            int64_t rolling = 0;
            for (int shift = 0; shift < kEngramMaxNgram; ++shift) {
                const int32_t src = lb[shift];
                if (src < 0) blocked = true;
                const int64_t v = static_cast<int64_t>(blocked ? pad_id : src);
                const int64_t prod = v * mults[shift];
                rolling = (shift == 0) ? prod : (rolling ^ prod);
                if (shift > 0) {
                    const int base_col = (shift - 1) * kEngramHeads;
                    for (int h = 0; h < kEngramHeads; ++h) {
                        const int col = base_col + h;
                        hash_ids[col] = (rolling % primes[col]) + offsets[col];
                    }
                }
            }
#if defined(__GNUC__) || defined(__clang__)
            for (int col = 0; col < kEngramHashCols; ++col) {
                const int64_t r = hash_ids[col];
                if (r >= 0 && r < tab_rows) {
                    const uint8_t* wp = w_base + static_cast<size_t>(r) * kEngramHeadDim;
                    const uint8_t* sp = s_base + static_cast<size_t>(r) * (kEngramHeadDim / 32);
                    __builtin_prefetch(sp, 0, 0);
                    __builtin_prefetch(wp, 0, 0);
                    __builtin_prefetch(wp + 64, 0, 0);
                    __builtin_prefetch(wp + 128, 0, 0);
                    __builtin_prefetch(wp + 192, 0, 0);
                }
            }
#endif
            uint16_t* tok_out = out_bf16 + static_cast<size_t>(t) * kEngramLookupDim;
            for (int col = 0; col < kEngramHashCols; ++col) {
                uint16_t* col_out = tok_out + static_cast<size_t>(col) * kEngramHeadDim;
                const int64_t r = hash_ids[col];
                if (r < 0 || r >= tab_rows) {
                    std::memset(col_out, 0, kEngramHeadDim * sizeof(uint16_t));
                    continue;
                }
                const uint8_t* wp = w_base + static_cast<size_t>(r) * kEngramHeadDim;
                const uint8_t* sp = s_base + static_cast<size_t>(r) * (kEngramHeadDim / 32);
                for (int blk = 0; blk < kEngramHeadDim / 32; ++blk) {
                    const float sc = e8m0_to_f32_cpu(sp[blk]);
                    const uint8_t* wb = wp + blk * 32;
                    uint16_t* ob = col_out + blk * 32;
                    for (int i = 0; i < 32; ++i) {
                        ob[i] = f32_to_bf16_rne_cpu(kFp8Lut.table[wb[i]] * sc);
                    }
                }
            }
        }
    };

    if (num_tokens < 2) {
        process_range(0, num_tokens);
    } else {
        const int nthreads = std::min(16, num_tokens);
        std::vector<std::thread> workers;
        workers.reserve(static_cast<size_t>(nthreads - 1));
        const int chunk = (num_tokens + nthreads - 1) / nthreads;
        for (int w = 1; w < nthreads; ++w) {
            const int b = w * chunk;
            if (b >= num_tokens) break;
            const int e = std::min(b + chunk, num_tokens);
            workers.emplace_back([&, b, e]() { process_range(b, e); });
        }
        process_range(0, std::min(chunk, num_tokens));
        for (auto& th : workers) th.join();
    }
}

// ============================================================================
// Adaptive Sliding-K v21 Controller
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
        if (cit != cost_ewma_ms_.end() && cit->second > 0.1) cost_ms = cit->second;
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
    if (it == cost_ewma_ms_.end()) cost_ewma_ms_[key] = step_ms;
    else it->second = 0.75 * it->second + 0.25 * step_ms;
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
// Dsv41Arch Capabilities & Exact VRAM / Scratch Sizing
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
    caps_.default_spec_k            = 4;
    caps_.kv_block_size             = kKvBlockSize;
    caps_.mtp_state_dim             = kHiddenSize;
    caps_.pp_act_dim                = kPpActDimBf16; // 21520 BF16 (WAR-safe residual + ffn_pre + topk)
    caps_.swa_replay_tokens         = kSwaWindow;
}

Dsv41Arch::~Dsv41Arch() = default;

size_t Dsv41Arch::kv_bytes_per_token(const EngineConfig& cfg, const ModelManifest&) const {
    // ONLY 4 KV sources & 4 Index-K caches (L2,L8,L14 r=2 @ 358 B/tok; L20 r=1 @ 716 B/tok)!
    // L24..36 read L20's idx_kv directly -> PP=1: 1,790 B/tok; PP=4 max stage: 716 B/tok!
    const int pp = std::max(1, cfg.pp_size);
    size_t max_stage_bytes = 0;
    for (int st = 0; st < pp; ++st) {
        const StageLayerRange range = layer_range_for_stage(kNumTargetLayers, pp, st);
        size_t r2 = 0, r1 = 0;
        for (int s = 0; s < kNumKvSources; ++s) {
            if (!range.contains(kKvSourceLayers[s])) continue;
            if (s < kNumR2Sources) ++r2; else ++r1;
        }
        const size_t tot = r2 * ((kKvFp8TokBytes + 132ULL) / 2ULL) + r1 * (kKvFp8TokBytes + 132ULL);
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

    // Exact per-layer MXFP4 routed experts: 384 * (2*2304*(2560+160) + 5120*(1152+72)) = 7.2194 GB total
    const size_t moe_per_layer_b =
        (static_cast<size_t>(kNumExperts) *
         (2ULL * kMoeInterSize * (kHiddenSize / 2 + kHiddenSize / 32) +
          static_cast<size_t>(kHiddenSize) * (kMoeInterSize / 2 + kMoeInterSize / 32))) /
        static_cast<size_t>(tp);
    // Dense MXFP8 + BF16 + mHC per layer
    const size_t dense_per_layer_b =
        (160ULL * 1024ULL * 1024ULL) / static_cast<size_t>(tp) + (40ULL * 1024ULL * 1024ULL);
    const size_t per_layer_b = moe_per_layer_b + dense_per_layer_b;

    const size_t embed_lm_b = (static_cast<size_t>(kVocabSize) * kHiddenSize * 2ULL) / static_cast<size_t>(tp);
    // 3 DSpark layers x 128 experts == 1 target layer of MXFP4 experts + dense + main_proj + markov
    const size_t dspark_b = cfg.load_spec
        ? (moe_per_layer_b + 3ULL * dense_per_layer_b + 256ULL * 1024ULL * 1024ULL)
        : 0ULL;

    // Arena + SWA rings + xGMI + rocBLAS + HIP allocator headroom (+ full moe_inter delta when EP active)
    const int max_toks = std::max({cfg.max_batched_tokens, cfg.prefill_chunk_size,
                                   std::max(cfg.max_batch_size, 1) * (kMaxSpecK + 1), kRingMinRows});
    const size_t ep_arena_delta = cfg.is_ep_active()
        ? (static_cast<size_t>(max_toks) * static_cast<size_t>(kTopKExperts) *
           static_cast<size_t>(kMoeInterSize - kMoeInterSize / tp) * 2ULL)
        : 0ULL;
    const size_t overhead_b = 5ULL * 1024ULL * 1024ULL * 1024ULL + ep_arena_delta;

    size_t max_stage_b = 0;
    for (int st = 0; st < pp; ++st) {
        const StageLayerRange range = layer_range_for_stage(kNumTargetLayers, pp, st);
        const bool is_first = (st == 0);
        const bool is_last  = (st == pp - 1);
        const size_t tot = static_cast<size_t>(range.count()) * per_layer_b
            + ((is_first || (is_last && cfg.load_spec)) ? embed_lm_b : 0ULL)
            + (is_last ? (embed_lm_b + dspark_b) : 0ULL)
            + overhead_b;
        if (tot > max_stage_b) max_stage_b = tot;
    }
    return max_stage_b;
}

Dsv41Arch::ArchScratchView Dsv41Arch::plan_scratch(
    void* base, int tp_size, int ep_size, int max_toks, int max_dec_toks
) const {
    ArchScratchView v{};
    v.base = static_cast<uint8_t*>(base);
    const int tp           = std::max(1, tp_size);
    const bool ep_active   = (ep_size > 1 && ep_size == tp);
    const int heads_local  = kNumHeads / tp;
    const int o_lora_local = kOLoraRank / tp;
    const int sh_inter_l   = kSharedInterSize / tp;
    const int moe_inter_l  = ep_active ? kMoeInterSize : (kMoeInterSize / tp);
    const int T            = std::max(max_toks, max_dec_toks);
    const int T_dec        = std::max(max_dec_toks, 64);
    const int max_tiles    = std::max(512, (T * kTopKExperts + 7) / 8 + kNumExperts);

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
    v.mhc_partial   = static_cast<float*>(alloc(
        std::max<size_t>(40ULL * static_cast<size_t>(T_dec) * 25ULL, 64ULL * 8ULL * 25ULL) * 4ULL));
    v.mhc_done_cnt  = static_cast<uint32_t*>(alloc(16 * sizeof(uint32_t)));

    v.q_lora_buf    = alloc(static_cast<size_t>(T) * kQLoraRank * 2);
    v.q_full_buf    = alloc(static_cast<size_t>(T) * static_cast<size_t>(heads_local) * kHeadDim * 2);
    v.kv_lora_buf   = alloc(static_cast<size_t>(T) * kKvLoraRank * 2);
    v.attn_out_buf  = alloc(static_cast<size_t>(T) * static_cast<size_t>(heads_local) * kHeadDim * 2);
    v.o_lora_buf    = alloc(static_cast<size_t>(T) * static_cast<size_t>(o_lora_local) * 2);
    v.wo_a_grp_in   = alloc(static_cast<size_t>(T) * 4096ULL * 2);
    v.wo_a_grp_out  = alloc(static_cast<size_t>(T) * static_cast<size_t>(kOLoraPerGroup) * 2);

    // Max MXFP8 weight dequant buffer for large-M prefill rocBLAS:
    //   max(mtp.0.main_proj [5120, 15360], wq_b [heads_local*512, 1280], wo_b [5120, o_lora_local],
    //       engram.wkv [3200, 6144], sh_w13 [2*sh_inter_l, 5120])
    const size_t max_dq_elems = std::max<size_t>({
        static_cast<size_t>(kHiddenSize) * 3ULL * kHiddenSize,
        static_cast<size_t>(heads_local) * kHeadDim * kQLoraRank,
        static_cast<size_t>(kHiddenSize) * static_cast<size_t>(o_lora_local),
        3200ULL * kEngramLookupDim,
        static_cast<size_t>(2 * sh_inter_l) * kHiddenSize
    });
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

    const size_t pref_swa_blks = static_cast<size_t>((T + kSwaWindow + kSwaBlockSize - 1) / kSwaBlockSize + 2);
    v.pref_swa_kv   = static_cast<uint8_t*>(alloc(pref_swa_blks * kSwaBlockSize * kKvFp8TokBytes));
    v.swa_slots     = static_cast<int64_t*>(alloc(static_cast<size_t>(T) * 8));
    v.swa_ragged    = static_cast<int32_t*>(alloc(static_cast<size_t>(T) * 160 * 4));
    v.swa_indptr    = static_cast<int32_t*>(alloc(static_cast<size_t>(T + 1) * 4));
    v.topk_ragged     = static_cast<int32_t*>(alloc(static_cast<size_t>(T) * kSparseTopK * 4));
    v.topk_indptr     = static_cast<int32_t*>(alloc(static_cast<size_t>(T + 1) * 4));
    v.chunk_indptr    = static_cast<int32_t*>(alloc(static_cast<size_t>(T + 1) * 4));
    v.topk_lens       = static_cast<int32_t*>(alloc(static_cast<size_t>(T) * 4));
    v.l20_cand_blocks = static_cast<int32_t*>(alloc(static_cast<size_t>(T) * kCandidateTopkBlocks * 4));

    // Sized strictly by T_dec * dsv41_max_attn_splits() (cu_count-aware; lifts MI250 <=20 cap!)
    const size_t max_attn_sp = static_cast<size_t>(dsv41_max_attn_splits());
    v.attn_part_m   = static_cast<float*>(alloc(static_cast<size_t>(T_dec) * 8 * max_attn_sp * 4));
    v.attn_part_l   = static_cast<float*>(alloc(static_cast<size_t>(T_dec) * 8 * max_attn_sp * 4));
    v.attn_part_acc = static_cast<float*>(alloc(static_cast<size_t>(T_dec) * 8 * max_attn_sp * kHeadDim * 4));
    v.attn_done     = static_cast<uint32_t*>(alloc(static_cast<size_t>(T_dec) * 4));

    v.sh_gate_up     = alloc(static_cast<size_t>(T) * static_cast<size_t>(2 * sh_inter_l) * 2);
    v.sh_act         = alloc(static_cast<size_t>(T) * static_cast<size_t>(sh_inter_l) * 2);
    v.sh_out         = alloc(static_cast<size_t>(T) * kHiddenSize * 2);
    v.moe_out_f32    = static_cast<float*>(alloc(static_cast<size_t>(T) * kHiddenSize * 4));
    v.moe_inter_bf16        = alloc(static_cast<size_t>(T) * kTopKExperts * static_cast<size_t>(moe_inter_l) * 2);
    v.moe_topk_ids          = static_cast<int32_t*>(alloc(static_cast<size_t>(T) * kTopKExperts * 4));
    v.moe_ep_local_topk_ids = static_cast<int32_t*>(alloc(static_cast<size_t>(T) * kTopKExperts * 4));
    v.moe_topk_w            = static_cast<float*>(alloc(static_cast<size_t>(T) * kTopKExperts * 4));
    v.moe_exp_counts = static_cast<int32_t*>(alloc(kNumExperts * 4));
    v.moe_exp_offs   = static_cast<int32_t*>(alloc((kNumExperts + 1) * 4));
    v.moe_sorted     = static_cast<int32_t*>(alloc(static_cast<size_t>(T) * kTopKExperts * 4));
    v.moe_tile_eid   = static_cast<int32_t*>(alloc(static_cast<size_t>(max_tiles) * 4));
    v.moe_tile_st    = static_cast<int32_t*>(alloc(static_cast<size_t>(max_tiles) * 4));
    v.moe_tile_cnt   = static_cast<int32_t*>(alloc(static_cast<size_t>(max_tiles) * 4));
    v.moe_num_tiles  = static_cast<int32_t*>(alloc(16 * sizeof(int32_t)));
    v.moe_max_tiles  = max_tiles;

    v.engram_kv_loc     = alloc(static_cast<size_t>(T) * 3200ULL * 2);
    v.engram_host_d_l1  = alloc(static_cast<size_t>(T) * kEngramLookupDim * 2);
    v.engram_host_d_l14 = alloc(static_cast<size_t>(T) * kEngramLookupDim * 2);
    v.engram_mask       = static_cast<uint8_t*>(alloc(static_cast<size_t>(T)));

    v.dspark_q_ids         = static_cast<int32_t*>(alloc(static_cast<size_t>(T_dec) * 4));
    v.dspark_q_pos         = static_cast<int64_t*>(alloc(static_cast<size_t>(T_dec) * 8));
    v.dspark_q_treq        = static_cast<int32_t*>(alloc(static_cast<size_t>(T_dec) * 4));
    v.dspark_ctx_swa_slots = static_cast<int64_t*>(alloc(static_cast<size_t>(T) * 8));

    // Level-3 gfx90a HSACO scratch (split-K FP32, auto-resetting fsk_done_cnt, router partials)
    const size_t sk_elems = std::max<size_t>({
        10ULL * 16ULL * 1792ULL,
        8ULL * 128ULL * 1792ULL,
        5ULL * 16ULL * 640ULL,
        5ULL * 16ULL * 576ULL
    });
    v.hsaco_splitk_f32   = static_cast<float*>(alloc(sk_elems * sizeof(float)));
    v.hsaco_fsk_done_cnt = static_cast<uint32_t*>(alloc(64 * sizeof(uint32_t)));
    v.router_partial_f32 = static_cast<float*>(alloc(
        static_cast<size_t>(std::max(8 * T_dec, T)) * static_cast<size_t>(kNumExperts) * sizeof(float)));
    v.mtp_main_shard_out = alloc(static_cast<size_t>(T) * static_cast<size_t>(kHiddenSize / tp) * 2ULL);

    const size_t dedup_bytes = dsv41_dedup_scratch_bytes(T_dec, kTopKExperts, kNumExperts);
    void* dedup_base = alloc(dedup_bytes);
    v.dedup_plan = dsv41_dedup_bind_scratch(dedup_base, T_dec, kTopKExperts, kNumExperts, kNumExperts);

    v.oob_flag = static_cast<int32_t*>(alloc(16 * sizeof(int32_t)));

    v.total_bytes = off;
    return v;
}

size_t Dsv41Arch::extra_arena_bytes(const EngineConfig& cfg, const ModelManifest&,
                                    int max_toks, int max_dec_toks) const {
    return plan_scratch(nullptr, cfg.tp_size, cfg.ep_size, max_toks, max_dec_toks).total_bytes;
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
// Fast Parallel mmap-Backed Weight Loading (TP1/2/4/8 & Hybrid PP x TP)
// ============================================================================

bool Dsv41Arch::load_weights(GpuContext& ctx, SafetensorsIndex& ckpt) {
    const auto t0 = std::chrono::steady_clock::now();
    tp_size_     = std::max(1, ctx.tp_size);
    pp_size_     = std::max(1, ctx.pp_size);
    total_ranks_ = ctx.total_ranks;
    max_pos_     = std::max(ctx.cfg.max_seq_len + 1024, 131072);

    if (ctx.cfg.ep_size != 1 && ctx.cfg.ep_size != tp_size_) {
        std::fprintf(stderr, "[sybila][dsv41] ERROR: ep_size=%d must be 1 or equal to tp_size=%d\n",
                     ctx.cfg.ep_size, tp_size_);
        return false;
    }
    if (ctx.cfg.is_ep_active() &&
        ((kNumExperts % ctx.cfg.ep_size != 0) || (kDraftExperts % ctx.cfg.ep_size != 0))) {
        std::fprintf(stderr, "[sybila][dsv41] ERROR: ep_size=%d does not evenly divide DSV4.1 expert counts\n",
                     ctx.cfg.ep_size);
        return false;
    }
    ep_size_ = ctx.cfg.is_ep_active() ? ctx.cfg.ep_size : 1;
    const bool ep_active = (ep_size_ > 1);

    const int heads_local  = kNumHeads / tp_size_;
    const int o_lora_local = kOLoraRank / tp_size_;
    const int groups_local = kOGroups / tp_size_;
    const int sh_inter_l   = kSharedInterSize / tp_size_;
    const int moe_inter_l  = ep_active ? kMoeInterSize : (kMoeInterSize / tp_size_);
    const int vocab_local  = kVocabSize / tp_size_;

    if (kNumHeads % tp_size_ != 0 || kOLoraRank % tp_size_ != 0 || kOGroups % tp_size_ != 0 ||
        kSharedInterSize % tp_size_ != 0 || kMoeInterSize % tp_size_ != 0 ||
        kVocabSize % tp_size_ != 0) {
        std::fprintf(stderr, "[sybila][dsv41] ERROR: TP=%d does not evenly divide DSV4.1 dims\n", tp_size_);
        return false;
    }

    // 1. Precompute exact SWA (theta=10000) & YaRN Compressed (theta=160000, factor=16) RoPE tables
    std::vector<float> h_cos_sin_swa, h_cos_sin_comp;
    build_dsv41_rope_tables(max_pos_, ctx.manifest.dsv41, h_cos_sin_swa, h_cos_sin_comp);

    // 2. Zero-copy mmap Engram setup (strictly gated by ctx.cfg.load_engram! <1 ms, 0 B extra RAM!)
    engram_loaded_ = false;
    engram_host_.close_all();
    if (ctx.cfg.load_engram) {
        engram_host_.init_layout(ctx.manifest.dsv41);
        std::vector<std::string> map_cands;
        if (const char* env_m = std::getenv("SYBILA_ENGRAM_MAP"); env_m && *env_m) {
            map_cands.emplace_back(env_m);
        }
        map_cands.push_back(ctx.cfg.model_dir + "/engram_token_map.bin");
        if (!ctx.cfg.opt_dir.empty()) {
            map_cands.push_back(ctx.cfg.opt_dir + "/engram_token_map.bin");
        }
        map_cands.emplace_back("engram_token_map.bin");

        bool map_ok = false;
        for (const auto& p : map_cands) {
            if (std::filesystem::exists(p) && engram_host_.load_token_map_file(p)) {
                std::fprintf(stderr, "[sybila][dsv41] Engram token map loaded: %s\n", p.c_str());
                map_ok = true;
                break;
            }
        }
        if (map_ok) {
            bool mmap_ok = true;
            {
                std::lock_guard<std::mutex> lk(engram_host_.mu_);
                for (int ei = 0; ei < kNumEngramLayers; ++ei) {
                    const std::string base = "layers." + std::to_string(kEngramLayerIds[ei]) + ".engram.embed";
                    auto& tab = engram_host_.tables_[static_cast<size_t>(ei)];
                    if (!mmap_tensor_slice(ckpt, base + ".weight", tab.w_fp8) ||
                        !mmap_tensor_slice(ckpt, base + ".scale",  tab.s_e8m0)) {
                        mmap_ok = false;
                        break;
                    }
                }
            }
            if (mmap_ok && engram_host_.ready()) {
                engram_loaded_ = true;
                std::fprintf(stderr, "[sybila][dsv41] Engram zero-copy mmap ready (L1=%lld, L14=%lld rows, 0 GiB extra RAM)\n",
                             static_cast<long long>(engram_host_.tables_[0].w_fp8.rows),
                             static_cast<long long>(engram_host_.tables_[1].w_fp8.rows));
            } else {
                engram_host_.close_all();
                std::fprintf(stderr, "[sybila][dsv41] WARNING: Engram mmap slices missing; continuing without Engram\n");
            }
        } else {
            std::fprintf(stderr, "[sybila][dsv41] WARNING: engram_token_map.bin not found; continuing without Engram\n");
        }
    }

    const bool has_mtp    = ctx.cfg.load_spec && ckpt.has("mtp.0.main_proj.weight") && ckpt.has("mtp.0.attn.wq_a.weight");
    const bool has_markov = has_mtp && ckpt.has("mtp.2.markov_head.embed.weight") && ckpt.has("mtp.2.markov_head.head.weight");

    // 3. Temporarily mmap all non-Engram safetensors shards for zero-overhead parallel slice reads!
    ShardMmapPool smap;
    smap.open(ckpt);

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

        // Level-3 self-contained gfx90a AMDGCN .hsaco discovery (topology-agnostic: ALL PP x TP!)
        if (ctx.cfg.enable_hsaco &&
            std::strcmp(sybila_kernel_active_backend(), "gfx90a") == 0) {
            const std::string arch_name = sybila_kernel_active_backend();
            const std::string hdir = sybila::hsaco::resolve_hsaco_dir(arch_name, ctx.cfg.opt_dir);
            if (!hdir.empty()) {
                W.hsaco.resolved_dir = hdir;
                auto reg = std::make_unique<sybila::hsaco::HsacoRegistry>();
                if (reg->load_all_in_dir(hdir) > 0) {
                    W.hsaco.registry = std::move(reg);
                    W.hsaco.active   = true;
                }
            }
        }
        W.use_gfx90a_hsaco = W.hsaco.active &&
            W.hsaco.registry &&
            W.hsaco.registry->has("mxfp8v2_1792x5120_w4_g10_m8_v21_kp") &&
            W.hsaco.registry->has("mxfp8v2_1792x5120_w4_g10_m16_v21_kp") &&
            W.hsaco.registry->has("dec_g1_x9_w8_lut_v22_k6_kp") &&
            W.hsaco.registry->has("dec_g1_x9_w8_lut_s1_p2_k6_v21_kp") &&
            W.hsaco.registry->has("dec_g2_w2_lut_v22_at_k6_kp") &&
            W.hsaco.registry->has("dec_g2_w2_lut_s1_p2_k6_v21_kp") &&
            W.hsaco.registry->has("mxfp4_g1_l2swiz_k6") &&
            W.hsaco.registry->has("mxfp4_g2_w8_atomic_k6_w19");

        if (W.use_gfx90a_hsaco) {
            static constexpr uint16_t kE2M1Bf16[16] = {
                0x0000u, 0x3F00u, 0x3F80u, 0x3FC0u, 0x4000u, 0x4040u, 0x4080u, 0x40C0u,
                0x8000u, 0xBF00u, 0xBF80u, 0xBFC0u, 0xC000u, 0xC040u, 0xC080u, 0xC0C0u
            };
            uint32_t h_lut[256];
            for (int i = 0; i < 256; ++i) {
                h_lut[i] = (static_cast<uint32_t>(kE2M1Bf16[i >> 4]) << 16) |
                           static_cast<uint32_t>(kE2M1Bf16[i & 0xF]);
            }
            W.fp4_lut = static_cast<uint32_t*>(gpu_alloc(sizeof(h_lut), false, rank, "fp4_lut"));
            if (W.fp4_lut) {
                (void)hipMemcpyAsync(W.fp4_lut, h_lut, sizeof(h_lut), hipMemcpyHostToDevice, st);
                (void)hipStreamSynchronize(st);
            } else {
                ok.store(false);
            }
        }

        // Temporary reusable per-rank raw MXFP4 buffer for 0-extra-VRAM in-place unified prepacking
        uint8_t* tmp_fp4_w = nullptr;
        uint8_t* tmp_fp4_s = nullptr;
        size_t   tmp_fp4_w_cap = 0;
        size_t   tmp_fp4_s_cap = 0;
        auto ensure_tmp_fp4 = [&](size_t wb, size_t sb) -> bool {
            if (wb > tmp_fp4_w_cap) {
                hip_free_ptr(tmp_fp4_w);
                tmp_fp4_w = static_cast<uint8_t*>(gpu_alloc(wb, false, rank, "tmp_fp4_w"));
                tmp_fp4_w_cap = tmp_fp4_w ? wb : 0;
            }
            if (sb > tmp_fp4_s_cap) {
                hip_free_ptr(tmp_fp4_s);
                tmp_fp4_s = static_cast<uint8_t*>(gpu_alloc(sb, false, rank, "tmp_fp4_s"));
                tmp_fp4_s_cap = tmp_fp4_s ? sb : 0;
            }
            return (tmp_fp4_w != nullptr && tmp_fp4_s != nullptr);
        };

        auto prepack_mxfp8_inplace = [&](Mxfp8Weight& w, int target_nt) -> bool {
            if (!w.w || !w.scale || w.N <= 0 || w.K <= 0) return false;
            const size_t wb = static_cast<size_t>(w.N) * static_cast<size_t>(w.K);
            const size_t sb = static_cast<size_t>(w.N) * static_cast<size_t>(w.K / 32);
            auto* wp = static_cast<uint8_t*>(gpu_alloc(wb, false, rank, "mxfp8_pw"));
            auto* sp = static_cast<uint8_t*>(gpu_alloc(sb, false, rank, "mxfp8_ps"));
            if (!wp || !sp) {
                hip_free_ptr(wp); hip_free_ptr(sp);
                return false;
            }
            if (target_nt == 1) {
                sybila_prepack_mxfp8_nt1(w.w, w.scale, wp, sp, w.N, w.K, st);
            } else {
                sybila_prepack_mxfp8_nt2(w.w, w.scale, wp, sp, w.N, w.K, st);
            }
            (void)hipStreamSynchronize(st);
            hip_free_ptr(w.w);
            hip_free_ptr(w.scale);
            w.w         = wp;
            w.scale     = sp;
            w.layout_nt = target_nt;
            return true;
        };

        auto fuse_and_prepack_wqa_wkv = [&](Mxfp8Weight& wq_a, Mxfp8Weight& wkv, Mxfp8Weight& fused) -> bool {
            const int32_t N_tot = wq_a.N + wkv.N; // 1792
            const int32_t K_tot = wq_a.K;         // 5120
            const size_t qa_wb = static_cast<size_t>(wq_a.N) * static_cast<size_t>(K_tot);
            const size_t kv_wb = static_cast<size_t>(wkv.N)  * static_cast<size_t>(K_tot);
            const size_t qa_sb = static_cast<size_t>(wq_a.N) * static_cast<size_t>(K_tot / 32);
            const size_t kv_sb = static_cast<size_t>(wkv.N)  * static_cast<size_t>(K_tot / 32);
            auto* raw_w = static_cast<uint8_t*>(gpu_alloc(qa_wb + kv_wb, false, rank, "wqa_wkv_rw"));
            auto* raw_s = static_cast<uint8_t*>(gpu_alloc(qa_sb + kv_sb, false, rank, "wqa_wkv_rs"));
            auto* pw    = static_cast<uint8_t*>(gpu_alloc(qa_wb + kv_wb, false, rank, "wqa_wkv_pw"));
            auto* ps    = static_cast<uint8_t*>(gpu_alloc(qa_sb + kv_sb, false, rank, "wqa_wkv_ps"));
            if (!raw_w || !raw_s || !pw || !ps) {
                hip_free_ptr(raw_w); hip_free_ptr(raw_s); hip_free_ptr(pw); hip_free_ptr(ps);
                return false;
            }
            (void)hipMemcpyAsync(raw_w,          wq_a.w,     qa_wb, hipMemcpyDeviceToDevice, st);
            (void)hipMemcpyAsync(raw_w + qa_wb,  wkv.w,      kv_wb, hipMemcpyDeviceToDevice, st);
            (void)hipMemcpyAsync(raw_s,          wq_a.scale, qa_sb, hipMemcpyDeviceToDevice, st);
            (void)hipMemcpyAsync(raw_s + qa_sb,  wkv.scale,  kv_sb, hipMemcpyDeviceToDevice, st);
            sybila_prepack_mxfp8_nt2(raw_w, raw_s, pw, ps, N_tot, K_tot, st);
            (void)hipStreamSynchronize(st);
            hip_free_ptr(raw_w); hip_free_ptr(raw_s);
            hip_free_ptr(wq_a.w); hip_free_ptr(wq_a.scale); wq_a = Mxfp8Weight{};
            hip_free_ptr(wkv.w);  hip_free_ptr(wkv.scale);  wkv  = Mxfp8Weight{};
            fused.w         = pw;
            fused.scale     = ps;
            fused.N         = N_tot;
            fused.K         = K_tot;
            fused.block2d   = false;
            fused.layout_nt = 2;
            return true;
        };

        std::vector<uint8_t>  raw;
        std::vector<uint16_t> bf16_tmp;
        std::vector<float>    f32_tmp;

        auto read_bytes = [&](const std::string& name, const SafetensorEntry* e,
                              uint64_t rel_off, uint64_t bytes, void* dst) -> bool {
            if (const uint8_t* mp = smap.ptr_for(e, rel_off, bytes)) {
                std::memcpy(dst, mp, static_cast<size_t>(bytes));
                return true;
            }
            return ckpt.read_slice(name, rel_off, bytes, dst);
        };

        auto load_bf16_full = [&](const std::string& name, size_t elems, bool required) -> void* {
            const SafetensorEntry* e = ckpt.find(name);
            if (!e) {
                if (required) {
                    std::fprintf(stderr, "[sybila][dsv41] rank %d missing '%s'\n", rank, name.c_str());
                    ok.store(false);
                }
                return nullptr;
            }
            const size_t eb = dtype_elem_bytes(e->dtype);
            raw.resize(elems * eb);
            if (!read_bytes(name, e, 0, raw.size(), raw.data())) { ok.store(false); return nullptr; }
            void* dst = gpu_alloc(elems * 2, false, rank, name.c_str());
            if (!dst) { ok.store(false); return nullptr; }
            if (e->dtype == DType::kBF16) {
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
                if (required) {
                    std::fprintf(stderr, "[sybila][dsv41] rank %d missing '%s'\n", rank, name.c_str());
                    ok.store(false);
                }
                return nullptr;
            }
            const size_t eb = dtype_elem_bytes(e->dtype);
            raw.resize(elems * eb);
            if (!read_bytes(name, e, 0, raw.size(), raw.data())) { ok.store(false); return nullptr; }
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
            if (!e) {
                std::fprintf(stderr, "[sybila][dsv41] rank %d missing '%s'\n", rank, name.c_str());
                ok.store(false);
                return nullptr;
            }
            const size_t eb = dtype_elem_bytes(e->dtype);
            raw.resize(rows_l * cols * eb);
            if (!read_bytes(name, e, row_st * cols * eb, raw.size(), raw.data())) {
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
        auto load_mxfp8 = [&](const std::string& base_name,
                              int32_t N_tot, int32_t K_tot,
                              int32_t row_st, int32_t N_l,
                              int32_t col_st, int32_t K_l,
                              Mxfp8Weight& out) -> bool {
            const std::string wn = base_name + ".weight";
            const std::string sn = base_name + ".scale";
            const SafetensorEntry* we = ckpt.find(wn);
            const SafetensorEntry* se = ckpt.find(sn);
            if (!we || !se) {
                std::fprintf(stderr, "[sybila][dsv41] rank %d missing MXFP8 '%s'\n", rank, base_name.c_str());
                return false;
            }
            out.N = N_l;
            out.K = K_l;
            out.block2d = false;
            out.w     = static_cast<uint8_t*>(gpu_alloc(static_cast<size_t>(N_l) * static_cast<size_t>(K_l), false, rank, wn.c_str()));
            out.scale = static_cast<uint8_t*>(gpu_alloc(static_cast<size_t>(N_l) * static_cast<size_t>(K_l / 32), false, rank, sn.c_str()));
            if (!out.w || !out.scale) return false;

            std::vector<uint8_t> w_host(static_cast<size_t>(N_l) * static_cast<size_t>(K_l));
            if (col_st == 0 && K_l == K_tot) {
                if (!read_bytes(wn, we, static_cast<uint64_t>(row_st) * static_cast<uint64_t>(K_tot), w_host.size(), w_host.data()))
                    return false;
            } else if (const uint8_t* mp = smap.ptr_for(we, 0, we->byte_size)) {
                for (int r = 0; r < N_l; ++r) {
                    std::memcpy(w_host.data() + static_cast<size_t>(r) * static_cast<size_t>(K_l),
                                mp + static_cast<size_t>(row_st + r) * static_cast<size_t>(K_tot) + static_cast<size_t>(col_st),
                                static_cast<size_t>(K_l));
                }
            } else {
                if (!ckpt.read_tensor_host(wn, raw)) return false;
                for (int r = 0; r < N_l; ++r) {
                    std::memcpy(w_host.data() + static_cast<size_t>(r) * static_cast<size_t>(K_l),
                                raw.data() + static_cast<size_t>(row_st + r) * static_cast<size_t>(K_tot) + static_cast<size_t>(col_st),
                                static_cast<size_t>(K_l));
                }
            }

            std::vector<uint8_t> s_raw(static_cast<size_t>(se->byte_size));
            if (!read_bytes(sn, se, 0, se->byte_size, s_raw.data())) return false;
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
            (void)hipMemcpyAsync(out.w,     w_host.data(), w_host.size(), hipMemcpyHostToDevice, st);
            (void)hipMemcpyAsync(out.scale, s_host.data(), s_host.size(), hipMemcpyHostToDevice, st);
            (void)hipStreamSynchronize(st);
            return true;
        };

        // Load Engram strided 5x640 MXFP8 group [3200, 6144] for virtual TP8 sub-rank sub_r in 0..7
        auto load_engram_wkv_grp = [&](const std::string& base_name, int sub_r, Mxfp8Weight& out) -> bool {
            const std::string wn = base_name + ".weight";
            const std::string sn = base_name + ".scale";
            const SafetensorEntry* we = ckpt.find(wn);
            const SafetensorEntry* se = ckpt.find(sn);
            if (!we || !se) return false;
            constexpr int32_t kPart = kEngramWidth;      // 640
            constexpr int32_t kN    = 5 * kPart;         // 3200
            constexpr int32_t kK    = kEngramLookupDim;  // 6144
            constexpr int32_t kKb   = kK / 32;           // 192
            out.N = kN; out.K = kK; out.block2d = false;
            out.w     = static_cast<uint8_t*>(gpu_alloc(static_cast<size_t>(kN) * kK, false, rank, "eng_wkv"));
            out.scale = static_cast<uint8_t*>(gpu_alloc(static_cast<size_t>(kN) * kKb, false, rank, "eng_wkv_sc"));
            if (!out.w || !out.scale) return false;

            std::vector<uint8_t> w_host(static_cast<size_t>(kN) * kK);
            std::vector<uint8_t> s_raw(static_cast<size_t>(se->byte_size));
            if (!read_bytes(sn, se, 0, se->byte_size, s_raw.data())) return false;
            const bool is_2d = (se->shape.size() == 2 && se->shape[0] == (5 * kHiddenSize / 32));
            std::vector<uint8_t> s_host(static_cast<size_t>(kN) * kKb);

            for (int p = 0; p < 5; ++p) {
                const int src_row0 = p * kHiddenSize + sub_r * kPart;
                const int dst_row0 = p * kPart;
                if (!read_bytes(wn, we, static_cast<uint64_t>(src_row0) * kK,
                                static_cast<uint64_t>(kPart) * kK,
                                w_host.data() + static_cast<size_t>(dst_row0) * kK)) {
                    return false;
                }
                for (int r = 0; r < kPart; ++r) {
                    const int sr = is_2d ? ((src_row0 + r) / 32) : (src_row0 + r);
                    std::memcpy(s_host.data() + static_cast<size_t>(dst_row0 + r) * kKb,
                                s_raw.data()  + static_cast<size_t>(sr) * kKb,
                                kKb);
                }
            }
            (void)hipMemcpyAsync(out.w,     w_host.data(), w_host.size(), hipMemcpyHostToDevice, st);
            (void)hipMemcpyAsync(out.scale, s_host.data(), s_host.size(), hipMemcpyHostToDevice, st);
            (void)hipStreamSynchronize(st);
            return true;
        };

        auto load_mhc = [&](const std::string& pfx, MhcWeights& hc, bool required) {
            hc.fn    = load_f32_full(pfx + "_fn",    24ULL * kMhcTotalDim, required);
            hc.base  = load_f32_full(pfx + "_base",  24ULL,                required);
            hc.scale = load_f32_full(pfx + "_scale", 3ULL,                 required);
        };

        auto load_mxfp4_experts = [&](const std::string& pfx, int num_exp,
                                      uint8_t*& w13_fp4, uint8_t*& w13_sc,
                                      uint8_t*& w2_fp4,  uint8_t*& w2_sc,
                                      bool& out_prepacked) -> bool {
            out_prepacked = false;
            const ExpertRange er = ep_expert_range(num_exp, ep_size_, tp_rank);
            const int local_e    = er.count;
            const size_t w13_e_b = static_cast<size_t>(2 * moe_inter_l) * (kHiddenSize / 2);
            const size_t s13_e_b = static_cast<size_t>(2 * moe_inter_l) * (kHiddenSize / 32);
            const size_t w2_e_b  = static_cast<size_t>(kHiddenSize) * static_cast<size_t>(moe_inter_l / 2);
            const size_t s2_e_b  = static_cast<size_t>(kHiddenSize) * static_cast<size_t>(moe_inter_l / 32);

            w13_fp4 = static_cast<uint8_t*>(gpu_alloc(static_cast<size_t>(local_e) * w13_e_b, false, rank, "w13_fp4"));
            w13_sc  = static_cast<uint8_t*>(gpu_alloc(static_cast<size_t>(local_e) * s13_e_b, false, rank, "w13_sc"));
            w2_fp4  = static_cast<uint8_t*>(gpu_alloc(static_cast<size_t>(local_e) * w2_e_b,  false, rank, "w2_fp4"));
            w2_sc   = static_cast<uint8_t*>(gpu_alloc(static_cast<size_t>(local_e) * s2_e_b,  false, rank, "w2_sc"));
            if (!w13_fp4 || !w13_sc || !w2_fp4 || !w2_sc) return false;

            constexpr int kSliceInter = 288;
            if (!ep_active && W.use_gfx90a_hsaco && (moe_inter_l % kSliceInter == 0)) {
                // Topology-agnostic 0-extra-VRAM sliced prepack (n_slices = 8/tp: 1 on TP8, 2 on TP4, 4 on TP2, 8 on TP1!)
                const int n_slices = moe_inter_l / kSliceInter;
                const size_t w13_sl_e   = static_cast<size_t>(2 * kSliceInter) * (kHiddenSize / 2);
                const size_t s13_sl_e   = static_cast<size_t>(2 * kSliceInter) * (kHiddenSize / 32);
                const size_t w2_sl_e    = static_cast<size_t>(kHiddenSize) * static_cast<size_t>(kSliceInter / 2);
                const size_t s2_sl_e    = static_cast<size_t>(kHiddenSize) * static_cast<size_t>(kSliceInter / 32);
                const size_t half_w13_s = w13_sl_e / 2;
                const size_t half_s13_s = s13_sl_e / 2;
                const size_t row_w_tot  = static_cast<size_t>(kMoeInterSize / 2);
                const size_t row_w_s    = static_cast<size_t>(kSliceInter / 2);
                const size_t row_s_tot  = static_cast<size_t>(kMoeInterSize / 32);
                const size_t row_s_s    = static_cast<size_t>(kSliceInter / 32);
                const size_t w13_sl_tot = static_cast<size_t>(num_exp) * w13_sl_e;
                const size_t s13_sl_tot = static_cast<size_t>(num_exp) * s13_sl_e;
                const size_t w2_sl_tot  = static_cast<size_t>(num_exp) * w2_sl_e;
                const size_t s2_sl_tot  = static_cast<size_t>(num_exp) * s2_sl_e;

                if (!ensure_tmp_fp4(std::max(w13_sl_tot, w2_sl_tot), std::max(s13_sl_tot, s2_sl_tot))) {
                    return false;
                }
                std::vector<uint8_t> h_w13(w13_sl_tot, 0);
                std::vector<uint8_t> h_s13(s13_sl_tot, 127);
                std::vector<uint8_t> h_w2 (w2_sl_tot,  0);
                std::vector<uint8_t> h_s2 (s2_sl_tot,  127);

                for (int sl = 0; sl < n_slices; ++sl) {
                    const int sub_r = tp_rank * n_slices + sl;
                    std::fill(h_w13.begin(), h_w13.end(), 0);
                    std::fill(h_s13.begin(), h_s13.end(), 127);
                    std::fill(h_w2.begin(),  h_w2.end(),  0);
                    std::fill(h_s2.begin(),  h_s2.end(),  127);

                    for (int e = 0; e < num_exp; ++e) {
                        const std::string ep = pfx + std::to_string(e) + ".";
                        if (const SafetensorEntry* e1 = ckpt.find(ep + "w1.weight")) {
                            const SafetensorEntry* s1 = ckpt.find(ep + "w1.scale");
                            (void)read_bytes(ep + "w1.weight", e1, static_cast<uint64_t>(sub_r) * half_w13_s, half_w13_s,
                                             h_w13.data() + static_cast<size_t>(e) * w13_sl_e);
                            if (s1) {
                                (void)read_bytes(ep + "w1.scale", s1, static_cast<uint64_t>(sub_r) * half_s13_s, half_s13_s,
                                                 h_s13.data() + static_cast<size_t>(e) * s13_sl_e);
                            }
                        }
                        if (const SafetensorEntry* e3 = ckpt.find(ep + "w3.weight")) {
                            const SafetensorEntry* s3 = ckpt.find(ep + "w3.scale");
                            (void)read_bytes(ep + "w3.weight", e3, static_cast<uint64_t>(sub_r) * half_w13_s, half_w13_s,
                                             h_w13.data() + static_cast<size_t>(e) * w13_sl_e + half_w13_s);
                            if (s3) {
                                (void)read_bytes(ep + "w3.scale", s3, static_cast<uint64_t>(sub_r) * half_s13_s, half_s13_s,
                                                 h_s13.data() + static_cast<size_t>(e) * s13_sl_e + half_s13_s);
                            }
                        }
                        if (const SafetensorEntry* e2 = ckpt.find(ep + "w2.weight")) {
                            const SafetensorEntry* s2 = ckpt.find(ep + "w2.scale");
                            const uint8_t* mp_w = smap.ptr_for(e2, 0, e2->byte_size);
                            const uint8_t* mp_s = s2 ? smap.ptr_for(s2, 0, s2->byte_size) : nullptr;
                            std::vector<uint8_t> fb_w, fb_s;
                            if (!mp_w) {
                                if (ckpt.read_tensor_host(ep + "w2.weight", fb_w)) mp_w = fb_w.data();
                            }
                            if (s2 && !mp_s) {
                                if (ckpt.read_tensor_host(ep + "w2.scale", fb_s)) mp_s = fb_s.data();
                            }
                            if (mp_w && mp_s) {
                                uint8_t* dst_w = h_w2.data() + static_cast<size_t>(e) * w2_sl_e;
                                uint8_t* dst_s = h_s2.data() + static_cast<size_t>(e) * s2_sl_e;
                                const size_t col_w_off = static_cast<size_t>(sub_r) * row_w_s;
                                const size_t col_s_off = static_cast<size_t>(sub_r) * row_s_s;
                                for (int r = 0; r < kHiddenSize; ++r) {
                                    std::memcpy(dst_w + static_cast<size_t>(r) * row_w_s,
                                                mp_w  + static_cast<size_t>(r) * row_w_tot + col_w_off, row_w_s);
                                    std::memcpy(dst_s + static_cast<size_t>(r) * row_s_s,
                                                mp_s  + static_cast<size_t>(r) * row_s_tot + col_s_off, row_s_s);
                                }
                            }
                        }
                    }

                    (void)hipMemcpyAsync(tmp_fp4_w, h_w13.data(), w13_sl_tot, hipMemcpyHostToDevice, st);
                    (void)hipMemcpyAsync(tmp_fp4_s, h_s13.data(), s13_sl_tot, hipMemcpyHostToDevice, st);
                    sybila_prepack_mxfp4_unified(
                        tmp_fp4_w, tmp_fp4_s,
                        w13_fp4 + static_cast<size_t>(sl) * w13_sl_tot,
                        w13_sc  + static_cast<size_t>(sl) * s13_sl_tot,
                        num_exp, 2 * kSliceInter, kHiddenSize, st);
                    (void)hipMemcpyAsync(tmp_fp4_w, h_w2.data(), w2_sl_tot, hipMemcpyHostToDevice, st);
                    (void)hipMemcpyAsync(tmp_fp4_s, h_s2.data(), s2_sl_tot, hipMemcpyHostToDevice, st);
                    sybila_prepack_mxfp4_unified(
                        tmp_fp4_w, tmp_fp4_s,
                        w2_fp4 + static_cast<size_t>(sl) * w2_sl_tot,
                        w2_sc  + static_cast<size_t>(sl) * s2_sl_tot,
                        num_exp, kHiddenSize, kSliceInter, st);
                    (void)hipStreamSynchronize(st);
                }
                out_prepacked = true;
                return true;
            }

            std::vector<uint8_t> h_w13(static_cast<size_t>(local_e) * w13_e_b, 0);
            std::vector<uint8_t> h_s13(static_cast<size_t>(local_e) * s13_e_b, 127);
            std::vector<uint8_t> h_w2 (static_cast<size_t>(local_e) * w2_e_b,  0);
            std::vector<uint8_t> h_s2 (static_cast<size_t>(local_e) * s2_e_b,  127);

            const size_t half_w13  = w13_e_b / 2;
            const size_t half_s13  = s13_e_b / 2;
            const size_t row_w_tot = static_cast<size_t>(kMoeInterSize / 2);
            const size_t row_w_l   = static_cast<size_t>(moe_inter_l / 2);
            const size_t row_s_tot = static_cast<size_t>(kMoeInterSize / 32);
            const size_t row_s_l   = static_cast<size_t>(moe_inter_l / 32);
            const uint64_t w13_rank_off = ep_active ? 0ULL : (static_cast<uint64_t>(tp_rank) * half_w13);
            const uint64_t s13_rank_off = ep_active ? 0ULL : (static_cast<uint64_t>(tp_rank) * half_s13);
            const size_t col_w_off = ep_active ? 0ULL : (static_cast<size_t>(tp_rank) * row_w_l);
            const size_t col_s_off = ep_active ? 0ULL : (static_cast<size_t>(tp_rank) * row_s_l);

            for (int le = 0; le < local_e; ++le) {
                const int e = er.start + le;
                const std::string ep = pfx + std::to_string(e) + ".";
                if (const SafetensorEntry* e1 = ckpt.find(ep + "w1.weight")) {
                    const SafetensorEntry* s1 = ckpt.find(ep + "w1.scale");
                    (void)read_bytes(ep + "w1.weight", e1, w13_rank_off, half_w13,
                                     h_w13.data() + static_cast<size_t>(le) * w13_e_b);
                    if (s1) {
                        (void)read_bytes(ep + "w1.scale", s1, s13_rank_off, half_s13,
                                         h_s13.data() + static_cast<size_t>(le) * s13_e_b);
                    }
                }
                if (const SafetensorEntry* e3 = ckpt.find(ep + "w3.weight")) {
                    const SafetensorEntry* s3 = ckpt.find(ep + "w3.scale");
                    (void)read_bytes(ep + "w3.weight", e3, w13_rank_off, half_w13,
                                     h_w13.data() + static_cast<size_t>(le) * w13_e_b + half_w13);
                    if (s3) {
                        (void)read_bytes(ep + "w3.scale", s3, s13_rank_off, half_s13,
                                         h_s13.data() + static_cast<size_t>(le) * s13_e_b + half_s13);
                    }
                }
                if (const SafetensorEntry* e2 = ckpt.find(ep + "w2.weight")) {
                    const SafetensorEntry* s2 = ckpt.find(ep + "w2.scale");
                    uint8_t* dst_w = h_w2.data() + static_cast<size_t>(le) * w2_e_b;
                    uint8_t* dst_s = h_s2.data() + static_cast<size_t>(le) * s2_e_b;
                    if (row_w_l == row_w_tot && col_w_off == 0) {
                        (void)read_bytes(ep + "w2.weight", e2, 0, w2_e_b, dst_w);
                        if (s2) (void)read_bytes(ep + "w2.scale", s2, 0, s2_e_b, dst_s);
                    } else {
                        const uint8_t* mp_w = smap.ptr_for(e2, 0, e2->byte_size);
                        const uint8_t* mp_s = s2 ? smap.ptr_for(s2, 0, s2->byte_size) : nullptr;
                        std::vector<uint8_t> fb_w, fb_s;
                        if (!mp_w) {
                            if (ckpt.read_tensor_host(ep + "w2.weight", fb_w)) mp_w = fb_w.data();
                        }
                        if (s2 && !mp_s) {
                            if (ckpt.read_tensor_host(ep + "w2.scale", fb_s)) mp_s = fb_s.data();
                        }
                        if (mp_w && mp_s) {
                            for (int r = 0; r < kHiddenSize; ++r) {
                                std::memcpy(dst_w + static_cast<size_t>(r) * row_w_l,
                                            mp_w  + static_cast<size_t>(r) * row_w_tot + col_w_off, row_w_l);
                                std::memcpy(dst_s + static_cast<size_t>(r) * row_s_l,
                                            mp_s  + static_cast<size_t>(r) * row_s_tot + col_s_off, row_s_l);
                            }
                        }
                    }
                }
            }
            (void)hipMemcpyAsync(w13_fp4, h_w13.data(), h_w13.size(), hipMemcpyHostToDevice, st);
            (void)hipMemcpyAsync(w13_sc,  h_s13.data(), h_s13.size(), hipMemcpyHostToDevice, st);
            (void)hipMemcpyAsync(w2_fp4,  h_w2.data(),  h_w2.size(),  hipMemcpyHostToDevice, st);
            (void)hipMemcpyAsync(w2_sc,   h_s2.data(),  h_s2.size(),  hipMemcpyHostToDevice, st);
            (void)hipStreamSynchronize(st);
            return true;
        };

        auto load_shared_expert = [&](const std::string& pfx, Mxfp8Weight& sh_w13, Mxfp8Weight& sh_w2) -> bool {
            Mxfp8Weight w1{}, w3{};
            const bool ok1 = load_mxfp8(pfx + "w1", kSharedInterSize, kHiddenSize,
                                        tp_rank * sh_inter_l, sh_inter_l, 0, kHiddenSize, w1);
            const bool ok3 = load_mxfp8(pfx + "w3", kSharedInterSize, kHiddenSize,
                                        tp_rank * sh_inter_l, sh_inter_l, 0, kHiddenSize, w3);
            bool res = false;
            if (ok1 && ok3) {
                sh_w13.N = 2 * sh_inter_l;
                sh_w13.K = kHiddenSize;
                const size_t wh = static_cast<size_t>(sh_inter_l) * kHiddenSize;
                const size_t sh = static_cast<size_t>(sh_inter_l) * (kHiddenSize / 32);
                sh_w13.w     = static_cast<uint8_t*>(gpu_alloc(2 * wh, false, rank, "sh_w13"));
                sh_w13.scale = static_cast<uint8_t*>(gpu_alloc(2 * sh, false, rank, "sh_s13"));
                if (sh_w13.w && sh_w13.scale) {
                    (void)hipMemcpyAsync(sh_w13.w,          w1.w,     wh, hipMemcpyDeviceToDevice, st);
                    (void)hipMemcpyAsync(sh_w13.w + wh,     w3.w,     wh, hipMemcpyDeviceToDevice, st);
                    (void)hipMemcpyAsync(sh_w13.scale,      w1.scale, sh, hipMemcpyDeviceToDevice, st);
                    (void)hipMemcpyAsync(sh_w13.scale + sh, w3.scale, sh, hipMemcpyDeviceToDevice, st);
                    (void)hipStreamSynchronize(st);
                    res = true;
                }
            }
            hip_free_ptr(w1.w); hip_free_ptr(w1.scale);
            hip_free_ptr(w3.w); hip_free_ptr(w3.scale);
            return res && load_mxfp8(pfx + "w2", kHiddenSize, kSharedInterSize,
                                     0, kHiddenSize, tp_rank * sh_inter_l, sh_inter_l, sh_w2);
        };

        // Top-level weights & RoPE tables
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
            (void)hipMemcpyAsync(W.cos_sin_swa,  h_cos_sin_swa.data(),  h_cos_sin_swa.size() * 4,  hipMemcpyHostToDevice, st);
            (void)hipMemcpyAsync(W.cos_sin_comp, h_cos_sin_comp.data(), h_cos_sin_comp.size() * 4, hipMemcpyHostToDevice, st);
            (void)hipStreamSynchronize(st);
        } else {
            ok.store(false);
        }

        // Stage-owned Target layers [range.start .. range.end)
        for (int l = range.start; l < range.end && ok.load(); ++l) {
            auto& L = W.layers[static_cast<size_t>(l)];
            const std::string p = "layers." + std::to_string(l) + ".";
            L.attn_norm = load_bf16_full(p + "attn_norm.weight",    kHiddenSize, true);
            L.ffn_norm  = load_bf16_full(p + "ffn_norm.weight",     kHiddenSize, true);
            L.q_norm    = load_bf16_full(p + "attn.q_norm.weight",  kQLoraRank,  true);
            L.kv_norm   = load_bf16_full(p + "attn.kv_norm.weight", kKvLoraRank, true);
            if (const SafetensorEntry* se = ckpt.find(p + "attn.attn_sink")) {
                raw.resize(static_cast<size_t>(se->byte_size));
                if (read_bytes(p + "attn.attn_sink", se, 0, se->byte_size, raw.data())) {
                    f32_tmp.resize(kNumHeads);
                    convert_to_f32_cpu(raw.data(), se->dtype, f32_tmp.data(), kNumHeads);
                    L.attn_sink = static_cast<float*>(gpu_alloc(static_cast<size_t>(heads_local) * 4, false, rank, "attn_sink"));
                    if (L.attn_sink) {
                        (void)hipMemcpyAsync(L.attn_sink, f32_tmp.data() + tp_rank * heads_local,
                                             static_cast<size_t>(heads_local) * 4, hipMemcpyHostToDevice, st);
                    }
                }
            }

            if (!load_mxfp8(p + "attn.wq_a", kQLoraRank, kHiddenSize, 0, kQLoraRank, 0, kHiddenSize, L.wq_a)) ok.store(false);
            if (!load_mxfp8(p + "attn.wkv",  kKvLoraRank, kHiddenSize, 0, kKvLoraRank, 0, kHiddenSize, L.wkv)) ok.store(false);
            if (W.use_gfx90a_hsaco && ok.load()) {
                if (!fuse_and_prepack_wqa_wkv(L.wq_a, L.wkv, L.fused_wqa_wkv)) ok.store(false);
            }
            if (!load_mxfp8(p + "attn.wq_b", kNumHeads * kHeadDim, kQLoraRank,
                            tp_rank * heads_local * kHeadDim, heads_local * kHeadDim, 0, kQLoraRank, L.wq_b)) ok.store(false);
            if (W.use_gfx90a_hsaco && ok.load()) {
                if (!prepack_mxfp8_inplace(L.wq_b, 1)) ok.store(false);
            }
            // Grouped wo_a: tensor is [8192, 4096] = 8 independent groups of [1024, 4096]!
            L.wo_a_groups = groups_local;
            for (int g = 0; g < groups_local; ++g) {
                const int global_g = tp_rank * groups_local + g;
                if (!load_mxfp8(p + "attn.wo_a", kOLoraRank, 4096,
                                global_g * kOLoraPerGroup, kOLoraPerGroup, 0, 4096, L.wo_a[static_cast<size_t>(g)])) {
                    ok.store(false);
                } else if (W.use_gfx90a_hsaco) {
                    if (!prepack_mxfp8_inplace(L.wo_a[static_cast<size_t>(g)], 1)) ok.store(false);
                }
            }
            if (!load_mxfp8(p + "attn.wo_b", kHiddenSize, kOLoraRank,
                            0, kHiddenSize, tp_rank * o_lora_local, o_lora_local, L.wo_b)) ok.store(false);
            if (W.use_gfx90a_hsaco && ok.load()) {
                if (!prepack_mxfp8_inplace(L.wo_b, 2)) ok.store(false);
            }

            load_mhc(p + "hc_attn", L.hc_attn, true);
            load_mhc(p + "hc_ffn",  L.hc_ffn,  true);

            // Compressor on KV-source layers (L2, L8, L14 r=2: [wkv;wgate] [1024,5120]; L20 r=1: wkv [512,5120])
            const int kv_si = kv_source_index(l);
            if (kv_si >= 0) {
                L.has_comp   = true;
                L.comp.is_r2 = (kv_si < kNumR2Sources);
                const size_t w_elems = static_cast<size_t>(kKvLoraRank) * kHiddenSize;
                if (L.comp.is_r2) {
                    L.comp.wkv_wgate = gpu_alloc(2ULL * w_elems * 2, false, rank, "comp_wkv_wgate");
                    void* w1 = load_bf16_full(p + "attn.compressor.wkv.weight",   w_elems, true);
                    void* w2 = load_bf16_full(p + "attn.compressor.wgate.weight", w_elems, true);
                    if (L.comp.wkv_wgate && w1 && w2) {
                        (void)hipMemcpyAsync(L.comp.wkv_wgate, w1, w_elems * 2, hipMemcpyDeviceToDevice, st);
                        (void)hipMemcpyAsync(static_cast<uint8_t*>(L.comp.wkv_wgate) + w_elems * 2, w2, w_elems * 2, hipMemcpyDeviceToDevice, st);
                        (void)hipStreamSynchronize(st);
                    } else {
                        ok.store(false);
                    }
                    hip_free_ptr(w1);
                    hip_free_ptr(w2);
                } else {
                    L.comp.wkv_wgate = load_bf16_full(p + "attn.compressor.wkv.weight", w_elems, true);
                }
                L.comp.norm = load_bf16_full(p + "attn.compressor.norm.weight", kKvLoraRank, true);
            }

            // Indexer on L2,8,14,20,24,28,32,36 (wq_b is MXFP8 [4096, 1280]; wk/k_norm ONLY on L2,8,14,20!)
            if (idx_source_index(l) >= 0) {
                L.has_idx = true;
                if (!load_mxfp8(p + "attn.indexer.wq_b", kIdxHeads * kIdxHeadDim, kQLoraRank,
                                0, kIdxHeads * kIdxHeadDim, 0, kQLoraRank, L.idx.wq_b)) ok.store(false);
                if (W.use_gfx90a_hsaco && ok.load()) {
                    if (!prepack_mxfp8_inplace(L.idx.wq_b, 1)) ok.store(false);
                }
                L.idx.weights_proj = load_bf16_full(p + "attn.indexer.weights_proj.weight",
                                                    static_cast<size_t>(kIdxHeads) * kHiddenSize, true);
                if (kv_si >= 0) {
                    L.idx.wk     = load_bf16_full(p + "attn.indexer.wk.weight",
                                                  static_cast<size_t>(kIdxHeadDim) * kKvLoraRank, true);
                    L.idx.k_norm = load_bf16_full(p + "attn.indexer.k_norm.weight", kIdxHeadDim, true);
                }
            }

            // Engram GPU weights on L1 & L14 (only when engram_loaded_)
            if (engram_loaded_ && engram_index(l) >= 0 && ckpt.has(p + "engram.q_weight")) {
                L.has_engram         = true;
                L.engram.q_weight    = load_bf16_full(p + "engram.q_weight", 4ULL * kHiddenSize, true);
                L.engram.k_weight    = load_bf16_full(p + "engram.k_weight", 4ULL * kHiddenSize, true);
                L.engram.wkv_num_grps = 8 / tp_size_;
                for (int g = 0; g < L.engram.wkv_num_grps; ++g) {
                    const int sub_r = g * tp_size_ + tp_rank;
                    if (!load_engram_wkv_grp(p + "engram.wkv", sub_r, L.engram.wkv_grps[static_cast<size_t>(g)])) {
                        ok.store(false);
                    } else if (W.use_gfx90a_hsaco) {
                        if (!prepack_mxfp8_inplace(L.engram.wkv_grps[static_cast<size_t>(g)], 2)) ok.store(false);
                    }
                }
            }

            if (!load_shared_expert(p + "ffn.shared_experts.", L.sh_w13, L.sh_w2)) ok.store(false);
            if (W.use_gfx90a_hsaco && ok.load()) {
                if (!prepack_mxfp8_inplace(L.sh_w13, 1)) ok.store(false);
                if (!prepack_mxfp8_inplace(L.sh_w2,  1)) ok.store(false);
            }

            L.router_w    = load_bf16_full(p + "ffn.gate.weight", static_cast<size_t>(kNumExperts) * kHiddenSize, true);
            if (W.use_gfx90a_hsaco && L.router_w) {
                L.router_w_p16 = gpu_alloc(static_cast<size_t>(kNumExperts) * kHiddenSize * 2ULL, false, rank, "router_p16");
                if (L.router_w_p16) {
                    sybila_prepack_bf16_p16(L.router_w, L.router_w_p16, kNumExperts, kHiddenSize, st);
                    (void)hipStreamSynchronize(st);
                } else {
                    ok.store(false);
                }
            }
            L.router_bias    = load_f32_full(p + "ffn.gate.bias", kNumExperts, false);
            L.router_bias_vl = load_f32_full(p + "ffn.gate.bias_vl", kNumExperts, false);
            if (!load_mxfp4_experts(p + "ffn.experts.", kNumExperts,
                                    L.w13_fp4, L.w13_scale, L.w2_fp4, L.w2_scale,
                                    L.experts_prepacked)) {
                ok.store(false);
            }
        }

        // DSpark 3-layer parallel speculator + Rank-256 Markov head (last stage only!)
        if (has_mtp && is_last && ok.load()) {
            if (W.use_gfx90a_hsaco) {
                const int32_t mtp_n_l = kHiddenSize / tp_size_;
                if (!load_mxfp8("mtp.0.main_proj", kHiddenSize, 3 * kHiddenSize,
                                tp_rank * mtp_n_l, mtp_n_l, 0, 3 * kHiddenSize, W.mtp_main_proj) ||
                    !prepack_mxfp8_inplace(W.mtp_main_proj, 1)) {
                    ok.store(false);
                } else {
                    W.mtp_main_proj_sharded = (tp_size_ > 1);
                }
            } else {
                if (!load_mxfp8("mtp.0.main_proj", kHiddenSize, 3 * kHiddenSize,
                                0, kHiddenSize, 0, 3 * kHiddenSize, W.mtp_main_proj)) ok.store(false);
            }
            W.mtp_main_norm = load_bf16_full("mtp.0.main_norm.weight", kHiddenSize, true);
            W.mtp_out_norm  = load_bf16_full("mtp.2.norm.weight",      kHiddenSize, true);
            if (has_markov) {
                W.markov_embed = load_bf16_full("mtp.2.markov_head.embed.weight",
                                                static_cast<size_t>(kVocabSize) * kMarkovRank, true);
                W.markov_head  = load_bf16_row_shard("mtp.2.markov_head.head.weight",
                                                     vocab_local, kMarkovRank,
                                                     static_cast<size_t>(tp_rank) * static_cast<size_t>(vocab_local));
            }
            uint8_t* ctx3_rw = nullptr;
            uint8_t* ctx3_rs = nullptr;
            if (W.use_gfx90a_hsaco && ok.load()) {
                ctx3_rw = static_cast<uint8_t*>(gpu_alloc(3ULL * kKvLoraRank * kHiddenSize, false, rank, "ctx3_rw"));
                ctx3_rs = static_cast<uint8_t*>(gpu_alloc(3ULL * kKvLoraRank * (kHiddenSize / 32), false, rank, "ctx3_rs"));
                if (!ctx3_rw || !ctx3_rs) ok.store(false);
            }
            for (int dl = 0; dl < kNumDraftLayers && ok.load(); ++dl) {
                auto& D = W.draft_layers[static_cast<size_t>(dl)];
                const std::string dp = "mtp." + std::to_string(dl) + ".";
                D.attn_norm = load_bf16_full(dp + "attn_norm.weight",    kHiddenSize, true);
                D.ffn_norm  = load_bf16_full(dp + "ffn_norm.weight",     kHiddenSize, true);
                D.q_norm    = load_bf16_full(dp + "attn.q_norm.weight",  kQLoraRank,  true);
                D.kv_norm   = load_bf16_full(dp + "attn.kv_norm.weight", kKvLoraRank, true);
                if (const SafetensorEntry* se = ckpt.find(dp + "attn.attn_sink")) {
                    raw.resize(static_cast<size_t>(se->byte_size));
                    if (read_bytes(dp + "attn.attn_sink", se, 0, se->byte_size, raw.data())) {
                        f32_tmp.resize(kNumHeads);
                        convert_to_f32_cpu(raw.data(), se->dtype, f32_tmp.data(), kNumHeads);
                        D.attn_sink = static_cast<float*>(gpu_alloc(static_cast<size_t>(heads_local) * 4, false, rank, "d_sink"));
                        if (D.attn_sink) {
                            (void)hipMemcpyAsync(D.attn_sink, f32_tmp.data() + tp_rank * heads_local,
                                                 static_cast<size_t>(heads_local) * 4, hipMemcpyHostToDevice, st);
                        }
                    }
                }
                if (!load_mxfp8(dp + "attn.wq_a", kQLoraRank, kHiddenSize, 0, kQLoraRank, 0, kHiddenSize, D.wq_a)) ok.store(false);
                if (!load_mxfp8(dp + "attn.wkv",  kKvLoraRank, kHiddenSize, 0, kKvLoraRank, 0, kHiddenSize, D.wkv)) ok.store(false);
                if (W.use_gfx90a_hsaco && ok.load()) {
                    const size_t kv_wb = static_cast<size_t>(kKvLoraRank) * kHiddenSize;
                    const size_t kv_sb = static_cast<size_t>(kKvLoraRank) * (kHiddenSize / 32);
                    (void)hipMemcpyAsync(ctx3_rw + static_cast<size_t>(dl) * kv_wb, D.wkv.w,     kv_wb, hipMemcpyDeviceToDevice, st);
                    (void)hipMemcpyAsync(ctx3_rs + static_cast<size_t>(dl) * kv_sb, D.wkv.scale, kv_sb, hipMemcpyDeviceToDevice, st);
                    (void)hipStreamSynchronize(st);
                    if (!fuse_and_prepack_wqa_wkv(D.wq_a, D.wkv, D.fused_wqa_wkv)) ok.store(false);
                }
                if (!load_mxfp8(dp + "attn.wq_b", kNumHeads * kHeadDim, kQLoraRank,
                                tp_rank * heads_local * kHeadDim, heads_local * kHeadDim, 0, kQLoraRank, D.wq_b)) ok.store(false);
                if (W.use_gfx90a_hsaco && ok.load()) {
                    if (!prepack_mxfp8_inplace(D.wq_b, 1)) ok.store(false);
                }
                D.wo_a_groups = groups_local;
                for (int g = 0; g < groups_local; ++g) {
                    const int global_g = tp_rank * groups_local + g;
                    if (!load_mxfp8(dp + "attn.wo_a", kOLoraRank, 4096,
                                    global_g * kOLoraPerGroup, kOLoraPerGroup, 0, 4096, D.wo_a[static_cast<size_t>(g)])) {
                        ok.store(false);
                    } else if (W.use_gfx90a_hsaco) {
                        if (!prepack_mxfp8_inplace(D.wo_a[static_cast<size_t>(g)], 1)) ok.store(false);
                    }
                }
                if (!load_mxfp8(dp + "attn.wo_b", kHiddenSize, kOLoraRank,
                                0, kHiddenSize, tp_rank * o_lora_local, o_lora_local, D.wo_b)) ok.store(false);
                if (W.use_gfx90a_hsaco && ok.load()) {
                    if (!prepack_mxfp8_inplace(D.wo_b, 2)) ok.store(false);
                }

                load_mhc(dp + "hc_attn", D.hc_attn, true);
                load_mhc(dp + "hc_ffn",  D.hc_ffn,  true);

                if (!load_shared_expert(dp + "ffn.shared_experts.", D.sh_w13, D.sh_w2)) ok.store(false);
                if (W.use_gfx90a_hsaco && ok.load()) {
                    if (!prepack_mxfp8_inplace(D.sh_w13, 1)) ok.store(false);
                    if (!prepack_mxfp8_inplace(D.sh_w2,  1)) ok.store(false);
                }
                D.router_w    = load_bf16_full(dp + "ffn.gate.weight", static_cast<size_t>(kDraftExperts) * kHiddenSize, true);
                if (W.use_gfx90a_hsaco && D.router_w) {
                    D.router_w_p16 = gpu_alloc(static_cast<size_t>(kDraftExperts) * kHiddenSize * 2ULL, false, rank, "d_router_p16");
                    if (D.router_w_p16) {
                        sybila_prepack_bf16_p16(D.router_w, D.router_w_p16, kDraftExperts, kHiddenSize, st);
                        (void)hipStreamSynchronize(st);
                    } else {
                        ok.store(false);
                    }
                }
                D.router_bias = load_f32_full(dp + "ffn.gate.bias", kDraftExperts, false);
                if (!load_mxfp4_experts(dp + "ffn.experts.", kDraftExperts,
                                        D.w13_fp4, D.w13_scale, D.w2_fp4, D.w2_scale,
                                        D.experts_prepacked)) {
                    ok.store(false);
                }
            }
            if (W.use_gfx90a_hsaco && ctx3_rw && ctx3_rs && ok.load()) {
                W.dspark_ctx_wkv3.N         = 3 * kKvLoraRank; // 1536
                W.dspark_ctx_wkv3.K         = kHiddenSize;     // 5120
                W.dspark_ctx_wkv3.block2d   = false;
                W.dspark_ctx_wkv3.layout_nt = 2;
                W.dspark_ctx_wkv3.w     = static_cast<uint8_t*>(gpu_alloc(3ULL * kKvLoraRank * kHiddenSize, false, rank, "ctx3_pw"));
                W.dspark_ctx_wkv3.scale = static_cast<uint8_t*>(gpu_alloc(3ULL * kKvLoraRank * (kHiddenSize / 32), false, rank, "ctx3_ps"));
                if (W.dspark_ctx_wkv3.w && W.dspark_ctx_wkv3.scale) {
                    sybila_prepack_mxfp8_nt2(ctx3_rw, ctx3_rs, W.dspark_ctx_wkv3.w, W.dspark_ctx_wkv3.scale,
                                             1536, kHiddenSize, st);
                    (void)hipStreamSynchronize(st);
                } else {
                    ok.store(false);
                }
            }
            hip_free_ptr(ctx3_rw);
            hip_free_ptr(ctx3_rs);
        }

        hip_free_ptr(tmp_fp4_w);
        hip_free_ptr(tmp_fp4_s);

        if (ok.load()) {
            collect_weight_slots(rank);
        }
    });

    if (!ok.load()) {
        free_weights(ctx);
        return false;
    }

    weights_loaded_        = true;
    dspark_loaded_         = has_mtp;
    markov_loaded_         = has_markov;
    sleep_mgr_.sleep_level = 0;
    const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    const bool hsaco_on = weights_[0].use_gfx90a_hsaco;
    const size_t hsaco_cnt = (weights_[0].hsaco.registry) ? weights_[0].hsaco.registry->size() : 0;
    std::fprintf(stderr,
        "[sybila][dsv41] Weights loaded in %.2fs: PP=%d x TP=%d (EP=%d) backend=%s hsaco=%d (%zu kernels) dspark=%d markov=%d engram=%d\n",
        dt, pp_size_, tp_size_, ep_size_, sybila_kernel_active_backend(),
        hsaco_on ? 1 : 0, hsaco_cnt,
        dspark_loaded_ ? 1 : 0, markov_loaded_ ? 1 : 0, engram_loaded_ ? 1 : 0);
    return true;
}

void Dsv41Arch::collect_weight_slots(int rank) {
    sleep_mgr_.clear_rank(rank);
    auto& slots = sleep_mgr_.slots[rank];

    auto& W = weights_[static_cast<size_t>(rank)];
    const int tp           = std::max(1, tp_size_);
    const bool ep_active   = (ep_size_ > 1 && ep_size_ == tp);
    const int heads_local  = kNumHeads / tp;
    const int vocab_local  = kVocabSize / tp;
    const int moe_inter_l  = ep_active ? kMoeInterSize : (kMoeInterSize / tp);
    const int local_tgt_e  = ep_active ? (kNumExperts / ep_size_) : kNumExperts;
    const int local_dft_e  = ep_active ? (kDraftExperts / ep_size_) : kDraftExperts;

    auto add_if = [&](auto*& field, size_t bytes) {
        if (field != nullptr && bytes > 0) {
            slots.push_back(TrackedWeightBuf::make(field, bytes));
        }
    };
    auto add_mxfp8 = [&](Mxfp8Weight& mw) {
        if (mw.N <= 0 || mw.K <= 0) return;
        add_if(mw.w,     static_cast<size_t>(mw.N) * static_cast<size_t>(mw.K));
        add_if(mw.scale, static_cast<size_t>(mw.N) * static_cast<size_t>(mw.K / 32));
    };
    auto add_mhc = [&](MhcWeights& hc) {
        add_if(hc.fn,    24ULL * kMhcTotalDim * sizeof(float));
        add_if(hc.base,  24ULL * sizeof(float));
        add_if(hc.scale, 3ULL * sizeof(float));
    };

    add_if(W.embed_w,       static_cast<size_t>(vocab_local) * kHiddenSize * 2ULL);
    add_if(W.final_norm_w,  static_cast<size_t>(kHiddenSize) * 2ULL);
    add_if(W.lm_head_w,     static_cast<size_t>(vocab_local) * kHiddenSize * 2ULL);
    add_if(W.cos_sin_swa,   static_cast<size_t>(max_pos_) * kRopeDim * sizeof(float));
    add_if(W.cos_sin_comp,  static_cast<size_t>(max_pos_) * kRopeDim * sizeof(float));
    add_mxfp8(W.mtp_main_proj);
    add_mxfp8(W.dspark_ctx_wkv3);
    add_if(W.mtp_main_norm, static_cast<size_t>(kHiddenSize) * 2ULL);
    add_if(W.mtp_out_norm,  static_cast<size_t>(kHiddenSize) * 2ULL);
    add_if(W.markov_embed,  static_cast<size_t>(kVocabSize) * kMarkovRank * 2ULL);
    add_if(W.markov_head,   static_cast<size_t>(vocab_local) * kMarkovRank * 2ULL);
    add_if(W.fp4_lut,       256ULL * sizeof(uint32_t));

    const size_t w13_e_b = static_cast<size_t>(2 * moe_inter_l) * (kHiddenSize / 2);
    const size_t s13_e_b = static_cast<size_t>(2 * moe_inter_l) * (kHiddenSize / 32);
    const size_t w2_e_b  = static_cast<size_t>(kHiddenSize) * static_cast<size_t>(moe_inter_l / 2);
    const size_t s2_e_b  = static_cast<size_t>(kHiddenSize) * static_cast<size_t>(moe_inter_l / 32);

    for (auto& L : W.layers) {
        add_if(L.attn_norm,  static_cast<size_t>(kHiddenSize) * 2ULL);
        add_if(L.ffn_norm,   static_cast<size_t>(kHiddenSize) * 2ULL);
        add_if(L.q_norm,     static_cast<size_t>(kQLoraRank) * 2ULL);
        add_if(L.kv_norm,    static_cast<size_t>(kKvLoraRank) * 2ULL);
        add_if(L.attn_sink,  static_cast<size_t>(heads_local) * sizeof(float));
        add_mxfp8(L.wq_a);
        add_mxfp8(L.wkv);
        add_mxfp8(L.fused_wqa_wkv);
        add_mxfp8(L.wq_b);
        for (auto& wg : L.wo_a) add_mxfp8(wg);
        add_mxfp8(L.wo_b);
        add_mhc(L.hc_attn);
        add_mhc(L.hc_ffn);
        add_if(L.comp.wkv_wgate, (L.comp.is_r2 ? 2ULL : 1ULL) * kKvLoraRank * kHiddenSize * 2ULL);
        add_if(L.comp.norm,      static_cast<size_t>(kKvLoraRank) * 2ULL);
        add_mxfp8(L.idx.wq_b);
        add_if(L.idx.weights_proj, static_cast<size_t>(kIdxHeads) * kHiddenSize * 2ULL);
        add_if(L.idx.wk,           static_cast<size_t>(kIdxHeadDim) * kKvLoraRank * 2ULL);
        add_if(L.idx.k_norm,       static_cast<size_t>(kIdxHeadDim) * 2ULL);
        for (auto& eg : L.engram.wkv_grps) add_mxfp8(eg);
        add_if(L.engram.q_weight, 4ULL * kHiddenSize * 2ULL);
        add_if(L.engram.k_weight, 4ULL * kHiddenSize * 2ULL);
        add_mxfp8(L.sh_w13);
        add_mxfp8(L.sh_w2);
        add_if(L.router_w,       static_cast<size_t>(kNumExperts) * kHiddenSize * 2ULL);
        add_if(L.router_w_p16,   static_cast<size_t>(kNumExperts) * kHiddenSize * 2ULL);
        add_if(L.router_bias,    static_cast<size_t>(kNumExperts) * sizeof(float));
        add_if(L.router_bias_vl, static_cast<size_t>(kNumExperts) * sizeof(float));
        add_if(L.w13_fp4,        static_cast<size_t>(local_tgt_e) * w13_e_b);
        add_if(L.w13_scale,      static_cast<size_t>(local_tgt_e) * s13_e_b);
        add_if(L.w2_fp4,         static_cast<size_t>(local_tgt_e) * w2_e_b);
        add_if(L.w2_scale,       static_cast<size_t>(local_tgt_e) * s2_e_b);
    }

    for (auto& D : W.draft_layers) {
        add_if(D.attn_norm,  static_cast<size_t>(kHiddenSize) * 2ULL);
        add_if(D.ffn_norm,   static_cast<size_t>(kHiddenSize) * 2ULL);
        add_if(D.q_norm,     static_cast<size_t>(kQLoraRank) * 2ULL);
        add_if(D.kv_norm,    static_cast<size_t>(kKvLoraRank) * 2ULL);
        add_if(D.attn_sink,  static_cast<size_t>(heads_local) * sizeof(float));
        add_mxfp8(D.wq_a);
        add_mxfp8(D.wkv);
        add_mxfp8(D.fused_wqa_wkv);
        add_mxfp8(D.wq_b);
        for (auto& wg : D.wo_a) add_mxfp8(wg);
        add_mxfp8(D.wo_b);
        add_mhc(D.hc_attn);
        add_mhc(D.hc_ffn);
        add_mxfp8(D.sh_w13);
        add_mxfp8(D.sh_w2);
        add_if(D.router_w,     static_cast<size_t>(kDraftExperts) * kHiddenSize * 2ULL);
        add_if(D.router_w_p16, static_cast<size_t>(kDraftExperts) * kHiddenSize * 2ULL);
        add_if(D.router_bias,  static_cast<size_t>(kDraftExperts) * sizeof(float));
        add_if(D.w13_fp4,      static_cast<size_t>(local_dft_e) * w13_e_b);
        add_if(D.w13_scale,    static_cast<size_t>(local_dft_e) * s13_e_b);
        add_if(D.w2_fp4,       static_cast<size_t>(local_dft_e) * w2_e_b);
        add_if(D.w2_scale,     static_cast<size_t>(local_dft_e) * s2_e_b);
    }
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

    // Pinned host staging buffers for zero-sync HIPGraph-safe Engram H2D (ring-slotted for PP waves!)
    if (engram_loaded_) {
        const int ring = (pp_size_ > 1) ? std::max(4, pp_size_ * 2) : 2;
        const int cap  = (pp_size_ > 1)
            ? std::max(ctx.arena[0].max_dec_toks, 256)
            : std::max(ctx.arena[0].max_toks, 1);
        (void)hipSetDevice(ctx.cfg.device_ids[0]);
        if (hipHostMalloc(&engram_pin_l1_,   static_cast<size_t>(ring) * static_cast<size_t>(cap) * kEngramLookupDim * 2) == hipSuccess &&
            hipHostMalloc(&engram_pin_l14_,  static_cast<size_t>(ring) * static_cast<size_t>(cap) * kEngramLookupDim * 2) == hipSuccess &&
            hipHostMalloc(&engram_pin_mask_, static_cast<size_t>(ring) * 2ULL * static_cast<size_t>(cap)) == hipSuccess) {
            engram_pin_cap_     = cap;
            engram_pin_ring_    = ring;
            engram_pin_idx_l1_  = 0;
            engram_pin_idx_l14_ = 0;
        }
    }

    std::atomic<bool> ok{true};
    ctx.parallel_for_ranks([&](int rank) {
        const int stage    = ctx.stage_of(rank);
        const bool is_last = ctx.is_last_stage(rank);
        const StageLayerRange range = layer_range_for_stage(kNumTargetLayers, pp_size_, stage);

        (void)hipSetDevice(ctx.cfg.device_ids[static_cast<size_t>(rank)]);
        auto& P  = pools_[static_cast<size_t>(rank)];
        auto& ar = ctx.arena[rank];

        P.max_reqs           = max_reqs;
        P.max_blocks         = max_blocks;
        P.max_blocks_per_req = max_blocks_per_req;
        P.prefix_cache_slots = prefix_cache_slots;
        P.swa_ring_blocks    = 8; // 256 slots/req >= 128 + K + slack

        scratch_[static_cast<size_t>(rank)] =
            plan_scratch(ar.arch_scratch, ctx.tp_size, ctx.cfg.ep_size, ar.max_toks, ar.max_dec_toks);
        {
            const auto& sc = scratch_[static_cast<size_t>(rank)];
            if (sc.hsaco_fsk_done_cnt) (void)hipMemset(sc.hsaco_fsk_done_cnt, 0, 64 * sizeof(uint32_t));
            if (sc.dedup_plan.router_done_cnt) (void)hipMemset(sc.dedup_plan.router_done_cnt, 0, 16 * sizeof(uint32_t));
            if (sc.mhc_done_cnt)       (void)hipMemset(sc.mhc_done_cnt, 0, 16 * sizeof(uint32_t));
            if (sc.attn_done)          (void)hipMemset(sc.attn_done, 0, static_cast<size_t>(std::max(ar.max_dec_toks, 64)) * sizeof(uint32_t));
        }

        const size_t bt_bytes = static_cast<size_t>(max_reqs) * static_cast<size_t>(max_blocks_per_req) * 4;
        P.block_table       = static_cast<int32_t*>(gpu_alloc(bt_bytes, true, rank, "bt"));
        P.batch_block_table = static_cast<int32_t*>(gpu_alloc(bt_bytes, true, rank, "batch_bt"));
        P.committed_slot    = static_cast<int32_t*>(gpu_alloc(static_cast<size_t>(max_reqs) * 4, true, rank, "cslot"));
        P.req_seq_lens      = static_cast<int32_t*>(gpu_alloc(static_cast<size_t>(max_reqs) * 4, true, rank, "seqlens"));
        if (!P.block_table || !P.batch_block_table || !P.committed_slot || !P.req_seq_lens) {
            ok.store(false);
            return;
        }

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

        // ONLY 4 KV-source & 4 Index-K caches (L2, L8, L14 r=2 @ bs=32; L20 r=1 @ bs=64)!
        // L24..36 read L20's idx_kv_val[3] / idx_kv_sc[3]!
        for (int s = 0; s < kNumKvSources; ++s) {
            if (!range.contains(kKvSourceLayers[s])) continue;
            const int bs = (s < kNumR2Sources) ? kCompR2BlockSize : kCompR1BlockSize;
            P.comp_kv[static_cast<size_t>(s)] = static_cast<uint8_t*>(gpu_alloc(
                static_cast<size_t>(max_blocks) * static_cast<size_t>(bs) * kKvFp8TokBytes, true, rank, "comp_kv"));
            P.idx_kv_val[static_cast<size_t>(s)] = static_cast<uint8_t*>(gpu_alloc(
                static_cast<size_t>(max_blocks) * static_cast<size_t>(bs) * kIdxHeadDim, true, rank, "idx_val"));
            P.idx_kv_sc[static_cast<size_t>(s)]  = static_cast<float*>(gpu_alloc(
                static_cast<size_t>(max_blocks) * static_cast<size_t>(bs) * sizeof(float), true, rank, "idx_sc"));
            if (!P.comp_kv[static_cast<size_t>(s)] ||
                !P.idx_kv_val[static_cast<size_t>(s)] ||
                !P.idx_kv_sc[static_cast<size_t>(s)]) {
                ok.store(false);
                return;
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
                ok.store(false);
                return;
            }
        }

        if (prefix_cache_slots > 0 && owns_any_r2) {
            const size_t pc_bytes = static_cast<size_t>(prefix_cache_slots) * kNumR2Sources *
                                    kTailRingSlots * kKvLoraRank * sizeof(float);
            P.pc_r2_tail_kv    = static_cast<float*>(gpu_alloc(pc_bytes, true, rank, "pc_r2_kv"));
            P.pc_r2_tail_score = static_cast<float*>(gpu_alloc(pc_bytes, true, rank, "pc_r2_sc"));
            if (!P.pc_r2_tail_kv || !P.pc_r2_tail_score) { ok.store(false); return; }
        }

        const bool stage_has_engram = engram_loaded_ &&
            (range.contains(kEngramLayerIds[0]) || range.contains(kEngramLayerIds[1]));
        if (stage_has_engram) {
            P.engram_send_buf   = gpu_alloc_fg(static_cast<size_t>(ar.max_toks) * kEngramSendStride * 2, true, rank, "eng_send");
            P.engram_gather_buf = gpu_alloc_fg(8ULL * static_cast<size_t>(ar.max_toks) * kEngramSendStride * 2, true, rank, "eng_gath");
            if (!P.engram_send_buf || !P.engram_gather_buf) { ok.store(false); return; }
        }

        // mHC zero/eye helpers (used for post-Engram collapse & PP stage entry!)
        if (stage_has_engram || (pp_size_ > 1 && stage > 0)) {
            const size_t mt = static_cast<size_t>(std::max(ar.max_toks, 1));
            P.mhc_zero_x = gpu_alloc(mt * kHiddenSize * 2ULL, true, rank, "mhc_zero_x");
            P.mhc_zero4  = static_cast<float*>(gpu_alloc(mt * 4ULL * sizeof(float), true, rank, "mhc_zero4"));
            P.mhc_eye16  = static_cast<float*>(gpu_alloc(mt * 16ULL * sizeof(float), false, rank, "mhc_eye16"));
            if (!P.mhc_zero_x || !P.mhc_zero4 || !P.mhc_eye16) { ok.store(false); return; }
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

        // Pre-warm per-device MLA multi-CTA split-K radix scratch BEFORE hipGraph capture!
        // P.req_seq_lens[0] == 0 so this is a ~10 us no-op kernel that initializes the
        // immortal lazy scratch buffer on every GPU rank before any graph capture begins.
        {
            const auto& sc = scratch_[static_cast<size_t>(rank)];
            if (ar.indexer_scratch != nullptr &&
                ar.indexer_scratch_bytes >= 32768ULL * sizeof(float) &&
                P.max_reqs > 0 && P.max_blocks_per_req > 0 &&
                sc.topk_ragged != nullptr && sc.topk_indptr != nullptr && sc.topk_lens != nullptr) {
                sybila_mla_topk_512_decode_and_pack(
                    static_cast<const float*>(ar.indexer_scratch),
                    P.req_seq_lens, nullptr, P.committed_slot, P.block_table,
                    sc.topk_ragged, sc.topk_indptr, sc.topk_lens,
                    /*stride0=*/32768, P.max_blocks_per_req, kCompR1BlockSize,
                    /*num_rows=*/1, /*next_n=*/1, ctx.main_streams[rank]);
                (void)hipStreamSynchronize(ctx.main_streams[rank]);
            }
        }
    });

    if (!ok.load()) {
        free_state_pools(ctx);
        return false;
    }
    return true;
}

void Dsv41Arch::free_state_pools(GpuContext& ctx) {
    if (engram_pin_l1_)   { (void)hipHostFree(engram_pin_l1_);   engram_pin_l1_   = nullptr; }
    if (engram_pin_l14_)  { (void)hipHostFree(engram_pin_l14_);  engram_pin_l14_  = nullptr; }
    if (engram_pin_mask_) { (void)hipHostFree(engram_pin_mask_); engram_pin_mask_ = nullptr; }
    engram_pin_cap_     = 0;
    engram_pin_ring_    = 1;
    engram_pin_idx_l1_  = 0;
    engram_pin_idx_l14_ = 0;

    ctx.parallel_for_ranks([&](int rank) {
        (void)hipSetDevice(ctx.cfg.device_ids[static_cast<size_t>(rank)]);
        auto& P = pools_[static_cast<size_t>(rank)];
        hip_free_ptr(P.block_table);
        hip_free_ptr(P.batch_block_table);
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
        hip_free_ptr(P.mhc_zero_x);
        hip_free_ptr(P.mhc_zero4);
        hip_free_ptr(P.mhc_eye16);
        P = RankStatePool{};
        scratch_[static_cast<size_t>(rank)] = ArchScratchView{};
    });
}

void Dsv41Arch::free_weights(GpuContext& ctx) {
    engram_host_.close_all();

    ctx.parallel_for_ranks([&](int rank) {
        (void)hipSetDevice(ctx.cfg.device_ids[static_cast<size_t>(rank)]);
        auto& W = weights_[static_cast<size_t>(rank)];

        auto free_fp8 = [](Mxfp8Weight& w) { hip_free_ptr(w.w); hip_free_ptr(w.scale); w = Mxfp8Weight{}; };

        hip_free_ptr(W.embed_w);
        hip_free_ptr(W.final_norm_w);
        hip_free_ptr(W.lm_head_w);
        hip_free_ptr(W.cos_sin_swa);
        hip_free_ptr(W.cos_sin_comp);
        free_fp8(W.mtp_main_proj);
        free_fp8(W.dspark_ctx_wkv3);
        hip_free_ptr(W.mtp_main_norm);
        hip_free_ptr(W.mtp_out_norm);
        hip_free_ptr(W.markov_embed);
        hip_free_ptr(W.markov_head);
        hip_free_ptr(W.fp4_lut);

        for (auto& L : W.layers) {
            hip_free_ptr(L.attn_norm); hip_free_ptr(L.ffn_norm);
            hip_free_ptr(L.q_norm);    hip_free_ptr(L.kv_norm);
            hip_free_ptr(L.attn_sink);
            free_fp8(L.wq_a); free_fp8(L.wkv); free_fp8(L.fused_wqa_wkv); free_fp8(L.wq_b);
            for (auto& wg : L.wo_a) free_fp8(wg);
            free_fp8(L.wo_b);
            hip_free_ptr(L.hc_attn.fn); hip_free_ptr(L.hc_attn.base); hip_free_ptr(L.hc_attn.scale);
            hip_free_ptr(L.hc_ffn.fn);  hip_free_ptr(L.hc_ffn.base);  hip_free_ptr(L.hc_ffn.scale);
            hip_free_ptr(L.comp.wkv_wgate); hip_free_ptr(L.comp.norm);
            free_fp8(L.idx.wq_b); hip_free_ptr(L.idx.weights_proj);
            hip_free_ptr(L.idx.wk); hip_free_ptr(L.idx.k_norm);
            for (auto& eg : L.engram.wkv_grps) free_fp8(eg);
            hip_free_ptr(L.engram.q_weight); hip_free_ptr(L.engram.k_weight);
            free_fp8(L.sh_w13); free_fp8(L.sh_w2);
            hip_free_ptr(L.router_w); hip_free_ptr(L.router_w_p16);
            hip_free_ptr(L.router_bias); hip_free_ptr(L.router_bias_vl);
            hip_free_ptr(L.w13_fp4);  hip_free_ptr(L.w13_scale);
            hip_free_ptr(L.w2_fp4);   hip_free_ptr(L.w2_scale);
        }
        for (auto& D : W.draft_layers) {
            hip_free_ptr(D.attn_norm); hip_free_ptr(D.ffn_norm);
            hip_free_ptr(D.q_norm);    hip_free_ptr(D.kv_norm);
            hip_free_ptr(D.attn_sink);
            free_fp8(D.wq_a); free_fp8(D.wkv); free_fp8(D.fused_wqa_wkv); free_fp8(D.wq_b);
            for (auto& wg : D.wo_a) free_fp8(wg);
            free_fp8(D.wo_b);
            hip_free_ptr(D.hc_attn.fn); hip_free_ptr(D.hc_attn.base); hip_free_ptr(D.hc_attn.scale);
            hip_free_ptr(D.hc_ffn.fn);  hip_free_ptr(D.hc_ffn.base);  hip_free_ptr(D.hc_ffn.scale);
            free_fp8(D.sh_w13); free_fp8(D.sh_w2);
            hip_free_ptr(D.router_w); hip_free_ptr(D.router_w_p16); hip_free_ptr(D.router_bias);
            hip_free_ptr(D.w13_fp4);  hip_free_ptr(D.w13_scale);
            hip_free_ptr(D.w2_fp4);   hip_free_ptr(D.w2_scale);
        }
        if (W.hsaco.registry)  { W.hsaco.registry->unload_all(); W.hsaco.registry.reset(); }
        if (W.hsaco.mod_mxfp8) { (void)hipModuleUnload(W.hsaco.mod_mxfp8); W.hsaco.mod_mxfp8 = nullptr; }
        if (W.hsaco.mod_bf16)  { (void)hipModuleUnload(W.hsaco.mod_bf16);  W.hsaco.mod_bf16  = nullptr; }
        W = RankWeights{};
        sleep_mgr_.clear_rank(rank);
    });
    weights_loaded_        = false;
    dspark_loaded_         = false;
    markov_loaded_         = false;
    engram_loaded_         = false;
    sleep_mgr_.sleep_level = 0;
}

void Dsv41Arch::free_resources(GpuContext& ctx) {
    free_state_pools(ctx);
    free_weights(ctx);
    pp_size_     = 1;
    ep_size_     = 1;
    total_ranks_ = 1;
}

bool Dsv41Arch::sleep_weights(GpuContext& ctx, int level) {
    return sleep_mgr_.sleep(
        ctx, "dsv41", total_ranks_, tp_size_, weights_loaded_, level,
        [this](GpuContext& c) { free_weights(c); });
}

bool Dsv41Arch::wake_weights(GpuContext& ctx, SafetensorsIndex* ckpt_for_l2) {
    return sleep_mgr_.wake(
        ctx, "dsv41", total_ranks_, ckpt_for_l2,
        [this](GpuContext& c, SafetensorsIndex& ckpt) { return load_weights(c, ckpt); });
}

int32_t* Dsv41Arch::block_table_dev(int rank) const { return pools_[static_cast<size_t>(rank)].block_table; }
int32_t* Dsv41Arch::committed_slot_dev(int rank) const { return pools_[static_cast<size_t>(rank)].committed_slot; }
int32_t* Dsv41Arch::req_seq_lens_dev(int rank) const { return pools_[static_cast<size_t>(rank)].req_seq_lens; }
void* Dsv41Arch::final_hidden_for_spec_dev(int rank) const { return scratch_[static_cast<size_t>(rank)].aux_staging; }

// ============================================================================
// HIPGraph-Safe Host Pre-Step Engram Staging (Zero Stream Sync inside Graph!)
// ============================================================================

void Dsv41Arch::prepare_host_step(GpuContext& ctx,
                                  const int32_t* input_ids,
                                  const int64_t* positions,
                                  const int32_t* tok_req_slots,
                                  int num_tokens,
                                  bool use_dec_streams,
                                  int target_stage) {
    if (!engram_loaded_ || num_tokens <= 0 || !input_ids) return;

    bool need_l1  = true;
    bool need_l14 = true;
    if (target_stage >= 0) {
        const StageLayerRange range = layer_range_for_stage(kNumTargetLayers, pp_size_, target_stage);
        need_l1  = range.contains(kEngramLayerIds[0]);
        need_l14 = range.contains(kEngramLayerIds[1]);
        if (!need_l1 && !need_l14) return;
    }

    const bool use_pinned = (engram_pin_l1_ != nullptr && engram_pin_l14_ != nullptr &&
                             engram_pin_mask_ != nullptr && num_tokens <= engram_pin_cap_ &&
                             engram_pin_ring_ >= 1);
    std::vector<uint16_t> fb_l1, fb_l14;
    std::vector<uint8_t>  fb_mask_l1, fb_mask_l14;
    uint16_t* buf_l1   = nullptr;
    uint16_t* buf_l14  = nullptr;
    uint8_t*  msk_l1   = nullptr;
    uint8_t*  msk_l14  = nullptr;

    if (use_pinned) {
        const size_t emb_stride = static_cast<size_t>(engram_pin_cap_) * kEngramLookupDim;
        const size_t msk_stride = static_cast<size_t>(engram_pin_cap_);
        const size_t ring_sz    = static_cast<size_t>(engram_pin_ring_);
        if (need_l1) {
            const int slot = engram_pin_idx_l1_ % engram_pin_ring_;
            engram_pin_idx_l1_ = (slot + 1) % engram_pin_ring_;
            buf_l1 = engram_pin_l1_ + static_cast<size_t>(slot) * emb_stride;
            msk_l1 = engram_pin_mask_ + static_cast<size_t>(slot) * msk_stride;
        }
        if (need_l14) {
            const int slot = engram_pin_idx_l14_ % engram_pin_ring_;
            engram_pin_idx_l14_ = (slot + 1) % engram_pin_ring_;
            buf_l14 = engram_pin_l14_ + static_cast<size_t>(slot) * emb_stride;
            msk_l14 = engram_pin_mask_ + (ring_sz + static_cast<size_t>(slot)) * msk_stride;
        }
    } else {
        if (need_l1) {
            fb_l1.resize(static_cast<size_t>(num_tokens) * kEngramLookupDim);
            fb_mask_l1.resize(static_cast<size_t>(num_tokens));
            buf_l1 = fb_l1.data();
            msk_l1 = fb_mask_l1.data();
        }
        if (need_l14) {
            fb_l14.resize(static_cast<size_t>(num_tokens) * kEngramLookupDim);
            fb_mask_l14.resize(static_cast<size_t>(num_tokens));
            buf_l14 = fb_l14.data();
            msk_l14 = fb_mask_l14.data();
        }
    }

    if (need_l1 && need_l14) {
        std::thread t14([&]() {
            engram_host_.gather_layer_host(1, input_ids, positions, tok_req_slots, num_tokens, buf_l14, msk_l14);
        });
        engram_host_.gather_layer_host(0, input_ids, positions, tok_req_slots, num_tokens, buf_l1, msk_l1);
        t14.join();
    } else if (need_l1) {
        engram_host_.gather_layer_host(0, input_ids, positions, tok_req_slots, num_tokens, buf_l1, msk_l1);
    } else if (need_l14) {
        engram_host_.gather_layer_host(1, input_ids, positions, tok_req_slots, num_tokens, buf_l14, msk_l14);
    }

    const size_t emb_bytes = static_cast<size_t>(num_tokens) * kEngramLookupDim * sizeof(uint16_t);
    const size_t msk_bytes = static_cast<size_t>(num_tokens);
    auto upload_rank = [&](int rank) {
        const StageLayerRange range = layer_range_for_stage(kNumTargetLayers, pp_size_, ctx.stage_of(rank));
        const bool owns_l1  = need_l1  && range.contains(kEngramLayerIds[0]);
        const bool owns_l14 = need_l14 && range.contains(kEngramLayerIds[1]);
        if (!owns_l1 && !owns_l14) return;
        const auto& sc = scratch_[static_cast<size_t>(rank)];
        const hipStream_t st =
            (use_dec_streams && ctx.track_a_streams_ready && ctx.main_dec_streams[rank])
                ? ctx.main_dec_streams[rank]
                : ctx.main_streams[rank];
        if (owns_l1) {
            (void)hipMemcpyAsync(sc.engram_host_d_l1, buf_l1, emb_bytes, hipMemcpyHostToDevice, st);
        }
        if (owns_l14) {
            (void)hipMemcpyAsync(sc.engram_host_d_l14, buf_l14, emb_bytes, hipMemcpyHostToDevice, st);
        }
        const uint8_t* msk_src = owns_l1 ? msk_l1 : msk_l14;
        (void)hipMemcpyAsync(sc.engram_mask, msk_src, msk_bytes, hipMemcpyHostToDevice, st);
        if (!use_pinned) (void)hipStreamSynchronize(st);
    };
    if (target_stage >= 0) {
        ctx.parallel_for_stage(target_stage, upload_rank);
    } else {
        ctx.parallel_for_ranks(upload_rank);
    }
}

// ============================================================================
// MXFP8 / BF16 / MXFP4 Level-3 gfx90a HSACO + Portable Tier-0/1 Dispatchers
// ============================================================================

void Dsv41Arch::run_mxfp8_linear(
    GpuContext& ctx, int rank,
    const void* x_bf16, const Mxfp8Weight& w, void* out_bf16,
    int M, hipStream_t stream
) const {
    if (M <= 0 || w.N <= 0 || w.K <= 0 || !w.w || !w.scale) return;
    auto& sc = scratch_[static_cast<size_t>(rank)];
    const auto& W = weights_[static_cast<size_t>(rank)];

    if (w.layout_nt > 0) {
        if (M <= 16 && W.use_gfx90a_hsaco && W.hsaco.registry) {
            const auto& reg = *W.hsaco.registry;
            auto launch_std = [&](const char* stem, uint32_t gx, uint32_t gy, uint32_t bx) -> bool {
                hipFunction_t fn = reg.get(stem);
                if (!fn) return false;
                sybila::hsaco::DecodeMxfp8Args a{};
                a.x       = reinterpret_cast<uint64_t>(x_bf16);
                a.w_p     = reinterpret_cast<uint64_t>(w.w);
                a.s_p     = reinterpret_cast<uint64_t>(w.scale);
                a.out_ptr = reinterpret_cast<uint64_t>(out_bf16);
                a.M       = M;
                (void)sybila::hsaco::HsacoRegistry::launch(fn, gx, gy, 1, bx, 1, 1, 0, stream, a);
                return true;
            };
            if (w.layout_nt == 1 && w.N == 4096 && w.K == 1280) {
                if (launch_std(M <= 8 ? "mxfp8_nt1_4096x1280_w4_g1_m8_v21_kp"
                                      : "mxfp8_nt1_4096x1280_w4_g1_m16_v21_kp", 256, 1, 256)) return;
            } else if (w.layout_nt == 1 && w.N == 1024 && w.K == 4096) {
                if (launch_std(M <= 8 ? "mxfp8_nt1_1024x4096_w8_g1_m8_v22_kp"
                                      : "mxfp8_nt1_1024x4096_w8_g1_m16_v22_kp", 64, 1, 512)) return;
            } else if (w.layout_nt == 2 && w.N == 5120 && w.K == 1024) {
                if (launch_std(M <= 8 ? "mxfp8v2_5120x1024_w4_g1_m8_v22_kp"
                                      : "mxfp8v2_5120x1024_w4_g1_m16_v22_kp", 160, 1, 256)) return;
            } else if (w.layout_nt == 1 && w.N == 5120 && w.K == 288) {
                if (launch_std(M <= 8 ? "mxfp8_nt1_5120x288_w3_g1_m8_v21_kp"
                                      : "mxfp8_nt1_5120x288_w3_g1_m16_v21_kp", 320, 1, 192)) return;
            } else if (w.layout_nt == 2 && w.N == 3200 && w.K == 6144) {
                if (launch_std(M <= 8 ? "mxfp8v2_3200x6144_w8_g1_m8_v21_kp"
                                      : "mxfp8v2_3200x6144_w8_g1_m16_v21_kp", 100, 1, 512)) return;
            } else if (w.layout_nt == 1 && w.N == 640 && w.K == 15360 &&
                       sc.hsaco_splitk_f32 && sc.hsaco_fsk_done_cnt) {
                const char* stem = (M <= 8) ? "mxfp8_nt1_640x15360_w4_g5_m8_fsk_v21_kp"
                                            : "mxfp8_nt1_640x15360_w4_g5_m16_fsk_v21_kp";
                if (hipFunction_t fn = reg.get(stem)) {
                    sybila::hsaco::DecodeMxfp8FusedSkArgs fa{};
                    fa.x            = reinterpret_cast<uint64_t>(x_bf16);
                    fa.w_p          = reinterpret_cast<uint64_t>(w.w);
                    fa.s_p          = reinterpret_cast<uint64_t>(w.scale);
                    fa.out_ptr      = reinterpret_cast<uint64_t>(out_bf16);
                    fa.M            = M;
                    fa.partial_ptr  = reinterpret_cast<uint64_t>(sc.hsaco_splitk_f32);
                    fa.done_cnt_ptr = reinterpret_cast<uint64_t>(sc.hsaco_fsk_done_cnt);
                    (void)sybila::hsaco::HsacoRegistry::launch(fn, 40, 5, 1, 256, 1, 1, 0, stream, fa);
                    return;
                }
            }
        }
        if (M <= 128) {
            sybila_gemm_mxfp8_packed_medm(
                x_bf16, w.w, w.scale, out_bf16, M, w.N, w.K, w.layout_nt, /*out_is_f32=*/0, stream);
            return;
        }
        sybila_dequant_mxfp8_packed_to_bf16(w.w, w.scale, sc.dequant_w_buf, w.N, w.K, w.layout_nt, stream);
        ctx.rocblas[rank].set_stream(stream);
        ctx.rocblas[rank].gemm_bf16_nt(x_bf16, sc.dequant_w_buf, out_bf16, M, w.N, w.K, /*out_f32=*/false);
        return;
    }

    if (M <= 32) {
        sybila_gemm_mxfp8_small_m(
            x_bf16, w.w, w.scale, out_bf16,
            M, w.N, w.K,
            /*out_is_f32=*/0, /*act_mode=*/0, /*act_param=*/0.0f,
            /*nt_weights=*/(M <= 8 ? 1 : 0), stream);
    } else {
        sybila_dequant_mxfp8_to_bf16(w.w, w.scale, sc.dequant_w_buf, w.N, w.K, w.block2d ? 1 : 0, stream);
        ctx.rocblas[rank].set_stream(stream);
        ctx.rocblas[rank].gemm_bf16_nt(x_bf16, sc.dequant_w_buf, out_bf16, M, w.N, w.K, /*out_f32=*/false);
    }
}

void Dsv41Arch::run_mxfp8_wqa_wkv(
    GpuContext& ctx, int rank,
    const void* x_bf16, const Mxfp8Weight& fused_w,
    const Mxfp8Weight& wq_a, const Mxfp8Weight& wkv,
    const void* q_norm_w, const void* kv_norm_w,
    void* q_out_bf16, void* kv_out_bf16,
    void* swa_cache, const int64_t* swa_slots,
    const int64_t* positions, const float* cos_sin,
    int M, int block_size, int64_t blk_stride,
    bool& out_fused_swa_done, hipStream_t stream
) const {
    out_fused_swa_done = false;
    if (M <= 0) return;
    auto& sc = scratch_[static_cast<size_t>(rank)];
    const auto& W = weights_[static_cast<size_t>(rank)];

    if (fused_w.layout_nt == 2 && fused_w.w && fused_w.scale) {
        const bool fuse_swa = (swa_cache != nullptr && swa_slots != nullptr &&
                               positions != nullptr && cos_sin != nullptr);
        if (M <= 16 && W.use_gfx90a_hsaco && W.hsaco.registry && sc.hsaco_splitk_f32) {
            const char* stem = (M <= 8) ? "mxfp8v2_1792x5120_w4_g10_m8_v21_kp"
                                        : "mxfp8v2_1792x5120_w4_g10_m16_v21_kp";
            if (hipFunction_t fn = W.hsaco.registry->get(stem)) {
                sybila::hsaco::DecodeMxfp8Args a{};
                a.x       = reinterpret_cast<uint64_t>(x_bf16);
                a.w_p     = reinterpret_cast<uint64_t>(fused_w.w);
                a.s_p     = reinterpret_cast<uint64_t>(fused_w.scale);
                a.out_ptr = reinterpret_cast<uint64_t>(sc.hsaco_splitk_f32);
                a.M       = M;
                (void)sybila::hsaco::HsacoRegistry::launch(fn, 56, 10, 1, 256, 1, 1, 0, stream, a);
                sybila_dsv41_reduce_splitk_wqa_qkv_norm_swa(
                    sc.hsaco_splitk_f32, q_norm_w, kv_norm_w,
                    q_out_bf16, fuse_swa ? nullptr : kv_out_bf16,
                    fuse_swa ? swa_cache : nullptr, swa_slots, positions, cos_sin,
                    M, /*n_splits=*/10, block_size, blk_stride, kRopeDim, kRmsEps, kRmsEps, stream);
                out_fused_swa_done = fuse_swa;
                return;
            }
        }
        if (M <= 128 && sc.hsaco_splitk_f32) {
            sybila_gemm_mxfp8_packed_medm(
                x_bf16, fused_w.w, fused_w.scale, sc.hsaco_splitk_f32,
                M, 1792, kHiddenSize, /*layout_nt=*/2, /*out_is_f32=*/1, stream);
            sybila_dsv41_reduce_splitk_wqa_qkv_norm_swa(
                sc.hsaco_splitk_f32, q_norm_w, kv_norm_w,
                q_out_bf16, fuse_swa ? nullptr : kv_out_bf16,
                fuse_swa ? swa_cache : nullptr, swa_slots, positions, cos_sin,
                M, /*n_splits=*/1, block_size, blk_stride, kRopeDim, kRmsEps, kRmsEps, stream);
            out_fused_swa_done = fuse_swa;
            return;
        }
        // Prefill M > 128: dequant NT2 -> BF16 + rocBLAS out_f32 into sc.q_full_buf (M*7168B <= M*8192B!)
        sybila_dequant_mxfp8_packed_to_bf16(fused_w.w, fused_w.scale, sc.dequant_w_buf, 1792, kHiddenSize, 2, stream);
        ctx.rocblas[rank].set_stream(stream);
        ctx.rocblas[rank].gemm_bf16_nt(x_bf16, sc.dequant_w_buf, sc.q_full_buf, M, 1792, kHiddenSize, /*out_f32=*/true);
        sybila_dsv41_reduce_splitk_wqa_qkv_norm_swa(
            static_cast<const float*>(sc.q_full_buf), q_norm_w, kv_norm_w,
            q_out_bf16, kv_out_bf16,
            /*swa_cache=*/nullptr, nullptr, nullptr, nullptr,
            M, /*n_splits=*/1, block_size, blk_stride, kRopeDim, kRmsEps, kRmsEps, stream);
        return;
    }

    // Raw Tier-0/1 path
    run_mxfp8_linear(ctx, rank, x_bf16, wq_a, q_out_bf16, M, stream);
    sybila_rmsnorm_bf16(q_out_bf16, q_norm_w, q_out_bf16, M, kQLoraRank, kRmsEps, stream);
    run_mxfp8_linear(ctx, rank, x_bf16, wkv, kv_out_bf16, M, stream);
    sybila_rmsnorm_bf16(kv_out_bf16, kv_norm_w, kv_out_bf16, M, kKvLoraRank, kRmsEps, stream);
}

bool Dsv41Arch::run_mxfp8_wqb_qrope(
    GpuContext& ctx, int rank,
    const void* q_lora_bf16, const Mxfp8Weight& wq_b,
    void* q_full_out_bf16,
    const int64_t* positions, const float* cos_sin,
    int M, bool try_fuse_qrope, hipStream_t stream
) const {
    if (M <= 0) return false;
    const auto& W = weights_[static_cast<size_t>(rank)];
    if (try_fuse_qrope && M <= 16 && wq_b.layout_nt == 1 && wq_b.N == 4096 && wq_b.K == 1280 &&
        W.use_gfx90a_hsaco && W.hsaco.registry && positions && cos_sin) {
        hipFunction_t fn = W.hsaco.registry->get(
            M <= 8 ? "mxfp8_nt1_4096x1280_w4_g1_m8_qrope_p1_v21_kp"
                   : "mxfp8_nt1_4096x1280_w4_g1_m16_qrope_p1_v21_kp");
        if (!fn) {
            fn = W.hsaco.registry->get(
                M <= 8 ? "mxfp8_nt1_4096x1280_w4_g1_m8_qrope_v22_kp"
                       : "mxfp8_nt1_4096x1280_w4_g1_m16_qrope_v22_kp");
        }
        if (fn) {
            sybila::hsaco::DecodeMxfp8QropeArgs a{};
            a.x         = reinterpret_cast<uint64_t>(q_lora_bf16);
            a.w_p       = reinterpret_cast<uint64_t>(wq_b.w);
            a.s_p       = reinterpret_cast<uint64_t>(wq_b.scale);
            a.out_ptr   = reinterpret_cast<uint64_t>(q_full_out_bf16);
            a.M         = M;
            a.cs_stride = kRopeDim;
            a.positions = reinterpret_cast<uint64_t>(positions);
            a.cos_sin   = reinterpret_cast<uint64_t>(cos_sin);
            (void)sybila::hsaco::HsacoRegistry::launch(fn, 256, 1, 1, 256, 1, 1, 0, stream, a);
            return true;
        }
    }
    run_mxfp8_linear(ctx, rank, q_lora_bf16, wq_b, q_full_out_bf16, M, stream);
    return false;
}

void Dsv41Arch::run_mxfp8_sh_w13_swiglu(
    GpuContext& ctx, int rank,
    const void* x_bf16, const Mxfp8Weight& sh_w13,
    void* sh_act_bf16, int M, int sh_inter_l,
    hipStream_t stream
) const {
    if (M <= 0) return;
    auto& sc = scratch_[static_cast<size_t>(rank)];
    const auto& W = weights_[static_cast<size_t>(rank)];
    if (M <= 16 && sh_w13.layout_nt == 1 && sh_w13.N == 576 && sh_w13.K == 5120 &&
        W.use_gfx90a_hsaco && W.hsaco.registry && sc.hsaco_splitk_f32 && sc.hsaco_fsk_done_cnt) {
        const char* stem = (M <= 8) ? "mxfp8_nt1_576x5120_w4_g5_m8_fswiglu_v22_kp"
                                    : "mxfp8_nt1_576x5120_w4_g5_m16_fswiglu_v22_kp";
        if (hipFunction_t fn = W.hsaco.registry->get(stem)) {
            sybila::hsaco::DecodeMxfp8FusedSkArgs fa{};
            fa.x            = reinterpret_cast<uint64_t>(x_bf16);
            fa.w_p          = reinterpret_cast<uint64_t>(sh_w13.w);
            fa.s_p          = reinterpret_cast<uint64_t>(sh_w13.scale);
            fa.out_ptr      = reinterpret_cast<uint64_t>(sh_act_bf16);
            fa.M            = M;
            fa.partial_ptr  = reinterpret_cast<uint64_t>(sc.hsaco_splitk_f32);
            fa.done_cnt_ptr = reinterpret_cast<uint64_t>(sc.hsaco_fsk_done_cnt);
            (void)sybila::hsaco::HsacoRegistry::launch(fn, 36, 5, 1, 256, 1, 1, 0, stream, fa);
            return;
        }
    }
    run_mxfp8_linear(ctx, rank, x_bf16, sh_w13, sc.sh_gate_up, M, stream);
    sybila_swiglu_bf16(sc.sh_gate_up, sh_act_bf16, M, sh_inter_l, kSwigluLimit, stream);
}

void Dsv41Arch::run_bf16_linear_hsaco(
    GpuContext& ctx, int rank,
    const void* A_bf16, const void* B_bf16, void* C_out,
    int M, int N, int K, bool out_f32, hipStream_t stream
) const {
    if (M <= 0) return;
    const auto& W = weights_[static_cast<size_t>(rank)];
    if (M <= 16 && W.use_gfx90a_hsaco && W.hsaco.registry) {
        const auto& reg = *W.hsaco.registry;
        const char* stem = nullptr;
        uint32_t gx = 0, bx = 512;
        if (N == 1024 && K == 5120 && out_f32) {
            stem = (M <= 8) ? "bf16_nt1_1024x5120_wk8_wn1_g1_m8_f_v21_kp"
                            : "bf16_nt1_1024x5120_wk8_wn1_g1_m16_f_v21_kp";
            gx = 64; bx = 512;
        } else if (N == 512 && K == 5120 && !out_f32) {
            stem = (M <= 8) ? "bf16_nt1_512x5120_wk8_wn1_g1_m8_b_v21_kp"
                            : "bf16_nt1_512x5120_wk8_wn1_g1_m16_b_v21_kp";
            gx = 32; bx = 512;
        } else if (N == 32 && K == 5120 && out_f32) {
            stem = (M <= 8) ? "bf16_32x5120_wk8_wn1_g1_m8_f_v21_kp"
                            : "bf16_32x5120_wk8_wn1_g1_m16_f_v21_kp";
            gx = 2; bx = 512;
        }
        if (stem) {
            if (hipFunction_t fn = reg.get(stem)) {
                sybila::hsaco::DecodeBf16Args a{};
                a.A = reinterpret_cast<uint64_t>(A_bf16);
                a.B = reinterpret_cast<uint64_t>(B_bf16);
                a.C = reinterpret_cast<uint64_t>(C_out);
                a.M = M;
                (void)sybila::hsaco::HsacoRegistry::launch(fn, gx, 1, 1, bx, 1, 1, 0, stream, a);
                return;
            }
        }
    }
    models_common::bf16_gemm<16>(ctx, rank, A_bf16, B_bf16, C_out, M, N, K, out_f32, /*nt_weights=*/true, stream);
}

void Dsv41Arch::run_mxfp4_moe_hsaco(
    GpuContext& ctx, int rank,
    const void* x_bf16,
    const void* router_w, const void* router_w_p16, const float* router_bias,
    const uint8_t* w13_u, const uint8_t* s13_u,
    const uint8_t* w2_u,  const uint8_t* s2_u,
    int T, int E, int topk, int n_slices, hipStream_t stream,
    const float* router_bias_vl, const int32_t* vis_map,
    bool moe_out_prezeroed
) const {
    if (T <= 0 || n_slices <= 0) return;
    auto& sc = scratch_[static_cast<size_t>(rank)];
    const auto& W = weights_[static_cast<size_t>(rank)];
    const auto& reg = *W.hsaco.registry;
    const int TL = T * topk;

    const size_t w13_sl_b = static_cast<size_t>(E) * 576ULL * 2560ULL;
    const size_t s13_sl_b = static_cast<size_t>(E) * 576ULL * 160ULL;
    const size_t w2_sl_b  = static_cast<size_t>(E) * 5120ULL * 144ULL;
    const size_t s2_sl_b  = static_cast<size_t>(E) * 5120ULL * 9ULL;

    // 1. Router GEMM -> sc.router_partial_f32 [r_splits, T, E] FP32
    int r_splits = 1;
    if (T <= 16 && router_w_p16 != nullptr && (E == 384 || E == 128)) {
        const char* p16_stem = (E == 384)
            ? ((T <= 8) ? "bf16_p16_384x5120_wk2_g8_m8_f_v22_kp" : "bf16_p16_384x5120_wk2_g8_m16_f_v22_kp")
            : ((T <= 8) ? "bf16_p16_128x5120_wk2_g8_m8_f_v22_kp" : "bf16_p16_128x5120_wk2_g8_m16_f_v22_kp");
        if (hipFunction_t fn = reg.get(p16_stem)) {
            sybila::hsaco::DecodeBf16Args ra{};
            ra.A = reinterpret_cast<uint64_t>(x_bf16);
            ra.B = reinterpret_cast<uint64_t>(router_w_p16);
            ra.C = reinterpret_cast<uint64_t>(sc.router_partial_f32);
            ra.M = T;
            (void)sybila::hsaco::HsacoRegistry::launch(
                fn, static_cast<uint32_t>(E / 16), 8, 1, 128, 1, 1, 0, stream, ra);
            r_splits = 8;
        } else {
            sybila_gemm_bf16_small_m(x_bf16, router_w, sc.router_partial_f32, T, E, kHiddenSize, 1, 1, stream);
        }
    } else if (T <= 16) {
        sybila_gemm_bf16_small_m(x_bf16, router_w, sc.router_partial_f32, T, E, kHiddenSize, 1, 0, stream);
    } else {
        ctx.rocblas[rank].set_stream(stream);
        ctx.rocblas[rank].gemm_bf16_nt(x_bf16, router_w, sc.router_partial_f32, T, E, kHiddenSize, /*out_f32=*/true);
    }

    // 2. Pure-DPP SqrtSoftplus+Bias TopK + HSACO Tile Planner + Level-3 AMDGCN MXFP4 G1 & G2 (n_slices x 288!)
    //    On gfx90a (E <= 512, topk <= 16), dec_g1/dec_g2 never read exp_counts/exp_offsets; passing nullptr
    //    skips the dead 512-element LDS histogram + 6-pass scan + 769 global stores in plan_tiles_wave64/512!
    const bool use_vl_bias = (router_bias_vl != nullptr && vis_map != nullptr);
    int32_t* const plan_exp_counts = (E <= 512 && topk <= 16) ? nullptr : sc.moe_exp_counts;
    int32_t* const plan_exp_offs   = (E <= 512 && topk <= 16) ? nullptr : sc.moe_exp_offs;
    if (TL <= 1024) {
        const int max_g = std::min(sc.moe_max_tiles, (TL <= 256) ? TL : std::min(TL, E + TL / 8));
        if (use_vl_bias) {
            sybila_dsv41_router_topk_vl(
                sc.router_partial_f32, router_bias, router_bias_vl, vis_map,
                sc.moe_topk_ids, sc.moe_topk_w,
                sc.moe_tile_eid, sc.moe_tile_st, sc.moe_tile_cnt, sc.moe_sorted,
                plan_exp_counts, plan_exp_offs,
                T, E, topk, r_splits, /*tile_m=*/8, max_g, kRoutedScale, stream);
        } else {
            sybila_dsv41_router_topk_plan(
                sc.router_partial_f32, router_bias,
                sc.moe_topk_ids, sc.moe_topk_w,
                sc.moe_tile_eid, sc.moe_tile_st, sc.moe_tile_cnt, sc.moe_sorted,
                plan_exp_counts, plan_exp_offs,
                T, E, topk, r_splits, /*tile_m=*/8, max_g, kRoutedScale, stream);
        }

        const bool use_v22 = (T >= 48);
        const char* g1_stem = use_v22
            ? ((topk == 6) ? "dec_g1_x9_w8_lut_v22_k6_kp"      : "dec_g1_x9_w8_lut_v22_k3_kp")
            : ((topk == 6) ? "dec_g1_x9_w8_lut_s1_p2_k6_v21_kp" : "dec_g1_x9_w8_lut_s1_p2_k3_v21_kp");
        const char* g2_stem = nullptr;
        uint32_t g2_gx = 40, g2_bx = 128;
        if (use_v22) {
            g2_stem = (topk == 6) ? "dec_g2_w2_lut_v22_at_k6_kp" : "dec_g2_w2_lut_v22_at_k3_kp";
            g2_gx = 40; g2_bx = 128;
        } else if (TL >= 49) {
            g2_stem = (topk == 6) ? "dec_g2_w4_lut_s1_p2_k6_v21_kp" : "dec_g2_w4_lut_s1_p2_k3_v21_kp";
            g2_gx = 20; g2_bx = 256;
        } else {
            g2_stem = (topk == 6) ? "dec_g2_w2_lut_s1_p2_k6_v21_kp" : "dec_g2_w2_lut_s1_p2_k3_v21_kp";
            g2_gx = 40; g2_bx = 128;
        }
        hipFunction_t fn_g1 = reg.get(g1_stem);
        hipFunction_t fn_g2 = reg.get(g2_stem);

        if (!moe_out_prezeroed) {
            (void)hipMemsetAsync(sc.moe_out_f32, 0, static_cast<size_t>(T) * kHiddenSize * sizeof(float), stream);
        }

        for (int sl = 0; sl < n_slices; ++sl) {
            sybila::hsaco::DecodeMxfp4G1Args g1{};
            g1.x        = reinterpret_cast<uint64_t>(x_bf16);
            g1.w_u      = reinterpret_cast<uint64_t>(w13_u + static_cast<size_t>(sl) * w13_sl_b);
            g1.s_u      = reinterpret_cast<uint64_t>(s13_u + static_cast<size_t>(sl) * s13_sl_b);
            g1.exp_ids  = reinterpret_cast<uint64_t>(sc.moe_tile_eid);
            g1.grp_offs = reinterpret_cast<uint64_t>(sc.moe_tile_st);
            g1.grp_cnts = reinterpret_cast<uint64_t>(sc.moe_tile_cnt);
            g1.order    = reinterpret_cast<uint64_t>(sc.moe_sorted);
            g1.out_ptr  = reinterpret_cast<uint64_t>(sc.moe_inter_bf16);
            g1.lut_ptr  = reinterpret_cast<uint64_t>(W.fp4_lut);
            g1.TL       = TL;
            g1.limit    = kSwigluLimit;
            (void)sybila::hsaco::HsacoRegistry::launch(
                fn_g1, 9, static_cast<uint32_t>(max_g), 1, 512, 1, 1, 0, stream, g1);

            sybila::hsaco::DecodeMxfp4G2Args g2{};
            g2.inter    = reinterpret_cast<uint64_t>(sc.moe_inter_bf16);
            g2.w2_u     = reinterpret_cast<uint64_t>(w2_u + static_cast<size_t>(sl) * w2_sl_b);
            g2.s2_u     = reinterpret_cast<uint64_t>(s2_u + static_cast<size_t>(sl) * s2_sl_b);
            g2.exp_ids  = reinterpret_cast<uint64_t>(sc.moe_tile_eid);
            g2.grp_offs = reinterpret_cast<uint64_t>(sc.moe_tile_st);
            g2.grp_cnts = reinterpret_cast<uint64_t>(sc.moe_tile_cnt);
            g2.order    = reinterpret_cast<uint64_t>(sc.moe_sorted);
            g2.slot_w   = reinterpret_cast<uint64_t>(sc.moe_topk_w);
            g2.out_f32  = reinterpret_cast<uint64_t>(sc.moe_out_f32);
            g2.lut_ptr  = reinterpret_cast<uint64_t>(W.fp4_lut);
            (void)sybila::hsaco::HsacoRegistry::launch(
                fn_g2, g2_gx, static_cast<uint32_t>(max_g), 1, g2_bx, 1, 1, 0, stream, g2);
        }
        return;
    }

    // Prefill path (TL > 1024): tile_m = 64 -> mxfp4_g1_l2swiz_k{6,3} + mxfp4_g2_w8_atomic_k{6,3}_w19 (0 extra VRAM!)
    const int max_tiles = std::min(sc.moe_max_tiles, (TL + 63) / 64 + E);
    if (use_vl_bias) {
        sybila_dsv41_router_topk_vl(
            sc.router_partial_f32, router_bias, router_bias_vl, vis_map,
            sc.moe_topk_ids, sc.moe_topk_w,
            sc.moe_tile_eid, sc.moe_tile_st, sc.moe_tile_cnt, sc.moe_sorted,
            plan_exp_counts, plan_exp_offs,
            T, E, topk, r_splits, /*tile_m=*/64, max_tiles, kRoutedScale, stream);
    } else {
        sybila_dsv41_router_topk_plan(
            sc.router_partial_f32, router_bias,
            sc.moe_topk_ids, sc.moe_topk_w,
            sc.moe_tile_eid, sc.moe_tile_st, sc.moe_tile_cnt, sc.moe_sorted,
            plan_exp_counts, plan_exp_offs,
            T, E, topk, r_splits, /*tile_m=*/64, max_tiles, kRoutedScale, stream);
    }

    const char* pg1_stem = (topk == 6) ? "mxfp4_g1_l2swiz_k6" : "mxfp4_g1_l2swiz_k3";
    const char* pg2_stem = (topk == 6) ? "mxfp4_g2_w8_atomic_k6_w19" : "mxfp4_g2_w8_atomic_k3_w19";
    hipFunction_t fn_pg1 = reg.get(pg1_stem);
    hipFunction_t fn_pg2 = reg.get(pg2_stem);

    if (!moe_out_prezeroed) {
        (void)hipMemsetAsync(sc.moe_out_f32, 0, static_cast<size_t>(T) * kHiddenSize * sizeof(float), stream);
    }

    for (int sl = 0; sl < n_slices; ++sl) {
        sybila::hsaco::PrefillMxfp4G1Args pg1{};
        pg1.x        = reinterpret_cast<uint64_t>(x_bf16);
        pg1.w13_p    = reinterpret_cast<uint64_t>(w13_u + static_cast<size_t>(sl) * w13_sl_b);
        pg1.s13_p    = reinterpret_cast<uint64_t>(s13_u + static_cast<size_t>(sl) * s13_sl_b);
        pg1.tile_exp = reinterpret_cast<uint64_t>(sc.moe_tile_eid);
        pg1.tile_off = reinterpret_cast<uint64_t>(sc.moe_tile_st);
        pg1.tile_cnt = reinterpret_cast<uint64_t>(sc.moe_tile_cnt);
        pg1.order    = reinterpret_cast<uint64_t>(sc.moe_sorted);
        pg1.inter    = reinterpret_cast<uint64_t>(sc.moe_inter_bf16);
        pg1.lut_ptr  = reinterpret_cast<uint64_t>(W.fp4_lut);
        pg1.limit    = kSwigluLimit;
        (void)sybila::hsaco::HsacoRegistry::launch(
            fn_pg1, 3, static_cast<uint32_t>(max_tiles), 1, 192, 1, 1, 0, stream, pg1);

        sybila::hsaco::PrefillMxfp4G2Args pg2{};
        pg2.inter    = reinterpret_cast<uint64_t>(sc.moe_inter_bf16);
        pg2.w2_p     = reinterpret_cast<uint64_t>(w2_u + static_cast<size_t>(sl) * w2_sl_b);
        pg2.s2_p     = reinterpret_cast<uint64_t>(s2_u + static_cast<size_t>(sl) * s2_sl_b);
        pg2.tile_exp = reinterpret_cast<uint64_t>(sc.moe_tile_eid);
        pg2.tile_off = reinterpret_cast<uint64_t>(sc.moe_tile_st);
        pg2.tile_cnt = reinterpret_cast<uint64_t>(sc.moe_tile_cnt);
        pg2.order    = reinterpret_cast<uint64_t>(sc.moe_sorted);
        pg2.slot_w   = reinterpret_cast<uint64_t>(sc.moe_topk_w);
        pg2.out_ptr  = reinterpret_cast<uint64_t>(sc.moe_out_f32);
        pg2.lut_ptr  = reinterpret_cast<uint64_t>(W.fp4_lut);
        (void)sybila::hsaco::HsacoRegistry::launch(
            fn_pg2, 10, static_cast<uint32_t>(max_tiles), 1, 512, 1, 1, 0, stream, pg2);
    }
}

void Dsv41Arch::run_mxfp4_moe_generic(
    GpuContext& ctx, int rank,
    const void* x_bf16,
    const void* router_w, const void* router_w_p16, const float* router_bias,
    const uint8_t* w13_fp4, const uint8_t* w13_scale,
    const uint8_t* w2_fp4,  const uint8_t* w2_scale,
    int T, int E, int topk, int moe_inter_l, bool ep_active, hipStream_t stream,
    const float* router_bias_vl, const int32_t* vis_map
) const {
    if (T <= 0) return;
    auto& sc = scratch_[static_cast<size_t>(rank)];
    const auto& W = weights_[static_cast<size_t>(rank)];
    const bool use_vl_bias = (router_bias_vl != nullptr && vis_map != nullptr);

    // 1. Router (Rule #1 silicon-tuned: keep fastest bf16_p16 .hsaco / sybila_moe_router_topk;
    //    use single-launch fused router on non-HSACO VL bias decode where it replaces 2 launches with 1!)
    bool router_done = false;
    if (T <= 16 && W.use_gfx90a_hsaco && W.hsaco.registry &&
        router_w_p16 != nullptr && (E == 384 || E == 128)) {
        const char* p16_stem = (E == 384)
            ? ((T <= 8) ? "bf16_p16_384x5120_wk2_g8_m8_f_v22_kp" : "bf16_p16_384x5120_wk2_g8_m16_f_v22_kp")
            : ((T <= 8) ? "bf16_p16_128x5120_wk2_g8_m8_f_v22_kp" : "bf16_p16_128x5120_wk2_g8_m16_f_v22_kp");
        if (hipFunction_t fn = W.hsaco.registry->get(p16_stem)) {
            sybila::hsaco::DecodeBf16Args ra{};
            ra.A = reinterpret_cast<uint64_t>(x_bf16);
            ra.B = reinterpret_cast<uint64_t>(router_w_p16);
            ra.C = reinterpret_cast<uint64_t>(sc.router_partial_f32);
            ra.M = T;
            (void)sybila::hsaco::HsacoRegistry::launch(
                fn, static_cast<uint32_t>(E / 16), 8, 1, 128, 1, 1, 0, stream, ra);
            if (use_vl_bias) {
                sybila_dsv41_router_topk_vl(
                    sc.router_partial_f32, router_bias, router_bias_vl, vis_map,
                    sc.moe_topk_ids, sc.moe_topk_w,
                    nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                    T, E, topk, /*n_splits=*/8, /*tile_m=*/0, /*max_tiles=*/0, kRoutedScale, stream);
            } else {
                sybila_dsv41_router_topk_plan(
                    sc.router_partial_f32, router_bias,
                    sc.moe_topk_ids, sc.moe_topk_w,
                    nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                    T, E, topk, /*n_splits=*/8, /*tile_m=*/0, /*max_tiles=*/0, kRoutedScale, stream);
            }
            router_done = true;
        }
    }

    if (!router_done) {
        if (use_vl_bias && T <= 4 && sc.dedup_plan.router_logits_f32 != nullptr &&
            sc.dedup_plan.router_done_cnt != nullptr && router_w != nullptr) {
            sybila_dsv41_router_gemm_topk_fused(
                x_bf16, router_w, router_bias, router_bias_vl, vis_map,
                sc.dedup_plan.router_logits_f32, sc.dedup_plan.router_done_cnt,
                sc.moe_topk_ids, sc.moe_topk_w,
                T, kHiddenSize, E, topk,
                SYBILA_ROUTER_SQRTSOFTPLUS_BIAS, kRoutedScale, stream);
        } else if (use_vl_bias) {
            if (T <= 16) {
                sybila_gemm_bf16_small_m(x_bf16, router_w, sc.router_partial_f32,
                                         T, E, kHiddenSize, 1, 0, stream);
            } else {
                ctx.rocblas[rank].set_stream(stream);
                ctx.rocblas[rank].gemm_bf16_nt(x_bf16, router_w, sc.router_partial_f32,
                                               T, E, kHiddenSize, /*out_f32=*/true);
            }
            sybila_dsv41_router_topk_vl(
                sc.router_partial_f32, router_bias, router_bias_vl, vis_map,
                sc.moe_topk_ids, sc.moe_topk_w,
                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                T, E, topk, /*n_splits=*/1, /*tile_m=*/0, /*max_tiles=*/0, kRoutedScale, stream);
        } else {
            sybila_moe_router_topk(
                x_bf16, router_w, router_bias,
                sc.moe_topk_ids, sc.moe_topk_w,
                T, kHiddenSize, E, topk,
                SYBILA_ROUTER_SQRTSOFTPLUS_BIAS, /*norm_topk_prob=*/1, kRoutedScale, stream);
        }
    }

    // 2. MXFP4 Routed Expert FFN (Zero-All-to-All EP or full-expert generic/cdna)
    const bool has_dedup_scratch =
        (sc.dedup_plan.unique_exp_ids != nullptr && sc.dedup_plan.num_unique_exps_dev != nullptr);
    const bool use_dedup = has_dedup_scratch &&
        (ep_active ? (T <= kDsv41DedupMaxDecodeTokens)
                   : (T >= 12 && T <= kDsv41DedupMaxDecodeTokens));
    if (use_dedup) {
        const ExpertRange er = ep_active
            ? ep_expert_range(E, ep_size_, ctx.tp_rank_of(rank))
            : ExpertRange{0, E};
        const int max_u = std::min(sc.dedup_plan.max_unique_exps,
                                   dsv41_dedup_max_unique(T, topk, er.count));
        sybila_moe_dedup_plan_decode(
            sc.moe_topk_ids, T, topk,
            er.start, er.count, max_u,
            sc.dedup_plan.unique_exp_ids, sc.dedup_plan.unique_exp_offs,
            sc.dedup_plan.unique_exp_cnts, sc.dedup_plan.sorted_slots,
            sc.dedup_plan.num_unique_exps_dev, stream);
        sybila_moe_mxfp4_dedup_w1_swiglu(
            x_bf16, w13_fp4, w13_scale,
            sc.dedup_plan.unique_exp_ids, sc.dedup_plan.unique_exp_offs,
            sc.dedup_plan.unique_exp_cnts, sc.dedup_plan.sorted_slots,
            sc.dedup_plan.num_unique_exps_dev, max_u,
            sc.moe_inter_bf16, T, kHiddenSize, moe_inter_l, topk, kSwigluLimit, stream);
        sybila_moe_mxfp4_dedup_w2_reduce(
            sc.moe_inter_bf16, w2_fp4, w2_scale,
            sc.dedup_plan.unique_exp_ids, sc.dedup_plan.unique_exp_offs,
            sc.dedup_plan.unique_exp_cnts, sc.dedup_plan.sorted_slots,
            sc.moe_topk_w, sc.dedup_plan.num_unique_exps_dev, max_u,
            sc.moe_out_f32, T, kHiddenSize, moe_inter_l, topk, stream);
        return;
    }

    const models_common::MoePlanBuffers plan{
        sc.moe_topk_ids, sc.moe_ep_local_topk_ids,
        sc.moe_exp_counts, sc.moe_exp_offs, sc.moe_sorted,
        sc.moe_tile_eid, sc.moe_tile_st, sc.moe_tile_cnt, sc.moe_num_tiles,
        sc.moe_out_f32
    };
    models_common::dispatch_moe_ep_or_tp<64>(
        plan, ep_active, T, kHiddenSize, E, ep_size_, ctx.tp_rank_of(rank), topk, stream,
        [&](const int32_t* active_ids) noexcept {
            sybila_moe_mxfp4_w1(
                x_bf16, w13_fp4, w13_scale, active_ids, sc.moe_inter_bf16,
                T, kHiddenSize, moe_inter_l, topk,
                SYBILA_MOE_ACT_SWIGLU_CLAMPED, kSwigluLimit, stream);
            sybila_moe_mxfp4_w2_reduce(
                sc.moe_inter_bf16, w2_fp4, w2_scale, active_ids, sc.moe_topk_w,
                sc.moe_out_f32, T, kHiddenSize, moe_inter_l, topk, stream);
        },
        [&](int raw_max_tiles) noexcept {
            const int max_tiles = std::min(sc.moe_max_tiles, raw_max_tiles);
            sybila_moe_mxfp4_grouped_w1(
                x_bf16, w13_fp4, w13_scale, sc.moe_sorted,
                sc.moe_tile_eid, sc.moe_tile_st, sc.moe_tile_cnt, sc.moe_num_tiles, max_tiles,
                sc.moe_inter_bf16, kHiddenSize, moe_inter_l, topk,
                SYBILA_MOE_ACT_SWIGLU_CLAMPED, kSwigluLimit, stream);
            sybila_moe_mxfp4_grouped_w2_reduce(
                sc.moe_inter_bf16, w2_fp4, w2_scale, sc.moe_sorted, sc.moe_topk_w,
                sc.moe_tile_eid, sc.moe_tile_st, sc.moe_tile_cnt, sc.moe_num_tiles, max_tiles,
                sc.moe_out_f32, kHiddenSize, moe_inter_l, topk, stream);
        });
}

void Dsv41Arch::run_grouped_wo_a(
    GpuContext& ctx, int rank,
    const void* attn_out_bf16,
    const std::array<Mxfp8Weight, kOGroups>& wo_a_grps,
    int groups_local, void* o_lora_out_bf16,
    int T, hipStream_t stream
) const {
    if (groups_local <= 1) {
        run_mxfp8_linear(ctx, rank, attn_out_bf16, wo_a_grps[0], o_lora_out_bf16, T, stream);
        return;
    }
    if (T == 1) {
        for (int g = 0; g < groups_local; ++g) {
            const uint8_t* src = static_cast<const uint8_t*>(attn_out_bf16) + static_cast<size_t>(g) * 4096ULL * 2;
            uint8_t*       dst = static_cast<uint8_t*>(o_lora_out_bf16) + static_cast<size_t>(g) * kOLoraPerGroup * 2;
            run_mxfp8_linear(ctx, rank, src, wo_a_grps[static_cast<size_t>(g)], dst, 1, stream);
        }
        return;
    }
    // Zero-memcpy2D GPU transpose path: reuse dead sc.q_full_buf ([G,T,4096]) & sc.attn_out_buf ([G,T,1024])!
    const auto& sc = scratch_[static_cast<size_t>(rank)];
    sybila_transpose_groups_bf16(attn_out_bf16, sc.q_full_buf, T, groups_local, 4096, /*to_group_major=*/1, stream);
    const size_t in_grp_bytes  = static_cast<size_t>(T) * 4096ULL * 2ULL;
    const size_t out_grp_bytes = static_cast<size_t>(T) * static_cast<size_t>(kOLoraPerGroup) * 2ULL;
    for (int g = 0; g < groups_local; ++g) {
        const uint8_t* src = static_cast<const uint8_t*>(sc.q_full_buf)   + static_cast<size_t>(g) * in_grp_bytes;
        uint8_t*       dst = static_cast<uint8_t*>(sc.attn_out_buf)       + static_cast<size_t>(g) * out_grp_bytes;
        run_mxfp8_linear(ctx, rank, src, wo_a_grps[static_cast<size_t>(g)], dst, T, stream);
    }
    sybila_transpose_groups_bf16(sc.attn_out_buf, o_lora_out_bf16, T, groups_local, kOLoraPerGroup, /*to_group_major=*/0, stream);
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
    const hipStream_t mhc_stream = ctx.mhc_dec_streams[rank];
    const hipStream_t aux_stream = ctx.aux_dec_streams[rank];
    const bool cu_overlap =
        ctx.cfg.enable_track_a_cumask && ctx.track_a_streams_ready &&
        args.prefill_mode == 0 && !dsv41_cu_overlap_disabled() &&
        ctx.main_dec_streams[rank] != nullptr &&
        mhc_stream != nullptr && aux_stream != nullptr &&
        ctx.aux_fork_ev_ring[rank][0] != nullptr &&
        ctx.aux_join_ev_ring[rank][0] != nullptr;
    int  fork_ev_idx       = 0;
    int  join_ev_idx       = 0;
    bool mhc_pending       = false;
    int  mhc_join_slot     = 0;
    bool aux_pending       = false;
    int  aux_join_slot     = 0;
    bool moe_out_prezeroed = false;

    const int tp           = std::max(1, ctx.tp_size);
    const int pp           = std::max(1, ctx.pp_size);
    const int stage        = ctx.stage_of(rank);
    const int tp_rank      = ctx.tp_rank_of(rank);
    const bool is_first    = ctx.is_first_stage(rank);
    const bool is_last     = ctx.is_last_stage(rank);
    const StageLayerRange range = layer_range_for_stage(kNumTargetLayers, pp, stage);

    const bool ep_active   = (ep_size_ > 1 && ep_size_ == tp);
    const int heads_local  = kNumHeads / tp;
    const int sh_inter_l   = kSharedInterSize / tp;
    const int moe_inter_l  = ep_active ? kMoeInterSize : (kMoeInterSize / tp);
    const int vocab_local  = kVocabSize / tp;
    const int vocab_start  = tp_rank * vocab_local;
    const int vocab_end    = vocab_start + vocab_local;
    const int ring_slots   = P.swa_ring_blocks * kSwaBlockSize; // 256
    const int64_t swa_blk_stride = static_cast<int64_t>(kSwaBlockSize) * kKvFp8TokBytes;

    const bool do_prof = (ctx.cfg.profile_stages && args.prof != nullptr &&
                          rank == ctx.last_stage_root() && !args.graph_capture_mode);
    RankStageTimer timer(do_prof, stream);

    void* pp_in  = (!is_first) ? ((args.pp_in_dev  != nullptr) ? args.pp_in_dev  : ar.pp_act_in)  : nullptr;
    void* pp_out = (!is_last)  ? ((args.pp_out_dev != nullptr) ? args.pp_out_dev : ar.pp_act_out) : nullptr;
    void* res_cur = sc.residual_4h_a;
    void* res_nxt = sc.residual_4h_b;

    // Active token slice (trimmed at L20 by DecoderReplay cut=20 on long prefill chunks T > 768!)
    int            T_cur               = T;
    int            tok_off             = 0;
    bool           trimmed_at_l20      = false;
    const int64_t* cur_positions       = ar.step_positions;
    const int32_t* cur_tok_req_slot    = ar.step_tok_req_slot;
    const int32_t* cur_vis_map         = (args.use_mm_embeds && ar.vis_map) ? ar.vis_map : nullptr;
    const bool     use_linear_swa      = (args.prefill_mode != 0 && T > kSwaWindow);
    const int64_t  chunk_start_pos     = use_linear_swa
        ? std::max<int64_t>(0, static_cast<int64_t>(args.max_ctx_len) - static_cast<int64_t>(T)) : 0LL;
    int64_t        cur_chunk_start_pos = chunk_start_pos;
    int32_t        cur_lin_pre_len     = use_linear_swa
        ? static_cast<int32_t>(std::min<int64_t>(chunk_start_pos, static_cast<int64_t>(kSwaWindow - 1))) : -1;
    sybila_mla_swa_ring_meta(
        cur_positions, cur_tok_req_slot,
        sc.swa_slots, sc.swa_ragged, sc.swa_indptr, sc.topk_lens,
        T_cur, ring_slots, kSwaWindow, cur_lin_pre_len, /*noncausal_qlen=*/0, /*block_cap=*/0, stream);

    // DecoderReplay L20 cut is strictly opt-in (SYBILA_DECODER_REPLAY=1): trimming tokens
    // 0..T-129 at L20 truncates SWA windows on L21..L39 for the trailing 128 tokens.
    static const bool kEnableDecoderReplay = []() {
        const char* v = std::getenv("SYBILA_DECODER_REPLAY");
        return (v != nullptr && v[0] == '1');
    }();
    const bool can_l20_cut = kEnableDecoderReplay &&
                             (args.prefill_mode != 0) &&
                             !args.graph_capture_mode &&
                             (T > 768) &&
                             (pp == 1) &&
                             (!args.run_lm_head || args.lm_head_tok_offset >= T - kSwaWindow);

    // Helper: run Engram in-place on res_cur for layer l (L1 or L14; 100% HIPGraph-safe!)
    auto run_engram_layer = [&](int layer_id) {
        const auto& EL = W.layers[static_cast<size_t>(layer_id)];
        if (!engram_loaded_ || !EL.has_engram || !EL.engram.q_weight || !P.engram_send_buf || !P.engram_gather_buf) {
            return;
        }
        const void* eng_emb = (layer_id == kEngramLayerIds[0]) ? sc.engram_host_d_l1 : sc.engram_host_d_l14;
        for (int g = 0; g < EL.engram.wkv_num_grps; ++g) {
            const int sub_r = g * tp + tp_rank;
            run_mxfp8_linear(ctx, rank, eng_emb, EL.engram.wkv_grps[static_cast<size_t>(g)], sc.engram_kv_loc, T, stream);
            sybila_engram_gate_local(res_cur, sc.engram_kv_loc, EL.engram.q_weight, EL.engram.k_weight,
                                     P.engram_send_buf, T, sub_r, stream);
            uint8_t* g_dst = static_cast<uint8_t*>(P.engram_gather_buf) +
                             static_cast<size_t>(g) * static_cast<size_t>(tp) * static_cast<size_t>(T) *
                             static_cast<size_t>(kEngramSendStride) * 2ULL;
            if (tp > 1) {
                sybila_xgmi_allgather(xp, P.engram_send_buf, g_dst, T, kEngramSendStride, /*gather_dim=*/0, sq, stream);
            } else {
                (void)hipMemcpyAsync(g_dst, P.engram_send_buf,
                                     static_cast<size_t>(T) * kEngramSendStride * 2ULL,
                                     hipMemcpyDeviceToDevice, stream);
            }
        }
        sybila_engram_gate_finish(res_cur, P.engram_gather_buf, sc.engram_mask, T, kRmsEps, stream);
        timer.mark(StageTag::Engram);
    };

    // Helper: run mHC Sinkhorn prenorm (20 iterations, g_sp=40 for T<=16 & 2D Split-K for 17<=T<=128!)
    auto run_mhc_prenorm = [&](const MhcWeights& hc, hipStream_t dst_stream) {
        if (hc.fn != nullptr && hc.base != nullptr && hc.scale != nullptr) {
            sybila_mhc_prenorm_sinkhorn(
                res_cur, hc.fn, hc.scale, hc.base,
                sc.mhc_partial, sc.mhc_done_cnt,
                sc.mhc_pre_mix, sc.mhc_post_mix, sc.mhc_comb_mix,
                T_cur, kMhcTotalDim, /*g_sp=*/40, kRmsEps, kHcEps, kHcEps, 2.0f, kSinkhornIters, dst_stream);
        }
    };
    auto layer_uses_moe_hsaco = [&](int layer_id) noexcept -> bool {
        const auto& LL = W.layers[static_cast<size_t>(layer_id)];
        return !ep_active && LL.experts_prepacked && W.use_gfx90a_hsaco && W.hsaco.registry && W.fp4_lut;
    };
    // Track-A-v2 CU-masked overlap: fork L.hc_attn (+ moe_out_f32 pre-zero) onto disjoint mhc_dec_streams[rank]
    // during Attention, and join strictly before Seam 1 (0-cost DAG edges inside hipGraph capture!).
    auto schedule_mhc_attn = [&](const MhcWeights& hc, bool prezero_moe_out) {
        moe_out_prezeroed = false;
        const bool has_hc = (hc.fn != nullptr && hc.base != nullptr && hc.scale != nullptr);
        if (cu_overlap && (has_hc || prezero_moe_out)) {
            hipEvent_t fev = ctx.aux_fork_ev_ring[rank][fork_ev_idx++ & 63];
            (void)hipEventRecord(fev, stream);
            (void)hipStreamWaitEvent(mhc_stream, fev, 0);
            if (has_hc) {
                run_mhc_prenorm(hc, mhc_stream);
            }
            if (prezero_moe_out) {
                (void)hipMemsetAsync(sc.moe_out_f32, 0,
                                     static_cast<size_t>(T_cur) * kHiddenSize * sizeof(float),
                                     mhc_stream);
                moe_out_prezeroed = true;
            }
            mhc_join_slot = join_ev_idx++ & 63;
            (void)hipEventRecord(ctx.aux_join_ev_ring[rank][mhc_join_slot], mhc_stream);
            mhc_pending = true;
        } else if (has_hc) {
            run_mhc_prenorm(hc, stream);
        }
    };
    auto join_mhc = [&]() {
        if (mhc_pending) {
            (void)hipStreamWaitEvent(stream, ctx.aux_join_ev_ring[rank][mhc_join_slot], 0);
            mhc_pending = false;
        }
    };
    auto join_aux = [&]() {
        if (aux_pending) {
            (void)hipStreamWaitEvent(stream, ctx.aux_join_ev_ring[rank][aux_join_slot], 0);
            aux_pending = false;
        }
    };

    // 1. Stage Entry
    if (is_first) {
        sybila_vocab_parallel_embed_bf16(
            ar.step_input_ids, W.embed_w, sc.x_sub_out,
            T, kHiddenSize, vocab_start, vocab_end, stream);
        sybila_xgmi_allreduce(xp, sc.x_sub_out, /*in_is_f32=*/0, nullptr, 0,
                              sc.x_norm, T, kHiddenSize, sq, stream);
        if (args.use_mm_embeds && ar.vis_embeds != nullptr && cur_vis_map != nullptr) {
            sybila_overlay_visual_embeds_bf16(
                ar.vis_embeds, cur_vis_map, sc.x_norm, T, kHiddenSize, stream);
        }

        const void* entry_norm = (range.count() > 0)
            ? W.layers[static_cast<size_t>(range.start)].attn_norm
            : (is_last ? W.final_norm_w : nullptr);
        sybila_mhc_broadcast_and_rmsnorm(
            sc.x_norm, entry_norm, res_cur, entry_norm ? sc.x_norm : nullptr,
            sc.mhc_pre_mix, T, kHiddenSize, kRmsEps, stream);
        if (range.count() > 0) {
            schedule_mhc_attn(W.layers[static_cast<size_t>(range.start)].hc_attn,
                              layer_uses_moe_hsaco(range.start));
        }
    } else {
        // Unpack WAR-safe PP handoff from pp_in:
        //   [0 .. T*40960): residual_4h
        //   +T*40960: ffn_pre [T, 4] FP32
        //   +T*40976: topk_ragged [T * 512] int32
        //   +T*43024: topk_indptr [T + 1] int32
        const auto* pp_bytes = static_cast<const uint8_t*>(pp_in);
        const float* pp_pre_mix = reinterpret_cast<const float*>(pp_bytes + static_cast<size_t>(T) * kMhcTotalDim * 2ULL);
        (void)hipMemcpyAsync(sc.topk_ragged, pp_bytes + static_cast<size_t>(T) * 40976ULL,
                             static_cast<size_t>(T) * kSparseTopK * sizeof(int32_t), hipMemcpyDeviceToDevice, stream);
        (void)hipMemcpyAsync(sc.topk_indptr, pp_bytes + static_cast<size_t>(T) * 43024ULL,
                             static_cast<size_t>(T + 1) * sizeof(int32_t), hipMemcpyDeviceToDevice, stream);
        if (range.start > kCandidateSourceLayer && args.max_ctx_len > kCandidateThreshold && sc.l20_cand_blocks) {
            (void)hipMemcpyAsync(sc.l20_cand_blocks, pp_bytes + static_cast<size_t>(T) * 43040ULL,
                                 static_cast<size_t>(T) * kCandidateTopkBlocks * sizeof(int32_t),
                                 hipMemcpyDeviceToDevice, stream);
        }

        const void* entry_norm = (range.count() > 0)
            ? W.layers[static_cast<size_t>(range.start)].attn_norm
            : (is_last ? W.final_norm_w : nullptr);

        const bool entry_is_engram = (range.count() > 0) && engram_loaded_ &&
                                     (engram_index(range.start) >= 0);
        if (entry_is_engram) {
            (void)hipMemcpyAsync(res_cur, pp_in, static_cast<size_t>(T) * kMhcTotalDim * 2ULL,
                                 hipMemcpyDeviceToDevice, stream);
            run_engram_layer(range.start);
            sybila_xgmi_ar_mhc_combine_norm(
                nullptr, P.mhc_zero_x, 0, nullptr,
                res_cur, P.mhc_zero4, P.mhc_eye16,
                entry_norm ? pp_pre_mix : nullptr, entry_norm,
                res_nxt, entry_norm ? sc.x_norm : nullptr, nullptr, 0,
                T, kHiddenSize, kRmsEps, nullptr, stream);
            std::swap(res_cur, res_nxt);
        } else {
            sybila_xgmi_ar_mhc_combine_norm(
                nullptr, P.mhc_zero_x, 0, nullptr,
                pp_in, P.mhc_zero4, P.mhc_eye16,
                entry_norm ? pp_pre_mix : nullptr, entry_norm,
                res_cur, entry_norm ? sc.x_norm : nullptr, nullptr, 0,
                T, kHiddenSize, kRmsEps, nullptr, stream);
        }
        if (range.count() > 0) {
            schedule_mhc_attn(W.layers[static_cast<size_t>(range.start)].hc_attn,
                              layer_uses_moe_hsaco(range.start));
        }
    }
    timer.mark(StageTag::Embed);

    // Per-step dedup caches across the 8 index-source layers {2,8,14,20,24,28,32,36}:
    //   - P.batch_block_table only depends on (P.block_table, ar.step_req_slots, copy_cols) -> 1 gather vs 8!
    //   - dense_topk_pack only depends on (cur_positions, cur_tok_req_slot, P.block_table, comp_bs, ratio) -> 2 vs 8!
    //   - topk_indptr in chunked prefill only depends on (cur_positions, ratio, tok_off) -> 0 syncs & <=2 builds vs 8!
    int gathered_bt_cols          = 0;
    int dense_topk_valid_ratio    = 0;
    int dense_topk_valid_bs       = 0;
    int topk_indptr_valid_ratio   = 0;
    int topk_indptr_valid_tok_off = -1;

    // 2. Stage-Owned Target Transformer Layers [range.start .. range.end)
    for (int l = range.start; l < range.end; ++l) {
        const auto& L = W.layers[static_cast<size_t>(l)];
        const bool is_stage_tail = (l + 1 == range.end);
        const float* layer_rope  = uses_comp_rope(l) ? W.cos_sin_comp : W.cos_sin_swa;
        const bool is_l20_cut    = (l == 20) && can_l20_cut;

        void* layer_swa_cache = use_linear_swa ? static_cast<void*>(sc.pref_swa_kv)
                                               : static_cast<void*>(P.swa_kv[static_cast<size_t>(l)]);
        if (use_linear_swa && cur_lin_pre_len > 0) {
            sybila_mla_swa_ring_copy(
                P.swa_kv[static_cast<size_t>(l)], sc.pref_swa_kv,
                args.single_prefill_req_slot, cur_chunk_start_pos - cur_lin_pre_len, cur_lin_pre_len,
                /*lin_offset=*/0, ring_slots, kSwaBlockSize, swa_blk_stride, /*ring_to_linear=*/1, stream);
        }

        // 2a. MLA wq_a + wkv + Q/KV RMSNorm (+ fused SWA insert when !is_l20_cut & packed NT2!)
        bool fused_swa_done = false;
        run_mxfp8_wqa_wkv(
            ctx, rank, sc.x_norm, L.fused_wqa_wkv, L.wq_a, L.wkv,
            L.q_norm, L.kv_norm, sc.q_lora_buf, sc.kv_lora_buf,
            is_l20_cut ? nullptr : layer_swa_cache,
            sc.swa_slots, cur_positions, layer_rope,
            T_cur, kSwaBlockSize, swa_blk_stride, fused_swa_done, stream);

        // 2b. KV-Source Layer Compression (L2, L8, L14 r=2; L20 r=1) + Indexer K insert (for ALL T tokens!)
        const int kv_si = kv_source_index(l);
        if (kv_si >= 0 && L.has_comp) {
            const int comp_bs = L.comp.is_r2 ? kCompR2BlockSize : kCompR1BlockSize;
            const int64_t comp_stride0 = static_cast<int64_t>(comp_bs) * kKvFp8TokBytes;
            if (L.comp.is_r2) {
                run_bf16_linear_hsaco(ctx, rank, sc.x_norm, L.comp.wkv_wgate, sc.comp_kv_score,
                                      T_cur, 1024, kHiddenSize, /*out_f32=*/true, stream);
                sybila_mla_compressor_r2_pool_kv_insert(
                    sc.comp_kv_score, L.comp.norm, cur_tok_req_slot, cur_positions,
                    P.r2_tail_kv[static_cast<size_t>(kv_si)], P.r2_tail_score[static_cast<size_t>(kv_si)],
                    sc.comp_latent, sc.comp_pos, sc.comp_slots,
                    P.block_table, P.comp_kv[static_cast<size_t>(kv_si)], W.cos_sin_comp,
                    P.max_blocks_per_req, comp_stride0, kRopeDim, comp_bs, T_cur,
                    /*save_all_even=*/(args.prefill_mode == 0 ? 1 : 0), kRmsEps, stream);
            } else {
                // L20 r=1: x_norm [T, 5120] @ wkv [512, 5120]^T -> comp_kv_score (as BF16 [T, 512])
                run_bf16_linear_hsaco(ctx, rank, sc.x_norm, L.comp.wkv_wgate, sc.comp_kv_score,
                                      T_cur, kKvLoraRank, kHiddenSize, /*out_f32=*/false, stream);
                sybila_mla_l20_comp_norm_kv_insert(
                    sc.comp_kv_score, L.comp.norm, cur_positions, cur_tok_req_slot,
                    P.block_table, sc.comp_latent, sc.comp_slots,
                    P.comp_kv[static_cast<size_t>(kv_si)], W.cos_sin_comp,
                    P.max_blocks_per_req, comp_stride0, kRopeDim, comp_bs, T_cur, kRmsEps, stream);
            }

            // Indexer K insert (L2, L8, L14, L20 ONLY -> stored in idx_kv_{val,sc}[kv_si]!)
            if (L.has_idx && L.idx.wk && L.idx.k_norm) {
                sybila_mla_idx_wk_norm_rope_store(
                    sc.comp_latent, L.idx.wk, L.idx.k_norm,
                    L.comp.is_r2 ? sc.comp_pos : cur_positions,
                    sc.comp_slots, W.cos_sin_comp,
                    P.idx_kv_val[static_cast<size_t>(kv_si)],
                    P.idx_kv_sc[static_cast<size_t>(kv_si)],
                    T_cur, comp_bs, static_cast<int64_t>(comp_bs) * kIdxHeadDim,
                    comp_bs, kRopeDim, kRmsEps, stream);
            }
        }

        // 2b'. DecoderReplay cut = 20: insert all T tokens into L20 SWA, persist trailing 128, THEN trim T -> 128!
        int swa_num_rows = use_linear_swa ? (cur_lin_pre_len + T_cur) : (P.max_reqs * ring_slots);
        if (is_l20_cut) {
            sybila_mla_qrope_swa_insert_nh(
                /*q_bf16=*/nullptr, sc.kv_lora_buf, layer_swa_cache,
                sc.swa_slots, cur_positions, layer_rope,
                T_cur, heads_local, kSwaBlockSize, swa_blk_stride, kRopeDim, stream);
            if (use_linear_swa) {
                const int32_t keep = std::min(T_cur, kSwaWindow);
                sybila_mla_swa_ring_copy(
                    P.swa_kv[static_cast<size_t>(l)], sc.pref_swa_kv,
                    args.single_prefill_req_slot, cur_chunk_start_pos + T_cur - keep, keep,
                    cur_lin_pre_len + T_cur - keep, ring_slots, kSwaBlockSize, swa_blk_stride,
                    /*ring_to_linear=*/0, stream);
            }
            fused_swa_done = true;

            // Trim active state to trailing 128 tokens (tok_off = T - 128 >= 641 > 128 -> non-overlapping!)
            tok_off = T_cur - kSwaWindow;
            const size_t keep_u = static_cast<size_t>(kSwaWindow);
            (void)hipMemcpyAsync(res_nxt,
                                 static_cast<const uint8_t*>(res_cur) + static_cast<size_t>(tok_off) * kMhcTotalDim * 2ULL,
                                 keep_u * kMhcTotalDim * 2ULL, hipMemcpyDeviceToDevice, stream);
            std::swap(res_cur, res_nxt);
            (void)hipMemcpyAsync(sc.x_norm,
                                 static_cast<const uint8_t*>(sc.x_norm) + static_cast<size_t>(tok_off) * kHiddenSize * 2ULL,
                                 keep_u * kHiddenSize * 2ULL, hipMemcpyDeviceToDevice, stream);
            (void)hipMemcpyAsync(sc.q_lora_buf,
                                 static_cast<const uint8_t*>(sc.q_lora_buf) + static_cast<size_t>(tok_off) * kQLoraRank * 2ULL,
                                 keep_u * kQLoraRank * 2ULL, hipMemcpyDeviceToDevice, stream);
            (void)hipMemcpyAsync(sc.mhc_pre_mix, sc.mhc_pre_mix + static_cast<size_t>(tok_off) * 4ULL,
                                 keep_u * 4ULL * sizeof(float), hipMemcpyDeviceToDevice, stream);
            (void)hipMemcpyAsync(sc.mhc_post_mix, sc.mhc_post_mix + static_cast<size_t>(tok_off) * 4ULL,
                                 keep_u * 4ULL * sizeof(float), hipMemcpyDeviceToDevice, stream);
            (void)hipMemcpyAsync(sc.mhc_comb_mix, sc.mhc_comb_mix + static_cast<size_t>(tok_off) * 16ULL,
                                 keep_u * 16ULL * sizeof(float), hipMemcpyDeviceToDevice, stream);

            cur_positions    = ar.step_positions    + tok_off;
            cur_tok_req_slot = ar.step_tok_req_slot + tok_off;
            if (cur_vis_map) cur_vis_map += tok_off;
            T_cur                     = kSwaWindow;
            trimmed_at_l20            = true;
            dense_topk_valid_ratio    = 0;
            dense_topk_valid_bs       = 0;
            topk_indptr_valid_ratio   = 0;
            topk_indptr_valid_tok_off = -1;

            // Rebuild ragged indices for the trimmed 128 tokens inside L20's already-populated full pref_swa_kv!
            sybila_mla_swa_ring_meta(
                cur_positions, cur_tok_req_slot,
                sc.swa_slots, sc.swa_ragged, sc.swa_indptr, sc.topk_lens,
                T_cur, ring_slots, kSwaWindow, /*linear_pre_len=*/cur_lin_pre_len + tok_off,
                /*noncausal_qlen=*/0, /*block_cap=*/0, stream);
        }

        // 2a'. Q Projection (wq_b + fused Q-RoPE when T_cur <= 16 and no q_b LoRA!) + remaining Q-RoPE / SWA insert if needed
        const bool qb_has_lora = (args.lora && args.lora->has_module(l, LoraTarget::kQBProj));
        const bool qrope_done = run_mxfp8_wqb_qrope(
            ctx, rank, sc.q_lora_buf, L.wq_b, sc.q_full_buf,
            cur_positions, layer_rope, T_cur, /*try_fuse_qrope=*/(T_cur <= 16 && !qb_has_lora), stream);
        if (qb_has_lora) {
            const int q_out_dim = heads_local * kHeadDim;
            args.lora->apply(l, LoraTarget::kQBProj, sc.q_lora_buf, kQLoraRank, 0,
                             sc.q_full_buf, q_out_dim, 0, T_cur, kQLoraRank, q_out_dim, false, stream);
        }

        if (!fused_swa_done && !qrope_done) {
            sybila_mla_qrope_swa_insert_nh(
                sc.q_full_buf, sc.kv_lora_buf, layer_swa_cache,
                sc.swa_slots, cur_positions, layer_rope,
                T_cur, heads_local, kSwaBlockSize, swa_blk_stride, kRopeDim, stream);
        } else if (fused_swa_done && !qrope_done) {
            sybila_mla_qrope_swa_insert_nh(
                sc.q_full_buf, /*kv_bf16=*/nullptr, /*swa_cache=*/nullptr, /*swa_slots=*/nullptr,
                cur_positions, layer_rope,
                T_cur, heads_local, kSwaBlockSize, swa_blk_stride, kRopeDim, stream);
        } else if (!fused_swa_done && qrope_done) {
            sybila_mla_qrope_swa_insert_nh(
                /*q_bf16=*/nullptr, sc.kv_lora_buf, layer_swa_cache,
                sc.swa_slots, cur_positions, layer_rope,
                T_cur, heads_local, kSwaBlockSize, swa_blk_stride, kRopeDim, stream);
        }

        // 2c. Index-Source TopK-512 Selection (L2, 8, 14, 20, 24, 28, 32, 36)
        const int idx_si = idx_source_index(l);
        if (idx_si >= 0 && L.has_idx) {
            const int c_kv_si = consumer_kv_src(l); // L24..36 -> 3 (L20's idx_kv!)
            const int comp_bs = (c_kv_si < kNumR2Sources) ? kCompR2BlockSize : kCompR1BlockSize;
            const int ratio   = (c_kv_si < kNumR2Sources) ? 2 : 1;
            const int comp_max_len = std::max(1, (args.max_ctx_len + ratio - 1) / ratio);

            if (comp_max_len <= kSparseTopK) {
                // 100% bit-exact dense bypass when compressed context <= 512!
                if (dense_topk_valid_ratio != ratio || dense_topk_valid_bs != comp_bs) {
                    sybila_mla_dense_topk_pack(
                        sc.topk_ragged, sc.topk_indptr, sc.topk_lens,
                        cur_positions, nullptr, cur_tok_req_slot, P.block_table,
                        P.max_blocks_per_req, comp_bs, ratio, T_cur, kSparseTopK, stream);
                    dense_topk_valid_ratio    = ratio;
                    dense_topk_valid_bs       = comp_bs;
                    topk_indptr_valid_ratio   = ratio;
                    topk_indptr_valid_tok_off = tok_off;
                }
            } else {
                dense_topk_valid_ratio = 0;
                dense_topk_valid_bs    = 0;
                const int kv_owner_rank = ctx.global_rank(stage_of_dsv41_layer(kKvSourceLayers[c_kv_si], pp), tp_rank);
                const auto& owner_kv    = pools_[static_cast<size_t>(kv_owner_rank)];

                run_mxfp8_linear(ctx, rank, sc.q_lora_buf, L.idx.wq_b, sc.idx_q_bf16, T_cur, stream);
                run_bf16_linear_hsaco(ctx, rank, sc.x_norm, L.idx.weights_proj, sc.idx_w_in,
                                      T_cur, kIdxHeads, kHiddenSize, /*out_f32=*/true, stream);
                sybila_mla_idx_q_rope_quant(
                    sc.idx_q_bf16, sc.idx_w_in, cur_positions, W.cos_sin_comp,
                    sc.idx_q_fp8, sc.idx_w_out, sc.comp_row_lens, ratio, T_cur, kRopeDim, stream);

                const int64_t row_stride = static_cast<int64_t>(align_up(static_cast<size_t>(comp_max_len), 16));
                const int max_rows_fit = std::max(1, static_cast<int>(
                    ar.indexer_scratch_bytes / (static_cast<size_t>(row_stride) * sizeof(float))));
                auto* idx_logits = static_cast<float*>(ar.indexer_scratch);
                const bool is_cand_src = (l == kCandidateSourceLayer) &&
                                         (comp_max_len > kCandidateThreshold) &&
                                         (sc.l20_cand_blocks != nullptr);
                const bool uses_cands  = (l > kCandidateSourceLayer) &&
                                         (comp_max_len > kCandidateThreshold) &&
                                         (sc.l20_cand_blocks != nullptr);

                auto run_idx_window = [&](int q0, int qc, int eff_nn, const int32_t* bt_ptr,
                                          int32_t* ragged_dst, int32_t* indptr_dst) noexcept {
                    sybila_mla_decode_indexer_logits(
                        sc.idx_q_fp8 + static_cast<size_t>(q0) * kIdxHeads * kIdxHeadDim,
                        owner_kv.idx_kv_val[static_cast<size_t>(c_kv_si)],
                        owner_kv.idx_kv_sc[static_cast<size_t>(c_kv_si)],
                        sc.idx_w_out + static_cast<size_t>(q0) * kIdxHeads,
                        sc.comp_row_lens + q0, bt_ptr,
                        idx_logits, sc.oob_flag,
                        static_cast<int64_t>(eff_nn) * kIdxHeads * kIdxHeadDim,
                        static_cast<int64_t>(kIdxHeads) * kIdxHeadDim,
                        kIdxHeadDim,
                        static_cast<int64_t>(comp_bs) * kIdxHeadDim,
                        comp_bs, P.max_blocks_per_req, row_stride,
                        qc, eff_nn, comp_bs, P.max_blocks_per_req, comp_max_len,
                        owner_kv.max_blocks, /*ctx_per_row=*/1, stream);
                    if (is_cand_src) {
                        sybila_mla_candidate_blocks_2048(
                            idx_logits, sc.comp_row_lens + q0,
                            sc.l20_cand_blocks + static_cast<size_t>(q0) * kCandidateTopkBlocks,
                            qc, row_stride, /*next_n=*/1,
                            kCandidateBlockSize, kCandidateTopkBlocks, stream);
                    } else if (uses_cands) {
                        sybila_mla_mask_logits_candidates(
                            idx_logits, sc.comp_row_lens + q0,
                            sc.l20_cand_blocks + static_cast<size_t>(q0) * kCandidateTopkBlocks,
                            qc, row_stride, kCandidateBlockSize, kCandidateTopkBlocks, stream);
                    }
                    sybila_mla_topk_512_decode_and_pack(
                        idx_logits, sc.comp_row_lens + q0, nullptr,
                        cur_tok_req_slot + q0, P.block_table,
                        ragged_dst, indptr_dst, sc.topk_lens + q0,
                        row_stride, P.max_blocks_per_req, comp_bs, qc, /*next_n=*/1, stream);
                };

                if (args.prefill_mode == 0 && max_rows_fit >= T_cur) {
                    // Decode / verify (100% HIPGraph-safe, handles arbitrary ar.step_req_slots!)
                    const int eff_nn    = (args.qlen_uniform > 0) ? args.qlen_uniform : T_cur;
                    const int copy_cols = std::min(P.max_blocks_per_req, (comp_max_len + comp_bs - 1) / comp_bs + 2);
                    if (copy_cols > gathered_bt_cols) {
                        sybila_mla_gather_batch_bt(
                            P.block_table, ar.step_req_slots, P.batch_block_table,
                            args.num_reqs, P.max_blocks_per_req, copy_cols, stream);
                        gathered_bt_cols = copy_cols;
                    }
                    run_idx_window(0, T_cur, eff_nn, P.batch_block_table, sc.topk_ragged, sc.topk_indptr);
                    topk_indptr_valid_ratio   = 0;
                    topk_indptr_valid_tok_off = -1;
                } else {
                    // Eager prefill (single request at args.single_prefill_req_slot): chunk cleanly to fit 32 MiB!
                    const int32_t* req_bt = P.block_table +
                        static_cast<size_t>(args.single_prefill_req_slot) * static_cast<size_t>(P.max_blocks_per_req);
                    if (max_rows_fit >= T_cur) {
                        run_idx_window(0, T_cur, T_cur, req_bt, sc.topk_ragged, sc.topk_indptr);
                        if (args.prefill_mode != 0) {
                            topk_indptr_valid_ratio   = ratio;
                            topk_indptr_valid_tok_off = tok_off;
                        }
                    } else if (args.prefill_mode != 0 && args.max_ctx_len >= T) {
                        // Zero-sync deterministic prefill chunking: in single-request prefill,
                        // cur_positions[i] == pf_start_pos + i (strictly contiguous, including after
                        // is_l20_cut where tok_off == T - 128), so comp_row_lens[i] == (pos_i + 1) / ratio
                        // and topk_lens[i] == min(comp_row_lens[i], 512) are 100% deterministic!
                        // Compute sc.topk_indptr once per (ratio, tok_off) purely on GPU (ZERO D2H, ZERO sync!).
                        const int64_t pf_start_pos = static_cast<int64_t>(args.max_ctx_len) -
                                                     static_cast<int64_t>(T) +
                                                     static_cast<int64_t>(tok_off);
                        if (topk_indptr_valid_ratio != ratio || topk_indptr_valid_tok_off != tok_off) {
                            sybila_mla_dense_topk_pack(
                                sc.topk_ragged, sc.topk_indptr, sc.topk_lens,
                                cur_positions, nullptr, cur_tok_req_slot, P.block_table,
                                P.max_blocks_per_req, comp_bs, ratio, T_cur, kSparseTopK, stream);
                            topk_indptr_valid_ratio   = ratio;
                            topk_indptr_valid_tok_off = tok_off;
                        }
                        int32_t running_off = 0;
                        for (int q0 = 0; q0 < T_cur; q0 += max_rows_fit) {
                            const int qc = std::min(max_rows_fit, T_cur - q0);
                            run_idx_window(q0, qc, qc, req_bt, sc.topk_ragged + running_off, sc.chunk_indptr);
                            if (pf_start_pos + static_cast<int64_t>(q0) >= static_cast<int64_t>(kSparseTopK) * ratio) {
                                running_off += qc * kSparseTopK;
                            } else {
                                for (int i = 0; i < qc; ++i) {
                                    const int64_t p  = pf_start_pos + static_cast<int64_t>(q0 + i);
                                    const int32_t cl = (ratio == 2)
                                        ? static_cast<int32_t>((p + 1LL) >> 1)
                                        : static_cast<int32_t>(p + 1LL);
                                    running_off += (cl < kSparseTopK) ? cl : kSparseTopK;
                                }
                            }
                        }
                    } else {
                        std::vector<int32_t> h_indptr(static_cast<size_t>(T_cur + 1), 0);
                        std::vector<int32_t> h_cptr;
                        int32_t running_off = 0;
                        for (int q0 = 0; q0 < T_cur; q0 += max_rows_fit) {
                            const int qc = std::min(max_rows_fit, T_cur - q0);
                            run_idx_window(q0, qc, qc, req_bt, sc.topk_ragged + running_off, sc.chunk_indptr);
                            h_cptr.resize(static_cast<size_t>(qc + 1));
                            (void)hipMemcpyAsync(h_cptr.data(), sc.chunk_indptr,
                                                 static_cast<size_t>(qc + 1) * sizeof(int32_t),
                                                 hipMemcpyDeviceToHost, stream);
                            (void)hipStreamSynchronize(stream);
                            for (int i = 1; i <= qc; ++i) {
                                h_indptr[static_cast<size_t>(q0 + i)] = running_off + h_cptr[static_cast<size_t>(i)];
                            }
                            running_off += h_cptr[static_cast<size_t>(qc)];
                        }
                        (void)hipMemcpyAsync(sc.topk_indptr, h_indptr.data(),
                                             h_indptr.size() * sizeof(int32_t),
                                             hipMemcpyHostToDevice, stream);
                        (void)hipStreamSynchronize(stream);
                        topk_indptr_valid_ratio   = 0;
                        topk_indptr_valid_tok_off = -1;
                    }
                }
            }
        }

        // 2d. MLA Sparse + SWA Attention (cu_count-aware splits + Q-tiled / 2-tok dispatch!)
        const int c_kv_si = consumer_kv_src(l);
        const bool has_extra = (c_kv_si >= 0);
        const int extra_bs = has_extra ? ((c_kv_si < kNumR2Sources) ? kCompR2BlockSize : kCompR1BlockSize) : 0;
        const int kv_owner_rank = has_extra
            ? ctx.global_rank(stage_of_dsv41_layer(kKvSourceLayers[c_kv_si], pp), tp_rank) : rank;
        const auto& owner_kv_pool = pools_[static_cast<size_t>(kv_owner_rank)];

        const int comp_ratio      = (c_kv_si < kNumR2Sources) ? 2 : 1;
        const int comp_max_len    = has_extra ? std::max(1, (args.max_ctx_len + comp_ratio - 1) / comp_ratio) : 0;
        const bool extra_is_sparse = has_extra && (comp_max_len > kSparseTopK);
        // has_extra == 3 hints unsorted sparse topk-512 (keep full T*splits 1-tok CTAs);
        // has_extra == 1 (dense_topk_pack) & 0 (SWA) enable Q-tiled Bq=8 prefill & 2-tok MTP decode!
        const int32_t mla_has_extra = !has_extra ? 0 : (extra_is_sparse ? 3 : 1);

        const int dec_cap = std::max(ar.max_dec_toks, 64);
        const int cu      = dsv41_cached_cu_count();
        const int max_sp  = dsv41_max_attn_splits();
        int num_splits = 1;
        if (args.prefill_mode == 0 && T_cur <= dec_cap) {
            if (!has_extra) {
                const int eff_q = (T_cur >= 2) ? ((T_cur + 1) / 2) : 1;
                num_splits = std::clamp(cu / std::max(eff_q * 16, 1), 2, std::min(max_sp, 8));
            } else if (T_cur <= 16 && args.max_ctx_len <= 512) {
                const int base_sp = (c_kv_si < kNumR2Sources) ? 6 : 8;
                num_splits = std::clamp((base_sp * cu) / 104, 2, std::min(max_sp, 40));
            } else {
                const int eff_q       = (!extra_is_sparse && T_cur >= 2) ? ((T_cur + 1) / 2) : T_cur;
                const int target_ctas = (T_cur <= 7) ? cu : (2 * cu);
                num_splits = std::clamp((target_ctas + eff_q - 1) / eff_q, 2, std::min(max_sp, 40));
            }
        }

        for (int hg = 0; hg < heads_local; hg += 8) {
            const uint16_t* q_grp = static_cast<const uint16_t*>(sc.q_full_buf)  + static_cast<size_t>(hg) * kHeadDim;
            uint16_t*       o_grp = static_cast<uint16_t*>(sc.attn_out_buf)      + static_cast<size_t>(hg) * kHeadDim;
            sybila_mla_sparse_attn_decode(
                q_grp,
                layer_swa_cache, sc.swa_ragged, sc.swa_indptr,
                has_extra ? owner_kv_pool.comp_kv[static_cast<size_t>(c_kv_si)] : nullptr,
                has_extra ? sc.topk_ragged : nullptr,
                has_extra ? sc.topk_indptr : nullptr,
                L.attn_sink ? (L.attn_sink + hg) : nullptr,
                cur_positions, layer_rope,
                sc.attn_part_m, sc.attn_part_l, sc.attn_part_acc,
                (num_splits >= 2) ? sc.attn_done : nullptr,
                o_grp,
                static_cast<int64_t>(heads_local) * kHeadDim, kHeadDim,
                swa_blk_stride,
                has_extra ? static_cast<int64_t>(extra_bs) * kKvFp8TokBytes : 0,
                static_cast<int64_t>(heads_local) * kHeadDim, kHeadDim,
                kRopeDim, T_cur,
                swa_num_rows,
                has_extra ? (owner_kv_pool.max_blocks * extra_bs) : 0,
                kSwaBlockSize, extra_bs, kAttnScale, num_splits,
                mla_has_extra, L.attn_sink ? 1 : 0, /*fuse_inv_rope=*/1, stream);
        }

        // Persist trailing <=128 SWA tokens back into circular ring after linear prefill!
        if (use_linear_swa && !is_l20_cut) {
            const int32_t keep = std::min(T_cur, kSwaWindow);
            sybila_mla_swa_ring_copy(
                P.swa_kv[static_cast<size_t>(l)], sc.pref_swa_kv,
                args.single_prefill_req_slot, cur_chunk_start_pos + T_cur - keep, keep,
                cur_lin_pre_len + T_cur - keep,
                ring_slots, kSwaBlockSize, swa_blk_stride, /*ring_to_linear=*/0, stream);
        }
        // After L20 cut finishes attention with L20's full linear buffer, rebuild compact causal plan for L21..L39!
        if (is_l20_cut) {
            cur_lin_pre_len     = 0;
            cur_chunk_start_pos = chunk_start_pos + tok_off;
            sybila_mla_swa_ring_meta(
                cur_positions, cur_tok_req_slot,
                sc.swa_slots, sc.swa_ragged, sc.swa_indptr, sc.topk_lens,
                T_cur, ring_slots, kSwaWindow, /*linear_pre_len=*/0,
                /*noncausal_qlen=*/0, /*block_cap=*/0, stream);
        }

        // 2e. Grouped MLA Output Projection (wo_a -> wo_b)
        run_grouped_wo_a(ctx, rank, sc.attn_out_buf, L.wo_a, L.wo_a_groups, sc.o_lora_buf, T_cur, stream);
        run_mxfp8_linear(ctx, rank, sc.o_lora_buf,   L.wo_b, sc.x_sub_out,  T_cur, stream);
        if (args.lora && args.lora->active) {
            const int o_lora_local = kOLoraRank / tp;
            args.lora->apply(l, LoraTarget::kOProj, sc.o_lora_buf, o_lora_local, 0,
                             sc.x_sub_out, kHiddenSize, 0, T_cur, o_lora_local, kHiddenSize, false, stream);
        }
        timer.mark(StageTag::Attn);

        // 2f. Seam 1: Join overlapped hc_attn (+ moe_out_f32 pre-zero) -> Fused xGMI AR + mHC Post + Collapse + ffn_norm
        join_mhc();
        sybila_xgmi_ar_mhc_combine_norm(
            xp, sc.x_sub_out, /*in_is_f32=*/0, nullptr,
            res_cur, sc.mhc_post_mix, sc.mhc_comb_mix, sc.mhc_pre_mix, L.ffn_norm,
            res_nxt, sc.x_norm, nullptr, 0,
            T_cur, kHiddenSize, kRmsEps, sq, stream);
        std::swap(res_cur, res_nxt);

        // 2g. Track-A-v2 CU-Masked Overlap:
        //   - Fork L.hc_ffn onto mhc_dec_streams[rank] (reads res_cur, writes sc.mhc_*)
        //   - Fork Shared Expert (sh_w13 + sh_w2, when no LoRA on down_proj & no rocBLAS fallback)
        //     onto aux_dec_streams[rank] (reads sc.x_norm, writes sc.hsaco_splitk_f32/fsk_done_cnt & sc.sh_*)
        //   - Run Router + Routed MoE concurrently on stream (reads sc.x_norm, writes sc.router_partial_f32/dedup/moe_*)
        const bool has_hc_ffn   = (L.hc_ffn.fn != nullptr && L.hc_ffn.base != nullptr && L.hc_ffn.scale != nullptr);
        const bool fork_mhc_ffn = cu_overlap && has_hc_ffn;
        const bool sh_has_lora  = (args.lora && args.lora->active && args.lora->has_module(l, LoraTarget::kDownProj));
        const int  sh_max_t     = (L.sh_w13.layout_nt > 0 && L.sh_w2.layout_nt > 0) ? 128 : 32;
        const bool fork_sh      = cu_overlap && !sh_has_lora && (T_cur <= sh_max_t);

        if (fork_mhc_ffn || fork_sh) {
            hipEvent_t fev = ctx.aux_fork_ev_ring[rank][fork_ev_idx++ & 63];
            (void)hipEventRecord(fev, stream);
            if (fork_mhc_ffn) {
                (void)hipStreamWaitEvent(mhc_stream, fev, 0);
                run_mhc_prenorm(L.hc_ffn, mhc_stream);
                mhc_join_slot = join_ev_idx++ & 63;
                (void)hipEventRecord(ctx.aux_join_ev_ring[rank][mhc_join_slot], mhc_stream);
                mhc_pending = true;
            }
            if (fork_sh) {
                (void)hipStreamWaitEvent(aux_stream, fev, 0);
                run_mxfp8_sh_w13_swiglu(ctx, rank, sc.x_norm, L.sh_w13, sc.sh_act, T_cur, sh_inter_l, aux_stream);
                run_mxfp8_linear(ctx, rank, sc.sh_act, L.sh_w2, sc.sh_out, T_cur, aux_stream);
                aux_join_slot = join_ev_idx++ & 63;
                (void)hipEventRecord(ctx.aux_join_ev_ring[rank][aux_join_slot], aux_stream);
                aux_pending = true;
            }
        }
        if (!fork_mhc_ffn) {
            run_mhc_prenorm(L.hc_ffn, stream);
        }
        timer.mark(StageTag::MhcAr);

        if (!fork_sh) {
            run_mxfp8_sh_w13_swiglu(ctx, rank, sc.x_norm, L.sh_w13, sc.sh_act, T_cur, sh_inter_l, stream);
            run_mxfp8_linear(ctx, rank, sc.sh_act, L.sh_w2, sc.sh_out, T_cur, stream);
            if (sh_has_lora) {
                args.lora->apply(l, LoraTarget::kDownProj, sc.sh_act, sh_inter_l, 0,
                                 sc.sh_out, kHiddenSize, 0, T_cur, sh_inter_l, kHiddenSize, false, stream);
            }
        }

        // 2h. 384-Expert MXFP4 Routed MoE (Level-3 gfx90a .hsaco on pure-TP 288-slices, else full-inter EP / generic!)
        const bool use_vl_bias = (cur_vis_map != nullptr && L.router_bias_vl != nullptr);
        const bool prezeroed   = moe_out_prezeroed;
        moe_out_prezeroed      = false;
        if (layer_uses_moe_hsaco(l)) {
            run_mxfp4_moe_hsaco(
                ctx, rank, sc.x_norm, L.router_w, L.router_w_p16, L.router_bias,
                L.w13_fp4, L.w13_scale, L.w2_fp4, L.w2_scale,
                T_cur, kNumExperts, kTopKExperts, moe_inter_l / 288, stream,
                use_vl_bias ? L.router_bias_vl : nullptr,
                use_vl_bias ? cur_vis_map : nullptr,
                prezeroed);
        } else {
            run_mxfp4_moe_generic(
                ctx, rank, sc.x_norm, L.router_w, L.router_w_p16, L.router_bias,
                L.w13_fp4, L.w13_scale, L.w2_fp4, L.w2_scale,
                T_cur, kNumExperts, kTopKExperts, moe_inter_l, ep_active, stream,
                use_vl_bias ? L.router_bias_vl : nullptr,
                use_vl_bias ? cur_vis_map : nullptr);
        }
        timer.mark(StageTag::Moe);

        // 2i. Seam 2: Join overlapped Shared Expert & hc_ffn strictly BEFORE Fused xGMI AR + mHC Post
        join_aux();
        join_mhc();
        const int aux_slot = aux_capture_slot_after_layer(l);
        const bool next_is_engram = (!is_stage_tail) && engram_loaded_ && (engram_index(l + 1) >= 0);

        if (is_stage_tail && !is_last) {
            // Non-final PP stage tail: post_only directly into pp_out, then pack ffn_pre + topk!
            void* ffn_res_dst = (pp_out != nullptr) ? pp_out : res_nxt;
            sybila_xgmi_ar_mhc_combine_norm(
                xp, sc.moe_out_f32, /*in_is_f32=*/1, sc.sh_out,
                res_cur, sc.mhc_post_mix, sc.mhc_comb_mix,
                /*pre_mix=*/nullptr, /*norm_w=*/nullptr,
                ffn_res_dst, /*out_normed=*/nullptr, nullptr, 0,
                T_cur, kHiddenSize, kRmsEps, sq, stream);
            if (pp_out != nullptr) {
                auto* pp_bytes = static_cast<uint8_t*>(pp_out);
                (void)hipMemcpyAsync(pp_bytes + static_cast<size_t>(T_cur) * kMhcTotalDim * 2ULL,
                                     sc.mhc_pre_mix, static_cast<size_t>(T_cur) * 4 * sizeof(float),
                                     hipMemcpyDeviceToDevice, stream);
                (void)hipMemcpyAsync(pp_bytes + static_cast<size_t>(T_cur) * 40976ULL,
                                     sc.topk_ragged, static_cast<size_t>(T_cur) * kSparseTopK * sizeof(int32_t),
                                     hipMemcpyDeviceToDevice, stream);
                (void)hipMemcpyAsync(pp_bytes + static_cast<size_t>(T_cur) * 43024ULL,
                                     sc.topk_indptr, static_cast<size_t>(T_cur + 1) * sizeof(int32_t),
                                     hipMemcpyDeviceToDevice, stream);
                if (range.end > kCandidateSourceLayer && args.max_ctx_len > kCandidateThreshold && sc.l20_cand_blocks) {
                    (void)hipMemcpyAsync(pp_bytes + static_cast<size_t>(T_cur) * 43040ULL,
                                         sc.l20_cand_blocks,
                                         static_cast<size_t>(T_cur) * kCandidateTopkBlocks * sizeof(int32_t),
                                         hipMemcpyDeviceToDevice, stream);
                }
            }
            timer.mark(StageTag::MhcAr);
            timer.finalize(args.prof);
            return;
        }

        if (next_is_engram) {
            // Post-only -> Engram in-place on res_cur -> collapse with ffn_pre + next attn_norm -> next hc_attn!
            sybila_xgmi_ar_mhc_combine_norm(
                xp, sc.moe_out_f32, /*in_is_f32=*/1, sc.sh_out,
                res_cur, sc.mhc_post_mix, sc.mhc_comb_mix,
                /*pre_mix=*/nullptr, /*norm_w=*/nullptr,
                res_nxt, /*out_normed=*/nullptr, nullptr, 0,
                T_cur, kHiddenSize, kRmsEps, sq, stream);
            std::swap(res_cur, res_nxt);

            run_engram_layer(l + 1);

            const void* next_norm = W.layers[static_cast<size_t>(l + 1)].attn_norm;
            sybila_xgmi_ar_mhc_combine_norm(
                nullptr, P.mhc_zero_x, 0, nullptr,
                res_cur, P.mhc_zero4, P.mhc_eye16,
                sc.mhc_pre_mix, next_norm,
                res_nxt, sc.x_norm, nullptr, 0,
                T_cur, kHiddenSize, kRmsEps, nullptr, stream);
            std::swap(res_cur, res_nxt);
            schedule_mhc_attn(W.layers[static_cast<size_t>(l + 1)].hc_attn,
                              layer_uses_moe_hsaco(l + 1));
        } else {
            const void* next_norm = (!is_stage_tail)
                ? W.layers[static_cast<size_t>(l + 1)].attn_norm
                : W.final_norm_w;
            void* aux_dst = (aux_slot >= 0 && args.capture_h_for_spec)
                ? static_cast<void*>(static_cast<uint8_t*>(sc.aux_staging) +
                                     static_cast<size_t>(tok_off) * 3ULL * kHiddenSize * 2ULL)
                : nullptr;
            sybila_xgmi_ar_mhc_combine_norm(
                xp, sc.moe_out_f32, /*in_is_f32=*/1, sc.sh_out,
                res_cur, sc.mhc_post_mix, sc.mhc_comb_mix,
                sc.mhc_pre_mix, next_norm,
                res_nxt, sc.x_norm,
                aux_dst,
                (aux_slot >= 0) ? aux_slot : 0,
                T_cur, kHiddenSize, kRmsEps, sq, stream);
            std::swap(res_cur, res_nxt);
            if (!is_stage_tail) {
                schedule_mhc_attn(W.layers[static_cast<size_t>(l + 1)].hc_attn,
                                  layer_uses_moe_hsaco(l + 1));
            }
        }
        timer.mark(StageTag::MhcAr);
    }

    // 3. LM Head (vocab-sharded across last-stage TP ranks -> fused greedy argmax or FP32 local_logits_f32)
    if (args.run_lm_head) {
        const int lm_n   = (args.lm_head_num_toks > 0) ? args.lm_head_num_toks : T_cur;
        const int lm_off = (trimmed_at_l20 && args.lm_head_tok_offset >= tok_off)
            ? (args.lm_head_tok_offset - tok_off) : args.lm_head_tok_offset;
        const uint16_t* lm_x = static_cast<const uint16_t*>(sc.x_norm) +
                               static_cast<size_t>(lm_off) * kHiddenSize;
        models_common::dispatch_lm_head_bf16(
            ctx, rank, lm_x, W.lm_head_w,
            lm_n, kHiddenSize, vocab_local, vocab_start,
            args.output_full_logits, ar.pred_tokens, stream);
        timer.mark(StageTag::LmHead);
    }

    timer.finalize(args.prof);
}

// ============================================================================
// DSpark 3-Layer Parallel Speculator + Rank-256 Markov Head (forward_mtp_rank)
//
// Protocol (100% HIPGraph-safe on decode!):
//   - Prefill chunk (args.is_prefill == true):
//       1) Trims context-KV write to trailing T_ctx = min(T, 128) tokens from sc.aux_staging
//       2) Projects aux_staging -> mtp.0.main_proj + mtp.0.main_norm -> inserts SWA KV into L40..42
//       3) If select_mtp_k > 0 && next_ids_dev != nullptr: proposes K parallel drafts into preds_out_dev!
//   - Decode verify tail (args.is_prefill == false):
//       1) Inserts accepted context tokens (q_off < num_accepted[r]) into L40..42 SWA KV
//       2) Runs 3L DSpark SWA Capped-Noise (block_cap=5) + mHC + 128-expert MXFP4 MoE (topk=3)
//       3) Runs lm_head -> Rank-256 Markov head for K steps (greedy OR stochastic with draft_probs_f32!)
// ============================================================================

void Dsv41Arch::forward_mtp_rank(GpuContext& ctx, int rank, const MtpForwardArgs& args) {
    if (!dspark_loaded_ || !ctx.is_last_stage(rank)) return;

    const auto& W  = weights_[static_cast<size_t>(rank)];
    auto&       P  = pools_[static_cast<size_t>(rank)];
    auto&       sc = scratch_[static_cast<size_t>(rank)];
    auto&       ar = ctx.arena[rank];
    const auto* xp = &ctx.xgmi_peers[rank];
    uint64_t*   sq = ctx.xgmi[rank].seq_cnt;
    const hipStream_t stream =
        (ctx.cfg.enable_track_a_cumask && ctx.track_a_streams_ready &&
         !args.is_prefill && ctx.main_dec_streams[rank])
            ? ctx.main_dec_streams[rank]
            : ctx.main_streams[rank];
    const hipStream_t mhc_stream = ctx.mhc_dec_streams[rank];
    const hipStream_t aux_stream = ctx.aux_dec_streams[rank];
    const bool cu_overlap =
        ctx.cfg.enable_track_a_cumask && ctx.track_a_streams_ready &&
        !args.is_prefill && !dsv41_cu_overlap_disabled() &&
        ctx.main_dec_streams[rank] != nullptr &&
        mhc_stream != nullptr && aux_stream != nullptr &&
        ctx.aux_fork_ev_ring[rank][0] != nullptr &&
        ctx.aux_join_ev_ring[rank][0] != nullptr;

    const int B            = args.num_reqs;
    const int K            = args.select_mtp_k;
    const int tp           = std::max(1, ctx.tp_size);
    const int tp_rank      = ctx.tp_rank_of(rank);
    const int root         = ctx.last_stage_root();
    const bool is_root     = (rank == root);
    const bool ep_active   = (ep_size_ > 1 && ep_size_ == tp);
    const int heads_local  = kNumHeads / tp;
    const int sh_inter_l   = kSharedInterSize / tp;
    const int moe_inter_l  = ep_active ? kMoeInterSize : (kMoeInterSize / tp);
    const int vocab_local  = kVocabSize / tp;
    const int vocab_start  = tp_rank * vocab_local;
    const int vocab_end    = vocab_start + vocab_local;
    const int ring_slots   = P.swa_ring_blocks * kSwaBlockSize; // 256
    const int64_t swa_blk_stride = static_cast<int64_t>(kSwaBlockSize) * kKvFp8TokBytes;

    // 1. Prepare accepted context SWA slots & draft query inputs on GPU
    int T_ctx = args.num_tokens;
    int ctx_off = 0;
    if (args.is_prefill && T_ctx > kSwaWindow) {
        ctx_off = T_ctx - kSwaWindow;
        T_ctx   = kSwaWindow;
    }
    const bool do_draft = (B > 0 && K > 0 && args.next_ids_dev != nullptr);
    const int target_qlen = (!args.is_prefill && B > 0) ? (args.num_tokens / B) : 0;

    const int64_t* tgt_pos  = (args.positions_dev    != nullptr ? args.positions_dev    : ar.step_positions)    + ctx_off;
    const int32_t* tgt_treq = (args.tok_req_slot_dev != nullptr ? args.tok_req_slot_dev : ar.step_tok_req_slot) + ctx_off;
    const void*    ctx_aux  = static_cast<const uint8_t*>(sc.aux_staging) +
                              static_cast<size_t>(ctx_off) * 3ULL * kHiddenSize * 2ULL;

    sybila_dspark_prepare_inputs(
        do_draft ? args.next_ids_dev : nullptr,
        ar.step_req_slots,
        P.req_seq_lens,
        (T_ctx > 0) ? tgt_pos  : nullptr,
        (T_ctx > 0) ? tgt_treq : nullptr,
        (!args.is_prefill) ? ar.num_accepted : nullptr,
        do_draft ? sc.dspark_q_ids  : nullptr,
        do_draft ? sc.dspark_q_pos  : nullptr,
        do_draft ? sc.dspark_q_treq : nullptr,
        (T_ctx > 0) ? sc.dspark_ctx_swa_slots : nullptr,
        do_draft ? B : 0, T_ctx, target_qlen, do_draft ? K : 0,
        ring_slots, kNoiseTokenId, max_pos_, args.is_prefill ? 1 : 0, stream);

    // 2. Context-KV Insert into all 3 DSpark SWA layers (L40..42) from target aux_staging [T_ctx, 15360]
    if (T_ctx > 0 && W.mtp_main_proj.w != nullptr && W.mtp_main_norm != nullptr) {
        if (W.mtp_main_proj_sharded && sc.mtp_main_shard_out != nullptr) {
            run_mxfp8_linear(ctx, rank, ctx_aux, W.mtp_main_proj, sc.mtp_main_shard_out, T_ctx, stream);
            sybila_xgmi_allgather(xp, sc.mtp_main_shard_out, sc.x_sub_out, T_ctx, kHiddenSize / tp, /*gather_dim=*/1, sq, stream);
        } else {
            run_mxfp8_linear(ctx, rank, ctx_aux, W.mtp_main_proj, sc.x_sub_out, T_ctx, stream);
        }
        sybila_rmsnorm_bf16(sc.x_sub_out, W.mtp_main_norm, sc.x_norm, T_ctx, kHiddenSize, kRmsEps, stream);

        if (W.dspark_ctx_wkv3.layout_nt == 2 && W.dspark_ctx_wkv3.w && W.dspark_ctx_wkv3.scale &&
            sc.hsaco_splitk_f32) {
            const float* ctx_part = sc.hsaco_splitk_f32;
            int ctx_splits = 1;
            if (T_ctx <= 16 && W.use_gfx90a_hsaco && W.hsaco.registry) {
                const char* stem = (T_ctx <= 8) ? "mxfp8v2_1536x5120_w4_g8_m8_v21_kp"
                                                : "mxfp8v2_1536x5120_w4_g8_m16_v21_kp";
                if (hipFunction_t fn = W.hsaco.registry->get(stem)) {
                    sybila::hsaco::DecodeMxfp8Args a{};
                    a.x       = reinterpret_cast<uint64_t>(sc.x_norm);
                    a.w_p     = reinterpret_cast<uint64_t>(W.dspark_ctx_wkv3.w);
                    a.s_p     = reinterpret_cast<uint64_t>(W.dspark_ctx_wkv3.scale);
                    a.out_ptr = reinterpret_cast<uint64_t>(sc.hsaco_splitk_f32);
                    a.M       = T_ctx;
                    (void)sybila::hsaco::HsacoRegistry::launch(fn, 48, 8, 1, 256, 1, 1, 0, stream, a);
                    ctx_splits = 8;
                } else {
                    sybila_gemm_mxfp8_packed_medm(sc.x_norm, W.dspark_ctx_wkv3.w, W.dspark_ctx_wkv3.scale,
                                                  sc.hsaco_splitk_f32, T_ctx, 1536, kHiddenSize, 2, 1, stream);
                }
            } else if (T_ctx <= 128) {
                sybila_gemm_mxfp8_packed_medm(sc.x_norm, W.dspark_ctx_wkv3.w, W.dspark_ctx_wkv3.scale,
                                              sc.hsaco_splitk_f32, T_ctx, 1536, kHiddenSize, 2, 1, stream);
            } else {
                sybila_dequant_mxfp8_packed_to_bf16(W.dspark_ctx_wkv3.w, W.dspark_ctx_wkv3.scale,
                                                    sc.dequant_w_buf, 1536, kHiddenSize, 2, stream);
                ctx.rocblas[rank].set_stream(stream);
                ctx.rocblas[rank].gemm_bf16_nt(sc.x_norm, sc.dequant_w_buf, sc.q_full_buf,
                                               T_ctx, 1536, kHiddenSize, /*out_f32=*/true);
                ctx_part = static_cast<const float*>(sc.q_full_buf);
            }
            sybila_dsv41_reduce_splitk_dspark_ctx_kv_3layer(
                ctx_part,
                W.draft_layers[0].kv_norm, W.draft_layers[1].kv_norm, W.draft_layers[2].kv_norm,
                P.swa_kv[kNumTargetLayers + 0], P.swa_kv[kNumTargetLayers + 1], P.swa_kv[kNumTargetLayers + 2],
                sc.dspark_ctx_swa_slots, tgt_pos, W.cos_sin_swa,
                T_ctx, ctx_splits, kSwaBlockSize, swa_blk_stride, kRopeDim, kRmsEps, stream);
        } else {
            for (int dl = 0; dl < kNumDraftLayers; ++dl) {
                const auto& D = W.draft_layers[static_cast<size_t>(dl)];
                run_mxfp8_linear(ctx, rank, sc.x_norm, D.wkv, sc.kv_lora_buf, T_ctx, stream);
                sybila_rmsnorm_bf16(sc.kv_lora_buf, D.kv_norm, sc.kv_lora_buf, T_ctx, kKvLoraRank, kRmsEps, stream);
                sybila_mla_qrope_swa_insert_nh(
                    /*q_bf16=*/nullptr, sc.kv_lora_buf, P.swa_kv[static_cast<size_t>(kNumTargetLayers + dl)],
                    sc.dspark_ctx_swa_slots, tgt_pos, W.cos_sin_swa,
                    T_ctx, heads_local, kSwaBlockSize, swa_blk_stride, kRopeDim, stream);
            }
        }
    }

    if (!do_draft) return;

    // 3. Build non-causal Capped-Noise SWA metadata (block_cap = 5) for T_q = B * K draft tokens
    const int T_q = B * K;
    sybila_mla_swa_ring_meta(
        sc.dspark_q_pos, sc.dspark_q_treq,
        sc.swa_slots, sc.swa_ragged, sc.swa_indptr, sc.topk_lens,
        T_q, ring_slots, kSwaWindow, /*linear_pre_len=*/-1,
        /*noncausal_qlen=*/K, /*block_cap=*/kDraftBlockCap, stream);

    // 4. Draft Entry: Embed [anchor, NOISE...] -> AR -> mHC broadcast + L40 attn_norm + L40 hc_attn
    void* res_cur = sc.residual_4h_a;
    void* res_nxt = sc.residual_4h_b;
    // Start DSpark's 6 forks / 9 joins maximally separated from Target's ring tail across all PP topologies.
    int  fork_ev_idx       = 48;
    int  join_ev_idx       = 0;
    bool mhc_pending       = false;
    int  mhc_join_slot     = 0;
    bool aux_pending       = false;
    int  aux_join_slot     = 0;
    bool moe_out_prezeroed = false;

    auto run_mhc_q = [&](const MhcWeights& hc, hipStream_t dst_stream) {
        if (hc.fn != nullptr && hc.base != nullptr && hc.scale != nullptr) {
            sybila_mhc_prenorm_sinkhorn(
                res_cur, hc.fn, hc.scale, hc.base,
                sc.mhc_partial, sc.mhc_done_cnt,
                sc.mhc_pre_mix, sc.mhc_post_mix, sc.mhc_comb_mix,
                T_q, kMhcTotalDim, /*g_sp=*/40, kRmsEps, kHcEps, kHcEps, 2.0f, kSinkhornIters, dst_stream);
        }
    };
    auto draft_uses_moe_hsaco = [&](int draft_l) noexcept -> bool {
        const auto& DL = W.draft_layers[static_cast<size_t>(draft_l)];
        return !ep_active && DL.experts_prepacked && W.use_gfx90a_hsaco && W.hsaco.registry && W.fp4_lut;
    };
    auto schedule_mhc_attn_q = [&](const MhcWeights& hc, bool prezero_moe_out) {
        moe_out_prezeroed = false;
        const bool has_hc = (hc.fn != nullptr && hc.base != nullptr && hc.scale != nullptr);
        if (cu_overlap && (has_hc || prezero_moe_out)) {
            hipEvent_t fev = ctx.aux_fork_ev_ring[rank][fork_ev_idx++ & 63];
            (void)hipEventRecord(fev, stream);
            (void)hipStreamWaitEvent(mhc_stream, fev, 0);
            if (has_hc) {
                run_mhc_q(hc, mhc_stream);
            }
            if (prezero_moe_out) {
                (void)hipMemsetAsync(sc.moe_out_f32, 0,
                                     static_cast<size_t>(T_q) * kHiddenSize * sizeof(float),
                                     mhc_stream);
                moe_out_prezeroed = true;
            }
            mhc_join_slot = join_ev_idx++ & 63;
            (void)hipEventRecord(ctx.aux_join_ev_ring[rank][mhc_join_slot], mhc_stream);
            mhc_pending = true;
        } else if (has_hc) {
            run_mhc_q(hc, stream);
        }
    };
    auto join_mhc_q = [&]() {
        if (mhc_pending) {
            (void)hipStreamWaitEvent(stream, ctx.aux_join_ev_ring[rank][mhc_join_slot], 0);
            mhc_pending = false;
        }
    };
    auto join_aux_q = [&]() {
        if (aux_pending) {
            (void)hipStreamWaitEvent(stream, ctx.aux_join_ev_ring[rank][aux_join_slot], 0);
            aux_pending = false;
        }
    };

    sybila_vocab_parallel_embed_bf16(
        sc.dspark_q_ids, W.embed_w, sc.x_sub_out,
        T_q, kHiddenSize, vocab_start, vocab_end, stream);
    sybila_xgmi_allreduce(xp, sc.x_sub_out, 0, nullptr, 0, sc.x_norm, T_q, kHiddenSize, sq, stream);
    sybila_mhc_broadcast_and_rmsnorm(
        sc.x_norm, W.draft_layers[0].attn_norm, res_cur, sc.x_norm,
        sc.mhc_pre_mix, T_q, kHiddenSize, kRmsEps, stream);
    schedule_mhc_attn_q(W.draft_layers[0].hc_attn, draft_uses_moe_hsaco(0));

    // 5. 3 DSpark SWA + mHC + 128-Expert MXFP4 MoE Layers (L40, L41, L42)
    const int swa_num_rows = P.max_reqs * ring_slots;
    const int d_eff_q      = (T_q >= 2) ? ((T_q + 1) / 2) : 1;
    const int swa_splits   = std::clamp(
        dsv41_cached_cu_count() / std::max(d_eff_q * 16, 1), 2, std::min(dsv41_max_attn_splits(), 8));

    for (int dl = 0; dl < kNumDraftLayers; ++dl) {
        const auto& D = W.draft_layers[static_cast<size_t>(dl)];
        const int swa_idx = kNumTargetLayers + dl;
        void* d_swa_cache = P.swa_kv[static_cast<size_t>(swa_idx)];

        bool d_fused_swa = false;
        run_mxfp8_wqa_wkv(
            ctx, rank, sc.x_norm, D.fused_wqa_wkv, D.wq_a, D.wkv,
            D.q_norm, D.kv_norm, sc.q_lora_buf, sc.kv_lora_buf,
            d_swa_cache, sc.swa_slots, sc.dspark_q_pos, W.cos_sin_swa,
            T_q, kSwaBlockSize, swa_blk_stride, d_fused_swa, stream);

        const bool d_qrope_done = run_mxfp8_wqb_qrope(
            ctx, rank, sc.q_lora_buf, D.wq_b, sc.q_full_buf,
            sc.dspark_q_pos, W.cos_sin_swa, T_q, /*try_fuse_qrope=*/(T_q <= 16), stream);

        if (!d_fused_swa && !d_qrope_done) {
            sybila_mla_qrope_swa_insert_nh(
                sc.q_full_buf, sc.kv_lora_buf, d_swa_cache,
                sc.swa_slots, sc.dspark_q_pos, W.cos_sin_swa,
                T_q, heads_local, kSwaBlockSize, swa_blk_stride, kRopeDim, stream);
        } else if (d_fused_swa && !d_qrope_done) {
            sybila_mla_qrope_swa_insert_nh(
                sc.q_full_buf, nullptr, nullptr, nullptr,
                sc.dspark_q_pos, W.cos_sin_swa,
                T_q, heads_local, kSwaBlockSize, swa_blk_stride, kRopeDim, stream);
        } else if (!d_fused_swa && d_qrope_done) {
            sybila_mla_qrope_swa_insert_nh(
                nullptr, sc.kv_lora_buf, d_swa_cache,
                sc.swa_slots, sc.dspark_q_pos, W.cos_sin_swa,
                T_q, heads_local, kSwaBlockSize, swa_blk_stride, kRopeDim, stream);
        }

        for (int hg = 0; hg < heads_local; hg += 8) {
            const uint16_t* q_grp = static_cast<const uint16_t*>(sc.q_full_buf) + static_cast<size_t>(hg) * kHeadDim;
            uint16_t*       o_grp = static_cast<uint16_t*>(sc.attn_out_buf)     + static_cast<size_t>(hg) * kHeadDim;
            sybila_mla_sparse_attn_decode(
                q_grp, d_swa_cache, sc.swa_ragged, sc.swa_indptr,
                nullptr, nullptr, nullptr, D.attn_sink ? (D.attn_sink + hg) : nullptr,
                sc.dspark_q_pos, W.cos_sin_swa,
                sc.attn_part_m, sc.attn_part_l, sc.attn_part_acc,
                (swa_splits >= 2) ? sc.attn_done : nullptr, o_grp,
                static_cast<int64_t>(heads_local) * kHeadDim, kHeadDim,
                swa_blk_stride, 0,
                static_cast<int64_t>(heads_local) * kHeadDim, kHeadDim,
                kRopeDim, T_q, swa_num_rows, 0,
                kSwaBlockSize, 0, kAttnScale, swa_splits,
                /*has_extra=*/0, D.attn_sink ? 1 : 0, /*fuse_inv_rope=*/1, stream);
        }

        run_grouped_wo_a(ctx, rank, sc.attn_out_buf, D.wo_a, D.wo_a_groups, sc.o_lora_buf, T_q, stream);
        run_mxfp8_linear(ctx, rank, sc.o_lora_buf,   D.wo_b, sc.x_sub_out,  T_q, stream);

        // Seam 1: Join overlapped hc_attn (+ moe_out_f32 pre-zero) -> AR + mHC + ffn_norm
        join_mhc_q();
        sybila_xgmi_ar_mhc_combine_norm(
            xp, sc.x_sub_out, 0, nullptr,
            res_cur, sc.mhc_post_mix, sc.mhc_comb_mix, sc.mhc_pre_mix, D.ffn_norm,
            res_nxt, sc.x_norm, nullptr, 0,
            T_q, kHiddenSize, kRmsEps, sq, stream);
        std::swap(res_cur, res_nxt);

        // Track-A-v2 CU-masked overlap: fork D.hc_ffn onto mhc_stream & Shared Expert onto aux_stream
        const bool has_hc_ffn   = (D.hc_ffn.fn != nullptr && D.hc_ffn.base != nullptr && D.hc_ffn.scale != nullptr);
        const bool fork_mhc_ffn = cu_overlap && has_hc_ffn;
        const int  sh_max_t     = (D.sh_w13.layout_nt > 0 && D.sh_w2.layout_nt > 0) ? 128 : 32;
        const bool fork_sh      = cu_overlap && (T_q <= sh_max_t);
        if (fork_mhc_ffn || fork_sh) {
            hipEvent_t fev = ctx.aux_fork_ev_ring[rank][fork_ev_idx++ & 63];
            (void)hipEventRecord(fev, stream);
            if (fork_mhc_ffn) {
                (void)hipStreamWaitEvent(mhc_stream, fev, 0);
                run_mhc_q(D.hc_ffn, mhc_stream);
                mhc_join_slot = join_ev_idx++ & 63;
                (void)hipEventRecord(ctx.aux_join_ev_ring[rank][mhc_join_slot], mhc_stream);
                mhc_pending = true;
            }
            if (fork_sh) {
                (void)hipStreamWaitEvent(aux_stream, fev, 0);
                run_mxfp8_sh_w13_swiglu(ctx, rank, sc.x_norm, D.sh_w13, sc.sh_act, T_q, sh_inter_l, aux_stream);
                run_mxfp8_linear(ctx, rank, sc.sh_act, D.sh_w2, sc.sh_out, T_q, aux_stream);
                aux_join_slot = join_ev_idx++ & 63;
                (void)hipEventRecord(ctx.aux_join_ev_ring[rank][aux_join_slot], aux_stream);
                aux_pending = true;
            }
        }
        if (!fork_mhc_ffn) {
            run_mhc_q(D.hc_ffn, stream);
        }
        if (!fork_sh) {
            run_mxfp8_sh_w13_swiglu(ctx, rank, sc.x_norm, D.sh_w13, sc.sh_act, T_q, sh_inter_l, stream);
            run_mxfp8_linear(ctx, rank, sc.sh_act, D.sh_w2, sc.sh_out, T_q, stream);
        }

        // 128-Expert MXFP4 Routed MoE (Level-3 gfx90a .hsaco on pure-TP 288-slices, else full-inter EP / generic!)
        const bool prezeroed = moe_out_prezeroed;
        moe_out_prezeroed    = false;
        if (draft_uses_moe_hsaco(dl)) {
            run_mxfp4_moe_hsaco(
                ctx, rank, sc.x_norm, D.router_w, D.router_w_p16, D.router_bias,
                D.w13_fp4, D.w13_scale, D.w2_fp4, D.w2_scale,
                T_q, kDraftExperts, kDraftTopK, moe_inter_l / 288, stream,
                nullptr, nullptr, prezeroed);
        } else {
            run_mxfp4_moe_generic(
                ctx, rank, sc.x_norm, D.router_w, D.router_w_p16, D.router_bias,
                D.w13_fp4, D.w13_scale, D.w2_fp4, D.w2_scale,
                T_q, kDraftExperts, kDraftTopK, moe_inter_l, ep_active, stream);
        }

        // Seam 2: Join overlapped Shared Expert & hc_ffn strictly BEFORE AR + mHC + next draft attn_norm
        join_aux_q();
        join_mhc_q();
        const void* next_norm = (dl + 1 < kNumDraftLayers)
            ? W.draft_layers[static_cast<size_t>(dl + 1)].attn_norm
            : (W.mtp_out_norm ? W.mtp_out_norm : W.final_norm_w);
        sybila_xgmi_ar_mhc_combine_norm(
            xp, sc.moe_out_f32, 1, sc.sh_out,
            res_cur, sc.mhc_post_mix, sc.mhc_comb_mix, sc.mhc_pre_mix, next_norm,
            res_nxt, sc.x_norm, nullptr, 0,
            T_q, kHiddenSize, kRmsEps, sq, stream);
        std::swap(res_cur, res_nxt);
        if (dl + 1 < kNumDraftLayers) {
            schedule_mhc_attn_q(W.draft_layers[static_cast<size_t>(dl + 1)].hc_attn,
                                draft_uses_moe_hsaco(dl + 1));
        }
    }

    // 6. Base Draft LM-Head [B*K, vocab_local] FP32 -> Rank-256 Markov Head -> draft_tokens [B, K]
    int32_t* drafts_out = (args.preds_out_dev != nullptr) ? args.preds_out_dev : ar.draft_tokens;
    const void* mk_e = markov_loaded_ ? W.markov_embed : nullptr;
    const void* mk_h = markov_loaded_ ? W.markov_head  : nullptr;

    if (!args.output_full_logits) {
        // Greedy path: base logits at ar.local_logits_f32[0 .. B*K)
        sybila_lm_head_logits_f32(sc.x_norm, W.lm_head_w, ar.local_logits_f32,
                                  T_q, kHiddenSize, vocab_local, stream);
        for (int s = 0; s < K; ++s) {
            const int32_t* prev_ptr = (s == 0) ? args.next_ids_dev : ar.mtp_step_preds;
            sybila_dspark_markov_step(
                ar.local_logits_f32, mk_e, mk_h,
                prev_ptr, drafts_out, ar.lm_row_best,
                B, K, s, kVocabSize, vocab_local, vocab_start, kMarkovRank,
                /*commit_prev_to_drafts=*/(s > 0 ? 1 : 0),
                /*write_logits_only=*/0, stream);
            sybila_xgmi_argmax_reduce(xp, ar.lm_row_best, ar.mtp_step_preds, B, sq, stream);
        }
        // Commit final step K-1 winner from ar.mtp_step_preds -> drafts_out[:, K-1]
        sybila_dspark_markov_step(
            nullptr, nullptr, nullptr, ar.mtp_step_preds, drafts_out, nullptr,
            B, K, K, kVocabSize, vocab_local, vocab_start, kMarkovRank,
            /*commit_prev_to_drafts=*/1, /*write_logits_only=*/0, stream);
    } else {
        // Stochastic path (0 extra VRAM!):
        //   base_logits at local_logits_f32 + B*vocab_local; step s biased logits copied to [0 .. B)
        //   so sybila_gather_logits_f32(&ctx.logits_peers, ar.full_logits_f32, B) works seamlessly!
        float* base_logits = ar.local_logits_f32 + static_cast<size_t>(B) * static_cast<size_t>(vocab_local);
        sybila_lm_head_logits_f32(sc.x_norm, W.lm_head_w, base_logits,
                                  T_q, kHiddenSize, vocab_local, stream);
        const int32_t* prev_ptr = args.next_ids_dev;
        const size_t row_bytes  = static_cast<size_t>(vocab_local) * sizeof(float);
        for (int s = 0; s < K; ++s) {
            sybila_dspark_markov_step(
                base_logits, mk_e, mk_h,
                prev_ptr, drafts_out, nullptr,
                B, K, s, kVocabSize, vocab_local, vocab_start, kMarkovRank,
                /*commit_prev_to_drafts=*/(s > 0 ? 1 : 0),
                /*write_logits_only=*/1, stream);
            (void)hipMemcpy2DAsync(
                ar.local_logits_f32, row_bytes,
                base_logits + static_cast<size_t>(s) * static_cast<size_t>(vocab_local),
                static_cast<size_t>(K) * row_bytes,
                row_bytes, static_cast<size_t>(B), hipMemcpyDeviceToDevice, stream);
            sybila_xgmi_barrier(xp, stream);
            if (is_root) {
                sybila_gather_logits_f32(&ctx.logits_peers, ar.full_logits_f32, B, stream);
                sybila_apply_penalties_and_filter_probs(
                    ar.full_logits_f32, ar.sampling_argmax,
                    ar.prompt_seen_bits, ar.gen_token_counts,
                    ar.sampling_descs, ar.step_req_slots,
                    (s > 0) ? drafts_out : nullptr, (s > 0) ? K : 0, 0, s,
                    B, 1, kVocabSize, stream);
                sybila_sample_and_record_tokens(
                    ar.full_logits_f32, ar.sampling_argmax,
                    ar.sampling_descs, ar.step_req_slots,
                    ar.sampling_draft_preds, ar.draft_probs_f32,
                    /*draft_step_k=*/s, kMaxSpecK, /*gen_token_counts=*/nullptr,
                    static_cast<uint32_t>(100 + s), B, kVocabSize, stream);
            }
            sybila_xgmi_barrier(xp, stream);
            prev_ptr = ctx.arena[root].sampling_draft_preds;
        }
        sybila_dspark_markov_step(
            nullptr, nullptr, nullptr, prev_ptr, drafts_out, nullptr,
            B, K, K, kVocabSize, vocab_local, vocab_start, kMarkovRank,
            /*commit_prev_to_drafts=*/1, /*write_logits_only=*/0, stream);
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
    models_common::copy_kv_block_from_pools(
        pools_[static_cast<size_t>(rank)].max_blocks, src_phys_block, dst_phys_block, stream,
        [&](auto&& fn) { for_each_kv_pool(rank, fn); });
}

void Dsv41Arch::snapshot_prefix_slot_rank(GpuContext& ctx, int rank,
                                          int req_slot, int pc_slot,
                                          int32_t boundary_src_block,
                                          int32_t boundary_dst_block,
                                          int boundary_pos,
                                          hipStream_t stream) {
    auto& P = pools_[static_cast<size_t>(rank)];
    if (boundary_src_block >= 0 && boundary_dst_block >= 0) {
        copy_kv_block_rank(ctx, rank, boundary_src_block, boundary_dst_block, stream);
    }
    if (rank == ctx.first_stage_root() && engram_loaded_) {
        engram_host_.snapshot_prefix_slot(req_slot, pc_slot, boundary_pos);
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
    if (rank == ctx.first_stage_root() && engram_loaded_) {
        engram_host_.restore_prefix_slot(pc_slot, req_slot);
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
    models_common::collect_kv_offload_slices(
        pools_[static_cast<size_t>(rank)].max_blocks, phys_block, ptrs, sizes,
        [&](auto&& fn) { for_each_kv_pool(rank, fn); });
}

} // namespace sybila
