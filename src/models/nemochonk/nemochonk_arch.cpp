// sybila_core Model Backend: NemoChonk-Nano-95B-A7B (MistralLarge5)
// 40 Decoder Blocks (72 Sublayers: 32 GDP + 8 DSA; 4 Dense FFN + 28 Latent Shortcut MXFP4 MoE + 8 mixer-only)
// Zero-overhead pluggable IModelArch implementation calling libsybila_kernels.so C ABI directly.

#include "models/nemochonk/nemochonk_arch.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <new>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <hip/hip_runtime.h>

namespace sybila {

namespace {

constexpr int kDsaKvFp8RowBytes      = 528;
constexpr int kDsaKvBf16RowBytes     = 1024;
constexpr int kDsaIdxFp8RowBytes     = 132;
constexpr int kDsaIdxBf16RowBytes    = 256;
constexpr int kDsaIdxWkWeightsPadRows = 144; // 128 wk + 4 weights + 12 pad (16-row MFMA aligned)
constexpr int kMxfp4BlockSize        = 32;

inline size_t align_up(size_t n, size_t a) noexcept {
    return (n + a - 1) & ~(a - 1);
}

template <typename T>
void hip_free_ptr(T*& p) {
    if (p != nullptr) {
        (void)hipFree(p);
        p = nullptr;
    }
}

bool hip_malloc_zero(void** ptr, size_t bytes, const char* tag) {
    if (bytes == 0) {
        *ptr = nullptr;
        return true;
    }
    hipError_t err = hipMalloc(ptr, bytes);
    if (err != hipSuccess) {
        std::fprintf(stderr, "[sybila][nemochonk] hipMalloc(%s, %.2f MiB) failed: %s\n",
                     tag, static_cast<double>(bytes) / (1024.0 * 1024.0), hipGetErrorString(err));
        *ptr = nullptr;
        return false;
    }
    err = hipMemset(*ptr, 0, bytes);
    if (err != hipSuccess) {
        std::fprintf(stderr, "[sybila][nemochonk] hipMemset(%s) failed: %s\n",
                     tag, hipGetErrorString(err));
        (void)hipFree(*ptr);
        *ptr = nullptr;
        return false;
    }
    return true;
}

bool upload_gpu_bytes(void** dst, const void* src, size_t bytes, hipStream_t stream, const char* tag) {
    if (bytes == 0) {
        *dst = nullptr;
        return true;
    }
    hipError_t err = hipMalloc(dst, bytes);
    if (err != hipSuccess) {
        std::fprintf(stderr, "[sybila][nemochonk] hipMalloc(%s, %.2f MiB) failed: %s\n",
                     tag, static_cast<double>(bytes) / (1024.0 * 1024.0), hipGetErrorString(err));
        *dst = nullptr;
        return false;
    }
    err = hipMemcpyAsync(*dst, src, bytes, hipMemcpyHostToDevice, stream);
    if (err != hipSuccess) {
        (void)hipFree(*dst);
        *dst = nullptr;
        return false;
    }
    (void)hipStreamSynchronize(stream);
    return true;
}

template <typename TrackVec, typename T>
bool upload_gpu_tracked(T*& dst, const void* src, size_t bytes, hipStream_t stream,
                        const char* tag, TrackVec* tracker) {
    void* raw = nullptr;
    if (!upload_gpu_bytes(&raw, src, bytes, stream, tag)) {
        dst = nullptr;
        return false;
    }
    dst = static_cast<T*>(raw);
    if (tracker && raw != nullptr && bytes > 0) {
        using RecT = typename TrackVec::value_type;
        tracker->push_back(RecT::make(dst, bytes));
    }
    return true;
}

inline uint8_t f32_to_e4m3fn_rne_cpu(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    const uint8_t sign = static_cast<uint8_t>((u >> 24) & 0x80u);
    const uint32_t abs_u = u & 0x7FFFFFFFu;
    if (abs_u == 0u || abs_u > 0x7F800000u) return sign;
    if (abs_u >= 0x43E00000u) return static_cast<uint8_t>(sign | 0x7Eu);
    const int32_t e_biased = static_cast<int32_t>(abs_u >> 23) - 120;
    if (e_biased >= 1) {
        const uint32_t mant23 = abs_u & 0x007FFFFFu;
        const uint32_t m3     = mant23 >> 20;
        const uint32_t rem    = mant23 & 0x000FFFFFu;
        uint32_t code = (static_cast<uint32_t>(e_biased) << 3) | m3;
        if (rem > 0x00080000u || (rem == 0x00080000u && (code & 1u))) ++code;
        if (code > 0x7Eu) code = 0x7Eu;
        return static_cast<uint8_t>(sign | code);
    }
    const float scaled = std::fabs(x) * 512.0f;
    const float fl = std::floor(scaled);
    const float frac = scaled - fl;
    int ki = static_cast<int>(fl);
    if (frac > 0.5f || (frac == 0.5f && (ki & 1))) ++ki;
    if (ki <= 0) return sign;
    if (ki >= 8) return static_cast<uint8_t>(sign | 0x08u);
    return static_cast<uint8_t>(sign | static_cast<uint8_t>(ki));
}

inline uint8_t f32_scale_to_ue8m0_cpu(float s) {
    if (!std::isfinite(s) || s <= 0.0f) return 0u;
    uint32_t u = 0;
    std::memcpy(&u, &s, sizeof(u));
    uint32_t exp = (u + 0x007FFFFFu) >> 23;
    if (exp < 1u) return 1u;
    if (exp > 254u) return 254u;
    return static_cast<uint8_t>(exp);
}

inline float ue8m0_inv_f32_cpu(uint8_t s_u8) {
    if (s_u8 == 0u) return 0.0f;
    return std::ldexp(1.0f, 127 - static_cast<int>(s_u8));
}

inline uint16_t f32_to_bf16_rne_cpu(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    const uint32_t lsb = (u >> 16) & 1u;
    return static_cast<uint16_t>((u + 0x7FFFu + lsb) >> 16);
}

std::string resolve_tok_embeddings_name(const SafetensorsIndex& ckpt) {
    if (ckpt.has("tok_embeddings.weight")) return "tok_embeddings.weight";
    if (ckpt.has("mm_embeddings.tok_embeddings.weight")) return "mm_embeddings.tok_embeddings.weight";
    return "tok_embeddings.weight";
}

bool read_bf16_slice(
    const SafetensorsIndex& ckpt,
    const std::string& name,
    int64_t exp_total_rows, int64_t exp_total_cols,
    int64_t row_off, int64_t rows,
    int64_t col_off, int64_t cols,
    uint16_t* dst)
{
    const SafetensorEntry* te = ckpt.find(name);
    if (!te || te->dtype != DType::kBF16 || te->shape.empty() || te->shape.size() > 2) {
        std::fprintf(stderr, "[sybila][nemochonk] Missing/bad BF16 tensor '%s'\n", name.c_str());
        return false;
    }
    const int64_t tot_rows = (te->shape.size() == 1) ? 1 : te->shape[0];
    const int64_t tot_cols = (te->shape.size() == 1) ? te->shape[0] : te->shape[1];
    if (tot_rows != exp_total_rows || tot_cols != exp_total_cols) {
        std::fprintf(stderr, "[sybila][nemochonk] Shape mismatch '%s': got [%lld,%lld], expected [%lld,%lld]\n",
                     name.c_str(), (long long)tot_rows, (long long)tot_cols,
                     (long long)exp_total_rows, (long long)exp_total_cols);
        return false;
    }
    if (col_off == 0 && cols == tot_cols) {
        const uint64_t rel = static_cast<uint64_t>(row_off * tot_cols) * 2ULL;
        return ckpt.read_slice(name, rel, static_cast<uint64_t>(rows * cols) * 2ULL, dst);
    }
    std::vector<uint16_t> tmp(static_cast<size_t>(rows * tot_cols));
    const uint64_t rel = static_cast<uint64_t>(row_off * tot_cols) * 2ULL;
    if (!ckpt.read_slice(name, rel, tmp.size() * 2ULL, tmp.data())) return false;
    for (int64_t r = 0; r < rows; ++r) {
        std::memcpy(dst + static_cast<size_t>(r * cols),
                    tmp.data() + static_cast<size_t>(r * tot_cols + col_off),
                    static_cast<size_t>(cols) * 2ULL);
    }
    return true;
}

// Quantize BF16 [rows, cols] -> OCP MXFP8 (honoring companion .qscale_weight when present!)
template <typename TrackVec>
bool quantize_bf16_slice_to_mxfp8_gpu(
    const SafetensorsIndex& ckpt,
    const std::string& weight_name,
    const uint16_t* bf16_buf,
    int64_t rows, int64_t cols,
    int64_t row_off, int64_t col_off,
    uint8_t** out_w_gpu,
    uint8_t** out_s_gpu,
    hipStream_t stream,
    TrackVec* tracker = nullptr)
{
    if (!out_w_gpu || !out_s_gpu || rows <= 0 || cols <= 0 || (cols % 32) != 0 || (col_off % 32) != 0) {
        return true;
    }
    const int64_t sc_cols    = cols / 32;
    const int64_t sc_col_off = col_off / 32;

    std::vector<float> ckpt_scales;
    bool have_ckpt_scales = false;
    {
        const std::string suffix = ".weight";
        if (weight_name.size() > suffix.size() &&
            weight_name.substr(weight_name.size() - suffix.size()) == suffix) {
            const std::string qname = weight_name.substr(0, weight_name.size() - suffix.size()) + ".qscale_weight";
            const SafetensorEntry* qte = ckpt.find(qname);
            if (qte && qte->shape.size() == 2 &&
                row_off >= 0 && row_off + rows <= qte->shape[0] &&
                sc_col_off >= 0 && sc_col_off + sc_cols <= qte->shape[1] &&
                (qte->dtype == DType::kFP32 || qte->dtype == DType::kU8)) {
                const int64_t total_sc_cols = qte->shape[1];
                ckpt_scales.resize(static_cast<size_t>(rows * sc_cols));
                bool ok = true;
                if (qte->dtype == DType::kFP32) {
                    if (sc_cols == total_sc_cols && sc_col_off == 0) {
                        const uint64_t rel = static_cast<uint64_t>(row_off * total_sc_cols) * sizeof(float);
                        ok = ckpt.read_slice(qname, rel, ckpt_scales.size() * sizeof(float), ckpt_scales.data());
                    } else {
                        std::vector<float> tmp(static_cast<size_t>(rows * total_sc_cols));
                        const uint64_t rel = static_cast<uint64_t>(row_off * total_sc_cols) * sizeof(float);
                        ok = ckpt.read_slice(qname, rel, tmp.size() * sizeof(float), tmp.data());
                        if (ok) {
                            for (int64_t r = 0; r < rows; ++r) {
                                std::memcpy(ckpt_scales.data() + static_cast<size_t>(r * sc_cols),
                                            tmp.data() + static_cast<size_t>(r * total_sc_cols + sc_col_off),
                                            static_cast<size_t>(sc_cols) * sizeof(float));
                            }
                        }
                    }
                } else {
                    // UE8M0 uint8 scale bytes: convert exp byte -> float power-of-two
                    std::vector<uint8_t> tmp_u8(static_cast<size_t>(rows * total_sc_cols));
                    const uint64_t rel = static_cast<uint64_t>(row_off * total_sc_cols);
                    ok = ckpt.read_slice(qname, rel, tmp_u8.size(), tmp_u8.data());
                    if (ok) {
                        for (int64_t r = 0; r < rows; ++r) {
                            for (int64_t c = 0; c < sc_cols; ++c) {
                                const uint8_t e = tmp_u8[static_cast<size_t>(r * total_sc_cols + sc_col_off + c)];
                                ckpt_scales[static_cast<size_t>(r * sc_cols + c)] =
                                    (e == 0u) ? 0.0f : std::ldexp(1.0f, static_cast<int>(e) - 127);
                            }
                        }
                    }
                }
                have_ckpt_scales = ok;
            }
        }
    }

    std::vector<uint8_t> w_fp8(static_cast<size_t>(rows * cols));
    std::vector<uint8_t> w_sc(static_cast<size_t>(rows * sc_cols));

    if (!have_ckpt_scales) {
        SafetensorsIndex::quantize_bf16_to_mxfp8(bf16_buf, rows, cols, w_fp8.data(), w_sc.data());
    } else {
        auto quant_rows = [&](int64_t r0, int64_t r1) {
            for (int64_t r = r0; r < r1; ++r) {
                const uint16_t* src_row = bf16_buf + static_cast<size_t>(r * cols);
                uint8_t*        dst_row = w_fp8.data() + static_cast<size_t>(r * cols);
                uint8_t*        sc_row  = w_sc.data() + static_cast<size_t>(r * sc_cols);
                const float*    qs_row  = ckpt_scales.data() + static_cast<size_t>(r * sc_cols);
                for (int64_t b = 0; b < sc_cols; ++b) {
                    const uint8_t s_u8 = f32_scale_to_ue8m0_cpu(qs_row[b]);
                    sc_row[b] = s_u8;
                    uint8_t* db = dst_row + static_cast<size_t>(b * 32);
                    if (s_u8 == 0u) {
                        std::memset(db, 0, 32);
                    } else {
                        const float inv_s = ue8m0_inv_f32_cpu(s_u8);
                        const uint16_t* sb = src_row + static_cast<size_t>(b * 32);
                        for (int k = 0; k < 32; ++k) {
                            db[k] = f32_to_e4m3fn_rne_cpu(bf16_to_f32_cpu(sb[k]) * inv_s);
                        }
                    }
                }
            }
        };
        if (rows * cols >= (16LL << 20) && rows >= 16) {
            constexpr int kQThreads = 4;
            std::thread qth[kQThreads];
            for (int t = 0; t < kQThreads; ++t) {
                qth[t] = std::thread(quant_rows, (rows * t) / kQThreads, (rows * (t + 1)) / kQThreads);
            }
            for (int t = 0; t < kQThreads; ++t) qth[t].join();
        } else {
            quant_rows(0, rows);
        }
    }

    const std::string tag_w = weight_name + ".mxfp8";
    const std::string tag_s = weight_name + ".mxfp8_scale";
    return upload_gpu_tracked(*out_w_gpu, w_fp8.data(), w_fp8.size(), stream, tag_w.c_str(), tracker) &&
           upload_gpu_tracked(*out_s_gpu, w_sc.data(), w_sc.size(), stream, tag_s.c_str(), tracker);
}

template <typename TrackVec>
bool load_bf16_tensor_gpu(
    const SafetensorsIndex& ckpt,
    const std::string& name,
    int64_t exp_rows, int64_t exp_cols,
    int64_t row_off, int64_t rows,
    int64_t col_off, int64_t cols,
    void** gpu_dst,
    hipStream_t stream,
    TrackVec* tracker,
    uint8_t** mxfp8_w_dst = nullptr,
    uint8_t** mxfp8_s_dst = nullptr)
{
    std::vector<uint16_t> buf(static_cast<size_t>(rows * cols));
    if (!read_bf16_slice(ckpt, name, exp_rows, exp_cols, row_off, rows, col_off, cols, buf.data())) {
        return false;
    }
    if (!upload_gpu_tracked(*gpu_dst, buf.data(), buf.size() * 2ULL, stream, name.c_str(), tracker)) {
        return false;
    }
    if (mxfp8_w_dst && mxfp8_s_dst) {
        return quantize_bf16_slice_to_mxfp8_gpu(
            ckpt, name, buf.data(), rows, cols, row_off, col_off, mxfp8_w_dst, mxfp8_s_dst, stream, tracker);
    }
    return true;
}

template <typename TrackVec>
bool load_bf16_or_f32_1d_as_bf16_gpu(
    const SafetensorsIndex& ckpt,
    const std::string& name,
    int64_t exp_len,
    void** gpu_dst,
    hipStream_t stream,
    TrackVec* tracker)
{
    const SafetensorEntry* te = ckpt.find(name);
    if (!te || te->shape.size() != 1 || te->shape[0] != exp_len) {
        std::fprintf(stderr, "[sybila][nemochonk] Missing/bad 1D BF16/FP32 tensor '%s'\n", name.c_str());
        return false;
    }
    std::vector<uint16_t> out(static_cast<size_t>(exp_len));
    if (te->dtype == DType::kBF16) {
        if (!ckpt.read_slice(name, 0, out.size() * 2ULL, out.data())) return false;
    } else if (te->dtype == DType::kFP32) {
        std::vector<float> tmp(static_cast<size_t>(exp_len));
        if (!ckpt.read_slice(name, 0, tmp.size() * 4ULL, tmp.data())) return false;
        for (int64_t i = 0; i < exp_len; ++i) {
            out[static_cast<size_t>(i)] = f32_to_bf16_rne_cpu(tmp[static_cast<size_t>(i)]);
        }
    } else {
        std::fprintf(stderr, "[sybila][nemochonk] Unsupported dtype for 1D tensor '%s'\n", name.c_str());
        return false;
    }
    return upload_gpu_tracked(*gpu_dst, out.data(), out.size() * 2ULL, stream, name.c_str(), tracker);
}

template <typename TrackVec>
bool load_f32_1d_gpu(
    const SafetensorsIndex& ckpt,
    const std::string& name,
    int64_t exp_len,
    int64_t off, int64_t len,
    float** gpu_dst,
    hipStream_t stream,
    TrackVec* tracker)
{
    const SafetensorEntry* te = ckpt.find(name);
    if (!te || te->shape.size() != 1 || te->shape[0] != exp_len) {
        std::fprintf(stderr, "[sybila][nemochonk] Missing/bad 1D tensor '%s'\n", name.c_str());
        return false;
    }
    std::vector<float> out(static_cast<size_t>(len));
    if (te->dtype == DType::kFP32) {
        if (!ckpt.read_slice(name, static_cast<uint64_t>(off) * 4ULL, out.size() * 4ULL, out.data())) {
            return false;
        }
    } else if (te->dtype == DType::kBF16) {
        std::vector<uint16_t> tmp(static_cast<size_t>(len));
        if (!ckpt.read_slice(name, static_cast<uint64_t>(off) * 2ULL, tmp.size() * 2ULL, tmp.data())) {
            return false;
        }
        for (int64_t i = 0; i < len; ++i) out[static_cast<size_t>(i)] = bf16_to_f32_cpu(tmp[static_cast<size_t>(i)]);
    } else {
        return false;
    }
    return upload_gpu_tracked(*gpu_dst, out.data(), out.size() * 4ULL, stream, name.c_str(), tracker);
}

inline int choose_dsa_splits(
    bool is_prefill, int num_tokens, int max_dec_toks, int max_ctx_len, bool need_sparse, int topk)
{
    if (is_prefill) return 1;
    const int eff = need_sparse ? std::min(max_ctx_len, topk) : max_ctx_len;
    if (eff <= 32) return 1;
    const int want = (num_tokens <= 4)  ? ((eff <= 256) ? 26 : 52)
                   : (num_tokens <= 16) ? ((eff <= 512) ? 16 : 26)
                   : (num_tokens <= 32) ? ((eff <= 256) ? 8  : 16)
                   : 8;
    const int cap = std::min(128, (std::max(max_dec_toks, 1) * 16) / std::max(num_tokens, 1));
    return std::max(1, std::min(want, cap));
}

inline void bf16_gemm(
    GpuContext& ctx, int rank,
    const void* A_bf16, const void* B_bf16, void* C_out,
    int M, int N, int K,
    bool out_is_f32, bool nt_weights,
    hipStream_t stream)
{
    if (M <= 0 || N <= 0 || K <= 0) return;
    if (M <= 32) {
        sybila_gemm_bf16_small_m(
            A_bf16, B_bf16, C_out, M, N, K,
            out_is_f32 ? 1 : 0, nt_weights ? 1 : 0, stream);
    } else {
        ctx.rocblas[rank].set_stream(stream);
        ctx.rocblas[rank].gemm_bf16_nt(A_bf16, B_bf16, C_out, M, N, K, out_is_f32);
    }
}

enum class StageTag : int {
    None = 0, Embed, Recurrent, Attn, DenseFfn, Moe, CommRes, LmHead
};

struct StageTimer {
    static constexpr int kMaxMarks = 256;
    hipStream_t stream = nullptr;
    hipEvent_t  events[kMaxMarks] = {};
    StageTag    tags[kMaxMarks] = {};
    int         count = 0;
    int         allocated = 0;
    bool        active = false;

    StageTimer(hipStream_t s, bool enable) : stream(s), active(enable) {
        if (!active) return;
        for (int i = 0; i < kMaxMarks; ++i) {
            if (hipEventCreate(&events[i]) != hipSuccess) {
                active = false;
                break;
            }
            ++allocated;
        }
    }
    ~StageTimer() {
        for (int i = 0; i < allocated; ++i) {
            if (events[i]) (void)hipEventDestroy(events[i]);
        }
    }
    void mark(StageTag tag) {
        if (!active || count >= allocated) return;
        tags[count] = tag;
        (void)hipEventRecord(events[count], stream);
        ++count;
    }
    void finalize(StageProfile* prof) {
        if (!active || prof == nullptr || count < 2) return;
        (void)hipStreamSynchronize(stream);
        float total_ms = 0.0f;
        (void)hipEventElapsedTime(&total_ms, events[0], events[count - 1]);
        prof->total_ms += static_cast<double>(total_ms);
        for (int i = 0; i + 1 < count; ++i) {
            float dt = 0.0f;
            (void)hipEventElapsedTime(&dt, events[i], events[i + 1]);
            const double d = static_cast<double>(dt);
            switch (tags[i + 1]) {
                case StageTag::Embed:     prof->embed_ms     += d; break;
                case StageTag::Recurrent: prof->recurrent_ms += d; break;
                case StageTag::Attn:      prof->attn_ms      += d; break;
                case StageTag::DenseFfn:  prof->dense_ffn_ms += d; break;
                case StageTag::Moe:       prof->moe_ms       += d; break;
                case StageTag::CommRes:   prof->comm_res_ms  += d; break;
                case StageTag::LmHead:    prof->lm_head_ms   += d; break;
                case StageTag::None:      break;
            }
        }
    }
};

struct MoeHostStaging {
    std::vector<uint8_t> w1, s1, w2, s2;
};

} // namespace

// ============================================================================
// NemoChonkArch Constructor / Destructor & Sizing Metadata
// ============================================================================

NemoChonkArch::NemoChonkArch() {
    caps_.family                    = ModelFamily::kNemoChonk;
    caps_.residual_kind             = ResidualKind::kWideResidual3;
    caps_.spec_mode                 = SpecMode::kMtp;
    caps_.supports_wide_residual    = true;
    caps_.supports_hyper_connection = false;
    caps_.supports_recurrent_state  = true;
    caps_.supports_mrope            = false;
    caps_.supports_vision           = true;
    caps_.supports_engram           = false;
    caps_.supports_ple              = false;
    caps_.supports_dual_stream      = true;
    caps_.supports_track_a_cumask   = false;
    caps_.has_sparse_attention      = true;
    caps_.sparse_budget             = 2048;
    caps_.default_spec_k            = 3;
    caps_.kv_block_size             = kKvBlockSize;
    caps_.mtp_state_dim             = 3072;
    caps_.pp_act_dim                = 3 * 3072; // 9216 BF16 (3-stream Wide Residual)
    caps_.swa_replay_tokens         = 0;
}

NemoChonkArch::~NemoChonkArch() = default;

size_t NemoChonkArch::kv_bytes_per_token(const EngineConfig& cfg, const ModelManifest& m) const {
    (void)m;
    const int pp = std::max(cfg.pp_size, 1);
    const size_t target_kv_row = cfg.kv_quant ? kDsaKvFp8RowBytes : kDsaKvBf16RowBytes;
    const size_t mtp_kv_row    = cfg.load_spec ? kDsaKvBf16RowBytes : 0;
    const size_t idx_row       = cfg.idx_fp8 ? kDsaIdxFp8RowBytes : kDsaIdxBf16RowBytes;

    size_t max_stage_bytes = 0;
    for (int s = 0; s < pp; ++s) {
        const StageLayerRange range = layer_range_for_stage(kNemoChonkNumBlocks, pp, s);
        size_t dsa_in_stage = 0;
        for (int b = range.start; b < range.end; ++b) {
            if (kNemoChonkBlockSpecs[b].has_dsa) ++dsa_in_stage;
        }
        const bool is_last = (s == pp - 1);
        const size_t idx_layers = dsa_in_stage + ((is_last && cfg.load_spec) ? 1ULL : 0ULL);
        const size_t bytes = dsa_in_stage * target_kv_row +
                             (is_last ? mtp_kv_row : 0ULL) +
                             idx_layers * idx_row;
        if (bytes > max_stage_bytes) max_stage_bytes = bytes;
    }
    return max_stage_bytes;
}

size_t NemoChonkArch::kv_bytes_per_block(const EngineConfig& cfg, const ModelManifest& m) const {
    return kv_bytes_per_token(cfg, m) * static_cast<size_t>(kKvBlockSize);
}

size_t NemoChonkArch::estimate_non_kv_vram_bytes(const EngineConfig& cfg, const ModelManifest& m) const {
    const int tp = std::max(cfg.tp_size, 1);
    const int pp = std::max(cfg.pp_size, 1);
    const int max_reqs = std::max(cfg.max_batch_size, 1);
    const int gdp_heads_l = m.nemochonk.gdp_n_heads / tp;
    const int gdp_conv_l  = gdp_heads_l * (m.nemochonk.gdp_qk_head_dim * (1 + m.nemochonk.gdp_num_hh)
                                           + m.nemochonk.gdp_v_head_dim * m.nemochonk.gdp_num_hh);

    // Full-model block weights per TP rank (~52 GiB at TP1, scales cleanly by 1/PP across stages)
    const size_t full_weights_b = (tp >= 8) ? (14ULL << 30)
                                : (tp >= 4) ? (22ULL << 30)
                                : (tp >= 2) ? (38ULL << 30)
                                            : (54ULL << 30);
    const size_t embed_b  = static_cast<size_t>(m.vocab_size) * static_cast<size_t>(m.hidden_size) * 2ULL;
    const size_t lm_mtp_b = (embed_b / static_cast<size_t>(tp)) + (cfg.load_spec ? (2ULL << 30) / static_cast<size_t>(tp) : 0ULL);
    const size_t block_weights_total = (full_weights_b > embed_b + lm_mtp_b)
        ? (full_weights_b - embed_b - lm_mtp_b) : full_weights_b;

    const size_t gdp_conv_slot = static_cast<size_t>(gdp_conv_l) * 3ULL * 2ULL;
    const size_t gdp_ssm_slot  = static_cast<size_t>(gdp_heads_l) * 64ULL * 128ULL * 4ULL;
    const int pc_slots = std::max(cfg.prefix_cache_slots, 0);
    const int max_toks = std::max({cfg.max_batched_tokens, cfg.prefill_chunk_size,
                                   max_reqs * (kMaxSpecK + 1), kRingMinRows});
    const size_t ep_arena_delta = cfg.is_ep_active()
        ? (static_cast<size_t>(max_toks) * static_cast<size_t>(m.nemochonk.num_experts_per_tok) *
           static_cast<size_t>(m.nemochonk.moe_inter_size - m.nemochonk.moe_inter_size / tp) * 2ULL)
        : 0ULL;
    const size_t overhead_b = (3584ULL << 20) + ep_arena_delta;

    size_t max_stage_vram = 0;
    for (int s = 0; s < pp; ++s) {
        const StageLayerRange range = layer_range_for_stage(kNemoChonkNumBlocks, pp, s);
        size_t gdp_in_stage = 0;
        for (int b = range.start; b < range.end; ++b) {
            if (kNemoChonkBlockSpecs[b].has_gdp) ++gdp_in_stage;
        }
        const bool is_first = (s == 0);
        const bool is_last  = (s == pp - 1);
        const size_t stage_w = (block_weights_total * static_cast<size_t>(range.count())) / kNemoChonkNumBlocks +
                               ((is_first || (is_last && cfg.load_spec)) ? embed_b : 0ULL) +
                               (is_last ? lm_mtp_b : 0ULL);
        const size_t gdp_pools_b = gdp_in_stage * static_cast<size_t>(max_reqs) *
                                   static_cast<size_t>(kStatePoolSlots) * (gdp_conv_slot + gdp_ssm_slot);
        const size_t pc_b = static_cast<size_t>(pc_slots) * (
            gdp_in_stage * (gdp_conv_slot + gdp_ssm_slot) +
            (is_last ? static_cast<size_t>(m.hidden_size) * 2ULL : 0ULL));
        const size_t stage_total = stage_w + gdp_pools_b + pc_b + overhead_b;
        if (stage_total > max_stage_vram) max_stage_vram = stage_total;
    }
    return max_stage_vram;
}

void NemoChonkArch::carve_arch_arena(
    const EngineConfig& cfg, const ModelManifest& m,
    void* base, int max_toks, int max_dec_toks,
    RankArchArena& out) const
{
    const auto& p = m.nemochonk;
    const int tp            = std::max(cfg.tp_size, 1);
    const int H             = m.hidden_size;
    const int wide_H        = p.wide_num_residuals * H;
    const int gdp_heads_l   = p.gdp_n_heads / tp;
    const int gdp_in_rows   = gdp_heads_l * (p.gdp_qk_head_dim * (1 + p.gdp_num_hh) +
                                             p.gdp_v_head_dim * (p.gdp_num_hh + 1) + 1 + p.gdp_num_hh);
    const int gdp_out_dim_l = gdp_heads_l * p.gdp_v_head_dim;
    const int dsa_qh_l      = p.dsa_n_heads / tp;
    const int dsa_qkv_rows  = (dsa_qh_l + 2 * p.dsa_n_kv_heads) * p.dsa_head_dim;
    const int dense_i_l     = p.dense_inter_size / tp;
    const int shared_i_l    = p.shared_inter_size / tp;
    const int ffn_i_l       = std::max(dense_i_l, shared_i_l);
    const int moe_i_l       = cfg.is_ep_active() ? p.moe_inter_size : (p.moe_inter_size / tp);
    const int mtp_k_l       = (2 * H) / tp;
    const int chunk_cap     = std::max(cfg.prefill_chunk_size, 64);
    const int max_tiles     = std::max((max_toks * p.num_experts_per_tok + 31) / 32 + p.num_experts,
                                       max_dec_toks * p.num_experts_per_tok + p.num_experts);

    uint8_t* ptr = static_cast<uint8_t*>(base);
    size_t off = 0;
    auto carve = [&](auto*& field, size_t bytes) {
        off = align_up(off, 256);
        using T = std::remove_pointer_t<std::remove_reference_t<decltype(field)>>;
        field = ptr ? reinterpret_cast<T*>(ptr + off) : nullptr;
        off += bytes;
    };

    carve(out.streams_a,           static_cast<size_t>(max_toks) * wide_H * 2ULL);
    carve(out.streams_b,           static_cast<size_t>(max_toks) * wide_H * 2ULL);
    carve(out.sublayer_in,         static_cast<size_t>(max_toks) * H * 2ULL);
    carve(out.shortcut_in,         static_cast<size_t>(max_toks) * H * 2ULL);
    carve(out.sublayer_out,        static_cast<size_t>(max_toks) * H * 2ULL);
    carve(out.final_hidden,        static_cast<size_t>(max_toks) * H * 2ULL);

    carve(out.gdp_qkvz_ab,         static_cast<size_t>(max_toks) * gdp_in_rows * 2ULL);
    carve(out.gdp_core_out,        static_cast<size_t>(max_toks) * gdp_out_dim_l * 2ULL);
    carve(out.gdp_norm_out,        static_cast<size_t>(max_toks) * gdp_out_dim_l * 2ULL);
    carve(out.gdp_prefill_scratch, sybila_gdp_chunkwise_scratch_bytes(chunk_cap, gdp_heads_l));

    carve(out.dsa_qkv,             static_cast<size_t>(max_toks) * dsa_qkv_rows * 2ULL);
    carve(out.dsa_q,               static_cast<size_t>(max_toks) * dsa_qh_l * p.dsa_head_dim * 2ULL);
    carve(out.dsa_attn_out,        static_cast<size_t>(max_toks) * dsa_qh_l * p.dsa_head_dim * 2ULL);
    carve(out.dsa_split_m,         static_cast<size_t>(max_dec_toks) * dsa_qh_l * 16ULL * 4ULL);
    carve(out.dsa_split_l,         static_cast<size_t>(max_dec_toks) * dsa_qh_l * 16ULL * 4ULL);
    carve(out.dsa_split_o,         static_cast<size_t>(max_dec_toks) * dsa_qh_l * 16ULL * p.dsa_head_dim * 4ULL);
    carve(out.dsa_idx_q_in,        static_cast<size_t>(max_toks) * H * 2ULL);
    carve(out.dsa_idx_q,           static_cast<size_t>(max_toks) * p.dsa_idx_n_heads * p.dsa_idx_head_dim * 2ULL);
    carve(out.dsa_idx_wk_w,        static_cast<size_t>(max_toks) * kDsaIdxWkWeightsPadRows * 2ULL);
    carve(out.dsa_topk,            static_cast<size_t>(max_toks) * p.dsa_topk * 4ULL);

    carve(out.ffn_inter,           static_cast<size_t>(max_toks) * ffn_i_l * 2ULL);
    carve(out.shared_out,          static_cast<size_t>(max_toks) * H * 2ULL);

    carve(out.topk_ids,            static_cast<size_t>(max_toks) * p.num_experts_per_tok * 4ULL);
    carve(out.ep_local_topk_ids,   static_cast<size_t>(max_toks) * p.num_experts_per_tok * 4ULL);
    carve(out.topk_weights,        static_cast<size_t>(max_toks) * p.num_experts_per_tok * 4ULL);
    carve(out.moe_latent_in,       static_cast<size_t>(max_toks) * p.moe_latent_dim * 2ULL);
    carve(out.moe_inter,           static_cast<size_t>(max_toks) * p.num_experts_per_tok * moe_i_l * 2ULL);
    carve(out.moe_latent_f32,      static_cast<size_t>(max_toks) * p.moe_latent_dim * 4ULL);
    carve(out.moe_latent_ar,       static_cast<size_t>(max_toks) * p.moe_latent_dim * 2ULL);
    carve(out.moe_routed_out,      static_cast<size_t>(max_toks) * H * 2ULL);
    carve(out.router_logits_f32,   static_cast<size_t>(max_dec_toks) * p.num_experts * 4ULL);
    carve(out.router_done_cnt,     64ULL * sizeof(int32_t));
    carve(out.moe_exp_cnt,         static_cast<size_t>(p.num_experts) * 4ULL);
    carve(out.moe_exp_off,         static_cast<size_t>(p.num_experts + 1) * 4ULL);
    carve(out.moe_sorted,          static_cast<size_t>(max_toks) * p.num_experts_per_tok * 4ULL);
    carve(out.moe_tile_exp,        static_cast<size_t>(max_tiles) * 4ULL);
    carve(out.moe_tile_st,         static_cast<size_t>(max_tiles) * 4ULL);
    carve(out.moe_tile_cnt,        static_cast<size_t>(max_tiles) * 4ULL);
    carve(out.moe_num_tiles,       sizeof(int32_t));
    carve(out.mtp_concat_local,    static_cast<size_t>(max_toks) * mtp_k_l * 2ULL);
}

size_t NemoChonkArch::extra_arena_bytes(
    const EngineConfig& cfg, const ModelManifest& m,
    int max_toks, int max_dec_toks) const
{
    RankArchArena dummy{};
    // Run exact layout calculation against a non-null sentinel pointer to measure total bytes
    uintptr_t base_addr = 0x100000ULL;
    carve_arch_arena(cfg, m, reinterpret_cast<void*>(base_addr), max_toks, max_dec_toks, dummy);
    const int tp = std::max(cfg.tp_size, 1);
    const size_t tail = static_cast<size_t>(max_toks) * ((2 * m.hidden_size) / tp) * 2ULL;
    const uintptr_t end_addr = reinterpret_cast<uintptr_t>(dummy.mtp_concat_local) + tail;
    return align_up(static_cast<size_t>(end_addr - base_addr), 4096);
}

// ============================================================================
// Zero-GPU Checkpoint Manifest Verification
// ============================================================================

bool NemoChonkArch::verify_checkpoint_manifest(
    const SafetensorsIndex& ckpt, const ModelManifest& m) const
{
    const auto& p = m.nemochonk;
    const int H = m.hidden_size;
    const int V = m.vocab_size;

    auto require = [&](const std::string& name, std::initializer_list<int64_t> sh, DType dt) -> bool {
        const SafetensorEntry* te = ckpt.find(name);
        if (!te || te->dtype != dt || te->shape.size() != sh.size()) {
            std::fprintf(stderr, "[sybila][nemochonk][verify] MISSING/BAD: %s\n", name.c_str());
            return false;
        }
        size_t i = 0;
        for (int64_t d : sh) {
            if (te->shape[i++] != d) {
                std::fprintf(stderr, "[sybila][nemochonk][verify] SHAPE MISMATCH: %s\n", name.c_str());
                return false;
            }
        }
        return true;
    };

    auto require_bf16_or_f32 = [&](const std::string& name, std::initializer_list<int64_t> sh) -> bool {
        const SafetensorEntry* te = ckpt.find(name);
        if (!te || (te->dtype != DType::kBF16 && te->dtype != DType::kFP32) || te->shape.size() != sh.size()) {
            std::fprintf(stderr, "[sybila][nemochonk][verify] MISSING/BAD (BF16/FP32): %s\n", name.c_str());
            return false;
        }
        size_t i = 0;
        for (int64_t d : sh) {
            if (te->shape[i++] != d) {
                std::fprintf(stderr, "[sybila][nemochonk][verify] SHAPE MISMATCH: %s\n", name.c_str());
                return false;
            }
        }
        return true;
    };

    const int gdp_q_dim     = p.gdp_n_heads * p.gdp_qk_head_dim;
    const int gdp_k_dim     = p.gdp_n_heads * p.gdp_num_hh * p.gdp_qk_head_dim;
    const int gdp_v_dim     = p.gdp_n_heads * p.gdp_num_hh * p.gdp_v_head_dim;
    const int gdp_out_dim   = p.gdp_n_heads * p.gdp_v_head_dim;
    const int gdp_beta_dim  = p.gdp_n_heads * p.gdp_num_hh;
    const int w1_pk         = p.moe_latent_dim / 2;
    const int w1_sk         = p.moe_latent_dim / kMxfp4BlockSize;

    bool ok = true;
    ok &= require(resolve_tok_embeddings_name(ckpt), {V, H}, DType::kBF16);
    ok &= require("output.weight", {V, H}, DType::kBF16);
    ok &= require("norm.weight", {H}, DType::kBF16);
    ok &= require_bf16_or_f32("wide_residual_readout.read_logit", {p.wide_num_residuals});

    for (int b = 0; b < kNemoChonkNumBlocks && ok; ++b) {
        const auto& sp = kNemoChonkBlockSpecs[b];
        const std::string ap = "layers." + std::to_string(sp.attn_ckpt_layer);
        ok &= require(ap + ".attention_norm.weight", {H}, DType::kBF16);
        ok &= require_bf16_or_f32(ap + ".attention_connection.reader.read_logit", {3});
        ok &= require_bf16_or_f32(ap + ".attention_connection.writer.write_logit", {3});
        ok &= require_bf16_or_f32(ap + ".attention_connection.writer.discount.retention_logit", {3});

        if (sp.has_gdp) {
            ok &= require(ap + ".attention.wq.weight", {gdp_q_dim, H}, DType::kBF16);
            ok &= require(ap + ".attention.wk.weight", {gdp_k_dim, H}, DType::kBF16);
            ok &= require(ap + ".attention.wv.weight", {gdp_v_dim, H}, DType::kBF16);
            ok &= require(ap + ".attention.wo_gate.weight", {gdp_out_dim, H}, DType::kBF16);
            ok &= require(ap + ".attention.w_decay.weight", {p.gdp_n_heads, H}, DType::kBF16);
            ok &= require(ap + ".attention.w_beta.weight", {gdp_beta_dim, H}, DType::kBF16);
            ok &= require(ap + ".attention.q_conv1d.weight", {gdp_q_dim, p.gdp_conv_kernel}, DType::kBF16);
            ok &= require(ap + ".attention.k_conv1d.weight", {gdp_k_dim, p.gdp_conv_kernel}, DType::kBF16);
            ok &= require(ap + ".attention.v_conv1d.weight", {gdp_v_dim, p.gdp_conv_kernel}, DType::kBF16);
            ok &= require(ap + ".attention.o_norm.weight", {gdp_out_dim}, DType::kBF16);
            ok &= require(ap + ".attention.wo.weight", {H, gdp_out_dim}, DType::kBF16);
        }
        if (sp.has_dsa) {
            ok &= require(ap + ".attention.wq.weight", {p.dsa_n_heads * p.dsa_head_dim, H}, DType::kBF16);
            ok &= require(ap + ".attention.wk.weight", {p.dsa_head_dim, H}, DType::kBF16);
            ok &= require(ap + ".attention.wv.weight", {p.dsa_head_dim, H}, DType::kBF16);
            ok &= require(ap + ".attention.wo.weight", {H, p.dsa_n_heads * p.dsa_head_dim}, DType::kBF16);
            ok &= require(ap + ".attention.indexer.wq_b.weight", {p.dsa_idx_n_heads * p.dsa_idx_head_dim, H}, DType::kBF16);
            ok &= require(ap + ".attention.indexer.wk.weight", {p.dsa_idx_head_dim, H}, DType::kBF16);
            ok &= require(ap + ".attention.indexer.weights_proj.weight", {p.dsa_idx_n_heads, H}, DType::kBF16);
        }
        if (sp.has_dense_ffn) {
            const std::string fp = "layers." + std::to_string(sp.ffn_ckpt_layer);
            ok &= require(fp + ".ffn.ffn.w1.weight", {p.dense_inter_size, H}, DType::kBF16);
            ok &= require(fp + ".ffn.ffn.w2.weight", {H, p.dense_inter_size}, DType::kBF16);
        }
        if (sp.has_moe) {
            const std::string mp = "layers." + std::to_string(sp.ffn_ckpt_layer);
            ok &= require(mp + ".gate.weight", {p.num_experts, H}, DType::kBF16);
            ok &= require(mp + ".router_biases", {p.num_experts}, DType::kFP32);
            ok &= require(mp + ".routed_expert_down_proj.weight", {p.moe_latent_dim, H}, DType::kBF16);
            ok &= require(mp + ".routed_expert_up_proj.weight", {H, p.moe_latent_dim}, DType::kBF16);
            ok &= require(mp + ".experts.0.w1.weight", {p.moe_inter_size, w1_pk}, DType::kU8);
            ok &= require(mp + ".experts.0.w1.weight_scale", {p.moe_inter_size, w1_sk}, DType::kU8);
        }
    }

    return ok;
}

// ============================================================================
// Parallel Multi-GPU Weight Loader
// ============================================================================

bool NemoChonkArch::load_weights(GpuContext& ctx, SafetensorsIndex& ckpt) {
    auto t0 = std::chrono::steady_clock::now();
    tp_size_     = ctx.tp_size;
    pp_size_     = std::max(ctx.pp_size, 1);
    total_ranks_ = ctx.total_ranks;
    const auto& cfg = ctx.cfg;
    const auto& m   = ctx.manifest;
    const auto& p   = m.nemochonk;

    if (cfg.ep_size != 1 && cfg.ep_size != tp_size_) {
        std::fprintf(stderr, "[sybila][nemochonk] ERROR: ep_size=%d must be 1 or equal to tp_size=%d\n",
                     cfg.ep_size, tp_size_);
        return false;
    }
    if (cfg.is_ep_active() && (p.num_experts % cfg.ep_size != 0)) {
        std::fprintf(stderr, "[sybila][nemochonk] ERROR: ep_size=%d does not evenly divide num_experts=%d\n",
                     cfg.ep_size, p.num_experts);
        return false;
    }
    ep_size_ = cfg.is_ep_active() ? cfg.ep_size : 1;
    const bool ep_active = (ep_size_ > 1);

    const int H     = m.hidden_size;
    const int V     = m.vocab_size;
    const int v_l   = cfg.vocab_local(m);
    const bool has_mtp_ckpt = cfg.load_spec && ckpt.has("mtp_linear.weight");

    const int gdp_heads_l   = p.gdp_n_heads / tp_size_;
    const int gdp_q_dim     = p.gdp_n_heads * p.gdp_qk_head_dim;
    const int gdp_k_dim     = p.gdp_n_heads * p.gdp_num_hh * p.gdp_qk_head_dim;
    const int gdp_v_dim     = p.gdp_n_heads * p.gdp_num_hh * p.gdp_v_head_dim;
    const int gdp_out_dim   = p.gdp_n_heads * p.gdp_v_head_dim;
    const int gdp_beta_dim  = p.gdp_n_heads * p.gdp_num_hh;
    const int gdp_in_rows   = gdp_heads_l * (p.gdp_qk_head_dim * (1 + p.gdp_num_hh) +
                                             p.gdp_v_head_dim * (p.gdp_num_hh + 1) + 1 + p.gdp_num_hh);
    const int gdp_conv_l    = gdp_heads_l * (p.gdp_qk_head_dim * (1 + p.gdp_num_hh) +
                                             p.gdp_v_head_dim * p.gdp_num_hh);
    const int dsa_qh_l      = p.dsa_n_heads / tp_size_;
    const int dsa_qkv_rows  = (dsa_qh_l + 2 * p.dsa_n_kv_heads) * p.dsa_head_dim;
    const int dense_i_l     = p.dense_inter_size / tp_size_;
    const int shared_i_l    = p.shared_inter_size / tp_size_;
    const int moe_i_l       = ep_active ? p.moe_inter_size : (p.moe_inter_size / tp_size_);
    const int up_k_l        = p.moe_latent_dim / tp_size_;
    const int mtp_k_l       = (2 * H) / tp_size_;

    std::atomic<bool> load_ok{true};

    ctx.parallel_for_ranks([&](int rank) {
        const int dev = cfg.device_ids[static_cast<size_t>(rank)];
        if (hipSetDevice(dev) != hipSuccess) {
            load_ok.store(false);
            return;
        }
        const int stage    = ctx.stage_of(rank);
        const int tp_rank  = ctx.tp_rank_of(rank);
        const bool is_first = ctx.is_first_stage(rank);
        const bool is_last  = ctx.is_last_stage(rank);
        const StageLayerRange range = layer_range_for_stage(kNemoChonkNumBlocks, pp_size_, stage);

        hipStream_t st = ctx.main_streams[rank];
        RankWeights& rw = weights_[rank];
        auto* trk = &weight_slots_[rank];
        trk->clear();
        std::vector<uint8_t>().swap(host_weight_slab_[rank]);
        MoeHostStaging moe_stg;

        auto load_wide_conn = [&](const std::string& pfx, WideResWeights& dst) -> bool {
            return load_bf16_or_f32_1d_as_bf16_gpu(ckpt, pfx + ".reader.read_logit", 3, &dst.read_logit, st, trk) &&
                   load_bf16_or_f32_1d_as_bf16_gpu(ckpt, pfx + ".writer.write_logit", 3, &dst.write_logit, st, trk) &&
                   load_bf16_or_f32_1d_as_bf16_gpu(ckpt, pfx + ".writer.discount.retention_logit", 3, &dst.retention_logit, st, trk);
        };

        auto load_gdp = [&](const std::string& pfx, GdpWeights& dst) -> bool {
            const int h_off = tp_rank * gdp_heads_l;
            const int q_l = gdp_heads_l * p.gdp_qk_head_dim;
            const int k_l = gdp_heads_l * p.gdp_num_hh * p.gdp_qk_head_dim;
            const int v_l_ch = gdp_heads_l * p.gdp_num_hh * p.gdp_v_head_dim;
            const int z_l = gdp_heads_l * p.gdp_v_head_dim;
            const int d_l = gdp_heads_l;
            const int b_l = gdp_heads_l * p.gdp_num_hh;

            std::vector<uint16_t> in_proj(static_cast<size_t>(gdp_in_rows) * H, 0);
            size_t rc = 0;
            if (!read_bf16_slice(ckpt, pfx + ".wq.weight", gdp_q_dim, H, h_off * p.gdp_qk_head_dim, q_l, 0, H, in_proj.data() + rc * H)) return false;
            rc += static_cast<size_t>(q_l);
            if (!read_bf16_slice(ckpt, pfx + ".wk.weight", gdp_k_dim, H, h_off * p.gdp_num_hh * p.gdp_qk_head_dim, k_l, 0, H, in_proj.data() + rc * H)) return false;
            rc += static_cast<size_t>(k_l);
            if (!read_bf16_slice(ckpt, pfx + ".wv.weight", gdp_v_dim, H, h_off * p.gdp_num_hh * p.gdp_v_head_dim, v_l_ch, 0, H, in_proj.data() + rc * H)) return false;
            rc += static_cast<size_t>(v_l_ch);
            if (!read_bf16_slice(ckpt, pfx + ".wo_gate.weight", gdp_out_dim, H, h_off * p.gdp_v_head_dim, z_l, 0, H, in_proj.data() + rc * H)) return false;
            rc += static_cast<size_t>(z_l);
            if (!read_bf16_slice(ckpt, pfx + ".w_decay.weight", p.gdp_n_heads, H, h_off, d_l, 0, H, in_proj.data() + rc * H)) return false;
            rc += static_cast<size_t>(d_l);
            if (!read_bf16_slice(ckpt, pfx + ".w_beta.weight", gdp_beta_dim, H, h_off * p.gdp_num_hh, b_l, 0, H, in_proj.data() + rc * H)) return false;
            if (!upload_gpu_tracked(dst.in_proj_qkvz_ab, in_proj.data(), in_proj.size() * 2ULL, st, (pfx + ".in_proj").c_str(), trk)) return false;

            std::vector<uint16_t> conv(static_cast<size_t>(gdp_conv_l) * p.gdp_conv_kernel, 0);
            if (!read_bf16_slice(ckpt, pfx + ".q_conv1d.weight", gdp_q_dim, p.gdp_conv_kernel, h_off * p.gdp_qk_head_dim, q_l, 0, p.gdp_conv_kernel, conv.data()) ||
                !read_bf16_slice(ckpt, pfx + ".k_conv1d.weight", gdp_k_dim, p.gdp_conv_kernel, h_off * p.gdp_num_hh * p.gdp_qk_head_dim, k_l, 0, p.gdp_conv_kernel, conv.data() + static_cast<size_t>(q_l) * p.gdp_conv_kernel) ||
                !read_bf16_slice(ckpt, pfx + ".v_conv1d.weight", gdp_v_dim, p.gdp_conv_kernel, h_off * p.gdp_num_hh * p.gdp_v_head_dim, v_l_ch, 0, p.gdp_conv_kernel, conv.data() + static_cast<size_t>(q_l + k_l) * p.gdp_conv_kernel)) {
                return false;
            }
            if (!upload_gpu_tracked(dst.conv1d_w, conv.data(), conv.size() * 2ULL, st, (pfx + ".conv1d").c_str(), trk)) return false;

            const SafetensorEntry* ta = ckpt.find(pfx + ".decay.A_log");
            const SafetensorEntry* tb = ckpt.find(pfx + ".decay.dt_bias");
            if (!ta || !tb || ta->shape.size() != 1 || ta->shape[0] != p.gdp_n_heads ||
                tb->shape.size() != 1 || tb->shape[0] != p.gdp_n_heads ||
                (ta->dtype != DType::kBF16 && ta->dtype != DType::kFP32) ||
                (tb->dtype != DType::kBF16 && tb->dtype != DType::kFP32)) {
                return false;
            }
            std::vector<float> a_log(static_cast<size_t>(gdp_heads_l));
            std::vector<float> neg_exp_a(static_cast<size_t>(gdp_heads_l));
            std::vector<float> dt_bias(static_cast<size_t>(gdp_heads_l));
            if (ta->dtype == DType::kBF16) {
                std::vector<uint16_t> tmp_a(static_cast<size_t>(gdp_heads_l));
                if (!ckpt.read_slice(pfx + ".decay.A_log", static_cast<uint64_t>(h_off) * 2ULL, tmp_a.size() * 2ULL, tmp_a.data())) return false;
                for (int i = 0; i < gdp_heads_l; ++i) a_log[static_cast<size_t>(i)] = bf16_to_f32_cpu(tmp_a[static_cast<size_t>(i)]);
            } else {
                if (!ckpt.read_slice(pfx + ".decay.A_log", static_cast<uint64_t>(h_off) * 4ULL, a_log.size() * 4ULL, a_log.data())) return false;
            }
            if (tb->dtype == DType::kBF16) {
                std::vector<uint16_t> tmp_b(static_cast<size_t>(gdp_heads_l));
                if (!ckpt.read_slice(pfx + ".decay.dt_bias", static_cast<uint64_t>(h_off) * 2ULL, tmp_b.size() * 2ULL, tmp_b.data())) return false;
                for (int i = 0; i < gdp_heads_l; ++i) dt_bias[static_cast<size_t>(i)] = bf16_to_f32_cpu(tmp_b[static_cast<size_t>(i)]);
            } else {
                if (!ckpt.read_slice(pfx + ".decay.dt_bias", static_cast<uint64_t>(h_off) * 4ULL, dt_bias.size() * 4ULL, dt_bias.data())) return false;
            }
            for (int i = 0; i < gdp_heads_l; ++i) {
                neg_exp_a[static_cast<size_t>(i)] = -std::exp(a_log[static_cast<size_t>(i)]);
            }
            if (!upload_gpu_tracked(dst.A_log, a_log.data(), a_log.size() * 4ULL, st, "A_log", trk) ||
                !upload_gpu_tracked(dst.neg_exp_A, neg_exp_a.data(), neg_exp_a.size() * 4ULL, st, "neg_exp_A", trk) ||
                !upload_gpu_tracked(dst.dt_bias, dt_bias.data(), dt_bias.size() * 4ULL, st, "dt_bias", trk)) {
                return false;
            }
            return load_bf16_tensor_gpu(ckpt, pfx + ".o_norm.weight", 1, gdp_out_dim, 0, 1, h_off * p.gdp_v_head_dim, z_l, &dst.o_norm_w, st, trk) &&
                   load_bf16_tensor_gpu(ckpt, pfx + ".wo.weight", H, gdp_out_dim, 0, H, h_off * p.gdp_v_head_dim, z_l, &dst.o_proj, st, trk);
        };

        auto load_dsa = [&](const std::string& pfx, DsaWeights& dst) -> bool {
            const int q_rows_l  = dsa_qh_l * p.dsa_head_dim;
            const int q_row_off = tp_rank * q_rows_l;
            std::vector<uint16_t> qkv(static_cast<size_t>(dsa_qkv_rows) * H, 0);
            if (!read_bf16_slice(ckpt, pfx + ".wq.weight", p.dsa_n_heads * p.dsa_head_dim, H, q_row_off, q_rows_l, 0, H, qkv.data()) ||
                !read_bf16_slice(ckpt, pfx + ".wk.weight", p.dsa_head_dim, H, 0, p.dsa_head_dim, 0, H, qkv.data() + static_cast<size_t>(q_rows_l) * H) ||
                !read_bf16_slice(ckpt, pfx + ".wv.weight", p.dsa_head_dim, H, 0, p.dsa_head_dim, 0, H, qkv.data() + static_cast<size_t>(q_rows_l + p.dsa_head_dim) * H)) {
                return false;
            }
            if (!upload_gpu_tracked(dst.qkv_proj, qkv.data(), qkv.size() * 2ULL, st, (pfx + ".qkv").c_str(), trk)) return false;
            if (!load_bf16_tensor_gpu(ckpt, pfx + ".wo.weight", H, p.dsa_n_heads * p.dsa_head_dim, 0, H, q_row_off, q_rows_l, &dst.o_proj, st, trk)) return false;

            const std::string ip = pfx + ".indexer";
            if (!load_bf16_tensor_gpu(ckpt, ip + ".q_input_norm.weight", 1, H, 0, 1, 0, H, &dst.idx_q_input_norm_w, st, trk) ||
                !load_bf16_tensor_gpu(ckpt, ip + ".q_input_norm.bias",   1, H, 0, 1, 0, H, &dst.idx_q_input_norm_b, st, trk) ||
                !load_bf16_tensor_gpu(ckpt, ip + ".wq_b.weight", p.dsa_idx_n_heads * p.dsa_idx_head_dim, H, 0, p.dsa_idx_n_heads * p.dsa_idx_head_dim, 0, H, &dst.idx_wq_b, st, trk) ||
                !load_bf16_tensor_gpu(ckpt, ip + ".k_norm.weight", 1, p.dsa_idx_head_dim, 0, 1, 0, p.dsa_idx_head_dim, &dst.idx_k_norm_w, st, trk) ||
                !load_bf16_tensor_gpu(ckpt, ip + ".k_norm.bias",   1, p.dsa_idx_head_dim, 0, 1, 0, p.dsa_idx_head_dim, &dst.idx_k_norm_b, st, trk)) {
                return false;
            }

            std::vector<uint16_t> wkw(static_cast<size_t>(kDsaIdxWkWeightsPadRows) * H, 0);
            if (!read_bf16_slice(ckpt, ip + ".wk.weight", p.dsa_idx_head_dim, H, 0, p.dsa_idx_head_dim, 0, H, wkw.data()) ||
                !read_bf16_slice(ckpt, ip + ".weights_proj.weight", p.dsa_idx_n_heads, H, 0, p.dsa_idx_n_heads, 0, H, wkw.data() + static_cast<size_t>(p.dsa_idx_head_dim) * H)) {
                return false;
            }
            return upload_gpu_tracked(dst.idx_wk_weights_proj, wkw.data(), wkw.size() * 2ULL, st, (ip + ".wk_weights").c_str(), trk);
        };

        auto load_moe = [&](const std::string& pfx, bool has_wide_res, LatentMoeWeights& dst) -> bool {
            if (has_wide_res) {
                if (!load_bf16_or_f32_1d_as_bf16_gpu(ckpt, pfx + ".shortcut_moe_reader.read_logit", 3, &dst.shortcut_read_logit, st, trk)) return false;
            }
            if (!load_bf16_tensor_gpu(ckpt, pfx + ".shortcut_moe_pre_norm.weight", 1, H, 0, 1, 0, H, &dst.shortcut_pre_norm, st, trk) ||
                !load_bf16_tensor_gpu(ckpt, pfx + ".gate.weight", p.num_experts, H, 0, p.num_experts, 0, H, &dst.gate_w, st, trk) ||
                !load_f32_1d_gpu(ckpt, pfx + ".router_biases", p.num_experts, 0, p.num_experts, &dst.router_biases, st, trk) ||
                !load_bf16_tensor_gpu(ckpt, pfx + ".routed_expert_down_proj.weight", p.moe_latent_dim, H, 0, p.moe_latent_dim, 0, H, &dst.down_proj, st, trk) ||
                !load_bf16_tensor_gpu(ckpt, pfx + ".routed_expert_norm.weight", 1, p.moe_latent_dim, 0, 1, 0, p.moe_latent_dim, &dst.routed_norm, st, trk) ||
                !load_bf16_tensor_gpu(ckpt, pfx + ".routed_expert_up_proj.weight", H, p.moe_latent_dim, 0, H, tp_rank * up_k_l, up_k_l, &dst.up_proj, st, trk) ||
                !load_bf16_tensor_gpu(ckpt, pfx + ".shared_experts.w1.weight", p.shared_inter_size, H, tp_rank * shared_i_l, shared_i_l, 0, H, &dst.shared_w1, st, trk,
                                      cfg.use_mxfp8_decode ? &dst.shared_w1_mxfp8.weight : nullptr,
                                      cfg.use_mxfp8_decode ? &dst.shared_w1_mxfp8.weight_scale : nullptr) ||
                !load_bf16_tensor_gpu(ckpt, pfx + ".shared_experts.w2.weight", H, p.shared_inter_size, 0, H, tp_rank * shared_i_l, shared_i_l, &dst.shared_w2, st, trk,
                                      cfg.use_mxfp8_decode ? &dst.shared_w2_mxfp8.weight : nullptr,
                                      cfg.use_mxfp8_decode ? &dst.shared_w2_mxfp8.weight_scale : nullptr)) {
                return false;
            }

            const ExpertRange er     = ep_expert_range(p.num_experts, ep_size_, tp_rank);
            const int local_e        = er.count;
            const int64_t w1_pk      = p.moe_latent_dim / 2;
            const int64_t w1_sk      = p.moe_latent_dim / kMxfp4BlockSize;
            const int64_t i_off      = ep_active ? 0 : (static_cast<int64_t>(tp_rank) * moe_i_l);
            const int64_t w1_e_bytes = static_cast<int64_t>(moe_i_l) * w1_pk;
            const int64_t s1_e_bytes = static_cast<int64_t>(moe_i_l) * w1_sk;
            const int64_t w2_k_tot   = p.moe_inter_size / 2;
            const int64_t w2_k_l     = moe_i_l / 2;
            const int64_t w2_k_off   = ep_active ? 0 : (static_cast<int64_t>(tp_rank) * w2_k_l);
            const int64_t w2_e_bytes = static_cast<int64_t>(p.moe_latent_dim) * w2_k_l;
            const int64_t s2_k_tot   = p.moe_inter_size / kMxfp4BlockSize;
            const int64_t s2_k_l     = moe_i_l / kMxfp4BlockSize;
            const int64_t s2_k_off   = ep_active ? 0 : (static_cast<int64_t>(tp_rank) * s2_k_l);
            const int64_t s2_e_bytes = static_cast<int64_t>(p.moe_latent_dim) * s2_k_l;

            moe_stg.w1.resize(static_cast<size_t>(local_e) * static_cast<size_t>(w1_e_bytes));
            moe_stg.s1.resize(static_cast<size_t>(local_e) * static_cast<size_t>(s1_e_bytes));
            moe_stg.w2.resize(static_cast<size_t>(local_e) * static_cast<size_t>(w2_e_bytes));
            moe_stg.s2.resize(static_cast<size_t>(local_e) * static_cast<size_t>(s2_e_bytes));

            std::atomic<bool> ok{true};
            constexpr int kIoThreads = 4;
            std::thread io_th[kIoThreads];
            for (int tid = 0; tid < kIoThreads; ++tid) {
                io_th[tid] = std::thread([&, tid]() {
                    const int le_beg = (local_e * tid) / kIoThreads;
                    const int le_end = (local_e * (tid + 1)) / kIoThreads;
                    std::vector<uint8_t> row_tmp_w2(static_cast<size_t>(p.moe_latent_dim * w2_k_tot));
                    std::vector<uint8_t> row_tmp_s2(static_cast<size_t>(p.moe_latent_dim * s2_k_tot));

                    for (int le = le_beg; le < le_end && ok.load(std::memory_order_relaxed); ++le) {
                        const int e = er.start + le;
                        const std::string ep = pfx + ".experts." + std::to_string(e);
                        uint8_t* w1_dst = moe_stg.w1.data() + static_cast<size_t>(le) * static_cast<size_t>(w1_e_bytes);
                        uint8_t* s1_dst = moe_stg.s1.data() + static_cast<size_t>(le) * static_cast<size_t>(s1_e_bytes);
                        if (!ckpt.read_slice(ep + ".w1.weight", static_cast<uint64_t>(i_off * w1_pk), static_cast<uint64_t>(w1_e_bytes), w1_dst) ||
                            !ckpt.read_slice(ep + ".w1.weight_scale", static_cast<uint64_t>(i_off * w1_sk), static_cast<uint64_t>(s1_e_bytes), s1_dst)) {
                            ok.store(false);
                            return;
                        }
                        uint8_t* w2_dst = moe_stg.w2.data() + static_cast<size_t>(le) * static_cast<size_t>(w2_e_bytes);
                        uint8_t* s2_dst = moe_stg.s2.data() + static_cast<size_t>(le) * static_cast<size_t>(s2_e_bytes);
                        if (w2_k_l == w2_k_tot) {
                            if (!ckpt.read_slice(ep + ".w2.weight", 0, static_cast<uint64_t>(w2_e_bytes), w2_dst) ||
                                !ckpt.read_slice(ep + ".w2.weight_scale", 0, static_cast<uint64_t>(s2_e_bytes), s2_dst)) {
                                ok.store(false);
                                return;
                            }
                        } else {
                            if (!ckpt.read_slice(ep + ".w2.weight", 0, row_tmp_w2.size(), row_tmp_w2.data()) ||
                                !ckpt.read_slice(ep + ".w2.weight_scale", 0, row_tmp_s2.size(), row_tmp_s2.data())) {
                                ok.store(false);
                                return;
                            }
                            for (int r = 0; r < p.moe_latent_dim; ++r) {
                                std::memcpy(w2_dst + static_cast<size_t>(r * w2_k_l),
                                            row_tmp_w2.data() + static_cast<size_t>(r * w2_k_tot + w2_k_off),
                                            static_cast<size_t>(w2_k_l));
                                std::memcpy(s2_dst + static_cast<size_t>(r * s2_k_l),
                                            row_tmp_s2.data() + static_cast<size_t>(r * s2_k_tot + s2_k_off),
                                            static_cast<size_t>(s2_k_l));
                            }
                        }
                    }
                });
            }
            for (int tid = 0; tid < kIoThreads; ++tid) io_th[tid].join();
            if (!ok.load()) return false;

            return upload_gpu_tracked(dst.experts_w1, moe_stg.w1.data(), moe_stg.w1.size(), st, (pfx + ".w1").c_str(), trk) &&
                   upload_gpu_tracked(dst.experts_s1, moe_stg.s1.data(), moe_stg.s1.size(), st, (pfx + ".s1").c_str(), trk) &&
                   upload_gpu_tracked(dst.experts_w2, moe_stg.w2.data(), moe_stg.w2.size(), st, (pfx + ".w2").c_str(), trk) &&
                   upload_gpu_tracked(dst.experts_s2, moe_stg.s2.data(), moe_stg.s2.size(), st, (pfx + ".s2").c_str(), trk);
        };

        // 1. Top-level weights (stage 0 owns tok_embeddings; last stage owns lm_head + norm + optional MTP embed)
        if (is_first || (is_last && has_mtp_ckpt)) {
            if (!load_bf16_tensor_gpu(ckpt, resolve_tok_embeddings_name(ckpt), V, H, 0, V, 0, H, &rw.embed_tokens, st, trk)) {
                load_ok.store(false);
                return;
            }
        }
        if (is_last) {
            if (!load_bf16_tensor_gpu(ckpt, "output.weight", V, H, tp_rank * v_l, v_l, 0, H, &rw.lm_head, st, trk,
                                      (cfg.use_mxfp8_decode && cfg.load_spec) ? &rw.lm_head_mxfp8.weight : nullptr,
                                      (cfg.use_mxfp8_decode && cfg.load_spec) ? &rw.lm_head_mxfp8.weight_scale : nullptr) ||
                !load_bf16_or_f32_1d_as_bf16_gpu(ckpt, "wide_residual_readout.read_logit", p.wide_num_residuals, &rw.final_read_logit, st, trk) ||
                !load_bf16_tensor_gpu(ckpt, "norm.weight", 1, H, 0, 1, 0, H, &rw.final_norm, st, trk)) {
                load_ok.store(false);
                return;
            }
        }

        // 2. Stage-local decoder blocks [range.start .. range.end)
        for (int b = range.start; b < range.end && load_ok.load(); ++b) {
            const auto& sp = kNemoChonkBlockSpecs[b];
            DecoderBlockWeights& bw = rw.blocks[b];
            bw.spec = sp;

            const std::string ap = "layers." + std::to_string(sp.attn_ckpt_layer);
            if (!load_bf16_tensor_gpu(ckpt, ap + ".attention_norm.weight", 1, H, 0, 1, 0, H, &bw.attn_norm, st, trk) ||
                !load_wide_conn(ap + ".attention_connection", bw.attn_res)) {
                load_ok.store(false);
                return;
            }
            if (sp.has_gdp && !load_gdp(ap + ".attention", bw.gdp)) {
                load_ok.store(false);
                return;
            }
            if (sp.has_dsa && !load_dsa(ap + ".attention", bw.dsa)) {
                load_ok.store(false);
                return;
            }
            if (sp.has_dense_ffn) {
                const std::string fp = "layers." + std::to_string(sp.ffn_ckpt_layer);
                if (!load_bf16_tensor_gpu(ckpt, fp + ".ffn_norm.weight", 1, H, 0, 1, 0, H, &bw.ffn_norm, st, trk) ||
                    !load_wide_conn(fp + ".ffn_connection", bw.ffn_res) ||
                    !load_bf16_tensor_gpu(ckpt, fp + ".ffn.ffn.w1.weight", p.dense_inter_size, H, tp_rank * dense_i_l, dense_i_l, 0, H, &bw.dense_ffn.w1, st, trk,
                                          cfg.use_mxfp8_decode ? &bw.dense_ffn.w1_mxfp8.weight : nullptr,
                                          cfg.use_mxfp8_decode ? &bw.dense_ffn.w1_mxfp8.weight_scale : nullptr) ||
                    !load_bf16_tensor_gpu(ckpt, fp + ".ffn.ffn.w2.weight", H, p.dense_inter_size, 0, H, tp_rank * dense_i_l, dense_i_l, &bw.dense_ffn.w2, st, trk,
                                          cfg.use_mxfp8_decode ? &bw.dense_ffn.w2_mxfp8.weight : nullptr,
                                          cfg.use_mxfp8_decode ? &bw.dense_ffn.w2_mxfp8.weight_scale : nullptr)) {
                    load_ok.store(false);
                    return;
                }
            } else if (sp.has_moe) {
                const std::string mp = "layers." + std::to_string(sp.ffn_ckpt_layer);
                if (!load_bf16_tensor_gpu(ckpt, mp + ".ffn_norm.weight", 1, H, 0, 1, 0, H, &bw.ffn_norm, st, trk) ||
                    !load_wide_conn(mp + ".ffn_connection", bw.ffn_res) ||
                    !load_moe(mp, /*has_wide_res=*/true, bw.moe)) {
                    load_ok.store(false);
                    return;
                }
            }
        }

        // 3. MTP-3 (mtp_layers.0 + mtp_linear + mtp_norm*) — last stage only
        if (is_last && has_mtp_ckpt && load_ok.load()) {
            auto& mtp = rw.mtp;
            if (!load_bf16_tensor_gpu(ckpt, "mtp_norm_e.weight", 1, H, 0, 1, 0, H, &mtp.norm_e, st, trk) ||
                !load_bf16_tensor_gpu(ckpt, "mtp_norm_h.weight", 1, H, 0, 1, 0, H, &mtp.norm_h, st, trk) ||
                !load_bf16_tensor_gpu(ckpt, "mtp_norm.weight",   1, H, 0, 1, 0, H, &mtp.final_norm, st, trk) ||
                !load_bf16_tensor_gpu(ckpt, "mtp_linear.weight", H, 2 * H, 0, H, tp_rank * mtp_k_l, mtp_k_l, &mtp.mtp_linear, st, trk,
                                      cfg.use_mxfp8_decode ? &mtp.mtp_linear_mxfp8.weight : nullptr,
                                      cfg.use_mxfp8_decode ? &mtp.mtp_linear_mxfp8.weight_scale : nullptr) ||
                !load_bf16_tensor_gpu(ckpt, "mtp_layers.0.attention_norm.weight", 1, H, 0, 1, 0, H, &mtp.attn_norm, st, trk) ||
                !load_dsa("mtp_layers.0.attention", mtp.dsa) ||
                !load_bf16_tensor_gpu(ckpt, "mtp_layers.0.ffn_norm.weight", 1, H, 0, 1, 0, H, &mtp.ffn_norm, st, trk) ||
                !load_moe("mtp_layers.0", /*has_wide_res=*/false, mtp.moe)) {
                load_ok.store(false);
                return;
            }
            mtp.loaded = true;
        }
        (void)hipStreamSynchronize(st);
    });

    if (!load_ok.load()) {
        free_weights(ctx);
        return false;
    }
    weights_loaded_ = true;
    spec_loaded_    = weights_[ctx.last_stage_root()].mtp.loaded;
    sleep_level_    = 0;
    const double elapsed_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr, "[sybila][nemochonk] Loaded 40 blocks%s across PP=%d x TP=%d (EP=%d) in %.2fs (mxfp8=%d)\n",
                 spec_loaded_ ? " + MTP-3" : "", pp_size_, tp_size_, ep_size_, elapsed_s, cfg.use_mxfp8_decode ? 1 : 0);
    return true;
}

// ============================================================================
// State Pools & Arch Scratch Arena Carving
// ============================================================================

bool NemoChonkArch::alloc_state_pools(
    GpuContext& ctx, int max_reqs, int max_blocks, int max_blocks_per_req, int prefix_cache_slots)
{
    tp_size_     = ctx.tp_size;
    pp_size_     = std::max(ctx.pp_size, 1);
    total_ranks_ = ctx.total_ranks;
    const auto& cfg = ctx.cfg;
    const auto& m   = ctx.manifest;
    const auto& p   = m.nemochonk;
    const int gdp_heads_l = p.gdp_n_heads / tp_size_;
    const int gdp_conv_l  = gdp_heads_l * (p.gdp_qk_head_dim * (1 + p.gdp_num_hh) +
                                           p.gdp_v_head_dim * p.gdp_num_hh);

    const size_t gdp_conv_slot_bytes = static_cast<size_t>(gdp_conv_l) * 3ULL * sizeof(uint16_t);
    const size_t gdp_ssm_slot_bytes  = static_cast<size_t>(gdp_heads_l) * 64ULL * 128ULL * sizeof(float);
    const size_t target_kv_blk_bytes = static_cast<size_t>(kKvBlockSize) *
        static_cast<size_t>(cfg.kv_quant ? kDsaKvFp8RowBytes : kDsaKvBf16RowBytes);
    const size_t mtp_kv_blk_bytes    = static_cast<size_t>(kKvBlockSize) * static_cast<size_t>(kDsaKvBf16RowBytes);
    const size_t idx_blk_bytes       = static_cast<size_t>(kKvBlockSize) *
        static_cast<size_t>(cfg.idx_fp8 ? kDsaIdxFp8RowBytes : kDsaIdxBf16RowBytes);

    const size_t gdp_conv_pool_bytes =
        static_cast<size_t>(max_reqs) * static_cast<size_t>(kStatePoolSlots) * gdp_conv_slot_bytes;
    const size_t gdp_ssm_pool_bytes  =
        static_cast<size_t>(max_reqs) * static_cast<size_t>(kStatePoolSlots) * gdp_ssm_slot_bytes;

    std::atomic<bool> ok{true};
    ctx.parallel_for_ranks([&](int rank) {
        const int dev = cfg.device_ids[static_cast<size_t>(rank)];
        if (hipSetDevice(dev) != hipSuccess) {
            ok.store(false);
            return;
        }
        const int stage   = ctx.stage_of(rank);
        const bool is_last = ctx.is_last_stage(rank);
        const StageLayerRange range = layer_range_for_stage(kNemoChonkNumBlocks, pp_size_, stage);

        auto& st = states_[rank];
        st = RankStates{};
        for (int g = 0; g < kNemoChonkNumGdpLayers; ++g) st.gdp_pc_idx[g] = -1;

        int owned_gdp = 0;
        for (int b = range.start; b < range.end; ++b) {
            if (kNemoChonkBlockSpecs[b].has_gdp) {
                st.gdp_pc_idx[kNemoChonkBlockSpecs[b].gdp_ordinal] = owned_gdp++;
            }
        }
        const size_t pc_off_conv   = 0;
        const size_t pc_off_ssm    = align_up(pc_off_conv + static_cast<size_t>(owned_gdp) * gdp_conv_slot_bytes, 256);
        const size_t pc_off_h      = align_up(pc_off_ssm  + static_cast<size_t>(owned_gdp) * gdp_ssm_slot_bytes, 256);
        const size_t pc_slot_bytes = align_up(pc_off_h + static_cast<size_t>(m.hidden_size) * sizeof(uint16_t), 256);

        st.max_reqs            = max_reqs;
        st.max_blocks          = max_blocks;
        st.max_blocks_per_req  = max_blocks_per_req;
        st.prefix_cache_slots  = std::max(prefix_cache_slots, 0);
        st.owned_gdp_count     = owned_gdp;
        st.gdp_conv_slot_bytes = gdp_conv_slot_bytes;
        st.gdp_ssm_slot_bytes  = gdp_ssm_slot_bytes;
        st.target_kv_blk_bytes = target_kv_blk_bytes;
        st.mtp_kv_blk_bytes    = mtp_kv_blk_bytes;
        st.idx_blk_bytes       = idx_blk_bytes;
        st.pc_off_gdp_conv     = pc_off_conv;
        st.pc_off_gdp_ssm      = pc_off_ssm;
        st.pc_off_last_h       = pc_off_h;
        st.pc_slot_bytes       = pc_slot_bytes;

        for (int b = range.start; b < range.end; ++b) {
            const auto& sp = kNemoChonkBlockSpecs[b];
            if (sp.has_gdp) {
                const int g = sp.gdp_ordinal;
                if (!hip_malloc_zero(&st.gdp_conv_pool[g], gdp_conv_pool_bytes, "gdp_conv") ||
                    !hip_malloc_zero(reinterpret_cast<void**>(&st.gdp_ssm_pool[g]), gdp_ssm_pool_bytes, "gdp_ssm")) {
                    ok.store(false);
                    return;
                }
            }
            if (sp.has_dsa) {
                const int d = sp.dsa_ordinal;
                if (!hip_malloc_zero(&st.dsa_kv_cache[d], static_cast<size_t>(max_blocks) * target_kv_blk_bytes, "dsa_kv") ||
                    !hip_malloc_zero(&st.dsa_idx_k_cache[d], static_cast<size_t>(max_blocks) * idx_blk_bytes, "dsa_idx_k")) {
                    ok.store(false);
                    return;
                }
            }
        }
        if (is_last && cfg.load_spec) {
            if (!hip_malloc_zero(&st.mtp_kv_cache, static_cast<size_t>(max_blocks) * mtp_kv_blk_bytes, "mtp_kv") ||
                !hip_malloc_zero(&st.mtp_idx_k_cache, static_cast<size_t>(max_blocks) * idx_blk_bytes, "mtp_idx_k")) {
                ok.store(false);
                return;
            }
        }
        if (!hip_malloc_zero(reinterpret_cast<void**>(&st.block_table),
                             static_cast<size_t>(max_reqs) * static_cast<size_t>(max_blocks_per_req) * sizeof(int32_t),
                             "block_table") ||
            !hip_malloc_zero(reinterpret_cast<void**>(&st.committed_slot),
                             static_cast<size_t>(max_reqs) * sizeof(int32_t), "committed_slot") ||
            !hip_malloc_zero(reinterpret_cast<void**>(&st.req_seq_lens),
                             static_cast<size_t>(max_reqs) * sizeof(int32_t), "req_seq_lens")) {
            ok.store(false);
            return;
        }
        if (st.prefix_cache_slots > 0 && (owned_gdp > 0 || is_last)) {
            if (!hip_malloc_zero(reinterpret_cast<void**>(&st.pc_slab),
                                 static_cast<size_t>(st.prefix_cache_slots) * pc_slot_bytes, "pc_slab")) {
                ok.store(false);
                return;
            }
        }

        // Carve arch_scratch sub-arena from ctx.arena[rank] (already zeroed!)
        const auto& ca = ctx.arena[rank];
        carve_arch_arena(cfg, m, ca.arch_scratch, ca.max_toks, ca.max_dec_toks, arch_arena_[rank]);
    });

    if (!ok.load()) {
        free_state_pools(ctx);
        return false;
    }
    return true;
}

void NemoChonkArch::free_state_pools(GpuContext& ctx) {
    const int n_ranks = (total_ranks_ > 0) ? total_ranks_ : ctx.total_ranks;
    for (int rank = 0; rank < n_ranks && rank < kMaxTp; ++rank) {
        (void)hipSetDevice(ctx.cfg.device_ids[static_cast<size_t>(rank)]);
        auto& st = states_[rank];
        for (int g = 0; g < kNemoChonkNumGdpLayers; ++g) {
            hip_free_ptr(st.gdp_conv_pool[g]);
            hip_free_ptr(st.gdp_ssm_pool[g]);
        }
        for (int d = 0; d < kNemoChonkNumDsaLayers; ++d) {
            hip_free_ptr(st.dsa_kv_cache[d]);
            hip_free_ptr(st.dsa_idx_k_cache[d]);
        }
        hip_free_ptr(st.mtp_kv_cache);
        hip_free_ptr(st.mtp_idx_k_cache);
        hip_free_ptr(st.block_table);
        hip_free_ptr(st.committed_slot);
        hip_free_ptr(st.req_seq_lens);
        hip_free_ptr(st.pc_slab);
        st = RankStates{};
        arch_arena_[rank] = RankArchArena{};
    }
}

void NemoChonkArch::free_weights(GpuContext& ctx) {
    const int n_ranks = (total_ranks_ > 0) ? total_ranks_ : ctx.total_ranks;
    for (int rank = 0; rank < n_ranks && rank < kMaxTp; ++rank) {
        (void)hipSetDevice(ctx.cfg.device_ids[static_cast<size_t>(rank)]);
        auto& rw = weights_[rank];
        auto free_mw = [](Mxfp8Weight& mw) { hip_free_ptr(mw.weight); hip_free_ptr(mw.weight_scale); };
        auto free_wr = [](WideResWeights& w) {
            hip_free_ptr(w.read_logit); hip_free_ptr(w.write_logit); hip_free_ptr(w.retention_logit);
        };
        auto free_gdp = [](GdpWeights& g) {
            hip_free_ptr(g.in_proj_qkvz_ab); hip_free_ptr(g.conv1d_w);
            hip_free_ptr(g.A_log); hip_free_ptr(g.neg_exp_A); hip_free_ptr(g.dt_bias);
            hip_free_ptr(g.o_norm_w); hip_free_ptr(g.o_proj);
        };
        auto free_dsa = [](DsaWeights& d) {
            hip_free_ptr(d.qkv_proj); hip_free_ptr(d.o_proj);
            hip_free_ptr(d.idx_q_input_norm_w); hip_free_ptr(d.idx_q_input_norm_b);
            hip_free_ptr(d.idx_wq_b); hip_free_ptr(d.idx_wk_weights_proj);
            hip_free_ptr(d.idx_k_norm_w); hip_free_ptr(d.idx_k_norm_b);
        };
        auto free_moe = [&](LatentMoeWeights& m) {
            hip_free_ptr(m.shortcut_read_logit); hip_free_ptr(m.shortcut_pre_norm);
            hip_free_ptr(m.gate_w); hip_free_ptr(m.router_biases);
            hip_free_ptr(m.down_proj); hip_free_ptr(m.routed_norm); hip_free_ptr(m.up_proj);
            hip_free_ptr(m.experts_w1); hip_free_ptr(m.experts_s1);
            hip_free_ptr(m.experts_w2); hip_free_ptr(m.experts_s2);
            hip_free_ptr(m.shared_w1); hip_free_ptr(m.shared_w2);
            free_mw(m.shared_w1_mxfp8); free_mw(m.shared_w2_mxfp8);
        };

        hip_free_ptr(rw.embed_tokens);
        hip_free_ptr(rw.lm_head);
        free_mw(rw.lm_head_mxfp8);
        hip_free_ptr(rw.final_read_logit);
        hip_free_ptr(rw.final_norm);

        for (int b = 0; b < kNemoChonkNumBlocks; ++b) {
            auto& bw = rw.blocks[b];
            hip_free_ptr(bw.attn_norm);
            free_wr(bw.attn_res);
            free_gdp(bw.gdp);
            free_dsa(bw.dsa);
            hip_free_ptr(bw.ffn_norm);
            free_wr(bw.ffn_res);
            hip_free_ptr(bw.dense_ffn.w1);
            hip_free_ptr(bw.dense_ffn.w2);
            free_mw(bw.dense_ffn.w1_mxfp8);
            free_mw(bw.dense_ffn.w2_mxfp8);
            free_moe(bw.moe);
        }
        hip_free_ptr(rw.mtp.norm_e);
        hip_free_ptr(rw.mtp.norm_h);
        hip_free_ptr(rw.mtp.mtp_linear);
        free_mw(rw.mtp.mtp_linear_mxfp8);
        hip_free_ptr(rw.mtp.attn_norm);
        free_dsa(rw.mtp.dsa);
        hip_free_ptr(rw.mtp.ffn_norm);
        free_moe(rw.mtp.moe);
        hip_free_ptr(rw.mtp.final_norm);
        rw.mtp.loaded = false;
        rw = RankWeights{};
        weight_slots_[rank].clear();
        std::vector<uint8_t>().swap(host_weight_slab_[rank]);
    }
    weights_loaded_ = false;
    spec_loaded_    = false;
    sleep_level_    = 0;
}

void NemoChonkArch::free_resources(GpuContext& ctx) {
    free_state_pools(ctx);
    free_weights(ctx);
    tp_size_     = 0;
    pp_size_     = 1;
    ep_size_     = 1;
    total_ranks_ = 0;
}

bool NemoChonkArch::sleep_weights(GpuContext& ctx, int level) {
    if (level != 1 && level != 2) return false;
    if (!weights_loaded_ && sleep_level_ == 0) return false;
    if (total_ranks_ <= 0 || tp_size_ <= 0) return false;
    if (sleep_level_ == level) return true;
    if (sleep_level_ == 2 && level == 1) return false;

    const auto t0 = std::chrono::steady_clock::now();

    if (level == 2) {
        ctx.parallel_for_ranks([&](int rank) {
            (void)hipSetDevice(ctx.cfg.device_ids[static_cast<size_t>(rank)]);
            (void)hipDeviceSynchronize();
        });
        free_weights(ctx);
        sleep_level_ = 2;
        const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::fprintf(stderr, "[sybila][nemochonk] Sleep L2 complete in %.2fs (0 VRAM, 0 host backup)\n", dt);
        return true;
    }

    // Level 1: two-phase atomic GPU -> Host RAM backup + hipFree
    std::atomic<bool> copy_ok{true};
    std::atomic<size_t> total_bytes_all{0};
    ctx.parallel_for_ranks([&](int rank) {
        (void)hipSetDevice(ctx.cfg.device_ids[static_cast<size_t>(rank)]);
        (void)hipDeviceSynchronize();
        hipStream_t st = ctx.dma_streams[rank] ? ctx.dma_streams[rank] : ctx.main_streams[rank];

        size_t total_b = 0;
        for (const auto& rec : weight_slots_[rank]) {
            if (rec.get(rec.slot) != nullptr) total_b += rec.bytes;
        }
        try {
            host_weight_slab_[rank].resize(total_b);
        } catch (const std::bad_alloc&) {
            copy_ok.store(false, std::memory_order_release);
            return;
        }

        size_t off = 0;
        bool ok = true;
        for (const auto& rec : weight_slots_[rank]) {
            void* p = rec.get(rec.slot);
            if (p == nullptr || rec.bytes == 0) continue;
            if (hipMemcpyAsync(host_weight_slab_[rank].data() + off, p, rec.bytes,
                               hipMemcpyDeviceToHost, st) != hipSuccess) {
                ok = false;
                break;
            }
            off += rec.bytes;
        }
        if (ok && hipStreamSynchronize(st) != hipSuccess) ok = false;
        if (!ok) {
            copy_ok.store(false, std::memory_order_release);
            return;
        }
        total_bytes_all.fetch_add(total_b, std::memory_order_relaxed);
    });

    if (!copy_ok.load()) {
        for (int r = 0; r < total_ranks_ && r < kMaxTp; ++r) {
            std::vector<uint8_t>().swap(host_weight_slab_[r]);
        }
        return false;
    }

    ctx.parallel_for_ranks([&](int rank) {
        (void)hipSetDevice(ctx.cfg.device_ids[static_cast<size_t>(rank)]);
        for (const auto& rec : weight_slots_[rank]) {
            void* p = rec.get(rec.slot);
            if (p != nullptr) {
                (void)hipFree(p);
                rec.set(rec.slot, nullptr);
            }
        }
    });

    sleep_level_ = 1;
    const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr, "[sybila][nemochonk] Sleep L1 complete in %.2fs (%.2f GiB offloaded to host RAM)\n",
                 dt, static_cast<double>(total_bytes_all.load()) / (1024.0 * 1024.0 * 1024.0));
    return true;
}

bool NemoChonkArch::wake_weights(GpuContext& ctx, SafetensorsIndex* ckpt_for_l2) {
    if (sleep_level_ == 0) return true;
    const auto t0 = std::chrono::steady_clock::now();

    if (sleep_level_ == 2) {
        bool ok = false;
        if (ckpt_for_l2 != nullptr) {
            ok = load_weights(ctx, *ckpt_for_l2);
        } else if (!ctx.cfg.model_dir.empty()) {
            SafetensorsIndex tmp_ckpt;
            std::string err;
            if (tmp_ckpt.open(ctx.cfg.model_dir, &err)) {
                ok = load_weights(ctx, tmp_ckpt);
            }
        }
        if (!ok) {
            sleep_level_ = 2;
            return false;
        }
        sleep_level_ = 0;
        return true;
    }

    // Level 1 wake: allocate GPU weight buffers & stream H2D in parallel (rollback-safe!)
    std::atomic<bool> wake_ok{true};
    std::atomic<size_t> total_bytes_all{0};
    ctx.parallel_for_ranks([&](int rank) {
        (void)hipSetDevice(ctx.cfg.device_ids[static_cast<size_t>(rank)]);
        hipStream_t st = ctx.dma_streams[rank] ? ctx.dma_streams[rank] : ctx.main_streams[rank];
        const auto& slab = host_weight_slab_[rank];
        size_t off = 0;
        bool ok = true;
        for (const auto& rec : weight_slots_[rank]) {
            if (rec.bytes == 0) continue;
            if (off + rec.bytes > slab.size()) {
                ok = false;
                break;
            }
            void* p = nullptr;
            if (hipMalloc(&p, rec.bytes) != hipSuccess || p == nullptr) {
                ok = false;
                break;
            }
            rec.set(rec.slot, p);
            if (hipMemcpyAsync(p, slab.data() + off, rec.bytes,
                               hipMemcpyHostToDevice, st) != hipSuccess) {
                ok = false;
                break;
            }
            off += rec.bytes;
        }
        if (ok && hipStreamSynchronize(st) != hipSuccess) ok = false;
        if (!ok) {
            wake_ok.store(false, std::memory_order_release);
            return;
        }
        total_bytes_all.fetch_add(off, std::memory_order_relaxed);
    });

    if (!wake_ok.load()) {
        ctx.parallel_for_ranks([&](int rank) {
            (void)hipSetDevice(ctx.cfg.device_ids[static_cast<size_t>(rank)]);
            for (const auto& rec : weight_slots_[rank]) {
                void* p = rec.get(rec.slot);
                if (p != nullptr) {
                    (void)hipFree(p);
                    rec.set(rec.slot, nullptr);
                }
            }
        });
        return false;
    }

    for (int r = 0; r < total_ranks_ && r < kMaxTp; ++r) {
        std::vector<uint8_t>().swap(host_weight_slab_[r]);
    }
    sleep_level_ = 0;
    const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr, "[sybila][nemochonk] Wake L1 complete in %.2fs (%.2f GiB restored to GPU)\n",
                 dt, static_cast<double>(total_bytes_all.load()) / (1024.0 * 1024.0 * 1024.0));
    return true;
}

int32_t* NemoChonkArch::block_table_dev(int rank) const { return states_[rank].block_table; }
int32_t* NemoChonkArch::committed_slot_dev(int rank) const { return states_[rank].committed_slot; }
int32_t* NemoChonkArch::req_seq_lens_dev(int rank) const { return states_[rank].req_seq_lens; }
void*    NemoChonkArch::final_hidden_for_spec_dev(int rank) const { return arch_arena_[rank].final_hidden; }

// ============================================================================
// Recurrent State Reset, KV Block Copy, PrefixCache Snapshot/Restore & ARC Offload
// ============================================================================

void NemoChonkArch::reset_req_recurrent_state_rank(
    GpuContext& ctx, int rank, int req_slot, hipStream_t stream)
{
    (void)ctx;
    auto& st = states_[rank];
    if (req_slot < 0 || req_slot >= st.max_reqs) return;
    const size_t req_conv_bytes = static_cast<size_t>(kStatePoolSlots) * st.gdp_conv_slot_bytes;
    const size_t req_ssm_bytes  = static_cast<size_t>(kStatePoolSlots) * st.gdp_ssm_slot_bytes;
    for (int g = 0; g < kNemoChonkNumGdpLayers; ++g) {
        if (st.gdp_conv_pool[g] != nullptr) {
            (void)hipMemsetAsync(
                static_cast<uint8_t*>(st.gdp_conv_pool[g]) + static_cast<size_t>(req_slot) * req_conv_bytes,
                0, req_conv_bytes, stream);
        }
        if (st.gdp_ssm_pool[g] != nullptr) {
            (void)hipMemsetAsync(
                reinterpret_cast<uint8_t*>(st.gdp_ssm_pool[g]) + static_cast<size_t>(req_slot) * req_ssm_bytes,
                0, req_ssm_bytes, stream);
        }
    }
    (void)hipMemsetAsync(st.committed_slot + req_slot, 0, sizeof(int32_t), stream);
}

void NemoChonkArch::copy_kv_block_rank(
    GpuContext& ctx, int rank, int32_t src_phys_block, int32_t dst_phys_block, hipStream_t stream)
{
    (void)ctx;
    auto& st = states_[rank];
    if (src_phys_block < 0 || dst_phys_block < 0 || src_phys_block == dst_phys_block) return;
    if (src_phys_block >= st.max_blocks || dst_phys_block >= st.max_blocks) return;

    const size_t t_src = static_cast<size_t>(src_phys_block) * st.target_kv_blk_bytes;
    const size_t t_dst = static_cast<size_t>(dst_phys_block) * st.target_kv_blk_bytes;
    const size_t i_src = static_cast<size_t>(src_phys_block) * st.idx_blk_bytes;
    const size_t i_dst = static_cast<size_t>(dst_phys_block) * st.idx_blk_bytes;

    for (int d = 0; d < kNemoChonkNumDsaLayers; ++d) {
        if (st.dsa_kv_cache[d] != nullptr) {
            (void)hipMemcpyAsync(static_cast<uint8_t*>(st.dsa_kv_cache[d]) + t_dst,
                                 static_cast<const uint8_t*>(st.dsa_kv_cache[d]) + t_src,
                                 st.target_kv_blk_bytes, hipMemcpyDeviceToDevice, stream);
        }
        if (st.dsa_idx_k_cache[d] != nullptr) {
            (void)hipMemcpyAsync(static_cast<uint8_t*>(st.dsa_idx_k_cache[d]) + i_dst,
                                 static_cast<const uint8_t*>(st.dsa_idx_k_cache[d]) + i_src,
                                 st.idx_blk_bytes, hipMemcpyDeviceToDevice, stream);
        }
    }
    if (st.mtp_kv_cache != nullptr) {
        (void)hipMemcpyAsync(static_cast<uint8_t*>(st.mtp_kv_cache) + static_cast<size_t>(dst_phys_block) * st.mtp_kv_blk_bytes,
                             static_cast<const uint8_t*>(st.mtp_kv_cache) + static_cast<size_t>(src_phys_block) * st.mtp_kv_blk_bytes,
                             st.mtp_kv_blk_bytes, hipMemcpyDeviceToDevice, stream);
    }
    if (st.mtp_idx_k_cache != nullptr) {
        (void)hipMemcpyAsync(static_cast<uint8_t*>(st.mtp_idx_k_cache) + i_dst,
                             static_cast<const uint8_t*>(st.mtp_idx_k_cache) + i_src,
                             st.idx_blk_bytes, hipMemcpyDeviceToDevice, stream);
    }
}

void NemoChonkArch::snapshot_prefix_slot_rank(
    GpuContext& ctx, int rank, int req_slot, int pc_slot,
    int32_t boundary_src_block, int32_t boundary_dst_block, int boundary_pos, hipStream_t stream)
{
    (void)boundary_pos;
    auto& st = states_[rank];
    if (req_slot < 0 || req_slot >= st.max_reqs || pc_slot < 0 || pc_slot >= st.prefix_cache_slots) {
        return;
    }

    if (st.pc_slab != nullptr) {
        int32_t cur_slot = 0;
        (void)hipMemcpyAsync(&cur_slot, st.committed_slot + req_slot, sizeof(int32_t), hipMemcpyDeviceToHost, stream);
        (void)hipStreamSynchronize(stream);
        if (cur_slot < 0 || cur_slot >= kStatePoolSlots) cur_slot = 0;

        const size_t pool_idx = static_cast<size_t>(req_slot) * kStatePoolSlots + static_cast<size_t>(cur_slot);
        uint8_t* base = st.pc_slab + static_cast<size_t>(pc_slot) * st.pc_slot_bytes;

        for (int g = 0; g < kNemoChonkNumGdpLayers; ++g) {
            const int pidx = st.gdp_pc_idx[g];
            if (pidx < 0 || st.gdp_conv_pool[g] == nullptr || st.gdp_ssm_pool[g] == nullptr) continue;
            (void)hipMemcpyAsync(
                base + st.pc_off_gdp_conv + static_cast<size_t>(pidx) * st.gdp_conv_slot_bytes,
                static_cast<const uint8_t*>(st.gdp_conv_pool[g]) + pool_idx * st.gdp_conv_slot_bytes,
                st.gdp_conv_slot_bytes, hipMemcpyDeviceToDevice, stream);
            (void)hipMemcpyAsync(
                base + st.pc_off_gdp_ssm + static_cast<size_t>(pidx) * st.gdp_ssm_slot_bytes,
                reinterpret_cast<const uint8_t*>(st.gdp_ssm_pool[g]) + pool_idx * st.gdp_ssm_slot_bytes,
                st.gdp_ssm_slot_bytes, hipMemcpyDeviceToDevice, stream);
        }

        const size_t last_h_bytes = static_cast<size_t>(ctx.manifest.hidden_size) * sizeof(uint16_t);
        if (ctx.is_last_stage(rank) && ctx.arena[rank].prefill_prev_h != nullptr) {
            (void)hipMemcpyAsync(
                base + st.pc_off_last_h,
                static_cast<const uint8_t*>(ctx.arena[rank].prefill_prev_h) + static_cast<size_t>(req_slot) * last_h_bytes,
                last_h_bytes, hipMemcpyDeviceToDevice, stream);
        }
    }

    if (boundary_src_block >= 0 && boundary_dst_block >= 0) {
        copy_kv_block_rank(ctx, rank, boundary_src_block, boundary_dst_block, stream);
    }
}

void NemoChonkArch::restore_prefix_slot_rank(
    GpuContext& ctx, int rank, int pc_slot, int req_slot,
    int32_t boundary_src_block, int32_t boundary_dst_block, hipStream_t stream)
{
    auto& st = states_[rank];
    if (req_slot < 0 || req_slot >= st.max_reqs || pc_slot < 0 || pc_slot >= st.prefix_cache_slots) {
        return;
    }

    if (st.pc_slab != nullptr) {
        const size_t pool_slot0 = static_cast<size_t>(req_slot) * kStatePoolSlots;
        const uint8_t* base = st.pc_slab + static_cast<size_t>(pc_slot) * st.pc_slot_bytes;

        for (int g = 0; g < kNemoChonkNumGdpLayers; ++g) {
            const int pidx = st.gdp_pc_idx[g];
            if (pidx < 0 || st.gdp_conv_pool[g] == nullptr || st.gdp_ssm_pool[g] == nullptr) continue;
            (void)hipMemcpyAsync(
                static_cast<uint8_t*>(st.gdp_conv_pool[g]) + pool_slot0 * st.gdp_conv_slot_bytes,
                base + st.pc_off_gdp_conv + static_cast<size_t>(pidx) * st.gdp_conv_slot_bytes,
                st.gdp_conv_slot_bytes, hipMemcpyDeviceToDevice, stream);
            (void)hipMemcpyAsync(
                reinterpret_cast<uint8_t*>(st.gdp_ssm_pool[g]) + pool_slot0 * st.gdp_ssm_slot_bytes,
                base + st.pc_off_gdp_ssm + static_cast<size_t>(pidx) * st.gdp_ssm_slot_bytes,
                st.gdp_ssm_slot_bytes, hipMemcpyDeviceToDevice, stream);
        }

        const size_t last_h_bytes = static_cast<size_t>(ctx.manifest.hidden_size) * sizeof(uint16_t);
        if (ctx.is_last_stage(rank) && ctx.arena[rank].prefill_prev_h != nullptr) {
            (void)hipMemcpyAsync(
                static_cast<uint8_t*>(ctx.arena[rank].prefill_prev_h) + static_cast<size_t>(req_slot) * last_h_bytes,
                base + st.pc_off_last_h,
                last_h_bytes, hipMemcpyDeviceToDevice, stream);
        }
    }
    (void)hipMemsetAsync(st.committed_slot + req_slot, 0, sizeof(int32_t), stream);

    if (boundary_src_block >= 0 && boundary_dst_block >= 0) {
        copy_kv_block_rank(ctx, rank, boundary_src_block, boundary_dst_block, stream);
    }
}

void NemoChonkArch::get_block_offload_slices(
    int rank, int32_t phys_block, std::vector<void*>& ptrs, std::vector<size_t>& sizes) const
{
    ptrs.clear();
    sizes.clear();
    const auto& st = states_[rank];
    if (phys_block < 0 || phys_block >= st.max_blocks) return;

    const size_t t_off = static_cast<size_t>(phys_block) * st.target_kv_blk_bytes;
    const size_t i_off = static_cast<size_t>(phys_block) * st.idx_blk_bytes;
    for (int d = 0; d < kNemoChonkNumDsaLayers; ++d) {
        if (st.dsa_kv_cache[d] != nullptr) {
            ptrs.push_back(static_cast<uint8_t*>(st.dsa_kv_cache[d]) + t_off);
            sizes.push_back(st.target_kv_blk_bytes);
        }
        if (st.dsa_idx_k_cache[d] != nullptr) {
            ptrs.push_back(static_cast<uint8_t*>(st.dsa_idx_k_cache[d]) + i_off);
            sizes.push_back(st.idx_blk_bytes);
        }
    }
    if (st.mtp_kv_cache != nullptr) {
        ptrs.push_back(static_cast<uint8_t*>(st.mtp_kv_cache) + static_cast<size_t>(phys_block) * st.mtp_kv_blk_bytes);
        sizes.push_back(st.mtp_kv_blk_bytes);
    }
    if (st.mtp_idx_k_cache != nullptr) {
        ptrs.push_back(static_cast<uint8_t*>(st.mtp_idx_k_cache) + i_off);
        sizes.push_back(st.idx_blk_bytes);
    }
}

// ============================================================================
// Sublayer Hot-Path Helpers (Zero Allocation, 100% HIPGraph-Capturable!)
// ============================================================================

void NemoChonkArch::run_routed_moe_trunk(
    GpuContext& ctx, int rank, const LatentMoeWeights& moe,
    const void* shortcut_in_bf16, int num_tokens, hipStream_t s)
{
    auto& ar = arch_arena_[rank];
    const auto& m = ctx.manifest;
    const auto& p = m.nemochonk;
    const bool ep_active = (ep_size_ > 1 && ep_size_ == ctx.tp_size);
    const int  inter_l   = ep_active ? p.moe_inter_size : (p.moe_inter_size / ctx.tp_size);

    // Phase 2.5 single-launch fused Router + TopK-10 + Latent down_proj for T in {1, 2, 4, 8}
    const bool use_fused_router_down =
        (num_tokens == 1 || num_tokens == 2 || num_tokens == 4 || num_tokens == 8) &&
        (m.hidden_size == 3072) && (p.num_experts == 512) &&
        (p.num_experts_per_tok == 10) && (p.moe_latent_dim == 768);

    if (use_fused_router_down) {
        sybila_moe_router_topk10_down_fused(
            shortcut_in_bf16,
            moe.gate_w,
            moe.down_proj,
            moe.router_biases,
            ar.router_logits_f32,
            ar.topk_ids,
            ar.topk_weights,
            ar.moe_latent_in,
            ar.router_done_cnt,
            num_tokens,
            p.routed_scale,
            s);
    } else {
        sybila_moe_router_topk(
            shortcut_in_bf16,
            moe.gate_w,
            moe.router_biases,
            ar.topk_ids,
            ar.topk_weights,
            num_tokens,
            m.hidden_size,
            p.num_experts,
            p.num_experts_per_tok,
            SYBILA_ROUTER_NORM_SIGMOID_BIAS,
            /*norm_topk_prob=*/1,
            p.routed_scale,
            s);
        bf16_gemm(ctx, rank, shortcut_in_bf16, moe.down_proj, ar.moe_latent_in,
                  num_tokens, p.moe_latent_dim, m.hidden_size, false, true, s);
    }

    // Phase 2.5 T <= 64 TOK_CA zero-atomic MXFP4 MoE cutoff (100% deterministic across B=1..16 K=3!)
    if (ep_active) {
        const ExpertRange er = ep_expert_range(p.num_experts, ep_size_, ctx.tp_rank_of(rank));
        if (num_tokens <= 64) {
            sybila_moe_plan_groups_ep(
                ar.topk_ids, num_tokens, p.num_experts_per_tok,
                er.start, er.count,
                ar.ep_local_topk_ids,
                nullptr, nullptr, nullptr,
                nullptr, nullptr, nullptr, nullptr,
                0, s);
            sybila_moe_mxfp4_w1(
                ar.moe_latent_in,
                moe.experts_w1,
                moe.experts_s1,
                ar.ep_local_topk_ids,
                ar.moe_inter,
                num_tokens,
                p.moe_latent_dim,
                inter_l,
                p.num_experts_per_tok,
                SYBILA_MOE_ACT_CLAMPED_RELU2,
                p.clamp_relu2_scale,
                s);
            sybila_moe_mxfp4_w2_reduce(
                ar.moe_inter,
                moe.experts_w2,
                moe.experts_s2,
                ar.ep_local_topk_ids,
                ar.topk_weights,
                ar.moe_latent_f32,
                num_tokens,
                p.moe_latent_dim,
                inter_l,
                p.num_experts_per_tok,
                s);
        } else {
            (void)hipMemsetAsync(
                ar.moe_latent_f32, 0,
                static_cast<size_t>(num_tokens) * p.moe_latent_dim * sizeof(float), s);
            sybila_moe_plan_groups_ep(
                ar.topk_ids, num_tokens, p.num_experts_per_tok,
                er.start, er.count,
                ar.ep_local_topk_ids,
                ar.moe_exp_cnt, ar.moe_exp_off, ar.moe_sorted,
                ar.moe_tile_exp, ar.moe_tile_st, ar.moe_tile_cnt, ar.moe_num_tiles,
                /*tile_m=*/32, s);
            const int max_tiles = (num_tokens * p.num_experts_per_tok + 31) / 32 + er.count;
            sybila_moe_mxfp4_grouped_w1(
                ar.moe_latent_in, moe.experts_w1, moe.experts_s1, ar.moe_sorted,
                ar.moe_tile_exp, ar.moe_tile_st, ar.moe_tile_cnt, ar.moe_num_tiles, max_tiles,
                ar.moe_inter, p.moe_latent_dim, inter_l, p.num_experts_per_tok,
                SYBILA_MOE_ACT_CLAMPED_RELU2, p.clamp_relu2_scale, s);
            sybila_moe_mxfp4_grouped_w2_reduce(
                ar.moe_inter, moe.experts_w2, moe.experts_s2, ar.moe_sorted, ar.topk_weights,
                ar.moe_tile_exp, ar.moe_tile_st, ar.moe_tile_cnt, ar.moe_num_tiles, max_tiles,
                ar.moe_latent_f32, p.moe_latent_dim, inter_l, p.num_experts_per_tok, s);
        }
    } else if (num_tokens <= 64) {
        sybila_moe_mxfp4_w1(
            ar.moe_latent_in,
            moe.experts_w1,
            moe.experts_s1,
            ar.topk_ids,
            ar.moe_inter,
            num_tokens,
            p.moe_latent_dim,
            inter_l,
            p.num_experts_per_tok,
            SYBILA_MOE_ACT_CLAMPED_RELU2,
            p.clamp_relu2_scale,
            s);
        sybila_moe_mxfp4_w2_reduce(
            ar.moe_inter,
            moe.experts_w2,
            moe.experts_s2,
            ar.topk_ids,
            ar.topk_weights,
            ar.moe_latent_f32,
            num_tokens,
            p.moe_latent_dim,
            inter_l,
            p.num_experts_per_tok,
            s);
    } else {
        (void)hipMemsetAsync(
            ar.moe_latent_f32, 0,
            static_cast<size_t>(num_tokens) * p.moe_latent_dim * sizeof(float), s);
        sybila_moe_plan_groups(
            ar.topk_ids, num_tokens, p.num_experts_per_tok, p.num_experts,
            ar.moe_exp_cnt, ar.moe_exp_off, ar.moe_sorted,
            ar.moe_tile_exp, ar.moe_tile_st, ar.moe_tile_cnt, ar.moe_num_tiles,
            /*tile_m=*/32, s);
        const int max_tiles = (num_tokens * p.num_experts_per_tok + 31) / 32 + p.num_experts;
        sybila_moe_mxfp4_grouped_w1(
            ar.moe_latent_in, moe.experts_w1, moe.experts_s1, ar.moe_sorted,
            ar.moe_tile_exp, ar.moe_tile_st, ar.moe_tile_cnt, ar.moe_num_tiles, max_tiles,
            ar.moe_inter, p.moe_latent_dim, inter_l, p.num_experts_per_tok,
            SYBILA_MOE_ACT_CLAMPED_RELU2, p.clamp_relu2_scale, s);
        sybila_moe_mxfp4_grouped_w2_reduce(
            ar.moe_inter, moe.experts_w2, moe.experts_s2, ar.moe_sorted, ar.topk_weights,
            ar.moe_tile_exp, ar.moe_tile_st, ar.moe_tile_cnt, ar.moe_num_tiles, max_tiles,
            ar.moe_latent_f32, p.moe_latent_dim, inter_l, p.num_experts_per_tok, s);
    }
}

void NemoChonkArch::run_routed_moe_up_proj(
    GpuContext& ctx, int rank, const LatentMoeWeights& moe, int num_tokens, hipStream_t s)
{
    if (num_tokens <= 0) return;
    auto& ar = arch_arena_[rank];
    const auto& m = ctx.manifest;
    const auto& p = m.nemochonk;
    const int up_k_l = p.moe_latent_dim / ctx.tp_size;
    const int tp_rank = ctx.tp_rank_of(rank);

    // Zero-copy K-sharded up_proj: strided small-M GEMM (M<=32) or rocBLAS lda=768 (M>32)
    if (ctx.tp_size <= 1) {
        bf16_gemm(ctx, rank, ar.moe_latent_ar, moe.up_proj, ar.moe_routed_out,
                  num_tokens, m.hidden_size, up_k_l, false, true, s);
    } else if (num_tokens <= 32) {
        sybila_gemm_bf16_small_m_strided(
            ar.moe_latent_ar,
            /*a_stride=*/p.moe_latent_dim,
            /*a_col_offset=*/tp_rank * up_k_l,
            moe.up_proj,
            ar.moe_routed_out,
            num_tokens, m.hidden_size, up_k_l,
            /*out_is_f32=*/0, /*nt_weights=*/1, s);
    } else {
        const uint16_t* a_ptr =
            static_cast<const uint16_t*>(ar.moe_latent_ar) + static_cast<size_t>(tp_rank) * up_k_l;
        ctx.rocblas[rank].gemm_bf16_nt(
            a_ptr, moe.up_proj, ar.moe_routed_out,
            num_tokens, m.hidden_size, up_k_l,
            /*out_f32=*/false, /*alpha=*/1.0f, /*beta=*/0.0f, /*lda=*/p.moe_latent_dim);
    }
}

void NemoChonkArch::run_dsa_sublayer(
    GpuContext& ctx, int rank, const DsaWeights& dsa,
    void* kv_cache, void* idx_k_cache, const void* x_in_bf16,
    const int64_t* positions_dev, const int64_t* kv_slots_dev,
    const int32_t* tok_req_slot_dev, int num_tokens, int max_ctx_len,
    bool is_prefill, int kv_fp8, int idx_fp8, hipStream_t s)
{
    auto& ar = arch_arena_[rank];
    auto& ca = ctx.arena[rank];
    auto& st = states_[rank];
    const auto& m = ctx.manifest;
    const auto& p = m.nemochonk;
    const int q_heads_l = p.dsa_n_heads / ctx.tp_size;
    const int qkv_rows  = (q_heads_l + 2 * p.dsa_n_kv_heads) * p.dsa_head_dim;

    // 1. QKV projection + split Q & insert K/V into paged kv_cache
    bf16_gemm(ctx, rank, x_in_bf16, dsa.qkv_proj, ar.dsa_qkv,
              num_tokens, qkv_rows, m.hidden_size, false, true, s);

    sybila_dsa_kv_insert(
        ar.dsa_qkv, qkv_rows, kv_slots_dev, kv_cache, ar.dsa_q,
        num_tokens, q_heads_l, kv_fp8, s);

    // 2. Lightning Indexer: UNCONDITIONAL K-cache insert on EVERY prefill & decode token!
    const bool has_indexer = (idx_k_cache != nullptr && dsa.idx_wk_weights_proj != nullptr);
    const bool need_sparse = has_indexer &&
                             (!ctx.cfg.enable_short_bypass || max_ctx_len > p.dsa_topk);

    if (has_indexer) {
        bf16_gemm(ctx, rank, x_in_bf16, dsa.idx_wk_weights_proj, ar.dsa_idx_wk_w,
                  num_tokens, kDsaIdxWkWeightsPadRows, m.hidden_size, false, true, s);

        sybila_dsa_indexer_k_insert(
            ar.dsa_idx_wk_w, kDsaIdxWkWeightsPadRows,
            dsa.idx_k_norm_w, dsa.idx_k_norm_b,
            kv_slots_dev, idx_k_cache, num_tokens, p.dsa_idx_norm_eps, idx_fp8, s);

        if (need_sparse) {
            sybila_layernorm_bf16(
                x_in_bf16, dsa.idx_q_input_norm_w, dsa.idx_q_input_norm_b,
                ar.dsa_idx_q_in, num_tokens, m.hidden_size, p.dsa_idx_norm_eps, s);

            bf16_gemm(ctx, rank, ar.dsa_idx_q_in, dsa.idx_wq_b, ar.dsa_idx_q,
                      num_tokens, p.dsa_idx_n_heads * p.dsa_idx_head_dim, m.hidden_size,
                      false, true, s);

            sybila_dsa_indexer_select_topk(
                ar.dsa_idx_q, ar.dsa_idx_wk_w, kDsaIdxWkWeightsPadRows,
                positions_dev, tok_req_slot_dev, st.block_table, st.max_blocks_per_req,
                idx_k_cache, ar.dsa_topk, ca.indexer_scratch, num_tokens, idx_fp8, s);
        }
    }

    // 3. Paged NoPE Sparse MQA (V5 4-Wave decode / MFMA prefill)
    if (is_prefill && num_tokens > 32) {
        sybila_dsa_paged_mqa_prefill(
            ar.dsa_q, kv_cache, st.block_table, st.max_blocks_per_req,
            tok_req_slot_dev, positions_dev,
            need_sparse ? ar.dsa_topk : nullptr, need_sparse ? p.dsa_topk : 0,
            ar.dsa_attn_out, num_tokens, q_heads_l, kv_fp8, s);
    } else {
        const int splits = choose_dsa_splits(is_prefill, num_tokens, ca.max_dec_toks,
                                             max_ctx_len, need_sparse, p.dsa_topk);
        sybila_dsa_paged_mqa_decode(
            ar.dsa_q, kv_cache, st.block_table, st.max_blocks_per_req,
            tok_req_slot_dev, positions_dev,
            need_sparse ? ar.dsa_topk : nullptr, need_sparse ? p.dsa_topk : 0,
            ar.dsa_split_m, ar.dsa_split_l, ar.dsa_split_o,
            ar.dsa_attn_out, num_tokens, q_heads_l, splits, kv_fp8, s);
    }

    // 4. RowParallel o_proj -> partial ar.sublayer_out [T, H]
    bf16_gemm(ctx, rank, ar.dsa_attn_out, dsa.o_proj, ar.sublayer_out,
              num_tokens, m.hidden_size, q_heads_l * p.dsa_head_dim, false, true, s);
}

void NemoChonkArch::run_lm_head_rank(
    GpuContext& ctx, int rank, const void* x_lm_bf16,
    int lm_rows, bool output_full_logits, int32_t* preds_out_dev,
    bool is_draft_mtp, hipStream_t s)
{
    auto& ca = ctx.arena[rank];
    const auto& w = weights_[rank];
    const auto& m = ctx.manifest;
    const int vocab_l = ctx.cfg.vocab_local(m);
    const int tp_rank = ctx.tp_rank_of(rank);
    // Lossless draft-only MXFP8 lm_head on MTP; Target verify ALWAYS exact BF16->FP32!
    const bool use_mxfp8_lm =
        is_draft_mtp && ctx.cfg.use_mxfp8_decode && w.lm_head_mxfp8.valid() && (lm_rows <= 16);

    if (!output_full_logits) {
        if (use_mxfp8_lm) {
            sybila_lm_head_mxfp8_greedy_argmax_f32(
                x_lm_bf16, w.lm_head_mxfp8.weight, w.lm_head_mxfp8.weight_scale,
                ca.lm_row_best, lm_rows, m.hidden_size, vocab_l, tp_rank * vocab_l, s);
        } else {
            sybila_lm_head_greedy_argmax_f32(
                x_lm_bf16, w.lm_head, ca.lm_row_best,
                lm_rows, m.hidden_size, vocab_l, tp_rank * vocab_l, s);
        }
        sybila_xgmi_argmax_reduce(
            &ctx.xgmi_peers[rank], ca.lm_row_best, preds_out_dev, lm_rows,
            ctx.xgmi[rank].seq_cnt, s);
    } else {
        if (use_mxfp8_lm) {
            sybila_lm_head_mxfp8_logits_f32(
                x_lm_bf16, w.lm_head_mxfp8.weight, w.lm_head_mxfp8.weight_scale,
                ca.local_logits_f32, lm_rows, m.hidden_size, vocab_l, s);
        } else if (lm_rows <= 8) {
            sybila_lm_head_logits_f32(
                x_lm_bf16, w.lm_head, ca.local_logits_f32,
                lm_rows, m.hidden_size, vocab_l, s);
        } else if (lm_rows <= 32) {
            sybila_gemm_bf16_small_m(
                x_lm_bf16, w.lm_head, ca.local_logits_f32,
                lm_rows, vocab_l, m.hidden_size, /*out_is_f32=*/1, /*nt_weights=*/1, s);
        } else {
            ctx.rocblas[rank].set_stream(s);
            ctx.rocblas[rank].gemm_bf16_nt(
                x_lm_bf16, w.lm_head, ca.local_logits_f32,
                lm_rows, vocab_l, m.hidden_size, /*out_f32=*/true);
        }
    }
}

// ============================================================================
// Target Forward Pass (40 Blocks / 72 Sublayers, Single Rank)
// ============================================================================

void NemoChonkArch::forward_target_rank(GpuContext& ctx, int rank, const TargetForwardArgs& args) {
    const int num_tokens = args.num_tokens;
    if (num_tokens <= 0) return;

    const bool is_prefill = (args.prefill_mode != 0);
    hipStream_t s =
        (ctx.cfg.enable_track_a_cumask && ctx.track_a_streams_ready &&
         !is_prefill && ctx.main_dec_streams[rank])
            ? ctx.main_dec_streams[rank]
            : ctx.main_streams[rank];
    hipStream_t aux_s = ctx.aux_streams[rank];
    auto& ca = ctx.arena[rank];
    auto& ar = arch_arena_[rank];
    auto& st = states_[rank];
    const auto& w = weights_[rank];
    const auto& m = ctx.manifest;
    const auto& p = m.nemochonk;
    const int H   = m.hidden_size;

    // Zero-jitter dual-stream overlap: strictly single-stream for T == 1 (#161/#163),
    // and uses 64-slot aux_fork_ev_ring / aux_join_ev_ring (Target 0..55, MTP 56..59) -> zero event reuse!
    const bool use_dual =
        ctx.cfg.enable_dual_stream && !is_prefill && (num_tokens >= 2) && (num_tokens <= 32) &&
        (aux_s != nullptr) && (ctx.aux_fork_ev_ring[rank][0] != nullptr);
    int dual_ev_idx = 0;

    auto fork_aux = [&]() {
        hipEvent_t ev = ctx.aux_fork_ev_ring[rank][dual_ev_idx & 63];
        (void)hipEventRecord(ev, s);
        (void)hipStreamWaitEvent(aux_s, ev, 0);
    };
    auto join_aux_record = [&]() {
        hipEvent_t ev = ctx.aux_join_ev_ring[rank][dual_ev_idx & 63];
        (void)hipEventRecord(ev, aux_s);
    };
    auto join_aux_wait = [&]() {
        hipEvent_t ev = ctx.aux_join_ev_ring[rank][dual_ev_idx & 63];
        (void)hipStreamWaitEvent(s, ev, 0);
        ++dual_ev_idx;
    };

    const int gdp_heads_l   = p.gdp_n_heads / ctx.tp_size;
    const int gdp_in_rows   = gdp_heads_l * (p.gdp_qk_head_dim * (1 + p.gdp_num_hh) +
                                             p.gdp_v_head_dim * (p.gdp_num_hh + 1) + 1 + p.gdp_num_hh);
    const int gdp_out_dim_l = gdp_heads_l * p.gdp_v_head_dim;
    const int gdp_z_offset  = gdp_heads_l * (p.gdp_qk_head_dim * (1 + p.gdp_num_hh) +
                                             p.gdp_v_head_dim * p.gdp_num_hh);
    const int dense_inter_l  = p.dense_inter_size / ctx.tp_size;
    const int shared_inter_l = p.shared_inter_size / ctx.tp_size;
    const int kv_fp8         = ctx.cfg.kv_quant ? 1 : 0;
    const int idx_fp8        = ctx.cfg.idx_fp8  ? 1 : 0;

    auto mxfp8_or_bf16 = [&](const void* A, const void* B_bf16, const Mxfp8Weight& B_mx,
                             void* C, int M, int N, int K, bool fuse_relu2) {
        if (M <= 16 && ctx.cfg.use_mxfp8_decode && B_mx.valid()) {
            sybila_gemm_mxfp8_small_m(
                A, B_mx.weight, B_mx.weight_scale, C, M, N, K,
                /*out_is_f32=*/0, /*act_mode=*/fuse_relu2 ? 1 : 0, p.clamp_relu2_scale,
                /*nt_weights=*/1, s);
        } else {
            bf16_gemm(ctx, rank, A, B_bf16, C, M, N, K, false, true, s);
            if (fuse_relu2) {
                sybila_clamped_relu2_bf16(C, C, static_cast<int64_t>(M) * N, p.clamp_relu2_scale, s);
            }
        }
    };

    const int stage    = ctx.stage_of(rank);
    const bool is_first = ctx.is_first_stage(rank);
    const bool is_last  = ctx.is_last_stage(rank);
    const StageLayerRange range = layer_range_for_stage(kNemoChonkNumBlocks, std::max(ctx.pp_size, 1), stage);

    StageTimer timer(s, args.prof != nullptr && rank == ctx.last_stage_root() && !args.graph_capture_mode);
    timer.mark(StageTag::None);

    // 1. Stage Entry: Stage 0 embeds into 3x WideRes; stages 1..PP-1 consume pp_in zero-copy!
    void* pp_in  = (!is_first) ? ((args.pp_in_dev  != nullptr) ? args.pp_in_dev  : ca.pp_act_in)  : nullptr;
    void* pp_out = (!is_last)  ? ((args.pp_out_dev != nullptr) ? args.pp_out_dev : ca.pp_act_out) : nullptr;
    void* cur_streams = is_first ? ar.streams_a : pp_in;
    void* nxt_streams = ar.streams_b;

    auto advance_streams = [&](void* written_dst) {
        void* prev = cur_streams;
        cur_streams = written_dst;
        nxt_streams = (prev == pp_in || prev == pp_out) ? ar.streams_a : prev;
        if (nxt_streams == cur_streams) {
            nxt_streams = (cur_streams == ar.streams_a) ? ar.streams_b : ar.streams_a;
        }
    };

    if (is_first) {
        sybila_embed_init_wide_3x(
            ca.step_input_ids,
            w.embed_tokens,
            args.use_mm_embeds ? ca.vis_embeds : nullptr,
            args.use_mm_embeds ? ca.vis_map    : nullptr,
            cur_streams, num_tokens, H, m.vocab_size, s);
    }

    // 2. Initial Wide Residual Read + RMSNorm for stage's first block `range.start`
    if (range.count() > 0) {
        const int b_first = range.start;
        const auto& b0 = w.blocks[b_first];
        if (kNemoChonkBlockSpecs[b_first].has_moe) {
            sybila_wide_dual_read_rmsnorm(
                cur_streams,
                b0.attn_res.read_logit, b0.attn_norm, ar.sublayer_in,
                b0.moe.shortcut_read_logit, b0.moe.shortcut_pre_norm, ar.shortcut_in,
                num_tokens, H, m.rms_norm_eps, s);
        } else {
            sybila_wide_read_rmsnorm(
                cur_streams,
                b0.attn_res.read_logit, b0.attn_norm, ar.sublayer_in,
                num_tokens, H, m.rms_norm_eps, s);
        }
    } else if (is_last) {
        sybila_wide_read_rmsnorm(
            cur_streams, w.final_read_logit, w.final_norm, ar.final_hidden,
            num_tokens, H, m.rms_norm_eps, s);
    }
    timer.mark(StageTag::Embed);

    // 3. Stage-Local Decoder Blocks [range.start .. range.end)
    for (int b = range.start; b < range.end; ++b) {
        const auto& spec = kNemoChonkBlockSpecs[b];
        const auto& blk  = w.blocks[b];
        const bool has_ffn = spec.has_dense_ffn || spec.has_moe;
        const bool is_stage_tail = (b + 1 == range.end);

        const void* next_r1_logit = nullptr;
        const void* next_r1_norm  = nullptr;
        void*       next_r1_out   = nullptr;
        const void* next_r2_logit = nullptr;
        const void* next_r2_norm  = nullptr;
        void*       next_r2_out   = nullptr;

        if (!is_stage_tail) {
            const auto& nb = w.blocks[b + 1];
            next_r1_logit = nb.attn_res.read_logit;
            next_r1_norm  = nb.attn_norm;
            next_r1_out   = ar.sublayer_in;
            if (kNemoChonkBlockSpecs[b + 1].has_moe) {
                next_r2_logit = nb.moe.shortcut_read_logit;
                next_r2_norm  = nb.moe.shortcut_pre_norm;
                next_r2_out   = ar.shortcut_in;
            }
        } else if (is_last) {
            next_r1_logit = w.final_read_logit;
            next_r1_norm  = w.final_norm;
            next_r1_out   = ar.final_hidden;
        }
        // On non-final stage's tail block, write updated 3-stream WideRes directly to pp_out!
        void* tail_streams_dst = (is_stage_tail && !is_last && pp_out != nullptr) ? pp_out : nxt_streams;

        // Phase A: Optional dual-stream overlap of Shortcut Routed MoE on aux_s
        const bool overlap_phase_a = use_dual && spec.has_moe;
        if (overlap_phase_a) {
            fork_aux();
            run_routed_moe_trunk(ctx, rank, blk.moe, ar.shortcut_in, num_tokens, aux_s);
            join_aux_record();
        }

        // Phase A1: Mixer (3-Householder GDP or DSA NoPE Sparse MQA)
        if (spec.has_gdp) {
            const int g_ord = spec.gdp_ordinal;
            bf16_gemm(ctx, rank, ar.sublayer_in, blk.gdp.in_proj_qkvz_ab, ar.gdp_qkvz_ab,
                      num_tokens, gdp_in_rows, H, false, true, s);

            if (is_prefill && args.num_reqs == 1 && num_tokens > 32 && ar.gdp_prefill_scratch != nullptr) {
                sybila_gdp_chunkwise_prefill(
                    ar.gdp_qkvz_ab, gdp_in_rows, blk.gdp.conv1d_w,
                    blk.gdp.neg_exp_A, blk.gdp.dt_bias,
                    args.single_prefill_req_slot, num_tokens, gdp_heads_l, kStatePoolSlots,
                    st.gdp_conv_pool[g_ord], st.gdp_ssm_pool[g_ord], st.committed_slot,
                    args.prefill_mode, ar.gdp_prefill_scratch, ar.gdp_core_out, s);
            } else {
                sybila_gdp_fused_conv_householder(
                    ar.gdp_qkvz_ab, gdp_in_rows, blk.gdp.conv1d_w,
                    blk.gdp.neg_exp_A, blk.gdp.dt_bias,
                    ca.step_req_slots, is_prefill ? ca.step_q_start_loc : nullptr,
                    args.num_reqs, is_prefill ? 0 : args.qlen_uniform,
                    gdp_heads_l, kStatePoolSlots,
                    st.gdp_conv_pool[g_ord], st.gdp_ssm_pool[g_ord], st.committed_slot,
                    args.prefill_mode, ar.gdp_core_out, s);
            }

            // Phase 2.5 Fused T<=2 Gated RMSNorm + o_proj (for TP8/TP4/TP2: H_LOCAL in {3, 6, 12})
            if (num_tokens <= 2 && (gdp_heads_l == 3 || gdp_heads_l == 6 || gdp_heads_l == 12)) {
                sybila_gdp_gated_rmsnorm_oproj_fused(
                    ar.gdp_core_out, ar.gdp_qkvz_ab, gdp_in_rows, gdp_z_offset,
                    blk.gdp.o_norm_w, blk.gdp.o_proj, ar.sublayer_out,
                    num_tokens, gdp_heads_l, H, m.rms_norm_eps, s);
            } else {
                sybila_gdp_gated_rmsnorm_silu(
                    ar.gdp_core_out, ar.gdp_qkvz_ab, gdp_in_rows, gdp_z_offset,
                    blk.gdp.o_norm_w, ar.gdp_norm_out, num_tokens, gdp_heads_l, m.rms_norm_eps, s);
                bf16_gemm(ctx, rank, ar.gdp_norm_out, blk.gdp.o_proj, ar.sublayer_out,
                          num_tokens, H, gdp_out_dim_l, false, true, s);
            }
            timer.mark(StageTag::Recurrent);
        } else {
            const int d_ord = spec.dsa_ordinal;
            run_dsa_sublayer(
                ctx, rank, blk.dsa, st.dsa_kv_cache[d_ord], st.dsa_idx_k_cache[d_ord],
                ar.sublayer_in, ca.step_positions, ca.step_kv_slots, ca.step_tok_req_slot,
                num_tokens, args.max_ctx_len, is_prefill, kv_fp8, idx_fp8, s);
            timer.mark(StageTag::Attn);
        }

        // Phase A2: Join overlapped Shortcut Routed MoE before piggyback AR #1
        if (spec.has_moe) {
            if (overlap_phase_a) join_aux_wait();
            else run_routed_moe_trunk(ctx, rank, blk.moe, ar.shortcut_in, num_tokens, s);
            timer.mark(StageTag::Moe);
        }

        // Phase A3: Fused Mixer xGMI AR #1 (+ 768-elem Piggyback AR/Norm on MoE blocks!) + Wide Write + Next Read
        if (!has_ffn) {
            sybila_xgmi_ar_wide_write_read_norm(
                &ctx.xgmi_peers[rank], ar.sublayer_out, 0, nullptr, 0,
                nullptr, nullptr, nullptr,
                cur_streams, blk.attn_res.write_logit, blk.attn_res.retention_logit, tail_streams_dst,
                next_r1_logit, next_r1_norm, next_r1_out,
                next_r2_logit, next_r2_norm, next_r2_out,
                num_tokens, H, 0, p.wide_max_forget, m.rms_norm_eps, ctx.xgmi[rank].seq_cnt, s);
            advance_streams(tail_streams_dst);
            timer.mark(StageTag::CommRes);
            continue;
        }

        sybila_xgmi_ar_wide_write_read_norm(
            &ctx.xgmi_peers[rank], ar.sublayer_out, 0, nullptr, 0,
            spec.has_moe ? ar.moe_latent_f32   : nullptr,
            spec.has_moe ? blk.moe.routed_norm : nullptr,
            spec.has_moe ? ar.moe_latent_ar    : nullptr,
            cur_streams, blk.attn_res.write_logit, blk.attn_res.retention_logit, nxt_streams,
            blk.ffn_res.read_logit, blk.ffn_norm, ar.sublayer_in,
            nullptr, nullptr, nullptr,
            num_tokens, H, spec.has_moe ? p.moe_latent_dim : 0,
            p.wide_max_forget, m.rms_norm_eps, ctx.xgmi[rank].seq_cnt, s);
        advance_streams(nxt_streams);
        timer.mark(StageTag::CommRes);

        // Phase B: Dense FFN or MoE Shared + K-sharded Up-Proj -> Single FFN xGMI AR #2
        if (spec.has_dense_ffn) {
            mxfp8_or_bf16(ar.sublayer_in, blk.dense_ffn.w1, blk.dense_ffn.w1_mxfp8, ar.ffn_inter,
                          num_tokens, dense_inter_l, H, /*fuse_relu2=*/true);
            mxfp8_or_bf16(ar.ffn_inter, blk.dense_ffn.w2, blk.dense_ffn.w2_mxfp8, ar.sublayer_out,
                          num_tokens, H, dense_inter_l, /*fuse_relu2=*/false);
            timer.mark(StageTag::DenseFfn);

            sybila_xgmi_ar_wide_write_read_norm(
                &ctx.xgmi_peers[rank], ar.sublayer_out, 0, nullptr, 0,
                nullptr, nullptr, nullptr,
                cur_streams, blk.ffn_res.write_logit, blk.ffn_res.retention_logit, tail_streams_dst,
                next_r1_logit, next_r1_norm, next_r1_out,
                next_r2_logit, next_r2_norm, next_r2_out,
                num_tokens, H, 0, p.wide_max_forget, m.rms_norm_eps, ctx.xgmi[rank].seq_cnt, s);
            advance_streams(tail_streams_dst);
            timer.mark(StageTag::CommRes);
        } else {
            if (use_dual) {
                fork_aux();
                run_routed_moe_up_proj(ctx, rank, blk.moe, num_tokens, aux_s);
                join_aux_record();
            }

            mxfp8_or_bf16(ar.sublayer_in, blk.moe.shared_w1, blk.moe.shared_w1_mxfp8, ar.ffn_inter,
                          num_tokens, shared_inter_l, H, /*fuse_relu2=*/true);
            mxfp8_or_bf16(ar.ffn_inter, blk.moe.shared_w2, blk.moe.shared_w2_mxfp8, ar.shared_out,
                          num_tokens, H, shared_inter_l, /*fuse_relu2=*/false);

            if (use_dual) join_aux_wait();
            else run_routed_moe_up_proj(ctx, rank, blk.moe, num_tokens, s);
            timer.mark(StageTag::Moe);

            sybila_xgmi_ar_wide_write_read_norm(
                &ctx.xgmi_peers[rank], ar.shared_out, 0, ar.moe_routed_out, /*extra_before_ar=*/1,
                nullptr, nullptr, nullptr,
                cur_streams, blk.ffn_res.write_logit, blk.ffn_res.retention_logit, tail_streams_dst,
                next_r1_logit, next_r1_norm, next_r1_out,
                next_r2_logit, next_r2_norm, next_r2_out,
                num_tokens, H, 0, p.wide_max_forget, m.rms_norm_eps, ctx.xgmi[rank].seq_cnt, s);
            advance_streams(tail_streams_dst);
            timer.mark(StageTag::CommRes);
        }
    }

    if (!is_last) {
        if (pp_out != nullptr && cur_streams != pp_out) {
            (void)hipMemcpyAsync(
                pp_out, cur_streams,
                static_cast<size_t>(num_tokens) * static_cast<size_t>(p.wide_num_residuals) * H * sizeof(uint16_t),
                hipMemcpyDeviceToDevice, s);
        }
        timer.finalize(args.prof);
        return;
    }

    // 4. Capture post-norm hidden state for MTP-3 when requested
    if (args.capture_h_for_spec && ca.mtp_saved_target_h != nullptr) {
        (void)hipMemcpyAsync(
            ca.mtp_saved_target_h, ar.final_hidden,
            static_cast<size_t>(num_tokens) * H * sizeof(uint16_t),
            hipMemcpyDeviceToDevice, s);
    }

    // 5. Shared Exact BF16->FP32 Target LM-Head
    if (args.run_lm_head && args.lm_head_num_toks > 0) {
        const uint16_t* x_lm =
            static_cast<const uint16_t*>(ar.final_hidden) +
            static_cast<int64_t>(args.lm_head_tok_offset) * H;
        run_lm_head_rank(ctx, rank, x_lm, args.lm_head_num_toks,
                         args.output_full_logits, ca.pred_tokens,
                         /*is_draft_mtp=*/false, s);
        timer.mark(StageTag::LmHead);
    }

    timer.finalize(args.prof);
}

// ============================================================================
// MTP-3 Single-Step Forward Pass (Explicit bool is_prefill, select_nacc_rows=true!)
// ============================================================================

void NemoChonkArch::forward_mtp_rank(GpuContext& ctx, int rank, const MtpForwardArgs& args) {
    const int num_tokens = args.num_tokens;
    if (num_tokens <= 0 || !ctx.is_last_stage(rank)) return;

    const auto& w = weights_[rank];
    const auto& mtp = w.mtp;
    if (!mtp.loaded) return;
    const int tp_rank = ctx.tp_rank_of(rank);

    hipStream_t s =
        (ctx.cfg.enable_track_a_cumask && ctx.track_a_streams_ready &&
         !args.is_prefill && ctx.main_dec_streams[rank])
            ? ctx.main_dec_streams[rank]
            : ctx.main_streams[rank];
    hipStream_t aux_s = ctx.aux_streams[rank];
    auto& ca = ctx.arena[rank];
    auto& ar = arch_arena_[rank];
    auto& st = states_[rank];
    const auto& m = ctx.manifest;
    const auto& p = m.nemochonk;
    const int H   = m.hidden_size;

    const int idx_fp8        = ctx.cfg.idx_fp8 ? 1 : 0;
    const int shared_inter_l = p.shared_inter_size / ctx.tp_size;
    const int mtp_k_l        = (2 * H) / ctx.tp_size;
    const bool use_dual =
        ctx.cfg.enable_dual_stream && !args.is_prefill && (num_tokens >= 2) && (num_tokens <= 32) &&
        (aux_s != nullptr) && (ctx.aux_fork_ev_ring[rank][0] != nullptr);
    int dual_ev_idx = 56; // disjoint ring slice [56..59] from Target [0..55]!

    auto mxfp8_or_bf16 = [&](const void* A, const void* B_bf16, const Mxfp8Weight& B_mx,
                             void* C, int M, int N, int K, bool fuse_relu2) {
        if (M <= 16 && ctx.cfg.use_mxfp8_decode && B_mx.valid()) {
            sybila_gemm_mxfp8_small_m(
                A, B_mx.weight, B_mx.weight_scale, C, M, N, K,
                0, fuse_relu2 ? 1 : 0, p.clamp_relu2_scale, 1, s);
        } else {
            bf16_gemm(ctx, rank, A, B_bf16, C, M, N, K, false, true, s);
            if (fuse_relu2) {
                sybila_clamped_relu2_bf16(C, C, static_cast<int64_t>(M) * N, p.clamp_relu2_scale, s);
            }
        }
    };

    // 1. MTP Input Prep: [RMSNorm(embed(next_ids), norm_e) | RMSNorm(h_in, norm_h)] sharded for TP
    sybila_mtp_input_shard_norm(
        args.next_ids_dev,
        w.embed_tokens,
        args.use_mm_embeds ? ca.vis_embeds : nullptr,
        args.use_mm_embeds ? ca.vis_map    : nullptr,
        args.h_in_dev,
        mtp.norm_e, mtp.norm_h, ar.mtp_concat_local,
        num_tokens, H, m.vocab_size, tp_rank, ctx.tp_size, m.rms_norm_eps, s);

    // 2. RowParallel mtp_linear [3072, 6144/TP] -> xGMI AR -> ca.mtp_h_a
    mxfp8_or_bf16(ar.mtp_concat_local, mtp.mtp_linear, mtp.mtp_linear_mxfp8, ar.sublayer_out,
                  num_tokens, H, mtp_k_l, false);

    sybila_xgmi_allreduce(
        &ctx.xgmi_peers[rank], ar.sublayer_out, 0, nullptr, 0, ca.mtp_h_a,
        num_tokens, H, ctx.xgmi[rank].seq_cnt, s);

    // 3. Pre-attn RMSNorm + Shortcut MoE Pre-Norm
    sybila_rmsnorm_bf16(ca.mtp_h_a, mtp.attn_norm, ar.sublayer_in, num_tokens, H, m.rms_norm_eps, s);
    sybila_rmsnorm_bf16(ca.mtp_h_a, mtp.moe.shortcut_pre_norm, ar.shortcut_in, num_tokens, H, m.rms_norm_eps, s);

    if (use_dual) {
        hipEvent_t fev = ctx.aux_fork_ev_ring[rank][dual_ev_idx & 63];
        hipEvent_t jev = ctx.aux_join_ev_ring[rank][dual_ev_idx & 63];
        (void)hipEventRecord(fev, s);
        (void)hipStreamWaitEvent(aux_s, fev, 0);
        run_routed_moe_trunk(ctx, rank, mtp.moe, ar.shortcut_in, num_tokens, aux_s);
        (void)hipEventRecord(jev, aux_s);
    }

    // 4. MTP DSA Attention (BF16 KV cache! Unconditional indexer K-insert!)
    run_dsa_sublayer(
        ctx, rank, mtp.dsa, st.mtp_kv_cache, st.mtp_idx_k_cache,
        ar.sublayer_in, args.positions_dev, args.kv_slots_dev, args.tok_req_slot_dev,
        num_tokens, args.max_ctx_len, args.is_prefill, /*kv_fp8=*/0, idx_fp8, s);

    // Join overlapped MTP Shortcut Routed MoE strictly BEFORE xGMI AllReduce (zero cross-AR jitter!)
    if (use_dual) {
        (void)hipStreamWaitEvent(s, ctx.aux_join_ev_ring[rank][dual_ev_idx & 63], 0);
        ++dual_ev_idx;
    } else {
        run_routed_moe_trunk(ctx, rank, mtp.moe, ar.shortcut_in, num_tokens, s);
    }

    // 5+6. Single-Launch Piggyback AR(3072+768) + Single-Stream Residual Add + Dual RMSNorm!
    //      Uses sybila_xgmi_ar_wide_write_read_norm single-stream mode (write_logit == nullptr, #174)
    sybila_xgmi_ar_wide_write_read_norm(
        &ctx.xgmi_peers[rank],
        ar.sublayer_out, /*in_is_f32=*/0,
        nullptr, /*extra_before_ar=*/0,
        ar.moe_latent_f32, mtp.moe.routed_norm, ar.moe_latent_ar,
        ca.mtp_h_a, /*write_logit=*/nullptr, /*retention_logit=*/nullptr, ca.mtp_h_b,
        /*next_read_logit1=*/nullptr, mtp.ffn_norm, ar.sublayer_in,
        nullptr, nullptr, nullptr,
        num_tokens, H, p.moe_latent_dim,
        0.0f, m.rms_norm_eps, ctx.xgmi[rank].seq_cnt, s);

    // 7. MTP Shared Expert + K-sharded up_proj
    if (use_dual) {
        hipEvent_t fev = ctx.aux_fork_ev_ring[rank][dual_ev_idx & 63];
        hipEvent_t jev = ctx.aux_join_ev_ring[rank][dual_ev_idx & 63];
        (void)hipEventRecord(fev, s);
        (void)hipStreamWaitEvent(aux_s, fev, 0);
        run_routed_moe_up_proj(ctx, rank, mtp.moe, num_tokens, aux_s);
        (void)hipEventRecord(jev, aux_s);
    }

    mxfp8_or_bf16(ar.sublayer_in, mtp.moe.shared_w1, mtp.moe.shared_w1_mxfp8, ar.ffn_inter,
                  num_tokens, shared_inter_l, H, /*fuse_relu2=*/true);
    mxfp8_or_bf16(ar.ffn_inter, mtp.moe.shared_w2, mtp.moe.shared_w2_mxfp8, ar.shared_out,
                  num_tokens, H, shared_inter_l, /*fuse_relu2=*/false);

    if (use_dual) {
        (void)hipStreamWaitEvent(s, ctx.aux_join_ev_ring[rank][dual_ev_idx & 63], 0);
    } else {
        run_routed_moe_up_proj(ctx, rank, mtp.moe, num_tokens, s);
    }

    // 8+9. Single-Launch FFN AR (shared + routed) + Single-Stream Residual Add + mtp_norm!
    const bool need_lm_head = (args.preds_out_dev != nullptr) || args.output_full_logits;
    if (args.h_out_dev == nullptr && !need_lm_head) return;

    void* h_dst   = (args.h_out_dev != nullptr) ? args.h_out_dev : ca.mtp_h_a;
    void* res_dst = (h_dst == ca.mtp_h_a) ? ca.mtp_h_b : ca.mtp_h_a;
    sybila_xgmi_ar_wide_write_read_norm(
        &ctx.xgmi_peers[rank],
        ar.shared_out, /*in_is_f32=*/0,
        ar.moe_routed_out, /*extra_before_ar=*/1,
        nullptr, nullptr, nullptr,
        ca.mtp_h_b, /*write_logit=*/nullptr, /*retention_logit=*/nullptr, res_dst,
        /*next_read_logit1=*/nullptr, mtp.final_norm, h_dst,
        nullptr, nullptr, nullptr,
        num_tokens, H, 0,
        0.0f, m.rms_norm_eps, ctx.xgmi[rank].seq_cnt, s);

    // 10. Draft-only MXFP8 LM-Head with select_nacc_rows=true for BOTH greedy & stochastic!
    if (need_lm_head) {
        const void* x_lm = h_dst;
        int lm_rows = num_tokens;
        if (args.select_nacc_rows) {
            void* gather_dst = (h_dst != ca.mtp_h_b) ? ca.mtp_h_b : ca.mtp_h_a;
            sybila_gather_selected_rows_bf16(
                h_dst, ca.num_accepted, gather_dst,
                args.num_reqs, args.select_mtp_k, H, s);
            x_lm = gather_dst;
            lm_rows = args.num_reqs;
        }
        run_lm_head_rank(ctx, rank, x_lm, lm_rows, args.output_full_logits,
                         args.preds_out_dev, /*is_draft_mtp=*/true, s);
    }
}

} // namespace sybila
