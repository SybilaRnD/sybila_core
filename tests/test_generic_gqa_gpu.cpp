// sybila_core GPU Kernel Parity Test Suite: Standard GQA, GeGLU, Softcap, BF16 MoE
// Verifies BOTH `cdna` and `generic` (plus `auto`) backends against an exact CPU FP64
// reference across head_dim = 64 / 96 / 128 / 256, BF16 & FP8 E4M3FN KV cache,
// QKV bias, QK-norm (off / standard / Gemma +1), NeoX & interleaved RoPE (full & partial),
// attn_logit_softcap, Sliding Window Attention, decode (splits=1 & 4) vs prefill parity,
// Audit Q8 NaN guard, GeGLU (tanh & erf), scale+bias, final logit softcap, and BF16 MoE (TP & EP).

#include "sybila/generic_transformer.hpp"
#include "sybila/ops.h"
#include "sybila/types.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <hip/hip_runtime.h>
#include <limits>
#include <string>
#include <vector>

namespace {

int g_pass = 0;
int g_fail = 0;

#define HIP_CHECK(expr)                                                                     \
    do {                                                                                    \
        hipError_t _err = (expr);                                                           \
        if (_err != hipSuccess) {                                                           \
            std::fprintf(stderr, "[FATAL HIP] %s:%d: %s -> %s\n", __FILE__, __LINE__, #expr, \
                         hipGetErrorString(_err));                                          \
            std::exit(2);                                                                   \
        }                                                                                   \
    } while (0)

#define CHECK(cond, fmt, ...)                                                               \
    do {                                                                                    \
        if (cond) {                                                                         \
            ++g_pass;                                                                       \
        } else {                                                                            \
            ++g_fail;                                                                       \
            std::fprintf(stderr, "  [FAIL] %s:%d: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
        }                                                                                   \
    } while (0)

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed ? seed : 0x9E3779B97F4A7C15ULL) {}
    uint64_t next() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    float uniform(float lo, float hi) {
        const double u = static_cast<double>(next() >> 11) * (1.0 / 9007199254740992.0);
        return static_cast<float>(lo + (hi - lo) * u);
    }
};

inline uint16_t f32_to_bf16(float x) {
    return sybila::f32_to_bf16_rne_cpu(x);
}

inline float bf16_to_f32(uint16_t b) {
    return sybila::bf16_to_f32_cpu(b);
}

struct ParityStats {
    double max_abs  = 0.0;
    double mean_abs = 0.0;
    double cos_sim  = 1.0;
    bool   all_finite = true;
};

ParityStats compare_bf16_vs_f64(const std::vector<uint16_t>& got_bf16,
                                const std::vector<double>& ref_f64)
{
    ParityStats st;
    const size_t n = std::min(got_bf16.size(), ref_f64.size());
    double dot = 0.0, ng = 0.0, nr = 0.0, sum_abs = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double g = static_cast<double>(bf16_to_f32(got_bf16[i]));
        const double r = ref_f64[i];
        if (!std::isfinite(g) || !std::isfinite(r)) {
            st.all_finite = false;
            continue;
        }
        const double diff = std::fabs(g - r);
        if (diff > st.max_abs) st.max_abs = diff;
        sum_abs += diff;
        dot += g * r;
        ng  += g * g;
        nr  += r * r;
    }
    st.mean_abs = (n > 0) ? (sum_abs / static_cast<double>(n)) : 0.0;
    if (ng > 0.0 && nr > 0.0) {
        st.cos_sim = dot / (std::sqrt(ng) * std::sqrt(nr));
    } else if (ng == 0.0 && nr == 0.0) {
        st.cos_sim = 1.0;
    } else {
        st.cos_sim = 0.0;
    }
    return st;
}

ParityStats compare_f32_vs_f64(const std::vector<float>& got_f32,
                               const std::vector<double>& ref_f64)
{
    ParityStats st;
    const size_t n = std::min(got_f32.size(), ref_f64.size());
    double dot = 0.0, ng = 0.0, nr = 0.0, sum_abs = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double g = static_cast<double>(got_f32[i]);
        const double r = ref_f64[i];
        if (!std::isfinite(g) || !std::isfinite(r)) {
            st.all_finite = false;
            continue;
        }
        const double diff = std::fabs(g - r);
        if (diff > st.max_abs) st.max_abs = diff;
        sum_abs += diff;
        dot += g * r;
        ng  += g * g;
        nr  += r * r;
    }
    st.mean_abs = (n > 0) ? (sum_abs / static_cast<double>(n)) : 0.0;
    if (ng > 0.0 && nr > 0.0) {
        st.cos_sim = dot / (std::sqrt(ng) * std::sqrt(nr));
    } else if (ng == 0.0 && nr == 0.0) {
        st.cos_sim = 1.0;
    } else {
        st.cos_sim = 0.0;
    }
    return st;
}

// ============================================================================
// 1. CPU FP64 Reference for QKV Norm + RoPE + Causal/SWA/Softcap Paged GQA
// ============================================================================

struct GqaCase {
    const char* name;
    int  q_heads;
    int  kv_heads;
    int  head_dim;
    int  rotary_dim;
    bool kv_fp8;
    bool use_qkv_bias;
    bool use_qk_norm;
    bool gemma_norm;
    bool rope_interleaved;
    float attn_scale;       // 0 => 1/sqrt(head_dim)
    float softcap;          // 0 => disabled
    int  window_size;       // 0 => full causal
    int  seq_len_0;
    int  seq_len_1;
};

void run_gqa_case(const GqaCase& c, const char* backend_name) {
    using namespace sybila;
    Rng rng(0x51B11A00ULL + static_cast<uint64_t>(c.head_dim) * 131ULL + (c.kv_fp8 ? 7ULL : 0ULL));

    const int num_reqs   = 2;
    const int seq_lens[2] = {c.seq_len_0, c.seq_len_1};
    const int total_toks = seq_lens[0] + seq_lens[1];
    const int qkv_stride = (c.q_heads + 2 * c.kv_heads) * c.head_dim;
    const int max_pos    = std::max(seq_lens[0], seq_lens[1]) + 16;
    const int bt_stride  = (max_pos + kKvBlockSize - 1) / kKvBlockSize + 1;
    const int total_blks = num_reqs * bt_stride + 2;
    const float eps      = 1.0e-6f;
    const float scale    = (c.attn_scale > 0.0f) ? c.attn_scale : (1.0f / std::sqrt(static_cast<float>(c.head_dim)));

    // Scrambled physical block table so paging indirection is genuinely exercised!
    std::vector<int32_t> h_bt(static_cast<size_t>(num_reqs * bt_stride), 0);
    int32_t next_phys = total_blks - 1;
    for (int r = 0; r < num_reqs; ++r) {
        for (int b = 0; b < bt_stride; ++b) {
            h_bt[static_cast<size_t>(r * bt_stride + b)] = next_phys--;
        }
    }

    // Step metadata for all tokens across both requests
    std::vector<int64_t> h_pos(static_cast<size_t>(total_toks));
    std::vector<int64_t> h_kv_slots(static_cast<size_t>(total_toks));
    std::vector<int32_t> h_tok_req(static_cast<size_t>(total_toks));
    int idx = 0;
    for (int r = 0; r < num_reqs; ++r) {
        for (int p = 0; p < seq_lens[r]; ++p) {
            h_pos[static_cast<size_t>(idx)]     = p;
            h_tok_req[static_cast<size_t>(idx)] = r;
            const int32_t phys = h_bt[static_cast<size_t>(r * bt_stride + (p / kKvBlockSize))];
            h_kv_slots[static_cast<size_t>(idx)] = static_cast<int64_t>(phys) * kKvBlockSize + (p % kKvBlockSize);
            ++idx;
        }
    }

    // Random BF16 QKV, optional bias, optional QK-norm weights
    std::vector<uint16_t> h_qkv(static_cast<size_t>(total_toks) * static_cast<size_t>(qkv_stride));
    for (auto& v : h_qkv) v = f32_to_bf16(rng.uniform(-0.75f, 0.75f));

    std::vector<uint16_t> h_bias(static_cast<size_t>(qkv_stride), 0);
    if (c.use_qkv_bias) {
        for (auto& v : h_bias) v = f32_to_bf16(rng.uniform(-0.25f, 0.25f));
    }
    std::vector<uint16_t> h_qn(static_cast<size_t>(c.head_dim), 0);
    std::vector<uint16_t> h_kn(static_cast<size_t>(c.head_dim), 0);
    if (c.use_qk_norm) {
        for (int d = 0; d < c.head_dim; ++d) {
            h_qn[static_cast<size_t>(d)] = f32_to_bf16(c.gemma_norm ? rng.uniform(-0.2f, 0.2f) : rng.uniform(0.7f, 1.3f));
            h_kn[static_cast<size_t>(d)] = f32_to_bf16(c.gemma_norm ? rng.uniform(-0.2f, 0.2f) : rng.uniform(0.7f, 1.3f));
        }
    }

    GenericTransformerParams rp;
    rp.head_dim = c.head_dim;
    rp.rotary_dim = c.rotary_dim;
    rp.rope_theta = 10000.0;
    std::vector<float> h_cos_sin;
    rp.build_rope_cos_sin_table(max_pos, false, h_cos_sin);

    // --- CPU FP64 Reference ---
    std::vector<double> ref_q(static_cast<size_t>(total_toks) * c.q_heads * c.head_dim, 0.0);
    std::vector<double> ref_k(static_cast<size_t>(total_toks) * c.kv_heads * c.head_dim, 0.0);
    std::vector<double> ref_v(static_cast<size_t>(total_toks) * c.kv_heads * c.head_dim, 0.0);

    auto apply_norm_rope_f64 = [&](std::vector<double>& vec, const std::vector<uint16_t>& nw, int64_t pos) {
        if (c.use_qk_norm) {
            double sq = 0.0;
            for (int d = 0; d < c.head_dim; ++d) sq += vec[static_cast<size_t>(d)] * vec[static_cast<size_t>(d)];
            const double inv = 1.0 / std::sqrt(sq / static_cast<double>(c.head_dim) + static_cast<double>(eps));
            for (int d = 0; d < c.head_dim; ++d) {
                const double w = static_cast<double>(bf16_to_f32(nw[static_cast<size_t>(d)]));
                vec[static_cast<size_t>(d)] = (vec[static_cast<size_t>(d)] * inv) * (c.gemma_norm ? (1.0 + w) : w);
            }
        }
        if (c.rotary_dim > 0) {
            const int half = c.rotary_dim / 2;
            const float* cs = h_cos_sin.data() + static_cast<size_t>(pos) * static_cast<size_t>(c.rotary_dim);
            if (!c.rope_interleaved) {
                for (int i = 0; i < half; ++i) {
                    const double co = static_cast<double>(cs[i]);
                    const double si = static_cast<double>(cs[half + i]);
                    const double x0 = vec[static_cast<size_t>(i)];
                    const double x1 = vec[static_cast<size_t>(half + i)];
                    vec[static_cast<size_t>(i)]        = x0 * co - x1 * si;
                    vec[static_cast<size_t>(half + i)] = x1 * co + x0 * si;
                }
            } else {
                for (int i = 0; i < half; ++i) {
                    const double co = static_cast<double>(cs[i]);
                    const double si = static_cast<double>(cs[half + i]);
                    const double x0 = vec[static_cast<size_t>(2 * i)];
                    const double x1 = vec[static_cast<size_t>(2 * i + 1)];
                    vec[static_cast<size_t>(2 * i)]     = x0 * co - x1 * si;
                    vec[static_cast<size_t>(2 * i + 1)] = x1 * co + x0 * si;
                }
            }
        }
    };

    const int q_dim = c.q_heads * c.head_dim;
    const int kv_dim = c.kv_heads * c.head_dim;
    for (int t = 0; t < total_toks; ++t) {
        const uint16_t* row = h_qkv.data() + static_cast<size_t>(t) * qkv_stride;
        for (int h = 0; h < c.q_heads; ++h) {
            std::vector<double> v(static_cast<size_t>(c.head_dim));
            for (int d = 0; d < c.head_dim; ++d) {
                const int col = h * c.head_dim + d;
                double val = static_cast<double>(bf16_to_f32(row[col]));
                if (c.use_qkv_bias) val += static_cast<double>(bf16_to_f32(h_bias[static_cast<size_t>(col)]));
                v[static_cast<size_t>(d)] = val;
            }
            apply_norm_rope_f64(v, h_qn, h_pos[static_cast<size_t>(t)]);
            std::copy(v.begin(), v.end(), ref_q.begin() + (static_cast<size_t>(t) * c.q_heads + h) * c.head_dim);
        }
        for (int kh = 0; kh < c.kv_heads; ++kh) {
            std::vector<double> kv(static_cast<size_t>(c.head_dim));
            for (int d = 0; d < c.head_dim; ++d) {
                const int col = q_dim + kh * c.head_dim + d;
                double val = static_cast<double>(bf16_to_f32(row[col]));
                if (c.use_qkv_bias) val += static_cast<double>(bf16_to_f32(h_bias[static_cast<size_t>(col)]));
                kv[static_cast<size_t>(d)] = val;
            }
            apply_norm_rope_f64(kv, h_kn, h_pos[static_cast<size_t>(t)]);
            std::copy(kv.begin(), kv.end(), ref_k.begin() + (static_cast<size_t>(t) * c.kv_heads + kh) * c.head_dim);

            for (int d = 0; d < c.head_dim; ++d) {
                const int col = q_dim + kv_dim + kh * c.head_dim + d;
                double val = static_cast<double>(bf16_to_f32(row[col]));
                if (c.use_qkv_bias) val += static_cast<double>(bf16_to_f32(h_bias[static_cast<size_t>(col)]));
                ref_v[(static_cast<size_t>(t) * c.kv_heads + kh) * c.head_dim + d] = val;
            }
        }
    }

    // Causal + SWA + Softcap FP64 attention reference for every token in the batch
    std::vector<double> ref_out(static_cast<size_t>(total_toks) * c.q_heads * c.head_dim, 0.0);
    const int gqa_ratio = c.q_heads / c.kv_heads;
    int req_tok_base[2] = {0, seq_lens[0]};
    for (int r = 0; r < num_reqs; ++r) {
        for (int p = 0; p < seq_lens[r]; ++p) {
            const int t_q = req_tok_base[r] + p;
            const int start_p = (c.window_size > 0 && p + 1 > c.window_size) ? (p + 1 - c.window_size) : 0;
            for (int h = 0; h < c.q_heads; ++h) {
                const int kh = h / gqa_ratio;
                const double* qv = ref_q.data() + (static_cast<size_t>(t_q) * c.q_heads + h) * c.head_dim;
                std::vector<double> scores(static_cast<size_t>(p - start_p + 1));
                double max_s = -1e300;
                for (int kp = start_p; kp <= p; ++kp) {
                    const int t_k = req_tok_base[r] + kp;
                    const double* kv = ref_k.data() + (static_cast<size_t>(t_k) * c.kv_heads + kh) * c.head_dim;
                    double dot = 0.0;
                    for (int d = 0; d < c.head_dim; ++d) dot += qv[d] * kv[d];
                    double s = dot * static_cast<double>(scale);
                    if (c.softcap > 0.0f) {
                        s = static_cast<double>(c.softcap) * std::tanh(s / static_cast<double>(c.softcap));
                    }
                    scores[static_cast<size_t>(kp - start_p)] = s;
                    if (s > max_s) max_s = s;
                }
                double sum_e = 0.0;
                for (double& s : scores) {
                    s = std::exp(s - max_s);
                    sum_e += s;
                }
                double* ov = ref_out.data() + (static_cast<size_t>(t_q) * c.q_heads + h) * c.head_dim;
                for (int d = 0; d < c.head_dim; ++d) ov[d] = 0.0;
                for (int kp = start_p; kp <= p; ++kp) {
                    const double w = scores[static_cast<size_t>(kp - start_p)] / sum_e;
                    const int t_k = req_tok_base[r] + kp;
                    const double* vv = ref_v.data() + (static_cast<size_t>(t_k) * c.kv_heads + kh) * c.head_dim;
                    for (int d = 0; d < c.head_dim; ++d) ov[d] += w * vv[d];
                }
            }
        }
    }

    // --- GPU Allocation & Execution ---
    const size_t kv_row_b = static_cast<size_t>(std_kv_row_bytes(c.head_dim, c.kv_fp8));
    const size_t kv_bytes = static_cast<size_t>(total_blks) * c.kv_heads * kKvBlockSize * kv_row_b;

    void *d_qkv = nullptr, *d_bias = nullptr, *d_qn = nullptr, *d_kn = nullptr;
    void *d_k_cache = nullptr, *d_v_cache = nullptr, *d_q_out = nullptr;
    void *d_out_pf = nullptr, *d_out_dec1 = nullptr, *d_out_dec4 = nullptr;
    float *d_cos_sin = nullptr, *d_sm = nullptr, *d_sl = nullptr, *d_so = nullptr;
    int64_t *d_pos = nullptr, *d_kv_slots = nullptr;
    int32_t *d_bt = nullptr, *d_tok_req = nullptr;

    HIP_CHECK(hipMalloc(&d_qkv, h_qkv.size() * 2));
    if (c.use_qkv_bias) HIP_CHECK(hipMalloc(&d_bias, h_bias.size() * 2));
    if (c.use_qk_norm) {
        HIP_CHECK(hipMalloc(&d_qn, h_qn.size() * 2));
        HIP_CHECK(hipMalloc(&d_kn, h_kn.size() * 2));
    }
    HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&d_cos_sin), h_cos_sin.size() * 4));
    HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&d_pos), h_pos.size() * 8));
    HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&d_kv_slots), h_kv_slots.size() * 8));
    HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&d_bt), h_bt.size() * 4));
    HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&d_tok_req), h_tok_req.size() * 4));
    HIP_CHECK(hipMalloc(&d_k_cache, kv_bytes));
    HIP_CHECK(hipMalloc(&d_v_cache, kv_bytes));
    HIP_CHECK(hipMalloc(&d_q_out, static_cast<size_t>(total_toks) * c.q_heads * c.head_dim * 2));
    HIP_CHECK(hipMalloc(&d_out_pf, static_cast<size_t>(total_toks) * c.q_heads * c.head_dim * 2));
    HIP_CHECK(hipMalloc(&d_out_dec1, static_cast<size_t>(total_toks) * c.q_heads * c.head_dim * 2));
    HIP_CHECK(hipMalloc(&d_out_dec4, static_cast<size_t>(total_toks) * c.q_heads * c.head_dim * 2));
    HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&d_sm), static_cast<size_t>(total_toks) * 4 * c.q_heads * 4));
    HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&d_sl), static_cast<size_t>(total_toks) * 4 * c.q_heads * 4));
    HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&d_so), static_cast<size_t>(total_toks) * 4 * c.q_heads * c.head_dim * 4));

    HIP_CHECK(hipMemset(d_k_cache, 0, kv_bytes));
    HIP_CHECK(hipMemset(d_v_cache, 0, kv_bytes));
    HIP_CHECK(hipMemcpy(d_qkv, h_qkv.data(), h_qkv.size() * 2, hipMemcpyHostToDevice));
    if (d_bias) HIP_CHECK(hipMemcpy(d_bias, h_bias.data(), h_bias.size() * 2, hipMemcpyHostToDevice));
    if (d_qn)   HIP_CHECK(hipMemcpy(d_qn, h_qn.data(), h_qn.size() * 2, hipMemcpyHostToDevice));
    if (d_kn)   HIP_CHECK(hipMemcpy(d_kn, h_kn.data(), h_kn.size() * 2, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_cos_sin, h_cos_sin.data(), h_cos_sin.size() * 4, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_pos, h_pos.data(), h_pos.size() * 8, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_kv_slots, h_kv_slots.data(), h_kv_slots.size() * 8, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_bt, h_bt.data(), h_bt.size() * 4, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_tok_req, h_tok_req.data(), h_tok_req.size() * 4, hipMemcpyHostToDevice));

    // 1. QKV Bias + QK-Norm + RoPE + KV Insert
    sybila_std_qkv_norm_rope_kv_insert(
        d_qkv, qkv_stride, d_bias, d_qn, d_kn, d_cos_sin,
        d_pos, d_kv_slots, d_k_cache, d_v_cache, d_q_out,
        total_toks, c.q_heads, c.kv_heads, c.head_dim, c.rotary_dim,
        eps, c.gemma_norm ? 1 : 0, c.rope_interleaved ? 1 : 0, c.kv_fp8 ? 1 : 0, nullptr);

    // 2. Prefill
    sybila_std_paged_gqa_prefill(
        d_q_out, d_k_cache, d_v_cache, d_bt, bt_stride, d_tok_req, d_pos,
        d_out_pf, total_toks, c.q_heads, c.kv_heads, c.head_dim,
        scale, c.softcap, c.window_size, c.kv_fp8 ? 1 : 0, nullptr);

    // 3. Decode splits=1
    sybila_std_paged_gqa_decode(
        d_q_out, d_k_cache, d_v_cache, d_bt, bt_stride, d_tok_req, d_pos,
        d_sm, d_sl, d_so, d_out_dec1, total_toks, c.q_heads, c.kv_heads, c.head_dim,
        /*num_splits=*/1, scale, c.softcap, c.window_size, c.kv_fp8 ? 1 : 0, nullptr);

    // 4. Decode splits=4 (FlashDecoding split-K merge)
    sybila_std_paged_gqa_decode(
        d_q_out, d_k_cache, d_v_cache, d_bt, bt_stride, d_tok_req, d_pos,
        d_sm, d_sl, d_so, d_out_dec4, total_toks, c.q_heads, c.kv_heads, c.head_dim,
        /*num_splits=*/4, scale, c.softcap, c.window_size, c.kv_fp8 ? 1 : 0, nullptr);

    HIP_CHECK(hipDeviceSynchronize());

    std::vector<uint16_t> h_q_out(static_cast<size_t>(total_toks) * c.q_heads * c.head_dim);
    std::vector<uint16_t> h_pf(h_q_out.size()), h_dec1(h_q_out.size()), h_dec4(h_q_out.size());
    HIP_CHECK(hipMemcpy(h_q_out.data(), d_q_out, h_q_out.size() * 2, hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(h_pf.data(), d_out_pf, h_pf.size() * 2, hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(h_dec1.data(), d_out_dec1, h_dec1.size() * 2, hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(h_dec4.data(), d_out_dec4, h_dec4.size() * 2, hipMemcpyDeviceToHost));

    const double cos_thr = c.kv_fp8 ? 0.992 : 0.9995;
    const double abs_thr = c.kv_fp8 ? 0.08  : 0.02;

    const ParityStats st_q    = compare_bf16_vs_f64(h_q_out, ref_q);
    const ParityStats st_pf   = compare_bf16_vs_f64(h_pf, ref_out);
    const ParityStats st_dec1 = compare_bf16_vs_f64(h_dec1, ref_out);
    const ParityStats st_dec4 = compare_bf16_vs_f64(h_dec4, ref_out);

    CHECK(st_q.all_finite && st_q.cos_sim >= 0.9995 && st_q.max_abs <= 0.03,
          "[%s][%s] Q norm+RoPE parity (cos=%.6f, max=%.5f)", backend_name, c.name, st_q.cos_sim, st_q.max_abs);
    CHECK(st_pf.all_finite && st_pf.cos_sim >= cos_thr && st_pf.max_abs <= abs_thr,
          "[%s][%s] Prefill vs FP64 (cos=%.6f, max=%.5f)", backend_name, c.name, st_pf.cos_sim, st_pf.max_abs);
    CHECK(st_dec1.all_finite && st_dec1.cos_sim >= cos_thr && st_dec1.max_abs <= abs_thr,
          "[%s][%s] Decode(sp=1) vs FP64 (cos=%.6f, max=%.5f)", backend_name, c.name, st_dec1.cos_sim, st_dec1.max_abs);
    CHECK(st_dec4.all_finite && st_dec4.cos_sim >= cos_thr && st_dec4.max_abs <= abs_thr,
          "[%s][%s] Decode(sp=4) vs FP64 (cos=%.6f, max=%.5f)", backend_name, c.name, st_dec4.cos_sim, st_dec4.max_abs);

    // Decode vs Prefill direct parity
    double max_pf_dec = 0.0;
    for (size_t i = 0; i < h_pf.size(); ++i) {
        max_pf_dec = std::max(max_pf_dec, std::fabs(static_cast<double>(bf16_to_f32(h_pf[i])) -
                                                    static_cast<double>(bf16_to_f32(h_dec4[i]))));
    }
    CHECK(max_pf_dec <= 0.015, "[%s][%s] Decode(sp=4) vs Prefill max_diff=%.5f",
          backend_name, c.name, max_pf_dec);

    // Audit Q8 Empty/Invalid Context Guard (req_slot=-1 / pos=-1 -> exact finite 0.0f)
    int32_t bad_req[2] = {-1, 0};
    int64_t bad_pos[2] = {5, -1};
    HIP_CHECK(hipMemcpy(d_tok_req, bad_req, sizeof(bad_req), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_pos, bad_pos, sizeof(bad_pos), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemset(d_out_dec4, 0x7F, static_cast<size_t>(2) * c.q_heads * c.head_dim * 2));
    sybila_std_paged_gqa_decode(
        d_q_out, d_k_cache, d_v_cache, d_bt, bt_stride, d_tok_req, d_pos,
        d_sm, d_sl, d_so, d_out_dec4, 2, c.q_heads, c.kv_heads, c.head_dim,
        4, scale, c.softcap, c.window_size, c.kv_fp8 ? 1 : 0, nullptr);
    HIP_CHECK(hipDeviceSynchronize());
    std::vector<uint16_t> h_zero(static_cast<size_t>(2) * c.q_heads * c.head_dim);
    HIP_CHECK(hipMemcpy(h_zero.data(), d_out_dec4, h_zero.size() * 2, hipMemcpyDeviceToHost));
    bool all_zero = true;
    for (uint16_t b : h_zero) {
        if (bf16_to_f32(b) != 0.0f) { all_zero = false; break; }
    }
    CHECK(all_zero, "[%s][%s] Audit Q8 empty/invalid context writes exact 0.0f", backend_name, c.name);

    HIP_CHECK(hipFree(d_qkv));
    if (d_bias) HIP_CHECK(hipFree(d_bias));
    if (d_qn)   HIP_CHECK(hipFree(d_qn));
    if (d_kn)   HIP_CHECK(hipFree(d_kn));
    HIP_CHECK(hipFree(d_cos_sin));
    HIP_CHECK(hipFree(d_pos));
    HIP_CHECK(hipFree(d_kv_slots));
    HIP_CHECK(hipFree(d_bt));
    HIP_CHECK(hipFree(d_tok_req));
    HIP_CHECK(hipFree(d_k_cache));
    HIP_CHECK(hipFree(d_v_cache));
    HIP_CHECK(hipFree(d_q_out));
    HIP_CHECK(hipFree(d_out_pf));
    HIP_CHECK(hipFree(d_out_dec1));
    HIP_CHECK(hipFree(d_out_dec4));
    HIP_CHECK(hipFree(d_sm));
    HIP_CHECK(hipFree(d_sl));
    HIP_CHECK(hipFree(d_so));
}

// ============================================================================
// 2. GeGLU, Scale+Bias, and Final Logit Softcap Parity
// ============================================================================

void run_geglu_and_helpers_test(const char* backend_name) {
    Rng rng(0x6E61001ULL);
    const int inter_dims[] = {256, 133}; // vec8 aligned & unaligned tail
    const int T = 7;

    for (int approx : {1, 0}) {
        for (int inter : inter_dims) {
            std::vector<uint16_t> h_in(static_cast<size_t>(T) * 2 * inter);
            for (auto& v : h_in) v = f32_to_bf16(rng.uniform(-4.0f, 4.0f));
            std::vector<double> ref(static_cast<size_t>(T) * inter);
            constexpr double kSqrt2OverPi = 0.79788456080286535588;
            constexpr double kInvSqrt2    = 0.70710678118654752440;
            for (int t = 0; t < T; ++t) {
                for (int i = 0; i < inter; ++i) {
                    const double g = bf16_to_f32(h_in[static_cast<size_t>(t) * 2 * inter + i]);
                    const double u = bf16_to_f32(h_in[static_cast<size_t>(t) * 2 * inter + inter + i]);
                    const double act = approx
                        ? (0.5 * g * (1.0 + std::tanh(kSqrt2OverPi * (g + 0.044715 * g * g * g))))
                        : (0.5 * g * (1.0 + std::erf(g * kInvSqrt2)));
                    ref[static_cast<size_t>(t) * inter + i] = act * u;
                }
            }
            void *d_in = nullptr, *d_out = nullptr;
            HIP_CHECK(hipMalloc(&d_in, h_in.size() * 2));
            HIP_CHECK(hipMalloc(&d_out, ref.size() * 2));
            HIP_CHECK(hipMemcpy(d_in, h_in.data(), h_in.size() * 2, hipMemcpyHostToDevice));
            sybila_std_geglu_bf16(d_in, d_out, T, inter, approx, nullptr);
            HIP_CHECK(hipDeviceSynchronize());
            std::vector<uint16_t> h_out(ref.size());
            HIP_CHECK(hipMemcpy(h_out.data(), d_out, h_out.size() * 2, hipMemcpyDeviceToHost));
            const ParityStats st = compare_bf16_vs_f64(h_out, ref);
            CHECK(st.all_finite && st.cos_sim >= 0.9998 && st.max_abs <= 0.1,
                  "[%s] GeGLU(approx=%d, inter=%d) cos=%.6f max=%.5f",
                  backend_name, approx, inter, st.cos_sim, st.max_abs);
            HIP_CHECK(hipFree(d_in));
            HIP_CHECK(hipFree(d_out));
        }
    }

    // Scale + Bias BF16
    {
        const int dim = 300;
        const float sc = std::sqrt(4608.0f);
        std::vector<uint16_t> h_x(static_cast<size_t>(T) * dim), h_b(static_cast<size_t>(dim));
        for (auto& v : h_x) v = f32_to_bf16(rng.uniform(-1.0f, 1.0f));
        for (auto& v : h_b) v = f32_to_bf16(rng.uniform(-0.5f, 0.5f));
        std::vector<double> ref(h_x.size());
        for (int t = 0; t < T; ++t) {
            for (int d = 0; d < dim; ++d) {
                ref[static_cast<size_t>(t) * dim + d] =
                    static_cast<double>(bf16_to_f32(h_x[static_cast<size_t>(t) * dim + d])) * sc +
                    static_cast<double>(bf16_to_f32(h_b[static_cast<size_t>(d)]));
            }
        }
        void *d_x = nullptr, *d_b = nullptr;
        HIP_CHECK(hipMalloc(&d_x, h_x.size() * 2));
        HIP_CHECK(hipMalloc(&d_b, h_b.size() * 2));
        HIP_CHECK(hipMemcpy(d_x, h_x.data(), h_x.size() * 2, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_b, h_b.data(), h_b.size() * 2, hipMemcpyHostToDevice));
        sybila_std_scale_and_bias_bf16(d_x, d_b, sc, T, dim, nullptr);
        HIP_CHECK(hipDeviceSynchronize());
        std::vector<uint16_t> h_out(h_x.size());
        HIP_CHECK(hipMemcpy(h_out.data(), d_x, h_out.size() * 2, hipMemcpyDeviceToHost));
        const ParityStats st = compare_bf16_vs_f64(h_out, ref);
        CHECK(st.all_finite && st.cos_sim >= 0.9999,
              "[%s] scale_and_bias_bf16 cos=%.6f max=%.5f", backend_name, st.cos_sim, st.max_abs);
        HIP_CHECK(hipFree(d_x));
        HIP_CHECK(hipFree(d_b));
    }

    // Final Logit Softcap FP32
    {
        const int64_t N = 2051;
        const float cap = 30.0f;
        std::vector<float> h_l(static_cast<size_t>(N));
        std::vector<double> ref(static_cast<size_t>(N));
        for (int64_t i = 0; i < N; ++i) {
            float v = rng.uniform(-120.0f, 120.0f);
            if (i == 0) v = 1000.0f;
            if (i == 1) v = -1000.0f;
            h_l[static_cast<size_t>(i)] = v;
            ref[static_cast<size_t>(i)] = static_cast<double>(cap) * std::tanh(static_cast<double>(v) / cap);
        }
        float* d_l = nullptr;
        HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&d_l), h_l.size() * 4));
        HIP_CHECK(hipMemcpy(d_l, h_l.data(), h_l.size() * 4, hipMemcpyHostToDevice));
        sybila_std_logit_softcap_f32(d_l, N, cap, nullptr);
        HIP_CHECK(hipDeviceSynchronize());
        HIP_CHECK(hipMemcpy(h_l.data(), d_l, h_l.size() * 4, hipMemcpyDeviceToHost));
        const ParityStats st = compare_f32_vs_f64(h_l, ref);
        CHECK(st.all_finite && st.max_abs <= 1.0e-5,
              "[%s] logit_softcap_f32 max_abs=%.3e", backend_name, st.max_abs);
        HIP_CHECK(hipFree(d_l));
    }
}

// ============================================================================
// 3. BF16 MoE (SwiGLU & GeGLU, TP + EP with eid < 0 Zero-Write Contract!)
// ============================================================================

void run_bf16_moe_test(const char* backend_name) {
    Rng rng(0xB16E001ULL);
    const int T = 4;
    const int H = 128;
    const int inter = 96;
    const int E = 4;
    const int topk = 2;

    std::vector<uint16_t> h_x(static_cast<size_t>(T) * H);
    std::vector<uint16_t> h_w13(static_cast<size_t>(E) * 2 * inter * H);
    std::vector<uint16_t> h_w2(static_cast<size_t>(E) * H * inter);
    for (auto& v : h_x)   v = f32_to_bf16(rng.uniform(-0.8f, 0.8f));
    for (auto& v : h_w13) v = f32_to_bf16(rng.uniform(-0.4f, 0.4f));
    for (auto& v : h_w2)  v = f32_to_bf16(rng.uniform(-0.4f, 0.4f));

    // Token 0: both valid; Token 1: 1 valid + 1 masked (-1); Token 2: BOTH masked (-1 -> must write exact 0.0f!); Token 3: valid
    const std::vector<int32_t> h_ids = {0, 2,  1, -1,  -1, -1,  3, 0};
    const std::vector<float>   h_w   = {0.6f, 0.4f,  0.7f, 0.3f,  0.5f, 0.5f,  0.25f, 0.75f};

    void *d_x = nullptr, *d_w13 = nullptr, *d_w2 = nullptr, *d_inter = nullptr;
    int32_t* d_ids = nullptr;
    float *d_tw = nullptr, *d_out = nullptr;
    HIP_CHECK(hipMalloc(&d_x, h_x.size() * 2));
    HIP_CHECK(hipMalloc(&d_w13, h_w13.size() * 2));
    HIP_CHECK(hipMalloc(&d_w2, h_w2.size() * 2));
    HIP_CHECK(hipMalloc(&d_inter, static_cast<size_t>(T) * topk * inter * 2));
    HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&d_ids), h_ids.size() * 4));
    HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&d_tw), h_w.size() * 4));
    HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&d_out), static_cast<size_t>(T) * H * 4));

    HIP_CHECK(hipMemcpy(d_x, h_x.data(), h_x.size() * 2, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_w13, h_w13.data(), h_w13.size() * 2, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_w2, h_w2.data(), h_w2.size() * 2, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_ids, h_ids.data(), h_ids.size() * 4, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_tw, h_w.data(), h_w.size() * 4, hipMemcpyHostToDevice));

    for (int act_kind : {0, 1}) {
        // Poison output buffer so token 2's exact 0.0f write is genuinely verified!
        HIP_CHECK(hipMemset(d_out, 0x55, static_cast<size_t>(T) * H * 4));
        sybila_std_moe_bf16_g1_act(d_x, d_w13, d_ids, d_inter, T, H, inter, topk, act_kind, nullptr);
        sybila_std_moe_bf16_g2_reduce(d_inter, d_w2, d_ids, d_tw, d_out, T, H, inter, topk, nullptr);
        HIP_CHECK(hipDeviceSynchronize());

        std::vector<float> h_out(static_cast<size_t>(T) * H);
        HIP_CHECK(hipMemcpy(h_out.data(), d_out, h_out.size() * 4, hipMemcpyDeviceToHost));

        // CPU FP64 Reference
        std::vector<double> ref(static_cast<size_t>(T) * H, 0.0);
        constexpr double kSqrt2OverPi = 0.79788456080286535588;
        for (int t = 0; t < T; ++t) {
            for (int k = 0; k < topk; ++k) {
                const int e = h_ids[static_cast<size_t>(t) * topk + k];
                if (e < 0) continue;
                const double rw = h_w[static_cast<size_t>(t) * topk + k];
                std::vector<double> mid(static_cast<size_t>(inter), 0.0);
                for (int n = 0; n < inter; ++n) {
                    double g = 0.0, u = 0.0;
                    for (int h = 0; h < H; ++h) {
                        const double xv = bf16_to_f32(h_x[static_cast<size_t>(t) * H + h]);
                        const double wg = bf16_to_f32(h_w13[(static_cast<size_t>(e) * 2 * inter + n) * H + h]);
                        const double wu = bf16_to_f32(h_w13[(static_cast<size_t>(e) * 2 * inter + inter + n) * H + h]);
                        g += xv * wg;
                        u += xv * wu;
                    }
                    const double act = (act_kind == 0)
                        ? (g / (1.0 + std::exp(-g)))
                        : (0.5 * g * (1.0 + std::tanh(kSqrt2OverPi * (g + 0.044715 * g * g * g))));
                    mid[static_cast<size_t>(n)] = static_cast<double>(bf16_to_f32(f32_to_bf16(static_cast<float>(act * u))));
                }
                for (int h = 0; h < H; ++h) {
                    double dot = 0.0;
                    for (int n = 0; n < inter; ++n) {
                        dot += mid[static_cast<size_t>(n)] *
                               bf16_to_f32(h_w2[(static_cast<size_t>(e) * H + h) * inter + n]);
                    }
                    ref[static_cast<size_t>(t) * H + h] += rw * dot;
                }
            }
        }

        const ParityStats st = compare_f32_vs_f64(h_out, ref);
        CHECK(st.all_finite && st.cos_sim >= 0.9999 && st.max_abs <= 0.02,
              "[%s] BF16 MoE (act=%d) EP parity cos=%.6f max=%.5f",
              backend_name, act_kind, st.cos_sim, st.max_abs);

        bool tok2_exact_zero = true;
        for (int h = 0; h < H; ++h) {
            if (h_out[static_cast<size_t>(2) * H + h] != 0.0f) { tok2_exact_zero = false; break; }
        }
        CHECK(tok2_exact_zero, "[%s] BF16 MoE (act=%d) EP 0-local-expert token writes exact 0.0f",
              backend_name, act_kind);
    }

    HIP_CHECK(hipFree(d_x));
    HIP_CHECK(hipFree(d_w13));
    HIP_CHECK(hipFree(d_w2));
    HIP_CHECK(hipFree(d_inter));
    HIP_CHECK(hipFree(d_ids));
    HIP_CHECK(hipFree(d_tw));
    HIP_CHECK(hipFree(d_out));
}

} // namespace

int main() {
    int dev_count = 0;
    if (hipGetDeviceCount(&dev_count) != hipSuccess || dev_count <= 0) {
        std::fprintf(stderr, "[test_generic_gqa_gpu] ERROR: no HIP GPU available\n");
        return 1;
    }

    const GqaCase cases[] = {
        {"HD64_BF16_Llama",           8, 2,  64,  64, false, false, false, false, false, 0.0f,                  0.0f,  0, 70, 35},
        {"HD128_BF16_Qwen3_Bias",     8, 2, 128, 128, false, true,  true,  false, false, 0.0f,                  0.0f,  0, 80, 48},
        {"HD128_FP8_Gemma3_Cap_SWA",  8, 2, 128, 128, true,  false, true,  true,  false, 1.0f / 12.0f,         50.0f, 32, 96, 40},
        {"HD256_BF16_PartInterl_SWA", 4, 2, 256, 128, false, false, true,  false, true,  0.0f,                  0.0f, 40, 72, 28},
        {"HD256_FP8_Cap",             4, 2, 256, 256, true,  true,  false, false, false, 0.0f,                 30.0f,  0, 68, 36},
        {"HD96_BF16_GeneralFallback", 6, 2,  96,  64, false, false, true,  false, false, 0.0f,                 30.0f,  0, 70, 30},
    };

    const char* backends[] = {"auto", "cdna", "generic"};
    for (const char* be : backends) {
        if (sybila_kernel_set_backend(be) != 0) {
            std::printf("[INFO] Skipping unavailable backend '%s'\n", be);
            continue;
        }
        const char* active = sybila_kernel_active_backend();
        std::printf("=== Testing backend '%s' (active='%s') ===\n", be, active ? active : "?");
        for (const auto& c : cases) {
            run_gqa_case(c, be);
        }
        run_geglu_and_helpers_test(be);
        run_bf16_moe_test(be);
    }

    std::printf("[test_generic_gqa_gpu] PASS=%d FAIL=%d\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
