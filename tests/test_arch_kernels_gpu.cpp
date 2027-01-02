// sybila_core GPU Unit Test Suite: ALL 7 Architecture Kernel TUs (@uni-models)
// Covers:
//   1. gdp.hip    - 3-Householder GDP decode/verify (ring wrap) vs 3.30x V3 BF16-MFMA FLA prefill,
//                   -104.0f spike clamp, gated RMSNorm vs fused T<=2 o_proj
//   2. dsa.hip    - NoPE KV insert (FP8/BF16), Indexer K insert, V7 MFMA Indexer with explicit
//                   E4M3FN subnormals (1-cycle v_pk_mul_f16(..., 256.0h) fix), V5 MQA decode vs prefill
//   3. gdn.hip    - 0-spill __launch_bounds__(64,4) GDN decode vs 3.30x V3 BF16-MFMA FLA prefill,
//                   -104.0f spike clamp, gated RMSNorm sigmoid
//   4. qsa.hip    - Audit Q2 unconditional QSA K update across >2048, Audit Q6 3D M-RoPE & decode
//                   rope_delta_dev in BOTH attn & QSA indexer, Audit Q8 softmax NaN guard,
//                   NVFP4 & BF16 paged GQA decode (splits=1/4) vs prefill
//   5. ple.hip    - 128-shard FP8 PLE hash+gather (EOS reset, TP2 shards, ring wrap) &
//                   dilated causal conv (k=4, d=3) + gate + optional L1 Gemma RMSNorm
//   6. mla.hip    - r=2 compressor (1-launch decode + 2-launch race-free prefill), L20 r=1 comp,
//                   Q-RoPE+SWA insert, idx_q_rope_quant, idx_wk_norm_rope_store (decode & prefill),
//                   Audit max_end CTA-max heterogeneous ctx_lens={200,32,144,64}, TopK512/2048/dense,
//                   Audit num_splits==1 LDS WAR __syncthreads() fix vs splits=4 (2-kernel & coop)
//   7. engram.hip - TP8 local partials + finish with token_mask vs exact CPU FP32 reference
//   8. PP x TP    - Hybrid PP x TP stage-split invariants + GPU bit-exact PP=2 vs PP=1
//                   activation handoff for WideRes (9216), HC4 (8192), and mHC4 (20480)!
//
// Run on GPU 6 ONLY via:
//   flock /tmp/gpu6.lock env -u HIP_VISIBLE_DEVICES ROCR_VISIBLE_DEVICES=6 HIP_ENABLE_DEFERRED_LOADING=0 ./test_arch_kernels_gpu

#include "sybila/config.hpp"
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
#include <numeric>
#include <string>
#include <unordered_set>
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

// ============================================================================
// Exact IEEE-754 Host Helpers & Deterministic PRNG
// ============================================================================

struct Rng {
    uint64_t state;
    explicit Rng(uint64_t seed) : state(seed ? seed : 0x9E3779B97F4A7C15ULL) {}
    uint64_t next_u64() {
        uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    float uniform(float lo, float hi) {
        const double u = static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
        return static_cast<float>(lo + (hi - lo) * u);
    }
    int32_t randint(int32_t lo, int32_t hi_excl) {
        return lo + static_cast<int32_t>(next_u64() % static_cast<uint64_t>(hi_excl - lo));
    }
};

inline uint16_t f32_to_bf16_rne(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

inline float bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline float ceil_pow2_ue8m0(float raw_scale) {
    uint32_t u = 0;
    std::memcpy(&u, &raw_scale, 4);
    if (u == 0u) return 0.0f;
    uint32_t rounded = (u + 0x007FFFFFu) & 0x7F800000u;
    float out = 0.0f;
    std::memcpy(&out, &rounded, 4);
    return out;
}

inline uint8_t f32_to_fp8_e4m3fn_rne(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, 4);
    const uint32_t sign  = (u >> 24) & 0x80u;
    const uint32_t abs_u = u & 0x7FFFFFFFu;
    if (abs_u > 0x7F800000u) return static_cast<uint8_t>(sign | 0x7Fu);
    if (abs_u >= 0x43E00000u) return static_cast<uint8_t>(sign | 0x7Eu);
    if (abs_u < 0x3C800000u) {
        float abs_f = 0.0f;
        std::memcpy(&abs_f, &abs_u, 4);
        const float scaled = abs_f * 512.0f + 8388608.0f;
        uint32_t su = 0;
        std::memcpy(&su, &scaled, 4);
        const uint32_t m = su & 0x7FFFFFu;
        if (m >= 8u) return static_cast<uint8_t>(sign | 0x08u);
        return static_cast<uint8_t>(sign | m);
    }
    const uint32_t exp_m   = abs_u - 0x3C000000u;
    const uint32_t lsb     = (exp_m >> 20) & 1u;
    const uint32_t rounded = exp_m + 0x7FFFFu + lsb;
    uint32_t code          = rounded >> 20;
    if (code >= 0x7Eu) code = 0x7Eu;
    return static_cast<uint8_t>(sign | code);
}

inline float fp8_e4m3fn_to_f32(uint8_t b) {
    const uint32_t sign = (static_cast<uint32_t>(b) & 0x80u) << 24;
    const uint32_t mag  = static_cast<uint32_t>(b) & 0x7Fu;
    if (mag == 0x7Fu) {
        uint32_t u = sign | 0x7FC00000u;
        float f;
        std::memcpy(&f, &u, 4);
        return f;
    }
    if (mag < 8u) {
        const float v = static_cast<float>(mag) * (1.0f / 512.0f);
        uint32_t u = 0;
        std::memcpy(&u, &v, 4);
        u |= sign;
        float f;
        std::memcpy(&f, &u, 4);
        return f;
    }
    const uint32_t u = sign | (0x3C000000u + (mag << 20));
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline float silu_f32(float x) { return x / (1.0f + std::exp(-x)); }
inline float sigmoid_f32(float x) { return 1.0f / (1.0f + std::exp(-x)); }

struct DiffStats {
    double cos_sim  = 0.0;
    float  max_abs  = 0.0f;
    int    nonfinite = 0;
};

DiffStats compare_f32(const std::vector<float>& a, const std::vector<float>& b) {
    DiffStats s{};
    double dot = 0.0, na = 0.0, nb = 0.0;
    const size_t n = std::min(a.size(), b.size());
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
            ++s.nonfinite;
            continue;
        }
        const float d = std::fabs(a[i] - b[i]);
        if (d > s.max_abs) s.max_abs = d;
        dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        na  += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        nb  += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    s.cos_sim = (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : ((na == 0.0 && nb == 0.0) ? 1.0 : 0.0);
    return s;
}

std::vector<float> bf16_vec_to_f32(const std::vector<uint16_t>& v) {
    std::vector<float> out(v.size());
    for (size_t i = 0; i < v.size(); ++i) out[i] = bf16_to_f32(v[i]);
    return out;
}

template <typename T>
struct GpuBuf {
    T*     ptr   = nullptr;
    size_t count = 0;

    GpuBuf() = default;
    explicit GpuBuf(size_t n) : count(n) {
        if (n > 0) HIP_CHECK(hipMalloc(&ptr, n * sizeof(T)));
    }
    ~GpuBuf() {
        if (ptr) (void)hipFree(ptr);
    }
    GpuBuf(const GpuBuf&) = delete;
    GpuBuf& operator=(const GpuBuf&) = delete;

    void zero() {
        if (ptr && count > 0) HIP_CHECK(hipMemset(ptr, 0, count * sizeof(T)));
    }
    void upload(const std::vector<T>& h) {
        if (h.size() > count) {
            std::fprintf(stderr, "GpuBuf upload overflow: %zu > %zu\n", h.size(), count);
            std::exit(2);
        }
        if (!h.empty()) HIP_CHECK(hipMemcpy(ptr, h.data(), h.size() * sizeof(T), hipMemcpyHostToDevice));
    }
    std::vector<T> download(size_t n = 0) const {
        if (n == 0) n = count;
        std::vector<T> h(n);
        if (n > 0) HIP_CHECK(hipMemcpy(h.data(), ptr, n * sizeof(T), hipMemcpyDeviceToHost));
        return h;
    }
};

void build_rope_table(int max_pos, int rotary_dim, double theta, std::vector<float>& cos_sin) {
    const int half = rotary_dim / 2;
    cos_sin.resize(static_cast<size_t>(max_pos) * rotary_dim);
    for (int p = 0; p < max_pos; ++p) {
        for (int i = 0; i < half; ++i) {
            const double inv_freq = 1.0 / std::pow(theta, static_cast<double>(2 * i) / static_cast<double>(rotary_dim));
            const double ang = static_cast<double>(p) * inv_freq;
            cos_sin[static_cast<size_t>(p) * rotary_dim + i]        = static_cast<float>(std::cos(ang));
            cos_sin[static_cast<size_t>(p) * rotary_dim + half + i] = static_cast<float>(std::sin(ang));
        }
    }
}

// ============================================================================
// SUITE 1: NemoChonk GDP (gdp.hip)
// ============================================================================
void test_gdp(hipStream_t stream) {
    std::printf("[Suite 1] gdp.hip (3-Householder GDP Decode vs 3.30x V3 FLA Prefill + Fused o_proj)\n");
    Rng rng(1001);

    constexpr int HL = 6;
    constexpr int STATE_SLOTS = 12;
    constexpr int CONV_DIM = HL * 704;
    constexpr int Z_OFF    = HL * 704;
    constexpr int IN_ROWS  = HL * 772;
    constexpr int V_DIM    = HL * 64;
    constexpr int L1 = 133; // non-multiple of 64!
    constexpr int L2 = 67;  // continuation chunk!
    constexpr int L_TOT = L1 + L2;

    std::vector<uint16_t> h_qkvz(static_cast<size_t>(L_TOT) * IN_ROWS);
    for (int t = 0; t < L_TOT; ++t) {
        for (int c = 0; c < HL * 768; ++c) {
            h_qkvz[static_cast<size_t>(t) * IN_ROWS + c] = f32_to_bf16_rne(rng.uniform(-0.4f, 0.4f));
        }
        for (int h = 0; h < HL; ++h) {
            h_qkvz[static_cast<size_t>(t) * IN_ROWS + HL * 768 + h] = f32_to_bf16_rne(rng.uniform(-1.5f, 1.5f));
            for (int r = 0; r < 3; ++r) {
                h_qkvz[static_cast<size_t>(t) * IN_ROWS + HL * 769 + h * 3 + r] = f32_to_bf16_rne(rng.uniform(-1.0f, 1.0f));
            }
        }
    }
    std::vector<uint16_t> h_convw(static_cast<size_t>(CONV_DIM) * 4);
    for (auto& v : h_convw) v = f32_to_bf16_rne(rng.uniform(-0.35f, 0.35f));

    std::vector<float> h_neg_exp_A(HL), h_dt_bias(HL);
    for (int h = 0; h < HL; ++h) {
        h_neg_exp_A[h] = -rng.uniform(0.05f, 0.4f);
        h_dt_bias[h]   = rng.uniform(-0.5f, 0.5f);
    }

    GpuBuf<uint16_t> d_qkvz(h_qkvz.size()), d_convw(h_convw.size());
    GpuBuf<float>    d_A(HL), d_dt(HL);
    d_qkvz.upload(h_qkvz);
    d_convw.upload(h_convw);
    d_A.upload(h_neg_exp_A);
    d_dt.upload(h_dt_bias);

    // Reference path: step-by-step fused_conv_householder (prefill_mode=0 with ring wrap starting at slot 10!)
    constexpr int MAX_REQS = 2;
    constexpr int REQ_SLOT = 1;
    const size_t conv_pool_elems = static_cast<size_t>(MAX_REQS) * STATE_SLOTS * CONV_DIM * 3;
    const size_t ssm_pool_elems  = static_cast<size_t>(MAX_REQS) * STATE_SLOTS * HL * 64 * 128;

    GpuBuf<uint16_t> d_conv_step(conv_pool_elems), d_conv_fla(conv_pool_elems);
    GpuBuf<float>    d_ssm_step(ssm_pool_elems),   d_ssm_fla(ssm_pool_elems);
    GpuBuf<int32_t>  d_req_slots(1), d_cslot_step(MAX_REQS), d_cslot_fla(MAX_REQS);
    GpuBuf<uint16_t> d_out_step(static_cast<size_t>(L_TOT) * V_DIM);
    GpuBuf<uint16_t> d_out_fla(static_cast<size_t>(L_TOT) * V_DIM);

    d_conv_step.zero(); d_ssm_step.zero();
    d_conv_fla.zero();  d_ssm_fla.zero();
    d_req_slots.upload({REQ_SLOT});

    // Run decode step-by-step with ring wrap across state_pool_slots=12 (start at committed_slot=10)
    int32_t cur_slot = 10;
    for (int t = 0; t < L_TOT; ++t) {
        std::vector<int32_t> hc(MAX_REQS, 0);
        hc[REQ_SLOT] = cur_slot;
        d_cslot_step.upload(hc);
        sybila_gdp_fused_conv_householder(
            d_qkvz.ptr + static_cast<size_t>(t) * IN_ROWS, IN_ROWS,
            d_convw.ptr, d_A.ptr, d_dt.ptr,
            d_req_slots.ptr, nullptr, 1, 1, HL, STATE_SLOTS,
            d_conv_step.ptr, d_ssm_step.ptr, d_cslot_step.ptr,
            /*prefill_mode=*/0,
            d_out_step.ptr + static_cast<size_t>(t) * V_DIM, stream);
        cur_slot = (cur_slot + 1) % STATE_SLOTS;
    }

    // FLA V3 chunkwise prefill: chunk 1 (L1=133, mode=1 -> slot 0), chunk 2 (L2=67, mode=2, cslot=0 -> slot 1)
    const size_t scratch_b = sybila_gdp_chunkwise_scratch_bytes(L1, HL);
    GpuBuf<uint8_t> d_scratch(scratch_b);
    d_cslot_fla.zero();

    sybila_gdp_chunkwise_prefill(
        d_qkvz.ptr, IN_ROWS, d_convw.ptr, d_A.ptr, d_dt.ptr,
        REQ_SLOT, L1, HL, STATE_SLOTS,
        d_conv_fla.ptr, d_ssm_fla.ptr, d_cslot_fla.ptr,
        /*prefill_mode=*/1, d_scratch.ptr, d_out_fla.ptr, stream);

    sybila_gdp_chunkwise_prefill(
        d_qkvz.ptr + static_cast<size_t>(L1) * IN_ROWS, IN_ROWS, d_convw.ptr, d_A.ptr, d_dt.ptr,
        REQ_SLOT, L2, HL, STATE_SLOTS,
        d_conv_fla.ptr, d_ssm_fla.ptr, d_cslot_fla.ptr,
        /*prefill_mode=*/2, d_scratch.ptr, d_out_fla.ptr + static_cast<size_t>(L1) * V_DIM, stream);
    HIP_CHECK(hipStreamSynchronize(stream));

    const auto out_step_f = bf16_vec_to_f32(d_out_step.download());
    const auto out_fla_f  = bf16_vec_to_f32(d_out_fla.download());
    const auto st_out     = compare_f32(out_step_f, out_fla_f);
    CHECK(st_out.nonfinite == 0 && st_out.cos_sim > 0.999,
          "GDP V3 FLA vs step decode output: cos=%.6f max_abs=%.5f nonfin=%d",
          st_out.cos_sim, st_out.max_abs, st_out.nonfinite);

    // Compare final SSM state (step is in cur_slot, FLA chunk 2 wrote to slot 1)
    const size_t s_slot_stride = static_cast<size_t>(HL) * 64 * 128;
    const auto h_ssm_step = d_ssm_step.download();
    const auto h_ssm_fla  = d_ssm_fla.download();
    const size_t off_s_step = (static_cast<size_t>(REQ_SLOT) * STATE_SLOTS + cur_slot) * s_slot_stride;
    const size_t off_s_fla  = (static_cast<size_t>(REQ_SLOT) * STATE_SLOTS + 1)        * s_slot_stride;
    std::vector<float> ssm_a(h_ssm_step.begin() + off_s_step, h_ssm_step.begin() + off_s_step + s_slot_stride);
    std::vector<float> ssm_b(h_ssm_fla.begin()  + off_s_fla,  h_ssm_fla.begin()  + off_s_fla  + s_slot_stride);
    const auto st_ssm = compare_f32(ssm_a, ssm_b);
    CHECK(st_ssm.nonfinite == 0 && st_ssm.cos_sim > 0.999,
          "GDP V3 FLA vs step decode final SSM: cos=%.6f max_abs=%.5f nonfin=%d",
          st_ssm.cos_sim, st_ssm.max_abs, st_ssm.nonfinite);

    // Compare final Conv state bit-exact!
    const size_t c_slot_stride = static_cast<size_t>(CONV_DIM) * 3;
    const auto h_conv_step = d_conv_step.download();
    const auto h_conv_fla  = d_conv_fla.download();
    const size_t off_c_step = (static_cast<size_t>(REQ_SLOT) * STATE_SLOTS + cur_slot) * c_slot_stride;
    const size_t off_c_fla  = (static_cast<size_t>(REQ_SLOT) * STATE_SLOTS + 1)        * c_slot_stride;
    int conv_mismatch = 0;
    for (size_t i = 0; i < c_slot_stride; ++i) {
        if (h_conv_step[off_c_step + i] != h_conv_fla[off_c_fla + i]) ++conv_mismatch;
    }
    CHECK(conv_mismatch == 0, "GDP V3 FLA vs step conv state exact match: mismatches=%d", conv_mismatch);

    // Test 1b: -104.0f extreme negative decay spike (no NaN/Inf!)
    std::vector<uint16_t> h_spike = h_qkvz;
    for (int t = 10; t < 20; ++t) {
        for (int h = 0; h < HL; ++h) {
            h_spike[static_cast<size_t>(t) * IN_ROWS + HL * 768 + h] = f32_to_bf16_rne(40.0f);
        }
    }
    std::vector<float> h_big_A(HL, -12.0f);
    d_qkvz.upload(h_spike);
    d_A.upload(h_big_A);
    d_conv_fla.zero(); d_ssm_fla.zero();
    sybila_gdp_chunkwise_prefill(
        d_qkvz.ptr, IN_ROWS, d_convw.ptr, d_A.ptr, d_dt.ptr,
        REQ_SLOT, L1, HL, STATE_SLOTS,
        d_conv_fla.ptr, d_ssm_fla.ptr, d_cslot_fla.ptr,
        1, d_scratch.ptr, d_out_fla.ptr, stream);
    HIP_CHECK(hipStreamSynchronize(stream));
    const auto spike_f = bf16_vec_to_f32(d_out_fla.download(static_cast<size_t>(L1) * V_DIM));
    int spike_nan = 0;
    for (float x : spike_f) if (!std::isfinite(x)) ++spike_nan;
    CHECK(spike_nan == 0, "GDP -104.0f clamp extreme decay spike: nonfinite=%d", spike_nan);

    // Test 1c: gated_rmsnorm_silu vs fused gated_rmsnorm_oproj_fused (T=2, hidden=512)
    constexpr int T_FUSED = 2;
    constexpr int HIDDEN  = 512;
    std::vector<uint16_t> h_onorm(V_DIM), h_oproj(static_cast<size_t>(HIDDEN) * V_DIM);
    for (auto& v : h_onorm) v = f32_to_bf16_rne(rng.uniform(0.5f, 1.5f));
    for (auto& v : h_oproj) v = f32_to_bf16_rne(rng.uniform(-0.2f, 0.2f));
    GpuBuf<uint16_t> d_onorm(V_DIM), d_oproj(h_oproj.size()), d_norm_out(T_FUSED * V_DIM), d_fused_out(T_FUSED * HIDDEN);
    d_onorm.upload(h_onorm);
    d_oproj.upload(h_oproj);
    d_qkvz.upload(h_qkvz);
    sybila_gdp_gated_rmsnorm_silu(
        d_out_step.ptr, d_qkvz.ptr, IN_ROWS, Z_OFF, d_onorm.ptr,
        d_norm_out.ptr, T_FUSED, HL, 1e-5f, stream);
    sybila_gdp_gated_rmsnorm_oproj_fused(
        d_out_step.ptr, d_qkvz.ptr, IN_ROWS, Z_OFF, d_onorm.ptr, d_oproj.ptr,
        d_fused_out.ptr, T_FUSED, HL, HIDDEN, 1e-5f, stream);
    HIP_CHECK(hipStreamSynchronize(stream));

    const auto h_norm_out  = bf16_vec_to_f32(d_norm_out.download());
    const auto h_fused_out = bf16_vec_to_f32(d_fused_out.download());
    std::vector<float> ref_oproj(T_FUSED * HIDDEN, 0.0f);
    for (int t = 0; t < T_FUSED; ++t) {
        for (int n = 0; n < HIDDEN; ++n) {
            float acc = 0.0f;
            for (int k = 0; k < V_DIM; ++k) {
                acc += h_norm_out[t * V_DIM + k] * bf16_to_f32(h_oproj[n * V_DIM + k]);
            }
            ref_oproj[t * HIDDEN + n] = acc;
        }
    }
    const auto st_fus = compare_f32(h_fused_out, ref_oproj);
    CHECK(st_fus.nonfinite == 0 && st_fus.cos_sim > 0.9999 && st_fus.max_abs < 0.05f,
          "GDP gated_rmsnorm_oproj_fused T=2: cos=%.6f max_abs=%.5f", st_fus.cos_sim, st_fus.max_abs);
}

// ============================================================================
// SUITE 2: NemoChonk DSA (dsa.hip)
// ============================================================================
void test_dsa(hipStream_t stream) {
    std::printf("[Suite 2] dsa.hip (V7 MFMA Indexer w/ Subnormal Fix + V5 Paged MQA Decode vs Prefill)\n");
    Rng rng(2002);

    constexpr int KV_BS     = sybila::kKvBlockSize; // 64
    constexpr int SEQ_LEN   = 2304;                 // > 2048 so V7 radix path runs!
    constexpr int NUM_BLKS  = (SEQ_LEN + KV_BS - 1) / KV_BS;
    constexpr int Q_HEADS   = 4;
    constexpr int QKV_ROWS  = (Q_HEADS + 2) * 256;
    constexpr int IDX_STR   = 128 + 4;

    // Non-trivial block table permutation
    std::vector<int32_t> h_bt(NUM_BLKS);
    for (int b = 0; b < NUM_BLKS; ++b) h_bt[b] = NUM_BLKS - 1 - b;

    std::vector<int64_t> h_slots(SEQ_LEN);
    std::vector<int64_t> h_pos(SEQ_LEN);
    std::vector<int32_t> h_tok_req(SEQ_LEN, 0);
    for (int t = 0; t < SEQ_LEN; ++t) {
        h_pos[t]   = t;
        h_slots[t] = static_cast<int64_t>(h_bt[t / KV_BS]) * KV_BS + (t % KV_BS);
    }

    // Build QKV and Indexer WK/weights; inject explicit subnormal E4M3FN keys!
    std::vector<uint16_t> h_qkv(static_cast<size_t>(SEQ_LEN) * QKV_ROWS);
    std::vector<uint16_t> h_wk(static_cast<size_t>(SEQ_LEN) * IDX_STR);
    std::vector<uint16_t> h_qidx(static_cast<size_t>(SEQ_LEN) * 512);
    for (auto& v : h_qkv)  v = f32_to_bf16_rne(rng.uniform(-0.8f, 0.8f));
    for (auto& v : h_wk)   v = f32_to_bf16_rne(rng.uniform(-0.5f, 0.5f));
    for (auto& v : h_qidx) v = f32_to_bf16_rne(rng.uniform(-0.5f, 0.5f));

    // For tokens 0..63, make dim 0 = +100 and dim 1 = -100 (zero mean, std=12.5 => normalized ±8.0,
    // scale=1/32=0.03125) and dims 2..127 = ±2e-3 (normalized ±1.6e-4 => /scale = ±0.00512 => E4M3FN 0x03 subnormal!)
    for (int t = 0; t < 64; ++t) {
        h_wk[static_cast<size_t>(t) * IDX_STR + 0] = f32_to_bf16_rne(100.0f);
        h_wk[static_cast<size_t>(t) * IDX_STR + 1] = f32_to_bf16_rne(-100.0f);
        for (int d = 2; d < 128; ++d) {
            h_wk[static_cast<size_t>(t) * IDX_STR + d] = f32_to_bf16_rne(2.0e-3f * ((d & 1) ? 1.0f : -1.0f));
        }
    }
    // Make last token query nonzero ONLY on subnormal dims 2..127 so score comes 100% from subnormals!
    const int qtok = SEQ_LEN - 1;
    for (int h = 0; h < 4; ++h) {
        h_wk[static_cast<size_t>(qtok) * IDX_STR + 128 + h] = f32_to_bf16_rne(1.0f);
        h_qidx[static_cast<size_t>(qtok) * 512 + h * 128 + 0] = f32_to_bf16_rne(0.0f);
        h_qidx[static_cast<size_t>(qtok) * 512 + h * 128 + 1] = f32_to_bf16_rne(0.0f);
        for (int d = 2; d < 128; ++d) {
            h_qidx[static_cast<size_t>(qtok) * 512 + h * 128 + d] = f32_to_bf16_rne((d & 1) ? 1.0f : -1.0f);
        }
    }

    std::vector<uint16_t> h_knw(128, f32_to_bf16_rne(1.0f));
    std::vector<uint16_t> h_knb(128, f32_to_bf16_rne(0.0f));

    GpuBuf<uint16_t> d_qkv(h_qkv.size()), d_wk(h_wk.size()), d_qidx(h_qidx.size());
    GpuBuf<uint16_t> d_knw(128), d_knb(128), d_q_out(static_cast<size_t>(SEQ_LEN) * Q_HEADS * 256);
    GpuBuf<int64_t>  d_slots(SEQ_LEN), d_pos(SEQ_LEN);
    GpuBuf<int32_t>  d_bt(NUM_BLKS), d_tok_req(SEQ_LEN);
    GpuBuf<uint8_t>  d_kv_fp8(static_cast<size_t>(NUM_BLKS) * KV_BS * 528);
    GpuBuf<uint8_t>  d_kv_bf16(static_cast<size_t>(NUM_BLKS) * KV_BS * 1024);
    GpuBuf<uint8_t>  d_idx_k(static_cast<size_t>(NUM_BLKS) * KV_BS * 132);
    GpuBuf<uint8_t>  d_idx_scratch(32ULL * 1024 * 1024);
    GpuBuf<int32_t>  d_topk(2048);

    d_qkv.upload(h_qkv); d_wk.upload(h_wk); d_qidx.upload(h_qidx);
    d_knw.upload(h_knw); d_knb.upload(h_knb);
    d_slots.upload(h_slots); d_pos.upload(h_pos);
    d_bt.upload(h_bt); d_tok_req.upload(h_tok_req);
    d_kv_fp8.zero(); d_kv_bf16.zero(); d_idx_k.zero(); d_idx_scratch.zero();

    // Insert KV (both FP8 and BF16) + Indexer K (FP8)
    sybila_dsa_kv_insert(d_qkv.ptr, QKV_ROWS, d_slots.ptr, d_kv_fp8.ptr,  d_q_out.ptr, SEQ_LEN, Q_HEADS, 1, stream);
    sybila_dsa_kv_insert(d_qkv.ptr, QKV_ROWS, d_slots.ptr, d_kv_bf16.ptr, d_q_out.ptr, SEQ_LEN, Q_HEADS, 0, stream);
    sybila_dsa_indexer_k_insert(d_wk.ptr, IDX_STR, d_knw.ptr, d_knb.ptr, d_slots.ptr, d_idx_k.ptr, SEQ_LEN, 1e-6f, 1, stream);

    // Run V7 MFMA Indexer TopK-2048 for qtok
    sybila_dsa_indexer_select_topk(
        d_qidx.ptr + static_cast<size_t>(qtok) * 512,
        d_wk.ptr   + static_cast<size_t>(qtok) * IDX_STR, IDX_STR,
        d_pos.ptr  + qtok,
        d_tok_req.ptr + qtok,
        d_bt.ptr, NUM_BLKS,
        d_idx_k.ptr, d_topk.ptr, d_idx_scratch.ptr,
        /*num_tokens=*/1, /*idx_fp8=*/1, stream);
    HIP_CHECK(hipStreamSynchronize(stream));

    // Verify cached FP8 indexer K actually contains E4M3FN subnormals (0x01..0x07) & check CPU exact recall!
    const auto h_idx_k = d_idx_k.download();
    int subnormal_bytes = 0;
    for (int t = 0; t < 64; ++t) {
        const size_t base = static_cast<size_t>(h_slots[t]) * 132;
        for (int d = 0; d < 128; ++d) {
            const uint8_t mag = h_idx_k[base + d] & 0x7Fu;
            if (mag >= 1u && mag <= 7u) ++subnormal_bytes;
        }
    }
    CHECK(subnormal_bytes > 0, "DSA subnormal test precondition: subnormal_bytes=%d", subnormal_bytes);

    // Exact CPU reference score for qtok over all SEQ_LEN cached FP8 K rows
    float q_fp8[4][128], w_eff[4];
    constexpr float kIdxWScale = 0.04419417382415922f;
    for (int h = 0; h < 4; ++h) {
        float amax = 1e-10f;
        for (int d = 0; d < 128; ++d) {
            amax = std::max(amax, std::fabs(bf16_to_f32(h_qidx[static_cast<size_t>(qtok) * 512 + h * 128 + d])));
        }
        const float qsc = ceil_pow2_ue8m0(amax / 448.0f);
        for (int d = 0; d < 128; ++d) {
            const float x = bf16_to_f32(h_qidx[static_cast<size_t>(qtok) * 512 + h * 128 + d]);
            q_fp8[h][d] = fp8_e4m3fn_to_f32(f32_to_fp8_e4m3fn_rne(std::clamp(x / qsc, -448.0f, 448.0f)));
        }
        w_eff[h] = bf16_to_f32(h_wk[static_cast<size_t>(qtok) * IDX_STR + 128 + h]) * qsc * kIdxWScale;
    }
    std::vector<std::pair<float, int32_t>> cpu_scores(SEQ_LEN);
    for (int t = 0; t < SEQ_LEN; ++t) {
        const uint8_t* kr = h_idx_k.data() + static_cast<size_t>(h_slots[t]) * 132;
        float ksc = 0.0f;
        std::memcpy(&ksc, kr + 128, 4);
        float tot = 0.0f;
        for (int h = 0; h < 4; ++h) {
            float dot = 0.0f;
            for (int d = 0; d < 128; ++d) dot += q_fp8[h][d] * fp8_e4m3fn_to_f32(kr[d]);
            tot += w_eff[h] * std::max(0.0f, dot * ksc);
        }
        cpu_scores[t] = {tot, t};
    }
    std::sort(cpu_scores.begin(), cpu_scores.end(), [](auto& a, auto& b) {
        return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
    });
    std::unordered_set<int32_t> ref_top;
    for (int i = 0; i < 2048; ++i) ref_top.insert(cpu_scores[i].second);

    const auto gpu_topk = d_topk.download();
    int valid_cnt = 0, overlap = 0;
    std::unordered_set<int32_t> seen;
    for (int32_t idx : gpu_topk) {
        if (idx >= 0 && idx < SEQ_LEN && seen.insert(idx).second) {
            ++valid_cnt;
            if (ref_top.count(idx)) ++overlap;
        }
    }
    CHECK(valid_cnt == 2048 && overlap >= 2044,
          "DSA V7 MFMA Indexer subnormal-exact top-2048: valid=%d overlap=%d/2048", valid_cnt, overlap);

    // Test 2b: V5 Paged MQA Decode (splits=1 & splits=8, FP8 & BF16, sparse & dense) vs Prefill vs CPU
    constexpr int SPLITS = 8;
    GpuBuf<float>    d_sm(SPLITS * Q_HEADS), d_sl(SPLITS * Q_HEADS), d_so(SPLITS * Q_HEADS * 256);
    GpuBuf<uint16_t> d_o_dec1(Q_HEADS * 256), d_o_dec8(Q_HEADS * 256), d_o_pf(Q_HEADS * 256);

    for (int kv_fp8 = 0; kv_fp8 <= 1; ++kv_fp8) {
        const void* kvp = kv_fp8 ? static_cast<const void*>(d_kv_fp8.ptr) : static_cast<const void*>(d_kv_bf16.ptr);
        const uint16_t* qp = d_q_out.ptr + static_cast<size_t>(qtok) * Q_HEADS * 256;
        sybila_dsa_paged_mqa_decode(
            qp, kvp, d_bt.ptr, NUM_BLKS, d_tok_req.ptr + qtok, d_pos.ptr + qtok,
            d_topk.ptr, 2048, d_sm.ptr, d_sl.ptr, d_so.ptr, d_o_dec1.ptr,
            1, Q_HEADS, 1, kv_fp8, stream);
        sybila_dsa_paged_mqa_decode(
            qp, kvp, d_bt.ptr, NUM_BLKS, d_tok_req.ptr + qtok, d_pos.ptr + qtok,
            d_topk.ptr, 2048, d_sm.ptr, d_sl.ptr, d_so.ptr, d_o_dec8.ptr,
            1, Q_HEADS, SPLITS, kv_fp8, stream);
        sybila_dsa_paged_mqa_prefill(
            qp, kvp, d_bt.ptr, NUM_BLKS, d_tok_req.ptr + qtok, d_pos.ptr + qtok,
            d_topk.ptr, 2048, d_o_pf.ptr, 1, Q_HEADS, kv_fp8, stream);
        HIP_CHECK(hipStreamSynchronize(stream));

        const auto o1 = bf16_vec_to_f32(d_o_dec1.download());
        const auto o8 = bf16_vec_to_f32(d_o_dec8.download());
        const auto op = bf16_vec_to_f32(d_o_pf.download());
        const auto s18 = compare_f32(o1, o8);
        const auto s1p = compare_f32(o1, op);
        CHECK(s18.nonfinite == 0 && s18.cos_sim > 0.9999 && s18.max_abs < 0.02f,
              "DSA MQA decode sp=1 vs sp=8 (fp8=%d): cos=%.6f max_abs=%.5f", kv_fp8, s18.cos_sim, s18.max_abs);
        CHECK(s1p.nonfinite == 0 && s1p.cos_sim > 0.9995 && s1p.max_abs < 0.05f,
              "DSA MQA decode vs prefill (fp8=%d): cos=%.6f max_abs=%.5f", kv_fp8, s1p.cos_sim, s1p.max_abs);
    }
}

// ============================================================================
// SUITE 3: Qwen4 GDN (gdn.hip)
// ============================================================================
void test_gdn(hipStream_t stream) {
    std::printf("[Suite 3] gdn.hip (0-Spill GDN Decode vs 3.30x V3 FLA Prefill + Gated RMSNorm Sigmoid)\n");
    Rng rng(3003);

    constexpr int KH = 4;
    constexpr int VH = 8;
    constexpr int KD = KH * 128;
    constexpr int VD = VH * 128;
    constexpr int CONV_DIM = 2 * KD + VD;
    constexpr int Z_OFF    = CONV_DIM;
    constexpr int IN_ROWS  = 2 * KD + 2 * VD + 2 * VH;
    constexpr int STATE_SLOTS = 12;
    constexpr int L1 = 133;
    constexpr int L2 = 67;
    constexpr int L_TOT = L1 + L2;

    std::vector<uint16_t> h_qkvz(static_cast<size_t>(L_TOT) * IN_ROWS);
    for (int t = 0; t < L_TOT; ++t) {
        for (int c = 0; c < 2 * KD + 2 * VD; ++c) {
            h_qkvz[static_cast<size_t>(t) * IN_ROWS + c] = f32_to_bf16_rne(rng.uniform(-0.4f, 0.4f));
        }
        for (int h = 0; h < 2 * VH; ++h) {
            h_qkvz[static_cast<size_t>(t) * IN_ROWS + 2 * KD + 2 * VD + h] = f32_to_bf16_rne(rng.uniform(-1.5f, 1.5f));
        }
    }
    std::vector<uint16_t> h_convw(static_cast<size_t>(CONV_DIM) * 4);
    for (auto& v : h_convw) v = f32_to_bf16_rne(rng.uniform(-0.35f, 0.35f));

    std::vector<float> h_A(VH), h_dt(VH);
    for (int h = 0; h < VH; ++h) {
        h_A[h]  = -rng.uniform(0.05f, 0.4f);
        h_dt[h] = rng.uniform(-0.5f, 0.5f);
    }

    GpuBuf<uint16_t> d_qkvz(h_qkvz.size()), d_convw(h_convw.size());
    GpuBuf<float>    d_A(VH), d_dt(VH);
    d_qkvz.upload(h_qkvz); d_convw.upload(h_convw); d_A.upload(h_A); d_dt.upload(h_dt);

    constexpr int MAX_REQS = 2;
    constexpr int REQ_SLOT = 1;
    const size_t conv_pool_elems = static_cast<size_t>(MAX_REQS) * STATE_SLOTS * CONV_DIM * 3;
    const size_t ssm_pool_elems  = static_cast<size_t>(MAX_REQS) * STATE_SLOTS * VH * 128 * 128;

    GpuBuf<uint16_t> d_conv_step(conv_pool_elems), d_conv_fla(conv_pool_elems);
    GpuBuf<float>    d_ssm_step(ssm_pool_elems),   d_ssm_fla(ssm_pool_elems);
    GpuBuf<int32_t>  d_req_slots(1), d_cslot_step(MAX_REQS), d_cslot_fla(MAX_REQS);
    GpuBuf<uint16_t> d_out_step(static_cast<size_t>(L_TOT) * VD);
    GpuBuf<uint16_t> d_out_fla(static_cast<size_t>(L_TOT) * VD);

    d_conv_step.zero(); d_ssm_step.zero();
    d_conv_fla.zero();  d_ssm_fla.zero();
    d_req_slots.upload({REQ_SLOT});

    int32_t cur_slot = 11; // wrap immediately on step 0!
    for (int t = 0; t < L_TOT; ++t) {
        std::vector<int32_t> hc(MAX_REQS, 0);
        hc[REQ_SLOT] = cur_slot;
        d_cslot_step.upload(hc);
        sybila_gdn_fused_conv_delta(
            d_qkvz.ptr + static_cast<size_t>(t) * IN_ROWS, IN_ROWS,
            d_convw.ptr, d_A.ptr, d_dt.ptr,
            d_req_slots.ptr, nullptr, 1, 1, KH, VH, STATE_SLOTS,
            d_conv_step.ptr, d_ssm_step.ptr, d_cslot_step.ptr,
            0, d_out_step.ptr + static_cast<size_t>(t) * VD, stream);
        cur_slot = (cur_slot + 1) % STATE_SLOTS;
    }

    const size_t scratch_b = sybila_gdn_chunkwise_scratch_bytes(L1, VH);
    GpuBuf<uint8_t> d_scratch(scratch_b);
    d_cslot_fla.zero();

    sybila_gdn_chunkwise_prefill(
        d_qkvz.ptr, IN_ROWS, d_convw.ptr, d_A.ptr, d_dt.ptr,
        REQ_SLOT, L1, KH, VH, STATE_SLOTS,
        d_conv_fla.ptr, d_ssm_fla.ptr, d_cslot_fla.ptr,
        1, d_scratch.ptr, d_out_fla.ptr, stream);

    sybila_gdn_chunkwise_prefill(
        d_qkvz.ptr + static_cast<size_t>(L1) * IN_ROWS, IN_ROWS, d_convw.ptr, d_A.ptr, d_dt.ptr,
        REQ_SLOT, L2, KH, VH, STATE_SLOTS,
        d_conv_fla.ptr, d_ssm_fla.ptr, d_cslot_fla.ptr,
        2, d_scratch.ptr, d_out_fla.ptr + static_cast<size_t>(L1) * VD, stream);
    HIP_CHECK(hipStreamSynchronize(stream));

    const auto out_step_f = bf16_vec_to_f32(d_out_step.download());
    const auto out_fla_f  = bf16_vec_to_f32(d_out_fla.download());
    const auto st_out     = compare_f32(out_step_f, out_fla_f);
    CHECK(st_out.nonfinite == 0 && st_out.cos_sim > 0.999,
          "GDN V3 FLA vs step decode output: cos=%.6f max_abs=%.5f nonfin=%d",
          st_out.cos_sim, st_out.max_abs, st_out.nonfinite);

    const size_t s_slot_stride = static_cast<size_t>(VH) * 128 * 128;
    const auto h_ssm_step = d_ssm_step.download();
    const auto h_ssm_fla  = d_ssm_fla.download();
    const size_t off_s_step = (static_cast<size_t>(REQ_SLOT) * STATE_SLOTS + cur_slot) * s_slot_stride;
    const size_t off_s_fla  = (static_cast<size_t>(REQ_SLOT) * STATE_SLOTS + 1)        * s_slot_stride;
    std::vector<float> ssm_a(h_ssm_step.begin() + off_s_step, h_ssm_step.begin() + off_s_step + s_slot_stride);
    std::vector<float> ssm_b(h_ssm_fla.begin()  + off_s_fla,  h_ssm_fla.begin()  + off_s_fla  + s_slot_stride);
    const auto st_ssm = compare_f32(ssm_a, ssm_b);
    CHECK(st_ssm.nonfinite == 0 && st_ssm.cos_sim > 0.999,
          "GDN V3 FLA vs step decode final SSM: cos=%.6f max_abs=%.5f", st_ssm.cos_sim, st_ssm.max_abs);

    // Gated RMSNorm Sigmoid check vs CPU reference
    constexpr int T_NORM = 4;
    std::vector<uint16_t> h_nw(128);
    for (auto& v : h_nw) v = f32_to_bf16_rne(rng.uniform(0.5f, 1.5f));
    GpuBuf<uint16_t> d_nw(128), d_gn_out(T_NORM * VD);
    d_nw.upload(h_nw);
    sybila_gdn_gated_rmsnorm_sigmoid(
        d_out_step.ptr, d_qkvz.ptr, IN_ROWS, Z_OFF, d_nw.ptr, d_gn_out.ptr, T_NORM, VH, 1e-6f, stream);
    HIP_CHECK(hipStreamSynchronize(stream));
    const auto gpu_gn = bf16_vec_to_f32(d_gn_out.download());

    std::vector<float> cpu_gn(T_NORM * VD);
    for (int t = 0; t < T_NORM; ++t) {
        for (int h = 0; h < VH; ++h) {
            float sq = 0.0f;
            for (int d = 0; d < 128; ++d) {
                const float x = out_step_f[t * VD + h * 128 + d];
                sq += x * x;
            }
            const float inv = 1.0f / std::sqrt(sq / 128.0f + 1e-6f);
            for (int d = 0; d < 128; ++d) {
                const float x = out_step_f[t * VD + h * 128 + d];
                const float w = bf16_to_f32(h_nw[d]);
                const float z = bf16_to_f32(h_qkvz[t * IN_ROWS + Z_OFF + h * 128 + d]);
                const float xn = bf16_to_f32(f32_to_bf16_rne(x * inv));
                cpu_gn[t * VD + h * 128 + d] = (xn * w) * sigmoid_f32(z);
            }
        }
    }
    const auto st_gn = compare_f32(gpu_gn, cpu_gn);
    CHECK(st_gn.nonfinite == 0 && st_gn.cos_sim > 0.9999 && st_gn.max_abs < 0.03f,
          "GDN gated_rmsnorm_sigmoid: cos=%.6f max_abs=%.5f", st_gn.cos_sim, st_gn.max_abs);
}

// ============================================================================
// SUITE 4: Qwen4 QSA + Full Attention (qsa.hip) — Audit Q2, Q6, Q8!
// ============================================================================
void test_qsa(hipStream_t stream) {
    std::printf("[Suite 4] qsa.hip (Audit Q2 Uncond K-Update + Q6 3D M-RoPE/rope_delta + Q8 NaN Guard)\n");
    Rng rng(4004);

    constexpr int KV_BS     = sybila::kKvBlockSize; // 64
    constexpr int SEQ_LEN   = 2120;                 // > 2048 so sparse QSA selection runs!
    constexpr int NUM_BLKS  = (SEQ_LEN + KV_BS - 1) / KV_BS;
    constexpr int QH        = 8;
    constexpr int KVH       = 2;
    constexpr int QKV_ROWS  = QH * 512 + 2 * KVH * 256;
    constexpr int MAX_POS   = 4096;

    std::vector<float> h_cos_sin;
    build_rope_table(MAX_POS, 64, 1000000.0, h_cos_sin);

    std::vector<int32_t> h_bt(NUM_BLKS);
    for (int b = 0; b < NUM_BLKS; ++b) h_bt[b] = NUM_BLKS - 1 - b;

    std::vector<int64_t> h_pos(SEQ_LEN), h_slots(SEQ_LEN), h_mrope(SEQ_LEN * 3);
    std::vector<int32_t> h_tok_req(SEQ_LEN, 0);
    for (int t = 0; t < SEQ_LEN; ++t) {
        h_pos[t]   = t;
        h_slots[t] = static_cast<int64_t>(h_bt[t / KV_BS]) * KV_BS + (t % KV_BS);
        // Non-trivial 3D M-RoPE coordinates (T, H, W) for prefill!
        h_mrope[t * 3 + 0] = t;
        h_mrope[t * 3 + 1] = (t / 4) + 5;
        h_mrope[t * 3 + 2] = (t % 16) + 11;
    }

    std::vector<uint16_t> h_qkv(static_cast<size_t>(SEQ_LEN) * QKV_ROWS);
    std::vector<uint16_t> h_qsa_qk(static_cast<size_t>(SEQ_LEN) * 640);
    std::vector<uint16_t> h_qn(256), h_kn(256), h_idx_qn(128), h_idx_kn(128);
    for (auto& v : h_qkv)    v = f32_to_bf16_rne(rng.uniform(-0.6f, 0.6f));
    for (auto& v : h_qsa_qk) v = f32_to_bf16_rne(rng.uniform(-0.6f, 0.6f));
    for (auto& v : h_qn)     v = f32_to_bf16_rne(rng.uniform(-0.1f, 0.3f));
    for (auto& v : h_kn)     v = f32_to_bf16_rne(rng.uniform(-0.1f, 0.3f));
    for (auto& v : h_idx_qn) v = f32_to_bf16_rne(rng.uniform(-0.1f, 0.3f));
    for (auto& v : h_idx_kn) v = f32_to_bf16_rne(rng.uniform(-0.1f, 0.3f));

    GpuBuf<float>    d_cos_sin(h_cos_sin.size());
    GpuBuf<uint16_t> d_qkv(h_qkv.size()), d_qsa_qk(h_qsa_qk.size());
    GpuBuf<uint16_t> d_qn(256), d_kn(256), d_idx_qn(128), d_idx_kn(128);
    GpuBuf<int64_t>  d_pos(SEQ_LEN), d_slots(SEQ_LEN), d_mrope(h_mrope.size()), d_delta(1);
    GpuBuf<int32_t>  d_bt(NUM_BLKS), d_tok_req(SEQ_LEN);
    GpuBuf<uint8_t>  d_k_nvfp4(static_cast<size_t>(NUM_BLKS) * KVH * KV_BS * 144);
    GpuBuf<uint8_t>  d_v_nvfp4(static_cast<size_t>(NUM_BLKS) * KVH * KV_BS * 144);
    GpuBuf<uint16_t> d_k_bf16(static_cast<size_t>(NUM_BLKS) * KVH * KV_BS * 256);
    GpuBuf<uint16_t> d_v_bf16(static_cast<size_t>(NUM_BLKS) * KVH * KV_BS * 256);
    GpuBuf<uint16_t> d_q_out(static_cast<size_t>(SEQ_LEN) * QH * 256);
    GpuBuf<uint16_t> d_g_out(static_cast<size_t>(SEQ_LEN) * QH * 256);
    GpuBuf<uint16_t> d_k_raw(16 * 128);
    GpuBuf<uint16_t> d_k_comp(static_cast<size_t>(NUM_BLKS) * 16 * 128);
    GpuBuf<int32_t>  d_topk_d0(2051), d_topk_d17(2051);
    GpuBuf<float>    d_qsa_scratch(32 * 512 * 2);

    d_cos_sin.upload(h_cos_sin); d_qkv.upload(h_qkv); d_qsa_qk.upload(h_qsa_qk);
    d_qn.upload(h_qn); d_kn.upload(h_kn); d_idx_qn.upload(h_idx_qn); d_idx_kn.upload(h_idx_kn);
    d_pos.upload(h_pos); d_slots.upload(h_slots); d_mrope.upload(h_mrope);
    d_bt.upload(h_bt); d_tok_req.upload(h_tok_req);
    d_k_nvfp4.zero(); d_v_nvfp4.zero(); d_k_bf16.zero(); d_v_bf16.zero();
    d_k_raw.zero(); d_k_comp.zero();

    // Prefill first 2100 tokens with 3D M-RoPE, then decode last 20 tokens one-by-one with rope_delta=+17!
    constexpr int PF_LEN = 2100;
    d_delta.upload({17LL});

    sybila_qsa_qkv_norm_rope_kv_insert(
        d_qkv.ptr, QKV_ROWS, d_qn.ptr, d_kn.ptr, d_cos_sin.ptr,
        d_pos.ptr, d_mrope.ptr, nullptr, d_slots.ptr,
        d_k_bf16.ptr, d_v_bf16.ptr, d_q_out.ptr, d_g_out.ptr,
        PF_LEN, QH, KVH, 0, stream);
    sybila_qsa_qkv_norm_rope_kv_insert(
        d_qkv.ptr, QKV_ROWS, d_qn.ptr, d_kn.ptr, d_cos_sin.ptr,
        d_pos.ptr, d_mrope.ptr, nullptr, d_slots.ptr,
        d_k_nvfp4.ptr, d_v_nvfp4.ptr, d_q_out.ptr, d_g_out.ptr,
        PF_LEN, QH, KVH, 1, stream);

    sybila_qsa_paged_update(
        d_qsa_qk.ptr, d_idx_kn.ptr, d_cos_sin.ptr,
        d_pos.ptr, d_mrope.ptr, nullptr,
        d_tok_req.ptr, d_bt.ptr, NUM_BLKS,
        d_k_raw.ptr, d_k_comp.ptr, PF_LEN, stream);

    for (int t = PF_LEN; t < SEQ_LEN; ++t) {
        sybila_qsa_qkv_norm_rope_kv_insert(
            d_qkv.ptr + static_cast<size_t>(t) * QKV_ROWS, QKV_ROWS, d_qn.ptr, d_kn.ptr, d_cos_sin.ptr,
            d_pos.ptr + t, nullptr, d_delta.ptr, d_slots.ptr + t,
            d_k_bf16.ptr, d_v_bf16.ptr,
            d_q_out.ptr + static_cast<size_t>(t) * QH * 256,
            d_g_out.ptr + static_cast<size_t>(t) * QH * 256,
            1, QH, KVH, 0, stream);
        sybila_qsa_qkv_norm_rope_kv_insert(
            d_qkv.ptr + static_cast<size_t>(t) * QKV_ROWS, QKV_ROWS, d_qn.ptr, d_kn.ptr, d_cos_sin.ptr,
            d_pos.ptr + t, nullptr, d_delta.ptr, d_slots.ptr + t,
            d_k_nvfp4.ptr, d_v_nvfp4.ptr,
            d_q_out.ptr + static_cast<size_t>(t) * QH * 256,
            d_g_out.ptr + static_cast<size_t>(t) * QH * 256,
            1, QH, KVH, 1, stream);
        // Audit Q2 + Q6: unconditional update with rope_delta_dev
        sybila_qsa_paged_update(
            d_qsa_qk.ptr + static_cast<size_t>(t) * 640, d_idx_kn.ptr, d_cos_sin.ptr,
            d_pos.ptr + t, nullptr, d_delta.ptr,
            d_tok_req.ptr + t, d_bt.ptr, NUM_BLKS,
            d_k_raw.ptr, d_k_comp.ptr, 1, stream);
    }

    const int qtok = SEQ_LEN - 1; // pos = 2119
    sybila_qsa_paged_select_decode(
        d_qsa_qk.ptr + static_cast<size_t>(qtok) * 640, d_idx_qn.ptr, d_cos_sin.ptr,
        d_pos.ptr + qtok, nullptr, d_delta.ptr,
        d_tok_req.ptr + qtok, d_bt.ptr, NUM_BLKS,
        d_k_comp.ptr, d_topk_d17.ptr, d_qsa_scratch.ptr, 1, stream);
    sybila_qsa_paged_select_decode(
        d_qsa_qk.ptr + static_cast<size_t>(qtok) * 640, d_idx_qn.ptr, d_cos_sin.ptr,
        d_pos.ptr + qtok, nullptr, nullptr,
        d_tok_req.ptr + qtok, d_bt.ptr, NUM_BLKS,
        d_k_comp.ptr, d_topk_d0.ptr, d_qsa_scratch.ptr, 1, stream);
    HIP_CHECK(hipStreamSynchronize(stream));

    const auto topk17 = d_topk_d17.download();
    const auto topk0  = d_topk_d0.download();
    int valid17 = 0, diff_delta = 0;
    for (int i = 0; i < 2051; ++i) {
        if (topk17[i] >= 0 && topk17[i] <= qtok) ++valid17;
        if (topk17[i] != topk0[i]) ++diff_delta;
    }
    CHECK(valid17 >= 2048, "QSA paged_select_decode valid indices: %d/2051", valid17);
    CHECK(diff_delta > 0, "QSA Audit Q6 rope_delta_dev plumbed into indexer Q-RoPE: diff=%d", diff_delta);

    // Per-token rope_delta_dev[tok] verification (2-token batch with distinct deltas {17, 0}):
    // Token 0 MUST match single-token delta=17 bit-for-bit, Token 1 MUST match single-token delta=0 bit-for-bit!
    {
        GpuBuf<int64_t>  d_pos2(2), d_delta2(2), d_slots2(2);
        GpuBuf<int32_t>  d_treq2(2);
        GpuBuf<uint16_t> d_qkv2(2 * QKV_ROWS), d_qsa_qk2(2 * 640);
        GpuBuf<uint16_t> d_q_bat(2 * QH * 256), d_g_bat(2 * QH * 256);
        GpuBuf<uint16_t> d_q_ref17(QH * 256), d_q_ref0(QH * 256), d_g_tmp(QH * 256);
        GpuBuf<int32_t>  d_topk_bat(2 * 2051);
        const int64_t qpos = h_pos[static_cast<size_t>(qtok)];
        d_pos2.upload({qpos, qpos});
        d_delta2.upload({17LL, 0LL});
        d_slots2.upload({-1LL, -1LL}); // skip KV write; verify Q-RoPE directly!
        d_treq2.upload({0, 0});
        std::vector<uint16_t> h_qkv2(2 * QKV_ROWS);
        std::memcpy(h_qkv2.data(), h_qkv.data() + static_cast<size_t>(qtok) * QKV_ROWS, QKV_ROWS * 2);
        std::memcpy(h_qkv2.data() + QKV_ROWS, h_qkv.data() + static_cast<size_t>(qtok) * QKV_ROWS, QKV_ROWS * 2);
        d_qkv2.upload(h_qkv2);
        std::vector<uint16_t> h_qk2(2 * 640);
        std::memcpy(h_qk2.data(), h_qsa_qk.data() + static_cast<size_t>(qtok) * 640, 640 * 2);
        std::memcpy(h_qk2.data() + 640, h_qsa_qk.data() + static_cast<size_t>(qtok) * 640, 640 * 2);
        d_qsa_qk2.upload(h_qk2);

        sybila_qsa_qkv_norm_rope_kv_insert(
            d_qkv2.ptr, QKV_ROWS, d_qn.ptr, d_kn.ptr, d_cos_sin.ptr,
            d_pos2.ptr, nullptr, d_delta2.ptr, d_slots2.ptr,
            d_k_bf16.ptr, d_v_bf16.ptr, d_q_bat.ptr, d_g_bat.ptr,
            2, QH, KVH, 0, stream);
        sybila_qsa_qkv_norm_rope_kv_insert(
            d_qkv2.ptr, QKV_ROWS, d_qn.ptr, d_kn.ptr, d_cos_sin.ptr,
            d_pos2.ptr, nullptr, d_delta.ptr, d_slots2.ptr,
            d_k_bf16.ptr, d_v_bf16.ptr, d_q_ref17.ptr, d_g_tmp.ptr,
            1, QH, KVH, 0, stream);
        sybila_qsa_qkv_norm_rope_kv_insert(
            d_qkv2.ptr, QKV_ROWS, d_qn.ptr, d_kn.ptr, d_cos_sin.ptr,
            d_pos2.ptr, nullptr, nullptr, d_slots2.ptr,
            d_k_bf16.ptr, d_v_bf16.ptr, d_q_ref0.ptr, d_g_tmp.ptr,
            1, QH, KVH, 0, stream);
        sybila_qsa_paged_select_decode(
            d_qsa_qk2.ptr, d_idx_qn.ptr, d_cos_sin.ptr,
            d_pos2.ptr, nullptr, d_delta2.ptr,
            d_treq2.ptr, d_bt.ptr, NUM_BLKS,
            d_k_comp.ptr, d_topk_bat.ptr, d_qsa_scratch.ptr, 2, stream);
        HIP_CHECK(hipStreamSynchronize(stream));

        const auto qb   = d_q_bat.download();
        const auto qr17 = d_q_ref17.download();
        const auto qr0  = d_q_ref0.download();
        const auto tkb  = d_topk_bat.download();
        int m_q0 = 0, m_q1 = 0, m_t0 = 0, m_t1 = 0;
        for (size_t i = 0; i < static_cast<size_t>(QH * 256); ++i) {
            if (qb[i] != qr17[i]) ++m_q0;
            if (qb[static_cast<size_t>(QH * 256) + i] != qr0[i]) ++m_q1;
        }
        for (int i = 0; i < 2051; ++i) {
            if (tkb[static_cast<size_t>(i)] != topk17[static_cast<size_t>(i)]) ++m_t0;
            if (tkb[static_cast<size_t>(2051 + i)] != topk0[static_cast<size_t>(i)]) ++m_t1;
        }
        CHECK(m_q0 == 0 && m_q1 == 0 && m_t0 == 0 && m_t1 == 0,
              "QSA per-token rope_delta_dev[tok] ({17,0}): q0=%d q1=%d topk0=%d topk1=%d", m_q0, m_q1, m_t0, m_t1);
    }

    // Check QSA GQA decode (splits=1 & splits=4) vs prefill for BOTH BF16 and NVFP4!
    constexpr int SPLITS = 4;
    GpuBuf<float>    d_sm(SPLITS * QH), d_sl(SPLITS * QH), d_so(SPLITS * QH * 256);
    GpuBuf<uint16_t> d_o1(QH * 256), d_o4(QH * 256), d_opf(QH * 256);
    const uint16_t* qp = d_q_out.ptr + static_cast<size_t>(qtok) * QH * 256;
    const uint16_t* gp = d_g_out.ptr + static_cast<size_t>(qtok) * QH * 256;

    for (int nvfp4 = 0; nvfp4 <= 1; ++nvfp4) {
        const void* kc = nvfp4 ? static_cast<const void*>(d_k_nvfp4.ptr) : static_cast<const void*>(d_k_bf16.ptr);
        const void* vc = nvfp4 ? static_cast<const void*>(d_v_nvfp4.ptr) : static_cast<const void*>(d_v_bf16.ptr);
        sybila_qsa_paged_gqa_gated(
            qp, gp, kc, vc, d_bt.ptr, NUM_BLKS, d_tok_req.ptr + qtok, d_pos.ptr + qtok,
            d_topk_d17.ptr, 2051, d_sm.ptr, d_sl.ptr, d_so.ptr, d_o1.ptr,
            1, QH, KVH, 1, nvfp4, stream);
        sybila_qsa_paged_gqa_gated(
            qp, gp, kc, vc, d_bt.ptr, NUM_BLKS, d_tok_req.ptr + qtok, d_pos.ptr + qtok,
            d_topk_d17.ptr, 2051, d_sm.ptr, d_sl.ptr, d_so.ptr, d_o4.ptr,
            1, QH, KVH, SPLITS, nvfp4, stream);
        sybila_qsa_paged_gqa_prefill_gated(
            qp, gp, kc, vc, d_bt.ptr, NUM_BLKS, d_tok_req.ptr + qtok, d_pos.ptr + qtok,
            d_topk_d17.ptr, 2051, d_opf.ptr, 1, QH, KVH, nvfp4, stream);
        HIP_CHECK(hipStreamSynchronize(stream));

        const auto o1  = bf16_vec_to_f32(d_o1.download());
        const auto o4  = bf16_vec_to_f32(d_o4.download());
        const auto opf = bf16_vec_to_f32(d_opf.download());
        const auto s14 = compare_f32(o1, o4);
        const auto s1p = compare_f32(o1, opf);
        CHECK(s14.nonfinite == 0 && s14.cos_sim > 0.9999 && s14.max_abs < 0.02f,
              "QSA GQA decode sp=1 vs sp=4 (nvfp4=%d): cos=%.6f max_abs=%.5f", nvfp4, s14.cos_sim, s14.max_abs);
        CHECK(s1p.nonfinite == 0 && s1p.cos_sim > 0.999 && s1p.max_abs < 0.05f,
              "QSA GQA decode vs prefill (nvfp4=%d): cos=%.6f max_abs=%.5f", nvfp4, s1p.cos_sim, s1p.max_abs);
    }

    // Audit Q8: Inject NaN into BF16 K cache and verify ZERO NaNs escape decode/prefill softmax!
    const uint16_t kBf16Nan = 0x7FC0u;
    std::vector<uint16_t> h_nan_k(256, kBf16Nan);
    HIP_CHECK(hipMemcpy(d_k_bf16.ptr, h_nan_k.data(), 256 * sizeof(uint16_t), hipMemcpyHostToDevice));
    sybila_qsa_paged_gqa_gated(
        qp, gp, d_k_bf16.ptr, d_v_bf16.ptr, d_bt.ptr, NUM_BLKS, d_tok_req.ptr + qtok, d_pos.ptr + qtok,
        nullptr, 0, d_sm.ptr, d_sl.ptr, d_so.ptr, d_o1.ptr,
        1, QH, KVH, 1, 0, stream);
    sybila_qsa_paged_gqa_prefill_gated(
        qp, gp, d_k_bf16.ptr, d_v_bf16.ptr, d_bt.ptr, NUM_BLKS, d_tok_req.ptr + qtok, d_pos.ptr + qtok,
        nullptr, 0, d_opf.ptr, 1, QH, KVH, 0, stream);
    HIP_CHECK(hipStreamSynchronize(stream));
    int nan_dec = 0, nan_pf = 0;
    for (float x : bf16_vec_to_f32(d_o1.download()))  if (!std::isfinite(x)) ++nan_dec;
    for (float x : bf16_vec_to_f32(d_opf.download())) if (!std::isfinite(x)) ++nan_pf;
    CHECK(nan_dec == 0 && nan_pf == 0,
          "QSA Audit Q8 Softmax NaN Guard: nan_dec=%d nan_pf=%d", nan_dec, nan_pf);
}

// ============================================================================
// SUITE 5: Qwen4 PLE (ple.hip)
// ============================================================================
void test_ple(hipStream_t stream) {
    std::printf("[Suite 5] ple.hip (128-Shard FP8 Hash+Gather + Dilated Conv k=4 d=3 + L1 Norm)\n");
    Rng rng(5005);

    constexpr int64_t ROWS_PER_RANK = 256;
    constexpr int     TP_SIZE       = 2;
    constexpr int     STATE_SLOTS   = 12;
    constexpr int32_t EOS_ID        = 248044;
    constexpr float   W_SCALE       = 0.25f;

    std::vector<uint8_t> h_tab0(ROWS_PER_RANK * 128), h_tab1(ROWS_PER_RANK * 128);
    for (auto& b : h_tab0) {
        uint8_t x = static_cast<uint8_t>(rng.next_u64() & 0xFFu);
        if ((x & 0x7Fu) == 0x7Fu) x = 0x38u; // avoid FP8 NaN
        b = x;
    }
    for (auto& b : h_tab1) {
        uint8_t x = static_cast<uint8_t>(rng.next_u64() & 0xFFu);
        if ((x & 0x7Fu) == 0x7Fu) x = 0x38u;
        b = x;
    }

    std::vector<int64_t> h_mult = {1000003LL, 1000033LL, 1000037LL};
    std::vector<int64_t> h_vs(16, 32LL);
    std::vector<int64_t> h_off(16);
    for (int i = 0; i < 16; ++i) h_off[i] = static_cast<int64_t>(i) * 32LL;

    GpuBuf<uint8_t> d_tab0(h_tab0.size()), d_tab1(h_tab1.size());
    GpuBuf<int64_t> d_mult(3), d_vs(16), d_off(16);
    d_tab0.upload(h_tab0); d_tab1.upload(h_tab1);
    d_mult.upload(h_mult); d_vs.upload(h_vs); d_off.upload(h_off);

    SybilaPleTablePtrs tbl{};
    tbl.rank_fp8[0]   = d_tab0.ptr;
    tbl.rank_fp8[1]   = d_tab1.ptr;
    tbl.rows_per_rank = ROWS_PER_RANK;
    tbl.tp_size       = TP_SIZE;
    tbl.weight_scale  = W_SCALE;
    tbl.multipliers   = d_mult.ptr;
    tbl.vocab_sizes   = d_vs.ptr;
    tbl.offsets       = d_off.ptr;

    constexpr int T = 6;
    std::vector<int32_t> h_ids = {42, 101, EOS_ID, 7, 88, 999};
    GpuBuf<int32_t>  d_ids(T), d_rslots(1), d_qstart(2), d_cslot(1), d_ngram_pool(STATE_SLOTS * 2);
    GpuBuf<uint16_t> d_ple_out(T * 2048);
    d_ids.upload(h_ids);
    d_rslots.upload({0});
    d_qstart.upload({0, T});
    d_cslot.upload({0});
    d_ngram_pool.zero();

    sybila_ple_hash_and_gather(
        &tbl, d_ids.ptr, d_rslots.ptr, d_qstart.ptr, 1, 0, STATE_SLOTS,
        d_ngram_pool.ptr, d_cslot.ptr, /*prefill_mode=*/1, d_ple_out.ptr, stream);
    HIP_CHECK(hipStreamSynchronize(stream));

    const auto gpu_ple = d_ple_out.download();
    int ple_mismatches = 0;
    for (int t = 0; t < T; ++t) {
        const int32_t w2 = h_ids[t];
        const int32_t w1 = (t >= 1) ? h_ids[t - 1] : EOS_ID;
        const int32_t w0 = (t >= 2) ? h_ids[t - 2] : EOS_ID;
        for (int h = 0; h < 16; ++h) {
            const int64_t s0 = w2, s1 = w1;
            const int64_t s2 = (w1 == EOS_ID || w0 == EOS_ID) ? EOS_ID : w0;
            uint64_t mix2 = (static_cast<uint64_t>(s0) * static_cast<uint64_t>(h_mult[0])) ^
                            (static_cast<uint64_t>(s1) * static_cast<uint64_t>(h_mult[1]));
            int64_t mix = (h < 8) ? static_cast<int64_t>(mix2)
                                  : static_cast<int64_t>(mix2 ^ (static_cast<uint64_t>(s2) * static_cast<uint64_t>(h_mult[2])));
            int64_t rem = mix % h_vs[h];
            if (rem < 0) rem += h_vs[h];
            const int64_t row_id = rem + h_off[h];
            const int64_t owner  = row_id / ROWS_PER_RANK;
            const int64_t lrow   = row_id - owner * ROWS_PER_RANK;
            const uint8_t* src   = (owner == 0 ? h_tab0.data() : h_tab1.data()) + lrow * 128;
            for (int d = 0; d < 128; ++d) {
                const uint16_t exp_b = f32_to_bf16_rne(fp8_e4m3fn_to_f32(src[d]) * W_SCALE);
                if (gpu_ple[t * 2048 + h * 128 + d] != exp_b) ++ple_mismatches;
            }
        }
    }
    CHECK(ple_mismatches == 0, "PLE hash_and_gather bit-exact parity (TP2 + EOS reset): mismatches=%d", ple_mismatches);

    // Test 5b: ple_gate_conv_add_norm prefill_mode=1 vs step-by-step prefill_mode=0 (ring wrap at slot 11!)
    constexpr int T_PLE = 12;
    std::vector<uint16_t> h_kvp(T_PLE * 10240), h_hin(T_PLE * 8192);
    std::vector<uint16_t> h_nk(8192), h_nq(8192), h_nc(8192), h_cw(8192 * 4), h_l1w(8192);
    for (auto& v : h_kvp) v = f32_to_bf16_rne(rng.uniform(-0.4f, 0.4f));
    for (auto& v : h_hin) v = f32_to_bf16_rne(rng.uniform(-0.4f, 0.4f));
    for (auto& v : h_nk)  v = f32_to_bf16_rne(rng.uniform(-0.1f, 0.2f));
    for (auto& v : h_nq)  v = f32_to_bf16_rne(rng.uniform(-0.1f, 0.2f));
    for (auto& v : h_nc)  v = f32_to_bf16_rne(rng.uniform(-0.1f, 0.2f));
    for (auto& v : h_cw)  v = f32_to_bf16_rne(rng.uniform(-0.3f, 0.3f));
    for (auto& v : h_l1w) v = f32_to_bf16_rne(rng.uniform(-0.1f, 0.2f));

    GpuBuf<uint16_t> d_kvp(h_kvp.size()), d_hin(h_hin.size());
    GpuBuf<uint16_t> d_nk(8192), d_nq(8192), d_nc(8192), d_cw(8192 * 4), d_l1w(8192);
    GpuBuf<uint16_t> d_cpool_pf(STATE_SLOTS * 8192 * 9), d_cpool_st(STATE_SLOTS * 8192 * 9);
    GpuBuf<uint16_t> d_ho_pf(T_PLE * 8192), d_hn_pf(T_PLE * 8192);
    GpuBuf<uint16_t> d_ho_st(T_PLE * 8192), d_hn_st(T_PLE * 8192);
    d_kvp.upload(h_kvp); d_hin.upload(h_hin);
    d_nk.upload(h_nk); d_nq.upload(h_nq); d_nc.upload(h_nc); d_cw.upload(h_cw); d_l1w.upload(h_l1w);
    d_cpool_pf.zero(); d_cpool_st.zero();
    d_qstart.upload({0, T_PLE});

    sybila_ple_gate_conv_add_norm(
        d_kvp.ptr, d_hin.ptr, d_nk.ptr, d_nq.ptr, d_nc.ptr, d_cw.ptr,
        d_rslots.ptr, d_qstart.ptr, 1, 0, STATE_SLOTS,
        d_cpool_pf.ptr, d_cslot.ptr, 1, d_ho_pf.ptr, d_l1w.ptr, d_hn_pf.ptr, stream);

    int32_t ps = 11;
    for (int t = 0; t < T_PLE; ++t) {
        d_cslot.upload({ps});
        sybila_ple_gate_conv_add_norm(
            d_kvp.ptr + static_cast<size_t>(t) * 10240,
            d_hin.ptr + static_cast<size_t>(t) * 8192,
            d_nk.ptr, d_nq.ptr, d_nc.ptr, d_cw.ptr,
            d_rslots.ptr, nullptr, 1, 1, STATE_SLOTS,
            d_cpool_st.ptr, d_cslot.ptr, 0,
            d_ho_st.ptr + static_cast<size_t>(t) * 8192,
            d_l1w.ptr,
            d_hn_st.ptr + static_cast<size_t>(t) * 8192, stream);
        ps = (ps + 1) % STATE_SLOTS;
    }
    HIP_CHECK(hipStreamSynchronize(stream));

    const auto st_ho = compare_f32(bf16_vec_to_f32(d_ho_pf.download()), bf16_vec_to_f32(d_ho_st.download()));
    const auto st_hn = compare_f32(bf16_vec_to_f32(d_hn_pf.download()), bf16_vec_to_f32(d_hn_st.download()));
    CHECK(st_ho.nonfinite == 0 && st_ho.max_abs == 0.0f && st_hn.nonfinite == 0 && st_hn.max_abs == 0.0f,
          "PLE gate_conv_add_norm prefill vs step decode (ring wrap): max_abs_h=%.6f max_abs_hn=%.6f",
          st_ho.max_abs, st_hn.max_abs);
}

// ============================================================================
// SUITE 6: DeepSeek-V4.1 MLA + Indexer + Compressor (mla.hip)
// ============================================================================
void test_mla(hipStream_t stream) {
    std::printf("[Suite 6] mla.hip (r=2 Comp + Audit CTA-Max Indexer + Audit SP1 LDS-WAR Sparse Attn)\n");
    Rng rng(6006);

    constexpr int MAX_POS = 512;
    std::vector<float> h_cos_sin;
    build_rope_table(MAX_POS, 64, 10000.0, h_cos_sin);
    GpuBuf<float> d_cs(h_cos_sin.size());
    d_cs.upload(h_cos_sin);

    // --- Test 6a: r=2 Compressor (race-free 2-launch prefill T=34) + L20 r=1 + Q-RoPE/SWA insert ---
    constexpr int T_COMP = 34; // > 16 triggers 2-launch race-free path!
    constexpr int BS     = 32;
    constexpr int COMP_BLK_STRIDE = BS * 584; // 32 * 576 + 32 * 8
    std::vector<float>    h_kvsc(T_COMP * 1024);
    std::vector<uint16_t> h_nw(512);
    std::vector<int32_t>  h_req(T_COMP, 0);
    std::vector<int64_t>  h_pos(T_COMP);
    for (auto& v : h_kvsc) v = rng.uniform(-0.8f, 0.8f);
    for (auto& v : h_nw)   v = f32_to_bf16_rne(rng.uniform(0.7f, 1.3f));
    for (int t = 0; t < T_COMP; ++t) h_pos[t] = t;

    std::vector<int32_t> h_bt_comp = {1, 2, 3, 4}; // phys_blk > 0!
    GpuBuf<float>    d_kvsc(h_kvsc.size()), d_tail_kv(16 * 512), d_tail_sc(16 * 512);
    GpuBuf<uint16_t> d_nw(512), d_out_lat(T_COMP * 512);
    GpuBuf<int32_t>  d_req(T_COMP), d_bt_comp(4);
    GpuBuf<int64_t>  d_pos(T_COMP), d_comp_pos(T_COMP), d_comp_slots(T_COMP);
    GpuBuf<uint8_t>  d_comp_kv(5 * COMP_BLK_STRIDE);

    d_kvsc.upload(h_kvsc); d_nw.upload(h_nw); d_req.upload(h_req);
    d_pos.upload(h_pos); d_bt_comp.upload(h_bt_comp);
    d_tail_kv.zero(); d_tail_sc.zero(); d_comp_kv.zero();

    sybila_mla_compressor_r2_pool_kv_insert(
        d_kvsc.ptr, d_nw.ptr, d_req.ptr, d_pos.ptr,
        d_tail_kv.ptr, d_tail_sc.ptr, d_out_lat.ptr, d_comp_pos.ptr, d_comp_slots.ptr,
        d_bt_comp.ptr, d_comp_kv.ptr, d_cs.ptr,
        4, COMP_BLK_STRIDE, 64, BS, T_COMP, /*save_all_even=*/1, 1e-6f, stream);
    HIP_CHECK(hipStreamSynchronize(stream));

    const auto h_cslots = d_comp_slots.download();
    const auto h_clat   = bf16_vec_to_f32(d_out_lat.download());
    int slot_ok = 0;
    for (int t = 0; t < T_COMP; ++t) {
        if ((t & 1) == 0 && h_cslots[t] == -1) ++slot_ok;
        if ((t & 1) == 1 && h_cslots[t] == (32 + (t >> 1))) ++slot_ok;
    }
    CHECK(slot_ok == T_COMP, "MLA r=2 compressor prefill (T=34) slot layout: %d/%d", slot_ok, T_COMP);

    // Spot-check odd row t=17 pooled latent vs exact CPU reference
    {
        const int t = 17;
        std::vector<float> p(512);
        float sq = 0.0f;
        for (int d = 0; d < 512; ++d) {
            const float kv0 = h_kvsc[(t - 1) * 1024 + d], sc0 = h_kvsc[(t - 1) * 1024 + 512 + d];
            const float kv1 = h_kvsc[t * 1024 + d],       sc1 = h_kvsc[t * 1024 + 512 + d];
            const float sm  = std::max(sc0, sc1);
            const float e0  = std::exp(sc0 - sm), e1 = std::exp(sc1 - sm);
            p[d] = bf16_to_f32(f32_to_bf16_rne((kv0 * e0 + kv1 * e1) / (e0 + e1)));
            sq += p[d] * p[d];
        }
        const float rstd = 1.0f / std::sqrt(sq / 512.0f + 1e-6f);
        std::vector<float> ref(512), got(h_clat.begin() + t * 512, h_clat.begin() + (t + 1) * 512);
        for (int d = 0; d < 512; ++d) ref[d] = bf16_to_f32(f32_to_bf16_rne(p[d] * rstd * bf16_to_f32(h_nw[d])));
        const auto st = compare_f32(got, ref);
        CHECK(st.nonfinite == 0 && st.max_abs < 1e-2f && st.cos_sim > 0.99999,
              "MLA r=2 compressor latent t=17 vs CPU: cos=%.6f max_abs=%.5f", st.cos_sim, st.max_abs);
    }

    // --- Test 6b: Audit Indexer max_end CTA-max Fix (heterogeneous non-monotonic ctx_lens!) ---
    constexpr int IDX_BS      = 32;
    constexpr int IDX_NUM_BLK = 16; // 16 * 32 = 512 total slots
    constexpr int IDX_VAL_STR = IDX_BS * 128; // 4096 bytes/block
    constexpr int IDX_SC_STR  = IDX_BS;       // 32 floats/block
    constexpr int B_IDX       = 4;
    constexpr int MAX_CTX_IDX = 256;
    // NON-MONOTONIC ctx_lens: row 0 = 200 > row 3 = 64!
    // Old buggy kernel took ctx_lens[last_r]=64 as CTA max_end and truncated row 0's logits at 64!
    std::vector<int32_t> h_ctx_lens = {200, 32, 144, 64};

    // Build idx_wk + k_norm and populate 200 slots via sybila_mla_idx_wk_norm_rope_store (T=200 > 16!)
    constexpr int N_FILL = 200;
    std::vector<uint16_t> h_lat_fill(N_FILL * 512), h_idx_wk(128 * 512), h_kn_idx(128);
    std::vector<int64_t>  h_pos_fill(N_FILL), h_slot_fill(N_FILL);
    for (auto& v : h_lat_fill) v = f32_to_bf16_rne(rng.uniform(-0.5f, 0.5f));
    for (auto& v : h_idx_wk)   v = f32_to_bf16_rne(rng.uniform(-0.2f, 0.2f));
    for (auto& v : h_kn_idx)   v = f32_to_bf16_rne(rng.uniform(0.7f, 1.3f));
    std::vector<int32_t> h_bt_idx(B_IDX * 8, 0);
    for (int r = 0; r < B_IDX; ++r) {
        for (int b = 0; b < 8; ++b) h_bt_idx[r * 8 + b] = b; // shared blocks 0..7
    }
    for (int i = 0; i < N_FILL; ++i) {
        h_pos_fill[i]  = i;
        h_slot_fill[i] = i; // block i/32, off i%32
    }

    GpuBuf<uint16_t> d_lat_fill(h_lat_fill.size()), d_idx_wk(h_idx_wk.size()), d_kn_idx(128);
    GpuBuf<int64_t>  d_pos_fill(N_FILL), d_slot_fill(N_FILL);
    GpuBuf<uint8_t>  d_idx_kv_val(IDX_NUM_BLK * IDX_VAL_STR);
    GpuBuf<float>    d_idx_kv_sc(IDX_NUM_BLK * IDX_SC_STR);
    d_lat_fill.upload(h_lat_fill); d_idx_wk.upload(h_idx_wk); d_kn_idx.upload(h_kn_idx);
    d_pos_fill.upload(h_pos_fill); d_slot_fill.upload(h_slot_fill);
    d_idx_kv_val.zero(); d_idx_kv_sc.zero();

    sybila_mla_idx_wk_norm_rope_store(
        d_lat_fill.ptr, d_idx_wk.ptr, d_kn_idx.ptr,
        d_pos_fill.ptr, d_slot_fill.ptr, d_cs.ptr,
        d_idx_kv_val.ptr, d_idx_kv_sc.ptr,
        N_FILL, IDX_BS, IDX_VAL_STR, IDX_SC_STR, 64, 1e-6f, stream);

    // Prepare 4 query rows via sybila_mla_idx_q_rope_quant
    std::vector<uint16_t> h_iq(B_IDX * 32 * 128);
    std::vector<float>    h_iw(B_IDX * 32);
    std::vector<int64_t>  h_iq_pos = {199, 31, 143, 63};
    for (auto& v : h_iq) v = f32_to_bf16_rne(rng.uniform(-0.8f, 0.8f));
    for (auto& v : h_iw) v = rng.uniform(0.2f, 1.2f);

    GpuBuf<uint16_t> d_iq(h_iq.size());
    GpuBuf<float>    d_iw_in(h_iw.size()), d_iw_out(h_iw.size());
    GpuBuf<uint8_t>  d_iq_fp8(B_IDX * 32 * 128);
    GpuBuf<int64_t>  d_iq_pos(B_IDX);
    GpuBuf<int32_t>  d_comp_rl(B_IDX), d_ctx_lens(B_IDX), d_bt_idx(h_bt_idx.size()), d_oob(1);
    GpuBuf<float>    d_idx_logits(B_IDX * MAX_CTX_IDX);

    d_iq.upload(h_iq); d_iw_in.upload(h_iw); d_iq_pos.upload(h_iq_pos);
    d_ctx_lens.upload(h_ctx_lens); d_bt_idx.upload(h_bt_idx); d_oob.zero();
    d_idx_logits.upload(std::vector<float>(B_IDX * MAX_CTX_IDX, -999.0f));

    sybila_mla_idx_q_rope_quant(
        d_iq.ptr, d_iw_in.ptr, d_iq_pos.ptr, d_cs.ptr,
        d_iq_fp8.ptr, d_iw_out.ptr, d_comp_rl.ptr, 1, B_IDX, 64, stream);

    sybila_mla_decode_indexer_logits(
        d_iq_fp8.ptr, d_idx_kv_val.ptr, d_idx_kv_sc.ptr, d_iw_out.ptr,
        d_ctx_lens.ptr, d_bt_idx.ptr, d_idx_logits.ptr, d_oob.ptr,
        32 * 128, 32 * 128, 128, IDX_VAL_STR, IDX_SC_STR, 8, MAX_CTX_IDX,
        B_IDX, /*next_n=*/1, IDX_BS, 8, MAX_CTX_IDX, IDX_NUM_BLK, /*ctx_per_row=*/1, stream);
    HIP_CHECK(hipStreamSynchronize(stream));

    // Exact CPU verification of shuffled FP8 indexer logits on ALL 4 heterogeneous rows!
    const auto h_qfp8  = d_iq_fp8.download();
    const auto h_wout  = d_iw_out.download();
    const auto h_kvval = d_idx_kv_val.download();
    const auto h_idx_kvsc  = d_idx_kv_sc.download();
    const auto h_glog      = d_idx_logits.download();

    std::vector<float> ref_live, got_live;
    int mask_bad = 0, tail_r0_finite = 0;
    for (int r = 0; r < B_IDX; ++r) {
        const int cl = h_ctx_lens[r];
        for (int k = 0; k < MAX_CTX_IDX; ++k) {
            const float g = h_glog[r * MAX_CTX_IDX + k];
            if (k >= cl) {
                if (g != -999.0f) ++mask_bad;
                continue;
            }
            if (r == 0 && k >= 64 && std::isfinite(g)) ++tail_r0_finite;
            const int blk = k / IDX_BS;
            const int off = k % IDX_BS;
            const int tb  = off >> 4, to = off & 15;
            const uint8_t* sb = h_kvval.data() + static_cast<size_t>(blk) * IDX_VAL_STR + tb * 2048 + to * 16;
            const float ksc = h_idx_kvsc[blk * IDX_SC_STR + off];
            float kvec[128];
            for (int d = 0; d < 128; ++d) kvec[d] = fp8_e4m3fn_to_f32(sb[(d >> 4) * 256 + (d & 15)]);
            float tot = 0.0f;
            for (int h = 0; h < 32; ++h) {
                float dot = 0.0f;
                for (int d = 0; d < 128; ++d) {
                    dot += fp8_e4m3fn_to_f32(h_qfp8[(r * 32 + h) * 128 + d]) * kvec[d];
                }
                tot += h_wout[r * 32 + h] * std::max(0.0f, dot);
            }
            ref_live.push_back(tot * ksc);
            got_live.push_back(g);
        }
    }
    const auto st_idx = compare_f32(got_live, ref_live);
    CHECK(tail_r0_finite == 136 && mask_bad == 0 && st_idx.nonfinite == 0 && st_idx.cos_sim > 0.9999 && st_idx.max_abs < 0.05f,
          "MLA Audit CTA-max heterogeneous ctx_lens={200,32,144,64}: r0_tail=%d/136 mask_bad=%d cos=%.6f max_abs=%.5f",
          tail_r0_finite, mask_bad, st_idx.cos_sim, st_idx.max_abs);

    // --- Test 6c: TopK-512 Decode+Pack, TopK-512 Prefill, Candidate Blocks 2048, Dense TopK Pack ---
    {
        GpuBuf<int32_t> d_rag(B_IDX * 512), d_indptr(B_IDX + 1), d_lens(B_IDX);
        GpuBuf<int32_t> d_t2r(B_IDX), d_cblks(B_IDX * 8), d_pf_out(B_IDX * 64);
        GpuBuf<int32_t> d_rstarts(B_IDX), d_rends(B_IDX);
        d_t2r.upload({0, 1, 2, 3});
        d_rstarts.upload({0, 0, 0, 0});
        d_rends.upload(h_ctx_lens);

        sybila_mla_topk_512_decode_and_pack(
            d_idx_logits.ptr, d_ctx_lens.ptr, nullptr, d_t2r.ptr, d_bt_idx.ptr,
            d_rag.ptr, d_indptr.ptr, d_lens.ptr, MAX_CTX_IDX, 8, IDX_BS, B_IDX, 1, stream);
        sybila_mla_topk_512_prefill(
            d_idx_logits.ptr, d_rstarts.ptr, d_rends.ptr, d_pf_out.ptr, B_IDX, MAX_CTX_IDX, 64, stream);
        sybila_mla_candidate_blocks_2048(
            d_idx_logits.ptr, d_ctx_lens.ptr, d_cblks.ptr, B_IDX, MAX_CTX_IDX, 1, 8, 8, stream);
        HIP_CHECK(hipStreamSynchronize(stream));

        const auto h_lens = d_lens.download();
        const auto h_ind  = d_indptr.download();
        CHECK(h_lens == h_ctx_lens && h_ind[4] == 440,
              "MLA topk_512_decode_and_pack lens/indptr: ind[4]=%d (expected 440)", h_ind[4]);

        // Also test dense_topk_pack
        sybila_mla_dense_topk_pack(
            d_rag.ptr, d_indptr.ptr, d_lens.ptr, d_iq_pos.ptr, nullptr,
            d_t2r.ptr, d_bt_idx.ptr, 8, IDX_BS, 1, B_IDX, 512, stream);
        HIP_CHECK(hipStreamSynchronize(stream));
        const auto h_dlens = d_lens.download();
        CHECK(h_dlens == h_ctx_lens, "MLA dense_topk_pack exact lens match");
    }

    // --- Test 6d: Audit num_splits==1 LDS WAR __syncthreads() Fix vs splits=4 (2-kernel & coop)! ---
    {
        constexpr int NUM_Q    = 2;
        constexpr int MAIN_LEN = 96; // 6 tiles (3 BK32 loop iters!)
        constexpr int EXT_LEN  = 64; // 4 tiles (2 BK32 loop iters!)
        constexpr int M_BLKS   = 4;
        constexpr int E_BLKS   = 4;
        constexpr int M_BS     = 32;
        constexpr int E_BS     = 64;
        constexpr int M_STR    = M_BS * 584;
        constexpr int E_STR    = E_BS * 584;

        // Populate main (BS=32) & extra (BS=64) KV caches via sybila_mla_qrope_swa_insert!
        std::vector<uint16_t> h_q(NUM_Q * 8 * 512);
        std::vector<uint16_t> h_kv_m(MAIN_LEN * 512), h_kv_e(EXT_LEN * 512);
        std::vector<float>    h_sink(8);
        std::vector<int64_t>  h_qpos = {150, 151};
        std::vector<int64_t>  h_mpos(MAIN_LEN), h_mslots(MAIN_LEN);
        std::vector<int64_t>  h_epos(EXT_LEN),  h_eslots(EXT_LEN);
        for (auto& v : h_q)    v = f32_to_bf16_rne(rng.uniform(-0.6f, 0.6f));
        for (auto& v : h_kv_m) v = f32_to_bf16_rne(rng.uniform(-0.6f, 0.6f));
        for (auto& v : h_kv_e) v = f32_to_bf16_rne(rng.uniform(-0.6f, 0.6f));
        for (auto& v : h_sink) v = rng.uniform(-1.0f, 1.0f);
        for (int i = 0; i < MAIN_LEN; ++i) { h_mpos[i] = i; h_mslots[i] = i; }
        for (int i = 0; i < EXT_LEN; ++i)  { h_epos[i] = i + 100; h_eslots[i] = i; }

        GpuBuf<uint16_t> d_q(h_q.size()), d_kv_m(h_kv_m.size()), d_kv_e(h_kv_e.size());
        GpuBuf<uint8_t>  d_mcache(M_BLKS * M_STR), d_ecache(E_BLKS * E_STR);
        GpuBuf<int64_t>  d_qpos(NUM_Q), d_mpos(MAIN_LEN), d_mslots(MAIN_LEN), d_epos(EXT_LEN), d_eslots(EXT_LEN);
        GpuBuf<int32_t>  d_mind(NUM_Q * MAIN_LEN), d_mindptr(NUM_Q + 1);
        GpuBuf<int32_t>  d_eind(NUM_Q * EXT_LEN),  d_eindptr(NUM_Q + 1);
        GpuBuf<float>    d_sink(8);
        GpuBuf<float>    d_pm(NUM_Q * 8 * 4), d_pl(NUM_Q * 8 * 4), d_pacc(NUM_Q * 8 * 4 * 512);
        GpuBuf<uint32_t> d_done(NUM_Q);
        GpuBuf<uint16_t> d_o_sp1(NUM_Q * 8 * 512), d_o_sp1_b(NUM_Q * 8 * 512);
        GpuBuf<uint16_t> d_o_sp4_2k(NUM_Q * 8 * 512), d_o_sp4_coop(NUM_Q * 8 * 512);

        d_q.upload(h_q); d_kv_m.upload(h_kv_m); d_kv_e.upload(h_kv_e);
        d_qpos.upload(h_qpos); d_mpos.upload(h_mpos); d_mslots.upload(h_mslots);
        d_epos.upload(h_epos); d_eslots.upload(h_eslots); d_sink.upload(h_sink);
        d_mcache.zero(); d_ecache.zero(); d_done.zero();

        sybila_mla_qrope_swa_insert(nullptr, d_kv_m.ptr, d_mcache.ptr, d_mslots.ptr, d_mpos.ptr, d_cs.ptr,
                                    MAIN_LEN, M_BS, M_STR, 64, stream);
        sybila_mla_qrope_swa_insert(nullptr, d_kv_e.ptr, d_ecache.ptr, d_eslots.ptr, d_epos.ptr, d_cs.ptr,
                                    EXT_LEN, E_BS, E_STR, 64, stream);
        // Also apply Q-RoPE in-place on d_q
        sybila_mla_qrope_swa_insert(d_q.ptr, nullptr, nullptr, nullptr, d_qpos.ptr, d_cs.ptr,
                                    NUM_Q, M_BS, M_STR, 64, stream);

        std::vector<int32_t> mind(NUM_Q * MAIN_LEN), eind(NUM_Q * EXT_LEN);
        for (int q = 0; q < NUM_Q; ++q) {
            for (int i = 0; i < MAIN_LEN; ++i) mind[q * MAIN_LEN + i] = i;
            for (int i = 0; i < EXT_LEN; ++i)  eind[q * EXT_LEN + i]  = i;
        }
        d_mind.upload(mind); d_mindptr.upload({0, MAIN_LEN, 2 * MAIN_LEN});
        d_eind.upload(eind); d_eindptr.upload({0, EXT_LEN, 2 * EXT_LEN});

        const float scale = 1.0f / std::sqrt(512.0f);
        auto launch_sp = [&](int sp, uint32_t* dc, uint16_t* dst) {
            sybila_mla_sparse_attn_decode(
                d_q.ptr, d_mcache.ptr, d_mind.ptr, d_mindptr.ptr,
                d_ecache.ptr, d_eind.ptr, d_eindptr.ptr,
                d_sink.ptr, d_qpos.ptr, d_cs.ptr,
                d_pm.ptr, d_pl.ptr, d_pacc.ptr, dc, dst,
                8 * 512, 512, M_STR, E_STR, 8 * 512, 512, 64,
                NUM_Q, M_BLKS * M_BS, E_BLKS * E_BS, M_BS, E_BS,
                scale, sp, /*has_extra=*/1, /*has_sink=*/1, /*fuse_inv_rope=*/1, stream);
        };

        launch_sp(1, nullptr, d_o_sp1.ptr);
        launch_sp(4, nullptr, d_o_sp4_2k.ptr);
        launch_sp(4, d_done.ptr, d_o_sp4_coop.ptr);
        HIP_CHECK(hipStreamSynchronize(stream));

        // Stress determinism of SP1 (20 back-to-back launches) to catch any LDS WAR race!
        const auto sp1_ref_u16 = d_o_sp1.download();
        int sp1_nondet = 0;
        for (int iter = 0; iter < 20; ++iter) {
            launch_sp(1, nullptr, d_o_sp1_b.ptr);
            HIP_CHECK(hipStreamSynchronize(stream));
            const auto cur = d_o_sp1_b.download();
            for (size_t i = 0; i < cur.size(); ++i) {
                if (cur[i] != sp1_ref_u16[i]) ++sp1_nondet;
            }
        }

        const auto o1 = bf16_vec_to_f32(sp1_ref_u16);
        const auto o4_2k = bf16_vec_to_f32(d_o_sp4_2k.download());
        const auto o4_cp = bf16_vec_to_f32(d_o_sp4_coop.download());
        const auto s_1_2k = compare_f32(o1, o4_2k);
        const auto s_1_cp = compare_f32(o1, o4_cp);
        const auto s_2k_cp = compare_f32(o4_2k, o4_cp);

        // Verify done_cnt self-reset back to 0!
        const auto h_dc = d_done.download();
        CHECK(sp1_nondet == 0, "MLA Audit SP1 LDS-WAR determinism (20 iters): diffs=%d", sp1_nondet);
        CHECK(s_1_2k.nonfinite == 0 && s_1_2k.cos_sim > 0.9999 && s_1_2k.max_abs < 0.02f,
              "MLA SparseAttn SP1 vs SP4 2-kernel: cos=%.6f max_abs=%.5f", s_1_2k.cos_sim, s_1_2k.max_abs);
        CHECK(s_1_cp.nonfinite == 0 && s_1_cp.cos_sim > 0.9999 && s_1_cp.max_abs < 0.02f,
              "MLA SparseAttn SP1 vs SP4 coop-tail: cos=%.6f max_abs=%.5f", s_1_cp.cos_sim, s_1_cp.max_abs);
        CHECK(s_2k_cp.max_abs == 0.0f && h_dc[0] == 0u && h_dc[1] == 0u,
              "MLA SparseAttn SP4 2k vs coop bit-exact + done_cnt self-reset: diff=%.6f dc={%u,%u}",
              s_2k_cp.max_abs, h_dc[0], h_dc[1]);
    }
}

// ============================================================================
// SUITE 7: DeepSeek-V4.1 Engram (engram.hip)
// ============================================================================
void test_engram(hipStream_t stream) {
    std::printf("[Suite 7] engram.hip (TP8 Gate Local Partials + Finish w/ token_mask)\n");
    Rng rng(7007);

    constexpr int T    = 4;
    constexpr int DIM  = 5120;
    constexpr int W    = 640;
    constexpr int SEND = 656;
    constexpr float EPS = 1e-6f;

    std::vector<uint16_t> h_res(T * 4 * DIM), h_qw(4 * DIM), h_kw(4 * DIM);
    std::vector<uint16_t> h_kv_all(8 * T * 3200);
    std::vector<uint8_t>  h_mask = {1, 0, 1, 1};
    for (auto& v : h_res)    v = f32_to_bf16_rne(rng.uniform(-0.8f, 0.8f));
    for (auto& v : h_qw)     v = f32_to_bf16_rne(rng.uniform(0.5f, 1.5f));
    for (auto& v : h_kw)     v = f32_to_bf16_rne(rng.uniform(0.5f, 1.5f));
    for (auto& v : h_kv_all) v = f32_to_bf16_rne(rng.uniform(-0.6f, 0.6f));

    GpuBuf<uint16_t> d_res(h_res.size()), d_qw(h_qw.size()), d_kw(h_kw.size());
    GpuBuf<uint16_t> d_kv_all(h_kv_all.size()), d_gathered(8 * T * SEND);
    GpuBuf<uint8_t>  d_mask(T);
    d_res.upload(h_res); d_qw.upload(h_qw); d_kw.upload(h_kw);
    d_kv_all.upload(h_kv_all); d_mask.upload(h_mask);

    for (int rank = 0; rank < 8; ++rank) {
        sybila_engram_gate_local(
            d_res.ptr,
            d_kv_all.ptr + static_cast<size_t>(rank) * T * 3200,
            d_qw.ptr, d_kw.ptr,
            d_gathered.ptr + static_cast<size_t>(rank) * T * SEND,
            T, rank, stream);
    }
    sybila_engram_gate_finish(d_res.ptr, d_gathered.ptr, d_mask.ptr, T, EPS, stream);
    HIP_CHECK(hipStreamSynchronize(stream));

    const auto gpu_res = d_res.download();
    std::vector<float> cpu_res(h_res.size());
    for (int t = 0; t < T; ++t) {
        for (int hc = 0; hc < 4; ++hc) {
            float h_sq = 0.0f, k_sq = 0.0f, dot = 0.0f;
            for (int r = 0; r < 8; ++r) {
                for (int d = 0; d < W; ++d) {
                    const int gd = r * W + d;
                    const float hv = bf16_to_f32(h_res[(t * 4 + hc) * DIM + gd]);
                    const float kv = bf16_to_f32(h_kv_all[(r * T + t) * 3200 + hc * W + d]);
                    const float qv = bf16_to_f32(h_qw[hc * DIM + gd]);
                    const float kw = bf16_to_f32(h_kw[hc * DIM + gd]);
                    h_sq += hv * hv;
                    k_sq += kv * kv;
                    dot  += hv * qv * kw * kv;
                }
            }
            const float h_rms  = 1.0f / std::sqrt(h_sq / DIM + EPS);
            const float k_rms  = 1.0f / std::sqrt(k_sq / DIM + EPS);
            const float d_norm = dot * h_rms * k_rms / std::sqrt(static_cast<float>(DIM));
            const float mag    = std::sqrt(std::max(std::fabs(d_norm), 1e-6f));
            const float gin    = (d_norm < 0.0f) ? -mag : mag;
            const float gate   = (h_mask[t] == 0) ? 0.0f : sigmoid_f32(gin);

            for (int r = 0; r < 8; ++r) {
                for (int d = 0; d < W; ++d) {
                    const int gd = r * W + d;
                    const float hv = bf16_to_f32(h_res[(t * 4 + hc) * DIM + gd]);
                    const float vv = bf16_to_f32(h_kv_all[(r * T + t) * 3200 + 4 * W + d]);
                    cpu_res[(t * 4 + hc) * DIM + gd] = bf16_to_f32(f32_to_bf16_rne(hv + gate * vv));
                }
            }
        }
    }

    // Masked token t=1 MUST be bit-exact unchanged!
    int mask_diffs = 0;
    for (int i = 1 * 4 * DIM; i < 2 * 4 * DIM; ++i) {
        if (gpu_res[i] != h_res[i]) ++mask_diffs;
    }
    const auto st_eng = compare_f32(bf16_vec_to_f32(gpu_res), cpu_res);
    CHECK(mask_diffs == 0 && st_eng.nonfinite == 0 && st_eng.cos_sim > 0.99999 && st_eng.max_abs < 0.02f,
          "Engram TP8 local+finish: mask_diffs=%d cos=%.6f max_abs=%.5f",
          mask_diffs, st_eng.cos_sim, st_eng.max_abs);
}

// ============================================================================
// SUITE 8: Hybrid PP x TP Stage-Split Invariants & PP=2 vs PP=1 Bit-Exact Handoff
// ============================================================================
void test_pp_stage_split(hipStream_t stream) {
    std::printf("[Suite 8] PP x TP (Stage Partition Invariants + Bit-Exact PP=2 vs PP=1 Handoff)\n");
    Rng rng(8008);

    // 8a. Verify layer_range_for_stage & global_rank bijectivity for all valid PP x TP <= 8
    {
        bool part_ok = true;
        for (int pp : {1, 2, 4, 8}) {
            int cursor = 0;
            int min_cnt = 1000, max_cnt = 0;
            for (int s = 0; s < pp; ++s) {
                const auto r = sybila::layer_range_for_stage(40, pp, s);
                if (r.start != cursor || r.count() <= 0) part_ok = false;
                for (int l = r.start; l < r.end; ++l) {
                    if (!r.contains(l)) part_ok = false;
                }
                if (r.contains(r.start - 1) || r.contains(r.end)) part_ok = false;
                min_cnt = std::min(min_cnt, r.count());
                max_cnt = std::max(max_cnt, r.count());
                cursor = r.end;
            }
            if (cursor != 40 || (max_cnt - min_cnt) > 1) part_ok = false;
        }
        bool bij_ok = true;
        for (int pp : {1, 2, 4, 8}) {
            for (int tp : {1, 2, 4, 8}) {
                if (pp * tp > 8) continue;
                for (int r = 0; r < pp * tp; ++r) {
                    const int s  = sybila::stage_of_rank(r, tp);
                    const int tr = sybila::tp_rank_of(r, tp);
                    if (s < 0 || s >= pp || tr < 0 || tr >= tp) bij_ok = false;
                    if (sybila::global_rank_of(s, tr, tp) != r) bij_ok = false;
                }
            }
        }
        sybila::ModelManifest m_nc{}, m_q4{}, m_ds{};
        m_nc.family = sybila::ModelFamily::kNemoChonk; m_nc.hidden_size = 3072;
        m_q4.family = sybila::ModelFamily::kQwen4;     m_q4.hidden_size = 2048;
        m_ds.family = sybila::ModelFamily::kDsv41;     m_ds.hidden_size = 5120;
        const bool dim_ok = (m_nc.pp_activation_dim() == 9216) &&
                            (m_q4.pp_activation_dim() == 8192) &&
                            (m_ds.pp_activation_dim() == 20480);
        CHECK(part_ok && bij_ok && dim_ok,
              "PP x TP partition/bijectivity/act_dim: part=%d bij=%d dim=%d",
              part_ok ? 1 : 0, bij_ok ? 1 : 0, dim_ok ? 1 : 0);
    }

    constexpr int T = 4;

    // 8b. NemoChonk WideRes 3-stream (9216 BF16): PP=1 fused vs PP=2 split + UVA P2P handoff
    {
        constexpr int H = 3072;
        constexpr int W = 3 * H; // 9216
        std::vector<uint16_t> h_streams(T * W), h_upd(T * H);
        std::vector<uint16_t> h_wl(3), h_rl(3), h_rd1(3), h_rd2(3), h_nw1(H), h_nw2(H);
        for (auto& v : h_streams) v = f32_to_bf16_rne(rng.uniform(-0.8f, 0.8f));
        for (auto& v : h_upd)     v = f32_to_bf16_rne(rng.uniform(-0.5f, 0.5f));
        for (auto& v : h_wl)      v = f32_to_bf16_rne(rng.uniform(-1.0f, 1.0f));
        for (auto& v : h_rl)      v = f32_to_bf16_rne(rng.uniform(-1.0f, 1.0f));
        for (auto& v : h_rd1)     v = f32_to_bf16_rne(rng.uniform(-1.0f, 1.0f));
        for (auto& v : h_rd2)     v = f32_to_bf16_rne(rng.uniform(-1.0f, 1.0f));
        for (auto& v : h_nw1)     v = f32_to_bf16_rne(rng.uniform(0.5f, 1.5f));
        for (auto& v : h_nw2)     v = f32_to_bf16_rne(rng.uniform(0.5f, 1.5f));

        GpuBuf<uint16_t> d_s0(h_streams.size()), d_u0(h_upd.size());
        GpuBuf<uint16_t> d_wl(3), d_rl(3), d_rd1(3), d_rd2(3), d_nw1(H), d_nw2(H);
        GpuBuf<uint16_t> d_s_ref(T * W), d_o1_ref(T * H), d_o2_ref(T * H);
        GpuBuf<uint16_t> d_pp_out(T * W), d_pp_in(T * W), d_o1_pp(T * H), d_o2_pp(T * H);
        d_s0.upload(h_streams); d_u0.upload(h_upd);
        d_wl.upload(h_wl); d_rl.upload(h_rl); d_rd1.upload(h_rd1); d_rd2.upload(h_rd2);
        d_nw1.upload(h_nw1); d_nw2.upload(h_nw2);

        // PP=1 monolithic fused write + next dual-read RMSNorm
        sybila_xgmi_ar_wide_write_read_norm(
            nullptr, d_u0.ptr, 0, nullptr, 0, nullptr, nullptr, nullptr,
            d_s0.ptr, d_wl.ptr, d_rl.ptr, d_s_ref.ptr,
            d_rd1.ptr, d_nw1.ptr, d_o1_ref.ptr,
            d_rd2.ptr, d_nw2.ptr, d_o2_ref.ptr,
            T, H, 0, 0.1f, 1e-5f, nullptr, stream);

        // PP=2 Stage 0 tail (write -> pp_out, next reads nullptr) -> handoff -> Stage 1 entry dual-read
        sybila_xgmi_ar_wide_write_read_norm(
            nullptr, d_u0.ptr, 0, nullptr, 0, nullptr, nullptr, nullptr,
            d_s0.ptr, d_wl.ptr, d_rl.ptr, d_pp_out.ptr,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            T, H, 0, 0.1f, 1e-5f, nullptr, stream);
        sybila_uva_p2p_copy_bf16(d_pp_out.ptr, d_pp_in.ptr, static_cast<int64_t>(T) * W, stream);
        sybila_wide_dual_read_rmsnorm(
            d_pp_in.ptr, d_rd1.ptr, d_nw1.ptr, d_o1_pp.ptr,
            d_rd2.ptr, d_nw2.ptr, d_o2_pp.ptr, T, H, 1e-5f, stream);
        HIP_CHECK(hipStreamSynchronize(stream));

        const auto s_ref  = d_s_ref.download();  const auto s_pp  = d_pp_in.download();
        const auto o1_ref = d_o1_ref.download(); const auto o1_pp = d_o1_pp.download();
        const auto o2_ref = d_o2_ref.download(); const auto o2_pp = d_o2_pp.download();
        int diff_s = 0, diff_o1 = 0, diff_o2 = 0;
        for (size_t i = 0; i < s_ref.size(); ++i)  if (s_ref[i]  != s_pp[i])  ++diff_s;
        for (size_t i = 0; i < o1_ref.size(); ++i) if (o1_ref[i] != o1_pp[i]) ++diff_o1;
        for (size_t i = 0; i < o2_ref.size(); ++i) if (o2_ref[i] != o2_pp[i]) ++diff_o2;
        CHECK(diff_s == 0 && diff_o1 == 0 && diff_o2 == 0,
              "NemoChonk WideRes (9216) PP=2 vs PP=1 bit-exact: diff_s=%d diff_o1=%d diff_o2=%d",
              diff_s, diff_o1, diff_o2);
    }

    // 8c. Qwen4 HC4 (8192 BF16): PP=1 fused vs PP=2 split + UVA P2P handoff + Gemma RMSNorm
    {
        constexpr int H = 2048;
        constexpr int W = 4 * H; // 8192
        std::vector<uint16_t> h_in(T * W), h_sh(T * H), h_nw(W);
        std::vector<float>    h_moe(T * H), h_inj(T * 4);
        for (auto& v : h_in)  v = f32_to_bf16_rne(rng.uniform(-0.8f, 0.8f));
        for (auto& v : h_sh)  v = f32_to_bf16_rne(rng.uniform(-0.4f, 0.4f));
        for (auto& v : h_nw)  v = f32_to_bf16_rne(rng.uniform(-0.2f, 0.4f));
        for (auto& v : h_moe) v = rng.uniform(-0.5f, 0.5f);
        for (auto& v : h_inj) v = rng.uniform(-0.5f, 1.5f);

        GpuBuf<uint16_t> d_in(T * W), d_sh(T * H), d_nw(W);
        GpuBuf<float>    d_moe(T * H), d_inj(T * 4);
        GpuBuf<uint16_t> d_h_ref(T * W), d_hn_ref(T * W);
        GpuBuf<uint16_t> d_pp_out(T * W), d_pp_in(T * W), d_hn_pp(T * W);
        d_in.upload(h_in); d_sh.upload(h_sh); d_nw.upload(h_nw);
        d_moe.upload(h_moe); d_inj.upload(h_inj);

        // PP=1 monolithic fused HC combine + next Gemma RMSNorm
        sybila_xgmi_ar_hc_combine_norm(
            nullptr, d_moe.ptr, 1, d_sh.ptr, nullptr,
            d_in.ptr, d_inj.ptr, d_h_ref.ptr, d_nw.ptr, d_hn_ref.ptr,
            T, H, 1e-6f, nullptr, stream);

        // PP=2 Stage 0 tail (next_norm=nullptr, dst=pp_out) -> handoff -> Stage 1 entry Gemma RMSNorm
        sybila_xgmi_ar_hc_combine_norm(
            nullptr, d_moe.ptr, 1, d_sh.ptr, nullptr,
            d_in.ptr, d_inj.ptr, d_pp_out.ptr, nullptr, nullptr,
            T, H, 1e-6f, nullptr, stream);
        sybila_uva_p2p_copy_bf16(d_pp_out.ptr, d_pp_in.ptr, static_cast<int64_t>(T) * W, stream);
        sybila_gemma_rmsnorm_bf16(d_pp_in.ptr, d_nw.ptr, d_hn_pp.ptr, T, W, H, 1e-6f, stream);
        HIP_CHECK(hipStreamSynchronize(stream));

        const auto h_ref  = d_h_ref.download();  const auto h_pp  = d_pp_in.download();
        const auto hn_ref = d_hn_ref.download(); const auto hn_pp = d_hn_pp.download();
        int diff_h = 0, diff_hn = 0;
        for (size_t i = 0; i < h_ref.size(); ++i)  if (h_ref[i]  != h_pp[i])  ++diff_h;
        for (size_t i = 0; i < hn_ref.size(); ++i) if (hn_ref[i] != hn_pp[i]) ++diff_hn;
        CHECK(diff_h == 0 && diff_hn == 0,
              "Qwen4 HC4 (8192) PP=2 vs PP=1 bit-exact: diff_h=%d diff_hn=%d", diff_h, diff_hn);
    }

    // 8d. DSV4.1 mHC4 (20480 BF16 + ffn_pre FP32): PP=1 fused vs PP=2 split + UVA P2P handoff
    {
        constexpr int H = 5120;
        constexpr int W = 4 * H; // 20480
        std::vector<uint16_t> h_res(T * W), h_sh(T * H), h_nw(H);
        std::vector<float>    h_moe(T * H), h_fn(24ULL * W), h_base(24), h_scale = {0.2f, 0.2f, 0.2f};
        for (auto& v : h_res)  v = f32_to_bf16_rne(rng.uniform(-0.8f, 0.8f));
        for (auto& v : h_sh)   v = f32_to_bf16_rne(rng.uniform(-0.4f, 0.4f));
        for (auto& v : h_nw)   v = f32_to_bf16_rne(rng.uniform(0.5f, 1.5f));
        for (auto& v : h_moe)  v = rng.uniform(-0.5f, 0.5f);
        for (auto& v : h_fn)   v = rng.uniform(-0.02f, 0.02f);
        for (auto& v : h_base) v = rng.uniform(-0.3f, 0.3f);

        std::vector<float> h_eye(T * 16, 0.0f);
        for (int t = 0; t < T; ++t) {
            h_eye[t * 16 + 0] = 1.0f; h_eye[t * 16 + 5] = 1.0f;
            h_eye[t * 16 + 10] = 1.0f; h_eye[t * 16 + 15] = 1.0f;
        }

        GpuBuf<uint16_t> d_res(T * W), d_sh(T * H), d_nw(H), d_zero_x(T * H);
        GpuBuf<float>    d_moe(T * H), d_fn(h_fn.size()), d_base(24), d_scale(3);
        GpuBuf<float>    d_partial(16 * T * 25), d_pre(T * 4), d_post(T * 4), d_comb(T * 16);
        GpuBuf<float>    d_pp_pre(T * 4), d_zero4(T * 4), d_eye16(T * 16);
        GpuBuf<uint32_t> d_done(16);
        GpuBuf<uint16_t> d_res_ref(T * W), d_xn_ref(T * H);
        GpuBuf<uint16_t> d_pp_out(T * W), d_pp_in(T * W), d_res_pp(T * W), d_xn_pp(T * H);

        d_res.upload(h_res); d_sh.upload(h_sh); d_nw.upload(h_nw); d_zero_x.zero();
        d_moe.upload(h_moe); d_fn.upload(h_fn); d_base.upload(h_base); d_scale.upload(h_scale);
        d_zero4.zero(); d_eye16.upload(h_eye); d_done.zero(); d_pp_pre.zero();

        sybila_mhc_prenorm_sinkhorn(
            d_res.ptr, d_fn.ptr, d_scale.ptr, d_base.ptr, d_partial.ptr, d_done.ptr,
            d_pre.ptr, d_post.ptr, d_comb.ptr, T, W, 4, 1e-6f, 1e-6f, 1e-6f, 2.0f, 4, stream);

        // PP=1 monolithic fused mHC combine + next attn_norm
        sybila_xgmi_ar_mhc_combine_norm(
            nullptr, d_moe.ptr, 1, d_sh.ptr,
            d_res.ptr, d_post.ptr, d_comb.ptr, d_pre.ptr, d_nw.ptr,
            d_res_ref.ptr, d_xn_ref.ptr, nullptr, 0,
            T, H, 1e-6f, nullptr, stream);

        // PP=2 Stage 0 tail (next_norm=nullptr, dst=pp_out) + ffn_pre handoff -> Stage 1 entry collapse+norm
        sybila_xgmi_ar_mhc_combine_norm(
            nullptr, d_moe.ptr, 1, d_sh.ptr,
            d_res.ptr, d_post.ptr, d_comb.ptr, nullptr, nullptr,
            d_pp_out.ptr, nullptr, nullptr, 0,
            T, H, 1e-6f, nullptr, stream);
        sybila_uva_p2p_copy_bf16(d_pre.ptr, d_pp_pre.ptr, static_cast<int64_t>(T) * 8LL, stream);
        sybila_uva_p2p_copy_bf16(d_pp_out.ptr, d_pp_in.ptr, static_cast<int64_t>(T) * W, stream);
        sybila_xgmi_ar_mhc_combine_norm(
            nullptr, d_zero_x.ptr, 0, nullptr,
            d_pp_in.ptr, d_zero4.ptr, d_eye16.ptr, d_pp_pre.ptr, d_nw.ptr,
            d_res_pp.ptr, d_xn_pp.ptr, nullptr, 0,
            T, H, 1e-6f, nullptr, stream);
        HIP_CHECK(hipStreamSynchronize(stream));

        const auto r_ref = d_res_ref.download(); const auto r_pp = d_res_pp.download();
        const auto x_ref = d_xn_ref.download();  const auto x_pp = d_xn_pp.download();
        int diff_r = 0, diff_x = 0;
        for (size_t i = 0; i < r_ref.size(); ++i) if (r_ref[i] != r_pp[i]) ++diff_r;
        for (size_t i = 0; i < x_ref.size(); ++i) if (x_ref[i] != x_pp[i]) ++diff_x;
        CHECK(diff_r == 0 && diff_x == 0,
              "DSV4.1 mHC4 (20480 + ffn_pre) PP=2 vs PP=1 bit-exact: diff_r=%d diff_x=%d",
              diff_r, diff_x);
    }
}

// ============================================================================
// SUITE 9: Defensive GPU Kernel Security & Bounds Hardening Regression Suite
// ============================================================================
void test_security_hardening_arch(hipStream_t stream) {
    std::printf("[Suite 9] Security Hardening (QSA hang fix, DSA WAR fix, MLA NaN/splits, GDN/GDP/Engram)\n");
    Rng rng(9009);

    // 9A. P0 qsa.hip: qsa_reduce_merge_topk512 multi-tile cur_cnt~256 barrier stress (zero hang + exact!)
    {
        constexpr int T_TILE = 2, G_CHUNK = 512, N_TILES = 12;
        constexpr int TOTAL_G = G_CHUNK * N_TILES; // 6144 groups -> 11 merge tiles crossing 256 repeatedly!
        std::vector<int64_t> h_pos = {TOTAL_G * 4 + 1, TOTAL_G * 4 + 2};
        GpuBuf<int64_t> d_pos(T_TILE); d_pos.upload(h_pos);
        GpuBuf<float>   d_scores(size_t(N_TILES) * T_TILE * 4 * G_CHUNK);
        GpuBuf<float>   d_rv(T_TILE * 512);
        GpuBuf<int32_t> d_ri(T_TILE * 512), d_out(T_TILE * 2051);
        std::vector<float> h_sc_all(size_t(N_TILES) * T_TILE * 4 * G_CHUNK);
        std::vector<std::vector<std::pair<float, int32_t>>> cpu_sc(T_TILE);
        for (int tl = 0; tl < N_TILES; ++tl) {
            float* tile_sc = h_sc_all.data() + size_t(tl) * T_TILE * 4 * G_CHUNK;
            for (int t = 0; t < T_TILE; ++t) {
                for (int g = 0; g < G_CHUNK; ++g) {
                    // Gently rising scores so each tile pushes ~240..270 candidates across the 256 threshold!
                    float base = float(tl) * 0.1f + rng.uniform(0.0f, 1.0f);
                    float s0 = base, s1 = base * 0.5f, s2 = base * 0.25f, s3 = base * 0.125f;
                    tile_sc[(t * 4 + 0) * G_CHUNK + g] = s0;
                    tile_sc[(t * 4 + 1) * G_CHUNK + g] = s1;
                    tile_sc[(t * 4 + 2) * G_CHUNK + g] = s2;
                    tile_sc[(t * 4 + 3) * G_CHUNK + g] = s3;
                    float tot = (s0 + s1 + s2 + s3) * 0.08838834764831845f;
                    cpu_sc[t].push_back({tot, tl * G_CHUNK + g});
                }
            }
        }
        d_scores.upload(h_sc_all);
        for (int tl = 0; tl < N_TILES; ++tl) {
            sybila_qsa_reduce_merge_topk512(
                d_scores.ptr + size_t(tl) * T_TILE * 4 * G_CHUNK, d_pos.ptr, T_TILE, tl * G_CHUNK, G_CHUNK,
                (tl == 0) ? 1 : 0, (tl == N_TILES - 1) ? 1 : 0,
                d_rv.ptr, d_ri.ptr, d_out.ptr, stream);
        }
        // Also verify negative bt_stride & nullptr split_* do not fault!
        sybila_qsa_paged_gqa_gated(nullptr, nullptr, nullptr, nullptr, nullptr, -1,
                                   nullptr, nullptr, nullptr, 0, nullptr, nullptr, nullptr,
                                   nullptr, 1, 8, 2, 8, 0, stream);
        HIP_CHECK(hipGetLastError());
        HIP_CHECK(hipStreamSynchronize(stream));
        auto g_out = d_out.download();
        int exact_matches = 0;
        for (int t = 0; t < T_TILE; ++t) {
            std::sort(cpu_sc[t].begin(), cpu_sc[t].end(), [](auto& a, auto& b) {
                return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
            });
            for (int i = 0; i < 512; ++i) {
                if (g_out[t * 2051 + i * 4] == cpu_sc[t][i].second * 4) ++exact_matches;
            }
        }
        CHECK(exact_matches >= 1020,
              "SEC 9A: qsa_reduce_merge_topk512 12-tile barrier stress (0 hang, exact=%d/1024)", exact_matches);
    }

    // 9B. P0 dsa.hip: multi-request decode (C=4 distinct reqs, BF16 V8 path -> exercises union smem WAR fix!)
    {
        constexpr int C = 4, SEQ = 2176, BS = 64, NBLKS = SEQ / BS, IDX_STR = 132;
        std::vector<uint16_t> h_q(C * 4 * 128), h_w(C * IDX_STR, f32_to_bf16_rne(0.0f)), h_k(C * NBLKS * BS * 128);
        for (auto& v : h_q) v = f32_to_bf16_rne(rng.uniform(-0.6f, 0.6f));
        for (int r = 0; r < C; ++r) {
            for (int h = 0; h < 4; ++h) h_w[r * IDX_STR + 128 + h] = f32_to_bf16_rne(rng.uniform(0.2f, 1.0f));
        }
        for (auto& v : h_k) v = f32_to_bf16_rne(rng.uniform(-0.6f, 0.6f));
        std::vector<int32_t> h_bt(C * NBLKS), h_req = {0, 1, 2, 3};
        std::vector<int64_t> h_pos = {SEQ - 1, SEQ - 1, SEQ - 1, SEQ - 1};
        for (int r = 0; r < C; ++r) for (int b = 0; b < NBLKS; ++b) h_bt[r * NBLKS + b] = r * NBLKS + b;

        GpuBuf<uint16_t> d_q(h_q.size()), d_w(h_w.size()), d_k(h_k.size());
        GpuBuf<int32_t>  d_bt(h_bt.size()), d_req(C), d_topk(C * 2048);
        GpuBuf<int64_t>  d_pos(C);
        GpuBuf<uint8_t>  d_scr(32ULL * 1024 * 1024);
        d_q.upload(h_q); d_w.upload(h_w); d_k.upload(h_k);
        d_bt.upload(h_bt); d_req.upload(h_req); d_pos.upload(h_pos); d_scr.zero();

        sybila_dsa_indexer_select_topk(
            d_q.ptr, d_w.ptr, IDX_STR, d_pos.ptr, d_req.ptr,
            d_bt.ptr, NBLKS, d_k.ptr, d_topk.ptr, d_scr.ptr,
            C, /*idx_fp8=*/0, stream);
        HIP_CHECK(hipGetLastError());
        HIP_CHECK(hipStreamSynchronize(stream));
        auto g_tk = d_topk.download();
        int min_ov = 2048;
        for (int r = 0; r < C; ++r) {
            std::vector<std::pair<float, int32_t>> sc(SEQ);
            for (int t = 0; t < SEQ; ++t) {
                float tot = 0.0f;
                const uint16_t* kr = h_k.data() + (size_t(r * NBLKS * BS) + t) * 128;
                for (int h = 0; h < 4; ++h) {
                    float dot = 0.0f;
                    const uint16_t* qr = h_q.data() + (size_t(r) * 4 + h) * 128;
                    for (int d = 0; d < 128; ++d) dot += bf16_to_f32(qr[d]) * bf16_to_f32(kr[d]);
                    tot += bf16_to_f32(h_w[r * IDX_STR + 128 + h]) * std::max(0.0f, dot);
                }
                sc[t] = {tot, t};
            }
            std::sort(sc.begin(), sc.end(), [](auto& a, auto& b) {
                return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
            });
            std::unordered_set<int32_t> ref;
            for (int i = 0; i < 2048; ++i) ref.insert(sc[i].second);
            int ov = 0;
            for (int i = 0; i < 2048; ++i) if (ref.count(g_tk[r * 2048 + i])) ++ov;
            if (ov < min_ov) min_ov = ov;
        }
        CHECK(min_ov >= 2044,
              "SEC 9B: dsa V8 multi-request BF16 decode WAR barrier fix: min_overlap=%d/2048", min_ov);
    }

    // 9C. P1 mla.hip: NaN logits TopK-512 general path (no LDS garbage page fault!) + num_splits=5 + pos=-1
    {
        constexpr int R = 1, N = 20000, BS = 32, BT_STR = 700;
        std::vector<float> h_log(N, -5.0f);
        for (int i = 0; i < 480; ++i) h_log[i] = 10.0f + float(i) * 0.001f;
        // Inject 64 NaNs — previously mapped ABOVE +Inf & left uninitialized LDS causing bt_row page fault!
        for (int i = 500; i < 564; ++i) h_log[i] = std::numeric_limits<float>::quiet_NaN();
        std::vector<int32_t> h_bt(BT_STR);
        for (int b = 0; b < BT_STR; ++b) h_bt[b] = b;

        GpuBuf<float>   d_log(N); d_log.upload(h_log);
        GpuBuf<int32_t> d_sl(1), d_t2r(1), d_bt(BT_STR), d_rag(512), d_ind(2), d_len(1);
        d_sl.upload({N}); d_t2r.upload({0}); d_bt.upload(h_bt);
        sybila_mla_topk_512_decode_and_pack(
            d_log.ptr, d_sl.ptr, nullptr, d_t2r.ptr, d_bt.ptr,
            d_rag.ptr, d_ind.ptr, d_len.ptr, N, BT_STR, BS, R, 1, stream);

        // Also test req_slot = -1 -> must write -1 cleanly without faulting!
        d_t2r.upload({-1});
        sybila_mla_topk_512_decode_and_pack(
            d_log.ptr, d_sl.ptr, nullptr, d_t2r.ptr, d_bt.ptr,
            d_rag.ptr, d_ind.ptr, d_len.ptr, N, BT_STR, BS, R, 1, stream);

        // Also test num_splits=5 (allocating only 5 splits — previously dispatched 8 splits OOB!) & pos=-1!
        constexpr int SP5 = 5, M_STR = 32 * 584;
        GpuBuf<uint16_t> d_q(8 * 512), d_out(8 * 512);
        GpuBuf<uint8_t>  d_mc(2 * M_STR);
        GpuBuf<int32_t>  d_mi(32), d_mip(2);
        GpuBuf<int64_t>  d_pos(1);
        GpuBuf<float>    d_cs(64), d_pm(8 * SP5), d_pl(8 * SP5), d_pa(8 * SP5 * 512);
        d_q.zero(); d_mc.zero(); d_cs.zero(); d_pos.upload({-1LL});
        std::vector<int32_t> h_mi(32); for (int i = 0; i < 32; ++i) h_mi[i] = i;
        d_mi.upload(h_mi); d_mip.upload({0, 32});
        sybila_mla_sparse_attn_decode(
            d_q.ptr, d_mc.ptr, d_mi.ptr, d_mip.ptr, nullptr, nullptr, nullptr,
            nullptr, d_pos.ptr, d_cs.ptr, d_pm.ptr, d_pl.ptr, d_pa.ptr, nullptr, d_out.ptr,
            8 * 512, 512, M_STR, 0, 8 * 512, 512, 64, 1, 64, 0, 32, 0, 0.044f, SP5, 0, 0, 1, stream);
        HIP_CHECK(hipGetLastError());
        HIP_CHECK(hipStreamSynchronize(stream));
        auto g_rag = d_rag.download();
        bool neg_ok = true;
        for (int i = 0; i < 512; ++i) if (g_rag[i] != -1) neg_ok = false;
        CHECK(neg_ok, "SEC 9C: mla NaN TopK-512 + req=-1 + num_splits=5 + pos=-1 (0 page fault)");
    }

    // 9D. P1/P2 gdp.hip & gdn.hip: heads_local=28 (>24!) + committed_slot==nullptr + req_slot==-1 + state_pool_slots==1
    {
        constexpr int T = 2, HL = 28, K = HL * 64, H = 128;
        std::vector<uint16_t> h_co(T * K), h_qz(T * K), h_nw(K), h_op(H * K);
        for (auto& v : h_co) v = f32_to_bf16_rne(rng.uniform(-0.4f, 0.4f));
        for (auto& v : h_qz) v = f32_to_bf16_rne(rng.uniform(-0.4f, 0.4f));
        for (auto& v : h_nw) v = f32_to_bf16_rne(rng.uniform(0.5f, 1.5f));
        for (auto& v : h_op) v = f32_to_bf16_rne(rng.uniform(-0.2f, 0.2f));
        GpuBuf<uint16_t> d_co(h_co.size()), d_qz(h_qz.size()), d_nw(K), d_op(h_op.size()), d_out(T * H);
        d_co.upload(h_co); d_qz.upload(h_qz); d_nw.upload(h_nw); d_op.upload(h_op); d_out.zero();
        sybila_gdp_gated_rmsnorm_oproj_fused(
            d_co.ptr, d_qz.ptr, K, 0, d_nw.ptr, d_op.ptr, d_out.ptr, T, HL, H, 1e-6f, stream);
        // Guard checks: nullptr committed_slot with prefill_mode=0 must early-return cleanly!
        GpuBuf<int32_t> d_bad_req(1); d_bad_req.upload({-1});
        sybila_gdp_fused_conv_householder(nullptr, 1, nullptr, nullptr, nullptr, d_bad_req.ptr, nullptr,
                                          1, 1, 3, 1, nullptr, nullptr, nullptr, 0, nullptr, stream);
        sybila_gdn_fused_conv_delta(nullptr, 1, nullptr, nullptr, nullptr, d_bad_req.ptr, nullptr,
                                    1, 1, 4, 2, 1, nullptr, nullptr, nullptr, 0, nullptr, stream);
        HIP_CHECK(hipGetLastError());
        HIP_CHECK(hipStreamSynchronize(stream));
        auto g_out = bf16_vec_to_f32(d_out.download());
        float abs_sum = 0.0f; int nonfin = 0;
        for (float x : g_out) { if (!std::isfinite(x)) ++nonfin; else abs_sum += std::fabs(x); }
        CHECK(nonfin == 0 && abs_sum > 1e-2f,
              "SEC 9D: gdp heads_local=28 (>24) chunked fallback + gdn/gdp NULL/neg guards");
    }

    // 9E. P3 engram.hip: token_mask==0 with Inf/NaN in gathered must NOT corrupt residual_4h!
    {
        constexpr int T = 1, DIM = 5120, SEND_STRIDE = 656;
        std::vector<uint16_t> h_res(4 * DIM), h_gath(8 * T * SEND_STRIDE, 0x7F80u); // +Inf everywhere in gathered!
        for (auto& v : h_res) v = f32_to_bf16_rne(rng.uniform(-1.0f, 1.0f));
        GpuBuf<uint16_t> d_res(h_res.size()), d_gath(h_gath.size());
        GpuBuf<uint8_t>  d_mask(1);
        d_res.upload(h_res); d_gath.upload(h_gath); d_mask.upload({0u});
        sybila_engram_gate_finish(d_res.ptr, d_gath.ptr, d_mask.ptr, T, 1e-6f, stream);
        HIP_CHECK(hipGetLastError());
        HIP_CHECK(hipStreamSynchronize(stream));
        CHECK(d_res.download() == h_res,
              "SEC 9E: engram token_mask==0 early-return immune to 0*Inf=NaN corruption");
    }
}

// ============================================================================
// SUITE 10: DSV4.1 Tier-2 gfx90a Ops + Live Level-3 .hsaco Parity (ALL 3 TIERS!)
// ============================================================================
void test_dsv41_gfx90a_hsaco_ops(hipStream_t stream) {
    std::printf("[Suite 10] DSV4.1 Tier-2/3 Ops (prepack NT1/NT2/FP4/p16, medM, router plan, fused SWA, Markov256, .hsaco)\n");
    Rng rng(10010);

    // 10A. prepack_mxfp8_nt1 & nt2 + dequant_mxfp8_packed_to_bf16 (0-ULP vs raw dequant!)
    //      + gemm_mxfp8_packed_medm (NT=1 & NT=2, BF16 & FP32) vs CPU FP32 reference!
    {
        constexpr int M = 33, N = 128, K = 256;
        std::vector<uint16_t> h_x(static_cast<size_t>(M) * K);
        std::vector<uint8_t>  h_w(static_cast<size_t>(N) * K);
        std::vector<uint8_t>  h_s(static_cast<size_t>(N) * (K / 32));
        for (auto& v : h_x) v = f32_to_bf16_rne(rng.uniform(-0.8f, 0.8f));
        for (auto& b : h_w) b = f32_to_fp8_e4m3fn_rne(rng.uniform(-8.0f, 8.0f));
        for (auto& s : h_s) s = static_cast<uint8_t>(rng.randint(123, 130));

        GpuBuf<uint16_t> d_x(h_x.size()), d_dq_ref(N * K), d_dq_nt1(N * K), d_dq_nt2(N * K);
        GpuBuf<uint8_t>  d_w(h_w.size()), d_s(h_s.size());
        GpuBuf<uint8_t>  d_w1(h_w.size()), d_s1(h_s.size()), d_w2(h_w.size()), d_s2(h_s.size());
        GpuBuf<uint16_t> d_c1_bf(M * N), d_c2_bf(M * N);
        GpuBuf<float>    d_c1_f32(M * N), d_c2_f32(M * N);
        d_x.upload(h_x); d_w.upload(h_w); d_s.upload(h_s);

        sybila_dequant_mxfp8_to_bf16(d_w.ptr, d_s.ptr, d_dq_ref.ptr, N, K, 0, stream);
        sybila_prepack_mxfp8_nt1(d_w.ptr, d_s.ptr, d_w1.ptr, d_s1.ptr, N, K, stream);
        sybila_prepack_mxfp8_nt2(d_w.ptr, d_s.ptr, d_w2.ptr, d_s2.ptr, N, K, stream);
        sybila_dequant_mxfp8_packed_to_bf16(d_w1.ptr, d_s1.ptr, d_dq_nt1.ptr, N, K, 1, stream);
        sybila_dequant_mxfp8_packed_to_bf16(d_w2.ptr, d_s2.ptr, d_dq_nt2.ptr, N, K, 2, stream);
        sybila_gemm_mxfp8_packed_medm(d_x.ptr, d_w1.ptr, d_s1.ptr, d_c1_bf.ptr,  M, N, K, 1, 0, stream);
        sybila_gemm_mxfp8_packed_medm(d_x.ptr, d_w2.ptr, d_s2.ptr, d_c2_bf.ptr,  M, N, K, 2, 0, stream);
        sybila_gemm_mxfp8_packed_medm(d_x.ptr, d_w1.ptr, d_s1.ptr, d_c1_f32.ptr, M, N, K, 1, 1, stream);
        sybila_gemm_mxfp8_packed_medm(d_x.ptr, d_w2.ptr, d_s2.ptr, d_c2_f32.ptr, M, N, K, 2, 1, stream);
        HIP_CHECK(hipStreamSynchronize(stream));

        const auto h_ref = d_dq_ref.download();
        const auto h_d1  = d_dq_nt1.download();
        const auto h_d2  = d_dq_nt2.download();
        CHECK(h_d1 == h_ref, "10A: dequant_mxfp8_packed_to_bf16 NT=1 0-ULP bit-exact vs raw dequant");
        CHECK(h_d2 == h_ref, "10A: dequant_mxfp8_packed_to_bf16 NT=2 0-ULP bit-exact vs raw dequant");

        // CPU FP32 reference GEMM
        std::vector<float> ref_c(M * N, 0.0f);
        for (int m = 0; m < M; ++m) {
            for (int n = 0; n < N; ++n) {
                float acc = 0.0f;
                for (int k = 0; k < K; ++k) {
                    acc += bf16_to_f32(h_x[m * K + k]) * bf16_to_f32(h_ref[n * K + k]);
                }
                ref_c[m * N + n] = acc;
            }
        }
        const auto s1_bf  = compare_f32(bf16_vec_to_f32(d_c1_bf.download()), ref_c);
        const auto s2_bf  = compare_f32(bf16_vec_to_f32(d_c2_bf.download()), ref_c);
        const auto s1_f32 = compare_f32(d_c1_f32.download(), ref_c);
        const auto s2_f32 = compare_f32(d_c2_f32.download(), ref_c);
        CHECK(s1_bf.nonfinite == 0 && s1_bf.cos_sim > 0.9999 && s2_bf.cos_sim > 0.9999,
              "10A: gemm_mxfp8_packed_medm BF16 NT1/NT2: cos1=%.6f cos2=%.6f", s1_bf.cos_sim, s2_bf.cos_sim);
        CHECK(s1_f32.nonfinite == 0 && s1_f32.cos_sim > 0.99999 && s2_f32.cos_sim > 0.99999,
              "10A: gemm_mxfp8_packed_medm FP32 NT1/NT2: cos1=%.6f cos2=%.6f", s1_f32.cos_sim, s2_f32.cos_sim);

        // Odd K-block tail check (K = 288 -> kb_tot = 9, non-multiple of 4!) for 4-wave split-K medM!
        constexpr int MK = 20, MN = 64, KK = 288;
        std::vector<uint16_t> h_xk(static_cast<size_t>(MK) * KK);
        std::vector<uint8_t>  h_wk(static_cast<size_t>(MN) * KK);
        std::vector<uint8_t>  h_sk(static_cast<size_t>(MN) * (KK / 32));
        for (auto& v : h_xk) v = f32_to_bf16_rne(rng.uniform(-0.7f, 0.7f));
        for (auto& b : h_wk) b = f32_to_fp8_e4m3fn_rne(rng.uniform(-6.0f, 6.0f));
        for (auto& s : h_sk) s = static_cast<uint8_t>(rng.randint(124, 129));
        GpuBuf<uint16_t> d_xk(h_xk.size()), d_dqk(MN * KK), d_ck1(MK * MN), d_ck2(MK * MN);
        GpuBuf<uint8_t>  d_wk(h_wk.size()), d_sk(h_sk.size());
        GpuBuf<uint8_t>  d_wk1(h_wk.size()), d_sk1(h_sk.size()), d_wk2(h_wk.size()), d_sk2(h_sk.size());
        d_xk.upload(h_xk); d_wk.upload(h_wk); d_sk.upload(h_sk);
        sybila_dequant_mxfp8_to_bf16(d_wk.ptr, d_sk.ptr, d_dqk.ptr, MN, KK, 0, stream);
        sybila_prepack_mxfp8_nt1(d_wk.ptr, d_sk.ptr, d_wk1.ptr, d_sk1.ptr, MN, KK, stream);
        sybila_prepack_mxfp8_nt2(d_wk.ptr, d_sk.ptr, d_wk2.ptr, d_sk2.ptr, MN, KK, stream);
        sybila_gemm_mxfp8_packed_medm(d_xk.ptr, d_wk1.ptr, d_sk1.ptr, d_ck1.ptr, MK, MN, KK, 1, 0, stream);
        sybila_gemm_mxfp8_packed_medm(d_xk.ptr, d_wk2.ptr, d_sk2.ptr, d_ck2.ptr, MK, MN, KK, 2, 0, stream);
        HIP_CHECK(hipStreamSynchronize(stream));
        const auto h_dqk = d_dqk.download();
        std::vector<float> ref_k(MK * MN, 0.0f);
        for (int m = 0; m < MK; ++m)
            for (int n = 0; n < MN; ++n) {
                float a = 0.0f;
                for (int k = 0; k < KK; ++k) a += bf16_to_f32(h_xk[m * KK + k]) * bf16_to_f32(h_dqk[n * KK + k]);
                ref_k[m * MN + n] = a;
            }
        const auto sk1 = compare_f32(bf16_vec_to_f32(d_ck1.download()), ref_k);
        const auto sk2 = compare_f32(bf16_vec_to_f32(d_ck2.download()), ref_k);
        CHECK(sk1.nonfinite == 0 && sk1.cos_sim > 0.9999 && sk2.cos_sim > 0.9999,
              "10A-tail: gemm_mxfp8_packed_medm (M=20,K=288 odd kb) NT1/NT2: cos1=%.6f cos2=%.6f",
              sk1.cos_sim, sk2.cos_sim);

        // 2D Split-K mhc_prenorm_sinkhorn (T = 20, g_sp = 40) vs batched8 reference (done_cnt = nullptr)
        constexpr int TM = 20, KM = 20480;
        std::vector<uint16_t> h_xm(static_cast<size_t>(TM) * KM);
        std::vector<float>    h_fn(24ULL * KM), h_sc = {0.15f, 0.12f, 0.10f}, h_bs(24);
        for (auto& v : h_xm) v = f32_to_bf16_rne(rng.uniform(-0.5f, 0.5f));
        for (auto& v : h_fn) v = rng.uniform(-0.02f, 0.02f);
        for (auto& v : h_bs) v = rng.uniform(-0.1f, 0.1f);
        GpuBuf<uint16_t> d_xm(h_xm.size());
        GpuBuf<float> d_fn(h_fn.size()), d_sc(3), d_bs(24), d_part(64 * 8 * 25);
        GpuBuf<uint32_t> d_done(16);
        GpuBuf<float> d_pre_a(TM * 4), d_post_a(TM * 4), d_comb_a(TM * 16);
        GpuBuf<float> d_pre_b(TM * 4), d_post_b(TM * 4), d_comb_b(TM * 16);
        d_xm.upload(h_xm); d_fn.upload(h_fn); d_sc.upload(h_sc); d_bs.upload(h_bs); d_done.zero();
        sybila_mhc_prenorm_sinkhorn(
            d_xm.ptr, d_fn.ptr, d_sc.ptr, d_bs.ptr, d_part.ptr, d_done.ptr,
            d_pre_a.ptr, d_post_a.ptr, d_comb_a.ptr, TM, KM, 40, 1e-6f, 1e-6f, 1e-6f, 2.0f, 20, stream);
        sybila_mhc_prenorm_sinkhorn(
            d_xm.ptr, d_fn.ptr, d_sc.ptr, d_bs.ptr, nullptr, nullptr,
            d_pre_b.ptr, d_post_b.ptr, d_comb_b.ptr, TM, KM, 1, 1e-6f, 1e-6f, 1e-6f, 2.0f, 20, stream);
        HIP_CHECK(hipStreamSynchronize(stream));
        const auto h_done = d_done.download();
        bool done_zero = true;
        for (auto u : h_done) if (u != 0u) done_zero = false;
        const auto sm_pre  = compare_f32(d_pre_a.download(),  d_pre_b.download());
        const auto sm_comb = compare_f32(d_comb_a.download(), d_comb_b.download());
        CHECK(done_zero && sm_pre.max_abs < 1e-4f && sm_comb.max_abs < 1e-4f,
              "10A-mhc2d: mhc_prenorm_sinkhorn T=20 split-K vs batched8: pre_max=%.2e comb_max=%.2e done0=%d",
              sm_pre.max_abs, sm_comb.max_abs, done_zero ? 1 : 0);
    }

    // 10B. prepack_mxfp4_unified & prepack_bf16_p16 exact layout verification
    {
        constexpr int E = 2, N = 64, K = 64;
        std::vector<uint8_t> h_w(E * N * (K / 2)), h_s(E * N * (K / 32));
        for (size_t i = 0; i < h_w.size(); ++i) h_w[i] = static_cast<uint8_t>((i * 37u + 13u) & 0xFFu);
        for (size_t i = 0; i < h_s.size(); ++i) h_s[i] = static_cast<uint8_t>(120u + (i % 15u));
        GpuBuf<uint8_t> d_wi(h_w.size()), d_si(h_s.size()), d_wo(h_w.size()), d_so(h_s.size());
        d_wi.upload(h_w); d_si.upload(h_s);
        sybila_prepack_mxfp4_unified(d_wi.ptr, d_si.ptr, d_wo.ptr, d_so.ptr, E, N, K, stream);

        constexpr int PN = 32, PK = 64;
        std::vector<uint16_t> h_bw(PN * PK);
        for (size_t i = 0; i < h_bw.size(); ++i) h_bw[i] = static_cast<uint16_t>(0x3C00u + (i & 0xFFu));
        GpuBuf<uint16_t> d_bwi(h_bw.size()), d_bwo(h_bw.size());
        d_bwi.upload(h_bw);
        sybila_prepack_bf16_p16(d_bwi.ptr, d_bwo.ptr, PN, PK, stream);
        HIP_CHECK(hipStreamSynchronize(stream));

        const auto g_wo = d_wo.download();
        const auto g_so = d_so.download();
        int fp4_err = 0;
        for (int e = 0; e < E; ++e) {
            for (int ng = 0; ng < N / 32; ++ng) {
                for (int kb = 0; kb < K / 32; ++kb) {
                    const size_t blk = (size_t(e) * (N / 32) + ng) * (K / 32) + kb;
                    for (int col = 0; col < 32; ++col) {
                        const size_t row = size_t(e) * N + ng * 32 + col;
                        if (g_so[blk * 32 + col] != h_s[row * (K / 32) + kb]) ++fp4_err;
                        const uint16_t* src = reinterpret_cast<const uint16_t*>(h_w.data() + row * (K / 2) + kb * 16);
                        const uint32_t exp_lo0 = uint32_t(src[0]) | (uint32_t(src[2]) << 16);
                        const uint32_t exp_lo1 = uint32_t(src[4]) | (uint32_t(src[6]) << 16);
                        const uint32_t exp_hi0 = uint32_t(src[1]) | (uint32_t(src[3]) << 16);
                        const uint32_t exp_hi1 = uint32_t(src[5]) | (uint32_t(src[7]) << 16);
                        const uint32_t* got = reinterpret_cast<const uint32_t*>(g_wo.data() + blk * 512);
                        if (got[col * 2] != exp_lo0 || got[col * 2 + 1] != exp_lo1 ||
                            got[(32 + col) * 2] != exp_hi0 || got[(32 + col) * 2 + 1] != exp_hi1) ++fp4_err;
                    }
                }
            }
        }
        CHECK(fp4_err == 0, "10B: prepack_mxfp4_unified exact bit layout (err=%d)", fp4_err);

        const auto g_bwo = d_bwo.download();
        int p16_err = 0;
        for (int nt = 0; nt < PN / 16; ++nt) {
            for (int kb = 0; kb < PK / 32; ++kb) {
                for (int lane = 0; lane < 64; ++lane) {
                    const int lcol = lane & 15, lgrp = lane >> 4;
                    const uint16_t* src = h_bw.data() + size_t(nt * 16 + lcol) * PK + kb * 32;
                    const uint16_t* dst = g_bwo.data() + ((size_t(nt) * (PK / 32) + kb) * 64 + lane) * 8;
                    for (int j = 0; j < 4; ++j) {
                        if (dst[j] != src[lgrp * 4 + j] || dst[4 + j] != src[16 + lgrp * 4 + j]) ++p16_err;
                    }
                }
            }
        }
        CHECK(p16_err == 0, "10B: prepack_bf16_p16 exact bit layout (err=%d)", p16_err);
    }

    // 10C. dsv41_router_topk_plan (wave64 TL=48 & 512-thr TL=384 & prefill tile_m=64 TL=1200)
    {
        auto check_plan = [&](int T, int E, int topk, int splits, int tile_m, int max_tiles, const char* tag) {
            const int TL = T * topk;
            std::vector<float> h_part(static_cast<size_t>(splits) * T * E);
            std::vector<float> h_bias(E);
            for (auto& v : h_part) v = rng.uniform(-0.8f, 0.8f);
            for (auto& v : h_bias) v = rng.uniform(-0.2f, 0.2f);

            GpuBuf<float>   d_part(h_part.size()), d_bias(E), d_tw(TL);
            GpuBuf<int32_t> d_tid(TL), d_eid(max_tiles), d_goff(max_tiles), d_gcnt(max_tiles);
            GpuBuf<int32_t> d_ord(TL), d_ec(E), d_eo(E + 1);
            d_part.upload(h_part); d_bias.upload(h_bias);
            sybila_dsv41_router_topk_plan(
                d_part.ptr, d_bias.ptr, d_tid.ptr, d_tw.ptr,
                d_eid.ptr, d_goff.ptr, d_gcnt.ptr, d_ord.ptr, d_ec.ptr, d_eo.ptr,
                T, E, topk, splits, tile_m, max_tiles, 1.5f, stream);
            HIP_CHECK(hipStreamSynchronize(stream));

            const auto g_tid  = d_tid.download();
            const auto g_tw   = d_tw.download();
            const auto g_eid  = d_eid.download();
            const auto g_goff = d_goff.download();
            const auto g_gcnt = d_gcnt.download();
            const auto g_ord  = d_ord.download();

            // Verify TopK against CPU FP32 reference
            int id_err = 0; float max_w_err = 0.0f;
            for (int t = 0; t < T; ++t) {
                std::vector<std::tuple<float, int32_t, float>> scores(E);
                for (int e = 0; e < E; ++e) {
                    float acc = 0.0f;
                    for (int s = 0; s < splits; ++s) acc += h_part[(size_t(s) * T + t) * E + e];
                    const float spv = (acc > 20.0f) ? acc : std::log1p(std::exp(-std::fabs(acc))) + std::max(acc, 0.0f);
                    const float wt  = std::sqrt(spv);
                    scores[e] = {wt + h_bias[e], e, wt};
                }
                std::sort(scores.begin(), scores.end(), [](const auto& a, const auto& b) {
                    if (std::get<0>(a) != std::get<0>(b)) return std::get<0>(a) > std::get<0>(b);
                    return std::get<1>(a) < std::get<1>(b);
                });
                float wsum = 0.0f;
                for (int k = 0; k < topk; ++k) wsum += std::get<2>(scores[k]);
                for (int k = 0; k < topk; ++k) {
                    if (g_tid[t * topk + k] != std::get<1>(scores[k])) ++id_err;
                    const float rw = (wsum > 0.0f) ? (std::get<2>(scores[k]) * 1.5f / wsum) : 0.0f;
                    max_w_err = std::max(max_w_err, std::fabs(g_tw[t * topk + k] - rw));
                }
            }

            // Verify planner invariants: every slot in 0..TL-1 covered exactly once, exp matches, -1 tail pad!
            std::vector<int> seen(TL, 0);
            int plan_err = 0, covered = 0;
            bool hit_pad = false;
            for (int g = 0; g < max_tiles; ++g) {
                if (g_eid[g] < 0) {
                    hit_pad = true;
                    if (g_eid[g] != -1 || g_gcnt[g] != 0) ++plan_err;
                    continue;
                }
                if (hit_pad || g_gcnt[g] <= 0 || g_gcnt[g] > tile_m) ++plan_err;
                for (int j = 0; j < g_gcnt[g]; ++j) {
                    const int pos = g_goff[g] + j;
                    if (pos < 0 || pos >= TL) { ++plan_err; continue; }
                    const int sl = g_ord[pos];
                    if (sl < 0 || sl >= TL || g_tid[sl] != g_eid[g]) ++plan_err;
                    else ++seen[sl];
                    ++covered;
                }
            }
            for (int s : seen) if (s != 1) ++plan_err;
            CHECK(id_err == 0 && max_w_err < 1e-4f && plan_err == 0 && covered == TL,
                  "10C (%s): id_err=%d max_w_err=%.2e plan_err=%d covered=%d/%d",
                  tag, id_err, max_w_err, plan_err, covered, TL);
        };
        check_plan(8,   384, 6, 8,  8,  64,  "wave64_T8_K6");
        check_plan(64,  384, 6, 1,  8,  432, "plan512_T64_K6");
        check_plan(200, 384, 6, 1,  64, 420, "prefill_T200_K6");
        check_plan(8,   128, 3, 8,  8,  32,  "wave64_T8_K3");
    }

    // 10D. reduce_splitk_wqa_qkv_norm_swa & reduce_splitk_dspark_ctx_kv_3layer vs reference!
    {
        constexpr int M = 8, SP = 10, BS = 32, BLK_STR = BS * 584;
        std::vector<float> h_part(SP * M * 1792);
        std::vector<uint16_t> h_qw(1280), h_kvw(512);
        for (auto& v : h_part) v = rng.uniform(-0.3f, 0.3f);
        for (auto& v : h_qw)   v = f32_to_bf16_rne(rng.uniform(0.5f, 1.5f));
        for (auto& v : h_kvw)  v = f32_to_bf16_rne(rng.uniform(0.5f, 1.5f));
        std::vector<float> h_cs;
        build_rope_table(64, 64, 10000.0, h_cs);
        std::vector<int64_t> h_slots(M), h_pos(M);
        for (int i = 0; i < M; ++i) { h_slots[i] = i; h_pos[i] = i + 5; }

        GpuBuf<float>    d_part(h_part.size()), d_cs(h_cs.size());
        GpuBuf<uint16_t> d_qw(1280), d_kvw(512), d_qo(M * 1280), d_kvo(M * 512);
        GpuBuf<uint8_t>  d_swa_fused(BLK_STR), d_swa_ref(BLK_STR);
        GpuBuf<int64_t>  d_slots(M), d_pos(M);
        d_part.upload(h_part); d_cs.upload(h_cs); d_qw.upload(h_qw); d_kvw.upload(h_kvw);
        d_slots.upload(h_slots); d_pos.upload(h_pos);
        d_swa_fused.zero(); d_swa_ref.zero();

        sybila_dsv41_reduce_splitk_wqa_qkv_norm_swa(
            d_part.ptr, d_qw.ptr, d_kvw.ptr, d_qo.ptr, d_kvo.ptr,
            d_swa_fused.ptr, d_slots.ptr, d_pos.ptr, d_cs.ptr,
            M, SP, BS, BLK_STR, 64, 1e-20f, 1e-20f, stream);
        sybila_mla_qrope_swa_insert_nh(
            nullptr, d_kvo.ptr, d_swa_ref.ptr, d_slots.ptr, d_pos.ptr, d_cs.ptr,
            M, 8, BS, BLK_STR, 64, stream);
        HIP_CHECK(hipStreamSynchronize(stream));

        const auto g_sf = d_swa_fused.download();
        const auto g_sr = d_swa_ref.download();
        CHECK(g_sf == g_sr, "10D: reduce_splitk_wqa_qkv_norm_swa SWA cache 100%% bit-exact vs mla_qrope_swa_insert_nh");

        // 3-layer DSpark Context-KV fused reduce vs 3x mla_qrope_swa_insert_nh
        constexpr int DSP = 8;
        std::vector<float> h_dp(DSP * M * 1536);
        for (auto& v : h_dp) v = rng.uniform(-0.3f, 0.3f);
        GpuBuf<float>   d_dp(h_dp.size()); d_dp.upload(h_dp);
        GpuBuf<uint8_t> d_s0(BLK_STR), d_s1(BLK_STR), d_s2(BLK_STR);
        d_s0.zero(); d_s1.zero(); d_s2.zero();
        sybila_dsv41_reduce_splitk_dspark_ctx_kv_3layer(
            d_dp.ptr, d_kvw.ptr, d_kvw.ptr, d_kvw.ptr,
            d_s0.ptr, d_s1.ptr, d_s2.ptr, d_slots.ptr, d_pos.ptr, d_cs.ptr,
            M, DSP, BS, BLK_STR, 64, 1e-20f, stream);
        HIP_CHECK(hipStreamSynchronize(stream));

        // Compare layer 1 against CPU-normed reference through mla_qrope_swa_insert_nh
        std::vector<uint16_t> h_kv1(M * 512);
        for (int m = 0; m < M; ++m) {
            float v[512], sq = 0.0f;
            for (int c = 0; c < 512; ++c) {
                float a = 0.0f;
                for (int s = 0; s < DSP; ++s) a += h_dp[(size_t(s) * M + m) * 1536 + 512 + c];
                v[c] = bf16_to_f32(f32_to_bf16_rne(a));
                sq += v[c] * v[c];
            }
            const float rstd = 1.0f / std::sqrt(sq / 512.0f + 1e-20f);
            for (int c = 0; c < 512; ++c) h_kv1[m * 512 + c] = f32_to_bf16_rne(v[c] * rstd * bf16_to_f32(h_kvw[c]));
        }
        d_kvo.upload(h_kv1); d_swa_ref.zero();
        sybila_mla_qrope_swa_insert_nh(
            nullptr, d_kvo.ptr, d_swa_ref.ptr, d_slots.ptr, d_pos.ptr, d_cs.ptr,
            M, 8, BS, BLK_STR, 64, stream);
        HIP_CHECK(hipStreamSynchronize(stream));
        CHECK(d_s1.download() == d_swa_ref.download(),
              "10D: reduce_splitk_dspark_ctx_kv_3layer 100%% bit-exact SWA cache match");
    }

    // 10E. dspark_markov_step (rank=256 coalesced half-warp DPP vs exact CPU reference!)
    {
        constexpr int B = 3, K = 4, V = 4096, VL = 1024, VOFF = 1024, MR = 256;
        std::vector<float>    h_log(B * K * VL);
        std::vector<uint16_t> h_emb(V * MR), h_hd(VL * MR);
        for (auto& v : h_log) v = rng.uniform(-2.0f, 2.0f);
        for (auto& v : h_emb) v = f32_to_bf16_rne(rng.uniform(-0.3f, 0.3f));
        for (auto& v : h_hd)  v = f32_to_bf16_rne(rng.uniform(-0.3f, 0.3f));
        std::vector<int32_t> h_prev = {17, 513, 2049};

        GpuBuf<float>    d_log_g(h_log.size()), d_log_w(h_log.size());
        GpuBuf<uint16_t> d_emb(h_emb.size()), d_hd(h_hd.size());
        GpuBuf<int32_t>  d_prev(B), d_drafts(B * K);
        GpuBuf<uint64_t> d_best(B);
        d_log_g.upload(h_log); d_log_w.upload(h_log);
        d_emb.upload(h_emb); d_hd.upload(h_hd);
        d_prev.upload(h_prev); d_drafts.zero(); d_best.zero();

        sybila_dspark_markov_step(
            d_log_g.ptr, d_emb.ptr, d_hd.ptr, d_prev.ptr, d_drafts.ptr, d_best.ptr,
            B, K, /*step_idx=*/1, V, VL, VOFF, MR, /*commit_prev=*/1, /*write_logits_only=*/0, stream);
        sybila_dspark_markov_step(
            d_log_w.ptr, d_emb.ptr, d_hd.ptr, d_prev.ptr, d_drafts.ptr, nullptr,
            B, K, /*step_idx=*/1, V, VL, VOFF, MR, /*commit_prev=*/0, /*write_logits_only=*/1, stream);
        HIP_CHECK(hipStreamSynchronize(stream));

        const auto g_best = d_best.download();
        const auto g_logw = d_log_w.download();
        const auto g_dr   = d_drafts.download();
        int argmax_err = 0, commit_err = 0;
        float max_l_err = 0.0f;
        for (int r = 0; r < B; ++r) {
            if (g_dr[r * K + 0] != h_prev[r]) ++commit_err;
            float best_v = -1e30f; int best_id = -1;
            for (int v = 0; v < VL; ++v) {
                float dot = 0.0f;
                for (int d = 0; d < MR; ++d) {
                    dot += bf16_to_f32(h_hd[v * MR + d]) * bf16_to_f32(h_emb[h_prev[r] * MR + d]);
                }
                const float bias = bf16_to_f32(f32_to_bf16_rne(dot));
                const float sc   = bf16_to_f32(f32_to_bf16_rne(h_log[(r * K + 1) * VL + v] + bias));
                max_l_err = std::max(max_l_err, std::fabs(g_logw[(r * K + 1) * VL + v] - sc));
                if (sc > best_v) { best_v = sc; best_id = VOFF + v; }
            }
            const int got_id = static_cast<int>(0xFFFFFFFFu - static_cast<uint32_t>(g_best[r] & 0xFFFFFFFFull));
            if (got_id != best_id) ++argmax_err;
        }
        CHECK(argmax_err == 0 && commit_err == 0 && max_l_err < 1e-2f,
              "10E: dspark_markov_step rank=256 (argmax_err=%d commit_err=%d max_logit_err=%.4f)",
              argmax_err, commit_err, max_l_err);
    }

    // 10F. Live gfx90a Level-3 .hsaco parity vs portable kernels (only when active backend == gfx90a!)
    if (std::strcmp(sybila_kernel_active_backend(), "gfx90a") == 0) {
        const std::string hsaco_dir = "./hsaco/gfx90a";
        hipModule_t m_g1 = nullptr, m_g2 = nullptr, m_pg1 = nullptr, m_pg2 = nullptr;
        const bool have_hsaco =
            (hipModuleLoad(&m_g1,  (hsaco_dir + "/dec_g1_x9_w8_lut_v22_k6_kp.hsaco").c_str()) == hipSuccess) &&
            (hipModuleLoad(&m_g2,  (hsaco_dir + "/dec_g2_w2_lut_v22_at_k6_kp.hsaco").c_str()) == hipSuccess) &&
            (hipModuleLoad(&m_pg1, (hsaco_dir + "/mxfp4_g1_l2swiz_k6.hsaco").c_str()) == hipSuccess) &&
            (hipModuleLoad(&m_pg2, (hsaco_dir + "/mxfp4_g2_w8_atomic_k6_w19.hsaco").c_str()) == hipSuccess);
        if (have_hsaco) {
            hipFunction_t f_g1 = nullptr, f_g2 = nullptr, f_pg1 = nullptr, f_pg2 = nullptr;
            HIP_CHECK(hipModuleGetFunction(&f_g1,  m_g1,  "dec_g1_x9_w8_lut_v22_k6_kp"));
            HIP_CHECK(hipModuleGetFunction(&f_g2,  m_g2,  "dec_g2_w2_lut_v22_at_k6_kp"));
            HIP_CHECK(hipModuleGetFunction(&f_pg1, m_pg1, "mxfp4_g1_l2swiz_k6"));
            HIP_CHECK(hipModuleGetFunction(&f_pg2, m_pg2, "mxfp4_g2_w8_atomic_k6_w19"));

            constexpr int E = 16, N13 = 576, K = 5120, INTER = 288, TOPK = 6, T = 8, TL = T * TOPK;
            static constexpr uint16_t kE2M1Bf16[16] = {
                0x0000u, 0x3F00u, 0x3F80u, 0x3FC0u, 0x4000u, 0x4040u, 0x4080u, 0x40C0u,
                0x8000u, 0xBF00u, 0xBF80u, 0xBFC0u, 0xC000u, 0xC040u, 0xC080u, 0xC0C0u
            };
            std::vector<uint32_t> h_lut(256);
            for (int i = 0; i < 256; ++i) h_lut[i] = (uint32_t(kE2M1Bf16[i >> 4]) << 16) | kE2M1Bf16[i & 0xF];

            std::vector<uint16_t> h_x(T * K);
            std::vector<uint8_t>  h_w13(size_t(E) * N13 * (K / 2)), h_s13(size_t(E) * N13 * (K / 32));
            std::vector<uint8_t>  h_w2 (size_t(E) * K * (INTER / 2)), h_s2(size_t(E) * K * (INTER / 32));
            std::vector<int32_t>  h_tid(TL);
            std::vector<float>    h_tw(TL);
            for (auto& v : h_x)   v = f32_to_bf16_rne(rng.uniform(-0.2f, 0.2f));
            for (auto& b : h_w13) b = static_cast<uint8_t>(rng.randint(0, 256));
            for (auto& b : h_s13) b = static_cast<uint8_t>(rng.randint(122, 126));
            for (auto& b : h_w2)  b = static_cast<uint8_t>(rng.randint(0, 256));
            for (auto& b : h_s2)  b = static_cast<uint8_t>(rng.randint(122, 126));
            for (int t = 0; t < T; ++t) {
                for (int k = 0; k < TOPK; ++k) {
                    h_tid[t * TOPK + k] = (t * 3 + k) % E;
                    h_tw[t * TOPK + k]  = 0.25f;
                }
            }

            GpuBuf<uint32_t> d_lut(256); d_lut.upload(h_lut);
            GpuBuf<uint16_t> d_x(h_x.size()), d_inter_ref(TL * INTER), d_inter_hs(TL * INTER);
            GpuBuf<uint8_t>  d_w13(h_w13.size()), d_s13(h_s13.size()), d_w2(h_w2.size()), d_s2(h_s2.size());
            GpuBuf<uint8_t>  d_w13p(h_w13.size()), d_s13p(h_s13.size()), d_w2p(h_w2.size()), d_s2p(h_s2.size());
            GpuBuf<int32_t>  d_tid(TL), d_eid(64), d_goff(64), d_gcnt(64), d_ord(TL), d_ec(E), d_eo(E + 1);
            GpuBuf<float>    d_tw(TL), d_out_ref(T * K), d_out_dec(T * K), d_out_pref(T * K);
            d_x.upload(h_x); d_w13.upload(h_w13); d_s13.upload(h_s13); d_w2.upload(h_w2); d_s2.upload(h_s2);
            d_tid.upload(h_tid); d_tw.upload(h_tw);

            sybila_prepack_mxfp4_unified(d_w13.ptr, d_s13.ptr, d_w13p.ptr, d_s13p.ptr, E, N13, K, stream);
            sybila_prepack_mxfp4_unified(d_w2.ptr,  d_s2.ptr,  d_w2p.ptr,  d_s2p.ptr,  E, K, INTER, stream);

            // Portable reference
            sybila_moe_mxfp4_w1(d_x.ptr, d_w13.ptr, d_s13.ptr, d_tid.ptr, d_inter_ref.ptr,
                                T, K, INTER, TOPK, SYBILA_MOE_ACT_SWIGLU_CLAMPED, 10.0f, stream);
            sybila_moe_mxfp4_w2_reduce(d_inter_ref.ptr, d_w2.ptr, d_s2.ptr, d_tid.ptr, d_tw.ptr,
                                       d_out_ref.ptr, T, K, INTER, TOPK, stream);

            // Build exact router logits so topk_ids match h_tid for planner test, OR plan directly using sybila_moe_plan_groups!
            // Build dummy partial logits [T, E] with large values at h_tid so dsv41_router_topk_plan selects exact h_tid!
            std::vector<float> h_rlog(T * E, -10.0f);
            for (int t = 0; t < T; ++t) for (int k = 0; k < TOPK; ++k) h_rlog[t * E + h_tid[t * TOPK + k]] = 10.0f;
            GpuBuf<float> d_rlog(h_rlog.size()), d_tw_plan(TL);
            GpuBuf<int32_t> d_tid_plan(TL);
            d_rlog.upload(h_rlog);

            // Decode .hsaco (tile_m=8)
            sybila_dsv41_router_topk_plan(
                d_rlog.ptr, nullptr, d_tid_plan.ptr, d_tw_plan.ptr,
                d_eid.ptr, d_goff.ptr, d_gcnt.ptr, d_ord.ptr, d_ec.ptr, d_eo.ptr,
                T, E, TOPK, 1, 8, 64, 1.5f, stream);
            struct __attribute__((packed)) {
                uint64_t a[9]; int32_t tl; float lim;
            } dg1 = {{uint64_t(d_x.ptr), uint64_t(d_w13p.ptr), uint64_t(d_s13p.ptr),
                      uint64_t(d_eid.ptr), uint64_t(d_goff.ptr), uint64_t(d_gcnt.ptr),
                      uint64_t(d_ord.ptr), uint64_t(d_inter_hs.ptr), uint64_t(d_lut.ptr)}, TL, 10.0f};
            size_t sz1 = sizeof(dg1);
            void* c1[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER, &dg1, HIP_LAUNCH_PARAM_BUFFER_SIZE, &sz1, HIP_LAUNCH_PARAM_END};
            HIP_CHECK(hipModuleLaunchKernel(f_g1, 9, 64, 1, 512, 1, 1, 0, stream, nullptr, c1));

            d_out_dec.zero();
            struct __attribute__((packed)) { uint64_t a[10]; } dg2 = {{
                uint64_t(d_inter_hs.ptr), uint64_t(d_w2p.ptr), uint64_t(d_s2p.ptr),
                uint64_t(d_eid.ptr), uint64_t(d_goff.ptr), uint64_t(d_gcnt.ptr),
                uint64_t(d_ord.ptr), uint64_t(d_tw.ptr), uint64_t(d_out_dec.ptr), uint64_t(d_lut.ptr)}};
            size_t sz2 = sizeof(dg2);
            void* c2[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER, &dg2, HIP_LAUNCH_PARAM_BUFFER_SIZE, &sz2, HIP_LAUNCH_PARAM_END};
            HIP_CHECK(hipModuleLaunchKernel(f_g2, 40, 64, 1, 128, 1, 1, 0, stream, nullptr, c2));

            // Prefill .hsaco (tile_m=64 -> mxfp4_g1_l2swiz_k6 + mxfp4_g2_w8_atomic_k6_w19!)
            sybila_dsv41_router_topk_plan(
                d_rlog.ptr, nullptr, d_tid_plan.ptr, d_tw_plan.ptr,
                d_eid.ptr, d_goff.ptr, d_gcnt.ptr, d_ord.ptr, d_ec.ptr, d_eo.ptr,
                T, E, TOPK, 1, 64, 32, 1.5f, stream);
            struct __attribute__((packed)) {
                uint64_t a[9]; float lim; uint32_t pad;
            } pg1 = {{uint64_t(d_x.ptr), uint64_t(d_w13p.ptr), uint64_t(d_s13p.ptr),
                      uint64_t(d_eid.ptr), uint64_t(d_goff.ptr), uint64_t(d_gcnt.ptr),
                      uint64_t(d_ord.ptr), uint64_t(d_inter_hs.ptr), uint64_t(d_lut.ptr)}, 10.0f, 0u};
            size_t szp1 = sizeof(pg1);
            void* cp1[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER, &pg1, HIP_LAUNCH_PARAM_BUFFER_SIZE, &szp1, HIP_LAUNCH_PARAM_END};
            HIP_CHECK(hipModuleLaunchKernel(f_pg1, 3, 32, 1, 192, 1, 1, 0, stream, nullptr, cp1));

            d_out_pref.zero();
            struct __attribute__((packed)) { uint64_t a[10]; } pg2 = {{
                uint64_t(d_inter_hs.ptr), uint64_t(d_w2p.ptr), uint64_t(d_s2p.ptr),
                uint64_t(d_eid.ptr), uint64_t(d_goff.ptr), uint64_t(d_gcnt.ptr),
                uint64_t(d_ord.ptr), uint64_t(d_tw.ptr), uint64_t(d_out_pref.ptr), uint64_t(d_lut.ptr)}};
            size_t szp2 = sizeof(pg2);
            void* cp2[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER, &pg2, HIP_LAUNCH_PARAM_BUFFER_SIZE, &szp2, HIP_LAUNCH_PARAM_END};
            HIP_CHECK(hipModuleLaunchKernel(f_pg2, 10, 32, 1, 512, 1, 1, 0, stream, nullptr, cp2));
            HIP_CHECK(hipStreamSynchronize(stream));

            const auto o_ref  = d_out_ref.download();
            const auto o_dec  = d_out_dec.download();
            const auto o_pref = d_out_pref.download();
            const auto st_dec  = compare_f32(o_dec,  o_ref);
            const auto st_pref = compare_f32(o_pref, o_ref);
            const auto st_dp   = compare_f32(o_dec,  o_pref);
            CHECK(st_dec.nonfinite == 0 && st_dec.cos_sim > 0.99999 && st_dec.max_abs < 0.10f,
                  "10F: LIVE .hsaco dec_g1/g2_v22_k6 vs portable MoE: cos=%.6f max_abs=%.5f",
                  st_dec.cos_sim, st_dec.max_abs);
            CHECK(st_pref.nonfinite == 0 && st_pref.cos_sim > 0.99999 && st_pref.max_abs < 0.10f &&
                  st_dp.cos_sim > 0.999999 && st_dp.max_abs < 5e-3f,
                  "10F: LIVE .hsaco prefill mxfp4_g1/g2_atomic_k6 vs portable/dec: cos=%.6f max_abs=%.5f dp_max=%.5f",
                  st_pref.cos_sim, st_pref.max_abs, st_dp.max_abs);

            // 10G. Topology-agnostic 2x288 (TP4) sliced .hsaco MoE vs portable (inter=576) + transpose_groups_bf16!
            {
                constexpr int SLICES = 2, INTER_L = SLICES * INTER, N13_L = 2 * INTER_L;
                std::vector<uint8_t> hw13_f(size_t(E) * N13_L * (K / 2)), hs13_f(size_t(E) * N13_L * (K / 32));
                std::vector<uint8_t> hw2_f (size_t(E) * K * (INTER_L / 2)), hs2_f(size_t(E) * K * (INTER_L / 32));
                for (auto& b : hw13_f) b = static_cast<uint8_t>(rng.randint(0, 256));
                for (auto& b : hs13_f) b = static_cast<uint8_t>(rng.randint(122, 126));
                for (auto& b : hw2_f)  b = static_cast<uint8_t>(rng.randint(0, 256));
                for (auto& b : hs2_f)  b = static_cast<uint8_t>(rng.randint(122, 126));

                GpuBuf<uint8_t> dw13_f(hw13_f.size()), ds13_f(hs13_f.size()), dw2_f(hw2_f.size()), ds2_f(hs2_f.size());
                GpuBuf<uint16_t> d_inter_full(TL * INTER_L);
                GpuBuf<float> d_ref_sl(T * K), d_hs_sl(T * K);
                dw13_f.upload(hw13_f); ds13_f.upload(hs13_f); dw2_f.upload(hw2_f); ds2_f.upload(hs2_f);
                sybila_moe_mxfp4_w1(d_x.ptr, dw13_f.ptr, ds13_f.ptr, d_tid.ptr, d_inter_full.ptr,
                                    T, K, INTER_L, TOPK, SYBILA_MOE_ACT_SWIGLU_CLAMPED, 10.0f, stream);
                sybila_moe_mxfp4_w2_reduce(d_inter_full.ptr, dw2_f.ptr, ds2_f.ptr, d_tid.ptr, d_tw.ptr,
                                           d_ref_sl.ptr, T, K, INTER_L, TOPK, stream);

                d_hs_sl.zero();
                sybila_dsv41_router_topk_plan(
                    d_rlog.ptr, nullptr, d_tid_plan.ptr, d_tw_plan.ptr,
                    d_eid.ptr, d_goff.ptr, d_gcnt.ptr, d_ord.ptr, d_ec.ptr, d_eo.ptr,
                    T, E, TOPK, 1, 8, 64, 1.5f, stream);
                for (int sl = 0; sl < SLICES; ++sl) {
                    std::vector<uint8_t> sw13(size_t(E) * N13 * (K / 2)), ss13(size_t(E) * N13 * (K / 32));
                    std::vector<uint8_t> sw2 (size_t(E) * K * (INTER / 2)), ss2(size_t(E) * K * (INTER / 32));
                    const size_t half_w13_l = size_t(INTER_L) * (K / 2), half_w13_s = size_t(INTER) * (K / 2);
                    const size_t half_s13_l = size_t(INTER_L) * (K / 32), half_s13_s = size_t(INTER) * (K / 32);
                    for (int e = 0; e < E; ++e) {
                        std::memcpy(sw13.data() + e * (2 * half_w13_s),
                                    hw13_f.data() + e * (2 * half_w13_l) + sl * half_w13_s, half_w13_s);
                        std::memcpy(sw13.data() + e * (2 * half_w13_s) + half_w13_s,
                                    hw13_f.data() + e * (2 * half_w13_l) + half_w13_l + sl * half_w13_s, half_w13_s);
                        std::memcpy(ss13.data() + e * (2 * half_s13_s),
                                    hs13_f.data() + e * (2 * half_s13_l) + sl * half_s13_s, half_s13_s);
                        std::memcpy(ss13.data() + e * (2 * half_s13_s) + half_s13_s,
                                    hs13_f.data() + e * (2 * half_s13_l) + half_s13_l + sl * half_s13_s, half_s13_s);
                        for (int r = 0; r < K; ++r) {
                            std::memcpy(sw2.data() + (e * K + r) * (INTER / 2),
                                        hw2_f.data() + (e * K + r) * (INTER_L / 2) + sl * (INTER / 2), INTER / 2);
                            std::memcpy(ss2.data() + (e * K + r) * (INTER / 32),
                                        hs2_f.data() + (e * K + r) * (INTER_L / 32) + sl * (INTER / 32), INTER / 32);
                        }
                    }
                    d_w13.upload(sw13); d_s13.upload(ss13); d_w2.upload(sw2); d_s2.upload(ss2);
                    sybila_prepack_mxfp4_unified(d_w13.ptr, d_s13.ptr, d_w13p.ptr, d_s13p.ptr, E, N13, K, stream);
                    sybila_prepack_mxfp4_unified(d_w2.ptr,  d_s2.ptr,  d_w2p.ptr,  d_s2p.ptr,  E, K, INTER, stream);
                    struct __attribute__((packed)) {
                        uint64_t a[9]; int32_t tl; float lim;
                    } sg1 = {{uint64_t(d_x.ptr), uint64_t(d_w13p.ptr), uint64_t(d_s13p.ptr),
                              uint64_t(d_eid.ptr), uint64_t(d_goff.ptr), uint64_t(d_gcnt.ptr),
                              uint64_t(d_ord.ptr), uint64_t(d_inter_hs.ptr), uint64_t(d_lut.ptr)}, TL, 10.0f};
                    size_t szs1 = sizeof(sg1);
                    void* cs1[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER, &sg1, HIP_LAUNCH_PARAM_BUFFER_SIZE, &szs1, HIP_LAUNCH_PARAM_END};
                    HIP_CHECK(hipModuleLaunchKernel(f_g1, 9, 64, 1, 512, 1, 1, 0, stream, nullptr, cs1));

                    struct __attribute__((packed)) { uint64_t a[10]; } sg2 = {{
                        uint64_t(d_inter_hs.ptr), uint64_t(d_w2p.ptr), uint64_t(d_s2p.ptr),
                        uint64_t(d_eid.ptr), uint64_t(d_goff.ptr), uint64_t(d_gcnt.ptr),
                        uint64_t(d_ord.ptr), uint64_t(d_tw.ptr), uint64_t(d_hs_sl.ptr), uint64_t(d_lut.ptr)}};
                    size_t szs2 = sizeof(sg2);
                    void* cs2[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER, &sg2, HIP_LAUNCH_PARAM_BUFFER_SIZE, &szs2, HIP_LAUNCH_PARAM_END};
                    HIP_CHECK(hipModuleLaunchKernel(f_g2, 40, 64, 1, 128, 1, 1, 0, stream, nullptr, cs2));
                    HIP_CHECK(hipStreamSynchronize(stream));
                }
                const auto st_sl = compare_f32(d_hs_sl.download(), d_ref_sl.download());
                CHECK(st_sl.nonfinite == 0 && st_sl.cos_sim > 0.99999 && st_sl.max_abs < 0.15f,
                      "10G: Topology-agnostic 2x288 sliced .hsaco MoE vs portable (inter=576): cos=%.6f max_abs=%.5f",
                      st_sl.cos_sim, st_sl.max_abs);
            }
        }
        if (m_g1)  (void)hipModuleUnload(m_g1);
        if (m_g2)  (void)hipModuleUnload(m_g2);
        if (m_pg1) (void)hipModuleUnload(m_pg1);
        if (m_pg2) (void)hipModuleUnload(m_pg2);
    }

    // 10H. Generic coalesced group transpose ([T, G, D] <-> [G, T, D]) round-trip bit-exact (ALL backends!)
    {
        constexpr int TG = 11, GG = 4, DG = 1024;
        std::vector<uint16_t> h_src(size_t(TG) * GG * DG);
        for (size_t i = 0; i < h_src.size(); ++i) h_src[i] = static_cast<uint16_t>((i * 131u + 7u) & 0xFFFFu);
        GpuBuf<uint16_t> d_src(h_src.size()), d_mid(h_src.size()), d_out(h_src.size());
        d_src.upload(h_src);
        sybila_transpose_groups_bf16(d_src.ptr, d_mid.ptr, TG, GG, DG, 1, stream);
        sybila_transpose_groups_bf16(d_mid.ptr, d_out.ptr, TG, GG, DG, 0, stream);
        HIP_CHECK(hipStreamSynchronize(stream));
        const auto h_mid = d_mid.download();
        const auto h_out = d_out.download();
        int mid_err = 0;
        for (int g = 0; g < GG; ++g)
            for (int t = 0; t < TG; ++t)
                for (int d = 0; d < DG; ++d)
                    if (h_mid[(size_t(g) * TG + t) * DG + d] != h_src[(size_t(t) * GG + g) * DG + d]) ++mid_err;
        CHECK(mid_err == 0 && h_out == h_src,
              "10H: sybila_transpose_groups_bf16 [T,G,D]<->[G,T,D] bit-exact (mid_err=%d)", mid_err);
    }

    // 10I. sybila_overlay_visual_embeds_bf16 (vec8 H=5120 + scalar H=13, mixed text -1 & image >=0)
    {
        for (int H : {5120, 13}) {
            constexpr int T = 5, NVIS = 3;
            std::vector<uint16_t> h_hid(size_t(T) * H), h_vis(size_t(NVIS) * H);
            for (size_t i = 0; i < h_hid.size(); ++i) h_hid[i] = static_cast<uint16_t>(0x3F80u + (i & 31u));
            for (size_t i = 0; i < h_vis.size(); ++i) h_vis[i] = static_cast<uint16_t>(0x4100u + (i & 63u));
            const std::vector<int32_t> h_vmap = {-1, 2, -1, 0, 1};
            std::vector<uint16_t> h_ref = h_hid;
            for (int t = 0; t < T; ++t) {
                if (h_vmap[t] >= 0) {
                    std::memcpy(h_ref.data() + size_t(t) * H,
                                h_vis.data() + size_t(h_vmap[t]) * H,
                                size_t(H) * sizeof(uint16_t));
                }
            }
            GpuBuf<uint16_t> d_hid(h_hid.size()), d_vis(h_vis.size());
            GpuBuf<int32_t>  d_vmap(T);
            d_hid.upload(h_hid); d_vis.upload(h_vis); d_vmap.upload(h_vmap);
            sybila_overlay_visual_embeds_bf16(d_vis.ptr, d_vmap.ptr, d_hid.ptr, T, H, stream);
            HIP_CHECK(hipStreamSynchronize(stream));
            const auto g_hid = d_hid.download();
            CHECK(g_hid == h_ref, "10I: sybila_overlay_visual_embeds_bf16 H=%d bit-exact", H);
        }
    }

    // 10J. sybila_dsv41_router_topk_vl (text vs VL bias selection + HSACO tile plan!)
    {
        constexpr int T = 4, E = 384, TOPK = 6, SP = 2;
        std::vector<float> h_part(size_t(SP) * T * E, 0.0f);
        for (int s = 0; s < SP; ++s)
            for (int t = 0; t < T; ++t)
                for (int e = 0; e < E; ++e)
                    h_part[(size_t(s) * T + t) * E + e] = rng.uniform(-0.2f, 0.2f);
        std::vector<float> h_bt(E, 0.0f), h_bvl(E, 0.0f);
        // Strongly bias text tokens toward experts 10..15 and VL tokens toward experts 200..205!
        // Gap 1.0f > max 2-split noise diff (0.8f) so exact TopK order is deterministic under any RNG state.
        for (int k = 0; k < TOPK; ++k) {
            h_bt[10 + k]   = 12.0f - float(k) * 1.0f;
            h_bvl[200 + k] = 12.0f - float(k) * 1.0f;
        }
        const std::vector<int32_t> h_vmap = {-1, 0, 5, -1}; // t=0,3 text; t=1,2 image

        GpuBuf<float>   d_part(h_part.size()), d_bt(E), d_bvl(E), d_tw(T * TOPK);
        GpuBuf<int32_t> d_vmap(T), d_tid(T * TOPK), d_eid(64), d_goff(64), d_gcnt(64), d_ord(T * TOPK);
        GpuBuf<int32_t> d_ec(E), d_eo(E + 1);
        d_part.upload(h_part); d_bt.upload(h_bt); d_bvl.upload(h_bvl); d_vmap.upload(h_vmap);
        sybila_dsv41_router_topk_vl(
            d_part.ptr, d_bt.ptr, d_bvl.ptr, d_vmap.ptr,
            d_tid.ptr, d_tw.ptr, d_eid.ptr, d_goff.ptr, d_gcnt.ptr, d_ord.ptr, d_ec.ptr, d_eo.ptr,
            T, E, TOPK, SP, 8, 64, 1.5f, stream);
        HIP_CHECK(hipStreamSynchronize(stream));
        const auto g_tid = d_tid.download();
        const auto g_tw  = d_tw.download();
        const auto g_eo  = d_eo.download();
        bool ok = (g_eo[E] == T * TOPK);
        for (int t = 0; t < T; ++t) {
            const int base_e = (h_vmap[t] >= 0) ? 200 : 10;
            float wsum = 0.0f;
            for (int k = 0; k < TOPK; ++k) {
                if (g_tid[t * TOPK + k] != base_e + k) ok = false;
                wsum += g_tw[t * TOPK + k];
            }
            if (std::fabs(wsum - 1.5f) > 1e-4f) ok = false;
        }
        CHECK(ok, "10J: sybila_dsv41_router_topk_vl text(10..15) vs VL(200..205) bias & tile plan");
    }

    // 10K. Two-level L20 -> L24 candidate block pre-filtering (ctx=24576 > 16384!)
    {
        constexpr int R = 2, CTX = 24576, BS = 8, TOPK_B = 2048;
        std::vector<float> h_l20(size_t(R) * CTX, -10.0f);
        std::vector<float> h_l24(size_t(R) * CTX, 5.0f);
        // Mark 100 distinct blocks per row high on L20 (plus newest block 3071 auto-pinned)
        for (int r = 0; r < R; ++r) {
            for (int b = 0; b < 3000; ++b) {
                h_l20[size_t(r) * CTX + b * BS] = (b < 2047) ? (10.0f + float(b) * 0.001f) : -50.0f;
            }
            // Block 2500 has high L24 logit but LOW L20 logit -> MUST be masked to -inf!
            for (int j = 0; j < BS; ++j) h_l24[size_t(r) * CTX + 2500 * BS + j] = 999.0f;
        }
        GpuBuf<float>   d_l20(h_l20.size()), d_l24(h_l24.size());
        GpuBuf<int32_t> d_sl(R), d_cands(R * TOPK_B);
        d_l20.upload(h_l20); d_l24.upload(h_l24); d_sl.upload({CTX, CTX});
        sybila_mla_candidate_blocks_2048(d_l20.ptr, d_sl.ptr, d_cands.ptr, R, CTX, 1, BS, TOPK_B, stream);
        sybila_mla_mask_logits_candidates(d_l24.ptr, d_sl.ptr, d_cands.ptr, R, CTX, BS, TOPK_B, stream);
        HIP_CHECK(hipStreamSynchronize(stream));
        const auto g_l24 = d_l24.download();
        bool ok = true;
        for (int r = 0; r < R; ++r) {
            // Candidate block 0 & newest block 3071 MUST survive with 5.0f!
            if (g_l24[size_t(r) * CTX + 0] != 5.0f) ok = false;
            if (g_l24[size_t(r) * CTX + (CTX - 1)] != 5.0f) ok = false;
            // Non-candidate block 2500 MUST be masked to -INFINITY!
            for (int j = 0; j < BS; ++j) {
                const float v = g_l24[size_t(r) * CTX + 2500 * BS + j];
                if (!(std::isinf(v) && v < 0.0f)) ok = false;
            }
        }
        CHECK(ok, "10K: sybila_mla_candidate_blocks_2048 + mla_mask_logits_candidates (ctx=24576 > 16384)");
    }

    // 10L. LIVE .hsaco Shared-Expert SwiGLU clamp (swiglu_limit=10.0 on m8 & m16 fswiglu_v22_kp!)
    if (std::strcmp(sybila_kernel_active_backend(), "gfx90a") == 0) {
        const std::string hsaco_dir = "./hsaco/gfx90a";
        for (const char* stem : {"mxfp8_nt1_576x5120_w4_g5_m8_fswiglu_v22_kp",
                                 "mxfp8_nt1_576x5120_w4_g5_m16_fswiglu_v22_kp"}) {
            hipModule_t mod = nullptr;
            if (hipModuleLoad(&mod, (hsaco_dir + "/" + stem + ".hsaco").c_str()) == hipSuccess && mod) {
                hipFunction_t fn = nullptr;
                HIP_CHECK(hipModuleGetFunction(&fn, mod, stem));
                constexpr int M = 2, N = 576, HALF = 288, K = 5120;
                std::vector<uint16_t> h_x(M * K, f32_to_bf16_rne(0.0f));
                for (int m = 0; m < M; ++m)
                    for (int k = 0; k < 32; ++k) h_x[m * K + k] = f32_to_bf16_rne(1.0f);
                // E4M3FN: 0x38 = +1.0f, 0xB8 = -1.0f; UE8M0: 127 = 2^0 = 1.0f
                std::vector<uint8_t> h_w(size_t(N) * K, 0u), h_s(size_t(N) * (K / 32), 127u);
                // col 0: gate=+32 -> clamp(10), up=+32 -> clamp(+10) => silu(10)*10 ≈ +99.9955
                for (int k = 0; k < 32; ++k) {
                    h_w[0 * K + k]        = 0x38u;
                    h_w[(HALF + 0) * K + k] = 0x38u;
                    // col 1: gate=+32 -> clamp(10), up=-32 -> clamp(-10) => silu(10)*(-10) ≈ -99.9955
                    h_w[1 * K + k]        = 0x38u;
                    h_w[(HALF + 1) * K + k] = 0xB8u;
                }
                // col 2: unclamped region: gate=+1.0, up=+2.0 => silu(1)*2 ≈ +1.4621
                h_w[2 * K + 0]          = 0x38u;
                h_w[(HALF + 2) * K + 0] = 0x38u;
                h_w[(HALF + 2) * K + 1] = 0x38u;

                GpuBuf<uint16_t> d_x(h_x.size()), d_out(M * HALF);
                GpuBuf<uint8_t>  d_w(h_w.size()), d_s(h_s.size()), d_wp(h_w.size()), d_sp(h_s.size());
                GpuBuf<float>    d_part(5 * 16 * N);
                GpuBuf<uint32_t> d_done(64);
                d_x.upload(h_x); d_w.upload(h_w); d_s.upload(h_s); d_done.zero();
                sybila_prepack_mxfp8_nt1(d_w.ptr, d_s.ptr, d_wp.ptr, d_sp.ptr, N, K, stream);

                struct __attribute__((packed)) {
                    uint64_t x, w_p, s_p, out_ptr;
                    int32_t M, pad;
                    uint64_t partial_ptr, done_cnt_ptr;
                } fa{uint64_t(d_x.ptr), uint64_t(d_wp.ptr), uint64_t(d_sp.ptr),
                     uint64_t(d_out.ptr), M, 0, uint64_t(d_part.ptr), uint64_t(d_done.ptr)};
                size_t szf = sizeof(fa);
                void* cf[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER, &fa, HIP_LAUNCH_PARAM_BUFFER_SIZE, &szf, HIP_LAUNCH_PARAM_END};
                HIP_CHECK(hipModuleLaunchKernel(fn, 36, 5, 1, 256, 1, 1, 0, stream, nullptr, cf));
                HIP_CHECK(hipStreamSynchronize(stream));
                const auto g_out = d_out.download();
                const float v0 = bf16_to_f32(g_out[0]);
                const float v1 = bf16_to_f32(g_out[1]);
                const float v2 = bf16_to_f32(g_out[2]);
                const bool ok = (std::fabs(v0 - 100.0f) < 1.0f) &&
                                (std::fabs(v1 + 100.0f) < 1.0f) &&
                                (std::fabs(v2 - 1.462f) < 0.05f);
                CHECK(ok, "10L: LIVE .hsaco %s swiglu_limit=10 clamp: v0=%.3f v1=%.3f v2=%.3f",
                      stem, v0, v1, v2);
                (void)hipModuleUnload(mod);
            }
        }
    }
}

} // namespace

int main() {
    int dev_count = 0;
    HIP_CHECK(hipGetDeviceCount(&dev_count));
    hipDeviceProp_t prop{};
    HIP_CHECK(hipGetDeviceProperties(&prop, 0));
    std::printf("=== sybila_core Arch Kernel GPU Suite ===\n");
    std::printf("Visible devices: %d | Dev 0: %s (%s)\n", dev_count, prop.name, prop.gcnArchName);

    hipStream_t stream = nullptr;
    HIP_CHECK(hipStreamCreate(&stream));

    test_gdp(stream);
    test_dsa(stream);
    test_gdn(stream);
    test_qsa(stream);
    test_ple(stream);
    test_mla(stream);
    test_engram(stream);
    test_pp_stage_split(stream);
    test_security_hardening_arch(stream);
    test_dsv41_gfx90a_hsaco_ops(stream);

    HIP_CHECK(hipStreamDestroy(stream));

    std::printf("=== RESULT: %d PASSED, %d FAILED ===\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
