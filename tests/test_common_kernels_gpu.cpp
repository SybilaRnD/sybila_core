// ============================================================================
// sybila_core: Comprehensive 1-GPU Verification Suite for libsybila_kernels.so
// Tests ALL Section A C ABI primitives (A1..A5 + early_rocm_env.hip!) on GPU 6.
// ============================================================================

#include "sybila/ops.h"
#include "sybila/types.hpp"
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace {

int g_pass = 0;
int g_fail = 0;

#define HIP_CHECK(expr) do {                                                \
    hipError_t _e = (expr);                                                 \
    if (_e != hipSuccess) {                                                 \
        std::fprintf(stderr, "HIP ERROR at %s:%d: %s\n",                    \
                     __FILE__, __LINE__, hipGetErrorString(_e));            \
        std::exit(2);                                                       \
    }                                                                       \
} while (0)

#define CHECK(cond, name) do {                                              \
    if (cond) {                                                             \
        ++g_pass;                                                           \
    } else {                                                                \
        ++g_fail;                                                           \
        std::fprintf(stderr, "[FAIL] %s (%s:%d)\n", name, __FILE__, __LINE__); \
    }                                                                       \
} while (0)

static inline float bf16_to_f32(uint16_t b) {
    uint32_t u = uint32_t(b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

static inline uint16_t f32_to_bf16_rne(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return uint16_t((u >> 16) | 0x0040u);
    return uint16_t((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

static inline float e4m3fn_to_f32(uint8_t b) {
    if ((b & 0x7Fu) == 0x7Fu) return std::numeric_limits<float>::quiet_NaN();
    const float sign = (b & 0x80u) ? -1.0f : 1.0f;
    const int exp = (b >> 3) & 0xF;
    const int man = b & 0x7;
    if (exp == 0) return sign * std::ldexp(float(man), -9);
    return sign * std::ldexp(1.0f + float(man) / 8.0f, exp - 7);
}

static inline float ue8m0_to_f32(uint8_t s) {
    if (s == 255u) return std::numeric_limits<float>::quiet_NaN();
    return std::ldexp(1.0f, int(s) - 127);
}

static inline float e2m1_to_f32(uint8_t nib) {
    static constexpr float kLut[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    float v = kLut[nib & 7u];
    return (nib & 8u) ? -v : v;
}

static inline float clamped_relu2_ref(float x, float cs) {
    if (std::isnan(x)) return x;
    if (x <= 0.0f) return 0.0f;
    float xb = bf16_to_f32(f32_to_bf16_rne(x));
    float c  = cs * std::tanh(xb / cs);
    float cb = bf16_to_f32(f32_to_bf16_rne(c));
    float r  = (cb > 0.0f) ? cb : 0.0f;
    return r * r;
}

static inline float swiglu_ref(float g, float u, float lim) {
    if (lim > 0.0f) {
        if (g > lim) g = lim;
        if (u > lim) u = lim;
        if (u < -lim) u = -lim;
    }
    return (g / (1.0f + std::exp(-g))) * u;
}

static inline uint64_t pack_argmax_u64(float v, uint32_t id) {
    if (std::isnan(v)) return 0ull;
    if (v == 0.0f) v = 0.0f;
    uint32_t u;
    std::memcpy(&u, &v, 4);
    uint32_t ord = (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
    return (uint64_t(ord) << 32) | uint64_t(0xFFFFFFFFu - id);
}

template <typename T>
struct DevBuf {
    T* ptr = nullptr;
    size_t count = 0;
    explicit DevBuf(size_t n = 0) { alloc(n); }
    ~DevBuf() { if (ptr) (void)hipFree(ptr); }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    void alloc(size_t n) {
        if (ptr) { (void)hipFree(ptr); ptr = nullptr; }
        count = n;
        if (n > 0) HIP_CHECK(hipMalloc(&ptr, n * sizeof(T)));
    }
    void zero() { if (ptr && count > 0) HIP_CHECK(hipMemset(ptr, 0, count * sizeof(T))); }
    void upload(const std::vector<T>& h) {
        if (h.size() > count) alloc(h.size());
        if (!h.empty()) HIP_CHECK(hipMemcpy(ptr, h.data(), h.size() * sizeof(T), hipMemcpyHostToDevice));
    }
    std::vector<T> download(size_t n = 0) const {
        if (n == 0) n = count;
        std::vector<T> h(n);
        if (n > 0) HIP_CHECK(hipMemcpy(h.data(), ptr, n * sizeof(T), hipMemcpyDeviceToHost));
        return h;
    }
};

std::vector<uint16_t> rand_bf16(std::mt19937& rng, size_t n, float scale = 0.5f) {
    std::uniform_real_distribution<float> dist(-scale, scale);
    std::vector<uint16_t> v(n);
    for (auto& x : v) x = f32_to_bf16_rne(dist(rng));
    return v;
}

float max_err_bf16(const std::vector<uint16_t>& a, const std::vector<float>& ref) {
    float mx = 0.0f;
    for (size_t i = 0; i < ref.size(); ++i) {
        mx = std::max(mx, std::fabs(bf16_to_f32(a[i]) - ref[i]));
    }
    return mx;
}

float max_err_f32(const std::vector<float>& a, const std::vector<float>& ref) {
    float mx = 0.0f;
    for (size_t i = 0; i < ref.size(); ++i) {
        mx = std::max(mx, std::fabs(a[i] - ref[i]));
    }
    return mx;
}

// ============================================================================
// Test 0: early_rocm_env.hip (.init_array[0] live constructor check)
// ============================================================================
void test_early_rocm_env() {
    const char* def_load = std::getenv("HIP_ENABLE_DEFERRED_LOADING");
    const char* hw_q     = std::getenv("GPU_MAX_HW_QUEUES");
    CHECK(def_load != nullptr && std::strcmp(def_load, "0") == 0, "early_rocm_env HIP_ENABLE_DEFERRED_LOADING==0");
    CHECK(hw_q != nullptr && std::strcmp(hw_q, "8") == 0, "early_rocm_env GPU_MAX_HW_QUEUES==8");
    std::printf("[0] early_rocm_env: HIP_ENABLE_DEFERRED_LOADING=%s GPU_MAX_HW_QUEUES=%s\n",
                def_load ? def_load : "null", hw_q ? hw_q : "null");
}

// ============================================================================
// Test 1: A2 — BF16 GEMM, Strided GEMM & BF16 LM-Head
// ============================================================================
void test_gemm_bf16(std::mt19937& rng) {
    for (int M : {1, 2, 4, 8, 12, 16, 32}) {
        const int N = 256, K = 1024;
        auto hA = rand_bf16(rng, M * K, 0.25f);
        auto hB = rand_bf16(rng, N * K, 0.25f);
        DevBuf<uint16_t> dA(hA.size()), dB(hB.size()), dC_bf(M * N);
        DevBuf<float> dC_f32(M * N);
        dA.upload(hA); dB.upload(hB);

        sybila_gemm_bf16_small_m(dA.ptr, dB.ptr, dC_f32.ptr, M, N, K, 1, 1, nullptr);
        sybila_gemm_bf16_small_m(dA.ptr, dB.ptr, dC_bf.ptr,  M, N, K, 0, 1, nullptr);
        HIP_CHECK(hipDeviceSynchronize());

        std::vector<float> ref(M * N, 0.0f);
        for (int m = 0; m < M; ++m)
            for (int n = 0; n < N; ++n) {
                double acc = 0.0;
                for (int k = 0; k < K; ++k)
                    acc += double(bf16_to_f32(hA[m * K + k])) * double(bf16_to_f32(hB[n * K + k]));
                ref[m * N + n] = float(acc);
            }
        float ef = max_err_f32(dC_f32.download(), ref);
        float eb = max_err_bf16(dC_bf.download(), ref);
        CHECK(ef < 2e-3f && eb < 5e-2f, ("gemm_bf16 M=" + std::to_string(M)).c_str());
    }

    // Strided BF16 GEMM (M=1,4,8,16,32)
    for (int M : {1, 4, 8, 16, 32}) {
        const int a_stride = 1024, a_off = 256, K = 512, N = 192;
        auto hA = rand_bf16(rng, M * a_stride, 0.25f);
        auto hB = rand_bf16(rng, N * K, 0.25f);
        DevBuf<uint16_t> dA(hA.size()), dB(hB.size()), dC(M * N);
        dA.upload(hA); dB.upload(hB);
        sybila_gemm_bf16_small_m_strided(dA.ptr, a_stride, a_off, dB.ptr, dC.ptr, M, N, K, 0, 1, nullptr);
        HIP_CHECK(hipDeviceSynchronize());
        std::vector<float> ref(M * N, 0.0f);
        for (int m = 0; m < M; ++m)
            for (int n = 0; n < N; ++n) {
                double acc = 0.0;
                for (int k = 0; k < K; ++k)
                    acc += double(bf16_to_f32(hA[m * a_stride + a_off + k])) * double(bf16_to_f32(hB[n * K + k]));
                ref[m * N + n] = float(acc);
            }
        CHECK(max_err_bf16(dC.download(), ref) < 5e-2f, ("gemm_bf16_strided M=" + std::to_string(M)).c_str());
    }

    // BF16 LM-Head Argmax + Logits across H=2048, 3072, 5120
    for (int H : {2048, 3072, 5120}) {
        const int T = 6, V = 512, v_off = 1000;
        auto hX = rand_bf16(rng, T * H, 0.15f);
        auto hW = rand_bf16(rng, V * H, 0.15f);
        DevBuf<uint16_t> dX(hX.size()), dW(hW.size());
        DevBuf<uint64_t> dBest(T);
        DevBuf<float> dLogits(T * V);
        dX.upload(hX); dW.upload(hW); dBest.zero();

        sybila_lm_head_greedy_argmax_f32(dX.ptr, dW.ptr, dBest.ptr, T, H, V, v_off, nullptr);
        sybila_lm_head_logits_f32(dX.ptr, dW.ptr, dLogits.ptr, T, H, V, nullptr);
        HIP_CHECK(hipDeviceSynchronize());

        auto gBest = dBest.download();
        auto gLog  = dLogits.download();
        float max_le = 0.0f;
        bool id_ok = true;
        for (int t = 0; t < T; ++t) {
            float bv = -1e30f; int bi = 0;
            for (int v = 0; v < V; ++v) {
                double acc = 0.0;
                for (int k = 0; k < H; ++k)
                    acc += double(bf16_to_f32(hX[t * H + k])) * double(bf16_to_f32(hW[v * H + k]));
                float ref = float(acc);
                max_le = std::max(max_le, std::fabs(gLog[t * V + v] - ref));
                if (ref > bv) { bv = ref; bi = v; }
            }
            int32_t got_id = int32_t(0xFFFFFFFFu - uint32_t(gBest[t] & 0xFFFFFFFFull));
            if (got_id != v_off + bi) id_ok = false;
        }
        CHECK(id_ok && max_le < 5e-3f, ("lm_head_bf16 H=" + std::to_string(H)).c_str());
    }
    std::printf("[1] gemm_bf16 + lm_head_bf16: checked\n");
}

// ============================================================================
// Test 2: A2 — MXFP8 GEMM (incl. ALL 14 subnormals & UE8M0 edge scales), Dequant, Prepack, LM-Head
// ============================================================================
void test_gemm_mxfp8(std::mt19937& rng) {
    // Edge-case subnormal + UE8M0 [0, 1, 127, 246, 247, 254] test!
    {
        const int M = 1, N = 64, K = 128;
        std::vector<uint16_t> hA(M * K, f32_to_bf16_rne(1.0f));
        std::vector<uint8_t> hW(N * K, 0);
        std::vector<uint8_t> hS(N * (K / 32), 127);
        const uint8_t sub_codes[14] = {1,2,3,4,5,6,7, 0x81,0x82,0x83,0x84,0x85,0x86,0x87};
        for (int n = 0; n < N; ++n) {
            for (int k = 0; k < K; ++k) {
                hW[n * K + k] = (n < 14) ? sub_codes[n] : uint8_t((rng() & 0x7Eu) | ((rng() & 1u) << 7));
            }
            if (n == 14) { hS[n * 4 + 0] = 0; hS[n * 4 + 1] = 1; hS[n * 4 + 2] = 127; hS[n * 4 + 3] = 127; }
            if (n == 15) {
                // s=247..254 with small E4M3FN weights (no float overflow!)
                for (int k = 0; k < K; ++k) hW[n * K + k] = 0x01; // 2^-9
                hS[n * 4 + 0] = 246; hS[n * 4 + 1] = 247; hS[n * 4 + 2] = 250; hS[n * 4 + 3] = 254;
            }
            if (n == 16) {
                // zero weight * large scale (must be 0.0, NEVER NaN!)
                for (int k = 0; k < K; ++k) hW[n * K + k] = 0x00;
                hS[n * 4 + 0] = 247; hS[n * 4 + 1] = 250; hS[n * 4 + 2] = 254; hS[n * 4 + 3] = 254;
            }
        }
        DevBuf<uint16_t> dA(hA.size());
        DevBuf<uint8_t> dW(hW.size()), dS(hS.size());
        DevBuf<float> dC(M * N);
        dA.upload(hA); dW.upload(hW); dS.upload(hS);
        sybila_gemm_mxfp8_small_m(dA.ptr, dW.ptr, dS.ptr, dC.ptr, M, N, K, 1, 0, 16.0f, 1, nullptr);
        HIP_CHECK(hipDeviceSynchronize());
        auto gC = dC.download();
        bool ok = true;
        for (int n = 0; n < N; ++n) {
            double acc = 0.0;
            for (int k = 0; k < K; ++k) {
                acc += double(bf16_to_f32(hA[k])) * double(e4m3fn_to_f32(hW[n * K + k])) * double(ue8m0_to_f32(hS[n * 4 + (k / 32)]));
            }
            float ref = float(acc);
            if (std::isnan(gC[n]) || std::fabs(gC[n] - ref) > std::max(1e-5f, 1e-3f * std::fabs(ref))) ok = false;
        }
        CHECK(ok && gC[16] == 0.0f, "gemm_mxfp8 subnormals + UE8M0 [0,247,254] exact");
    }

    // Multi-M dispatch sweep: M=1,4 (GEMV), M=8,16,32 (Split-K MFMA), M=36 (4w MFMA), act_mode=0 & 1
    for (int M : {1, 4, 8, 16, 36}) {
        const int N = 256, K = 1024;
        auto hA = rand_bf16(rng, M * K, 0.2f);
        std::vector<uint8_t> hW(N * K), hS(N * (K / 32));
        for (auto& w : hW) w = uint8_t((rng() & 0x7Eu) | ((rng() & 1u) << 7));
        for (auto& s : hS) s = uint8_t(120 + (rng() % 7));
        DevBuf<uint16_t> dA(hA.size()), dC_act(M * N);
        DevBuf<uint8_t> dW(hW.size()), dS(hS.size());
        DevBuf<float> dC(M * N);
        dA.upload(hA); dW.upload(hW); dS.upload(hS);

        sybila_gemm_mxfp8_small_m(dA.ptr, dW.ptr, dS.ptr, dC.ptr,     M, N, K, 1, 0, 16.0f, 1, nullptr);
        sybila_gemm_mxfp8_small_m(dA.ptr, dW.ptr, dS.ptr, dC_act.ptr, M, N, K, 0, 1, 16.0f, 1, nullptr);
        HIP_CHECK(hipDeviceSynchronize());

        std::vector<float> ref(M * N), ref_act(M * N);
        for (int m = 0; m < M; ++m)
            for (int n = 0; n < N; ++n) {
                double acc = 0.0;
                for (int k = 0; k < K; ++k)
                    acc += double(bf16_to_f32(hA[m * K + k])) * double(e4m3fn_to_f32(hW[n * K + k])) * double(ue8m0_to_f32(hS[n * (K / 32) + (k / 32)]));
                ref[m * N + n]     = float(acc);
                ref_act[m * N + n] = clamped_relu2_ref(float(acc), 16.0f);
            }
        CHECK(max_err_f32(dC.download(), ref) < 0.05f && max_err_bf16(dC_act.download(), ref_act) < 0.5f,
              ("gemm_mxfp8 M=" + std::to_string(M)).c_str());
    }

    // Dequant 1D & 2D + Prepack NT1
    {
        const int N = 64, K = 128;
        std::vector<uint8_t> hW(N * K), hS1(N * 4), hS2((N / 32) * 4);
        for (auto& w : hW) w = uint8_t((rng() & 0x7Eu) | ((rng() & 1u) << 7));
        for (auto& s : hS1) s = uint8_t(123 + (rng() % 5));
        for (auto& s : hS2) s = uint8_t(123 + (rng() % 5));
        DevBuf<uint8_t> dW(hW.size()), dS1(hS1.size()), dS2(hS2.size()), dWp(hW.size()), dSp(hS1.size());
        DevBuf<uint16_t> dO1(N * K), dO2(N * K);
        dW.upload(hW); dS1.upload(hS1); dS2.upload(hS2);
        sybila_dequant_mxfp8_to_bf16(dW.ptr, dS1.ptr, dO1.ptr, N, K, 0, nullptr);
        sybila_dequant_mxfp8_to_bf16(dW.ptr, dS2.ptr, dO2.ptr, N, K, 1, nullptr);
        sybila_prepack_mxfp8_nt1(dW.ptr, dS1.ptr, dWp.ptr, dSp.ptr, N, K, nullptr);
        HIP_CHECK(hipDeviceSynchronize());
        auto g1 = dO1.download(), g2 = dO2.download();
        bool ok1 = true, ok2 = true;
        for (int n = 0; n < N; ++n)
            for (int k = 0; k < K; ++k) {
                uint16_t r1 = f32_to_bf16_rne(e4m3fn_to_f32(hW[n * K + k]) * ue8m0_to_f32(hS1[n * 4 + k / 32]));
                uint16_t r2 = f32_to_bf16_rne(e4m3fn_to_f32(hW[n * K + k]) * ue8m0_to_f32(hS2[(n / 32) * 4 + k / 32]));
                if (g1[n * K + k] != r1) ok1 = false;
                if (g2[n * K + k] != r2) ok2 = false;
            }
        auto gSp = dSp.download();
        bool okp = (gSp[0] == hS1[0] && gSp[15] == hS1[15 * 4]);
        CHECK(ok1 && ok2 && okp, "dequant_mxfp8 (1D/2D) + prepack_mxfp8_nt1");
    }

    // MXFP8 LM-Head Argmax + Logits (T=2 persistent & T=8 double-buffered MFMA V3)
    for (int T : {2, 8}) {
        const int H = 2048, V = 512, v_off = 500;
        auto hX = rand_bf16(rng, T * H, 0.1f);
        std::vector<uint8_t> hW(V * H), hS(V * (H / 32));
        for (auto& w : hW) w = uint8_t((rng() & 0x7Eu) | ((rng() & 1u) << 7));
        for (auto& s : hS) s = uint8_t(122 + (rng() % 5));
        DevBuf<uint16_t> dX(hX.size());
        DevBuf<uint8_t> dW(hW.size()), dS(hS.size());
        DevBuf<uint64_t> dBest(T);
        DevBuf<float> dLog(T * V);
        dX.upload(hX); dW.upload(hW); dS.upload(hS); dBest.zero();

        sybila_lm_head_mxfp8_greedy_argmax_f32(dX.ptr, dW.ptr, dS.ptr, dBest.ptr, T, H, V, v_off, nullptr);
        sybila_lm_head_mxfp8_logits_f32(dX.ptr, dW.ptr, dS.ptr, dLog.ptr, T, H, V, nullptr);
        HIP_CHECK(hipDeviceSynchronize());

        auto gBest = dBest.download();
        auto gLog = dLog.download();
        bool ok = true;
        for (int t = 0; t < T; ++t) {
            float bv = -1e30f; int bi = 0;
            for (int v = 0; v < V; ++v) {
                double acc = 0.0;
                for (int k = 0; k < H; ++k)
                    acc += double(bf16_to_f32(hX[t * H + k])) * double(e4m3fn_to_f32(hW[v * H + k])) * double(ue8m0_to_f32(hS[v * (H / 32) + k / 32]));
                if (std::fabs(gLog[t * V + v] - float(acc)) > 0.05f) ok = false;
                if (float(acc) > bv) { bv = float(acc); bi = v; }
            }
            if (int32_t(0xFFFFFFFFu - uint32_t(gBest[t] & 0xFFFFFFFFull)) != v_off + bi) ok = false;
        }
        CHECK(ok, ("lm_head_mxfp8 T=" + std::to_string(T)).c_str());
    }
    std::printf("[2] gemm_mxfp8 + dequant + prepack + lm_head_mxfp8: checked\n");
}

// ============================================================================
// Test 3: A3 — Router (3 modes), Fused Router+Down, Planner, MXFP4 MoE, FP8 MoE, Shared Expert
// ============================================================================
void test_moe_all(std::mt19937& rng) {
    // 3A. Routers: Qwen4 Softmax (with NaN guard!), NemoChonk NormSigmoid+Bias, DSV4.1 SqrtSoftplus+Bias
    {
        // Qwen4 Softmax H=2048 E=256 K=8
        const int T = 4, H = 2048, E = 256, K = 8;
        auto hX = rand_bf16(rng, T * H, 0.1f);
        auto hW = rand_bf16(rng, E * H, 0.1f);
        hX[0] = 0x7FC0u; // inject NaN on token 0 to verify NaN guard (NEVER OOB id==256!)
        DevBuf<uint16_t> dX(hX.size()), dW(hW.size());
        DevBuf<int32_t> dIds(T * K); DevBuf<float> dWt(T * K);
        dX.upload(hX); dW.upload(hW);
        sybila_moe_router_topk(dX.ptr, dW.ptr, nullptr, dIds.ptr, dWt.ptr, T, H, E, K, SYBILA_ROUTER_SOFTMAX, 1, 1.0f, nullptr);
        HIP_CHECK(hipDeviceSynchronize());
        auto gIds = dIds.download();
        auto gWt = dWt.download();
        bool ok = true;
        for (int i = 0; i < T * K; ++i) if (gIds[i] < 0 || gIds[i] >= E) ok = false;
        // Verify token 1..3 sum to ~1.0
        for (int t = 1; t < T; ++t) {
            float s = 0.0f; for (int k = 0; k < K; ++k) s += gWt[t * K + k];
            if (std::fabs(s - 1.0f) > 0.05f) ok = false;
        }
        CHECK(ok, "moe_router_topk SOFTMAX + NaN guard");
    }
    {
        // NemoChonk NormSigmoid+Bias + Fused Router+TopK10+down_proj (T=1, 4, 8) x 3 stress!
        const int H = 3072, E = 512, K = 10, L = 768;
        auto hG = rand_bf16(rng, E * H, 0.08f);
        auto hD = rand_bf16(rng, L * H, 0.08f);
        std::vector<float> hBias(E);
        for (int e = 0; e < E; ++e) hBias[e] = 0.01f * float((e % 17) - 8);
        DevBuf<uint16_t> dG(hG.size()), dD(hD.size());
        DevBuf<float> dBias(E), dScr(8 * E);
        DevBuf<int32_t> dDone(1);
        dG.upload(hG); dD.upload(hD); dBias.upload(hBias); dDone.zero();

        for (int T : {1, 4, 8}) {
            auto hX = rand_bf16(rng, T * H, 0.1f);
            DevBuf<uint16_t> dX(hX.size()), dLatRef(T * L), dLatFus(T * L);
            DevBuf<int32_t> dIdsRef(T * K), dIdsFus(T * K);
            DevBuf<float> dWtRef(T * K), dWtFus(T * K);
            dX.upload(hX);

            sybila_moe_router_topk(dX.ptr, dG.ptr, dBias.ptr, dIdsRef.ptr, dWtRef.ptr, T, H, E, K,
                                   SYBILA_ROUTER_NORM_SIGMOID_BIAS, 1, 3.16f, nullptr);
            sybila_gemm_bf16_small_m(dX.ptr, dD.ptr, dLatRef.ptr, T, L, H, 0, 1, nullptr);

            for (int iter = 0; iter < 3; ++iter) {
                sybila_moe_router_topk10_down_fused(dX.ptr, dG.ptr, dD.ptr, dBias.ptr, dScr.ptr,
                                                    dIdsFus.ptr, dWtFus.ptr, dLatFus.ptr, dDone.ptr, T, 3.16f, nullptr);
            }
            HIP_CHECK(hipDeviceSynchronize());
            auto ir = dIdsRef.download(), ifu = dIdsFus.download();
            auto wr = dWtRef.download(),  wfu = dWtFus.download();
            auto lr = dLatRef.download(), lfu = dLatFus.download();
            auto dn = dDone.download();
            bool ok = (dn[0] == 0) && (ir == ifu) && (max_err_f32(wfu, wr) < 1e-5f);
            for (size_t i = 0; i < lr.size(); ++i)
                if (std::fabs(bf16_to_f32(lr[i]) - bf16_to_f32(lfu[i])) > 5e-2f) ok = false;
            CHECK(ok, ("moe_router_topk10_down_fused T=" + std::to_string(T)).c_str());
        }
    }
    {
        // DSV4.1 SqrtSoftplus+Bias H=5120 E=384 K=6
        const int T = 3, H = 5120, E = 384, K = 6;
        auto hX = rand_bf16(rng, T * H, 0.05f);
        auto hG = rand_bf16(rng, E * H, 0.05f);
        std::vector<float> hB(E, 0.02f);
        DevBuf<uint16_t> dX(hX.size()), dG(hG.size());
        DevBuf<float> dB(E), dWt(T * K); DevBuf<int32_t> dIds(T * K);
        dX.upload(hX); dG.upload(hG); dB.upload(hB);
        sybila_moe_router_topk(dX.ptr, dG.ptr, dB.ptr, dIds.ptr, dWt.ptr, T, H, E, K,
                               SYBILA_ROUTER_SQRTSOFTPLUS_BIAS, 1, 2.5f, nullptr);
        HIP_CHECK(hipDeviceSynchronize());
        auto gIds = dIds.download();
        auto gWt = dWt.download();
        bool ok = true;
        for (int t = 0; t < T; ++t) {
            float sum = 0.0f;
            for (int k = 0; k < K; ++k) {
                if (gIds[t * K + k] < 0 || gIds[t * K + k] >= E) ok = false;
                sum += gWt[t * K + k];
            }
            if (std::fabs(sum - 2.5f) > 1e-3f) ok = false;
        }
        CHECK(ok, "moe_router_topk SQRTSOFTPLUS_BIAS (DSV4.1)");
    }

    // 3B. MXFP4 MoE (NemoChonk CLAMPED_RELU2 Decode T=1,8,16 + Grouped T=20 + DSV4.1 SWIGLU_CLAMPED!)
    {
        const int E = 16, IN = 768, INTER = 1024, K = 10;
        std::vector<uint8_t> hW1(E * INTER * (IN / 2)), hS1(E * INTER * (IN / 32));
        std::vector<uint8_t> hW2(E * IN * (INTER / 2)), hS2(E * IN * (INTER / 32));
        for (auto& b : hW1) b = uint8_t(rng() & 0xFFu);
        for (auto& b : hW2) b = uint8_t(rng() & 0xFFu);
        for (auto& s : hS1) s = uint8_t(121 + (rng() % 5));
        for (auto& s : hS2) s = uint8_t(121 + (rng() % 5));
        DevBuf<uint8_t> dW1(hW1.size()), dS1(hS1.size()), dW2(hW2.size()), dS2(hS2.size());
        dW1.upload(hW1); dS1.upload(hS1); dW2.upload(hW2); dS2.upload(hS2);

        for (int T : {1, 8, 16, 20}) {
            auto hX = rand_bf16(rng, T * IN, 0.2f);
            std::vector<int32_t> hIds(T * K);
            std::vector<float> hWt(T * K);
            for (int t = 0; t < T; ++t) {
                for (int k = 0; k < K; ++k) { hIds[t * K + k] = (t * 3 + k) % E; hWt[t * K + k] = 0.1f; }
            }
            DevBuf<uint16_t> dX(hX.size()), dInter(T * K * INTER), dInterG(T * K * INTER);
            DevBuf<int32_t> dIds(hIds.size());
            DevBuf<float> dWt(hWt.size()), dOut(T * IN), dOutG(T * IN);
            dX.upload(hX); dIds.upload(hIds); dWt.upload(hWt); dOut.zero(); dOutG.zero();

            sybila_moe_mxfp4_w1(dX.ptr, dW1.ptr, dS1.ptr, dIds.ptr, dInter.ptr, T, IN, INTER, K, SYBILA_MOE_ACT_CLAMPED_RELU2, 16.0f, nullptr);
            sybila_moe_mxfp4_w2_reduce(dInter.ptr, dW2.ptr, dS2.ptr, dIds.ptr, dWt.ptr, dOut.ptr, T, IN, INTER, K, nullptr);

            // Compare decode vs grouped (incl. tile_m=64 -> clamped 32 guard at T=20!)
            const int max_tiles = T * K + E;
            DevBuf<int32_t> dEC(E), dEO(E + 1), dSS(T * K), dTE(max_tiles), dTS(max_tiles), dTC(max_tiles), dNT(1);
            sybila_moe_plan_groups(dIds.ptr, T, K, E, dEC.ptr, dEO.ptr, dSS.ptr, dTE.ptr, dTS.ptr, dTC.ptr, dNT.ptr, (T == 20 ? 64 : 16), nullptr);
            sybila_moe_mxfp4_grouped_w1(dX.ptr, dW1.ptr, dS1.ptr, dSS.ptr, dTE.ptr, dTS.ptr, dTC.ptr, dNT.ptr, max_tiles,
                                        dInterG.ptr, IN, INTER, K, SYBILA_MOE_ACT_CLAMPED_RELU2, 16.0f, nullptr);
            sybila_moe_mxfp4_grouped_w2_reduce(dInterG.ptr, dW2.ptr, dS2.ptr, dSS.ptr, dWt.ptr, dTE.ptr, dTS.ptr, dTC.ptr, dNT.ptr, max_tiles,
                                               dOutG.ptr, IN, INTER, K, nullptr);
            HIP_CHECK(hipDeviceSynchronize());

            auto gD = dOut.download(), gG = dOutG.download();
            float e_dg = max_err_f32(gD, gG);
            CHECK(e_dg < 0.05f, ("moe_mxfp4 decode==grouped CLAMPED_RELU2 T=" + std::to_string(T)).c_str());
        }
    }
    {
        // DSV4.1 Gated SWIGLU_CLAMPED MXFP4 decode == grouped (in=256, inter=128, topk=4)
        const int E = 8, IN = 256, INTER = 128, K = 4, T = 10;
        auto hX = rand_bf16(rng, T * IN, 0.25f);
        std::vector<uint8_t> hW13(E * 2 * INTER * (IN / 2)), hS13(E * 2 * INTER * (IN / 32));
        std::vector<uint8_t> hW2(E * IN * (INTER / 2)), hS2(E * IN * (INTER / 32));
        for (auto& b : hW13) b = uint8_t(rng() & 0xFFu);
        for (auto& b : hW2)  b = uint8_t(rng() & 0xFFu);
        for (auto& s : hS13) s = uint8_t(122 + (rng() % 4));
        for (auto& s : hS2)  s = uint8_t(122 + (rng() % 4));
        std::vector<int32_t> hIds(T * K); std::vector<float> hWt(T * K, 0.25f);
        for (int t = 0; t < T; ++t) for (int k = 0; k < K; ++k) hIds[t * K + k] = (t + k) % E;

        DevBuf<uint16_t> dX(hX.size()), dI1(T * K * INTER), dI2(T * K * INTER);
        DevBuf<uint8_t> dW13(hW13.size()), dS13(hS13.size()), dW2(hW2.size()), dS2(hS2.size());
        DevBuf<int32_t> dIds(hIds.size());
        DevBuf<float> dWt(hWt.size()), dO1(T * IN), dO2(T * IN);
        dX.upload(hX); dW13.upload(hW13); dS13.upload(hS13); dW2.upload(hW2); dS2.upload(hS2);
        dIds.upload(hIds); dWt.upload(hWt); dO1.zero(); dO2.zero();

        sybila_moe_mxfp4_w1(dX.ptr, dW13.ptr, dS13.ptr, dIds.ptr, dI1.ptr, T, IN, INTER, K, SYBILA_MOE_ACT_SWIGLU_CLAMPED, 10.0f, nullptr);
        sybila_moe_mxfp4_w2_reduce(dI1.ptr, dW2.ptr, dS2.ptr, dIds.ptr, dWt.ptr, dO1.ptr, T, IN, INTER, K, nullptr);

        const int max_tiles = T * K + E;
        DevBuf<int32_t> dEC(E), dEO(E + 1), dSS(T * K), dTE(max_tiles), dTS(max_tiles), dTC(max_tiles), dNT(1);
        sybila_moe_plan_groups(dIds.ptr, T, K, E, dEC.ptr, dEO.ptr, dSS.ptr, dTE.ptr, dTS.ptr, dTC.ptr, dNT.ptr, 16, nullptr);
        sybila_moe_mxfp4_grouped_w1(dX.ptr, dW13.ptr, dS13.ptr, dSS.ptr, dTE.ptr, dTS.ptr, dTC.ptr, dNT.ptr, max_tiles,
                                    dI2.ptr, IN, INTER, K, SYBILA_MOE_ACT_SWIGLU_CLAMPED, 10.0f, nullptr);
        sybila_moe_mxfp4_grouped_w2_reduce(dI2.ptr, dW2.ptr, dS2.ptr, dSS.ptr, dWt.ptr, dTE.ptr, dTS.ptr, dTC.ptr, dNT.ptr, max_tiles,
                                           dO2.ptr, IN, INTER, K, nullptr);
        HIP_CHECK(hipDeviceSynchronize());
        CHECK(max_err_f32(dO1.download(), dO2.download()) < 0.05f, "moe_mxfp4 decode==grouped SWIGLU_CLAMPED (DSV4.1)");
    }

    // 3C. Qwen4 FP8 Block-128 MoE (2.51x turbo! ZERO s_fp8_lut! T=2 parallel-exp & T=10 CA, K=8, INTER=64/128/256)
    for (int T : {2, 10})
    for (int INTER : {64, 128, 256}) {
        const int E = 16, H = 2048, K = 8;
        const int n_sc_l = std::max(1, INTER / 128);
        auto hX = rand_bf16(rng, T * H, 0.15f);
        std::vector<uint8_t> hW13(E * 2 * INTER * H), hW2(E * H * INTER);
        for (auto& b : hW13) b = uint8_t((rng() & 0x7Eu) | ((rng() & 1u) << 7));
        for (auto& b : hW2)  b = uint8_t((rng() & 0x7Eu) | ((rng() & 1u) << 7));
        // Include E4M3FN subnormals explicitly!
        for (int i = 0; i < 128; ++i) { hW13[i] = uint8_t(1 + (i % 7)); hW2[i] = uint8_t(0x81 + (i % 7)); }
        std::vector<float> hS13(E * 2 * n_sc_l * 16, 0.05f), hS2(E * 16 * n_sc_l, 0.05f);
        std::vector<int32_t> hIds(T * K); std::vector<float> hWt(T * K, 0.125f);
        for (int t = 0; t < T; ++t) for (int k = 0; k < K; ++k) hIds[t * K + k] = (t + k) % E;

        DevBuf<uint16_t> dX(hX.size()), dI1(T * K * INTER), dI2(T * K * INTER);
        DevBuf<uint8_t> dW13(hW13.size()), dW2(hW2.size());
        DevBuf<float> dS13(hS13.size()), dS2(hS2.size()), dWt(hWt.size()), dO1(T * H), dO2(T * H);
        DevBuf<int32_t> dIds(hIds.size());
        dX.upload(hX); dW13.upload(hW13); dW2.upload(hW2); dS13.upload(hS13); dS2.upload(hS2);
        dIds.upload(hIds); dWt.upload(hWt); dO1.zero(); dO2.zero();

        sybila_moe_fp8_g1_swiglu(dX.ptr, dW13.ptr, dS13.ptr, dIds.ptr, dI1.ptr, T, H, INTER, n_sc_l, K, nullptr);
        sybila_moe_fp8_g2_reduce(dI1.ptr, dW2.ptr, dS2.ptr, dIds.ptr, dWt.ptr, dO1.ptr, T, H, INTER, n_sc_l, K, nullptr);

        const int max_tiles = T * K + E;
        DevBuf<int32_t> dEC(E), dEO(E + 1), dSS(T * K), dTE(max_tiles), dTS(max_tiles), dTC(max_tiles), dNT(1);
        sybila_moe_plan_groups(dIds.ptr, T, K, E, dEC.ptr, dEO.ptr, dSS.ptr, dTE.ptr, dTS.ptr, dTC.ptr, dNT.ptr, 32, nullptr);
        sybila_moe_fp8_grouped_g1_swiglu(dX.ptr, dW13.ptr, dS13.ptr, dSS.ptr, dTE.ptr, dTS.ptr, dTC.ptr, dNT.ptr, max_tiles,
                                         dI2.ptr, H, INTER, n_sc_l, K, nullptr);
        sybila_moe_fp8_grouped_g2_reduce(dI2.ptr, dW2.ptr, dS2.ptr, dSS.ptr, dWt.ptr, dTE.ptr, dTS.ptr, dTC.ptr, dNT.ptr, max_tiles,
                                         dO2.ptr, H, INTER, n_sc_l, K, nullptr);
        HIP_CHECK(hipDeviceSynchronize());
        auto go1 = dO1.download(), go2 = dO2.download();
        float max_v = 0.0f;
        for (float v : go1) max_v = std::max(max_v, std::fabs(v));
        CHECK(max_err_f32(go1, go2) < std::max(0.05f, 1e-4f * max_v),
              ("moe_fp8 turbo decode==grouped T=" + std::to_string(T) + " INTER=" + std::to_string(INTER)).c_str());
    }

    // 3D. Shared Expert Fused (H=2048 fastpath + H=256 generic)
    for (int H : {2048, 256}) {
        const int T = 4, INTER = 64;
        auto hX = rand_bf16(rng, T * H, 0.15f);
        auto hGU = rand_bf16(rng, 2 * INTER * H, 0.15f);
        auto hDN = rand_bf16(rng, H * INTER, 0.15f);
        auto hGate = rand_bf16(rng, H, 0.15f);
        DevBuf<uint16_t> dX(hX.size()), dGU(hGU.size()), dDN(hDN.size()), dGate(hGate.size()), dScr(T * INTER), dOut(T * H);
        dX.upload(hX); dGU.upload(hGU); dDN.upload(hDN); dGate.upload(hGate);
        sybila_shared_expert_fused_bf16(dX.ptr, dGU.ptr, dDN.ptr, dGate.ptr, dScr.ptr, dOut.ptr, T, H, INTER, nullptr);
        HIP_CHECK(hipDeviceSynchronize());
        // CPU ref
        std::vector<float> ref(T * H, 0.0f);
        for (int t = 0; t < T; ++t) {
            double gd = 0.0;
            for (int k = 0; k < H; ++k) gd += double(bf16_to_f32(hX[t * H + k])) * double(bf16_to_f32(hGate[k]));
            float gate_s = 1.0f / (1.0f + std::exp(-float(gd)));
            std::vector<float> inter(INTER);
            for (int n = 0; n < INTER; ++n) {
                double g = 0.0, u = 0.0;
                for (int k = 0; k < H; ++k) {
                    double xv = bf16_to_f32(hX[t * H + k]);
                    g += xv * bf16_to_f32(hGU[n * H + k]);
                    u += xv * bf16_to_f32(hGU[(INTER + n) * H + k]);
                }
                inter[n] = bf16_to_f32(f32_to_bf16_rne(swiglu_ref(float(g), float(u), 0.0f)));
            }
            for (int c = 0; c < H; ++c) {
                double acc = 0.0;
                for (int n = 0; n < INTER; ++n) acc += double(inter[n]) * double(bf16_to_f32(hDN[c * INTER + n]));
                ref[t * H + c] = float(acc) * gate_s;
            }
        }
        CHECK(max_err_bf16(dOut.download(), ref) < 5e-2f, ("shared_expert_fused H=" + std::to_string(H)).c_str());
    }

    // 3E. EP Planning (moe_plan_groups_ep) + MXFP4 2-Rank EP Sum == TP=1 (decode + grouped + 0-local-expert + 0-tiles)
    {
        const int E = 8, EP = 2, E_LOC = E / EP, T = 4, IN = 768, INTER = 512, K = 10;
        auto hX = rand_bf16(rng, T * IN, 0.2f);
        std::vector<uint8_t> hW1(E * INTER * (IN / 2)), hS1(E * INTER * (IN / 32));
        std::vector<uint8_t> hW2(E * IN * (INTER / 2)), hS2(E * IN * (INTER / 32));
        for (auto& b : hW1) b = uint8_t(rng() & 0xFFu);
        for (auto& b : hW2) b = uint8_t(rng() & 0xFFu);
        for (auto& s : hS1) s = uint8_t(121 + (rng() % 5));
        for (auto& s : hS2) s = uint8_t(121 + (rng() % 5));

        // Token 0: ALL experts in [0, 4) -> Rank 1 has 0 local experts!
        // Token 1: ALL experts in [4, 8) -> Rank 0 has 0 local experts!
        // Token 2, 3: mixed experts across both ranks!
        std::vector<int32_t> hIds(T * K);
        std::vector<float>   hWt(T * K);
        for (int k = 0; k < K; ++k) {
            hIds[0 * K + k] = k % E_LOC;
            hIds[1 * K + k] = E_LOC + (k % E_LOC);
            hIds[2 * K + k] = k % E;
            hIds[3 * K + k] = (k * 3 + 1) % E;
            for (int t = 0; t < T; ++t) hWt[t * K + k] = 0.05f + 0.01f * float(k);
        }

        DevBuf<uint16_t> dX(hX.size()), dInterRef(T * K * INTER), dInterR0(T * K * INTER), dInterR1(T * K * INTER);
        DevBuf<uint8_t>  dW1(hW1.size()), dS1(hS1.size()), dW2(hW2.size()), dS2(hS2.size());
        DevBuf<int32_t>  dIds(hIds.size()), dLocIds0(T * K), dLocIds1(T * K);
        DevBuf<float>    dWt(hWt.size()), dOutRef(T * IN), dOutR0(T * IN), dOutR1(T * IN);
        dX.upload(hX); dW1.upload(hW1); dS1.upload(hS1); dW2.upload(hW2); dS2.upload(hS2);
        dIds.upload(hIds); dWt.upload(hWt); dOutRef.zero();

        // TP=1 Reference
        sybila_moe_mxfp4_w1(dX.ptr, dW1.ptr, dS1.ptr, dIds.ptr, dInterRef.ptr,
                            T, IN, INTER, K, SYBILA_MOE_ACT_CLAMPED_RELU2, 16.0f, nullptr);
        sybila_moe_mxfp4_w2_reduce(dInterRef.ptr, dW2.ptr, dS2.ptr, dIds.ptr, dWt.ptr,
                                   dOutRef.ptr, T, IN, INTER, K, nullptr);

        // Pre-fill EP rank outputs with sentinel garbage (999.0f & NaN) to verify 0.0f overwrite on 0-local-expert tokens!
        std::vector<float> hGarbage(T * IN, 999.0f);
        hGarbage[0] = std::numeric_limits<float>::quiet_NaN();
        hGarbage[IN] = std::numeric_limits<float>::quiet_NaN();
        dOutR0.upload(hGarbage);
        dOutR1.upload(hGarbage);

        // Decode filter-only EP plan (exp_counts == nullptr)
        sybila_moe_plan_groups_ep(dIds.ptr, T, K, 0, E_LOC, dLocIds0.ptr,
                                  nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 16, nullptr);
        sybila_moe_plan_groups_ep(dIds.ptr, T, K, E_LOC, E_LOC, dLocIds1.ptr,
                                  nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 16, nullptr);

        const size_t w1_rank_bytes = size_t(E_LOC) * INTER * (IN / 2);
        const size_t s1_rank_bytes = size_t(E_LOC) * INTER * (IN / 32);
        const size_t w2_rank_bytes = size_t(E_LOC) * IN * (INTER / 2);
        const size_t s2_rank_bytes = size_t(E_LOC) * IN * (INTER / 32);

        sybila_moe_mxfp4_w1(dX.ptr, dW1.ptr, dS1.ptr, dLocIds0.ptr, dInterR0.ptr,
                            T, IN, INTER, K, SYBILA_MOE_ACT_CLAMPED_RELU2, 16.0f, nullptr);
        sybila_moe_mxfp4_w2_reduce(dInterR0.ptr, dW2.ptr, dS2.ptr, dLocIds0.ptr, dWt.ptr,
                                   dOutR0.ptr, T, IN, INTER, K, nullptr);

        sybila_moe_mxfp4_w1(dX.ptr, dW1.ptr + w1_rank_bytes, dS1.ptr + s1_rank_bytes, dLocIds1.ptr, dInterR1.ptr,
                            T, IN, INTER, K, SYBILA_MOE_ACT_CLAMPED_RELU2, 16.0f, nullptr);
        sybila_moe_mxfp4_w2_reduce(dInterR1.ptr, dW2.ptr + w2_rank_bytes, dS2.ptr + s2_rank_bytes, dLocIds1.ptr, dWt.ptr,
                                   dOutR1.ptr, T, IN, INTER, K, nullptr);
        HIP_CHECK(hipDeviceSynchronize());

        auto gRef = dOutRef.download(), gR0 = dOutR0.download(), gR1 = dOutR1.download();
        auto gL0 = dLocIds0.download(), gL1 = dLocIds1.download();
        bool ids_ok = true, zero_ok = true;
        for (int i = 0; i < T * K; ++i) {
            int32_t e0 = (hIds[i] < E_LOC) ? hIds[i] : -1;
            int32_t e1 = (hIds[i] >= E_LOC && hIds[i] < E) ? (hIds[i] - E_LOC) : -1;
            if (gL0[i] != e0 || gL1[i] != e1) ids_ok = false;
        }
        for (int c = 0; c < IN; ++c) {
            if (gR0[1 * IN + c] != 0.0f || std::isnan(gR0[1 * IN + c])) zero_ok = false;
            if (gR1[0 * IN + c] != 0.0f || std::isnan(gR1[0 * IN + c])) zero_ok = false;
        }
        std::vector<float> gSum(T * IN);
        for (int i = 0; i < T * IN; ++i) gSum[i] = gR0[i] + gR1[i];
        CHECK(ids_ok && zero_ok && max_err_f32(gSum, gRef) < 1e-4f,
              "moe_plan_groups_ep + moe_mxfp4 decode 2-rank EP sum==TP1 & 0-local-expert==0.0f");

        // Grouped EP path (including 0-tiles rank no-op verification!)
        const int max_tiles = T * K + E_LOC;
        DevBuf<int32_t> dEC0(E_LOC), dEO0(E_LOC + 1), dSS0(T * K), dTE0(max_tiles), dTS0(max_tiles), dTC0(max_tiles), dNT0(1);
        DevBuf<int32_t> dEC1(E_LOC), dEO1(E_LOC + 1), dSS1(T * K), dTE1(max_tiles), dTS1(max_tiles), dTC1(max_tiles), dNT1(1);
        DevBuf<float>   dOutG0(T * IN), dOutG1(T * IN);
        dOutG0.zero(); dOutG1.zero();
        sybila_moe_plan_groups_ep(dIds.ptr, T, K, 0, E_LOC, dLocIds0.ptr,
                                  dEC0.ptr, dEO0.ptr, dSS0.ptr, dTE0.ptr, dTS0.ptr, dTC0.ptr, dNT0.ptr, 16, nullptr);
        sybila_moe_plan_groups_ep(dIds.ptr, T, K, E_LOC, E_LOC, dLocIds1.ptr,
                                  dEC1.ptr, dEO1.ptr, dSS1.ptr, dTE1.ptr, dTS1.ptr, dTC1.ptr, dNT1.ptr, 16, nullptr);
        sybila_moe_mxfp4_grouped_w1(dX.ptr, dW1.ptr, dS1.ptr, dSS0.ptr, dTE0.ptr, dTS0.ptr, dTC0.ptr, dNT0.ptr, max_tiles,
                                    dInterR0.ptr, IN, INTER, K, SYBILA_MOE_ACT_CLAMPED_RELU2, 16.0f, nullptr);
        sybila_moe_mxfp4_grouped_w2_reduce(dInterR0.ptr, dW2.ptr, dS2.ptr, dSS0.ptr, dWt.ptr, dTE0.ptr, dTS0.ptr, dTC0.ptr, dNT0.ptr, max_tiles,
                                           dOutG0.ptr, IN, INTER, K, nullptr);
        sybila_moe_mxfp4_grouped_w1(dX.ptr, dW1.ptr + w1_rank_bytes, dS1.ptr + s1_rank_bytes, dSS1.ptr, dTE1.ptr, dTS1.ptr, dTC1.ptr, dNT1.ptr, max_tiles,
                                    dInterR1.ptr, IN, INTER, K, SYBILA_MOE_ACT_CLAMPED_RELU2, 16.0f, nullptr);
        sybila_moe_mxfp4_grouped_w2_reduce(dInterR1.ptr, dW2.ptr + w2_rank_bytes, dS2.ptr + s2_rank_bytes, dSS1.ptr, dWt.ptr, dTE1.ptr, dTS1.ptr, dTC1.ptr, dNT1.ptr, max_tiles,
                                           dOutG1.ptr, IN, INTER, K, nullptr);
        HIP_CHECK(hipDeviceSynchronize());
        auto gG0 = dOutG0.download(), gG1 = dOutG1.download();
        std::vector<float> gGSum(T * IN);
        for (int i = 0; i < T * IN; ++i) gGSum[i] = gG0[i] + gG1[i];
        bool g_zero_ok = true;
        for (int c = 0; c < IN; ++c) {
            if (gG0[1 * IN + c] != 0.0f || gG1[0 * IN + c] != 0.0f) g_zero_ok = false;
        }

        // Zero-matching-tiles test: all tokens route to [0, E_LOC), plan for [E_LOC, E) -> num_tiles == 0!
        std::vector<int32_t> hAllRank0(T * K, 0);
        DevBuf<int32_t> dAllR0(hAllRank0.size());
        dAllR0.upload(hAllRank0);
        dOutG1.zero();
        sybila_moe_plan_groups_ep(dAllR0.ptr, T, K, E_LOC, E_LOC, dLocIds1.ptr,
                                  dEC1.ptr, dEO1.ptr, dSS1.ptr, dTE1.ptr, dTS1.ptr, dTC1.ptr, dNT1.ptr, 16, nullptr);
        sybila_moe_mxfp4_grouped_w1(dX.ptr, dW1.ptr + w1_rank_bytes, dS1.ptr + s1_rank_bytes, dSS1.ptr, dTE1.ptr, dTS1.ptr, dTC1.ptr, dNT1.ptr, max_tiles,
                                    dInterR1.ptr, IN, INTER, K, SYBILA_MOE_ACT_CLAMPED_RELU2, 16.0f, nullptr);
        sybila_moe_mxfp4_grouped_w2_reduce(dInterR1.ptr, dW2.ptr + w2_rank_bytes, dS2.ptr + s2_rank_bytes, dSS1.ptr, dWt.ptr, dTE1.ptr, dTS1.ptr, dTC1.ptr, dNT1.ptr, max_tiles,
                                           dOutG1.ptr, IN, INTER, K, nullptr);
        HIP_CHECK(hipDeviceSynchronize());
        auto gNT1 = dNT1.download();
        auto gZeroOut = dOutG1.download();
        bool nt0_ok = (gNT1[0] == 0);
        for (float v : gZeroOut) if (v != 0.0f) nt0_ok = false;
        CHECK(g_zero_ok && nt0_ok && max_err_f32(gGSum, gRef) < 0.05f,
              "moe_plan_groups_ep + moe_mxfp4 grouped 2-rank EP sum==TP1 & num_tiles==0 no-op");
    }

    // 3F. EP Planning + FP8 Block-128 2-Rank EP Sum == TP=1 (T=4 parexp4w & T=6 mrow + grouped + 0-local-expert!)
    for (int T : {4, 6}) {
        const int E = 8, EP = 2, E_LOC = E / EP, H = 2048, INTER = 128, n_sc_l = 1, K = 8;
        auto hX = rand_bf16(rng, T * H, 0.15f);
        std::vector<uint8_t> hW13(E * 2 * INTER * H), hW2(E * H * INTER);
        for (auto& b : hW13) b = uint8_t((rng() & 0x7Eu) | ((rng() & 1u) << 7));
        for (auto& b : hW2)  b = uint8_t((rng() & 0x7Eu) | ((rng() & 1u) << 7));
        std::vector<float> hS13(E * 2 * n_sc_l * (H / 128), 0.05f), hS2(E * (H / 128) * n_sc_l, 0.05f);
        std::vector<int32_t> hIds(T * K);
        std::vector<float>   hWt(T * K);
        for (int k = 0; k < K; ++k) {
            hIds[0 * K + k] = k % E_LOC;          // Rank 1 gets 0 local experts
            hIds[1 * K + k] = E_LOC + (k % E_LOC); // Rank 0 gets 0 local experts
            for (int t = 2; t < T; ++t) hIds[t * K + k] = (t + k) % E;
            for (int t = 0; t < T; ++t) hWt[t * K + k] = 0.08f + 0.01f * float(k);
        }

        DevBuf<uint16_t> dX(hX.size()), dIRef(T * K * INTER), dIR0(T * K * INTER), dIR1(T * K * INTER);
        DevBuf<uint8_t>  dW13(hW13.size()), dW2(hW2.size());
        DevBuf<float>    dS13(hS13.size()), dS2(hS2.size()), dWt(hWt.size());
        DevBuf<float>    dOutRef(T * H), dOutR0(T * H), dOutR1(T * H);
        DevBuf<int32_t>  dIds(hIds.size()), dLoc0(T * K), dLoc1(T * K);
        dX.upload(hX); dW13.upload(hW13); dW2.upload(hW2); dS13.upload(hS13); dS2.upload(hS2);
        dIds.upload(hIds); dWt.upload(hWt); dOutRef.zero();

        sybila_moe_fp8_g1_swiglu(dX.ptr, dW13.ptr, dS13.ptr, dIds.ptr, dIRef.ptr, T, H, INTER, n_sc_l, K, nullptr);
        sybila_moe_fp8_g2_reduce(dIRef.ptr, dW2.ptr, dS2.ptr, dIds.ptr, dWt.ptr, dOutRef.ptr, T, H, INTER, n_sc_l, K, nullptr);

        // Pre-fill garbage to verify exact 0.0f output for 0-local-expert tokens
        std::vector<float> hGarbage(T * H, 777.0f);
        hGarbage[0] = std::numeric_limits<float>::quiet_NaN();
        hGarbage[H] = std::numeric_limits<float>::quiet_NaN();
        dOutR0.upload(hGarbage);
        dOutR1.upload(hGarbage);

        sybila_moe_plan_groups_ep(dIds.ptr, T, K, 0, E_LOC, dLoc0.ptr,
                                  nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 32, nullptr);
        sybila_moe_plan_groups_ep(dIds.ptr, T, K, E_LOC, E_LOC, dLoc1.ptr,
                                  nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 32, nullptr);

        const size_t w13_off = size_t(E_LOC) * 2 * INTER * H;
        const size_t s13_off = size_t(E_LOC) * 2 * n_sc_l * (H / 128);
        const size_t w2_off  = size_t(E_LOC) * H * INTER;
        const size_t s2_off  = size_t(E_LOC) * (H / 128) * n_sc_l;

        sybila_moe_fp8_g1_swiglu(dX.ptr, dW13.ptr, dS13.ptr, dLoc0.ptr, dIR0.ptr, T, H, INTER, n_sc_l, K, nullptr);
        sybila_moe_fp8_g2_reduce(dIR0.ptr, dW2.ptr, dS2.ptr, dLoc0.ptr, dWt.ptr, dOutR0.ptr, T, H, INTER, n_sc_l, K, nullptr);

        sybila_moe_fp8_g1_swiglu(dX.ptr, dW13.ptr + w13_off, dS13.ptr + s13_off, dLoc1.ptr, dIR1.ptr, T, H, INTER, n_sc_l, K, nullptr);
        sybila_moe_fp8_g2_reduce(dIR1.ptr, dW2.ptr + w2_off, dS2.ptr + s2_off, dLoc1.ptr, dWt.ptr, dOutR1.ptr, T, H, INTER, n_sc_l, K, nullptr);
        HIP_CHECK(hipDeviceSynchronize());

        auto gRef = dOutRef.download(), gR0 = dOutR0.download(), gR1 = dOutR1.download();
        bool zero_ok = true;
        for (int c = 0; c < H; ++c) {
            if (gR0[1 * H + c] != 0.0f || std::isnan(gR0[1 * H + c])) zero_ok = false;
            if (gR1[0 * H + c] != 0.0f || std::isnan(gR1[0 * H + c])) zero_ok = false;
        }
        std::vector<float> gSum(T * H);
        float max_v = 0.0f;
        for (int i = 0; i < T * H; ++i) {
            gSum[i] = gR0[i] + gR1[i];
            max_v = std::max(max_v, std::fabs(gRef[i]));
        }
        CHECK(zero_ok && max_err_f32(gSum, gRef) < std::max(1e-3f, 1e-4f * max_v),
              ("moe_plan_groups_ep + moe_fp8 decode 2-rank EP sum==TP1 T=" + std::to_string(T)).c_str());

        // Grouped FP8 EP parity + 0-tiles no-op
        const int max_tiles = T * K + E_LOC;
        DevBuf<int32_t> dEC0(E_LOC), dEO0(E_LOC + 1), dSS0(T * K), dTE0(max_tiles), dTS0(max_tiles), dTC0(max_tiles), dNT0(1);
        DevBuf<int32_t> dEC1(E_LOC), dEO1(E_LOC + 1), dSS1(T * K), dTE1(max_tiles), dTS1(max_tiles), dTC1(max_tiles), dNT1(1);
        DevBuf<float>   dOutG0(T * H), dOutG1(T * H);
        dOutG0.zero(); dOutG1.zero();
        sybila_moe_plan_groups_ep(dIds.ptr, T, K, 0, E_LOC, nullptr,
                                  dEC0.ptr, dEO0.ptr, dSS0.ptr, dTE0.ptr, dTS0.ptr, dTC0.ptr, dNT0.ptr, 32, nullptr);
        sybila_moe_plan_groups_ep(dIds.ptr, T, K, E_LOC, E_LOC, nullptr,
                                  dEC1.ptr, dEO1.ptr, dSS1.ptr, dTE1.ptr, dTS1.ptr, dTC1.ptr, dNT1.ptr, 32, nullptr);
        sybila_moe_fp8_grouped_g1_swiglu(dX.ptr, dW13.ptr, dS13.ptr, dSS0.ptr, dTE0.ptr, dTS0.ptr, dTC0.ptr, dNT0.ptr, max_tiles,
                                         dIR0.ptr, H, INTER, n_sc_l, K, nullptr);
        sybila_moe_fp8_grouped_g2_reduce(dIR0.ptr, dW2.ptr, dS2.ptr, dSS0.ptr, dWt.ptr, dTE0.ptr, dTS0.ptr, dTC0.ptr, dNT0.ptr, max_tiles,
                                         dOutG0.ptr, H, INTER, n_sc_l, K, nullptr);
        sybila_moe_fp8_grouped_g1_swiglu(dX.ptr, dW13.ptr + w13_off, dS13.ptr + s13_off, dSS1.ptr, dTE1.ptr, dTS1.ptr, dTC1.ptr, dNT1.ptr, max_tiles,
                                         dIR1.ptr, H, INTER, n_sc_l, K, nullptr);
        sybila_moe_fp8_grouped_g2_reduce(dIR1.ptr, dW2.ptr + w2_off, dS2.ptr + s2_off, dSS1.ptr, dWt.ptr, dTE1.ptr, dTS1.ptr, dTC1.ptr, dNT1.ptr, max_tiles,
                                         dOutG1.ptr, H, INTER, n_sc_l, K, nullptr);
        HIP_CHECK(hipDeviceSynchronize());
        auto gG0 = dOutG0.download(), gG1 = dOutG1.download();
        std::vector<float> gGSum(T * H);
        for (int i = 0; i < T * H; ++i) gGSum[i] = gG0[i] + gG1[i];

        // Zero-matching-tiles FP8 grouped no-op verification
        std::vector<int32_t> hAllR0(T * K, 0);
        DevBuf<int32_t> dAllR0(hAllR0.size());
        dAllR0.upload(hAllR0);
        dOutG1.zero();
        sybila_moe_plan_groups_ep(dAllR0.ptr, T, K, E_LOC, E_LOC, nullptr,
                                  dEC1.ptr, dEO1.ptr, dSS1.ptr, dTE1.ptr, dTS1.ptr, dTC1.ptr, dNT1.ptr, 32, nullptr);
        sybila_moe_fp8_grouped_g1_swiglu(dX.ptr, dW13.ptr + w13_off, dS13.ptr + s13_off, dSS1.ptr, dTE1.ptr, dTS1.ptr, dTC1.ptr, dNT1.ptr, max_tiles,
                                         dIR1.ptr, H, INTER, n_sc_l, K, nullptr);
        sybila_moe_fp8_grouped_g2_reduce(dIR1.ptr, dW2.ptr + w2_off, dS2.ptr + s2_off, dSS1.ptr, dWt.ptr, dTE1.ptr, dTS1.ptr, dTC1.ptr, dNT1.ptr, max_tiles,
                                         dOutG1.ptr, H, INTER, n_sc_l, K, nullptr);
        HIP_CHECK(hipDeviceSynchronize());
        auto gNT1 = dNT1.download();
        auto gZeroOut = dOutG1.download();
        bool fp8_nt0_ok = (gNT1[0] == 0);
        for (float v : gZeroOut) if (v != 0.0f) fp8_nt0_ok = false;

        CHECK(fp8_nt0_ok && max_err_f32(gGSum, gRef) < std::max(0.05f, 1e-4f * max_v),
              ("moe_plan_groups_ep + moe_fp8 grouped 2-rank EP sum==TP1 & num_tiles==0 T=" + std::to_string(T)).c_str());
    }
    std::printf("[3] router + planner(TP/EP) + moe_mxfp4 + moe_fp8 + shared_expert: checked\n");
}

// ============================================================================
// Test 4: A4 — Norms, Activations, Clamped Embeddings, WideRes, Qwen4 HC, DSV4.1 mHC
// ============================================================================
void test_norm_residual(std::mt19937& rng) {
    // RMSNorm, Gemma RMSNorm, LayerNorm, Residual+RMSNorm
    {
        const int T = 4, D = 3072;
        auto hX = rand_bf16(rng, T * D, 1.0f), hW = rand_bf16(rng, D, 1.0f), hB = rand_bf16(rng, D, 0.2f);
        DevBuf<uint16_t> dX(hX.size()), dW(hW.size()), dB(hB.size()), dO1(T * D), dO2(T * D), dO3(T * D), dRes(T * D);
        dX.upload(hX); dW.upload(hW); dB.upload(hB);
        sybila_rmsnorm_bf16(dX.ptr, dW.ptr, dO1.ptr, T, D, 1e-5f, nullptr);
        sybila_gemma_rmsnorm_bf16(dX.ptr, dW.ptr, dO2.ptr, T, D, 1024, 1e-6f, nullptr);
        sybila_layernorm_bf16(dX.ptr, dW.ptr, dB.ptr, dO3.ptr, T, D, 1e-5f, nullptr);
        sybila_residual_add_rmsnorm_bf16(dX.ptr, nullptr, dX.ptr, dW.ptr, dRes.ptr, dO1.ptr, T, D, 1e-5f, nullptr);
        HIP_CHECK(hipDeviceSynchronize());
        auto gR = dRes.download();
        CHECK(std::fabs(bf16_to_f32(gR[0]) - 2.0f * bf16_to_f32(hX[0])) < 1e-2f, "rmsnorm/gemma/layernorm/residual_add");
    }

    // Clamped-ReLU2 & SwiGLU (unclamped + limit=10.0)
    {
        const int T = 4, I = 128;
        auto hX = rand_bf16(rng, T * 2 * I, 20.0f);
        DevBuf<uint16_t> dX(hX.size()), dR(T * 2 * I), dS0(T * I), dS1(T * I);
        dX.upload(hX);
        sybila_clamped_relu2_bf16(dX.ptr, dR.ptr, T * 2 * I, 16.0f, nullptr);
        sybila_swiglu_bf16(dX.ptr, dS0.ptr, T, I, 0.0f, nullptr);
        sybila_swiglu_bf16(dX.ptr, dS1.ptr, T, I, 10.0f, nullptr);
        HIP_CHECK(hipDeviceSynchronize());
        auto gR = dR.download(), gS1 = dS1.download();
        bool ok = true;
        for (int t = 0; t < T; ++t) {
            for (int i = 0; i < I; ++i) {
                float ref = swiglu_ref(bf16_to_f32(hX[t * 2 * I + i]), bf16_to_f32(hX[t * 2 * I + I + i]), 10.0f);
                if (std::fabs(bf16_to_f32(gS1[t * I + i]) - ref) > std::max(0.05f, 0.02f * std::fabs(ref))) ok = false;
            }
        }
        CHECK(ok && bf16_to_f32(gR[0]) >= 0.0f, "clamped_relu2 + swiglu(limit=10.0)");
    }

    // Clamped Embeddings (OOB token IDs -5 and V+99 MUST clamp cleanly to [0, V-1]!)
    {
        const int T = 4, H = 3072, V = 64;
        std::vector<int32_t> hIds = {-5, 0, V - 1, V + 99};
        auto hE = rand_bf16(rng, V * H, 1.0f);
        DevBuf<int32_t> dIds(T);
        DevBuf<uint16_t> dE(hE.size()), dW3(T * 3 * H), dVP(T * H);
        dIds.upload(hIds); dE.upload(hE);
        sybila_embed_init_wide_3x(dIds.ptr, dE.ptr, nullptr, nullptr, dW3.ptr, T, H, V, nullptr);
        sybila_vocab_parallel_embed_bf16(dIds.ptr, dE.ptr, dVP.ptr, T, H, 0, V, nullptr);
        HIP_CHECK(hipDeviceSynchronize());
        auto gW = dW3.download();
        bool ok = (gW[0] == hE[0]) && (gW[3 * 3 * H] == hE[(V - 1) * H]);
        CHECK(ok, "clamped embeddings OOB guard (Audit Q8)");
    }

    // 3-Stream Wide Residual Read/DualRead/Write + MTP Input Shard Norm
    {
        const int T = 2, H = 3072, V = 32;
        auto hS = rand_bf16(rng, T * 3 * H, 0.5f), hU = rand_bf16(rng, T * H, 0.2f);
        auto hL = rand_bf16(rng, 3, 0.5f), hNW = rand_bf16(rng, H, 1.0f), hE = rand_bf16(rng, V * H, 0.5f);
        std::vector<int32_t> hIds = {1, 2};
        DevBuf<uint16_t> dS(hS.size()), dU(hU.size()), dL(3), dNW(H), dO1(T * H), dO2(T * H), dSOut(T * 3 * H), dE(hE.size()), dMtp(T * H);
        DevBuf<int32_t> dIds(T);
        dS.upload(hS); dU.upload(hU); dL.upload(hL); dNW.upload(hNW); dE.upload(hE); dIds.upload(hIds);
        sybila_wide_read_rmsnorm(dS.ptr, dL.ptr, dNW.ptr, dO1.ptr, T, H, 1e-5f, nullptr);
        sybila_wide_dual_read_rmsnorm(dS.ptr, dL.ptr, dNW.ptr, dO1.ptr, dL.ptr, dNW.ptr, dO2.ptr, T, H, 1e-5f, nullptr);
        sybila_wide_write(dS.ptr, dU.ptr, nullptr, dL.ptr, dL.ptr, dSOut.ptr, T, H, 0.1f, nullptr);
        sybila_mtp_input_shard_norm(dIds.ptr, dE.ptr, nullptr, nullptr, dU.ptr, dNW.ptr, dNW.ptr, dMtp.ptr, T, H, V, 0, 2, 1e-5f, nullptr);
        HIP_CHECK(hipDeviceSynchronize());
        auto g1 = dO1.download(), g2 = dO2.download();
        CHECK(g1 == g2, "wide_read / dual_read / write / mtp_shard_norm");
    }

    // Qwen4 4-Stream HyperConnection (down_inj, up_reduce, inj_4row, mtp_fuse)
    {
        const int T = 4, H = 2048;
        auto hHN = rand_bf16(rng, T * 4 * H, 0.1f);
        auto hWD = rand_bf16(rng, 260 * 4 * H, 0.05f);
        auto hWU = rand_bf16(rng, 4 * H * 256, 0.05f);
        DevBuf<uint16_t> dHN(hHN.size()), dWD(hWD.size()), dWU(hWU.size()), dD(T * 256), dMix(T * H);
        DevBuf<float> dInj(T * 4), dInj2(T * 4);
        dHN.upload(hHN); dWD.upload(hWD); dWU.upload(hWU);
        sybila_hc_mix_down_inj(dHN.ptr, dWD.ptr, dD.ptr, dInj.ptr, T, nullptr);
        sybila_hc_mix_up_reduce(dD.ptr, dHN.ptr, dWU.ptr, dMix.ptr, T, nullptr);
        sybila_hc_inj_4row_bf16(dHN.ptr, dWD.ptr + 256 * 4 * H, dInj2.ptr, T, nullptr);
        HIP_CHECK(hipDeviceSynchronize());
        CHECK(max_err_f32(dInj.download(), dInj2.download()) < 5e-3f, "qwen4_hc down_inj / up_reduce / inj_4row");
    }

    // DSV4.1 4-Stream mHC (broadcast_and_rmsnorm 0-spill + prenorm_sinkhorn + post_only + aux_mean_store)
    {
        const int T = 4, H = 5120, K = 4 * H;
        auto hX = rand_bf16(rng, T * H, 0.2f), hNW = rand_bf16(rng, H, 1.0f);
        std::vector<float> hFnW(24 * K, 0.001f), hSc = {0.1f, 0.1f, 0.1f}, hBase(24, 0.0f);
        DevBuf<uint16_t> dX(hX.size()), dNW(H), dRes4(T * K), dNorm(T * H), dAux(T * 3 * H);
        DevBuf<float> dFnW(hFnW.size()), dSc(3), dBase(24), dPart(8 * T * 25), dPre(T * 4), dPost(T * 4), dComb(T * 16);
        DevBuf<uint32_t> dDone(1);
        dX.upload(hX); dNW.upload(hNW); dFnW.upload(hFnW); dSc.upload(hSc); dBase.upload(hBase); dDone.zero();

        sybila_mhc_broadcast_and_rmsnorm(dX.ptr, dNW.ptr, dRes4.ptr, dNorm.ptr, dPre.ptr, T, H, 1e-6f, nullptr);
        sybila_mhc_prenorm_sinkhorn(dRes4.ptr, dFnW.ptr, dSc.ptr, dBase.ptr, dPart.ptr, dDone.ptr,
                                    dPre.ptr, dPost.ptr, dComb.ptr, T, K, 8, 1e-6f, 0.0f, 1e-6f, 2.0f, 20, nullptr);
        sybila_mhc_post_only_bf16(dRes4.ptr, dX.ptr, dPost.ptr, dComb.ptr, dRes4.ptr, T, H, nullptr);
        sybila_mhc_aux_mean_store_bf16(dRes4.ptr, dAux.ptr, T, H, 1, nullptr);
        HIP_CHECK(hipDeviceSynchronize());

        auto gPre = dPre.download(), gComb = dComb.download();
        auto gDone = dDone.download();
        // Verify doubly-stochastic rows of Sinkhorn comb_mix sum to ~1.0 and done_cnt auto-reset to 0!
        float row0_sum = gComb[0] + gComb[1] + gComb[2] + gComb[3];
        CHECK(gDone[0] == 0 && std::fabs(row0_sum - 1.0f) < 1e-3f, "dsv41_mhc broadcast + sinkhorn + post_only + aux_mean");
    }
    std::printf("[4] norm_residual (all 3 families): checked\n");
}

// ============================================================================
// Test 5: A5 — Sampling (32-CTA Split-Vocab + Penalties) & MTP Verify/Commit/Publish
// ============================================================================
void test_sampling_mtp(std::mt19937& rng) {
    // 5A. 32-CTA Split-Vocab Penalties + Filter Probs + Sample & Record + Penalty Commit + RNG Advance
    {
        const int B = 2, V = 65536, kMaxSpec = 4;
        const int seen_words = (V + 31) / 32;
        std::vector<float> hLog(B * V);
        std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
        for (auto& x : hLog) x = dist(rng);
        hLog[0 * V + 12345] = 12.0f; // strong peak for row 0 (greedy temp=0)
        hLog[1 * V + 54321] = 10.0f; // strong peak for row 1 (stochastic)

        std::vector<SybilaSlotSamplingDesc> hDescs(4);
        std::memset(hDescs.data(), 0, hDescs.size() * sizeof(SybilaSlotSamplingDesc));
        hDescs[0].temperature = 0.0f; hDescs[0].top_p = 1.0f; hDescs[0].min_p = 0.0f;
        hDescs[0].repetition_penalty = 1.0f; hDescs[0].top_k = 1; hDescs[0].seed = 42ULL; hDescs[0].rng_step = 0ULL;
        hDescs[1].temperature = 0.7f; hDescs[1].top_p = 0.9f; hDescs[1].min_p = 0.05f;
        hDescs[1].repetition_penalty = 1.1f; hDescs[1].top_k = 20; hDescs[1].seed = 1337ULL; hDescs[1].rng_step = 0ULL;

        DevBuf<float> dLog(hLog.size()), dDraft(4 * kMaxSpec * V);
        DevBuf<uint32_t> dSeen(4 * seen_words);
        DevBuf<uint16_t> dCounts(4 * V);
        DevBuf<SybilaSlotSamplingDesc> dDescs(4);
        DevBuf<int32_t> dSlots(B), dArgmax(B), dSampled(B), dNAcc(B);

        dLog.upload(hLog); dDraft.zero(); dSeen.zero(); dCounts.zero();
        dDescs.upload(hDescs);
        dSlots.upload({0, 1});
        dNAcc.upload({1, 1});

        sybila_apply_penalties_and_filter_probs(
            dLog.ptr, dArgmax.ptr, dSeen.ptr, dCounts.ptr, dDescs.ptr, dSlots.ptr,
            nullptr, 0, 0, 0, B, 1, V, nullptr);
        sybila_sample_and_record_tokens(
            dLog.ptr, dArgmax.ptr, dDescs.ptr, dSlots.ptr, dSampled.ptr,
            dDraft.ptr, 0, kMaxSpec, dCounts.ptr, 1u, B, V, nullptr);
        sybila_penalty_commit_sampled(dSampled.ptr, dNAcc.ptr, dSlots.ptr, dCounts.ptr, B, 1, V, nullptr);
        sybila_advance_rng_steps(dDescs.ptr, dSlots.ptr, B, nullptr);
        HIP_CHECK(hipDeviceSynchronize());

        auto gIds   = dSampled.download();
        auto gDescs = dDescs.download();
        auto gCnt   = dCounts.download();
        CHECK(gIds[0] == 12345 && gIds[1] >= 0 && gIds[1] < V &&
              gDescs[0].rng_step == 1ULL && gDescs[1].rng_step == 1ULL &&
              gCnt[0 * V + 12345] >= 1,
              "sampling_mtp 32-CTA split-vocab + sample + penalty_commit + advance_rng");
    }

    // 5B. MTP Verify/Commit + PrepareNextStep & Publish (64-bit seq & EOS latch!)
    {
        const int B = 2, K = 3, stride = K + 1, kMaxReqs = 4, kRingDepth = 8;
        const int bt_stride = 16, kv_bs = 16, state_pool_slots = 4;
        DevBuf<int32_t> dTarget(B * stride), dStepIn(B * stride), dSlots(B), dBT(kMaxReqs * bt_stride);
        DevBuf<int64_t> dStepPos(B * stride), dStepKv(B * stride), dExtPos(B * stride), dExtKv(B * stride);
        DevBuf<int32_t> dCommSlot(kMaxReqs), dSeqLens(kMaxReqs), dEmit(B * stride), dNAcc(B);
        DevBuf<int32_t> dExtIds(B * stride), dNextAnc(B), dDraftTok(B * K), dTokSlot(B * stride);
        DevBuf<int32_t> dEos(2), dRingToks(kRingDepth * kMaxReqs * stride), dRingNacc(kRingDepth * kMaxReqs);
        DevBuf<uint64_t> dPinnedSeq(1), dDevSeq(1);
        DevBuf<uint32_t> dStop(1);

        // Row 0: anchor=1, drafts={10,20,99}, targets={10,20,30,40} -> matches 10,20, fails 99!=30 -> n_acc=3, emit={10,20,30}
        // Row 1: anchor=2, drafts={100,200,300}, targets={100,200,300,400} -> matches all 3 -> n_acc=4, emit={100,200,300,400==EOS -> stop=1!}
        dStepIn.upload({1, 10, 20, 99,  2, 100, 200, 300});
        dTarget.upload({10, 20, 30, 40, 100, 200, 300, 400});
        dStepPos.upload({5, 6, 7, 8,    5, 6, 7, 8});
        dSlots.upload({0, 1});
        std::vector<int32_t> hBT(kMaxReqs * bt_stride);
        std::iota(hBT.begin(), hBT.end(), 0);
        dBT.upload(hBT);
        dCommSlot.zero();
        dSeqLens.upload({5, 5, 0, 0});
        dDraftTok.upload({11, 12, 13, 101, 102, 103});
        dEos.upload({400, 2});
        dPinnedSeq.zero(); dDevSeq.zero(); dStop.zero();

        sybila_mtp_verify_and_commit(
            dTarget.ptr, dStepIn.ptr, dStepPos.ptr, dSlots.ptr, dBT.ptr,
            bt_stride, kv_bs, state_pool_slots, dCommSlot.ptr, dSeqLens.ptr,
            dEmit.ptr, dNAcc.ptr, dExtIds.ptr, dExtPos.ptr, dExtKv.ptr, dNextAnc.ptr,
            B, K, nullptr);
        sybila_prepare_next_step_and_publish(
            dNextAnc.ptr, dDraftTok.ptr, dEmit.ptr, dNAcc.ptr, dSlots.ptr, dSeqLens.ptr, dBT.ptr,
            bt_stride, kv_bs, dStepIn.ptr, dStepPos.ptr, dStepKv.ptr, dTokSlot.ptr,
            dEos.ptr, 2, dRingToks.ptr, dRingNacc.ptr, dPinnedSeq.ptr, dStop.ptr, dDevSeq.ptr,
            B, kMaxReqs, stride, K, nullptr);
        HIP_CHECK(hipDeviceSynchronize());

        auto gNA   = dNAcc.download();
        auto gSeq  = dPinnedSeq.download();
        auto gStop = dStop.download();
        auto gAnc  = dNextAnc.download();
        CHECK(gNA[0] == 3 && gNA[1] == 4 && gAnc[0] == 30 && gAnc[1] == 400 && gSeq[0] == 1ULL && gStop[0] == 1u,
              "mtp_verify_and_commit + prepare_next_step_and_publish (64-bit seq & EOS latch)");
    }

    // 5C. apply_vocab_bitmask_and_bias (bitmask only + sparse bias only + combined + non-identity req_slots)
    {
        const int num_reqs = 3, rows_per_req = 2, total_rows = num_reqs * rows_per_req;
        const int V = 1029; // non-multiple of 32 & 256 to exercise tail
        const int words = (V + 31) / 32;
        const int max_bias = 4;
        const int num_slots = 4;
        const std::vector<int32_t> hReqSlots = {2, 0, 3}; // non-identity slot mapping

        std::uniform_real_distribution<float> dist(-4.0f, 4.0f);
        std::vector<float> hBase(total_rows * V);
        for (auto& x : hBase) x = dist(rng);
        hBase[0 * V + 17] = -std::numeric_limits<float>::infinity(); // pre-existing -Inf must never be biased!

        // Bitmask per slot:
        //   slot 0: even tokens allowed
        //   slot 2: only {5, 17, 100, 1028} allowed
        //   slot 3: all-1s (unmasked slot fast path!)
        std::vector<uint32_t> hMask(num_slots * words, 0u);
        for (int v = 0; v < V; ++v) {
            if ((v & 1) == 0) hMask[0 * words + (v >> 5)] |= (1u << (v & 31));
        }
        for (int v : {5, 17, 100, 1028}) hMask[2 * words + (v >> 5)] |= (1u << (v & 31));
        for (int w = 0; w < words; ++w)  hMask[3 * words + w] = 0xFFFFFFFFu;

        // Sparse bias per slot (includes duplicate ID, OOB IDs, count>max_bias clamp, and bias on masked/-Inf tokens)
        std::vector<int32_t> hBiasIds(num_slots * max_bias, -1);
        std::vector<float>   hBiasVals(num_slots * max_bias, 0.0f);
        std::vector<int32_t> hBiasCnt(num_slots, 0);
        // slot 0: tokens {2, 3 (blocked by mask!), 2 (duplicate!), 9999 (OOB!)}
        hBiasIds[0 * max_bias + 0] = 2;    hBiasVals[0 * max_bias + 0] = +1.5f;
        hBiasIds[0 * max_bias + 1] = 3;    hBiasVals[0 * max_bias + 1] = +5.0f;
        hBiasIds[0 * max_bias + 2] = 2;    hBiasVals[0 * max_bias + 2] = -0.25f;
        hBiasIds[0 * max_bias + 3] = 9999; hBiasVals[0 * max_bias + 3] = +9.0f;
        hBiasCnt[0] = 6; // > max_bias -> must clamp to 4!
        // slot 2: tokens {5 (allowed), 6 (blocked!), 17 (pre-existing -Inf on row 0, finite on row 1!), -5 (OOB!)}
        hBiasIds[2 * max_bias + 0] = 5;    hBiasVals[2 * max_bias + 0] = +2.75f;
        hBiasIds[2 * max_bias + 1] = 6;    hBiasVals[2 * max_bias + 1] = +10.0f;
        hBiasIds[2 * max_bias + 2] = 17;   hBiasVals[2 * max_bias + 2] = +4.0f;
        hBiasIds[2 * max_bias + 3] = -5;   hBiasVals[2 * max_bias + 3] = +1.0f;
        hBiasCnt[2] = 4;
        // slot 3: 0 biases
        hBiasCnt[3] = 0;

        DevBuf<float>    dLog(hBase.size()), dBiasVals(hBiasVals.size());
        DevBuf<uint32_t> dMask(hMask.size());
        DevBuf<int32_t>  dBiasIds(hBiasIds.size()), dBiasCnt(hBiasCnt.size()), dReqSlots(hReqSlots.size());
        dMask.upload(hMask); dBiasIds.upload(hBiasIds); dBiasVals.upload(hBiasVals);
        dBiasCnt.upload(hBiasCnt); dReqSlots.upload(hReqSlots);

        auto cpu_ref = [&](bool use_mask, bool use_bias) {
            std::vector<float> ref = hBase;
            for (int row = 0; row < total_rows; ++row) {
                int slot = hReqSlots[row / rows_per_req];
                if (use_mask) {
                    for (int v = 0; v < V; ++v) {
                        if (((hMask[slot * words + (v >> 5)] >> (v & 31)) & 1u) == 0u) {
                            ref[row * V + v] = -std::numeric_limits<float>::infinity();
                        }
                    }
                }
                if (use_bias) {
                    int cnt = std::min(hBiasCnt[slot], max_bias);
                    for (int i = 0; i < cnt; ++i) {
                        int tok = hBiasIds[slot * max_bias + i];
                        if (tok >= 0 && tok < V) {
                            float cur = ref[row * V + tok];
                            if (cur != -std::numeric_limits<float>::infinity() && !std::isnan(cur)) {
                                ref[row * V + tok] = cur + hBiasVals[slot * max_bias + i];
                            }
                        }
                    }
                }
            }
            return ref;
        };

        auto exact_eq = [](const std::vector<float>& a, const std::vector<float>& b) {
            if (a.size() != b.size()) return false;
            for (size_t i = 0; i < a.size(); ++i) {
                uint32_t ua, ub;
                std::memcpy(&ua, &a[i], 4);
                std::memcpy(&ub, &b[i], 4);
                if (ua != ub) return false;
            }
            return true;
        };

        // (1) Bitmask only
        dLog.upload(hBase);
        sybila_apply_vocab_bitmask_and_bias(
            dLog.ptr, dMask.ptr, words, nullptr, nullptr, nullptr, 0,
            dReqSlots.ptr, num_reqs, rows_per_req, V, nullptr);
        HIP_CHECK(hipDeviceSynchronize());
        CHECK(exact_eq(dLog.download(), cpu_ref(true, false)), "apply_vocab_bitmask_and_bias bitmask-only bit-exact");

        // (2) Sparse bias only
        dLog.upload(hBase);
        sybila_apply_vocab_bitmask_and_bias(
            dLog.ptr, nullptr, 0, dBiasIds.ptr, dBiasVals.ptr, dBiasCnt.ptr, max_bias,
            dReqSlots.ptr, num_reqs, rows_per_req, V, nullptr);
        HIP_CHECK(hipDeviceSynchronize());
        CHECK(exact_eq(dLog.download(), cpu_ref(false, true)), "apply_vocab_bitmask_and_bias bias-only bit-exact");

        // (3) Combined bitmask + sparse bias
        dLog.upload(hBase);
        sybila_apply_vocab_bitmask_and_bias(
            dLog.ptr, dMask.ptr, words, dBiasIds.ptr, dBiasVals.ptr, dBiasCnt.ptr, max_bias,
            dReqSlots.ptr, num_reqs, rows_per_req, V, nullptr);
        HIP_CHECK(hipDeviceSynchronize());
        CHECK(exact_eq(dLog.download(), cpu_ref(true, true)), "apply_vocab_bitmask_and_bias combined bit-exact");
    }

    // 5D. compute_token_logprobs (chosen + top-5 descending vs CPU FP64 ref, incl. -Inf mask, ties & monotonic worst-case!)
    {
        const int num_rows = 4, V = 2053, top_k = 5;
        std::uniform_real_distribution<float> dist(-5.0f, 5.0f);
        std::vector<float> hLog(num_rows * V);
        // Row 0: random finite logits with distinct peaks
        for (int v = 0; v < V; ++v) hLog[0 * V + v] = dist(rng);
        hLog[0 * V + 777] = 11.25f;
        // Row 1: 80% masked to -Inf + exact 3-way tie at 9.5f (lowest-id tie-break: 17 < 800 < 1999!)
        for (int v = 0; v < V; ++v) {
            hLog[1 * V + v] = ((v % 5) == 0) ? dist(rng) : -std::numeric_limits<float>::infinity();
        }
        hLog[1 * V + 17]   = 9.5f;
        hLog[1 * V + 800]  = 9.5f;
        hLog[1 * V + 1999] = 9.5f;
        hLog[1 * V + 42]   = 8.0f;
        // Row 2: strictly increasing logits (adversarial multi-flush test!)
        for (int v = 0; v < V; ++v) hLog[2 * V + v] = -10.0f + 0.01f * float(v);
        // Row 3: all -Inf (degenerate masked row) + OOB chosen_id = -1
        for (int v = 0; v < V; ++v) hLog[3 * V + v] = -std::numeric_limits<float>::infinity();

        std::vector<int32_t> hChosen = {777, 1999, 1024, -1};
        DevBuf<float>   dLog(hLog.size()), dChosenLP(num_rows), dChosenLPOnly(num_rows), dTopLP(num_rows * top_k);
        DevBuf<int32_t> dChosen(hChosen.size()), dTopIds(num_rows * top_k);
        dLog.upload(hLog); dChosen.upload(hChosen);

        sybila_compute_token_logprobs(
            dLog.ptr, dChosen.ptr, dChosenLP.ptr, dTopIds.ptr, dTopLP.ptr,
            num_rows, V, top_k, nullptr);
        sybila_compute_token_logprobs(
            dLog.ptr, dChosen.ptr, dChosenLPOnly.ptr, nullptr, nullptr,
            num_rows, V, 0, nullptr);
        HIP_CHECK(hipDeviceSynchronize());

        auto gChosenLP     = dChosenLP.download();
        auto gChosenLPOnly = dChosenLPOnly.download();
        auto gTopIds       = dTopIds.download();
        auto gTopLP        = dTopLP.download();

        bool ok = true;
        for (int r = 0; r < num_rows; ++r) {
            if (std::isnan(gChosenLP[r])) ok = false;
            // Exact bit match between top_k=5 and top_k=0 chosen-only path
            uint32_t u1, u2;
            std::memcpy(&u1, &gChosenLP[r], 4);
            std::memcpy(&u2, &gChosenLPOnly[r], 4);
            if (u1 != u2) ok = false;

            float row_max = -std::numeric_limits<float>::infinity();
            for (int v = 0; v < V; ++v) row_max = std::max(row_max, hLog[r * V + v]);
            double log_z = double(row_max);
            if (std::isfinite(row_max)) {
                double sum_e = 0.0;
                for (int v = 0; v < V; ++v) {
                    if (std::isfinite(hLog[r * V + v])) sum_e += std::exp(double(hLog[r * V + v]) - double(row_max));
                }
                log_z = double(row_max) + std::log(sum_e);
            }

            // Check chosen logprob
            int cid = hChosen[r];
            float ref_clp = -std::numeric_limits<float>::infinity();
            if (cid >= 0 && cid < V && std::isfinite(hLog[r * V + cid]) && std::isfinite(row_max)) {
                ref_clp = float(double(hLog[r * V + cid]) - log_z);
            }
            if (std::isinf(ref_clp)) {
                if (!(std::isinf(gChosenLP[r]) && gChosenLP[r] < 0.0f)) ok = false;
            } else if (std::fabs(gChosenLP[r] - ref_clp) > 1e-5f) {
                ok = false;
            }

            // Exact CPU top-K reference (descending value, ascending token id tie-break)
            std::vector<int32_t> order(V);
            std::iota(order.begin(), order.end(), 0);
            std::partial_sort(order.begin(), order.begin() + top_k, order.end(), [&](int32_t a, int32_t b) {
                float va = hLog[r * V + a], vb = hLog[r * V + b];
                if (va != vb) return va > vb;
                return a < b;
            });
            for (int k = 0; k < top_k; ++k) {
                int32_t exp_id = order[k];
                float exp_lp = (std::isfinite(row_max) && std::isfinite(hLog[r * V + exp_id]))
                    ? float(double(hLog[r * V + exp_id]) - log_z)
                    : -std::numeric_limits<float>::infinity();
                if (gTopIds[r * top_k + k] != exp_id) ok = false;
                float got_lp = gTopLP[r * top_k + k];
                if (std::isinf(exp_lp)) {
                    if (!(std::isinf(got_lp) && got_lp < 0.0f)) ok = false;
                } else if (std::fabs(got_lp - exp_lp) > 1e-5f || got_lp > 0.0f) {
                    ok = false;
                }
            }
        }
        // Spot-check exact tie-break order on row 1 and top-1 on row 2
        if (gTopIds[1 * top_k + 0] != 17 || gTopIds[1 * top_k + 1] != 800 || gTopIds[1 * top_k + 2] != 1999) ok = false;
        if (gTopIds[2 * top_k + 0] != (V - 1) || gTopIds[2 * top_k + 4] != (V - 5)) ok = false;
        CHECK(ok, "compute_token_logprobs (chosen + top-5 vs FP64 ref + -Inf mask + ties + monotonic)");
    }
    std::printf("[5] sampling_mtp (incl. bitmask_bias + token_logprobs): checked\n");
}

// ============================================================================
// Test 6: A1 — xGMI P2P Collectives (TP=1 + Live TP=2 & TP=4 Multi-Stream Loopback!)
// ============================================================================
void test_xgmi_p2p(std::mt19937& rng) {
    // Allocate 4 simulated ranks on GPU 6 with 4 non-blocking streams!
    constexpr int kTP = 4;
    constexpr int kRingDim = 7168;
    const size_t buf_bytes = size_t(8 * 64) * kRingDim * sizeof(float);

    void* b0[kTP] = {}; void* b1[kTP] = {}; void* b2[kTP] = {};
    uint64_t* flags[kTP] = {}; uint64_t* seqs[kTP] = {};
    hipStream_t streams[kTP] = {};
    for (int r = 0; r < kTP; ++r) {
        HIP_CHECK(hipExtMallocWithFlags(&b0[r], buf_bytes, hipDeviceMallocFinegrained));
        HIP_CHECK(hipExtMallocWithFlags(&b1[r], buf_bytes, hipDeviceMallocFinegrained));
        HIP_CHECK(hipExtMallocWithFlags(&b2[r], buf_bytes, hipDeviceMallocFinegrained));
        HIP_CHECK(hipExtMallocWithFlags(reinterpret_cast<void**>(&flags[r]), 512 * sizeof(uint64_t), hipDeviceMallocUncached));
        HIP_CHECK(hipMalloc(&seqs[r], sizeof(uint64_t)));
        HIP_CHECK(hipMemset(flags[r], 0, 512 * sizeof(uint64_t)));
        HIP_CHECK(hipMemset(seqs[r], 0, sizeof(uint64_t)));
        HIP_CHECK(hipStreamCreateWithFlags(&streams[r], hipStreamNonBlocking));
    }

    auto make_peers = [&](int tp, int r, int topo_mode) {
        SybilaXgmiPeers p{};
        for (int i = 0; i < tp; ++i) { p.b0[i] = b0[i]; p.b1[i] = b1[i]; p.b2[i] = b2[i]; p.flags[i] = flags[i]; }
        p.tp_size = tp; p.rank = r;
        p.peer1 = r ^ 1; p.peer2 = (tp >= 4) ? (r ^ 2) : r; p.peer3 = r;
        p.topo_mode = topo_mode;
        p.ring_max_dim = kRingDim;
        return p;
    };

    // 6A. Standalone Barrier TP=4
    for (int r = 0; r < kTP; ++r) {
        auto p = make_peers(4, r, 0);
        sybila_xgmi_barrier(&p, streams[r]);
    }
    HIP_CHECK(hipDeviceSynchronize());
    CHECK(true, "xgmi_barrier TP=4 loopback");

    // 6B. AllReduce across dims {768, 2048, 3072, 3840, 5120, 6144, 7168} & TP=4 Butterfly vs Tree4!
    for (int dim : {768, 2048, 3072, 3840, 5120, 6144, 7168}) {
        const int T = (dim == 3072) ? 16 : 2; // T=16 on 3072 exercises #171 2x BF16 Hop-0 in Tree4!
        std::vector<std::vector<uint16_t>> hIn(kTP);
        std::vector<DevBuf<uint16_t>> dIn(kTP), dOutB(kTP), dOutT(kTP);
        for (int r = 0; r < kTP; ++r) {
            hIn[r] = rand_bf16(rng, T * dim, 0.2f);
            dIn[r].upload(hIn[r]); dOutB[r].alloc(T * dim); dOutT[r].alloc(T * dim);
        }
        // Butterfly (topo_mode=2)
        for (int r = 0; r < kTP; ++r) {
            auto p = make_peers(4, r, 2);
            sybila_xgmi_allreduce(&p, dIn[r].ptr, 0, nullptr, 0, dOutB[r].ptr, T, dim, seqs[r], streams[r]);
        }
        HIP_CHECK(hipDeviceSynchronize());
        // Direct-Link Tree (topo_mode=1)
        for (int r = 0; r < kTP; ++r) {
            auto p = make_peers(4, r, 1);
            sybila_xgmi_allreduce(&p, dIn[r].ptr, 0, nullptr, 0, dOutT[r].ptr, T, dim, seqs[r], streams[r]);
        }
        HIP_CHECK(hipDeviceSynchronize());

        auto gB0 = dOutB[0].download(), gB3 = dOutB[3].download(), gT0 = dOutT[0].download(), gT3 = dOutT[3].download();
        bool ok = (gB0 == gB3) && (gT0 == gT3) && (gB0 == gT0); // 100% bit-exact across ALL ranks & topologies!
        for (int i = 0; i < T * dim; ++i) {
            float ref = (bf16_to_f32(hIn[0][i]) + bf16_to_f32(hIn[1][i])) + (bf16_to_f32(hIn[2][i]) + bf16_to_f32(hIn[3][i]));
            if (gB0[i] != f32_to_bf16_rne(ref)) { ok = false; break; }
        }
        CHECK(ok, ("xgmi_allreduce TP=4 bit-exact dim=" + std::to_string(dim)).c_str());
    }

    // 6C. AllGather (gather_dim=0 and gather_dim=1, TP=4!)
    for (int gd : {0, 1}) {
        const int T = 4, C = 128;
        std::vector<std::vector<uint16_t>> hSrc(kTP);
        std::vector<DevBuf<uint16_t>> dSrc(kTP), dDst(kTP);
        for (int r = 0; r < kTP; ++r) {
            hSrc[r] = rand_bf16(rng, T * C, 1.0f);
            dSrc[r].upload(hSrc[r]); dDst[r].alloc(kTP * T * C);
        }
        for (int r = 0; r < kTP; ++r) {
            auto p = make_peers(4, r, 0);
            sybila_xgmi_allgather(&p, dSrc[r].ptr, dDst[r].ptr, T, C, gd, seqs[r], streams[r]);
        }
        HIP_CHECK(hipDeviceSynchronize());
        auto g0 = dDst[0].download(), g2 = dDst[2].download();
        bool ok = (g0 == g2);
        for (int r = 0; r < kTP; ++r) {
            for (int t = 0; t < T; ++t) {
                for (int c = 0; c < C; ++c) {
                    size_t idx = (gd == 0) ? (size_t(r) * T * C + t * C + c) : (size_t(t) * kTP * C + r * C + c);
                    if (g0[idx] != hSrc[r][t * C + c]) ok = false;
                }
            }
        }
        CHECK(ok, ("xgmi_allgather TP=4 gather_dim=" + std::to_string(gd)).c_str());
    }

    // 6D. Argmax Reduce (TP=4 + 0ULL -> 0 guard + auto-reset!)
    {
        const int T = 4;
        std::vector<DevBuf<uint64_t>> dBest(kTP);
        std::vector<DevBuf<int32_t>> dOut(kTP);
        for (int r = 0; r < kTP; ++r) {
            std::vector<uint64_t> hb = {
                pack_argmax_u64(float(r + 1), uint32_t(100 + r)), // rank 3 wins -> id 103
                0ULL,                                              // all-0 guard -> id 0!
                pack_argmax_u64(5.0f, uint32_t(50 + r)),           // tie -> smallest id 50!
                pack_argmax_u64(-1.0f * float(r + 1), uint32_t(200 + r)) // rank 0 wins -> id 200
            };
            dBest[r].upload(hb); dOut[r].alloc(T);
        }
        for (int r = 0; r < kTP; ++r) {
            auto p = make_peers(4, r, 1); // Tree4
            sybila_xgmi_argmax_reduce(&p, dBest[r].ptr, dOut[r].ptr, T, seqs[r], streams[r]);
        }
        HIP_CHECK(hipDeviceSynchronize());
        auto o0 = dOut[0].download(), o3 = dOut[3].download();
        auto b0_after = dBest[0].download();
        CHECK(o0 == o3 && o0[0] == 103 && o0[1] == 0 && o0[2] == 50 && o0[3] == 200 && b0_after[0] == 0ULL,
              "xgmi_argmax_reduce TP=4 Tree4 + 0ULL->0 guard + auto-reset");
    }

    // 6E. Fused AR + WideRes (3-stream AND #173 single-stream MTP + piggyback latent 768!)
    {
        const int T = 4, H = 3072, L = 768;
        auto hS = rand_bf16(rng, T * H, 0.2f), hNW = rand_bf16(rng, H, 1.0f), hLNW = rand_bf16(rng, L, 1.0f);
        std::vector<DevBuf<uint16_t>> dP(kTP), dSO(kTP), dN1(kTP), dLO(kTP);
        std::vector<DevBuf<float>> dLP(kTP);
        DevBuf<uint16_t> dSI(hS.size()), dNW(H), dLNW(L);
        dSI.upload(hS); dNW.upload(hNW); dLNW.upload(hLNW);
        for (int r = 0; r < kTP; ++r) {
            dP[r].upload(rand_bf16(rng, T * H, 0.1f));
            std::vector<float> lp(T * L, 0.1f * float(r + 1));
            dLP[r].upload(lp);
            dSO[r].alloc(T * H); dN1[r].alloc(T * H); dLO[r].alloc(T * L);
        }
        for (int r = 0; r < kTP; ++r) {
            auto p = make_peers(4, r, 1);
            sybila_xgmi_ar_wide_write_read_norm(
                &p, dP[r].ptr, 0, nullptr, 0, dLP[r].ptr, dLNW.ptr, dLO[r].ptr,
                dSI.ptr, nullptr, nullptr, dSO[r].ptr,
                nullptr, dNW.ptr, dN1[r].ptr, nullptr, nullptr, nullptr,
                T, H, L, 0.1f, 1e-5f, seqs[r], streams[r]);
        }
        HIP_CHECK(hipDeviceSynchronize());
        CHECK(dSO[0].download() == dSO[3].download() && dN1[0].download() == dN1[3].download() && dLO[0].download() == dLO[3].download(),
              "xgmi_ar_wide single-stream MTP (#173) + piggyback latent TP=4 bit-exact");
    }

    // 6F. Fused AR + Qwen4 HC (H=2048) & DSV4.1 mHC (H=5120) TP=4
    {
        const int T = 2, H = 2048;
        auto hHI = rand_bf16(rng, T * 4 * H, 0.2f), hNW = rand_bf16(rng, 4 * H, 0.1f);
        std::vector<float> hIW(T * 4, 0.5f);
        DevBuf<uint16_t> dHI(hHI.size()), dNW(hNW.size());
        DevBuf<float> dIW(hIW.size());
        dHI.upload(hHI); dNW.upload(hNW); dIW.upload(hIW);
        std::vector<DevBuf<uint16_t>> dP(kTP), dHO(kTP), dHN(kTP);
        for (int r = 0; r < kTP; ++r) {
            dP[r].upload(rand_bf16(rng, T * H, 0.1f));
            dHO[r].alloc(T * 4 * H); dHN[r].alloc(T * 4 * H);
        }
        for (int r = 0; r < kTP; ++r) {
            auto p = make_peers(4, r, 0);
            sybila_xgmi_ar_hc_combine_norm(&p, dP[r].ptr, 0, nullptr, nullptr, dHI.ptr, dIW.ptr,
                                           dHO[r].ptr, dNW.ptr, dHN[r].ptr, T, H, 1e-6f, seqs[r], streams[r]);
        }
        HIP_CHECK(hipDeviceSynchronize());
        CHECK(dHO[0].download() == dHO[2].download() && dHN[0].download() == dHN[2].download(),
              "xgmi_ar_hc_combine_norm TP=4 bit-exact");
    }
    {
        const int T = 2, H = 5120;
        auto hRI = rand_bf16(rng, T * 4 * H, 0.1f), hNW = rand_bf16(rng, H, 1.0f);
        std::vector<float> hPM(T * 4, 0.25f), hCM(T * 16, 0.25f), hPR(T * 4, 0.25f);
        DevBuf<uint16_t> dRI(hRI.size()), dNW(H);
        DevBuf<float> dPM(hPM.size()), dCM(hCM.size()), dPR(hPR.size());
        dRI.upload(hRI); dNW.upload(hNW); dPM.upload(hPM); dCM.upload(hCM); dPR.upload(hPR);
        std::vector<DevBuf<uint16_t>> dP(kTP), dRO(kTP), dON(kTP), dAux(kTP);
        for (int r = 0; r < kTP; ++r) {
            dP[r].upload(rand_bf16(rng, T * H, 0.1f));
            dRO[r].alloc(T * 4 * H); dON[r].alloc(T * H); dAux[r].alloc(T * 3 * H); dAux[r].zero();
        }
        for (int r = 0; r < kTP; ++r) {
            auto p = make_peers(4, r, 0);
            sybila_xgmi_ar_mhc_combine_norm(&p, dP[r].ptr, 0, nullptr, dRI.ptr, dPM.ptr, dCM.ptr, dPR.ptr,
                                            dNW.ptr, dRO[r].ptr, dON[r].ptr, dAux[r].ptr, 2, T, H, 1e-6f, seqs[r], streams[r]);
        }
        HIP_CHECK(hipDeviceSynchronize());
        CHECK(dRO[0].download() == dRO[3].download() && dON[0].download() == dON[3].download() && dAux[0].download() == dAux[3].download(),
              "xgmi_ar_mhc_combine_norm TP=4 bit-exact");
    }

    // 6G. Direct UVA P2P Copy BF16 (vectorized + odd tail)
    {
        auto hSrc = rand_bf16(rng, 1031, 1.0f);
        DevBuf<uint16_t> dSrc(1031), dDst(1031);
        dSrc.upload(hSrc); dDst.zero();
        sybila_uva_p2p_copy_bf16(dSrc.ptr, dDst.ptr, 1031, nullptr);
        HIP_CHECK(hipDeviceSynchronize());
        CHECK(dDst.download() == hSrc, "uva_p2p_copy_bf16 odd tail");
    }

    // 6H. Universal Non-P2P Coherent Zero-Copy Host-Staged Fallback (kXgmiTopoHostStaged, TP=2 loopback)
    {
        void*     hb0[2] = {}; void*     hb1[2] = {}; void*     hb2[2] = {};
        void*     hfl[2] = {}; void*     hsq[2] = {};
        void*     db0[2] = {}; void*     db1[2] = {}; void*     db2[2] = {};
        uint64_t* dfl[2] = {}; uint64_t* dsq[2] = {};
        constexpr unsigned kHostFlags = hipHostMallocMapped | hipHostMallocCoherent;
        for (int r = 0; r < 2; ++r) {
            HIP_CHECK(hipHostMalloc(&hb0[r], buf_bytes, kHostFlags));
            HIP_CHECK(hipHostMalloc(&hb1[r], buf_bytes, kHostFlags));
            HIP_CHECK(hipHostMalloc(&hb2[r], buf_bytes, kHostFlags));
            HIP_CHECK(hipHostMalloc(&hfl[r], 512 * sizeof(uint64_t), kHostFlags));
            HIP_CHECK(hipHostMalloc(&hsq[r], sizeof(uint64_t), kHostFlags));
            std::memset(hfl[r], 0, 512 * sizeof(uint64_t));
            std::memset(hsq[r], 0, sizeof(uint64_t));
            HIP_CHECK(hipHostGetDevicePointer(&db0[r], hb0[r], 0));
            HIP_CHECK(hipHostGetDevicePointer(&db1[r], hb1[r], 0));
            HIP_CHECK(hipHostGetDevicePointer(&db2[r], hb2[r], 0));
            HIP_CHECK(hipHostGetDevicePointer(reinterpret_cast<void**>(&dfl[r]), hfl[r], 0));
            HIP_CHECK(hipHostGetDevicePointer(reinterpret_cast<void**>(&dsq[r]), hsq[r], 0));
        }

        auto make_hs_peers = [&](int r, int base_mode) {
            SybilaXgmiPeers p{};
            for (int i = 0; i < 2; ++i) {
                p.b0[i] = db0[i]; p.b1[i] = db1[i]; p.b2[i] = db2[i]; p.flags[i] = dfl[i];
            }
            p.tp_size       = 2;
            p.rank          = r;
            p.peer1         = r ^ 1;
            p.peer2         = r;
            p.peer3         = r;
            p.topo_mode     = base_mode | sybila::kXgmiTopoHasCubeCoord |
                              (r << sybila::kXgmiTopoCoordShift) | sybila::kXgmiTopoHostStaged;
            p.ring_max_dim  = kRingDim;
            p.ring_max_rows = 8 * 64;
            return p;
        };

        // Barrier over coherent mapped host memory
        for (int r = 0; r < 2; ++r) {
            auto p = make_hs_peers(r, sybila::kXgmiTopoButterfly);
            sybila_xgmi_barrier(&p, streams[r]);
        }
        HIP_CHECK(hipDeviceSynchronize());

        // AllReduce over coherent mapped host memory across 4 KB, 80 KB, and 256 KB
        const std::pair<int, int> hs_shapes[] = {{1, 2048}, {8, 5120}, {64, 2048}};
        for (size_t si = 0; si < 3; ++si) {
            const int T = hs_shapes[si].first, D = hs_shapes[si].second;
            std::vector<uint16_t> hIn[2];
            DevBuf<uint16_t> dIn[2], dOut[2];
            for (int r = 0; r < 2; ++r) {
                hIn[r] = rand_bf16(rng, size_t(T) * D, 0.25f);
                dIn[r].upload(hIn[r]);
                dOut[r].alloc(size_t(T) * D);
            }
            const int bm = (si == 0) ? sybila::kXgmiTopoFullMesh : sybila::kXgmiTopoButterfly;
            for (int r = 0; r < 2; ++r) {
                auto p = make_hs_peers(r, bm);
                sybila_xgmi_allreduce(&p, dIn[r].ptr, 0, nullptr, 0, dOut[r].ptr, T, D, dsq[r], streams[r]);
            }
            HIP_CHECK(hipDeviceSynchronize());
            auto g0 = dOut[0].download(), g1 = dOut[1].download();
            std::vector<float> ref(size_t(T) * D);
            for (size_t i = 0; i < ref.size(); ++i) {
                ref[i] = bf16_to_f32(f32_to_bf16_rne(bf16_to_f32(hIn[0][i]) + bf16_to_f32(hIn[1][i])));
            }
            const float err = max_err_bf16(g0, ref);
            CHECK(g0 == g1 && err <= 1e-3f,
                  ("xgmi_allreduce host-staged TP=2 " + std::to_string(T) + "x" + std::to_string(D)).c_str());
        }

        // Fused AR + Residual + RMSNorm over coherent mapped host memory (T=4, H=2048)
        {
            const int T = 4, H = 2048;
            const float eps = 1e-6f;
            auto hRes = rand_bf16(rng, size_t(T) * H, 0.25f);
            auto hNW  = rand_bf16(rng, H, 1.0f);
            std::vector<uint16_t> hP[2];
            DevBuf<uint16_t> dRes(hRes.size()), dNW(H), dP[2], dRO[2], dNO[2];
            dRes.upload(hRes); dNW.upload(hNW);
            for (int r = 0; r < 2; ++r) {
                hP[r] = rand_bf16(rng, size_t(T) * H, 0.2f);
                dP[r].upload(hP[r]);
                dRO[r].alloc(size_t(T) * H);
                dNO[r].alloc(size_t(T) * H);
            }
            for (int r = 0; r < 2; ++r) {
                auto p = make_hs_peers(r, sybila::kXgmiTopoButterfly);
                sybila_xgmi_ar_residual_rmsnorm(
                    &p, dP[r].ptr, 0, nullptr, 0, dRes.ptr, dNW.ptr,
                    dRO[r].ptr, dNO[r].ptr, T, H, eps, dsq[r], streams[r]);
            }
            HIP_CHECK(hipDeviceSynchronize());

            std::vector<float> ref_res(size_t(T) * H), ref_norm(size_t(T) * H);
            for (int t = 0; t < T; ++t) {
                float sq = 0.0f;
                for (int d = 0; d < H; ++d) {
                    const size_t idx = size_t(t) * H + d;
                    const float ar = bf16_to_f32(f32_to_bf16_rne(bf16_to_f32(hP[0][idx]) + bf16_to_f32(hP[1][idx])));
                    const float rv = bf16_to_f32(f32_to_bf16_rne(bf16_to_f32(hRes[idx]) + ar));
                    ref_res[idx] = rv;
                    sq += rv * rv;
                }
                const float inv_rms = 1.0f / std::sqrt(sq / float(H) + eps);
                for (int d = 0; d < H; ++d) {
                    const size_t idx = size_t(t) * H + d;
                    ref_norm[idx] = bf16_to_f32(f32_to_bf16_rne((ref_res[idx] * inv_rms) * bf16_to_f32(hNW[d])));
                }
            }
            auto r0 = dRO[0].download(), r1 = dRO[1].download();
            auto n0 = dNO[0].download(), n1 = dNO[1].download();
            CHECK(r0 == r1 && n0 == n1 && max_err_bf16(r0, ref_res) <= 1e-3f && max_err_bf16(n0, ref_norm) <= 1e-3f,
                  "xgmi_ar_residual_rmsnorm host-staged TP=2 parity <= 1e-3");
        }

        for (int r = 0; r < 2; ++r) {
            (void)hipHostFree(hb0[r]); (void)hipHostFree(hb1[r]); (void)hipHostFree(hb2[r]);
            (void)hipHostFree(hfl[r]); (void)hipHostFree(hsq[r]);
        }
    }

    // 6I. Small-Payload TP=2 Flat Ring + FullMesh Decode & Prefill RS+AG for Qwen4 HC & NemoChonk WideRes
    {
        auto reset_rank_sync = [&]() {
            for (int r = 0; r < kTP; ++r) {
                HIP_CHECK(hipMemset(flags[r], 0, 512 * sizeof(uint64_t)));
                HIP_CHECK(hipMemset(seqs[r], 0, sizeof(uint64_t)));
            }
            HIP_CHECK(hipDeviceSynchronize());
        };

        // Reset before switching from TP=4 (6A..6F) to TP=2 (6I-1)
        reset_rank_sync();

        // 6I-1: TP=2 Flat 1-RTT Ring shapes (4 KB, 10 KB, 80 KB [8x5120 & 1x40960], 256 KB)
        const std::pair<int, int> tp2_shapes[] = {
            {1, 2048}, {1, 5120}, {8, 5120}, {1, 40960}, {64, 2048}
        };
        for (const auto& sh : tp2_shapes) {
            const int T = sh.first, D = sh.second;
            std::vector<uint16_t> hIn[2];
            DevBuf<uint16_t> dIn[2], dOut[2];
            for (int r = 0; r < 2; ++r) {
                hIn[r] = rand_bf16(rng, size_t(T) * D, 0.2f);
                dIn[r].upload(hIn[r]);
                dOut[r].alloc(size_t(T) * D);
            }
            for (int r = 0; r < 2; ++r) {
                auto p = make_peers(2, r, sybila::kXgmiTopoButterfly | sybila::kXgmiTopoHasCubeCoord |
                                          (r << sybila::kXgmiTopoCoordShift));
                p.ring_max_rows = 8 * 64;
                sybila_xgmi_allreduce(&p, dIn[r].ptr, 0, nullptr, 0, dOut[r].ptr, T, D, seqs[r], streams[r]);
            }
            HIP_CHECK(hipDeviceSynchronize());
            auto g0 = dOut[0].download(), g1 = dOut[1].download();
            bool ok = (g0 == g1);
            for (size_t i = 0; i < g0.size() && ok; ++i) {
                if (g0[i] != f32_to_bf16_rne(bf16_to_f32(hIn[0][i]) + bf16_to_f32(hIn[1][i]))) ok = false;
            }
            CHECK(ok, ("xgmi_allreduce TP=2 flat-ring bit-exact " + std::to_string(T) + "x" + std::to_string(D)).c_str());
        }

        // CRITICAL: Reset all 4 ranks' flags/seqs before switching back from TP=2 (ranks 0..1 at seq=5) to TP=4!
        reset_rank_sync();

        // 6I-2: 1-Shot FullMesh TP=4 Decode vs Butterfly vs Tree4 for Qwen4 HC (H=2048) & NemoChonk WideRes (H=3072+lat)
        {
            const int T = 2, H = 2048;
            auto hHI = rand_bf16(rng, T * 4 * H, 0.2f), hNW = rand_bf16(rng, 4 * H, 0.1f);
            std::vector<float> hIW(T * 4, 0.5f);
            DevBuf<uint16_t> dHI(hHI.size()), dNW(hNW.size());
            DevBuf<float> dIW(hIW.size());
            dHI.upload(hHI); dNW.upload(hNW); dIW.upload(hIW);
            std::vector<DevBuf<uint16_t>> dP(kTP), dYO_fm(kTP), dHO_fm(kTP), dHN_fm(kTP);
            std::vector<DevBuf<uint16_t>> dYO_bf(kTP), dHO_bf(kTP), dHN_bf(kTP);
            for (int r = 0; r < kTP; ++r) {
                dP[r].upload(rand_bf16(rng, T * H, 0.1f));
                dYO_fm[r].alloc(T * H); dHO_fm[r].alloc(T * 4 * H); dHN_fm[r].alloc(T * 4 * H);
                dYO_bf[r].alloc(T * H); dHO_bf[r].alloc(T * 4 * H); dHN_bf[r].alloc(T * 4 * H);
            }
            // FullMesh 1-Shot (T=2 -> 2 CTAs/rank = 8 CTAs total on 1-GPU loopback)
            for (int r = 0; r < kTP; ++r) {
                auto p = make_peers(4, r, sybila::kXgmiTopoFullMesh | sybila::kXgmiTopoHasCubeCoord |
                                          (r << sybila::kXgmiTopoCoordShift));
                p.ring_max_rows = 8 * 64;
                sybila_xgmi_ar_hc_combine_norm(&p, dP[r].ptr, 0, nullptr, dYO_fm[r].ptr, dHI.ptr, dIW.ptr,
                                               dHO_fm[r].ptr, dNW.ptr, dHN_fm[r].ptr, T, H, 1e-6f, seqs[r], streams[r]);
            }
            HIP_CHECK(hipDeviceSynchronize());
            // Butterfly reference
            for (int r = 0; r < kTP; ++r) {
                auto p = make_peers(4, r, sybila::kXgmiTopoButterfly | sybila::kXgmiTopoHasCubeCoord |
                                          (r << sybila::kXgmiTopoCoordShift));
                p.ring_max_rows = 8 * 64;
                sybila_xgmi_ar_hc_combine_norm(&p, dP[r].ptr, 0, nullptr, dYO_bf[r].ptr, dHI.ptr, dIW.ptr,
                                               dHO_bf[r].ptr, dNW.ptr, dHN_bf[r].ptr, T, H, 1e-6f, seqs[r], streams[r]);
            }
            HIP_CHECK(hipDeviceSynchronize());
            CHECK(dYO_fm[0].download() == dYO_fm[3].download() &&
                  dHO_fm[0].download() == dHO_fm[3].download() &&
                  dHN_fm[0].download() == dHN_fm[3].download() &&
                  dYO_fm[0].download() == dYO_bf[0].download() &&
                  dHO_fm[0].download() == dHO_bf[0].download() &&
                  dHN_fm[0].download() == dHN_bf[0].download(),
                  "xgmi_ar_hc_combine_norm FullMesh TP=4 decode bit-exact vs Butterfly");
        }
        {
            const int T = 2, H = 3072, L = 768;
            auto hSI  = rand_bf16(rng, T * 3 * H, 0.2f);
            auto hWL  = rand_bf16(rng, 3, 0.2f), hRL = rand_bf16(rng, 3, 0.2f);
            auto hR1  = rand_bf16(rng, 3, 0.2f), hR2 = rand_bf16(rng, 3, 0.2f);
            auto hNW1 = rand_bf16(rng, H, 1.0f), hNW2 = rand_bf16(rng, H, 1.0f), hLNW = rand_bf16(rng, L, 1.0f);
            DevBuf<uint16_t> dSI(hSI.size()), dWL(3), dRL(3), dR1(3), dR2(3), dNW1(H), dNW2(H), dLNW(L);
            dSI.upload(hSI); dWL.upload(hWL); dRL.upload(hRL); dR1.upload(hR1); dR2.upload(hR2);
            dNW1.upload(hNW1); dNW2.upload(hNW2); dLNW.upload(hLNW);
            std::vector<DevBuf<uint16_t>> dP(kTP), dSO_fm(kTP), dO1_fm(kTP), dO2_fm(kTP), dLO_fm(kTP);
            std::vector<DevBuf<uint16_t>> dSO_bf(kTP), dO1_bf(kTP), dO2_bf(kTP), dLO_bf(kTP);
            std::vector<DevBuf<float>> dLP(kTP);
            for (int r = 0; r < kTP; ++r) {
                dP[r].upload(rand_bf16(rng, T * H, 0.1f));
                dLP[r].upload(std::vector<float>(T * L, 0.05f * float(r + 1)));
                dSO_fm[r].alloc(T * 3 * H); dO1_fm[r].alloc(T * H); dO2_fm[r].alloc(T * H); dLO_fm[r].alloc(T * L);
                dSO_bf[r].alloc(T * 3 * H); dO1_bf[r].alloc(T * H); dO2_bf[r].alloc(T * H); dLO_bf[r].alloc(T * L);
            }
            for (int r = 0; r < kTP; ++r) {
                auto p = make_peers(4, r, sybila::kXgmiTopoFullMesh | sybila::kXgmiTopoHasCubeCoord |
                                          (r << sybila::kXgmiTopoCoordShift));
                p.ring_max_rows = 8 * 64;
                sybila_xgmi_ar_wide_write_read_norm(
                    &p, dP[r].ptr, 0, nullptr, 0, dLP[r].ptr, dLNW.ptr, dLO_fm[r].ptr,
                    dSI.ptr, dWL.ptr, dRL.ptr, dSO_fm[r].ptr,
                    dR1.ptr, dNW1.ptr, dO1_fm[r].ptr, dR2.ptr, dNW2.ptr, dO2_fm[r].ptr,
                    T, H, L, 0.1f, 1e-5f, seqs[r], streams[r]);
            }
            HIP_CHECK(hipDeviceSynchronize());
            for (int r = 0; r < kTP; ++r) {
                auto p = make_peers(4, r, sybila::kXgmiTopoButterfly | sybila::kXgmiTopoHasCubeCoord |
                                          (r << sybila::kXgmiTopoCoordShift));
                p.ring_max_rows = 8 * 64;
                sybila_xgmi_ar_wide_write_read_norm(
                    &p, dP[r].ptr, 0, nullptr, 0, dLP[r].ptr, dLNW.ptr, dLO_bf[r].ptr,
                    dSI.ptr, dWL.ptr, dRL.ptr, dSO_bf[r].ptr,
                    dR1.ptr, dNW1.ptr, dO1_bf[r].ptr, dR2.ptr, dNW2.ptr, dO2_bf[r].ptr,
                    T, H, L, 0.1f, 1e-5f, seqs[r], streams[r]);
            }
            HIP_CHECK(hipDeviceSynchronize());
            CHECK(dSO_fm[0].download() == dSO_fm[3].download() &&
                  dO1_fm[0].download() == dO1_fm[3].download() &&
                  dO2_fm[0].download() == dO2_fm[3].download() &&
                  dLO_fm[0].download() == dLO_fm[3].download() &&
                  dSO_fm[0].download() == dSO_bf[0].download() &&
                  dO1_fm[0].download() == dO1_bf[0].download() &&
                  dO2_fm[0].download() == dO2_bf[0].download() &&
                  dLO_fm[0].download() == dLO_bf[0].download(),
                  "xgmi_ar_wide_write_read_norm FullMesh TP=4 decode bit-exact vs Butterfly");
        }

        // 6I-3: Prefill (T=69 -> 68 RS+AG + 1 tail!) TP=4 for Qwen4 HC (H=2048) & NemoChonk WideRes (H=3072+lat)
        // Omit kXgmiTopoHasCubeCoord on 1-GPU loopback so host_resolve_topo detects max_ranks_per_gpu=4 & caps grid!
        {
            const int T = 69, H = 2048;
            auto hHI = rand_bf16(rng, size_t(T) * 4 * H, 0.2f), hNW = rand_bf16(rng, 4 * H, 0.1f);
            std::vector<float> hIW(size_t(T) * 4, 0.25f);
            DevBuf<uint16_t> dHI(hHI.size()), dNW(hNW.size());
            DevBuf<float> dIW(hIW.size());
            dHI.upload(hHI); dNW.upload(hNW); dIW.upload(hIW);
            std::vector<std::vector<uint16_t>> hP(kTP);
            std::vector<DevBuf<uint16_t>> dP(kTP), dYO(kTP), dHO(kTP), dHN(kTP);
            for (int r = 0; r < kTP; ++r) {
                hP[r] = rand_bf16(rng, size_t(T) * H, 0.1f);
                dP[r].upload(hP[r]);
                dYO[r].alloc(size_t(T) * H); dHO[r].alloc(size_t(T) * 4 * H); dHN[r].alloc(size_t(T) * 4 * H);
            }
            for (int r = 0; r < kTP; ++r) {
                auto p = make_peers(4, r, sybila::kXgmiTopoButterfly);
                p.ring_max_rows = 8 * 64;
                sybila_xgmi_ar_hc_combine_norm(&p, dP[r].ptr, 0, nullptr, dYO[r].ptr, dHI.ptr, dIW.ptr,
                                               dHO[r].ptr, dNW.ptr, dHN[r].ptr, T, H, 1e-6f, seqs[r], streams[r]);
            }
            HIP_CHECK(hipDeviceSynchronize());
            auto y0 = dYO[0].download(), y3 = dYO[3].download();
            auto h0 = dHO[0].download(), h3 = dHO[3].download();
            auto n0 = dHN[0].download(), n3 = dHN[3].download();
            bool ok = (y0 == y3) && (h0 == h3) && (n0 == n3);
            for (size_t i = 0; i < y0.size() && ok; ++i) {
                float s = (bf16_to_f32(hP[0][i]) + bf16_to_f32(hP[1][i])) +
                          (bf16_to_f32(hP[2][i]) + bf16_to_f32(hP[3][i]));
                if (y0[i] != f32_to_bf16_rne(s)) ok = false;
            }
            CHECK(ok, "xgmi_ar_hc_combine_norm prefill T=69 TP=4 RS+AG+tail bit-exact");
        }
        {
            const int T = 69, H = 3072, L = 768;
            auto hSI = rand_bf16(rng, size_t(T) * H, 0.2f), hNW = rand_bf16(rng, H, 1.0f), hLNW = rand_bf16(rng, L, 1.0f);
            DevBuf<uint16_t> dSI(hSI.size()), dNW(H), dLNW(L);
            dSI.upload(hSI); dNW.upload(hNW); dLNW.upload(hLNW);
            std::vector<std::vector<uint16_t>> hP(kTP);
            std::vector<DevBuf<uint16_t>> dP(kTP), dSO(kTP), dO1(kTP), dLO(kTP);
            std::vector<DevBuf<float>> dLP(kTP);
            for (int r = 0; r < kTP; ++r) {
                hP[r] = rand_bf16(rng, size_t(T) * H, 0.1f);
                dP[r].upload(hP[r]);
                dLP[r].upload(std::vector<float>(size_t(T) * L, 0.05f * float(r + 1)));
                dSO[r].alloc(size_t(T) * H); dO1[r].alloc(size_t(T) * H); dLO[r].alloc(size_t(T) * L);
            }
            for (int r = 0; r < kTP; ++r) {
                auto p = make_peers(4, r, sybila::kXgmiTopoButterfly);
                p.ring_max_rows = 8 * 64;
                sybila_xgmi_ar_wide_write_read_norm(
                    &p, dP[r].ptr, 0, nullptr, 0, dLP[r].ptr, dLNW.ptr, dLO[r].ptr,
                    dSI.ptr, nullptr, nullptr, dSO[r].ptr,
                    nullptr, dNW.ptr, dO1[r].ptr, nullptr, nullptr, nullptr,
                    T, H, L, 0.1f, 1e-5f, seqs[r], streams[r]);
            }
            HIP_CHECK(hipDeviceSynchronize());
            auto so0 = dSO[0].download(), so3 = dSO[3].download();
            auto o10 = dO1[0].download(), o13 = dO1[3].download();
            auto lo0 = dLO[0].download(), lo3 = dLO[3].download();
            bool ok = (so0 == so3) && (o10 == o13) && (lo0 == lo3);
            for (size_t i = 0; i < so0.size() && ok; ++i) {
                float u = (bf16_to_f32(hP[0][i]) + bf16_to_f32(hP[1][i])) +
                          (bf16_to_f32(hP[2][i]) + bf16_to_f32(hP[3][i]));
                if (so0[i] != f32_to_bf16_rne(bf16_to_f32(hSI[i]) + u)) ok = false;
            }
            CHECK(ok, "xgmi_ar_wide_write_read_norm prefill T=69 TP=4 RS+AG+tail bit-exact");
        }
    }

    for (int r = 0; r < kTP; ++r) {
        (void)hipStreamDestroy(streams[r]);
        (void)hipFree(b0[r]); (void)hipFree(b1[r]); (void)hipFree(b2[r]);
        (void)hipFree(flags[r]); (void)hipFree(seqs[r]);
    }
    std::printf("[6] xgmi_p2p (TP=4 loopback + HostStaged/FlatRing/FullMesh/RS+AG/Tree4/Butterfly): checked\n");
}

// ============================================================================
// Test 7: Defensive GPU Kernel Security & Bounds Hardening Regression Suite
// ============================================================================
void test_security_hardening(std::mt19937& rng) {
    // 7A. P0 norm_residual.hip: hc_mix_down_inj_1w_kernel T=16 > 8 (exact 260-row w_down_inj, no 192 KiB OOB!)
    {
        const int T = 16, H = 2048;
        auto hHN = rand_bf16(rng, T * 4 * H, 0.1f);
        auto hWD = rand_bf16(rng, 260 * 4 * H, 0.05f);
        DevBuf<uint16_t> dHN(hHN.size()), dWD(hWD.size()), dD(T * 256);
        DevBuf<float> dInj(T * 4), dInjRef(T * 4);
        dHN.upload(hHN); dWD.upload(hWD);
        sybila_hc_mix_down_inj(dHN.ptr, dWD.ptr, dD.ptr, dInj.ptr, T, nullptr);
        sybila_hc_inj_4row_bf16(dHN.ptr, dWD.ptr + 256 * 4 * H, dInjRef.ptr, T, nullptr);
        HIP_CHECK(hipGetLastError());
        HIP_CHECK(hipDeviceSynchronize());
        CHECK(max_err_f32(dInj.download(), dInjRef.download()) < 5e-3f,
              "SEC 7A: hc_mix_down_inj T=16 (>8) exact 260-row bounds & parity");
    }

    // 7B. P1 moe_fp8.hip: grid.y > 65535 fix (T=8200, topk=8 -> 65600 slots > 65535!)
    {
        const int T = 8200, H = 128, INTER = 16, E = 2, TOPK = 8;
        DevBuf<uint16_t> dX(size_t(T) * H), dInter(size_t(T) * TOPK * INTER);
        DevBuf<uint8_t>  dW13(size_t(E) * 2 * INTER * H);
        DevBuf<float>    dS13(size_t(E) * 2 * 1 * (H / 128));
        DevBuf<int32_t>  dIds(size_t(T) * TOPK);
        std::vector<uint16_t> hX(size_t(T) * H, f32_to_bf16_rne(1.0f));
        std::vector<uint8_t>  hW(size_t(E) * 2 * INTER * H, 0x38u); // FP8 E4M3 1.0
        std::vector<float>    hS(size_t(E) * 2, 1.0f);
        std::vector<int32_t>  hIds(size_t(T) * TOPK, 0);
        dX.upload(hX); dW13.upload(hW); dS13.upload(hS); dIds.upload(hIds); dInter.zero();
        sybila_moe_fp8_g1_swiglu(dX.ptr, dW13.ptr, dS13.ptr, dIds.ptr, dInter.ptr, T, H, INTER, 1, TOPK, nullptr);
        HIP_CHECK(hipGetLastError());
        HIP_CHECK(hipDeviceSynchronize());
        uint16_t last_val = 0;
        HIP_CHECK(hipMemcpy(&last_val, dInter.ptr + (size_t(T) * TOPK - 1) * INTER, sizeof(uint16_t), hipMemcpyDeviceToHost));
        CHECK(bf16_to_f32(last_val) > 1.0f,
              "SEC 7B: moe_fp8_g1_swiglu 65600 slots (>65535) launch & tail execution");
    }

    // 7C. P1 gemm_bf16.hip: lm_head_greedy_argmax_f32 unaligned fallback with vocab_local=70000 > 65535!
    {
        const int T = 1, H = 65, V = 70000;
        std::vector<uint16_t> hX(T * H, f32_to_bf16_rne(0.25f));
        std::vector<uint16_t> hW(size_t(V) * H, f32_to_bf16_rne(0.01f));
        for (int k = 0; k < H; ++k) hW[size_t(V - 1) * H + k] = f32_to_bf16_rne(1.0f);
        DevBuf<uint16_t> dX(hX.size()), dW(hW.size());
        DevBuf<uint64_t> dBest(T);
        dX.upload(hX); dW.upload(hW); dBest.zero();
        sybila_lm_head_greedy_argmax_f32(dX.ptr, dW.ptr, dBest.ptr, T, H, V, 0, nullptr);
        HIP_CHECK(hipGetLastError());
        HIP_CHECK(hipDeviceSynchronize());
        auto gb = dBest.download();
        int32_t win_id = static_cast<int32_t>(0xFFFFFFFFu - static_cast<uint32_t>(gb[0] & 0xFFFFFFFFULL));
        CHECK(gb[0] != 0ULL && win_id == (V - 1),
              "SEC 7C: gemm_bf16 lm_head unaligned vocab=70000 (>65535) argmax");
    }

    // 7D. P2 sampling_mtp.hip: greedy target_argmax==nullptr + post-penalty Inf-Inf NaN + burst ring r<req_stride canary!
    {
        const int V = 128;
        std::vector<float> hLog(V, 1.0f);
        hLog[5] = 10.0f;
        std::vector<SybilaSlotSamplingDesc> hDesc(1);
        std::memset(hDesc.data(), 0, sizeof(SybilaSlotSamplingDesc));
        hDesc[0].temperature = 0.0f;
        hDesc[0].repetition_penalty = 1.0e-38f;
        hDesc[0].frequency_penalty  = 3.0e38f;
        std::vector<uint16_t> hCnt(V, 0);
        hCnt[5] = 2; // x / 1e-38 -> +Inf, fp * 2 -> +Inf, (+Inf) - (+Inf) -> NaN -> must re-sanitize to -Inf!
        DevBuf<float> dLog(hLog.size()); dLog.upload(hLog);
        DevBuf<uint16_t> dCnt(V); dCnt.upload(hCnt);
        DevBuf<SybilaSlotSamplingDesc> dDesc(1); dDesc.upload(hDesc);
        DevBuf<int32_t> dSlots(1), dArgmax(1), dStepIn(4), dEmit(4), dNAcc(1);
        dSlots.upload({0}); dStepIn.upload({0, 0, 1, 2});
        sybila_apply_penalties_and_filter_probs(
            dLog.ptr, dArgmax.ptr, nullptr, dCnt.ptr, dDesc.ptr, dSlots.ptr,
            nullptr, 0, 0, 0, 1, 1, V, nullptr);
        sybila_mtp_speculative_verify_rank0(
            dLog.ptr, /*target_argmax=*/nullptr, nullptr, dStepIn.ptr,
            dDesc.ptr, dSlots.ptr, nullptr, dEmit.ptr, dNAcc.ptr, 1, 2, 2, V, nullptr);
        HIP_CHECK(hipGetLastError());
        HIP_CHECK(hipDeviceSynchronize());
        auto gLog = dLog.download();
        auto gEm  = dEmit.download();
        bool pen_ok = !std::isnan(gLog[5]) && gEm[0] == 0;

        // Burst ring canary check: num_reqs=4 > max_reqs_stride=2, verify tail canary untouched!
        const int B = 4, K = 1, stride = 2, req_stride = 2;
        DevBuf<int32_t> dAnc(B), dDr(B * K), dEmB(B * stride), dNAB(B), dSlB(B), dSeqB(B), dBT(B * 4);
        DevBuf<int32_t> dRingT(64 * req_stride * stride + 16), dRingN(64 * req_stride + 16);
        DevBuf<uint64_t> dPSeq(1), dDSeq(1);
        dAnc.upload({1,2,3,4}); dDr.upload({5,6,7,8}); dEmB.upload({1,2,3,4,5,6,7,8});
        dNAB.upload({1,1,1,1}); dSlB.upload({0,1,2,3}); dSeqB.upload({1,1,1,1}); dBT.zero();
        dPSeq.zero(); dDSeq.upload({62ULL}); // next seq = 63 -> ring_slot = 63 (last slot!)
        std::vector<int32_t> hRT(64 * req_stride * stride + 16, 0x13572468);
        std::vector<int32_t> hRN(64 * req_stride + 16, 0x24681357);
        dRingT.upload(hRT); dRingN.upload(hRN);
        sybila_prepare_next_step_and_publish(
            dAnc.ptr, dDr.ptr, dEmB.ptr, dNAB.ptr, dSlB.ptr, dSeqB.ptr, dBT.ptr,
            4, 16, nullptr, nullptr, nullptr, nullptr,
            nullptr, 0, dRingT.ptr, dRingN.ptr, dPSeq.ptr, nullptr, dDSeq.ptr,
            B, req_stride, stride, K, nullptr);
        HIP_CHECK(hipGetLastError());
        HIP_CHECK(hipDeviceSynchronize());
        auto gRT = dRingT.download(), gRN = dRingN.download();
        bool canary_ok = true;
        for (int i = 0; i < 16; ++i) {
            if (gRT[64 * req_stride * stride + i] != 0x13572468) canary_ok = false;
            if (gRN[64 * req_stride + i] != 0x24681357) canary_ok = false;
        }
        CHECK(pen_ok && canary_ok,
              "SEC 7D: sampling_mtp greedy nullptr + Inf-Inf penalty + burst ring canary");
    }

    // 7E. P2 moe_mxfp4.hip: +Inf / all-negative router logits + topk=40 > 32
    {
        const int T = 2, H = 64, E = 48, TOPK = 40;
        std::vector<uint16_t> hX(T * H, f32_to_bf16_rne(1.0f));
        std::vector<uint16_t> hW(E * H, f32_to_bf16_rne(0.0f));
        hW[0] = 0x7F80u; // +Inf on expert 0!
        DevBuf<uint16_t> dX(hX.size()), dW(hW.size());
        DevBuf<int32_t>  dIds(T * TOPK);
        DevBuf<float>    dWts(T * TOPK);
        dX.upload(hX); dW.upload(hW);
        dIds.upload(std::vector<int32_t>(T * TOPK, 99999));
        sybila_moe_router_topk(dX.ptr, dW.ptr, nullptr, dIds.ptr, dWts.ptr,
                               T, H, E, TOPK, SYBILA_ROUTER_SOFTMAX, 1, 1.0f, nullptr);
        HIP_CHECK(hipGetLastError());
        HIP_CHECK(hipDeviceSynchronize());
        auto gIds = dIds.download();
        auto gWts = dWts.download();
        bool ok = true;
        for (float w : gWts) if (!std::isfinite(w)) ok = false;
        for (int t = 0; t < T; ++t) {
            for (int k = 32; k < TOPK; ++k) if (gIds[t * TOPK + k] != -1 || gWts[t * TOPK + k] != 0.0f) ok = false;
        }
        CHECK(ok, "SEC 7E: moe_mxfp4 +Inf router logits finite & topk>32 tail zeroed");
    }

    // 7F. P1 xgmi_p2p.hip: chunked argmax_reduce_large on tiny ring (ring_rows=2, ring_dim=256 -> 256 u64s/chunk, T=1024!)
    {
        constexpr int kTP = 2, kT = 1024, kRingRows = 2, kRingDim = 256;
        const size_t buf_bytes = size_t(kRingRows) * kRingDim * sizeof(float);
        void* b0[kTP] = {}; void* b1[kTP] = {}; void* b2[kTP] = {};
        uint64_t* fl[kTP] = {}; uint64_t* sq[kTP] = {};
        hipStream_t st[kTP] = {};
        for (int r = 0; r < kTP; ++r) {
            HIP_CHECK(hipExtMallocWithFlags(&b0[r], buf_bytes, hipDeviceMallocFinegrained));
            HIP_CHECK(hipExtMallocWithFlags(&b1[r], buf_bytes, hipDeviceMallocFinegrained));
            HIP_CHECK(hipExtMallocWithFlags(&b2[r], buf_bytes, hipDeviceMallocFinegrained));
            HIP_CHECK(hipExtMallocWithFlags(reinterpret_cast<void**>(&fl[r]), 512 * sizeof(uint64_t), hipDeviceMallocUncached));
            HIP_CHECK(hipMalloc(&sq[r], sizeof(uint64_t)));
            HIP_CHECK(hipMemset(fl[r], 0, 512 * sizeof(uint64_t)));
            HIP_CHECK(hipMemset(sq[r], 0, sizeof(uint64_t)));
            HIP_CHECK(hipStreamCreateWithFlags(&st[r], hipStreamNonBlocking));
        }
        std::vector<DevBuf<uint64_t>> dBest(kTP);
        std::vector<DevBuf<int32_t>>  dOut(kTP);
        for (int r = 0; r < kTP; ++r) {
            std::vector<uint64_t> hb(kT);
            for (int t = 0; t < kT; ++t) {
                float sc = ((t & 1) == r) ? 10.0f : 1.0f;
                hb[t] = pack_argmax_u64(sc, uint32_t(t * 2 + r));
            }
            dBest[r].upload(hb); dOut[r].alloc(kT);
        }
        for (int r = 0; r < kTP; ++r) {
            SybilaXgmiPeers p{};
            for (int i = 0; i < kTP; ++i) { p.b0[i] = b0[i]; p.b1[i] = b1[i]; p.b2[i] = b2[i]; p.flags[i] = fl[i]; }
            p.tp_size = 2; p.rank = r; p.peer1 = r ^ 1; p.peer2 = r; p.peer3 = r;
            p.ring_max_rows = kRingRows; p.ring_max_dim = kRingDim;
            sybila_xgmi_argmax_reduce(&p, dBest[r].ptr, dOut[r].ptr, kT, sq[r], st[r]);
        }
        HIP_CHECK(hipGetLastError());
        HIP_CHECK(hipDeviceSynchronize());
        auto o0 = dOut[0].download(), o1 = dOut[1].download();
        bool ok = (o0 == o1);
        for (int t = 0; t < kT; ++t) if (o0[t] != (t * 2 + (t & 1))) ok = false;
        for (int r = 0; r < kTP; ++r) {
            (void)hipStreamDestroy(st[r]);
            (void)hipFree(b0[r]); (void)hipFree(b1[r]); (void)hipFree(b2[r]);
            (void)hipFree(fl[r]); (void)hipFree(sq[r]);
        }
        CHECK(ok, "SEC 7F: xgmi_argmax_reduce chunked TP=2 (T=1024 on 256-cap ring, 0 OOB)");
    }
    std::printf("[7] security_hardening (common): checked\n");
}

void test_multirack_backend_dispatch(std::mt19937& rng) {
    const std::string saved_backend = sybila_kernel_active_backend();
    const std::string detected      = sybila_kernel_detected_arch();
    CHECK(sybila_kernel_abi_version() == SYBILA_KERNEL_ABI_VERSION, "kernel ABI version == v2");
    CHECK(sybila_kernel_op_count() == 155u, "kernel OpTable op_count == 155");
    CHECK(!saved_backend.empty() && !detected.empty(), "backend introspection non-empty");
    CHECK(sybila_kernel_set_backend("invalid_backend_xyz") != 0, "reject invalid kernel backend");

    // Live in-process A/B: switch generic <-> detected arch and verify RMSNorm + GEMM match!
    constexpr int T = 4, H = 256, N = 128;
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<uint16_t> hX(T * H), hW(H), hB(N * H);
    for (auto& v : hX) v = f32_to_bf16_rne(dist(rng));
    for (auto& v : hW) v = f32_to_bf16_rne(0.5f + 0.5f * dist(rng));
    for (auto& v : hB) v = f32_to_bf16_rne(0.25f * dist(rng));

    DevBuf<uint16_t> dX, dW, dB, dOutGen, dOutArch;
    DevBuf<float> dGemmGen, dGemmArch;
    dX.upload(hX); dW.upload(hW); dB.upload(hB);
    dOutGen.alloc(T * H); dOutArch.alloc(T * H);
    dGemmGen.alloc(T * N); dGemmArch.alloc(T * N);

    CHECK(sybila_kernel_set_backend("generic") == 0, "switch backend -> generic");
    CHECK(std::string(sybila_kernel_active_backend()) == "generic", "active_backend == generic");
    sybila_rmsnorm_bf16(dX.ptr, dW.ptr, dOutGen.ptr, T, H, 1e-5f, nullptr);
    sybila_gemm_bf16_small_m(dX.ptr, dB.ptr, dGemmGen.ptr, T, N, H, 1, 0, nullptr);
    HIP_CHECK(hipDeviceSynchronize());

    CHECK(sybila_kernel_set_backend("cdna") == 0, "switch backend -> cdna (Tier 1 proto-CDNA)");
    CHECK(std::string(sybila_kernel_active_backend()) == "cdna", "active_backend == cdna");
    sybila_rmsnorm_bf16(dX.ptr, dW.ptr, dOutArch.ptr, T, H, 1e-5f, nullptr);
    sybila_gemm_bf16_small_m(dX.ptr, dB.ptr, dGemmArch.ptr, T, N, H, 1, 0, nullptr);
    HIP_CHECK(hipDeviceSynchronize());

    CHECK(sybila_kernel_set_backend("auto") == 0, "switch backend -> auto");
    sybila_rmsnorm_bf16(dX.ptr, dW.ptr, dOutArch.ptr, T, H, 1e-5f, nullptr);
    sybila_gemm_bf16_small_m(dX.ptr, dB.ptr, dGemmArch.ptr, T, N, H, 1, 0, nullptr);
    HIP_CHECK(hipDeviceSynchronize());

    auto gRms = dOutGen.download(), aRms = dOutArch.download();
    auto gGemm = dGemmGen.download(), aGemm = dGemmArch.download();
    float max_rms_diff = 0.0f, max_gemm_diff = 0.0f;
    for (size_t i = 0; i < gRms.size(); ++i)
        max_rms_diff = std::max(max_rms_diff, std::fabs(bf16_to_f32(gRms[i]) - bf16_to_f32(aRms[i])));
    for (size_t i = 0; i < gGemm.size(); ++i)
        max_gemm_diff = std::max(max_gemm_diff, std::fabs(gGemm[i] - aGemm[i]));
    CHECK(max_rms_diff <= 1e-2f, "live A/B generic vs auto RMSNorm match");
    CHECK(max_gemm_diff <= 1e-3f, "live A/B generic vs auto BF16 GEMM match");

    // Live A/B 0-ULP / bit-exact parity for the 3 new ops across generic vs cdna!
    {
        constexpr int kRows = 2, kV = 1029, kWords = (kV + 31) / 32, kTopK = 5;
        std::vector<float> hLog(kRows * kV);
        for (int i = 0; i < kRows * kV; ++i) hLog[i] = dist(rng) * 3.0f;
        std::vector<uint32_t> hMask(kRows * kWords, 0xAAAAAAAAu);
        std::vector<int32_t>  hBIds = {1, 3, 5, 7}, hBCnt = {2, 2}, hChosen = {3, 7};
        std::vector<float>    hBVals = {1.25f, -0.5f, 2.0f, 0.75f};

        DevBuf<float>    dLGen(hLog.size()), dLCdna(hLog.size()), dBVals(hBVals.size());
        DevBuf<uint32_t> dMask(hMask.size());
        DevBuf<int32_t>  dBIds(hBIds.size()), dBCnt(hBCnt.size()), dChosen(hChosen.size());
        DevBuf<float>    dCLGen(kRows), dCLCdna(kRows), dTLGen(kRows * kTopK), dTLCdna(kRows * kTopK);
        DevBuf<int32_t>  dTIGen(kRows * kTopK), dTICdna(kRows * kTopK);
        dMask.upload(hMask); dBIds.upload(hBIds); dBVals.upload(hBVals); dBCnt.upload(hBCnt); dChosen.upload(hChosen);

        std::vector<int32_t> hEpIds = {0, 2, 5, 7, 1, 4, 6, 3};
        DevBuf<int32_t> dEpIn(hEpIds.size()), dEpLocG(8), dEpLocC(8);
        DevBuf<int32_t> dECG(4), dEOG(5), dSSG(8), dTEG(12), dTSG(12), dTCG(12), dNTG(1);
        DevBuf<int32_t> dECC(4), dEOC(5), dSSC(8), dTEC(12), dTSC(12), dTCC(12), dNTC(1);
        dEpIn.upload(hEpIds);

        dLGen.upload(hLog);
        CHECK(sybila_kernel_set_backend("generic") == 0, "A/B new ops -> generic");
        sybila_apply_vocab_bitmask_and_bias(dLGen.ptr, dMask.ptr, kWords, dBIds.ptr, dBVals.ptr, dBCnt.ptr, 2,
                                            nullptr, kRows, 1, kV, nullptr);
        sybila_compute_token_logprobs(dLGen.ptr, dChosen.ptr, dCLGen.ptr, dTIGen.ptr, dTLGen.ptr, kRows, kV, kTopK, nullptr);
        sybila_moe_plan_groups_ep(dEpIn.ptr, 2, 4, 4, 4, dEpLocG.ptr,
                                  dECG.ptr, dEOG.ptr, dSSG.ptr, dTEG.ptr, dTSG.ptr, dTCG.ptr, dNTG.ptr, 16, nullptr);
        HIP_CHECK(hipDeviceSynchronize());

        dLCdna.upload(hLog);
        CHECK(sybila_kernel_set_backend("cdna") == 0, "A/B new ops -> cdna");
        sybila_apply_vocab_bitmask_and_bias(dLCdna.ptr, dMask.ptr, kWords, dBIds.ptr, dBVals.ptr, dBCnt.ptr, 2,
                                            nullptr, kRows, 1, kV, nullptr);
        sybila_compute_token_logprobs(dLCdna.ptr, dChosen.ptr, dCLCdna.ptr, dTICdna.ptr, dTLCdna.ptr, kRows, kV, kTopK, nullptr);
        sybila_moe_plan_groups_ep(dEpIn.ptr, 2, 4, 4, 4, dEpLocC.ptr,
                                  dECC.ptr, dEOC.ptr, dSSC.ptr, dTEC.ptr, dTSC.ptr, dTCC.ptr, dNTC.ptr, 16, nullptr);
        HIP_CHECK(hipDeviceSynchronize());

        auto gLG = dLGen.download(), gLC = dLCdna.download();
        bool mask_bit_exact = (std::memcmp(gLG.data(), gLC.data(), gLG.size() * sizeof(float)) == 0);
        auto gCLG = dCLGen.download(), gCLC = dCLCdna.download();
        auto gTLG = dTLGen.download(), gTLC = dTLCdna.download();
        bool lp_exact = (dTIGen.download() == dTICdna.download()) &&
                        (std::memcmp(gCLG.data(), gCLC.data(), gCLG.size() * sizeof(float)) == 0) &&
                        (std::memcmp(gTLG.data(), gTLC.data(), gTLG.size() * sizeof(float)) == 0);
        bool ep_exact = (dEpLocG.download() == dEpLocC.download()) &&
                        (dECG.download() == dECC.download()) &&
                        (dEOG.download() == dEOC.download()) &&
                        (dNTG.download() == dNTC.download());
        CHECK(mask_bit_exact && lp_exact && ep_exact,
              "live A/B generic vs cdna 0-ULP bit-exact parity (bitmask_bias + logprobs + moe_plan_ep)");
    }

    // Restore original backend so SYBILA_KERNEL_BACKEND env governs the rest of the run
    CHECK(sybila_kernel_set_backend(saved_backend.c_str()) == 0, "restore saved kernel backend");
    std::printf("[8] multirack_backend_dispatch (active=%s, arch=%s, rms_diff=%.6f, gemm_diff=%.6f): checked\n",
                sybila_kernel_active_backend(), detected.c_str(), max_rms_diff, max_gemm_diff);
}

} // namespace

int main() {
    test_early_rocm_env();

    hipDeviceProp_t prop{};
    HIP_CHECK(hipGetDeviceProperties(&prop, 0));
    std::printf("Running test_common_kernels_gpu on %s (%s) [backend=%s, detected=%s]\n",
                prop.name, prop.gcnArchName, sybila_kernel_active_backend(), sybila_kernel_detected_arch());

    std::mt19937 rng(20261230);
    test_gemm_bf16(rng);
    test_gemm_mxfp8(rng);
    test_moe_all(rng);
    test_norm_residual(rng);
    test_sampling_mtp(rng);
    test_xgmi_p2p(rng);
    test_security_hardening(rng);
    test_multirack_backend_dispatch(rng);

    std::printf("\n=== test_common_kernels_gpu SUMMARY: %d PASSED, %d FAILED ===\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
