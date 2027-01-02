// SPDX-License-Identifier: MIT
// ============================================================================
// sybila_core: Standalone GPU Parity & Microbenchmark Suite for DSV4.1 Sprint B
//
// Verifies ALL 4 Sprint-B ops across all 3 OpTable tiers (generic / cdna / auto)
// against exact CPU FP64 reference + hipGraph capture/replay + HBM2e roofline:
//   1. sybila_dsv41_router_gemm_topk_fused (SqrtSoftplus + Sigmoid, text + VL vis_map, NaN guard)
//   2. sybila_moe_dedup_plan_decode        (EP=1 & EP=8, 0-local-expert, heavy duplicate T=8,16)
//   3. sybila_moe_mxfp4_dedup_w1_swiglu    (inter_local=288 & full EP=8 inter_local=2304, UE8M0 edge)
//   4. sybila_moe_mxfp4_dedup_w2_reduce    (inter_local=288 & full EP=8 inter_local=2304, 0-local=0.0f)
//   5. Microbenchmark: dedup vs non-dedup HBM2e GB/s & speedup + fused router us!
// ============================================================================

#include "sybila/dsv41_ep_dedup.hpp"
#include "sybila/ops.h"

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
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

int g_pass = 0;
int g_fail = 0;

#define HIP_CHECK(expr) do {                                                \
    hipError_t _e = (expr);                                                 \
    if (_e != hipSuccess) {                                                 \
        std::fprintf(stderr, "[FATAL HIP] %s:%d: %s -> %s\n",               \
                     __FILE__, __LINE__, #expr, hipGetErrorString(_e));     \
        std::exit(2);                                                       \
    }                                                                       \
} while (0)

#define CHECK(cond, fmt, ...) do {                                          \
    if (cond) {                                                             \
        ++g_pass;                                                           \
    } else {                                                                \
        ++g_fail;                                                           \
        std::fprintf(stderr, "  [FAIL] %s:%d: " fmt "\n",                   \
                     __FILE__, __LINE__, ##__VA_ARGS__);                    \
    }                                                                       \
} while (0)

// ============================================================================
// Exact IEEE-754 Host Reference Helpers
// ============================================================================

inline float bf16_to_f32(uint16_t b) {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline uint16_t f32_to_bf16_rne(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

inline double ue8m0_to_f64(uint8_t s) {
    if (s == 255u) return std::numeric_limits<double>::quiet_NaN();
    return std::ldexp(1.0, static_cast<int>(s) - 127);
}

inline double e2m1_to_f64(uint8_t nib) {
    static constexpr double kLut[8] = {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0};
    const double v = kLut[nib & 7u];
    return (nib & 8u) ? -v : v;
}

inline double swiglu_f64(double g, double u, double limit) {
    if (limit > 0.0) {
        if (g > limit)  g = limit;
        if (u > limit)  u = limit;
        if (u < -limit) u = -limit;
    }
    const double sig = (g >= 0.0) ? (1.0 / (1.0 + std::exp(-g)))
                                  : (std::exp(g) / (1.0 + std::exp(g)));
    return (g * sig) * u;
}

template <typename T>
struct DevBuf {
    T*     ptr   = nullptr;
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
    void zero() {
        if (ptr && count > 0) HIP_CHECK(hipMemset(ptr, 0, count * sizeof(T)));
    }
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

std::vector<uint16_t> rand_bf16(std::mt19937& rng, size_t n, float scale = 0.2f) {
    std::uniform_real_distribution<float> dist(-scale, scale);
    std::vector<uint16_t> v(n);
    for (auto& x : v) x = f32_to_bf16_rne(dist(rng));
    return v;
}

struct ErrStats {
    double max_abs  = 0.0;
    double max_rel  = 0.0;
    double l2_rel   = 0.0;
    double cos_sim  = 1.0;
    int    nonfin   = 0;
};

ErrStats compare_f32_vs_f64(const std::vector<float>& got, const std::vector<double>& ref) {
    ErrStats st{};
    double dot = 0.0, na = 0.0, nb = 0.0, diff2 = 0.0;
    const size_t n = std::min(got.size(), ref.size());
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(got[i]) || !std::isfinite(ref[i])) {
            ++st.nonfin;
            continue;
        }
        const double g = static_cast<double>(got[i]);
        const double r = ref[i];
        const double ad = std::fabs(g - r);
        const double rd = ad / std::max(1.0e-3, std::fabs(r));
        if (ad > st.max_abs) st.max_abs = ad;
        if (rd > st.max_rel) st.max_rel = rd;
        dot   += g * r;
        na    += g * g;
        nb    += r * r;
        diff2 += ad * ad;
    }
    st.cos_sim = (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb)))
                                        : ((na == 0.0 && nb == 0.0) ? 1.0 : 0.0);
    st.l2_rel  = (nb > 0.0) ? std::sqrt(diff2 / nb) : std::sqrt(diff2);
    return st;
}

// ============================================================================
// Suite 0: Plain-C++ Scratch Descriptor & Sizing Formulas
// ============================================================================
void test_scratch_helpers() {
    std::printf("[Suite 0] Dsv41DedupPlanDesc & scratch sizing invariants\n");
    CHECK(sybila::dsv41_dedup_max_unique(16, 6, 384) == 96, "max_unique(16,6,384)==96");
    CHECK(sybila::dsv41_dedup_max_unique(16, 6, 48)  == 48, "max_unique(16,6,48)==48");
    CHECK(sybila::dsv41_dedup_max_unique(1,  6, 48)  == 6,  "max_unique(1,6,48)==6");
    CHECK(sybila::dsv41_dedup_max_unique(0,  6, 48)  == 0,  "max_unique(0,6,48)==0");

    const size_t sz = sybila::dsv41_dedup_scratch_bytes(16, 6, 384);
    CHECK(sz > 0 && (sz % sybila::kDsv41DedupScratchAlign) == 0, "scratch_bytes aligned to 256B");

    DevBuf<uint8_t> d_slab(sz);
    d_slab.zero();
    const auto desc = sybila::dsv41_dedup_bind_scratch(d_slab.ptr, 16, 6, 384);
    CHECK(desc.total_bytes == sz, "bind_scratch total_bytes == scratch_bytes");
    CHECK(desc.max_unique_exps == 96, "desc.max_unique_exps == 96");
    CHECK((reinterpret_cast<uintptr_t>(desc.unique_exp_ids)      & 255u) == 0u, "unique_exp_ids 256B aligned");
    CHECK((reinterpret_cast<uintptr_t>(desc.unique_exp_offs)     & 255u) == 0u, "unique_exp_offs 256B aligned");
    CHECK((reinterpret_cast<uintptr_t>(desc.unique_exp_cnts)     & 255u) == 0u, "unique_exp_cnts 256B aligned");
    CHECK((reinterpret_cast<uintptr_t>(desc.sorted_slots)        & 255u) == 0u, "sorted_slots 256B aligned");
    CHECK((reinterpret_cast<uintptr_t>(desc.num_unique_exps_dev) & 255u) == 0u, "num_unique_exps_dev 256B aligned");
    CHECK((reinterpret_cast<uintptr_t>(desc.router_logits_f32)   & 255u) == 0u, "router_logits_f32 256B aligned");
    CHECK((reinterpret_cast<uintptr_t>(desc.router_done_cnt)     & 255u) == 0u, "router_done_cnt 256B aligned");
    CHECK(sybila::dsv41_dedup_w1_weight_bytes(1, 5120, 2304) == 4608ULL * (2560ULL + 160ULL), "W1 weight bytes exact");
    CHECK(sybila::dsv41_dedup_w2_weight_bytes(1, 5120, 2304) == 5120ULL * (1152ULL + 72ULL),  "W2 weight bytes exact");
}

// ============================================================================
// Suite 1: sybila_dsv41_router_gemm_topk_fused (FP64 Ref + Text/VL + All Tiers)
// ============================================================================
void cpu_router_ref_f64(
    const std::vector<uint16_t>& hX,
    const std::vector<uint16_t>& hW,
    const std::vector<float>&    hBiasText,
    const std::vector<float>&    hBiasVl,
    const std::vector<int32_t>&  hVisMap,
    int T, int H, int E, int topk, int score_mode, float routed_scale,
    std::vector<int32_t>& ref_ids,
    std::vector<double>&  ref_wts
) {
    ref_ids.assign(static_cast<size_t>(T) * topk, -1);
    ref_wts.assign(static_cast<size_t>(T) * topk, 0.0);
    for (int t = 0; t < T; ++t) {
        const bool use_vl = (!hVisMap.empty() && hVisMap[t] >= 0 && !hBiasVl.empty());
        const auto& bias  = use_vl ? hBiasVl : hBiasText;
        std::vector<double> wts(E), scs(E);
        for (int e = 0; e < E; ++e) {
            double acc = 0.0;
            for (int k = 0; k < H; ++k) {
                acc += static_cast<double>(bf16_to_f32(hX[static_cast<size_t>(t) * H + k])) *
                       static_cast<double>(bf16_to_f32(hW[static_cast<size_t>(e) * H + k]));
            }
            double wt = 0.0;
            if (score_mode == SYBILA_ROUTER_NORM_SIGMOID_BIAS) {
                wt = (acc >= 0.0) ? (1.0 / (1.0 + std::exp(-acc)))
                                  : (std::exp(acc) / (1.0 + std::exp(acc)));
            } else {
                const double sp = (acc > 20.0) ? acc : ((acc < -20.0) ? std::exp(acc) : std::log1p(std::exp(acc)));
                wt = std::sqrt(std::max(sp, 0.0));
            }
            const double bv = bias.empty() ? 0.0 : static_cast<double>(bias[e]);
            wts[e] = wt;
            scs[e] = wt + bv;
        }
        std::vector<int32_t> order(E);
        std::iota(order.begin(), order.end(), 0);
        std::partial_sort(order.begin(), order.begin() + topk, order.end(), [&](int32_t a, int32_t b) {
            if (scs[a] != scs[b]) return scs[a] > scs[b];
            return a < b;
        });
        double wsum = 0.0;
        for (int k = 0; k < topk; ++k) wsum += wts[order[k]];
        const double inv = (wsum > 0.0) ? (static_cast<double>(routed_scale) / wsum) : 0.0;
        for (int k = 0; k < topk; ++k) {
            ref_ids[static_cast<size_t>(t) * topk + k] = order[k];
            ref_wts[static_cast<size_t>(t) * topk + k] = wts[order[k]] * inv;
        }
    }
}

void test_router_fused_for_backend(const char* backend, std::mt19937& rng) {
    CHECK(sybila_kernel_set_backend(backend) == 0, "set_backend(%s)", backend);
    std::printf("[Suite 1][%s] sybila_dsv41_router_gemm_topk_fused (active=%s)\n",
                backend, sybila_kernel_active_backend());

    struct Case { int T, H, E, topk, mode; bool use_scratch; };
    const std::vector<Case> cases = {
        {1,  5120, 384, 6, SYBILA_ROUTER_SQRTSOFTPLUS_BIAS, true},
        {2,  5120, 384, 6, SYBILA_ROUTER_SQRTSOFTPLUS_BIAS, true},
        {4,  5120, 384, 6, SYBILA_ROUTER_SQRTSOFTPLUS_BIAS, false}, // nullptr internal scratch!
        {8,  5120, 384, 6, SYBILA_ROUTER_SQRTSOFTPLUS_BIAS, true},
        {16, 5120, 384, 6, SYBILA_ROUTER_SQRTSOFTPLUS_BIAS, true},
        {1,  5120, 384, 6, SYBILA_ROUTER_NORM_SIGMOID_BIAS, true},
        {4,  5120, 384, 6, SYBILA_ROUTER_NORM_SIGMOID_BIAS, false},
        {12, 5120, 384, 6, SYBILA_ROUTER_NORM_SIGMOID_BIAS, true},
        {6,  5120, 128, 3, SYBILA_ROUTER_SQRTSOFTPLUS_BIAS, true},  // DSpark draft shape
        {5,  256,  64,  4, SYBILA_ROUTER_NORM_SIGMOID_BIAS, true},  // Universal fallback shape
    };

    for (const auto& c : cases) {
        auto hX = rand_bf16(rng, static_cast<size_t>(c.T) * c.H, 0.08f);
        auto hW = rand_bf16(rng, static_cast<size_t>(c.E) * c.H, 0.08f);
        std::vector<float> hBiasText(c.E), hBiasVl(c.E);
        std::uniform_real_distribution<float> bdist(-0.15f, 0.15f);
        for (int e = 0; e < c.E; ++e) {
            hBiasText[e] = bdist(rng);
            hBiasVl[e]   = bdist(rng);
        }
        // Plant distinct well-separated peaks so text vs VL bias selection is decisively exercised!
        for (int k = 0; k < c.topk; ++k) {
            hBiasText[(k * 7 + 3) % c.E]  += 0.6f + 0.05f * float(k);
            hBiasVl[(c.E - 1 - k * 5) % c.E] += 0.6f + 0.05f * float(k);
        }
        std::vector<int32_t> hVisMap(c.T);
        for (int t = 0; t < c.T; ++t) hVisMap[t] = (t & 1) ? t : -1;

        std::vector<int32_t> ref_ids;
        std::vector<double>  ref_wts;
        cpu_router_ref_f64(hX, hW, hBiasText, hBiasVl, hVisMap,
                           c.T, c.H, c.E, c.topk, c.mode, sybila::kDsv41RoutedScale,
                           ref_ids, ref_wts);

        DevBuf<uint16_t> dX(hX.size()), dW(hW.size());
        DevBuf<float>    dBT(c.E), dBV(c.E), dOutW(static_cast<size_t>(c.T) * c.topk);
        DevBuf<int32_t>  dVis(c.T), dOutIds(static_cast<size_t>(c.T) * c.topk);
        dX.upload(hX); dW.upload(hW); dBT.upload(hBiasText); dBV.upload(hBiasVl); dVis.upload(hVisMap);

        DevBuf<uint8_t> dScratch(sybila::dsv41_dedup_scratch_bytes(c.T, c.topk, c.E));
        dScratch.zero();
        const auto desc = sybila::dsv41_dedup_bind_scratch(dScratch.ptr, c.T, c.topk, c.E);

        // Run 3 back-to-back iterations to prove self-resetting done_cnt across replays!
        for (int rep = 0; rep < 3; ++rep) {
            sybila_dsv41_router_gemm_topk_fused(
                dX.ptr, dW.ptr, dBT.ptr, dBV.ptr, dVis.ptr,
                c.use_scratch ? desc.router_logits_f32 : nullptr,
                c.use_scratch ? desc.router_done_cnt   : nullptr,
                dOutIds.ptr, dOutW.ptr,
                c.T, c.H, c.E, c.topk, c.mode, sybila::kDsv41RoutedScale, nullptr);
        }
        HIP_CHECK(hipDeviceSynchronize());

        const auto gIds = dOutIds.download();
        const auto gWts = dOutW.download();
        const auto st   = compare_f32_vs_f64(gWts, ref_wts);

        bool ids_match = (gIds == ref_ids);
        bool done_zero = true;
        if (c.use_scratch) {
            uint32_t h_done = 999u;
            HIP_CHECK(hipMemcpy(&h_done, desc.router_done_cnt, sizeof(uint32_t), hipMemcpyDeviceToHost));
            done_zero = (h_done == 0u);
        }
        CHECK(ids_match && done_zero && st.nonfin == 0 && st.max_abs < 2e-4,
              "[%s] router_fused T=%d H=%d E=%d K=%d mode=%d scr=%d: ids=%d done0=%d max_abs=%.6g nonfin=%d",
              backend, c.T, c.H, c.E, c.topk, c.mode, int(c.use_scratch),
              int(ids_match), int(done_zero), st.max_abs, st.nonfin);
    }

    // NaN safety check: inject NaN in token 0 -> zero OOB IDs, zero NaN weights!
    {
        const int T = 4, H = 5120, E = 384, K = 6;
        auto hX = rand_bf16(rng, static_cast<size_t>(T) * H, 0.05f);
        auto hW = rand_bf16(rng, static_cast<size_t>(E) * H, 0.05f);
        hX[0] = 0x7FC0u; // NaN in token 0
        DevBuf<uint16_t> dX(hX.size()), dW(hW.size());
        DevBuf<int32_t>  dIds(T * K);
        DevBuf<float>    dWts(T * K);
        dX.upload(hX); dW.upload(hW);
        sybila_dsv41_router_gemm_topk_fused(
            dX.ptr, dW.ptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            dIds.ptr, dWts.ptr, T, H, E, K, SYBILA_ROUTER_SQRTSOFTPLUS_BIAS, 1.5f, nullptr);
        HIP_CHECK(hipDeviceSynchronize());
        const auto gIds = dIds.download();
        const auto gWts = dWts.download();
        bool safe = true;
        for (int i = 0; i < T * K; ++i) {
            if (gIds[i] < 0 || gIds[i] >= E || !std::isfinite(gWts[i])) safe = false;
        }
        CHECK(safe, "[%s] router_fused NaN input guard (0 OOB IDs, finite weights)", backend);
    }
}

// ============================================================================
// Suite 2: sybila_moe_dedup_plan_decode (EP=1, EP=8, 0-local, heavy dup T=8,16)
// ============================================================================
void verify_dedup_plan_against_cpu(
    const char* tag,
    const std::vector<int32_t>& hTopk,
    int T, int K, int ep_start, int ep_count, int max_unique
) {
    DevBuf<int32_t> dTopk(hTopk.size());
    DevBuf<int32_t> dUIds(max_unique), dUOffs(max_unique), dUCnts(max_unique);
    DevBuf<int32_t> dSorted(static_cast<size_t>(T) * K), dNumU(1);
    dTopk.upload(hTopk);
    // Pre-fill garbage to verify clean padding & zeroing!
    std::vector<int32_t> gbg(max_unique, 0x55555555);
    dUIds.upload(gbg); dUOffs.upload(gbg); dUCnts.upload(gbg);
    dNumU.upload({-999});

    sybila_moe_dedup_plan_decode(
        dTopk.ptr, T, K, ep_start, ep_count, max_unique,
        dUIds.ptr, dUOffs.ptr, dUCnts.ptr, dSorted.ptr, dNumU.ptr, nullptr);
    HIP_CHECK(hipDeviceSynchronize());

    const int32_t num_u  = dNumU.download()[0];
    const auto    u_ids  = dUIds.download();
    const auto    u_offs = dUOffs.download();
    const auto    u_cnts = dUCnts.download();
    const auto    sorted = dSorted.download();

    // CPU reference map: local_e -> sorted list of slots
    std::unordered_map<int32_t, std::vector<int32_t>> ref_groups;
    std::vector<int32_t> ref_unique;
    for (int sl = 0; sl < T * K; ++sl) {
        const int32_t eid = hTopk[sl];
        if (eid >= ep_start && (eid - ep_start) < ep_count) {
            const int32_t rel = eid - ep_start;
            if (ref_groups.find(rel) == ref_groups.end()) ref_unique.push_back(rel);
            ref_groups[rel].push_back(sl);
        }
    }
    std::sort(ref_unique.begin(), ref_unique.end());
    const int32_t exp_num_u = std::min<int32_t>(static_cast<int32_t>(ref_unique.size()), max_unique);

    bool ok = (num_u == exp_num_u);
    int32_t running_off = 0;
    for (int u = 0; u < num_u && ok; ++u) {
        const int32_t exp_e = ref_unique[u];
        const auto& exp_vec = ref_groups[exp_e];
        if (u_ids[u] != exp_e || u_offs[u] != running_off || u_cnts[u] != static_cast<int32_t>(exp_vec.size())) {
            ok = false;
            break;
        }
        std::vector<int32_t> got_slots(sorted.begin() + u_offs[u], sorted.begin() + u_offs[u] + u_cnts[u]);
        std::sort(got_slots.begin(), got_slots.end());
        if (got_slots != exp_vec) ok = false;
        running_off += u_cnts[u];
    }
    for (int u = num_u; u < max_unique && ok; ++u) {
        if (u_ids[u] != -1 || u_offs[u] != 0 || u_cnts[u] != 0) ok = false;
    }
    CHECK(ok, "%s: num_unique=%d (expected %d)", tag, num_u, exp_num_u);
}

void test_dedup_plan_for_backend(const char* backend, std::mt19937& rng) {
    CHECK(sybila_kernel_set_backend(backend) == 0, "set_backend(%s)", backend);
    std::printf("[Suite 2][%s] sybila_moe_dedup_plan_decode (EP=1, EP=8, 0-local, heavy-dup)\n", backend);

    // 2A. EP=1 heavy duplicate T=8 and T=16 (all tokens share 8 hot experts out of 384!)
    for (int T : {1, 8, 16}) {
        const int K = 6, E = 384;
        std::vector<int32_t> hIds(T * K);
        const int32_t hot[8] = {5, 19, 48, 127, 200, 255, 311, 383};
        for (int t = 0; t < T; ++t) {
            for (int k = 0; k < K; ++k) hIds[t * K + k] = hot[(t + k) % 8];
        }
        const int max_u = sybila::dsv41_dedup_max_unique(T, K, E);
        verify_dedup_plan_against_cpu((std::string(backend) + " EP=1 heavy-dup T=" + std::to_string(T)).c_str(),
                                      hIds, T, K, 0, E, max_u);
    }

    // 2B. EP=8 across all 8 ranks (with Rank 3 guaranteed 0-local-expert & Rank 0 heavy-dup!)
    for (int T : {8, 16}) {
        const int K = 6, E = 384, EP = 8, E_LOC = E / EP;
        std::vector<int32_t> hIds(T * K);
        for (int t = 0; t < T; ++t) {
            for (int k = 0; k < K; ++k) {
                int32_t e = (k < 3) ? (k * 2) : static_cast<int32_t>(rng() % E); // Rank 0 gets heavy dup!
                if (e >= 3 * E_LOC && e < 4 * E_LOC) e = 0; // Rank 3 gets 0 local experts!
                hIds[t * K + k] = e;
            }
        }
        // Inject one negative sentinel (-1) on last slot to test eid < 0 filtering
        hIds[T * K - 1] = -1;
        for (int r = 0; r < EP; ++r) {
            const int max_u = sybila::dsv41_dedup_max_unique(T, K, E_LOC);
            verify_dedup_plan_against_cpu(
                (std::string(backend) + " EP=8 T=" + std::to_string(T) + " rank=" + std::to_string(r)).c_str(),
                hIds, T, K, r * E_LOC, E_LOC, max_u);
        }
    }

    // 2C. Large-E > 512 fallback check
    {
        const int T = 8, K = 6, E = 640;
        std::vector<int32_t> hIds(T * K);
        for (int i = 0; i < T * K; ++i) hIds[i] = (i * 37) % E;
        verify_dedup_plan_against_cpu((std::string(backend) + " large-E=640").c_str(),
                                      hIds, T, K, 0, E, sybila::dsv41_dedup_max_unique(T, K, E));
    }
}

// ============================================================================
// Suite 3: Deduplicated MXFP4 W1+SwiGLU & W2+Reduce (FP64 Ref + 288 & 2304!)
// ============================================================================
void cpu_mxfp4_moe_ref_f64(
    const std::vector<uint16_t>& hX,
    const std::vector<uint8_t>&  hW13,
    const std::vector<uint8_t>&  hS13,
    const std::vector<uint8_t>&  hW2,
    const std::vector<uint8_t>&  hS2,
    const std::vector<int32_t>&  hTopkIds,
    const std::vector<float>&    hTopkW,
    int T, int H, int inter, int K, int ep_start, int ep_count, float swiglu_limit,
    std::vector<double>& ref_out_f64
) {
    ref_out_f64.assign(static_cast<size_t>(T) * H, 0.0);
    const int w13_row_b = H / 2;
    const int s13_row_b = H / 32;
    const int w2_row_b  = inter / 2;
    const int s2_row_b  = inter / 32;

    std::vector<double> x_f64(H);
    std::vector<double> inter_f64(inter);

    for (int t = 0; t < T; ++t) {
        for (int c = 0; c < H; ++c) x_f64[c] = static_cast<double>(bf16_to_f32(hX[static_cast<size_t>(t) * H + c]));

        for (int k = 0; k < K; ++k) {
            const int sl  = t * K + k;
            const int eid = hTopkIds[sl];
            if (eid < ep_start || (eid - ep_start) >= ep_count) continue;
            const int le = eid - ep_start;
            const double wk = static_cast<double>(hTopkW[sl]);

            // W13 + Clamped SwiGLU -> RNE BF16 (matching exact intermediate quantization!)
            for (int n = 0; n < inter; ++n) {
                const size_t rg = static_cast<size_t>(le) * (2ULL * inter) + n;
                const size_t ru = rg + inter;
                double acc_g = 0.0, acc_u = 0.0;
                for (int blk = 0; blk < s13_row_b; ++blk) {
                    const double sg = ue8m0_to_f64(hS13[rg * s13_row_b + blk]);
                    const double su = ue8m0_to_f64(hS13[ru * s13_row_b + blk]);
                    const uint8_t* wg = hW13.data() + rg * w13_row_b + blk * 16;
                    const uint8_t* wu = hW13.data() + ru * w13_row_b + blk * 16;
                    double bg = 0.0, bu = 0.0;
                    for (int j = 0; j < 16; ++j) {
                        const double x0 = x_f64[blk * 32 + j * 2];
                        const double x1 = x_f64[blk * 32 + j * 2 + 1];
                        bg += x0 * e2m1_to_f64(wg[j] & 0x0Fu) + x1 * e2m1_to_f64(wg[j] >> 4);
                        bu += x0 * e2m1_to_f64(wu[j] & 0x0Fu) + x1 * e2m1_to_f64(wu[j] >> 4);
                    }
                    acc_g += bg * sg;
                    acc_u += bu * su;
                }
                const float act_f32 = static_cast<float>(swiglu_f64(acc_g, acc_u, static_cast<double>(swiglu_limit)));
                inter_f64[n] = static_cast<double>(bf16_to_f32(f32_to_bf16_rne(act_f32)));
            }

            // W2 + weighted accumulate
            for (int c = 0; c < H; ++c) {
                const size_t r2 = static_cast<size_t>(le) * H + c;
                double acc = 0.0;
                for (int blk = 0; blk < s2_row_b; ++blk) {
                    const double s2 = ue8m0_to_f64(hS2[r2 * s2_row_b + blk]);
                    const uint8_t* w2 = hW2.data() + r2 * w2_row_b + blk * 16;
                    double b = 0.0;
                    for (int j = 0; j < 16; ++j) {
                        b += inter_f64[blk * 32 + j * 2]     * e2m1_to_f64(w2[j] & 0x0Fu)
                           + inter_f64[blk * 32 + j * 2 + 1] * e2m1_to_f64(w2[j] >> 4);
                    }
                    acc += b * s2;
                }
                ref_out_f64[static_cast<size_t>(t) * H + c] += wk * acc;
            }
        }
    }
}

void test_dedup_mxfp4_parity(std::mt19937& rng) {
    // Prepare compact local_E=8 weights at BOTH inter_local=288 (TP=8) AND inter_local=2304 (full EP=8!), H=5120!
    constexpr int H       = sybila::kDsv41HiddenSize; // 5120
    constexpr int LOCAL_E = 8;
    constexpr int K       = sybila::kDsv41TopK;       // 6

    for (int inter : {sybila::kDsv41InterTp8, sybila::kDsv41InterFull}) {
        std::printf("\n[Suite 3] MXFP4 Dedup W1+W2 Parity vs FP64 Reference (H=%d, inter_local=%d)\n", H, inter);

        std::vector<uint8_t> hW13(static_cast<size_t>(LOCAL_E) * 2 * inter * (H / 2));
        std::vector<uint8_t> hS13(static_cast<size_t>(LOCAL_E) * 2 * inter * (H / 32));
        std::vector<uint8_t> hW2 (static_cast<size_t>(LOCAL_E) * H * (inter / 2));
        std::vector<uint8_t> hS2 (static_cast<size_t>(LOCAL_E) * H * (inter / 32));

        for (auto& b : hW13) b = static_cast<uint8_t>(rng() & 0xFFu);
        for (auto& b : hW2)  b = static_cast<uint8_t>(rng() & 0xFFu);
        for (auto& s : hS13) s = static_cast<uint8_t>(120 + (rng() % 5));
        for (auto& s : hS2)  s = static_cast<uint8_t>(120 + (rng() % 5));
        // Explicitly exercise UE8M0 s==0 (2^-127 subnormal!) on block 0 of expert 0!
        hS13[0] = 0u;
        hS2[0]  = 0u;

        DevBuf<uint8_t> dW13(hW13.size()), dS13(hS13.size()), dW2(hW2.size()), dS2(hS2.size());
        dW13.upload(hW13); dS13.upload(hS13); dW2.upload(hW2); dS2.upload(hS2);

        // Test T = 1, 4, 8, 16 (covers M_CAP=1, 4, 8, 16 AND gfx90a MFMA16 at T=16!)
        // Include token 0 with 0 local experts (for T >= 4) and heavy multi-token sharing!
        for (int T : {1, 4, 8, 16}) {
            auto hX = rand_bf16(rng, static_cast<size_t>(T) * H, 0.22f);
            // Boost row 1 magnitude slightly to trigger SwiGLU limit=10.0f clamping!
            if (T >= 4) {
                for (int c = 0; c < H; ++c) hX[static_cast<size_t>(1) * H + c] = f32_to_bf16_rne(0.85f * ((c & 1) ? 1.0f : -1.0f));
            }
            const int ep_start = 16; // Simulate EP rank owning global experts [16..24)
            std::vector<int32_t> hTopkIds(static_cast<size_t>(T) * K);
            std::vector<float>   hTopkW(static_cast<size_t>(T) * K);
            for (int t = 0; t < T; ++t) {
                for (int k = 0; k < K; ++k) {
                    if (T >= 4 && t == 0) {
                        hTopkIds[t * K + k] = k; // Outside [16..24) -> token 0 has 0 local experts!
                    } else if (k < 2) {
                        // Heavy overlap: ALL active tokens hit local experts 0 and 1!
                        hTopkIds[t * K + k] = ep_start + k;
                    } else if (k == 2) {
                        hTopkIds[t * K + k] = ep_start + ((t + 2) % LOCAL_E);
                    } else {
                        hTopkIds[t * K + k] = 100 + k; // Remote EP rank expert (filtered out)
                    }
                    hTopkW[t * K + k] = 0.25f + 0.03f * float(k);
                }
            }

            std::vector<double> ref_out_f64;
            cpu_mxfp4_moe_ref_f64(hX, hW13, hS13, hW2, hS2, hTopkIds, hTopkW,
                                  T, H, inter, K, ep_start, LOCAL_E, sybila::kDsv41SwigluLimit,
                                  ref_out_f64);

            DevBuf<uint16_t> dX(hX.size()), dInter(static_cast<size_t>(T) * K * inter);
            DevBuf<int32_t>  dIds(hTopkIds.size());
            DevBuf<float>    dWts(hTopkW.size()), dOut(static_cast<size_t>(T) * H);
            dX.upload(hX); dIds.upload(hTopkIds); dWts.upload(hTopkW);

            const int max_u = sybila::dsv41_dedup_max_unique(T, K, LOCAL_E);
            DevBuf<uint8_t> dScratch(sybila::dsv41_dedup_scratch_bytes(T, K, LOCAL_E));
            dScratch.zero();
            const auto desc = sybila::dsv41_dedup_bind_scratch(dScratch.ptr, T, K, LOCAL_E);

            for (const char* backend : {"generic", "cdna", "auto"}) {
                CHECK(sybila_kernel_set_backend(backend) == 0, "set_backend(%s)", backend);

                // Pre-fill out_f32 with NaN + 777.0f garbage to verify guaranteed 0.0f on 0-local-expert token 0!
                std::vector<float> hGarbage(static_cast<size_t>(T) * H, 777.0f);
                hGarbage[0] = std::numeric_limits<float>::quiet_NaN();
                dOut.upload(hGarbage);

                sybila_moe_dedup_plan_decode(
                    dIds.ptr, T, K, ep_start, LOCAL_E, max_u,
                    desc.unique_exp_ids, desc.unique_exp_offs, desc.unique_exp_cnts,
                    desc.sorted_slots, desc.num_unique_exps_dev, nullptr);
                sybila_moe_mxfp4_dedup_w1_swiglu(
                    dX.ptr, dW13.ptr, dS13.ptr,
                    desc.unique_exp_ids, desc.unique_exp_offs, desc.unique_exp_cnts,
                    desc.sorted_slots, desc.num_unique_exps_dev, max_u,
                    dInter.ptr, T, H, inter, K, sybila::kDsv41SwigluLimit, nullptr);
                sybila_moe_mxfp4_dedup_w2_reduce(
                    dInter.ptr, dW2.ptr, dS2.ptr,
                    desc.unique_exp_ids, desc.unique_exp_offs, desc.unique_exp_cnts,
                    desc.sorted_slots, dWts.ptr, desc.num_unique_exps_dev, max_u,
                    dOut.ptr, T, H, inter, K, nullptr);
                HIP_CHECK(hipDeviceSynchronize());

                const auto gOut = dOut.download();
                const auto st   = compare_f32_vs_f64(gOut, ref_out_f64);

                bool tok0_zero = true;
                if (T >= 4) {
                    for (int c = 0; c < H; ++c) {
                        if (gOut[c] != 0.0f || std::isnan(gOut[c])) { tok0_zero = false; break; }
                    }
                }
                CHECK(tok0_zero && st.nonfin == 0 && st.cos_sim > 0.9999 && st.l2_rel < 1e-2 && st.max_abs < 5e-2,
                      "[%s] dedup_mxfp4 inter=%d T=%d: tok0_zero=%d cos=%.7f l2_rel=%.5f max_abs=%.5f nonfin=%d",
                      backend, inter, T, int(tok0_zero), st.cos_sim, st.l2_rel, st.max_abs, st.nonfin);
            }
        }

        // Zero-local-experts across ALL tokens (num_unique == 0) + hipGraph Capture & Replay check!
        {
            const int T = 8;
            const int max_u = sybila::dsv41_dedup_max_unique(T, K, LOCAL_E);
            std::vector<int32_t> hNoneLocal(static_cast<size_t>(T) * K, 300); // None in [16..24)
            std::vector<float>   hWts(static_cast<size_t>(T) * K, 0.25f);
            auto hX = rand_bf16(rng, static_cast<size_t>(T) * H, 0.1f);
            DevBuf<uint16_t> dX(hX.size()), dInter(static_cast<size_t>(T) * K * inter);
            DevBuf<int32_t>  dIds(hNoneLocal.size());
            DevBuf<float>    dWts(hWts.size()), dOut(static_cast<size_t>(T) * H);
            dX.upload(hX); dIds.upload(hNoneLocal); dWts.upload(hWts);

            DevBuf<uint8_t> dScratch(sybila::dsv41_dedup_scratch_bytes(T, K, LOCAL_E));
            dScratch.zero();
            const auto desc = sybila::dsv41_dedup_bind_scratch(dScratch.ptr, T, K, LOCAL_E);

            for (const char* backend : {"generic", "cdna", "auto"}) {
                CHECK(sybila_kernel_set_backend(backend) == 0, "set_backend(%s)", backend);
                std::vector<float> hNan(static_cast<size_t>(T) * H, std::numeric_limits<float>::quiet_NaN());
                dOut.upload(hNan);

                sybila_moe_dedup_plan_decode(
                    dIds.ptr, T, K, 16, LOCAL_E, max_u,
                    desc.unique_exp_ids, desc.unique_exp_offs, desc.unique_exp_cnts,
                    desc.sorted_slots, desc.num_unique_exps_dev, nullptr);
                sybila_moe_mxfp4_dedup_w1_swiglu(
                    dX.ptr, dW13.ptr, dS13.ptr,
                    desc.unique_exp_ids, desc.unique_exp_offs, desc.unique_exp_cnts,
                    desc.sorted_slots, desc.num_unique_exps_dev, max_u,
                    dInter.ptr, T, H, inter, K, sybila::kDsv41SwigluLimit, nullptr);
                sybila_moe_mxfp4_dedup_w2_reduce(
                    dInter.ptr, dW2.ptr, dS2.ptr,
                    desc.unique_exp_ids, desc.unique_exp_offs, desc.unique_exp_cnts,
                    desc.sorted_slots, dWts.ptr, desc.num_unique_exps_dev, max_u,
                    dOut.ptr, T, H, inter, K, nullptr);
                HIP_CHECK(hipDeviceSynchronize());

                int32_t hNumU = -1;
                HIP_CHECK(hipMemcpy(&hNumU, desc.num_unique_exps_dev, sizeof(int32_t), hipMemcpyDeviceToHost));
                const auto gOut = dOut.download();
                bool all_zero = (hNumU == 0);
                for (float v : gOut) if (v != 0.0f || std::isnan(v)) { all_zero = false; break; }
                CHECK(all_zero, "[%s] inter=%d num_unique==0 guarantees exact 0.0f output", backend, inter);
            }
        }
    }

    // End-to-end hipGraph capture & 3x replay check on active ("auto") backend (router + plan + W1 + W2)!
    {
        CHECK(sybila_kernel_set_backend("auto") == 0, "set_backend(auto) for hipGraph test");
        const int T = 8, E = 384, E_LOC = 48, inter = sybila::kDsv41InterFull;
        auto hX = rand_bf16(rng, static_cast<size_t>(T) * H, 0.1f);
        auto hRouterW = rand_bf16(rng, static_cast<size_t>(E) * H, 0.05f);
        std::vector<float> hBias(E, 0.0f);
        for (int e = 0; e < 6; ++e) hBias[e] = 2.0f; // Force routing into local EP rank 0 [0..48)!
        std::vector<uint8_t> hW13(static_cast<size_t>(E_LOC) * 2 * inter * (H / 2), 0x22u);
        std::vector<uint8_t> hS13(static_cast<size_t>(E_LOC) * 2 * inter * (H / 32), 124u);
        std::vector<uint8_t> hW2 (static_cast<size_t>(E_LOC) * H * (inter / 2), 0x13u);
        std::vector<uint8_t> hS2 (static_cast<size_t>(E_LOC) * H * (inter / 32), 124u);

        DevBuf<uint16_t> dX(hX.size()), dRW(hRouterW.size()), dInter(static_cast<size_t>(T) * K * inter);
        DevBuf<float>    dBias(E), dTopkW(static_cast<size_t>(T) * K), dOutEager(static_cast<size_t>(T) * H), dOutGraph(static_cast<size_t>(T) * H);
        DevBuf<int32_t>  dTopkIds(static_cast<size_t>(T) * K);
        DevBuf<uint8_t>  dW13(hW13.size()), dS13(hS13.size()), dW2(hW2.size()), dS2(hS2.size());
        dX.upload(hX); dRW.upload(hRouterW); dBias.upload(hBias);
        dW13.upload(hW13); dS13.upload(hS13); dW2.upload(hW2); dS2.upload(hS2);

        const int max_u = sybila::dsv41_dedup_max_unique(T, K, E_LOC);
        DevBuf<uint8_t> dScratch(sybila::dsv41_dedup_scratch_bytes(T, K, E));
        dScratch.zero();
        const auto desc = sybila::dsv41_dedup_bind_scratch(dScratch.ptr, T, K, E_LOC, E);

        hipStream_t stream = nullptr;
        HIP_CHECK(hipStreamCreate(&stream));

        auto enqueue_pipeline = [&](float* out_ptr) {
            sybila_dsv41_router_gemm_topk_fused(
                dX.ptr, dRW.ptr, dBias.ptr, nullptr, nullptr,
                desc.router_logits_f32, desc.router_done_cnt,
                dTopkIds.ptr, dTopkW.ptr,
                T, H, E, K, SYBILA_ROUTER_SQRTSOFTPLUS_BIAS, sybila::kDsv41RoutedScale, stream);
            sybila_moe_dedup_plan_decode(
                dTopkIds.ptr, T, K, 0, E_LOC, max_u,
                desc.unique_exp_ids, desc.unique_exp_offs, desc.unique_exp_cnts,
                desc.sorted_slots, desc.num_unique_exps_dev, stream);
            sybila_moe_mxfp4_dedup_w1_swiglu(
                dX.ptr, dW13.ptr, dS13.ptr,
                desc.unique_exp_ids, desc.unique_exp_offs, desc.unique_exp_cnts,
                desc.sorted_slots, desc.num_unique_exps_dev, max_u,
                dInter.ptr, T, H, inter, K, sybila::kDsv41SwigluLimit, stream);
            sybila_moe_mxfp4_dedup_w2_reduce(
                dInter.ptr, dW2.ptr, dS2.ptr,
                desc.unique_exp_ids, desc.unique_exp_offs, desc.unique_exp_cnts,
                desc.sorted_slots, dTopkW.ptr, desc.num_unique_exps_dev, max_u,
                out_ptr, T, H, inter, K, stream);
        };

        enqueue_pipeline(dOutEager.ptr);
        HIP_CHECK(hipStreamSynchronize(stream));

        hipGraph_t graph = nullptr;
        hipGraphExec_t exec = nullptr;
        HIP_CHECK(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
        enqueue_pipeline(dOutGraph.ptr);
        HIP_CHECK(hipStreamEndCapture(stream, &graph));
        HIP_CHECK(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

        for (int rep = 0; rep < 3; ++rep) {
            HIP_CHECK(hipGraphLaunch(exec, stream));
        }
        HIP_CHECK(hipStreamSynchronize(stream));

        const auto gEager = dOutEager.download();
        const auto gGraph = dOutGraph.download();
        float max_diff = 0.0f;
        for (size_t i = 0; i < gEager.size(); ++i) {
            max_diff = std::max(max_diff, std::fabs(gEager[i] - gGraph[i]));
        }
        CHECK(max_diff < 1e-4f, "hipGraph full pipeline capture & 3x replay parity: max_diff=%.6g", max_diff);

        HIP_CHECK(hipGraphExecDestroy(exec));
        HIP_CHECK(hipGraphDestroy(graph));
        HIP_CHECK(hipStreamDestroy(stream));
    }
}

// ============================================================================
// Suite 4: Microbenchmark — Dedup vs Non-Dedup HBM2e GB/s & Speedup + Fused Router
// ============================================================================
template <typename Fn>
float bench_us(hipStream_t stream, int warmup, int iters, Fn&& fn) {
    for (int i = 0; i < warmup; ++i) fn();
    HIP_CHECK(hipStreamSynchronize(stream));
    hipEvent_t ev0{}, ev1{};
    HIP_CHECK(hipEventCreate(&ev0));
    HIP_CHECK(hipEventCreate(&ev1));
    HIP_CHECK(hipEventRecord(ev0, stream));
    for (int i = 0; i < iters; ++i) fn();
    HIP_CHECK(hipEventRecord(ev1, stream));
    HIP_CHECK(hipEventSynchronize(ev1));
    float ms = 0.0f;
    HIP_CHECK(hipEventElapsedTime(&ms, ev0, ev1));
    HIP_CHECK(hipEventDestroy(ev0));
    HIP_CHECK(hipEventDestroy(ev1));
    return (ms * 1000.0f) / static_cast<float>(iters);
}

void run_microbenchmarks(std::mt19937& rng) {
    CHECK(sybila_kernel_set_backend("auto") == 0, "set_backend(auto) for microbenchmark");
    std::printf("\n[Suite 4] Microbenchmarks on active backend '%s' (DSV4.1 H=5120, topk=6)\n",
                sybila_kernel_active_backend());

    hipStream_t stream = nullptr;
    HIP_CHECK(hipStreamCreate(&stream));

    constexpr int H     = sybila::kDsv41HiddenSize; // 5120
    constexpr int E     = sybila::kDsv41NumExperts; // 384
    constexpr int E_LOC = 48;                       // EP=8 local experts
    constexpr int K     = sybila::kDsv41TopK;       // 6

    // 4A. Fused Router vs Existing sybila_moe_router_topk
    {
        auto hRW = rand_bf16(rng, static_cast<size_t>(E) * H, 0.05f);
        std::vector<float> hBT(E, 0.01f), hBV(E, -0.01f);
        DevBuf<uint16_t> dRW(hRW.size());
        DevBuf<float>    dBT(E), dBV(E);
        dRW.upload(hRW); dBT.upload(hBT); dBV.upload(hBV);

        std::printf("  Router GEMM+TopK (H=5120, E=384, K=6, W=%.2f MB):\n",
                    static_cast<double>(E) * H * 2.0 / 1e6);
        for (int T : {1, 4, 8, 16}) {
            auto hX = rand_bf16(rng, static_cast<size_t>(T) * H, 0.1f);
            std::vector<int32_t> hVis(T, -1);
            DevBuf<uint16_t> dX(hX.size());
            DevBuf<int32_t>  dVis(T), dIds(T * K);
            DevBuf<float>    dWts(T * K);
            dX.upload(hX); dVis.upload(hVis);
            DevBuf<uint8_t> dScr(sybila::dsv41_dedup_scratch_bytes(T, K, E));
            dScr.zero();
            const auto desc = sybila::dsv41_dedup_bind_scratch(dScr.ptr, T, K, E);

            const float us_base = bench_us(stream, 10, 50, [&]() {
                sybila_moe_router_topk(
                    dX.ptr, dRW.ptr, dBT.ptr, dIds.ptr, dWts.ptr,
                    T, H, E, K, SYBILA_ROUTER_SQRTSOFTPLUS_BIAS, 1, sybila::kDsv41RoutedScale, stream);
            });
            const float us_fused = bench_us(stream, 10, 50, [&]() {
                sybila_dsv41_router_gemm_topk_fused(
                    dX.ptr, dRW.ptr, dBT.ptr, dBV.ptr, dVis.ptr,
                    desc.router_logits_f32, desc.router_done_cnt,
                    dIds.ptr, dWts.ptr, T, H, E, K,
                    SYBILA_ROUTER_SQRTSOFTPLUS_BIAS, sybila::kDsv41RoutedScale, stream);
            });
            const double gb_s = (static_cast<double>(E) * H * 2.0) / (static_cast<double>(us_fused) * 1e3);
            std::printf("    T=%2d: base=%.1f us | fused=%.1f us (%.2fx, %.0f GB/s)\n",
                        T, us_base, us_fused, us_base / std::max(us_fused, 0.1f), gb_s);
        }
    }

    // 4B. Dedup vs Non-Dedup MXFP4 MoE at inter_local=288 (TP=8) & full EP=8 inter_local=2304!
    for (int inter : {sybila::kDsv41InterTp8, sybila::kDsv41InterFull}) {
        std::printf("  MXFP4 MoE Decode (H=%d, inter_local=%d, local_E=%d, 1-exp=%.2f MB):\n",
                    H, inter, E_LOC,
                    static_cast<double>(sybila::dsv41_dedup_w1_weight_bytes(1, H, inter) +
                                        sybila::dsv41_dedup_w2_weight_bytes(1, H, inter)) / 1e6);

        DevBuf<uint8_t> dW13(static_cast<size_t>(E_LOC) * 2 * inter * (H / 2));
        DevBuf<uint8_t> dS13(static_cast<size_t>(E_LOC) * 2 * inter * (H / 32));
        DevBuf<uint8_t> dW2 (static_cast<size_t>(E_LOC) * H * (inter / 2));
        DevBuf<uint8_t> dS2 (static_cast<size_t>(E_LOC) * H * (inter / 32));
        HIP_CHECK(hipMemset(dW13.ptr, 0x23, dW13.count));
        HIP_CHECK(hipMemset(dS13.ptr, 124,  dS13.count));
        HIP_CHECK(hipMemset(dW2.ptr,  0x14, dW2.count));
        HIP_CHECK(hipMemset(dS2.ptr,  124,  dS2.count));

        for (int T : {1, 4, 8, 16}) {
            // Realistic high-overlap decode/spec routing (~4x reuse at T=16: 12 unique experts across 48 local slots!)
            const int n_hot = (T == 1) ? 6 : ((T == 4) ? 8 : 12);
            std::vector<int32_t> hIds(static_cast<size_t>(T) * K);
            std::vector<float>   hWts(static_cast<size_t>(T) * K, 0.25f);
            for (int t = 0; t < T; ++t) {
                for (int k = 0; k < K; ++k) hIds[t * K + k] = (t * 2 + k) % n_hot;
            }
            auto hX = rand_bf16(rng, static_cast<size_t>(T) * H, 0.1f);
            DevBuf<uint16_t> dX(hX.size()), dInter(static_cast<size_t>(T) * K * inter);
            DevBuf<int32_t>  dIds(hIds.size());
            DevBuf<float>    dWts(hWts.size()), dOut(static_cast<size_t>(T) * H);
            dX.upload(hX); dIds.upload(hIds); dWts.upload(hWts);

            const int max_u = sybila::dsv41_dedup_max_unique(T, K, E_LOC);
            DevBuf<uint8_t> dScr(sybila::dsv41_dedup_scratch_bytes(T, K, E_LOC));
            dScr.zero();
            const auto desc = sybila::dsv41_dedup_bind_scratch(dScr.ptr, T, K, E_LOC);

            const float us_nodedup = bench_us(stream, 5, 25, [&]() {
                sybila_moe_mxfp4_w1(
                    dX.ptr, dW13.ptr, dS13.ptr, dIds.ptr, dInter.ptr,
                    T, H, inter, K, SYBILA_MOE_ACT_SWIGLU_CLAMPED, sybila::kDsv41SwigluLimit, stream);
                sybila_moe_mxfp4_w2_reduce(
                    dInter.ptr, dW2.ptr, dS2.ptr, dIds.ptr, dWts.ptr, dOut.ptr,
                    T, H, inter, K, stream);
            });

            const float us_dedup = bench_us(stream, 5, 25, [&]() {
                sybila_moe_dedup_plan_decode(
                    dIds.ptr, T, K, 0, E_LOC, max_u,
                    desc.unique_exp_ids, desc.unique_exp_offs, desc.unique_exp_cnts,
                    desc.sorted_slots, desc.num_unique_exps_dev, stream);
                sybila_moe_mxfp4_dedup_w1_swiglu(
                    dX.ptr, dW13.ptr, dS13.ptr,
                    desc.unique_exp_ids, desc.unique_exp_offs, desc.unique_exp_cnts,
                    desc.sorted_slots, desc.num_unique_exps_dev, max_u,
                    dInter.ptr, T, H, inter, K, sybila::kDsv41SwigluLimit, stream);
                sybila_moe_mxfp4_dedup_w2_reduce(
                    dInter.ptr, dW2.ptr, dS2.ptr,
                    desc.unique_exp_ids, desc.unique_exp_offs, desc.unique_exp_cnts,
                    desc.sorted_slots, dWts.ptr, desc.num_unique_exps_dev, max_u,
                    dOut.ptr, T, H, inter, K, stream);
            });

            int32_t hNumU = 0;
            HIP_CHECK(hipMemcpy(&hNumU, desc.num_unique_exps_dev, sizeof(int32_t), hipMemcpyDeviceToHost));
            const size_t unique_bytes = sybila::dsv41_dedup_w1_weight_bytes(hNumU, H, inter) +
                                        sybila::dsv41_dedup_w2_weight_bytes(hNumU, H, inter);
            const double bw_gb_s = static_cast<double>(unique_bytes) / (static_cast<double>(us_dedup) * 1e3);
            std::printf("    T=%2d (slots=%2d -> unique=%2d): non-dedup=%7.1f us | dedup=%7.1f us | speedup=%.2fx | HBM=%.0f GB/s\n",
                        T, T * K, hNumU, us_nodedup, us_dedup,
                        us_nodedup / std::max(us_dedup, 0.1f), bw_gb_s);
        }
    }

    HIP_CHECK(hipStreamDestroy(stream));
}

} // namespace

int main() {
    hipDeviceProp_t prop{};
    HIP_CHECK(hipGetDeviceProperties(&prop, 0));
    std::printf("Running test_dsv41_ep_dedup_gpu on %s (%s) [active=%s, detected=%s, ops=%u]\n",
                prop.name, prop.gcnArchName,
                sybila_kernel_active_backend(), sybila_kernel_detected_arch(),
                sybila_kernel_op_count());

    std::mt19937 rng(20270101);

    test_scratch_helpers();
    for (const char* backend : {"generic", "cdna", "auto"}) {
        test_router_fused_for_backend(backend, rng);
        test_dedup_plan_for_backend(backend, rng);
    }
    test_dedup_mxfp4_parity(rng);
    run_microbenchmarks(rng);

    std::printf("\n=== test_dsv41_ep_dedup_gpu SUMMARY: %d PASSED, %d FAILED ===\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
