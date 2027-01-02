// ============================================================================
// sybila_core: Standalone GPU Verification Suite for UVA P2P xGMI All-to-All
//
// Verifies sybila_xgmi_a2a_dispatch_bf16 + sybila_xgmi_a2a_combine_bf16 across:
//   1. EP=1 pure-local baseline (active & local_T == 0 dummy).
//   2. 1-GPU multi-stream loopback at W=2, W=4 (incl. local_T == 0 dummy rank!),
//      W=4 all-to-one with odd H=389 + invalid eid=-1 slots, and W=8 (DSV4.1
//      DP=8+EP=8 with 3 idle dummy ranks).
//   3. Multi-step back-to-back wait-free seq_counter progression (8 steps).
//   4. 100% hipGraph capture & multi-replay verification (dispatch -> GPU
//      clamped_relu2 -> combine) with zero host syncs inside the graph!
//   5. Live 2-GPU UVA P2P (GPUs 6,7 when >=8 GPUs visible, else GPUs 0,1):
//      - Both active (DSV4.1 H=5120, K=6, E=384)
//      - Dummy-rank cases (GPU6 active / GPU7 local_T=0, AND reverse!)
//      - Fallback staging (peer_a2a_scratch == nullptr -> peers->b0)
//      - Unweighted combine mode (topk_weights == nullptr)
//   6. All 3 backend tiers (`generic`, `cdna`, `auto`) with 0-ULP bit-exact
//      parity between `generic` and `cdna` against exact CPU FP64 reference!
// ============================================================================

#include "sybila/dp_ep.hpp"
#include "sybila/ops.h"
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

static inline uint16_t f32_to_bf16_rne(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

static inline float clamped_relu2_ref(float x, float cs) {
    if (std::isnan(x)) return x;
    if (x <= 0.0f) return 0.0f;
    const float xb = bf16_to_f32(f32_to_bf16_rne(x));
    const float c  = cs * std::tanh(xb / cs);
    const float cb = bf16_to_f32(f32_to_bf16_rne(c));
    const float r  = (cb > 0.0f) ? cb : 0.0f;
    return r * r;
}

// Deterministic expert-specific transform (distinguishes every expert & channel!)
static inline uint16_t sim_expert_transform(int32_t global_eid, int32_t h, uint16_t x_bf16) {
    const float scale = 0.50f + 0.03f * static_cast<float>((global_eid * 17 + 3) % 31);
    const float bias  = 0.02f * static_cast<float>(((global_eid * 13 + h) % 29) - 14);
    return f32_to_bf16_rne(scale * bf16_to_f32(x_bf16) + bias);
}

std::vector<uint16_t> rand_bf16(std::mt19937& rng, size_t n, float scale = 0.5f) {
    std::uniform_real_distribution<float> dist(-scale, scale);
    std::vector<uint16_t> v(n);
    for (auto& x : v) x = f32_to_bf16_rne(dist(rng));
    return v;
}

// Device buffer bound to a specific HIP device (safe across multi-GPU P2P tests!)
template <typename T>
struct DevBufOn {
    int    dev   = 0;
    T*     ptr   = nullptr;
    size_t count = 0;

    DevBufOn() = default;
    DevBufOn(int d, size_t n) : dev(d) { alloc(d, n); }
    ~DevBufOn() { free_buf(); }
    DevBufOn(const DevBufOn&) = delete;
    DevBufOn& operator=(const DevBufOn&) = delete;
    DevBufOn(DevBufOn&& o) noexcept : dev(o.dev), ptr(o.ptr), count(o.count) {
        o.ptr = nullptr; o.count = 0;
    }
    DevBufOn& operator=(DevBufOn&& o) noexcept {
        if (this != &o) {
            free_buf();
            dev = o.dev; ptr = o.ptr; count = o.count;
            o.ptr = nullptr; o.count = 0;
        }
        return *this;
    }

    void free_buf() {
        if (ptr) {
            (void)hipSetDevice(dev);
            (void)hipFree(ptr);
            ptr = nullptr;
            count = 0;
        }
    }
    void alloc(int d, size_t n) {
        free_buf();
        dev = d;
        count = n;
        if (n > 0) {
            HIP_CHECK(hipSetDevice(dev));
            HIP_CHECK(hipMalloc(&ptr, n * sizeof(T)));
        }
    }
    void zero() {
        if (ptr && count > 0) {
            HIP_CHECK(hipSetDevice(dev));
            HIP_CHECK(hipMemset(ptr, 0, count * sizeof(T)));
        }
    }
    void upload(int d, const std::vector<T>& h) {
        alloc(d, h.size());
        if (!h.empty()) {
            HIP_CHECK(hipSetDevice(dev));
            HIP_CHECK(hipMemcpy(ptr, h.data(), h.size() * sizeof(T), hipMemcpyHostToDevice));
        }
    }
    std::vector<T> download(size_t n = 0) const {
        if (n == 0) n = count;
        std::vector<T> h(n);
        if (n > 0 && ptr) {
            HIP_CHECK(hipSetDevice(dev));
            HIP_CHECK(hipMemcpy(h.data(), ptr, n * sizeof(T), hipMemcpyDeviceToHost));
        }
        return h;
    }
};

struct A2aClusterFixture {
    int                   W = 0;
    std::vector<int>      devs;
    std::vector<void*>    b0;
    std::vector<void*>    scratch;
    std::vector<uint64_t*> flags;
    std::vector<uint64_t*> seqs;
    std::vector<hipStream_t> streams;

    void init(const std::vector<int>& rank_devs, size_t scratch_bytes) {
        W = static_cast<int>(rank_devs.size());
        devs = rank_devs;
        b0.assign(W, nullptr);
        scratch.assign(W, nullptr);
        flags.assign(W, nullptr);
        seqs.assign(W, nullptr);
        streams.assign(W, nullptr);

        for (int r = 0; r < W; ++r) {
            HIP_CHECK(hipSetDevice(devs[r]));
            if (hipExtMallocWithFlags(&b0[r], scratch_bytes, hipDeviceMallocFinegrained) != hipSuccess) {
                HIP_CHECK(hipMalloc(&b0[r], scratch_bytes));
            }
            if (hipExtMallocWithFlags(&scratch[r], scratch_bytes, hipDeviceMallocFinegrained) != hipSuccess) {
                HIP_CHECK(hipMalloc(&scratch[r], scratch_bytes));
            }
            if (hipExtMallocWithFlags(reinterpret_cast<void**>(&flags[r]),
                                      512ULL * sizeof(uint64_t), hipDeviceMallocUncached) != hipSuccess) {
                HIP_CHECK(hipMalloc(&flags[r], 512ULL * sizeof(uint64_t)));
            }
            HIP_CHECK(hipMalloc(&seqs[r], sizeof(uint64_t)));
            HIP_CHECK(hipMemset(b0[r], 0, scratch_bytes));
            HIP_CHECK(hipMemset(scratch[r], 0, scratch_bytes));
            HIP_CHECK(hipMemset(flags[r], 0, 512ULL * sizeof(uint64_t)));
            HIP_CHECK(hipMemset(seqs[r], 0, sizeof(uint64_t)));
            HIP_CHECK(hipStreamCreateWithFlags(&streams[r], hipStreamNonBlocking));
        }
    }

    SybilaXgmiPeers make_peers(int r) const {
        SybilaXgmiPeers p{};
        for (int i = 0; i < W; ++i) {
            p.b0[i]    = b0[i];
            p.flags[i] = flags[i];
        }
        p.tp_size = W;
        p.rank    = r;
        p.peer1   = (W >= 2) ? (r ^ 1) : r;
        p.peer2   = (W >= 4) ? (r ^ 2) : r;
        p.peer3   = (W >= 8) ? (r ^ 4) : r;
        return p;
    }

    void sync_all() const {
        for (int r = 0; r < W; ++r) {
            HIP_CHECK(hipSetDevice(devs[r]));
            HIP_CHECK(hipStreamSynchronize(streams[r]));
        }
    }

    void destroy() {
        for (int r = 0; r < W; ++r) {
            (void)hipSetDevice(devs[r]);
            if (streams[r]) (void)hipStreamDestroy(streams[r]);
            if (b0[r])      (void)hipFree(b0[r]);
            if (scratch[r]) (void)hipFree(scratch[r]);
            if (flags[r])   (void)hipFree(flags[r]);
            if (seqs[r])    (void)hipFree(seqs[r]);
        }
        W = 0;
    }

    ~A2aClusterFixture() { destroy(); }
};

// Core verification runner: runs Dispatch -> verifies every received slot ->
// applies per-expert transform -> runs Combine -> checks against exact CPU FP64 reference!
// Optionally returns per-rank output BF16 vectors for cross-backend bit-exact parity checks.
bool run_a2a_case(
    const char* label,
    const std::vector<int>& rank_devs,
    const std::vector<int32_t>& local_Ts,
    int32_t H,
    int32_t K,
    int32_t E,
    std::mt19937& rng,
    bool use_dedicated_scratch,
    bool weighted_combine,
    bool inject_invalid_eids,
    int  num_steps,
    std::vector<std::vector<uint16_t>>* out_capture = nullptr)
{
    const int W = static_cast<int>(rank_devs.size());
    int32_t max_T = 1;
    for (int32_t t : local_Ts) max_T = std::max(max_T, t);
    const size_t scratch_bytes = sybila::xgmi_a2a_scratch_bytes(max_T, H, K, W);
    if (scratch_bytes == 0) {
        std::fprintf(stderr, "[FAIL] %s: scratch_bytes == 0\n", label);
        return false;
    }

    std::printf("  [case] %s (W=%d H=%d K=%d E=%d)...\n", label, W, H, K, E);
    std::fflush(stdout);
    A2aClusterFixture fx;
    fx.init(rank_devs, scratch_bytes);

    const int32_t max_recv = W * max_T * K;
    std::vector<DevBufOn<uint16_t>> dX(W), dRecvX(W), dMoeOut(W), dOut(W);
    std::vector<DevBufOn<int32_t>>  dIds(W), dRecvEid(W), dRecvTot(W);
    std::vector<DevBufOn<float>>    dWts(W), dRecvWt(W);
    std::vector<DevBufOn<uint64_t>> dRecvMeta(W);

    for (int r = 0; r < W; ++r) {
        dRecvX[r].alloc(rank_devs[r], static_cast<size_t>(max_recv) * H);
        dMoeOut[r].alloc(rank_devs[r], static_cast<size_t>(max_recv) * H);
        dRecvEid[r].alloc(rank_devs[r], static_cast<size_t>(max_recv));
        dRecvWt[r].alloc(rank_devs[r], static_cast<size_t>(max_recv));
        dRecvMeta[r].alloc(rank_devs[r], static_cast<size_t>(max_recv));
        dRecvTot[r].alloc(rank_devs[r], 1);
    }

    bool all_ok = true;
    std::uniform_real_distribution<float> wdist(0.05f, 0.95f);

    for (int step = 0; step < num_steps; ++step) {
        std::vector<std::vector<uint16_t>> hX(W);
        std::vector<std::vector<int32_t>>  hIds(W);
        std::vector<std::vector<float>>    hWts(W);
        std::vector<int32_t> expected_recv_cnt(W, 0);

        for (int r = 0; r < W; ++r) {
            const int32_t T = local_Ts[r];
            if (T > 0) {
                hX[r] = rand_bf16(rng, static_cast<size_t>(T) * H, 0.5f);
                hIds[r].resize(static_cast<size_t>(T) * K);
                hWts[r].resize(static_cast<size_t>(T) * K);
                for (int32_t t = 0; t < T; ++t) {
                    float wsum = 0.0f;
                    for (int32_t k = 0; k < K; ++k) {
                        int32_t eid = static_cast<int32_t>(rng() % static_cast<uint32_t>(E));
                        if (inject_invalid_eids && ((t + k) % 5 == 0)) eid = -1;
                        hIds[r][static_cast<size_t>(t) * K + k] = eid;
                        const float w = (eid >= 0) ? wdist(rng) : 0.0f;
                        hWts[r][static_cast<size_t>(t) * K + k] = w;
                        wsum += w;
                    }
                    if (wsum > 0.0f) {
                        for (int32_t k = 0; k < K; ++k) {
                            hWts[r][static_cast<size_t>(t) * K + k] /= wsum;
                        }
                    }
                    for (int32_t k = 0; k < K; ++k) {
                        const auto ow = sybila::ep_expert_owner(hIds[r][static_cast<size_t>(t) * K + k], E, W);
                        if (ow.valid()) ++expected_recv_cnt[ow.ep_rank];
                    }
                }
                dX[r].upload(rank_devs[r], hX[r]);
                dIds[r].upload(rank_devs[r], hIds[r]);
                dWts[r].upload(rank_devs[r], hWts[r]);
                dOut[r].alloc(rank_devs[r], static_cast<size_t>(T) * H);
                dOut[r].zero();
            } else {
                // Dummy DP rank: intentionally pass nullptr for local inputs & outputs!
                dX[r].free_buf();
                dIds[r].free_buf();
                dWts[r].free_buf();
                dOut[r].free_buf();
            }
            dRecvTot[r].zero();
        }

        void* const* scratch_arg = use_dedicated_scratch ? fx.scratch.data() : nullptr;

        // 1. Launch UVA P2P Dispatch across all W ranks
        for (int r = 0; r < W; ++r) {
            HIP_CHECK(hipSetDevice(rank_devs[r]));
            const auto p = fx.make_peers(r);
            sybila_xgmi_a2a_dispatch_bf16(
                &p,
                scratch_arg,
                (local_Ts[r] > 0) ? dX[r].ptr : nullptr,
                (local_Ts[r] > 0) ? dIds[r].ptr : nullptr,
                (local_Ts[r] > 0) ? dWts[r].ptr : nullptr,
                dRecvX[r].ptr,
                dRecvEid[r].ptr,
                dRecvWt[r].ptr,
                dRecvMeta[r].ptr,
                dRecvTot[r].ptr,
                local_Ts[r],
                max_T,
                H,
                K,
                E,
                fx.seqs[r],
                fx.streams[r]);
        }
        fx.sync_all();
        HIP_CHECK(hipGetLastError());

        // 2. Verify Dispatch outputs & compute local expert outputs on each rank
        for (int r = 0; r < W; ++r) {
            const auto got_tot = dRecvTot[r].download(1);
            const int32_t rt = got_tot[0];
            if (rt != expected_recv_cnt[r]) {
                std::fprintf(stderr, "[FAIL] %s step=%d rank=%d recv_total=%d expected=%d\n",
                             label, step, r, rt, expected_recv_cnt[r]);
                all_ok = false;
                continue;
            }
            if (rt == 0) continue;

            const auto er = sybila::ep_expert_range(E, W, r);
            const auto rx = dRecvX[r].download(static_cast<size_t>(rt) * H);
            const auto re = dRecvEid[r].download(static_cast<size_t>(rt));
            const auto rw = dRecvWt[r].download(static_cast<size_t>(rt));
            const auto rm = dRecvMeta[r].download(static_cast<size_t>(rt));

            std::vector<uint16_t> moe_out(static_cast<size_t>(rt) * H);
            for (int32_t idx = 0; idx < rt; ++idx) {
                const int32_t sr = sybila::unpack_a2a_src_rank(rm[idx]);
                const int32_t st = sybila::unpack_a2a_src_tok(rm[idx]);
                const int32_t sk = sybila::unpack_a2a_src_k(rm[idx]);
                if (sr < 0 || sr >= W || st < 0 || st >= local_Ts[sr] || sk < 0 || sk >= K) {
                    all_ok = false;
                    continue;
                }
                const int32_t orig_eid = hIds[sr][static_cast<size_t>(st) * K + sk];
                const float   orig_wt  = hWts[sr][static_cast<size_t>(st) * K + sk];
                const int32_t global_e = er.start + re[idx];
                if (global_e != orig_eid || std::fabs(rw[idx] - orig_wt) > 1e-6f) {
                    all_ok = false;
                }
                for (int32_t h = 0; h < H; ++h) {
                    const uint16_t xval = rx[static_cast<size_t>(idx) * H + h];
                    if (xval != hX[sr][static_cast<size_t>(st) * H + h]) all_ok = false;
                    uint16_t y = sim_expert_transform(global_e, h, xval);
                    if (!weighted_combine) {
                        y = f32_to_bf16_rne(bf16_to_f32(y) * rw[idx]);
                    }
                    moe_out[static_cast<size_t>(idx) * H + h] = y;
                }
            }
            HIP_CHECK(hipSetDevice(rank_devs[r]));
            HIP_CHECK(hipMemcpy(dMoeOut[r].ptr, moe_out.data(),
                                moe_out.size() * sizeof(uint16_t), hipMemcpyHostToDevice));
        }

        // 3. Launch UVA P2P Combine across all W ranks
        for (int r = 0; r < W; ++r) {
            HIP_CHECK(hipSetDevice(rank_devs[r]));
            const auto p = fx.make_peers(r);
            sybila_xgmi_a2a_combine_bf16(
                &p,
                scratch_arg,
                dMoeOut[r].ptr,
                dRecvMeta[r].ptr,
                dRecvTot[r].ptr,
                (local_Ts[r] > 0) ? dIds[r].ptr : nullptr,
                (local_Ts[r] > 0 && weighted_combine) ? dWts[r].ptr : nullptr,
                (local_Ts[r] > 0) ? dOut[r].ptr : nullptr,
                local_Ts[r],
                max_T,
                H,
                K,
                E,
                fx.seqs[r],
                fx.streams[r]);
        }
        fx.sync_all();
        HIP_CHECK(hipGetLastError());

        // 4. Verify Combine output against exact CPU FP64 weighted-sum reference + seq_counter!
        if (out_capture && step == num_steps - 1) out_capture->assign(W, {});
        for (int r = 0; r < W; ++r) {
            uint64_t got_seq = 0;
            HIP_CHECK(hipSetDevice(rank_devs[r]));
            HIP_CHECK(hipMemcpy(&got_seq, fx.seqs[r], sizeof(uint64_t), hipMemcpyDeviceToHost));
            const uint64_t expect_seq = static_cast<uint64_t>((step + 1) * 2);
            if (got_seq != expect_seq) {
                std::fprintf(stderr, "[FAIL] %s step=%d rank=%d seq=%llu expected=%llu\n",
                             label, step, r, static_cast<unsigned long long>(got_seq),
                             static_cast<unsigned long long>(expect_seq));
                all_ok = false;
            }

            const int32_t T = local_Ts[r];
            if (T == 0) continue;

            const auto got = dOut[r].download(static_cast<size_t>(T) * H);
            if (out_capture && step == num_steps - 1) (*out_capture)[r] = got;

            float max_err = 0.0f;
            for (int32_t t = 0; t < T; ++t) {
                for (int32_t h = 0; h < H; ++h) {
                    double acc = 0.0;
                    for (int32_t k = 0; k < K; ++k) {
                        const int32_t eid = hIds[r][static_cast<size_t>(t) * K + k];
                        if (eid < 0 || eid >= E) continue;
                        const uint16_t xv = hX[r][static_cast<size_t>(t) * H + h];
                        uint16_t y = sim_expert_transform(eid, h, xv);
                        const double w = static_cast<double>(hWts[r][static_cast<size_t>(t) * K + k]);
                        if (weighted_combine) {
                            acc += static_cast<double>(bf16_to_f32(y)) * w;
                        } else {
                            const uint16_t yw = f32_to_bf16_rne(bf16_to_f32(y) * static_cast<float>(w));
                            acc += static_cast<double>(bf16_to_f32(yw));
                        }
                    }
                    const float ref = bf16_to_f32(f32_to_bf16_rne(static_cast<float>(acc)));
                    const float gv  = bf16_to_f32(got[static_cast<size_t>(t) * H + h]);
                    max_err = std::max(max_err, std::fabs(gv - ref));
                }
            }
            if (max_err > 2e-2f) {
                std::fprintf(stderr, "[FAIL] %s step=%d rank=%d max_err=%.6f\n", label, step, r, max_err);
                all_ok = false;
            }
        }
    }

    return all_ok;
}

// Pure-GPU hipGraph capture & multi-replay test (dispatch -> clamped_relu2 -> combine, 0 host sync inside!)
bool test_hipgraph_capture_and_replay(int dev_id, const char* backend_tag, std::mt19937& rng) {
    constexpr int W = 2;
    constexpr int32_t max_T = 4, H = 512, K = 4, E = 32;
    const std::vector<int32_t> local_Ts = {4, 0}; // Rank 0 active, Rank 1 dummy (local_T==0) inside hipGraph!
    const int32_t max_recv = W * max_T * K;
    const size_t scratch_bytes = sybila::xgmi_a2a_scratch_bytes(max_T, H, K, W);

    std::printf("  [case] hipGraph [%s] (W=%d H=%d K=%d E=%d)...\n", backend_tag, W, H, K, E);
    std::fflush(stdout);
    A2aClusterFixture fx;
    fx.init({dev_id, dev_id}, scratch_bytes);

    std::vector<DevBufOn<uint16_t>> dX(W), dRecvX(W), dMoeOut(W), dOut(W);
    std::vector<DevBufOn<int32_t>>  dIds(W), dRecvEid(W), dRecvTot(W);
    std::vector<DevBufOn<float>>    dWts(W), dRecvWt(W);
    std::vector<DevBufOn<uint64_t>> dRecvMeta(W);

    for (int r = 0; r < W; ++r) {
        if (local_Ts[r] > 0) {
            dX[r].alloc(dev_id, static_cast<size_t>(local_Ts[r]) * H);
            dIds[r].alloc(dev_id, static_cast<size_t>(local_Ts[r]) * K);
            dWts[r].alloc(dev_id, static_cast<size_t>(local_Ts[r]) * K);
            dOut[r].alloc(dev_id, static_cast<size_t>(local_Ts[r]) * H);
        }
        dRecvX[r].alloc(dev_id, static_cast<size_t>(max_recv) * H);
        dMoeOut[r].alloc(dev_id, static_cast<size_t>(max_recv) * H);
        dRecvEid[r].alloc(dev_id, static_cast<size_t>(max_recv));
        dRecvWt[r].alloc(dev_id, static_cast<size_t>(max_recv));
        dRecvMeta[r].alloc(dev_id, static_cast<size_t>(max_recv));
        dRecvTot[r].alloc(dev_id, 1);
        dRecvX[r].zero();
        dMoeOut[r].zero();
        dRecvTot[r].zero();
    }

    // Capture per-rank hipGraph: dispatch -> clamped_relu2_bf16 -> combine (100% GPU!)
    std::vector<hipGraph_t>     graphs(W, nullptr);
    std::vector<hipGraphExec_t> execs(W, nullptr);
    HIP_CHECK(hipSetDevice(dev_id));
    for (int r = 0; r < W; ++r) {
        const auto p = fx.make_peers(r);
        HIP_CHECK(hipStreamBeginCapture(fx.streams[r], hipStreamCaptureModeRelaxed));
        sybila_xgmi_a2a_dispatch_bf16(
            &p, fx.scratch.data(),
            (local_Ts[r] > 0) ? dX[r].ptr : nullptr,
            (local_Ts[r] > 0) ? dIds[r].ptr : nullptr,
            (local_Ts[r] > 0) ? dWts[r].ptr : nullptr,
            dRecvX[r].ptr, dRecvEid[r].ptr, dRecvWt[r].ptr, dRecvMeta[r].ptr, dRecvTot[r].ptr,
            local_Ts[r], max_T, H, K, E, fx.seqs[r], fx.streams[r]);
        sybila_clamped_relu2_bf16(
            dRecvX[r].ptr, dMoeOut[r].ptr,
            static_cast<int64_t>(max_recv) * H, 16.0f, fx.streams[r]);
        sybila_xgmi_a2a_combine_bf16(
            &p, fx.scratch.data(),
            dMoeOut[r].ptr, dRecvMeta[r].ptr, dRecvTot[r].ptr,
            (local_Ts[r] > 0) ? dIds[r].ptr : nullptr,
            (local_Ts[r] > 0) ? dWts[r].ptr : nullptr,
            (local_Ts[r] > 0) ? dOut[r].ptr : nullptr,
            local_Ts[r], max_T, H, K, E, fx.seqs[r], fx.streams[r]);
        HIP_CHECK(hipStreamEndCapture(fx.streams[r], &graphs[r]));
        HIP_CHECK(hipGraphInstantiate(&execs[r], graphs[r], nullptr, nullptr, 0));
    }

    // Replay captured hipGraph 4x with fresh inputs each step!
    bool ok = true;
    std::uniform_real_distribution<float> wdist(0.1f, 0.9f);
    for (int rep = 0; rep < 4; ++rep) {
        auto hX = rand_bf16(rng, static_cast<size_t>(local_Ts[0]) * H, 2.0f);
        std::vector<int32_t> hIds(static_cast<size_t>(local_Ts[0]) * K);
        std::vector<float>   hWts(static_cast<size_t>(local_Ts[0]) * K);
        for (int t = 0; t < local_Ts[0]; ++t) {
            float ws = 0.0f;
            for (int k = 0; k < K; ++k) {
                // Force mix of rank 0 ([0..15]) and dummy rank 1 ([16..31]) experts!
                hIds[t * K + k] = (k & 1) ? (16 + ((t * 3 + k + rep) % 16)) : ((t * 5 + k + rep) % 16);
                hWts[t * K + k] = wdist(rng);
                ws += hWts[t * K + k];
            }
            for (int k = 0; k < K; ++k) hWts[t * K + k] /= ws;
        }
        HIP_CHECK(hipMemcpy(dX[0].ptr, hX.data(), hX.size() * sizeof(uint16_t), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(dIds[0].ptr, hIds.data(), hIds.size() * sizeof(int32_t), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(dWts[0].ptr, hWts.data(), hWts.size() * sizeof(float), hipMemcpyHostToDevice));

        for (int r = 0; r < W; ++r) {
            HIP_CHECK(hipGraphLaunch(execs[r], fx.streams[r]));
        }
        fx.sync_all();

        const auto got = dOut[0].download(static_cast<size_t>(local_Ts[0]) * H);
        float max_err = 0.0f;
        for (int t = 0; t < local_Ts[0]; ++t) {
            for (int h = 0; h < H; ++h) {
                const float y_act = bf16_to_f32(f32_to_bf16_rne(clamped_relu2_ref(bf16_to_f32(hX[t * H + h]), 16.0f)));
                double acc = 0.0;
                for (int k = 0; k < K; ++k) {
                    acc += static_cast<double>(y_act) * static_cast<double>(hWts[t * K + k]);
                }
                const float ref = bf16_to_f32(f32_to_bf16_rne(static_cast<float>(acc)));
                max_err = std::max(max_err, std::fabs(bf16_to_f32(got[t * H + h]) - ref));
            }
        }
        if (max_err > 2e-2f) {
            std::fprintf(stderr, "[FAIL] hipGraph [%s] replay=%d max_err=%.6f\n", backend_tag, rep, max_err);
            ok = false;
        }
    }

    for (int r = 0; r < W; ++r) {
        if (execs[r])  (void)hipGraphExecDestroy(execs[r]);
        if (graphs[r]) (void)hipGraphDestroy(graphs[r]);
    }
    return ok;
}

} // namespace

int main() {
    int dev_count = 0;
    HIP_CHECK(hipGetDeviceCount(&dev_count));
    if (dev_count <= 0) {
        std::fprintf(stderr, "No HIP devices available.\n");
        return 2;
    }

    // Respect GPUs 6,7 when all 8 rack GCDs are visible; otherwise use logical 0 (and 1 if available)
    const int dev0 = (dev_count >= 8) ? 6 : 0;
    const int dev1 = (dev_count >= 8) ? 7 : ((dev_count >= 2) ? 1 : -1);

    hipDeviceProp_t prop{};
    HIP_CHECK(hipGetDeviceProperties(&prop, dev0));
    std::printf("Running test_dp_ep_gpu on dev0=%d (%s, %s), dev1=%d (dev_count=%d)\n",
                dev0, prop.name, prop.gcnArchName, dev1, dev_count);

    // Enable bidirectional UVA P2P if 2 distinct GPUs are available
    bool has_p2p_2gpu = false;
    if (dev1 >= 0 && dev1 != dev0) {
        int can01 = 0, can10 = 0;
        (void)hipDeviceCanAccessPeer(&can01, dev0, dev1);
        (void)hipDeviceCanAccessPeer(&can10, dev1, dev0);
        if (can01 && can10) {
            HIP_CHECK(hipSetDevice(dev0));
            hipError_t e0 = hipDeviceEnablePeerAccess(dev1, 0);
            if (e0 == hipErrorPeerAccessAlreadyEnabled) (void)hipGetLastError();
            HIP_CHECK(hipSetDevice(dev1));
            hipError_t e1 = hipDeviceEnablePeerAccess(dev0, 0);
            if (e1 == hipErrorPeerAccessAlreadyEnabled) (void)hipGetLastError();
            has_p2p_2gpu = (e0 == hipSuccess || e0 == hipErrorPeerAccessAlreadyEnabled) &&
                           (e1 == hipSuccess || e1 == hipErrorPeerAccessAlreadyEnabled);
        }
        std::printf("[INFO] 2-GPU UVA P2P (%d <-> %d): %s\n", dev0, dev1,
                    has_p2p_2gpu ? "ENABLED" : "UNAVAILABLE (skipping 2-GPU P2P)");
    }

    const std::string saved_backend = sybila_kernel_active_backend();
    const std::vector<std::string> backends = {"generic", "cdna", "auto"};

    std::vector<std::vector<uint16_t>> generic_w4_out, cdna_w4_out;
    std::vector<std::vector<uint16_t>> generic_2gpu_out, cdna_2gpu_out;

    for (const auto& be : backends) {
        if (sybila_kernel_set_backend(be.c_str()) != 0) {
            std::printf("[INFO] Backend '%s' unavailable on arch '%s'; skipping\n",
                        be.c_str(), sybila_kernel_detected_arch());
            continue;
        }
        std::printf("\n--- Testing backend: %s (active=%s) ---\n",
                    be.c_str(), sybila_kernel_active_backend());

        // Fixed seed per backend enables exact 0-ULP bit-for-bit comparison between generic & cdna!
        std::mt19937 rng(20270101);

        // 1. EP=1 pure-local baseline (active + dummy local_T=0)
        CHECK(run_a2a_case("ep1_active", {dev0}, {4}, 5120, 6, 384, rng, true, true, false, 2),
              ("[" + be + "] EP=1 active (H=5120 K=6 E=384)").c_str());
        CHECK(run_a2a_case("ep1_dummy", {dev0}, {0}, 5120, 6, 384, rng, true, true, false, 1),
              ("[" + be + "] EP=1 dummy local_T=0").c_str());

        // 2. 1-GPU loopback W=2 (DSV4.1 H=5120)
        CHECK(run_a2a_case("loop_w2_dsv41", {dev0, dev0}, {5, 3}, 5120, 6, 384, rng, true, true, false, 2),
              ("[" + be + "] 1-GPU loopback W=2 DSV4.1 H=5120").c_str());

        // 3. 1-GPU loopback W=4 (NemoChonk H=768 K=10 E=512) WITH local_T == 0 dummy rank!
        std::vector<std::vector<uint16_t>> w4_cap;
        CHECK(run_a2a_case("loop_w4_dummy", {dev0, dev0, dev0, dev0}, {4, 0, 7, 2}, 768, 10, 512,
                           rng, true, true, false, 2, &w4_cap),
              ("[" + be + "] 1-GPU loopback W=4 NemoChonk w/ dummy rank local_T=0").c_str());
        if (be == "generic") generic_w4_out = w4_cap;
        if (be == "cdna")    cdna_w4_out    = w4_cap;

        // 4. 1-GPU loopback W=4 ALL-TO-ONE + odd non-multiple-of-8 H=389 + invalid eid=-1 slots!
        CHECK(run_a2a_case("loop_w4_odd_invalid", {dev0, dev0, dev0, dev0}, {3, 0, 0, 0}, 389, 6, 50,
                           rng, false, true, true, 2),
              ("[" + be + "] 1-GPU loopback W=4 all-to-one odd H=389 + eid=-1 + fallback b0").c_str());

        // 5. W=8 (Full DSV4.1 DP=8+EP=8 w/ 3 idle dummy ranks!): split 4+4 across dev0/dev1
        //    when 2-GPU P2P is available (avoids ROCm GPU_MAX_HW_QUEUES=8 stream aliasing on 1 GPU!).
        if (has_p2p_2gpu) {
            CHECK(run_a2a_case("p2p_w8_dsv41", {dev0, dev1, dev0, dev1, dev0, dev1, dev0, dev1},
                               {2, 0, 3, 1, 0, 4, 0, 2}, 5120, 6, 384, rng, true, true, false, 2),
                  ("[" + be + "] 2-GPU UVA P2P W=8 DSV4.1 DP=8+EP=8 w/ 3 dummy ranks").c_str());
        } else {
            CHECK(run_a2a_case("loop_w4_dsv41_3dummy", {dev0, dev0, dev0, dev0},
                               {2, 0, 3, 0}, 5120, 6, 384, rng, true, true, false, 2),
                  ("[" + be + "] 1-GPU loopback W=4 DSV4.1 w/ 2 dummy ranks").c_str());
        }

        // 6. Multi-step back-to-back wait-free seq_counter stress (8 consecutive steps!)
        CHECK(run_a2a_case("loop_w4_8steps", {dev0, dev0, dev0, dev0}, {3, 2, 0, 4}, 1024, 6, 64,
                           rng, true, true, false, 8),
              ("[" + be + "] 1-GPU loopback W=4 8-step consecutive WAR/seq stress").c_str());

        // 7. 100% hipGraph capture & 4x replay (dispatch -> clamped_relu2 -> combine, incl. dummy rank!)
        CHECK(test_hipgraph_capture_and_replay(dev0, be.c_str(), rng),
              ("[" + be + "] hipGraph capture & 4x replay w/ dummy rank").c_str());

        // 8. Real 2-GPU UVA P2P (GPUs 6 & 7!)
        if (has_p2p_2gpu) {
            std::vector<std::vector<uint16_t>> p2p_cap;
            CHECK(run_a2a_case("p2p_2gpu_active", {dev0, dev1}, {6, 4}, 5120, 6, 384,
                               rng, true, true, false, 3, &p2p_cap),
                  ("[" + be + "] 2-GPU UVA P2P both active (DSV4.1 H=5120 K=6 E=384)").c_str());
            if (be == "generic") generic_2gpu_out = p2p_cap;
            if (be == "cdna")    cdna_2gpu_out    = p2p_cap;

            CHECK(run_a2a_case("p2p_2gpu_dummy1", {dev0, dev1}, {8, 0}, 5120, 6, 384,
                               rng, true, true, false, 2),
                  ("[" + be + "] 2-GPU UVA P2P GPU0 active + GPU1 dummy (local_T=0)").c_str());

            CHECK(run_a2a_case("p2p_2gpu_dummy0_b0", {dev0, dev1}, {0, 5}, 3072, 10, 512,
                               rng, false, true, false, 2),
                  ("[" + be + "] 2-GPU UVA P2P GPU0 dummy + GPU1 active (peers->b0 fallback)").c_str());

            CHECK(run_a2a_case("p2p_2gpu_unweighted", {dev0, dev1}, {4, 4}, 2048, 8, 256,
                               rng, true, false, true, 2),
                  ("[" + be + "] 2-GPU UVA P2P unweighted combine + invalid eid=-1").c_str());
        }
    }

    // Verify 0-ULP bit-exact parity between generic and cdna!
    if (!generic_w4_out.empty() && !cdna_w4_out.empty()) {
        CHECK(generic_w4_out == cdna_w4_out,
              "0-ULP bit-exact parity between generic & cdna (W=4 loopback)");
    }
    if (!generic_2gpu_out.empty() && !cdna_2gpu_out.empty()) {
        CHECK(generic_2gpu_out == cdna_2gpu_out,
              "0-ULP bit-exact parity between generic & cdna (live 2-GPU UVA P2P)");
    }

    (void)sybila_kernel_set_backend(saved_backend.c_str());
    std::printf("\n=== test_dp_ep_gpu SUMMARY: %d PASSED, %d FAILED ===\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
