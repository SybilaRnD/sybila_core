// SPDX-License-Identifier: AGPL-3.0-only
// ============================================================================
// sybila_core (gfx950 / CDNA4): Native MI350X & MI355X BF16 GEMV & 2x MFMA
//
// Exports (namespace sybila::kernels::gfx950):
//   - sybila_gemm_bf16_small_m
//   - sybila_gemm_bf16_small_m_strided
//
// CDNA4 (gfx950) Hardware Architecture Highlights:
//   - Decode GEMV (M <= 3): Native `v_dot2_f32_bf16` dual-accumulator ILP
//     (zero software BF16 unpack!) across Small-K, Small-N Split-K (tuned to
//     256 CUs / 8 XCDs), Multi-M 4-Wave LDS Weight-Reuse, and 1-Wave Peak-BW.
//   - Batched / Prefill (M >= 4): Native `__builtin_amdgcn_mfma_f32_16x16x32_bf16`
//     (2x K-depth = 32 per MFMA vs gfx90a's 16!) with:
//       * Single-buffer Split-K (SK4/SK3/SK2) for M = 4..16 (saturates 256 CUs!)
//       * Double-buffered software-pipelined 4-Wave BK=128 (TILE_M=16/32,
//         TILE_N=64/128) with exact 0-conflict XOR-swizzled LDS + 8-XCD L2
//         swizzled tile scheduling (MI350X/MI355X: 8 XCDs x 32 CUs/XCD)!
//   - Strict IEEE-754 RNE (-fno-fast-math, FTZ=0 safe), 0 warnings, 0 spills,
//     seamless fallback to `cdna::*` on unaligned / non-mult8 shapes.
// ============================================================================

#include "kernels/api/kernel_ops.hpp"

#include <hip/hip_runtime.h>
#include <atomic>
#include <cmath>
#include <cstdint>

namespace sybila::kernels::gfx950 {
namespace bf16_detail {

using F2    = float    __attribute__((ext_vector_type(2)));
using F4    = float    __attribute__((ext_vector_type(4)));
using U32x4 = uint32_t __attribute__((ext_vector_type(4)));
#if defined(__gfx950__)
using Bf16x8 = __bf16  __attribute__((ext_vector_type(8)));
#endif

static inline int32_t get_gfx950_cu_count() {
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= 64) return 256;
    static std::atomic<int32_t> s_cu[64]{};
    int32_t c = s_cu[dev].load(std::memory_order_relaxed);
    if (c <= 0) {
        int attr = 0;
        if (hipDeviceGetAttribute(&attr, hipDeviceAttributeMultiprocessorCount, dev) == hipSuccess && attr > 0) {
            c = static_cast<int32_t>(attr);
        } else {
            c = 256;
        }
        s_cu[dev].store(c, std::memory_order_relaxed);
    }
    return c;
}

// ----------------------------------------------------------------------------
// 8-XCD / 256-CU L2-Swizzled Workgroup Mapping (Exact Bijection for ANY Grid!)
// ----------------------------------------------------------------------------
__device__ __forceinline__ int64_t xcd_uninterleave_pid(int64_t pid, int64_t total_wgs) {
    constexpr int64_t kNumXcds = 8;
    const int64_t full_chunks = total_wgs / kNumXcds;
    const int64_t rem_xcds    = total_wgs - full_chunks * kNumXcds;
    const int64_t xcd         = pid % kNumXcds;
    const int64_t local_idx   = pid / kNumXcds;
    const int64_t xcd_base    = (xcd < rem_xcds)
        ? (xcd * (full_chunks + 1))
        : (rem_xcds * (full_chunks + 1) + (xcd - rem_xcds) * full_chunks);
    return xcd_base + local_idx;
}

template <int GROUP_M>
__device__ __forceinline__ void swizzle_grid_xcd(
    int32_t gm, int32_t gn, int32_t bx, int32_t by,
    int32_t& out_m, int32_t& out_n
) {
    const int64_t total = int64_t(gm) * int64_t(gn);
    const int64_t pid   = int64_t(by) * int64_t(gm) + int64_t(bx);
    const int64_t spid  = xcd_uninterleave_pid(pid, total);

    const int64_t wgs_per_grp = int64_t(GROUP_M) * int64_t(gn);
    const int64_t grp         = spid / wgs_per_grp;
    const int64_t rem         = spid - grp * wgs_per_grp;
    const int32_t m_start     = static_cast<int32_t>(grp) * GROUP_M;
    const int32_t m_in_grp    = ((gm - m_start) < GROUP_M) ? (gm - m_start) : GROUP_M;
    out_n = static_cast<int32_t>(rem / m_in_grp);
    out_m = m_start + static_cast<int32_t>(rem - int64_t(out_n) * m_in_grp);
}

// ----------------------------------------------------------------------------
// Native CDNA4 BF16 Intrinsics (v_dot2_f32_bf16 & v_mfma_f32_16x16x32_bf16)
// ----------------------------------------------------------------------------

#if !defined(__gfx950__)
__device__ __forceinline__ F2 unpack_bf16x2_f2(uint32_t w) {
    const uint32_t u0 = w << 16;
    const uint32_t u1 = w & 0xFFFF0000u;
    return F2{__builtin_bit_cast(float, u0), __builtin_bit_cast(float, u1)};
}
#endif

// Dual-accumulator native v_dot2_f32_bf16 (hides 4-cycle VALU RAW latency, 0 unpack!)
__device__ __forceinline__ F2 dot8_bf16_u4_hw(uint4 a, uint4 b, F2 acc) {
#if defined(__gfx950__)
    float s0 = acc[0];
    float s1 = acc[1];
    asm volatile("v_dot2_f32_bf16 %0, %1, %2, %0" : "+v"(s0) : "v"(a.x), "v"(b.x));
    asm volatile("v_dot2_f32_bf16 %0, %1, %2, %0" : "+v"(s1) : "v"(a.y), "v"(b.y));
    asm volatile("v_dot2_f32_bf16 %0, %1, %2, %0" : "+v"(s0) : "v"(a.z), "v"(b.z));
    asm volatile("v_dot2_f32_bf16 %0, %1, %2, %0" : "+v"(s1) : "v"(a.w), "v"(b.w));
    return F2{s0, s1};
#else
    acc = __builtin_elementwise_fma(unpack_bf16x2_f2(a.x), unpack_bf16x2_f2(b.x), acc);
    acc = __builtin_elementwise_fma(unpack_bf16x2_f2(a.y), unpack_bf16x2_f2(b.y), acc);
    acc = __builtin_elementwise_fma(unpack_bf16x2_f2(a.z), unpack_bf16x2_f2(b.z), acc);
    acc = __builtin_elementwise_fma(unpack_bf16x2_f2(a.w), unpack_bf16x2_f2(b.w), acc);
    return acc;
#endif
}

// Native CDNA4 2x K-depth BF16 MFMA (16x16x32 in a single hardware instruction!)
__device__ __forceinline__ F4 mfma_bf16_k32_hw(
    uint2 a0, uint2 a1, uint2 b0, uint2 b1, F4 acc
) {
#if defined(__gfx950__)
    const uint4 au = make_uint4(a0.x, a0.y, a1.x, a1.y);
    const uint4 bu = make_uint4(b0.x, b0.y, b1.x, b1.y);
    return __builtin_amdgcn_mfma_f32_16x16x32_bf16(
        __builtin_bit_cast(Bf16x8, au),
        __builtin_bit_cast(Bf16x8, bu),
        acc, 0, 0, 0);
#else
    (void)a0; (void)a1; (void)b0; (void)b1;
    return acc;
#endif
}

__device__ __forceinline__ uint16_t f32_to_bf16_rne(float f) {
    const uint32_t u = __builtin_bit_cast(uint32_t, f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

__device__ __forceinline__ uint4 nt_load_u4(const void* ptr) {
    const U32x4 v = __builtin_nontemporal_load(reinterpret_cast<const U32x4*>(ptr));
    return make_uint4(v[0], v[1], v[2], v[3]);
}

template <int NT_LOAD>
__device__ __forceinline__ uint4 load_u4_opt(const void* ptr) {
    if constexpr (NT_LOAD) return nt_load_u4(ptr);
    return *reinterpret_cast<const uint4*>(ptr);
}

__device__ __forceinline__ float dpp_readlane_f32(float v, int lane) {
    const int iv = __builtin_bit_cast(int, v);
    const int r  = __builtin_amdgcn_readlane(iv, lane);
    return __builtin_bit_cast(float, r);
}

template <int DPP>
__device__ __forceinline__ float dpp_mov_f32(float v) {
    const int iv = __builtin_bit_cast(int, v);
    const int r  = __builtin_amdgcn_mov_dpp(iv, DPP, 0xF, 0xF, true);
    return __builtin_bit_cast(float, r);
}

__device__ __forceinline__ float row16_sum_dpp(float v) {
    v += dpp_mov_f32<0x0B1>(v);
    v += dpp_mov_f32<0x04E>(v);
    v += dpp_mov_f32<0x141>(v);
    v += dpp_mov_f32<0x140>(v);
    return v;
}

__device__ __forceinline__ float wave64_sum_dpp(float v) {
    v = row16_sum_dpp(v);
    return (dpp_readlane_f32(v, 0) + dpp_readlane_f32(v, 16)) +
           (dpp_readlane_f32(v, 32) + dpp_readlane_f32(v, 48));
}

__device__ __forceinline__ float subwarp32_sum_dpp(float v, int lane) {
    const float s16 = row16_sum_dpp(v);
    return ((lane >> 5) == 0)
        ? (dpp_readlane_f32(s16, 0) + dpp_readlane_f32(s16, 16))
        : (dpp_readlane_f32(s16, 32) + dpp_readlane_f32(s16, 48));
}

// ============================================================================
// 1. Decode GEMV Kernels (M <= 3, Native v_dot2_f32_bf16 — Zero Unpack!)
// ============================================================================

// Path A1: Small-K (K <= 256, K % 8 == 0), 2 rows per Wave64 (32 lanes/row).
template <int M_FIXED, int OUT_F32, int NT_LOAD>
__global__ __launch_bounds__(64, 8)
void gemm_bf16_gemv_smallk_gfx950_kernel(
    const uint4* __restrict__ A,
    int32_t a_stride8,
    int32_t a_col_off8,
    const uint4* __restrict__ B,
    void*        __restrict__ C_out,
    int32_t N, int32_t K8
) {
    const int lane  = static_cast<int>(threadIdx.x);
    const int row   = static_cast<int>(blockIdx.x) * 2 + (lane >> 5);
    const int k_sub = lane & 31;
    if (row >= N) return;

    F2 acc[M_FIXED];
    #pragma unroll
    for (int m = 0; m < M_FIXED; ++m) acc[m] = {0.0f, 0.0f};

    const uint4* b_row = B + int64_t(row) * K8;
    for (int k = k_sub; k < K8; k += 32) {
        const uint4 bv = load_u4_opt<NT_LOAD>(b_row + k);
        #pragma unroll
        for (int m = 0; m < M_FIXED; ++m) {
            acc[m] = dot8_bf16_u4_hw(A[int64_t(m) * a_stride8 + a_col_off8 + k], bv, acc[m]);
        }
    }

    #pragma unroll
    for (int m = 0; m < M_FIXED; ++m) {
        const float sum = subwarp32_sum_dpp(acc[m][0] + acc[m][1], lane);
        if (k_sub == 0) {
            if constexpr (OUT_F32) {
                reinterpret_cast<float*>(C_out)[int64_t(m) * N + row] = sum;
            } else {
                reinterpret_cast<uint16_t*>(C_out)[int64_t(m) * N + row] = f32_to_bf16_rne(sum);
            }
        }
    }
}

// Path A2: Small-N, Medium/Large-K (N <= 1024 on 256-CU MI350X, K >= 512): 4-wave split-K!
template <int M_FIXED, int OUT_F32, int NT_LOAD>
__global__ __launch_bounds__(256, 4)
void gemm_bf16_gemv_splitk4_gfx950_kernel(
    const uint4* __restrict__ A,
    int32_t a_stride8,
    int32_t a_col_off8,
    const uint4* __restrict__ B,
    void*        __restrict__ C_out,
    int32_t N, int32_t K8
) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= N) return;
    const int tid  = static_cast<int>(threadIdx.x);
    const int wave = tid >> 6;
    const int lane = tid & 63;

    F2 acc[M_FIXED];
    #pragma unroll
    for (int m = 0; m < M_FIXED; ++m) acc[m] = {0.0f, 0.0f};

    const uint4* b_row = B + int64_t(row) * K8;
    for (int k = tid; k < K8; k += 256) {
        const uint4 bv = load_u4_opt<NT_LOAD>(b_row + k);
        #pragma unroll
        for (int m = 0; m < M_FIXED; ++m) {
            acc[m] = dot8_bf16_u4_hw(A[int64_t(m) * a_stride8 + a_col_off8 + k], bv, acc[m]);
        }
    }

    __shared__ float s_red[4][M_FIXED];
    #pragma unroll
    for (int m = 0; m < M_FIXED; ++m) {
        const float ws = wave64_sum_dpp(acc[m][0] + acc[m][1]);
        if (lane == 0) s_red[wave][m] = ws;
    }
    __syncthreads();

    if (tid < M_FIXED) {
        const float sum = (s_red[0][tid] + s_red[1][tid]) + (s_red[2][tid] + s_red[3][tid]);
        if constexpr (OUT_F32) {
            reinterpret_cast<float*>(C_out)[int64_t(tid) * N + row] = sum;
        } else {
            reinterpret_cast<uint16_t*>(C_out)[int64_t(tid) * N + row] = f32_to_bf16_rne(sum);
        }
    }
}

// Path A3: Peak-BW 1-Wave/row GEMV (M <= 3, 2x unrolled uint4 + native v_dot2_f32_bf16!)
template <int M_FIXED, int OUT_F32, int NT_LOAD>
__global__ __launch_bounds__(64, 8)
void gemm_bf16_gemv_1w_gfx950_kernel(
    const uint4* __restrict__ A,
    int32_t a_stride8,
    int32_t a_col_off8,
    const uint4* __restrict__ B,
    void*        __restrict__ C_out,
    int32_t N, int32_t K8
) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= N) return;
    const int lane = static_cast<int>(threadIdx.x);

    F2 acc[M_FIXED];
    #pragma unroll
    for (int m = 0; m < M_FIXED; ++m) acc[m] = {0.0f, 0.0f};

    const uint4* b_row = B + int64_t(row) * K8;
    int k = lane;
    #pragma unroll 1
    for (; k + 64 < K8; k += 128) {
        const uint4 b0 = load_u4_opt<NT_LOAD>(b_row + k);
        const uint4 b1 = load_u4_opt<NT_LOAD>(b_row + k + 64);
        #pragma unroll
        for (int m = 0; m < M_FIXED; ++m) {
            const uint4* a_row = A + int64_t(m) * a_stride8 + a_col_off8;
            acc[m] = dot8_bf16_u4_hw(a_row[k],      b0, acc[m]);
            acc[m] = dot8_bf16_u4_hw(a_row[k + 64], b1, acc[m]);
        }
    }
    if (k < K8) {
        const uint4 bv = load_u4_opt<NT_LOAD>(b_row + k);
        #pragma unroll
        for (int m = 0; m < M_FIXED; ++m) {
            acc[m] = dot8_bf16_u4_hw(A[int64_t(m) * a_stride8 + a_col_off8 + k], bv, acc[m]);
        }
    }

    #pragma unroll
    for (int m = 0; m < M_FIXED; ++m) {
        const float sum = wave64_sum_dpp(acc[m][0] + acc[m][1]);
        if (lane == 0) {
            if constexpr (OUT_F32) {
                reinterpret_cast<float*>(C_out)[int64_t(m) * N + row] = sum;
            } else {
                reinterpret_cast<uint16_t*>(C_out)[int64_t(m) * N + row] = f32_to_bf16_rne(sum);
            }
        }
    }
}

// Path A3b: Multi-M (M = 2, 3) 4-Wave LDS Weight-Reuse GEMV + native v_dot2_f32_bf16
template <int M_FIXED, int R_WAVE, int OUT_F32, int NT_LOAD>
__global__ __launch_bounds__(256, 4)
void gemm_bf16_gemv_4w_lds_gfx950_kernel(
    const uint4* __restrict__ A,
    int32_t a_stride8,
    int32_t a_col_off8,
    const uint4* __restrict__ B,
    void*        __restrict__ C_out,
    int32_t N, int32_t K8
) {
    const int tid  = static_cast<int>(threadIdx.x);
    const int wave = tid >> 6;
    const int lane = tid & 63;

    extern __shared__ uint4 s_x[];
    #pragma unroll
    for (int m = 0; m < M_FIXED; ++m) {
        const uint4* a_row  = A + int64_t(m) * a_stride8 + a_col_off8;
        uint4*       sx_row = s_x + m * K8;
        for (int k = tid; k < K8; k += 256) sx_row[k] = a_row[k];
    }
    __syncthreads();

    const int row0 = static_cast<int>(blockIdx.x) * (4 * R_WAVE) + wave * R_WAVE;
    #pragma unroll
    for (int r = 0; r < R_WAVE; ++r) {
        const int row = row0 + r;
        if (row >= N) break;

        F2 acc[M_FIXED];
        #pragma unroll
        for (int m = 0; m < M_FIXED; ++m) acc[m] = {0.0f, 0.0f};

        const uint4* b_row = B + int64_t(row) * K8;
        int k = lane;
        #pragma unroll 1
        for (; k + 64 < K8; k += 128) {
            const uint4 b0 = load_u4_opt<NT_LOAD>(b_row + k);
            const uint4 b1 = load_u4_opt<NT_LOAD>(b_row + k + 64);
            #pragma unroll
            for (int m = 0; m < M_FIXED; ++m) {
                const uint4* sx = &s_x[m * K8];
                acc[m] = dot8_bf16_u4_hw(sx[k],      b0, acc[m]);
                acc[m] = dot8_bf16_u4_hw(sx[k + 64], b1, acc[m]);
            }
        }
        if (k < K8) {
            const uint4 bv = load_u4_opt<NT_LOAD>(b_row + k);
            #pragma unroll
            for (int m = 0; m < M_FIXED; ++m) {
                acc[m] = dot8_bf16_u4_hw(s_x[m * K8 + k], bv, acc[m]);
            }
        }

        #pragma unroll
        for (int m = 0; m < M_FIXED; ++m) {
            const float sum = wave64_sum_dpp(acc[m][0] + acc[m][1]);
            if (lane == 0) {
                if constexpr (OUT_F32) {
                    reinterpret_cast<float*>(C_out)[int64_t(m) * N + row] = sum;
                } else {
                    reinterpret_cast<uint16_t*>(C_out)[int64_t(m) * N + row] = f32_to_bf16_rne(sum);
                }
            }
        }
    }
}

// ============================================================================
// 2. Native CDNA4 v_mfma_f32_16x16x32_bf16 Split-K Kernels (M = 4..16)
//    2x K-depth per MFMA instruction + 8-XCD un-interleaved N-tile dispatch!
// ============================================================================

template <int SPLIT_K, int OUT_F32, int NT_LOAD>
__global__ __launch_bounds__(SPLIT_K * 64, 4)
void gemm_bf16_mfma_k32_splitk_gfx950_kernel(
    const uint16_t* __restrict__ A_bf16,
    int32_t a_stride,
    int32_t a_col_offset,
    const uint16_t* __restrict__ B_bf16,
    void*           __restrict__ C_out,
    int32_t M, int32_t N, int32_t K
) {
    const int64_t n_tile = xcd_uninterleave_pid(
        static_cast<int64_t>(blockIdx.x), static_cast<int64_t>(gridDim.x));
    const int n0 = static_cast<int>(n_tile) * 16;
    if (n0 >= N) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int wave = tid >> 6;
    const int lane = tid & 63;

    __shared__ union {
        uint16_t b[SPLIT_K][16][36];
        float4   red[SPLIT_K * 64];
    } smem;

    const int ld_r        = lane >> 2;      // 0..15
    const int ld_c        = (lane & 3) * 8; // 0, 8, 16, 24
    const int mfma_rc     = lane & 15;
    const int mfma_kg     = lane >> 4;
    const int total_steps = K >> 5;
    const int steps_per_w = total_steps / SPLIT_K;
    const int st_start    = wave * steps_per_w;
    const int st_end      = (wave == SPLIT_K - 1) ? total_steps : (st_start + steps_per_w);

    const uint16_t* a_ptr = (mfma_rc < M)
        ? (A_bf16 + int64_t(mfma_rc) * a_stride + a_col_offset + mfma_kg * 4)
        : nullptr;
    F4 acc = {0.0f, 0.0f, 0.0f, 0.0f};

    auto store_sb_u4 = [&](int r, int c, uint4 v) {
        uint2* dst = reinterpret_cast<uint2*>(&smem.b[wave][r][c]);
        dst[0] = make_uint2(v.x, v.y);
        dst[1] = make_uint2(v.z, v.w);
    };

    if (st_start < st_end) {
        const int r0 = n0 + ld_r;
        const int k0 = st_start << 5;
        uint4 bv = (r0 < N) ? load_u4_opt<NT_LOAD>(B_bf16 + int64_t(r0) * K + k0 + ld_c)
                            : make_uint4(0u, 0u, 0u, 0u);
        store_sb_u4(ld_r, ld_c, bv);

        #pragma unroll 1
        for (int st = st_start; st < st_end; ++st) {
            uint4 bv_nxt = make_uint4(0u, 0u, 0u, 0u);
            if (st + 1 < st_end) {
                const int kn = (st + 1) << 5;
                bv_nxt = (r0 < N) ? load_u4_opt<NT_LOAD>(B_bf16 + int64_t(r0) * K + kn + ld_c)
                                  : make_uint4(0u, 0u, 0u, 0u);
            }
            uint2 u0 = make_uint2(0u, 0u), u1 = make_uint2(0u, 0u);
            if (a_ptr != nullptr) {
                const int kc = st << 5;
                u0 = *reinterpret_cast<const uint2*>(a_ptr + kc + 0);
                u1 = *reinterpret_cast<const uint2*>(a_ptr + kc + 16);
            }
            __builtin_amdgcn_wave_barrier();
            const uint16_t* sb = &smem.b[wave][mfma_rc][mfma_kg * 4];
            const uint2 bu0 = *reinterpret_cast<const uint2*>(sb + 0);
            const uint2 bu1 = *reinterpret_cast<const uint2*>(sb + 16);
            acc = mfma_bf16_k32_hw(u0, u1, bu0, bu1, acc);
            if (st + 1 < st_end) {
                __builtin_amdgcn_wave_barrier();
                store_sb_u4(ld_r, ld_c, bv_nxt);
            }
        }
    }

    float4 tot = make_float4(acc[0], acc[1], acc[2], acc[3]);
    if constexpr (SPLIT_K > 1) {
        __syncthreads();
        smem.red[wave * 64 + lane] = tot;
        __syncthreads();
        if (wave != 0) return;
        #pragma unroll
        for (int w = 1; w < SPLIT_K; ++w) {
            const float4 pw = smem.red[w * 64 + lane];
            tot.x += pw.x; tot.y += pw.y; tot.z += pw.z; tot.w += pw.w;
        }
    }

    const int col = n0 + mfma_rc;
    if (col < N) {
        const int m0 = mfma_kg * 4;
        if constexpr (OUT_F32) {
            float* C = reinterpret_cast<float*>(C_out);
            if (m0 + 0 < M) C[int64_t(m0 + 0) * N + col] = tot.x;
            if (m0 + 1 < M) C[int64_t(m0 + 1) * N + col] = tot.y;
            if (m0 + 2 < M) C[int64_t(m0 + 2) * N + col] = tot.z;
            if (m0 + 3 < M) C[int64_t(m0 + 3) * N + col] = tot.w;
        } else {
            uint16_t* C = reinterpret_cast<uint16_t*>(C_out);
            if (m0 + 0 < M) C[int64_t(m0 + 0) * N + col] = f32_to_bf16_rne(tot.x);
            if (m0 + 1 < M) C[int64_t(m0 + 1) * N + col] = f32_to_bf16_rne(tot.y);
            if (m0 + 2 < M) C[int64_t(m0 + 2) * N + col] = f32_to_bf16_rne(tot.z);
            if (m0 + 3 < M) C[int64_t(m0 + 3) * N + col] = f32_to_bf16_rne(tot.w);
        }
    }
}

template <int SPLIT_K, int OUT_F32, int NT_LOAD>
__global__ __launch_bounds__(SPLIT_K * 64, (SPLIT_K <= 2 ? 4 : 2))
void gemm_bf16_mfma_k64_splitk_gfx950_kernel(
    const uint16_t* __restrict__ A_bf16,
    int32_t a_stride,
    int32_t a_col_offset,
    const uint16_t* __restrict__ B_bf16,
    void*           __restrict__ C_out,
    int32_t M, int32_t N, int32_t K
) {
    const int64_t n_tile = xcd_uninterleave_pid(
        static_cast<int64_t>(blockIdx.x), static_cast<int64_t>(gridDim.x));
    const int n0 = static_cast<int>(n_tile) * 16;
    if (n0 >= N) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int wave = tid >> 6;
    const int lane = tid & 63;

    alignas(16) __shared__ uint16_t s_B[SPLIT_K][16][68];
    const int ld_r        = lane >> 3;
    const int ld_c        = (lane & 7) * 8;
    const int mfma_rc     = lane & 15;
    const int mfma_kg     = lane >> 4;
    const int total_steps = K >> 6;
    const int steps_per_w = total_steps / SPLIT_K;
    const int st_start    = wave * steps_per_w;
    const int st_end      = (wave == SPLIT_K - 1) ? total_steps : (st_start + steps_per_w);

    const uint16_t* a_ptr = (mfma_rc < M)
        ? (A_bf16 + int64_t(mfma_rc) * a_stride + a_col_offset + mfma_kg * 4)
        : nullptr;
    F4 acc = {0.0f, 0.0f, 0.0f, 0.0f};

    auto store_sb_u4 = [&](int r, int c, uint4 v) {
        uint2* dst = reinterpret_cast<uint2*>(&s_B[wave][r][c]);
        dst[0] = make_uint2(v.x, v.y);
        dst[1] = make_uint2(v.z, v.w);
    };

    if (st_start < st_end) {
        const int r0 = n0 + ld_r;
        const int r1 = r0 + 8;
        const int k0 = st_start << 6;
        uint4 b0 = (r0 < N) ? load_u4_opt<NT_LOAD>(B_bf16 + int64_t(r0) * K + k0 + ld_c) : make_uint4(0u, 0u, 0u, 0u);
        uint4 b1 = (r1 < N) ? load_u4_opt<NT_LOAD>(B_bf16 + int64_t(r1) * K + k0 + ld_c) : make_uint4(0u, 0u, 0u, 0u);
        store_sb_u4(ld_r,     ld_c, b0);
        store_sb_u4(ld_r + 8, ld_c, b1);

        #pragma unroll 1
        for (int st = st_start; st < st_end; ++st) {
            uint4 b0_nxt = make_uint4(0u, 0u, 0u, 0u);
            uint4 b1_nxt = make_uint4(0u, 0u, 0u, 0u);
            if (st + 1 < st_end) {
                const int kn = (st + 1) << 6;
                b0_nxt = (r0 < N) ? load_u4_opt<NT_LOAD>(B_bf16 + int64_t(r0) * K + kn + ld_c) : make_uint4(0u, 0u, 0u, 0u);
                b1_nxt = (r1 < N) ? load_u4_opt<NT_LOAD>(B_bf16 + int64_t(r1) * K + kn + ld_c) : make_uint4(0u, 0u, 0u, 0u);
            }
            uint2 u0 = make_uint2(0u, 0u), u1 = make_uint2(0u, 0u);
            uint2 u2 = make_uint2(0u, 0u), u3 = make_uint2(0u, 0u);
            if (a_ptr != nullptr) {
                const int kc = st << 6;
                u0 = *reinterpret_cast<const uint2*>(a_ptr + kc + 0);
                u1 = *reinterpret_cast<const uint2*>(a_ptr + kc + 16);
                u2 = *reinterpret_cast<const uint2*>(a_ptr + kc + 32);
                u3 = *reinterpret_cast<const uint2*>(a_ptr + kc + 48);
            }
            __builtin_amdgcn_wave_barrier();
            const uint16_t* sb = &s_B[wave][mfma_rc][mfma_kg * 4];
            const uint2 bu0 = *reinterpret_cast<const uint2*>(sb + 0);
            const uint2 bu1 = *reinterpret_cast<const uint2*>(sb + 16);
            const uint2 bu2 = *reinterpret_cast<const uint2*>(sb + 32);
            const uint2 bu3 = *reinterpret_cast<const uint2*>(sb + 48);
            acc = mfma_bf16_k32_hw(u0, u1, bu0, bu1, acc);
            acc = mfma_bf16_k32_hw(u2, u3, bu2, bu3, acc);
            if (st + 1 < st_end) {
                __builtin_amdgcn_wave_barrier();
                store_sb_u4(ld_r,     ld_c, b0_nxt);
                store_sb_u4(ld_r + 8, ld_c, b1_nxt);
            }
        }
    }

    __syncthreads();
    float4* s_red = reinterpret_cast<float4*>(&s_B[0][0][0]);
    s_red[wave * 64 + lane] = make_float4(acc[0], acc[1], acc[2], acc[3]);
    __syncthreads();

    const int col = n0 + mfma_rc;
    if (wave == 0 && col < N) {
        float4 tot = s_red[lane];
        #pragma unroll
        for (int w = 1; w < SPLIT_K; ++w) {
            const float4 pw = s_red[w * 64 + lane];
            tot.x += pw.x; tot.y += pw.y; tot.z += pw.z; tot.w += pw.w;
        }
        const int m0 = mfma_kg * 4;
        if constexpr (OUT_F32) {
            float* C = reinterpret_cast<float*>(C_out);
            if (m0 + 0 < M) C[int64_t(m0 + 0) * N + col] = tot.x;
            if (m0 + 1 < M) C[int64_t(m0 + 1) * N + col] = tot.y;
            if (m0 + 2 < M) C[int64_t(m0 + 2) * N + col] = tot.z;
            if (m0 + 3 < M) C[int64_t(m0 + 3) * N + col] = tot.w;
        } else {
            uint16_t* C = reinterpret_cast<uint16_t*>(C_out);
            if (m0 + 0 < M) C[int64_t(m0 + 0) * N + col] = f32_to_bf16_rne(tot.x);
            if (m0 + 1 < M) C[int64_t(m0 + 1) * N + col] = f32_to_bf16_rne(tot.y);
            if (m0 + 2 < M) C[int64_t(m0 + 2) * N + col] = f32_to_bf16_rne(tot.z);
            if (m0 + 3 < M) C[int64_t(m0 + 3) * N + col] = f32_to_bf16_rne(tot.w);
        }
    }
}

// ============================================================================
// 3. Double-Buffered 4-Wave BK=128 v_mfma_f32_16x16x32_bf16 + 8-XCD L2 Swizzle
//    TILE_M in {16, 32}, N_TILES in {1 (TILE_N=64), 2 (TILE_N=128)}
//    Exact 24 KiB (M=16) / 32 KiB (M=32) XOR-swizzled bank-free LDS -> 2 CTAs/CU!
//    Only 1 __syncthreads() per K=128 step, 4x v_mfma_f32_16x16x32_bf16/tile!
// ============================================================================

template <int TILE_M, int N_TILES, int OUT_F32, int NT_LOAD>
__global__ __launch_bounds__(256, 2)
void gemm_bf16_mfma_4w_bk128_xcd_gfx950_kernel(
    const uint4* __restrict__ A,
    int32_t a_stride8,
    int32_t a_col_off8,
    const uint4* __restrict__ B,
    void*        __restrict__ C_out,
    int32_t M, int32_t N, int32_t K8
) {
    static_assert(TILE_M == 16 || TILE_M == 32, "TILE_M in {16, 32}");
    static_assert(N_TILES == 1 || N_TILES == 2, "N_TILES in {1, 2}");
    constexpr int BK8     = 16; // 128 BF16 per K-step
    constexpr int M_TILES = TILE_M / 16;
    constexpr int N_CTA   = 64 * N_TILES;

    int32_t m_tile = 0;
    int32_t n_tile = 0;
    swizzle_grid_xcd<8>(
        static_cast<int32_t>(gridDim.x), static_cast<int32_t>(gridDim.y),
        static_cast<int32_t>(blockIdx.x), static_cast<int32_t>(blockIdx.y),
        m_tile, n_tile);

    const int tid    = static_cast<int>(threadIdx.x);
    const int wave   = tid >> 6;
    const int lane   = tid & 63;
    const int r4     = lane >> 4;
    const int k16    = lane & 15;
    const int lcol   = lane & 15;
    const int lgrp   = lane >> 4;
    const int xr     = tid >> 4;
    const int xk     = tid & 15;
    const int m_base = m_tile * TILE_M;
    const int n_wave = n_tile * N_CTA + wave * (16 * N_TILES);
    if (m_base >= M) return;

    __shared__ alignas(16) uint2 s_x[2][TILE_M][32]; // 8 or 16 KiB double-buffered XOR-swizzled
    __shared__ alignas(16) uint2 s_w[4][16][32];     // 16 KiB wave-private XOR-swizzled

    const int mr0 = m_base + xr;
    [[maybe_unused]] const int mr1 = m_base + 16 + xr;

    auto store_x = [&](int buf, int row, const uint4& xv) {
        const int sw = (row & 15) ^ (xk >> 3);
        s_x[buf][row][(xk * 2 + 0) ^ sw] = make_uint2(xv.x, xv.y);
        s_x[buf][row][(xk * 2 + 1) ^ sw] = make_uint2(xv.z, xv.w);
    };

    auto store_w = [&](const uint4 wv[4]) {
        const int k_hi = k16 >> 3;
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int wr = s * 4 + r4;
            const int sw = wr ^ k_hi;
            s_w[wave][wr][(k16 * 2 + 0) ^ sw] = make_uint2(wv[s].x, wv[s].y);
            s_w[wave][wr][(k16 * 2 + 1) ^ sw] = make_uint2(wv[s].z, wv[s].w);
        }
    };

    auto load_w_nt = [&](int nt_off, int kb, uint4 wv[4]) {
        const bool kw_valid = (kb + k16 < K8);
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int nr = n_wave + nt_off + s * 4 + r4;
            wv[s] = (nr < N && kw_valid)
                ? load_u4_opt<NT_LOAD>(B + int64_t(nr) * K8 + kb + k16)
                : make_uint4(0u, 0u, 0u, 0u);
        }
    };

    auto run_mfma_nt = [&](int buf, F4 acc_nt[M_TILES]) {
        #pragma unroll
        for (int ks2 = 0; ks2 < 4; ++ks2) {
            const int sw_r  = lcol ^ (ks2 >> 1);
            const int c0    = (ks2 * 8 + lgrp) ^ sw_r;
            const int c1    = (ks2 * 8 + 4 + lgrp) ^ sw_r;
            const uint2 bu0 = s_w[wave][lcol][c0];
            const uint2 bu1 = s_w[wave][lcol][c1];
            const uint2 a00 = s_x[buf][lcol][c0];
            const uint2 a01 = s_x[buf][lcol][c1];
            acc_nt[0] = mfma_bf16_k32_hw(a00, a01, bu0, bu1, acc_nt[0]);
            if constexpr (TILE_M == 32) {
                const uint2 a10 = s_x[buf][16 + lcol][c0];
                const uint2 a11 = s_x[buf][16 + lcol][c1];
                acc_nt[1] = mfma_bf16_k32_hw(a10, a11, bu0, bu1, acc_nt[1]);
            }
        }
    };

    F4 acc[N_TILES][M_TILES];
    #pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) acc[nt][mt] = {0.0f, 0.0f, 0.0f, 0.0f};
    }

    if (K8 > 0) {
        const bool kx0 = (xk < K8);
        const uint4 xv0 = (mr0 < M && kx0) ? A[int64_t(mr0) * a_stride8 + a_col_off8 + xk] : make_uint4(0u, 0u, 0u, 0u);
        store_x(0, xr, xv0);
        if constexpr (TILE_M == 32) {
            const uint4 xv1 = (mr1 < M && kx0) ? A[int64_t(mr1) * a_stride8 + a_col_off8 + xk] : make_uint4(0u, 0u, 0u, 0u);
            store_x(0, 16 + xr, xv1);
        }
        uint4 w_cur[4];
        load_w_nt(0, 0, w_cur);
        store_w(w_cur);
        __syncthreads();

        int cur = 0;
        #pragma unroll 1
        for (int kb = 0; kb < K8; kb += BK8) {
            const int  nxt     = cur ^ 1;
            const bool has_nxt = (kb + BK8 < K8);

            uint4 xv0_n = make_uint4(0u, 0u, 0u, 0u);
            [[maybe_unused]] uint4 xv1_n = make_uint4(0u, 0u, 0u, 0u);
            uint4 w_nxt[4];

            if constexpr (N_TILES == 1) {
                if (has_nxt) {
                    const int  kn  = kb + BK8;
                    const bool kxn = (kn + xk < K8);
                    xv0_n = (mr0 < M && kxn) ? A[int64_t(mr0) * a_stride8 + a_col_off8 + kn + xk] : make_uint4(0u, 0u, 0u, 0u);
                    if constexpr (TILE_M == 32) {
                        xv1_n = (mr1 < M && kxn) ? A[int64_t(mr1) * a_stride8 + a_col_off8 + kn + xk] : make_uint4(0u, 0u, 0u, 0u);
                    }
                    load_w_nt(0, kn, w_nxt);
                }
                run_mfma_nt(cur, acc[0]);
            } else {
                uint4 w1_cur[4];
                load_w_nt(16, kb, w1_cur);
                run_mfma_nt(cur, acc[0]);

                __builtin_amdgcn_wave_barrier();
                store_w(w1_cur);
                __builtin_amdgcn_wave_barrier();

                if (has_nxt) {
                    const int  kn  = kb + BK8;
                    const bool kxn = (kn + xk < K8);
                    xv0_n = (mr0 < M && kxn) ? A[int64_t(mr0) * a_stride8 + a_col_off8 + kn + xk] : make_uint4(0u, 0u, 0u, 0u);
                    if constexpr (TILE_M == 32) {
                        xv1_n = (mr1 < M && kxn) ? A[int64_t(mr1) * a_stride8 + a_col_off8 + kn + xk] : make_uint4(0u, 0u, 0u, 0u);
                    }
                    load_w_nt(0, kn, w_nxt);
                }
                run_mfma_nt(cur, acc[1]);
            }

            if (has_nxt) {
                store_x(nxt, xr, xv0_n);
                if constexpr (TILE_M == 32) store_x(nxt, 16 + xr, xv1_n);
                __builtin_amdgcn_wave_barrier();
                store_w(w_nxt);
                __syncthreads();
            }
            cur = nxt;
        }
    }

    #pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        const int col = n_wave + nt * 16 + lcol;
        if (col >= N) continue;
        if constexpr (OUT_F32) {
            float* C = reinterpret_cast<float*>(C_out);
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int row = m_base + mt * 16 + lgrp * 4 + i;
                    if (row < M) C[int64_t(row) * N + col] = acc[nt][mt][i];
                }
            }
        } else {
            uint16_t* C = reinterpret_cast<uint16_t*>(C_out);
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int row = m_base + mt * 16 + lgrp * 4 + i;
                    if (row < M) C[int64_t(row) * N + col] = f32_to_bf16_rne(acc[nt][mt][i]);
                }
            }
        }
    }
}

// ============================================================================
// Internal Host Dispatch (8-XCD / 256-CU Tuned)
// ============================================================================

template <int OUT_F32, int NT_LOAD>
static void dispatch_gemm_bf16_strided_gfx950(
    const void* A_bf16, int32_t a_stride, int32_t a_col_offset,
    const void* B_bf16, void* C_out,
    int32_t M, int32_t N, int32_t K, hipStream_t stream
) {
    const uint4* Au    = reinterpret_cast<const uint4*>(A_bf16);
    const uint4* Bu    = reinterpret_cast<const uint4*>(B_bf16);
    const int32_t K8   = K >> 3;
    const int32_t as8  = a_stride >> 3;
    const int32_t ac8  = a_col_offset >> 3;
    const int32_t cus  = get_gfx950_cu_count();

    // Decode GEMV (M <= 3): native v_dot2_f32_bf16!
    if (M <= 3) {
        if (K <= 256 && N >= 2) {
            const dim3 grid(static_cast<unsigned>((N + 1) / 2));
            switch (M) {
                case 1: gemm_bf16_gemv_smallk_gfx950_kernel<1, OUT_F32, NT_LOAD><<<grid, 64, 0, stream>>>(Au, as8, ac8, Bu, C_out, N, K8); return;
                case 2: gemm_bf16_gemv_smallk_gfx950_kernel<2, OUT_F32, NT_LOAD><<<grid, 64, 0, stream>>>(Au, as8, ac8, Bu, C_out, N, K8); return;
                default: gemm_bf16_gemv_smallk_gfx950_kernel<3, OUT_F32, NT_LOAD><<<grid, 64, 0, stream>>>(Au, as8, ac8, Bu, C_out, N, K8); return;
            }
        }
        // Saturate 256 CUs on MI350X when N <= 4*cus (e.g. N <= 1024)
        if (K >= 512 && N <= 4 * cus) {
            const dim3 grid(static_cast<unsigned>(N));
            switch (M) {
                case 1: gemm_bf16_gemv_splitk4_gfx950_kernel<1, OUT_F32, NT_LOAD><<<grid, 256, 0, stream>>>(Au, as8, ac8, Bu, C_out, N, K8); return;
                case 2: gemm_bf16_gemv_splitk4_gfx950_kernel<2, OUT_F32, NT_LOAD><<<grid, 256, 0, stream>>>(Au, as8, ac8, Bu, C_out, N, K8); return;
                default: gemm_bf16_gemv_splitk4_gfx950_kernel<3, OUT_F32, NT_LOAD><<<grid, 256, 0, stream>>>(Au, as8, ac8, Bu, C_out, N, K8); return;
            }
        }
        if ((M == 2 || M == 3) && K >= 512 && N >= 4 * cus) {
            const size_t x_bytes = static_cast<size_t>(M) * static_cast<size_t>(K8) * sizeof(uint4);
            if (x_bytes <= 16384u) {
                if (N >= 12 * cus) {
                    const dim3 grid(static_cast<unsigned>((N + 7) / 8));
                    if (M == 2) gemm_bf16_gemv_4w_lds_gfx950_kernel<2, 2, OUT_F32, NT_LOAD><<<grid, 256, x_bytes, stream>>>(Au, as8, ac8, Bu, C_out, N, K8);
                    else        gemm_bf16_gemv_4w_lds_gfx950_kernel<3, 2, OUT_F32, NT_LOAD><<<grid, 256, x_bytes, stream>>>(Au, as8, ac8, Bu, C_out, N, K8);
                } else {
                    const dim3 grid(static_cast<unsigned>((N + 3) / 4));
                    if (M == 2) gemm_bf16_gemv_4w_lds_gfx950_kernel<2, 1, OUT_F32, NT_LOAD><<<grid, 256, x_bytes, stream>>>(Au, as8, ac8, Bu, C_out, N, K8);
                    else        gemm_bf16_gemv_4w_lds_gfx950_kernel<3, 1, OUT_F32, NT_LOAD><<<grid, 256, x_bytes, stream>>>(Au, as8, ac8, Bu, C_out, N, K8);
                }
                return;
            }
        }
        const dim3 grid(static_cast<unsigned>(N));
        switch (M) {
            case 1: gemm_bf16_gemv_1w_gfx950_kernel<1, OUT_F32, NT_LOAD><<<grid, 64, 0, stream>>>(Au, as8, ac8, Bu, C_out, N, K8); return;
            case 2: gemm_bf16_gemv_1w_gfx950_kernel<2, OUT_F32, NT_LOAD><<<grid, 64, 0, stream>>>(Au, as8, ac8, Bu, C_out, N, K8); return;
            default: gemm_bf16_gemv_1w_gfx950_kernel<3, OUT_F32, NT_LOAD><<<grid, 64, 0, stream>>>(Au, as8, ac8, Bu, C_out, N, K8); return;
        }
    }

    // Batched M = 4..16: Split-K v_mfma_f32_16x16x32_bf16 (8-XCD un-interleaved!)
    if (M <= 16 && N >= 128 && K >= 64) {
        const uint16_t* A16 = reinterpret_cast<const uint16_t*>(A_bf16);
        const uint16_t* B16 = reinterpret_cast<const uint16_t*>(B_bf16);
        const dim3 grid(static_cast<unsigned>((N + 15) / 16));
        if (M <= 12 && K >= 256 && (K & 255) == 0) {
            gemm_bf16_mfma_k64_splitk_gfx950_kernel<4, OUT_F32, NT_LOAD><<<grid, 256, 0, stream>>>(
                A16, a_stride, a_col_offset, B16, C_out, M, N, K);
            return;
        }
        if (K >= 192 && (K % 192) == 0) {
            gemm_bf16_mfma_k64_splitk_gfx950_kernel<3, OUT_F32, NT_LOAD><<<grid, 192, 0, stream>>>(
                A16, a_stride, a_col_offset, B16, C_out, M, N, K);
            return;
        }
        if (K >= 128 && (K & 127) == 0) {
            gemm_bf16_mfma_k64_splitk_gfx950_kernel<2, OUT_F32, NT_LOAD><<<grid, 128, 0, stream>>>(
                A16, a_stride, a_col_offset, B16, C_out, M, N, K);
            return;
        }
        if (K >= 96 && (K % 96) == 0) {
            gemm_bf16_mfma_k32_splitk_gfx950_kernel<3, OUT_F32, NT_LOAD><<<grid, 192, 0, stream>>>(
                A16, a_stride, a_col_offset, B16, C_out, M, N, K);
            return;
        }
        if ((K & 63) == 0) {
            gemm_bf16_mfma_k32_splitk_gfx950_kernel<2, OUT_F32, NT_LOAD><<<grid, 128, 0, stream>>>(
                A16, a_stride, a_col_offset, B16, C_out, M, N, K);
            return;
        }
    }

    // Prefill & Large-M (M >= 4): Double-buffered 4-Wave BK=128 v_mfma_f32_16x16x32_bf16 + 8-XCD L2 Swizzle!
    if (M >= 17) {
        const int32_t m_tiles32  = (M + 31) / 32;
        const int32_t n_tiles128 = (N + 127) / 128;
        if (N >= 128 && int64_t(m_tiles32) * int64_t(n_tiles128) >= int64_t(cus)) {
            const dim3 grid(static_cast<unsigned>(m_tiles32), static_cast<unsigned>(n_tiles128));
            gemm_bf16_mfma_4w_bk128_xcd_gfx950_kernel<32, 2, OUT_F32, NT_LOAD><<<grid, 256, 0, stream>>>(
                Au, as8, ac8, Bu, C_out, M, N, K8);
            return;
        }
        const dim3 grid(static_cast<unsigned>(m_tiles32), static_cast<unsigned>((N + 63) / 64));
        gemm_bf16_mfma_4w_bk128_xcd_gfx950_kernel<32, 1, OUT_F32, NT_LOAD><<<grid, 256, 0, stream>>>(
            Au, as8, ac8, Bu, C_out, M, N, K8);
        return;
    }

    const dim3 grid(static_cast<unsigned>((M + 15) / 16), static_cast<unsigned>((N + 63) / 64));
    gemm_bf16_mfma_4w_bk128_xcd_gfx950_kernel<16, 1, OUT_F32, NT_LOAD><<<grid, 256, 0, stream>>>(
        Au, as8, ac8, Bu, C_out, M, N, K8);
}

} // namespace bf16_detail

// ============================================================================
// Public Tier-2 CDNA4 (gfx950) Entry Points (2 Ops)
// ============================================================================

void sybila_gemm_bf16_small_m_strided(
    const void* A_bf16,
    int32_t     a_stride,
    int32_t     a_col_offset,
    const void* B_bf16,
    void*       C_out,
    int32_t     M, int32_t N, int32_t K,
    int32_t     out_is_f32,
    int32_t     nt_weights,
    hipStream_t stream
) {
    if (M <= 0 || N <= 0 || K <= 0) return;

    const bool aligned = (((K | a_stride | a_col_offset) & 7) == 0) &&
                         ((reinterpret_cast<uintptr_t>(A_bf16) & 15u) == 0u) &&
                         ((reinterpret_cast<uintptr_t>(B_bf16) & 15u) == 0u);
    if (!aligned) {
        cdna::sybila_gemm_bf16_small_m_strided(
            A_bf16, a_stride, a_col_offset, B_bf16, C_out,
            M, N, K, out_is_f32, nt_weights, stream);
        return;
    }

    if (out_is_f32) {
        if (nt_weights) bf16_detail::dispatch_gemm_bf16_strided_gfx950<1, 1>(A_bf16, a_stride, a_col_offset, B_bf16, C_out, M, N, K, stream);
        else            bf16_detail::dispatch_gemm_bf16_strided_gfx950<1, 0>(A_bf16, a_stride, a_col_offset, B_bf16, C_out, M, N, K, stream);
    } else {
        if (nt_weights) bf16_detail::dispatch_gemm_bf16_strided_gfx950<0, 1>(A_bf16, a_stride, a_col_offset, B_bf16, C_out, M, N, K, stream);
        else            bf16_detail::dispatch_gemm_bf16_strided_gfx950<0, 0>(A_bf16, a_stride, a_col_offset, B_bf16, C_out, M, N, K, stream);
    }
}

void sybila_gemm_bf16_small_m(
    const void* A_bf16,
    const void* B_bf16,
    void*       C_out,
    int32_t     M, int32_t N, int32_t K,
    int32_t     out_is_f32,
    int32_t     nt_weights,
    hipStream_t stream
) {
    gfx950::sybila_gemm_bf16_small_m_strided(
        A_bf16, K, 0, B_bf16, C_out, M, N, K, out_is_f32, nt_weights, stream);
}

} // namespace sybila::kernels::gfx950
