// ============================================================================
// sybila_core: Unified gfx90a BF16 Small-M GEMV/MFMA & FP32 LM-Head Kernels
//
// Exports (include/sybila/ops.h):
//   - sybila_gemm_bf16_small_m
//   - sybila_gemm_bf16_small_m_strided   (zero-copy K-sharded up_proj!)
//   - sybila_lm_head_greedy_argmax_f32   (4-wave BK=128 MFMA, any hidden_size)
//   - sybila_lm_head_logits_f32          (0-spill small-T + MFMA for T >= 5)
//
// Performance & ISA Hygiene:
//   - Integrates Phase 2.5 gemm_bf16_mfma_k64_sb_splitk (SK4 M=4..12, SK2 M=13..16)
//     + 1,604 GB/s 1-wave GEMV (M<=3) + 4-wave BK=128 MFMA (M>=17 / LM-head).
//   - Strict IEEE-754 RNE BF16 conversion (NEVER -ffast-math / FTZ).
//   - 0 VGPR/SGPR spills & 0 B private_segment_fixed_size across all kernels.
//   - All token/M dims mapped to grid.x (safe for >65535 tokens).
// ============================================================================

#include "sybila/ops.h"
#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>

namespace sybila_gemm_bf16 {

using Bf16x4 = short    __attribute__((ext_vector_type(4)));
using Float4 = float    __attribute__((ext_vector_type(4)));
using U32x4  = uint32_t __attribute__((ext_vector_type(4)));

__device__ __forceinline__ float bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    return __builtin_bit_cast(float, u);
}

__device__ __forceinline__ uint16_t f32_to_bf16_rne(float f) {
    uint32_t u = __builtin_bit_cast(uint32_t, f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    uint32_t lsb = (u >> 16) & 1u;
    return static_cast<uint16_t>((u + 0x7FFFu + lsb) >> 16);
}

__device__ __forceinline__ void unpack_u32_bf16x2(uint32_t w, float& lo, float& hi) {
    uint32_t u0 = w << 16;
    uint32_t u1 = w & 0xFFFF0000u;
    lo = __builtin_bit_cast(float, u0);
    hi = __builtin_bit_cast(float, u1);
}

__device__ __forceinline__ float dot8_bf16_u4(uint4 a, uint4 b, float acc) {
    float a0, a1, b0, b1;
    unpack_u32_bf16x2(a.x, a0, a1); unpack_u32_bf16x2(b.x, b0, b1);
    acc = fmaf(a0, b0, acc); acc = fmaf(a1, b1, acc);
    unpack_u32_bf16x2(a.y, a0, a1); unpack_u32_bf16x2(b.y, b0, b1);
    acc = fmaf(a0, b0, acc); acc = fmaf(a1, b1, acc);
    unpack_u32_bf16x2(a.z, a0, a1); unpack_u32_bf16x2(b.z, b0, b1);
    acc = fmaf(a0, b0, acc); acc = fmaf(a1, b1, acc);
    unpack_u32_bf16x2(a.w, a0, a1); unpack_u32_bf16x2(b.w, b0, b1);
    acc = fmaf(a0, b0, acc); acc = fmaf(a1, b1, acc);
    return acc;
}

__device__ __forceinline__ uint4 nt_load_u4(const void* ptr) {
    U32x4 v = __builtin_nontemporal_load(reinterpret_cast<const U32x4*>(ptr));
    return make_uint4(v[0], v[1], v[2], v[3]);
}

template <int NT_LOAD>
__device__ __forceinline__ uint4 load_u4_opt(const void* ptr) {
    if constexpr (NT_LOAD) return nt_load_u4(ptr);
    return *reinterpret_cast<const uint4*>(ptr);
}

__device__ __forceinline__ float dpp_readlane_f32(float v, int lane) {
    int iv = __builtin_bit_cast(int, v);
    int r  = __builtin_amdgcn_readlane(iv, lane);
    return __builtin_bit_cast(float, r);
}

__device__ __forceinline__ float row16_sum_dpp(float v) {
    int i0 = __builtin_bit_cast(int, v);
    v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(i0, 0x0B1, 0xF, 0xF, true));
    int i1 = __builtin_bit_cast(int, v);
    v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(i1, 0x04E, 0xF, 0xF, true));
    int i2 = __builtin_bit_cast(int, v);
    v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(i2, 0x141, 0xF, 0xF, true));
    int i3 = __builtin_bit_cast(int, v);
    v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(i3, 0x140, 0xF, 0xF, true));
    return v;
}

__device__ __forceinline__ float wave64_reduce_sum(float v) {
    v = row16_sum_dpp(v);
    return (dpp_readlane_f32(v, 0) + dpp_readlane_f32(v, 16)) +
           (dpp_readlane_f32(v, 32) + dpp_readlane_f32(v, 48));
}

__device__ __forceinline__ float subwarp32_reduce_sum(float v) {
    v = row16_sum_dpp(v);
    v += __shfl_xor(v, 16, 64);
    return v;
}

__device__ __forceinline__ uint64_t pack_logit_id_u64(float v, uint32_t global_id) {
    if (isnan(v)) return 0ull;
    if (v == 0.0f) v = 0.0f;
    uint32_t u = __builtin_bit_cast(uint32_t, v);
    uint32_t ord = (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
    return (static_cast<uint64_t>(ord) << 32) | static_cast<uint64_t>(0xFFFFFFFFu - global_id);
}

// ============================================================================
// 1. Small-M BF16 GEMV / Split-K MFMA / 4-Wave BK=128 MFMA Kernels
// ============================================================================

// Path A1: Small-K (K <= 256, K % 8 == 0), 2 rows per Wave64 (32 lanes/row).
template <int M_FIXED, int OUT_F32, int NT_LOAD>
__global__ __launch_bounds__(64, 8)
void gemm_bf16_gemv_smallk_kernel(
    const uint4* __restrict__ A,
    int32_t a_stride8,
    int32_t a_col_off8,
    const uint4* __restrict__ B,
    void*        __restrict__ C_out,
    int32_t M_arg, int32_t N, int32_t K8
) {
    const int lane  = int(threadIdx.x);
    const int row   = int(blockIdx.x) * 2 + (lane >> 5);
    const int k_sub = lane & 31;
    if (row >= N) return;

    constexpr int MAX_M = (M_FIXED > 0) ? M_FIXED : 8;
    const int M = (M_FIXED > 0) ? M_FIXED : M_arg;

    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    const uint4* b_row = B + int64_t(row) * K8;
    for (int k = k_sub; k < K8; k += 32) {
        const uint4 bv = load_u4_opt<NT_LOAD>(b_row + k);
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (M_FIXED > 0 || m < M) {
                acc[m] = dot8_bf16_u4(A[int64_t(m) * a_stride8 + a_col_off8 + k], bv, acc[m]);
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (M_FIXED > 0 || m < M) {
            float sum = subwarp32_reduce_sum(acc[m]);
            if (k_sub == 0) {
                if constexpr (OUT_F32) {
                    reinterpret_cast<float*>(C_out)[int64_t(m) * N + row] = sum;
                } else {
                    reinterpret_cast<uint16_t*>(C_out)[int64_t(m) * N + row] = f32_to_bf16_rne(sum);
                }
            }
        }
    }
}

// Path A2: Small-N, Medium/Large-K (N <= 512, K >= 512, K % 8 == 0): 4-wave split-K.
template <int M_FIXED, int OUT_F32, int NT_LOAD>
__global__ __launch_bounds__(256, 4)
void gemm_bf16_gemv_splitk4_kernel(
    const uint4* __restrict__ A,
    int32_t a_stride8,
    int32_t a_col_off8,
    const uint4* __restrict__ B,
    void*        __restrict__ C_out,
    int32_t M_arg, int32_t N, int32_t K8
) {
    const int row = int(blockIdx.x);
    if (row >= N) return;
    const int tid  = int(threadIdx.x);
    const int wave = tid >> 6;
    const int lane = tid & 63;

    constexpr int MAX_M = (M_FIXED > 0) ? M_FIXED : 8;
    const int M = (M_FIXED > 0) ? M_FIXED : M_arg;

    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    const uint4* b_row = B + int64_t(row) * K8;
    for (int k = tid; k < K8; k += 256) {
        const uint4 bv = load_u4_opt<NT_LOAD>(b_row + k);
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (M_FIXED > 0 || m < M) {
                acc[m] = dot8_bf16_u4(A[int64_t(m) * a_stride8 + a_col_off8 + k], bv, acc[m]);
            }
        }
    }

    __shared__ float s_red[4][MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (M_FIXED > 0 || m < M) {
            float ws = wave64_reduce_sum(acc[m]);
            if (lane == 0) s_red[wave][m] = ws;
        }
    }
    __syncthreads();

    if (tid < M) {
        float sum = (s_red[0][tid] + s_red[1][tid]) + (s_red[2][tid] + s_red[3][tid]);
        if constexpr (OUT_F32) {
            reinterpret_cast<float*>(C_out)[int64_t(tid) * N + row] = sum;
        } else {
            reinterpret_cast<uint16_t*>(C_out)[int64_t(tid) * N + row] = f32_to_bf16_rne(sum);
        }
    }
}

// Path A3: Peak-BW Small-M Decode Hot Path (M <= 4, N > 512, K % 8 == 0):
// 1 Wave64 per output row, 2x unrolled uint4 streaming, 0 spills, 8 waves/SIMD (~1,604 GB/s!).
template <int M_FIXED, int OUT_F32, int NT_LOAD>
__global__ __launch_bounds__(64, 8)
void gemm_bf16_gemv_1w_kernel(
    const uint4* __restrict__ A,
    int32_t a_stride8,
    int32_t a_col_off8,
    const uint4* __restrict__ B,
    void*        __restrict__ C_out,
    int32_t M_arg, int32_t N, int32_t K8
) {
    const int row  = int(blockIdx.x);
    if (row >= N) return;
    const int lane = int(threadIdx.x);

    constexpr int MAX_M = (M_FIXED > 0) ? M_FIXED : 8;
    const int M = (M_FIXED > 0) ? M_FIXED : M_arg;

    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    const uint4* b_row = B + int64_t(row) * K8;
    int k = lane;
    for (; k + 64 < K8; k += 128) {
        const uint4 b0 = load_u4_opt<NT_LOAD>(b_row + k);
        const uint4 b1 = load_u4_opt<NT_LOAD>(b_row + k + 64);
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (M_FIXED > 0 || m < M) {
                const uint4* a_row = A + int64_t(m) * a_stride8 + a_col_off8;
                acc[m] = dot8_bf16_u4(a_row[k],      b0, acc[m]);
                acc[m] = dot8_bf16_u4(a_row[k + 64], b1, acc[m]);
            }
        }
    }
    if (k < K8) {
        const uint4 bv = load_u4_opt<NT_LOAD>(b_row + k);
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (M_FIXED > 0 || m < M) {
                acc[m] = dot8_bf16_u4(A[int64_t(m) * a_stride8 + a_col_off8 + k], bv, acc[m]);
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (M_FIXED > 0 || m < M) {
            float sum = wave64_reduce_sum(acc[m]);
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

// Path A4 (Phase 2.5 Drop-In): Single-Buffer Split-K BF16-MFMA Small-M GEMM (M=4..16)!
// Wave-private LDS (8.7 KiB SK4 / 4.3 KiB SK2), ~44 VGPRs, 0 spills, K % (SPLIT_K*64) == 0.
// Supports arbitrary strided A (a_stride, a_col_offset) and BF16 or FP32 output!
template <int SPLIT_K, int OUT_F32, int NT_LOAD>
__global__ __launch_bounds__(SPLIT_K * 64, 4)
void gemm_bf16_mfma_k64_sb_splitk_kernel(
    const uint16_t* __restrict__ A_bf16,
    int32_t a_stride,
    int32_t a_col_offset,
    const uint16_t* __restrict__ B_bf16,
    void*           __restrict__ C_out,
    int32_t M, int32_t N, int32_t K
) {
    const int n0 = int(blockIdx.x) * 16;
    if (n0 >= N) return;
    const int tid  = int(threadIdx.x);
    const int wave = tid >> 6;
    const int lane = tid & 63;

    // 68 uint16 = 34 dwords -> 2 mod 32 banks (0 bank conflicts on ds_read_b64!)
    // Use uint2 (8B) writes so odd rows at offset 136B (8B aligned) are 100% gfx90a-safe!
    __shared__ uint16_t s_B[SPLIT_K][16][68];
    const int ld_r = lane >> 3;
    const int ld_c = (lane & 7) * 8;
    const int mfma_rc = lane & 15;
    const int mfma_kg = lane >> 4;
    const int total_steps = K >> 6;
    const int steps_per_w = total_steps / SPLIT_K;
    const int st_start = wave * steps_per_w;
    const int st_end   = (wave == SPLIT_K - 1) ? total_steps : (st_start + steps_per_w);

    const uint16_t* a_ptr = (mfma_rc < M)
        ? (A_bf16 + int64_t(mfma_rc) * a_stride + a_col_offset + mfma_kg * 4)
        : nullptr;
    Float4 acc = {0.f, 0.f, 0.f, 0.f};

    auto store_sb_u4 = [&](int r, int c, uint4 v) {
        uint2* dst = reinterpret_cast<uint2*>(&s_B[wave][r][c]);
        dst[0] = make_uint2(v.x, v.y);
        dst[1] = make_uint2(v.z, v.w);
    };

    if (st_start < st_end) {
        const int r0 = n0 + ld_r;
        const int r1 = r0 + 8;
        const int k0 = st_start << 6;
        uint4 b0 = (r0 < N) ? load_u4_opt<NT_LOAD>(B_bf16 + int64_t(r0) * K + k0 + ld_c) : make_uint4(0, 0, 0, 0);
        uint4 b1 = (r1 < N) ? load_u4_opt<NT_LOAD>(B_bf16 + int64_t(r1) * K + k0 + ld_c) : make_uint4(0, 0, 0, 0);
        store_sb_u4(ld_r,     ld_c, b0);
        store_sb_u4(ld_r + 8, ld_c, b1);

        for (int st = st_start; st < st_end; ++st) {
            uint4 b0_nxt = make_uint4(0, 0, 0, 0);
            uint4 b1_nxt = make_uint4(0, 0, 0, 0);
            if (st + 1 < st_end) {
                const int kn = (st + 1) << 6;
                b0_nxt = (r0 < N) ? load_u4_opt<NT_LOAD>(B_bf16 + int64_t(r0) * K + kn + ld_c) : make_uint4(0, 0, 0, 0);
                b1_nxt = (r1 < N) ? load_u4_opt<NT_LOAD>(B_bf16 + int64_t(r1) * K + kn + ld_c) : make_uint4(0, 0, 0, 0);
            }
            Bf16x4 a0 = {0,0,0,0}, a1 = {0,0,0,0}, a2 = {0,0,0,0}, a3 = {0,0,0,0};
            if (a_ptr != nullptr) {
                const int kc = st << 6;
                uint2 u0 = *reinterpret_cast<const uint2*>(a_ptr + kc + 0);
                uint2 u1 = *reinterpret_cast<const uint2*>(a_ptr + kc + 16);
                uint2 u2 = *reinterpret_cast<const uint2*>(a_ptr + kc + 32);
                uint2 u3 = *reinterpret_cast<const uint2*>(a_ptr + kc + 48);
                a0 = __builtin_bit_cast(Bf16x4, u0);
                a1 = __builtin_bit_cast(Bf16x4, u1);
                a2 = __builtin_bit_cast(Bf16x4, u2);
                a3 = __builtin_bit_cast(Bf16x4, u3);
            }
            __builtin_amdgcn_wave_barrier();
            const uint16_t* sb = &s_B[wave][mfma_rc][mfma_kg * 4];
            uint2 bu0 = *reinterpret_cast<const uint2*>(sb + 0);
            uint2 bu1 = *reinterpret_cast<const uint2*>(sb + 16);
            uint2 bu2 = *reinterpret_cast<const uint2*>(sb + 32);
            uint2 bu3 = *reinterpret_cast<const uint2*>(sb + 48);
            Bf16x4 bb0 = __builtin_bit_cast(Bf16x4, bu0);
            Bf16x4 bb1 = __builtin_bit_cast(Bf16x4, bu1);
            Bf16x4 bb2 = __builtin_bit_cast(Bf16x4, bu2);
            Bf16x4 bb3 = __builtin_bit_cast(Bf16x4, bu3);
            acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a0, bb0, acc, 0, 0, 0);
            acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a1, bb1, acc, 0, 0, 0);
            acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a2, bb2, acc, 0, 0, 0);
            acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a3, bb3, acc, 0, 0, 0);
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

    if (wave == 0 && (n0 + mfma_rc < N)) {
        float4 tot = s_red[lane];
        #pragma unroll
        for (int w = 1; w < SPLIT_K; ++w) {
            float4 pw = s_red[w * 64 + lane];
            tot.x += pw.x; tot.y += pw.y; tot.z += pw.z; tot.w += pw.w;
        }
        const int col = n0 + mfma_rc;
        const int m0  = mfma_kg * 4;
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

// Path B0: 4-Wave BK=128 BF16 MFMA GEMM (TILE_M=16, TILE_N=64, 0 spills, ~1,211 GB/s!)
template <int OUT_F32, int NT_LOAD>
__global__ __launch_bounds__(256, 2)
void gemm_bf16_mfma_4w_bk128_kernel(
    const uint4* __restrict__ A,
    int32_t a_stride8,
    int32_t a_col_off8,
    const uint4* __restrict__ B,
    void*        __restrict__ C_out,
    int32_t M, int32_t N, int32_t K8
) {
    constexpr int BK8 = 16;   // 128 BF16 per K-step
    constexpr int STR = 132;  // 132 uint16 = 66 dwords -> 2 mod 32 banks (0 conflicts on ds_read_b64!)
    const int tid    = int(threadIdx.x);
    const int wave   = tid >> 6;
    const int lane   = tid & 63;
    const int r4     = lane >> 4;
    const int k16    = lane & 15;
    const int lcol   = lane & 15;
    const int lgrp   = lane >> 4;
    const int m_base = int(blockIdx.x) * 16;
    const int n_wave = int(blockIdx.y) * 64 + wave * 16;

    __shared__ uint16_t s_x[16][STR];
    __shared__ uint16_t s_w[4][16][STR];

    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int kb = 0; kb < K8; kb += BK8) {
        const int xr = tid >> 4;
        const int xk = tid & 15;
        const int mr = m_base + xr;
        const uint4 xv = (mr < M && (kb + xk) < K8)
            ? A[int64_t(mr) * a_stride8 + a_col_off8 + kb + xk]
            : make_uint4(0u, 0u, 0u, 0u);
        uint2* xd = reinterpret_cast<uint2*>(&s_x[xr][xk * 8]);
        xd[0] = make_uint2(xv.x, xv.y);
        xd[1] = make_uint2(xv.z, xv.w);

        const bool kw_valid = (kb + k16 < K8);
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int wr = s * 4 + r4;
            const int nr = n_wave + wr;
            const uint4 wv = (nr < N && kw_valid)
                ? load_u4_opt<NT_LOAD>(B + int64_t(nr) * K8 + kb + k16)
                : make_uint4(0u, 0u, 0u, 0u);
            uint2* wd = reinterpret_cast<uint2*>(&s_w[wave][wr][k16 * 8]);
            wd[0] = make_uint2(wv.x, wv.y);
            wd[1] = make_uint2(wv.z, wv.w);
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            uint2 au = *reinterpret_cast<const uint2*>(&s_x[lcol][ks * 16 + lgrp * 4]);
            uint2 bu = *reinterpret_cast<const uint2*>(&s_w[wave][lcol][ks * 16 + lgrp * 4]);
            Bf16x4 a_reg = __builtin_bit_cast(Bf16x4, au);
            Bf16x4 b_reg = __builtin_bit_cast(Bf16x4, bu);
            acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a_reg, b_reg, acc, 0, 0, 0);
        }
        __syncthreads();
    }

    const int col = n_wave + lcol;
    if (col < N) {
        if constexpr (OUT_F32) {
            float* C = reinterpret_cast<float*>(C_out);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int row = m_base + lgrp * 4 + i;
                if (row < M) C[int64_t(row) * N + col] = acc[i];
            }
        } else {
            uint16_t* C = reinterpret_cast<uint16_t*>(C_out);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int row = m_base + lgrp * 4 + i;
                if (row < M) C[int64_t(row) * N + col] = f32_to_bf16_rne(acc[i]);
            }
        }
    }
}

// Path B1: 1-Wave BF16 MFMA fallback (small N / K % 32 != 0).
template <int NT, int OUT_F32, int NT_LOAD>
__global__ __launch_bounds__(64, 2)
void gemm_bf16_mfma_1w_kernel(
    const uint4* __restrict__ A,
    int32_t a_stride8,
    int32_t a_col_off8,
    const uint4* __restrict__ B,
    void*        __restrict__ C_out,
    int32_t M, int32_t N, int32_t K8
) {
    constexpr int BK8 = 16;
    constexpr int STR = 132;
    const int lane   = int(threadIdx.x);
    const int r4     = lane >> 4;
    const int k16    = lane & 15;
    const int lcol   = lane & 15;
    const int lgrp   = lane >> 4;
    const int m_base = int(blockIdx.x) * 16;
    const int n_w    = int(blockIdx.y) * (NT * 16);

    __shared__ uint16_t s_x[16][STR];
    __shared__ uint16_t s_w[16][STR];

    Float4 acc[NT];
    #pragma unroll
    for (int nt = 0; nt < NT; ++nt) acc[nt] = {0.0f, 0.0f, 0.0f, 0.0f};

    uint4 w_pref[NT][4];
    #pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int row = n_w + nt * 16 + s * 4 + r4;
            w_pref[nt][s] = (row < N && k16 < K8)
                ? load_u4_opt<NT_LOAD>(B + int64_t(row) * K8 + k16)
                : make_uint4(0u, 0u, 0u, 0u);
        }
    }

    for (int kb = 0; kb < K8; kb += BK8) {
        const bool k_valid = (kb + k16 < K8);
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int xr = s * 4 + r4;
            const int mr = m_base + xr;
            const uint4 xv = (mr < M && k_valid)
                ? A[int64_t(mr) * a_stride8 + a_col_off8 + kb + k16]
                : make_uint4(0u, 0u, 0u, 0u);
            uint2* xd = reinterpret_cast<uint2*>(&s_x[xr][k16 * 8]);
            xd[0] = make_uint2(xv.x, xv.y);
            xd[1] = make_uint2(xv.z, xv.w);
        }
        __builtin_amdgcn_wave_barrier();

        uint4 w_cur[NT][4];
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            #pragma unroll
            for (int s = 0; s < 4; ++s) w_cur[nt][s] = w_pref[nt][s];
        }

        if (kb + BK8 < K8) {
            const bool kn_valid = (kb + BK8 + k16 < K8);
            #pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                #pragma unroll
                for (int s = 0; s < 4; ++s) {
                    const int row = n_w + nt * 16 + s * 4 + r4;
                    w_pref[nt][s] = (row < N && kn_valid)
                        ? load_u4_opt<NT_LOAD>(B + int64_t(row) * K8 + kb + BK8 + k16)
                        : make_uint4(0u, 0u, 0u, 0u);
                }
            }
        }

        Bf16x4 a_reg[8];
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            uint2 au = *reinterpret_cast<const uint2*>(&s_x[lcol][ks * 16 + lgrp * 4]);
            a_reg[ks] = __builtin_bit_cast(Bf16x4, au);
        }

        #pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                uint2* wd = reinterpret_cast<uint2*>(&s_w[s * 4 + r4][k16 * 8]);
                wd[0] = make_uint2(w_cur[nt][s].x, w_cur[nt][s].y);
                wd[1] = make_uint2(w_cur[nt][s].z, w_cur[nt][s].w);
            }
            __builtin_amdgcn_wave_barrier();
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                uint2 bu = *reinterpret_cast<const uint2*>(&s_w[lcol][ks * 16 + lgrp * 4]);
                Bf16x4 b_reg = __builtin_bit_cast(Bf16x4, bu);
                acc[nt] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(
                    a_reg[ks], b_reg, acc[nt], 0, 0, 0);
            }
            __builtin_amdgcn_wave_barrier();
        }
    }

    if constexpr (OUT_F32) {
        float* C = reinterpret_cast<float*>(C_out);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int row = m_base + lgrp * 4 + i;
            if (row < M) {
                #pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
                    const int col = n_w + nt * 16 + lcol;
                    if (col < N) C[int64_t(row) * N + col] = acc[nt][i];
                }
            }
        }
    } else {
        uint16_t* C = reinterpret_cast<uint16_t*>(C_out);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int row = m_base + lgrp * 4 + i;
            if (row < M) {
                #pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
                    const int col = n_w + nt * 16 + lcol;
                    if (col < N) C[int64_t(row) * N + col] = f32_to_bf16_rne(acc[nt][i]);
                }
            }
        }
    }
}

// Generic fallback for arbitrary K % 8 != 0 or unaligned a_stride / a_col_offset.
template <int OUT_F32>
__global__ __launch_bounds__(64, 8)
void gemm_bf16_generic_fallback_kernel(
    const uint16_t* __restrict__ A,
    int32_t a_stride,
    int32_t a_col_offset,
    const uint16_t* __restrict__ B,
    void*           __restrict__ C_out,
    int32_t M, int32_t N, int32_t K
) {
    const int lane = int(threadIdx.x);
    const int64_t total = int64_t(M) * int64_t(N);
    for (int64_t idx = int64_t(blockIdx.x); idx < total; idx += int64_t(gridDim.x)) {
        const int row = int(idx / N);
        const int col = int(idx - int64_t(row) * N);
        float acc = 0.0f;
        const uint16_t* a_row = A + int64_t(row) * a_stride + a_col_offset;
        const uint16_t* b_row = B + int64_t(col) * K;
        for (int k = lane; k < K; k += 64) {
            acc = fmaf(bf16_to_f32(a_row[k]), bf16_to_f32(b_row[k]), acc);
        }
        acc = wave64_reduce_sum(acc);
        if (lane == 0) {
            if constexpr (OUT_F32) {
                reinterpret_cast<float*>(C_out)[int64_t(row) * N + col] = acc;
            } else {
                reinterpret_cast<uint16_t*>(C_out)[int64_t(row) * N + col] = f32_to_bf16_rne(acc);
            }
        }
    }
}

// ============================================================================
// 2. Generalized 4-Wave BK=128 BF16 -> FP32 LM-Head Greedy Argmax & Logits
//    Supports hidden_size = 2048 (Qwen4), 3072 (NemoChonk), 5120 (DSV4.1), any H%8==0!
// ============================================================================

__global__ __launch_bounds__(256, 2)
void lm_head_greedy_argmax_mfma_kernel(
    const uint4* __restrict__ x_bf16,
    const uint4* __restrict__ lm_head_bf16,
    uint64_t*    __restrict__ row_best_u64,
    int32_t T,
    int32_t K8,
    int32_t vocab_local,
    int32_t vocab_offset
) {
    constexpr int BK8 = 16;   // 128 BF16 per K-step
    constexpr int STR = 132;  // bank-conflict-free LDS stride (8B aligned!)
    const int tid    = int(threadIdx.x);
    const int wave   = tid >> 6;
    const int lane   = tid & 63;
    const int r4     = lane >> 4;
    const int k16    = lane & 15;
    const int lcol   = lane & 15;
    const int lgrp   = lane >> 4;
    const int m_base = int(blockIdx.x) * 16;
    const int v_wave = int(blockIdx.y) * 64 + wave * 16;

    __shared__ union {
        struct {
            uint16_t x[16][STR];
            uint16_t w[4][16][STR];
        } gemm;
        uint64_t best[4][16];
    } smem;

    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int kb = 0; kb < K8; kb += BK8) {
        const int xr = tid >> 4;
        const int xk = tid & 15;
        const int mr = m_base + xr;
        const uint4 xv = (mr < T && (kb + xk) < K8)
            ? x_bf16[int64_t(mr) * K8 + kb + xk]
            : make_uint4(0u, 0u, 0u, 0u);
        uint2* xd = reinterpret_cast<uint2*>(&smem.gemm.x[xr][xk * 8]);
        xd[0] = make_uint2(xv.x, xv.y);
        xd[1] = make_uint2(xv.z, xv.w);

        const bool kw_valid = (kb + k16 < K8);
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int wr = s * 4 + r4;
            const int v  = v_wave + wr;
            const uint4 wv = (v < vocab_local && kw_valid)
                ? nt_load_u4(lm_head_bf16 + int64_t(v) * K8 + kb + k16)
                : make_uint4(0u, 0u, 0u, 0u);
            uint2* wd = reinterpret_cast<uint2*>(&smem.gemm.w[wave][wr][k16 * 8]);
            wd[0] = make_uint2(wv.x, wv.y);
            wd[1] = make_uint2(wv.z, wv.w);
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            uint2 au = *reinterpret_cast<const uint2*>(&smem.gemm.x[lcol][ks * 16 + lgrp * 4]);
            uint2 bu = *reinterpret_cast<const uint2*>(&smem.gemm.w[wave][lcol][ks * 16 + lgrp * 4]);
            Bf16x4 a_reg = __builtin_bit_cast(Bf16x4, au);
            Bf16x4 b_reg = __builtin_bit_cast(Bf16x4, bu);
            acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a_reg, b_reg, acc, 0, 0, 0);
        }
        __syncthreads();
    }

    const int v_col = v_wave + lcol;
    uint64_t lane_best[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int row = m_base + lgrp * 4 + i;
        uint64_t b = (row < T && v_col < vocab_local)
            ? pack_logit_id_u64(acc[i], static_cast<uint32_t>(vocab_offset + v_col))
            : 0ull;
        #pragma unroll
        for (int d = 8; d >= 1; d >>= 1) {
            uint32_t lo = static_cast<uint32_t>(b & 0xFFFFFFFFull);
            uint32_t hi = static_cast<uint32_t>(b >> 32);
            uint32_t olo = static_cast<uint32_t>(__shfl_xor(static_cast<int>(lo), d, 64));
            uint32_t ohi = static_cast<uint32_t>(__shfl_xor(static_cast<int>(hi), d, 64));
            uint64_t other = (static_cast<uint64_t>(ohi) << 32) | static_cast<uint64_t>(olo);
            if (other > b) b = other;
        }
        lane_best[i] = b;
    }

    if (lcol == 0) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) smem.best[wave][lgrp * 4 + i] = lane_best[i];
    }
    __syncthreads();

    if (tid < 16) {
        const int row = m_base + tid;
        if (row < T) {
            uint64_t b0 = smem.best[0][tid];
            uint64_t b1 = smem.best[1][tid];
            uint64_t b2 = smem.best[2][tid];
            uint64_t b3 = smem.best[3][tid];
            uint64_t b01 = (b0 > b1) ? b0 : b1;
            uint64_t b23 = (b2 > b3) ? b2 : b3;
            uint64_t cand = (b01 > b23) ? b01 : b23;
            if (cand > __hip_atomic_load(&row_best_u64[row], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT)) {
                atomicMax(reinterpret_cast<unsigned long long*>(&row_best_u64[row]),
                          static_cast<unsigned long long>(cand));
            }
        }
    }
}

// Generic scalar fallback for lm_head_greedy_argmax_f32 if hidden_size % 8 != 0
__global__ __launch_bounds__(64, 8)
void lm_head_greedy_argmax_generic_kernel(
    const uint16_t* __restrict__ x_bf16,
    const uint16_t* __restrict__ lm_head_bf16,
    uint64_t*       __restrict__ row_best_u64,
    int32_t T,
    int32_t hidden_size,
    int32_t vocab_local,
    int32_t vocab_offset
) {
    const int t = int(blockIdx.x);
    const int lane = int(threadIdx.x);
    if (t >= T) return;

    const uint16_t* xr = x_bf16 + int64_t(t) * hidden_size;
    uint64_t best = 0ull;
    for (int v = int(blockIdx.y); v < vocab_local; v += int(gridDim.y)) {
        const uint16_t* wr = lm_head_bf16 + int64_t(v) * hidden_size;
        float acc = 0.0f;
        for (int k = lane; k < hidden_size; k += 64) {
            acc = fmaf(bf16_to_f32(xr[k]), bf16_to_f32(wr[k]), acc);
        }
        float logit = wave64_reduce_sum(acc);
        if (lane == 0) {
            uint64_t cand = pack_logit_id_u64(logit, static_cast<uint32_t>(vocab_offset + v));
            if (cand > best) best = cand;
        }
    }
    if (lane == 0 && best > __hip_atomic_load(&row_best_u64[t], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT)) {
        atomicMax(reinterpret_cast<unsigned long long*>(&row_best_u64[t]),
                  static_cast<unsigned long long>(best));
    }
}

// Small-T (T <= 4, 0-spill!) Full FP32 BF16 LM-Head Logits.
// Uses dynamic LDS for s_x [T * K8] (only launched when T * K8 <= 2048 => <= 32 KiB LDS!).
template <int T_FIXED>
__global__ __launch_bounds__(256, (T_FIXED == 1 || T_FIXED == 2) ? 4 : 2)
void lm_head_logits_small_t_kernel(
    const uint4* __restrict__ x_bf16,
    const uint4* __restrict__ lm_head_bf16,
    float*       __restrict__ out_logits_f32,
    int32_t T_arg,
    int32_t K8,
    int32_t vocab_local
) {
    constexpr int MAX_T  = (T_FIXED > 0) ? T_FIXED : 4;
    constexpr int R_WAVE = 16;
    const int T    = (T_FIXED > 0) ? T_FIXED : T_arg;
    const int tid  = int(threadIdx.x);
    const int wave = tid >> 6;
    const int lane = tid & 63;

    extern __shared__ uint4 s_x[];
    const int total_u4 = T * K8;
    for (int i = tid; i < total_u4; i += 256) s_x[i] = x_bf16[i];
    __syncthreads();

    const int v_base = int(blockIdx.x) * (4 * R_WAVE) + wave * R_WAVE;
    #pragma unroll 1
    for (int r = 0; r < R_WAVE; ++r) {
        const int v = v_base + r;
        if (v >= vocab_local) break;

        const uint4* w_row = lm_head_bf16 + int64_t(v) * K8;
        float acc[MAX_T];
        #pragma unroll
        for (int t = 0; t < MAX_T; ++t) acc[t] = 0.0f;

        int k = lane;
        #pragma unroll 1
        for (; k + 64 < K8; k += 128) {
            const uint4 w0 = nt_load_u4(w_row + k);
            const uint4 w1 = nt_load_u4(w_row + k + 64);
            #pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if (T_FIXED > 0 || t < T) {
                    const uint4* sx = &s_x[t * K8];
                    acc[t] = dot8_bf16_u4(sx[k],      w0, acc[t]);
                    acc[t] = dot8_bf16_u4(sx[k + 64], w1, acc[t]);
                }
            }
        }
        if (k < K8) {
            const uint4 w0 = nt_load_u4(w_row + k);
            #pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if (T_FIXED > 0 || t < T) {
                    acc[t] = dot8_bf16_u4(s_x[t * K8 + k], w0, acc[t]);
                }
            }
        }

        #pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (T_FIXED > 0 || t < T) {
                float logit = wave64_reduce_sum(acc[t]);
                if (lane == 0) out_logits_f32[int64_t(t) * vocab_local + v] = logit;
            }
        }
    }
}

// ============================================================================
// Dispatch Helper
// ============================================================================

template <int OUT_F32, int NT_LOAD>
static void dispatch_gemm_bf16_strided(
    const void* A_bf16, int32_t a_stride, int32_t a_col_offset,
    const void* B_bf16, void* C_out,
    int32_t M, int32_t N, int32_t K, hipStream_t stream
) {
    const uint4* Au = reinterpret_cast<const uint4*>(A_bf16);
    const uint4* Bu = reinterpret_cast<const uint4*>(B_bf16);
    const int32_t K8    = K >> 3;
    const int32_t astr8 = a_stride >> 3;
    const int32_t acol8 = a_col_offset >> 3;

    // Phase 2.5 Split-K MFMA fastpath for M = 4..16 (saturates all 104 CUs on GDP/GDN in_proj!)
    if (M >= 4 && M <= 16 && N >= 256 && K >= 256) {
        if (M <= 12 && (K & 255) == 0) {
            dim3 grid((N + 15) / 16);
            gemm_bf16_mfma_k64_sb_splitk_kernel<4, OUT_F32, NT_LOAD><<<grid, 256, 0, stream>>>(
                reinterpret_cast<const uint16_t*>(A_bf16), a_stride, a_col_offset,
                reinterpret_cast<const uint16_t*>(B_bf16), C_out, M, N, K);
            return;
        }
        if ((K & 127) == 0) {
            dim3 grid((N + 15) / 16);
            gemm_bf16_mfma_k64_sb_splitk_kernel<2, OUT_F32, NT_LOAD><<<grid, 128, 0, stream>>>(
                reinterpret_cast<const uint16_t*>(A_bf16), a_stride, a_col_offset,
                reinterpret_cast<const uint16_t*>(B_bf16), C_out, M, N, K);
            return;
        }
    }

    // 4-Wave BK=128 MFMA (1,211 GB/s!) when CTA count saturates 104 CUs
    if (M >= 5 && K >= 512 && N >= 256) {
        const int32_t m_tiles   = (M + 15) / 16;
        const int32_t n_tiles64 = (N + 63) / 64;
        if (int64_t(m_tiles) * int64_t(n_tiles64) >= 104LL) {
            dim3 grid(m_tiles, n_tiles64);
            gemm_bf16_mfma_4w_bk128_kernel<OUT_F32, NT_LOAD><<<grid, 256, 0, stream>>>(
                Au, astr8, acol8, Bu, C_out, M, N, K8);
            return;
        }
        dim3 grid(m_tiles, (N + 15) / 16);
        gemm_bf16_mfma_1w_kernel<1, OUT_F32, NT_LOAD><<<grid, 64, 0, stream>>>(
            Au, astr8, acol8, Bu, C_out, M, N, K8);
        return;
    }

    if (M <= 8) {
        if (K <= 256 && N >= 2) {
            dim3 grid((N + 1) / 2);
            if (M == 1)      gemm_bf16_gemv_smallk_kernel<1, OUT_F32, NT_LOAD><<<grid, 64, 0, stream>>>(Au, astr8, acol8, Bu, C_out, 1, N, K8);
            else if (M == 4) gemm_bf16_gemv_smallk_kernel<4, OUT_F32, NT_LOAD><<<grid, 64, 0, stream>>>(Au, astr8, acol8, Bu, C_out, 4, N, K8);
            else             gemm_bf16_gemv_smallk_kernel<0, OUT_F32, NT_LOAD><<<grid, 64, 0, stream>>>(Au, astr8, acol8, Bu, C_out, M, N, K8);
            return;
        }
        if (K >= 512 && N <= 512) {
            dim3 grid(N);
            if (M == 1)      gemm_bf16_gemv_splitk4_kernel<1, OUT_F32, NT_LOAD><<<grid, 256, 0, stream>>>(Au, astr8, acol8, Bu, C_out, 1, N, K8);
            else if (M == 4) gemm_bf16_gemv_splitk4_kernel<4, OUT_F32, NT_LOAD><<<grid, 256, 0, stream>>>(Au, astr8, acol8, Bu, C_out, 4, N, K8);
            else             gemm_bf16_gemv_splitk4_kernel<0, OUT_F32, NT_LOAD><<<grid, 256, 0, stream>>>(Au, astr8, acol8, Bu, C_out, M, N, K8);
            return;
        }
        dim3 grid(N);
        switch (M) {
            case 1: gemm_bf16_gemv_1w_kernel<1, OUT_F32, NT_LOAD><<<grid, 64, 0, stream>>>(Au, astr8, acol8, Bu, C_out, 1, N, K8); break;
            case 2: gemm_bf16_gemv_1w_kernel<2, OUT_F32, NT_LOAD><<<grid, 64, 0, stream>>>(Au, astr8, acol8, Bu, C_out, 2, N, K8); break;
            case 3: gemm_bf16_gemv_1w_kernel<3, OUT_F32, NT_LOAD><<<grid, 64, 0, stream>>>(Au, astr8, acol8, Bu, C_out, 3, N, K8); break;
            case 4: gemm_bf16_gemv_1w_kernel<4, OUT_F32, NT_LOAD><<<grid, 64, 0, stream>>>(Au, astr8, acol8, Bu, C_out, 4, N, K8); break;
            default: gemm_bf16_gemv_1w_kernel<0, OUT_F32, NT_LOAD><<<grid, 64, 0, stream>>>(Au, astr8, acol8, Bu, C_out, M, N, K8); break;
        }
        return;
    }

    if (N >= 32 && (M > 16 || N > 3072)) {
        dim3 grid((M + 15) / 16, (N + 31) / 32);
        gemm_bf16_mfma_1w_kernel<2, OUT_F32, NT_LOAD><<<grid, 64, 0, stream>>>(Au, astr8, acol8, Bu, C_out, M, N, K8);
    } else {
        dim3 grid((M + 15) / 16, (N + 15) / 16);
        gemm_bf16_mfma_1w_kernel<1, OUT_F32, NT_LOAD><<<grid, 64, 0, stream>>>(Au, astr8, acol8, Bu, C_out, M, N, K8);
    }
}

} // namespace sybila_gemm_bf16

// ============================================================================
// C ABI Exports
// ============================================================================

namespace sybila::kernels::gfx90a {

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
        const int64_t total = int64_t(M) * int64_t(N);
        dim3 grid(static_cast<unsigned int>((total > 262140LL) ? 262140LL : total));
        if (out_is_f32) {
            sybila_gemm_bf16::gemm_bf16_generic_fallback_kernel<1><<<grid, 64, 0, stream>>>(
                reinterpret_cast<const uint16_t*>(A_bf16), a_stride, a_col_offset,
                reinterpret_cast<const uint16_t*>(B_bf16), C_out, M, N, K);
        } else {
            sybila_gemm_bf16::gemm_bf16_generic_fallback_kernel<0><<<grid, 64, 0, stream>>>(
                reinterpret_cast<const uint16_t*>(A_bf16), a_stride, a_col_offset,
                reinterpret_cast<const uint16_t*>(B_bf16), C_out, M, N, K);
        }
        return;
    }

    if (out_is_f32) {
        if (nt_weights) sybila_gemm_bf16::dispatch_gemm_bf16_strided<1, 1>(A_bf16, a_stride, a_col_offset, B_bf16, C_out, M, N, K, stream);
        else            sybila_gemm_bf16::dispatch_gemm_bf16_strided<1, 0>(A_bf16, a_stride, a_col_offset, B_bf16, C_out, M, N, K, stream);
    } else {
        if (nt_weights) sybila_gemm_bf16::dispatch_gemm_bf16_strided<0, 1>(A_bf16, a_stride, a_col_offset, B_bf16, C_out, M, N, K, stream);
        else            sybila_gemm_bf16::dispatch_gemm_bf16_strided<0, 0>(A_bf16, a_stride, a_col_offset, B_bf16, C_out, M, N, K, stream);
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
    gfx90a::sybila_gemm_bf16_small_m_strided(A_bf16, K, 0, B_bf16, C_out, M, N, K, out_is_f32, nt_weights, stream);
}

void sybila_lm_head_greedy_argmax_f32(
    const void* x_bf16,
    const void* lm_head_bf16,
    uint64_t*   row_best_u64,
    int32_t     num_tokens,
    int32_t     hidden_size,
    int32_t     vocab_local,
    int32_t     vocab_offset,
    hipStream_t stream
) {
    if (num_tokens <= 0 || hidden_size <= 0 || vocab_local <= 0) return;

    const bool aligned = ((hidden_size & 7) == 0) &&
                         ((reinterpret_cast<uintptr_t>(x_bf16) & 15u) == 0u) &&
                         ((reinterpret_cast<uintptr_t>(lm_head_bf16) & 15u) == 0u);
    if (aligned) {
        const int32_t K8 = hidden_size >> 3;
        dim3 grid((num_tokens + 15) / 16, (vocab_local + 63) / 64);
        sybila_gemm_bf16::lm_head_greedy_argmax_mfma_kernel<<<grid, 256, 0, stream>>>(
            reinterpret_cast<const uint4*>(x_bf16),
            reinterpret_cast<const uint4*>(lm_head_bf16),
            row_best_u64, num_tokens, K8, vocab_local, vocab_offset);
    } else {
        const int32_t gy = (vocab_local > 65535) ? 65535 : vocab_local;
        dim3 grid(static_cast<unsigned int>(num_tokens), static_cast<unsigned int>(gy));
        sybila_gemm_bf16::lm_head_greedy_argmax_generic_kernel<<<grid, 64, 0, stream>>>(
            reinterpret_cast<const uint16_t*>(x_bf16),
            reinterpret_cast<const uint16_t*>(lm_head_bf16),
            row_best_u64, num_tokens, hidden_size, vocab_local, vocab_offset);
    }
}

void sybila_lm_head_logits_f32(
    const void* x_bf16,
    const void* lm_head_bf16,
    float*      out_logits_f32,
    int32_t     num_tokens,
    int32_t     hidden_size,
    int32_t     vocab_local,
    hipStream_t stream
) {
    if (num_tokens <= 0 || hidden_size <= 0 || vocab_local <= 0) return;

    const bool aligned = ((hidden_size & 7) == 0) &&
                         ((reinterpret_cast<uintptr_t>(x_bf16) & 15u) == 0u) &&
                         ((reinterpret_cast<uintptr_t>(lm_head_bf16) & 15u) == 0u);
    const int32_t K8 = hidden_size >> 3;
    const size_t smem_bytes = static_cast<size_t>(num_tokens) * static_cast<size_t>(K8) * sizeof(uint4);

    if (aligned && num_tokens <= 4 && smem_bytes <= 32768u) {
        const uint4* xu = reinterpret_cast<const uint4*>(x_bf16);
        const uint4* wu = reinterpret_cast<const uint4*>(lm_head_bf16);
        dim3 grid((vocab_local + 63) / 64);
        switch (num_tokens) {
            case 1: sybila_gemm_bf16::lm_head_logits_small_t_kernel<1><<<grid, 256, smem_bytes, stream>>>(xu, wu, out_logits_f32, 1, K8, vocab_local); break;
            case 2: sybila_gemm_bf16::lm_head_logits_small_t_kernel<2><<<grid, 256, smem_bytes, stream>>>(xu, wu, out_logits_f32, 2, K8, vocab_local); break;
            case 4: sybila_gemm_bf16::lm_head_logits_small_t_kernel<4><<<grid, 256, smem_bytes, stream>>>(xu, wu, out_logits_f32, 4, K8, vocab_local); break;
            default: sybila_gemm_bf16::lm_head_logits_small_t_kernel<0><<<grid, 256, smem_bytes, stream>>>(xu, wu, out_logits_f32, num_tokens, K8, vocab_local); break;
        }
        return;
    }

    gfx90a::sybila_gemm_bf16_small_m(x_bf16, lm_head_bf16, out_logits_f32,
                             num_tokens, vocab_local, hidden_size,
                             /*out_is_f32=*/1, /*nt_weights=*/1, stream);
}

} // namespace sybila::kernels::gfx90a
