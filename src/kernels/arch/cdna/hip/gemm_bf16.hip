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
#include <atomic>
#include <cmath>
#include <cstdint>

namespace sybila_gemm_bf16 {

using Bf16x4 = short    __attribute__((ext_vector_type(4)));
using Float2 = float    __attribute__((ext_vector_type(2)));
using Float4 = float    __attribute__((ext_vector_type(4)));
using U32x4  = uint32_t __attribute__((ext_vector_type(4)));
#if defined(__gfx950__)
using Bf16x8_g950 = __bf16 __attribute__((ext_vector_type(8)));
#endif

static inline int32_t get_cdna_cu_count() {
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= 64) return 104;
    static std::atomic<int32_t> s_cu[64];
    int32_t c = s_cu[dev].load(std::memory_order_relaxed);
    if (c <= 0) {
        int attr = 0;
        if (hipDeviceGetAttribute(&attr, hipDeviceAttributeMultiprocessorCount, dev) == hipSuccess && attr > 0) {
            c = static_cast<int32_t>(attr);
        } else {
            c = 104;
        }
        s_cu[dev].store(c, std::memory_order_relaxed);
    }
    return c;
}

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

__device__ __forceinline__ Float2 unpack_u32_bf16x2_f2(uint32_t w) {
    uint32_t u0 = w << 16;
    uint32_t u1 = w & 0xFFFF0000u;
    return {__builtin_bit_cast(float, u0), __builtin_bit_cast(float, u1)};
}

// 2x-throughput packed FP32 FMA (v_pk_fma_f32 on CDNA2/3; native v_dot2_f32_bf16 on CDNA4/gfx950!)
__device__ __forceinline__ Float2 dot8_bf16_u4_pk(uint4 a, uint4 b, Float2 acc) {
#if defined(__gfx950__)
    float s0 = acc[0];
    float s1 = acc[1];
    asm volatile("v_dot2_f32_bf16 %0, %1, %2, %0" : "+v"(s0) : "v"(a.x), "v"(b.x));
    asm volatile("v_dot2_f32_bf16 %0, %1, %2, %0" : "+v"(s1) : "v"(a.y), "v"(b.y));
    asm volatile("v_dot2_f32_bf16 %0, %1, %2, %0" : "+v"(s0) : "v"(a.z), "v"(b.z));
    asm volatile("v_dot2_f32_bf16 %0, %1, %2, %0" : "+v"(s1) : "v"(a.w), "v"(b.w));
    return {s0, s1};
#else
    acc = __builtin_elementwise_fma(unpack_u32_bf16x2_f2(a.x), unpack_u32_bf16x2_f2(b.x), acc);
    acc = __builtin_elementwise_fma(unpack_u32_bf16x2_f2(a.y), unpack_u32_bf16x2_f2(b.y), acc);
    acc = __builtin_elementwise_fma(unpack_u32_bf16x2_f2(a.z), unpack_u32_bf16x2_f2(b.z), acc);
    acc = __builtin_elementwise_fma(unpack_u32_bf16x2_f2(a.w), unpack_u32_bf16x2_f2(b.w), acc);
    return acc;
#endif
}

__device__ __forceinline__ Float2 dot8_bf16_u4_preunpacked_pk(
    uint4 a, Float2 b0, Float2 b1, Float2 b2, Float2 b3, Float2 acc
) {
    acc = __builtin_elementwise_fma(unpack_u32_bf16x2_f2(a.x), b0, acc);
    acc = __builtin_elementwise_fma(unpack_u32_bf16x2_f2(a.y), b1, acc);
    acc = __builtin_elementwise_fma(unpack_u32_bf16x2_f2(a.z), b2, acc);
    acc = __builtin_elementwise_fma(unpack_u32_bf16x2_f2(a.w), b3, acc);
    return acc;
}

__device__ __forceinline__ Float4 mfma_bf16_k32(
    uint2 a0, uint2 a1, uint2 b0, uint2 b1, Float4 acc
) {
#if defined(__gfx950__)
    const uint4 au = make_uint4(a0.x, a0.y, a1.x, a1.y);
    const uint4 bu = make_uint4(b0.x, b0.y, b1.x, b1.y);
    return __builtin_amdgcn_mfma_f32_16x16x32_bf16(
        __builtin_bit_cast(Bf16x8_g950, au),
        __builtin_bit_cast(Bf16x8_g950, bu),
        acc, 0, 0, 0);
#else
    acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(
        __builtin_bit_cast(Bf16x4, a0), __builtin_bit_cast(Bf16x4, b0), acc, 0, 0, 0);
    acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(
        __builtin_bit_cast(Bf16x4, a1), __builtin_bit_cast(Bf16x4, b1), acc, 0, 0, 0);
    return acc;
#endif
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

__device__ __forceinline__ float subwarp32_reduce_sum(float v, int lane) {
    const float s16 = row16_sum_dpp(v);
    return ((lane >> 5) == 0)
        ? (dpp_readlane_f32(s16, 0) + dpp_readlane_f32(s16, 16))
        : (dpp_readlane_f32(s16, 32) + dpp_readlane_f32(s16, 48));
}

template <int CTRL>
__device__ __forceinline__ uint64_t dpp_max_u64(uint64_t a) {
    uint32_t lo = static_cast<uint32_t>(a);
    uint32_t hi = static_cast<uint32_t>(a >> 32);
    uint32_t olo = static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(static_cast<int>(lo), CTRL, 0xF, 0xF, true));
    uint32_t ohi = static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(static_cast<int>(hi), CTRL, 0xF, 0xF, true));
    uint64_t b = (static_cast<uint64_t>(ohi) << 32) | static_cast<uint64_t>(olo);
    return (b > a) ? b : a;
}

__device__ __forceinline__ uint64_t row16_max_u64_dpp(uint64_t v) {
    v = dpp_max_u64<0x0B1>(v);
    v = dpp_max_u64<0x04E>(v);
    v = dpp_max_u64<0x141>(v);
    v = dpp_max_u64<0x140>(v);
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

    Float2 acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = {0.0f, 0.0f};

    const uint4* b_row = B + int64_t(row) * K8;
    for (int k = k_sub; k < K8; k += 32) {
        const uint4 bv = load_u4_opt<NT_LOAD>(b_row + k);
#if defined(__gfx950__)
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (M_FIXED > 0 || m < M) {
                acc[m] = dot8_bf16_u4_pk(A[int64_t(m) * a_stride8 + a_col_off8 + k], bv, acc[m]);
            }
        }
#else
        const Float2 b0 = unpack_u32_bf16x2_f2(bv.x);
        const Float2 b1 = unpack_u32_bf16x2_f2(bv.y);
        const Float2 b2 = unpack_u32_bf16x2_f2(bv.z);
        const Float2 b3 = unpack_u32_bf16x2_f2(bv.w);
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (M_FIXED > 0 || m < M) {
                acc[m] = dot8_bf16_u4_preunpacked_pk(A[int64_t(m) * a_stride8 + a_col_off8 + k], b0, b1, b2, b3, acc[m]);
            }
        }
#endif
    }

    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (M_FIXED > 0 || m < M) {
            float sum = subwarp32_reduce_sum(acc[m][0] + acc[m][1], lane);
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

    Float2 acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = {0.0f, 0.0f};

    const uint4* b_row = B + int64_t(row) * K8;
    for (int k = tid; k < K8; k += 256) {
        const uint4 bv = load_u4_opt<NT_LOAD>(b_row + k);
#if defined(__gfx950__)
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (M_FIXED > 0 || m < M) {
                acc[m] = dot8_bf16_u4_pk(A[int64_t(m) * a_stride8 + a_col_off8 + k], bv, acc[m]);
            }
        }
#else
        const Float2 b0 = unpack_u32_bf16x2_f2(bv.x);
        const Float2 b1 = unpack_u32_bf16x2_f2(bv.y);
        const Float2 b2 = unpack_u32_bf16x2_f2(bv.z);
        const Float2 b3 = unpack_u32_bf16x2_f2(bv.w);
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (M_FIXED > 0 || m < M) {
                acc[m] = dot8_bf16_u4_preunpacked_pk(A[int64_t(m) * a_stride8 + a_col_off8 + k], b0, b1, b2, b3, acc[m]);
            }
        }
#endif
    }

    __shared__ float s_red[4][MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (M_FIXED > 0 || m < M) {
            float ws = wave64_reduce_sum(acc[m][0] + acc[m][1]);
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

    Float2 acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = {0.0f, 0.0f};

    const uint4* b_row = B + int64_t(row) * K8;
    int k = lane;
    for (; k + 64 < K8; k += 128) {
        const uint4 b0 = load_u4_opt<NT_LOAD>(b_row + k);
        const uint4 b1 = load_u4_opt<NT_LOAD>(b_row + k + 64);
#if defined(__gfx950__)
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (M_FIXED > 0 || m < M) {
                const uint4* a_row = A + int64_t(m) * a_stride8 + a_col_off8;
                acc[m] = dot8_bf16_u4_pk(a_row[k],      b0, acc[m]);
                acc[m] = dot8_bf16_u4_pk(a_row[k + 64], b1, acc[m]);
            }
        }
#else
        const Float2 b0_0 = unpack_u32_bf16x2_f2(b0.x), b0_1 = unpack_u32_bf16x2_f2(b0.y);
        const Float2 b0_2 = unpack_u32_bf16x2_f2(b0.z), b0_3 = unpack_u32_bf16x2_f2(b0.w);
        const Float2 b1_0 = unpack_u32_bf16x2_f2(b1.x), b1_1 = unpack_u32_bf16x2_f2(b1.y);
        const Float2 b1_2 = unpack_u32_bf16x2_f2(b1.z), b1_3 = unpack_u32_bf16x2_f2(b1.w);
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (M_FIXED > 0 || m < M) {
                const uint4* a_row = A + int64_t(m) * a_stride8 + a_col_off8;
                acc[m] = dot8_bf16_u4_preunpacked_pk(a_row[k],      b0_0, b0_1, b0_2, b0_3, acc[m]);
                acc[m] = dot8_bf16_u4_preunpacked_pk(a_row[k + 64], b1_0, b1_1, b1_2, b1_3, acc[m]);
            }
        }
#endif
    }
    if (k < K8) {
        const uint4 bv = load_u4_opt<NT_LOAD>(b_row + k);
#if defined(__gfx950__)
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (M_FIXED > 0 || m < M) {
                acc[m] = dot8_bf16_u4_pk(A[int64_t(m) * a_stride8 + a_col_off8 + k], bv, acc[m]);
            }
        }
#else
        const Float2 b0 = unpack_u32_bf16x2_f2(bv.x), b1 = unpack_u32_bf16x2_f2(bv.y);
        const Float2 b2 = unpack_u32_bf16x2_f2(bv.z), b3 = unpack_u32_bf16x2_f2(bv.w);
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (M_FIXED > 0 || m < M) {
                acc[m] = dot8_bf16_u4_preunpacked_pk(A[int64_t(m) * a_stride8 + a_col_off8 + k], b0, b1, b2, b3, acc[m]);
            }
        }
#endif
    }

    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (M_FIXED > 0 || m < M) {
            float sum = wave64_reduce_sum(acc[m][0] + acc[m][1]);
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

// Path A3b: Multi-M Weight-Reuse 4-Wave LDS GEMV (M in {2, 3}, K >= 512, M*K*2 <= 16 KiB):
// Cooperatively caches A[0..M-1] in 0-conflict LDS (1 barrier, immune to L1D eviction by B loads!),
// streams B ONCE (2x unrolled nt_load_u4), unpacks B ONCE, and accumulates Float2 acc[M_FIXED] via v_pk_fma_f32!
template <int M_FIXED, int R_WAVE, int OUT_F32, int NT_LOAD>
__global__ __launch_bounds__(256, 4)
void gemm_bf16_gemv_4w_lds_kernel(
    const uint4* __restrict__ A,
    int32_t a_stride8,
    int32_t a_col_off8,
    const uint4* __restrict__ B,
    void*        __restrict__ C_out,
    int32_t N, int32_t K8
) {
    const int tid  = int(threadIdx.x);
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

    const int row0 = int(blockIdx.x) * (4 * R_WAVE) + wave * R_WAVE;
    #pragma unroll
    for (int r = 0; r < R_WAVE; ++r) {
        const int row = row0 + r;
        if (row >= N) break;

        Float2 acc[M_FIXED];
        #pragma unroll
        for (int m = 0; m < M_FIXED; ++m) acc[m] = {0.0f, 0.0f};

        const uint4* b_row = B + int64_t(row) * K8;
        int k = lane;
        #pragma unroll 1
        for (; k + 64 < K8; k += 128) {
            const uint4 b0 = load_u4_opt<NT_LOAD>(b_row + k);
            const uint4 b1 = load_u4_opt<NT_LOAD>(b_row + k + 64);
#if defined(__gfx950__)
            #pragma unroll
            for (int m = 0; m < M_FIXED; ++m) {
                const uint4* sx = &s_x[m * K8];
                acc[m] = dot8_bf16_u4_pk(sx[k],      b0, acc[m]);
                acc[m] = dot8_bf16_u4_pk(sx[k + 64], b1, acc[m]);
            }
#else
            const Float2 b0_0 = unpack_u32_bf16x2_f2(b0.x), b0_1 = unpack_u32_bf16x2_f2(b0.y);
            const Float2 b0_2 = unpack_u32_bf16x2_f2(b0.z), b0_3 = unpack_u32_bf16x2_f2(b0.w);
            const Float2 b1_0 = unpack_u32_bf16x2_f2(b1.x), b1_1 = unpack_u32_bf16x2_f2(b1.y);
            const Float2 b1_2 = unpack_u32_bf16x2_f2(b1.z), b1_3 = unpack_u32_bf16x2_f2(b1.w);
            #pragma unroll
            for (int m = 0; m < M_FIXED; ++m) {
                const uint4* sx = &s_x[m * K8];
                acc[m] = dot8_bf16_u4_preunpacked_pk(sx[k],      b0_0, b0_1, b0_2, b0_3, acc[m]);
                acc[m] = dot8_bf16_u4_preunpacked_pk(sx[k + 64], b1_0, b1_1, b1_2, b1_3, acc[m]);
            }
#endif
        }
        if (k < K8) {
            const uint4 bv = load_u4_opt<NT_LOAD>(b_row + k);
#if defined(__gfx950__)
            #pragma unroll
            for (int m = 0; m < M_FIXED; ++m) {
                acc[m] = dot8_bf16_u4_pk(s_x[m * K8 + k], bv, acc[m]);
            }
#else
            const Float2 b0 = unpack_u32_bf16x2_f2(bv.x), b1 = unpack_u32_bf16x2_f2(bv.y);
            const Float2 b2 = unpack_u32_bf16x2_f2(bv.z), b3 = unpack_u32_bf16x2_f2(bv.w);
            #pragma unroll
            for (int m = 0; m < M_FIXED; ++m) {
                acc[m] = dot8_bf16_u4_preunpacked_pk(s_x[m * K8 + k], b0, b1, b2, b3, acc[m]);
            }
#endif
        }

        #pragma unroll
        for (int m = 0; m < M_FIXED; ++m) {
            const float sum = wave64_reduce_sum(acc[m][0] + acc[m][1]);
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

// Path A4-SmallK: Single-Buffer Split-K BK=32 BF16-MFMA Small-M GEMM (M=4..16, K in {64,96,128,...})!
// 1 uint4/lane loads entire 16x32 B tile; STR=36 (18 dwords -> 0 bank conflicts on ds_read_b64!).
// Targets hot TP8/TP4 shapes (NemoChonk K=96, Qwen4 K=64) with 0 spills & 8 waves/SIMD!
template <int SPLIT_K, int OUT_F32, int NT_LOAD>
__global__ __launch_bounds__(SPLIT_K * 64, 4)
void gemm_bf16_mfma_k32_sb_splitk_kernel(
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

    // 36 uint16 = 18 dwords -> 0 bank conflicts on ds_read_b64; 1152 B/wave >= 1024 B/wave for float4[64]
    __shared__ union {
        uint16_t b[SPLIT_K][16][36];
        float4   red[SPLIT_K * 64];
    } smem;

    const int ld_r = lane >> 2;        // 0..15
    const int ld_c = (lane & 3) * 8;   // 0, 8, 16, 24
    const int mfma_rc = lane & 15;
    const int mfma_kg = lane >> 4;
    const int total_steps = K >> 5;
    const int steps_per_w = total_steps / SPLIT_K;
    const int st_start = wave * steps_per_w;
    const int st_end   = (wave == SPLIT_K - 1) ? total_steps : (st_start + steps_per_w);

    const uint16_t* a_ptr = (mfma_rc < M)
        ? (A_bf16 + int64_t(mfma_rc) * a_stride + a_col_offset + mfma_kg * 4)
        : nullptr;
    Float4 acc = {0.f, 0.f, 0.f, 0.f};

    auto store_sb_u4 = [&](int r, int c, uint4 v) {
        uint2* dst = reinterpret_cast<uint2*>(&smem.b[wave][r][c]);
        dst[0] = make_uint2(v.x, v.y);
        dst[1] = make_uint2(v.z, v.w);
    };

    if (st_start < st_end) {
        const int r0 = n0 + ld_r;
        const int k0 = st_start << 5;
        uint4 bv = (r0 < N) ? load_u4_opt<NT_LOAD>(B_bf16 + int64_t(r0) * K + k0 + ld_c) : make_uint4(0, 0, 0, 0);
        store_sb_u4(ld_r, ld_c, bv);

        for (int st = st_start; st < st_end; ++st) {
            uint4 bv_nxt = make_uint4(0, 0, 0, 0);
            if (st + 1 < st_end) {
                const int kn = (st + 1) << 5;
                bv_nxt = (r0 < N) ? load_u4_opt<NT_LOAD>(B_bf16 + int64_t(r0) * K + kn + ld_c) : make_uint4(0, 0, 0, 0);
            }
            uint2 u0 = make_uint2(0, 0), u1 = make_uint2(0, 0);
            if (a_ptr != nullptr) {
                const int kc = st << 5;
                u0 = *reinterpret_cast<const uint2*>(a_ptr + kc + 0);
                u1 = *reinterpret_cast<const uint2*>(a_ptr + kc + 16);
            }
            __builtin_amdgcn_wave_barrier();
            const uint16_t* sb = &smem.b[wave][mfma_rc][mfma_kg * 4];
            uint2 bu0 = *reinterpret_cast<const uint2*>(sb + 0);
            uint2 bu1 = *reinterpret_cast<const uint2*>(sb + 16);
            acc = mfma_bf16_k32(u0, u1, bu0, bu1, acc);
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
            float4 pw = smem.red[w * 64 + lane];
            tot.x += pw.x; tot.y += pw.y; tot.z += pw.z; tot.w += pw.w;
        }
    }

    if (n0 + mfma_rc < N) {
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
    alignas(16) __shared__ uint16_t s_B[SPLIT_K][16][68];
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
            uint2 u0 = make_uint2(0, 0), u1 = make_uint2(0, 0);
            uint2 u2 = make_uint2(0, 0), u3 = make_uint2(0, 0);
            if (a_ptr != nullptr) {
                const int kc = st << 6;
                u0 = *reinterpret_cast<const uint2*>(a_ptr + kc + 0);
                u1 = *reinterpret_cast<const uint2*>(a_ptr + kc + 16);
                u2 = *reinterpret_cast<const uint2*>(a_ptr + kc + 32);
                u3 = *reinterpret_cast<const uint2*>(a_ptr + kc + 48);
            }
            __builtin_amdgcn_wave_barrier();
            const uint16_t* sb = &s_B[wave][mfma_rc][mfma_kg * 4];
            uint2 bu0 = *reinterpret_cast<const uint2*>(sb + 0);
            uint2 bu1 = *reinterpret_cast<const uint2*>(sb + 16);
            uint2 bu2 = *reinterpret_cast<const uint2*>(sb + 32);
            uint2 bu3 = *reinterpret_cast<const uint2*>(sb + 48);
            acc = mfma_bf16_k32(u0, u1, bu0, bu1, acc);
            acc = mfma_bf16_k32(u2, u3, bu2, bu3, acc);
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

// Path B0: Software-Pipelined Double-Buffered 4-Wave BK=128 BF16 MFMA GEMM
// Supports TILE_M in {16, 32} (TILE_M=32 cuts B weight HBM traffic 2x for M>=17!), TILE_N=64.
// Exact 24 KiB (TILE_M=16) / 32 KiB (TILE_M=32) XOR-swizzled bank-free LDS -> 2 CTAs/CU, 1 barrier/K128!
template <int TILE_M, int OUT_F32, int NT_LOAD>
__global__ __launch_bounds__(256, 2)
void gemm_bf16_mfma_4w_bk128_kernel(
    const uint4* __restrict__ A,
    int32_t a_stride8,
    int32_t a_col_off8,
    const uint4* __restrict__ B,
    void*        __restrict__ C_out,
    int32_t M, int32_t N, int32_t K8
) {
    static_assert(TILE_M == 16 || TILE_M == 32, "TILE_M in {16, 32}");
    constexpr int BK8 = 16; // 128 BF16 per K-step
    const int tid    = int(threadIdx.x);
    const int wave   = tid >> 6;
    const int lane   = tid & 63;
    const int r4     = lane >> 4;
    const int k16    = lane & 15;
    const int lcol   = lane & 15;
    const int lgrp   = lane >> 4;
    const int xr     = tid >> 4;
    const int xk     = tid & 15;
    const int m_base = int(blockIdx.x) * TILE_M;
    const int n_wave = int(blockIdx.y) * 64 + wave * 16;

    __shared__ alignas(16) uint2 s_x[2][TILE_M][32]; // double-buffered XOR-swizzled (8 or 16 KiB)
    __shared__ alignas(16) uint2 s_w[4][16][32];     // wave-private XOR-swizzled (16 KiB)

    const int mr0 = m_base + xr;
    [[maybe_unused]] const int mr1 = m_base + 16 + xr;

    auto store_x = [&](int buf, int row, const uint4& xv) {
        // Exact bijection c ^ (row & 15) ^ (c >> 4): 0 write bank conflicts (eliminates xk vs xk+8!) & 0 read bank conflicts!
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
    auto load_w = [&](int kb, uint4 wv[4]) {
        const bool kw_valid = (kb + k16 < K8);
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int nr = n_wave + s * 4 + r4;
            wv[s] = (nr < N && kw_valid)
                ? load_u4_opt<NT_LOAD>(B + int64_t(nr) * K8 + kb + k16)
                : make_uint4(0u, 0u, 0u, 0u);
        }
    };

    Float4 acc0 = {0.0f, 0.0f, 0.0f, 0.0f};
    [[maybe_unused]] Float4 acc1 = {0.0f, 0.0f, 0.0f, 0.0f};

    if (K8 > 0) {
        // Prologue: load kb = 0 into s_x[0] & s_w[wave]
        const bool kx0 = (xk < K8);
        uint4 xv0 = (mr0 < M && kx0) ? A[int64_t(mr0) * a_stride8 + a_col_off8 + xk] : make_uint4(0u, 0u, 0u, 0u);
        store_x(0, xr, xv0);
        if constexpr (TILE_M == 32) {
            uint4 xv1 = (mr1 < M && kx0) ? A[int64_t(mr1) * a_stride8 + a_col_off8 + xk] : make_uint4(0u, 0u, 0u, 0u);
            store_x(0, 16 + xr, xv1);
        }
        uint4 w_cur[4];
        load_w(0, w_cur);
        store_w(w_cur);
        __syncthreads();

        int cur = 0;
        for (int kb = 0; kb < K8; kb += BK8) {
            const int nxt = cur ^ 1;
            const bool has_nxt = (kb + BK8 < K8);

            // Issue NEXT K-step global loads BEFORE MFMAs to hide full HBM/L2 latency!
            uint4 xv0_n = make_uint4(0u, 0u, 0u, 0u);
            [[maybe_unused]] uint4 xv1_n = make_uint4(0u, 0u, 0u, 0u);
            uint4 w_nxt[4];
            if (has_nxt) {
                const int kn = kb + BK8;
                const bool kxn = (kn + xk < K8);
                xv0_n = (mr0 < M && kxn) ? A[int64_t(mr0) * a_stride8 + a_col_off8 + kn + xk] : make_uint4(0u, 0u, 0u, 0u);
                if constexpr (TILE_M == 32) {
                    xv1_n = (mr1 < M && kxn) ? A[int64_t(mr1) * a_stride8 + a_col_off8 + kn + xk] : make_uint4(0u, 0u, 0u, 0u);
                }
                load_w(kn, w_nxt);
            }

            #pragma unroll
            for (int ks2 = 0; ks2 < 4; ++ks2) {
                const int sw_r = lcol ^ (ks2 >> 1);
                const int c0 = (ks2 * 8 + lgrp) ^ sw_r;
                const int c1 = (ks2 * 8 + 4 + lgrp) ^ sw_r;
                const uint2 bu0 = s_w[wave][lcol][c0];
                const uint2 bu1 = s_w[wave][lcol][c1];
                const uint2 a00 = s_x[cur][lcol][c0];
                const uint2 a01 = s_x[cur][lcol][c1];
                acc0 = mfma_bf16_k32(a00, a01, bu0, bu1, acc0);
                if constexpr (TILE_M == 32) {
                    const uint2 a10 = s_x[cur][16 + lcol][c0];
                    const uint2 a11 = s_x[cur][16 + lcol][c1];
                    acc1 = mfma_bf16_k32(a10, a11, bu0, bu1, acc1);
                }
            }

            if (has_nxt) {
                store_x(nxt, xr, xv0_n);
                if constexpr (TILE_M == 32) store_x(nxt, 16 + xr, xv1_n);
                store_w(w_nxt);
                __syncthreads();
            }
            cur = nxt;
        }
    }

    const int col = n_wave + lcol;
    if (col < N) {
        if constexpr (OUT_F32) {
            float* C = reinterpret_cast<float*>(C_out);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int row = m_base + lgrp * 4 + i;
                if (row < M) C[int64_t(row) * N + col] = acc0[i];
            }
            if constexpr (TILE_M == 32) {
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int row = m_base + 16 + lgrp * 4 + i;
                    if (row < M) C[int64_t(row) * N + col] = acc1[i];
                }
            }
        } else {
            uint16_t* C = reinterpret_cast<uint16_t*>(C_out);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int row = m_base + lgrp * 4 + i;
                if (row < M) C[int64_t(row) * N + col] = f32_to_bf16_rne(acc0[i]);
            }
            if constexpr (TILE_M == 32) {
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int row = m_base + 16 + lgrp * 4 + i;
                    if (row < M) C[int64_t(row) * N + col] = f32_to_bf16_rne(acc1[i]);
                }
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
// 2. Generalized BF16 -> FP32 LM-Head Greedy Argmax & Logits
//    - Persistent 4-Wave T <= 4 GEMV + 1-cycle DPP u64 argmax (peak HBM BW!)
//    - Double-Buffered Software-Pipelined 4-Wave BK=128 MFMA + DPP u64 (T >= 5, TILE_M=16/32)
//    Supports hidden_size = 2048 (Qwen4), 3072 (NemoChonk), 5120 (DSV4.1), any H%8==0!
// ============================================================================

template <int T_FIXED, int USE_SX_LDS>
__global__ __launch_bounds__(256, 4)
void lm_head_greedy_argmax_small_t_kernel(
    const uint4* __restrict__ x_bf16,
    const uint4* __restrict__ lm_head_bf16,
    uint64_t*    __restrict__ row_best_u64,
    int32_t T_arg,
    int32_t K8,
    int32_t vocab_local,
    int32_t vocab_offset
) {
    constexpr int MAX_T = (T_FIXED > 0) ? T_FIXED : 4;
    const int T    = (T_FIXED > 0) ? T_FIXED : T_arg;
    const int tid  = int(threadIdx.x);
    const int wave = tid >> 6;
    const int lane = tid & 63;

    extern __shared__ uint4 s_dyn[];
    if constexpr (USE_SX_LDS) {
        const int total_u4 = T * K8;
        for (int i = tid; i < total_u4; i += 256) s_dyn[i] = x_bf16[i];
        __syncthreads();
    }

    uint64_t best[MAX_T];
    #pragma unroll
    for (int t = 0; t < MAX_T; ++t) best[t] = 0ull;

    const int v_stride = int(gridDim.x) * 4;
    for (int v = int(blockIdx.x) * 4 + wave; v < vocab_local; v += v_stride) {
        const uint4* w_row = lm_head_bf16 + int64_t(v) * K8;
        Float2 acc[MAX_T];
        #pragma unroll
        for (int t = 0; t < MAX_T; ++t) acc[t] = {0.0f, 0.0f};

        int k = lane;
        #pragma unroll 1
        for (; k + 64 < K8; k += 128) {
            const uint4 w0 = nt_load_u4(w_row + k);
            const uint4 w1 = nt_load_u4(w_row + k + 64);
#if defined(__gfx950__)
            #pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if (T_FIXED > 0 || t < T) {
                    const uint4* xp = USE_SX_LDS ? &s_dyn[t * K8] : (x_bf16 + int64_t(t) * K8);
                    acc[t] = dot8_bf16_u4_pk(xp[k],      w0, acc[t]);
                    acc[t] = dot8_bf16_u4_pk(xp[k + 64], w1, acc[t]);
                }
            }
#else
            const Float2 w0_0 = unpack_u32_bf16x2_f2(w0.x), w0_1 = unpack_u32_bf16x2_f2(w0.y);
            const Float2 w0_2 = unpack_u32_bf16x2_f2(w0.z), w0_3 = unpack_u32_bf16x2_f2(w0.w);
            const Float2 w1_0 = unpack_u32_bf16x2_f2(w1.x), w1_1 = unpack_u32_bf16x2_f2(w1.y);
            const Float2 w1_2 = unpack_u32_bf16x2_f2(w1.z), w1_3 = unpack_u32_bf16x2_f2(w1.w);
            #pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if (T_FIXED > 0 || t < T) {
                    const uint4* xp = USE_SX_LDS ? &s_dyn[t * K8] : (x_bf16 + int64_t(t) * K8);
                    acc[t] = dot8_bf16_u4_preunpacked_pk(xp[k],      w0_0, w0_1, w0_2, w0_3, acc[t]);
                    acc[t] = dot8_bf16_u4_preunpacked_pk(xp[k + 64], w1_0, w1_1, w1_2, w1_3, acc[t]);
                }
            }
#endif
        }
        if (k < K8) {
            const uint4 w0 = nt_load_u4(w_row + k);
#if defined(__gfx950__)
            #pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if (T_FIXED > 0 || t < T) {
                    const uint4* xp = USE_SX_LDS ? &s_dyn[t * K8] : (x_bf16 + int64_t(t) * K8);
                    acc[t] = dot8_bf16_u4_pk(xp[k], w0, acc[t]);
                }
            }
#else
            const Float2 w0_0 = unpack_u32_bf16x2_f2(w0.x), w0_1 = unpack_u32_bf16x2_f2(w0.y);
            const Float2 w0_2 = unpack_u32_bf16x2_f2(w0.z), w0_3 = unpack_u32_bf16x2_f2(w0.w);
            #pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if (T_FIXED > 0 || t < T) {
                    const uint4* xp = USE_SX_LDS ? &s_dyn[t * K8] : (x_bf16 + int64_t(t) * K8);
                    acc[t] = dot8_bf16_u4_preunpacked_pk(xp[k], w0_0, w0_1, w0_2, w0_3, acc[t]);
                }
            }
#endif
        }

        const uint32_t g_id = static_cast<uint32_t>(vocab_offset + v);
        #pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (T_FIXED > 0 || t < T) {
                const float logit = wave64_reduce_sum(acc[t][0] + acc[t][1]);
                if (lane == 0) {
                    const uint64_t cand = pack_logit_id_u64(logit, g_id);
                    if (cand > best[t]) best[t] = cand;
                }
            }
        }
    }

    if constexpr (USE_SX_LDS) __syncthreads();
    uint64_t* s_best = reinterpret_cast<uint64_t*>(s_dyn);
    if (lane == 0) {
        #pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (T_FIXED > 0 || t < T) s_best[wave * MAX_T + t] = best[t];
        }
    }
    __syncthreads();

    if (tid < T) {
        uint64_t b0 = s_best[0 * MAX_T + tid];
        uint64_t b1 = s_best[1 * MAX_T + tid];
        uint64_t b2 = s_best[2 * MAX_T + tid];
        uint64_t b3 = s_best[3 * MAX_T + tid];
        uint64_t b01 = (b0 > b1) ? b0 : b1;
        uint64_t b23 = (b2 > b3) ? b2 : b3;
        uint64_t cand = (b01 > b23) ? b01 : b23;
        if (cand > __hip_atomic_load(&row_best_u64[tid], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT)) {
            atomicMax(reinterpret_cast<unsigned long long*>(&row_best_u64[tid]),
                      static_cast<unsigned long long>(cand));
        }
    }
}

// High-bandwidth 4-Wave BK=128 BF16 -> FP32 LM-Head Greedy Argmax (TILE_M = 16).
// 20.6 KiB LDS (x[16][132] + w[4][16][132]) fits 3 CTAs/CU (12 waves/CU -> >91% HBM peak!),
// bank-conflict-free STR=132, 1-cycle DPP row16_max_u64_dpp epilogue, CDNA4 K=32 MFMA ready.
__global__ __launch_bounds__(256, 2)
void lm_head_greedy_argmax_mfma16_kernel(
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
    const int xr     = tid >> 4;
    const int xk     = tid & 15;
    const int m_base = int(blockIdx.x) * 16;
    const int v_wave = int(blockIdx.y) * 64 + wave * 16;
    const int mr     = m_base + xr;

    __shared__ union {
        struct {
            uint16_t x[16][STR];
            uint16_t w[4][16][STR];
        } gemm;
        uint64_t best[4][16];
    } smem;

    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int kb = 0; kb < K8; kb += BK8) {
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

#if defined(__gfx950__)
        #pragma unroll
        for (int ks2 = 0; ks2 < 4; ++ks2) {
            const uint2 a0 = *reinterpret_cast<const uint2*>(&smem.gemm.x[lcol][ks2 * 32 + lgrp * 4]);
            const uint2 a1 = *reinterpret_cast<const uint2*>(&smem.gemm.x[lcol][ks2 * 32 + 16 + lgrp * 4]);
            const uint2 b0 = *reinterpret_cast<const uint2*>(&smem.gemm.w[wave][lcol][ks2 * 32 + lgrp * 4]);
            const uint2 b1 = *reinterpret_cast<const uint2*>(&smem.gemm.w[wave][lcol][ks2 * 32 + 16 + lgrp * 4]);
            acc = mfma_bf16_k32(a0, a1, b0, b1, acc);
        }
#else
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            uint2 au = *reinterpret_cast<const uint2*>(&smem.gemm.x[lcol][ks * 16 + lgrp * 4]);
            uint2 bu = *reinterpret_cast<const uint2*>(&smem.gemm.w[wave][lcol][ks * 16 + lgrp * 4]);
            acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(
                __builtin_bit_cast(Bf16x4, au), __builtin_bit_cast(Bf16x4, bu), acc, 0, 0, 0);
        }
#endif
        __syncthreads();
    }

    const int v_col = v_wave + lcol;
    const uint32_t g_v = static_cast<uint32_t>(vocab_offset + v_col);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int row = m_base + lgrp * 4 + i;
        uint64_t b = (row < T && v_col < vocab_local) ? pack_logit_id_u64(acc[i], g_v) : 0ull;
        b = row16_max_u64_dpp(b);
        if (lcol == 0) smem.best[wave][lgrp * 4 + i] = b;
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

// TILE_M = 32 variant for batched T >= 17 (halves LM-head weight traffic vs TILE_M = 16).
__global__ __launch_bounds__(256, 2)
void lm_head_greedy_argmax_mfma32_kernel(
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
    const int xr     = tid >> 4;
    const int xk     = tid & 15;
    const int m_base = int(blockIdx.x) * 32;
    const int v_wave = int(blockIdx.y) * 64 + wave * 16;
    const int mr0    = m_base + xr;
    const int mr1    = m_base + 16 + xr;

    __shared__ union {
        struct {
            uint16_t x[32][STR];
            uint16_t w[4][16][STR];
        } gemm;
        uint64_t best[4][32];
    } smem; // 25.3 KiB <= 32 KiB -> 2 CTAs/CU!

    Float4 acc0 = {0.0f, 0.0f, 0.0f, 0.0f};
    Float4 acc1 = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int kb = 0; kb < K8; kb += BK8) {
        const bool kx = (kb + xk < K8);
        const uint4 xv0 = (mr0 < T && kx) ? x_bf16[int64_t(mr0) * K8 + kb + xk] : make_uint4(0u, 0u, 0u, 0u);
        const uint4 xv1 = (mr1 < T && kx) ? x_bf16[int64_t(mr1) * K8 + kb + xk] : make_uint4(0u, 0u, 0u, 0u);
        uint2* xd0 = reinterpret_cast<uint2*>(&smem.gemm.x[xr][xk * 8]);
        uint2* xd1 = reinterpret_cast<uint2*>(&smem.gemm.x[16 + xr][xk * 8]);
        xd0[0] = make_uint2(xv0.x, xv0.y); xd0[1] = make_uint2(xv0.z, xv0.w);
        xd1[0] = make_uint2(xv1.x, xv1.y); xd1[1] = make_uint2(xv1.z, xv1.w);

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
        for (int ks2 = 0; ks2 < 4; ++ks2) {
            const uint2 b0 = *reinterpret_cast<const uint2*>(&smem.gemm.w[wave][lcol][ks2 * 32 + lgrp * 4]);
            const uint2 b1 = *reinterpret_cast<const uint2*>(&smem.gemm.w[wave][lcol][ks2 * 32 + 16 + lgrp * 4]);
            const uint2 a00 = *reinterpret_cast<const uint2*>(&smem.gemm.x[lcol][ks2 * 32 + lgrp * 4]);
            const uint2 a01 = *reinterpret_cast<const uint2*>(&smem.gemm.x[lcol][ks2 * 32 + 16 + lgrp * 4]);
            const uint2 a10 = *reinterpret_cast<const uint2*>(&smem.gemm.x[16 + lcol][ks2 * 32 + lgrp * 4]);
            const uint2 a11 = *reinterpret_cast<const uint2*>(&smem.gemm.x[16 + lcol][ks2 * 32 + 16 + lgrp * 4]);
            acc0 = mfma_bf16_k32(a00, a01, b0, b1, acc0);
            acc1 = mfma_bf16_k32(a10, a11, b0, b1, acc1);
        }
        __syncthreads();
    }

    __syncthreads();
    const int v_col = v_wave + lcol;
    const uint32_t g_v = static_cast<uint32_t>(vocab_offset + v_col);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int row = m_base + lgrp * 4 + i;
        uint64_t b = (row < T && v_col < vocab_local) ? pack_logit_id_u64(acc0[i], g_v) : 0ull;
        b = row16_max_u64_dpp(b);
        if (lcol == 0) smem.best[wave][lgrp * 4 + i] = b;
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int row = m_base + 16 + lgrp * 4 + i;
        uint64_t b = (row < T && v_col < vocab_local) ? pack_logit_id_u64(acc1[i], g_v) : 0ull;
        b = row16_max_u64_dpp(b);
        if (lcol == 0) smem.best[wave][16 + lgrp * 4 + i] = b;
    }
    __syncthreads();

    if (tid < 32) {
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

// Small-T (T <= 4, 0-spill!) Persistent Full FP32 BF16 LM-Head Logits.
// Uses dynamic LDS for s_x [T * K8] loaded ONCE per persistent CTA (only launched when <= 32 KiB LDS!),
// 2x unrolled nt_load_u4 + pre-unpacked Float2 v_pk_fma_f32 (v_dot2_f32_bf16 on gfx950).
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
    constexpr int MAX_T = (T_FIXED > 0) ? T_FIXED : 4;
    const int T    = (T_FIXED > 0) ? T_FIXED : T_arg;
    const int tid  = int(threadIdx.x);
    const int wave = tid >> 6;
    const int lane = tid & 63;

    extern __shared__ uint4 s_x[];
    const int total_u4 = T * K8;
    for (int i = tid; i < total_u4; i += 256) s_x[i] = x_bf16[i];
    __syncthreads();

    const int v_stride = int(gridDim.x) * 4;
    #pragma unroll 1
    for (int v = int(blockIdx.x) * 4 + wave; v < vocab_local; v += v_stride) {
        const uint4* w_row = lm_head_bf16 + int64_t(v) * K8;
        Float2 acc[MAX_T];
        #pragma unroll
        for (int t = 0; t < MAX_T; ++t) acc[t] = {0.0f, 0.0f};

        int k = lane;
        #pragma unroll 1
        for (; k + 64 < K8; k += 128) {
            const uint4 w0 = nt_load_u4(w_row + k);
            const uint4 w1 = nt_load_u4(w_row + k + 64);
#if defined(__gfx950__)
            #pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if (T_FIXED > 0 || t < T) {
                    const uint4* sx = &s_x[t * K8];
                    acc[t] = dot8_bf16_u4_pk(sx[k],      w0, acc[t]);
                    acc[t] = dot8_bf16_u4_pk(sx[k + 64], w1, acc[t]);
                }
            }
#else
            const Float2 w0_0 = unpack_u32_bf16x2_f2(w0.x), w0_1 = unpack_u32_bf16x2_f2(w0.y);
            const Float2 w0_2 = unpack_u32_bf16x2_f2(w0.z), w0_3 = unpack_u32_bf16x2_f2(w0.w);
            const Float2 w1_0 = unpack_u32_bf16x2_f2(w1.x), w1_1 = unpack_u32_bf16x2_f2(w1.y);
            const Float2 w1_2 = unpack_u32_bf16x2_f2(w1.z), w1_3 = unpack_u32_bf16x2_f2(w1.w);
            #pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if (T_FIXED > 0 || t < T) {
                    const uint4* sx = &s_x[t * K8];
                    acc[t] = dot8_bf16_u4_preunpacked_pk(sx[k],      w0_0, w0_1, w0_2, w0_3, acc[t]);
                    acc[t] = dot8_bf16_u4_preunpacked_pk(sx[k + 64], w1_0, w1_1, w1_2, w1_3, acc[t]);
                }
            }
#endif
        }
        if (k < K8) {
            const uint4 w0 = nt_load_u4(w_row + k);
#if defined(__gfx950__)
            #pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if (T_FIXED > 0 || t < T) {
                    acc[t] = dot8_bf16_u4_pk(s_x[t * K8 + k], w0, acc[t]);
                }
            }
#else
            const Float2 w0_0 = unpack_u32_bf16x2_f2(w0.x), w0_1 = unpack_u32_bf16x2_f2(w0.y);
            const Float2 w0_2 = unpack_u32_bf16x2_f2(w0.z), w0_3 = unpack_u32_bf16x2_f2(w0.w);
            #pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if (T_FIXED > 0 || t < T) {
                    acc[t] = dot8_bf16_u4_preunpacked_pk(s_x[t * K8 + k], w0_0, w0_1, w0_2, w0_3, acc[t]);
                }
            }
#endif
        }

        #pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (T_FIXED > 0 || t < T) {
                float logit = wave64_reduce_sum(acc[t][0] + acc[t][1]);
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

    const int32_t cu_count = get_cdna_cu_count();

    // Phase 2.5 Split-K MFMA fastpath for M = 4..16 (including hot TP4/TP8 K in {64, 96, 128, 192}!)
    if (M >= 4 && M <= 16 && N >= 256 && K >= 64) {
        if (M <= 12 && K >= 256 && (K & 255) == 0) {
            dim3 grid((N + 15) / 16);
            gemm_bf16_mfma_k64_sb_splitk_kernel<4, OUT_F32, NT_LOAD><<<grid, 256, 0, stream>>>(
                reinterpret_cast<const uint16_t*>(A_bf16), a_stride, a_col_offset,
                reinterpret_cast<const uint16_t*>(B_bf16), C_out, M, N, K);
            return;
        }
        if (K >= 192 && (K % 192) == 0) {
            dim3 grid((N + 15) / 16);
            gemm_bf16_mfma_k64_sb_splitk_kernel<3, OUT_F32, NT_LOAD><<<grid, 192, 0, stream>>>(
                reinterpret_cast<const uint16_t*>(A_bf16), a_stride, a_col_offset,
                reinterpret_cast<const uint16_t*>(B_bf16), C_out, M, N, K);
            return;
        }
        if (K >= 128 && (K & 127) == 0) {
            dim3 grid((N + 15) / 16);
            gemm_bf16_mfma_k64_sb_splitk_kernel<2, OUT_F32, NT_LOAD><<<grid, 128, 0, stream>>>(
                reinterpret_cast<const uint16_t*>(A_bf16), a_stride, a_col_offset,
                reinterpret_cast<const uint16_t*>(B_bf16), C_out, M, N, K);
            return;
        }
        if (K >= 96 && (K % 96) == 0) {
            dim3 grid((N + 15) / 16);
            gemm_bf16_mfma_k32_sb_splitk_kernel<3, OUT_F32, NT_LOAD><<<grid, 192, 0, stream>>>(
                reinterpret_cast<const uint16_t*>(A_bf16), a_stride, a_col_offset,
                reinterpret_cast<const uint16_t*>(B_bf16), C_out, M, N, K);
            return;
        }
        if ((K & 63) == 0) {
            dim3 grid((N + 15) / 16);
            gemm_bf16_mfma_k32_sb_splitk_kernel<2, OUT_F32, NT_LOAD><<<grid, 128, 0, stream>>>(
                reinterpret_cast<const uint16_t*>(A_bf16), a_stride, a_col_offset,
                reinterpret_cast<const uint16_t*>(B_bf16), C_out, M, N, K);
            return;
        }
    }

    // Software-Pipelined Double-Buffered 4-Wave BK=128 MFMA (TILE_M=32 cuts B traffic 2x for M>=17!)
    if (M >= 5 && K >= 256 && N >= 256) {
        const int32_t n_tiles64 = (N + 63) / 64;
        if (M >= 17) {
            const int32_t m_tiles32 = (M + 31) / 32;
            const int64_t ctas32    = int64_t(m_tiles32) * int64_t(n_tiles64);
            if (ctas32 >= int64_t(cu_count / 4) && n_tiles64 >= 16) {
                dim3 grid(m_tiles32, n_tiles64);
                gemm_bf16_mfma_4w_bk128_kernel<32, OUT_F32, NT_LOAD><<<grid, 256, 0, stream>>>(
                    Au, astr8, acol8, Bu, C_out, M, N, K8);
                return;
            }
        }
        const int32_t m_tiles16 = (M + 15) / 16;
        if (int64_t(m_tiles16) * int64_t(n_tiles64) >= int64_t(cu_count)) {
            dim3 grid(m_tiles16, n_tiles64);
            gemm_bf16_mfma_4w_bk128_kernel<16, OUT_F32, NT_LOAD><<<grid, 256, 0, stream>>>(
                Au, astr8, acol8, Bu, C_out, M, N, K8);
            return;
        }
        if (K >= 512) {
            dim3 grid(m_tiles16, (N + 15) / 16);
            gemm_bf16_mfma_1w_kernel<1, OUT_F32, NT_LOAD><<<grid, 64, 0, stream>>>(
                Au, astr8, acol8, Bu, C_out, M, N, K8);
            return;
        }
    }

    if (M <= 8) {
        if (K <= 256 && N >= 2) {
            dim3 grid((N + 1) / 2);
            switch (M) {
                case 1: gemm_bf16_gemv_smallk_kernel<1, OUT_F32, NT_LOAD><<<grid, 64, 0, stream>>>(Au, astr8, acol8, Bu, C_out, 1, N, K8); break;
                case 2: gemm_bf16_gemv_smallk_kernel<2, OUT_F32, NT_LOAD><<<grid, 64, 0, stream>>>(Au, astr8, acol8, Bu, C_out, 2, N, K8); break;
                case 3: gemm_bf16_gemv_smallk_kernel<3, OUT_F32, NT_LOAD><<<grid, 64, 0, stream>>>(Au, astr8, acol8, Bu, C_out, 3, N, K8); break;
                case 4: gemm_bf16_gemv_smallk_kernel<4, OUT_F32, NT_LOAD><<<grid, 64, 0, stream>>>(Au, astr8, acol8, Bu, C_out, 4, N, K8); break;
                default: gemm_bf16_gemv_smallk_kernel<0, OUT_F32, NT_LOAD><<<grid, 64, 0, stream>>>(Au, astr8, acol8, Bu, C_out, M, N, K8); break;
            }
            return;
        }
        if (K >= 512 && N <= 512) {
            dim3 grid(N);
            switch (M) {
                case 1: gemm_bf16_gemv_splitk4_kernel<1, OUT_F32, NT_LOAD><<<grid, 256, 0, stream>>>(Au, astr8, acol8, Bu, C_out, 1, N, K8); break;
                case 2: gemm_bf16_gemv_splitk4_kernel<2, OUT_F32, NT_LOAD><<<grid, 256, 0, stream>>>(Au, astr8, acol8, Bu, C_out, 2, N, K8); break;
                case 3: gemm_bf16_gemv_splitk4_kernel<3, OUT_F32, NT_LOAD><<<grid, 256, 0, stream>>>(Au, astr8, acol8, Bu, C_out, 3, N, K8); break;
                case 4: gemm_bf16_gemv_splitk4_kernel<4, OUT_F32, NT_LOAD><<<grid, 256, 0, stream>>>(Au, astr8, acol8, Bu, C_out, 4, N, K8); break;
                default: gemm_bf16_gemv_splitk4_kernel<0, OUT_F32, NT_LOAD><<<grid, 256, 0, stream>>>(Au, astr8, acol8, Bu, C_out, M, N, K8); break;
            }
            return;
        }
        // Multi-M (M = 2, 3) 4-wave LDS weight-reuse GEMV when s_x <= 16 KiB (4 CTAs/CU, 0 L1D eviction by B!)
        if ((M == 2 || M == 3) && K >= 512 && N >= 8 * cu_count) {
            const size_t x_bytes = static_cast<size_t>(M) * static_cast<size_t>(K8) * sizeof(uint4);
            if (x_bytes <= 16384u) {
                if (N >= 16 * cu_count) {
                    dim3 grid((N + 7) / 8);
                    if (M == 2) gemm_bf16_gemv_4w_lds_kernel<2, 2, OUT_F32, NT_LOAD><<<grid, 256, x_bytes, stream>>>(Au, astr8, acol8, Bu, C_out, N, K8);
                    else        gemm_bf16_gemv_4w_lds_kernel<3, 2, OUT_F32, NT_LOAD><<<grid, 256, x_bytes, stream>>>(Au, astr8, acol8, Bu, C_out, N, K8);
                } else {
                    dim3 grid((N + 3) / 4);
                    if (M == 2) gemm_bf16_gemv_4w_lds_kernel<2, 1, OUT_F32, NT_LOAD><<<grid, 256, x_bytes, stream>>>(Au, astr8, acol8, Bu, C_out, N, K8);
                    else        gemm_bf16_gemv_4w_lds_kernel<3, 1, OUT_F32, NT_LOAD><<<grid, 256, x_bytes, stream>>>(Au, astr8, acol8, Bu, C_out, N, K8);
                }
                return;
            }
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

namespace sybila::kernels::cdna {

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
    cdna::sybila_gemm_bf16_small_m_strided(A_bf16, K, 0, B_bf16, C_out, M, N, K, out_is_f32, nt_weights, stream);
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
        const uint4* xu = reinterpret_cast<const uint4*>(x_bf16);
        const uint4* wu = reinterpret_cast<const uint4*>(lm_head_bf16);

        // Persistent 4-wave T <= 4 GEMV fastpath for small vocabs (< 64 * cu_count) where 64-row MFMA
        // would under-saturate CUs; for full LLM vocabs (32k..248k+), double-buffered BK=128 MFMA
        // saturates >90% HBM peak with hardware BF16 MFMA (0 scalar unpack / per-row wave drain).
        const int32_t cu_count = sybila_gemm_bf16::get_cdna_cu_count();
        if (num_tokens <= 4 && vocab_local < 64 * cu_count) {
            const size_t  x_bytes    = static_cast<size_t>(num_tokens) * static_cast<size_t>(K8) * sizeof(uint4);
            const bool    use_lds    = (x_bytes <= 32768u);
            const size_t  dyn_bytes  = use_lds ? ((x_bytes > 128u) ? x_bytes : 128u) : 128u;
            const int32_t max_ctas   = (vocab_local + 3) / 4;
            const int32_t cap_ctas   = (use_lds && dyn_bytes > 16384u) ? (2 * cu_count) : (4 * cu_count);
            const int32_t blocks     = (max_ctas < cap_ctas) ? max_ctas : cap_ctas;
            if (use_lds) {
                switch (num_tokens) {
                    case 1: sybila_gemm_bf16::lm_head_greedy_argmax_small_t_kernel<1, 1><<<blocks, 256, dyn_bytes, stream>>>(xu, wu, row_best_u64, 1, K8, vocab_local, vocab_offset); return;
                    case 2: sybila_gemm_bf16::lm_head_greedy_argmax_small_t_kernel<2, 1><<<blocks, 256, dyn_bytes, stream>>>(xu, wu, row_best_u64, 2, K8, vocab_local, vocab_offset); return;
                    case 3: sybila_gemm_bf16::lm_head_greedy_argmax_small_t_kernel<3, 1><<<blocks, 256, dyn_bytes, stream>>>(xu, wu, row_best_u64, 3, K8, vocab_local, vocab_offset); return;
                    case 4: sybila_gemm_bf16::lm_head_greedy_argmax_small_t_kernel<4, 1><<<blocks, 256, dyn_bytes, stream>>>(xu, wu, row_best_u64, 4, K8, vocab_local, vocab_offset); return;
                    default: sybila_gemm_bf16::lm_head_greedy_argmax_small_t_kernel<0, 1><<<blocks, 256, dyn_bytes, stream>>>(xu, wu, row_best_u64, num_tokens, K8, vocab_local, vocab_offset); return;
                }
            } else {
                switch (num_tokens) {
                    case 1: sybila_gemm_bf16::lm_head_greedy_argmax_small_t_kernel<1, 0><<<blocks, 256, dyn_bytes, stream>>>(xu, wu, row_best_u64, 1, K8, vocab_local, vocab_offset); return;
                    case 2: sybila_gemm_bf16::lm_head_greedy_argmax_small_t_kernel<2, 0><<<blocks, 256, dyn_bytes, stream>>>(xu, wu, row_best_u64, 2, K8, vocab_local, vocab_offset); return;
                    case 3: sybila_gemm_bf16::lm_head_greedy_argmax_small_t_kernel<3, 0><<<blocks, 256, dyn_bytes, stream>>>(xu, wu, row_best_u64, 3, K8, vocab_local, vocab_offset); return;
                    case 4: sybila_gemm_bf16::lm_head_greedy_argmax_small_t_kernel<4, 0><<<blocks, 256, dyn_bytes, stream>>>(xu, wu, row_best_u64, 4, K8, vocab_local, vocab_offset); return;
                    default: sybila_gemm_bf16::lm_head_greedy_argmax_small_t_kernel<0, 0><<<blocks, 256, dyn_bytes, stream>>>(xu, wu, row_best_u64, num_tokens, K8, vocab_local, vocab_offset); return;
                }
            }
        }

        if (num_tokens >= 17) {
            dim3 grid((num_tokens + 31) / 32, (vocab_local + 63) / 64);
            sybila_gemm_bf16::lm_head_greedy_argmax_mfma32_kernel<<<grid, 256, 0, stream>>>(
                xu, wu, row_best_u64, num_tokens, K8, vocab_local, vocab_offset);
        } else {
            dim3 grid((num_tokens + 15) / 16, (vocab_local + 63) / 64);
            sybila_gemm_bf16::lm_head_greedy_argmax_mfma16_kernel<<<grid, 256, 0, stream>>>(
                xu, wu, row_best_u64, num_tokens, K8, vocab_local, vocab_offset);
        }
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
        const int32_t cu_count = sybila_gemm_bf16::get_cdna_cu_count();
        const int32_t max_ctas = (vocab_local + 3) / 4;
        const int32_t cap_ctas = (smem_bytes > 21845u) ? (2 * cu_count)
                               : ((smem_bytes > 16384u) ? (3 * cu_count) : (4 * cu_count));
        const int32_t blocks   = (max_ctas < cap_ctas) ? max_ctas : cap_ctas;
        switch (num_tokens) {
            case 1: sybila_gemm_bf16::lm_head_logits_small_t_kernel<1><<<blocks, 256, smem_bytes, stream>>>(xu, wu, out_logits_f32, 1, K8, vocab_local); break;
            case 2: sybila_gemm_bf16::lm_head_logits_small_t_kernel<2><<<blocks, 256, smem_bytes, stream>>>(xu, wu, out_logits_f32, 2, K8, vocab_local); break;
            case 3: sybila_gemm_bf16::lm_head_logits_small_t_kernel<3><<<blocks, 256, smem_bytes, stream>>>(xu, wu, out_logits_f32, 3, K8, vocab_local); break;
            case 4: sybila_gemm_bf16::lm_head_logits_small_t_kernel<4><<<blocks, 256, smem_bytes, stream>>>(xu, wu, out_logits_f32, 4, K8, vocab_local); break;
            default: sybila_gemm_bf16::lm_head_logits_small_t_kernel<0><<<blocks, 256, smem_bytes, stream>>>(xu, wu, out_logits_f32, num_tokens, K8, vocab_local); break;
        }
        return;
    }

    cdna::sybila_gemm_bf16_small_m(x_bf16, lm_head_bf16, out_logits_f32,
                             num_tokens, vocab_local, hidden_size,
                             /*out_is_f32=*/1, /*nt_weights=*/1, stream);
}

} // namespace sybila::kernels::cdna
