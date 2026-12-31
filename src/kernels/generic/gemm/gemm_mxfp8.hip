// ============================================================================
// sybila_core (generic): Portable Pure-HIP OCP MXFP8 (E4M3FN + UE8M0) Kernels
//
// 100% Portable (CDNA2/3/4 Wave64 + RDNA3/4 Wave32):
//   - ZERO MFMA, ZERO inline assembly, ZERO hardcoded Wave64.
//   - 256/256 bit-exact OCP E4M3FN (all 14 subnormals + qNaN) & UE8M0
//     (s==0 -> 2^-127, s==255 -> qNaN, s in 1..254 -> 2^(s-127)).
//   - Exact BF16-rounded clamped_relu2(act_param) & NaN-safe argmax packing.
// ============================================================================

#include "kernels/api/kernel_ops.hpp"
#include "kernels/core/arch_traits.cuh"
#include "kernels/core/math_safe.cuh"
#include "kernels/core/quant_codecs.cuh"

#include <cmath>
#include <cstdint>

namespace sybila::kernels::generic {
namespace {

using core::bf16_to_f32;
using core::f32_to_bf16_rne;
using core::f32_to_ordered_u32_nan_low;
using core::fp8_e4m3fn_to_f32;
using core::kWarpMask;
using core::kWarpShift;
using core::kWarpSize;
using core::kWavesPerBlock;
using core::ue8m0_to_f32;
using core::warp_sum_f32;

__device__ __forceinline__ float clamped_relu2_f32(float x, float clamp_scale, float inv_scale) {
    if (isnan(x)) return x;
    if (x <= 0.0f) return 0.0f;
    const float x_bf16 = bf16_to_f32(f32_to_bf16_rne(x));
    const float c      = clamp_scale * tanhf(x_bf16 * inv_scale);
    const float c_bf16 = bf16_to_f32(f32_to_bf16_rne(c));
    const float r      = (c_bf16 > 0.0f) ? c_bf16 : (isnan(c_bf16) ? c_bf16 : 0.0f);
    return r * r;
}

__device__ __forceinline__ uint16_t clamped_relu2_f32_to_bf16(float x, float clamp_scale, float inv_scale) {
    if (isnan(x)) return 0x7FC0u;
    if (x <= 0.0f) return 0u;
    return f32_to_bf16_rne(clamped_relu2_f32(x, clamp_scale, inv_scale));
}

template <int OUT_F32, int FUSE_RELU2>
__device__ __forceinline__ void store_gemm_elem(
    void* C_out, int64_t idx, float sum, float clamp_scale, float inv_scale
) {
    if constexpr (OUT_F32) {
        static_cast<float*>(C_out)[idx] =
            FUSE_RELU2 ? clamped_relu2_f32(sum, clamp_scale, inv_scale) : sum;
    } else {
        static_cast<uint16_t*>(C_out)[idx] =
            FUSE_RELU2 ? clamped_relu2_f32_to_bf16(sum, clamp_scale, inv_scale)
                       : f32_to_bf16_rne(sum);
    }
}

__device__ __forceinline__ uint64_t pack_logit_id_u64(float v, uint32_t global_id) {
    if (isnan(v)) return 0ULL;
    if (v == 0.0f) v = 0.0f;
    const uint32_t ord = f32_to_ordered_u32_nan_low(v);
    return (static_cast<uint64_t>(ord) << 32) | static_cast<uint64_t>(0xFFFFFFFFu - global_id);
}

// ============================================================================
// 1. Small-M (M <= 8) Warp-Per-Row OCP MXFP8 GEMV (block-32 UE8M0)
// ============================================================================
template <int OUT_F32, int FUSE_RELU2>
__global__ __launch_bounds__(256)
void mxfp8_gemv_small_m_kernel(
    const uint16_t* __restrict__ A_bf16,
    const uint8_t*  __restrict__ W_fp8,
    const uint8_t*  __restrict__ W_scale,
    void*           __restrict__ C_out,
    int32_t M, int32_t N, int32_t K,
    float clamp_scale, float inv_scale
) {
    constexpr int kRowsPerBlock = 8;
    constexpr int kWaves = kWavesPerBlock<256>;
    const int tid  = int(threadIdx.x);
    const int wave = tid >> kWarpShift;
    const int lane = tid & kWarpMask;
    const int row0 = int(blockIdx.x) * kRowsPerBlock;
    const int n_blk = (K + 31) >> 5;

    for (int r = wave; r < kRowsPerBlock; r += kWaves) {
        const int row = row0 + r;
        if (row >= N) break;

        float acc[8];
        #pragma unroll
        for (int m = 0; m < 8; ++m) acc[m] = 0.0f;

        const uint8_t* w_row = W_fp8   + int64_t(row) * K;
        const uint8_t* s_row = W_scale + int64_t(row) * n_blk;

        for (int kb = lane; kb < n_blk; kb += kWarpSize) {
            const int k0 = kb << 5;
            const int kend = (k0 + 32 < K) ? (k0 + 32) : K;
            const float sc = ue8m0_to_f32(s_row[kb]);
            float bdot[8];
            #pragma unroll
            for (int m = 0; m < 8; ++m) bdot[m] = 0.0f;

            for (int k = k0; k < kend; ++k) {
                const float w = fp8_e4m3fn_to_f32(w_row[k]);
                for (int m = 0; m < M; ++m) {
                    bdot[m] = fmaf(bf16_to_f32(A_bf16[int64_t(m) * K + k]), w, bdot[m]);
                }
            }
            for (int m = 0; m < M; ++m) {
                acc[m] = fmaf(bdot[m], sc, acc[m]);
            }
        }

        for (int m = 0; m < M; ++m) {
            const float sum = warp_sum_f32(acc[m]);
            if (lane == 0) {
                store_gemm_elem<OUT_F32, FUSE_RELU2>(C_out, int64_t(m) * N + row, sum, clamp_scale, inv_scale);
            }
        }
    }
}

// ============================================================================
// 2. General Tiled Shared-Memory OCP MXFP8 GEMM (M > 8, block-32 aligned!)
//    TILE_M = 16, TILE_N = 16, TILE_K = 32 (1 exact UE8M0 scale block per step!)
// ============================================================================
template <int OUT_F32, int FUSE_RELU2>
__global__ __launch_bounds__(256)
void mxfp8_gemm_tiled_kernel(
    const uint16_t* __restrict__ A_bf16,
    const uint8_t*  __restrict__ W_fp8,
    const uint8_t*  __restrict__ W_scale,
    void*           __restrict__ C_out,
    int32_t M, int32_t N, int32_t K,
    float clamp_scale, float inv_scale
) {
    constexpr int TM = 16;
    constexpr int TN = 16;
    constexpr int TK = 32;

    const int tid = int(threadIdx.x);
    const int lm  = tid >> 4; // 0..15
    const int ln  = tid & 15; // 0..15
    const int gm  = int(blockIdx.x) * TM + lm;
    const int n_blk = (K + 31) >> 5;

    __shared__ float s_A[TM][TK + 1];
    __shared__ float s_B[TN][TK + 1];
    __shared__ float s_S[TN];

    const int n_tiles = (N + TN - 1) / TN;
    for (int nt = int(blockIdx.y); nt < n_tiles; nt += int(gridDim.y)) {
        const int n_base = nt * TN;
        const int gn     = n_base + ln;
        float acc = 0.0f;

        for (int kb = 0; kb < n_blk; ++kb) {
            const int k0 = kb << 5;
            if (ln == 0) {
                const int bn = n_base + lm;
                s_S[lm] = (bn < N) ? ue8m0_to_f32(W_scale[int64_t(bn) * n_blk + kb]) : 0.0f;
            }
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int k_loc = p * 16 + ln;
                const int gk    = k0 + k_loc;
                s_A[lm][k_loc] = (gm < M && gk < K) ? bf16_to_f32(A_bf16[int64_t(gm) * K + gk]) : 0.0f;
                const int bn = n_base + lm;
                s_B[lm][k_loc] = (bn < N && gk < K) ? fp8_e4m3fn_to_f32(W_fp8[int64_t(bn) * K + gk]) : 0.0f;
            }
            __syncthreads();

            float bdot = 0.0f;
            #pragma unroll
            for (int k = 0; k < TK; ++k) {
                bdot = fmaf(s_A[lm][k], s_B[ln][k], bdot);
            }
            acc = fmaf(bdot, s_S[ln], acc);
            __syncthreads();
        }

        if (gm < M && gn < N) {
            store_gemm_elem<OUT_F32, FUSE_RELU2>(C_out, int64_t(gm) * N + gn, acc, clamp_scale, inv_scale);
        }
    }
}

// ============================================================================
// 3. Dequantize MXFP8 (E4M3FN + 1D/2D UE8M0) -> BF16 [N, K]
// ============================================================================
__global__ __launch_bounds__(256)
void dequant_mxfp8_to_bf16_kernel(
    const uint8_t* __restrict__ w_fp8,
    const uint8_t* __restrict__ scale_e8m0,
    uint16_t*      __restrict__ out_bf16,
    int32_t N, int32_t K, int32_t scale_is_block2d
) {
    const int32_t kb_total = (K + 31) >> 5;
    const int64_t total    = int64_t(N) * K;
    const int64_t stride   = int64_t(gridDim.x) * blockDim.x;
    for (int64_t idx = int64_t(blockIdx.x) * blockDim.x + int64_t(threadIdx.x); idx < total; idx += stride) {
        const int32_t n     = int32_t(idx / K);
        const int32_t k     = int32_t(idx - int64_t(n) * K);
        const int32_t kb    = k >> 5;
        const int32_t s_row = scale_is_block2d ? (n >> 5) : n;
        const float   sc    = ue8m0_to_f32(scale_e8m0[int64_t(s_row) * kb_total + kb]);
        out_bf16[idx] = f32_to_bf16_rne(fp8_e4m3fn_to_f32(w_fp8[idx]) * sc);
    }
}

// ============================================================================
// 4. Exact NT=1 MXFP8 Weight Prepacker (pure data-layout transform, Wave32/64 safe)
// ============================================================================
__global__ __launch_bounds__(64)
void prepack_mxfp8_nt1_kernel(
    const uint8_t* __restrict__ w_in,
    const uint8_t* __restrict__ s_in,
    uint2*         __restrict__ w_out,
    uint8_t*       __restrict__ s_out,
    int32_t                     N,
    int32_t                     K
) {
    const int32_t kb       = int32_t(blockIdx.x);
    const int32_t tid      = int32_t(threadIdx.x); // 0..63 (data layout index, no warp ops!)
    const int32_t lcol     = tid & 15;
    const int32_t lgrp     = tid >> 4;
    const int32_t kb_total = K >> 5;
    const int32_t n_groups = N >> 4;

    for (int32_t ng16 = int32_t(blockIdx.y); ng16 < n_groups; ng16 += int32_t(gridDim.y)) {
        const int32_t n0 = ng16 * 16 + lcol;
        const uint32_t* p0 = reinterpret_cast<const uint32_t*>(
            w_in + int64_t(n0) * K + int64_t(kb) * 32);
        const int64_t blk = int64_t(ng16) * kb_total + kb;
        w_out[blk * 64 + tid] = make_uint2(p0[lgrp], p0[4 + lgrp]);
        if (lgrp == 0) {
            s_out[blk * 16 + lcol] = s_in[int64_t(n0) * kb_total + kb];
        }
    }
}

// ============================================================================
// 5. Portable OCP MXFP8 -> FP32 LM-Head Local Greedy Argmax
// ============================================================================
__global__ __launch_bounds__(256)
void lm_head_mxfp8_argmax_kernel(
    const uint16_t* __restrict__ x_bf16,
    const uint8_t*  __restrict__ w_fp8,
    const uint8_t*  __restrict__ w_scale,
    uint64_t*       __restrict__ row_best_u64,
    int32_t T,
    int32_t K,
    int32_t vocab_local,
    int32_t vocab_offset
) {
    constexpr int kWaves = kWavesPerBlock<256>;
    const int tok = int(blockIdx.x);
    if (tok >= T) return;

    const int tid   = int(threadIdx.x);
    const int wave  = tid >> kWarpShift;
    const int lane  = tid & kWarpMask;
    const int n_blk = (K + 31) >> 5;
    const uint16_t* x_row = x_bf16 + int64_t(tok) * K;

    uint64_t best = 0ULL;
    const int v_start  = int(blockIdx.y) * kWaves + wave;
    const int v_stride = int(gridDim.y) * kWaves;

    for (int v = v_start; v < vocab_local; v += v_stride) {
        const uint8_t* w_row = w_fp8   + int64_t(v) * K;
        const uint8_t* s_row = w_scale + int64_t(v) * n_blk;
        float acc = 0.0f;
        for (int kb = lane; kb < n_blk; kb += kWarpSize) {
            const int k0 = kb << 5;
            const int kend = (k0 + 32 < K) ? (k0 + 32) : K;
            float bdot = 0.0f;
            for (int k = k0; k < kend; ++k) {
                bdot = fmaf(bf16_to_f32(x_row[k]), fp8_e4m3fn_to_f32(w_row[k]), bdot);
            }
            acc = fmaf(bdot, ue8m0_to_f32(s_row[kb]), acc);
        }
        const float logit = warp_sum_f32(acc);
        if (lane == 0) {
            const uint64_t cand = pack_logit_id_u64(logit, static_cast<uint32_t>(vocab_offset + v));
            if (cand > best) best = cand;
        }
    }

    __shared__ uint64_t s_best[kWaves];
    if (lane == 0) s_best[wave] = best;
    __syncthreads();

    if (tid == 0) {
        uint64_t g = s_best[0];
        #pragma unroll
        for (int w = 1; w < kWaves; ++w) {
            if (s_best[w] > g) g = s_best[w];
        }
        if (g > __hip_atomic_load(&row_best_u64[tok], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT)) {
            atomicMax(reinterpret_cast<unsigned long long*>(&row_best_u64[tok]),
                      static_cast<unsigned long long>(g));
        }
    }
}

template <int OUT_F32, int FUSE_RELU2>
static void dispatch_mxfp8_gemm(
    const uint16_t* A, const uint8_t* W, const uint8_t* S, void* C,
    int32_t M, int32_t N, int32_t K, float clamp_scale, float inv_scale, hipStream_t stream
) {
    if (M <= 8) {
        const dim3 grid(static_cast<unsigned>((N + 7) / 8));
        mxfp8_gemv_small_m_kernel<OUT_F32, FUSE_RELU2><<<grid, 256, 0, stream>>>(
            A, W, S, C, M, N, K, clamp_scale, inv_scale);
        return;
    }
    const int32_t m_tiles = (M + 15) / 16;
    const int32_t n_tiles = (N + 15) / 16;
    const unsigned gy = static_cast<unsigned>((n_tiles > 65535) ? 65535 : n_tiles);
    mxfp8_gemm_tiled_kernel<OUT_F32, FUSE_RELU2><<<dim3(static_cast<unsigned>(m_tiles), gy), 256, 0, stream>>>(
        A, W, S, C, M, N, K, clamp_scale, inv_scale);
}

} // namespace

// ============================================================================
// Public Generic Entry Points (5 ops)
// ============================================================================

void sybila_gemm_mxfp8_small_m(
    const void*    A_bf16,
    const uint8_t* W_fp8_u8,
    const uint8_t* W_scale_u8,
    void*          C_out,
    int32_t        M, int32_t N, int32_t K,
    int32_t        out_is_f32,
    int32_t        act_mode,
    float          act_param,
    int32_t        nt_weights,
    hipStream_t    stream
) {
    (void)nt_weights;
    if (M <= 0 || N <= 0 || K <= 0 ||
        A_bf16 == nullptr || W_fp8_u8 == nullptr || W_scale_u8 == nullptr || C_out == nullptr) return;

    const uint16_t* A = static_cast<const uint16_t*>(A_bf16);
    const float clamp_scale = (act_param > 0.0f) ? act_param : 16.0f;
    const float inv_scale   = 1.0f / clamp_scale;
    const bool  fuse        = (act_mode == 1);

    if (out_is_f32) {
        if (fuse) dispatch_mxfp8_gemm<1, 1>(A, W_fp8_u8, W_scale_u8, C_out, M, N, K, clamp_scale, inv_scale, stream);
        else      dispatch_mxfp8_gemm<1, 0>(A, W_fp8_u8, W_scale_u8, C_out, M, N, K, clamp_scale, inv_scale, stream);
    } else {
        if (fuse) dispatch_mxfp8_gemm<0, 1>(A, W_fp8_u8, W_scale_u8, C_out, M, N, K, clamp_scale, inv_scale, stream);
        else      dispatch_mxfp8_gemm<0, 0>(A, W_fp8_u8, W_scale_u8, C_out, M, N, K, clamp_scale, inv_scale, stream);
    }
}

void sybila_dequant_mxfp8_to_bf16(
    const uint8_t* w_fp8,
    const uint8_t* scale_e8m0,
    void*          out_bf16,
    int32_t        N,
    int32_t        K,
    int32_t        scale_is_block2d,
    hipStream_t    stream
) {
    if (N <= 0 || K <= 0 || w_fp8 == nullptr || scale_e8m0 == nullptr || out_bf16 == nullptr) return;
    const int64_t total = int64_t(N) * K;
    int64_t blocks = (total + 255) / 256;
    if (blocks > 65535) blocks = 65535;
    dequant_mxfp8_to_bf16_kernel<<<dim3(static_cast<unsigned>(blocks)), 256, 0, stream>>>(
        w_fp8, scale_e8m0, static_cast<uint16_t*>(out_bf16), N, K, scale_is_block2d);
}

void sybila_prepack_mxfp8_nt1(
    const void* w_in,
    const void* s_in,
    void*       w_out,
    void*       s_out,
    int32_t     N,
    int32_t     K,
    hipStream_t stream
) {
    if (N <= 0 || K <= 0 || (N & 15) != 0 || (K & 31) != 0 ||
        w_in == nullptr || s_in == nullptr || w_out == nullptr || s_out == nullptr) return;
    const int32_t n_groups = N >> 4;
    const unsigned gy = static_cast<unsigned>((n_groups > 65535) ? 65535 : n_groups);
    const dim3 grid(static_cast<unsigned>(K >> 5), gy);
    prepack_mxfp8_nt1_kernel<<<grid, 64, 0, stream>>>(
        static_cast<const uint8_t*>(w_in),
        static_cast<const uint8_t*>(s_in),
        static_cast<uint2*>(w_out),
        static_cast<uint8_t*>(s_out),
        N, K);
}

void sybila_lm_head_mxfp8_greedy_argmax_f32(
    const void*    x_bf16,
    const uint8_t* lm_head_fp8_u8,
    const uint8_t* lm_head_scale_u8,
    uint64_t*      row_best_u64,
    int32_t        num_tokens,
    int32_t        hidden_size,
    int32_t        vocab_local,
    int32_t        vocab_offset,
    hipStream_t    stream
) {
    if (num_tokens <= 0 || hidden_size <= 0 || vocab_local <= 0 ||
        x_bf16 == nullptr || lm_head_fp8_u8 == nullptr || lm_head_scale_u8 == nullptr || row_best_u64 == nullptr) return;

    int32_t v_blocks = (vocab_local + 3) / 4;
    if (v_blocks > 65535) v_blocks = 65535;
    if (v_blocks < 1) v_blocks = 1;
    const dim3 grid(static_cast<unsigned>(num_tokens), static_cast<unsigned>(v_blocks));
    lm_head_mxfp8_argmax_kernel<<<grid, 256, 0, stream>>>(
        static_cast<const uint16_t*>(x_bf16),
        lm_head_fp8_u8, lm_head_scale_u8, row_best_u64,
        num_tokens, hidden_size, vocab_local, vocab_offset);
}

void sybila_lm_head_mxfp8_logits_f32(
    const void*    x_bf16,
    const uint8_t* lm_head_fp8_u8,
    const uint8_t* lm_head_scale_u8,
    float*         out_logits_f32,
    int32_t        num_tokens,
    int32_t        hidden_size,
    int32_t        vocab_local,
    hipStream_t    stream
) {
    if (num_tokens <= 0 || hidden_size <= 0 || vocab_local <= 0 ||
        x_bf16 == nullptr || lm_head_fp8_u8 == nullptr || lm_head_scale_u8 == nullptr || out_logits_f32 == nullptr) return;
    generic::sybila_gemm_mxfp8_small_m(
        x_bf16, lm_head_fp8_u8, lm_head_scale_u8, out_logits_f32,
        num_tokens, vocab_local, hidden_size,
        /*out_is_f32=*/1, /*act_mode=*/0, 16.0f, /*nt_weights=*/1, stream);
}

// ============================================================================
// Portable Tier-0 Packed MXFP8 Prepack / Dequant / Med-M GEMM Fallbacks
// ============================================================================
namespace {

__global__ void generic_prepack_mxfp8_nt2_kernel(
    const uint8_t* __restrict__ w_in,
    const uint8_t* __restrict__ s_in,
    uint4*         __restrict__ w_out,
    uint16_t*      __restrict__ s_out,
    int32_t N, int32_t K
) {
    const int32_t kb       = int(blockIdx.x);
    const int32_t lane     = int(threadIdx.x);
    const int32_t lcol     = lane & 15;
    const int32_t lgrp     = lane >> 4;
    const int32_t kb_total = K >> 5;
    const int32_t ng_total = N >> 5;
    for (int32_t ng32 = int(blockIdx.y); ng32 < ng_total; ng32 += int(gridDim.y)) {
        const int32_t n0 = ng32 * 32 + lcol;
        const int32_t n1 = n0 + 16;
        const uint32_t* p0 = reinterpret_cast<const uint32_t*>(w_in + int64_t(n0) * K + int64_t(kb) * 32);
        const uint32_t* p1 = reinterpret_cast<const uint32_t*>(w_in + int64_t(n1) * K + int64_t(kb) * 32);
        const int64_t blk = int64_t(ng32) * kb_total + kb;
        w_out[blk * 64 + lane] = make_uint4(p0[lgrp], p0[4 + lgrp], p1[lgrp], p1[4 + lgrp]);
        if (lgrp == 0) {
            const uint16_t s0 = s_in[int64_t(n0) * kb_total + kb];
            const uint16_t s1 = s_in[int64_t(n1) * kb_total + kb];
            s_out[blk * 16 + lcol] = static_cast<uint16_t>(s0 | (s1 << 8));
        }
    }
}

__global__ void generic_dequant_mxfp8_packed_kernel(
    const void* __restrict__ w_packed,
    const void* __restrict__ s_packed,
    uint16_t*   __restrict__ out_bf16,
    int32_t N, int32_t K, int32_t layout_nt
) {
    const int32_t kb       = int(blockIdx.x);
    const int32_t lane     = int(threadIdx.x);
    const int32_t lcol     = lane & 15;
    const int32_t lgrp     = lane >> 4;
    const int32_t kb_total = K >> 5;
    const int32_t ng_total = (layout_nt == 1) ? (N >> 4) : (N >> 5);
    for (int32_t ng = int(blockIdx.y); ng < ng_total; ng += int(gridDim.y)) {
        const int64_t blk = int64_t(ng) * kb_total + kb;
        auto write4 = [&](uint16_t* dst, uint32_t p, float sc) {
            dst[0] = core::f32_to_bf16_rne(core::fp8_e4m3fn_to_f32(uint8_t(p)) * sc);
            dst[1] = core::f32_to_bf16_rne(core::fp8_e4m3fn_to_f32(uint8_t(p >> 8)) * sc);
            dst[2] = core::f32_to_bf16_rne(core::fp8_e4m3fn_to_f32(uint8_t(p >> 16)) * sc);
            dst[3] = core::f32_to_bf16_rne(core::fp8_e4m3fn_to_f32(uint8_t(p >> 24)) * sc);
        };
        if (layout_nt == 1) {
            const int32_t n0 = ng * 16 + lcol;
            const uint2 w2   = reinterpret_cast<const uint2*>(w_packed)[blk * 64 + lane];
            const float sc   = core::ue8m0_to_f32(reinterpret_cast<const uint8_t*>(s_packed)[blk * 16 + lcol]);
            uint16_t* dst    = out_bf16 + int64_t(n0) * K + int64_t(kb) * 32;
            write4(dst + lgrp * 4,      w2.x, sc);
            write4(dst + 16 + lgrp * 4, w2.y, sc);
        } else {
            const int32_t n0  = ng * 32 + lcol;
            const int32_t n1  = n0 + 16;
            const uint4 w4    = reinterpret_cast<const uint4*>(w_packed)[blk * 64 + lane];
            const uint16_t sp = reinterpret_cast<const uint16_t*>(s_packed)[blk * 16 + lcol];
            const float sc0   = core::ue8m0_to_f32(uint8_t(sp & 0xFFu));
            const float sc1   = core::ue8m0_to_f32(uint8_t(sp >> 8));
            uint16_t* dst0    = out_bf16 + int64_t(n0) * K + int64_t(kb) * 32;
            uint16_t* dst1    = out_bf16 + int64_t(n1) * K + int64_t(kb) * 32;
            write4(dst0 + lgrp * 4,      w4.x, sc0);
            write4(dst0 + 16 + lgrp * 4, w4.y, sc0);
            write4(dst1 + lgrp * 4,      w4.z, sc1);
            write4(dst1 + 16 + lgrp * 4, w4.w, sc1);
        }
    }
}

__global__ void generic_gemm_mxfp8_packed_medm_kernel(
    const uint16_t* __restrict__ X,
    const void*     __restrict__ w_packed,
    const void*     __restrict__ s_packed,
    void*           __restrict__ C_out,
    int32_t M, int32_t N, int32_t K, int32_t layout_nt, int32_t out_is_f32
) {
    const int m = int(blockIdx.y) * 16 + int(threadIdx.y);
    const int n = int(blockIdx.x) * 16 + int(threadIdx.x);
    if (m >= M || n >= N) return;
    const int kb_tot = K >> 5;
    float acc = 0.0f;
    for (int kb = 0; kb < kb_tot; ++kb) {
        const uint16_t* xk = X + int64_t(m) * K + kb * 32;
        if (layout_nt == 1) {
            const int ng16 = n >> 4;
            const int lcol = n & 15;
            const int64_t blk = int64_t(ng16) * kb_tot + kb;
            const float sc = core::ue8m0_to_f32(reinterpret_cast<const uint8_t*>(s_packed)[blk * 16 + lcol]);
            float bsum = 0.0f;
            for (int lgrp = 0; lgrp < 4; ++lgrp) {
                const uint2 w2 = reinterpret_cast<const uint2*>(w_packed)[blk * 64 + lgrp * 16 + lcol];
                for (int i = 0; i < 4; ++i) {
                    bsum = fmaf(core::bf16_to_f32(xk[lgrp * 4 + i]),      core::fp8_e4m3fn_to_f32(uint8_t(w2.x >> (i * 8))), bsum);
                    bsum = fmaf(core::bf16_to_f32(xk[16 + lgrp * 4 + i]), core::fp8_e4m3fn_to_f32(uint8_t(w2.y >> (i * 8))), bsum);
                }
            }
            acc = fmaf(bsum, sc, acc);
        } else {
            const int ng32 = n >> 5;
            const int sub  = (n >> 4) & 1;
            const int lcol = n & 15;
            const int64_t blk = int64_t(ng32) * kb_tot + kb;
            const uint16_t sp = reinterpret_cast<const uint16_t*>(s_packed)[blk * 16 + lcol];
            const float sc = core::ue8m0_to_f32(uint8_t(sub ? (sp >> 8) : (sp & 0xFFu)));
            float bsum = 0.0f;
            for (int lgrp = 0; lgrp < 4; ++lgrp) {
                const uint4 w4 = reinterpret_cast<const uint4*>(w_packed)[blk * 64 + lgrp * 16 + lcol];
                const uint32_t p0 = sub ? w4.z : w4.x;
                const uint32_t p1 = sub ? w4.w : w4.y;
                for (int i = 0; i < 4; ++i) {
                    bsum = fmaf(core::bf16_to_f32(xk[lgrp * 4 + i]),      core::fp8_e4m3fn_to_f32(uint8_t(p0 >> (i * 8))), bsum);
                    bsum = fmaf(core::bf16_to_f32(xk[16 + lgrp * 4 + i]), core::fp8_e4m3fn_to_f32(uint8_t(p1 >> (i * 8))), bsum);
                }
            }
            acc = fmaf(bsum, sc, acc);
        }
    }
    if (out_is_f32) reinterpret_cast<float*>(C_out)[int64_t(m) * N + n] = acc;
    else            reinterpret_cast<uint16_t*>(C_out)[int64_t(m) * N + n] = core::f32_to_bf16_rne(acc);
}

} // namespace

void sybila_prepack_mxfp8_nt2(
    const void* w_in, const void* s_in,
    void* w_out, void* s_out,
    int32_t N, int32_t K, hipStream_t stream
) {
    if (N <= 0 || K <= 0 || (N & 31) != 0 || (K & 31) != 0 || !w_in || !s_in || !w_out || !s_out) return;
    const int32_t ng = N >> 5;
    const unsigned gy = static_cast<unsigned>((ng > 65535) ? 65535 : ng);
    generic_prepack_mxfp8_nt2_kernel<<<dim3(static_cast<unsigned>(K >> 5), gy), 64, 0, stream>>>(
        static_cast<const uint8_t*>(w_in), static_cast<const uint8_t*>(s_in),
        static_cast<uint4*>(w_out), static_cast<uint16_t*>(s_out), N, K);
}

void sybila_dequant_mxfp8_packed_to_bf16(
    const void* w_packed, const void* s_packed,
    void* out_bf16, int32_t N, int32_t K, int32_t layout_nt, hipStream_t stream
) {
    if (N <= 0 || K <= 0 || (K & 31) != 0 || !w_packed || !s_packed || !out_bf16) return;
    const int32_t ng = (layout_nt == 1) ? (N >> 4) : (N >> 5);
    if (ng <= 0) return;
    const unsigned gy = static_cast<unsigned>((ng > 65535) ? 65535 : ng);
    generic_dequant_mxfp8_packed_kernel<<<dim3(static_cast<unsigned>(K >> 5), gy), 64, 0, stream>>>(
        w_packed, s_packed, static_cast<uint16_t*>(out_bf16), N, K, layout_nt);
}

void sybila_gemm_mxfp8_packed_medm(
    const void* x_bf16, const void* w_packed, const void* s_packed,
    void* out_ptr, int32_t M, int32_t N, int32_t K,
    int32_t layout_nt, int32_t out_is_f32, hipStream_t stream
) {
    if (M <= 0 || N <= 0 || K <= 0 || (K & 31) != 0 || !x_bf16 || !w_packed || !s_packed || !out_ptr) return;
    dim3 grid(static_cast<unsigned>((N + 15) / 16), static_cast<unsigned>((M + 15) / 16));
    generic_gemm_mxfp8_packed_medm_kernel<<<grid, dim3(16, 16), 0, stream>>>(
        static_cast<const uint16_t*>(x_bf16), w_packed, s_packed, out_ptr, M, N, K, layout_nt, out_is_f32);
}

} // namespace sybila::kernels::generic
