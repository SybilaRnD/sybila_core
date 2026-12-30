// ============================================================================
// sybila_core (generic): Portable Pure-HIP BF16 GEMM & FP32 LM-Head Kernels
//
// 100% Portable (CDNA2/3/4 Wave64 + RDNA3/4 Wave32):
//   - ZERO MFMA, ZERO inline assembly, ZERO hardcoded Wave64.
//   - Exact IEEE-754 RNE BF16 conversions & NaN-safe argmax packing.
//   - Grid-strided vocab & token-on-grid.x (safe for >65535 tokens & vocab!).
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
using core::kWarpMask;
using core::kWarpShift;
using core::kWarpSize;
using core::kWavesPerBlock;
using core::warp_sum_f32;

__device__ __forceinline__ uint64_t pack_logit_id_u64(float v, uint32_t global_id) {
    if (isnan(v)) return 0ULL;
    if (v == 0.0f) v = 0.0f;
    const uint32_t ord = f32_to_ordered_u32_nan_low(v);
    return (static_cast<uint64_t>(ord) << 32) | static_cast<uint64_t>(0xFFFFFFFFu - global_id);
}

// ============================================================================
// 1. Small-M (M <= 8) Warp-Per-Row BF16 GEMV (Wave32 + Wave64 portable!)
//    Fixed kRowsPerBlock = 8 -> identical grid arithmetic on host & device!
// ============================================================================
template <int OUT_F32>
__global__ __launch_bounds__(256)
void gemm_bf16_small_m_gemv_kernel(
    const uint16_t* __restrict__ A,
    int32_t a_stride,
    int32_t a_col_offset,
    const uint16_t* __restrict__ B,
    void*           __restrict__ C_out,
    int32_t M, int32_t N, int32_t K
) {
    constexpr int kRowsPerBlock = 8;
    constexpr int kWaves = kWavesPerBlock<256>;
    const int tid  = int(threadIdx.x);
    const int wave = tid >> kWarpShift;
    const int lane = tid & kWarpMask;
    const int row0 = int(blockIdx.x) * kRowsPerBlock;

    for (int r = wave; r < kRowsPerBlock; r += kWaves) {
        const int row = row0 + r;
        if (row >= N) break;

        float acc[8];
        #pragma unroll
        for (int m = 0; m < 8; ++m) acc[m] = 0.0f;

        const uint16_t* b_row = B + int64_t(row) * K;
        for (int k = lane; k < K; k += kWarpSize) {
            const float bv = bf16_to_f32(b_row[k]);
            for (int m = 0; m < M; ++m) {
                acc[m] = fmaf(bf16_to_f32(A[int64_t(m) * a_stride + a_col_offset + k]), bv, acc[m]);
            }
        }

        for (int m = 0; m < M; ++m) {
            const float sum = warp_sum_f32(acc[m]);
            if (lane == 0) {
                if constexpr (OUT_F32) {
                    static_cast<float*>(C_out)[int64_t(m) * N + row] = sum;
                } else {
                    static_cast<uint16_t*>(C_out)[int64_t(m) * N + row] = f32_to_bf16_rne(sum);
                }
            }
        }
    }
}

// ============================================================================
// 2. General Tiled Shared-Memory BF16 GEMM (M > 8, arbitrary K/N/stride!)
//    TILE_M = 16, TILE_N = 16, TILE_K = 32, 256 threads (16x16), 0 bank conflicts.
// ============================================================================
template <int OUT_F32>
__global__ __launch_bounds__(256)
void gemm_bf16_tiled_kernel(
    const uint16_t* __restrict__ A,
    int32_t a_stride,
    int32_t a_col_offset,
    const uint16_t* __restrict__ B,
    void*           __restrict__ C_out,
    int32_t M, int32_t N, int32_t K
) {
    constexpr int TM = 16;
    constexpr int TN = 16;
    constexpr int TK = 32;

    const int tid = int(threadIdx.x);
    const int lm  = tid >> 4; // 0..15
    const int ln  = tid & 15; // 0..15
    const int m_base = int(blockIdx.x) * TM;
    const int gm     = m_base + lm;

    __shared__ float s_A[TM][TK + 1];
    __shared__ float s_B[TN][TK + 1];

    const int n_tiles = (N + TN - 1) / TN;
    for (int nt = int(blockIdx.y); nt < n_tiles; nt += int(gridDim.y)) {
        const int n_base = nt * TN;
        const int gn     = n_base + ln;
        float acc = 0.0f;

        for (int kb = 0; kb < K; kb += TK) {
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int k_loc = p * 16 + ln;
                const int gk    = kb + k_loc;
                s_A[lm][k_loc] = (gm < M && gk < K)
                    ? bf16_to_f32(A[int64_t(gm) * a_stride + a_col_offset + gk])
                    : 0.0f;
                const int bn = n_base + lm;
                s_B[lm][k_loc] = (bn < N && gk < K)
                    ? bf16_to_f32(B[int64_t(bn) * K + gk])
                    : 0.0f;
            }
            __syncthreads();

            #pragma unroll
            for (int k = 0; k < TK; ++k) {
                acc = fmaf(s_A[lm][k], s_B[ln][k], acc);
            }
            __syncthreads();
        }

        if (gm < M && gn < N) {
            if constexpr (OUT_F32) {
                static_cast<float*>(C_out)[int64_t(gm) * N + gn] = acc;
            } else {
                static_cast<uint16_t*>(C_out)[int64_t(gm) * N + gn] = f32_to_bf16_rne(acc);
            }
        }
    }
}

// ============================================================================
// 3. Portable BF16 -> FP32 LM-Head Local Greedy Argmax (SEC 7C >65535 vocab safe!)
// ============================================================================
__global__ __launch_bounds__(256)
void lm_head_greedy_argmax_bf16_kernel(
    const uint16_t* __restrict__ x_bf16,
    const uint16_t* __restrict__ lm_head_bf16,
    uint64_t*       __restrict__ row_best_u64,
    int32_t T,
    int32_t hidden_size,
    int32_t vocab_local,
    int32_t vocab_offset
) {
    constexpr int kWaves = kWavesPerBlock<256>;
    const int tok  = int(blockIdx.x);
    if (tok >= T) return;

    const int tid  = int(threadIdx.x);
    const int wave = tid >> kWarpShift;
    const int lane = tid & kWarpMask;

    const uint16_t* x_row = x_bf16 + int64_t(tok) * hidden_size;
    uint64_t best = 0ULL;

    const int v_start  = int(blockIdx.y) * kWaves + wave;
    const int v_stride = int(gridDim.y) * kWaves;
    for (int v = v_start; v < vocab_local; v += v_stride) {
        const uint16_t* w_row = lm_head_bf16 + int64_t(v) * hidden_size;
        float acc = 0.0f;
        for (int k = lane; k < hidden_size; k += kWarpSize) {
            acc = fmaf(bf16_to_f32(x_row[k]), bf16_to_f32(w_row[k]), acc);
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

} // namespace

// ============================================================================
// Public Generic Entry Points (4 ops)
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
    (void)nt_weights;
    if (M <= 0 || N <= 0 || K <= 0 || A_bf16 == nullptr || B_bf16 == nullptr || C_out == nullptr) return;

    const uint16_t* A = static_cast<const uint16_t*>(A_bf16);
    const uint16_t* B = static_cast<const uint16_t*>(B_bf16);

    if (M <= 8) {
        const dim3 grid(static_cast<unsigned>((N + 7) / 8));
        if (out_is_f32) {
            gemm_bf16_small_m_gemv_kernel<1><<<grid, 256, 0, stream>>>(A, a_stride, a_col_offset, B, C_out, M, N, K);
        } else {
            gemm_bf16_small_m_gemv_kernel<0><<<grid, 256, 0, stream>>>(A, a_stride, a_col_offset, B, C_out, M, N, K);
        }
        return;
    }

    const int32_t m_tiles = (M + 15) / 16;
    const int32_t n_tiles = (N + 15) / 16;
    const unsigned gy = static_cast<unsigned>((n_tiles > 65535) ? 65535 : n_tiles);
    const dim3 grid(static_cast<unsigned>(m_tiles), gy);
    if (out_is_f32) {
        gemm_bf16_tiled_kernel<1><<<grid, 256, 0, stream>>>(A, a_stride, a_col_offset, B, C_out, M, N, K);
    } else {
        gemm_bf16_tiled_kernel<0><<<grid, 256, 0, stream>>>(A, a_stride, a_col_offset, B, C_out, M, N, K);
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
    generic::sybila_gemm_bf16_small_m_strided(A_bf16, K, 0, B_bf16, C_out, M, N, K, out_is_f32, nt_weights, stream);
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
    if (num_tokens <= 0 || hidden_size <= 0 || vocab_local <= 0 ||
        x_bf16 == nullptr || lm_head_bf16 == nullptr || row_best_u64 == nullptr) return;

    int32_t v_blocks = (vocab_local + 3) / 4;
    if (v_blocks > 65535) v_blocks = 65535;
    if (v_blocks < 1) v_blocks = 1;
    const dim3 grid(static_cast<unsigned>(num_tokens), static_cast<unsigned>(v_blocks));
    lm_head_greedy_argmax_bf16_kernel<<<grid, 256, 0, stream>>>(
        static_cast<const uint16_t*>(x_bf16),
        static_cast<const uint16_t*>(lm_head_bf16),
        row_best_u64, num_tokens, hidden_size, vocab_local, vocab_offset);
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
    if (num_tokens <= 0 || hidden_size <= 0 || vocab_local <= 0 ||
        x_bf16 == nullptr || lm_head_bf16 == nullptr || out_logits_f32 == nullptr) return;
    generic::sybila_gemm_bf16_small_m(
        x_bf16, lm_head_bf16, out_logits_f32,
        num_tokens, vocab_local, hidden_size, /*out_is_f32=*/1, /*nt_weights=*/1, stream);
}

} // namespace sybila::kernels::generic
