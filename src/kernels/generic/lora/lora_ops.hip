// ============================================================================
// sybila_core (generic): Portable Wave32/Wave64 Dynamic Multi-LoRA Kernels
//
// Ops:
//   - sybila_lora_shrink_bf16      : tmp_f32[t, r] = scale_s * dot(x[t, :], A_s[r, :])
//   - sybila_lora_expand_add_bf16  : y[t, col_off + n] += dot(tmp_f32[t, :], B_s[n, :])
//   - sybila_lora_merge_bf16       : W[n, k] += scale * dot(B[n, :], A[:, k])
//
// Guarantees:
//   - 100% portable pure HIP (Wave32 + Wave64), ZERO inline ASM, ZERO spills.
//   - Strictly IEEE-754 RNE BF16 conversion, FP32 accumulation.
//   - 100% hipGraph-capturable; skips tok_lora_slots[t] < 0 or null ptrs cleanly.
// ============================================================================

#include "kernels/api/kernel_ops.hpp"
#include "kernels/core/arch_traits.cuh"
#include "kernels/core/math_safe.cuh"

#include <cstdint>

namespace sybila::kernels::generic {
namespace {

using core::bf16_to_f32;
using core::f32_to_bf16_rne;
using core::kWarpMask;
using core::kWarpShift;
using core::kWarpSize;
using core::kWavesPerBlock;
using core::warp_sum_f32;

// ----------------------------------------------------------------------------
// 1. Punica / S-LoRA Shrink: tmp_f32[t, r] = scale * dot(x_bf16[t, :], A_s[r, :])
//    Grid: (num_tokens, ceil(max_rank / kWaves)), Block: 256
// ----------------------------------------------------------------------------
__global__ __launch_bounds__(256)
void lora_shrink_bf16_kernel(
    const uint16_t*     __restrict__ x_bf16,
    int32_t                          x_stride,
    int32_t                          x_col_offset,
    const void* const*  __restrict__ a_ptrs,
    const int32_t*      __restrict__ slot_ranks,
    const float*        __restrict__ slot_scales,
    const int32_t*      __restrict__ tok_lora_slots,
    float*              __restrict__ tmp_f32,
    int32_t                          num_tokens,
    int32_t                          in_dim,
    int32_t                          max_slots,
    int32_t                          max_rank
) {
    constexpr int kWaves = kWavesPerBlock<256>;
    const int tok  = int(blockIdx.x);
    if (tok >= num_tokens) return;

    const int tid  = int(threadIdx.x);
    const int wave = tid >> kWarpShift;
    const int lane = tid & kWarpMask;
    const int r    = int(blockIdx.y) * kWaves + wave;
    if (r >= max_rank) return;

    const int32_t slot = tok_lora_slots[tok];
    if (slot < 0 || slot >= max_slots) {
        if (lane == 0) tmp_f32[int64_t(tok) * max_rank + r] = 0.0f;
        return;
    }

    const int32_t rank_s = slot_ranks[slot];
    const uint16_t* a_mat = static_cast<const uint16_t*>(a_ptrs[slot]);
    if (a_mat == nullptr || r >= rank_s) {
        if (lane == 0) tmp_f32[int64_t(tok) * max_rank + r] = 0.0f;
        return;
    }

    const uint16_t* x_row = x_bf16 + int64_t(tok) * x_stride + x_col_offset;
    const uint16_t* a_row = a_mat + int64_t(r) * in_dim;

    float acc = 0.0f;
    for (int k = lane; k < in_dim; k += kWarpSize) {
        acc = fmaf(bf16_to_f32(x_row[k]), bf16_to_f32(a_row[k]), acc);
    }
    const float sum = warp_sum_f32(acc);
    if (lane == 0) {
        tmp_f32[int64_t(tok) * max_rank + r] = sum * slot_scales[slot];
    }
}

// ----------------------------------------------------------------------------
// 2. Punica / S-LoRA Expand & In-Place Add:
//    y_out[t, y_col_offset + n] += dot(tmp_f32[t, 0..rank_s), B_s[n, 0..rank_s))
//    Grid: (num_tokens, ceil(out_dim / 256)), Block: 256
// ----------------------------------------------------------------------------
template <int Y_IS_F32>
__global__ __launch_bounds__(256)
void lora_expand_add_kernel(
    const float*        __restrict__ tmp_f32,
    const void* const*  __restrict__ b_ptrs,
    const int32_t*      __restrict__ slot_ranks,
    const int32_t*      __restrict__ tok_lora_slots,
    void*               __restrict__ y_out,
    int32_t                          y_stride,
    int32_t                          y_col_offset,
    int32_t                          num_tokens,
    int32_t                          out_dim,
    int32_t                          max_slots,
    int32_t                          max_rank
) {
    const int tok = int(blockIdx.x);
    if (tok >= num_tokens) return;

    const int32_t slot = tok_lora_slots[tok];
    if (slot < 0 || slot >= max_slots) return;

    const uint16_t* b_mat = static_cast<const uint16_t*>(b_ptrs[slot]);
    const int32_t   rank_s = slot_ranks[slot];
    if (b_mat == nullptr || rank_s <= 0) return;

    // Cache token's tiny rank vector tmp_f32[tok, 0..rank_s) into LDS once per block
    __shared__ float s_tmp[256];
    const float* t_row = tmp_f32 + int64_t(tok) * max_rank;
    const int lim_r = (rank_s < 256) ? rank_s : 256;
    for (int r = int(threadIdx.x); r < lim_r; r += 256) {
        s_tmp[r] = t_row[r];
    }
    __syncthreads();

    const int n = int(blockIdx.y) * 256 + int(threadIdx.x);
    if (n >= out_dim) return;

    const uint16_t* b_row = b_mat + int64_t(n) * rank_s;
    float acc = 0.0f;
    for (int r = 0; r < lim_r; ++r) {
        acc = fmaf(s_tmp[r], bf16_to_f32(b_row[r]), acc);
    }
    for (int r = lim_r; r < rank_s; ++r) {
        acc = fmaf(t_row[r], bf16_to_f32(b_row[r]), acc);
    }

    const int64_t out_idx = int64_t(tok) * y_stride + y_col_offset + n;
    if constexpr (Y_IS_F32) {
        static_cast<float*>(y_out)[out_idx] += acc;
    } else {
        uint16_t* y_bf16 = static_cast<uint16_t*>(y_out);
        y_bf16[out_idx] = f32_to_bf16_rne(bf16_to_f32(y_bf16[out_idx]) + acc);
    }
}

// ----------------------------------------------------------------------------
// 3. Static Merge-on-Load Kernel (--lora-merge):
//    W_bf16[n, k] += scale * sum_{r=0..rank-1} B[n, r] * A[r, k]
//    Grid: (ceil(in_dim / 256), out_dim), Block: 256
// ----------------------------------------------------------------------------
__global__ __launch_bounds__(256)
void lora_merge_bf16_kernel(
    uint16_t*       __restrict__ w_bf16,
    const uint16_t* __restrict__ a_bf16,
    const uint16_t* __restrict__ b_bf16,
    int32_t                      out_dim,
    int32_t                      in_dim,
    int32_t                      rank,
    float                        scale
) {
    const int n = int(blockIdx.y);
    const int k = int(blockIdx.x) * 256 + int(threadIdx.x);
    if (n >= out_dim || k >= in_dim) return;

    const uint16_t* b_row = b_bf16 + int64_t(n) * rank;
    float acc = 0.0f;
    for (int r = 0; r < rank; ++r) {
        acc = fmaf(bf16_to_f32(b_row[r]), bf16_to_f32(a_bf16[int64_t(r) * in_dim + k]), acc);
    }
    const int64_t idx = int64_t(n) * in_dim + k;
    w_bf16[idx] = f32_to_bf16_rne(bf16_to_f32(w_bf16[idx]) + acc * scale);
}

} // namespace

void sybila_lora_shrink_bf16(
    const void*        x_bf16,
    int32_t            x_stride,
    int32_t            x_col_offset,
    const void* const* a_ptrs_dev,
    const int32_t*     slot_ranks_dev,
    const float*       slot_scales_dev,
    const int32_t*     tok_lora_slots_dev,
    float*             tmp_f32,
    int32_t            num_tokens,
    int32_t            in_dim,
    int32_t            max_slots,
    int32_t            max_rank,
    hipStream_t        stream
) {
    if (num_tokens <= 0 || in_dim <= 0 || max_slots <= 0 || max_rank <= 0 ||
        x_bf16 == nullptr || a_ptrs_dev == nullptr || slot_ranks_dev == nullptr ||
        slot_scales_dev == nullptr || tok_lora_slots_dev == nullptr || tmp_f32 == nullptr) {
        return;
    }
    constexpr int kWaves = kWavesPerBlock<256>;
    const dim3 grid(static_cast<unsigned>(num_tokens),
                    static_cast<unsigned>((max_rank + kWaves - 1) / kWaves));
    lora_shrink_bf16_kernel<<<grid, 256, 0, stream>>>(
        static_cast<const uint16_t*>(x_bf16), x_stride, x_col_offset,
        a_ptrs_dev, slot_ranks_dev, slot_scales_dev, tok_lora_slots_dev,
        tmp_f32, num_tokens, in_dim, max_slots, max_rank);
}

void sybila_lora_expand_add_bf16(
    const float*       tmp_f32,
    const void* const* b_ptrs_dev,
    const int32_t*     slot_ranks_dev,
    const int32_t*     tok_lora_slots_dev,
    void*              y_out,
    int32_t            y_stride,
    int32_t            y_col_offset,
    int32_t            num_tokens,
    int32_t            out_dim,
    int32_t            max_slots,
    int32_t            max_rank,
    int32_t            y_is_f32,
    hipStream_t        stream
) {
    if (num_tokens <= 0 || out_dim <= 0 || max_slots <= 0 || max_rank <= 0 ||
        tmp_f32 == nullptr || b_ptrs_dev == nullptr || slot_ranks_dev == nullptr ||
        tok_lora_slots_dev == nullptr || y_out == nullptr) {
        return;
    }
    const dim3 grid(static_cast<unsigned>(num_tokens),
                    static_cast<unsigned>((out_dim + 255) / 256));
    if (y_is_f32) {
        lora_expand_add_kernel<1><<<grid, 256, 0, stream>>>(
            tmp_f32, b_ptrs_dev, slot_ranks_dev, tok_lora_slots_dev,
            y_out, y_stride, y_col_offset, num_tokens, out_dim, max_slots, max_rank);
    } else {
        lora_expand_add_kernel<0><<<grid, 256, 0, stream>>>(
            tmp_f32, b_ptrs_dev, slot_ranks_dev, tok_lora_slots_dev,
            y_out, y_stride, y_col_offset, num_tokens, out_dim, max_slots, max_rank);
    }
}

void sybila_lora_merge_bf16(
    void*       w_bf16,
    const void* a_bf16,
    const void* b_bf16,
    int32_t     out_dim,
    int32_t     in_dim,
    int32_t     rank,
    float       scale,
    hipStream_t stream
) {
    if (out_dim <= 0 || in_dim <= 0 || rank <= 0 ||
        w_bf16 == nullptr || a_bf16 == nullptr || b_bf16 == nullptr) {
        return;
    }
    const dim3 grid(static_cast<unsigned>((in_dim + 255) / 256),
                    static_cast<unsigned>(out_dim));
    lora_merge_bf16_kernel<<<grid, 256, 0, stream>>>(
        static_cast<uint16_t*>(w_bf16),
        static_cast<const uint16_t*>(a_bf16),
        static_cast<const uint16_t*>(b_bf16),
        out_dim, in_dim, rank, scale);
}

} // namespace sybila::kernels::generic
