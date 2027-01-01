// ============================================================================
// sybila_core (generic): Portable Pure-HIP FP8 Block-128 MoE & Shared Expert
//
// 100% Portable (CDNA2/3/4 Wave64 + RDNA3/4 Wave32):
//   - ZERO MFMA, ZERO inline assembly, ZERO hardcoded Wave64.
//   - 256/256 bit-exact OCP FP8 E4M3FN decode (all 14 subnormals preserved!).
//   - Slot/tile mapped to grid.x (SEC 7B: safe for >65535 slots!).
//   - Shared expert gate multiply + fused BF16 shared expert for ANY hidden_size.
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
using core::block_sum_f32;
using core::f32_to_bf16_rne;
using core::fp8_e4m3fn_to_f32;
using core::kWarpMask;
using core::kWarpShift;
using core::kWarpSize;
using core::kWavesPerBlock;
using core::safe_sigmoid_f32;
using core::safe_silu_f32;
using core::warp_sum_f32;

// ============================================================================
// 1. Decode FP8 Block-128 G1 + SwiGLU (slot on blockIdx.x -> SEC 7B safe!)
// ============================================================================
__global__ __launch_bounds__(256)
void moe_fp8_g1_swiglu_kernel(
    const uint16_t* __restrict__ x_bf16,
    const uint8_t*  __restrict__ w13_fp8,
    const float*    __restrict__ s13_f32,
    const int32_t*  __restrict__ topk_ids,
    uint16_t*       __restrict__ inter_bf16,
    int32_t hidden_size,
    int32_t inter_local,
    int32_t n_sc_l,
    int32_t topk
) {
    constexpr int kRowsPerBlock = 8;
    constexpr int kWaves = kWavesPerBlock<256>;
    const int slot = int(blockIdx.x);
    const int n0   = int(blockIdx.y) * kRowsPerBlock;
    const int tid  = int(threadIdx.x);
    const int wave = tid >> kWarpShift;
    const int lane = tid & kWarpMask;

    const int e = topk_ids[slot];
    if (e < 0) return;

    const int tok        = slot / topk;
    const int num_k_blks = (hidden_size + 127) >> 7;
    const uint16_t* x_row  = x_bf16 + int64_t(tok) * hidden_size;
    const uint8_t*  exp_w  = w13_fp8 + int64_t(e) * (2 * inter_local) * hidden_size;

    for (int r = wave; r < kRowsPerBlock; r += kWaves) {
        const int n = n0 + r;
        if (n >= inter_local) break;

        int n_blk = (n_sc_l > 1) ? (n >> 7) : 0;
        if (n_blk >= n_sc_l) n_blk = n_sc_l - 1;
        const uint8_t* wg_row = exp_w + int64_t(n) * hidden_size;
        const uint8_t* wu_row = exp_w + int64_t(inter_local + n) * hidden_size;
        const float*   sg_ptr = s13_f32 + (int64_t(e) * (2 * n_sc_l) + n_blk) * num_k_blks;
        const float*   su_ptr = s13_f32 + (int64_t(e) * (2 * n_sc_l) + n_sc_l + n_blk) * num_k_blks;

        float g_tot = 0.0f, u_tot = 0.0f;
        for (int k = lane; k < hidden_size; k += kWarpSize) {
            const int kb = k >> 7;
            const float xv = bf16_to_f32(x_row[k]);
            g_tot = fmaf(xv * fp8_e4m3fn_to_f32(wg_row[k]), sg_ptr[kb], g_tot);
            u_tot = fmaf(xv * fp8_e4m3fn_to_f32(wu_row[k]), su_ptr[kb], u_tot);
        }
        g_tot = warp_sum_f32(g_tot);
        u_tot = warp_sum_f32(u_tot);

        if (lane == 0) {
            inter_bf16[int64_t(slot) * inter_local + n] = f32_to_bf16_rne(safe_silu_f32(g_tot) * u_tot);
        }
    }
}

// ============================================================================
// 2. Decode FP8 Block-128 G2 + Deterministic Reduce (ZERO atomicAdd)
//    EP contract: skips eid < 0 without weight reads; ALWAYS writes 0.0f to
//    out_f32[tok, :] when all topk experts for tok are < 0.
// ============================================================================
__global__ __launch_bounds__(256)
void moe_fp8_g2_reduce_kernel(
    const uint16_t* __restrict__ inter_bf16,
    const uint8_t*  __restrict__ w2_fp8,
    const float*    __restrict__ s2_f32,
    const int32_t*  __restrict__ topk_ids,
    const float*    __restrict__ topk_weights,
    float*          __restrict__ out_f32,
    int32_t hidden_size,
    int32_t inter_local,
    int32_t n_sc_l,
    int32_t topk
) {
    constexpr int kRowsPerBlock = 8;
    constexpr int kWaves = kWavesPerBlock<256>;
    const int tok  = int(blockIdx.x);
    const int n0   = int(blockIdx.y) * kRowsPerBlock;
    const int tid  = int(threadIdx.x);
    const int wave = tid >> kWarpShift;
    const int lane = tid & kWarpMask;

    const int h_sc = (hidden_size + 127) >> 7;
    const int32_t* tok_ids = topk_ids     + int64_t(tok) * topk;
    const float*   tok_w   = topk_weights + int64_t(tok) * topk;

    for (int r = wave; r < kRowsPerBlock; r += kWaves) {
        const int n = n0 + r;
        if (n >= hidden_size) break;
        const int n_blk = n >> 7;

        float acc = 0.0f;
        for (int ks = 0; ks < topk; ++ks) {
            const int e = tok_ids[ks];
            if (e < 0) continue;
            const float rw = tok_w[ks];
            const uint16_t* x_row = inter_bf16 + (int64_t(tok) * topk + ks) * inter_local;
            const uint8_t*  w_row = w2_fp8 + (int64_t(e) * hidden_size + n) * inter_local;
            const float*    s_row = s2_f32 + (int64_t(e) * h_sc + n_blk) * n_sc_l;

            float k_dot = 0.0f;
            for (int k = lane; k < inter_local; k += kWarpSize) {
                const int kb = k >> 7;
                const float sc = s_row[(kb < n_sc_l) ? kb : (n_sc_l - 1)];
                k_dot = fmaf(bf16_to_f32(x_row[k]) * fp8_e4m3fn_to_f32(w_row[k]), sc, k_dot);
            }
            acc = fmaf(rw, k_dot, acc);
        }
        acc = warp_sum_f32(acc);
        if (lane == 0) out_f32[int64_t(tok) * hidden_size + n] = acc;
    }
}

// ============================================================================
// 3. Grouped FP8 Block-128 G1 + SwiGLU (tile_m clamped <= 32)
// ============================================================================
__global__ __launch_bounds__(256)
void moe_fp8_grouped_g1_swiglu_kernel(
    const uint16_t* __restrict__ x_bf16,
    const uint8_t*  __restrict__ w13_fp8,
    const float*    __restrict__ s13_f32,
    const int32_t*  __restrict__ sorted_slots,
    const int32_t*  __restrict__ tile_exp_id,
    const int32_t*  __restrict__ tile_start,
    const int32_t*  __restrict__ tile_count,
    const int32_t*  __restrict__ num_tiles_dev,
    uint16_t*       __restrict__ inter_bf16,
    int32_t hidden_size,
    int32_t inter_local,
    int32_t n_sc_l,
    int32_t topk
) {
    constexpr int kRowsPerBlock = 8;
    constexpr int kWaves = kWavesPerBlock<256>;
    const int bid = int(blockIdx.x);
    if (bid >= num_tiles_dev[0]) return;

    const int e       = tile_exp_id[bid];
    const int t_start = tile_start[bid];
    int       t_cnt   = tile_count[bid];
    if (e < 0 || t_cnt <= 0) return;
    if (t_cnt > 32) t_cnt = 32;

    const int tid  = int(threadIdx.x);
    const int wave = tid >> kWarpShift;
    const int lane = tid & kWarpMask;
    const int n0   = int(blockIdx.y) * kRowsPerBlock;
    const int num_k_blks = (hidden_size + 127) >> 7;
    const uint8_t* exp_w = w13_fp8 + int64_t(e) * (2 * inter_local) * hidden_size;

    __shared__ int32_t s_slots[32];
    __shared__ int32_t s_tok[32];
    if (tid < 32) {
        const int32_t sl = (tid < t_cnt) ? sorted_slots[t_start + tid] : -1;
        s_slots[tid] = sl;
        s_tok[tid]   = (sl >= 0) ? (sl / topk) : -1;
    }
    __syncthreads();

    for (int r = wave; r < kRowsPerBlock; r += kWaves) {
        const int n = n0 + r;
        if (n >= inter_local) break;

        int n_blk = (n_sc_l > 1) ? (n >> 7) : 0;
        if (n_blk >= n_sc_l) n_blk = n_sc_l - 1;
        const uint8_t* wg_row = exp_w + int64_t(n) * hidden_size;
        const uint8_t* wu_row = exp_w + int64_t(inter_local + n) * hidden_size;
        const float*   sg_ptr = s13_f32 + (int64_t(e) * (2 * n_sc_l) + n_blk) * num_k_blks;
        const float*   su_ptr = s13_f32 + (int64_t(e) * (2 * n_sc_l) + n_sc_l + n_blk) * num_k_blks;

        for (int m0 = 0; m0 < t_cnt; m0 += 8) {
            const int mc = (t_cnt - m0 < 8) ? (t_cnt - m0) : 8;
            float g_acc[8], u_acc[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) { g_acc[i] = 0.0f; u_acc[i] = 0.0f; }

            for (int k = lane; k < hidden_size; k += kWarpSize) {
                const int kb = k >> 7;
                const float wg_s = fp8_e4m3fn_to_f32(wg_row[k]) * sg_ptr[kb];
                const float wu_s = fp8_e4m3fn_to_f32(wu_row[k]) * su_ptr[kb];
                for (int i = 0; i < mc; ++i) {
                    const int tok = s_tok[m0 + i];
                    if (tok >= 0) {
                        const float xv = bf16_to_f32(x_bf16[int64_t(tok) * hidden_size + k]);
                        g_acc[i] = fmaf(xv, wg_s, g_acc[i]);
                        u_acc[i] = fmaf(xv, wu_s, u_acc[i]);
                    }
                }
            }
            for (int i = 0; i < mc; ++i) {
                const float g = warp_sum_f32(g_acc[i]);
                const float u = warp_sum_f32(u_acc[i]);
                const int sl = s_slots[m0 + i];
                if (lane == 0 && sl >= 0) {
                    inter_bf16[int64_t(sl) * inter_local + n] = f32_to_bf16_rne(safe_silu_f32(g) * u);
                }
            }
        }
    }
}

// ============================================================================
// 4. Grouped FP8 Block-128 G2 + Weighted Atomic Reduce
//    NOTE: Caller MUST hipMemsetAsync(out_f32, 0, ...) beforehand.
//    num_tiles_dev[0] == 0 is a guaranteed clean no-op (EP zero-match safe).
// ============================================================================
__global__ __launch_bounds__(256)
void moe_fp8_grouped_g2_reduce_kernel(
    const uint16_t* __restrict__ inter_bf16,
    const uint8_t*  __restrict__ w2_fp8,
    const float*    __restrict__ s2_f32,
    const int32_t*  __restrict__ sorted_slots,
    const float*    __restrict__ topk_weights,
    const int32_t*  __restrict__ tile_exp_id,
    const int32_t*  __restrict__ tile_start,
    const int32_t*  __restrict__ tile_count,
    const int32_t*  __restrict__ num_tiles_dev,
    float*          __restrict__ out_f32,
    int32_t hidden_size,
    int32_t inter_local,
    int32_t n_sc_l,
    int32_t topk
) {
    constexpr int kRowsPerBlock = 8;
    constexpr int kWaves = kWavesPerBlock<256>;
    const int bid = int(blockIdx.x);
    if (bid >= num_tiles_dev[0]) return;

    const int e       = tile_exp_id[bid];
    const int t_start = tile_start[bid];
    int       t_cnt   = tile_count[bid];
    if (e < 0 || t_cnt <= 0) return;
    if (t_cnt > 32) t_cnt = 32;

    const int tid  = int(threadIdx.x);
    const int wave = tid >> kWarpShift;
    const int lane = tid & kWarpMask;
    const int n0   = int(blockIdx.y) * kRowsPerBlock;
    const int h_sc = (hidden_size + 127) >> 7;

    __shared__ int32_t s_slots[32];
    __shared__ int32_t s_tok[32];
    __shared__ float   s_tw[32];
    if (tid < 32) {
        const int32_t sl = (tid < t_cnt) ? sorted_slots[t_start + tid] : -1;
        s_slots[tid] = sl;
        s_tok[tid]   = (sl >= 0) ? (sl / topk) : -1;
        s_tw[tid]    = (sl >= 0) ? topk_weights[sl] : 0.0f;
    }
    __syncthreads();

    for (int r = wave; r < kRowsPerBlock; r += kWaves) {
        const int n = n0 + r;
        if (n >= hidden_size) break;
        const int n_blk = n >> 7;
        const uint8_t* w_row = w2_fp8 + (int64_t(e) * hidden_size + n) * inter_local;
        const float*   s_row = s2_f32 + (int64_t(e) * h_sc + n_blk) * n_sc_l;

        for (int m0 = 0; m0 < t_cnt; m0 += 8) {
            const int mc = (t_cnt - m0 < 8) ? (t_cnt - m0) : 8;
            float acc[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) acc[i] = 0.0f;

            for (int k = lane; k < inter_local; k += kWarpSize) {
                const int kb = k >> 7;
                const float sc = s_row[(kb < n_sc_l) ? kb : (n_sc_l - 1)];
                const float ws = fp8_e4m3fn_to_f32(w_row[k]) * sc;
                for (int i = 0; i < mc; ++i) {
                    const int sl = s_slots[m0 + i];
                    if (sl >= 0) {
                        acc[i] = fmaf(bf16_to_f32(inter_bf16[int64_t(sl) * inter_local + k]), ws, acc[i]);
                    }
                }
            }
            for (int i = 0; i < mc; ++i) {
                const float sum = warp_sum_f32(acc[i]);
                const int tok = s_tok[m0 + i];
                if (lane == 0 && tok >= 0) {
                    atomicAdd(&out_f32[int64_t(tok) * hidden_size + n], sum * s_tw[m0 + i]);
                }
            }
        }
    }
}

// ============================================================================
// 5. Shared Expert Gate Multiply & Fused BF16 Shared Expert
// ============================================================================
__global__ __launch_bounds__(256)
void shared_expert_gate_mul_kernel(
    const uint16_t* __restrict__ x_bf16,
    const uint16_t* __restrict__ gate_w_bf16,
    uint16_t*       __restrict__ shared_out_bf16,
    int32_t hidden_size
) {
    __shared__ float s_wave[kWavesPerBlock<256>];
    const int tok = int(blockIdx.x);
    const int tid = int(threadIdx.x);

    const uint16_t* x_row = x_bf16 + int64_t(tok) * hidden_size;
    float dot = 0.0f;
    for (int d = tid; d < hidden_size; d += 256) {
        dot = fmaf(bf16_to_f32(x_row[d]), bf16_to_f32(gate_w_bf16[d]), dot);
    }
    const float g = safe_sigmoid_f32(block_sum_f32<256>(dot, s_wave));

    uint16_t* o_row = shared_out_bf16 + int64_t(tok) * hidden_size;
    for (int d = tid; d < hidden_size; d += 256) {
        o_row[d] = f32_to_bf16_rne(bf16_to_f32(o_row[d]) * g);
    }
}

__global__ __launch_bounds__(256)
void shared_gu_swiglu_kernel(
    const uint16_t* __restrict__ x_bf16,
    const uint16_t* __restrict__ shared_gu_bf16,
    uint16_t*       __restrict__ inter_scratch,
    int32_t num_tokens,
    int32_t hidden_size,
    int32_t inter_local
) {
    constexpr int kRowsPerBlock = 8;
    constexpr int kWaves = kWavesPerBlock<256>;
    const int tok  = int(blockIdx.x);
    const int n0   = int(blockIdx.y) * kRowsPerBlock;
    const int tid  = int(threadIdx.x);
    const int wave = tid >> kWarpShift;
    const int lane = tid & kWarpMask;
    if (tok >= num_tokens) return;

    const uint16_t* x_row = x_bf16 + int64_t(tok) * hidden_size;
    for (int r = wave; r < kRowsPerBlock; r += kWaves) {
        const int n = n0 + r;
        if (n >= inter_local) break;

        const uint16_t* g_row = shared_gu_bf16 + int64_t(n) * hidden_size;
        const uint16_t* u_row = shared_gu_bf16 + int64_t(inter_local + n) * hidden_size;
        float g_acc = 0.0f, u_acc = 0.0f;
        for (int k = lane; k < hidden_size; k += kWarpSize) {
            const float xv = bf16_to_f32(x_row[k]);
            g_acc = fmaf(xv, bf16_to_f32(g_row[k]), g_acc);
            u_acc = fmaf(xv, bf16_to_f32(u_row[k]), u_acc);
        }
        g_acc = warp_sum_f32(g_acc);
        u_acc = warp_sum_f32(u_acc);
        if (lane == 0) {
            inter_scratch[int64_t(tok) * inter_local + n] = f32_to_bf16_rne(safe_silu_f32(g_acc) * u_acc);
        }
    }
}

} // namespace

// ============================================================================
// Public Generic Entry Points (6 ops)
// ============================================================================

void sybila_moe_fp8_g1_swiglu(
    const void*    x_bf16,
    const uint8_t* w13_fp8,
    const float*   s13_f32,
    const int32_t* topk_ids,
    void*          inter_bf16,
    int32_t        num_tokens,
    int32_t        hidden_size,
    int32_t        inter_local,
    int32_t        n_sc_l,
    int32_t        topk,
    hipStream_t    stream
) {
    if (num_tokens <= 0 || inter_local <= 0 || hidden_size <= 0 || n_sc_l <= 0 || topk <= 0 ||
        x_bf16 == nullptr || w13_fp8 == nullptr || s13_f32 == nullptr || topk_ids == nullptr || inter_bf16 == nullptr) return;
    const int64_t total_slots = int64_t(num_tokens) * int64_t(topk);
    if (total_slots <= 0 || total_slots > 0x7FFFFFFFLL) return;

    const dim3 grid(static_cast<unsigned>(total_slots), static_cast<unsigned>((inter_local + 7) / 8));
    moe_fp8_g1_swiglu_kernel<<<grid, 256, 0, stream>>>(
        static_cast<const uint16_t*>(x_bf16), w13_fp8, s13_f32, topk_ids,
        static_cast<uint16_t*>(inter_bf16), hidden_size, inter_local, n_sc_l, topk);
}

void sybila_moe_fp8_g2_reduce(
    const void*    inter_bf16,
    const uint8_t* w2_fp8,
    const float*   s2_f32,
    const int32_t* topk_ids,
    const float*   topk_weights,
    float*         out_f32,
    int32_t        num_tokens,
    int32_t        hidden_size,
    int32_t        inter_local,
    int32_t        n_sc_l,
    int32_t        topk,
    hipStream_t    stream
) {
    if (num_tokens <= 0 || inter_local <= 0 || hidden_size <= 0 || n_sc_l <= 0 || topk <= 0 ||
        inter_bf16 == nullptr || w2_fp8 == nullptr || s2_f32 == nullptr ||
        topk_ids == nullptr || topk_weights == nullptr || out_f32 == nullptr) return;

    const dim3 grid(static_cast<unsigned>(num_tokens), static_cast<unsigned>((hidden_size + 7) / 8));
    moe_fp8_g2_reduce_kernel<<<grid, 256, 0, stream>>>(
        static_cast<const uint16_t*>(inter_bf16), w2_fp8, s2_f32, topk_ids, topk_weights,
        out_f32, hidden_size, inter_local, n_sc_l, topk);
}

void sybila_moe_fp8_grouped_g1_swiglu(
    const void*    x_bf16,
    const uint8_t* w13_fp8,
    const float*   s13_f32,
    const int32_t* sorted_slots,
    const int32_t* tile_exp_id,
    const int32_t* tile_start,
    const int32_t* tile_count,
    const int32_t* num_tiles_dev,
    int32_t        max_tiles,
    void*          inter_bf16,
    int32_t        hidden_size,
    int32_t        inter_local,
    int32_t        n_sc_l,
    int32_t        topk,
    hipStream_t    stream
) {
    if (max_tiles <= 0 || inter_local <= 0 || hidden_size <= 0 || n_sc_l <= 0 || topk <= 0 ||
        x_bf16 == nullptr || w13_fp8 == nullptr || s13_f32 == nullptr || num_tiles_dev == nullptr || inter_bf16 == nullptr) return;

    const dim3 grid(static_cast<unsigned>(max_tiles), static_cast<unsigned>((inter_local + 7) / 8));
    moe_fp8_grouped_g1_swiglu_kernel<<<grid, 256, 0, stream>>>(
        static_cast<const uint16_t*>(x_bf16), w13_fp8, s13_f32, sorted_slots,
        tile_exp_id, tile_start, tile_count, num_tiles_dev,
        static_cast<uint16_t*>(inter_bf16), hidden_size, inter_local, n_sc_l, topk);
}

void sybila_moe_fp8_grouped_g2_reduce(
    const void*    inter_bf16,
    const uint8_t* w2_fp8,
    const float*   s2_f32,
    const int32_t* sorted_slots,
    const float*   topk_weights,
    const int32_t* tile_exp_id,
    const int32_t* tile_start,
    const int32_t* tile_count,
    const int32_t* num_tiles_dev,
    int32_t        max_tiles,
    float*         out_f32,
    int32_t        hidden_size,
    int32_t        inter_local,
    int32_t        n_sc_l,
    int32_t        topk,
    hipStream_t    stream
) {
    if (max_tiles <= 0 || inter_local <= 0 || hidden_size <= 0 || n_sc_l <= 0 || topk <= 0 ||
        inter_bf16 == nullptr || w2_fp8 == nullptr || s2_f32 == nullptr || num_tiles_dev == nullptr || out_f32 == nullptr) return;

    const dim3 grid(static_cast<unsigned>(max_tiles), static_cast<unsigned>((hidden_size + 7) / 8));
    moe_fp8_grouped_g2_reduce_kernel<<<grid, 256, 0, stream>>>(
        static_cast<const uint16_t*>(inter_bf16), w2_fp8, s2_f32, sorted_slots, topk_weights,
        tile_exp_id, tile_start, tile_count, num_tiles_dev,
        out_f32, hidden_size, inter_local, n_sc_l, topk);
}

void sybila_shared_expert_gate_mul(
    const void* x_bf16,
    const void* gate_w_bf16,
    void*       shared_out_bf16,
    int32_t     num_tokens,
    int32_t     hidden_size,
    hipStream_t stream
) {
    if (num_tokens <= 0 || hidden_size <= 0 ||
        x_bf16 == nullptr || gate_w_bf16 == nullptr || shared_out_bf16 == nullptr) return;
    shared_expert_gate_mul_kernel<<<dim3(static_cast<unsigned>(num_tokens)), 256, 0, stream>>>(
        static_cast<const uint16_t*>(x_bf16),
        static_cast<const uint16_t*>(gate_w_bf16),
        static_cast<uint16_t*>(shared_out_bf16),
        hidden_size);
}

void sybila_shared_expert_fused_bf16(
    const void* x_bf16,
    const void* shared_gu_bf16,
    const void* shared_dn_bf16,
    const void* shared_gate_bf16,
    void*       inter_scratch,
    void*       shared_out_bf16,
    int32_t     num_tokens,
    int32_t     hidden_size,
    int32_t     inter_local,
    hipStream_t stream
) {
    if (num_tokens <= 0 || hidden_size <= 0 || inter_local <= 0 ||
        x_bf16 == nullptr || shared_gu_bf16 == nullptr || shared_dn_bf16 == nullptr ||
        shared_gate_bf16 == nullptr || inter_scratch == nullptr || shared_out_bf16 == nullptr) return;

    const dim3 grid(static_cast<unsigned>(num_tokens), static_cast<unsigned>((inter_local + 7) / 8));
    shared_gu_swiglu_kernel<<<grid, 256, 0, stream>>>(
        static_cast<const uint16_t*>(x_bf16),
        static_cast<const uint16_t*>(shared_gu_bf16),
        static_cast<uint16_t*>(inter_scratch),
        num_tokens, hidden_size, inter_local);
    generic::sybila_gemm_bf16_small_m(
        inter_scratch, shared_dn_bf16, shared_out_bf16,
        num_tokens, hidden_size, inter_local, /*out_is_f32=*/0, /*nt_weights=*/1, stream);
    generic::sybila_shared_expert_gate_mul(
        x_bf16, shared_gate_bf16, shared_out_bf16, num_tokens, hidden_size, stream);
}

} // namespace sybila::kernels::generic
