// sybila_core Architecture Kernel: DeepSeek-V4.1 Engram Gated Memory
// Target: AMD Instinct MI250 (gfx90a / CDNA2), Wave64, STRICT IEEE-754 RNE.
// NEVER compile with -ffast-math or -fgpu-flush-denormals-to-zero.
//
// Implements:
//   - sybila_engram_gate_local:  TP8-sharded local key/dot FP32 partials + value slice pack [T, 656] BF16
//   - sybila_engram_gate_finish: AllGather finish [8, T, 656] -> RMS-normalized sqrt-mag sigmoid gate
//                                residual update [T, 4, 5120] BF16 in-place (with optional token_mask)

#include "sybila/ops.h"

#include <cmath>
#include <cstdint>
#include <hip/hip_runtime.h>

namespace sybila_engram_k {

__device__ __forceinline__ float bf16_to_f32(uint16_t b) {
    return __builtin_bit_cast(float, uint32_t(b) << 16);
}

__device__ __forceinline__ uint32_t f32x2_to_bf16x2_rne(float a, float b) {
    uint32_t ua = __builtin_bit_cast(uint32_t, a);
    uint32_t ub = __builtin_bit_cast(uint32_t, b);
    if ((ua & 0x7FFFFFFFu) > 0x7F800000u) {
        ua = (ua | 0x00400000u);
    } else {
        ua += 0x7FFFu + ((ua >> 16) & 1u);
    }
    if ((ub & 0x7FFFFFFFu) > 0x7F800000u) {
        ub = (ub | 0x00400000u);
    } else {
        ub += 0x7FFFu + ((ub >> 16) & 1u);
    }
    return (ua >> 16) | (ub & 0xFFFF0000u);
}

__device__ __forceinline__ float warp_sum_f32(float v) {
    #pragma unroll
    for (int off = 32; off >= 1; off >>= 1) {
        v += __shfl_xor(v, off, 64);
    }
    return v;
}

// ============================================================================
// 1. Engram TP8-Sharded Gate Local Partials + Value Pack [T, 656] BF16
//    Grid: dim3(num_tokens, 5), Block: dim3(256)
//      - blockIdx.y in 0..3: compute (key_sq, dot) FP32 partial for HC stream hc
//      - blockIdx.y == 4:    vectorized uint4 copy of 640-BF16 value slice
// ============================================================================
__global__ __launch_bounds__(256, 4)
void engram_gate_local_kernel(
    const uint16_t* __restrict__ residual_4h, // [T, 4, 5120]
    const uint16_t* __restrict__ kv_local,    // [T, 3200] (4*640 keys + 640 value)
    const uint16_t* __restrict__ q_weight,    // [4, 5120]
    const uint16_t* __restrict__ k_weight,    // [4, 5120]
    uint16_t*       __restrict__ send_buf,    // [T, 656] BF16 (640 val + 8 FP32 scalars)
    int32_t                      tp_rank
) {
    constexpr int DIM         = 5120;
    constexpr int WIDTH       = 640;
    constexpr int SEND_STRIDE = 656;

    const int t    = int(blockIdx.x);
    const int hc   = int(blockIdx.y);
    const int tid  = int(threadIdx.x);
    const int wave = tid >> 6;
    const int lane = tid & 63;

    uint16_t*       send_row = send_buf + int64_t(t) * SEND_STRIDE;
    const uint16_t* kv_row   = kv_local + int64_t(t) * 3200;

    if (hc == 4) {
        const uint4* src4 = reinterpret_cast<const uint4*>(kv_row + 4 * WIDTH);
        uint4*       dst4 = reinterpret_cast<uint4*>(send_row);
        if (tid < 80) {
            dst4[tid] = src4[tid];
        }
        return;
    }

    const int dim_start = tp_rank * WIDTH;
    const uint16_t* h_row  = residual_4h + (int64_t(t) * 4 + hc) * DIM + dim_start;
    const uint16_t* k_row  = kv_row + hc * WIDTH;
    const uint16_t* qw_row = q_weight + int64_t(hc) * DIM + dim_start;
    const uint16_t* kw_row = k_weight + int64_t(hc) * DIM + dim_start;

    float local_ksq = 0.0f;
    float local_dot = 0.0f;
    for (int d = tid; d < WIDTH; d += 256) {
        const float hv = bf16_to_f32(h_row[d]);
        const float kv = bf16_to_f32(k_row[d]);
        const float qv = bf16_to_f32(qw_row[d]);
        const float kw = bf16_to_f32(kw_row[d]);
        local_ksq = fmaf(kv, kv, local_ksq);
        local_dot = fmaf(hv * qv * kw, kv, local_dot);
    }

    const float w_ksq = warp_sum_f32(local_ksq);
    const float w_dot = warp_sum_f32(local_dot);
    __shared__ float s_ksq[4];
    __shared__ float s_dot[4];
    if (lane == 0) {
        s_ksq[wave] = w_ksq;
        s_dot[wave] = w_dot;
    }
    __syncthreads();

    if (tid == 0) {
        const float tot_ksq = (s_ksq[0] + s_ksq[1]) + (s_ksq[2] + s_ksq[3]);
        const float tot_dot = (s_dot[0] + s_dot[1]) + (s_dot[2] + s_dot[3]);
        float* send_f32 = reinterpret_cast<float*>(send_row + WIDTH);
        send_f32[2 * hc + 0] = tot_ksq;
        send_f32[2 * hc + 1] = tot_dot;
    }
}

// ============================================================================
// 2. Engram Gate Finish after AllGather [8, T, 656] -> Update residual [T, 4, 5120]
//    Grid: dim3(num_tokens, 4), Block: dim3(256)
// ============================================================================
__global__ __launch_bounds__(256, 4)
void engram_gate_finish_kernel(
    uint16_t*       __restrict__ residual_4h, // [T, 4, 5120] in-place
    const uint16_t* __restrict__ gathered,    // [8, T, 656]
    const uint8_t*  __restrict__ token_mask,  // [T] or nullptr
    int32_t                      num_tokens,
    float                        rms_eps
) {
    constexpr int DIM         = 5120;
    constexpr int WIDTH       = 640;
    constexpr int SEND_STRIDE = 656;
    constexpr int H8          = DIM / 8;   // 640 uint4s
    constexpr int W8          = WIDTH / 8; // 80 uint4s per TP rank

    const int t    = int(blockIdx.x);
    const int hc   = int(blockIdx.y);
    const int tid  = int(threadIdx.x);
    const int wave = tid >> 6;
    const int lane = tid & 63;

    uint16_t* h_row = residual_4h + (int64_t(t) * 4 + hc) * DIM;
    uint4*    h4    = reinterpret_cast<uint4*>(h_row);

    float local_hsq = 0.0f;
    for (int i = tid; i < H8; i += 256) {
        const uint4 hv = h4[i];
        const uint16_t* hp = reinterpret_cast<const uint16_t*>(&hv);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float f = bf16_to_f32(hp[k]);
            local_hsq = fmaf(f, f, local_hsq);
        }
    }

    const float wsum = warp_sum_f32(local_hsq);
    __shared__ float s_hsq[4];
    __shared__ float s_gate;
    if (lane == 0) s_hsq[wave] = wsum;
    __syncthreads();

    if (tid == 0) {
        const float h_sq = (s_hsq[0] + s_hsq[1]) + (s_hsq[2] + s_hsq[3]);
        float key_sq = 0.0f;
        float dot    = 0.0f;
        #pragma unroll
        for (int rank = 0; rank < 8; ++rank) {
            const uint16_t* g_row = gathered + (int64_t(rank) * num_tokens + t) * SEND_STRIDE;
            const float* partials = reinterpret_cast<const float*>(g_row + WIDTH) + 2 * hc;
            key_sq += partials[0];
            dot    += partials[1];
        }
        const float safe_eps = fmaxf(rms_eps, 1.0e-12f);
        const float h_rms   = rsqrtf(h_sq * (1.0f / float(DIM)) + safe_eps);
        const float k_rms   = rsqrtf(key_sq * (1.0f / float(DIM)) + safe_eps);
        const float d_norm  = dot * h_rms * k_rms * rsqrtf(float(DIM));
        const float mag     = sqrtf(fmaxf(fabsf(d_norm), 1.0e-6f));
        const float gate_in = (d_norm < 0.0f) ? -mag : mag;
        float gate          = 1.0f / (1.0f + expf(-gate_in));
        if ((token_mask != nullptr && token_mask[t] == 0u) || !isfinite(gate)) {
            gate = 0.0f;
        }
        s_gate = gate;
    }
    __syncthreads();

    const float gate = s_gate;
    if (gate == 0.0f) return;
    for (int i = tid; i < H8; i += 256) {
        const int v_rank = i / W8;
        const int v_off8 = i - v_rank * W8;
        const uint16_t* g_val = gathered + (int64_t(v_rank) * num_tokens + t) * SEND_STRIDE;
        const uint4 vv = reinterpret_cast<const uint4*>(g_val)[v_off8];
        const uint4 hv = h4[i];
        const uint16_t* hp = reinterpret_cast<const uint16_t*>(&hv);
        const uint16_t* vp = reinterpret_cast<const uint16_t*>(&vv);
        uint32_t out_w[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float o0 = fmaf(gate, bf16_to_f32(vp[2 * k]),     bf16_to_f32(hp[2 * k]));
            const float o1 = fmaf(gate, bf16_to_f32(vp[2 * k + 1]), bf16_to_f32(hp[2 * k + 1]));
            out_w[k] = f32x2_to_bf16x2_rne(o0, o1);
        }
        h4[i] = make_uint4(out_w[0], out_w[1], out_w[2], out_w[3]);
    }
}

} // namespace sybila_engram_k

namespace sybila::kernels::gfx90a {

void sybila_engram_gate_local(
    const void* residual_4h_bf16,
    const void* kv_local_bf16,
    const void* q_weight_bf16,
    const void* k_weight_bf16,
    void*       send_buf_bf16,
    int32_t     num_tokens,
    int32_t     tp_rank,
    hipStream_t stream
) {
    if (num_tokens <= 0 || tp_rank < 0 || tp_rank >= 8) return;
    sybila_engram_k::engram_gate_local_kernel
        <<<dim3(static_cast<unsigned>(num_tokens), 5u), dim3(256u), 0, stream>>>(
            reinterpret_cast<const uint16_t*>(residual_4h_bf16),
            reinterpret_cast<const uint16_t*>(kv_local_bf16),
            reinterpret_cast<const uint16_t*>(q_weight_bf16),
            reinterpret_cast<const uint16_t*>(k_weight_bf16),
            reinterpret_cast<uint16_t*>(send_buf_bf16),
            tp_rank);
}

void sybila_engram_gate_finish(
    void*          residual_4h_bf16,
    const void*    gathered_bf16,
    const uint8_t* token_mask,
    int32_t        num_tokens,
    float          rms_eps,
    hipStream_t    stream
) {
    if (num_tokens <= 0) return;
    sybila_engram_k::engram_gate_finish_kernel
        <<<dim3(static_cast<unsigned>(num_tokens), 4u), dim3(256u), 0, stream>>>(
            reinterpret_cast<uint16_t*>(residual_4h_bf16),
            reinterpret_cast<const uint16_t*>(gathered_bf16),
            token_mask,
            num_tokens,
            rms_eps);
}

} // namespace sybila::kernels::gfx90a
