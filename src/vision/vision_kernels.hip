// Unified 0-Spill gfx90a Vision HIP Kernels for sybila_core (Pixtral + Qwen4 + DSV4.1)
// IRON RULES: STRICT IEEE-754 RNE (NO -ffast-math, NO FTZ), 0 VGPR/SGPR spills, 0 B private scratch,
// NaN-guarded online softmax across EVERY SDPA path!

#include "sybila/ops.h"

#include <cmath>
#include <cstdint>
#include <hip/hip_runtime.h>

namespace sybila_vision_k {

__device__ __forceinline__ float bf16_to_f32(uint16_t b) {
    return __builtin_bit_cast(float, uint32_t(b) << 16);
}

__device__ __forceinline__ float bf16_lo_to_f32(uint32_t packed) {
    return __builtin_bit_cast(float, (packed & 0xFFFFu) << 16);
}

__device__ __forceinline__ float bf16_hi_to_f32(uint32_t packed) {
    return __builtin_bit_cast(float, packed & 0xFFFF0000u);
}

__device__ __forceinline__ uint16_t f32_to_bf16_rne(float x) {
    uint32_t u = __builtin_bit_cast(uint32_t, x);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return uint16_t((u >> 16) | 0x0040u);
    }
    return uint16_t((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

__device__ __forceinline__ float warp_sum_64(float v) {
    v += __shfl_xor(v, 32, 64);
    v += __shfl_xor(v, 16, 64);
    v += __shfl_xor(v, 8, 64);
    v += __shfl_xor(v, 4, 64);
    v += __shfl_xor(v, 2, 64);
    v += __shfl_xor(v, 1, 64);
    return v;
}

__device__ __forceinline__ float warp_max_64(float v) {
    v = fmaxf(v, __shfl_xor(v, 32, 64));
    v = fmaxf(v, __shfl_xor(v, 16, 64));
    v = fmaxf(v, __shfl_xor(v, 8, 64));
    v = fmaxf(v, __shfl_xor(v, 4, 64));
    v = fmaxf(v, __shfl_xor(v, 2, 64));
    v = fmaxf(v, __shfl_xor(v, 1, 64));
    return v;
}

__device__ __forceinline__ float block_sum_256(float v, float* s_wave) {
    const int tid  = int(threadIdx.x);
    const int wave = tid >> 6;
    const int lane = tid & 63;
    const float ws = warp_sum_64(v);
    if (lane == 0) s_wave[wave] = ws;
    __syncthreads();
    const float tot = (s_wave[0] + s_wave[1]) + (s_wave[2] + s_wave[3]);
    __syncthreads();
    return tot;
}

__device__ __forceinline__ float block_max_256(float v, float* s_wave) {
    const int tid  = int(threadIdx.x);
    const int wave = tid >> 6;
    const int lane = tid & 63;
    const float wm = warp_max_64(v);
    if (lane == 0) s_wave[wave] = wm;
    __syncthreads();
    const float m = fmaxf(fmaxf(s_wave[0], s_wave[1]), fmaxf(s_wave[2], s_wave[3]));
    __syncthreads();
    return m;
}

// ============================================================================
// 1. Strict FP32 RMSNorm -> BF16 RNE (0 B private scratch via #pragma unroll!)
// ============================================================================
__global__ __launch_bounds__(256, 4)
void vision_rmsnorm_bf16_kernel(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ weight,
    uint16_t*       __restrict__ out,
    int32_t                      dim,
    float                        eps
) {
    const int tok = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const uint16_t* x_row = x + int64_t(tok) * dim;
    uint16_t*       o_row = out + int64_t(tok) * dim;
    __shared__ float s_wave[4];

    if (dim <= 2048) {
        float vals[8];
        float sum_sq = 0.0f;
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int d = tid + u * 256;
            const float v = (d < dim) ? bf16_to_f32(x_row[d]) : 0.0f;
            vals[u] = v;
            sum_sq = fmaf(v, v, sum_sq);
        }
        const float mean_sq = block_sum_256(sum_sq, s_wave) / float(dim);
        const float inv_rms = rsqrtf(mean_sq + eps);
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int d = tid + u * 256;
            if (d < dim) {
                o_row[d] = f32_to_bf16_rne(vals[u] * inv_rms * bf16_to_f32(weight[d]));
            }
        }
    } else {
        float sum_sq = 0.0f;
        for (int d = tid; d < dim; d += 256) {
            const float v = bf16_to_f32(x_row[d]);
            sum_sq = fmaf(v, v, sum_sq);
        }
        const float mean_sq = block_sum_256(sum_sq, s_wave) / float(dim);
        const float inv_rms = rsqrtf(mean_sq + eps);
        for (int d = tid; d < dim; d += 256) {
            o_row[d] = f32_to_bf16_rne(bf16_to_f32(x_row[d]) * inv_rms * bf16_to_f32(weight[d]));
        }
    }
}

// ============================================================================
// 2. Strict FP32 2-Pass LayerNorm -> BF16 RNE (0 B private scratch via #pragma unroll!)
// ============================================================================
__global__ __launch_bounds__(256, 4)
void vision_layernorm_bf16_kernel(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ weight,
    const uint16_t* __restrict__ bias,
    uint16_t*       __restrict__ out,
    int32_t                      dim,
    float                        eps
) {
    const int tok = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const uint16_t* x_row = x + int64_t(tok) * dim;
    uint16_t*       o_row = out + int64_t(tok) * dim;
    __shared__ float s_wave[4];
    const float inv_dim = 1.0f / float(dim);

    if (dim <= 2048) {
        float vals[8];
        float lsum = 0.0f;
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int d = tid + u * 256;
            const float v = (d < dim) ? bf16_to_f32(x_row[d]) : 0.0f;
            vals[u] = v;
            lsum += v;
        }
        const float mean = block_sum_256(lsum, s_wave) * inv_dim;
        float lvar = 0.0f;
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int d = tid + u * 256;
            if (d < dim) {
                const float diff = vals[u] - mean;
                lvar = fmaf(diff, diff, lvar);
            }
        }
        const float inv_std = rsqrtf(block_sum_256(lvar, s_wave) * inv_dim + eps);
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int d = tid + u * 256;
            if (d < dim) {
                const float y = fmaf((vals[u] - mean) * inv_std, bf16_to_f32(weight[d]), bf16_to_f32(bias[d]));
                o_row[d] = f32_to_bf16_rne(y);
            }
        }
    } else {
        float lsum = 0.0f;
        for (int d = tid; d < dim; d += 256) lsum += bf16_to_f32(x_row[d]);
        const float mean = block_sum_256(lsum, s_wave) * inv_dim;
        float lvar = 0.0f;
        for (int d = tid; d < dim; d += 256) {
            const float diff = bf16_to_f32(x_row[d]) - mean;
            lvar = fmaf(diff, diff, lvar);
        }
        const float inv_std = rsqrtf(block_sum_256(lvar, s_wave) * inv_dim + eps);
        for (int d = tid; d < dim; d += 256) {
            const float y = fmaf((bf16_to_f32(x_row[d]) - mean) * inv_std, bf16_to_f32(weight[d]), bf16_to_f32(bias[d]));
            o_row[d] = f32_to_bf16_rne(y);
        }
    }
}

// ============================================================================
// 3. Qwen4 ViT Patch Bias + Bilinear 4-Corner PosEmbed Interpolation
// ============================================================================
__global__ __launch_bounds__(256, 4)
void vision_patch_bias_pos_embed_kernel(
    const uint16_t*              proj_out,
    const uint16_t* __restrict__ proj_bias,
    const uint16_t* __restrict__ pos_embed,
    const int32_t*  __restrict__ pos_idx,
    const float*    __restrict__ pos_w,
    uint16_t*                    out,
    int32_t                      hidden_size
) {
    const int p   = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int64_t idx4 = int64_t(p) * 4;
    const int32_t p0 = pos_idx[idx4 + 0];
    const int32_t p1 = pos_idx[idx4 + 1];
    const int32_t p2 = pos_idx[idx4 + 2];
    const int32_t p3 = pos_idx[idx4 + 3];
    const int64_t i0 = (p0 >= 0) ? (int64_t(p0) * hidden_size) : -1LL;
    const int64_t i1 = (p1 >= 0) ? (int64_t(p1) * hidden_size) : -1LL;
    const int64_t i2 = (p2 >= 0) ? (int64_t(p2) * hidden_size) : -1LL;
    const int64_t i3 = (p3 >= 0) ? (int64_t(p3) * hidden_size) : -1LL;
    const float w0 = pos_w[idx4 + 0];
    const float w1 = pos_w[idx4 + 1];
    const float w2 = pos_w[idx4 + 2];
    const float w3 = pos_w[idx4 + 3];
    const int64_t row_off = int64_t(p) * hidden_size;
    for (int d = tid; d < hidden_size; d += 256) {
        float h = bf16_to_f32(f32_to_bf16_rne(bf16_to_f32(proj_out[row_off + d]) + bf16_to_f32(proj_bias[d])));
        float pe = ((i0 >= 0) ? (w0 * bf16_to_f32(pos_embed[i0 + d])) : 0.0f)
                 + ((i1 >= 0) ? (w1 * bf16_to_f32(pos_embed[i1 + d])) : 0.0f)
                 + ((i2 >= 0) ? (w2 * bf16_to_f32(pos_embed[i2 + d])) : 0.0f)
                 + ((i3 >= 0) ? (w3 * bf16_to_f32(pos_embed[i3 + d])) : 0.0f);
        pe = bf16_to_f32(f32_to_bf16_rne(pe));
        out[row_off + d] = f32_to_bf16_rne(h + pe);
    }
}

// ============================================================================
// 4. Unified QKV Optional-Bias + 2D RoPE + Head-Major Split
//    ROPE_MODE == 0: Pixtral 2D Interleaved Complex (2j, 2j+1), cos/sin [N_p, D/2]
//    ROPE_MODE == 1: Qwen4   2D Axial rotate_half   (j, j+D/2), cos/sin [N_p, D]
//    ROPE_MODE == 2: DSV4.1  2D Half-Split          (j, j+D/2), cos/sin [N_p, D/2]
// ============================================================================
template <int ROPE_MODE, bool HAS_BIAS>
__global__ __launch_bounds__(64, 8)
void vision_qkv_rope_split_kernel(
    const uint16_t* __restrict__ qkv_raw,
    const uint16_t* __restrict__ qkv_bias,
    const float*    __restrict__ cos_f32,
    const float*    __restrict__ sin_f32,
    uint16_t*       __restrict__ q_out,
    uint16_t*       __restrict__ k_out,
    uint16_t*       __restrict__ v_out,
    int32_t                      num_patches,
    int32_t                      num_heads,
    int32_t                      head_dim
) {
    const int t = int(blockIdx.x);
    const int h = int(blockIdx.y);
    const int half_dim  = head_dim >> 1;
    const int hd_stride = num_heads * head_dim;

    const uint16_t* row = qkv_raw + int64_t(t) * (3 * hd_stride);
    const int cs_stride = (ROPE_MODE == 1) ? head_dim : half_dim;
    const float* cos_row = cos_f32 + int64_t(t) * cs_stride;
    const float* sin_row = sin_f32 + int64_t(t) * cs_stride;

    const int q_base = 0 * hd_stride + h * head_dim;
    const int k_base = 1 * hd_stride + h * head_dim;
    const int v_base = 2 * hd_stride + h * head_dim;
    const int64_t dst_base = (int64_t(h) * num_patches + t) * head_dim;

    for (int j = int(threadIdx.x); j < half_dim; j += 64) {
        const int d0 = (ROPE_MODE == 0) ? (j * 2) : j;
        const int d1 = (ROPE_MODE == 0) ? (d0 + 1) : (j + half_dim);
        const float c0 = cos_row[j];
        const float s0 = sin_row[j];
        const float c1 = (ROPE_MODE == 1) ? cos_row[d1] : c0;
        const float s1 = (ROPE_MODE == 1) ? sin_row[d1] : s0;

        float q0 = bf16_to_f32(row[q_base + d0]);
        float q1 = bf16_to_f32(row[q_base + d1]);
        float k0 = bf16_to_f32(row[k_base + d0]);
        float k1 = bf16_to_f32(row[k_base + d1]);
        if constexpr (HAS_BIAS) {
            q0 = bf16_to_f32(f32_to_bf16_rne(q0 + bf16_to_f32(qkv_bias[q_base + d0])));
            q1 = bf16_to_f32(f32_to_bf16_rne(q1 + bf16_to_f32(qkv_bias[q_base + d1])));
            k0 = bf16_to_f32(f32_to_bf16_rne(k0 + bf16_to_f32(qkv_bias[k_base + d0])));
            k1 = bf16_to_f32(f32_to_bf16_rne(k1 + bf16_to_f32(qkv_bias[k_base + d1])));
            v_out[dst_base + d0] = f32_to_bf16_rne(bf16_to_f32(row[v_base + d0]) + bf16_to_f32(qkv_bias[v_base + d0]));
            v_out[dst_base + d1] = f32_to_bf16_rne(bf16_to_f32(row[v_base + d1]) + bf16_to_f32(qkv_bias[v_base + d1]));
        } else {
            v_out[dst_base + d0] = row[v_base + d0];
            v_out[dst_base + d1] = row[v_base + d1];
        }

        q_out[dst_base + d0] = f32_to_bf16_rne(fmaf(q0, c0, -q1 * s0));
        q_out[dst_base + d1] = f32_to_bf16_rne(fmaf(q0, s1,  q1 * c1));
        k_out[dst_base + d0] = f32_to_bf16_rne(fmaf(k0, c0, -k1 * s0));
        k_out[dst_base + d1] = f32_to_bf16_rne(fmaf(k0, s1,  k1 * c1));
    }
}

// ============================================================================
// 5a. NaN-Guarded Bidirectional Flash SDPA for head_dim = 128 (Pixtral)
// ============================================================================
__global__ __launch_bounds__(256, 4)
void vision_sdpa_hd128_kernel(
    const uint16_t* __restrict__ Q,
    const uint16_t* __restrict__ K,
    const uint16_t* __restrict__ V,
    uint16_t*       __restrict__ out,
    int32_t                      seq_start,
    int32_t                      seq_len,
    int32_t                      total_patches,
    int32_t                      num_heads,
    float                        scale
) {
    constexpr int kTileKV = 16;
    constexpr int kHD     = 128;
    const int tid  = int(threadIdx.x);
    const int wave = tid >> 6;
    const int lane = tid & 63;
    const int h    = int(blockIdx.y);
    const int q_loc = int(blockIdx.x) * 4 + wave;
    const bool q_valid = (q_loc < seq_len);

    const int64_t head_off = int64_t(h) * total_patches * kHD;
    const uint16_t* Qh = Q + head_off;
    const uint16_t* Kh = K + head_off;
    const uint16_t* Vh = V + head_off;

    float q0 = 0.0f, q1 = 0.0f;
    if (q_valid) {
        const uint16_t* qp = Qh + int64_t(seq_start + q_loc) * kHD;
        q0 = bf16_to_f32(qp[lane * 2]);
        q1 = bf16_to_f32(qp[lane * 2 + 1]);
    }
    float acc0 = 0.0f, acc1 = 0.0f;
    float m_i = -INFINITY;
    float l_i = 0.0f;

    __shared__ uint16_t s_k[kTileKV][kHD];
    __shared__ uint16_t s_v[kTileKV][kHD];

    for (int kv_start = 0; kv_start < seq_len; kv_start += kTileKV) {
        const int tile_len = min(kTileKV, seq_len - kv_start);
        for (int idx = tid; idx < tile_len * (kHD / 2); idx += 256) {
            const int r = idx / (kHD / 2);
            const int c2 = (idx % (kHD / 2)) * 2;
            const int64_t g_off = int64_t(seq_start + kv_start + r) * kHD + c2;
            *reinterpret_cast<uint32_t*>(&s_k[r][c2]) = *reinterpret_cast<const uint32_t*>(Kh + g_off);
            *reinterpret_cast<uint32_t*>(&s_v[r][c2]) = *reinterpret_cast<const uint32_t*>(Vh + g_off);
        }
        __syncthreads();
        if (q_valid) {
            for (int j = 0; j < tile_len; ++j) {
                float dot = fmaf(q0, bf16_to_f32(s_k[j][lane * 2]), q1 * bf16_to_f32(s_k[j][lane * 2 + 1]));
                const float score = warp_sum_64(dot) * scale;
                const float m_new = fmaxf(m_i, score);
                const bool  m_fin = isfinite(m_new);
                const float alpha = (!m_fin || m_i == -INFINITY) ? 0.0f : expf(m_i - m_new);
                const float p     = (m_fin && isfinite(score))   ? expf(score - m_new) : 0.0f;
                l_i  = fmaf(l_i, alpha, p);
                acc0 = fmaf(acc0, alpha, p * bf16_to_f32(s_v[j][lane * 2]));
                acc1 = fmaf(acc1, alpha, p * bf16_to_f32(s_v[j][lane * 2 + 1]));
                m_i  = m_new;
            }
        }
        __syncthreads();
    }
    if (q_valid) {
        const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        uint16_t* op = out + int64_t(seq_start + q_loc) * (num_heads * kHD) + h * kHD;
        op[lane * 2]     = f32_to_bf16_rne(acc0 * inv_l);
        op[lane * 2 + 1] = f32_to_bf16_rne(acc1 * inv_l);
    }
}

// ============================================================================
// 5b. NaN-Guarded Bidirectional Flash SDPA for head_dim = 72 (Qwen4, Audit Q8 Fixed!)
// ============================================================================
__global__ __launch_bounds__(256, 2)
void vision_sdpa_hd72_kernel(
    const uint16_t* __restrict__ q_bf16,
    const uint16_t* __restrict__ k_bf16,
    const uint16_t* __restrict__ v_bf16,
    uint16_t*       __restrict__ out_bf16,
    int32_t                      seq_start,
    int32_t                      seq_len,
    int32_t                      total_patches,
    int32_t                      num_heads,
    float                        scale
) {
    constexpr int BQ = 8;
    constexpr int BK = 64;
    constexpr int D  = 72;
    constexpr int D2 = 36;

    const int tid    = int(threadIdx.x);
    const int wave   = tid >> 6;
    const int lane   = tid & 63;
    const int q_base = int(blockIdx.x) * BQ;
    const int h      = int(blockIdx.y);

    __shared__ uint32_t s_k[BK][D2 + 1];
    __shared__ alignas(4) uint16_t s_v[BK][D + 2];
    __shared__ float s_q[BQ][D];
    __shared__ float s_p[BQ][BK];

    const int64_t head_base = int64_t(h) * total_patches * D;
    const uint16_t* q_head = q_bf16 + head_base;
    const uint32_t* k_head_u32 = reinterpret_cast<const uint32_t*>(k_bf16 + head_base);
    const uint32_t* v_head_u32 = reinterpret_cast<const uint32_t*>(v_bf16 + head_base);

    for (int idx = tid; idx < BQ * D; idx += 256) {
        const int qi = idx / D;
        const int di = idx % D;
        const int ql = q_base + qi;
        s_q[qi][di] = (ql < seq_len) ? bf16_to_f32(q_head[int64_t(seq_start + ql) * D + di]) : 0.0f;
    }
    __syncthreads();

    const int qi0 = wave * 2 + 0;
    const int qi1 = wave * 2 + 1;
    float m0 = -INFINITY, l0 = 0.0f, m1 = -INFINITY, l1 = 0.0f;
    float o_a0 = 0.0f, o_b0 = 0.0f, o_a1 = 0.0f, o_b1 = 0.0f;

    for (int k_base = 0; k_base < seq_len; k_base += BK) {
        const int bk_len = (seq_len - k_base < BK) ? (seq_len - k_base) : BK;
        const int total_u32 = bk_len * D2;
        for (int idx = tid; idx < total_u32; idx += 256) {
            const int ki = idx / D2;
            const int dj = idx % D2;
            const int64_t g_off = int64_t(seq_start + k_base + ki) * D2 + dj;
            s_k[ki][dj] = k_head_u32[g_off];
            *reinterpret_cast<uint32_t*>(&s_v[ki][dj * 2]) = v_head_u32[g_off];
        }
        __syncthreads();

        float sc0 = -INFINITY, sc1 = -INFINITY;
        if (lane < bk_len) {
            float dot0 = 0.0f, dot1 = 0.0f;
            const uint32_t* k_row = s_k[lane];
            const float* q0_ptr = s_q[qi0];
            const float* q1_ptr = s_q[qi1];
            #pragma unroll 4
            for (int dj = 0; dj < D2; ++dj) {
                const uint32_t kv = k_row[dj];
                const float klo = bf16_lo_to_f32(kv);
                const float khi = bf16_hi_to_f32(kv);
                const int d = dj * 2;
                dot0 = fmaf(q0_ptr[d + 0], klo, dot0);
                dot0 = fmaf(q0_ptr[d + 1], khi, dot0);
                dot1 = fmaf(q1_ptr[d + 0], klo, dot1);
                dot1 = fmaf(q1_ptr[d + 1], khi, dot1);
            }
            sc0 = dot0 * scale;
            sc1 = dot1 * scale;
        }

        const float mt0    = warp_max_64(sc0);
        const float m_new0 = fmaxf(m0, mt0);
        const bool  fin0   = isfinite(m_new0);
        const float alpha0 = (!fin0 || m0 == -INFINITY) ? 0.0f : expf(m0 - m_new0);
        const float p0     = (lane < bk_len && fin0 && isfinite(sc0)) ? expf(sc0 - m_new0) : 0.0f;
        l0 = fmaf(l0, alpha0, warp_sum_64(p0));
        m0 = m_new0;
        s_p[qi0][lane] = p0;

        const float mt1    = warp_max_64(sc1);
        const float m_new1 = fmaxf(m1, mt1);
        const bool  fin1   = isfinite(m_new1);
        const float alpha1 = (!fin1 || m1 == -INFINITY) ? 0.0f : expf(m1 - m_new1);
        const float p1     = (lane < bk_len && fin1 && isfinite(sc1)) ? expf(sc1 - m_new1) : 0.0f;
        l1 = fmaf(l1, alpha1, warp_sum_64(p1));
        m1 = m_new1;
        s_p[qi1][lane] = p1;

        __syncthreads();

        o_a0 *= alpha0; o_b0 *= alpha0;
        o_a1 *= alpha1; o_b1 *= alpha1;
        const float* p0_row = s_p[qi0];
        const float* p1_row = s_p[qi1];
        if (lane < 8) {
            const int d_hi = lane + 64;
            for (int ki = 0; ki < bk_len; ++ki) {
                const float pw0 = p0_row[ki], pw1 = p1_row[ki];
                const float va = bf16_to_f32(s_v[ki][lane]);
                const float vb = bf16_to_f32(s_v[ki][d_hi]);
                o_a0 = fmaf(pw0, va, o_a0); o_b0 = fmaf(pw0, vb, o_b0);
                o_a1 = fmaf(pw1, va, o_a1); o_b1 = fmaf(pw1, vb, o_b1);
            }
        } else {
            for (int ki = 0; ki < bk_len; ++ki) {
                const float va = bf16_to_f32(s_v[ki][lane]);
                o_a0 = fmaf(p0_row[ki], va, o_a0);
                o_a1 = fmaf(p1_row[ki], va, o_a1);
            }
        }
        __syncthreads();
    }

    const int out_stride = num_heads * D;
    const int ql0 = q_base + qi0;
    if (ql0 < seq_len) {
        const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
        uint16_t* dst0 = out_bf16 + int64_t(seq_start + ql0) * out_stride + h * D;
        dst0[lane] = f32_to_bf16_rne(o_a0 * inv_l0);
        if (lane < 8) dst0[lane + 64] = f32_to_bf16_rne(o_b0 * inv_l0);
    }
    const int ql1 = q_base + qi1;
    if (ql1 < seq_len) {
        const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
        uint16_t* dst1 = out_bf16 + int64_t(seq_start + ql1) * out_stride + h * D;
        dst1[lane] = f32_to_bf16_rne(o_a1 * inv_l1);
        if (lane < 8) dst1[lane + 64] = f32_to_bf16_rne(o_b1 * inv_l1);
    }
}

// ============================================================================
// 5c. NaN-Guarded Bidirectional Flash SDPA for head_dim = 64 (DSV4.1)
//     Inputs: Q, K, V [H, total_patches, 64] BF16 -> out [total_patches, H*64] BF16
// ============================================================================
__global__ __launch_bounds__(256, 4)
void vision_sdpa_hd64_kernel(
    const uint16_t* __restrict__ Q,
    const uint16_t* __restrict__ K,
    const uint16_t* __restrict__ V,
    uint16_t*       __restrict__ out,
    int32_t                      seq_start,
    int32_t                      seq_len,
    int32_t                      total_patches,
    int32_t                      num_heads,
    float                        scale
) {
    constexpr int kTileKV = 32;
    constexpr int kHD     = 64;
    const int tid  = int(threadIdx.x);
    const int wave = tid >> 6;
    const int lane = tid & 63; // 0..63 == head_dim d!
    const int h    = int(blockIdx.y);
    const int q_base = int(blockIdx.x) * 16;

    const int64_t head_off = int64_t(h) * total_patches * kHD;
    const uint16_t* Qh = Q + head_off;
    const uint16_t* Kh = K + head_off;
    const uint16_t* Vh = V + head_off;

    float q_reg[4], acc[4], m_val[4], l_val[4];
    int q_idx[4];
    #pragma unroll
    for (int qs = 0; qs < 4; ++qs) {
        const int ql = q_base + wave * 4 + qs;
        q_idx[qs] = ql;
        q_reg[qs] = (ql < seq_len) ? bf16_to_f32(Qh[int64_t(seq_start + ql) * kHD + lane]) : 0.0f;
        acc[qs]   = 0.0f;
        m_val[qs] = -INFINITY;
        l_val[qs] = 0.0f;
    }

    __shared__ uint16_t s_k[kTileKV][kHD];
    __shared__ uint16_t s_v[kTileKV][kHD];
    const int load_r  = tid >> 3; // 0..31
    const int load_c8 = tid & 7;  // 0..7 (8 BF16 = 1 uint4)

    for (int kb = 0; kb < seq_len; kb += kTileKV) {
        const int tile_len = min(kTileKV, seq_len - kb);
        if (load_r < tile_len) {
            const int64_t g_off = int64_t(seq_start + kb + load_r) * kHD;
            reinterpret_cast<uint4*>(s_k[load_r])[load_c8] = reinterpret_cast<const uint4*>(Kh + g_off)[load_c8];
            reinterpret_cast<uint4*>(s_v[load_r])[load_c8] = reinterpret_cast<const uint4*>(Vh + g_off)[load_c8];
        }
        __syncthreads();

        for (int j = 0; j < tile_len; ++j) {
            const float kj = bf16_to_f32(s_k[j][lane]);
            const float vj = bf16_to_f32(s_v[j][lane]);
            #pragma unroll
            for (int qs = 0; qs < 4; ++qs) {
                if (q_idx[qs] < seq_len) {
                    const float score = warp_sum_64(q_reg[qs] * kj) * scale;
                    const float m_new = fmaxf(m_val[qs], score);
                    const bool  m_fin = isfinite(m_new);
                    const float alpha = (!m_fin || m_val[qs] == -INFINITY) ? 0.0f : expf(m_val[qs] - m_new);
                    const float p     = (m_fin && isfinite(score))         ? expf(score - m_new) : 0.0f;
                    acc[qs]   = fmaf(acc[qs], alpha, p * vj);
                    l_val[qs] = fmaf(l_val[qs], alpha, p);
                    m_val[qs] = m_new;
                }
            }
        }
        __syncthreads();
    }

    const int out_stride = num_heads * kHD;
    #pragma unroll
    for (int qs = 0; qs < 4; ++qs) {
        const int ql = q_idx[qs];
        if (ql < seq_len) {
            const float inv_l = (l_val[qs] > 0.0f) ? (1.0f / l_val[qs]) : 0.0f;
            out[int64_t(seq_start + ql) * out_stride + h * kHD + lane] = f32_to_bf16_rne(acc[qs] * inv_l);
        }
    }
}

// ============================================================================
// 6. Row-Wise NaN-Guarded Scaled FP32 Softmax -> BF16 RNE (Tiled-MFMA SDPA)
// ============================================================================
__global__ __launch_bounds__(256, 4)
void vision_softmax_scale_f32_to_bf16_kernel(
    const float* __restrict__ scores,
    uint16_t*    __restrict__ probs,
    int32_t                   cols,
    float                     scale
) {
    const int row = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const float* s_row = scores + int64_t(row) * cols;
    uint16_t*    p_row = probs  + int64_t(row) * cols;
    __shared__ float s_wave[4];

    float lmax = -INFINITY;
    for (int c = tid; c < cols; c += 256) lmax = fmaxf(lmax, s_row[c] * scale);
    const float rmax = block_max_256(lmax, s_wave);
    const bool rmax_fin = isfinite(rmax);

    float lsum = 0.0f;
    for (int c = tid; c < cols; c += 256) {
        const float sc = s_row[c] * scale;
        lsum += (rmax_fin && isfinite(sc)) ? expf(sc - rmax) : 0.0f;
    }
    const float rsum = block_sum_256(lsum, s_wave);
    const float inv_sum = (rsum > 0.0f) ? (1.0f / rsum) : 0.0f;

    for (int c = tid; c < cols; c += 256) {
        const float sc = s_row[c] * scale;
        const float p = (rmax_fin && isfinite(sc)) ? (expf(sc - rmax) * inv_sum) : 0.0f;
        p_row[c] = f32_to_bf16_rne(p);
    }
}

// ============================================================================
// 7. Optional Bias + Optional Residual Add (In-place Safe)
// ============================================================================
template <bool HAS_BIAS, bool HAS_RESIDUAL>
__global__ __launch_bounds__(256, 4)
void vision_bias_residual_kernel(
    const uint16_t*              in_bf16,
    const uint16_t* __restrict__ bias_bf16,
    const uint16_t*              res_bf16,
    uint16_t*                    out_bf16,
    int32_t                      dim
) {
    const int tok = int(blockIdx.x);
    const int d   = int(blockIdx.y) * 256 + int(threadIdx.x);
    if (d >= dim) return;
    const int64_t off = int64_t(tok) * dim + d;
    float y = bf16_to_f32(in_bf16[off]);
    if constexpr (HAS_BIAS) {
        y = bf16_to_f32(f32_to_bf16_rne(y + bf16_to_f32(bias_bf16[d])));
    }
    if constexpr (HAS_RESIDUAL) {
        y = y + bf16_to_f32(res_bf16[off]);
    }
    out_bf16[off] = f32_to_bf16_rne(y);
}

// ============================================================================
// 8. SwiGLU: gate_up [N_p, 2*inter] -> out [N_p, inter]
// ============================================================================
__global__ __launch_bounds__(256, 4)
void vision_swiglu_bf16_kernel(
    const uint16_t* __restrict__ gate_up,
    uint16_t*       __restrict__ out,
    int32_t                      inter_size
) {
    const int tok = int(blockIdx.x);
    const int d   = int(blockIdx.y) * 256 + int(threadIdx.x);
    if (d >= inter_size) return;
    const uint16_t* row = gate_up + int64_t(tok) * (2 * inter_size);
    const float g = bf16_to_f32(row[d]);
    const float u = bf16_to_f32(row[inter_size + d]);
    const float silu_g = g / (1.0f + expf(-g));
    out[int64_t(tok) * inter_size + d] = f32_to_bf16_rne(silu_g * u);
}

// ============================================================================
// 9. Optional Bias + GELU (mode 0 = tanh approx, mode 1 = exact erf)
// ============================================================================
template <bool HAS_BIAS, int GELU_MODE>
__global__ __launch_bounds__(256, 4)
void vision_bias_gelu_kernel(
    const uint16_t*              in_bf16,
    const uint16_t* __restrict__ bias_bf16,
    uint16_t*                    out_bf16,
    int32_t                      dim
) {
    const int tok = int(blockIdx.x);
    const int d   = int(blockIdx.y) * 256 + int(threadIdx.x);
    if (d >= dim) return;
    const int64_t off = int64_t(tok) * dim + d;
    float x = bf16_to_f32(in_bf16[off]);
    if constexpr (HAS_BIAS) {
        x = bf16_to_f32(f32_to_bf16_rne(x + bf16_to_f32(bias_bf16[d])));
    }
    float y;
    if constexpr (GELU_MODE == 0) {
        constexpr float kSqrt2OverPi = 0.7978845608028654f;
        const float inner = kSqrt2OverPi * fmaf(0.044715f * x * x, x, x);
        y = 0.5f * x * (1.0f + tanhf(inner));
    } else {
        constexpr float kInvSqrt2 = 0.7071067811865475f;
        y = 0.5f * x * (1.0f + erff(x * kInvSqrt2));
    }
    out_bf16[off] = f32_to_bf16_rne(y);
}

// ============================================================================
// 10. Pixtral 2x2 Channel-Major Spatial Unfold: [H*W, D] -> [(H/2)*(W/2), D*4]
// ============================================================================
__global__ __launch_bounds__(256, 4)
void vision_patch_merge_unfold_2x2_kernel(
    const uint16_t* __restrict__ in,
    uint16_t*       __restrict__ out,
    int32_t                      grid_h,
    int32_t                      grid_w,
    int32_t                      dim
) {
    const int m = int(blockIdx.x);
    const int c = int(blockIdx.y) * 256 + int(threadIdx.x);
    if (c >= dim) return;
    const int merged_w = grid_w >> 1;
    const int mr = m / merged_w;
    const int mc = m - mr * merged_w;
    const int r0 = mr * 2;
    const int c0 = mc * 2;
    if (r0 + 1 >= grid_h || c0 + 1 >= grid_w) return;

    const int64_t p00 = int64_t(r0) * grid_w + c0;
    const int64_t p01 = p00 + 1;
    const int64_t p10 = int64_t(r0 + 1) * grid_w + c0;
    const int64_t p11 = p10 + 1;

    uint16_t* dst = out + int64_t(m) * (int64_t(dim) * 4) + int64_t(c) * 4;
    dst[0] = in[p00 * dim + c];
    dst[1] = in[p01 * dim + c];
    dst[2] = in[p10 * dim + c];
    dst[3] = in[p11 * dim + c];
}

// ============================================================================
// 11. DSV4.1 3x3 Zero-Padded Channel-Major Spatial Unfold: [H*W, D] -> [Ho*Wo, D*9]
// ============================================================================
__global__ __launch_bounds__(256, 4)
void vision_aligner_unfold_3x3_kernel(
    const uint16_t* __restrict__ in,
    uint16_t*       __restrict__ out,
    int32_t                      grid_h,
    int32_t                      grid_w,
    int32_t                      dim
) {
    const int m = int(blockIdx.x);
    const int c = int(blockIdx.y) * 256 + int(threadIdx.x);
    if (c >= dim) return;
    const int w_out = (grid_w + 2) / 3;
    const int mr = m / w_out;
    const int mc = m - mr * w_out;
    const int r0 = mr * 3;
    const int c0 = mc * 3;

    uint16_t* dst = out + int64_t(m) * (int64_t(dim) * 9) + int64_t(c) * 9;
    #pragma unroll
    for (int dr = 0; dr < 3; ++dr) {
        const int rr = r0 + dr;
        #pragma unroll
        for (int dc = 0; dc < 3; ++dc) {
            const int cc = c0 + dc;
            const int k = dr * 3 + dc;
            dst[k] = (rr < grid_h && cc < grid_w)
                ? in[(int64_t(rr) * grid_w + cc) * dim + c]
                : uint16_t(0);
        }
    }
}

} // namespace sybila_vision_k

// ============================================================================
// Extern "C" ABI Wrappers (include/sybila/ops.h Section C)
// ============================================================================
extern "C" {

void sybila_vision_rmsnorm_bf16(
    const void* x_bf16, const void* weight_bf16, void* out_bf16,
    int32_t num_tokens, int32_t dim, float eps, hipStream_t stream
) {
    if (num_tokens <= 0 || dim <= 0) return;
    hipLaunchKernelGGL(
        sybila_vision_k::vision_rmsnorm_bf16_kernel,
        dim3(uint32_t(num_tokens)), dim3(256), 0, stream,
        reinterpret_cast<const uint16_t*>(x_bf16),
        reinterpret_cast<const uint16_t*>(weight_bf16),
        reinterpret_cast<uint16_t*>(out_bf16),
        dim, eps);
}

void sybila_vision_layernorm_bf16(
    const void* x_bf16, const void* weight_bf16, const void* bias_bf16,
    void* out_bf16, int32_t num_tokens, int32_t dim, float eps, hipStream_t stream
) {
    if (num_tokens <= 0 || dim <= 0) return;
    hipLaunchKernelGGL(
        sybila_vision_k::vision_layernorm_bf16_kernel,
        dim3(uint32_t(num_tokens)), dim3(256), 0, stream,
        reinterpret_cast<const uint16_t*>(x_bf16),
        reinterpret_cast<const uint16_t*>(weight_bf16),
        reinterpret_cast<const uint16_t*>(bias_bf16),
        reinterpret_cast<uint16_t*>(out_bf16),
        dim, eps);
}

void sybila_vision_patch_bias_pos_embed_bf16(
    const void* proj_out_bf16, const void* proj_bias_bf16, const void* pos_embed_bf16,
    const int32_t* pos_indices, const float* pos_weights, void* out_bf16,
    int32_t num_patches, int32_t hidden_size, hipStream_t stream
) {
    if (num_patches <= 0 || hidden_size <= 0) return;
    hipLaunchKernelGGL(
        sybila_vision_k::vision_patch_bias_pos_embed_kernel,
        dim3(uint32_t(num_patches)), dim3(256), 0, stream,
        reinterpret_cast<const uint16_t*>(proj_out_bf16),
        reinterpret_cast<const uint16_t*>(proj_bias_bf16),
        reinterpret_cast<const uint16_t*>(pos_embed_bf16),
        pos_indices, pos_weights,
        reinterpret_cast<uint16_t*>(out_bf16),
        hidden_size);
}

void sybila_vision_qkv_rope_split_bf16(
    const void* qkv_raw_bf16, const void* qkv_bias_bf16,
    const float* cos_f32, const float* sin_f32,
    void* q_out_bf16, void* k_out_bf16, void* v_out_bf16,
    int32_t num_patches, int32_t num_heads, int32_t head_dim,
    int32_t rope_mode, hipStream_t stream
) {
    if (num_patches <= 0 || num_heads <= 0 || head_dim <= 0) return;
    const dim3 grid{static_cast<uint32_t>(num_patches), static_cast<uint32_t>(num_heads)};
    const auto* qkv = reinterpret_cast<const uint16_t*>(qkv_raw_bf16);
    const auto* b   = reinterpret_cast<const uint16_t*>(qkv_bias_bf16);
    auto* qo = reinterpret_cast<uint16_t*>(q_out_bf16);
    auto* ko = reinterpret_cast<uint16_t*>(k_out_bf16);
    auto* vo = reinterpret_cast<uint16_t*>(v_out_bf16);

    #define LAUNCH_QKV(RM, HB) \
        hipLaunchKernelGGL(HIP_KERNEL_NAME(sybila_vision_k::vision_qkv_rope_split_kernel<RM, HB>), \
            grid, dim3(64), 0, stream, qkv, b, cos_f32, sin_f32, qo, ko, vo, num_patches, num_heads, head_dim)

    if (rope_mode == 1) {
        if (b) { LAUNCH_QKV(1, true); } else { LAUNCH_QKV(1, false); }
    } else if (rope_mode == 2) {
        if (b) { LAUNCH_QKV(2, true); } else { LAUNCH_QKV(2, false); }
    } else {
        if (b) { LAUNCH_QKV(0, true); } else { LAUNCH_QKV(0, false); }
    }
    #undef LAUNCH_QKV
}

void sybila_vision_sdpa_varlen_bf16(
    const void* q_bf16, const void* k_bf16, const void* v_bf16, void* out_bf16,
    const int32_t* cu_seqlens_host, int32_t num_images, int32_t total_patches,
    int32_t num_heads, int32_t head_dim, float scale, hipStream_t stream
) {
    if (total_patches <= 0 || num_heads <= 0 || head_dim <= 0) return;
    int32_t default_cu[2] = {0, total_patches};
    const int32_t* cu = (cu_seqlens_host && num_images > 0) ? cu_seqlens_host : default_cu;
    const int32_t n_imgs = (cu_seqlens_host && num_images > 0) ? num_images : 1;

    const auto* qp = reinterpret_cast<const uint16_t*>(q_bf16);
    const auto* kp = reinterpret_cast<const uint16_t*>(k_bf16);
    const auto* vp = reinterpret_cast<const uint16_t*>(v_bf16);
    auto*       op = reinterpret_cast<uint16_t*>(out_bf16);

    if (head_dim != 128 && head_dim != 72 && head_dim != 64) return;
    for (int32_t img = 0; img < n_imgs; ++img) {
        const int32_t s0  = cu[img];
        const int32_t s1  = cu[img + 1];
        if (s0 < 0 || s1 <= s0 || s1 > total_patches) continue;
        const int32_t len = s1 - s0;

        if (head_dim == 128) {
            hipLaunchKernelGGL(
                sybila_vision_k::vision_sdpa_hd128_kernel,
                dim3(uint32_t((len + 3) / 4), uint32_t(num_heads)), dim3(256), 0, stream,
                qp, kp, vp, op, s0, len, total_patches, num_heads, scale);
        } else if (head_dim == 72) {
            hipLaunchKernelGGL(
                sybila_vision_k::vision_sdpa_hd72_kernel,
                dim3(uint32_t((len + 7) / 8), uint32_t(num_heads)), dim3(256), 0, stream,
                qp, kp, vp, op, s0, len, total_patches, num_heads, scale);
        } else if (head_dim == 64) {
            hipLaunchKernelGGL(
                sybila_vision_k::vision_sdpa_hd64_kernel,
                dim3(uint32_t((len + 15) / 16), uint32_t(num_heads)), dim3(256), 0, stream,
                qp, kp, vp, op, s0, len, total_patches, num_heads, scale);
        }
    }
}

void sybila_vision_softmax_scale_f32_to_bf16(
    const float* scores_f32, void* probs_bf16,
    int32_t num_rows, int32_t cols, float scale, hipStream_t stream
) {
    if (num_rows <= 0 || cols <= 0) return;
    hipLaunchKernelGGL(
        sybila_vision_k::vision_softmax_scale_f32_to_bf16_kernel,
        dim3(uint32_t(num_rows)), dim3(256), 0, stream,
        scores_f32, reinterpret_cast<uint16_t*>(probs_bf16), cols, scale);
}

void sybila_vision_bias_residual_bf16(
    const void* in_bf16, const void* bias_bf16, const void* residual_bf16,
    void* out_bf16, int32_t num_tokens, int32_t dim, hipStream_t stream
) {
    if (num_tokens <= 0 || dim <= 0) return;
    const dim3 grid{static_cast<uint32_t>(num_tokens), static_cast<uint32_t>((dim + 255) / 256)};
    const auto* inp = reinterpret_cast<const uint16_t*>(in_bf16);
    const auto* bp  = reinterpret_cast<const uint16_t*>(bias_bf16);
    const auto* rp  = reinterpret_cast<const uint16_t*>(residual_bf16);
    auto*       op  = reinterpret_cast<uint16_t*>(out_bf16);

    if (bp && rp) {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(sybila_vision_k::vision_bias_residual_kernel<true, true>),
                           grid, dim3(256), 0, stream, inp, bp, rp, op, dim);
    } else if (bp) {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(sybila_vision_k::vision_bias_residual_kernel<true, false>),
                           grid, dim3(256), 0, stream, inp, bp, nullptr, op, dim);
    } else if (rp) {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(sybila_vision_k::vision_bias_residual_kernel<false, true>),
                           grid, dim3(256), 0, stream, inp, nullptr, rp, op, dim);
    } else {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(sybila_vision_k::vision_bias_residual_kernel<false, false>),
                           grid, dim3(256), 0, stream, inp, nullptr, nullptr, op, dim);
    }
}

void sybila_vision_swiglu_bf16(
    const void* gate_up_bf16, void* out_bf16,
    int32_t num_tokens, int32_t inter_size, hipStream_t stream
) {
    if (num_tokens <= 0 || inter_size <= 0) return;
    hipLaunchKernelGGL(
        sybila_vision_k::vision_swiglu_bf16_kernel,
        dim3(uint32_t(num_tokens), uint32_t((inter_size + 255) / 256)), dim3(256), 0, stream,
        reinterpret_cast<const uint16_t*>(gate_up_bf16),
        reinterpret_cast<uint16_t*>(out_bf16), inter_size);
}

void sybila_vision_bias_gelu_bf16(
    const void* in_bf16, const void* bias_bf16, void* out_bf16,
    int32_t num_tokens, int32_t dim, int32_t gelu_mode, hipStream_t stream
) {
    if (num_tokens <= 0 || dim <= 0) return;
    const dim3 grid{static_cast<uint32_t>(num_tokens), static_cast<uint32_t>((dim + 255) / 256)};
    const auto* inp = reinterpret_cast<const uint16_t*>(in_bf16);
    const auto* bp  = reinterpret_cast<const uint16_t*>(bias_bf16);
    auto*       op  = reinterpret_cast<uint16_t*>(out_bf16);

    if (gelu_mode == 0) {
        if (bp) hipLaunchKernelGGL(HIP_KERNEL_NAME(sybila_vision_k::vision_bias_gelu_kernel<true, 0>),  grid, dim3(256), 0, stream, inp, bp, op, dim);
        else    hipLaunchKernelGGL(HIP_KERNEL_NAME(sybila_vision_k::vision_bias_gelu_kernel<false, 0>), grid, dim3(256), 0, stream, inp, nullptr, op, dim);
    } else {
        if (bp) hipLaunchKernelGGL(HIP_KERNEL_NAME(sybila_vision_k::vision_bias_gelu_kernel<true, 1>),  grid, dim3(256), 0, stream, inp, bp, op, dim);
        else    hipLaunchKernelGGL(HIP_KERNEL_NAME(sybila_vision_k::vision_bias_gelu_kernel<false, 1>), grid, dim3(256), 0, stream, inp, nullptr, op, dim);
    }
}

void sybila_vision_patch_merge_unfold_bf16(
    const void* in_bf16, void* out_bf16,
    int32_t grid_h, int32_t grid_w, int32_t dim, hipStream_t stream
) {
    if (grid_h < 2 || grid_w < 2 || dim <= 0) return;
    const int64_t n_merged = int64_t(grid_h >> 1) * int64_t(grid_w >> 1);
    if (n_merged <= 0 || n_merged > 0x7FFFFFFFLL) return;
    hipLaunchKernelGGL(
        sybila_vision_k::vision_patch_merge_unfold_2x2_kernel,
        dim3(uint32_t(n_merged), uint32_t((dim + 255) / 256)), dim3(256), 0, stream,
        reinterpret_cast<const uint16_t*>(in_bf16),
        reinterpret_cast<uint16_t*>(out_bf16), grid_h, grid_w, dim);
}

void sybila_vision_aligner_unfold_3x3_bf16(
    const void* in_bf16, void* out_bf16,
    int32_t grid_h, int32_t grid_w, int32_t dim, hipStream_t stream
) {
    if (grid_h <= 0 || grid_w <= 0 || dim <= 0) return;
    const int64_t n_out = int64_t((grid_h + 2) / 3) * int64_t((grid_w + 2) / 3);
    if (n_out <= 0 || n_out > 0x7FFFFFFFLL) return;
    hipLaunchKernelGGL(
        sybila_vision_k::vision_aligner_unfold_3x3_kernel,
        dim3(uint32_t(n_out), uint32_t((dim + 255) / 256)), dim3(256), 0, stream,
        reinterpret_cast<const uint16_t*>(in_bf16),
        reinterpret_cast<uint16_t*>(out_bf16), grid_h, grid_w, dim);
}

} // extern "C"
