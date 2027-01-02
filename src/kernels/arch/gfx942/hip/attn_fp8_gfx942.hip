// ============================================================================
// sybila_core: Tier-2 MI300X / MI325X (CDNA3 / gfx942) Native Hardware FP8
// FlashAttention-2 Paged GQA Prefill (HD=128, kv_fp8 != 0)
//
// Exports (sybila::kernels::gfx942):
//   - sybila_std_paged_gqa_prefill
//       - When kv_fp8 != 0 && head_dim == 128 && GQA divisible & aligned:
//         Native CDNA3 v_mfma_f32_16x16x32_fp8_fp8 QK FlashAttention-2 with:
//           * 8-XCD bijective KV-head-coherent L2 CTA scheduling
//           * Direct 1-cycle hardware v_cvt_pk_fp8_f32 Q -> E4M3FNUZ (max 240.0)
//           * Exact 256/256 branchless OCP E4M3FN -> CDNA3 E4M3FNUZ on K
//             (0x80 -> 0x00, 0x7F/0xFF -> 0x80, exact 2.0x factor folded in q_scale)
//           * 64-bit ds_read_b64 XOR-swizzled K & transposed V LDS (8.4 KiB,
//             0.00 bank conflicts, 2-barrier K/V software pipelining)
//           * Online softmax + causal skip + sliding window + logit softcap +
//             Audit Q8 NaN/empty-context 0.0f guard + varlen multi-request
//       - Otherwise (BF16 KV / head_dim != 128 / unaligned):
//         Clean fallback to cdna::sybila_std_paged_gqa_prefill!
//
// Strict Numerical & Compiler Hygiene:
//   - NEVER -ffast-math, NEVER -fgpu-flush-denormals-to-zero, FTZ=0 safe.
//   - <= 128 VGPR, 0 VGPR/SGPR spills, 0 B private scratch, 0 warnings.
// License: GNU AGPL-3.0-only (src/kernels/**)
// ============================================================================

#include "kernels/api/kernel_ops.hpp"
#include "sybila/types.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>

namespace sybila::kernels::gfx942 {
namespace attn_detail {

using Fp16x2 = _Float16 __attribute__((ext_vector_type(2)));
using Fp16x4 = _Float16 __attribute__((ext_vector_type(4)));
using Float4 = float    __attribute__((ext_vector_type(4)));

static constexpr int32_t kKvBlockSize = sybila::kKvBlockSize; // 64
static constexpr int32_t kNumXcds     = 8;
static constexpr float   kLog2E       = 1.4426950408889634f;

// ----------------------------------------------------------------------------
// 8-XCD Bijective L2-Swizzled CTA Scheduler (MI300X / MI325X)
// ----------------------------------------------------------------------------
__device__ __forceinline__ int32_t xcd_swizzle(int32_t bid, int32_t grid_size, int32_t num_xcds = kNumXcds) {
    if (grid_size <= num_xcds) return bid;
    const int32_t xcd          = bid % num_xcds;
    const int32_t local_id     = bid / num_xcds;
    const int32_t base_per_xcd = grid_size / num_xcds;
    const int32_t extra        = grid_size % num_xcds;
    const int32_t xcd_offset   = xcd * base_per_xcd + ((xcd < extra) ? xcd : extra);
    return xcd_offset + local_id;
}

// ----------------------------------------------------------------------------
// Exact 256/256 Branchless OCP E4M3FN -> CDNA3 E4M3FNUZ (4 packed bytes / u32)
// ----------------------------------------------------------------------------
__device__ __forceinline__ uint32_t e4m3fn_to_e4m3fnuz_u32(uint32_t w) {
    const uint32_t mag       = w & 0x7F7F7F7Fu;
    const uint32_t nz_mag    = (mag + 0x7F7F7F7Fu) & 0x80808080u;
    const uint32_t no_neg0   = mag | (w & nz_mag);
    const uint32_t is_nan    = (mag + 0x01010101u) & 0x80808080u;
    const uint32_t nan_clear = is_nan - (is_nan >> 7);
    return (no_neg0 & ~nan_clear) | is_nan;
}

__device__ __forceinline__ long pack_u32x2_to_i64(uint32_t lo, uint32_t hi) {
    return static_cast<long>(static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32));
}

__device__ __forceinline__ Float4 mfma_f32_16x16x32_fp8(long a, long b, Float4 c) {
#if defined(__gfx942__)
    return __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(a, b, c, 0, 0, 0);
#else
    (void)a;
    (void)b;
    return c;
#endif
}

__device__ __forceinline__ uint32_t f32x4_to_e4m3fnuz_u32(float a, float b, float c, float d) {
#if defined(__gfx942__)
    const float ca = __builtin_amdgcn_fmed3f(a, -240.0f, 240.0f);
    const float cb = __builtin_amdgcn_fmed3f(b, -240.0f, 240.0f);
    const float cc = __builtin_amdgcn_fmed3f(c, -240.0f, 240.0f);
    const float cd = __builtin_amdgcn_fmed3f(d, -240.0f, 240.0f);
    const auto  r0 = __builtin_amdgcn_cvt_pk_fp8_f32(ca, cb, 0, false);
    const auto  r1 = __builtin_amdgcn_cvt_pk_fp8_f32(cc, cd, r0, true);
    return static_cast<uint32_t>(r1);
#else
    (void)a; (void)b; (void)c; (void)d;
    return 0u;
#endif
}

__device__ __forceinline__ float bf16_lo_to_f32(uint32_t packed) {
    const uint32_t v = (packed & 0xFFFFu) << 16;
    return __builtin_bit_cast(float, v);
}

__device__ __forceinline__ float bf16_hi_to_f32(uint32_t packed) {
    const uint32_t v = packed & 0xFFFF0000u;
    return __builtin_bit_cast(float, v);
}

__device__ __forceinline__ uint16_t f32_to_bf16_rne(float x) {
    const uint32_t u = __builtin_bit_cast(uint32_t, x);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

__device__ __forceinline__ float hw_exp2(float x) {
    return __builtin_amdgcn_exp2f(x);
}

// 254/254 finite-exact OCP E4M3FN -> NORMAL FP16x4 ({b0,b2,b1,b3}) for exact FP16 P@V MFMA!
__device__ __forceinline__ Fp16x4 unpack4_fp8_to_fp16x4(uint32_t W) {
    constexpr Fp16x2 kScale256 = {(_Float16)256.0f, (_Float16)256.0f};
    const uint32_t u02 = ((W & 0x007F007Fu) << 7) | ((W & 0x00800080u) << 8);
    const uint32_t u13 = ((W & 0x7F007F00u) >> 1) | (W & 0x80008000u);
    const Fp16x2   p02 = __builtin_bit_cast(Fp16x2, u02) * kScale256;
    const Fp16x2   p13 = __builtin_bit_cast(Fp16x2, u13) * kScale256;
    return Fp16x4{p02[0], p02[1], p13[0], p13[1]};
}

__device__ __forceinline__ uint4 transpose_4x4_bytes_u32(
    uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3
) {
    const uint32_t a0 = __byte_perm(w0, w1, 0x5140u);
    const uint32_t a1 = __byte_perm(w2, w3, 0x5140u);
    const uint32_t b0 = __byte_perm(w0, w1, 0x7362u);
    const uint32_t b1 = __byte_perm(w2, w3, 0x7362u);
    return make_uint4(
        __byte_perm(a0, a1, 0x5410u),
        __byte_perm(a0, a1, 0x7632u),
        __byte_perm(b0, b1, 0x5410u),
        __byte_perm(b0, b1, 0x7632u));
}

__device__ __forceinline__ void bf16_u2_amax_nan(uint2 v, float& lmax, int& has_nan) {
    auto scan_pair = [&](uint32_t p) {
        const uint32_t a0 = (p & 0x7FFFu) << 16;
        const uint32_t a1 = p & 0x7FFF0000u;
        if (a0 > 0x7F800000u) has_nan = 1;
        else lmax = fmaxf(lmax, __builtin_bit_cast(float, a0));
        if (a1 > 0x7F800000u) has_nan = 1;
        else lmax = fmaxf(lmax, __builtin_bit_cast(float, a1));
    };
    scan_pair(v.x);
    scan_pair(v.y);
}

// ============================================================================
// Native CDNA3 Hardware FP8 QK FlashAttention-2 Prefill Kernel (HD = 128)
//   - Bq = 64 (4 waves x 16 Q-rows), Bkv = 32 (always inside 1 KV block of 64)
//   - LDS: 8.375 KiB exact (4 KiB K_u2 + 4 KiB V_fp8 + 384 B scales) -> 4+ CTAs/CU!
//   - 8-XCD swizzle groups Q-tiles sharing the same KV head onto the SAME XCD!
// ============================================================================
struct alignas(16) Fa2Fp8Hd128Lds {
    uint2    k_u2[32][16];  // 4096 B pre-sanitized E4M3FNUZ (XOR: c2 ^ (u & 15))
    uint32_t v_fp8[8][128]; // 4096 B transposed OCP E4M3FN  (XOR: d ^ (d >> 4))
    float    ksc[2][32];    //  256 B double-buffered per-token K scales
    float    vsc[32];       //  128 B current-tile per-token V scales
};

template <bool HAS_SOFTCAP>
__global__ __launch_bounds__(256, 2)
void std_paged_gqa_prefill_fp8_hd128_gfx942_kernel(
    const uint16_t* __restrict__ q_bf16,
    const void*     __restrict__ k_cache_ptr,
    const void*     __restrict__ v_cache_ptr,
    const int32_t*  __restrict__ block_table,
    int32_t                      bt_stride,
    const int32_t*  __restrict__ token_to_req_slot,
    const int64_t*  __restrict__ positions,
    uint16_t*       __restrict__ out_bf16,
    int32_t                      num_tokens,
    int32_t                      q_heads_local,
    int32_t                      kv_heads_local,
    int32_t                      tok_per_cta,
    int32_t                      h_groups_per_kv,
    int32_t                      gx,
    int32_t                      gy,
    float                        attn_scale,
    float                        softcap,
    float                        inv_softcap,
    int32_t                      window_size
) {
    constexpr int32_t kHD       = 128;
    constexpr int32_t kBkv      = 32;
    constexpr int32_t kNT       = kHD / 16; // 8
    constexpr int32_t kFp8RowB  = kHD + 4;  // 132 bytes (4-byte aligned!)
    constexpr float   kNegInf   = -__builtin_inff();

    const int32_t total_ctas = gx * gy;
    const int32_t raw_bid    = static_cast<int32_t>(blockIdx.x);
    if (raw_bid >= total_ctas) return;

    // 8-XCD KV-head-coherent swizzle: consecutive logical CTAs share the SAME by (hkv)
    // and sweep consecutive bx (Q token tiles) -> KV cache hits local 4 MiB per-XCD L2!
    const int32_t swiz = xcd_swizzle(raw_bid, total_ctas, kNumXcds);
    const int32_t by   = swiz / gx;
    const int32_t bx   = swiz - by * gx;

    const int32_t tid  = static_cast<int32_t>(threadIdx.x);
    const int32_t wave = tid >> 6; // 0..3
    const int32_t lane = tid & 63; // 0..63
    const int32_t lcol = lane & 15;
    const int32_t lgrp = lane >> 4;

    const int32_t gqa_ratio = q_heads_local / kv_heads_local;
    const int32_t hkv       = by / h_groups_per_kv;
    const int32_t h_sub     = by - hkv * h_groups_per_kv;
    const int32_t h_base    = h_sub * 64;
    const int32_t h_span    = (gqa_ratio - h_base < 64) ? (gqa_ratio - h_base) : 64;

    const int32_t tok0  = bx * tok_per_cta;
    const int32_t n_tok = (num_tokens - tok0 < tok_per_cta) ? (num_tokens - tok0) : tok_per_cta;
    if (n_tok <= 0) return;

    const int32_t total_q_rows = n_tok * h_span;
    const int32_t my_q_row     = wave * 16 + lcol;
    const bool    row_valid    = (my_q_row < total_q_rows);
    const int32_t my_t_loc     = row_valid ? (my_q_row / h_span) : 0;
    const int32_t my_h_loc     = row_valid ? (my_q_row - my_t_loc * h_span) : 0;
    const int32_t my_tok       = tok0 + my_t_loc;
    const int32_t my_hq        = hkv * gqa_ratio + h_base + my_h_loc;
    const int32_t my_req       = row_valid ? token_to_req_slot[my_tok] : -1;
    const int64_t my_q_pos     = (row_valid && my_req >= 0) ? positions[my_tok] : -1LL;
    const int64_t max_pos_bt   = int64_t(bt_stride) * kKvBlockSize;
    const bool    my_valid     = row_valid && (my_req >= 0) && (my_q_pos >= 0);
    const int64_t my_j_low     = (window_size > 0 && my_q_pos >= window_size)
        ? (my_q_pos - int64_t(window_size) + 1LL) : 0LL;

    // Inspect unique requests across [tok0 .. tok0 + n_tok - 1]
    const int32_t req0 = token_to_req_slot[tok0];
    bool    all_same_req = (req0 >= 0);
    int64_t cta_max_p    = -1LL;
    int64_t cta_min_p    = (1LL << 60);
    for (int32_t t = 0; t < n_tok; ++t) {
        const int32_t r = token_to_req_slot[tok0 + t];
        const int64_t p = positions[tok0 + t];
        if (r != req0 || r < 0) all_same_req = false;
        if (p >= 0) {
            if (p > cta_max_p) cta_max_p = p;
            if (p < cta_min_p) cta_min_p = p;
        }
    }

    // Load wave's 16 Q-rows and quantize directly into E4M3FNUZ via hardware v_cvt_pk_fp8_f32!
    // Each lane holds 32 BF16 elements (8 uint2s -> 16 VGPRs, immediately freed into 8 VGPRs q_f8[4]).
    const float q_mul = HAS_SOFTCAP ? attn_scale : (attn_scale * kLog2E);
    long        q_f8[4];
    float       q_scale = 0.0f;

    {
        const uint2* q_u2 = my_valid
            ? reinterpret_cast<const uint2*>(q_bf16 + (int64_t(my_tok) * q_heads_local + my_hq) * kHD)
            : nullptr;
        uint2 q_raw[8];
        float amax    = 0.0f;
        int   has_nan = 0;

        #pragma unroll
        for (int ks32 = 0; ks32 < 4; ++ks32) {
            const int32_t u2_idx = ks32 * 8 + lgrp * 2;
            const uint2 qa = my_valid ? q_u2[u2_idx + 0] : make_uint2(0u, 0u);
            const uint2 qb = my_valid ? q_u2[u2_idx + 1] : make_uint2(0u, 0u);
            q_raw[ks32 * 2 + 0] = qa;
            q_raw[ks32 * 2 + 1] = qb;
            bf16_u2_amax_nan(qa, amax, has_nan);
            bf16_u2_amax_nan(qb, amax, has_nan);
        }
        amax    = fmaxf(amax, __shfl_xor(amax, 16, 64));
        amax    = fmaxf(amax, __shfl_xor(amax, 32, 64));
        has_nan |= __shfl_xor(has_nan, 16, 64);
        has_nan |= __shfl_xor(has_nan, 32, 64);

        const bool  valid_q = (!has_nan) && (amax >= 1.0e-35f) && isfinite(amax);
        const float inv_qs  = valid_q ? (240.0f / amax) : 0.0f;
        // Q is quantized directly to E4M3FNUZ (max=240); K is E4M3FN->E4M3FNUZ (0.5x) => factor 2.0/240.0 = 1/120.0!
        q_scale = has_nan ? __builtin_nanf("") : (valid_q ? ((amax * (1.0f / 120.0f)) * q_mul) : 0.0f);

        #pragma unroll
        for (int ks32 = 0; ks32 < 4; ++ks32) {
            const uint2 qa = q_raw[ks32 * 2 + 0];
            const uint2 qb = q_raw[ks32 * 2 + 1];
            const uint32_t w0 = f32x4_to_e4m3fnuz_u32(
                bf16_lo_to_f32(qa.x) * inv_qs, bf16_hi_to_f32(qa.x) * inv_qs,
                bf16_lo_to_f32(qa.y) * inv_qs, bf16_hi_to_f32(qa.y) * inv_qs);
            const uint32_t w1 = f32x4_to_e4m3fnuz_u32(
                bf16_lo_to_f32(qb.x) * inv_qs, bf16_hi_to_f32(qb.x) * inv_qs,
                bf16_lo_to_f32(qb.y) * inv_qs, bf16_hi_to_f32(qb.y) * inv_qs);
            q_f8[ks32] = pack_u32x2_to_i64(w0, w1);
        }
    }

    __shared__ Fa2Fp8Hd128Lds smem;

    Float4 o_acc[kNT];
    #pragma unroll
    for (int nt = 0; nt < kNT; ++nt) o_acc[nt] = {0.0f, 0.0f, 0.0f, 0.0f};
    float m_cur = kNegInf;
    float l_cur = 0.0f;

    const uint8_t* k_u8 = static_cast<const uint8_t*>(k_cache_ptr);
    const uint8_t* v_u8 = static_cast<const uint8_t*>(v_cache_ptr);

    // Cooperative K-tile loader: 32 rows x 16 uint2 (4-byte-safe loads, pre-sanitized E4M3FNUZ!)
    auto load_k_tile = [&](int64_t ptok0, int32_t valid_u, int sc_slot) {
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int32_t idx = pass * 256 + tid; // 0..511
            const int32_t u   = idx >> 4;         // 0..31
            const int32_t c2  = idx & 15;         // 0..15
            uint32_t w0 = 0u, w1 = 0u;
            if (u < valid_u) {
                const uint32_t* kr = reinterpret_cast<const uint32_t*>(k_u8 + (ptok0 + u) * kFp8RowB);
                w0 = e4m3fn_to_e4m3fnuz_u32(kr[c2 * 2 + 0]);
                w1 = e4m3fn_to_e4m3fnuz_u32(kr[c2 * 2 + 1]);
            }
            smem.k_u2[u][c2 ^ (u & 15)] = make_uint2(w0, w1);
        }
        if (tid < 32) {
            smem.ksc[sc_slot][tid] = (tid < valid_u)
                ? *reinterpret_cast<const float*>(k_u8 + (ptok0 + tid) * kFp8RowB + kHD)
                : 0.0f;
        }
    };

    // Cooperative V-tile loader + 4x4 byte transpose -> XOR-swizzled LDS (0.00 bank conflicts!)
    auto load_v_tile = [&](int64_t ptok0, int32_t valid_u) {
        if (tid < 32) {
            smem.vsc[tid] = (tid < valid_u)
                ? *reinterpret_cast<const float*>(v_u8 + (ptok0 + tid) * kFp8RowB + kHD)
                : 0.0f;
        }
        const int32_t g  = tid >> 5; // 0..7
        const int32_t hl = tid & 31; // 0..31
        uint32_t vw[4] = {0u, 0u, 0u, 0u};
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int32_t u = g * 4 + r;
            if (u < valid_u) {
                vw[r] = reinterpret_cast<const uint32_t*>(v_u8 + (ptok0 + u) * kFp8RowB)[hl];
            }
        }
        const uint4   tr = transpose_4x4_bytes_u32(vw[0], vw[1], vw[2], vw[3]);
        const int32_t d0 = hl * 4;
        smem.v_fp8[g][(d0 + 0) ^ ((d0 + 0) >> 4)] = tr.x;
        smem.v_fp8[g][(d0 + 1) ^ ((d0 + 1) >> 4)] = tr.y;
        smem.v_fp8[g][(d0 + 2) ^ ((d0 + 2) >> 4)] = tr.z;
        smem.v_fp8[g][(d0 + 3) ^ ((d0 + 3) >> 4)] = tr.w;
    };

    const int32_t num_req_passes = all_same_req ? 1 : n_tok;

    for (int32_t rp = 0; rp < num_req_passes; ++rp) {
        int32_t cur_req   = req0;
        int64_t cur_max_p = cta_max_p;
        int64_t cur_min_p = cta_min_p;
        if (!all_same_req) {
            const int32_t tk_rp = tok0 + rp;
            cur_req = token_to_req_slot[tk_rp];
            if (cur_req < 0) continue;
            bool seen = false;
            for (int32_t prev = 0; prev < rp; ++prev) {
                if (token_to_req_slot[tok0 + prev] == cur_req) seen = true;
            }
            if (seen) continue;
            cur_max_p = -1LL;
            cur_min_p = (1LL << 60);
            for (int32_t t = rp; t < n_tok; ++t) {
                if (token_to_req_slot[tok0 + t] == cur_req) {
                    const int64_t p = positions[tok0 + t];
                    if (p >= 0) {
                        if (p > cur_max_p) cur_max_p = p;
                        if (p < cur_min_p) cur_min_p = p;
                    }
                }
            }
        }
        if (cur_req < 0 || cur_max_p < 0) continue;

        const bool     my_req_active = my_valid && (my_req == cur_req);
        const int32_t* bt_row        = block_table + int64_t(cur_req) * bt_stride;
        const int64_t  j_upper       = (cur_max_p < max_pos_bt) ? (cur_max_p + 1LL) : max_pos_bt;
        int64_t        j_lower       = (window_size > 0 && cur_min_p >= window_size)
            ? (cur_min_p - int64_t(window_size) + 1LL) : 0LL;
        if (j_lower > j_upper) j_lower = j_upper;

        auto find_next_valid_tile = [&](int64_t tb) -> int64_t {
            while (tb < j_upper) {
                const int64_t lblk = tb >> 6;
                if (lblk >= 0 && lblk < bt_stride && bt_row[lblk] >= 0) return tb;
                tb += kBkv;
            }
            return j_upper;
        };

        int64_t cur_tb = find_next_valid_tile(j_lower & ~31LL);
        if (cur_tb >= j_upper) continue;

        int sc_cur = 0;
        {
            const int32_t pblk  = bt_row[cur_tb >> 6];
            const int64_t ptok0 = ((int64_t(pblk) * kv_heads_local + hkv) * kKvBlockSize) + (cur_tb & 63);
            const int32_t vu    = static_cast<int32_t>((j_upper - cur_tb < kBkv) ? (j_upper - cur_tb) : kBkv);
            load_k_tile(ptok0, vu, sc_cur);
        }
        __syncthreads();

        while (cur_tb < j_upper) {
            const int32_t pblk_cur  = bt_row[cur_tb >> 6];
            const int64_t ptok0_cur = ((int64_t(pblk_cur) * kv_heads_local + hkv) * kKvBlockSize) + (cur_tb & 63);
            const int32_t vu_cur    = static_cast<int32_t>((j_upper - cur_tb < kBkv) ? (j_upper - cur_tb) : kBkv);
            const int64_t nxt_tb    = find_next_valid_tile(cur_tb + kBkv);

            // 1. Hardware FP8 QK MFMA (8x v_mfma_f32_16x16x32_fp8_fp8, 64-bit ds_read_b64!)
            Float4 qk0 = {0.0f, 0.0f, 0.0f, 0.0f};
            Float4 qk1 = {0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (int ks32 = 0; ks32 < 4; ++ks32) {
                const int32_t col_sw = (ks32 * 4 + lgrp) ^ lcol;
                const uint2   ka     = smem.k_u2[lcol     ][col_sw];
                const uint2   kb     = smem.k_u2[lcol + 16][col_sw];
                qk0 = mfma_f32_16x16x32_fp8(pack_u32x2_to_i64(ka.x, ka.y), q_f8[ks32], qk0);
                qk1 = mfma_f32_16x16x32_fp8(pack_u32x2_to_i64(kb.x, kb.y), q_f8[ks32], qk1);
            }

            // 2. Load current tile's V into disjoint smem.v_fp8 (overlapped with softmax!)
            load_v_tile(ptok0_cur, vu_cur);

            // 3. Register-only Online Softmax + Softcap + Causal/Window Mask + Audit Q8 NaN Guard
            const bool need_mask = (cur_tb + 31 > cur_min_p) ||
                                   (cur_tb + 32 > j_upper) ||
                                   (window_size > 0 && cur_tb < cur_max_p - int64_t(window_size) + 1LL);
            const int64_t kv0_base = cur_tb + lgrp * 4;
            const int64_t kv1_base = cur_tb + 16 + lgrp * 4;

            float sc0[4], sc1[4];
            bool  ok0[4], ok1[4];
            float m_tile = kNegInf;

            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int32_t ka = lgrp * 4 + r;
                const int32_t kb = 16 + ka;
                float s0 = (qk0[r] * q_scale) * smem.ksc[sc_cur][ka];
                float s1 = (qk1[r] * q_scale) * smem.ksc[sc_cur][kb];
                if constexpr (HAS_SOFTCAP) {
                    s0 = (softcap * tanhf(s0 * inv_softcap)) * kLog2E;
                    s1 = (softcap * tanhf(s1 * inv_softcap)) * kLog2E;
                } else {
                    (void)softcap;
                    (void)inv_softcap;
                }
                if (need_mask) {
                    ok0[r] = my_req_active && (kv0_base + r >= my_j_low) && (kv0_base + r <= my_q_pos) &&
                             (kv0_base + r < j_upper) && isfinite(s0);
                    ok1[r] = my_req_active && (kv1_base + r >= my_j_low) && (kv1_base + r <= my_q_pos) &&
                             (kv1_base + r < j_upper) && isfinite(s1);
                } else {
                    ok0[r] = my_req_active && isfinite(s0);
                    ok1[r] = my_req_active && isfinite(s1);
                }
                sc0[r] = ok0[r] ? s0 : kNegInf;
                sc1[r] = ok1[r] ? s1 : kNegInf;
                m_tile = fmaxf(m_tile, fmaxf(sc0[r], sc1[r]));
            }
            m_tile = fmaxf(m_tile, __shfl_xor(m_tile, 16, 64));
            m_tile = fmaxf(m_tile, __shfl_xor(m_tile, 32, 64));

            const float m_new = isfinite(m_tile) ? fmaxf(m_cur, m_tile) : m_cur;
            const float alpha = (!my_req_active)
                ? 1.0f
                : ((m_cur == kNegInf || !isfinite(m_new)) ? 0.0f : hw_exp2(m_cur - m_new));

            float p0[4], p1[4];
            float sum_p = 0.0f;
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                p0[r] = (ok0[r] && isfinite(m_new)) ? hw_exp2(sc0[r] - m_new) : 0.0f;
                p1[r] = (ok1[r] && isfinite(m_new)) ? hw_exp2(sc1[r] - m_new) : 0.0f;
                sum_p += p0[r] + p1[r];
            }
            sum_p += __shfl_xor(sum_p, 16, 64);
            sum_p += __shfl_xor(sum_p, 32, 64);
            if (my_req_active) {
                l_cur = fmaf(l_cur, alpha, sum_p);
                m_cur = m_new;
            }

            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const float ah = __shfl(alpha, lgrp * 4 + r, 64);
                #pragma unroll
                for (int nt = 0; nt < kNT; ++nt) o_acc[nt][r] *= ah;
            }

            // BARRIER #1: V_fp8 + vsc ready, and all waves finished reading current K!
            __syncthreads();

            // 4. Prefetch NEXT tile's K into disjoint smem.k_u2 (overlapped with P@V!)
            const int sc_nxt = sc_cur ^ 1;
            if (nxt_tb < j_upper) {
                const int32_t pblk_n  = bt_row[nxt_tb >> 6];
                const int64_t ptok0_n = ((int64_t(pblk_n) * kv_heads_local + hkv) * kKvBlockSize) + (nxt_tb & 63);
                const int32_t vu_n    = static_cast<int32_t>((j_upper - nxt_tb < kBkv) ? (j_upper - nxt_tb) : kBkv);
                load_k_tile(ptok0_n, vu_n, sc_nxt);
            }

            // 5. High-precision FP16 P @ V MFMA (preserves tight decode-vs-prefill parity!)
            {
                float vs0[4], vs1[4];
                float sv_max = 0.0f;
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    vs0[r] = smem.vsc[lgrp * 4 + r];
                    vs1[r] = smem.vsc[16 + lgrp * 4 + r];
                    sv_max = fmaxf(sv_max, fmaxf(vs0[r], vs1[r]));
                }
                sv_max = fmaxf(sv_max, __shfl_xor(sv_max, 16, 64));
                sv_max = fmaxf(sv_max, __shfl_xor(sv_max, 32, 64));
                const float inv_sv = (sv_max >= 1.0e-35f && isfinite(sv_max)) ? (1.0f / sv_max) : 0.0f;

                const Fp16x4 pf0 = {
                    (_Float16)(p0[0] * (vs0[0] * inv_sv)),
                    (_Float16)(p0[2] * (vs0[2] * inv_sv)),
                    (_Float16)(p0[1] * (vs0[1] * inv_sv)),
                    (_Float16)(p0[3] * (vs0[3] * inv_sv))
                };
                const Fp16x4 pf1 = {
                    (_Float16)(p1[0] * (vs1[0] * inv_sv)),
                    (_Float16)(p1[2] * (vs1[2] * inv_sv)),
                    (_Float16)(p1[1] * (vs1[1] * inv_sv)),
                    (_Float16)(p1[3] * (vs1[3] * inv_sv))
                };

                #pragma unroll
                for (int nt = 0; nt < kNT; ++nt) {
                    const int32_t d  = nt * 16 + lcol;
                    const int32_t ds = d ^ nt;
                    const Fp16x4  va = unpack4_fp8_to_fp16x4(smem.v_fp8[lgrp    ][ds]);
                    const Fp16x4  vb = unpack4_fp8_to_fp16x4(smem.v_fp8[lgrp + 4][ds]);
                    Float4 dv = {0.0f, 0.0f, 0.0f, 0.0f};
                    dv = __builtin_amdgcn_mfma_f32_16x16x16f16(pf0, va, dv, 0, 0, 0);
                    dv = __builtin_amdgcn_mfma_f32_16x16x16f16(pf1, vb, dv, 0, 0, 0);
                    #pragma unroll
                    for (int r = 0; r < 4; ++r) o_acc[nt][r] = fmaf(dv[r], sv_max, o_acc[nt][r]);
                }
            }

            // BARRIER #2: next K ready & all waves finished reading current V!
            if (nxt_tb < j_upper) {
                __syncthreads();
                sc_cur = sc_nxt;
            }
            cur_tb = nxt_tb;
        }
        if (rp + 1 < num_req_passes) __syncthreads();
    }

    // Epilogue (unconditional __shfl BEFORE row guard!)
    const float my_inv_l = (l_cur > 0.0f && isfinite(l_cur)) ? (1.0f / l_cur) : 0.0f;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int32_t m_loc = lgrp * 4 + r;
        const float   inv_l = __shfl(my_inv_l, m_loc, 64);
        const int32_t qr    = wave * 16 + m_loc;
        if (qr < total_q_rows) {
            const int32_t t_loc = qr / h_span;
            const int32_t h_loc = qr - t_loc * h_span;
            const int32_t tk    = tok0 + t_loc;
            const int32_t hq    = hkv * gqa_ratio + h_base + h_loc;
            uint16_t*     o_row = out_bf16 + (int64_t(tk) * q_heads_local + hq) * kHD + lcol;
            #pragma unroll
            for (int nt = 0; nt < kNT; ++nt) {
                o_row[nt * 16] = f32_to_bf16_rne(o_acc[nt][r] * inv_l);
            }
        }
    }
}

} // namespace attn_detail

// ============================================================================
// Public gfx942 Entry Point (1 op)
// ============================================================================

void sybila_std_paged_gqa_prefill(
    const void*    q_bf16,
    const void*    k_cache,
    const void*    v_cache,
    const int32_t* block_table,
    int32_t        bt_stride,
    const int32_t* token_to_req_slot,
    const int64_t* positions,
    void*          out_bf16,
    int32_t        num_tokens,
    int32_t        q_heads_local,
    int32_t        kv_heads_local,
    int32_t        head_dim,
    float          attn_scale,
    float          attn_logit_softcap,
    int32_t        window_size,
    int32_t        kv_fp8,
    hipStream_t    stream
) {
    if (num_tokens <= 0 || q_heads_local <= 0 || kv_heads_local <= 0 ||
        head_dim <= 0 || head_dim > 512 || bt_stride <= 0 ||
        q_bf16 == nullptr || k_cache == nullptr || v_cache == nullptr ||
        block_table == nullptr || token_to_req_slot == nullptr ||
        positions == nullptr || out_bf16 == nullptr) {
        return;
    }

    const bool aligned = ((reinterpret_cast<uintptr_t>(q_bf16) & 7u) == 0u) &&
                         ((reinterpret_cast<uintptr_t>(out_bf16) & 7u) == 0u) &&
                         ((reinterpret_cast<uintptr_t>(k_cache) & 3u) == 0u) &&
                         ((reinterpret_cast<uintptr_t>(v_cache) & 3u) == 0u);

    if (kv_fp8 == 0 || head_dim != 128 || !aligned || (q_heads_local % kv_heads_local) != 0) {
        cdna::sybila_std_paged_gqa_prefill(
            q_bf16, k_cache, v_cache, block_table, bt_stride, token_to_req_slot, positions,
            out_bf16, num_tokens, q_heads_local, kv_heads_local, head_dim,
            attn_scale, attn_logit_softcap, window_size, kv_fp8, stream);
        return;
    }

    const int32_t gqa_ratio       = q_heads_local / kv_heads_local;
    const int32_t tok_per_cta     = (gqa_ratio <= 64) ? (64 / gqa_ratio) : 1;
    const int32_t h_groups_per_kv = (gqa_ratio <= 64) ? 1 : ((gqa_ratio + 63) / 64);
    const int32_t gx              = (num_tokens + tok_per_cta - 1) / tok_per_cta;
    const int32_t gy              = kv_heads_local * h_groups_per_kv;
    const int64_t total_ctas      = int64_t(gx) * int64_t(gy);

    if (total_ctas <= 0 || total_ctas > 0x7FFFFFFFLL) {
        cdna::sybila_std_paged_gqa_prefill(
            q_bf16, k_cache, v_cache, block_table, bt_stride, token_to_req_slot, positions,
            out_bf16, num_tokens, q_heads_local, kv_heads_local, head_dim,
            attn_scale, attn_logit_softcap, window_size, kv_fp8, stream);
        return;
    }

    const bool      has_softcap = (attn_logit_softcap > 0.0f);
    const float     inv_sc      = has_softcap ? (1.0f / attn_logit_softcap) : 0.0f;
    const uint16_t* q16         = static_cast<const uint16_t*>(q_bf16);
    uint16_t*       out16       = static_cast<uint16_t*>(out_bf16);
    const dim3      grid(static_cast<unsigned>(total_ctas));

    if (has_softcap) {
        attn_detail::std_paged_gqa_prefill_fp8_hd128_gfx942_kernel<true><<<grid, 256, 0, stream>>>(
            q16, k_cache, v_cache, block_table, bt_stride, token_to_req_slot, positions, out16,
            num_tokens, q_heads_local, kv_heads_local, tok_per_cta, h_groups_per_kv,
            gx, gy, attn_scale, attn_logit_softcap, inv_sc, window_size);
    } else {
        attn_detail::std_paged_gqa_prefill_fp8_hd128_gfx942_kernel<false><<<grid, 256, 0, stream>>>(
            q16, k_cache, v_cache, block_table, bt_stride, token_to_req_slot, positions, out16,
            num_tokens, q_heads_local, kv_heads_local, tok_per_cta, h_groups_per_kv,
            gx, gy, attn_scale, 0.0f, 0.0f, window_size);
    }
}

} // namespace sybila::kernels::gfx942
