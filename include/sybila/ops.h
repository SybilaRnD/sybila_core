#pragma once

#include <stddef.h>
#include <stdint.h>

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
#include <hip/hip_runtime.h>
#else
#ifndef SYBILA_HIP_STREAM_FALLBACK
#define SYBILA_HIP_STREAM_FALLBACK
typedef struct ihipStream_t* hipStream_t;
#endif
#endif

#ifdef __cplusplus
extern "C" {
#endif

// ============================================================================
// sybila_core Unified C ABI Kernel Contract (libsybila_kernels.so)
//
// ZERO-OVERHEAD / 0-SPILL gfx90a SINGLE-SOURCE-OF-TRUTH ABI:
//   Section A: Common Primitives   (@uni-kernels -> src/kernels/common/*.hip)
//   Section B: Architecture Ops    (@uni-models  -> src/kernels/arch/*.hip)
//   Section C: Vision Primitives   (@uni-serve   -> src/vision/vision_kernels.hip)
//
// IRON gfx90a ISA RULES (enforced across ALL sections):
//   - NEVER -ffast-math, NEVER -fgpu-flush-denormals-to-zero, NEVER :xnack-
//   - 0 VGPR/SGPR spills & 0 B private_segment_fixed_size (llvm-readelf --notes)
//   - Every multi-wave __syncthreads() before peer/host release signal MUST be
//     preceded by `asm volatile("s_waitcnt vmcnt(0)" ::: "memory");`
//   - Zero buffer_invl2 inside spin loops; use __builtin_nontemporal_{load,store}
//   - 64-bit wrap-free monotonic counters (uint64_t) for xGMI & burst rings
//   - src/kernels/core/early_rocm_env.hip linked FIRST -> .init_array[0]
// ============================================================================

// ============================================================================
// SECTION 0: RUNTIME KERNEL BACKEND INTROSPECTION & DISPATCH CONTROL
// ============================================================================

// Select active kernel backend at runtime ("auto", "generic", "gfx90a",
// "gfx942", "gfx950", "rdna"). Passing NULL or "" re-evaluates
// $SYBILA_KERNEL_BACKEND (defaulting to "auto").
// Returns 0 on success, -1 if backend_name is invalid or unavailable.
int sybila_kernel_set_backend(const char* backend_name);

// Returns active backend name ("generic", "gfx90a", "gfx942", "gfx950", "rdna").
const char* sybila_kernel_active_backend(void);

// Returns detected GPU architecture family name from hipDeviceProp_t::gcnArchName.
const char* sybila_kernel_detected_arch(void);

// ============================================================================
// SECTION A: COMMON KERNEL PRIMITIVES (@uni-kernels)
// ============================================================================

// ----------------------------------------------------------------------------
// A1. Wait-Free 64-Bit Wrap-Free UVA P2P xGMI Collectives (xgmi_p2p.hip)
// ----------------------------------------------------------------------------

typedef struct SybilaXgmiPeers {
    void*     b0[8];        /* finegrained step-0 / staging buffer per rank */
    void*     b1[8];        /* finegrained step-1 staging buffer per rank */
    void*     b2[8];        /* finegrained step-2 staging buffer per rank */
    uint64_t* flags[8];     /* uncached per-rank 64-bit monotonic step flags [512] (kRing64!) */
    int32_t   tp_size;      /* 1, 2, 4, or 8 */
    int32_t   rank;         /* 0..tp_size-1 */
    int32_t   peer1;        /* step-1 partner rank (intra-card direct link) */
    int32_t   peer2;        /* step-2 partner rank (direct 1-hop) */
    int32_t   peer3;        /* step-3 partner rank (direct 1-hop / twisted cube) */
    int32_t   topo_mode;    /* 0 = auto Direct-Link Tree/Butterfly, 1 = Tree, 2 = Butterfly */
    int32_t   ring_max_dim; /* 0 defaults to 3840; GpuContext sets manifest.xgmi_max_dim() (2048/3840/5120/7168) */
    int32_t   ring_max_rows;/* 0 defaults to 512 (8*kRingMaxToks); GpuContext sets xgmi_rows (e.g. 4096) */
} SybilaXgmiPeers;

// Pure GPU-side wait-free UVA P2P Hypercube Barrier across TP2/TP4/TP8 (no-op for TP1).
// Uses dedicated 128B-isolated 64-bit slots in flags[256..511], wbl2=1, invl2=1, s_sleep 1.
void sybila_xgmi_barrier(
    const SybilaXgmiPeers* peers,
    hipStream_t            stream
);

// General UVA xGMI AllReduce for arbitrary dim (768, 2048, 3072, 3840, 5120, 6144, 7168).
// Reduces partial_in [T, dim] (BF16 if in_is_f32==0 else FP32), optionally adds extra_bf16
// BEFORE AR (extra_before_ar=1) or AFTER AR (extra_before_ar=0), writes BF16 to out_bf16.
void sybila_xgmi_allreduce(
    const SybilaXgmiPeers* peers,
    const void*            partial_in,
    int32_t                in_is_f32,
    const void*            extra_bf16,       /* nullable */
    int32_t                extra_before_ar,
    void*                  out_bf16,
    int32_t                num_tokens,
    int32_t                dim,
    uint64_t*              seq_counter_dev,  /* [1] 64-bit wrap-free counter */
    hipStream_t            stream
);

// General UVA xGMI AllGather: gathers src_bf16 [T, cols_per_rank] from all ranks ->
// dst_bf16 [tp_size, T, cols_per_rank] (gather_dim=0) or [T, tp_size * cols_per_rank] (gather_dim=1).
void sybila_xgmi_allgather(
    const SybilaXgmiPeers* peers,
    const void*            src_bf16,
    void*                  dst_bf16,
    int32_t                num_tokens,
    int32_t                cols_per_rank,
    int32_t                gather_dim,       /* 0 = [tp, T, C], 1 = [T, tp*C] */
    uint64_t*              seq_counter_dev,
    hipStream_t            stream
);

// Cross-TP Greedy Argmax Reduce: each rank packs (ord_f32 << 32 | (0xFFFFFFFFu - global_id))
// into local_best_u64[t] (auto-reset to 0 after read!). Guard: 0ULL -> token 0 (never -1!).
void sybila_xgmi_argmax_reduce(
    const SybilaXgmiPeers* peers,
    uint64_t*              local_best_u64,   /* [T] auto-reset to 0 */
    int32_t*               out_token_ids,    /* [T] int32 winning token id on all ranks */
    int32_t                num_tokens,
    uint64_t*              seq_counter_dev,
    hipStream_t            stream
);

// Direct 1-process UVA P2P copy BF16 (used for All-to-All / cross-rank scatter)
void sybila_uva_p2p_copy_bf16(
    const void* src_bf16,
    void*       dst_peer_bf16,
    int64_t     num_elems,
    hipStream_t stream
);

// Fused xGMI AR + Optional Piggyback Latent AR/RMSNorm + 3-Stream Wide Residual Write +
// Optional Next (1 or 2) Wide Read + RMSNorm (NemoChonk hot path: 3072 or 3840-elem AR!).
void sybila_xgmi_ar_wide_write_read_norm(
    const SybilaXgmiPeers* peers,
    const void*            partial_in,           /* [T, hidden_size] BF16 or FP32 */
    int32_t                in_is_f32,
    const void*            extra_update_bf16,    /* optional [T, hidden_size] BF16 */
    int32_t                extra_before_ar,      /* 1 = add before AR, 0 = after AR */
    const float*           latent_partial_f32,   /* optional piggyback [T, latent_dim] FP32 */
    const void*            latent_norm_w_bf16,   /* optional [latent_dim] BF16 */
    void*                  latent_norm_out_bf16, /* optional [T, latent_dim] BF16 */
    const void*            streams_in_bf16,      /* [T, 3 * hidden_size] BF16 */
    const void*            write_logit_bf16,     /* [3] BF16 */
    const void*            retention_logit_bf16, /* [3] BF16 */
    void*                  streams_out_bf16,     /* [T, 3 * hidden_size] BF16 (may alias in) */
    const void*            next_read_logit1,     /* optional [3] BF16 */
    const void*            next_norm_w1,         /* optional [hidden_size] BF16 */
    void*                  next_out1_bf16,       /* optional [T, hidden_size] BF16 */
    const void*            next_read_logit2,     /* optional [3] BF16 */
    const void*            next_norm_w2,         /* optional [hidden_size] BF16 */
    void*                  next_out2_bf16,       /* optional [T, hidden_size] BF16 */
    int32_t                num_tokens,
    int32_t                hidden_size,          /* 3072 */
    int32_t                latent_dim,           /* 768 (0 if latent_partial_f32 == nullptr) */
    float                  max_forget,           /* 0.1f */
    float                  eps,                  /* 1e-5f */
    uint64_t*              seq_counter_dev,
    hipStream_t            stream
);

// Fused xGMI AR + 4-Stream Qwen4 HyperConnection Inject + Optional Next Grouped Gemma RMSNorm
void sybila_xgmi_ar_hc_combine_norm(
    const SybilaXgmiPeers* peers,
    const void*            partial_in,       /* [T, hidden_size] BF16 or FP32 */
    int32_t                in_is_f32,
    const void*            shared_in_bf16,   /* optional [T, hidden_size] BF16 added BEFORE AR */
    void*                  y_out_bf16,       /* optional [T, hidden_size] BF16 reduced output */
    const void*            h_in_bf16,        /* optional [T, 4 * hidden_size] BF16 */
    const float*           inj_w_f32,        /* optional [T, 4] FP32 */
    void*                  h_out_bf16,       /* optional [T, 4 * hidden_size] BF16 */
    const void*            next_hc_norm_w,   /* optional [4 * hidden_size] BF16 (1+w Gemma) */
    void*                  h_norm_out_bf16,  /* optional [T, 4 * hidden_size] BF16 */
    int32_t                num_tokens,
    int32_t                hidden_size,      /* 2048 */
    float                  eps,              /* 1e-6f */
    uint64_t*              seq_counter_dev,
    hipStream_t            stream
);

// Fused xGMI AR + 4-Stream DSV4.1 mHC Post + Collapse + RMSNorm + Optional Aux Mean Store
void sybila_xgmi_ar_mhc_combine_norm(
    const SybilaXgmiPeers* peers,
    const void*            partial_in,       /* [T, hidden_size] BF16 or FP32 */
    int32_t                in_is_f32,
    const void*            extra_in_bf16,    /* optional [T, hidden_size] BF16 added BEFORE AR */
    const void*            res_in_4h_bf16,   /* [T, 4 * hidden_size] BF16 */
    const float*           post_mix_f32,     /* [T, 4] FP32 */
    const float*           comb_mix_f32,     /* [T, 16] FP32 */
    const float*           pre_mix_f32,      /* optional [T, 4] FP32 (nullptr => post_only) */
    const void*            norm_w_bf16,      /* optional [hidden_size] BF16 */
    void*                  res_out_4h_bf16,  /* [T, 4 * hidden_size] BF16 */
    void*                  out_normed_bf16,  /* optional [T, hidden_size] BF16 */
    void*                  aux_staging_bf16, /* optional [T, 3 * hidden_size] BF16 */
    int32_t                aux_slot,         /* 0, 1, or 2 */
    int32_t                num_tokens,
    int32_t                hidden_size,      /* 5120 */
    float                  eps,
    uint64_t*              seq_counter_dev,
    hipStream_t            stream
);

// ----------------------------------------------------------------------------
// A2. Dense BF16 & OCP MXFP8 GEMMs + FP32 LM-Head (gemm_bf16.hip, gemm_mxfp8.hip)
// ----------------------------------------------------------------------------

// Fast gfx90a BF16 GEMV/MFMA (incl. Split-K MFMA for M=4..16): C[M, N] = A[M, K] @ B[N, K]^T
void sybila_gemm_bf16_small_m(
    const void* A_bf16,
    const void* B_bf16,
    void*       C_out,
    int32_t     M, int32_t N, int32_t K,
    int32_t     out_is_f32,
    int32_t     nt_weights,
    hipStream_t stream
);

// Strided small-M BF16 GEMM (reads A[m, a_col_offset .. a_col_offset + K - 1], stride = a_stride)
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
);

// Branchless 1.75-VALU/w OCP MXFP8 (E4M3FN + safe UE8M0 [0..254]) small-M decode GEMM:
//   act_mode: 0 = none, 1 = clamped_relu2(act_param)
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
);

// Dequantize MXFP8 (E4M3FN + UE8M0) -> BF16 (scale_is_block2d=1 for [N/32, K/32], 0 for [N, K/32])
void sybila_dequant_mxfp8_to_bf16(
    const uint8_t* w_fp8,
    const uint8_t* scale_e8m0,
    void*          out_bf16,
    int32_t        N,
    int32_t        K,
    int32_t        scale_is_block2d,
    hipStream_t    stream
);

// Prepack MXFP8 weights for NT=1 / Level-3 HSACO kernels
void sybila_prepack_mxfp8_nt1(
    const void* w_in,
    const void* s_in,
    void*       w_out,
    void*       s_out,
    int32_t     N,
    int32_t     K,
    hipStream_t stream
);

// Prepack MXFP8 weights for NT=2 / Level-3 HSACO kernels (uint4[N/32,K/32,64] + u16[N/32,K/32,16])
void sybila_prepack_mxfp8_nt2(
    const void* w_in,
    const void* s_in,
    void*       w_out,
    void*       s_out,
    int32_t     N,
    int32_t     K,
    hipStream_t stream
);

// Dequantize packed MXFP8 (layout_nt=1 for NT1, 2 for NT2) -> BF16 [N, K] (0 extra VRAM for prefill!)
void sybila_dequant_mxfp8_packed_to_bf16(
    const void* w_packed,
    const void* s_packed,
    void*       out_bf16,
    int32_t     N,
    int32_t     K,
    int32_t     layout_nt,
    hipStream_t stream
);

// Medium-M (17 <= M <= 128) MFMA GEMM directly on packed NT1/NT2 MXFP8 weights
void sybila_gemm_mxfp8_packed_medm(
    const void* x_bf16,
    const void* w_packed,
    const void* s_packed,
    void*       out_ptr,
    int32_t     M,
    int32_t     N,
    int32_t     K,
    int32_t     layout_nt,
    int32_t     out_is_f32,
    hipStream_t stream
);

// Prepack MXFP4 Unified (align=32: uint2[E,N/32,K/32,64] + u8[E,N/32,K/32,32]) for .hsaco MoE
void sybila_prepack_mxfp4_unified(
    const void* w_in,
    const void* s_in,
    void*       w_out,
    void*       s_out,
    int32_t     E,
    int32_t     N,
    int32_t     K,
    hipStream_t stream
);

// Prepack BF16 p16 ([N/16, K/32, 64] uint4) for Zero-LDS router .hsaco
void sybila_prepack_bf16_p16(
    const void* w_in,
    void*       w_out,
    int32_t     N,
    int32_t     K,
    hipStream_t stream
);

// DSV4.1 Split-K Router Reduce + SqrtSoftplus + TopK + HSACO Tile Planner (pads exp_ids = -1)
void sybila_dsv41_router_topk_plan(
    const float* router_partial_f32,
    const float* bias_f32,
    int32_t*     topk_ids,
    float*       topk_weights,
    int32_t*     exp_ids,
    int32_t*     grp_offs,
    int32_t*     grp_cnts,
    int32_t*     order,
    int32_t*     exp_counts,
    int32_t*     exp_offsets,
    int32_t      T,
    int32_t      E,
    int32_t      topk,
    int32_t      n_splits,
    int32_t      tile_m,
    int32_t      max_tiles,
    float        routed_scale,
    hipStream_t  stream
);

// DSV4.1 Fused Split-K Reduce + Split[1280|512] + Q/KV RMSNorm + Optional Direct SWA Insert
void sybila_dsv41_reduce_splitk_wqa_qkv_norm_swa(
    const float*   partial_f32,
    const void*    q_norm_w,
    const void*    kv_norm_w,
    void*          q_out_bf16,
    void*          kv_out_bf16,
    void*          swa_cache,
    const int64_t* swa_slots,
    const int64_t* positions,
    const float*   cos_sin,
    int32_t        M,
    int32_t        n_splits,
    int32_t        block_size,
    int64_t        blk_stride,
    int64_t        cs_stride,
    float          q_eps,
    float          kv_eps,
    hipStream_t    stream
);

// DSV4.1 Fused Split-K Reduce + 3-Layer DSpark Context-KV RMSNorm + Direct SWA Insert (L40..42)
void sybila_dsv41_reduce_splitk_dspark_ctx_kv_3layer(
    const float*   partial_f32,
    const void*    kv_norm0,
    const void*    kv_norm1,
    const void*    kv_norm2,
    void*          swa0,
    void*          swa1,
    void*          swa2,
    const int64_t* swa_slots,
    const int64_t* positions,
    const float*   cos_sin,
    int32_t        M,
    int32_t        n_splits,
    int32_t        block_size,
    int64_t        blk_stride,
    int64_t        cs_stride,
    float          eps,
    hipStream_t    stream
);

// 4-Wave BK=128 BF16 -> FP32 LM-Head + Local Greedy Argmax (generalized hidden_size: 2048/3072/5120)
void sybila_lm_head_greedy_argmax_f32(
    const void* x_bf16,           /* [T, hidden_size] BF16 */
    const void* lm_head_bf16,     /* [vocab_local, hidden_size] BF16 */
    uint64_t*   row_best_u64,     /* [T] pre-zeroed uint64 */
    int32_t     num_tokens,
    int32_t     hidden_size,
    int32_t     vocab_local,
    int32_t     vocab_offset,
    hipStream_t stream
);

// Vectorized BF16 LM-Head -> FP32 local logits [T, vocab_local] (0-spill; M <= 8 fastpath + MFMA fallback)
void sybila_lm_head_logits_f32(
    const void* x_bf16,
    const void* lm_head_bf16,
    float*      out_logits_f32,
    int32_t     num_tokens,
    int32_t     hidden_size,
    int32_t     vocab_local,
    hipStream_t stream
);

// Lossless Draft-Only MXFP8 LM-Head -> FP32 Local Greedy Argmax (MTP / Speculator)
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
);

// Lossless Draft-Only MXFP8 LM-Head -> FP32 local logits [T, vocab_local]
void sybila_lm_head_mxfp8_logits_f32(
    const void*    x_bf16,
    const uint8_t* lm_head_fp8_u8,
    const uint8_t* lm_head_scale_u8,
    float*         out_logits_f32,
    int32_t        num_tokens,
    int32_t        hidden_size,
    int32_t        vocab_local,
    hipStream_t    stream
);

// ----------------------------------------------------------------------------
// A3. Unified MoE Kernels: MXFP4 E2M1 + FP8 Block-128 (moe_mxfp4.hip, moe_fp8.hip)
// ----------------------------------------------------------------------------

typedef enum SybilaMoeAct {
    SYBILA_MOE_ACT_CLAMPED_RELU2  = 0, /* non-gated W1 [E, inter, in/2], clamp_scale = act_param */
    SYBILA_MOE_ACT_SWIGLU         = 1, /* gated W13 [E, 2*inter, in/2], unclamped */
    SYBILA_MOE_ACT_SWIGLU_CLAMPED = 2, /* gated W13 [E, 2*inter, in/2], limit = act_param (10.0f) */
} SybilaMoeAct;

typedef enum SybilaRouterScore {
    SYBILA_ROUTER_SOFTMAX           = 0, /* Qwen4: FP32 softmax + optional renorm */
    SYBILA_ROUTER_NORM_SIGMOID_BIAS = 1, /* NemoChonk: sigmoid(logits) + bias, norm * routed_scale */
    SYBILA_ROUTER_SQRTSOFTPLUS_BIAS = 2, /* DSV4.1: sqrt(softplus(logits)) + bias, norm * routed_scale */
} SybilaRouterScore;

// Unified 4-wave DPP Router GEMM + Score + Bias + TopK (with NaN-safe ordering!)
void sybila_moe_router_topk(
    const void*  x_bf16,            /* [T, hidden_size] BF16 */
    const void*  gate_w_bf16,       /* [num_experts, hidden_size] BF16 */
    const float* router_biases_f32, /* optional [num_experts] FP32 (nullable) */
    int32_t*     topk_ids,          /* [T, topk] int32 */
    float*       topk_weights,      /* [T, topk] FP32 */
    int32_t      num_tokens,
    int32_t      hidden_size,
    int32_t      num_experts,
    int32_t      topk,
    int32_t      score_mode,        /* SybilaRouterScore */
    int32_t      norm_topk_prob,
    float        routed_scale,
    hipStream_t  stream
);

// Phase 2.5 Single-Launch Fused Router + TopK-10 + Latent down_proj (NemoChonk T <= 8 fastpath!)
void sybila_moe_router_topk10_down_fused(
    const void*  x_bf16,             /* [T, 3072] BF16 */
    const void*  gate_w_bf16,        /* [512, 3072] BF16 */
    const void*  down_w_bf16,        /* [768, 3072] BF16 */
    const float* router_biases_f32,  /* optional [512] FP32 */
    float*       logits_scratch_f32, /* [T, 512] FP32 scratch */
    int32_t*     topk_ids,           /* [T, 10] int32 */
    float*       topk_weights,       /* [T, 10] FP32 */
    void*        x_latent_bf16,      /* [T, 768] BF16 */
    int32_t*     done_cnt_i32,       /* [1] pre-zeroed, self-resetting */
    int32_t      num_tokens,
    float        routed_scale,       /* 3.16f */
    hipStream_t  stream
);

// Unified Grouped MoE Tile Planner (with fixed tile_m bounds guard!)
void sybila_moe_plan_groups(
    const int32_t* topk_ids,
    int32_t        num_tokens,
    int32_t        topk,
    int32_t        num_experts,
    int32_t*       exp_counts,       /* [num_experts] */
    int32_t*       exp_offsets,      /* [num_experts + 1] */
    int32_t*       sorted_slots,     /* [T * topk] */
    int32_t*       tile_exp_id,      /* [max_tiles] */
    int32_t*       tile_start,       /* [max_tiles] */
    int32_t*       tile_count,       /* [max_tiles] */
    int32_t*       num_tiles_out,    /* [1] */
    int32_t        tile_m,           /* 16 */
    hipStream_t    stream
);

// Unified MXFP4 E2M1 + UE8M0 Decode/Small-T (T <= 64 zero-atomic Token-Outer, NT_LOAD=1 for T<=8, NT_LOAD=0 for T=16..64):
// Supports both Clamped-ReLU^2 (NemoChonk) and SwiGLU / Clamped-SwiGLU (DSV4.1)!
void sybila_moe_mxfp4_w1(
    const void*    x_bf16,           /* [T, in_dim] BF16 */
    const uint8_t* w1_u8,            /* [E, (gated?2:1)*inter_local, in_dim/2] U8 */
    const uint8_t* s1_u8,            /* [E, (gated?2:1)*inter_local, in_dim/32] U8 */
    const int32_t* topk_ids,         /* [T, topk] int32 */
    void*          inter_bf16,       /* [T * topk, inter_local] BF16 */
    int32_t        num_tokens,
    int32_t        in_dim,
    int32_t        inter_local,
    int32_t        topk,
    int32_t        act_mode,         /* SybilaMoeAct */
    float          act_param,        /* 16.0f for clamped_relu2, 10.0f for swiglu_clamped */
    hipStream_t    stream
);

// Unified MXFP4 E2M1 + UE8M0 W2 + Weighted Combine (T <= 64 Multi-Row VGPR-Reuse, zero-atomic!)
void sybila_moe_mxfp4_w2_reduce(
    const void*    inter_bf16,       /* [T * topk, inter_local] BF16 */
    const uint8_t* w2_u8,            /* [E, out_dim, inter_local/2] U8 */
    const uint8_t* s2_u8,            /* [E, out_dim, inter_local/32] U8 */
    const int32_t* topk_ids,         /* [T, topk] int32 */
    const float*   topk_weights,     /* [T, topk] FP32 */
    float*         out_f32,          /* [T, out_dim] FP32 (overwritten cleanly!) */
    int32_t        num_tokens,
    int32_t        out_dim,
    int32_t        inter_local,
    int32_t        topk,
    hipStream_t    stream
);

// Grouped MXFP4 MoE MFMA for Prefill / Large-T (T > 64)
void sybila_moe_mxfp4_grouped_w1(
    const void*    x_bf16,
    const uint8_t* w1_u8,
    const uint8_t* s1_u8,
    const int32_t* sorted_slots,
    const int32_t* tile_exp_id,
    const int32_t* tile_start,
    const int32_t* tile_count,
    const int32_t* num_tiles_dev,
    int32_t        max_tiles,
    void*          inter_bf16,
    int32_t        in_dim,
    int32_t        inter_local,
    int32_t        topk,
    int32_t        act_mode,
    float          act_param,
    hipStream_t    stream
);

void sybila_moe_mxfp4_grouped_w2_reduce(
    const void*    inter_bf16,
    const uint8_t* w2_u8,
    const uint8_t* s2_u8,
    const int32_t* sorted_slots,
    const float*   topk_weights,
    const int32_t* tile_exp_id,
    const int32_t* tile_start,
    const int32_t* tile_count,
    const int32_t* num_tiles_dev,
    int32_t        max_tiles,
    float*         out_f32,          /* [T, out_dim] FP32 (pre-zeroed by caller!) */
    int32_t        out_dim,
    int32_t        inter_local,
    int32_t        topk,
    hipStream_t    stream
);

// Unified FP8 Block-128 MoE (Qwen4: branchless FTZ=0 VALU, STR=132 bank-free LDS, unsafeAtomicAdd)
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
);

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
);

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
);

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
);

void sybila_shared_expert_gate_mul(
    const void* x_bf16,
    const void* gate_w_bf16,
    void*       shared_out_bf16,
    int32_t     num_tokens,
    int32_t     hidden_size,
    hipStream_t stream
);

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
);

// ----------------------------------------------------------------------------
// A4. Norms, Activations, Clamped Embeddings & Residuals (norm_residual.hip)
// ----------------------------------------------------------------------------

void sybila_rmsnorm_bf16(
    const void* x_bf16,
    const void* weight_bf16,
    void*       out_bf16,
    int32_t     num_tokens,
    int32_t     dim,
    float       eps,
    hipStream_t stream
);

// Grouped Gemma RMSNorm: (1.0 + w) with group_size
void sybila_gemma_rmsnorm_bf16(
    const void* x_bf16,
    const void* weight_bf16,
    void*       out_bf16,
    int32_t     num_tokens,
    int32_t     total_dim,
    int32_t     group_size,
    float       eps,
    hipStream_t stream
);

void sybila_layernorm_bf16(
    const void* x_bf16,
    const void* weight_bf16,
    const void* bias_bf16,
    void*       out_bf16,
    int32_t     num_tokens,
    int32_t     dim,
    float       eps,
    hipStream_t stream
);

void sybila_residual_add_rmsnorm_bf16(
    const void* x_bf16,
    const void* extra_bf16,        /* nullable */
    const void* residual_in_bf16,
    const void* weight_bf16,       /* nullable if normed_out == nullptr */
    void*       residual_out_bf16, /* may alias residual_in */
    void*       normed_out_bf16,   /* nullable */
    int32_t     num_tokens,
    int32_t     hidden_size,
    float       eps,
    hipStream_t stream
);

void sybila_clamped_relu2_bf16(
    const void* x_bf16,
    void*       out_bf16,
    int64_t     num_elements,
    float       clamp_scale,       /* 16.0f */
    hipStream_t stream
);

// SwiGLU: silu(gate) * up; if swiglu_limit > 0.0f clamps gate <= limit and -limit <= up <= limit
void sybila_swiglu_bf16(
    const void* gate_up_bf16,      /* [T, 2 * inter_dim] BF16 */
    void*       out_bf16,          /* [T, inter_dim] BF16 */
    int32_t     num_tokens,
    int32_t     inter_dim,
    float       swiglu_limit,      /* <= 0.0f = unclamped; 10.0f for DSV4.1 */
    hipStream_t stream
);

// Clamped Embeddings (ALL token IDs strictly bounds-clamped to [0, vocab_size)!)
void sybila_embed_init_wide_3x(
    const int32_t* input_ids,
    const void*    embed_weight,
    const void*    visual_embeds_bf16, /* nullable */
    const int32_t* vis_map,            /* nullable */
    void*          streams_out_bf16,   /* [T, 3 * hidden_size] BF16 */
    int32_t        num_tokens,
    int32_t        hidden_size,
    int32_t        vocab_size,
    hipStream_t    stream
);

void sybila_embed_widen_4x_norm(
    const int32_t* input_ids,
    const void*    embed_weight,
    const void*    visual_embeds_bf16, /* nullable */
    const int32_t* vis_map,            /* nullable */
    void*          h_out_bf16,         /* [T, 4 * hidden_size] BF16 */
    const void*    l0_hc_norm_w,       /* optional [4 * hidden_size] BF16 (1+w Gemma) */
    void*          h_norm_out_bf16,    /* optional [T, 4 * hidden_size] BF16 */
    int32_t        num_tokens,
    int32_t        hidden_size,
    int32_t        vocab_size,
    float          eps,
    hipStream_t    stream
);

void sybila_vocab_parallel_embed_bf16(
    const int32_t* input_ids,
    const void*    embed_weight_bf16,
    void*          out_bf16,
    int32_t        num_tokens,
    int32_t        hidden_size,
    int32_t        vocab_start,
    int32_t        vocab_end,
    hipStream_t    stream
);

// 3-Stream Wide Residual (NemoChonk)
void sybila_wide_read_rmsnorm(
    const void* streams_bf16,
    const void* read_logit_bf16,
    const void* norm_w_bf16,
    void*       out_bf16,
    int32_t     num_tokens,
    int32_t     hidden_size,
    float       eps,
    hipStream_t stream
);

void sybila_wide_dual_read_rmsnorm(
    const void* streams_bf16,
    const void* read_logit1_bf16,
    const void* norm_w1_bf16,
    void*       out1_bf16,
    const void* read_logit2_bf16,
    const void* norm_w2_bf16,
    void*       out2_bf16,
    int32_t     num_tokens,
    int32_t     hidden_size,
    float       eps,
    hipStream_t stream
);

void sybila_wide_write(
    const void* streams_in_bf16,
    const void* update_bf16,
    const void* extra_update_bf16,
    const void* write_logit_bf16,
    const void* retention_logit_bf16,
    void*       streams_out_bf16,
    int32_t     num_tokens,
    int32_t     hidden_size,
    float       max_forget,
    hipStream_t stream
);

void sybila_mtp_input_shard_norm(
    const int32_t* next_ids,
    const void*    embed_weight,
    const void*    visual_embeds_bf16, /* nullable */
    const int32_t* vis_map,            /* nullable */
    const void*    target_hidden_bf16,
    const void*    norm_e_w_bf16,
    const void*    norm_h_w_bf16,
    void*          out_local_bf16,
    int32_t        num_tokens,
    int32_t        hidden_size,
    int32_t        vocab_size,
    int32_t        tp_rank,
    int32_t        tp_size,
    float          eps,
    hipStream_t    stream
);

// 4-Stream HyperConnection (Qwen4)
void sybila_hc_mix_down_inj(
    const void* h_norm_bf16,
    const void* w_down_inj,
    void*       d_out_bf16,
    float*      inj_out_f32, /* nullable */
    int32_t     num_tokens,
    hipStream_t stream
);

void sybila_hc_mix_up_reduce(
    const void* d_bf16,
    const void* h_norm_bf16,
    const void* w_up_bf16,
    void*       mixed_out_bf16,
    int32_t     num_tokens,
    hipStream_t stream
);

void sybila_hc_mix_down_inj_post_gemm(
    const void* down_inj_gemm_bf16,
    int32_t     stride_n,
    void*       d_out_bf16,
    float*      inj_out_f32,
    int32_t     num_tokens,
    hipStream_t stream
);

void sybila_hc_inj_4row_bf16(
    const void* h_norm_bf16,
    const void* w_inj_4x8192_bf16,
    float*      inj_out_f32,
    int32_t     num_tokens,
    hipStream_t stream
);

void sybila_hc_mix_up_reduce_post_gemm(
    const void* up_gemm_bf16,
    const void* h_norm_bf16,
    void*       mixed_out_bf16,
    int32_t     num_tokens,
    hipStream_t stream
);

void sybila_qwen4_mtp_input_fuse(
    const int32_t* next_ids,
    const void*    embed_weight,
    const void*    visual_embeds_bf16, /* nullable */
    const int32_t* vis_map,            /* nullable */
    const void*    hc_hidden_bf16,
    const void*    norm_embed_w,
    const void*    norm_hidden_w,
    const void*    fc_embed_w,
    const void*    fc_hidden_w,
    void*          scratch_embed_bf16,
    void*          scratch_hn_bf16,
    void*          h_out_bf16,
    const void*    mtp_attn_hc_norm_w, /* nullable */
    void*          h_norm_out_bf16,    /* nullable */
    int32_t        num_tokens,
    int32_t        vocab_size,
    hipStream_t    stream
);

void sybila_qwen4_mtp_pre_fc_norms(
    const int32_t* next_ids,
    const void*    embed_weight,
    const void*    visual_embeds_bf16,
    const int32_t* vis_map,
    const void*    hc_hidden_bf16,
    const void*    norm_embed_w,
    const void*    norm_hidden_w,
    void*          out_embed_norm_bf16,
    void*          out_hn_norm_bf16,
    int32_t        num_tokens,
    int32_t        vocab_size,
    hipStream_t    stream
);

void sybila_qwen4_mtp_broadcast_add_norm(
    const void* fc_embed_out_bf16,
    const void* fc_hidden_out_bf16,
    void*       h_out_bf16,
    const void* mtp_attn_hc_norm_w,
    void*       h_norm_out_bf16,
    int32_t     num_tokens,
    hipStream_t stream
);

// 4-Stream mHC (DSV4.1: 0-spill #pragma unroll broadcast + vmcnt(0)-before-s_barrier Sinkhorn!)
void sybila_mhc_broadcast_and_rmsnorm(
    const void* x_bf16,
    const void* norm_w_bf16,       /* nullable => skip RMSNorm */
    void*       residual_4h_bf16,
    void*       out_normed_bf16,   /* nullable */
    float*      pre_mix_out,       /* [T, 4] FP32 */
    int32_t     num_tokens,
    int32_t     hidden_size,
    float       eps,
    hipStream_t stream
);

void sybila_mhc_prenorm_sinkhorn(
    const void*  x_4h_bf16,
    const float* fn_w_f32,         /* [24, 4 * hidden_size] FP32 */
    const float* hc_scale_f32,     /* [3] FP32 */
    const float* hc_base_f32,      /* [24] FP32 */
    float*       partial_f32,      /* scratch [g_sp, T, 25] FP32 */
    uint32_t*    done_cnt,         /* [1] pre-zeroed, self-resetting */
    float*       pre_out,          /* [T, 4] FP32 */
    float*       post_out,         /* [T, 4] FP32 */
    float*       comb_out,         /* [T, 16] FP32 */
    int32_t      num_tokens,
    int32_t      k_dim,            /* 4 * hidden_size = 20480 */
    int32_t      g_sp,
    float        rms_eps,
    float        hc_pre_eps,
    float        hc_sinkhorn_eps,
    float        hc_post_mult,
    int32_t      sinkhorn_repeat,
    hipStream_t  stream
);

void sybila_mhc_post_only_bf16(
    const void*  residual_in,
    const void*  sublayer_out,
    const float* post_mix,
    const float* comb_mix,
    void*        residual_out,
    int32_t      num_tokens,
    int32_t      hidden_size,
    hipStream_t  stream
);

void sybila_mhc_aux_mean_store_bf16(
    const void* residual_4h_bf16,
    void*       aux_staging_3h_bf16,
    int32_t     num_tokens,
    int32_t     hidden_size,
    int32_t     aux_slot,
    hipStream_t stream
);

// Fast coalesced group transpose: [T, G, D] <-> [G, T, D] BF16 (0 memcpy2D overhead on TP<8 grouped wo_a!)
void sybila_transpose_groups_bf16(
    const void* src_bf16,
    void*       dst_bf16,
    int32_t     T,
    int32_t     G,
    int32_t     D,
    int32_t     to_group_major,    /* 1: [T,G,D]->[G,T,D]; 0: [G,T,D]->[T,G,D] */
    hipStream_t stream
);

// ----------------------------------------------------------------------------
// A5. Unified 32-CTA Split-Vocab Sampling, Penalties & MTP/DSPARK (sampling_mtp.hip)
// ----------------------------------------------------------------------------

typedef struct SybilaSlotSamplingDesc {
    float    temperature;
    float    top_p;
    float    min_p;
    float    repetition_penalty;
    float    presence_penalty;
    float    frequency_penalty;
    int32_t  top_k;
    int32_t  _pad;
    uint64_t seed;
    uint64_t rng_step;
} SybilaSlotSamplingDesc;

typedef struct SybilaLogitsPeers {
    const float* local_logits[8];
    int32_t      tp_size;
    int32_t      vocab_local;
    int32_t      vocab_size;
} SybilaLogitsPeers;

// Gather B selected rows (r*(K+1) + clamp(num_accepted[r]-1, 0, K)) of [B*(K+1), row_dim] -> [B, row_dim]
void sybila_gather_selected_rows_bf16(
    const void*    src_bf16,
    const int32_t* num_accepted,
    void*          dst_bf16,
    int32_t        num_reqs,
    int32_t        mtp_k,
    int32_t        row_dim,
    hipStream_t    stream
);

// Direct UVA P2P gather (__builtin_nontemporal_load) of local_logits_f32 -> full_logits_f32 [M, V]
void sybila_gather_logits_f32(
    const SybilaLogitsPeers* peers,
    float*                   full_logits_f32,
    int32_t                  num_tokens,
    hipStream_t              stream
);

// 32-CTA/row Split-Vocab Penalties + Temperature + Exact Radix Top-K/Min-P/Top-P + Softmax
// (exact kInvFpScale = 1/kFpScale, NaN-safe, zero spill!)
void sybila_apply_penalties_and_filter_probs(
    float*                        full_logits_f32,
    int32_t*                      out_argmax,
    const uint32_t*               prompt_seen_bits,
    const uint16_t*               gen_token_counts,
    const SybilaSlotSamplingDesc* slot_descs,
    const int32_t*                req_slots,
    const int32_t*                lookahead_ids,
    int32_t                       lookahead_stride,
    int32_t                       lookahead_offset,
    int32_t                       fixed_lookahead_n,
    int32_t                       num_reqs,
    int32_t                       rows_per_req,
    int32_t                       vocab_size,
    hipStream_t                   stream
);

// Categorical sampling + permanent req_slot draft_probs snapshot + gen_token_counts increment
void sybila_sample_and_record_tokens(
    const float*                  probs_f32,
    const int32_t*                argmax_ids,
    const SybilaSlotSamplingDesc* slot_descs,
    const int32_t*                req_slots,
    int32_t*                      out_sampled_ids,
    float*                        dst_draft_probs, /* [max_reqs, max_spec_k, vocab_size] keyed by req_slot! */
    int32_t                       draft_step_k,
    int32_t                       max_spec_k,
    uint16_t*                     gen_token_counts,
    uint32_t                      rng_tag,
    int32_t                       num_reqs,
    int32_t                       vocab_size,
    hipStream_t                   stream
);

// Lossless Speculative Rejection Sampling Verify (Rank 0, keyed strictly by permanent req_slot!)
void sybila_mtp_speculative_verify_rank0(
    const float*                  target_probs_f32,
    const int32_t*                target_argmax,
    const float*                  draft_probs_f32, /* [max_reqs, max_spec_k, vocab_size] */
    const int32_t*                step_input_ids,
    const SybilaSlotSamplingDesc* slot_descs,
    const int32_t*                req_slots,
    uint16_t*                     gen_token_counts,
    int32_t*                      out_emitted_ids,
    int32_t*                      out_num_accepted,
    int32_t                       num_reqs,
    int32_t                       mtp_k,
    int32_t                       max_spec_k,
    int32_t                       vocab_size,
    hipStream_t                   stream
);

// Greedy Verify + Zero-Copy Recurrent State Commit (inside Unified HIPGraph!)
void sybila_mtp_verify_and_commit(
    const int32_t* target_preds,
    const int32_t* step_input_ids,
    const int64_t* step_positions,
    const int32_t* req_slots,
    const int32_t* block_table,
    int32_t        bt_stride,
    int32_t        kv_block_size,
    int32_t        state_pool_slots,
    int32_t*       committed_slot,
    int32_t*       req_seq_lens,
    int32_t*       out_emitted_ids,
    int32_t*       out_num_accepted,
    int32_t*       mtp_ext_ids,
    int64_t*       mtp_ext_pos,
    int64_t*       mtp_ext_kv_slots,
    int32_t*       next_anchor_ids,
    int32_t        num_reqs,
    int32_t        mtp_k,
    hipStream_t    stream
);

// Cross-Rank Commit from Rank 0 UVA finegrained decisions -> local state/MTP metadata
void sybila_mtp_commit_from_decisions(
    const int32_t* decided_emitted_ids,
    const int32_t* decided_num_accepted,
    const int64_t* step_positions,
    const int32_t* req_slots,
    const int32_t* block_table,
    int32_t        bt_stride,
    int32_t        kv_block_size,
    int32_t        state_pool_slots,
    int32_t*       committed_slot,
    int32_t*       req_seq_lens,
    int32_t*       out_emitted_ids,
    int32_t*       out_num_accepted,
    int32_t*       mtp_ext_ids,
    int64_t*       mtp_ext_pos,
    int64_t*       mtp_ext_kv_slots,
    int32_t*       next_anchor_ids,
    int32_t        num_reqs,
    int32_t        mtp_k,
    hipStream_t    stream
);

// Select MTP extend seed row (r*(K+1) + (n_acc[r]-1), width=state_dim BF16) -> seed draft step k=1
void sybila_mtp_select_extend_seed(
    const int32_t* mtp_ext_preds,
    const void*    mtp_ext_h,
    const int32_t* num_accepted,
    const int32_t* req_slots,
    const int32_t* req_seq_lens,
    const int32_t* block_table,
    int32_t        bt_stride,
    int32_t        kv_block_size,
    int32_t        state_dim,
    int32_t*       draft_tokens,
    int32_t*       mtp_cur_ids,
    int64_t*       mtp_cur_pos,
    int64_t*       mtp_cur_kv_slots,
    void*          mtp_cur_h,
    int32_t        num_reqs,
    int32_t        mtp_k,
    hipStream_t    stream
);

// Select MTP extend hidden seed + store d_1 from B-element mtp_step_preds [B] (works for greedy & stochastic!)
void sybila_mtp_select_extend_seed_from_step_preds(
    const int32_t* mtp_step_preds,
    const void*    mtp_ext_h,
    const int32_t* num_accepted,
    const int32_t* req_slots,
    const int32_t* req_seq_lens,
    const int32_t* block_table,
    int32_t        bt_stride,
    int32_t        kv_block_size,
    int32_t        state_dim,
    int32_t*       draft_tokens,
    int32_t*       mtp_cur_ids,
    int64_t*       mtp_cur_pos,
    int64_t*       mtp_cur_kv_slots,
    void*          mtp_cur_h,
    int32_t        num_reqs,
    int32_t        mtp_k,
    hipStream_t    stream
);

// Advance MTP draft step k -> k+1 (k in 1..K-1)
void sybila_mtp_advance_draft_step(
    const int32_t* mtp_step_preds,
    const int32_t* req_slots,
    const int32_t* block_table,
    int32_t        bt_stride,
    int32_t        kv_block_size,
    int32_t*       draft_tokens,
    int32_t*       mtp_cur_ids,
    int64_t*       mtp_cur_pos,
    int64_t*       mtp_cur_kv_slots,
    int32_t        draft_step_idx,
    int32_t        num_reqs,
    int32_t        mtp_k,
    hipStream_t    stream
);

// Prepare next Target step + publish accepted tokens to 64-bit host-pinned ring buffer & check EOS.
// Guaranteed: s_waitcnt vmcnt(0) BEFORE __syncthreads(), 0 buffer_invl2 on publish!
void sybila_prepare_next_step_and_publish(
    const int32_t* next_anchor_ids,
    const int32_t* draft_tokens,      /* nullable if mtp_k == 0 */
    const int32_t* emitted_ids,
    const int32_t* num_accepted,
    const int32_t* req_slots,
    const int32_t* req_seq_lens,
    const int32_t* block_table,
    int32_t        bt_stride,
    int32_t        kv_block_size,
    int32_t*       step_input_ids,
    int64_t*       step_positions,
    int64_t*       step_kv_slots,
    int32_t*       step_tok_req_slot,
    const int32_t* eos_ids,
    int32_t        num_eos,
    int32_t*       pinned_ring_toks,  /* [kRingDepth, max_reqs_stride, kMaxSpecK + 1] */
    int32_t*       pinned_ring_nacc,  /* [kRingDepth, max_reqs_stride] */
    uint64_t*      pinned_ring_seq,   /* [1] 64-bit release counter */
    uint32_t*      device_stop_flag,  /* [1] sticky EOS latch */
    uint64_t*      dev_ring_seq,      /* [1] 64-bit monotonic GPU counter */
    int32_t        num_reqs,
    int32_t        max_reqs_stride,
    int32_t        max_spec_stride,   /* kMaxSpecK + 1 */
    int32_t        mtp_k,
    hipStream_t    stream
);

void sybila_advance_rng_steps(
    SybilaSlotSamplingDesc* slot_descs,
    const int32_t*          req_slots,
    int32_t                 num_reqs,
    hipStream_t             stream
);

void sybila_penalty_commit_sampled(
    const int32_t* emitted_ids,
    const int32_t* num_accepted,
    const int32_t* req_slots,
    uint16_t*      gen_token_counts,
    int32_t        num_reqs,
    int32_t        max_spec_stride,
    int32_t        vocab_size,
    hipStream_t    stream
);

// ============================================================================
// SECTION B: ARCHITECTURE-SPECIFIC KERNEL PRIMITIVES (@uni-models)
// ============================================================================

// ----------------------------------------------------------------------------
// B1. NemoChonk 3-Householder GDP Linear Attention (src/kernels/arch/gdp.hip)
// ----------------------------------------------------------------------------

void sybila_gdp_fused_conv_householder(
    const void*    qkvz_ab_bf16,
    int32_t        in_proj_rows,
    const void*    conv1d_w_bf16,
    const float*   neg_exp_A_f32,
    const float*   dt_bias_f32,
    const int32_t* req_slots,
    const int32_t* q_start_loc,
    int32_t        num_reqs,
    int32_t        qlen_uniform,
    int32_t        heads_local,
    int32_t        state_pool_slots,
    void*          conv_state_pool,
    float*         ssm_state_pool,
    const int32_t* committed_slot,
    int32_t        prefill_mode,
    void*          core_out_bf16,
    hipStream_t    stream
);

size_t sybila_gdp_chunkwise_scratch_bytes(int32_t max_tokens, int32_t heads_local);

void sybila_gdp_chunkwise_prefill(
    const void*    qkvz_ab_bf16,
    int32_t        in_proj_rows,
    const void*    conv1d_w_bf16,
    const float*   neg_exp_A_f32,
    const float*   dt_bias_f32,
    int32_t        req_slot,
    int32_t        seq_len,
    int32_t        heads_local,
    int32_t        state_pool_slots,
    void*          conv_state_pool,
    float*         ssm_state_pool,
    const int32_t* committed_slot,
    int32_t        prefill_mode,
    void*          scratch_dev,
    void*          core_out_bf16,
    hipStream_t    stream
);

void sybila_gdp_gated_rmsnorm_silu(
    const void* core_out_bf16,
    const void* qkvz_ab_bf16,
    int32_t     in_proj_rows,
    int32_t     z_col_offset,
    const void* o_norm_w_bf16,
    void*       out_bf16,
    int32_t     num_tokens,
    int32_t     heads_local,
    float       eps,
    hipStream_t stream
);

// Phase 2.5 Fused T<=2 Gated RMSNorm + o_proj GEMV (H_LOCAL in {3, 6, 12})
void sybila_gdp_gated_rmsnorm_oproj_fused(
    const void* core_out_bf16,
    const void* qkvz_ab_bf16,
    int32_t     in_proj_rows,
    int32_t     z_col_offset,
    const void* o_norm_w_bf16,
    const void* o_proj_bf16,
    void*       out_bf16,
    int32_t     num_tokens,
    int32_t     heads_local,
    int32_t     hidden_size,
    float       eps,
    hipStream_t stream
);

// ----------------------------------------------------------------------------
// B2. NemoChonk DSA NoPE Sparse MQA + V7 MFMA Indexer (src/kernels/arch/dsa.hip)
// ----------------------------------------------------------------------------

void sybila_dsa_kv_insert(
    const void*    qkv_bf16,
    int32_t        qkv_rows,
    const int64_t* kv_slots,
    void*          kv_cache,
    void*          q_out_bf16,
    int32_t        num_tokens,
    int32_t        q_heads_local,
    int32_t        kv_fp8,
    hipStream_t    stream
);

void sybila_dsa_indexer_k_insert(
    const void*    wk_weights_bf16,
    int32_t        stride_cols,
    const void*    k_norm_w_bf16,
    const void*    k_norm_b_bf16,
    const int64_t* kv_slots,
    void*          idx_k_cache,
    int32_t        num_tokens,
    float          eps,
    int32_t        idx_fp8,
    hipStream_t    stream
);

// V7 MFMA 104-CU Fused-Histogram Indexer (32 MiB split_scratch, 1-cycle subnormal fix)
void sybila_dsa_indexer_select_topk(
    const void*    q_idx_bf16,
    const void*    wk_weights_bf16,
    int32_t        stride_cols,
    const int64_t* positions,
    const int32_t* token_to_req_slot,
    const int32_t* block_table,
    int32_t        bt_stride,
    const void*    idx_k_cache,
    int32_t*       out_topk_indices,
    void*          split_scratch,     /* >= 32 MiB device scratch */
    int32_t        num_tokens,
    int32_t        idx_fp8,
    hipStream_t    stream
);

// V5 4-Wave Paged NoPE Sparse MQA Decode/Verify
void sybila_dsa_paged_mqa_decode(
    const void*    q_bf16,
    const void*    kv_cache,
    const int32_t* block_table,
    int32_t        bt_stride,
    const int32_t* token_to_req_slot,
    const int64_t* positions,
    const int32_t* topk_indices,      /* nullptr => dense causal */
    int32_t        num_indices,
    float*         split_m,
    float*         split_l,
    float*         split_o,
    void*          out_bf16,
    int32_t        num_tokens,
    int32_t        q_heads_local,
    int32_t        num_splits,
    int32_t        kv_fp8,
    hipStream_t    stream
);

void sybila_dsa_paged_mqa_prefill(
    const void*    q_bf16,
    const void*    kv_cache,
    const int32_t* block_table,
    int32_t        bt_stride,
    const int32_t* token_to_req_slot,
    const int64_t* positions,
    const int32_t* topk_indices,
    int32_t        num_indices,
    void*          out_bf16,
    int32_t        num_tokens,
    int32_t        q_heads_local,
    int32_t        kv_fp8,
    hipStream_t    stream
);

// ----------------------------------------------------------------------------
// B3. Qwen4 GatedDeltaNet (src/kernels/arch/gdn.hip — 0-spill __launch_bounds__(64, 4)!)
// ----------------------------------------------------------------------------

void sybila_gdn_fused_conv_delta(
    const void*    qkvz_ab_bf16,
    int32_t        in_proj_rows,
    const void*    conv1d_w_bf16,
    const float*   neg_exp_A_f32,
    const float*   dt_bias_f32,
    const int32_t* req_slots,
    const int32_t* q_start_loc,
    int32_t        num_reqs,
    int32_t        qlen_uniform,
    int32_t        k_heads_local,
    int32_t        v_heads_local,
    int32_t        state_pool_slots,
    void*          conv_state_pool,
    float*         ssm_state_pool,
    const int32_t* committed_slot,
    int32_t        prefill_mode,
    void*          core_out_bf16,
    hipStream_t    stream
);

size_t sybila_gdn_chunkwise_scratch_bytes(int32_t max_tokens, int32_t v_heads_local);

void sybila_gdn_chunkwise_prefill(
    const void*    qkvz_ab_bf16,
    int32_t        in_proj_rows,
    const void*    conv1d_w_bf16,
    const float*   neg_exp_A_f32,
    const float*   dt_bias_f32,
    int32_t        req_slot,
    int32_t        seq_len,
    int32_t        k_heads_local,
    int32_t        v_heads_local,
    int32_t        state_pool_slots,
    void*          conv_state_pool,
    float*         ssm_state_pool,
    const int32_t* committed_slot,
    int32_t        prefill_mode,
    void*          scratch_dev,
    void*          core_out_bf16,
    hipStream_t    stream
);

void sybila_gdn_gated_rmsnorm_sigmoid(
    const void* core_out_bf16,
    const void* qkvz_ab_bf16,
    int32_t     in_proj_rows,
    int32_t     z_col_offset,
    const void* norm_w_bf16,
    void*       out_bf16,
    int32_t     num_tokens,
    int32_t     v_heads_local,
    float       eps,
    hipStream_t stream
);

// ----------------------------------------------------------------------------
// B4. Qwen4 Full Attention + QSA Indexer (src/kernels/arch/qsa.hip)
//     NOTE: mrope_pos_3d & rope_delta_dev plumbed directly into BOTH attn AND QSA!
// ----------------------------------------------------------------------------

void sybila_qsa_qkv_norm_rope_kv_insert(
    const void*    qkv_bf16,
    int32_t        qkv_rows,
    const void*    q_norm_w,
    const void*    k_norm_w,
    const float*   cos_sin,
    const int64_t* positions,
    const int64_t* mrope_pos_3d,      /* optional [T, 3] (T,H,W) 3D M-RoPE */
    const int64_t* rope_delta_dev,    /* optional [1] GPU scalar offset for decode */
    const int64_t* kv_slots,
    void*          k_cache,
    void*          v_cache,
    void*          q_out_bf16,
    void*          gate_out_bf16,
    int32_t        num_tokens,
    int32_t        q_heads_local,
    int32_t        kv_heads_local,
    int32_t        kv_nvfp4,
    hipStream_t    stream
);

void sybila_qsa_paged_gqa_gated(
    const void*    q_bf16,
    const void*    gate_bf16,
    const void*    k_cache,
    const void*    v_cache,
    const int32_t* block_table,
    int32_t        bt_stride,
    const int32_t* token_to_req_slot,
    const int64_t* positions,
    const int32_t* qsa_topk_indices,  /* nullptr => dense causal */
    int32_t        qsa_num_indices,
    float*         split_m,
    float*         split_l,
    float*         split_o,
    void*          out_bf16,
    int32_t        num_tokens,
    int32_t        q_heads_local,
    int32_t        kv_heads_local,
    int32_t        num_splits,
    int32_t        kv_nvfp4,
    hipStream_t    stream
);

void sybila_qsa_paged_gqa_prefill_gated(
    const void*    q_bf16,
    const void*    gate_bf16,
    const void*    k_cache,
    const void*    v_cache,
    const int32_t* block_table,
    int32_t        bt_stride,
    const int32_t* token_to_req_slot,
    const int64_t* positions,
    const int32_t* qsa_topk_indices,
    int32_t        qsa_num_indices,
    void*          out_bf16,
    int32_t        num_tokens,
    int32_t        q_heads_local,
    int32_t        kv_heads_local,
    int32_t        kv_nvfp4,
    hipStream_t    stream
);

// Unconditional QSA compressed-K update (ALWAYS called on decode, even below budget 2048!)
void sybila_qsa_paged_update(
    const void*    qk_idx_bf16,
    const void*    k_norm_w,
    const float*   cos_sin,
    const int64_t* positions,
    const int64_t* mrope_pos_3d,      /* optional [T, 3] 3D M-RoPE (fixes Q6!) */
    const int64_t* rope_delta_dev,    /* optional [1] decode RoPE delta (fixes Q6!) */
    const int32_t* token_to_req_slot,
    const int32_t* block_table,
    int32_t        bt_stride,
    void*          k_raw_ring,
    void*          k_comp_paged,
    int32_t        num_tokens,
    hipStream_t    stream
);

void sybila_qsa_paged_select_decode(
    const void*    qk_idx_bf16,
    const void*    q_norm_w,
    const float*   cos_sin,
    const int64_t* positions,
    const int64_t* mrope_pos_3d,      /* optional [T, 3] */
    const int64_t* rope_delta_dev,    /* optional [1] */
    const int32_t* token_to_req_slot,
    const int32_t* block_table,
    int32_t        bt_stride,
    const void*    k_comp_paged,
    int32_t*       out_topk_indices,
    void*          split_scratch,
    int32_t        num_tokens,
    hipStream_t    stream
);

void sybila_qsa_prepare_q_norm_bf16(
    const void*    qk_idx_bf16,
    const void*    q_norm_w,
    const float*   cos_sin,
    const int64_t* positions,
    const int64_t* mrope_pos_3d,
    const int64_t* rope_delta_dev,
    void*          q_idx_norm_bf16,
    int32_t        num_tokens,
    hipStream_t    stream
);

void sybila_qsa_gather_k_tile_bf16(
    const void*    k_comp_paged,
    const int32_t* block_table,
    int32_t        bt_stride,
    int32_t        req_slot,
    int32_t        g_start,
    int32_t        g_count,
    void*          k_tile_bf16,
    hipStream_t    stream
);

void sybila_qsa_reduce_merge_topk512(
    const float*   scores_4h_f32,
    const int64_t* positions,
    int32_t        T_tile,
    int32_t        g_start,
    int32_t        g_count,
    int32_t        is_first_tile,
    int32_t        finalize_to_out,
    float*         run_top_val,
    int32_t*       run_top_idx,
    int32_t*       out_topk_indices,
    hipStream_t    stream
);

// ----------------------------------------------------------------------------
// B5. Qwen4 128-Shard FP8 PLE N-gram (src/kernels/arch/ple.hip)
// ----------------------------------------------------------------------------

typedef struct SybilaPleTablePtrs {
    const uint8_t* rank_fp8[8];
    int64_t        rows_per_rank;
    int32_t        tp_size;
    float          weight_scale;
    const int64_t* multipliers;
    const int64_t* vocab_sizes;
    const int64_t* offsets;
} SybilaPleTablePtrs;

void sybila_ple_hash_and_gather(
    const SybilaPleTablePtrs* tbl,
    const int32_t*            input_ids,
    const int32_t*            req_slots,
    const int32_t*            q_start_loc,
    int32_t                   num_reqs,
    int32_t                   qlen_uniform,
    int32_t                   state_pool_slots,
    int32_t*                  ngram_ctx_pool,
    const int32_t*            committed_slot,
    int32_t                   prefill_mode,
    void*                     out_ple_emb_bf16,
    hipStream_t               stream
);

void sybila_ple_gate_conv_add_norm(
    const void*    kv_proj_bf16,
    const void*    h_in_bf16,
    const void*    norm_key_w,
    const void*    norm_query_w,
    const void*    norm_conv_w,
    const void*    conv1d_w,
    const int32_t* req_slots,
    const int32_t* q_start_loc,
    int32_t        num_reqs,
    int32_t        qlen_uniform,
    int32_t        state_pool_slots,
    void*          ple_conv_pool,
    const int32_t* committed_slot,
    int32_t        prefill_mode,
    void*          h_out_bf16,
    const void*    l1_hc_norm_w,
    void*          h_norm_out_bf16,
    hipStream_t    stream
);

// ----------------------------------------------------------------------------
// B6. DeepSeek-V4.1 MLA Sparse Attn, Indexer, Compressor & Engram (mla.hip, engram.hip)
// ----------------------------------------------------------------------------

void sybila_mla_compressor_r2_pool_kv_insert(
    const float*   kv_score_f32,
    const void*    norm_w_bf16,
    const int32_t* req_idx,
    const int64_t* positions,
    float*         tail_kv_state,
    float*         tail_score_state,
    void*          out_latent_bf16,
    int64_t*       out_comp_pos,
    int64_t*       out_comp_slots,
    const int32_t* block_table,
    void*          comp_kv_cache,
    const float*   cos_sin_comp,
    int64_t        bt_stride,
    int64_t        comp_kv_stride0,
    int64_t        cs_stride,
    int32_t        block_size,
    int32_t        num_tokens,
    int32_t        save_all_even,
    float          eps,
    hipStream_t    stream
);

void sybila_mla_l20_comp_norm_kv_insert(
    const void*    in_bf16,
    const void*    norm_w_bf16,
    const int64_t* positions,
    const int32_t* token_to_req,
    const int32_t* t1_block_table,
    void*          out_latent_bf16,
    int64_t*       out_comp_slots,
    void*          comp_kv_cache,
    const float*   cos_sin_comp,
    int64_t        bt_stride,
    int64_t        comp_kv_stride0,
    int64_t        cs_stride,
    int32_t        block_size,
    int32_t        num_tokens,
    float          eps,
    hipStream_t    stream
);

void sybila_mla_idx_q_rope_quant(
    const void*    q_bf16,
    const float*   weights_in,
    const int64_t* positions,
    const float*   cos_sin,
    uint8_t*       q_fp8_out,
    float*         weights_out,
    int32_t*       comp_row_lens,
    int32_t        ratio,
    int32_t        num_tokens,
    int64_t        cs_stride,
    hipStream_t    stream
);

void sybila_mla_idx_wk_norm_rope_store(
    const void*    comp_latent,
    const void*    idx_wk_w,
    const void*    k_norm_w,
    const int64_t* positions,
    const int64_t* slot_map,
    const float*   cos_sin,
    void*          kv_val_cache,
    float*         kv_scale_cache,
    int32_t        num_tokens,
    int32_t        block_size,
    int64_t        val_blk_stride,
    int64_t        sc_blk_stride,
    int64_t        cs_stride,
    float          eps,
    hipStream_t    stream
);

void sybila_mla_decode_indexer_logits(
    const void* q_fp8,
    const void* kv_val,
    const void* kv_sc,
    const void* weights,
    const void* ctx_lens,
    const void* block_tables,
    void*       out_logits,
    void*       oob_flag,
    int64_t     stride_q_b,
    int64_t     stride_q_n,
    int64_t     stride_q_h,
    int64_t     stride_kv_blk,
    int64_t     stride_sc_blk,
    int64_t     stride_bt_b,
    int64_t     stride_out_row,
    int32_t     rows,
    int32_t     next_n,
    int32_t     block_size,
    int32_t     max_blocks,
    int32_t     max_model_len,
    int32_t     num_blocks,
    int32_t     ctx_per_row,
    hipStream_t stream
);

void sybila_mla_topk_512_decode_and_pack(
    const float*   logits,
    const int32_t* seq_lens,
    const void*    is_valid_ptr,
    const int32_t* token_to_req_ptr,
    const int32_t* block_table_ptr,
    int32_t*       ragged,
    int32_t*       indptr,
    int32_t*       lens,
    int64_t        stride0,
    int64_t        bt_stride,
    int32_t        block_size,
    int32_t        num_rows,
    int32_t        next_n,
    hipStream_t    stream
);

void sybila_mla_topk_512_prefill(
    const float*   logits,
    const int32_t* row_starts,
    const int32_t* row_ends,
    int32_t*       out_indices,
    int64_t        num_rows,
    int64_t        stride0,
    int32_t        topk,
    hipStream_t    stream
);

void sybila_mla_candidate_blocks_2048(
    const float*   logits,
    const int32_t* seq_lens,
    int32_t*       out_blocks,
    int64_t        num_rows,
    int64_t        stride0,
    int64_t        next_n,
    int32_t        block_size,
    int32_t        topk_blocks,
    hipStream_t    stream
);

void sybila_mla_dense_topk_pack(
    int32_t*       ragged,
    int32_t*       indptr,
    int32_t*       lens,
    const int64_t* positions,
    const void*    is_valid_ptr,
    const int32_t* token_to_req_ptr,
    const int32_t* block_table_ptr,
    int64_t        bt_stride,
    int32_t        block_size,
    int32_t        ratio,
    int32_t        num_tokens,
    int32_t        topk,
    hipStream_t    stream
);

// MLA Sparse Attention Decode (includes num_splits==1 LDS WAR __syncthreads() fix!)
void sybila_mla_sparse_attn_decode(
    const void*    q_ptr,
    const void*    main_cache,
    const int32_t* main_indices,
    const int32_t* main_indptr,
    const void*    extra_cache,
    const int32_t* extra_indices,
    const int32_t* extra_indptr,
    const float*   attn_sink,
    const int64_t* pos_ptr,
    const float*   cos_sin_ptr,
    float*         part_m,
    float*         part_l,
    float*         part_acc,
    uint32_t*      done_cnt,
    void*          out_ptr,
    int64_t        q_stride0,
    int64_t        q_stride1,
    int64_t        main_cache_stride0,
    int64_t        extra_cache_stride0,
    int64_t        out_stride0,
    int64_t        out_stride1,
    int64_t        cs_stride,
    int32_t        num_q,
    int32_t        main_num_rows,
    int32_t        extra_num_rows,
    int32_t        main_block_size,
    int32_t        extra_block_size,
    float          scale,
    int32_t        num_splits,
    int32_t        has_extra,
    int32_t        has_sink,
    int32_t        fuse_inv_rope,
    hipStream_t    stream
);

void sybila_mla_qrope_swa_insert(
    void*          q_bf16,
    const void*    kv_bf16,
    void*          swa_cache,
    const int64_t* swa_slots,
    const int64_t* positions,
    const float*   cos_sin,
    int32_t        num_tokens,
    int32_t        block_size,
    int64_t        blk_stride,
    int64_t        cs_stride,
    hipStream_t    stream
);

void sybila_mla_qrope_swa_insert_nh(
    void*          q_bf16,
    const void*    kv_bf16,
    void*          swa_cache,
    const int64_t* swa_slots,
    const int64_t* positions,
    const float*   cos_sin,
    int32_t        num_tokens,
    int32_t        heads_local,
    int32_t        block_size,
    int64_t        blk_stride,
    int64_t        cs_stride,
    hipStream_t    stream
);

void sybila_mla_swa_ring_meta(
    const int64_t* positions,
    const int32_t* token_to_req,
    int64_t*       out_swa_slots,
    int32_t*       out_ragged,
    int32_t*       out_indptr,
    int32_t*       out_lens,
    int32_t        num_tokens,
    int32_t        ring_slots,
    int32_t        window_size,
    int32_t        linear_pre_len,
    int32_t        noncausal_qlen,
    int32_t        block_cap,
    hipStream_t    stream
);

void sybila_mla_swa_ring_copy(
    void*          ring_cache,
    void*          lin_cache,
    int32_t        req_slot,
    int64_t        start_pos,
    int32_t        count,
    int32_t        lin_offset,
    int32_t        ring_slots,
    int32_t        block_size,
    int64_t        blk_stride,
    int32_t        ring_to_linear,
    hipStream_t    stream
);

void sybila_mla_gather_batch_bt(
    const int32_t* block_table,
    const int32_t* req_slots,
    int32_t*       out_batch_bt,
    int32_t        num_reqs,
    int32_t        bt_stride,
    int32_t        copy_cols,
    hipStream_t    stream
);

void sybila_dspark_prepare_inputs(
    const int32_t* next_anchor_ids,
    const int32_t* req_slots,
    const int32_t* req_seq_lens,
    const int64_t* target_positions,
    const int32_t* target_tok_req_slot,
    const int32_t* target_num_accepted,
    int32_t*       out_draft_ids,
    int64_t*       out_draft_positions,
    int32_t*       out_draft_tok_req_slot,
    int64_t*       out_ctx_swa_slots,
    int32_t        num_reqs,
    int32_t        target_num_tokens,
    int32_t        target_qlen,
    int32_t        spec_k,
    int32_t        ring_slots,
    int32_t        noise_token_id,
    int32_t        max_pos,
    int32_t        is_prefill,
    hipStream_t    stream
);

void sybila_dspark_markov_step(
    float*         local_logits_f32,
    const void*    markov_embed_bf16,
    const void*    markov_head_bf16,
    const int32_t* prev_tokens,
    int32_t*       draft_tokens,
    uint64_t*      row_best_u64,
    int32_t        num_reqs,
    int32_t        spec_k,
    int32_t        step_idx,
    int32_t        vocab_size,
    int32_t        vocab_local,
    int32_t        vocab_offset,
    int32_t        markov_rank,
    int32_t        commit_prev_to_drafts,
    int32_t        write_logits_only,
    hipStream_t    stream
);

void sybila_engram_gate_local(
    const void* residual_4h_bf16,
    const void* kv_local_bf16,
    const void* q_weight_bf16,
    const void* k_weight_bf16,
    void*       send_buf_bf16,
    int32_t     num_tokens,
    int32_t     tp_rank,
    hipStream_t stream
);

void sybila_engram_gate_finish(
    void*          residual_4h_bf16,
    const void*    gathered_bf16,
    const uint8_t* token_mask,
    int32_t        num_tokens,
    float          rms_eps,
    hipStream_t    stream
);

// ============================================================================
// SECTION C: UNIFIED VISION KERNEL PRIMITIVES (@uni-serve -> src/vision/vision_kernels.hip)
// ============================================================================

void sybila_vision_rmsnorm_bf16(
    const void* x_bf16,
    const void* weight_bf16,
    void*       out_bf16,
    int32_t     num_tokens,
    int32_t     dim,
    float       eps,
    hipStream_t stream
);

void sybila_vision_layernorm_bf16(
    const void* x_bf16,
    const void* weight_bf16,
    const void* bias_bf16,
    void*       out_bf16,
    int32_t     num_tokens,
    int32_t     dim,
    float       eps,
    hipStream_t stream
);

// Qwen4 ViT patch bias + bilinear 4-corner pos_embed interpolation
void sybila_vision_patch_bias_pos_embed_bf16(
    const void*    proj_out_bf16,
    const void*    proj_bias_bf16,
    const void*    pos_embed_bf16,
    const int32_t* pos_indices,
    const float*   pos_weights,
    void*          out_bf16,
    int32_t        num_patches,
    int32_t        hidden_size,
    hipStream_t    stream
);

// Unified QKV optional-bias + 2D RoPE + head-major split:
//   rope_mode == 0: 2D Interleaved Complex RoPE (Pixtral; cos/sin [N_p, D/2])
//   rope_mode == 1: 2D Axial rotate_half RoPE   (Qwen4;   cos/sin [N_p, D])
//   rope_mode == 2: 2D Half-Split RoPE          (DSV4.1;  cos/sin [N_p, D/2])
void sybila_vision_qkv_rope_split_bf16(
    const void*  qkv_raw_bf16,
    const void*  qkv_bias_bf16,   /* nullable */
    const float* cos_f32,
    const float* sin_f32,
    void*        q_out_bf16,
    void*        k_out_bf16,
    void*        v_out_bf16,
    int32_t      num_patches,
    int32_t      num_heads,
    int32_t      head_dim,
    int32_t      rope_mode,
    hipStream_t  stream
);

// NaN-guarded Bidirectional Varlen Online-Softmax SDPA (supports head_dim = 64, 72, 128!)
// If cu_seqlens_host == nullptr or num_images <= 1, treats all total_patches as 1 image.
void sybila_vision_sdpa_varlen_bf16(
    const void*    q_bf16,
    const void*    k_bf16,
    const void*    v_bf16,
    void*          out_bf16,
    const int32_t* cu_seqlens_host, /* nullable */
    int32_t        num_images,
    int32_t        total_patches,
    int32_t        num_heads,
    int32_t        head_dim,
    float          scale,
    hipStream_t    stream
);

// Row-wise NaN-guarded scaled FP32 softmax -> BF16 RNE for MFMA/rocBLAS tiled SDPA
void sybila_vision_softmax_scale_f32_to_bf16(
    const float* scores_f32,
    void*        probs_bf16,
    int32_t      num_rows,
    int32_t      cols,
    float        scale,
    hipStream_t  stream
);

// Optional bias + optional residual add (in-place safe)
void sybila_vision_bias_residual_bf16(
    const void* in_bf16,
    const void* bias_bf16,        /* nullable */
    const void* residual_bf16,    /* nullable */
    void*       out_bf16,
    int32_t     num_tokens,
    int32_t     dim,
    hipStream_t stream
);

void sybila_vision_swiglu_bf16(
    const void* gate_up_bf16,
    void*       out_bf16,
    int32_t     num_tokens,
    int32_t     inter_size,
    hipStream_t stream
);

// Optional bias + GELU (gelu_mode == 0: pytorch tanh; gelu_mode == 1: exact erf)
void sybila_vision_bias_gelu_bf16(
    const void* in_bf16,
    const void* bias_bf16,        /* nullable */
    void*       out_bf16,
    int32_t     num_tokens,
    int32_t     dim,
    int32_t     gelu_mode,
    hipStream_t stream
);

// Exact Pixtral 2x2 Channel-Major Spatial Unfold: [grid_h*grid_w, dim] -> [merged_h*merged_w, dim*4]
void sybila_vision_patch_merge_unfold_bf16(
    const void* in_bf16,
    void*       out_bf16,
    int32_t     grid_h,
    int32_t     grid_w,
    int32_t     dim,
    hipStream_t stream
);

// Exact DSV4.1 3x3 Zero-Padded Channel-Major Aligner Unfold: [grid_h*grid_w, dim] -> [out_h*out_w, dim*9]
void sybila_vision_aligner_unfold_3x3_bf16(
    const void* in_bf16,
    void*       out_bf16,
    int32_t     grid_h,
    int32_t     grid_w,
    int32_t     dim,
    hipStream_t stream
);

#ifdef __cplusplus
} // extern "C"
#endif
