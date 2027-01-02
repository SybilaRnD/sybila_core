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

#include "sybila/detail/ops_registry.def"

#ifdef __cplusplus
extern "C" {
#endif

// ============================================================================
// sybila_core Unified C ABI Kernel Contract (libsybila_kernels.so)
//
// Single-Source-of-Truth ABI:
//   - All 155 kernel entry points are declared from `sybila/detail/ops_registry.def`
//     across 13 domains (comm, gemm, moe, norm, sampling, gdp, dsa, gdn, qsa,
//     mla, vision, std, lora) and dispatched at runtime via a 3-tier OpTable:
//       Tier 0: generic/  (portable pure HIP, Wave32/64, any GPU)
//       Tier 1: arch/cdna (proto-CDNA Wave64 + MFMA across CDNA2/3/4+)
//       Tier 2: arch/<id> (chip-specific overrides: gfx90a / gfx942 / gfx950 / rdna)
//
// IRON CDNA / gfx90a ISA INVARIANTS (enforced across all kernel TUs):
//   - NEVER -ffast-math, NEVER -fgpu-flush-denormals-to-zero, NEVER :xnack-
//   - 0 VGPR/SGPR spills & 0 B private_segment_fixed_size (llvm-readelf --notes)
//   - Explicit `s_waitcnt vmcnt(0)` before cross-wave release barriers
//   - Zero buffer_invl2 inside spin loops; nontemporal loads/stores only
//   - 64-bit wrap-free monotonic counters (uint64_t) for xGMI & burst rings
//   - src/kernels/core/early_rocm_env.hip linked FIRST -> .init_array[0]
// ============================================================================

#define SYBILA_KERNEL_ABI_VERSION 2u

// ----------------------------------------------------------------------------
// Section 0: Runtime Backend Introspection & Dispatch Control
// ----------------------------------------------------------------------------

// Returns SYBILA_KERNEL_ABI_VERSION compiled into libsybila_kernels.so.
uint32_t sybila_kernel_abi_version(void);

// Returns total number of kernel operations registered in the active OpTable.
uint32_t sybila_kernel_op_count(void);

// Select active kernel backend ("auto", "generic", "cdna", "gfx90a",
// "gfx942", "gfx950", "rdna"). Passing NULL or "" re-evaluates
// $SYBILA_KERNEL_BACKEND (defaulting to "auto"). Returns 0 on success, -1 on error.
int sybila_kernel_set_backend(const char* backend_name);

// Returns active backend name ("generic", "cdna", "gfx90a", "gfx942", "gfx950", "rdna").
const char* sybila_kernel_active_backend(void);

// Returns detected GPU architecture family name from hipDeviceProp_t::gcnArchName.
const char* sybila_kernel_detected_arch(void);

// Preloads per-device arch microkernels (e.g. gfx90a Tier-2 .hsaco modules & LUTs)
// on the currently active HIP device so first decode & hipGraph capture incur zero
// lazy hipModuleLoad stalls or capture-time fallbacks. Idempotent and thread-safe.
void sybila_kernel_warmup_device(void);

// ----------------------------------------------------------------------------
// Section 1: C ABI Descriptor & Enum Types
// ----------------------------------------------------------------------------

// Wait-Free 64-Bit Wrap-Free UVA P2P xGMI Collectives descriptor.
typedef struct SybilaXgmiPeers {
    void*     b0[8];        /* finegrained step-0 / staging buffer per rank */
    void*     b1[8];        /* finegrained step-1 staging buffer per rank */
    void*     b2[8];        /* finegrained step-2 staging buffer per rank */
    uint64_t* flags[8];     /* uncached per-rank 64-bit monotonic step flags [512] (kRing64) */
    int32_t   tp_size;      /* 1, 2, 4, or 8 */
    int32_t   rank;         /* 0..tp_size-1 */
    int32_t   peer1;        /* step-1 partner rank (intra-card direct link) */
    int32_t   peer2;        /* step-2 partner rank (direct 1-hop) */
    int32_t   peer3;        /* step-3 partner rank (direct 1-hop / twisted cube) */
    int32_t   topo_mode;    /* 0 = auto Direct-Link Tree/Butterfly, 1 = Tree, 2 = Butterfly */
    int32_t   ring_max_dim; /* 0 defaults to 3840; GpuContext sets manifest.xgmi_max_dim() */
    int32_t   ring_max_rows;/* 0 defaults to 512 (8*kRingMaxToks); GpuContext sets xgmi_rows */
} SybilaXgmiPeers;

// MoE activation mode for MXFP4 / FP8 expert FFN kernels.
typedef enum SybilaMoeAct {
    SYBILA_MOE_ACT_CLAMPED_RELU2  = 0, /* non-gated W1 [E, inter, in/2], clamp_scale = act_param */
    SYBILA_MOE_ACT_SWIGLU         = 1, /* gated W13 [E, 2*inter, in/2], unclamped */
    SYBILA_MOE_ACT_SWIGLU_CLAMPED = 2, /* gated W13 [E, 2*inter, in/2], limit = act_param (10.0f) */
} SybilaMoeAct;

// MoE router gating & normalization mode.
typedef enum SybilaRouterScore {
    SYBILA_ROUTER_SOFTMAX           = 0, /* Qwen4: FP32 softmax + optional renorm */
    SYBILA_ROUTER_NORM_SIGMOID_BIAS = 1, /* NemoChonk: sigmoid(logits) + bias, norm * routed_scale */
    SYBILA_ROUTER_SQRTSOFTPLUS_BIAS = 2, /* DSV4.1: sqrt(softplus(logits)) + bias, norm * routed_scale */
} SybilaRouterScore;

// Per-request slot sampling & penalty descriptor (resident on GPU).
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

// Direct UVA P2P peer pointers for full-vocab FP32 logit gather.
typedef struct SybilaLogitsPeers {
    const float* local_logits[8];
    int32_t      tp_size;
    int32_t      vocab_local;
    int32_t      vocab_size;
} SybilaLogitsPeers;

// Qwen4 128-Shard FP8 PLE N-gram host/device table descriptor.
typedef struct SybilaPleTablePtrs {
    const uint8_t* rank_fp8[8];
    int64_t        rows_per_rank;
    int32_t        tp_size;
    float          weight_scale;
    const int64_t* multipliers;
    const int64_t* vocab_sizes;
    const int64_t* offsets;
} SybilaPleTablePtrs;

// ----------------------------------------------------------------------------
// Section 2: Generated C ABI Kernel Entry Points (13 Domains, 154 Ops)
// Full per-domain signatures live in `include/sybila/detail/ops_registry.def`.
//
// Key Behavioral Contracts:
//   - sybila_apply_vocab_bitmask_and_bias:
//       * Row `row_idx` maps to `slot = req_slots ? req_slots[row_idx / rows_per_req] : (row_idx / rows_per_req)`.
//       * When `vocab_bitmask_u32 != nullptr && bitmask_words_per_req > 0`, bit `v` of
//         `vocab_bitmask_u32[slot * bitmask_words_per_req + (v >> 5)]` must be 1 to keep
//         token `v`; bit 0 sets `full_logits_f32[row_idx * vocab_size + v] = -INFINITY`.
//         For unmasked slots in a mixed batch, caller populates all-1s (`0xFFFFFFFFu`) words.
//       * Sparse bias runs after bitmasking and skips logits equal to `-INFINITY` or NaN.
//   - sybila_compute_token_logprobs:
//       * Exact IEEE-754 FP32 log-softmax (`row_max` + FP64-accumulated `log(sum exp)`),
//         NaN/Inf-safe (handles `-INFINITY` masked logits cleanly).
//       * `top_k` is clamped to `[0..20]`; writes descending `(id, logprob)` pairs with
//         deterministic lowest-token-id tie-break and row stride `min(top_k, 20)`.
//   - sybila_moe_plan_groups_ep & EP `eid < 0` / Grouped MoE contracts:
//       * Filters global `topk_ids` to `[ep_exp_start, ep_exp_start + ep_exp_count)`:
//         writes local IDs (`eid - ep_exp_start` or `-1`) when `local_topk_ids_out != nullptr`,
//         and plans grouped local-expert tiles when `exp_counts != nullptr` (`*num_tiles_out = 0`
//         when 0 local slots match).
//       * Decode `moe_mxfp4_w1`/`w2_reduce` and `moe_fp8_g1_swiglu`/`g2_reduce` skip `eid < 0`
//         without reading expert weights and always write `0.0f` to `out_f32[t, :]` when a token
//         has zero local experts.
//       * Grouped `moe_mxfp4_grouped_w2_reduce` and `moe_fp8_grouped_g2_reduce` accumulate via
//         atomicAdd; caller MUST `hipMemsetAsync(out_f32, 0, ...)` beforehand, and `num_tiles == 0`
//         is guaranteed to be a clean no-op.
// ----------------------------------------------------------------------------

#define SYBILA_DECL_C_OP(domain, slot, ret, params, args) \
    ret sybila_##slot params;

SYBILA_OPS_ALL(SYBILA_DECL_C_OP)

#undef SYBILA_DECL_C_OP

#ifdef __cplusplus
} // extern "C"
#endif
