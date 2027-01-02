#pragma once

// ============================================================================
// sybila_core: Shared BF16 GEMM, LM-Head & EP/TP MoE Dispatch Templates
// Zero runtime overhead: compile-time inlined directly into OpTable C calls.
// ============================================================================

#include "sybila/config.hpp"
#include "sybila/ops.h"
#include "sybila/runtime.hpp"

#include <cstdint>
#include <hip/hip_runtime.h>

namespace sybila::models_common {

template <int SmallMCutoff = 32>
inline void bf16_gemm(GpuContext& ctx, int rank,
                      const void* A_bf16, const void* B_bf16, void* C_out,
                      int M, int N, int K,
                      bool out_is_f32, bool nt_weights,
                      hipStream_t stream) noexcept
{
    if (M <= 0 || N <= 0 || K <= 0) return;
    if (M <= SmallMCutoff) {
        sybila_gemm_bf16_small_m(
            A_bf16, B_bf16, C_out, M, N, K,
            out_is_f32 ? 1 : 0, nt_weights ? 1 : 0, stream);
    } else {
        ctx.rocblas[rank].set_stream(stream);
        ctx.rocblas[rank].gemm_bf16_nt(A_bf16, B_bf16, C_out, M, N, K, out_is_f32);
    }
}

// Unified BF16 LM-head dispatch for greedy distributed argmax OR full FP32 sharded logits.
// Optional `final_softcap > 0.0f` applies Gemma2/3 tanh logit softcapping in-place.
inline void dispatch_lm_head_bf16(GpuContext& ctx, int rank,
                                  const void* x_lm_bf16,
                                  const void* lm_head_w_bf16,
                                  int lm_rows, int hidden_size,
                                  int vocab_local, int vocab_offset,
                                  bool output_full_logits,
                                  int32_t* preds_out,
                                  hipStream_t stream,
                                  float final_softcap = 0.0f) noexcept
{
    if (lm_rows <= 0) return;
    auto& ca = ctx.arena[rank];
    if (!output_full_logits) {
        sybila_lm_head_greedy_argmax_f32(
            x_lm_bf16, lm_head_w_bf16, ca.lm_row_best,
            lm_rows, hidden_size, vocab_local, vocab_offset, stream);
        sybila_xgmi_argmax_reduce(
            &ctx.xgmi_peers[rank], ca.lm_row_best, preds_out,
            lm_rows, ctx.xgmi[rank].seq_cnt, stream);
    } else {
        if (lm_rows <= 8) {
            sybila_lm_head_logits_f32(
                x_lm_bf16, lm_head_w_bf16, ca.local_logits_f32,
                lm_rows, hidden_size, vocab_local, stream);
        } else if (lm_rows <= 32) {
            sybila_gemm_bf16_small_m(
                x_lm_bf16, lm_head_w_bf16, ca.local_logits_f32,
                lm_rows, vocab_local, hidden_size, 1, 1, stream);
        } else {
            ctx.rocblas[rank].set_stream(stream);
            ctx.rocblas[rank].gemm_bf16_nt(
                x_lm_bf16, lm_head_w_bf16, ca.local_logits_f32,
                lm_rows, vocab_local, hidden_size, true);
        }
        if (final_softcap > 0.0f) {
            sybila_std_logit_softcap_f32(
                ca.local_logits_f32,
                static_cast<int64_t>(lm_rows) * static_cast<int64_t>(vocab_local),
                final_softcap, stream);
        }
    }
}

struct MoePlanBuffers {
    const int32_t* topk_ids;
    int32_t*       ep_local_topk_ids;
    int32_t*       exp_cnt;
    int32_t*       exp_off;
    int32_t*       sorted;
    int32_t*       tile_exp;
    int32_t*       tile_st;
    int32_t*       tile_cnt;
    int32_t*       num_tiles;
    float*         moe_out_f32;
};

// Unified 4-way EP/TP MoE dispatch (EP small-M, EP grouped, TP small-M, TP grouped).
// Preserves exact kernel launch sequences: tile_m=0 filter-only for EP small-M,
// hipMemsetAsync(moe_out_f32, 0) + tile_m=32 grouped planning for grouped paths.
template <int SmallMCutoff, typename SmallMFn, typename GroupedFn>
inline void dispatch_moe_ep_or_tp(const MoePlanBuffers& buf,
                                  bool ep_active,
                                  int num_tokens, int hidden_size,
                                  int num_experts_total, int ep_size, int tp_rank,
                                  int top_k, hipStream_t stream,
                                  SmallMFn&& run_small_m,
                                  GroupedFn&& run_grouped) noexcept
{
    if (ep_active) {
        const ExpertRange er = ep_expert_range(num_experts_total, ep_size, tp_rank);
        if (num_tokens <= SmallMCutoff) {
            sybila_moe_plan_groups_ep(
                buf.topk_ids, num_tokens, top_k,
                er.start, er.count,
                buf.ep_local_topk_ids,
                nullptr, nullptr, nullptr,
                nullptr, nullptr, nullptr, nullptr,
                /*tile_m=*/0, stream);
            run_small_m(buf.ep_local_topk_ids);
        } else {
            (void)hipMemsetAsync(
                buf.moe_out_f32, 0,
                static_cast<size_t>(num_tokens) * static_cast<size_t>(hidden_size) * sizeof(float),
                stream);
            sybila_moe_plan_groups_ep(
                buf.topk_ids, num_tokens, top_k,
                er.start, er.count,
                buf.ep_local_topk_ids,
                buf.exp_cnt, buf.exp_off, buf.sorted,
                buf.tile_exp, buf.tile_st, buf.tile_cnt, buf.num_tiles,
                /*tile_m=*/32, stream);
            const int max_tiles = (num_tokens * top_k + 31) / 32 + er.count;
            run_grouped(max_tiles);
        }
    } else if (num_tokens <= SmallMCutoff) {
        run_small_m(buf.topk_ids);
    } else {
        (void)hipMemsetAsync(
            buf.moe_out_f32, 0,
            static_cast<size_t>(num_tokens) * static_cast<size_t>(hidden_size) * sizeof(float),
            stream);
        sybila_moe_plan_groups(
            buf.topk_ids, num_tokens, top_k, num_experts_total,
            buf.exp_cnt, buf.exp_off, buf.sorted,
            buf.tile_exp, buf.tile_st, buf.tile_cnt, buf.num_tiles,
            /*tile_m=*/32, stream);
        const int max_tiles = (num_tokens * top_k + 31) / 32 + num_experts_total;
        run_grouped(max_tiles);
    }
}

} // namespace sybila::models_common
