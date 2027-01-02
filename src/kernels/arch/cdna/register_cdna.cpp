#include "kernels/api/kernel_ops.hpp"

// ============================================================================
// Tier 1: Common Proto-CDNA Wave64 + MFMA Baseline
// Runs natively across MI250 (gfx90a), MI300X/325X (gfx942), MI350X/355X
// (gfx950), and future CDNA5+ GPUs with zero chip-specific porting.
// ============================================================================

namespace sybila::kernels {

void register_cdna_ops(OpTable& t) noexcept {
#ifdef SYBILA_ENABLE_ARCH_CDNA
    // Full domains implemented in arch/cdna/hip/
    SYBILA_OPS_COMM(SYBILA_BIND_CDNA_OP)
    SYBILA_OPS_MOE(SYBILA_BIND_CDNA_OP)
    SYBILA_OPS_GDP(SYBILA_BIND_CDNA_OP)
    SYBILA_OPS_DSA(SYBILA_BIND_CDNA_OP)
    SYBILA_OPS_GDN(SYBILA_BIND_CDNA_OP)
    SYBILA_OPS_QSA(SYBILA_BIND_CDNA_OP)
    SYBILA_OPS_STD(SYBILA_BIND_CDNA_OP)
    SYBILA_OPS_LORA(SYBILA_BIND_CDNA_OP)

    // Partial domain: sampling (std_logit_softcap_f32 inherits pure-HIP generic/)
    SYBILA_BIND_OP(t, sampling, gather_selected_rows_bf16,               cdna);
    SYBILA_BIND_OP(t, sampling, gather_logits_f32,                       cdna);
    SYBILA_BIND_OP(t, sampling, apply_vocab_bitmask_and_bias,            cdna);
    SYBILA_BIND_OP(t, sampling, compute_token_logprobs,                  cdna);
    SYBILA_BIND_OP(t, sampling, apply_penalties_and_filter_probs,        cdna);
    SYBILA_BIND_OP(t, sampling, sample_and_record_tokens,                cdna);
    SYBILA_BIND_OP(t, sampling, mtp_speculative_verify_rank0,            cdna);
    SYBILA_BIND_OP(t, sampling, mtp_verify_and_commit,                   cdna);
    SYBILA_BIND_OP(t, sampling, mtp_commit_from_decisions,               cdna);
    SYBILA_BIND_OP(t, sampling, mtp_select_extend_seed,                  cdna);
    SYBILA_BIND_OP(t, sampling, mtp_select_extend_seed_from_step_preds,  cdna);
    SYBILA_BIND_OP(t, sampling, mtp_advance_draft_step,                  cdna);
    SYBILA_BIND_OP(t, sampling, prepare_next_step_and_publish,           cdna);
    SYBILA_BIND_OP(t, sampling, advance_rng_steps,                       cdna);
    SYBILA_BIND_OP(t, sampling, penalty_commit_sampled,                  cdna);

    // Partial domain: mla (engram_gate_{local,finish} inherit pure-HIP generic/)
    SYBILA_BIND_OP(t, mla, mla_compressor_r2_pool_kv_insert,             cdna);
    SYBILA_BIND_OP(t, mla, mla_l20_comp_norm_kv_insert,                  cdna);
    SYBILA_BIND_OP(t, mla, mla_idx_q_rope_quant,                         cdna);
    SYBILA_BIND_OP(t, mla, mla_idx_wk_norm_rope_store,                   cdna);
    SYBILA_BIND_OP(t, mla, mla_decode_indexer_logits,                    cdna);
    SYBILA_BIND_OP(t, mla, mla_topk_512_decode_and_pack,                 cdna);
    SYBILA_BIND_OP(t, mla, mla_topk_512_prefill,                         cdna);
    SYBILA_BIND_OP(t, mla, mla_candidate_blocks_2048,                    cdna);
    SYBILA_BIND_OP(t, mla, mla_mask_logits_candidates,                   cdna);
    SYBILA_BIND_OP(t, mla, mla_dense_topk_pack,                          cdna);
    SYBILA_BIND_OP(t, mla, mla_sparse_attn_decode,                       cdna);
    SYBILA_BIND_OP(t, mla, mla_qrope_swa_insert,                         cdna);
    SYBILA_BIND_OP(t, mla, mla_qrope_swa_insert_nh,                      cdna);
    SYBILA_BIND_OP(t, mla, mla_swa_ring_meta,                            cdna);
    SYBILA_BIND_OP(t, mla, mla_swa_ring_copy,                            cdna);
    SYBILA_BIND_OP(t, mla, mla_gather_batch_bt,                          cdna);
    SYBILA_BIND_OP(t, mla, dspark_prepare_inputs,                        cdna);
    SYBILA_BIND_OP(t, mla, dspark_markov_step,                           cdna);

    // Partial domain: gemm (portable CDNA ops; gfx90a-exclusive prepack/medM stay on generic -> gfx90a)
    SYBILA_BIND_OP(t, gemm, gemm_bf16_small_m,              cdna);
    SYBILA_BIND_OP(t, gemm, gemm_bf16_small_m_strided,      cdna);
    SYBILA_BIND_OP(t, gemm, gemm_mxfp8_small_m,             cdna);
    SYBILA_BIND_OP(t, gemm, dequant_mxfp8_to_bf16,          cdna);
    SYBILA_BIND_OP(t, gemm, prepack_mxfp8_nt1,              cdna);
    SYBILA_BIND_OP(t, gemm, lm_head_greedy_argmax_f32,      cdna);
    SYBILA_BIND_OP(t, gemm, lm_head_logits_f32,             cdna);
    SYBILA_BIND_OP(t, gemm, lm_head_mxfp8_greedy_argmax_f32, cdna);
    SYBILA_BIND_OP(t, gemm, lm_head_mxfp8_logits_f32,       cdna);

    // Partial domain: norm (all except transpose_groups_bf16, which is already optimal in generic/)
    SYBILA_BIND_OP(t, norm, rmsnorm_bf16,                   cdna);
    SYBILA_BIND_OP(t, norm, gemma_rmsnorm_bf16,             cdna);
    SYBILA_BIND_OP(t, norm, layernorm_bf16,                 cdna);
    SYBILA_BIND_OP(t, norm, residual_add_rmsnorm_bf16,      cdna);
    SYBILA_BIND_OP(t, norm, clamped_relu2_bf16,             cdna);
    SYBILA_BIND_OP(t, norm, swiglu_bf16,                    cdna);
    SYBILA_BIND_OP(t, norm, embed_init_wide_3x,             cdna);
    SYBILA_BIND_OP(t, norm, embed_widen_4x_norm,            cdna);
    SYBILA_BIND_OP(t, norm, vocab_parallel_embed_bf16,      cdna);
    SYBILA_BIND_OP(t, norm, wide_read_rmsnorm,              cdna);
    SYBILA_BIND_OP(t, norm, wide_dual_read_rmsnorm,         cdna);
    SYBILA_BIND_OP(t, norm, wide_write,                     cdna);
    SYBILA_BIND_OP(t, norm, mtp_input_shard_norm,           cdna);
    SYBILA_BIND_OP(t, norm, hc_mix_down_inj,                cdna);
    SYBILA_BIND_OP(t, norm, hc_mix_up_reduce,               cdna);
    SYBILA_BIND_OP(t, norm, hc_mix_down_inj_post_gemm,      cdna);
    SYBILA_BIND_OP(t, norm, hc_inj_4row_bf16,               cdna);
    SYBILA_BIND_OP(t, norm, hc_mix_up_reduce_post_gemm,     cdna);
    SYBILA_BIND_OP(t, norm, qwen4_mtp_input_fuse,           cdna);
    SYBILA_BIND_OP(t, norm, qwen4_mtp_pre_fc_norms,         cdna);
    SYBILA_BIND_OP(t, norm, qwen4_mtp_broadcast_add_norm,   cdna);
    SYBILA_BIND_OP(t, norm, mhc_broadcast_and_rmsnorm,      cdna);
    SYBILA_BIND_OP(t, norm, mhc_prenorm_sinkhorn,           cdna);
    SYBILA_BIND_OP(t, norm, mhc_post_only_bf16,             cdna);
    SYBILA_BIND_OP(t, norm, mhc_aux_mean_store_bf16,        cdna);
    SYBILA_BIND_OP(t, norm, std_geglu_bf16,                 cdna);
#else
    (void)t;
#endif
}

} // namespace sybila::kernels

extern "C" void sybila_plugin_register_cdna(sybila::kernels::OpTable* t) noexcept {
    if (t != nullptr) sybila::kernels::register_cdna_ops(*t);
}
