#include "kernels/api/kernel_ops.hpp"

// ============================================================================
// Tier 1: Common Proto-CDNA Wave64 + MFMA Baseline
// Runs natively across MI250 (gfx90a), MI300X/325X (gfx942), MI350X/355X
// (gfx950), and future CDNA5+ GPUs with zero chip-specific porting!
// ============================================================================

namespace sybila::kernels {

void register_cdna_ops(OpTable& t) noexcept {
#ifdef SYBILA_ENABLE_ARCH_CDNA
    t.xgmi_barrier = &cdna::sybila_xgmi_barrier;
    t.xgmi_allreduce = &cdna::sybila_xgmi_allreduce;
    t.xgmi_allgather = &cdna::sybila_xgmi_allgather;
    t.xgmi_argmax_reduce = &cdna::sybila_xgmi_argmax_reduce;
    t.uva_p2p_copy_bf16 = &cdna::sybila_uva_p2p_copy_bf16;
    t.xgmi_ar_wide_write_read_norm = &cdna::sybila_xgmi_ar_wide_write_read_norm;
    t.xgmi_ar_hc_combine_norm = &cdna::sybila_xgmi_ar_hc_combine_norm;
    t.xgmi_ar_mhc_combine_norm = &cdna::sybila_xgmi_ar_mhc_combine_norm;
    t.gemm_bf16_small_m = &cdna::sybila_gemm_bf16_small_m;
    t.gemm_bf16_small_m_strided = &cdna::sybila_gemm_bf16_small_m_strided;
    t.gemm_mxfp8_small_m = &cdna::sybila_gemm_mxfp8_small_m;
    t.dequant_mxfp8_to_bf16 = &cdna::sybila_dequant_mxfp8_to_bf16;
    t.prepack_mxfp8_nt1 = &cdna::sybila_prepack_mxfp8_nt1;
    t.lm_head_greedy_argmax_f32 = &cdna::sybila_lm_head_greedy_argmax_f32;
    t.lm_head_logits_f32 = &cdna::sybila_lm_head_logits_f32;
    t.lm_head_mxfp8_greedy_argmax_f32 = &cdna::sybila_lm_head_mxfp8_greedy_argmax_f32;
    t.lm_head_mxfp8_logits_f32 = &cdna::sybila_lm_head_mxfp8_logits_f32;
    t.moe_router_topk = &cdna::sybila_moe_router_topk;
    t.moe_router_topk10_down_fused = &cdna::sybila_moe_router_topk10_down_fused;
    t.moe_plan_groups = &cdna::sybila_moe_plan_groups;
    t.moe_mxfp4_w1 = &cdna::sybila_moe_mxfp4_w1;
    t.moe_mxfp4_w2_reduce = &cdna::sybila_moe_mxfp4_w2_reduce;
    t.moe_mxfp4_grouped_w1 = &cdna::sybila_moe_mxfp4_grouped_w1;
    t.moe_mxfp4_grouped_w2_reduce = &cdna::sybila_moe_mxfp4_grouped_w2_reduce;
    t.moe_fp8_g1_swiglu = &cdna::sybila_moe_fp8_g1_swiglu;
    t.moe_fp8_g2_reduce = &cdna::sybila_moe_fp8_g2_reduce;
    t.moe_fp8_grouped_g1_swiglu = &cdna::sybila_moe_fp8_grouped_g1_swiglu;
    t.moe_fp8_grouped_g2_reduce = &cdna::sybila_moe_fp8_grouped_g2_reduce;
    t.shared_expert_gate_mul = &cdna::sybila_shared_expert_gate_mul;
    t.shared_expert_fused_bf16 = &cdna::sybila_shared_expert_fused_bf16;
    t.rmsnorm_bf16 = &cdna::sybila_rmsnorm_bf16;
    t.gemma_rmsnorm_bf16 = &cdna::sybila_gemma_rmsnorm_bf16;
    t.layernorm_bf16 = &cdna::sybila_layernorm_bf16;
    t.residual_add_rmsnorm_bf16 = &cdna::sybila_residual_add_rmsnorm_bf16;
    t.clamped_relu2_bf16 = &cdna::sybila_clamped_relu2_bf16;
    t.swiglu_bf16 = &cdna::sybila_swiglu_bf16;
    t.embed_init_wide_3x = &cdna::sybila_embed_init_wide_3x;
    t.embed_widen_4x_norm = &cdna::sybila_embed_widen_4x_norm;
    t.vocab_parallel_embed_bf16 = &cdna::sybila_vocab_parallel_embed_bf16;
    t.wide_read_rmsnorm = &cdna::sybila_wide_read_rmsnorm;
    t.wide_dual_read_rmsnorm = &cdna::sybila_wide_dual_read_rmsnorm;
    t.wide_write = &cdna::sybila_wide_write;
    t.mtp_input_shard_norm = &cdna::sybila_mtp_input_shard_norm;
    t.hc_mix_down_inj = &cdna::sybila_hc_mix_down_inj;
    t.hc_mix_up_reduce = &cdna::sybila_hc_mix_up_reduce;
    t.hc_mix_down_inj_post_gemm = &cdna::sybila_hc_mix_down_inj_post_gemm;
    t.hc_inj_4row_bf16 = &cdna::sybila_hc_inj_4row_bf16;
    t.hc_mix_up_reduce_post_gemm = &cdna::sybila_hc_mix_up_reduce_post_gemm;
    t.qwen4_mtp_input_fuse = &cdna::sybila_qwen4_mtp_input_fuse;
    t.qwen4_mtp_pre_fc_norms = &cdna::sybila_qwen4_mtp_pre_fc_norms;
    t.qwen4_mtp_broadcast_add_norm = &cdna::sybila_qwen4_mtp_broadcast_add_norm;
    t.mhc_broadcast_and_rmsnorm = &cdna::sybila_mhc_broadcast_and_rmsnorm;
    t.mhc_prenorm_sinkhorn = &cdna::sybila_mhc_prenorm_sinkhorn;
    t.mhc_post_only_bf16 = &cdna::sybila_mhc_post_only_bf16;
    t.mhc_aux_mean_store_bf16 = &cdna::sybila_mhc_aux_mean_store_bf16;
    t.gather_selected_rows_bf16 = &cdna::sybila_gather_selected_rows_bf16;
    t.gather_logits_f32 = &cdna::sybila_gather_logits_f32;
    t.apply_penalties_and_filter_probs = &cdna::sybila_apply_penalties_and_filter_probs;
    t.sample_and_record_tokens = &cdna::sybila_sample_and_record_tokens;
    t.mtp_speculative_verify_rank0 = &cdna::sybila_mtp_speculative_verify_rank0;
    t.mtp_verify_and_commit = &cdna::sybila_mtp_verify_and_commit;
    t.mtp_commit_from_decisions = &cdna::sybila_mtp_commit_from_decisions;
    t.mtp_select_extend_seed = &cdna::sybila_mtp_select_extend_seed;
    t.mtp_select_extend_seed_from_step_preds = &cdna::sybila_mtp_select_extend_seed_from_step_preds;
    t.mtp_advance_draft_step = &cdna::sybila_mtp_advance_draft_step;
    t.prepare_next_step_and_publish = &cdna::sybila_prepare_next_step_and_publish;
    t.advance_rng_steps = &cdna::sybila_advance_rng_steps;
    t.penalty_commit_sampled = &cdna::sybila_penalty_commit_sampled;
    t.gdp_fused_conv_householder = &cdna::sybila_gdp_fused_conv_householder;
    t.gdp_chunkwise_scratch_bytes = &cdna::sybila_gdp_chunkwise_scratch_bytes;
    t.gdp_chunkwise_prefill = &cdna::sybila_gdp_chunkwise_prefill;
    t.gdp_gated_rmsnorm_silu = &cdna::sybila_gdp_gated_rmsnorm_silu;
    t.gdp_gated_rmsnorm_oproj_fused = &cdna::sybila_gdp_gated_rmsnorm_oproj_fused;
    t.dsa_kv_insert = &cdna::sybila_dsa_kv_insert;
    t.dsa_indexer_k_insert = &cdna::sybila_dsa_indexer_k_insert;
    t.dsa_indexer_select_topk = &cdna::sybila_dsa_indexer_select_topk;
    t.dsa_paged_mqa_decode = &cdna::sybila_dsa_paged_mqa_decode;
    t.dsa_paged_mqa_prefill = &cdna::sybila_dsa_paged_mqa_prefill;
    t.gdn_fused_conv_delta = &cdna::sybila_gdn_fused_conv_delta;
    t.gdn_chunkwise_scratch_bytes = &cdna::sybila_gdn_chunkwise_scratch_bytes;
    t.gdn_chunkwise_prefill = &cdna::sybila_gdn_chunkwise_prefill;
    t.gdn_gated_rmsnorm_sigmoid = &cdna::sybila_gdn_gated_rmsnorm_sigmoid;
    t.qsa_qkv_norm_rope_kv_insert = &cdna::sybila_qsa_qkv_norm_rope_kv_insert;
    t.qsa_paged_gqa_gated = &cdna::sybila_qsa_paged_gqa_gated;
    t.qsa_paged_gqa_prefill_gated = &cdna::sybila_qsa_paged_gqa_prefill_gated;
    t.qsa_paged_update = &cdna::sybila_qsa_paged_update;
    t.qsa_paged_select_decode = &cdna::sybila_qsa_paged_select_decode;
    t.qsa_prepare_q_norm_bf16 = &cdna::sybila_qsa_prepare_q_norm_bf16;
    t.qsa_gather_k_tile_bf16 = &cdna::sybila_qsa_gather_k_tile_bf16;
    t.qsa_reduce_merge_topk512 = &cdna::sybila_qsa_reduce_merge_topk512;
    t.ple_hash_and_gather = &cdna::sybila_ple_hash_and_gather;
    t.ple_gate_conv_add_norm = &cdna::sybila_ple_gate_conv_add_norm;
    t.mla_compressor_r2_pool_kv_insert = &cdna::sybila_mla_compressor_r2_pool_kv_insert;
    t.mla_l20_comp_norm_kv_insert = &cdna::sybila_mla_l20_comp_norm_kv_insert;
    t.mla_idx_q_rope_quant = &cdna::sybila_mla_idx_q_rope_quant;
    t.mla_idx_wk_norm_rope_store = &cdna::sybila_mla_idx_wk_norm_rope_store;
    t.mla_decode_indexer_logits = &cdna::sybila_mla_decode_indexer_logits;
    t.mla_topk_512_decode_and_pack = &cdna::sybila_mla_topk_512_decode_and_pack;
    t.mla_topk_512_prefill = &cdna::sybila_mla_topk_512_prefill;
    t.mla_candidate_blocks_2048 = &cdna::sybila_mla_candidate_blocks_2048;
    t.mla_dense_topk_pack = &cdna::sybila_mla_dense_topk_pack;
    t.mla_sparse_attn_decode = &cdna::sybila_mla_sparse_attn_decode;
    t.mla_qrope_swa_insert = &cdna::sybila_mla_qrope_swa_insert;
    t.mla_qrope_swa_insert_nh = &cdna::sybila_mla_qrope_swa_insert_nh;
    t.mla_swa_ring_meta = &cdna::sybila_mla_swa_ring_meta;
    t.mla_swa_ring_copy = &cdna::sybila_mla_swa_ring_copy;
    t.mla_gather_batch_bt = &cdna::sybila_mla_gather_batch_bt;
    t.dspark_prepare_inputs = &cdna::sybila_dspark_prepare_inputs;
    t.dspark_markov_step = &cdna::sybila_dspark_markov_step;
    t.engram_gate_local = &cdna::sybila_engram_gate_local;
    t.engram_gate_finish = &cdna::sybila_engram_gate_finish;
#else
    (void)t;
#endif
}

} // namespace sybila::kernels
