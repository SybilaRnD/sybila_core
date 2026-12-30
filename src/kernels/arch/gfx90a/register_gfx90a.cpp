#include "kernels/api/kernel_ops.hpp"

namespace sybila::kernels {

void register_gfx90a_ops(OpTable& t) noexcept {
#ifdef SYBILA_ENABLE_ARCH_GFX90A
    t.xgmi_barrier = &gfx90a::sybila_xgmi_barrier;
    t.xgmi_allreduce = &gfx90a::sybila_xgmi_allreduce;
    t.xgmi_allgather = &gfx90a::sybila_xgmi_allgather;
    t.xgmi_argmax_reduce = &gfx90a::sybila_xgmi_argmax_reduce;
    t.uva_p2p_copy_bf16 = &gfx90a::sybila_uva_p2p_copy_bf16;
    t.xgmi_ar_wide_write_read_norm = &gfx90a::sybila_xgmi_ar_wide_write_read_norm;
    t.xgmi_ar_hc_combine_norm = &gfx90a::sybila_xgmi_ar_hc_combine_norm;
    t.xgmi_ar_mhc_combine_norm = &gfx90a::sybila_xgmi_ar_mhc_combine_norm;
    t.gemm_bf16_small_m = &gfx90a::sybila_gemm_bf16_small_m;
    t.gemm_bf16_small_m_strided = &gfx90a::sybila_gemm_bf16_small_m_strided;
    t.gemm_mxfp8_small_m = &gfx90a::sybila_gemm_mxfp8_small_m;
    t.dequant_mxfp8_to_bf16 = &gfx90a::sybila_dequant_mxfp8_to_bf16;
    t.prepack_mxfp8_nt1 = &gfx90a::sybila_prepack_mxfp8_nt1;
    t.lm_head_greedy_argmax_f32 = &gfx90a::sybila_lm_head_greedy_argmax_f32;
    t.lm_head_logits_f32 = &gfx90a::sybila_lm_head_logits_f32;
    t.lm_head_mxfp8_greedy_argmax_f32 = &gfx90a::sybila_lm_head_mxfp8_greedy_argmax_f32;
    t.lm_head_mxfp8_logits_f32 = &gfx90a::sybila_lm_head_mxfp8_logits_f32;
    t.moe_router_topk = &gfx90a::sybila_moe_router_topk;
    t.moe_router_topk10_down_fused = &gfx90a::sybila_moe_router_topk10_down_fused;
    t.moe_plan_groups = &gfx90a::sybila_moe_plan_groups;
    t.moe_mxfp4_w1 = &gfx90a::sybila_moe_mxfp4_w1;
    t.moe_mxfp4_w2_reduce = &gfx90a::sybila_moe_mxfp4_w2_reduce;
    t.moe_mxfp4_grouped_w1 = &gfx90a::sybila_moe_mxfp4_grouped_w1;
    t.moe_mxfp4_grouped_w2_reduce = &gfx90a::sybila_moe_mxfp4_grouped_w2_reduce;
    t.moe_fp8_g1_swiglu = &gfx90a::sybila_moe_fp8_g1_swiglu;
    t.moe_fp8_g2_reduce = &gfx90a::sybila_moe_fp8_g2_reduce;
    t.moe_fp8_grouped_g1_swiglu = &gfx90a::sybila_moe_fp8_grouped_g1_swiglu;
    t.moe_fp8_grouped_g2_reduce = &gfx90a::sybila_moe_fp8_grouped_g2_reduce;
    t.shared_expert_gate_mul = &gfx90a::sybila_shared_expert_gate_mul;
    t.shared_expert_fused_bf16 = &gfx90a::sybila_shared_expert_fused_bf16;
    t.rmsnorm_bf16 = &gfx90a::sybila_rmsnorm_bf16;
    t.gemma_rmsnorm_bf16 = &gfx90a::sybila_gemma_rmsnorm_bf16;
    t.layernorm_bf16 = &gfx90a::sybila_layernorm_bf16;
    t.residual_add_rmsnorm_bf16 = &gfx90a::sybila_residual_add_rmsnorm_bf16;
    t.clamped_relu2_bf16 = &gfx90a::sybila_clamped_relu2_bf16;
    t.swiglu_bf16 = &gfx90a::sybila_swiglu_bf16;
    t.embed_init_wide_3x = &gfx90a::sybila_embed_init_wide_3x;
    t.embed_widen_4x_norm = &gfx90a::sybila_embed_widen_4x_norm;
    t.vocab_parallel_embed_bf16 = &gfx90a::sybila_vocab_parallel_embed_bf16;
    t.wide_read_rmsnorm = &gfx90a::sybila_wide_read_rmsnorm;
    t.wide_dual_read_rmsnorm = &gfx90a::sybila_wide_dual_read_rmsnorm;
    t.wide_write = &gfx90a::sybila_wide_write;
    t.mtp_input_shard_norm = &gfx90a::sybila_mtp_input_shard_norm;
    t.hc_mix_down_inj = &gfx90a::sybila_hc_mix_down_inj;
    t.hc_mix_up_reduce = &gfx90a::sybila_hc_mix_up_reduce;
    t.hc_mix_down_inj_post_gemm = &gfx90a::sybila_hc_mix_down_inj_post_gemm;
    t.hc_inj_4row_bf16 = &gfx90a::sybila_hc_inj_4row_bf16;
    t.hc_mix_up_reduce_post_gemm = &gfx90a::sybila_hc_mix_up_reduce_post_gemm;
    t.qwen4_mtp_input_fuse = &gfx90a::sybila_qwen4_mtp_input_fuse;
    t.qwen4_mtp_pre_fc_norms = &gfx90a::sybila_qwen4_mtp_pre_fc_norms;
    t.qwen4_mtp_broadcast_add_norm = &gfx90a::sybila_qwen4_mtp_broadcast_add_norm;
    t.mhc_broadcast_and_rmsnorm = &gfx90a::sybila_mhc_broadcast_and_rmsnorm;
    t.mhc_prenorm_sinkhorn = &gfx90a::sybila_mhc_prenorm_sinkhorn;
    t.mhc_post_only_bf16 = &gfx90a::sybila_mhc_post_only_bf16;
    t.mhc_aux_mean_store_bf16 = &gfx90a::sybila_mhc_aux_mean_store_bf16;
    t.gather_selected_rows_bf16 = &gfx90a::sybila_gather_selected_rows_bf16;
    t.gather_logits_f32 = &gfx90a::sybila_gather_logits_f32;
    t.apply_penalties_and_filter_probs = &gfx90a::sybila_apply_penalties_and_filter_probs;
    t.sample_and_record_tokens = &gfx90a::sybila_sample_and_record_tokens;
    t.mtp_speculative_verify_rank0 = &gfx90a::sybila_mtp_speculative_verify_rank0;
    t.mtp_verify_and_commit = &gfx90a::sybila_mtp_verify_and_commit;
    t.mtp_commit_from_decisions = &gfx90a::sybila_mtp_commit_from_decisions;
    t.mtp_select_extend_seed = &gfx90a::sybila_mtp_select_extend_seed;
    t.mtp_select_extend_seed_from_step_preds = &gfx90a::sybila_mtp_select_extend_seed_from_step_preds;
    t.mtp_advance_draft_step = &gfx90a::sybila_mtp_advance_draft_step;
    t.prepare_next_step_and_publish = &gfx90a::sybila_prepare_next_step_and_publish;
    t.advance_rng_steps = &gfx90a::sybila_advance_rng_steps;
    t.penalty_commit_sampled = &gfx90a::sybila_penalty_commit_sampled;
    t.gdp_fused_conv_householder = &gfx90a::sybila_gdp_fused_conv_householder;
    t.gdp_chunkwise_scratch_bytes = &gfx90a::sybila_gdp_chunkwise_scratch_bytes;
    t.gdp_chunkwise_prefill = &gfx90a::sybila_gdp_chunkwise_prefill;
    t.gdp_gated_rmsnorm_silu = &gfx90a::sybila_gdp_gated_rmsnorm_silu;
    t.gdp_gated_rmsnorm_oproj_fused = &gfx90a::sybila_gdp_gated_rmsnorm_oproj_fused;
    t.dsa_kv_insert = &gfx90a::sybila_dsa_kv_insert;
    t.dsa_indexer_k_insert = &gfx90a::sybila_dsa_indexer_k_insert;
    t.dsa_indexer_select_topk = &gfx90a::sybila_dsa_indexer_select_topk;
    t.dsa_paged_mqa_decode = &gfx90a::sybila_dsa_paged_mqa_decode;
    t.dsa_paged_mqa_prefill = &gfx90a::sybila_dsa_paged_mqa_prefill;
    t.gdn_fused_conv_delta = &gfx90a::sybila_gdn_fused_conv_delta;
    t.gdn_chunkwise_scratch_bytes = &gfx90a::sybila_gdn_chunkwise_scratch_bytes;
    t.gdn_chunkwise_prefill = &gfx90a::sybila_gdn_chunkwise_prefill;
    t.gdn_gated_rmsnorm_sigmoid = &gfx90a::sybila_gdn_gated_rmsnorm_sigmoid;
    t.qsa_qkv_norm_rope_kv_insert = &gfx90a::sybila_qsa_qkv_norm_rope_kv_insert;
    t.qsa_paged_gqa_gated = &gfx90a::sybila_qsa_paged_gqa_gated;
    t.qsa_paged_gqa_prefill_gated = &gfx90a::sybila_qsa_paged_gqa_prefill_gated;
    t.qsa_paged_update = &gfx90a::sybila_qsa_paged_update;
    t.qsa_paged_select_decode = &gfx90a::sybila_qsa_paged_select_decode;
    t.qsa_prepare_q_norm_bf16 = &gfx90a::sybila_qsa_prepare_q_norm_bf16;
    t.qsa_gather_k_tile_bf16 = &gfx90a::sybila_qsa_gather_k_tile_bf16;
    t.qsa_reduce_merge_topk512 = &gfx90a::sybila_qsa_reduce_merge_topk512;
    t.ple_hash_and_gather = &gfx90a::sybila_ple_hash_and_gather;
    t.ple_gate_conv_add_norm = &gfx90a::sybila_ple_gate_conv_add_norm;
    t.mla_compressor_r2_pool_kv_insert = &gfx90a::sybila_mla_compressor_r2_pool_kv_insert;
    t.mla_l20_comp_norm_kv_insert = &gfx90a::sybila_mla_l20_comp_norm_kv_insert;
    t.mla_idx_q_rope_quant = &gfx90a::sybila_mla_idx_q_rope_quant;
    t.mla_idx_wk_norm_rope_store = &gfx90a::sybila_mla_idx_wk_norm_rope_store;
    t.mla_decode_indexer_logits = &gfx90a::sybila_mla_decode_indexer_logits;
    t.mla_topk_512_decode_and_pack = &gfx90a::sybila_mla_topk_512_decode_and_pack;
    t.mla_topk_512_prefill = &gfx90a::sybila_mla_topk_512_prefill;
    t.mla_candidate_blocks_2048 = &gfx90a::sybila_mla_candidate_blocks_2048;
    t.mla_dense_topk_pack = &gfx90a::sybila_mla_dense_topk_pack;
    t.mla_sparse_attn_decode = &gfx90a::sybila_mla_sparse_attn_decode;
    t.mla_qrope_swa_insert = &gfx90a::sybila_mla_qrope_swa_insert;
    t.engram_gate_local = &gfx90a::sybila_engram_gate_local;
    t.engram_gate_finish = &gfx90a::sybila_engram_gate_finish;
#else
    (void)t;
#endif
}

} // namespace sybila::kernels
