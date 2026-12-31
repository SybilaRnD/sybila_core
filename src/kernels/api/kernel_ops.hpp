#pragma once

// ============================================================================
// sybila_core: 3-Tier Runtime Kernel Dispatch Table (OpTable)
//
//   Tier 0: generic/  (100% portable pure HIP, Wave32+64, any GPU)
//   Tier 1: arch/cdna (proto-CDNA Wave64+MFMA baseline for ALL CDNA2/3/4/5+)
//   Tier 2: arch/{gfx90a,gfx942,gfx950,rdna} (chip-specific overrides)
// ============================================================================

#include "sybila/ops.h"
#include "kernels/api/arch_detect.hpp"

#include <string_view>

namespace sybila::kernels {

template <typename Sig>
struct CppFnPtr;

template <typename R, typename... Args>
struct CppFnPtr<R(Args...)> {
    using type = R (*)(Args...);
};

template <typename Sig>
using CppFnPtrT = typename CppFnPtr<Sig>::type;

struct OpTable {
    CppFnPtrT<decltype(::sybila_xgmi_barrier)> xgmi_barrier = nullptr;
    CppFnPtrT<decltype(::sybila_xgmi_allreduce)> xgmi_allreduce = nullptr;
    CppFnPtrT<decltype(::sybila_xgmi_allgather)> xgmi_allgather = nullptr;
    CppFnPtrT<decltype(::sybila_xgmi_argmax_reduce)> xgmi_argmax_reduce = nullptr;
    CppFnPtrT<decltype(::sybila_uva_p2p_copy_bf16)> uva_p2p_copy_bf16 = nullptr;
    CppFnPtrT<decltype(::sybila_xgmi_ar_wide_write_read_norm)> xgmi_ar_wide_write_read_norm = nullptr;
    CppFnPtrT<decltype(::sybila_xgmi_ar_hc_combine_norm)> xgmi_ar_hc_combine_norm = nullptr;
    CppFnPtrT<decltype(::sybila_xgmi_ar_mhc_combine_norm)> xgmi_ar_mhc_combine_norm = nullptr;
    CppFnPtrT<decltype(::sybila_gemm_bf16_small_m)> gemm_bf16_small_m = nullptr;
    CppFnPtrT<decltype(::sybila_gemm_bf16_small_m_strided)> gemm_bf16_small_m_strided = nullptr;
    CppFnPtrT<decltype(::sybila_gemm_mxfp8_small_m)> gemm_mxfp8_small_m = nullptr;
    CppFnPtrT<decltype(::sybila_dequant_mxfp8_to_bf16)> dequant_mxfp8_to_bf16 = nullptr;
    CppFnPtrT<decltype(::sybila_prepack_mxfp8_nt1)> prepack_mxfp8_nt1 = nullptr;
    CppFnPtrT<decltype(::sybila_prepack_mxfp8_nt2)> prepack_mxfp8_nt2 = nullptr;
    CppFnPtrT<decltype(::sybila_dequant_mxfp8_packed_to_bf16)> dequant_mxfp8_packed_to_bf16 = nullptr;
    CppFnPtrT<decltype(::sybila_gemm_mxfp8_packed_medm)> gemm_mxfp8_packed_medm = nullptr;
    CppFnPtrT<decltype(::sybila_prepack_mxfp4_unified)> prepack_mxfp4_unified = nullptr;
    CppFnPtrT<decltype(::sybila_prepack_bf16_p16)> prepack_bf16_p16 = nullptr;
    CppFnPtrT<decltype(::sybila_dsv41_router_topk_plan)> dsv41_router_topk_plan = nullptr;
    CppFnPtrT<decltype(::sybila_dsv41_reduce_splitk_wqa_qkv_norm_swa)> dsv41_reduce_splitk_wqa_qkv_norm_swa = nullptr;
    CppFnPtrT<decltype(::sybila_dsv41_reduce_splitk_dspark_ctx_kv_3layer)> dsv41_reduce_splitk_dspark_ctx_kv_3layer = nullptr;
    CppFnPtrT<decltype(::sybila_lm_head_greedy_argmax_f32)> lm_head_greedy_argmax_f32 = nullptr;
    CppFnPtrT<decltype(::sybila_lm_head_logits_f32)> lm_head_logits_f32 = nullptr;
    CppFnPtrT<decltype(::sybila_lm_head_mxfp8_greedy_argmax_f32)> lm_head_mxfp8_greedy_argmax_f32 = nullptr;
    CppFnPtrT<decltype(::sybila_lm_head_mxfp8_logits_f32)> lm_head_mxfp8_logits_f32 = nullptr;
    CppFnPtrT<decltype(::sybila_moe_router_topk)> moe_router_topk = nullptr;
    CppFnPtrT<decltype(::sybila_moe_router_topk10_down_fused)> moe_router_topk10_down_fused = nullptr;
    CppFnPtrT<decltype(::sybila_moe_plan_groups)> moe_plan_groups = nullptr;
    CppFnPtrT<decltype(::sybila_moe_mxfp4_w1)> moe_mxfp4_w1 = nullptr;
    CppFnPtrT<decltype(::sybila_moe_mxfp4_w2_reduce)> moe_mxfp4_w2_reduce = nullptr;
    CppFnPtrT<decltype(::sybila_moe_mxfp4_grouped_w1)> moe_mxfp4_grouped_w1 = nullptr;
    CppFnPtrT<decltype(::sybila_moe_mxfp4_grouped_w2_reduce)> moe_mxfp4_grouped_w2_reduce = nullptr;
    CppFnPtrT<decltype(::sybila_moe_fp8_g1_swiglu)> moe_fp8_g1_swiglu = nullptr;
    CppFnPtrT<decltype(::sybila_moe_fp8_g2_reduce)> moe_fp8_g2_reduce = nullptr;
    CppFnPtrT<decltype(::sybila_moe_fp8_grouped_g1_swiglu)> moe_fp8_grouped_g1_swiglu = nullptr;
    CppFnPtrT<decltype(::sybila_moe_fp8_grouped_g2_reduce)> moe_fp8_grouped_g2_reduce = nullptr;
    CppFnPtrT<decltype(::sybila_shared_expert_gate_mul)> shared_expert_gate_mul = nullptr;
    CppFnPtrT<decltype(::sybila_shared_expert_fused_bf16)> shared_expert_fused_bf16 = nullptr;
    CppFnPtrT<decltype(::sybila_rmsnorm_bf16)> rmsnorm_bf16 = nullptr;
    CppFnPtrT<decltype(::sybila_gemma_rmsnorm_bf16)> gemma_rmsnorm_bf16 = nullptr;
    CppFnPtrT<decltype(::sybila_layernorm_bf16)> layernorm_bf16 = nullptr;
    CppFnPtrT<decltype(::sybila_residual_add_rmsnorm_bf16)> residual_add_rmsnorm_bf16 = nullptr;
    CppFnPtrT<decltype(::sybila_clamped_relu2_bf16)> clamped_relu2_bf16 = nullptr;
    CppFnPtrT<decltype(::sybila_swiglu_bf16)> swiglu_bf16 = nullptr;
    CppFnPtrT<decltype(::sybila_embed_init_wide_3x)> embed_init_wide_3x = nullptr;
    CppFnPtrT<decltype(::sybila_embed_widen_4x_norm)> embed_widen_4x_norm = nullptr;
    CppFnPtrT<decltype(::sybila_vocab_parallel_embed_bf16)> vocab_parallel_embed_bf16 = nullptr;
    CppFnPtrT<decltype(::sybila_wide_read_rmsnorm)> wide_read_rmsnorm = nullptr;
    CppFnPtrT<decltype(::sybila_wide_dual_read_rmsnorm)> wide_dual_read_rmsnorm = nullptr;
    CppFnPtrT<decltype(::sybila_wide_write)> wide_write = nullptr;
    CppFnPtrT<decltype(::sybila_mtp_input_shard_norm)> mtp_input_shard_norm = nullptr;
    CppFnPtrT<decltype(::sybila_hc_mix_down_inj)> hc_mix_down_inj = nullptr;
    CppFnPtrT<decltype(::sybila_hc_mix_up_reduce)> hc_mix_up_reduce = nullptr;
    CppFnPtrT<decltype(::sybila_hc_mix_down_inj_post_gemm)> hc_mix_down_inj_post_gemm = nullptr;
    CppFnPtrT<decltype(::sybila_hc_inj_4row_bf16)> hc_inj_4row_bf16 = nullptr;
    CppFnPtrT<decltype(::sybila_hc_mix_up_reduce_post_gemm)> hc_mix_up_reduce_post_gemm = nullptr;
    CppFnPtrT<decltype(::sybila_qwen4_mtp_input_fuse)> qwen4_mtp_input_fuse = nullptr;
    CppFnPtrT<decltype(::sybila_qwen4_mtp_pre_fc_norms)> qwen4_mtp_pre_fc_norms = nullptr;
    CppFnPtrT<decltype(::sybila_qwen4_mtp_broadcast_add_norm)> qwen4_mtp_broadcast_add_norm = nullptr;
    CppFnPtrT<decltype(::sybila_mhc_broadcast_and_rmsnorm)> mhc_broadcast_and_rmsnorm = nullptr;
    CppFnPtrT<decltype(::sybila_mhc_prenorm_sinkhorn)> mhc_prenorm_sinkhorn = nullptr;
    CppFnPtrT<decltype(::sybila_mhc_post_only_bf16)> mhc_post_only_bf16 = nullptr;
    CppFnPtrT<decltype(::sybila_mhc_aux_mean_store_bf16)> mhc_aux_mean_store_bf16 = nullptr;
    CppFnPtrT<decltype(::sybila_transpose_groups_bf16)> transpose_groups_bf16 = nullptr;
    CppFnPtrT<decltype(::sybila_gather_selected_rows_bf16)> gather_selected_rows_bf16 = nullptr;
    CppFnPtrT<decltype(::sybila_gather_logits_f32)> gather_logits_f32 = nullptr;
    CppFnPtrT<decltype(::sybila_apply_penalties_and_filter_probs)> apply_penalties_and_filter_probs = nullptr;
    CppFnPtrT<decltype(::sybila_sample_and_record_tokens)> sample_and_record_tokens = nullptr;
    CppFnPtrT<decltype(::sybila_mtp_speculative_verify_rank0)> mtp_speculative_verify_rank0 = nullptr;
    CppFnPtrT<decltype(::sybila_mtp_verify_and_commit)> mtp_verify_and_commit = nullptr;
    CppFnPtrT<decltype(::sybila_mtp_commit_from_decisions)> mtp_commit_from_decisions = nullptr;
    CppFnPtrT<decltype(::sybila_mtp_select_extend_seed)> mtp_select_extend_seed = nullptr;
    CppFnPtrT<decltype(::sybila_mtp_select_extend_seed_from_step_preds)> mtp_select_extend_seed_from_step_preds = nullptr;
    CppFnPtrT<decltype(::sybila_mtp_advance_draft_step)> mtp_advance_draft_step = nullptr;
    CppFnPtrT<decltype(::sybila_prepare_next_step_and_publish)> prepare_next_step_and_publish = nullptr;
    CppFnPtrT<decltype(::sybila_advance_rng_steps)> advance_rng_steps = nullptr;
    CppFnPtrT<decltype(::sybila_penalty_commit_sampled)> penalty_commit_sampled = nullptr;
    CppFnPtrT<decltype(::sybila_gdp_fused_conv_householder)> gdp_fused_conv_householder = nullptr;
    CppFnPtrT<decltype(::sybila_gdp_chunkwise_scratch_bytes)> gdp_chunkwise_scratch_bytes = nullptr;
    CppFnPtrT<decltype(::sybila_gdp_chunkwise_prefill)> gdp_chunkwise_prefill = nullptr;
    CppFnPtrT<decltype(::sybila_gdp_gated_rmsnorm_silu)> gdp_gated_rmsnorm_silu = nullptr;
    CppFnPtrT<decltype(::sybila_gdp_gated_rmsnorm_oproj_fused)> gdp_gated_rmsnorm_oproj_fused = nullptr;
    CppFnPtrT<decltype(::sybila_dsa_kv_insert)> dsa_kv_insert = nullptr;
    CppFnPtrT<decltype(::sybila_dsa_indexer_k_insert)> dsa_indexer_k_insert = nullptr;
    CppFnPtrT<decltype(::sybila_dsa_indexer_select_topk)> dsa_indexer_select_topk = nullptr;
    CppFnPtrT<decltype(::sybila_dsa_paged_mqa_decode)> dsa_paged_mqa_decode = nullptr;
    CppFnPtrT<decltype(::sybila_dsa_paged_mqa_prefill)> dsa_paged_mqa_prefill = nullptr;
    CppFnPtrT<decltype(::sybila_gdn_fused_conv_delta)> gdn_fused_conv_delta = nullptr;
    CppFnPtrT<decltype(::sybila_gdn_chunkwise_scratch_bytes)> gdn_chunkwise_scratch_bytes = nullptr;
    CppFnPtrT<decltype(::sybila_gdn_chunkwise_prefill)> gdn_chunkwise_prefill = nullptr;
    CppFnPtrT<decltype(::sybila_gdn_gated_rmsnorm_sigmoid)> gdn_gated_rmsnorm_sigmoid = nullptr;
    CppFnPtrT<decltype(::sybila_qsa_qkv_norm_rope_kv_insert)> qsa_qkv_norm_rope_kv_insert = nullptr;
    CppFnPtrT<decltype(::sybila_qsa_paged_gqa_gated)> qsa_paged_gqa_gated = nullptr;
    CppFnPtrT<decltype(::sybila_qsa_paged_gqa_prefill_gated)> qsa_paged_gqa_prefill_gated = nullptr;
    CppFnPtrT<decltype(::sybila_qsa_paged_update)> qsa_paged_update = nullptr;
    CppFnPtrT<decltype(::sybila_qsa_paged_select_decode)> qsa_paged_select_decode = nullptr;
    CppFnPtrT<decltype(::sybila_qsa_prepare_q_norm_bf16)> qsa_prepare_q_norm_bf16 = nullptr;
    CppFnPtrT<decltype(::sybila_qsa_gather_k_tile_bf16)> qsa_gather_k_tile_bf16 = nullptr;
    CppFnPtrT<decltype(::sybila_qsa_reduce_merge_topk512)> qsa_reduce_merge_topk512 = nullptr;
    CppFnPtrT<decltype(::sybila_ple_hash_and_gather)> ple_hash_and_gather = nullptr;
    CppFnPtrT<decltype(::sybila_ple_gate_conv_add_norm)> ple_gate_conv_add_norm = nullptr;
    CppFnPtrT<decltype(::sybila_mla_compressor_r2_pool_kv_insert)> mla_compressor_r2_pool_kv_insert = nullptr;
    CppFnPtrT<decltype(::sybila_mla_l20_comp_norm_kv_insert)> mla_l20_comp_norm_kv_insert = nullptr;
    CppFnPtrT<decltype(::sybila_mla_idx_q_rope_quant)> mla_idx_q_rope_quant = nullptr;
    CppFnPtrT<decltype(::sybila_mla_idx_wk_norm_rope_store)> mla_idx_wk_norm_rope_store = nullptr;
    CppFnPtrT<decltype(::sybila_mla_decode_indexer_logits)> mla_decode_indexer_logits = nullptr;
    CppFnPtrT<decltype(::sybila_mla_topk_512_decode_and_pack)> mla_topk_512_decode_and_pack = nullptr;
    CppFnPtrT<decltype(::sybila_mla_topk_512_prefill)> mla_topk_512_prefill = nullptr;
    CppFnPtrT<decltype(::sybila_mla_candidate_blocks_2048)> mla_candidate_blocks_2048 = nullptr;
    CppFnPtrT<decltype(::sybila_mla_dense_topk_pack)> mla_dense_topk_pack = nullptr;
    CppFnPtrT<decltype(::sybila_mla_sparse_attn_decode)> mla_sparse_attn_decode = nullptr;
    CppFnPtrT<decltype(::sybila_mla_qrope_swa_insert)> mla_qrope_swa_insert = nullptr;
    CppFnPtrT<decltype(::sybila_mla_qrope_swa_insert_nh)> mla_qrope_swa_insert_nh = nullptr;
    CppFnPtrT<decltype(::sybila_mla_swa_ring_meta)> mla_swa_ring_meta = nullptr;
    CppFnPtrT<decltype(::sybila_mla_swa_ring_copy)> mla_swa_ring_copy = nullptr;
    CppFnPtrT<decltype(::sybila_mla_gather_batch_bt)> mla_gather_batch_bt = nullptr;
    CppFnPtrT<decltype(::sybila_dspark_prepare_inputs)> dspark_prepare_inputs = nullptr;
    CppFnPtrT<decltype(::sybila_dspark_markov_step)> dspark_markov_step = nullptr;
    CppFnPtrT<decltype(::sybila_engram_gate_local)> engram_gate_local = nullptr;
    CppFnPtrT<decltype(::sybila_engram_gate_finish)> engram_gate_finish = nullptr;
    CppFnPtrT<decltype(::sybila_vision_rmsnorm_bf16)> vision_rmsnorm_bf16 = nullptr;
    CppFnPtrT<decltype(::sybila_vision_layernorm_bf16)> vision_layernorm_bf16 = nullptr;
    CppFnPtrT<decltype(::sybila_vision_patch_bias_pos_embed_bf16)> vision_patch_bias_pos_embed_bf16 = nullptr;
    CppFnPtrT<decltype(::sybila_vision_qkv_rope_split_bf16)> vision_qkv_rope_split_bf16 = nullptr;
    CppFnPtrT<decltype(::sybila_vision_sdpa_varlen_bf16)> vision_sdpa_varlen_bf16 = nullptr;
    CppFnPtrT<decltype(::sybila_vision_softmax_scale_f32_to_bf16)> vision_softmax_scale_f32_to_bf16 = nullptr;
    CppFnPtrT<decltype(::sybila_vision_bias_residual_bf16)> vision_bias_residual_bf16 = nullptr;
    CppFnPtrT<decltype(::sybila_vision_swiglu_bf16)> vision_swiglu_bf16 = nullptr;
    CppFnPtrT<decltype(::sybila_vision_bias_gelu_bf16)> vision_bias_gelu_bf16 = nullptr;
    CppFnPtrT<decltype(::sybila_vision_patch_merge_unfold_bf16)> vision_patch_merge_unfold_bf16 = nullptr;
    CppFnPtrT<decltype(::sybila_vision_aligner_unfold_3x3_bf16)> vision_aligner_unfold_3x3_bf16 = nullptr;
};

const OpTable& active_ops() noexcept;

int         set_kernel_backend(std::string_view backend_name) noexcept;
const char* active_backend_name() noexcept;
const char* detected_arch_name() noexcept;
ArchId      active_backend_arch() noexcept;
ArchId      detected_device_arch() noexcept;

// 3-tier registration hooks: generic -> cdna -> chip-specific
void register_generic_ops(OpTable& table) noexcept;
void register_cdna_ops(OpTable& table) noexcept;
void register_gfx90a_ops(OpTable& table) noexcept;
void register_gfx942_ops(OpTable& table) noexcept;
void register_gfx950_ops(OpTable& table) noexcept;
void register_rdna_ops(OpTable& table) noexcept;

// Tier 0: Portable Generic Pure-HIP Baseline (all 116 ops)
namespace generic {
void sybila_xgmi_barrier(const SybilaXgmiPeers* peers, hipStream_t stream);
void sybila_xgmi_allreduce(const SybilaXgmiPeers* peers, const void* partial_in, int32_t in_is_f32, const void* extra_bf16, int32_t extra_before_ar, void* out_bf16, int32_t num_tokens, int32_t dim, uint64_t* seq_counter_dev, hipStream_t stream);
void sybila_xgmi_allgather(const SybilaXgmiPeers* peers, const void* src_bf16, void* dst_bf16, int32_t num_tokens, int32_t cols_per_rank, int32_t gather_dim, uint64_t* seq_counter_dev, hipStream_t stream);
void sybila_xgmi_argmax_reduce(const SybilaXgmiPeers* peers, uint64_t* local_best_u64, int32_t* out_token_ids, int32_t num_tokens, uint64_t* seq_counter_dev, hipStream_t stream);
void sybila_uva_p2p_copy_bf16(const void* src_bf16, void* dst_peer_bf16, int64_t num_elems, hipStream_t stream);
void sybila_xgmi_ar_wide_write_read_norm(const SybilaXgmiPeers* peers, const void* partial_in, int32_t in_is_f32, const void* extra_update_bf16, int32_t extra_before_ar, const float* latent_partial_f32, const void* latent_norm_w_bf16, void* latent_norm_out_bf16, const void* streams_in_bf16, const void* write_logit_bf16, const void* retention_logit_bf16, void* streams_out_bf16, const void* next_read_logit1, const void* next_norm_w1, void* next_out1_bf16, const void* next_read_logit2, const void* next_norm_w2, void* next_out2_bf16, int32_t num_tokens, int32_t hidden_size, int32_t latent_dim, float max_forget, float eps, uint64_t* seq_counter_dev, hipStream_t stream);
void sybila_xgmi_ar_hc_combine_norm(const SybilaXgmiPeers* peers, const void* partial_in, int32_t in_is_f32, const void* shared_in_bf16, void* y_out_bf16, const void* h_in_bf16, const float* inj_w_f32, void* h_out_bf16, const void* next_hc_norm_w, void* h_norm_out_bf16, int32_t num_tokens, int32_t hidden_size, float eps, uint64_t* seq_counter_dev, hipStream_t stream);
void sybila_xgmi_ar_mhc_combine_norm(const SybilaXgmiPeers* peers, const void* partial_in, int32_t in_is_f32, const void* extra_in_bf16, const void* res_in_4h_bf16, const float* post_mix_f32, const float* comb_mix_f32, const float* pre_mix_f32, const void* norm_w_bf16, void* res_out_4h_bf16, void* out_normed_bf16, void* aux_staging_bf16, int32_t aux_slot, int32_t num_tokens, int32_t hidden_size, float eps, uint64_t* seq_counter_dev, hipStream_t stream);
void sybila_gemm_bf16_small_m(const void* A_bf16, const void* B_bf16, void* C_out, int32_t M, int32_t N, int32_t K, int32_t out_is_f32, int32_t nt_weights, hipStream_t stream);
void sybila_gemm_bf16_small_m_strided(const void* A_bf16, int32_t a_stride, int32_t a_col_offset, const void* B_bf16, void* C_out, int32_t M, int32_t N, int32_t K, int32_t out_is_f32, int32_t nt_weights, hipStream_t stream);
void sybila_gemm_mxfp8_small_m(const void* A_bf16, const uint8_t* W_fp8_u8, const uint8_t* W_scale_u8, void* C_out, int32_t M, int32_t N, int32_t K, int32_t out_is_f32, int32_t act_mode, float act_param, int32_t nt_weights, hipStream_t stream);
void sybila_dequant_mxfp8_to_bf16(const uint8_t* w_fp8, const uint8_t* scale_e8m0, void* out_bf16, int32_t N, int32_t K, int32_t scale_is_block2d, hipStream_t stream);
void sybila_prepack_mxfp8_nt1(const void* w_in, const void* s_in, void* w_out, void* s_out, int32_t N, int32_t K, hipStream_t stream);
void sybila_prepack_mxfp8_nt2(const void* w_in, const void* s_in, void* w_out, void* s_out, int32_t N, int32_t K, hipStream_t stream);
void sybila_dequant_mxfp8_packed_to_bf16(const void* w_packed, const void* s_packed, void* out_bf16, int32_t N, int32_t K, int32_t layout_nt, hipStream_t stream);
void sybila_gemm_mxfp8_packed_medm(const void* x_bf16, const void* w_packed, const void* s_packed, void* out_ptr, int32_t M, int32_t N, int32_t K, int32_t layout_nt, int32_t out_is_f32, hipStream_t stream);
void sybila_prepack_mxfp4_unified(const void* w_in, const void* s_in, void* w_out, void* s_out, int32_t E, int32_t N, int32_t K, hipStream_t stream);
void sybila_prepack_bf16_p16(const void* w_in, void* w_out, int32_t N, int32_t K, hipStream_t stream);
void sybila_dsv41_router_topk_plan(const float* router_partial_f32, const float* bias_f32, int32_t* topk_ids, float* topk_weights, int32_t* exp_ids, int32_t* grp_offs, int32_t* grp_cnts, int32_t* order, int32_t* exp_counts, int32_t* exp_offsets, int32_t T, int32_t E, int32_t topk, int32_t n_splits, int32_t tile_m, int32_t max_tiles, float routed_scale, hipStream_t stream);
void sybila_dsv41_reduce_splitk_wqa_qkv_norm_swa(const float* partial_f32, const void* q_norm_w, const void* kv_norm_w, void* q_out_bf16, void* kv_out_bf16, void* swa_cache, const int64_t* swa_slots, const int64_t* positions, const float* cos_sin, int32_t M, int32_t n_splits, int32_t block_size, int64_t blk_stride, int64_t cs_stride, float q_eps, float kv_eps, hipStream_t stream);
void sybila_dsv41_reduce_splitk_dspark_ctx_kv_3layer(const float* partial_f32, const void* kv_norm0, const void* kv_norm1, const void* kv_norm2, void* swa0, void* swa1, void* swa2, const int64_t* swa_slots, const int64_t* positions, const float* cos_sin, int32_t M, int32_t n_splits, int32_t block_size, int64_t blk_stride, int64_t cs_stride, float eps, hipStream_t stream);
void sybila_lm_head_greedy_argmax_f32(const void* x_bf16, const void* lm_head_bf16, uint64_t* row_best_u64, int32_t num_tokens, int32_t hidden_size, int32_t vocab_local, int32_t vocab_offset, hipStream_t stream);
void sybila_lm_head_logits_f32(const void* x_bf16, const void* lm_head_bf16, float* out_logits_f32, int32_t num_tokens, int32_t hidden_size, int32_t vocab_local, hipStream_t stream);
void sybila_lm_head_mxfp8_greedy_argmax_f32(const void* x_bf16, const uint8_t* lm_head_fp8_u8, const uint8_t* lm_head_scale_u8, uint64_t* row_best_u64, int32_t num_tokens, int32_t hidden_size, int32_t vocab_local, int32_t vocab_offset, hipStream_t stream);
void sybila_lm_head_mxfp8_logits_f32(const void* x_bf16, const uint8_t* lm_head_fp8_u8, const uint8_t* lm_head_scale_u8, float* out_logits_f32, int32_t num_tokens, int32_t hidden_size, int32_t vocab_local, hipStream_t stream);
void sybila_moe_router_topk(const void* x_bf16, const void* gate_w_bf16, const float* router_biases_f32, int32_t* topk_ids, float* topk_weights, int32_t num_tokens, int32_t hidden_size, int32_t num_experts, int32_t topk, int32_t score_mode, int32_t norm_topk_prob, float routed_scale, hipStream_t stream);
void sybila_moe_router_topk10_down_fused(const void* x_bf16, const void* gate_w_bf16, const void* down_w_bf16, const float* router_biases_f32, float* logits_scratch_f32, int32_t* topk_ids, float* topk_weights, void* x_latent_bf16, int32_t* done_cnt_i32, int32_t num_tokens, float routed_scale, hipStream_t stream);
void sybila_moe_plan_groups(const int32_t* topk_ids, int32_t num_tokens, int32_t topk, int32_t num_experts, int32_t* exp_counts, int32_t* exp_offsets, int32_t* sorted_slots, int32_t* tile_exp_id, int32_t* tile_start, int32_t* tile_count, int32_t* num_tiles_out, int32_t tile_m, hipStream_t stream);
void sybila_moe_mxfp4_w1(const void* x_bf16, const uint8_t* w1_u8, const uint8_t* s1_u8, const int32_t* topk_ids, void* inter_bf16, int32_t num_tokens, int32_t in_dim, int32_t inter_local, int32_t topk, int32_t act_mode, float act_param, hipStream_t stream);
void sybila_moe_mxfp4_w2_reduce(const void* inter_bf16, const uint8_t* w2_u8, const uint8_t* s2_u8, const int32_t* topk_ids, const float* topk_weights, float* out_f32, int32_t num_tokens, int32_t out_dim, int32_t inter_local, int32_t topk, hipStream_t stream);
void sybila_moe_mxfp4_grouped_w1(const void* x_bf16, const uint8_t* w1_u8, const uint8_t* s1_u8, const int32_t* sorted_slots, const int32_t* tile_exp_id, const int32_t* tile_start, const int32_t* tile_count, const int32_t* num_tiles_dev, int32_t max_tiles, void* inter_bf16, int32_t in_dim, int32_t inter_local, int32_t topk, int32_t act_mode, float act_param, hipStream_t stream);
void sybila_moe_mxfp4_grouped_w2_reduce(const void* inter_bf16, const uint8_t* w2_u8, const uint8_t* s2_u8, const int32_t* sorted_slots, const float* topk_weights, const int32_t* tile_exp_id, const int32_t* tile_start, const int32_t* tile_count, const int32_t* num_tiles_dev, int32_t max_tiles, float* out_f32, int32_t out_dim, int32_t inter_local, int32_t topk, hipStream_t stream);
void sybila_moe_fp8_g1_swiglu(const void* x_bf16, const uint8_t* w13_fp8, const float* s13_f32, const int32_t* topk_ids, void* inter_bf16, int32_t num_tokens, int32_t hidden_size, int32_t inter_local, int32_t n_sc_l, int32_t topk, hipStream_t stream);
void sybila_moe_fp8_g2_reduce(const void* inter_bf16, const uint8_t* w2_fp8, const float* s2_f32, const int32_t* topk_ids, const float* topk_weights, float* out_f32, int32_t num_tokens, int32_t hidden_size, int32_t inter_local, int32_t n_sc_l, int32_t topk, hipStream_t stream);
void sybila_moe_fp8_grouped_g1_swiglu(const void* x_bf16, const uint8_t* w13_fp8, const float* s13_f32, const int32_t* sorted_slots, const int32_t* tile_exp_id, const int32_t* tile_start, const int32_t* tile_count, const int32_t* num_tiles_dev, int32_t max_tiles, void* inter_bf16, int32_t hidden_size, int32_t inter_local, int32_t n_sc_l, int32_t topk, hipStream_t stream);
void sybila_moe_fp8_grouped_g2_reduce(const void* inter_bf16, const uint8_t* w2_fp8, const float* s2_f32, const int32_t* sorted_slots, const float* topk_weights, const int32_t* tile_exp_id, const int32_t* tile_start, const int32_t* tile_count, const int32_t* num_tiles_dev, int32_t max_tiles, float* out_f32, int32_t hidden_size, int32_t inter_local, int32_t n_sc_l, int32_t topk, hipStream_t stream);
void sybila_shared_expert_gate_mul(const void* x_bf16, const void* gate_w_bf16, void* shared_out_bf16, int32_t num_tokens, int32_t hidden_size, hipStream_t stream);
void sybila_shared_expert_fused_bf16(const void* x_bf16, const void* shared_gu_bf16, const void* shared_dn_bf16, const void* shared_gate_bf16, void* inter_scratch, void* shared_out_bf16, int32_t num_tokens, int32_t hidden_size, int32_t inter_local, hipStream_t stream);
void sybila_rmsnorm_bf16(const void* x_bf16, const void* weight_bf16, void* out_bf16, int32_t num_tokens, int32_t dim, float eps, hipStream_t stream);
void sybila_gemma_rmsnorm_bf16(const void* x_bf16, const void* weight_bf16, void* out_bf16, int32_t num_tokens, int32_t total_dim, int32_t group_size, float eps, hipStream_t stream);
void sybila_layernorm_bf16(const void* x_bf16, const void* weight_bf16, const void* bias_bf16, void* out_bf16, int32_t num_tokens, int32_t dim, float eps, hipStream_t stream);
void sybila_residual_add_rmsnorm_bf16(const void* x_bf16, const void* extra_bf16, const void* residual_in_bf16, const void* weight_bf16, void* residual_out_bf16, void* normed_out_bf16, int32_t num_tokens, int32_t hidden_size, float eps, hipStream_t stream);
void sybila_clamped_relu2_bf16(const void* x_bf16, void* out_bf16, int64_t num_elements, float clamp_scale, hipStream_t stream);
void sybila_swiglu_bf16(const void* gate_up_bf16, void* out_bf16, int32_t num_tokens, int32_t inter_dim, float swiglu_limit, hipStream_t stream);
void sybila_embed_init_wide_3x(const int32_t* input_ids, const void* embed_weight, const void* visual_embeds_bf16, const int32_t* vis_map, void* streams_out_bf16, int32_t num_tokens, int32_t hidden_size, int32_t vocab_size, hipStream_t stream);
void sybila_embed_widen_4x_norm(const int32_t* input_ids, const void* embed_weight, const void* visual_embeds_bf16, const int32_t* vis_map, void* h_out_bf16, const void* l0_hc_norm_w, void* h_norm_out_bf16, int32_t num_tokens, int32_t hidden_size, int32_t vocab_size, float eps, hipStream_t stream);
void sybila_vocab_parallel_embed_bf16(const int32_t* input_ids, const void* embed_weight_bf16, void* out_bf16, int32_t num_tokens, int32_t hidden_size, int32_t vocab_start, int32_t vocab_end, hipStream_t stream);
void sybila_wide_read_rmsnorm(const void* streams_bf16, const void* read_logit_bf16, const void* norm_w_bf16, void* out_bf16, int32_t num_tokens, int32_t hidden_size, float eps, hipStream_t stream);
void sybila_wide_dual_read_rmsnorm(const void* streams_bf16, const void* read_logit1_bf16, const void* norm_w1_bf16, void* out1_bf16, const void* read_logit2_bf16, const void* norm_w2_bf16, void* out2_bf16, int32_t num_tokens, int32_t hidden_size, float eps, hipStream_t stream);
void sybila_wide_write(const void* streams_in_bf16, const void* update_bf16, const void* extra_update_bf16, const void* write_logit_bf16, const void* retention_logit_bf16, void* streams_out_bf16, int32_t num_tokens, int32_t hidden_size, float max_forget, hipStream_t stream);
void sybila_mtp_input_shard_norm(const int32_t* next_ids, const void* embed_weight, const void* visual_embeds_bf16, const int32_t* vis_map, const void* target_hidden_bf16, const void* norm_e_w_bf16, const void* norm_h_w_bf16, void* out_local_bf16, int32_t num_tokens, int32_t hidden_size, int32_t vocab_size, int32_t tp_rank, int32_t tp_size, float eps, hipStream_t stream);
void sybila_hc_mix_down_inj(const void* h_norm_bf16, const void* w_down_inj, void* d_out_bf16, float* inj_out_f32, int32_t num_tokens, hipStream_t stream);
void sybila_hc_mix_up_reduce(const void* d_bf16, const void* h_norm_bf16, const void* w_up_bf16, void* mixed_out_bf16, int32_t num_tokens, hipStream_t stream);
void sybila_hc_mix_down_inj_post_gemm(const void* down_inj_gemm_bf16, int32_t stride_n, void* d_out_bf16, float* inj_out_f32, int32_t num_tokens, hipStream_t stream);
void sybila_hc_inj_4row_bf16(const void* h_norm_bf16, const void* w_inj_4x8192_bf16, float* inj_out_f32, int32_t num_tokens, hipStream_t stream);
void sybila_hc_mix_up_reduce_post_gemm(const void* up_gemm_bf16, const void* h_norm_bf16, void* mixed_out_bf16, int32_t num_tokens, hipStream_t stream);
void sybila_qwen4_mtp_input_fuse(const int32_t* next_ids, const void* embed_weight, const void* visual_embeds_bf16, const int32_t* vis_map, const void* hc_hidden_bf16, const void* norm_embed_w, const void* norm_hidden_w, const void* fc_embed_w, const void* fc_hidden_w, void* scratch_embed_bf16, void* scratch_hn_bf16, void* h_out_bf16, const void* mtp_attn_hc_norm_w, void* h_norm_out_bf16, int32_t num_tokens, int32_t vocab_size, hipStream_t stream);
void sybila_qwen4_mtp_pre_fc_norms(const int32_t* next_ids, const void* embed_weight, const void* visual_embeds_bf16, const int32_t* vis_map, const void* hc_hidden_bf16, const void* norm_embed_w, const void* norm_hidden_w, void* out_embed_norm_bf16, void* out_hn_norm_bf16, int32_t num_tokens, int32_t vocab_size, hipStream_t stream);
void sybila_qwen4_mtp_broadcast_add_norm(const void* fc_embed_out_bf16, const void* fc_hidden_out_bf16, void* h_out_bf16, const void* mtp_attn_hc_norm_w, void* h_norm_out_bf16, int32_t num_tokens, hipStream_t stream);
void sybila_mhc_broadcast_and_rmsnorm(const void* x_bf16, const void* norm_w_bf16, void* residual_4h_bf16, void* out_normed_bf16, float* pre_mix_out, int32_t num_tokens, int32_t hidden_size, float eps, hipStream_t stream);
void sybila_mhc_prenorm_sinkhorn(const void* x_4h_bf16, const float* fn_w_f32, const float* hc_scale_f32, const float* hc_base_f32, float* partial_f32, uint32_t* done_cnt, float* pre_out, float* post_out, float* comb_out, int32_t num_tokens, int32_t k_dim, int32_t g_sp, float rms_eps, float hc_pre_eps, float hc_sinkhorn_eps, float hc_post_mult, int32_t sinkhorn_repeat, hipStream_t stream);
void sybila_mhc_post_only_bf16(const void* residual_in, const void* sublayer_out, const float* post_mix, const float* comb_mix, void* residual_out, int32_t num_tokens, int32_t hidden_size, hipStream_t stream);
void sybila_mhc_aux_mean_store_bf16(const void* residual_4h_bf16, void* aux_staging_3h_bf16, int32_t num_tokens, int32_t hidden_size, int32_t aux_slot, hipStream_t stream);
void sybila_transpose_groups_bf16(const void* src_bf16, void* dst_bf16, int32_t T, int32_t G, int32_t D, int32_t to_group_major, hipStream_t stream);
void sybila_gather_selected_rows_bf16(const void* src_bf16, const int32_t* num_accepted, void* dst_bf16, int32_t num_reqs, int32_t mtp_k, int32_t row_dim, hipStream_t stream);
void sybila_gather_logits_f32(const SybilaLogitsPeers* peers, float* full_logits_f32, int32_t num_tokens, hipStream_t stream);
void sybila_apply_penalties_and_filter_probs(float* full_logits_f32, int32_t* out_argmax, const uint32_t* prompt_seen_bits, const uint16_t* gen_token_counts, const SybilaSlotSamplingDesc* slot_descs, const int32_t* req_slots, const int32_t* lookahead_ids, int32_t lookahead_stride, int32_t lookahead_offset, int32_t fixed_lookahead_n, int32_t num_reqs, int32_t rows_per_req, int32_t vocab_size, hipStream_t stream);
void sybila_sample_and_record_tokens(const float* probs_f32, const int32_t* argmax_ids, const SybilaSlotSamplingDesc* slot_descs, const int32_t* req_slots, int32_t* out_sampled_ids, float* dst_draft_probs, int32_t draft_step_k, int32_t max_spec_k, uint16_t* gen_token_counts, uint32_t rng_tag, int32_t num_reqs, int32_t vocab_size, hipStream_t stream);
void sybila_mtp_speculative_verify_rank0(const float* target_probs_f32, const int32_t* target_argmax, const float* draft_probs_f32, const int32_t* step_input_ids, const SybilaSlotSamplingDesc* slot_descs, const int32_t* req_slots, uint16_t* gen_token_counts, int32_t* out_emitted_ids, int32_t* out_num_accepted, int32_t num_reqs, int32_t mtp_k, int32_t max_spec_k, int32_t vocab_size, hipStream_t stream);
void sybila_mtp_verify_and_commit(const int32_t* target_preds, const int32_t* step_input_ids, const int64_t* step_positions, const int32_t* req_slots, const int32_t* block_table, int32_t bt_stride, int32_t kv_block_size, int32_t state_pool_slots, int32_t* committed_slot, int32_t* req_seq_lens, int32_t* out_emitted_ids, int32_t* out_num_accepted, int32_t* mtp_ext_ids, int64_t* mtp_ext_pos, int64_t* mtp_ext_kv_slots, int32_t* next_anchor_ids, int32_t num_reqs, int32_t mtp_k, hipStream_t stream);
void sybila_mtp_commit_from_decisions(const int32_t* decided_emitted_ids, const int32_t* decided_num_accepted, const int64_t* step_positions, const int32_t* req_slots, const int32_t* block_table, int32_t bt_stride, int32_t kv_block_size, int32_t state_pool_slots, int32_t* committed_slot, int32_t* req_seq_lens, int32_t* out_emitted_ids, int32_t* out_num_accepted, int32_t* mtp_ext_ids, int64_t* mtp_ext_pos, int64_t* mtp_ext_kv_slots, int32_t* next_anchor_ids, int32_t num_reqs, int32_t mtp_k, hipStream_t stream);
void sybila_mtp_select_extend_seed(const int32_t* mtp_ext_preds, const void* mtp_ext_h, const int32_t* num_accepted, const int32_t* req_slots, const int32_t* req_seq_lens, const int32_t* block_table, int32_t bt_stride, int32_t kv_block_size, int32_t state_dim, int32_t* draft_tokens, int32_t* mtp_cur_ids, int64_t* mtp_cur_pos, int64_t* mtp_cur_kv_slots, void* mtp_cur_h, int32_t num_reqs, int32_t mtp_k, hipStream_t stream);
void sybila_mtp_select_extend_seed_from_step_preds(const int32_t* mtp_step_preds, const void* mtp_ext_h, const int32_t* num_accepted, const int32_t* req_slots, const int32_t* req_seq_lens, const int32_t* block_table, int32_t bt_stride, int32_t kv_block_size, int32_t state_dim, int32_t* draft_tokens, int32_t* mtp_cur_ids, int64_t* mtp_cur_pos, int64_t* mtp_cur_kv_slots, void* mtp_cur_h, int32_t num_reqs, int32_t mtp_k, hipStream_t stream);
void sybila_mtp_advance_draft_step(const int32_t* mtp_step_preds, const int32_t* req_slots, const int32_t* block_table, int32_t bt_stride, int32_t kv_block_size, int32_t* draft_tokens, int32_t* mtp_cur_ids, int64_t* mtp_cur_pos, int64_t* mtp_cur_kv_slots, int32_t draft_step_idx, int32_t num_reqs, int32_t mtp_k, hipStream_t stream);
void sybila_prepare_next_step_and_publish(const int32_t* next_anchor_ids, const int32_t* draft_tokens, const int32_t* emitted_ids, const int32_t* num_accepted, const int32_t* req_slots, const int32_t* req_seq_lens, const int32_t* block_table, int32_t bt_stride, int32_t kv_block_size, int32_t* step_input_ids, int64_t* step_positions, int64_t* step_kv_slots, int32_t* step_tok_req_slot, const int32_t* eos_ids, int32_t num_eos, int32_t* pinned_ring_toks, int32_t* pinned_ring_nacc, uint64_t* pinned_ring_seq, uint32_t* device_stop_flag, uint64_t* dev_ring_seq, int32_t num_reqs, int32_t max_reqs_stride, int32_t max_spec_stride, int32_t mtp_k, hipStream_t stream);
void sybila_advance_rng_steps(SybilaSlotSamplingDesc* slot_descs, const int32_t* req_slots, int32_t num_reqs, hipStream_t stream);
void sybila_penalty_commit_sampled(const int32_t* emitted_ids, const int32_t* num_accepted, const int32_t* req_slots, uint16_t* gen_token_counts, int32_t num_reqs, int32_t max_spec_stride, int32_t vocab_size, hipStream_t stream);
void sybila_gdp_fused_conv_householder(const void* qkvz_ab_bf16, int32_t in_proj_rows, const void* conv1d_w_bf16, const float* neg_exp_A_f32, const float* dt_bias_f32, const int32_t* req_slots, const int32_t* q_start_loc, int32_t num_reqs, int32_t qlen_uniform, int32_t heads_local, int32_t state_pool_slots, void* conv_state_pool, float* ssm_state_pool, const int32_t* committed_slot, int32_t prefill_mode, void* core_out_bf16, hipStream_t stream);
size_t sybila_gdp_chunkwise_scratch_bytes(int32_t max_tokens, int32_t heads_local);
void sybila_gdp_chunkwise_prefill(const void* qkvz_ab_bf16, int32_t in_proj_rows, const void* conv1d_w_bf16, const float* neg_exp_A_f32, const float* dt_bias_f32, int32_t req_slot, int32_t seq_len, int32_t heads_local, int32_t state_pool_slots, void* conv_state_pool, float* ssm_state_pool, const int32_t* committed_slot, int32_t prefill_mode, void* scratch_dev, void* core_out_bf16, hipStream_t stream);
void sybila_gdp_gated_rmsnorm_silu(const void* core_out_bf16, const void* qkvz_ab_bf16, int32_t in_proj_rows, int32_t z_col_offset, const void* o_norm_w_bf16, void* out_bf16, int32_t num_tokens, int32_t heads_local, float eps, hipStream_t stream);
void sybila_gdp_gated_rmsnorm_oproj_fused(const void* core_out_bf16, const void* qkvz_ab_bf16, int32_t in_proj_rows, int32_t z_col_offset, const void* o_norm_w_bf16, const void* o_proj_bf16, void* out_bf16, int32_t num_tokens, int32_t heads_local, int32_t hidden_size, float eps, hipStream_t stream);
void sybila_dsa_kv_insert(const void* qkv_bf16, int32_t qkv_rows, const int64_t* kv_slots, void* kv_cache, void* q_out_bf16, int32_t num_tokens, int32_t q_heads_local, int32_t kv_fp8, hipStream_t stream);
void sybila_dsa_indexer_k_insert(const void* wk_weights_bf16, int32_t stride_cols, const void* k_norm_w_bf16, const void* k_norm_b_bf16, const int64_t* kv_slots, void* idx_k_cache, int32_t num_tokens, float eps, int32_t idx_fp8, hipStream_t stream);
void sybila_dsa_indexer_select_topk(const void* q_idx_bf16, const void* wk_weights_bf16, int32_t stride_cols, const int64_t* positions, const int32_t* token_to_req_slot, const int32_t* block_table, int32_t bt_stride, const void* idx_k_cache, int32_t* out_topk_indices, void* split_scratch, int32_t num_tokens, int32_t idx_fp8, hipStream_t stream);
void sybila_dsa_paged_mqa_decode(const void* q_bf16, const void* kv_cache, const int32_t* block_table, int32_t bt_stride, const int32_t* token_to_req_slot, const int64_t* positions, const int32_t* topk_indices, int32_t num_indices, float* split_m, float* split_l, float* split_o, void* out_bf16, int32_t num_tokens, int32_t q_heads_local, int32_t num_splits, int32_t kv_fp8, hipStream_t stream);
void sybila_dsa_paged_mqa_prefill(const void* q_bf16, const void* kv_cache, const int32_t* block_table, int32_t bt_stride, const int32_t* token_to_req_slot, const int64_t* positions, const int32_t* topk_indices, int32_t num_indices, void* out_bf16, int32_t num_tokens, int32_t q_heads_local, int32_t kv_fp8, hipStream_t stream);
void sybila_gdn_fused_conv_delta(const void* qkvz_ab_bf16, int32_t in_proj_rows, const void* conv1d_w_bf16, const float* neg_exp_A_f32, const float* dt_bias_f32, const int32_t* req_slots, const int32_t* q_start_loc, int32_t num_reqs, int32_t qlen_uniform, int32_t k_heads_local, int32_t v_heads_local, int32_t state_pool_slots, void* conv_state_pool, float* ssm_state_pool, const int32_t* committed_slot, int32_t prefill_mode, void* core_out_bf16, hipStream_t stream);
size_t sybila_gdn_chunkwise_scratch_bytes(int32_t max_tokens, int32_t v_heads_local);
void sybila_gdn_chunkwise_prefill(const void* qkvz_ab_bf16, int32_t in_proj_rows, const void* conv1d_w_bf16, const float* neg_exp_A_f32, const float* dt_bias_f32, int32_t req_slot, int32_t seq_len, int32_t k_heads_local, int32_t v_heads_local, int32_t state_pool_slots, void* conv_state_pool, float* ssm_state_pool, const int32_t* committed_slot, int32_t prefill_mode, void* scratch_dev, void* core_out_bf16, hipStream_t stream);
void sybila_gdn_gated_rmsnorm_sigmoid(const void* core_out_bf16, const void* qkvz_ab_bf16, int32_t in_proj_rows, int32_t z_col_offset, const void* norm_w_bf16, void* out_bf16, int32_t num_tokens, int32_t v_heads_local, float eps, hipStream_t stream);
void sybila_qsa_qkv_norm_rope_kv_insert(const void* qkv_bf16, int32_t qkv_rows, const void* q_norm_w, const void* k_norm_w, const float* cos_sin, const int64_t* positions, const int64_t* mrope_pos_3d, const int64_t* rope_delta_dev, const int64_t* kv_slots, void* k_cache, void* v_cache, void* q_out_bf16, void* gate_out_bf16, int32_t num_tokens, int32_t q_heads_local, int32_t kv_heads_local, int32_t kv_nvfp4, hipStream_t stream);
void sybila_qsa_paged_gqa_gated(const void* q_bf16, const void* gate_bf16, const void* k_cache, const void* v_cache, const int32_t* block_table, int32_t bt_stride, const int32_t* token_to_req_slot, const int64_t* positions, const int32_t* qsa_topk_indices, int32_t qsa_num_indices, float* split_m, float* split_l, float* split_o, void* out_bf16, int32_t num_tokens, int32_t q_heads_local, int32_t kv_heads_local, int32_t num_splits, int32_t kv_nvfp4, hipStream_t stream);
void sybila_qsa_paged_gqa_prefill_gated(const void* q_bf16, const void* gate_bf16, const void* k_cache, const void* v_cache, const int32_t* block_table, int32_t bt_stride, const int32_t* token_to_req_slot, const int64_t* positions, const int32_t* qsa_topk_indices, int32_t qsa_num_indices, void* out_bf16, int32_t num_tokens, int32_t q_heads_local, int32_t kv_heads_local, int32_t kv_nvfp4, hipStream_t stream);
void sybila_qsa_paged_update(const void* qk_idx_bf16, const void* k_norm_w, const float* cos_sin, const int64_t* positions, const int64_t* mrope_pos_3d, const int64_t* rope_delta_dev, const int32_t* token_to_req_slot, const int32_t* block_table, int32_t bt_stride, void* k_raw_ring, void* k_comp_paged, int32_t num_tokens, hipStream_t stream);
void sybila_qsa_paged_select_decode(const void* qk_idx_bf16, const void* q_norm_w, const float* cos_sin, const int64_t* positions, const int64_t* mrope_pos_3d, const int64_t* rope_delta_dev, const int32_t* token_to_req_slot, const int32_t* block_table, int32_t bt_stride, const void* k_comp_paged, int32_t* out_topk_indices, void* split_scratch, int32_t num_tokens, hipStream_t stream);
void sybila_qsa_prepare_q_norm_bf16(const void* qk_idx_bf16, const void* q_norm_w, const float* cos_sin, const int64_t* positions, const int64_t* mrope_pos_3d, const int64_t* rope_delta_dev, void* q_idx_norm_bf16, int32_t num_tokens, hipStream_t stream);
void sybila_qsa_gather_k_tile_bf16(const void* k_comp_paged, const int32_t* block_table, int32_t bt_stride, int32_t req_slot, int32_t g_start, int32_t g_count, void* k_tile_bf16, hipStream_t stream);
void sybila_qsa_reduce_merge_topk512(const float* scores_4h_f32, const int64_t* positions, int32_t T_tile, int32_t g_start, int32_t g_count, int32_t is_first_tile, int32_t finalize_to_out, float* run_top_val, int32_t* run_top_idx, int32_t* out_topk_indices, hipStream_t stream);
void sybila_ple_hash_and_gather(const SybilaPleTablePtrs* tbl, const int32_t* input_ids, const int32_t* req_slots, const int32_t* q_start_loc, int32_t num_reqs, int32_t qlen_uniform, int32_t state_pool_slots, int32_t* ngram_ctx_pool, const int32_t* committed_slot, int32_t prefill_mode, void* out_ple_emb_bf16, hipStream_t stream);
void sybila_ple_gate_conv_add_norm(const void* kv_proj_bf16, const void* h_in_bf16, const void* norm_key_w, const void* norm_query_w, const void* norm_conv_w, const void* conv1d_w, const int32_t* req_slots, const int32_t* q_start_loc, int32_t num_reqs, int32_t qlen_uniform, int32_t state_pool_slots, void* ple_conv_pool, const int32_t* committed_slot, int32_t prefill_mode, void* h_out_bf16, const void* l1_hc_norm_w, void* h_norm_out_bf16, hipStream_t stream);
void sybila_mla_compressor_r2_pool_kv_insert(const float* kv_score_f32, const void* norm_w_bf16, const int32_t* req_idx, const int64_t* positions, float* tail_kv_state, float* tail_score_state, void* out_latent_bf16, int64_t* out_comp_pos, int64_t* out_comp_slots, const int32_t* block_table, void* comp_kv_cache, const float* cos_sin_comp, int64_t bt_stride, int64_t comp_kv_stride0, int64_t cs_stride, int32_t block_size, int32_t num_tokens, int32_t save_all_even, float eps, hipStream_t stream);
void sybila_mla_l20_comp_norm_kv_insert(const void* in_bf16, const void* norm_w_bf16, const int64_t* positions, const int32_t* token_to_req, const int32_t* t1_block_table, void* out_latent_bf16, int64_t* out_comp_slots, void* comp_kv_cache, const float* cos_sin_comp, int64_t bt_stride, int64_t comp_kv_stride0, int64_t cs_stride, int32_t block_size, int32_t num_tokens, float eps, hipStream_t stream);
void sybila_mla_idx_q_rope_quant(const void* q_bf16, const float* weights_in, const int64_t* positions, const float* cos_sin, uint8_t* q_fp8_out, float* weights_out, int32_t* comp_row_lens, int32_t ratio, int32_t num_tokens, int64_t cs_stride, hipStream_t stream);
void sybila_mla_idx_wk_norm_rope_store(const void* comp_latent, const void* idx_wk_w, const void* k_norm_w, const int64_t* positions, const int64_t* slot_map, const float* cos_sin, void* kv_val_cache, float* kv_scale_cache, int32_t num_tokens, int32_t block_size, int64_t val_blk_stride, int64_t sc_blk_stride, int64_t cs_stride, float eps, hipStream_t stream);
void sybila_mla_decode_indexer_logits(const void* q_fp8, const void* kv_val, const void* kv_sc, const void* weights, const void* ctx_lens, const void* block_tables, void* out_logits, void* oob_flag, int64_t stride_q_b, int64_t stride_q_n, int64_t stride_q_h, int64_t stride_kv_blk, int64_t stride_sc_blk, int64_t stride_bt_b, int64_t stride_out_row, int32_t rows, int32_t next_n, int32_t block_size, int32_t max_blocks, int32_t max_model_len, int32_t num_blocks, int32_t ctx_per_row, hipStream_t stream);
void sybila_mla_topk_512_decode_and_pack(const float* logits, const int32_t* seq_lens, const void* is_valid_ptr, const int32_t* token_to_req_ptr, const int32_t* block_table_ptr, int32_t* ragged, int32_t* indptr, int32_t* lens, int64_t stride0, int64_t bt_stride, int32_t block_size, int32_t num_rows, int32_t next_n, hipStream_t stream);
void sybila_mla_topk_512_prefill(const float* logits, const int32_t* row_starts, const int32_t* row_ends, int32_t* out_indices, int64_t num_rows, int64_t stride0, int32_t topk, hipStream_t stream);
void sybila_mla_candidate_blocks_2048(const float* logits, const int32_t* seq_lens, int32_t* out_blocks, int64_t num_rows, int64_t stride0, int64_t next_n, int32_t block_size, int32_t topk_blocks, hipStream_t stream);
void sybila_mla_dense_topk_pack(int32_t* ragged, int32_t* indptr, int32_t* lens, const int64_t* positions, const void* is_valid_ptr, const int32_t* token_to_req_ptr, const int32_t* block_table_ptr, int64_t bt_stride, int32_t block_size, int32_t ratio, int32_t num_tokens, int32_t topk, hipStream_t stream);
void sybila_mla_sparse_attn_decode(const void* q_ptr, const void* main_cache, const int32_t* main_indices, const int32_t* main_indptr, const void* extra_cache, const int32_t* extra_indices, const int32_t* extra_indptr, const float* attn_sink, const int64_t* pos_ptr, const float* cos_sin_ptr, float* part_m, float* part_l, float* part_acc, uint32_t* done_cnt, void* out_ptr, int64_t q_stride0, int64_t q_stride1, int64_t main_cache_stride0, int64_t extra_cache_stride0, int64_t out_stride0, int64_t out_stride1, int64_t cs_stride, int32_t num_q, int32_t main_num_rows, int32_t extra_num_rows, int32_t main_block_size, int32_t extra_block_size, float scale, int32_t num_splits, int32_t has_extra, int32_t has_sink, int32_t fuse_inv_rope, hipStream_t stream);
void sybila_mla_qrope_swa_insert(void* q_bf16, const void* kv_bf16, void* swa_cache, const int64_t* swa_slots, const int64_t* positions, const float* cos_sin, int32_t num_tokens, int32_t block_size, int64_t blk_stride, int64_t cs_stride, hipStream_t stream);
void sybila_mla_qrope_swa_insert_nh(void* q_bf16, const void* kv_bf16, void* swa_cache, const int64_t* swa_slots, const int64_t* positions, const float* cos_sin, int32_t num_tokens, int32_t heads_local, int32_t block_size, int64_t blk_stride, int64_t cs_stride, hipStream_t stream);
void sybila_mla_swa_ring_meta(const int64_t* positions, const int32_t* token_to_req, int64_t* out_swa_slots, int32_t* out_ragged, int32_t* out_indptr, int32_t* out_lens, int32_t num_tokens, int32_t ring_slots, int32_t window_size, int32_t linear_pre_len, int32_t noncausal_qlen, int32_t block_cap, hipStream_t stream);
void sybila_mla_swa_ring_copy(void* ring_cache, void* lin_cache, int32_t req_slot, int64_t start_pos, int32_t count, int32_t lin_offset, int32_t ring_slots, int32_t block_size, int64_t blk_stride, int32_t ring_to_linear, hipStream_t stream);
void sybila_mla_gather_batch_bt(const int32_t* block_table, const int32_t* req_slots, int32_t* out_batch_bt, int32_t num_reqs, int32_t bt_stride, int32_t copy_cols, hipStream_t stream);
void sybila_dspark_prepare_inputs(const int32_t* next_anchor_ids, const int32_t* req_slots, const int32_t* req_seq_lens, const int64_t* target_positions, const int32_t* target_tok_req_slot, const int32_t* target_num_accepted, int32_t* out_draft_ids, int64_t* out_draft_positions, int32_t* out_draft_tok_req_slot, int64_t* out_ctx_swa_slots, int32_t num_reqs, int32_t target_num_tokens, int32_t target_qlen, int32_t spec_k, int32_t ring_slots, int32_t noise_token_id, int32_t max_pos, int32_t is_prefill, hipStream_t stream);
void sybila_dspark_markov_step(float* local_logits_f32, const void* markov_embed_bf16, const void* markov_head_bf16, const int32_t* prev_tokens, int32_t* draft_tokens, uint64_t* row_best_u64, int32_t num_reqs, int32_t spec_k, int32_t step_idx, int32_t vocab_size, int32_t vocab_local, int32_t vocab_offset, int32_t markov_rank, int32_t commit_prev_to_drafts, int32_t write_logits_only, hipStream_t stream);
void sybila_engram_gate_local(const void* residual_4h_bf16, const void* kv_local_bf16, const void* q_weight_bf16, const void* k_weight_bf16, void* send_buf_bf16, int32_t num_tokens, int32_t tp_rank, hipStream_t stream);
void sybila_engram_gate_finish(void* residual_4h_bf16, const void* gathered_bf16, const uint8_t* token_mask, int32_t num_tokens, float rms_eps, hipStream_t stream);
void sybila_vision_rmsnorm_bf16(const void* x_bf16, const void* weight_bf16, void* out_bf16, int32_t num_tokens, int32_t dim, float eps, hipStream_t stream);
void sybila_vision_layernorm_bf16(const void* x_bf16, const void* weight_bf16, const void* bias_bf16, void* out_bf16, int32_t num_tokens, int32_t dim, float eps, hipStream_t stream);
void sybila_vision_patch_bias_pos_embed_bf16(const void* proj_out_bf16, const void* proj_bias_bf16, const void* pos_embed_bf16, const int32_t* pos_indices, const float* pos_weights, void* out_bf16, int32_t num_patches, int32_t hidden_size, hipStream_t stream);
void sybila_vision_qkv_rope_split_bf16(const void* qkv_raw_bf16, const void* qkv_bias_bf16, const float* cos_f32, const float* sin_f32, void* q_out_bf16, void* k_out_bf16, void* v_out_bf16, int32_t num_patches, int32_t num_heads, int32_t head_dim, int32_t rope_mode, hipStream_t stream);
void sybila_vision_sdpa_varlen_bf16(const void* q_bf16, const void* k_bf16, const void* v_bf16, void* out_bf16, const int32_t* cu_seqlens_host, int32_t num_images, int32_t total_patches, int32_t num_heads, int32_t head_dim, float scale, hipStream_t stream);
void sybila_vision_softmax_scale_f32_to_bf16(const float* scores_f32, void* probs_bf16, int32_t num_rows, int32_t cols, float scale, hipStream_t stream);
void sybila_vision_bias_residual_bf16(const void* in_bf16, const void* bias_bf16, const void* residual_bf16, void* out_bf16, int32_t num_tokens, int32_t dim, hipStream_t stream);
void sybila_vision_swiglu_bf16(const void* gate_up_bf16, void* out_bf16, int32_t num_tokens, int32_t inter_size, hipStream_t stream);
void sybila_vision_bias_gelu_bf16(const void* in_bf16, const void* bias_bf16, void* out_bf16, int32_t num_tokens, int32_t dim, int32_t gelu_mode, hipStream_t stream);
void sybila_vision_patch_merge_unfold_bf16(const void* in_bf16, void* out_bf16, int32_t grid_h, int32_t grid_w, int32_t dim, hipStream_t stream);
void sybila_vision_aligner_unfold_3x3_bf16(const void* in_bf16, void* out_bf16, int32_t grid_h, int32_t grid_w, int32_t dim, hipStream_t stream);
} // namespace generic

// Tier 1: Common Proto-CDNA Wave64 + MFMA Baseline (105 compute/arch ops)
#ifdef SYBILA_ENABLE_ARCH_CDNA
namespace cdna {
void sybila_xgmi_barrier(const SybilaXgmiPeers* peers, hipStream_t stream);
void sybila_xgmi_allreduce(const SybilaXgmiPeers* peers, const void* partial_in, int32_t in_is_f32, const void* extra_bf16, int32_t extra_before_ar, void* out_bf16, int32_t num_tokens, int32_t dim, uint64_t* seq_counter_dev, hipStream_t stream);
void sybila_xgmi_allgather(const SybilaXgmiPeers* peers, const void* src_bf16, void* dst_bf16, int32_t num_tokens, int32_t cols_per_rank, int32_t gather_dim, uint64_t* seq_counter_dev, hipStream_t stream);
void sybila_xgmi_argmax_reduce(const SybilaXgmiPeers* peers, uint64_t* local_best_u64, int32_t* out_token_ids, int32_t num_tokens, uint64_t* seq_counter_dev, hipStream_t stream);
void sybila_uva_p2p_copy_bf16(const void* src_bf16, void* dst_peer_bf16, int64_t num_elems, hipStream_t stream);
void sybila_xgmi_ar_wide_write_read_norm(const SybilaXgmiPeers* peers, const void* partial_in, int32_t in_is_f32, const void* extra_update_bf16, int32_t extra_before_ar, const float* latent_partial_f32, const void* latent_norm_w_bf16, void* latent_norm_out_bf16, const void* streams_in_bf16, const void* write_logit_bf16, const void* retention_logit_bf16, void* streams_out_bf16, const void* next_read_logit1, const void* next_norm_w1, void* next_out1_bf16, const void* next_read_logit2, const void* next_norm_w2, void* next_out2_bf16, int32_t num_tokens, int32_t hidden_size, int32_t latent_dim, float max_forget, float eps, uint64_t* seq_counter_dev, hipStream_t stream);
void sybila_xgmi_ar_hc_combine_norm(const SybilaXgmiPeers* peers, const void* partial_in, int32_t in_is_f32, const void* shared_in_bf16, void* y_out_bf16, const void* h_in_bf16, const float* inj_w_f32, void* h_out_bf16, const void* next_hc_norm_w, void* h_norm_out_bf16, int32_t num_tokens, int32_t hidden_size, float eps, uint64_t* seq_counter_dev, hipStream_t stream);
void sybila_xgmi_ar_mhc_combine_norm(const SybilaXgmiPeers* peers, const void* partial_in, int32_t in_is_f32, const void* extra_in_bf16, const void* res_in_4h_bf16, const float* post_mix_f32, const float* comb_mix_f32, const float* pre_mix_f32, const void* norm_w_bf16, void* res_out_4h_bf16, void* out_normed_bf16, void* aux_staging_bf16, int32_t aux_slot, int32_t num_tokens, int32_t hidden_size, float eps, uint64_t* seq_counter_dev, hipStream_t stream);
void sybila_gemm_bf16_small_m(const void* A_bf16, const void* B_bf16, void* C_out, int32_t M, int32_t N, int32_t K, int32_t out_is_f32, int32_t nt_weights, hipStream_t stream);
void sybila_gemm_bf16_small_m_strided(const void* A_bf16, int32_t a_stride, int32_t a_col_offset, const void* B_bf16, void* C_out, int32_t M, int32_t N, int32_t K, int32_t out_is_f32, int32_t nt_weights, hipStream_t stream);
void sybila_gemm_mxfp8_small_m(const void* A_bf16, const uint8_t* W_fp8_u8, const uint8_t* W_scale_u8, void* C_out, int32_t M, int32_t N, int32_t K, int32_t out_is_f32, int32_t act_mode, float act_param, int32_t nt_weights, hipStream_t stream);
void sybila_dequant_mxfp8_to_bf16(const uint8_t* w_fp8, const uint8_t* scale_e8m0, void* out_bf16, int32_t N, int32_t K, int32_t scale_is_block2d, hipStream_t stream);
void sybila_prepack_mxfp8_nt1(const void* w_in, const void* s_in, void* w_out, void* s_out, int32_t N, int32_t K, hipStream_t stream);
void sybila_lm_head_greedy_argmax_f32(const void* x_bf16, const void* lm_head_bf16, uint64_t* row_best_u64, int32_t num_tokens, int32_t hidden_size, int32_t vocab_local, int32_t vocab_offset, hipStream_t stream);
void sybila_lm_head_logits_f32(const void* x_bf16, const void* lm_head_bf16, float* out_logits_f32, int32_t num_tokens, int32_t hidden_size, int32_t vocab_local, hipStream_t stream);
void sybila_lm_head_mxfp8_greedy_argmax_f32(const void* x_bf16, const uint8_t* lm_head_fp8_u8, const uint8_t* lm_head_scale_u8, uint64_t* row_best_u64, int32_t num_tokens, int32_t hidden_size, int32_t vocab_local, int32_t vocab_offset, hipStream_t stream);
void sybila_lm_head_mxfp8_logits_f32(const void* x_bf16, const uint8_t* lm_head_fp8_u8, const uint8_t* lm_head_scale_u8, float* out_logits_f32, int32_t num_tokens, int32_t hidden_size, int32_t vocab_local, hipStream_t stream);
void sybila_moe_router_topk(const void* x_bf16, const void* gate_w_bf16, const float* router_biases_f32, int32_t* topk_ids, float* topk_weights, int32_t num_tokens, int32_t hidden_size, int32_t num_experts, int32_t topk, int32_t score_mode, int32_t norm_topk_prob, float routed_scale, hipStream_t stream);
void sybila_moe_router_topk10_down_fused(const void* x_bf16, const void* gate_w_bf16, const void* down_w_bf16, const float* router_biases_f32, float* logits_scratch_f32, int32_t* topk_ids, float* topk_weights, void* x_latent_bf16, int32_t* done_cnt_i32, int32_t num_tokens, float routed_scale, hipStream_t stream);
void sybila_moe_plan_groups(const int32_t* topk_ids, int32_t num_tokens, int32_t topk, int32_t num_experts, int32_t* exp_counts, int32_t* exp_offsets, int32_t* sorted_slots, int32_t* tile_exp_id, int32_t* tile_start, int32_t* tile_count, int32_t* num_tiles_out, int32_t tile_m, hipStream_t stream);
void sybila_moe_mxfp4_w1(const void* x_bf16, const uint8_t* w1_u8, const uint8_t* s1_u8, const int32_t* topk_ids, void* inter_bf16, int32_t num_tokens, int32_t in_dim, int32_t inter_local, int32_t topk, int32_t act_mode, float act_param, hipStream_t stream);
void sybila_moe_mxfp4_w2_reduce(const void* inter_bf16, const uint8_t* w2_u8, const uint8_t* s2_u8, const int32_t* topk_ids, const float* topk_weights, float* out_f32, int32_t num_tokens, int32_t out_dim, int32_t inter_local, int32_t topk, hipStream_t stream);
void sybila_moe_mxfp4_grouped_w1(const void* x_bf16, const uint8_t* w1_u8, const uint8_t* s1_u8, const int32_t* sorted_slots, const int32_t* tile_exp_id, const int32_t* tile_start, const int32_t* tile_count, const int32_t* num_tiles_dev, int32_t max_tiles, void* inter_bf16, int32_t in_dim, int32_t inter_local, int32_t topk, int32_t act_mode, float act_param, hipStream_t stream);
void sybila_moe_mxfp4_grouped_w2_reduce(const void* inter_bf16, const uint8_t* w2_u8, const uint8_t* s2_u8, const int32_t* sorted_slots, const float* topk_weights, const int32_t* tile_exp_id, const int32_t* tile_start, const int32_t* tile_count, const int32_t* num_tiles_dev, int32_t max_tiles, float* out_f32, int32_t out_dim, int32_t inter_local, int32_t topk, hipStream_t stream);
void sybila_moe_fp8_g1_swiglu(const void* x_bf16, const uint8_t* w13_fp8, const float* s13_f32, const int32_t* topk_ids, void* inter_bf16, int32_t num_tokens, int32_t hidden_size, int32_t inter_local, int32_t n_sc_l, int32_t topk, hipStream_t stream);
void sybila_moe_fp8_g2_reduce(const void* inter_bf16, const uint8_t* w2_fp8, const float* s2_f32, const int32_t* topk_ids, const float* topk_weights, float* out_f32, int32_t num_tokens, int32_t hidden_size, int32_t inter_local, int32_t n_sc_l, int32_t topk, hipStream_t stream);
void sybila_moe_fp8_grouped_g1_swiglu(const void* x_bf16, const uint8_t* w13_fp8, const float* s13_f32, const int32_t* sorted_slots, const int32_t* tile_exp_id, const int32_t* tile_start, const int32_t* tile_count, const int32_t* num_tiles_dev, int32_t max_tiles, void* inter_bf16, int32_t hidden_size, int32_t inter_local, int32_t n_sc_l, int32_t topk, hipStream_t stream);
void sybila_moe_fp8_grouped_g2_reduce(const void* inter_bf16, const uint8_t* w2_fp8, const float* s2_f32, const int32_t* sorted_slots, const float* topk_weights, const int32_t* tile_exp_id, const int32_t* tile_start, const int32_t* tile_count, const int32_t* num_tiles_dev, int32_t max_tiles, float* out_f32, int32_t hidden_size, int32_t inter_local, int32_t n_sc_l, int32_t topk, hipStream_t stream);
void sybila_shared_expert_gate_mul(const void* x_bf16, const void* gate_w_bf16, void* shared_out_bf16, int32_t num_tokens, int32_t hidden_size, hipStream_t stream);
void sybila_shared_expert_fused_bf16(const void* x_bf16, const void* shared_gu_bf16, const void* shared_dn_bf16, const void* shared_gate_bf16, void* inter_scratch, void* shared_out_bf16, int32_t num_tokens, int32_t hidden_size, int32_t inter_local, hipStream_t stream);
void sybila_rmsnorm_bf16(const void* x_bf16, const void* weight_bf16, void* out_bf16, int32_t num_tokens, int32_t dim, float eps, hipStream_t stream);
void sybila_gemma_rmsnorm_bf16(const void* x_bf16, const void* weight_bf16, void* out_bf16, int32_t num_tokens, int32_t total_dim, int32_t group_size, float eps, hipStream_t stream);
void sybila_layernorm_bf16(const void* x_bf16, const void* weight_bf16, const void* bias_bf16, void* out_bf16, int32_t num_tokens, int32_t dim, float eps, hipStream_t stream);
void sybila_residual_add_rmsnorm_bf16(const void* x_bf16, const void* extra_bf16, const void* residual_in_bf16, const void* weight_bf16, void* residual_out_bf16, void* normed_out_bf16, int32_t num_tokens, int32_t hidden_size, float eps, hipStream_t stream);
void sybila_clamped_relu2_bf16(const void* x_bf16, void* out_bf16, int64_t num_elements, float clamp_scale, hipStream_t stream);
void sybila_swiglu_bf16(const void* gate_up_bf16, void* out_bf16, int32_t num_tokens, int32_t inter_dim, float swiglu_limit, hipStream_t stream);
void sybila_embed_init_wide_3x(const int32_t* input_ids, const void* embed_weight, const void* visual_embeds_bf16, const int32_t* vis_map, void* streams_out_bf16, int32_t num_tokens, int32_t hidden_size, int32_t vocab_size, hipStream_t stream);
void sybila_embed_widen_4x_norm(const int32_t* input_ids, const void* embed_weight, const void* visual_embeds_bf16, const int32_t* vis_map, void* h_out_bf16, const void* l0_hc_norm_w, void* h_norm_out_bf16, int32_t num_tokens, int32_t hidden_size, int32_t vocab_size, float eps, hipStream_t stream);
void sybila_vocab_parallel_embed_bf16(const int32_t* input_ids, const void* embed_weight_bf16, void* out_bf16, int32_t num_tokens, int32_t hidden_size, int32_t vocab_start, int32_t vocab_end, hipStream_t stream);
void sybila_wide_read_rmsnorm(const void* streams_bf16, const void* read_logit_bf16, const void* norm_w_bf16, void* out_bf16, int32_t num_tokens, int32_t hidden_size, float eps, hipStream_t stream);
void sybila_wide_dual_read_rmsnorm(const void* streams_bf16, const void* read_logit1_bf16, const void* norm_w1_bf16, void* out1_bf16, const void* read_logit2_bf16, const void* norm_w2_bf16, void* out2_bf16, int32_t num_tokens, int32_t hidden_size, float eps, hipStream_t stream);
void sybila_wide_write(const void* streams_in_bf16, const void* update_bf16, const void* extra_update_bf16, const void* write_logit_bf16, const void* retention_logit_bf16, void* streams_out_bf16, int32_t num_tokens, int32_t hidden_size, float max_forget, hipStream_t stream);
void sybila_mtp_input_shard_norm(const int32_t* next_ids, const void* embed_weight, const void* visual_embeds_bf16, const int32_t* vis_map, const void* target_hidden_bf16, const void* norm_e_w_bf16, const void* norm_h_w_bf16, void* out_local_bf16, int32_t num_tokens, int32_t hidden_size, int32_t vocab_size, int32_t tp_rank, int32_t tp_size, float eps, hipStream_t stream);
void sybila_hc_mix_down_inj(const void* h_norm_bf16, const void* w_down_inj, void* d_out_bf16, float* inj_out_f32, int32_t num_tokens, hipStream_t stream);
void sybila_hc_mix_up_reduce(const void* d_bf16, const void* h_norm_bf16, const void* w_up_bf16, void* mixed_out_bf16, int32_t num_tokens, hipStream_t stream);
void sybila_hc_mix_down_inj_post_gemm(const void* down_inj_gemm_bf16, int32_t stride_n, void* d_out_bf16, float* inj_out_f32, int32_t num_tokens, hipStream_t stream);
void sybila_hc_inj_4row_bf16(const void* h_norm_bf16, const void* w_inj_4x8192_bf16, float* inj_out_f32, int32_t num_tokens, hipStream_t stream);
void sybila_hc_mix_up_reduce_post_gemm(const void* up_gemm_bf16, const void* h_norm_bf16, void* mixed_out_bf16, int32_t num_tokens, hipStream_t stream);
void sybila_qwen4_mtp_input_fuse(const int32_t* next_ids, const void* embed_weight, const void* visual_embeds_bf16, const int32_t* vis_map, const void* hc_hidden_bf16, const void* norm_embed_w, const void* norm_hidden_w, const void* fc_embed_w, const void* fc_hidden_w, void* scratch_embed_bf16, void* scratch_hn_bf16, void* h_out_bf16, const void* mtp_attn_hc_norm_w, void* h_norm_out_bf16, int32_t num_tokens, int32_t vocab_size, hipStream_t stream);
void sybila_qwen4_mtp_pre_fc_norms(const int32_t* next_ids, const void* embed_weight, const void* visual_embeds_bf16, const int32_t* vis_map, const void* hc_hidden_bf16, const void* norm_embed_w, const void* norm_hidden_w, void* out_embed_norm_bf16, void* out_hn_norm_bf16, int32_t num_tokens, int32_t vocab_size, hipStream_t stream);
void sybila_qwen4_mtp_broadcast_add_norm(const void* fc_embed_out_bf16, const void* fc_hidden_out_bf16, void* h_out_bf16, const void* mtp_attn_hc_norm_w, void* h_norm_out_bf16, int32_t num_tokens, hipStream_t stream);
void sybila_mhc_broadcast_and_rmsnorm(const void* x_bf16, const void* norm_w_bf16, void* residual_4h_bf16, void* out_normed_bf16, float* pre_mix_out, int32_t num_tokens, int32_t hidden_size, float eps, hipStream_t stream);
void sybila_mhc_prenorm_sinkhorn(const void* x_4h_bf16, const float* fn_w_f32, const float* hc_scale_f32, const float* hc_base_f32, float* partial_f32, uint32_t* done_cnt, float* pre_out, float* post_out, float* comb_out, int32_t num_tokens, int32_t k_dim, int32_t g_sp, float rms_eps, float hc_pre_eps, float hc_sinkhorn_eps, float hc_post_mult, int32_t sinkhorn_repeat, hipStream_t stream);
void sybila_mhc_post_only_bf16(const void* residual_in, const void* sublayer_out, const float* post_mix, const float* comb_mix, void* residual_out, int32_t num_tokens, int32_t hidden_size, hipStream_t stream);
void sybila_mhc_aux_mean_store_bf16(const void* residual_4h_bf16, void* aux_staging_3h_bf16, int32_t num_tokens, int32_t hidden_size, int32_t aux_slot, hipStream_t stream);
void sybila_gather_selected_rows_bf16(const void* src_bf16, const int32_t* num_accepted, void* dst_bf16, int32_t num_reqs, int32_t mtp_k, int32_t row_dim, hipStream_t stream);
void sybila_gather_logits_f32(const SybilaLogitsPeers* peers, float* full_logits_f32, int32_t num_tokens, hipStream_t stream);
void sybila_apply_penalties_and_filter_probs(float* full_logits_f32, int32_t* out_argmax, const uint32_t* prompt_seen_bits, const uint16_t* gen_token_counts, const SybilaSlotSamplingDesc* slot_descs, const int32_t* req_slots, const int32_t* lookahead_ids, int32_t lookahead_stride, int32_t lookahead_offset, int32_t fixed_lookahead_n, int32_t num_reqs, int32_t rows_per_req, int32_t vocab_size, hipStream_t stream);
void sybila_sample_and_record_tokens(const float* probs_f32, const int32_t* argmax_ids, const SybilaSlotSamplingDesc* slot_descs, const int32_t* req_slots, int32_t* out_sampled_ids, float* dst_draft_probs, int32_t draft_step_k, int32_t max_spec_k, uint16_t* gen_token_counts, uint32_t rng_tag, int32_t num_reqs, int32_t vocab_size, hipStream_t stream);
void sybila_mtp_speculative_verify_rank0(const float* target_probs_f32, const int32_t* target_argmax, const float* draft_probs_f32, const int32_t* step_input_ids, const SybilaSlotSamplingDesc* slot_descs, const int32_t* req_slots, uint16_t* gen_token_counts, int32_t* out_emitted_ids, int32_t* out_num_accepted, int32_t num_reqs, int32_t mtp_k, int32_t max_spec_k, int32_t vocab_size, hipStream_t stream);
void sybila_mtp_verify_and_commit(const int32_t* target_preds, const int32_t* step_input_ids, const int64_t* step_positions, const int32_t* req_slots, const int32_t* block_table, int32_t bt_stride, int32_t kv_block_size, int32_t state_pool_slots, int32_t* committed_slot, int32_t* req_seq_lens, int32_t* out_emitted_ids, int32_t* out_num_accepted, int32_t* mtp_ext_ids, int64_t* mtp_ext_pos, int64_t* mtp_ext_kv_slots, int32_t* next_anchor_ids, int32_t num_reqs, int32_t mtp_k, hipStream_t stream);
void sybila_mtp_commit_from_decisions(const int32_t* decided_emitted_ids, const int32_t* decided_num_accepted, const int64_t* step_positions, const int32_t* req_slots, const int32_t* block_table, int32_t bt_stride, int32_t kv_block_size, int32_t state_pool_slots, int32_t* committed_slot, int32_t* req_seq_lens, int32_t* out_emitted_ids, int32_t* out_num_accepted, int32_t* mtp_ext_ids, int64_t* mtp_ext_pos, int64_t* mtp_ext_kv_slots, int32_t* next_anchor_ids, int32_t num_reqs, int32_t mtp_k, hipStream_t stream);
void sybila_mtp_select_extend_seed(const int32_t* mtp_ext_preds, const void* mtp_ext_h, const int32_t* num_accepted, const int32_t* req_slots, const int32_t* req_seq_lens, const int32_t* block_table, int32_t bt_stride, int32_t kv_block_size, int32_t state_dim, int32_t* draft_tokens, int32_t* mtp_cur_ids, int64_t* mtp_cur_pos, int64_t* mtp_cur_kv_slots, void* mtp_cur_h, int32_t num_reqs, int32_t mtp_k, hipStream_t stream);
void sybila_mtp_select_extend_seed_from_step_preds(const int32_t* mtp_step_preds, const void* mtp_ext_h, const int32_t* num_accepted, const int32_t* req_slots, const int32_t* req_seq_lens, const int32_t* block_table, int32_t bt_stride, int32_t kv_block_size, int32_t state_dim, int32_t* draft_tokens, int32_t* mtp_cur_ids, int64_t* mtp_cur_pos, int64_t* mtp_cur_kv_slots, void* mtp_cur_h, int32_t num_reqs, int32_t mtp_k, hipStream_t stream);
void sybila_mtp_advance_draft_step(const int32_t* mtp_step_preds, const int32_t* req_slots, const int32_t* block_table, int32_t bt_stride, int32_t kv_block_size, int32_t* draft_tokens, int32_t* mtp_cur_ids, int64_t* mtp_cur_pos, int64_t* mtp_cur_kv_slots, int32_t draft_step_idx, int32_t num_reqs, int32_t mtp_k, hipStream_t stream);
void sybila_prepare_next_step_and_publish(const int32_t* next_anchor_ids, const int32_t* draft_tokens, const int32_t* emitted_ids, const int32_t* num_accepted, const int32_t* req_slots, const int32_t* req_seq_lens, const int32_t* block_table, int32_t bt_stride, int32_t kv_block_size, int32_t* step_input_ids, int64_t* step_positions, int64_t* step_kv_slots, int32_t* step_tok_req_slot, const int32_t* eos_ids, int32_t num_eos, int32_t* pinned_ring_toks, int32_t* pinned_ring_nacc, uint64_t* pinned_ring_seq, uint32_t* device_stop_flag, uint64_t* dev_ring_seq, int32_t num_reqs, int32_t max_reqs_stride, int32_t max_spec_stride, int32_t mtp_k, hipStream_t stream);
void sybila_advance_rng_steps(SybilaSlotSamplingDesc* slot_descs, const int32_t* req_slots, int32_t num_reqs, hipStream_t stream);
void sybila_penalty_commit_sampled(const int32_t* emitted_ids, const int32_t* num_accepted, const int32_t* req_slots, uint16_t* gen_token_counts, int32_t num_reqs, int32_t max_spec_stride, int32_t vocab_size, hipStream_t stream);
void sybila_gdp_fused_conv_householder(const void* qkvz_ab_bf16, int32_t in_proj_rows, const void* conv1d_w_bf16, const float* neg_exp_A_f32, const float* dt_bias_f32, const int32_t* req_slots, const int32_t* q_start_loc, int32_t num_reqs, int32_t qlen_uniform, int32_t heads_local, int32_t state_pool_slots, void* conv_state_pool, float* ssm_state_pool, const int32_t* committed_slot, int32_t prefill_mode, void* core_out_bf16, hipStream_t stream);
size_t sybila_gdp_chunkwise_scratch_bytes(int32_t max_tokens, int32_t heads_local);
void sybila_gdp_chunkwise_prefill(const void* qkvz_ab_bf16, int32_t in_proj_rows, const void* conv1d_w_bf16, const float* neg_exp_A_f32, const float* dt_bias_f32, int32_t req_slot, int32_t seq_len, int32_t heads_local, int32_t state_pool_slots, void* conv_state_pool, float* ssm_state_pool, const int32_t* committed_slot, int32_t prefill_mode, void* scratch_dev, void* core_out_bf16, hipStream_t stream);
void sybila_gdp_gated_rmsnorm_silu(const void* core_out_bf16, const void* qkvz_ab_bf16, int32_t in_proj_rows, int32_t z_col_offset, const void* o_norm_w_bf16, void* out_bf16, int32_t num_tokens, int32_t heads_local, float eps, hipStream_t stream);
void sybila_gdp_gated_rmsnorm_oproj_fused(const void* core_out_bf16, const void* qkvz_ab_bf16, int32_t in_proj_rows, int32_t z_col_offset, const void* o_norm_w_bf16, const void* o_proj_bf16, void* out_bf16, int32_t num_tokens, int32_t heads_local, int32_t hidden_size, float eps, hipStream_t stream);
void sybila_dsa_kv_insert(const void* qkv_bf16, int32_t qkv_rows, const int64_t* kv_slots, void* kv_cache, void* q_out_bf16, int32_t num_tokens, int32_t q_heads_local, int32_t kv_fp8, hipStream_t stream);
void sybila_dsa_indexer_k_insert(const void* wk_weights_bf16, int32_t stride_cols, const void* k_norm_w_bf16, const void* k_norm_b_bf16, const int64_t* kv_slots, void* idx_k_cache, int32_t num_tokens, float eps, int32_t idx_fp8, hipStream_t stream);
void sybila_dsa_indexer_select_topk(const void* q_idx_bf16, const void* wk_weights_bf16, int32_t stride_cols, const int64_t* positions, const int32_t* token_to_req_slot, const int32_t* block_table, int32_t bt_stride, const void* idx_k_cache, int32_t* out_topk_indices, void* split_scratch, int32_t num_tokens, int32_t idx_fp8, hipStream_t stream);
void sybila_dsa_paged_mqa_decode(const void* q_bf16, const void* kv_cache, const int32_t* block_table, int32_t bt_stride, const int32_t* token_to_req_slot, const int64_t* positions, const int32_t* topk_indices, int32_t num_indices, float* split_m, float* split_l, float* split_o, void* out_bf16, int32_t num_tokens, int32_t q_heads_local, int32_t num_splits, int32_t kv_fp8, hipStream_t stream);
void sybila_dsa_paged_mqa_prefill(const void* q_bf16, const void* kv_cache, const int32_t* block_table, int32_t bt_stride, const int32_t* token_to_req_slot, const int64_t* positions, const int32_t* topk_indices, int32_t num_indices, void* out_bf16, int32_t num_tokens, int32_t q_heads_local, int32_t kv_fp8, hipStream_t stream);
void sybila_gdn_fused_conv_delta(const void* qkvz_ab_bf16, int32_t in_proj_rows, const void* conv1d_w_bf16, const float* neg_exp_A_f32, const float* dt_bias_f32, const int32_t* req_slots, const int32_t* q_start_loc, int32_t num_reqs, int32_t qlen_uniform, int32_t k_heads_local, int32_t v_heads_local, int32_t state_pool_slots, void* conv_state_pool, float* ssm_state_pool, const int32_t* committed_slot, int32_t prefill_mode, void* core_out_bf16, hipStream_t stream);
size_t sybila_gdn_chunkwise_scratch_bytes(int32_t max_tokens, int32_t v_heads_local);
void sybila_gdn_chunkwise_prefill(const void* qkvz_ab_bf16, int32_t in_proj_rows, const void* conv1d_w_bf16, const float* neg_exp_A_f32, const float* dt_bias_f32, int32_t req_slot, int32_t seq_len, int32_t k_heads_local, int32_t v_heads_local, int32_t state_pool_slots, void* conv_state_pool, float* ssm_state_pool, const int32_t* committed_slot, int32_t prefill_mode, void* scratch_dev, void* core_out_bf16, hipStream_t stream);
void sybila_gdn_gated_rmsnorm_sigmoid(const void* core_out_bf16, const void* qkvz_ab_bf16, int32_t in_proj_rows, int32_t z_col_offset, const void* norm_w_bf16, void* out_bf16, int32_t num_tokens, int32_t v_heads_local, float eps, hipStream_t stream);
void sybila_qsa_qkv_norm_rope_kv_insert(const void* qkv_bf16, int32_t qkv_rows, const void* q_norm_w, const void* k_norm_w, const float* cos_sin, const int64_t* positions, const int64_t* mrope_pos_3d, const int64_t* rope_delta_dev, const int64_t* kv_slots, void* k_cache, void* v_cache, void* q_out_bf16, void* gate_out_bf16, int32_t num_tokens, int32_t q_heads_local, int32_t kv_heads_local, int32_t kv_nvfp4, hipStream_t stream);
void sybila_qsa_paged_gqa_gated(const void* q_bf16, const void* gate_bf16, const void* k_cache, const void* v_cache, const int32_t* block_table, int32_t bt_stride, const int32_t* token_to_req_slot, const int64_t* positions, const int32_t* qsa_topk_indices, int32_t qsa_num_indices, float* split_m, float* split_l, float* split_o, void* out_bf16, int32_t num_tokens, int32_t q_heads_local, int32_t kv_heads_local, int32_t num_splits, int32_t kv_nvfp4, hipStream_t stream);
void sybila_qsa_paged_gqa_prefill_gated(const void* q_bf16, const void* gate_bf16, const void* k_cache, const void* v_cache, const int32_t* block_table, int32_t bt_stride, const int32_t* token_to_req_slot, const int64_t* positions, const int32_t* qsa_topk_indices, int32_t qsa_num_indices, void* out_bf16, int32_t num_tokens, int32_t q_heads_local, int32_t kv_heads_local, int32_t kv_nvfp4, hipStream_t stream);
void sybila_qsa_paged_update(const void* qk_idx_bf16, const void* k_norm_w, const float* cos_sin, const int64_t* positions, const int64_t* mrope_pos_3d, const int64_t* rope_delta_dev, const int32_t* token_to_req_slot, const int32_t* block_table, int32_t bt_stride, void* k_raw_ring, void* k_comp_paged, int32_t num_tokens, hipStream_t stream);
void sybila_qsa_paged_select_decode(const void* qk_idx_bf16, const void* q_norm_w, const float* cos_sin, const int64_t* positions, const int64_t* mrope_pos_3d, const int64_t* rope_delta_dev, const int32_t* token_to_req_slot, const int32_t* block_table, int32_t bt_stride, const void* k_comp_paged, int32_t* out_topk_indices, void* split_scratch, int32_t num_tokens, hipStream_t stream);
void sybila_qsa_prepare_q_norm_bf16(const void* qk_idx_bf16, const void* q_norm_w, const float* cos_sin, const int64_t* positions, const int64_t* mrope_pos_3d, const int64_t* rope_delta_dev, void* q_idx_norm_bf16, int32_t num_tokens, hipStream_t stream);
void sybila_qsa_gather_k_tile_bf16(const void* k_comp_paged, const int32_t* block_table, int32_t bt_stride, int32_t req_slot, int32_t g_start, int32_t g_count, void* k_tile_bf16, hipStream_t stream);
void sybila_qsa_reduce_merge_topk512(const float* scores_4h_f32, const int64_t* positions, int32_t T_tile, int32_t g_start, int32_t g_count, int32_t is_first_tile, int32_t finalize_to_out, float* run_top_val, int32_t* run_top_idx, int32_t* out_topk_indices, hipStream_t stream);
void sybila_ple_hash_and_gather(const SybilaPleTablePtrs* tbl, const int32_t* input_ids, const int32_t* req_slots, const int32_t* q_start_loc, int32_t num_reqs, int32_t qlen_uniform, int32_t state_pool_slots, int32_t* ngram_ctx_pool, const int32_t* committed_slot, int32_t prefill_mode, void* out_ple_emb_bf16, hipStream_t stream);
void sybila_ple_gate_conv_add_norm(const void* kv_proj_bf16, const void* h_in_bf16, const void* norm_key_w, const void* norm_query_w, const void* norm_conv_w, const void* conv1d_w, const int32_t* req_slots, const int32_t* q_start_loc, int32_t num_reqs, int32_t qlen_uniform, int32_t state_pool_slots, void* ple_conv_pool, const int32_t* committed_slot, int32_t prefill_mode, void* h_out_bf16, const void* l1_hc_norm_w, void* h_norm_out_bf16, hipStream_t stream);
void sybila_mla_compressor_r2_pool_kv_insert(const float* kv_score_f32, const void* norm_w_bf16, const int32_t* req_idx, const int64_t* positions, float* tail_kv_state, float* tail_score_state, void* out_latent_bf16, int64_t* out_comp_pos, int64_t* out_comp_slots, const int32_t* block_table, void* comp_kv_cache, const float* cos_sin_comp, int64_t bt_stride, int64_t comp_kv_stride0, int64_t cs_stride, int32_t block_size, int32_t num_tokens, int32_t save_all_even, float eps, hipStream_t stream);
void sybila_mla_l20_comp_norm_kv_insert(const void* in_bf16, const void* norm_w_bf16, const int64_t* positions, const int32_t* token_to_req, const int32_t* t1_block_table, void* out_latent_bf16, int64_t* out_comp_slots, void* comp_kv_cache, const float* cos_sin_comp, int64_t bt_stride, int64_t comp_kv_stride0, int64_t cs_stride, int32_t block_size, int32_t num_tokens, float eps, hipStream_t stream);
void sybila_mla_idx_q_rope_quant(const void* q_bf16, const float* weights_in, const int64_t* positions, const float* cos_sin, uint8_t* q_fp8_out, float* weights_out, int32_t* comp_row_lens, int32_t ratio, int32_t num_tokens, int64_t cs_stride, hipStream_t stream);
void sybila_mla_idx_wk_norm_rope_store(const void* comp_latent, const void* idx_wk_w, const void* k_norm_w, const int64_t* positions, const int64_t* slot_map, const float* cos_sin, void* kv_val_cache, float* kv_scale_cache, int32_t num_tokens, int32_t block_size, int64_t val_blk_stride, int64_t sc_blk_stride, int64_t cs_stride, float eps, hipStream_t stream);
void sybila_mla_decode_indexer_logits(const void* q_fp8, const void* kv_val, const void* kv_sc, const void* weights, const void* ctx_lens, const void* block_tables, void* out_logits, void* oob_flag, int64_t stride_q_b, int64_t stride_q_n, int64_t stride_q_h, int64_t stride_kv_blk, int64_t stride_sc_blk, int64_t stride_bt_b, int64_t stride_out_row, int32_t rows, int32_t next_n, int32_t block_size, int32_t max_blocks, int32_t max_model_len, int32_t num_blocks, int32_t ctx_per_row, hipStream_t stream);
void sybila_mla_topk_512_decode_and_pack(const float* logits, const int32_t* seq_lens, const void* is_valid_ptr, const int32_t* token_to_req_ptr, const int32_t* block_table_ptr, int32_t* ragged, int32_t* indptr, int32_t* lens, int64_t stride0, int64_t bt_stride, int32_t block_size, int32_t num_rows, int32_t next_n, hipStream_t stream);
void sybila_mla_topk_512_prefill(const float* logits, const int32_t* row_starts, const int32_t* row_ends, int32_t* out_indices, int64_t num_rows, int64_t stride0, int32_t topk, hipStream_t stream);
void sybila_mla_candidate_blocks_2048(const float* logits, const int32_t* seq_lens, int32_t* out_blocks, int64_t num_rows, int64_t stride0, int64_t next_n, int32_t block_size, int32_t topk_blocks, hipStream_t stream);
void sybila_mla_dense_topk_pack(int32_t* ragged, int32_t* indptr, int32_t* lens, const int64_t* positions, const void* is_valid_ptr, const int32_t* token_to_req_ptr, const int32_t* block_table_ptr, int64_t bt_stride, int32_t block_size, int32_t ratio, int32_t num_tokens, int32_t topk, hipStream_t stream);
void sybila_mla_sparse_attn_decode(const void* q_ptr, const void* main_cache, const int32_t* main_indices, const int32_t* main_indptr, const void* extra_cache, const int32_t* extra_indices, const int32_t* extra_indptr, const float* attn_sink, const int64_t* pos_ptr, const float* cos_sin_ptr, float* part_m, float* part_l, float* part_acc, uint32_t* done_cnt, void* out_ptr, int64_t q_stride0, int64_t q_stride1, int64_t main_cache_stride0, int64_t extra_cache_stride0, int64_t out_stride0, int64_t out_stride1, int64_t cs_stride, int32_t num_q, int32_t main_num_rows, int32_t extra_num_rows, int32_t main_block_size, int32_t extra_block_size, float scale, int32_t num_splits, int32_t has_extra, int32_t has_sink, int32_t fuse_inv_rope, hipStream_t stream);
void sybila_mla_qrope_swa_insert(void* q_bf16, const void* kv_bf16, void* swa_cache, const int64_t* swa_slots, const int64_t* positions, const float* cos_sin, int32_t num_tokens, int32_t block_size, int64_t blk_stride, int64_t cs_stride, hipStream_t stream);
void sybila_mla_qrope_swa_insert_nh(void* q_bf16, const void* kv_bf16, void* swa_cache, const int64_t* swa_slots, const int64_t* positions, const float* cos_sin, int32_t num_tokens, int32_t heads_local, int32_t block_size, int64_t blk_stride, int64_t cs_stride, hipStream_t stream);
void sybila_mla_swa_ring_meta(const int64_t* positions, const int32_t* token_to_req, int64_t* out_swa_slots, int32_t* out_ragged, int32_t* out_indptr, int32_t* out_lens, int32_t num_tokens, int32_t ring_slots, int32_t window_size, int32_t linear_pre_len, int32_t noncausal_qlen, int32_t block_cap, hipStream_t stream);
void sybila_mla_swa_ring_copy(void* ring_cache, void* lin_cache, int32_t req_slot, int64_t start_pos, int32_t count, int32_t lin_offset, int32_t ring_slots, int32_t block_size, int64_t blk_stride, int32_t ring_to_linear, hipStream_t stream);
void sybila_mla_gather_batch_bt(const int32_t* block_table, const int32_t* req_slots, int32_t* out_batch_bt, int32_t num_reqs, int32_t bt_stride, int32_t copy_cols, hipStream_t stream);
void sybila_dspark_prepare_inputs(const int32_t* next_anchor_ids, const int32_t* req_slots, const int32_t* req_seq_lens, const int64_t* target_positions, const int32_t* target_tok_req_slot, const int32_t* target_num_accepted, int32_t* out_draft_ids, int64_t* out_draft_positions, int32_t* out_draft_tok_req_slot, int64_t* out_ctx_swa_slots, int32_t num_reqs, int32_t target_num_tokens, int32_t target_qlen, int32_t spec_k, int32_t ring_slots, int32_t noise_token_id, int32_t max_pos, int32_t is_prefill, hipStream_t stream);
void sybila_dspark_markov_step(float* local_logits_f32, const void* markov_embed_bf16, const void* markov_head_bf16, const int32_t* prev_tokens, int32_t* draft_tokens, uint64_t* row_best_u64, int32_t num_reqs, int32_t spec_k, int32_t step_idx, int32_t vocab_size, int32_t vocab_local, int32_t vocab_offset, int32_t markov_rank, int32_t commit_prev_to_drafts, int32_t write_logits_only, hipStream_t stream);
void sybila_engram_gate_local(const void* residual_4h_bf16, const void* kv_local_bf16, const void* q_weight_bf16, const void* k_weight_bf16, void* send_buf_bf16, int32_t num_tokens, int32_t tp_rank, hipStream_t stream);
void sybila_engram_gate_finish(void* residual_4h_bf16, const void* gathered_bf16, const uint8_t* token_mask, int32_t num_tokens, float rms_eps, hipStream_t stream);
} // namespace cdna
#endif

// Tier 2: MI250 / MI250X (CDNA2 / gfx90a) Exclusive Accelerators
#ifdef SYBILA_ENABLE_ARCH_GFX90A
namespace gfx90a {
void sybila_prepack_mxfp8_nt2(const void* w_in, const void* s_in, void* w_out, void* s_out, int32_t N, int32_t K, hipStream_t stream);
void sybila_dequant_mxfp8_packed_to_bf16(const void* w_packed, const void* s_packed, void* out_bf16, int32_t N, int32_t K, int32_t layout_nt, hipStream_t stream);
void sybila_gemm_mxfp8_packed_medm(const void* x_bf16, const void* w_packed, const void* s_packed, void* out_ptr, int32_t M, int32_t N, int32_t K, int32_t layout_nt, int32_t out_is_f32, hipStream_t stream);
void sybila_prepack_mxfp4_unified(const void* w_in, const void* s_in, void* w_out, void* s_out, int32_t E, int32_t N, int32_t K, hipStream_t stream);
void sybila_prepack_bf16_p16(const void* w_in, void* w_out, int32_t N, int32_t K, hipStream_t stream);
void sybila_dsv41_router_topk_plan(const float* router_partial_f32, const float* bias_f32, int32_t* topk_ids, float* topk_weights, int32_t* exp_ids, int32_t* grp_offs, int32_t* grp_cnts, int32_t* order, int32_t* exp_counts, int32_t* exp_offsets, int32_t T, int32_t E, int32_t topk, int32_t n_splits, int32_t tile_m, int32_t max_tiles, float routed_scale, hipStream_t stream);
void sybila_dsv41_reduce_splitk_wqa_qkv_norm_swa(const float* partial_f32, const void* q_norm_w, const void* kv_norm_w, void* q_out_bf16, void* kv_out_bf16, void* swa_cache, const int64_t* swa_slots, const int64_t* positions, const float* cos_sin, int32_t M, int32_t n_splits, int32_t block_size, int64_t blk_stride, int64_t cs_stride, float q_eps, float kv_eps, hipStream_t stream);
void sybila_dsv41_reduce_splitk_dspark_ctx_kv_3layer(const float* partial_f32, const void* kv_norm0, const void* kv_norm1, const void* kv_norm2, void* swa0, void* swa1, void* swa2, const int64_t* swa_slots, const int64_t* positions, const float* cos_sin, int32_t M, int32_t n_splits, int32_t block_size, int64_t blk_stride, int64_t cs_stride, float eps, hipStream_t stream);
void sybila_dspark_markov_step(float* local_logits_f32, const void* markov_embed_bf16, const void* markov_head_bf16, const int32_t* prev_tokens, int32_t* draft_tokens, uint64_t* row_best_u64, int32_t num_reqs, int32_t spec_k, int32_t step_idx, int32_t vocab_size, int32_t vocab_local, int32_t vocab_offset, int32_t markov_rank, int32_t commit_prev_to_drafts, int32_t write_logits_only, hipStream_t stream);
} // namespace gfx90a
#endif

} // namespace sybila::kernels
