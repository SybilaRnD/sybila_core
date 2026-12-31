#include "kernels/api/kernel_ops.hpp"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <mutex>

namespace sybila::kernels {

namespace {

constexpr size_t kNumArchSlots = 6;

OpTable                     g_tables[kNumArchSlots]{};
std::atomic<const OpTable*> g_active_table{nullptr};
std::atomic<ArchId>         g_active_arch{ArchId::kGeneric};
std::atomic<ArchId>         g_detected_arch{ArchId::kGeneric};
std::once_flag              g_init_once;

size_t arch_index(ArchId id) noexcept {
    const size_t idx = static_cast<size_t>(id);
    return (idx < kNumArchSlots) ? idx : 0u;
}

bool is_cdna_family(ArchId id) noexcept {
    return id == ArchId::kCdna || id == ArchId::kGfx90a || id == ArchId::kGfx942 || id == ArchId::kGfx950;
}

ArchId resolve_arch_for_mode(BackendMode mode, ArchId detected) noexcept {
    ArchId target = ArchId::kGeneric;
    switch (mode) {
        case BackendMode::kAuto:    target = detected; break;
        case BackendMode::kGeneric: target = ArchId::kGeneric; break;
        case BackendMode::kCdna:    target = ArchId::kCdna; break;
        case BackendMode::kGfx90a:  target = ArchId::kGfx90a; break;
        case BackendMode::kGfx942:  target = ArchId::kGfx942; break;
        case BackendMode::kGfx950:  target = ArchId::kGfx950; break;
        case BackendMode::kRdna:    target = ArchId::kRdna; break;
    }
    if (is_arch_compiled(target)) return target;
    // Graceful 3-tier fallback: chip -> proto-CDNA -> generic!
    if (is_cdna_family(target) && is_arch_compiled(ArchId::kCdna)) {
        return ArchId::kCdna;
    }
    return ArchId::kGeneric;
}

void init_all_tables_once() noexcept {
    // Tier 0: populate 100% of every table from portable generic/
    for (size_t i = 0; i < kNumArchSlots; ++i) {
        register_generic_ops(g_tables[i]);
    }
    // Tier 1: overlay proto-CDNA onto cdna + all CDNA chip tables
    register_cdna_ops(g_tables[arch_index(ArchId::kCdna)]);
    register_cdna_ops(g_tables[arch_index(ArchId::kGfx90a)]);
    register_cdna_ops(g_tables[arch_index(ArchId::kGfx942)]);
    register_cdna_ops(g_tables[arch_index(ArchId::kGfx950)]);
    // Tier 2: overlay chip-specific accelerators
    register_gfx90a_ops(g_tables[arch_index(ArchId::kGfx90a)]);
    register_gfx942_ops(g_tables[arch_index(ArchId::kGfx942)]);
    register_gfx950_ops(g_tables[arch_index(ArchId::kGfx950)]);
    register_rdna_ops(g_tables[arch_index(ArchId::kRdna)]);

    const ArchId detected = detect_current_device_arch();
    g_detected_arch.store(detected, std::memory_order_relaxed);

    BackendMode mode = BackendMode::kAuto;
    if (const char* env = std::getenv("SYBILA_KERNEL_BACKEND"); env && env[0] != '\0') {
        BackendMode parsed = BackendMode::kAuto;
        if (parse_backend_mode(env, parsed)) {
            mode = parsed;
        } else {
            std::fprintf(stderr, "[sybila::kernels] WARNING: Ignoring unknown SYBILA_KERNEL_BACKEND='%s'; using auto\n", env);
        }
    }

    const ArchId chosen = resolve_arch_for_mode(mode, detected);
    g_active_arch.store(chosen, std::memory_order_relaxed);
    g_active_table.store(&g_tables[arch_index(chosen)], std::memory_order_release);
}

inline void ensure_initialized() noexcept {
    if (__builtin_expect(g_active_table.load(std::memory_order_acquire) == nullptr, 0)) {
        std::call_once(g_init_once, init_all_tables_once);
    }
}

} // namespace

const OpTable& active_ops() noexcept {
    ensure_initialized();
    return *g_active_table.load(std::memory_order_acquire);
}

int set_kernel_backend(std::string_view backend_name) noexcept {
    ensure_initialized();
    const ArchId detected = detect_current_device_arch();
    g_detected_arch.store(detected, std::memory_order_relaxed);

    std::string_view effective = backend_name;
    if (effective.empty()) {
        if (const char* env = std::getenv("SYBILA_KERNEL_BACKEND"); env && env[0] != '\0') {
            effective = env;
        } else {
            effective = "auto";
        }
    }

    BackendMode mode = BackendMode::kAuto;
    if (!parse_backend_mode(effective, mode)) {
        return -1;
    }

    if (mode != BackendMode::kAuto && mode != BackendMode::kGeneric) {
        ArchId req = ArchId::kGeneric;
        if (mode == BackendMode::kCdna) req = ArchId::kCdna;
        else if (mode == BackendMode::kGfx90a) req = ArchId::kGfx90a;
        else if (mode == BackendMode::kGfx942) req = ArchId::kGfx942;
        else if (mode == BackendMode::kGfx950) req = ArchId::kGfx950;
        else if (mode == BackendMode::kRdna) req = ArchId::kRdna;
        if (!is_arch_compiled(req)) {
            const ArchId fb = resolve_arch_for_mode(mode, detected);
            std::fprintf(stderr, "[sybila::kernels] WARNING: Backend '%s' not compiled in this build; falling back to '%s'\n",
                         arch_id_name(req), arch_id_name(fb));
            g_active_arch.store(fb, std::memory_order_relaxed);
            g_active_table.store(&g_tables[arch_index(fb)], std::memory_order_release);
            return -1;
        }
    }

    const ArchId chosen = resolve_arch_for_mode(mode, detected);
    g_active_arch.store(chosen, std::memory_order_relaxed);
    g_active_table.store(&g_tables[arch_index(chosen)], std::memory_order_release);
    return 0;
}

const char* active_backend_name() noexcept {
    ensure_initialized();
    return arch_id_name(g_active_arch.load(std::memory_order_relaxed));
}

const char* detected_arch_name() noexcept {
    ensure_initialized();
    return arch_id_name(g_detected_arch.load(std::memory_order_relaxed));
}

ArchId active_backend_arch() noexcept {
    ensure_initialized();
    return g_active_arch.load(std::memory_order_relaxed);
}

ArchId detected_device_arch() noexcept {
    ensure_initialized();
    return g_detected_arch.load(std::memory_order_relaxed);
}

} // namespace sybila::kernels

extern "C" {

int sybila_kernel_set_backend(const char* backend_name) {
    return sybila::kernels::set_kernel_backend(backend_name ? std::string_view(backend_name) : std::string_view());
}

const char* sybila_kernel_active_backend(void) {
    return sybila::kernels::active_backend_name();
}

const char* sybila_kernel_detected_arch(void) {
    return sybila::kernels::detected_arch_name();
}

void sybila_xgmi_barrier(const SybilaXgmiPeers* peers, hipStream_t stream) {
    sybila::kernels::active_ops().xgmi_barrier(peers, stream);
}

void sybila_xgmi_allreduce(const SybilaXgmiPeers* peers, const void* partial_in, int32_t in_is_f32, const void* extra_bf16, int32_t extra_before_ar, void* out_bf16, int32_t num_tokens, int32_t dim, uint64_t* seq_counter_dev, hipStream_t stream) {
    sybila::kernels::active_ops().xgmi_allreduce(peers, partial_in, in_is_f32, extra_bf16, extra_before_ar, out_bf16, num_tokens, dim, seq_counter_dev, stream);
}

void sybila_xgmi_allgather(const SybilaXgmiPeers* peers, const void* src_bf16, void* dst_bf16, int32_t num_tokens, int32_t cols_per_rank, int32_t gather_dim, uint64_t* seq_counter_dev, hipStream_t stream) {
    sybila::kernels::active_ops().xgmi_allgather(peers, src_bf16, dst_bf16, num_tokens, cols_per_rank, gather_dim, seq_counter_dev, stream);
}

void sybila_xgmi_argmax_reduce(const SybilaXgmiPeers* peers, uint64_t* local_best_u64, int32_t* out_token_ids, int32_t num_tokens, uint64_t* seq_counter_dev, hipStream_t stream) {
    sybila::kernels::active_ops().xgmi_argmax_reduce(peers, local_best_u64, out_token_ids, num_tokens, seq_counter_dev, stream);
}

void sybila_uva_p2p_copy_bf16(const void* src_bf16, void* dst_peer_bf16, int64_t num_elems, hipStream_t stream) {
    sybila::kernels::active_ops().uva_p2p_copy_bf16(src_bf16, dst_peer_bf16, num_elems, stream);
}

void sybila_xgmi_ar_wide_write_read_norm(const SybilaXgmiPeers* peers, const void* partial_in, int32_t in_is_f32, const void* extra_update_bf16, int32_t extra_before_ar, const float* latent_partial_f32, const void* latent_norm_w_bf16, void* latent_norm_out_bf16, const void* streams_in_bf16, const void* write_logit_bf16, const void* retention_logit_bf16, void* streams_out_bf16, const void* next_read_logit1, const void* next_norm_w1, void* next_out1_bf16, const void* next_read_logit2, const void* next_norm_w2, void* next_out2_bf16, int32_t num_tokens, int32_t hidden_size, int32_t latent_dim, float max_forget, float eps, uint64_t* seq_counter_dev, hipStream_t stream) {
    sybila::kernels::active_ops().xgmi_ar_wide_write_read_norm(peers, partial_in, in_is_f32, extra_update_bf16, extra_before_ar, latent_partial_f32, latent_norm_w_bf16, latent_norm_out_bf16, streams_in_bf16, write_logit_bf16, retention_logit_bf16, streams_out_bf16, next_read_logit1, next_norm_w1, next_out1_bf16, next_read_logit2, next_norm_w2, next_out2_bf16, num_tokens, hidden_size, latent_dim, max_forget, eps, seq_counter_dev, stream);
}

void sybila_xgmi_ar_hc_combine_norm(const SybilaXgmiPeers* peers, const void* partial_in, int32_t in_is_f32, const void* shared_in_bf16, void* y_out_bf16, const void* h_in_bf16, const float* inj_w_f32, void* h_out_bf16, const void* next_hc_norm_w, void* h_norm_out_bf16, int32_t num_tokens, int32_t hidden_size, float eps, uint64_t* seq_counter_dev, hipStream_t stream) {
    sybila::kernels::active_ops().xgmi_ar_hc_combine_norm(peers, partial_in, in_is_f32, shared_in_bf16, y_out_bf16, h_in_bf16, inj_w_f32, h_out_bf16, next_hc_norm_w, h_norm_out_bf16, num_tokens, hidden_size, eps, seq_counter_dev, stream);
}

void sybila_xgmi_ar_mhc_combine_norm(const SybilaXgmiPeers* peers, const void* partial_in, int32_t in_is_f32, const void* extra_in_bf16, const void* res_in_4h_bf16, const float* post_mix_f32, const float* comb_mix_f32, const float* pre_mix_f32, const void* norm_w_bf16, void* res_out_4h_bf16, void* out_normed_bf16, void* aux_staging_bf16, int32_t aux_slot, int32_t num_tokens, int32_t hidden_size, float eps, uint64_t* seq_counter_dev, hipStream_t stream) {
    sybila::kernels::active_ops().xgmi_ar_mhc_combine_norm(peers, partial_in, in_is_f32, extra_in_bf16, res_in_4h_bf16, post_mix_f32, comb_mix_f32, pre_mix_f32, norm_w_bf16, res_out_4h_bf16, out_normed_bf16, aux_staging_bf16, aux_slot, num_tokens, hidden_size, eps, seq_counter_dev, stream);
}

void sybila_gemm_bf16_small_m(const void* A_bf16, const void* B_bf16, void* C_out, int32_t M, int32_t N, int32_t K, int32_t out_is_f32, int32_t nt_weights, hipStream_t stream) {
    sybila::kernels::active_ops().gemm_bf16_small_m(A_bf16, B_bf16, C_out, M, N, K, out_is_f32, nt_weights, stream);
}

void sybila_gemm_bf16_small_m_strided(const void* A_bf16, int32_t a_stride, int32_t a_col_offset, const void* B_bf16, void* C_out, int32_t M, int32_t N, int32_t K, int32_t out_is_f32, int32_t nt_weights, hipStream_t stream) {
    sybila::kernels::active_ops().gemm_bf16_small_m_strided(A_bf16, a_stride, a_col_offset, B_bf16, C_out, M, N, K, out_is_f32, nt_weights, stream);
}

void sybila_gemm_mxfp8_small_m(const void* A_bf16, const uint8_t* W_fp8_u8, const uint8_t* W_scale_u8, void* C_out, int32_t M, int32_t N, int32_t K, int32_t out_is_f32, int32_t act_mode, float act_param, int32_t nt_weights, hipStream_t stream) {
    sybila::kernels::active_ops().gemm_mxfp8_small_m(A_bf16, W_fp8_u8, W_scale_u8, C_out, M, N, K, out_is_f32, act_mode, act_param, nt_weights, stream);
}

void sybila_dequant_mxfp8_to_bf16(const uint8_t* w_fp8, const uint8_t* scale_e8m0, void* out_bf16, int32_t N, int32_t K, int32_t scale_is_block2d, hipStream_t stream) {
    sybila::kernels::active_ops().dequant_mxfp8_to_bf16(w_fp8, scale_e8m0, out_bf16, N, K, scale_is_block2d, stream);
}

void sybila_prepack_mxfp8_nt1(const void* w_in, const void* s_in, void* w_out, void* s_out, int32_t N, int32_t K, hipStream_t stream) {
    sybila::kernels::active_ops().prepack_mxfp8_nt1(w_in, s_in, w_out, s_out, N, K, stream);
}

void sybila_prepack_mxfp8_nt2(const void* w_in, const void* s_in, void* w_out, void* s_out, int32_t N, int32_t K, hipStream_t stream) {
    sybila::kernels::active_ops().prepack_mxfp8_nt2(w_in, s_in, w_out, s_out, N, K, stream);
}

void sybila_dequant_mxfp8_packed_to_bf16(const void* w_packed, const void* s_packed, void* out_bf16, int32_t N, int32_t K, int32_t layout_nt, hipStream_t stream) {
    sybila::kernels::active_ops().dequant_mxfp8_packed_to_bf16(w_packed, s_packed, out_bf16, N, K, layout_nt, stream);
}

void sybila_gemm_mxfp8_packed_medm(const void* x_bf16, const void* w_packed, const void* s_packed, void* out_ptr, int32_t M, int32_t N, int32_t K, int32_t layout_nt, int32_t out_is_f32, hipStream_t stream) {
    sybila::kernels::active_ops().gemm_mxfp8_packed_medm(x_bf16, w_packed, s_packed, out_ptr, M, N, K, layout_nt, out_is_f32, stream);
}

void sybila_prepack_mxfp4_unified(const void* w_in, const void* s_in, void* w_out, void* s_out, int32_t E, int32_t N, int32_t K, hipStream_t stream) {
    sybila::kernels::active_ops().prepack_mxfp4_unified(w_in, s_in, w_out, s_out, E, N, K, stream);
}

void sybila_prepack_bf16_p16(const void* w_in, void* w_out, int32_t N, int32_t K, hipStream_t stream) {
    sybila::kernels::active_ops().prepack_bf16_p16(w_in, w_out, N, K, stream);
}

void sybila_dsv41_router_topk_plan(const float* router_partial_f32, const float* bias_f32, int32_t* topk_ids, float* topk_weights, int32_t* exp_ids, int32_t* grp_offs, int32_t* grp_cnts, int32_t* order, int32_t* exp_counts, int32_t* exp_offsets, int32_t T, int32_t E, int32_t topk, int32_t n_splits, int32_t tile_m, int32_t max_tiles, float routed_scale, hipStream_t stream) {
    sybila::kernels::active_ops().dsv41_router_topk_plan(router_partial_f32, bias_f32, topk_ids, topk_weights, exp_ids, grp_offs, grp_cnts, order, exp_counts, exp_offsets, T, E, topk, n_splits, tile_m, max_tiles, routed_scale, stream);
}

void sybila_dsv41_reduce_splitk_wqa_qkv_norm_swa(const float* partial_f32, const void* q_norm_w, const void* kv_norm_w, void* q_out_bf16, void* kv_out_bf16, void* swa_cache, const int64_t* swa_slots, const int64_t* positions, const float* cos_sin, int32_t M, int32_t n_splits, int32_t block_size, int64_t blk_stride, int64_t cs_stride, float q_eps, float kv_eps, hipStream_t stream) {
    sybila::kernels::active_ops().dsv41_reduce_splitk_wqa_qkv_norm_swa(partial_f32, q_norm_w, kv_norm_w, q_out_bf16, kv_out_bf16, swa_cache, swa_slots, positions, cos_sin, M, n_splits, block_size, blk_stride, cs_stride, q_eps, kv_eps, stream);
}

void sybila_dsv41_reduce_splitk_dspark_ctx_kv_3layer(const float* partial_f32, const void* kv_norm0, const void* kv_norm1, const void* kv_norm2, void* swa0, void* swa1, void* swa2, const int64_t* swa_slots, const int64_t* positions, const float* cos_sin, int32_t M, int32_t n_splits, int32_t block_size, int64_t blk_stride, int64_t cs_stride, float eps, hipStream_t stream) {
    sybila::kernels::active_ops().dsv41_reduce_splitk_dspark_ctx_kv_3layer(partial_f32, kv_norm0, kv_norm1, kv_norm2, swa0, swa1, swa2, swa_slots, positions, cos_sin, M, n_splits, block_size, blk_stride, cs_stride, eps, stream);
}

void sybila_lm_head_greedy_argmax_f32(const void* x_bf16, const void* lm_head_bf16, uint64_t* row_best_u64, int32_t num_tokens, int32_t hidden_size, int32_t vocab_local, int32_t vocab_offset, hipStream_t stream) {
    sybila::kernels::active_ops().lm_head_greedy_argmax_f32(x_bf16, lm_head_bf16, row_best_u64, num_tokens, hidden_size, vocab_local, vocab_offset, stream);
}

void sybila_lm_head_logits_f32(const void* x_bf16, const void* lm_head_bf16, float* out_logits_f32, int32_t num_tokens, int32_t hidden_size, int32_t vocab_local, hipStream_t stream) {
    sybila::kernels::active_ops().lm_head_logits_f32(x_bf16, lm_head_bf16, out_logits_f32, num_tokens, hidden_size, vocab_local, stream);
}

void sybila_lm_head_mxfp8_greedy_argmax_f32(const void* x_bf16, const uint8_t* lm_head_fp8_u8, const uint8_t* lm_head_scale_u8, uint64_t* row_best_u64, int32_t num_tokens, int32_t hidden_size, int32_t vocab_local, int32_t vocab_offset, hipStream_t stream) {
    sybila::kernels::active_ops().lm_head_mxfp8_greedy_argmax_f32(x_bf16, lm_head_fp8_u8, lm_head_scale_u8, row_best_u64, num_tokens, hidden_size, vocab_local, vocab_offset, stream);
}

void sybila_lm_head_mxfp8_logits_f32(const void* x_bf16, const uint8_t* lm_head_fp8_u8, const uint8_t* lm_head_scale_u8, float* out_logits_f32, int32_t num_tokens, int32_t hidden_size, int32_t vocab_local, hipStream_t stream) {
    sybila::kernels::active_ops().lm_head_mxfp8_logits_f32(x_bf16, lm_head_fp8_u8, lm_head_scale_u8, out_logits_f32, num_tokens, hidden_size, vocab_local, stream);
}

void sybila_moe_router_topk(const void* x_bf16, const void* gate_w_bf16, const float* router_biases_f32, int32_t* topk_ids, float* topk_weights, int32_t num_tokens, int32_t hidden_size, int32_t num_experts, int32_t topk, int32_t score_mode, int32_t norm_topk_prob, float routed_scale, hipStream_t stream) {
    sybila::kernels::active_ops().moe_router_topk(x_bf16, gate_w_bf16, router_biases_f32, topk_ids, topk_weights, num_tokens, hidden_size, num_experts, topk, score_mode, norm_topk_prob, routed_scale, stream);
}

void sybila_moe_router_topk10_down_fused(const void* x_bf16, const void* gate_w_bf16, const void* down_w_bf16, const float* router_biases_f32, float* logits_scratch_f32, int32_t* topk_ids, float* topk_weights, void* x_latent_bf16, int32_t* done_cnt_i32, int32_t num_tokens, float routed_scale, hipStream_t stream) {
    sybila::kernels::active_ops().moe_router_topk10_down_fused(x_bf16, gate_w_bf16, down_w_bf16, router_biases_f32, logits_scratch_f32, topk_ids, topk_weights, x_latent_bf16, done_cnt_i32, num_tokens, routed_scale, stream);
}

void sybila_moe_plan_groups(const int32_t* topk_ids, int32_t num_tokens, int32_t topk, int32_t num_experts, int32_t* exp_counts, int32_t* exp_offsets, int32_t* sorted_slots, int32_t* tile_exp_id, int32_t* tile_start, int32_t* tile_count, int32_t* num_tiles_out, int32_t tile_m, hipStream_t stream) {
    sybila::kernels::active_ops().moe_plan_groups(topk_ids, num_tokens, topk, num_experts, exp_counts, exp_offsets, sorted_slots, tile_exp_id, tile_start, tile_count, num_tiles_out, tile_m, stream);
}

void sybila_moe_mxfp4_w1(const void* x_bf16, const uint8_t* w1_u8, const uint8_t* s1_u8, const int32_t* topk_ids, void* inter_bf16, int32_t num_tokens, int32_t in_dim, int32_t inter_local, int32_t topk, int32_t act_mode, float act_param, hipStream_t stream) {
    sybila::kernels::active_ops().moe_mxfp4_w1(x_bf16, w1_u8, s1_u8, topk_ids, inter_bf16, num_tokens, in_dim, inter_local, topk, act_mode, act_param, stream);
}

void sybila_moe_mxfp4_w2_reduce(const void* inter_bf16, const uint8_t* w2_u8, const uint8_t* s2_u8, const int32_t* topk_ids, const float* topk_weights, float* out_f32, int32_t num_tokens, int32_t out_dim, int32_t inter_local, int32_t topk, hipStream_t stream) {
    sybila::kernels::active_ops().moe_mxfp4_w2_reduce(inter_bf16, w2_u8, s2_u8, topk_ids, topk_weights, out_f32, num_tokens, out_dim, inter_local, topk, stream);
}

void sybila_moe_mxfp4_grouped_w1(const void* x_bf16, const uint8_t* w1_u8, const uint8_t* s1_u8, const int32_t* sorted_slots, const int32_t* tile_exp_id, const int32_t* tile_start, const int32_t* tile_count, const int32_t* num_tiles_dev, int32_t max_tiles, void* inter_bf16, int32_t in_dim, int32_t inter_local, int32_t topk, int32_t act_mode, float act_param, hipStream_t stream) {
    sybila::kernels::active_ops().moe_mxfp4_grouped_w1(x_bf16, w1_u8, s1_u8, sorted_slots, tile_exp_id, tile_start, tile_count, num_tiles_dev, max_tiles, inter_bf16, in_dim, inter_local, topk, act_mode, act_param, stream);
}

void sybila_moe_mxfp4_grouped_w2_reduce(const void* inter_bf16, const uint8_t* w2_u8, const uint8_t* s2_u8, const int32_t* sorted_slots, const float* topk_weights, const int32_t* tile_exp_id, const int32_t* tile_start, const int32_t* tile_count, const int32_t* num_tiles_dev, int32_t max_tiles, float* out_f32, int32_t out_dim, int32_t inter_local, int32_t topk, hipStream_t stream) {
    sybila::kernels::active_ops().moe_mxfp4_grouped_w2_reduce(inter_bf16, w2_u8, s2_u8, sorted_slots, topk_weights, tile_exp_id, tile_start, tile_count, num_tiles_dev, max_tiles, out_f32, out_dim, inter_local, topk, stream);
}

void sybila_moe_fp8_g1_swiglu(const void* x_bf16, const uint8_t* w13_fp8, const float* s13_f32, const int32_t* topk_ids, void* inter_bf16, int32_t num_tokens, int32_t hidden_size, int32_t inter_local, int32_t n_sc_l, int32_t topk, hipStream_t stream) {
    sybila::kernels::active_ops().moe_fp8_g1_swiglu(x_bf16, w13_fp8, s13_f32, topk_ids, inter_bf16, num_tokens, hidden_size, inter_local, n_sc_l, topk, stream);
}

void sybila_moe_fp8_g2_reduce(const void* inter_bf16, const uint8_t* w2_fp8, const float* s2_f32, const int32_t* topk_ids, const float* topk_weights, float* out_f32, int32_t num_tokens, int32_t hidden_size, int32_t inter_local, int32_t n_sc_l, int32_t topk, hipStream_t stream) {
    sybila::kernels::active_ops().moe_fp8_g2_reduce(inter_bf16, w2_fp8, s2_f32, topk_ids, topk_weights, out_f32, num_tokens, hidden_size, inter_local, n_sc_l, topk, stream);
}

void sybila_moe_fp8_grouped_g1_swiglu(const void* x_bf16, const uint8_t* w13_fp8, const float* s13_f32, const int32_t* sorted_slots, const int32_t* tile_exp_id, const int32_t* tile_start, const int32_t* tile_count, const int32_t* num_tiles_dev, int32_t max_tiles, void* inter_bf16, int32_t hidden_size, int32_t inter_local, int32_t n_sc_l, int32_t topk, hipStream_t stream) {
    sybila::kernels::active_ops().moe_fp8_grouped_g1_swiglu(x_bf16, w13_fp8, s13_f32, sorted_slots, tile_exp_id, tile_start, tile_count, num_tiles_dev, max_tiles, inter_bf16, hidden_size, inter_local, n_sc_l, topk, stream);
}

void sybila_moe_fp8_grouped_g2_reduce(const void* inter_bf16, const uint8_t* w2_fp8, const float* s2_f32, const int32_t* sorted_slots, const float* topk_weights, const int32_t* tile_exp_id, const int32_t* tile_start, const int32_t* tile_count, const int32_t* num_tiles_dev, int32_t max_tiles, float* out_f32, int32_t hidden_size, int32_t inter_local, int32_t n_sc_l, int32_t topk, hipStream_t stream) {
    sybila::kernels::active_ops().moe_fp8_grouped_g2_reduce(inter_bf16, w2_fp8, s2_f32, sorted_slots, topk_weights, tile_exp_id, tile_start, tile_count, num_tiles_dev, max_tiles, out_f32, hidden_size, inter_local, n_sc_l, topk, stream);
}

void sybila_shared_expert_gate_mul(const void* x_bf16, const void* gate_w_bf16, void* shared_out_bf16, int32_t num_tokens, int32_t hidden_size, hipStream_t stream) {
    sybila::kernels::active_ops().shared_expert_gate_mul(x_bf16, gate_w_bf16, shared_out_bf16, num_tokens, hidden_size, stream);
}

void sybila_shared_expert_fused_bf16(const void* x_bf16, const void* shared_gu_bf16, const void* shared_dn_bf16, const void* shared_gate_bf16, void* inter_scratch, void* shared_out_bf16, int32_t num_tokens, int32_t hidden_size, int32_t inter_local, hipStream_t stream) {
    sybila::kernels::active_ops().shared_expert_fused_bf16(x_bf16, shared_gu_bf16, shared_dn_bf16, shared_gate_bf16, inter_scratch, shared_out_bf16, num_tokens, hidden_size, inter_local, stream);
}

void sybila_rmsnorm_bf16(const void* x_bf16, const void* weight_bf16, void* out_bf16, int32_t num_tokens, int32_t dim, float eps, hipStream_t stream) {
    sybila::kernels::active_ops().rmsnorm_bf16(x_bf16, weight_bf16, out_bf16, num_tokens, dim, eps, stream);
}

void sybila_gemma_rmsnorm_bf16(const void* x_bf16, const void* weight_bf16, void* out_bf16, int32_t num_tokens, int32_t total_dim, int32_t group_size, float eps, hipStream_t stream) {
    sybila::kernels::active_ops().gemma_rmsnorm_bf16(x_bf16, weight_bf16, out_bf16, num_tokens, total_dim, group_size, eps, stream);
}

void sybila_layernorm_bf16(const void* x_bf16, const void* weight_bf16, const void* bias_bf16, void* out_bf16, int32_t num_tokens, int32_t dim, float eps, hipStream_t stream) {
    sybila::kernels::active_ops().layernorm_bf16(x_bf16, weight_bf16, bias_bf16, out_bf16, num_tokens, dim, eps, stream);
}

void sybila_residual_add_rmsnorm_bf16(const void* x_bf16, const void* extra_bf16, const void* residual_in_bf16, const void* weight_bf16, void* residual_out_bf16, void* normed_out_bf16, int32_t num_tokens, int32_t hidden_size, float eps, hipStream_t stream) {
    sybila::kernels::active_ops().residual_add_rmsnorm_bf16(x_bf16, extra_bf16, residual_in_bf16, weight_bf16, residual_out_bf16, normed_out_bf16, num_tokens, hidden_size, eps, stream);
}

void sybila_clamped_relu2_bf16(const void* x_bf16, void* out_bf16, int64_t num_elements, float clamp_scale, hipStream_t stream) {
    sybila::kernels::active_ops().clamped_relu2_bf16(x_bf16, out_bf16, num_elements, clamp_scale, stream);
}

void sybila_swiglu_bf16(const void* gate_up_bf16, void* out_bf16, int32_t num_tokens, int32_t inter_dim, float swiglu_limit, hipStream_t stream) {
    sybila::kernels::active_ops().swiglu_bf16(gate_up_bf16, out_bf16, num_tokens, inter_dim, swiglu_limit, stream);
}

void sybila_embed_init_wide_3x(const int32_t* input_ids, const void* embed_weight, const void* visual_embeds_bf16, const int32_t* vis_map, void* streams_out_bf16, int32_t num_tokens, int32_t hidden_size, int32_t vocab_size, hipStream_t stream) {
    sybila::kernels::active_ops().embed_init_wide_3x(input_ids, embed_weight, visual_embeds_bf16, vis_map, streams_out_bf16, num_tokens, hidden_size, vocab_size, stream);
}

void sybila_embed_widen_4x_norm(const int32_t* input_ids, const void* embed_weight, const void* visual_embeds_bf16, const int32_t* vis_map, void* h_out_bf16, const void* l0_hc_norm_w, void* h_norm_out_bf16, int32_t num_tokens, int32_t hidden_size, int32_t vocab_size, float eps, hipStream_t stream) {
    sybila::kernels::active_ops().embed_widen_4x_norm(input_ids, embed_weight, visual_embeds_bf16, vis_map, h_out_bf16, l0_hc_norm_w, h_norm_out_bf16, num_tokens, hidden_size, vocab_size, eps, stream);
}

void sybila_vocab_parallel_embed_bf16(const int32_t* input_ids, const void* embed_weight_bf16, void* out_bf16, int32_t num_tokens, int32_t hidden_size, int32_t vocab_start, int32_t vocab_end, hipStream_t stream) {
    sybila::kernels::active_ops().vocab_parallel_embed_bf16(input_ids, embed_weight_bf16, out_bf16, num_tokens, hidden_size, vocab_start, vocab_end, stream);
}

void sybila_wide_read_rmsnorm(const void* streams_bf16, const void* read_logit_bf16, const void* norm_w_bf16, void* out_bf16, int32_t num_tokens, int32_t hidden_size, float eps, hipStream_t stream) {
    sybila::kernels::active_ops().wide_read_rmsnorm(streams_bf16, read_logit_bf16, norm_w_bf16, out_bf16, num_tokens, hidden_size, eps, stream);
}

void sybila_wide_dual_read_rmsnorm(const void* streams_bf16, const void* read_logit1_bf16, const void* norm_w1_bf16, void* out1_bf16, const void* read_logit2_bf16, const void* norm_w2_bf16, void* out2_bf16, int32_t num_tokens, int32_t hidden_size, float eps, hipStream_t stream) {
    sybila::kernels::active_ops().wide_dual_read_rmsnorm(streams_bf16, read_logit1_bf16, norm_w1_bf16, out1_bf16, read_logit2_bf16, norm_w2_bf16, out2_bf16, num_tokens, hidden_size, eps, stream);
}

void sybila_wide_write(const void* streams_in_bf16, const void* update_bf16, const void* extra_update_bf16, const void* write_logit_bf16, const void* retention_logit_bf16, void* streams_out_bf16, int32_t num_tokens, int32_t hidden_size, float max_forget, hipStream_t stream) {
    sybila::kernels::active_ops().wide_write(streams_in_bf16, update_bf16, extra_update_bf16, write_logit_bf16, retention_logit_bf16, streams_out_bf16, num_tokens, hidden_size, max_forget, stream);
}

void sybila_mtp_input_shard_norm(const int32_t* next_ids, const void* embed_weight, const void* visual_embeds_bf16, const int32_t* vis_map, const void* target_hidden_bf16, const void* norm_e_w_bf16, const void* norm_h_w_bf16, void* out_local_bf16, int32_t num_tokens, int32_t hidden_size, int32_t vocab_size, int32_t tp_rank, int32_t tp_size, float eps, hipStream_t stream) {
    sybila::kernels::active_ops().mtp_input_shard_norm(next_ids, embed_weight, visual_embeds_bf16, vis_map, target_hidden_bf16, norm_e_w_bf16, norm_h_w_bf16, out_local_bf16, num_tokens, hidden_size, vocab_size, tp_rank, tp_size, eps, stream);
}

void sybila_hc_mix_down_inj(const void* h_norm_bf16, const void* w_down_inj, void* d_out_bf16, float* inj_out_f32, int32_t num_tokens, hipStream_t stream) {
    sybila::kernels::active_ops().hc_mix_down_inj(h_norm_bf16, w_down_inj, d_out_bf16, inj_out_f32, num_tokens, stream);
}

void sybila_hc_mix_up_reduce(const void* d_bf16, const void* h_norm_bf16, const void* w_up_bf16, void* mixed_out_bf16, int32_t num_tokens, hipStream_t stream) {
    sybila::kernels::active_ops().hc_mix_up_reduce(d_bf16, h_norm_bf16, w_up_bf16, mixed_out_bf16, num_tokens, stream);
}

void sybila_hc_mix_down_inj_post_gemm(const void* down_inj_gemm_bf16, int32_t stride_n, void* d_out_bf16, float* inj_out_f32, int32_t num_tokens, hipStream_t stream) {
    sybila::kernels::active_ops().hc_mix_down_inj_post_gemm(down_inj_gemm_bf16, stride_n, d_out_bf16, inj_out_f32, num_tokens, stream);
}

void sybila_hc_inj_4row_bf16(const void* h_norm_bf16, const void* w_inj_4x8192_bf16, float* inj_out_f32, int32_t num_tokens, hipStream_t stream) {
    sybila::kernels::active_ops().hc_inj_4row_bf16(h_norm_bf16, w_inj_4x8192_bf16, inj_out_f32, num_tokens, stream);
}

void sybila_hc_mix_up_reduce_post_gemm(const void* up_gemm_bf16, const void* h_norm_bf16, void* mixed_out_bf16, int32_t num_tokens, hipStream_t stream) {
    sybila::kernels::active_ops().hc_mix_up_reduce_post_gemm(up_gemm_bf16, h_norm_bf16, mixed_out_bf16, num_tokens, stream);
}

void sybila_qwen4_mtp_input_fuse(const int32_t* next_ids, const void* embed_weight, const void* visual_embeds_bf16, const int32_t* vis_map, const void* hc_hidden_bf16, const void* norm_embed_w, const void* norm_hidden_w, const void* fc_embed_w, const void* fc_hidden_w, void* scratch_embed_bf16, void* scratch_hn_bf16, void* h_out_bf16, const void* mtp_attn_hc_norm_w, void* h_norm_out_bf16, int32_t num_tokens, int32_t vocab_size, hipStream_t stream) {
    sybila::kernels::active_ops().qwen4_mtp_input_fuse(next_ids, embed_weight, visual_embeds_bf16, vis_map, hc_hidden_bf16, norm_embed_w, norm_hidden_w, fc_embed_w, fc_hidden_w, scratch_embed_bf16, scratch_hn_bf16, h_out_bf16, mtp_attn_hc_norm_w, h_norm_out_bf16, num_tokens, vocab_size, stream);
}

void sybila_qwen4_mtp_pre_fc_norms(const int32_t* next_ids, const void* embed_weight, const void* visual_embeds_bf16, const int32_t* vis_map, const void* hc_hidden_bf16, const void* norm_embed_w, const void* norm_hidden_w, void* out_embed_norm_bf16, void* out_hn_norm_bf16, int32_t num_tokens, int32_t vocab_size, hipStream_t stream) {
    sybila::kernels::active_ops().qwen4_mtp_pre_fc_norms(next_ids, embed_weight, visual_embeds_bf16, vis_map, hc_hidden_bf16, norm_embed_w, norm_hidden_w, out_embed_norm_bf16, out_hn_norm_bf16, num_tokens, vocab_size, stream);
}

void sybila_qwen4_mtp_broadcast_add_norm(const void* fc_embed_out_bf16, const void* fc_hidden_out_bf16, void* h_out_bf16, const void* mtp_attn_hc_norm_w, void* h_norm_out_bf16, int32_t num_tokens, hipStream_t stream) {
    sybila::kernels::active_ops().qwen4_mtp_broadcast_add_norm(fc_embed_out_bf16, fc_hidden_out_bf16, h_out_bf16, mtp_attn_hc_norm_w, h_norm_out_bf16, num_tokens, stream);
}

void sybila_mhc_broadcast_and_rmsnorm(const void* x_bf16, const void* norm_w_bf16, void* residual_4h_bf16, void* out_normed_bf16, float* pre_mix_out, int32_t num_tokens, int32_t hidden_size, float eps, hipStream_t stream) {
    sybila::kernels::active_ops().mhc_broadcast_and_rmsnorm(x_bf16, norm_w_bf16, residual_4h_bf16, out_normed_bf16, pre_mix_out, num_tokens, hidden_size, eps, stream);
}

void sybila_mhc_prenorm_sinkhorn(const void* x_4h_bf16, const float* fn_w_f32, const float* hc_scale_f32, const float* hc_base_f32, float* partial_f32, uint32_t* done_cnt, float* pre_out, float* post_out, float* comb_out, int32_t num_tokens, int32_t k_dim, int32_t g_sp, float rms_eps, float hc_pre_eps, float hc_sinkhorn_eps, float hc_post_mult, int32_t sinkhorn_repeat, hipStream_t stream) {
    sybila::kernels::active_ops().mhc_prenorm_sinkhorn(x_4h_bf16, fn_w_f32, hc_scale_f32, hc_base_f32, partial_f32, done_cnt, pre_out, post_out, comb_out, num_tokens, k_dim, g_sp, rms_eps, hc_pre_eps, hc_sinkhorn_eps, hc_post_mult, sinkhorn_repeat, stream);
}

void sybila_mhc_post_only_bf16(const void* residual_in, const void* sublayer_out, const float* post_mix, const float* comb_mix, void* residual_out, int32_t num_tokens, int32_t hidden_size, hipStream_t stream) {
    sybila::kernels::active_ops().mhc_post_only_bf16(residual_in, sublayer_out, post_mix, comb_mix, residual_out, num_tokens, hidden_size, stream);
}

void sybila_mhc_aux_mean_store_bf16(const void* residual_4h_bf16, void* aux_staging_3h_bf16, int32_t num_tokens, int32_t hidden_size, int32_t aux_slot, hipStream_t stream) {
    sybila::kernels::active_ops().mhc_aux_mean_store_bf16(residual_4h_bf16, aux_staging_3h_bf16, num_tokens, hidden_size, aux_slot, stream);
}

void sybila_transpose_groups_bf16(const void* src_bf16, void* dst_bf16, int32_t T, int32_t G, int32_t D, int32_t to_group_major, hipStream_t stream) {
    sybila::kernels::active_ops().transpose_groups_bf16(src_bf16, dst_bf16, T, G, D, to_group_major, stream);
}

void sybila_gather_selected_rows_bf16(const void* src_bf16, const int32_t* num_accepted, void* dst_bf16, int32_t num_reqs, int32_t mtp_k, int32_t row_dim, hipStream_t stream) {
    sybila::kernels::active_ops().gather_selected_rows_bf16(src_bf16, num_accepted, dst_bf16, num_reqs, mtp_k, row_dim, stream);
}

void sybila_gather_logits_f32(const SybilaLogitsPeers* peers, float* full_logits_f32, int32_t num_tokens, hipStream_t stream) {
    sybila::kernels::active_ops().gather_logits_f32(peers, full_logits_f32, num_tokens, stream);
}

void sybila_apply_penalties_and_filter_probs(float* full_logits_f32, int32_t* out_argmax, const uint32_t* prompt_seen_bits, const uint16_t* gen_token_counts, const SybilaSlotSamplingDesc* slot_descs, const int32_t* req_slots, const int32_t* lookahead_ids, int32_t lookahead_stride, int32_t lookahead_offset, int32_t fixed_lookahead_n, int32_t num_reqs, int32_t rows_per_req, int32_t vocab_size, hipStream_t stream) {
    sybila::kernels::active_ops().apply_penalties_and_filter_probs(full_logits_f32, out_argmax, prompt_seen_bits, gen_token_counts, slot_descs, req_slots, lookahead_ids, lookahead_stride, lookahead_offset, fixed_lookahead_n, num_reqs, rows_per_req, vocab_size, stream);
}

void sybila_sample_and_record_tokens(const float* probs_f32, const int32_t* argmax_ids, const SybilaSlotSamplingDesc* slot_descs, const int32_t* req_slots, int32_t* out_sampled_ids, float* dst_draft_probs, int32_t draft_step_k, int32_t max_spec_k, uint16_t* gen_token_counts, uint32_t rng_tag, int32_t num_reqs, int32_t vocab_size, hipStream_t stream) {
    sybila::kernels::active_ops().sample_and_record_tokens(probs_f32, argmax_ids, slot_descs, req_slots, out_sampled_ids, dst_draft_probs, draft_step_k, max_spec_k, gen_token_counts, rng_tag, num_reqs, vocab_size, stream);
}

void sybila_mtp_speculative_verify_rank0(const float* target_probs_f32, const int32_t* target_argmax, const float* draft_probs_f32, const int32_t* step_input_ids, const SybilaSlotSamplingDesc* slot_descs, const int32_t* req_slots, uint16_t* gen_token_counts, int32_t* out_emitted_ids, int32_t* out_num_accepted, int32_t num_reqs, int32_t mtp_k, int32_t max_spec_k, int32_t vocab_size, hipStream_t stream) {
    sybila::kernels::active_ops().mtp_speculative_verify_rank0(target_probs_f32, target_argmax, draft_probs_f32, step_input_ids, slot_descs, req_slots, gen_token_counts, out_emitted_ids, out_num_accepted, num_reqs, mtp_k, max_spec_k, vocab_size, stream);
}

void sybila_mtp_verify_and_commit(const int32_t* target_preds, const int32_t* step_input_ids, const int64_t* step_positions, const int32_t* req_slots, const int32_t* block_table, int32_t bt_stride, int32_t kv_block_size, int32_t state_pool_slots, int32_t* committed_slot, int32_t* req_seq_lens, int32_t* out_emitted_ids, int32_t* out_num_accepted, int32_t* mtp_ext_ids, int64_t* mtp_ext_pos, int64_t* mtp_ext_kv_slots, int32_t* next_anchor_ids, int32_t num_reqs, int32_t mtp_k, hipStream_t stream) {
    sybila::kernels::active_ops().mtp_verify_and_commit(target_preds, step_input_ids, step_positions, req_slots, block_table, bt_stride, kv_block_size, state_pool_slots, committed_slot, req_seq_lens, out_emitted_ids, out_num_accepted, mtp_ext_ids, mtp_ext_pos, mtp_ext_kv_slots, next_anchor_ids, num_reqs, mtp_k, stream);
}

void sybila_mtp_commit_from_decisions(const int32_t* decided_emitted_ids, const int32_t* decided_num_accepted, const int64_t* step_positions, const int32_t* req_slots, const int32_t* block_table, int32_t bt_stride, int32_t kv_block_size, int32_t state_pool_slots, int32_t* committed_slot, int32_t* req_seq_lens, int32_t* out_emitted_ids, int32_t* out_num_accepted, int32_t* mtp_ext_ids, int64_t* mtp_ext_pos, int64_t* mtp_ext_kv_slots, int32_t* next_anchor_ids, int32_t num_reqs, int32_t mtp_k, hipStream_t stream) {
    sybila::kernels::active_ops().mtp_commit_from_decisions(decided_emitted_ids, decided_num_accepted, step_positions, req_slots, block_table, bt_stride, kv_block_size, state_pool_slots, committed_slot, req_seq_lens, out_emitted_ids, out_num_accepted, mtp_ext_ids, mtp_ext_pos, mtp_ext_kv_slots, next_anchor_ids, num_reqs, mtp_k, stream);
}

void sybila_mtp_select_extend_seed(const int32_t* mtp_ext_preds, const void* mtp_ext_h, const int32_t* num_accepted, const int32_t* req_slots, const int32_t* req_seq_lens, const int32_t* block_table, int32_t bt_stride, int32_t kv_block_size, int32_t state_dim, int32_t* draft_tokens, int32_t* mtp_cur_ids, int64_t* mtp_cur_pos, int64_t* mtp_cur_kv_slots, void* mtp_cur_h, int32_t num_reqs, int32_t mtp_k, hipStream_t stream) {
    sybila::kernels::active_ops().mtp_select_extend_seed(mtp_ext_preds, mtp_ext_h, num_accepted, req_slots, req_seq_lens, block_table, bt_stride, kv_block_size, state_dim, draft_tokens, mtp_cur_ids, mtp_cur_pos, mtp_cur_kv_slots, mtp_cur_h, num_reqs, mtp_k, stream);
}

void sybila_mtp_select_extend_seed_from_step_preds(const int32_t* mtp_step_preds, const void* mtp_ext_h, const int32_t* num_accepted, const int32_t* req_slots, const int32_t* req_seq_lens, const int32_t* block_table, int32_t bt_stride, int32_t kv_block_size, int32_t state_dim, int32_t* draft_tokens, int32_t* mtp_cur_ids, int64_t* mtp_cur_pos, int64_t* mtp_cur_kv_slots, void* mtp_cur_h, int32_t num_reqs, int32_t mtp_k, hipStream_t stream) {
    sybila::kernels::active_ops().mtp_select_extend_seed_from_step_preds(mtp_step_preds, mtp_ext_h, num_accepted, req_slots, req_seq_lens, block_table, bt_stride, kv_block_size, state_dim, draft_tokens, mtp_cur_ids, mtp_cur_pos, mtp_cur_kv_slots, mtp_cur_h, num_reqs, mtp_k, stream);
}

void sybila_mtp_advance_draft_step(const int32_t* mtp_step_preds, const int32_t* req_slots, const int32_t* block_table, int32_t bt_stride, int32_t kv_block_size, int32_t* draft_tokens, int32_t* mtp_cur_ids, int64_t* mtp_cur_pos, int64_t* mtp_cur_kv_slots, int32_t draft_step_idx, int32_t num_reqs, int32_t mtp_k, hipStream_t stream) {
    sybila::kernels::active_ops().mtp_advance_draft_step(mtp_step_preds, req_slots, block_table, bt_stride, kv_block_size, draft_tokens, mtp_cur_ids, mtp_cur_pos, mtp_cur_kv_slots, draft_step_idx, num_reqs, mtp_k, stream);
}

void sybila_prepare_next_step_and_publish(const int32_t* next_anchor_ids, const int32_t* draft_tokens, const int32_t* emitted_ids, const int32_t* num_accepted, const int32_t* req_slots, const int32_t* req_seq_lens, const int32_t* block_table, int32_t bt_stride, int32_t kv_block_size, int32_t* step_input_ids, int64_t* step_positions, int64_t* step_kv_slots, int32_t* step_tok_req_slot, const int32_t* eos_ids, int32_t num_eos, int32_t* pinned_ring_toks, int32_t* pinned_ring_nacc, uint64_t* pinned_ring_seq, uint32_t* device_stop_flag, uint64_t* dev_ring_seq, int32_t num_reqs, int32_t max_reqs_stride, int32_t max_spec_stride, int32_t mtp_k, hipStream_t stream) {
    sybila::kernels::active_ops().prepare_next_step_and_publish(next_anchor_ids, draft_tokens, emitted_ids, num_accepted, req_slots, req_seq_lens, block_table, bt_stride, kv_block_size, step_input_ids, step_positions, step_kv_slots, step_tok_req_slot, eos_ids, num_eos, pinned_ring_toks, pinned_ring_nacc, pinned_ring_seq, device_stop_flag, dev_ring_seq, num_reqs, max_reqs_stride, max_spec_stride, mtp_k, stream);
}

void sybila_advance_rng_steps(SybilaSlotSamplingDesc* slot_descs, const int32_t* req_slots, int32_t num_reqs, hipStream_t stream) {
    sybila::kernels::active_ops().advance_rng_steps(slot_descs, req_slots, num_reqs, stream);
}

void sybila_penalty_commit_sampled(const int32_t* emitted_ids, const int32_t* num_accepted, const int32_t* req_slots, uint16_t* gen_token_counts, int32_t num_reqs, int32_t max_spec_stride, int32_t vocab_size, hipStream_t stream) {
    sybila::kernels::active_ops().penalty_commit_sampled(emitted_ids, num_accepted, req_slots, gen_token_counts, num_reqs, max_spec_stride, vocab_size, stream);
}

void sybila_gdp_fused_conv_householder(const void* qkvz_ab_bf16, int32_t in_proj_rows, const void* conv1d_w_bf16, const float* neg_exp_A_f32, const float* dt_bias_f32, const int32_t* req_slots, const int32_t* q_start_loc, int32_t num_reqs, int32_t qlen_uniform, int32_t heads_local, int32_t state_pool_slots, void* conv_state_pool, float* ssm_state_pool, const int32_t* committed_slot, int32_t prefill_mode, void* core_out_bf16, hipStream_t stream) {
    sybila::kernels::active_ops().gdp_fused_conv_householder(qkvz_ab_bf16, in_proj_rows, conv1d_w_bf16, neg_exp_A_f32, dt_bias_f32, req_slots, q_start_loc, num_reqs, qlen_uniform, heads_local, state_pool_slots, conv_state_pool, ssm_state_pool, committed_slot, prefill_mode, core_out_bf16, stream);
}

size_t sybila_gdp_chunkwise_scratch_bytes(int32_t max_tokens, int32_t heads_local) {
    return sybila::kernels::active_ops().gdp_chunkwise_scratch_bytes(max_tokens, heads_local);
}

void sybila_gdp_chunkwise_prefill(const void* qkvz_ab_bf16, int32_t in_proj_rows, const void* conv1d_w_bf16, const float* neg_exp_A_f32, const float* dt_bias_f32, int32_t req_slot, int32_t seq_len, int32_t heads_local, int32_t state_pool_slots, void* conv_state_pool, float* ssm_state_pool, const int32_t* committed_slot, int32_t prefill_mode, void* scratch_dev, void* core_out_bf16, hipStream_t stream) {
    sybila::kernels::active_ops().gdp_chunkwise_prefill(qkvz_ab_bf16, in_proj_rows, conv1d_w_bf16, neg_exp_A_f32, dt_bias_f32, req_slot, seq_len, heads_local, state_pool_slots, conv_state_pool, ssm_state_pool, committed_slot, prefill_mode, scratch_dev, core_out_bf16, stream);
}

void sybila_gdp_gated_rmsnorm_silu(const void* core_out_bf16, const void* qkvz_ab_bf16, int32_t in_proj_rows, int32_t z_col_offset, const void* o_norm_w_bf16, void* out_bf16, int32_t num_tokens, int32_t heads_local, float eps, hipStream_t stream) {
    sybila::kernels::active_ops().gdp_gated_rmsnorm_silu(core_out_bf16, qkvz_ab_bf16, in_proj_rows, z_col_offset, o_norm_w_bf16, out_bf16, num_tokens, heads_local, eps, stream);
}

void sybila_gdp_gated_rmsnorm_oproj_fused(const void* core_out_bf16, const void* qkvz_ab_bf16, int32_t in_proj_rows, int32_t z_col_offset, const void* o_norm_w_bf16, const void* o_proj_bf16, void* out_bf16, int32_t num_tokens, int32_t heads_local, int32_t hidden_size, float eps, hipStream_t stream) {
    sybila::kernels::active_ops().gdp_gated_rmsnorm_oproj_fused(core_out_bf16, qkvz_ab_bf16, in_proj_rows, z_col_offset, o_norm_w_bf16, o_proj_bf16, out_bf16, num_tokens, heads_local, hidden_size, eps, stream);
}

void sybila_dsa_kv_insert(const void* qkv_bf16, int32_t qkv_rows, const int64_t* kv_slots, void* kv_cache, void* q_out_bf16, int32_t num_tokens, int32_t q_heads_local, int32_t kv_fp8, hipStream_t stream) {
    sybila::kernels::active_ops().dsa_kv_insert(qkv_bf16, qkv_rows, kv_slots, kv_cache, q_out_bf16, num_tokens, q_heads_local, kv_fp8, stream);
}

void sybila_dsa_indexer_k_insert(const void* wk_weights_bf16, int32_t stride_cols, const void* k_norm_w_bf16, const void* k_norm_b_bf16, const int64_t* kv_slots, void* idx_k_cache, int32_t num_tokens, float eps, int32_t idx_fp8, hipStream_t stream) {
    sybila::kernels::active_ops().dsa_indexer_k_insert(wk_weights_bf16, stride_cols, k_norm_w_bf16, k_norm_b_bf16, kv_slots, idx_k_cache, num_tokens, eps, idx_fp8, stream);
}

void sybila_dsa_indexer_select_topk(const void* q_idx_bf16, const void* wk_weights_bf16, int32_t stride_cols, const int64_t* positions, const int32_t* token_to_req_slot, const int32_t* block_table, int32_t bt_stride, const void* idx_k_cache, int32_t* out_topk_indices, void* split_scratch, int32_t num_tokens, int32_t idx_fp8, hipStream_t stream) {
    sybila::kernels::active_ops().dsa_indexer_select_topk(q_idx_bf16, wk_weights_bf16, stride_cols, positions, token_to_req_slot, block_table, bt_stride, idx_k_cache, out_topk_indices, split_scratch, num_tokens, idx_fp8, stream);
}

void sybila_dsa_paged_mqa_decode(const void* q_bf16, const void* kv_cache, const int32_t* block_table, int32_t bt_stride, const int32_t* token_to_req_slot, const int64_t* positions, const int32_t* topk_indices, int32_t num_indices, float* split_m, float* split_l, float* split_o, void* out_bf16, int32_t num_tokens, int32_t q_heads_local, int32_t num_splits, int32_t kv_fp8, hipStream_t stream) {
    sybila::kernels::active_ops().dsa_paged_mqa_decode(q_bf16, kv_cache, block_table, bt_stride, token_to_req_slot, positions, topk_indices, num_indices, split_m, split_l, split_o, out_bf16, num_tokens, q_heads_local, num_splits, kv_fp8, stream);
}

void sybila_dsa_paged_mqa_prefill(const void* q_bf16, const void* kv_cache, const int32_t* block_table, int32_t bt_stride, const int32_t* token_to_req_slot, const int64_t* positions, const int32_t* topk_indices, int32_t num_indices, void* out_bf16, int32_t num_tokens, int32_t q_heads_local, int32_t kv_fp8, hipStream_t stream) {
    sybila::kernels::active_ops().dsa_paged_mqa_prefill(q_bf16, kv_cache, block_table, bt_stride, token_to_req_slot, positions, topk_indices, num_indices, out_bf16, num_tokens, q_heads_local, kv_fp8, stream);
}

void sybila_gdn_fused_conv_delta(const void* qkvz_ab_bf16, int32_t in_proj_rows, const void* conv1d_w_bf16, const float* neg_exp_A_f32, const float* dt_bias_f32, const int32_t* req_slots, const int32_t* q_start_loc, int32_t num_reqs, int32_t qlen_uniform, int32_t k_heads_local, int32_t v_heads_local, int32_t state_pool_slots, void* conv_state_pool, float* ssm_state_pool, const int32_t* committed_slot, int32_t prefill_mode, void* core_out_bf16, hipStream_t stream) {
    sybila::kernels::active_ops().gdn_fused_conv_delta(qkvz_ab_bf16, in_proj_rows, conv1d_w_bf16, neg_exp_A_f32, dt_bias_f32, req_slots, q_start_loc, num_reqs, qlen_uniform, k_heads_local, v_heads_local, state_pool_slots, conv_state_pool, ssm_state_pool, committed_slot, prefill_mode, core_out_bf16, stream);
}

size_t sybila_gdn_chunkwise_scratch_bytes(int32_t max_tokens, int32_t v_heads_local) {
    return sybila::kernels::active_ops().gdn_chunkwise_scratch_bytes(max_tokens, v_heads_local);
}

void sybila_gdn_chunkwise_prefill(const void* qkvz_ab_bf16, int32_t in_proj_rows, const void* conv1d_w_bf16, const float* neg_exp_A_f32, const float* dt_bias_f32, int32_t req_slot, int32_t seq_len, int32_t k_heads_local, int32_t v_heads_local, int32_t state_pool_slots, void* conv_state_pool, float* ssm_state_pool, const int32_t* committed_slot, int32_t prefill_mode, void* scratch_dev, void* core_out_bf16, hipStream_t stream) {
    sybila::kernels::active_ops().gdn_chunkwise_prefill(qkvz_ab_bf16, in_proj_rows, conv1d_w_bf16, neg_exp_A_f32, dt_bias_f32, req_slot, seq_len, k_heads_local, v_heads_local, state_pool_slots, conv_state_pool, ssm_state_pool, committed_slot, prefill_mode, scratch_dev, core_out_bf16, stream);
}

void sybila_gdn_gated_rmsnorm_sigmoid(const void* core_out_bf16, const void* qkvz_ab_bf16, int32_t in_proj_rows, int32_t z_col_offset, const void* norm_w_bf16, void* out_bf16, int32_t num_tokens, int32_t v_heads_local, float eps, hipStream_t stream) {
    sybila::kernels::active_ops().gdn_gated_rmsnorm_sigmoid(core_out_bf16, qkvz_ab_bf16, in_proj_rows, z_col_offset, norm_w_bf16, out_bf16, num_tokens, v_heads_local, eps, stream);
}

void sybila_qsa_qkv_norm_rope_kv_insert(const void* qkv_bf16, int32_t qkv_rows, const void* q_norm_w, const void* k_norm_w, const float* cos_sin, const int64_t* positions, const int64_t* mrope_pos_3d, const int64_t* rope_delta_dev, const int64_t* kv_slots, void* k_cache, void* v_cache, void* q_out_bf16, void* gate_out_bf16, int32_t num_tokens, int32_t q_heads_local, int32_t kv_heads_local, int32_t kv_nvfp4, hipStream_t stream) {
    sybila::kernels::active_ops().qsa_qkv_norm_rope_kv_insert(qkv_bf16, qkv_rows, q_norm_w, k_norm_w, cos_sin, positions, mrope_pos_3d, rope_delta_dev, kv_slots, k_cache, v_cache, q_out_bf16, gate_out_bf16, num_tokens, q_heads_local, kv_heads_local, kv_nvfp4, stream);
}

void sybila_qsa_paged_gqa_gated(const void* q_bf16, const void* gate_bf16, const void* k_cache, const void* v_cache, const int32_t* block_table, int32_t bt_stride, const int32_t* token_to_req_slot, const int64_t* positions, const int32_t* qsa_topk_indices, int32_t qsa_num_indices, float* split_m, float* split_l, float* split_o, void* out_bf16, int32_t num_tokens, int32_t q_heads_local, int32_t kv_heads_local, int32_t num_splits, int32_t kv_nvfp4, hipStream_t stream) {
    sybila::kernels::active_ops().qsa_paged_gqa_gated(q_bf16, gate_bf16, k_cache, v_cache, block_table, bt_stride, token_to_req_slot, positions, qsa_topk_indices, qsa_num_indices, split_m, split_l, split_o, out_bf16, num_tokens, q_heads_local, kv_heads_local, num_splits, kv_nvfp4, stream);
}

void sybila_qsa_paged_gqa_prefill_gated(const void* q_bf16, const void* gate_bf16, const void* k_cache, const void* v_cache, const int32_t* block_table, int32_t bt_stride, const int32_t* token_to_req_slot, const int64_t* positions, const int32_t* qsa_topk_indices, int32_t qsa_num_indices, void* out_bf16, int32_t num_tokens, int32_t q_heads_local, int32_t kv_heads_local, int32_t kv_nvfp4, hipStream_t stream) {
    sybila::kernels::active_ops().qsa_paged_gqa_prefill_gated(q_bf16, gate_bf16, k_cache, v_cache, block_table, bt_stride, token_to_req_slot, positions, qsa_topk_indices, qsa_num_indices, out_bf16, num_tokens, q_heads_local, kv_heads_local, kv_nvfp4, stream);
}

void sybila_qsa_paged_update(const void* qk_idx_bf16, const void* k_norm_w, const float* cos_sin, const int64_t* positions, const int64_t* mrope_pos_3d, const int64_t* rope_delta_dev, const int32_t* token_to_req_slot, const int32_t* block_table, int32_t bt_stride, void* k_raw_ring, void* k_comp_paged, int32_t num_tokens, hipStream_t stream) {
    sybila::kernels::active_ops().qsa_paged_update(qk_idx_bf16, k_norm_w, cos_sin, positions, mrope_pos_3d, rope_delta_dev, token_to_req_slot, block_table, bt_stride, k_raw_ring, k_comp_paged, num_tokens, stream);
}

void sybila_qsa_paged_select_decode(const void* qk_idx_bf16, const void* q_norm_w, const float* cos_sin, const int64_t* positions, const int64_t* mrope_pos_3d, const int64_t* rope_delta_dev, const int32_t* token_to_req_slot, const int32_t* block_table, int32_t bt_stride, const void* k_comp_paged, int32_t* out_topk_indices, void* split_scratch, int32_t num_tokens, hipStream_t stream) {
    sybila::kernels::active_ops().qsa_paged_select_decode(qk_idx_bf16, q_norm_w, cos_sin, positions, mrope_pos_3d, rope_delta_dev, token_to_req_slot, block_table, bt_stride, k_comp_paged, out_topk_indices, split_scratch, num_tokens, stream);
}

void sybila_qsa_prepare_q_norm_bf16(const void* qk_idx_bf16, const void* q_norm_w, const float* cos_sin, const int64_t* positions, const int64_t* mrope_pos_3d, const int64_t* rope_delta_dev, void* q_idx_norm_bf16, int32_t num_tokens, hipStream_t stream) {
    sybila::kernels::active_ops().qsa_prepare_q_norm_bf16(qk_idx_bf16, q_norm_w, cos_sin, positions, mrope_pos_3d, rope_delta_dev, q_idx_norm_bf16, num_tokens, stream);
}

void sybila_qsa_gather_k_tile_bf16(const void* k_comp_paged, const int32_t* block_table, int32_t bt_stride, int32_t req_slot, int32_t g_start, int32_t g_count, void* k_tile_bf16, hipStream_t stream) {
    sybila::kernels::active_ops().qsa_gather_k_tile_bf16(k_comp_paged, block_table, bt_stride, req_slot, g_start, g_count, k_tile_bf16, stream);
}

void sybila_qsa_reduce_merge_topk512(const float* scores_4h_f32, const int64_t* positions, int32_t T_tile, int32_t g_start, int32_t g_count, int32_t is_first_tile, int32_t finalize_to_out, float* run_top_val, int32_t* run_top_idx, int32_t* out_topk_indices, hipStream_t stream) {
    sybila::kernels::active_ops().qsa_reduce_merge_topk512(scores_4h_f32, positions, T_tile, g_start, g_count, is_first_tile, finalize_to_out, run_top_val, run_top_idx, out_topk_indices, stream);
}

void sybila_ple_hash_and_gather(const SybilaPleTablePtrs* tbl, const int32_t* input_ids, const int32_t* req_slots, const int32_t* q_start_loc, int32_t num_reqs, int32_t qlen_uniform, int32_t state_pool_slots, int32_t* ngram_ctx_pool, const int32_t* committed_slot, int32_t prefill_mode, void* out_ple_emb_bf16, hipStream_t stream) {
    sybila::kernels::active_ops().ple_hash_and_gather(tbl, input_ids, req_slots, q_start_loc, num_reqs, qlen_uniform, state_pool_slots, ngram_ctx_pool, committed_slot, prefill_mode, out_ple_emb_bf16, stream);
}

void sybila_ple_gate_conv_add_norm(const void* kv_proj_bf16, const void* h_in_bf16, const void* norm_key_w, const void* norm_query_w, const void* norm_conv_w, const void* conv1d_w, const int32_t* req_slots, const int32_t* q_start_loc, int32_t num_reqs, int32_t qlen_uniform, int32_t state_pool_slots, void* ple_conv_pool, const int32_t* committed_slot, int32_t prefill_mode, void* h_out_bf16, const void* l1_hc_norm_w, void* h_norm_out_bf16, hipStream_t stream) {
    sybila::kernels::active_ops().ple_gate_conv_add_norm(kv_proj_bf16, h_in_bf16, norm_key_w, norm_query_w, norm_conv_w, conv1d_w, req_slots, q_start_loc, num_reqs, qlen_uniform, state_pool_slots, ple_conv_pool, committed_slot, prefill_mode, h_out_bf16, l1_hc_norm_w, h_norm_out_bf16, stream);
}

void sybila_mla_compressor_r2_pool_kv_insert(const float* kv_score_f32, const void* norm_w_bf16, const int32_t* req_idx, const int64_t* positions, float* tail_kv_state, float* tail_score_state, void* out_latent_bf16, int64_t* out_comp_pos, int64_t* out_comp_slots, const int32_t* block_table, void* comp_kv_cache, const float* cos_sin_comp, int64_t bt_stride, int64_t comp_kv_stride0, int64_t cs_stride, int32_t block_size, int32_t num_tokens, int32_t save_all_even, float eps, hipStream_t stream) {
    sybila::kernels::active_ops().mla_compressor_r2_pool_kv_insert(kv_score_f32, norm_w_bf16, req_idx, positions, tail_kv_state, tail_score_state, out_latent_bf16, out_comp_pos, out_comp_slots, block_table, comp_kv_cache, cos_sin_comp, bt_stride, comp_kv_stride0, cs_stride, block_size, num_tokens, save_all_even, eps, stream);
}

void sybila_mla_l20_comp_norm_kv_insert(const void* in_bf16, const void* norm_w_bf16, const int64_t* positions, const int32_t* token_to_req, const int32_t* t1_block_table, void* out_latent_bf16, int64_t* out_comp_slots, void* comp_kv_cache, const float* cos_sin_comp, int64_t bt_stride, int64_t comp_kv_stride0, int64_t cs_stride, int32_t block_size, int32_t num_tokens, float eps, hipStream_t stream) {
    sybila::kernels::active_ops().mla_l20_comp_norm_kv_insert(in_bf16, norm_w_bf16, positions, token_to_req, t1_block_table, out_latent_bf16, out_comp_slots, comp_kv_cache, cos_sin_comp, bt_stride, comp_kv_stride0, cs_stride, block_size, num_tokens, eps, stream);
}

void sybila_mla_idx_q_rope_quant(const void* q_bf16, const float* weights_in, const int64_t* positions, const float* cos_sin, uint8_t* q_fp8_out, float* weights_out, int32_t* comp_row_lens, int32_t ratio, int32_t num_tokens, int64_t cs_stride, hipStream_t stream) {
    sybila::kernels::active_ops().mla_idx_q_rope_quant(q_bf16, weights_in, positions, cos_sin, q_fp8_out, weights_out, comp_row_lens, ratio, num_tokens, cs_stride, stream);
}

void sybila_mla_idx_wk_norm_rope_store(const void* comp_latent, const void* idx_wk_w, const void* k_norm_w, const int64_t* positions, const int64_t* slot_map, const float* cos_sin, void* kv_val_cache, float* kv_scale_cache, int32_t num_tokens, int32_t block_size, int64_t val_blk_stride, int64_t sc_blk_stride, int64_t cs_stride, float eps, hipStream_t stream) {
    sybila::kernels::active_ops().mla_idx_wk_norm_rope_store(comp_latent, idx_wk_w, k_norm_w, positions, slot_map, cos_sin, kv_val_cache, kv_scale_cache, num_tokens, block_size, val_blk_stride, sc_blk_stride, cs_stride, eps, stream);
}

void sybila_mla_decode_indexer_logits(const void* q_fp8, const void* kv_val, const void* kv_sc, const void* weights, const void* ctx_lens, const void* block_tables, void* out_logits, void* oob_flag, int64_t stride_q_b, int64_t stride_q_n, int64_t stride_q_h, int64_t stride_kv_blk, int64_t stride_sc_blk, int64_t stride_bt_b, int64_t stride_out_row, int32_t rows, int32_t next_n, int32_t block_size, int32_t max_blocks, int32_t max_model_len, int32_t num_blocks, int32_t ctx_per_row, hipStream_t stream) {
    sybila::kernels::active_ops().mla_decode_indexer_logits(q_fp8, kv_val, kv_sc, weights, ctx_lens, block_tables, out_logits, oob_flag, stride_q_b, stride_q_n, stride_q_h, stride_kv_blk, stride_sc_blk, stride_bt_b, stride_out_row, rows, next_n, block_size, max_blocks, max_model_len, num_blocks, ctx_per_row, stream);
}

void sybila_mla_topk_512_decode_and_pack(const float* logits, const int32_t* seq_lens, const void* is_valid_ptr, const int32_t* token_to_req_ptr, const int32_t* block_table_ptr, int32_t* ragged, int32_t* indptr, int32_t* lens, int64_t stride0, int64_t bt_stride, int32_t block_size, int32_t num_rows, int32_t next_n, hipStream_t stream) {
    sybila::kernels::active_ops().mla_topk_512_decode_and_pack(logits, seq_lens, is_valid_ptr, token_to_req_ptr, block_table_ptr, ragged, indptr, lens, stride0, bt_stride, block_size, num_rows, next_n, stream);
}

void sybila_mla_topk_512_prefill(const float* logits, const int32_t* row_starts, const int32_t* row_ends, int32_t* out_indices, int64_t num_rows, int64_t stride0, int32_t topk, hipStream_t stream) {
    sybila::kernels::active_ops().mla_topk_512_prefill(logits, row_starts, row_ends, out_indices, num_rows, stride0, topk, stream);
}

void sybila_mla_candidate_blocks_2048(const float* logits, const int32_t* seq_lens, int32_t* out_blocks, int64_t num_rows, int64_t stride0, int64_t next_n, int32_t block_size, int32_t topk_blocks, hipStream_t stream) {
    sybila::kernels::active_ops().mla_candidate_blocks_2048(logits, seq_lens, out_blocks, num_rows, stride0, next_n, block_size, topk_blocks, stream);
}

void sybila_mla_dense_topk_pack(int32_t* ragged, int32_t* indptr, int32_t* lens, const int64_t* positions, const void* is_valid_ptr, const int32_t* token_to_req_ptr, const int32_t* block_table_ptr, int64_t bt_stride, int32_t block_size, int32_t ratio, int32_t num_tokens, int32_t topk, hipStream_t stream) {
    sybila::kernels::active_ops().mla_dense_topk_pack(ragged, indptr, lens, positions, is_valid_ptr, token_to_req_ptr, block_table_ptr, bt_stride, block_size, ratio, num_tokens, topk, stream);
}

void sybila_mla_sparse_attn_decode(const void* q_ptr, const void* main_cache, const int32_t* main_indices, const int32_t* main_indptr, const void* extra_cache, const int32_t* extra_indices, const int32_t* extra_indptr, const float* attn_sink, const int64_t* pos_ptr, const float* cos_sin_ptr, float* part_m, float* part_l, float* part_acc, uint32_t* done_cnt, void* out_ptr, int64_t q_stride0, int64_t q_stride1, int64_t main_cache_stride0, int64_t extra_cache_stride0, int64_t out_stride0, int64_t out_stride1, int64_t cs_stride, int32_t num_q, int32_t main_num_rows, int32_t extra_num_rows, int32_t main_block_size, int32_t extra_block_size, float scale, int32_t num_splits, int32_t has_extra, int32_t has_sink, int32_t fuse_inv_rope, hipStream_t stream) {
    sybila::kernels::active_ops().mla_sparse_attn_decode(q_ptr, main_cache, main_indices, main_indptr, extra_cache, extra_indices, extra_indptr, attn_sink, pos_ptr, cos_sin_ptr, part_m, part_l, part_acc, done_cnt, out_ptr, q_stride0, q_stride1, main_cache_stride0, extra_cache_stride0, out_stride0, out_stride1, cs_stride, num_q, main_num_rows, extra_num_rows, main_block_size, extra_block_size, scale, num_splits, has_extra, has_sink, fuse_inv_rope, stream);
}

void sybila_mla_qrope_swa_insert(void* q_bf16, const void* kv_bf16, void* swa_cache, const int64_t* swa_slots, const int64_t* positions, const float* cos_sin, int32_t num_tokens, int32_t block_size, int64_t blk_stride, int64_t cs_stride, hipStream_t stream) {
    sybila::kernels::active_ops().mla_qrope_swa_insert(q_bf16, kv_bf16, swa_cache, swa_slots, positions, cos_sin, num_tokens, block_size, blk_stride, cs_stride, stream);
}

void sybila_mla_qrope_swa_insert_nh(void* q_bf16, const void* kv_bf16, void* swa_cache, const int64_t* swa_slots, const int64_t* positions, const float* cos_sin, int32_t num_tokens, int32_t heads_local, int32_t block_size, int64_t blk_stride, int64_t cs_stride, hipStream_t stream) {
    sybila::kernels::active_ops().mla_qrope_swa_insert_nh(q_bf16, kv_bf16, swa_cache, swa_slots, positions, cos_sin, num_tokens, heads_local, block_size, blk_stride, cs_stride, stream);
}

void sybila_mla_swa_ring_meta(const int64_t* positions, const int32_t* token_to_req, int64_t* out_swa_slots, int32_t* out_ragged, int32_t* out_indptr, int32_t* out_lens, int32_t num_tokens, int32_t ring_slots, int32_t window_size, int32_t linear_pre_len, int32_t noncausal_qlen, int32_t block_cap, hipStream_t stream) {
    sybila::kernels::active_ops().mla_swa_ring_meta(positions, token_to_req, out_swa_slots, out_ragged, out_indptr, out_lens, num_tokens, ring_slots, window_size, linear_pre_len, noncausal_qlen, block_cap, stream);
}

void sybila_mla_swa_ring_copy(void* ring_cache, void* lin_cache, int32_t req_slot, int64_t start_pos, int32_t count, int32_t lin_offset, int32_t ring_slots, int32_t block_size, int64_t blk_stride, int32_t ring_to_linear, hipStream_t stream) {
    sybila::kernels::active_ops().mla_swa_ring_copy(ring_cache, lin_cache, req_slot, start_pos, count, lin_offset, ring_slots, block_size, blk_stride, ring_to_linear, stream);
}

void sybila_mla_gather_batch_bt(const int32_t* block_table, const int32_t* req_slots, int32_t* out_batch_bt, int32_t num_reqs, int32_t bt_stride, int32_t copy_cols, hipStream_t stream) {
    sybila::kernels::active_ops().mla_gather_batch_bt(block_table, req_slots, out_batch_bt, num_reqs, bt_stride, copy_cols, stream);
}

void sybila_dspark_prepare_inputs(const int32_t* next_anchor_ids, const int32_t* req_slots, const int32_t* req_seq_lens, const int64_t* target_positions, const int32_t* target_tok_req_slot, const int32_t* target_num_accepted, int32_t* out_draft_ids, int64_t* out_draft_positions, int32_t* out_draft_tok_req_slot, int64_t* out_ctx_swa_slots, int32_t num_reqs, int32_t target_num_tokens, int32_t target_qlen, int32_t spec_k, int32_t ring_slots, int32_t noise_token_id, int32_t max_pos, int32_t is_prefill, hipStream_t stream) {
    sybila::kernels::active_ops().dspark_prepare_inputs(next_anchor_ids, req_slots, req_seq_lens, target_positions, target_tok_req_slot, target_num_accepted, out_draft_ids, out_draft_positions, out_draft_tok_req_slot, out_ctx_swa_slots, num_reqs, target_num_tokens, target_qlen, spec_k, ring_slots, noise_token_id, max_pos, is_prefill, stream);
}

void sybila_dspark_markov_step(float* local_logits_f32, const void* markov_embed_bf16, const void* markov_head_bf16, const int32_t* prev_tokens, int32_t* draft_tokens, uint64_t* row_best_u64, int32_t num_reqs, int32_t spec_k, int32_t step_idx, int32_t vocab_size, int32_t vocab_local, int32_t vocab_offset, int32_t markov_rank, int32_t commit_prev_to_drafts, int32_t write_logits_only, hipStream_t stream) {
    sybila::kernels::active_ops().dspark_markov_step(local_logits_f32, markov_embed_bf16, markov_head_bf16, prev_tokens, draft_tokens, row_best_u64, num_reqs, spec_k, step_idx, vocab_size, vocab_local, vocab_offset, markov_rank, commit_prev_to_drafts, write_logits_only, stream);
}

void sybila_engram_gate_local(const void* residual_4h_bf16, const void* kv_local_bf16, const void* q_weight_bf16, const void* k_weight_bf16, void* send_buf_bf16, int32_t num_tokens, int32_t tp_rank, hipStream_t stream) {
    sybila::kernels::active_ops().engram_gate_local(residual_4h_bf16, kv_local_bf16, q_weight_bf16, k_weight_bf16, send_buf_bf16, num_tokens, tp_rank, stream);
}

void sybila_engram_gate_finish(void* residual_4h_bf16, const void* gathered_bf16, const uint8_t* token_mask, int32_t num_tokens, float rms_eps, hipStream_t stream) {
    sybila::kernels::active_ops().engram_gate_finish(residual_4h_bf16, gathered_bf16, token_mask, num_tokens, rms_eps, stream);
}

void sybila_vision_rmsnorm_bf16(const void* x_bf16, const void* weight_bf16, void* out_bf16, int32_t num_tokens, int32_t dim, float eps, hipStream_t stream) {
    sybila::kernels::active_ops().vision_rmsnorm_bf16(x_bf16, weight_bf16, out_bf16, num_tokens, dim, eps, stream);
}

void sybila_vision_layernorm_bf16(const void* x_bf16, const void* weight_bf16, const void* bias_bf16, void* out_bf16, int32_t num_tokens, int32_t dim, float eps, hipStream_t stream) {
    sybila::kernels::active_ops().vision_layernorm_bf16(x_bf16, weight_bf16, bias_bf16, out_bf16, num_tokens, dim, eps, stream);
}

void sybila_vision_patch_bias_pos_embed_bf16(const void* proj_out_bf16, const void* proj_bias_bf16, const void* pos_embed_bf16, const int32_t* pos_indices, const float* pos_weights, void* out_bf16, int32_t num_patches, int32_t hidden_size, hipStream_t stream) {
    sybila::kernels::active_ops().vision_patch_bias_pos_embed_bf16(proj_out_bf16, proj_bias_bf16, pos_embed_bf16, pos_indices, pos_weights, out_bf16, num_patches, hidden_size, stream);
}

void sybila_vision_qkv_rope_split_bf16(const void* qkv_raw_bf16, const void* qkv_bias_bf16, const float* cos_f32, const float* sin_f32, void* q_out_bf16, void* k_out_bf16, void* v_out_bf16, int32_t num_patches, int32_t num_heads, int32_t head_dim, int32_t rope_mode, hipStream_t stream) {
    sybila::kernels::active_ops().vision_qkv_rope_split_bf16(qkv_raw_bf16, qkv_bias_bf16, cos_f32, sin_f32, q_out_bf16, k_out_bf16, v_out_bf16, num_patches, num_heads, head_dim, rope_mode, stream);
}

void sybila_vision_sdpa_varlen_bf16(const void* q_bf16, const void* k_bf16, const void* v_bf16, void* out_bf16, const int32_t* cu_seqlens_host, int32_t num_images, int32_t total_patches, int32_t num_heads, int32_t head_dim, float scale, hipStream_t stream) {
    sybila::kernels::active_ops().vision_sdpa_varlen_bf16(q_bf16, k_bf16, v_bf16, out_bf16, cu_seqlens_host, num_images, total_patches, num_heads, head_dim, scale, stream);
}

void sybila_vision_softmax_scale_f32_to_bf16(const float* scores_f32, void* probs_bf16, int32_t num_rows, int32_t cols, float scale, hipStream_t stream) {
    sybila::kernels::active_ops().vision_softmax_scale_f32_to_bf16(scores_f32, probs_bf16, num_rows, cols, scale, stream);
}

void sybila_vision_bias_residual_bf16(const void* in_bf16, const void* bias_bf16, const void* residual_bf16, void* out_bf16, int32_t num_tokens, int32_t dim, hipStream_t stream) {
    sybila::kernels::active_ops().vision_bias_residual_bf16(in_bf16, bias_bf16, residual_bf16, out_bf16, num_tokens, dim, stream);
}

void sybila_vision_swiglu_bf16(const void* gate_up_bf16, void* out_bf16, int32_t num_tokens, int32_t inter_size, hipStream_t stream) {
    sybila::kernels::active_ops().vision_swiglu_bf16(gate_up_bf16, out_bf16, num_tokens, inter_size, stream);
}

void sybila_vision_bias_gelu_bf16(const void* in_bf16, const void* bias_bf16, void* out_bf16, int32_t num_tokens, int32_t dim, int32_t gelu_mode, hipStream_t stream) {
    sybila::kernels::active_ops().vision_bias_gelu_bf16(in_bf16, bias_bf16, out_bf16, num_tokens, dim, gelu_mode, stream);
}

void sybila_vision_patch_merge_unfold_bf16(const void* in_bf16, void* out_bf16, int32_t grid_h, int32_t grid_w, int32_t dim, hipStream_t stream) {
    sybila::kernels::active_ops().vision_patch_merge_unfold_bf16(in_bf16, out_bf16, grid_h, grid_w, dim, stream);
}

void sybila_vision_aligner_unfold_3x3_bf16(const void* in_bf16, void* out_bf16, int32_t grid_h, int32_t grid_w, int32_t dim, hipStream_t stream) {
    sybila::kernels::active_ops().vision_aligner_unfold_3x3_bf16(in_bf16, out_bf16, grid_h, grid_w, dim, stream);
}

} // extern "C"
