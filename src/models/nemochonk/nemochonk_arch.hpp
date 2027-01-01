#pragma once

#include "sybila/model_if.hpp"
#include "sybila/config.hpp"
#include "sybila/runtime.hpp"
#include "sybila/types.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace sybila {

class NemoChonkArch final : public IModelArch {
public:
    struct TrackedWeightBuf {
        void* (*get)(void* slot) = nullptr;
        void  (*set)(void* slot, void* p) = nullptr;
        void*  slot  = nullptr;
        size_t bytes = 0;

        template <typename T>
        static TrackedWeightBuf make(T*& field, size_t nbytes) noexcept {
            TrackedWeightBuf rec;
            rec.get = [](void* s) -> void* { return static_cast<void*>(*static_cast<T**>(s)); };
            rec.set = [](void* s, void* p) { *static_cast<T**>(s) = static_cast<T*>(p); };
            rec.slot  = static_cast<void*>(&field);
            rec.bytes = nbytes;
            return rec;
        }
    };

    NemoChonkArch();
    ~NemoChonkArch() override;

    const ModelCapabilities& capabilities() const override { return caps_; }
    size_t kv_bytes_per_token(const EngineConfig& cfg, const ModelManifest& m) const override;
    size_t kv_bytes_per_block(const EngineConfig& cfg, const ModelManifest& m) const override;
    size_t estimate_non_kv_vram_bytes(const EngineConfig& cfg, const ModelManifest& m) const override;
    size_t extra_arena_bytes(const EngineConfig& cfg, const ModelManifest& m,
                             int max_toks, int max_dec_toks) const override;

    bool verify_checkpoint_manifest(const SafetensorsIndex& ckpt,
                                    const ModelManifest& m) const override;

    bool load_weights(GpuContext& ctx, SafetensorsIndex& ckpt) override;
    bool alloc_state_pools(GpuContext& ctx,
                           int max_reqs,
                           int max_blocks,
                           int max_blocks_per_req,
                           int prefix_cache_slots) override;
    void free_state_pools(GpuContext& ctx) override;
    void free_resources(GpuContext& ctx) override;
    bool sleep_weights(GpuContext& ctx, int level) override;
    bool wake_weights(GpuContext& ctx, SafetensorsIndex* ckpt_for_l2 = nullptr) override;
    bool weights_sleeping() const noexcept override { return sleep_level_ != 0; }

    int32_t* block_table_dev(int rank) const override;
    int32_t* committed_slot_dev(int rank) const override;
    int32_t* req_seq_lens_dev(int rank) const override;
    void*    final_hidden_for_spec_dev(int rank) const override;
    bool     is_spec_loaded() const override { return spec_loaded_; }

    void forward_target_rank(GpuContext& ctx, int rank, const TargetForwardArgs& args) override;
    void forward_mtp_rank(GpuContext& ctx, int rank, const MtpForwardArgs& args) override;

    void reset_req_recurrent_state_rank(GpuContext& ctx, int rank, int req_slot,
                                        hipStream_t stream) override;
    void copy_kv_block_rank(GpuContext& ctx, int rank,
                            int32_t src_phys_block, int32_t dst_phys_block,
                            hipStream_t stream) override;
    void snapshot_prefix_slot_rank(GpuContext& ctx, int rank,
                                   int req_slot, int pc_slot,
                                   int32_t boundary_src_block,
                                   int32_t boundary_dst_block,
                                   int boundary_pos,
                                   hipStream_t stream) override;
    void restore_prefix_slot_rank(GpuContext& ctx, int rank,
                                  int pc_slot, int req_slot,
                                  int32_t boundary_src_block,
                                  int32_t boundary_dst_block,
                                  hipStream_t stream) override;
    void get_block_offload_slices(int rank,
                                  int32_t phys_block,
                                  std::vector<void*>& ptrs,
                                  std::vector<size_t>& sizes) const override;

private:
    struct Mxfp8Weight {
        uint8_t* weight       = nullptr;
        uint8_t* weight_scale = nullptr;
        bool valid() const noexcept { return weight != nullptr && weight_scale != nullptr; }
    };

    struct WideResWeights {
        void* read_logit      = nullptr;
        void* write_logit     = nullptr;
        void* retention_logit = nullptr;
    };

    struct GdpWeights {
        void*  in_proj_qkvz_ab = nullptr;
        void*  conv1d_w        = nullptr;
        float* A_log           = nullptr;
        float* neg_exp_A       = nullptr;
        float* dt_bias         = nullptr;
        void*  o_norm_w        = nullptr;
        void*  o_proj          = nullptr;
    };

    struct DsaWeights {
        void* qkv_proj            = nullptr;
        void* o_proj              = nullptr;
        void* idx_q_input_norm_w  = nullptr;
        void* idx_q_input_norm_b  = nullptr;
        void* idx_wq_b            = nullptr;
        void* idx_wk_weights_proj = nullptr;
        void* idx_k_norm_w        = nullptr;
        void* idx_k_norm_b        = nullptr;
    };

    struct DenseFfnWeights {
        void*       w1 = nullptr;
        void*       w2 = nullptr;
        Mxfp8Weight w1_mxfp8;
        Mxfp8Weight w2_mxfp8;
    };

    struct LatentMoeWeights {
        void*       shortcut_read_logit = nullptr;
        void*       shortcut_pre_norm   = nullptr;
        void*       gate_w              = nullptr;
        float*      router_biases       = nullptr;
        void*       down_proj           = nullptr;
        void*       routed_norm         = nullptr;
        void*       up_proj             = nullptr;
        uint8_t*    experts_w1          = nullptr;
        uint8_t*    experts_s1          = nullptr;
        uint8_t*    experts_w2          = nullptr;
        uint8_t*    experts_s2          = nullptr;
        void*       shared_w1           = nullptr;
        void*       shared_w2           = nullptr;
        Mxfp8Weight shared_w1_mxfp8;
        Mxfp8Weight shared_w2_mxfp8;
    };

    struct DecoderBlockWeights {
        NemoChonkBlockSpec spec{};
        void*              attn_norm = nullptr;
        WideResWeights     attn_res;
        GdpWeights         gdp;
        DsaWeights         dsa;
        void*              ffn_norm = nullptr;
        WideResWeights     ffn_res;
        DenseFfnWeights    dense_ffn;
        LatentMoeWeights   moe;
    };

    struct MtpWeights {
        bool             loaded     = false;
        void*            norm_e     = nullptr;
        void*            norm_h     = nullptr;
        void*            mtp_linear = nullptr;
        Mxfp8Weight      mtp_linear_mxfp8;
        void*            attn_norm  = nullptr;
        DsaWeights       dsa;
        void*            ffn_norm   = nullptr;
        LatentMoeWeights moe;
        void*            final_norm = nullptr;
    };

    struct RankWeights {
        void*               embed_tokens     = nullptr;
        void*               lm_head          = nullptr;
        Mxfp8Weight         lm_head_mxfp8;
        void*               final_read_logit = nullptr;
        void*               final_norm       = nullptr;
        DecoderBlockWeights blocks[kNemoChonkNumBlocks];
        MtpWeights          mtp;
    };

    struct RankStates {
        int      max_reqs           = 0;
        int      max_blocks         = 0;
        int      max_blocks_per_req = 0;
        int      prefix_cache_slots = 0;
        void*    gdp_conv_pool[kNemoChonkNumGdpLayers] = {};
        float*   gdp_ssm_pool[kNemoChonkNumGdpLayers]  = {};
        void*    dsa_kv_cache[kNemoChonkNumDsaLayers]  = {};
        void*    dsa_idx_k_cache[kNemoChonkNumDsaLayers] = {};
        void*    mtp_kv_cache       = nullptr;
        void*    mtp_idx_k_cache    = nullptr;
        int32_t* block_table        = nullptr;
        int32_t* committed_slot     = nullptr;
        int32_t* req_seq_lens       = nullptr;

        // PrefixCache recurrent + last_h snapshot slab [prefix_cache_slots * pc_slot_bytes]
        uint8_t* pc_slab            = nullptr;
        int      owned_gdp_count    = 0;
        int      gdp_pc_idx[kNemoChonkNumGdpLayers] = {};
        size_t   pc_slot_bytes      = 0;
        size_t   pc_off_gdp_conv    = 0;
        size_t   pc_off_gdp_ssm     = 0;
        size_t   pc_off_last_h      = 0;
        size_t   gdp_conv_slot_bytes = 0;
        size_t   gdp_ssm_slot_bytes  = 0;
        size_t   target_kv_blk_bytes = 0;
        size_t   mtp_kv_blk_bytes    = 0;
        size_t   idx_blk_bytes       = 0;
    };

    struct RankArchArena {
        void*    streams_a             = nullptr;
        void*    streams_b             = nullptr;
        void*    sublayer_in           = nullptr;
        void*    shortcut_in           = nullptr;
        void*    sublayer_out          = nullptr;
        void*    final_hidden          = nullptr;
        void*    gdp_qkvz_ab           = nullptr;
        void*    gdp_core_out          = nullptr;
        void*    gdp_norm_out          = nullptr;
        void*    gdp_prefill_scratch   = nullptr;
        void*    dsa_qkv               = nullptr;
        void*    dsa_q                 = nullptr;
        void*    dsa_attn_out          = nullptr;
        float*   dsa_split_m           = nullptr;
        float*   dsa_split_l           = nullptr;
        float*   dsa_split_o           = nullptr;
        void*    dsa_idx_q_in          = nullptr;
        void*    dsa_idx_q             = nullptr;
        void*    dsa_idx_wk_w          = nullptr;
        int32_t* dsa_topk              = nullptr;
        void*    ffn_inter             = nullptr;
        void*    shared_out            = nullptr;
        int32_t* topk_ids              = nullptr;
        int32_t* ep_local_topk_ids     = nullptr;
        float*   topk_weights          = nullptr;
        void*    moe_latent_in         = nullptr;
        void*    moe_inter             = nullptr;
        float*   moe_latent_f32        = nullptr;
        void*    moe_latent_ar         = nullptr;
        void*    moe_routed_out        = nullptr;
        float*   router_logits_f32     = nullptr;
        int32_t* router_done_cnt       = nullptr;
        int32_t* moe_exp_cnt           = nullptr;
        int32_t* moe_exp_off           = nullptr;
        int32_t* moe_sorted            = nullptr;
        int32_t* moe_tile_exp          = nullptr;
        int32_t* moe_tile_st           = nullptr;
        int32_t* moe_tile_cnt          = nullptr;
        int32_t* moe_num_tiles         = nullptr;
        void*    mtp_concat_local      = nullptr;
    };

    void free_weights(GpuContext& ctx);
    void carve_arch_arena(const EngineConfig& cfg, const ModelManifest& m,
                          void* base, int max_toks, int max_dec_toks,
                          RankArchArena& out) const;

    void run_routed_moe_trunk(GpuContext& ctx, int rank, const LatentMoeWeights& moe,
                              const void* shortcut_in_bf16, int num_tokens, hipStream_t s);
    void run_routed_moe_up_proj(GpuContext& ctx, int rank, const LatentMoeWeights& moe,
                                int num_tokens, hipStream_t s);
    void run_dsa_sublayer(GpuContext& ctx, int rank, const DsaWeights& dsa,
                          void* kv_cache, void* idx_k_cache, const void* x_in_bf16,
                          const int64_t* positions_dev, const int64_t* kv_slots_dev,
                          const int32_t* tok_req_slot_dev, int num_tokens, int max_ctx_len,
                          bool is_prefill, int kv_fp8, int idx_fp8, hipStream_t s);
    void run_lm_head_rank(GpuContext& ctx, int rank, const void* x_lm_bf16,
                          int lm_rows, bool output_full_logits, int32_t* preds_out_dev,
                          bool is_draft_mtp, hipStream_t s);

    ModelCapabilities             caps_{};
    int                           tp_size_     = 0;
    int                           pp_size_     = 1;
    int                           ep_size_     = 1;
    int                           total_ranks_    = 0;
    int                           sleep_level_    = 0;
    bool                          weights_loaded_ = false;
    bool                          spec_loaded_    = false;
    RankWeights                   weights_[kMaxTp];
    RankStates                    states_[kMaxTp];
    RankArchArena                 arch_arena_[kMaxTp];
    std::vector<TrackedWeightBuf> weight_slots_[kMaxTp];
    std::vector<uint8_t>          host_weight_slab_[kMaxTp];
};

} // namespace sybila
