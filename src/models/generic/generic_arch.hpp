#pragma once

#include "models/common/weight_sleep.hpp"
#include "sybila/generic_transformer.hpp"
#include "sybila/lora.hpp"
#include "sybila/model_if.hpp"
#include "sybila/ops.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace sybila {

// ============================================================================
// Universal Parametric Dense & MoE Transformer Architecture (`IModelArch`)
//   - Llama 2/3/3.1/3.2/3.3/4, Qwen2/2.5/3 Dense & MoE, Mistral/Mixtral,
//     Gemma 2/3 — 0% Python, PP x TP x EP, Sleep/Wake L1/L2, HIPGraph,
//     and Zero-Overhead Dynamic Multi-LoRA (`sybila/lora.hpp`).
// ============================================================================

class GenericTransformerArch final : public IModelArch {
public:
    GenericTransformerArch();
    explicit GenericTransformerArch(const GenericTransformerParams& params);
    ~GenericTransformerArch() override = default;

    void set_params(const GenericTransformerParams& params,
                    int hidden_size = 0,
                    int num_layers = 0) noexcept;
    const GenericTransformerParams& params() const noexcept { return params_; }

    void set_lora_view(const LoraRuntimeView* view) noexcept { lora_view_ = view; }
    const LoraRuntimeView* lora_view() const noexcept { return lora_view_; }

    const ModelCapabilities& capabilities() const override;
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
    bool weights_sleeping() const noexcept override { return sleep_mgr_.is_sleeping(); }

    int32_t* block_table_dev(int rank) const override;
    int32_t* committed_slot_dev(int rank) const override;
    int32_t* req_seq_lens_dev(int rank) const override;
    void*    final_hidden_for_spec_dev(int rank) const override;
    bool     is_spec_loaded() const override { return false; }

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
    struct LinearWeight {
        void*    bf16    = nullptr; // [N, K] BF16
        uint8_t* mxfp8_w = nullptr; // [N, K] FP8 E4M3FN (for FP8 block-128 -> MXFP8 dense)
        uint8_t* mxfp8_s = nullptr; // [N, K/32] UE8M0

        bool is_mxfp8() const noexcept { return mxfp8_w != nullptr && mxfp8_s != nullptr; }
        bool valid() const noexcept { return bf16 != nullptr || is_mxfp8(); }
    };

    struct AttnWeights {
        LinearWeight qkv_proj;         // [qkv_rows, H]
        void*        qkv_bias = nullptr; // optional [qkv_rows] BF16
        void*        q_norm   = nullptr; // optional [head_dim] BF16
        void*        k_norm   = nullptr; // optional [head_dim] BF16
        LinearWeight o_proj;           // [H, q_heads_local * head_dim]
        void*        o_bias   = nullptr; // optional [H] BF16
    };

    struct DenseFfnWeights {
        LinearWeight gate_up_proj;     // [2 * inter_local, H]
        LinearWeight down_proj;        // [H, inter_local]
    };

    struct MoeWeights {
        GenericWeightQuantKind quant = GenericWeightQuantKind::kBF16;
        void*        gate_w          = nullptr; // [E, H] BF16
        float*       router_bias     = nullptr; // optional [E] FP32
        // BF16 routed experts
        void*        w13_bf16        = nullptr; // [local_e, 2 * inter_l, H] BF16
        void*        w2_bf16         = nullptr; // [local_e, H, inter_l] BF16
        // FP8 block-128 routed experts
        uint8_t*     w13_fp8         = nullptr; // [local_e, 2 * inter_l, H] F8_E4M3
        float*       s13_f32         = nullptr; // [local_e, 2 * n_sc_l, h_sc] FP32
        uint8_t*     w2_fp8          = nullptr; // [local_e, H, inter_l] F8_E4M3
        float*       s2_f32          = nullptr; // [local_e, h_sc, n_sc_l] FP32
        // MXFP4 routed experts
        uint8_t*     w13_mxfp4       = nullptr; // [local_e, 2 * inter_l, H/2] U8
        uint8_t*     s13_mxfp4       = nullptr; // [local_e, 2 * inter_l, H/32] U8
        uint8_t*     w2_mxfp4        = nullptr; // [local_e, H, inter_l/2] U8
        uint8_t*     s2_mxfp4        = nullptr; // [local_e, H, inter_l/32] U8
        // Optional shared expert
        bool         has_shared      = false;
        LinearWeight shared_gu;                 // [2 * shared_inter_l, H]
        LinearWeight shared_dn;                 // [H, shared_inter_l]
        void*        shared_gate     = nullptr; // optional [1, H] BF16
    };

    struct DecoderLayerWeights {
        bool            is_moe                    = false;
        void*           input_layernorm           = nullptr; // [H] BF16
        void*           post_attention_layernorm  = nullptr; // [H] BF16
        void*           pre_feedforward_layernorm = nullptr; // Gemma 2/3 [H] BF16
        void*           post_feedforward_layernorm = nullptr;// Gemma 2/3 [H] BF16
        AttnWeights     attn;
        DenseFfnWeights dense;
        MoeWeights      moe;
    };

    struct RankWeights {
        void*                           embed_tokens         = nullptr; // [V, H] BF16
        void*                           lm_head              = nullptr; // [V/tp, H] BF16 (or alias to embed_tokens)
        uint8_t*                        lm_head_fp8          = nullptr; // optional opt-in MXFP8 [V/tp, H] E4M3FN
        uint8_t*                        lm_head_scale        = nullptr; // optional opt-in MXFP8 [V/tp, H/32] UE8M0
        bool                            lm_head_tied_alias   = false;
        void*                           final_norm           = nullptr; // [H] BF16
        std::vector<DecoderLayerWeights> layers;
    };

    struct RankStatePools {
        int    max_reqs           = 0;
        int    max_blocks         = 0;
        int    max_blocks_per_req = 0;
        int    prefix_cache_slots = 0;
        int    num_layers         = 0;
        int    kv_heads_local     = 0;
        bool   kv_fp8             = false;
        size_t kv_block_bytes     = 0;

        std::vector<void*> k_cache; // [num_layers], non-null only for stage-owned layers
        std::vector<void*> v_cache; // [num_layers], non-null only for stage-owned layers

        int32_t* block_table    = nullptr;
        int32_t* committed_slot = nullptr;
        int32_t* req_seq_lens   = nullptr;
    };

    struct ArchScratch {
        void*    h_cur             = nullptr;
        void*    h_norm            = nullptr;
        void*    sublayer_out      = nullptr;
        void*    ar_out            = nullptr;

        void*    attn_qkv          = nullptr;
        void*    attn_q            = nullptr;
        void*    attn_out          = nullptr;
        float*   attn_split_m      = nullptr;
        float*   attn_split_l      = nullptr;
        float*   attn_split_o      = nullptr;

        void*    ffn_gate_up       = nullptr;
        void*    ffn_inter         = nullptr;

        float*   moe_out_f32       = nullptr;
        void*    shared_out        = nullptr;
        int32_t* topk_ids          = nullptr;
        int32_t* ep_local_topk_ids = nullptr;
        float*   topk_weights      = nullptr;
        void*    moe_inter         = nullptr;
        int32_t* moe_exp_cnt       = nullptr;
        int32_t* moe_exp_off       = nullptr;
        int32_t* moe_sorted        = nullptr;
        int32_t* moe_tile_exp      = nullptr;
        int32_t* moe_tile_st       = nullptr;
        int32_t* moe_tile_cnt      = nullptr;
        int32_t* moe_num_tiles     = nullptr;

        float*   cos_sin_global    = nullptr;
        float*   cos_sin_local     = nullptr;
        int      max_pos           = 0;
        bool     carved            = false;
    };

    template <typename Fn>
    void for_each_kv_pool(int rank, Fn&& fn) const {
        const auto& st = states_[rank];
        if (st.kv_block_bytes == 0) return;
        for (int l = 0; l < st.num_layers; ++l) {
            fn(st.k_cache[static_cast<size_t>(l)], st.kv_block_bytes);
            fn(st.v_cache[static_cast<size_t>(l)], st.kv_block_bytes);
        }
    }

    GenericTransformerParams resolve_params_for_manifest(const ModelManifest& m) const;
    void sync_capabilities(int hidden_size) noexcept;
    void free_weights(GpuContext& ctx);
    void ensure_arch_scratch(GpuContext& ctx, int rank);
    void run_linear(GpuContext& ctx, int rank,
                    const void* A_bf16, const LinearWeight& w, void* C_out,
                    int M, int N, int K, bool out_is_f32, hipStream_t s) const;
    void run_moe_sublayer(GpuContext& ctx, int rank, int layer_idx,
                          const MoeWeights& moe, int num_tokens,
                          const LoraRuntimeView* lora, hipStream_t s);

    ModelCapabilities             caps_{};
    GenericTransformerParams      params_{};
    bool                          has_explicit_params_ = false;
    const LoraRuntimeView*        lora_view_           = nullptr;

    int                           tp_size_        = 0;
    int                           pp_size_        = 1;
    int                           ep_size_        = 1;
    int                           total_ranks_    = 0;
    int                           num_layers_     = 0;
    int                           hidden_size_    = 0;
    bool                          weights_loaded_ = false;

    RankWeights                   weights_[kMaxTp];
    RankStatePools                states_[kMaxTp];
    ArchScratch                   arch_arena_[kMaxTp];
    void*                         final_h_ptr_[kMaxTp] = {};
    models_common::WeightSleepManager sleep_mgr_;
};

} // namespace sybila
