#pragma once

#include "sybila/model_if.hpp"
#include "sybila/ops.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace sybila {

// ============================================================================
// Qwen4-35B-A3B-FP8 Pluggable Architecture Backend (IModelArch)
//   - 40 Decoder Layers: 30 GatedDeltaNet + 10 Full Attention (GQA hd=256 + QSA)
//   - 4-Stream HyperConnections (81 in Target + 3 in MTP)
//   - Layer 1 128-Shard FP8 PLE N-gram Table (NUMA host-mapped or GPU VRAM)
//   - FP8 [128,128] Block-Quantized MoE (256 experts, top-8) + BF16 Shared Expert
//   - 1-Layer Full-Attn + MoE MTP Speculator
//   - Baked-in correctness invariants:
//       * Q2: Unconditional QSA compressed-K updates on ALL prefill & decode steps
//       * Q6: 3D M-RoPE & decode rope_delta plumbed into BOTH Full Attn AND QSA
//       * Q8: Softmax NaN guards across all GQA decode/prefill kernels
//       * Explicit bool is_prefill + select_nacc_rows on MTP
// ============================================================================

class Qwen4Arch final : public IModelArch {
public:
    static constexpr int kNumLayers         = 40;
    static constexpr int kNumLinearLayers   = 30;
    static constexpr int kNumFullAttnLayers = 10;
    static constexpr int kPleLayerIdx       = 1;
    static constexpr int kHiddenSize        = 2048;
    static constexpr int kHcCount           = 4;
    static constexpr int kHcHiddenSize      = kHcCount * kHiddenSize; // 8192
    static constexpr int kHcLowrank         = 256;
    static constexpr int kGdnNumKHeads      = 16;
    static constexpr int kGdnNumVHeads      = 32;
    static constexpr int kGdnHeadDim        = 128;
    static constexpr int kGdnKeyDim         = kGdnNumKHeads * kGdnHeadDim; // 2048
    static constexpr int kGdnValDim         = kGdnNumVHeads * kGdnHeadDim; // 4096
    static constexpr int kGdnConvDim        = 2 * kGdnKeyDim + kGdnValDim; // 8192
    static constexpr int kGdnConvKernel     = 4;
    static constexpr int kGdnConvStateLen   = 3;
    static constexpr int kAttnNumQHeads     = 16;
    static constexpr int kAttnNumKvHeads    = 2;
    static constexpr int kAttnHeadDim       = 256;
    static constexpr int kAttnRotaryDim     = 64;
    static constexpr int kKvNvfp4TokBytes   = 144;
    static constexpr int kQsaBudget         = 2048;
    static constexpr int kQsaCompressRatio  = 4;
    static constexpr int kQsaIndexerHeadDim = 128;
    static constexpr int kQsaRawRingSlots   = 16;
    static constexpr int kNumExperts        = 256;
    static constexpr int kTopK              = 8;
    static constexpr int kMoeInterSize      = 512;
    static constexpr int kSharedInterSize   = 512;
    static constexpr int kFp8BlockSize      = 128;
    static constexpr int kPleNgramSize      = 3;
    static constexpr int kPleNumHeads       = 16;
    static constexpr int kPleHeadDim        = 128;
    static constexpr int kPleEmbedDim       = kPleNumHeads * kPleHeadDim; // 2048
    static constexpr int kPleNumShards      = 128;
    static constexpr int64_t kPleRowsPerShard = 1250028;
    static constexpr int64_t kPleTotalRows    = kPleNumShards * kPleRowsPerShard;
    static constexpr int kPleConvKernel     = 4;
    static constexpr int kPleConvDilation   = 3;
    static constexpr int kPleConvStateLen   = 9;
    static constexpr int kPleNgramCtxLen    = 2;
    static constexpr int32_t kPleEosId      = 248044;

    Qwen4Arch();
    ~Qwen4Arch() override = default;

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
    bool weights_sleeping() const noexcept override { return sleep_level_ != 0; }

    int32_t* block_table_dev(int rank) const override;
    int32_t* committed_slot_dev(int rank) const override;
    int32_t* req_seq_lens_dev(int rank) const override;
    void*    final_hidden_for_spec_dev(int rank) const override;
    bool     is_spec_loaded() const override;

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
    struct HcWeights {
        void* hc_norm    = nullptr; // [8192] BF16 (1+w Gemma)
        void* down_inj_w = nullptr; // [272, 8192] BF16 (0..255 down, 256..259 inject, 260..271 zero)
        void* up_w       = nullptr; // [8192, 256] BF16
    };

    struct LinearAttnWeights {
        void*  in_proj_qkvz_ab = nullptr; // [in_proj_rows, 2048] BF16
        void*  conv1d_w        = nullptr; // [conv_dim_local, 4] BF16
        float* neg_exp_A       = nullptr; // [v_heads_local] FP32
        float* dt_bias         = nullptr; // [v_heads_local] FP32
        void*  norm_w          = nullptr; // [128] BF16
        void*  out_proj        = nullptr; // [2048, val_dim_local] BF16
    };

    struct FullAttnWeights {
        void* qkv_proj    = nullptr; // [qkv_rows, 2048] BF16
        void* q_norm      = nullptr; // [256] BF16
        void* k_norm      = nullptr; // [256] BF16
        void* o_proj      = nullptr; // [2048, q_heads_local * 256] BF16
        void* idx_qk_proj = nullptr; // [640, 2048] BF16
        void* idx_q_norm  = nullptr; // [128] BF16
        void* idx_k_norm  = nullptr; // [128] BF16
    };

    struct MoeWeights {
        void*    gate_w      = nullptr; // [256, 2048] BF16
        uint8_t* w13_fp8     = nullptr; // [256, 2 * inter_local, 2048] F8_E4M3
        float*   s13_f32     = nullptr; // [256, 2 * n_sc_l, 16] FP32
        uint8_t* w2_fp8      = nullptr; // [256, 2048, inter_local] F8_E4M3
        float*   s2_f32      = nullptr; // [256, 16, n_sc_l] FP32
        void*    shared_gu   = nullptr; // [2 * inter_local, 2048] BF16
        void*    shared_dn   = nullptr; // [2048, inter_local] BF16
        void*    shared_gate = nullptr; // [1, 2048] BF16
    };

    struct PleWeights {
        uint8_t* ngram_fp8       = nullptr; // GPU device pointer
        uint8_t* ngram_fp8_host  = nullptr; // Host virtual ptr when ple_on_host=true
        size_t   ngram_fp8_bytes = 0;
        bool     ngram_fp8_mmap  = false;
        float    weight_scale    = 0.005126953125f;
        int64_t* multipliers     = nullptr; // [3] int64
        int64_t* vocab_sizes     = nullptr; // [16] int64
        int64_t* offsets         = nullptr; // [16] int64
        void*    key_val_proj    = nullptr; // [10240, 2048] BF16
        void*    norm_key        = nullptr; // [8192] BF16
        void*    norm_query      = nullptr; // [8192] BF16
        void*    norm_conv       = nullptr; // [8192] BF16
        void*    conv1d_w        = nullptr; // [8192, 4] BF16
        bool     loaded          = false;
    };

    struct DecoderLayerWeights {
        bool              is_full_attn = false;
        HcWeights         attn_hc;
        HcWeights         mlp_hc;
        LinearAttnWeights linear_attn;
        FullAttnWeights   full_attn;
        MoeWeights        moe;
    };

    struct MtpWeights {
        bool            loaded             = false;
        void*           pre_fc_norm_embed  = nullptr;
        void*           pre_fc_norm_hidden = nullptr;
        void*           fc_embed           = nullptr;
        void*           fc_hidden          = nullptr;
        HcWeights       attn_hc;
        HcWeights       mlp_hc;
        FullAttnWeights full_attn;
        MoeWeights      moe;
        HcWeights       hc_mixer;
    };

    struct RankWeights {
        void*               embed_tokens = nullptr;
        void*               lm_head      = nullptr;
        HcWeights           hc_mixer;
        PleWeights          ple;
        DecoderLayerWeights layers[kNumLayers];
        MtpWeights          mtp;
    };

    struct RankStatePools {
        int max_reqs             = 0;
        int max_blocks           = 0;
        int max_blocks_per_req   = 0;
        int prefix_cache_slots   = 0;
        int gdn_conv_dim_local   = 0;
        int gdn_v_heads_local    = 0;
        int attn_kv_heads_local  = 0;
        bool kv_nvfp4            = true;
        size_t kv_block_bytes    = 0;
        size_t qsa_block_bytes   = 0;

        void*    gdn_conv_pool[kNumLinearLayers] = {};
        float*   gdn_ssm_pool[kNumLinearLayers]  = {};
        void*    ple_conv_pool                   = nullptr;
        int32_t* ple_ngram_pool                  = nullptr;

        void*    k_cache[kNumFullAttnLayers]     = {};
        void*    v_cache[kNumFullAttnLayers]     = {};
        void*    mtp_k_cache                     = nullptr;
        void*    mtp_v_cache                     = nullptr;

        void*    qsa_k_raw[kNumFullAttnLayers]   = {};
        void*    qsa_k_comp[kNumFullAttnLayers]  = {};
        void*    mtp_qsa_k_raw                   = nullptr;
        void*    mtp_qsa_k_comp                  = nullptr;

        // PrefixCache recurrent snapshots
        void*    pc_gdn_conv[kNumLinearLayers]   = {};
        float*   pc_gdn_ssm[kNumLinearLayers]    = {};
        void*    pc_ple_conv                     = nullptr;
        int32_t* pc_ple_ngram                    = nullptr;
        void*    pc_qsa_k_raw[kNumFullAttnLayers]= {};
        void*    pc_mtp_qsa_k_raw                = nullptr;
        void*    pc_prev_h                       = nullptr; // [pc_slots, 8192] BF16

        int32_t* block_table                     = nullptr;
        int32_t* committed_slot                  = nullptr;
        int32_t* req_seq_lens                    = nullptr;
    };

    struct ArchScratch {
        void*    h_a                 = nullptr;
        void*    h_b                 = nullptr;
        void*    h_norm              = nullptr;
        void*    hc_d                = nullptr;
        float*   hc_inj              = nullptr;
        void*    hc_down_gemm        = nullptr;
        void*    hc_up_gemm          = nullptr;
        void*    sublayer_in         = nullptr;
        void*    sublayer_out        = nullptr;
        float*   moe_out_f32         = nullptr;
        void*    shared_gu_out       = nullptr;
        void*    shared_inter        = nullptr;
        void*    shared_out          = nullptr;

        void*    gdn_qkvz_ab         = nullptr;
        void*    gdn_core_out        = nullptr;
        void*    gdn_norm_out        = nullptr;
        void*    gdn_prefill_scratch = nullptr;

        void*    attn_qkv            = nullptr;
        void*    attn_q              = nullptr;
        void*    attn_gate           = nullptr;
        void*    attn_out            = nullptr;
        float*   attn_split_m        = nullptr;
        float*   attn_split_l        = nullptr;
        float*   attn_split_o        = nullptr;

        void*    qsa_qk              = nullptr;
        void*    qsa_q_norm          = nullptr;
        void*    qsa_k_tile          = nullptr;
        float*   qsa_scores_f32      = nullptr;
        float*   qsa_top_val         = nullptr;
        int32_t* qsa_top_idx         = nullptr;
        int32_t* qsa_topk            = nullptr;

        void*    ple_emb             = nullptr;
        void*    ple_kv_proj         = nullptr;

        int32_t* topk_ids            = nullptr;
        int32_t* ep_local_topk_ids   = nullptr;
        float*   topk_weights        = nullptr;
        void*    moe_inter           = nullptr;
        int32_t* moe_exp_cnt         = nullptr;
        int32_t* moe_exp_off         = nullptr;
        int32_t* moe_sorted          = nullptr;
        int32_t* moe_tile_exp        = nullptr;
        int32_t* moe_tile_st         = nullptr;
        int32_t* moe_tile_cnt        = nullptr;
        int32_t* moe_num_tiles       = nullptr;

        void*    mtp_embed_tmp       = nullptr;
        void*    mtp_hn_tmp          = nullptr;

        float*   cos_sin             = nullptr; // [max_pos, 64] FP32
        int      max_pos             = 0;
        bool     carved              = false;
    };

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

    void free_weights(GpuContext& ctx);
    void rebuild_ple_ptrs(GpuContext& ctx);
    void ensure_arch_scratch(GpuContext& ctx, int rank);
    void run_hc_read(GpuContext& ctx, int rank, const HcWeights& hc_w,
                     bool has_inj, int num_tokens, hipStream_t s);
    void run_qsa_paged(GpuContext& ctx, int rank, const FullAttnWeights& fa_w,
                       void* k_raw_ring, void* k_comp_paged,
                       const int64_t* pos_dev, const int64_t* mrope_pos_3d_dev,
                       const int64_t* rope_delta_dev, const int32_t* req_dev,
                       int num_reqs, int num_tokens, int max_ctx_len,
                       int single_prefill_req_slot,
                       bool update_qsa, bool need_qsa, hipStream_t s);
    void run_moe_sublayer(GpuContext& ctx, int rank, const MoeWeights& moe,
                          int num_tokens, bool overlap_shared,
                          int ev_slot, hipStream_t s, hipStream_t aux);

    ModelCapabilities             caps_;
    int                           tp_size_        = 0;
    int                           pp_size_        = 1;
    int                           ep_size_        = 1;
    int                           total_ranks_    = 0;
    int                           sleep_level_    = 0;
    bool                          weights_loaded_ = false;
    bool                          spec_loaded_    = false;
    float                         host_ple_scale_ = 0.005126953125f;
    SybilaPleTablePtrs            ple_ptrs_[kMaxTp]         = {};
    RankWeights                   weights_[kMaxTp]          = {};
    RankStatePools                states_[kMaxTp]           = {};
    ArchScratch                   arch_arena_[kMaxTp]       = {};
    void*                         final_h_ptr_[kMaxTp]      = {};
    std::vector<TrackedWeightBuf> weight_slots_[kMaxTp];
    std::vector<uint8_t>          host_weight_slab_[kMaxTp];
};

} // namespace sybila
