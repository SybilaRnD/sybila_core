#pragma once

#include "sybila/model_if.hpp"
#include "sybila/ops.h"
#include "kernels/runtime/hsaco_loader.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace sybila {

// ============================================================================
// DeepSeek-V4.1-Flash Model Architecture Backend (Dsv41Arch : IModelArch)
//
// Features & Baked-in Audit Fixes:
//   - 40 Target layers + 3 DSpark parallel draft layers + optional Markov head
//   - 4-stream mHC residual highway (Sinkhorn prenorm + fused xGMI AR combine)
//   - MLA-Sparse Attention (64 heads, hd=512, q_lora=1536, kv_lora=512, o_lora=3072)
//   - 4 KV-source layers {2,8,14,20} (r=2 on {2,8,14}, r=1 on {20}) + 8 Index-source
//     layers {2,8,14,20,24,28,32,36} + SWA window=128 (fp8_ds_mla 584 B/tok)
//   - Clamped SwiGLU (swiglu_limit = 10.0f) on BOTH shared expert & 384 MXFP4 routed experts
//   - Thread-safe Dsv41EngramHost (mutex held across BOTH set_token_map mutations & reads!)
//   - Sliding-K v21 adaptive speculative K controller (per-req dual-timescale hazard + CUSUM)
//   - Optional Track-A-v2 / Level-3 HSACO fast-path loader (clean fallback to libsybila_kernels)
//   - Full PrefixCache snapshot/restore + /dev/shm ARC offload slice descriptors
// ============================================================================

class Dsv41Arch final : public IModelArch {
public:
    static constexpr int kNumTargetLayers  = 40;
    static constexpr int kNumDraftLayers   = 3;
    static constexpr int kHiddenSize       = 5120;
    static constexpr int kMhcStreams       = 4;
    static constexpr int kMhcTotalDim      = kHiddenSize * kMhcStreams; // 20480
    static constexpr int kVocabSize        = 129280;
    static constexpr int kNumHeads         = 64;
    static constexpr int kHeadDim          = 512;
    static constexpr int kQLoraRank        = 1536;
    static constexpr int kKvLoraRank       = 512;
    static constexpr int kOLoraRank        = 3072;
    static constexpr int kRopeDim          = 64;
    static constexpr int kNumExperts       = 384;
    static constexpr int kTopKExperts      = 8;
    static constexpr int kMoeInterSize     = 1024;
    static constexpr int kSharedInterSize  = 2048;
    static constexpr int kSwaWindow        = 128;
    static constexpr int kSparseTopK       = 512;
    static constexpr int kNumKvSources     = 4; // L2, L8, L14 (r=2), L20 (r=1)
    static constexpr int kNumR2Sources     = 3; // L2, L8, L14
    static constexpr int kNumIdxSources    = 8; // L2, L8, L14, L20, L24, L28, L32, L36
    static constexpr int kIdxHeads         = 32;
    static constexpr int kIdxHeadDim       = 128;
    static constexpr int kNumEngramLayers  = 2; // L1, L14
    static constexpr int kEngramWidth      = 640;
    static constexpr int kEngramSendStride = 656; // 640 BF16 val + 8 FP32 partials (16 BF16)
    static constexpr int kKvFp8TokBytes    = 584; // 576 data + 8 UE8M0 scales
    static constexpr int kSwaBlockSize     = 32;
    static constexpr int kCompR2BlockSize  = 32;
    static constexpr int kCompR1BlockSize  = 64;
    static constexpr int kTailRingSlots    = 16;
    static constexpr int kNoiseTokenId     = 128799;

    static constexpr float  kRmsEps        = 1.0e-6f;
    static constexpr float  kRoutedScale   = 1.5f;
    static constexpr float  kSwigluLimit   = 10.0f;
    static constexpr float  kAttnScale     = 0.04419417382415922f; // 1 / sqrt(512)
    static constexpr double kRopeTheta     = 100000.0;

    static constexpr int kKvSourceLayers[kNumKvSources]   = {2, 8, 14, 20};
    static constexpr int kIdxSourceLayers[kNumIdxSources] = {2, 8, 14, 20, 24, 28, 32, 36};
    static constexpr int kEngramLayerIds[kNumEngramLayers] = {1, 14};
    static constexpr int kAuxCaptureLayers[3]             = {2, 19, 39};

    static constexpr int kv_source_index(int layer) noexcept {
        for (int i = 0; i < kNumKvSources; ++i) {
            if (kKvSourceLayers[i] == layer) return i;
        }
        return -1;
    }
    static constexpr int idx_source_index(int layer) noexcept {
        for (int i = 0; i < kNumIdxSources; ++i) {
            if (kIdxSourceLayers[i] == layer) return i;
        }
        return -1;
    }
    static constexpr int engram_index(int layer) noexcept {
        if (layer == 1)  return 0;
        if (layer == 14) return 1;
        return -1;
    }
    static constexpr int aux_capture_slot(int layer) noexcept {
        if (layer == 2)  return 0;
        if (layer == 19) return 1;
        if (layer == 39) return 2;
        return -1;
    }
    static constexpr int consumer_kv_src(int layer) noexcept {
        if (layer < 2)  return -1;
        if (layer < 8)  return 0;
        if (layer < 14) return 1;
        if (layer < 20) return 2;
        return 3;
    }
    static constexpr int consumer_idx_src(int layer) noexcept {
        if (layer < 2)  return -1;
        if (layer < 8)  return 0;
        if (layer < 14) return 1;
        if (layer < 20) return 2;
        if (layer < 24) return 3;
        if (layer < 28) return 4;
        if (layer < 32) return 5;
        if (layer < 36) return 6;
        return 7;
    }

    // Thread-safe Engram Host Table & History Controller (Audit Fix: single mutex across ALL reads & writes!)
    struct EngramHost {
        struct LayerTable {
            std::vector<uint16_t> embed_bf16; // host-resident [rows, dim] BF16
            int64_t rows = 0;
            int32_t dim  = 0;
            int32_t num_heads = 8;
        };

        void set_token_map(const std::vector<int32_t>& token_map, int32_t pad_id);
        void reset_request(int req_slot);
        void record_tokens(int req_slot, const int32_t* token_ids, int count);
        void gather_layer_host(int engram_idx,
                               const int32_t* tok_ids,
                               const int32_t* tok_req_slots,
                               int num_tokens,
                               uint16_t* out_bf16,
                               uint8_t* out_mask) const;
        bool ready() const;

        mutable std::mutex mu_;
        std::vector<int32_t> token_map_;
        int32_t pad_compressed_id_ = 0;
        bool token_map_ready_ = false;
        std::array<LayerTable, kNumEngramLayers> tables_{};
        std::unordered_map<int, std::vector<int32_t>> req_history_;
    };

    // Adaptive Sliding-K v21 Controller (per-request Dual-Timescale Hazard + Page-Hinkley CUSUM)
    struct SlidingKController {
        struct ReqState {
            double s_slow = 0.0, f_slow = 0.0;
            double s_fast = 0.0, f_fast = 0.0;
            double cusum_up = 0.0, cusum_dn = 0.0;
            int32_t steps = 0;
        };

        explicit SlidingKController(int max_k = kMaxSpecK);
        int select_k(const std::vector<uint64_t>& req_ids, int batch_size, int max_ctx_len);
        void observe(uint64_t req_id, int draft_k, int accepted);
        void observe_step_cost(int batch_size, int k, double step_ms);
        void remove_request(uint64_t req_id);
        void reset();

        mutable std::mutex mu_;
        int max_k_ = 7;
        int last_choice_ = 5;
        std::unordered_map<uint64_t, ReqState> reqs_;
        std::map<std::pair<int, int>, double> cost_ewma_ms_;
    };

    Dsv41Arch();
    ~Dsv41Arch() override;

    // IModelArch metadata & sizing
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
    void free_resources(GpuContext& ctx) override;

    int32_t* block_table_dev(int rank) const override;
    int32_t* committed_slot_dev(int rank) const override;
    int32_t* req_seq_lens_dev(int rank) const override;
    void*    final_hidden_for_spec_dev(int rank) const override;
    bool     is_spec_loaded() const override { return dspark_loaded_; }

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

    EngramHost& engram_host() noexcept { return engram_host_; }
    SlidingKController& sliding_k() noexcept { return sliding_k_; }

private:
    struct Mxfp8Weight {
        uint8_t* w     = nullptr; // [N, K] E4M3FN
        uint8_t* scale = nullptr; // [N/32, K/32] or [N, K/32] UE8M0
        int32_t  N     = 0;
        int32_t  K     = 0;
        bool     block2d = true;
    };

    struct MhcWeights {
        float* fn    = nullptr; // [24, 20480] FP32
        float* base  = nullptr; // [24] FP32
        float* scale = nullptr; // [3] FP32
    };

    struct CompressorWeights {
        void* wkv   = nullptr; // [512, 512] BF16
        void* wgate = nullptr; // [512, 512] BF16 (r=2 only)
        void* norm  = nullptr; // [512] BF16
        bool  is_r2 = false;
    };

    struct IndexerWeights {
        void* wq_b         = nullptr; // [4096, 1536] BF16
        void* weights_proj = nullptr; // [32, 5120] BF16
        void* wk           = nullptr; // [128, 512] BF16 (only on KV-source layers)
        void* k_norm       = nullptr; // [128] BF16 (only on KV-source layers)
    };

    struct EngramGpuWeights {
        void* wkv      = nullptr; // [5 * 640, embed_dim] BF16 (sharded per TP rank)
        void* q_weight = nullptr; // [4, 5120] BF16
        void* k_weight = nullptr; // [4, 5120] BF16
        int32_t embed_dim = 0;
    };

    struct LayerWeights {
        void*       attn_norm = nullptr; // [5120] BF16
        void*       ffn_norm  = nullptr; // [5120] BF16
        void*       q_norm    = nullptr; // [1536] BF16
        void*       kv_norm   = nullptr; // [512] BF16
        float*      attn_sink = nullptr; // [heads_local] FP32

        Mxfp8Weight wq_a{};              // [1536, 5120]
        Mxfp8Weight wkv{};               // [512, 5120]
        Mxfp8Weight wq_b{};              // [heads_local * 512, 1536]
        Mxfp8Weight wo_a{};              // [o_lora_local, heads_local * 512]
        Mxfp8Weight wo_b{};              // [5120, o_lora_local]

        MhcWeights  hc_attn{};
        MhcWeights  hc_ffn{};

        bool              has_comp = false;
        CompressorWeights comp{};
        bool              has_idx  = false;
        IndexerWeights    idx{};
        bool              has_engram = false;
        EngramGpuWeights  engram{};

        // FFN: Shared Expert (MXFP8, swiglu_limit=10.0) + 384 Routed Experts (MXFP4, swiglu_limit=10.0)
        Mxfp8Weight sh_w13{};            // [2 * shared_inter_local, 5120]
        Mxfp8Weight sh_w2{};             // [5120, shared_inter_local]

        void*    router_w    = nullptr;  // [384, 5120] BF16
        float*   router_bias = nullptr;  // [384] FP32
        uint8_t* w13_fp4     = nullptr;  // [384, 2 * moe_inter_local, 5120/2]
        uint8_t* w13_scale   = nullptr;  // [384, 2 * moe_inter_local, 5120/32]
        uint8_t* w2_fp4      = nullptr;  // [384, 5120, moe_inter_local/2]
        uint8_t* w2_scale    = nullptr;  // [384, 5120, moe_inter_local/32]
    };

    struct DraftLayerWeights {
        void*       attn_norm = nullptr;
        void*       ffn_norm  = nullptr;
        void*       q_norm    = nullptr;
        void*       kv_norm   = nullptr;
        float*      attn_sink = nullptr;
        Mxfp8Weight wq_a{};
        Mxfp8Weight wkv{};
        Mxfp8Weight wq_b{};
        Mxfp8Weight wo_a{};
        Mxfp8Weight wo_b{};
        Mxfp8Weight ffn_w13{};
        Mxfp8Weight ffn_w2{};
    };

    struct HsacoCache {
        std::unique_ptr<sybila::hsaco::HsacoRegistry> registry;
        hipModule_t mod_mxfp8 = nullptr;
        hipModule_t mod_bf16  = nullptr;
        std::string resolved_dir;
        bool        active    = false;
    };

    struct RankWeights {
        void*  embed_w        = nullptr; // [vocab_local, 5120] BF16
        void*  final_norm_w   = nullptr; // [5120] BF16
        void*  lm_head_w      = nullptr; // [vocab_local, 5120] BF16
        float* cos_sin_swa    = nullptr; // [max_pos, 64] FP32
        float* cos_sin_comp   = nullptr; // [max_pos, 64] FP32

        std::array<LayerWeights, kNumTargetLayers> layers{};

        // DSpark MTP-0..2 + Markov head
        void* mtp_main_proj = nullptr; // [5120, 3 * 5120] BF16
        void* mtp_main_norm = nullptr; // [5120] BF16
        void* mtp_out_norm  = nullptr; // [5120] BF16
        void* markov_embed  = nullptr; // [vocab_local, 5120] BF16 (optional)
        void* markov_head   = nullptr; // [vocab_local, 5120] BF16 (optional)
        std::array<DraftLayerWeights, kNumDraftLayers> draft_layers{};

        HsacoCache hsaco{};
    };

    struct RankStatePool {
        int max_reqs           = 0;
        int max_blocks         = 0;
        int max_blocks_per_req = 0;
        int prefix_cache_slots = 0;
        int swa_ring_blocks    = 8;  // 8 * 32 = 256 >= 128 + K + slack

        int32_t* block_table    = nullptr; // [max_reqs, max_blocks_per_req] (shared block table!)
        int32_t* committed_slot = nullptr; // [max_reqs]
        int32_t* req_seq_lens   = nullptr; // [max_reqs]

        // SWA KV cache per target layer + 3 draft layers: [43][max_reqs * swa_ring_blocks, 32 * 584]
        std::array<uint8_t*, kNumTargetLayers + kNumDraftLayers> swa_kv{};
        // 4 Compressed KV caches (L2, L8, L14 r=2 @ bs=32; L20 r=1 @ bs=64): [max_blocks, bs * 584]
        std::array<uint8_t*, kNumKvSources> comp_kv{};
        // 8 Indexer K caches: val [max_blocks, bs * 128] FP8, scale [max_blocks, bs] FP32
        std::array<uint8_t*, kNumIdxSources> idx_kv_val{};
        std::array<float*,   kNumIdxSources> idx_kv_sc{};

        // r=2 Compressor per-request 16-slot tail ring state: [3][max_reqs, 16, 512] FP32
        std::array<float*, kNumR2Sources> r2_tail_kv{};
        std::array<float*, kNumR2Sources> r2_tail_score{};
        // PrefixCache snapshots of r=2 tail states: [pc_slots, 3, 16, 512] FP32
        float* pc_r2_tail_kv    = nullptr;
        float* pc_r2_tail_score = nullptr;

        // Engram AllGather peer staging buffers (finegrained UVA): [max_toks, 656] BF16
        void* engram_send_buf   = nullptr;
        void* engram_gather_buf = nullptr; // [8, max_toks, 656] BF16

        // Hybrid PP x TP stage-boundary mHC helpers (allocated only when pp_size > 1 && !is_first)
        float* pp_pre_mix_in    = nullptr; // finegrained UVA [max_toks, 4] FP32 (previous stage ffn_pre)
        void*  mhc_zero_x       = nullptr; // zeroed [max_toks, 5120] BF16
        float* mhc_zero4        = nullptr; // zeroed [max_toks, 4] FP32
        float* mhc_eye16        = nullptr; // [max_toks, 16] FP32 identity 4x4
    };

    struct ArchScratchView {
        uint8_t* base = nullptr;
        size_t   total_bytes = 0;

        void*    residual_4h_a = nullptr; // [T, 4, 5120] BF16
        void*    residual_4h_b = nullptr; // [T, 4, 5120] BF16
        void*    x_norm        = nullptr; // [T, 5120] BF16
        void*    x_sub_out     = nullptr; // [T, 5120] BF16
        void*    aux_staging   = nullptr; // [T, 3, 5120] BF16 (DSpark aux capture L2/L19/L39)
        void*    final_h_spec  = nullptr; // [T, 5120] BF16

        float*    mhc_pre_mix    = nullptr; // [T, 4] FP32
        float*    mhc_post_mix   = nullptr; // [T, 4] FP32
        float*    mhc_comb_mix   = nullptr; // [T, 16] FP32
        float*    mhc_partial    = nullptr; // [16 * T * 25] FP32
        uint32_t* mhc_done_cnt   = nullptr; // [1]

        void*     q_lora_buf     = nullptr; // [T, 1536] BF16
        void*     q_full_buf     = nullptr; // [T, heads_local, 512] BF16
        void*     kv_lora_buf    = nullptr; // [T, 512] BF16
        void*     attn_out_buf   = nullptr; // [T, heads_local, 512] BF16
        void*     o_lora_buf     = nullptr; // [T, o_lora_local] BF16
        void*     dequant_w_buf  = nullptr; // [max_mxfp8_elems] BF16 for prefill rocBLAS

        float*    comp_kv_score  = nullptr; // [T, 1024] FP32
        void*     comp_latent    = nullptr; // [T, 512] BF16
        int64_t*  comp_pos       = nullptr; // [T]
        int64_t*  comp_slots     = nullptr; // [T]
        int32_t*  comp_row_lens  = nullptr; // [T]

        void*     idx_q_bf16     = nullptr; // [T, 32, 128] BF16
        uint8_t*  idx_q_fp8      = nullptr; // [T, 32, 128] FP8
        float*    idx_w_in       = nullptr; // [T, 32] FP32
        float*    idx_w_out      = nullptr; // [T, 32] FP32

        int64_t*  swa_slots      = nullptr; // [T]
        int32_t*  swa_ragged     = nullptr; // [T * 160]
        int32_t*  swa_indptr     = nullptr; // [T + 1]
        int32_t*  topk_ragged    = nullptr; // [T * 512]
        int32_t*  topk_indptr    = nullptr; // [T + 1]
        int32_t*  topk_lens      = nullptr; // [T]

        float*    attn_part_m    = nullptr; // [T * 8 * 20]
        float*    attn_part_l    = nullptr; // [T * 8 * 20]
        float*    attn_part_acc  = nullptr; // [T * 8 * 20 * 512]
        uint32_t* attn_done      = nullptr; // [T]

        void*     sh_gate_up     = nullptr; // [T, 2 * shared_inter_local] BF16
        void*     sh_act         = nullptr; // [T, shared_inter_local] BF16
        void*     sh_out         = nullptr; // [T, 5120] BF16
        float*    moe_out_f32    = nullptr; // [T, 5120] FP32
        void*     moe_inter_bf16 = nullptr; // [T * 8, moe_inter_local] BF16
        int32_t*  moe_topk_ids   = nullptr; // [T * 8]
        float*    moe_topk_w     = nullptr; // [T * 8]
        int32_t*  moe_exp_counts = nullptr; // [384]
        int32_t*  moe_exp_offs   = nullptr; // [385]
        int32_t*  moe_sorted     = nullptr; // [T * 8]
        int32_t*  moe_tile_eid   = nullptr; // [max_tiles]
        int32_t*  moe_tile_st    = nullptr; // [max_tiles]
        int32_t*  moe_tile_cnt   = nullptr; // [max_tiles]
        int32_t*  moe_num_tiles  = nullptr; // [1]
        int32_t   moe_max_tiles  = 0;

        void*     engram_kv_loc  = nullptr; // [T, 3200] BF16
        void*     engram_host_d  = nullptr; // [T, 1280] BF16
        uint8_t*  engram_mask    = nullptr; // [T]

        int32_t*  oob_flag       = nullptr; // [1]
    };

    ArchScratchView plan_scratch(void* base, int tp_size, int max_toks, int max_dec_toks) const;
    void run_mxfp8_linear(GpuContext& ctx, int rank,
                          const void* x_bf16, const Mxfp8Weight& w, void* out_bf16,
                          int M, hipStream_t stream) const;

    ModelCapabilities                      caps_{};
    std::array<RankWeights, kMaxTp>        weights_{};
    std::array<RankStatePool, kMaxTp>      pools_{};
    std::array<ArchScratchView, kMaxTp>    scratch_{};
    EngramHost                             engram_host_{};
    SlidingKController                     sliding_k_{};
    int                                    tp_size_       = 1;
    int                                    pp_size_       = 1;
    int                                    total_ranks_   = 1;
    int                                    max_pos_       = 131072;
    bool                                   weights_loaded_ = false;
    bool                                   dspark_loaded_ = false;
    bool                                   markov_loaded_ = false;
    bool                                   engram_loaded_ = false;
};

} // namespace sybila
