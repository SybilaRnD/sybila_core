#pragma once

#include "models/common/weight_sleep.hpp"
#include "sybila/dsv41_ep_dedup.hpp"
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
// Verified Silicon Architecture (TP1/2/4/8 & Hybrid PP x TP):
//   - 40 Target layers + 3 DSpark parallel draft layers + Rank-256 Markov head
//   - 4-stream mHC residual highway (20-iter Sinkhorn prenorm + fused xGMI AR combine)
//   - MLA-Sparse Attention (64 heads, hd=512, q_lora=1280, kv_lora=512,
//     grouped wo_a 8x[1024,4096], wo_b [5120,8192])
//   - 4 KV-source & Index-K layers {2,8,14,20} (r=2 on {2,8,14}, r=1 on {20}) +
//     8 Index-Q layers {2,8,14,20,24,28,32,36} (L24..36 share L20 idx_k_cache!) +
//     circular SWA window=128 (fp8_ds_mla 584 B/tok) + linear long-prefill SWA buffer
//   - Exact YaRN compressed RoPE (theta=160000, factor=16) on L2..39; base 10000 on L0..1 & DSpark
//   - Clamped SwiGLU (swiglu_limit = 10.0f) on BOTH shared expert (2304) &
//     384 MXFP4 routed experts (topk=6, inter=2304; DSpark: 128 experts, topk=3, inter=2304)
//   - Zero-copy mmap FP8+UE8M0 EngramHost (L1 & L14, 0 GiB extra RAM, <1 ms boot!)
//   - WAR-safe Hybrid PP x TP handoff (residual_4h + ffn_pre + topk_ragged/indptr in pp_act)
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
    static constexpr int kQLoraRank        = 1280;
    static constexpr int kKvLoraRank       = 512;
    static constexpr int kOGroups          = 8;
    static constexpr int kOLoraPerGroup    = 1024;
    static constexpr int kOLoraRank        = kOGroups * kOLoraPerGroup; // 8192
    static constexpr int kRopeDim          = 64;
    static constexpr int kNumExperts       = 384;
    static constexpr int kTopKExperts      = 6;
    static constexpr int kMoeInterSize     = 2304;
    static constexpr int kSharedInterSize  = 2304;
    static constexpr int kDraftExperts     = 128;
    static constexpr int kDraftTopK        = 3;
    static constexpr int kDraftBlockCap    = 5;
    static constexpr int kMarkovRank       = 256;
    static constexpr int kSwaWindow        = 128;
    static constexpr int kSparseTopK       = 512;
    static constexpr int kNumKvSources     = 4; // L2, L8, L14 (r=2), L20 (r=1)
    static constexpr int kNumR2Sources     = 3; // L2, L8, L14
    static constexpr int kNumIdxSources    = 8; // L2, L8, L14, L20, L24, L28, L32, L36
    static constexpr int kIdxHeads         = 32;
    static constexpr int kIdxHeadDim       = 128;
    static constexpr int kNumEngramLayers  = 2; // L1, L14
    static constexpr int kEngramMaxNgram   = 4;
    static constexpr int kEngramHeads      = 8;
    static constexpr int kEngramHashCols   = (kEngramMaxNgram - 1) * kEngramHeads; // 24
    static constexpr int kEngramHeadDim    = 256;
    static constexpr int kEngramCompressedVocabSize = 99092;
    static constexpr int kEngramLookupDim  = kEngramHashCols * kEngramHeadDim; // 6144
    static constexpr int kEngramWidth      = 640;
    static constexpr int kEngramSendStride = 656; // 640 BF16 val + 8 FP32 partials (16 BF16)
    static constexpr int kKvFp8TokBytes    = 584; // 576 data + 8 UE8M0 scales
    static constexpr int kSwaBlockSize     = 32;
    static constexpr int kCompR2BlockSize  = 32;
    static constexpr int kCompR1BlockSize  = 64;
    static constexpr int kTailRingSlots    = 16;
    static constexpr int kNoiseTokenId         = 128799;
    static constexpr int kImageTokenId         = 129264;
    static constexpr int kSinkhornIters        = 20;
    static constexpr int kCandidateSourceLayer = 20;
    static constexpr int kCandidateTopkBlocks  = 2048;
    static constexpr int kCandidateBlockSize   = 8;
    static constexpr int kCandidateThreshold   = kCandidateTopkBlocks * kCandidateBlockSize; // 16384

    // WAR-safe PP handoff payload per token (BF16 elements):
    //   [0 .. 20480): residual_4h (40960 B/tok)
    //   + 8 BF16 (16 B/tok): ffn_pre [4 FP32]
    //   + 1024 BF16 (2048 B/tok): topk_ragged [<=512 int32]
    //   + 8 BF16 (16 B/tok): topk_indptr [(T+1) int32 <= 8*T B for T>=1]
    //   + 4096 BF16 (8192 B/tok): l20_cand_blocks [2048 int32] (for L20 -> L32/36 when ctx > 16384)
    static constexpr int kPpActDimBf16     = kMhcTotalDim + 1040 + kCandidateTopkBlocks * 2; // 25616 BF16 = 51232 B/tok

    static constexpr float  kRmsEps        = 1.0e-20f;
    static constexpr float  kHcEps         = 1.0e-6f;
    static constexpr float  kRoutedScale   = 1.5f;
    static constexpr float  kSwigluLimit   = 10.0f;
    static constexpr float  kAttnScale     = 0.04419417382415922f; // 1 / sqrt(512)
    static constexpr double kSwaRopeTheta  = 10000.0;
    static constexpr double kCompRopeTheta = 160000.0;

    static constexpr int kKvSourceLayers[kNumKvSources]    = {2, 8, 14, 20};
    static constexpr int kIdxSourceLayers[kNumIdxSources]  = {2, 8, 14, 20, 24, 28, 32, 36};
    static constexpr int kEngramLayerIds[kNumEngramLayers] = {1, 14};
    static constexpr int kAuxCaptureLayers[3]              = {37, 38, 39};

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
    // Aux capture happens after FFN of layer l when next_L = l + 1 in {37, 38, 39}
    static constexpr int aux_capture_slot_after_layer(int layer) noexcept {
        const int next_l = layer + 1;
        if (next_l == 37) return 0;
        if (next_l == 38) return 1;
        if (next_l == 39) return 2;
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
    static constexpr bool uses_comp_rope(int layer) noexcept {
        return layer >= 2;
    }

    // Zero-Copy mmap FP8+UE8M0 Engram Host Controller (0 GiB extra RAM, <1 ms boot, thread-safe!)
    struct EngramHost {
        struct MmapSlice {
            int      fd         = -1;
            void*    map_base   = nullptr;
            size_t   map_bytes  = 0;
            uint64_t data_off   = 0;
            int64_t  rows       = 0;
            int32_t  cols       = 0;

            const uint8_t* data() const noexcept {
                return map_base ? (static_cast<const uint8_t*>(map_base) + data_off) : nullptr;
            }
            void close();
        };

        struct LayerTable {
            MmapSlice w_fp8;
            MmapSlice s_e8m0;
            int64_t   rows = 0;
            int64_t   primes[kEngramHashCols]  = {};
            int64_t   offsets[kEngramHashCols] = {};
            int64_t   mults[kEngramMaxNgram]   = {};
        };

        ~EngramHost();
        void close_all();
        void init_layout(const Dsv41Params& dcfg);
        bool load_token_map_file(const std::string& path);
        void set_token_map(const std::vector<int32_t>& token_map, int32_t pad_raw_id);
        void reset_request(int req_slot);
        void snapshot_prefix_slot(int req_slot, int pc_slot, int boundary_pos);
        void restore_prefix_slot(int pc_slot, int req_slot);
        void gather_layer_host(int engram_idx,
                               const int32_t* tok_ids,
                               const int64_t* positions,
                               const int32_t* tok_req_slots,
                               int num_tokens,
                               uint16_t* out_bf16,
                               uint8_t* out_mask);
        bool ready() const;

        struct PcHistorySnap {
            int start_pos    = 0;
            int boundary_pos = 0;
            std::vector<int32_t> tail;
        };

        mutable std::mutex mu_;
        std::vector<int32_t> token_map_;
        int32_t pad_raw_id_        = 2;
        int32_t pad_compressed_id_ = 2;
        bool token_map_ready_      = false;
        std::array<LayerTable, kNumEngramLayers> tables_{};
        std::unordered_map<int, std::vector<int32_t>> req_history_;
        std::unordered_map<int, PcHistorySnap> pc_history_;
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
    void free_state_pools(GpuContext& ctx) override;
    void free_resources(GpuContext& ctx) override;
    bool sleep_weights(GpuContext& ctx, int level) override;
    bool wake_weights(GpuContext& ctx, SafetensorsIndex* ckpt_for_l2 = nullptr) override;
    bool weights_sleeping() const noexcept override { return sleep_mgr_.is_sleeping(); }

    int32_t* block_table_dev(int rank) const override;
    int32_t* committed_slot_dev(int rank) const override;
    int32_t* req_seq_lens_dev(int rank) const override;
    void*    final_hidden_for_spec_dev(int rank) const override;
    bool     is_spec_loaded() const override { return dspark_loaded_; }

    void forward_target_rank(GpuContext& ctx, int rank, const TargetForwardArgs& args) override;
    void forward_mtp_rank(GpuContext& ctx, int rank, const MtpForwardArgs& args) override;
    bool needs_host_step_prep() const override { return engram_loaded_; }
    void prepare_host_step(GpuContext& ctx,
                           const int32_t* input_ids,
                           const int64_t* positions,
                           const int32_t* tok_req_slots,
                           int num_tokens,
                           bool use_dec_streams,
                           int target_stage = -1) override;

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
        uint8_t* w         = nullptr; // [N, K] E4M3FN (raw) OR prepacked NT1/NT2 (0 extra VRAM!)
        uint8_t* scale     = nullptr; // [N, K/32] UE8M0 (raw) OR prepacked NT1/NT2 scales
        int32_t  N         = 0;
        int32_t  K         = 0;
        bool     block2d   = false;
        int32_t  layout_nt = 0;       // 0 = raw, 1 = prepack_mxfp8_nt1, 2 = prepack_mxfp8_nt2
    };

    struct MhcWeights {
        float* fn    = nullptr; // [24, 20480] FP32
        float* base  = nullptr; // [24] FP32
        float* scale = nullptr; // [3] FP32
    };

    struct CompressorWeights {
        void* wkv_wgate = nullptr; // r=2: [1024, 5120] BF16 stacked [wkv;wgate]; r=1 (L20): [512, 5120] BF16
        void* norm      = nullptr; // [512] BF16
        bool  is_r2     = false;
    };

    struct IndexerWeights {
        Mxfp8Weight wq_b{};            // [4096, 1280] MXFP8
        void*       weights_proj = nullptr; // [32, 5120] BF16
        void*       wk           = nullptr; // [128, 512] BF16 (KV-source layers L2,8,14,20 only)
        void*       k_norm       = nullptr; // [128] BF16 (KV-source layers L2,8,14,20 only)
    };

    struct EngramGpuWeights {
        std::array<Mxfp8Weight, 8> wkv_grps{}; // 8/tp groups, each [3200, 6144] MXFP8 (5x640 strided!)
        int32_t                    wkv_num_grps = 1;
        void*                      q_weight = nullptr; // [4, 5120] BF16
        void*                      k_weight = nullptr; // [4, 5120] BF16
    };

    struct LayerWeights {
        void*       attn_norm = nullptr; // [5120] BF16
        void*       ffn_norm  = nullptr; // [5120] BF16
        void*       q_norm    = nullptr; // [1280] BF16
        void*       kv_norm   = nullptr; // [512] BF16
        float*      attn_sink = nullptr; // [heads_local] FP32

        Mxfp8Weight wq_a{};              // [1280, 5120] (raw mode only)
        Mxfp8Weight wkv{};               // [512, 5120]  (raw mode only)
        Mxfp8Weight fused_wqa_wkv{};     // [1792, 5120] NT2 (gfx90a HSACO mode, replaces wq_a+wkv!)
        Mxfp8Weight wq_b{};              // [heads_local * 512, 1280]
        std::array<Mxfp8Weight, kOGroups> wo_a{}; // groups_local = 8/tp, each [1024, 4096]
        int32_t     wo_a_groups = 1;
        Mxfp8Weight wo_b{};              // [5120, o_lora_local]

        MhcWeights  hc_attn{};
        MhcWeights  hc_ffn{};

        bool              has_comp = false;
        CompressorWeights comp{};
        bool              has_idx  = false;
        IndexerWeights    idx{};
        bool              has_engram = false;
        EngramGpuWeights  engram{};

        // FFN: Shared Expert (MXFP8, inter=2304, swiglu_limit=10.0) + 384 Routed MXFP4 Experts
        Mxfp8Weight sh_w13{};            // [2 * shared_inter_local, 5120]
        Mxfp8Weight sh_w2{};             // [5120, shared_inter_local]

        void*    router_w          = nullptr;  // [384, 5120] BF16
        void*    router_w_p16      = nullptr;  // [24, 160, 64] uint4 (gfx90a Zero-LDS router v22!)
        float*   router_bias       = nullptr;  // [384] FP32
        float*   router_bias_vl    = nullptr;  // [384] FP32 (optional VL image-span router bias)
        uint8_t* w13_fp4           = nullptr;  // [384, 2 * moe_inter_local, 5120/2] (raw or prepack_unified)
        uint8_t* w13_scale         = nullptr;  // [384, 2 * moe_inter_local, 5120/32]
        uint8_t* w2_fp4            = nullptr;  // [384, 5120, moe_inter_local/2]
        uint8_t* w2_scale          = nullptr;  // [384, 5120, moe_inter_local/32]
        bool     experts_prepacked = false;
    };

    struct DraftLayerWeights {
        void*       attn_norm = nullptr; // [5120] BF16
        void*       ffn_norm  = nullptr; // [5120] BF16
        void*       q_norm    = nullptr; // [1280] BF16
        void*       kv_norm   = nullptr; // [512] BF16
        float*      attn_sink = nullptr; // [heads_local] FP32
        Mxfp8Weight wq_a{};              // [1280, 5120] (raw mode only)
        Mxfp8Weight wkv{};               // [512, 5120]  (raw mode only)
        Mxfp8Weight fused_wqa_wkv{};     // [1792, 5120] NT2 (gfx90a HSACO mode!)
        Mxfp8Weight wq_b{};              // [heads_local * 512, 1280]
        std::array<Mxfp8Weight, kOGroups> wo_a{}; // groups_local = 8/tp, each [1024, 4096]
        int32_t     wo_a_groups = 1;
        Mxfp8Weight wo_b{};              // [5120, o_lora_local]
        MhcWeights  hc_attn{};
        MhcWeights  hc_ffn{};
        Mxfp8Weight sh_w13{};            // [2 * shared_inter_local, 5120]
        Mxfp8Weight sh_w2{};             // [5120, shared_inter_local]
        void*       router_w          = nullptr; // [128, 5120] BF16
        void*       router_w_p16      = nullptr; // [8, 160, 64] uint4 (gfx90a Zero-LDS router v22!)
        float*      router_bias       = nullptr; // [128] FP32
        uint8_t*    w13_fp4           = nullptr; // [128, 2 * moe_inter_local, 5120/2]
        uint8_t*    w13_scale         = nullptr; // [128, 2 * moe_inter_local, 5120/32]
        uint8_t*    w2_fp4            = nullptr; // [128, 5120, moe_inter_local/2]
        uint8_t*    w2_scale          = nullptr; // [128, 5120, moe_inter_local/32]
        bool        experts_prepacked = false;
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

        // DSpark MTP-0..2 + Rank-256 Markov Head (last stage only)
        Mxfp8Weight mtp_main_proj{};     // [5120, 15360] raw OR [640, 15360] NT1 TP8-sharded!
        bool        mtp_main_proj_sharded = false;
        Mxfp8Weight dspark_ctx_wkv3{};   // [1536, 5120] NT2 fused 3-layer DSpark ctx wkv!
        void*       mtp_main_norm = nullptr; // [5120] BF16
        void*       mtp_out_norm  = nullptr; // [5120] BF16
        void*       markov_embed  = nullptr; // [129280, 256] BF16 (replicated, 66 MB)
        void*       markov_head   = nullptr; // [vocab_local, 256] BF16 (vocab-sharded)
        std::array<DraftLayerWeights, kNumDraftLayers> draft_layers{};

        uint32_t*   fp4_lut          = nullptr; // [256] E2M1 -> BF16x2 LUT for gfx90a .hsaco MoE
        bool        use_gfx90a_hsaco = false;
        HsacoCache  hsaco{};
    };

    struct RankStatePool {
        int max_reqs           = 0;
        int max_blocks         = 0;
        int max_blocks_per_req = 0;
        int prefix_cache_slots = 0;
        int swa_ring_blocks    = 8;  // 8 * 32 = 256 >= 128 + K + slack

        int32_t* block_table       = nullptr; // [max_reqs, max_blocks_per_req]
        int32_t* batch_block_table = nullptr; // [max_reqs, max_blocks_per_req] (gathered by step_req_slots)
        int32_t* committed_slot    = nullptr; // [max_reqs]
        int32_t* req_seq_lens      = nullptr; // [max_reqs]

        // SWA KV cache per stage-owned target layer + 3 draft layers: [43][max_reqs * swa_ring_blocks, 32 * 584]
        std::array<uint8_t*, kNumTargetLayers + kNumDraftLayers> swa_kv{};
        // 4 Compressed KV caches (L2, L8, L14 r=2 @ bs=32; L20 r=1 @ bs=64): [max_blocks, bs * 584]
        std::array<uint8_t*, kNumKvSources> comp_kv{};
        // 4 Indexer K caches (L2, L8, L14, L20 ONLY! L24..36 share L20!): val [max_blocks, bs * 128], sc [max_blocks, bs]
        std::array<uint8_t*, kNumKvSources> idx_kv_val{};
        std::array<float*,   kNumKvSources> idx_kv_sc{};

        // r=2 Compressor per-request 16-slot tail ring state: [3][max_reqs, 16, 512] FP32
        std::array<float*, kNumR2Sources> r2_tail_kv{};
        std::array<float*, kNumR2Sources> r2_tail_score{};
        // PrefixCache snapshots of r=2 tail states: [pc_slots, 3, 16, 512] FP32
        float* pc_r2_tail_kv    = nullptr;
        float* pc_r2_tail_score = nullptr;

        // Engram AllGather peer staging buffers (finegrained UVA): [max_toks, 656] BF16
        void* engram_send_buf   = nullptr;
        void* engram_gather_buf = nullptr; // [8, max_toks, 656] BF16

        // mHC zero/eye helpers (used for Engram post-collapse & PP stage entry)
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
        void*    aux_staging   = nullptr; // [T, 3, 5120] BF16 (DSpark aux capture L37/L38/L39)
        void*    final_h_spec  = nullptr; // [T, 5120] BF16

        float*    mhc_pre_mix    = nullptr; // [T, 4] FP32
        float*    mhc_post_mix   = nullptr; // [T, 4] FP32
        float*    mhc_comb_mix   = nullptr; // [T, 16] FP32
        float*    mhc_partial    = nullptr; // [16 * T_dec * 25] FP32
        uint32_t* mhc_done_cnt   = nullptr; // [1]

        void*     q_lora_buf     = nullptr; // [T, 1280] BF16
        void*     q_full_buf     = nullptr; // [T, heads_local, 512] BF16
        void*     kv_lora_buf    = nullptr; // [T, 512] BF16
        void*     attn_out_buf   = nullptr; // [T, heads_local, 512] BF16
        void*     o_lora_buf     = nullptr; // [T, o_lora_local] BF16
        void*     wo_a_grp_in    = nullptr; // [T, 4096] BF16 (multi-group TP<8 scratch)
        void*     wo_a_grp_out   = nullptr; // [T, 1024] BF16 (multi-group TP<8 scratch)
        void*     dequant_w_buf  = nullptr; // [max_mxfp8_elems] BF16 for prefill rocBLAS

        float*    comp_kv_score  = nullptr; // [T, 1024] FP32 (reused as [T, 512] BF16 on L20)
        void*     comp_latent    = nullptr; // [T, 512] BF16
        int64_t*  comp_pos       = nullptr; // [T]
        int64_t*  comp_slots     = nullptr; // [T]
        int32_t*  comp_row_lens  = nullptr; // [T]

        void*     idx_q_bf16     = nullptr; // [T, 32, 128] BF16
        uint8_t*  idx_q_fp8      = nullptr; // [T, 32, 128] FP8
        float*    idx_w_in       = nullptr; // [T, 32] FP32
        float*    idx_w_out      = nullptr; // [T, 32] FP32

        uint8_t*  pref_swa_kv    = nullptr; // [(T + 128 + 31)/32, 32 * 584] temp linear SWA for T > 128 prefill
        int64_t*  swa_slots      = nullptr; // [T]
        int32_t*  swa_ragged     = nullptr; // [T * 160]
        int32_t*  swa_indptr     = nullptr; // [T + 1]
        int32_t*  topk_ragged    = nullptr; // [T * 512]
        int32_t*  topk_indptr    = nullptr; // [T + 1]
        int32_t*  chunk_indptr   = nullptr; // [T + 1]
        int32_t*  topk_lens      = nullptr; // [T]
        int32_t*  l20_cand_blocks = nullptr;// [T * 2048] (L20 -> L24/28/32/36 two-level candidates)

        // Sized strictly by max_dec_toks (num_splits > 1 only runs on T <= 16 -> saves 1.25 GiB/GPU!)
        float*    attn_part_m    = nullptr; // [T_dec * 8 * 20]
        float*    attn_part_l    = nullptr; // [T_dec * 8 * 20]
        float*    attn_part_acc  = nullptr; // [T_dec * 8 * 20 * 512]
        uint32_t* attn_done      = nullptr; // [T_dec]

        void*     sh_gate_up     = nullptr; // [T, 2 * shared_inter_local] BF16
        void*     sh_act         = nullptr; // [T, shared_inter_local] BF16
        void*     sh_out         = nullptr; // [T, 5120] BF16
        float*    moe_out_f32    = nullptr; // [T, 5120] FP32
        void*     moe_inter_bf16 = nullptr; // [T * kTopKExperts, moe_inter_local] BF16
        int32_t*  moe_topk_ids          = nullptr; // [T * kTopKExperts]
        int32_t*  moe_ep_local_topk_ids = nullptr; // [T * kTopKExperts] (EP local_eid or -1)
        float*    moe_topk_w            = nullptr; // [T * kTopKExperts]
        int32_t*  moe_exp_counts = nullptr; // [384]
        int32_t*  moe_exp_offs   = nullptr; // [385]
        int32_t*  moe_sorted     = nullptr; // [T * kTopKExperts]
        int32_t*  moe_tile_eid   = nullptr; // [max_tiles]
        int32_t*  moe_tile_st    = nullptr; // [max_tiles]
        int32_t*  moe_tile_cnt   = nullptr; // [max_tiles]
        int32_t*  moe_num_tiles  = nullptr; // [1]
        int32_t   moe_max_tiles  = 0;

        void*     engram_kv_loc    = nullptr; // [T, 3200] BF16
        void*     engram_host_d_l1 = nullptr; // [T, 6144] BF16 (pre-staged before HIPGraph!)
        void*     engram_host_d_l14 = nullptr;// [T, 6144] BF16 (pre-staged before HIPGraph!)
        uint8_t*  engram_mask      = nullptr; // [T]

        // DSpark draft staging buffers (fixed addresses for HIPGraph!)
        int32_t*  dspark_q_ids        = nullptr; // [T_dec]
        int64_t*  dspark_q_pos        = nullptr; // [T_dec]
        int32_t*  dspark_q_treq       = nullptr; // [T_dec]
        int64_t*  dspark_ctx_swa_slots = nullptr; // [T]

        // Level-3 gfx90a HSACO scratch (split-K FP32, auto-resetting fsk_done_cnt, router partials)
        float*    hsaco_splitk_f32    = nullptr; // [10 * 16 * 1792] / [8 * 128 * 1792] FP32
        uint32_t* hsaco_fsk_done_cnt  = nullptr; // [64] pre-zeroed, auto-reset by .hsaco!
        float*    router_partial_f32  = nullptr; // [max(8 * T_dec, T) * 384] FP32
        void*     mtp_main_shard_out  = nullptr; // [T, 640] BF16 (TP8-sharded mtp_main_proj!)

        // Sprint B: Single-launch fused router + decode expert deduplication scratch
        Dsv41DedupPlanDesc dedup_plan{};

        int32_t*  oob_flag       = nullptr; // [1]
    };

    template <typename Fn>
    void for_each_kv_pool(int rank, Fn&& fn) const {
        const auto& P = pools_[static_cast<size_t>(rank)];
        for (int s = 0; s < kNumKvSources; ++s) {
            const size_t bs = static_cast<size_t>((s < kNumR2Sources) ? kCompR2BlockSize : kCompR1BlockSize);
            fn(P.comp_kv[static_cast<size_t>(s)], bs * kKvFp8TokBytes);
            fn(P.idx_kv_val[static_cast<size_t>(s)], bs * kIdxHeadDim);
            fn(P.idx_kv_sc[static_cast<size_t>(s)], bs * sizeof(float));
        }
    }

    void free_weights(GpuContext& ctx);
    void collect_weight_slots(int rank);
    ArchScratchView plan_scratch(void* base, int tp_size, int ep_size, int max_toks, int max_dec_toks) const;
    void run_mxfp8_linear(GpuContext& ctx, int rank,
                          const void* x_bf16, const Mxfp8Weight& w, void* out_bf16,
                          int M, hipStream_t stream) const;
    void run_mxfp8_wqa_wkv(GpuContext& ctx, int rank,
                           const void* x_bf16, const Mxfp8Weight& fused_w,
                           const Mxfp8Weight& wq_a, const Mxfp8Weight& wkv,
                           const void* q_norm_w, const void* kv_norm_w,
                           void* q_out_bf16, void* kv_out_bf16,
                           void* swa_cache, const int64_t* swa_slots,
                           const int64_t* positions, const float* cos_sin,
                           int M, int block_size, int64_t blk_stride,
                           bool& out_fused_swa_done, hipStream_t stream) const;
    bool run_mxfp8_wqb_qrope(GpuContext& ctx, int rank,
                             const void* q_lora_bf16, const Mxfp8Weight& wq_b,
                             void* q_full_out_bf16,
                             const int64_t* positions, const float* cos_sin,
                             int M, bool try_fuse_qrope, hipStream_t stream) const;
    void run_mxfp8_sh_w13_swiglu(GpuContext& ctx, int rank,
                                 const void* x_bf16, const Mxfp8Weight& sh_w13,
                                 void* sh_act_bf16, int M, int sh_inter_l,
                                 hipStream_t stream) const;
    void run_bf16_linear_hsaco(GpuContext& ctx, int rank,
                               const void* A_bf16, const void* B_bf16, void* C_out,
                               int M, int N, int K, bool out_f32, hipStream_t stream) const;
    void run_mxfp4_moe_hsaco(GpuContext& ctx, int rank,
                             const void* x_bf16,
                             const void* router_w, const void* router_w_p16, const float* router_bias,
                             const uint8_t* w13_u, const uint8_t* s13_u,
                             const uint8_t* w2_u,  const uint8_t* s2_u,
                             int T, int E, int topk, int n_slices, hipStream_t stream,
                             const float* router_bias_vl = nullptr,
                             const int32_t* vis_map = nullptr,
                             bool moe_out_prezeroed = false) const;
    void run_mxfp4_moe_generic(GpuContext& ctx, int rank,
                               const void* x_bf16,
                               const void* router_w, const void* router_w_p16, const float* router_bias,
                               const uint8_t* w13_fp4, const uint8_t* w13_scale,
                               const uint8_t* w2_fp4,  const uint8_t* w2_scale,
                               int T, int E, int topk, int moe_inter_l, bool ep_active, hipStream_t stream,
                               const float* router_bias_vl = nullptr,
                               const int32_t* vis_map = nullptr) const;
    void run_grouped_wo_a(GpuContext& ctx, int rank,
                          const void* attn_out_bf16,
                          const std::array<Mxfp8Weight, kOGroups>& wo_a_grps,
                          int groups_local, void* o_lora_out_bf16,
                          int T, hipStream_t stream) const;

    ModelCapabilities                      caps_{};
    std::array<RankWeights, kMaxTp>        weights_{};
    std::array<RankStatePool, kMaxTp>      pools_{};
    std::array<ArchScratchView, kMaxTp>    scratch_{};
    models_common::WeightSleepManager      sleep_mgr_{};
    EngramHost                             engram_host_{};
    SlidingKController                     sliding_k_{};
    int                                    tp_size_       = 1;
    int                                    pp_size_       = 1;
    int                                    ep_size_       = 1;
    int                                    total_ranks_   = 1;
    int                                    max_pos_       = 131072;
    bool                                   weights_loaded_ = false;
    bool                                   dspark_loaded_ = false;
    bool                                   markov_loaded_ = false;
    bool                                   engram_loaded_ = false;
    uint16_t*                              engram_pin_l1_     = nullptr;
    uint16_t*                              engram_pin_l14_    = nullptr;
    uint8_t*                               engram_pin_mask_   = nullptr;
    int                                    engram_pin_cap_    = 0;
    int                                    engram_pin_ring_   = 1;
    int                                    engram_pin_idx_l1_ = 0;
    int                                    engram_pin_idx_l14_ = 0;
};

} // namespace sybila
