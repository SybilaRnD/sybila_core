#include "sybila/engine.hpp"
#include "sybila/grammar.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <thread>
#include <vector>

namespace sybila {

namespace {

inline void apply_logits_bitmask_and_bias(const CommonScratchArena& ar,
                                          bool apply_bitmask,
                                          bool per_row_bitmask,
                                          bool apply_bias,
                                          int num_reqs,
                                          int qlen,
                                          int vocab_size,
                                          hipStream_t stream) {
    if (apply_bitmask && per_row_bitmask) {
        // Zero-ABI-change per-row bitmask: req_slots=nullptr, num_reqs=num_tokens, rows_per_req=1!
        sybila_apply_vocab_bitmask_and_bias(
            ar.full_logits_f32,
            ar.vocab_bitmask_dev,
            ar.bitmask_words,
            nullptr, nullptr, nullptr, 0,
            nullptr,
            num_reqs * qlen, 1, vocab_size, stream);
        if (apply_bias) {
            sybila_apply_vocab_bitmask_and_bias(
                ar.full_logits_f32,
                nullptr, 0,
                ar.logit_bias_ids_dev, ar.logit_bias_vals_dev, ar.logit_bias_counts_dev,
                GpuContext::max_logit_bias_per_req,
                ar.step_req_slots, num_reqs, qlen, vocab_size, stream);
        }
    } else if (apply_bitmask || apply_bias) {
        sybila_apply_vocab_bitmask_and_bias(
            ar.full_logits_f32,
            apply_bitmask ? ar.vocab_bitmask_dev : nullptr,
            apply_bitmask ? ar.bitmask_words : 0,
            apply_bias ? ar.logit_bias_ids_dev : nullptr,
            apply_bias ? ar.logit_bias_vals_dev : nullptr,
            apply_bias ? ar.logit_bias_counts_dev : nullptr,
            GpuContext::max_logit_bias_per_req,
            ar.step_req_slots,
            num_reqs,
            qlen,
            vocab_size,
            stream);
    }
}

} // namespace

// ============================================================================
// SybilaEngine Lifecycle
// ============================================================================

SybilaEngine::SybilaEngine() = default;

SybilaEngine::~SybilaEngine() {
    shutdown();
}

const ModelCapabilities& SybilaEngine::capabilities() const noexcept {
    static const ModelCapabilities kEmpty{};
    return arch_ ? arch_->capabilities() : kEmpty;
}

bool SybilaEngine::init(const EngineConfig& cfg_in) {
    if (initialized_) return true;
    const auto t0 = std::chrono::steady_clock::now();

    EngineConfig cfg = cfg_in;
    ModelManifest manifest;
    std::string merr;
    if (!ModelManifest::detect_and_load(cfg.model_dir, manifest, &merr)) {
        std::fprintf(stderr, "[sybila] ERROR: ModelManifest::detect_and_load('%s') failed: %s\n",
                     cfg.model_dir.c_str(), merr.c_str());
        return false;
    }
    if (cfg.force_family != ModelFamily::kUnknown) {
        manifest.family = cfg.force_family;
    }

    arch_ = create_model_arch(manifest.family);
    if (!arch_) {
        std::fprintf(stderr, "[sybila] ERROR: No IModelArch registered for family=%s\n",
                     model_family_name(manifest.family));
        return false;
    }

    const ModelCapabilities& caps = arch_->capabilities();
    if (cfg.spec_k < 0) {
        cfg.spec_k = caps.default_spec_k;
    }
    cfg.spec_k = std::clamp(cfg.spec_k, 0, kMaxSpecK);
    if (!cfg.load_spec) {
        cfg.spec_k = 0;
    }
    cfg.max_batch_size = std::clamp(cfg.max_batch_size, 1, kMaxBatchSize);
    cfg.max_seq_len    = std::clamp(cfg.max_seq_len, caps.kv_block_size, manifest.max_position_embeddings);
    cfg.burst_steps    = std::clamp(cfg.burst_steps, 1, kRingDepth);

    const int max_reqs     = cfg.max_batch_size;
    const int max_dec_toks = std::max(max_reqs * (kMaxSpecK + 1), kRingMinRows);
    const int max_toks     = std::max({cfg.max_batched_tokens, cfg.prefill_chunk_size,
                                       max_dec_toks, kRingMinRows});
    const size_t extra_arch_bytes = arch_->extra_arena_bytes(cfg, manifest, max_toks, max_dec_toks);

    if (!ctx_.init(cfg, manifest, caps.mtp_state_dim, extra_arch_bytes, caps.pp_act_dim)) {
        std::fprintf(stderr, "[sybila] ERROR: GpuContext::init failed\n");
        arch_.reset();
        return false;
    }

    // Open hardened SafetensorsIndex and load model weights across all PP x TP ranks
    SafetensorsIndex ckpt;
    std::string serr;
    if (!ckpt.open(cfg.model_dir, &serr)) {
        std::fprintf(stderr, "[sybila] ERROR: SafetensorsIndex::open('%s') failed: %s\n",
                     cfg.model_dir.c_str(), serr.c_str());
        shutdown();
        return false;
    }
    if (!arch_->load_weights(ctx_, ckpt)) {
        std::fprintf(stderr, "[sybila] ERROR: IModelArch::load_weights failed\n");
        shutdown();
        return false;
    }
    if (!arch_->is_spec_loaded()) {
        ctx_.cfg.spec_k = 0;
    }

    // Compute shared 1M Paged KV pool size from real VRAM & per-stage bytes_per_block
    // (When pp_size > 1, each stage stores only ~1/pp_size of layers -> ~PPx more unique KV tokens!)
    size_t vram_bytes = ctx_.device_total_vram_bytes(0);
    for (int r = 1; r < ctx_.total_ranks; ++r) {
        const size_t rb = ctx_.device_total_vram_bytes(r);
        if (rb > 0 && (vram_bytes == 0 || rb < vram_bytes)) vram_bytes = rb;
    }
    const size_t bytes_per_blk = arch_->kv_bytes_per_block(ctx_.cfg, ctx_.manifest);
    const size_t non_kv_bytes  = arch_->estimate_non_kv_vram_bytes(ctx_.cfg, ctx_.manifest);
    const int    kv_bs         = caps.kv_block_size;
    const int    max_blocks    = compute_unified_kv_pool_blocks(
        ctx_.cfg, vram_bytes, bytes_per_blk, non_kv_bytes, kv_bs);
    const int    max_blocks_per_req = (ctx_.cfg.max_seq_len + kv_bs - 1) / kv_bs + 2;

    int eff_pc_slots = std::max(0, ctx_.cfg.prefix_cache_slots);
    if (ctx_.total_ranks <= 1 && eff_pc_slots > 4) eff_pc_slots = 4;

    if (!arch_->alloc_state_pools(ctx_, max_reqs, max_blocks, max_blocks_per_req, eff_pc_slots)) {
        std::fprintf(stderr, "[sybila] ERROR: IModelArch::alloc_state_pools failed\n");
        shutdown();
        return false;
    }

    kv_pool_.init(max_reqs, max_blocks, max_blocks_per_req, kv_bs);
    (void)ctx_.init_block_table_staging(max_reqs, max_blocks_per_req);

    RadixPrefixCache::Config pcfg;
    pcfg.max_entries     = eff_pc_slots;
    pcfg.kv_block_size   = kv_bs;
    pcfg.min_prefix_len  = kv_bs;
    pcfg.swa_replay_toks = caps.swa_replay_tokens;
    pcfg.has_recurrent   = caps.supports_recurrent_state;
    prefix_cache_.init(pcfg);

    saved_max_reqs_           = max_reqs;
    saved_max_blocks_         = max_blocks;
    saved_max_blocks_per_req_ = max_blocks_per_req;
    saved_eff_pc_slots_       = eff_pc_slots;
    saved_pc_cfg_             = pcfg;
    slot_bias_dirty_.assign(static_cast<size_t>(max_reqs), 0u);
    slot_bitmask_dirty_.assign(static_cast<size_t>(max_reqs), 0u);

    if (ctx_.cfg.enable_sliding_k) {
        const int sk_max = (ctx_.cfg.spec_k > 0) ? ctx_.cfg.spec_k : caps.default_spec_k;
        sliding_k_.init(SlidingKConfig::for_family(ctx_.manifest.family, sk_max, max_reqs));
    }
    if (ctx_.cfg.enable_ngram_spec && ctx_.cfg.ngram_spec_k > 0) {
        NgramSpecConfig ng_cfg{};
        ng_cfg.max_slots   = max_reqs;
        ng_cfg.max_draft_k = std::clamp(ctx_.cfg.ngram_spec_k, 1, kMaxSpecK);
        ngram_drafter_.init(ng_cfg);
    }
    {
        MixedBatchConfig mb_cfg{};
        mb_cfg.token_budget      = std::min(512, std::max(64, ctx_.cfg.prefill_chunk_size));
        mb_cfg.min_prefill_chunk = 64;
        mb_cfg.max_prefill_chunk = std::max(64, ctx_.cfg.prefill_chunk_size);
        mb_cfg.enable_mixed_step = ctx_.cfg.adaptive_prefill_chunk;
        mixed_planner_.configure(mb_cfg);
    }

    if (ctx_.cfg.cpu_offload_bytes > 0 && bytes_per_blk > 0) {
        if (!shm_arc_.init(ctx_.cfg.cpu_offload_bytes, bytes_per_blk,
                           /*bounce_mb=*/32, /*num_bounce_bufs=*/4,
                           ctx_.cfg.device_ids[0])) {
            std::fprintf(stderr, "[sybila] WARNING: ShmArcOffload::init failed; continuing GPU-only\n");
        }
    }

    // Initialize Dynamic Multi-LoRA manager + auto-discover --lora-dir + load explicit --lora entries
    if (ctx_.cfg.max_loras > 0) {
        const int lora_layers = std::max(ctx_.manifest.num_layers, ctx_.manifest.num_blocks);
        int lora_kv_heads = 0;
        if (ctx_.manifest.family == ModelFamily::kQwen4) {
            lora_kv_heads = ctx_.manifest.qwen4.attn_kv_heads;
        } else if (ctx_.manifest.family == ModelFamily::kNemoChonk) {
            lora_kv_heads = ctx_.manifest.nemochonk.dsa_n_kv_heads;
        } else if (ctx_.manifest.family == ModelFamily::kGeneric) {
            lora_kv_heads = ctx_.manifest.generic.num_key_value_heads;
        }
        if (!lora_mgr_.init(&ctx_, lora_layers, ctx_.cfg.max_loras, ctx_.cfg.max_lora_rank,
                            max_toks, lora_kv_heads)) {
            std::fprintf(stderr, "[sybila] WARNING: LoraManager::init failed; continuing without dynamic LoRA\n");
        } else {
            if (!ctx_.cfg.lora_dir.empty()) {
                for (const auto& [lname, lpath] : discover_lora_adapters(ctx_.cfg.lora_dir)) {
                    std::string lerr;
                    if (!lora_mgr_.load_adapter(lname, lpath, &lerr)) {
                        std::fprintf(stderr, "[sybila] WARNING: Auto-discovered LoRA '%s' (%s) skipped: %s\n",
                                     lname.c_str(), lpath.c_str(), lerr.c_str());
                    }
                }
            }
            for (const auto& [lname, lpath] : ctx_.cfg.initial_loras) {
                std::string lerr;
                if (!lora_mgr_.load_adapter(lname, lpath, &lerr)) {
                    std::fprintf(stderr, "[sybila] ERROR: Failed loading --lora %s=%s: %s\n",
                                 lname.c_str(), lpath.c_str(), lerr.c_str());
                    shutdown();
                    return false;
                }
            }
            last_lora_graph_ver_ = lora_mgr_.topology_version();
        }
    }

    sleep_level_.store(0, std::memory_order_release);
    sleep_draining_.store(false, std::memory_order_release);
    scheduler_was_running_ = false;
    scheduler_    = create_scheduler(*this);
    initialized_  = true;
    boot_seconds_ = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    const double pool_mtoks =
        static_cast<double>(static_cast<int64_t>(max_blocks) * kv_bs) / 1.0e6;
    const double pool_gib =
        static_cast<double>(static_cast<size_t>(max_blocks) * bytes_per_blk) / (1024.0 * 1024.0 * 1024.0);
    std::fprintf(stderr,
        "[sybila] SybilaEngine ready in %.2fs: family=%s PP=%d x TP=%d EP=%d spec_k=%d sliding_k=%d ngram_k=%d burst=%d "
        "KV=%d blks (%.2fM toks, %.2f GiB/GPU) pc_slots=%d hipgraph=%d\n",
        boot_seconds_, model_family_name(ctx_.manifest.family), ctx_.pp_size, ctx_.tp_size,
        ctx_.cfg.is_ep_active() ? ctx_.cfg.ep_size : 1,
        ctx_.cfg.spec_k, ctx_.cfg.enable_sliding_k ? 1 : 0,
        ctx_.cfg.enable_ngram_spec ? ctx_.cfg.ngram_spec_k : 0,
        ctx_.cfg.burst_steps, max_blocks, pool_mtoks, pool_gib,
        eff_pc_slots, ctx_.cfg.enable_hipgraph ? 1 : 0);
    return true;
}

void SybilaEngine::shutdown() {
    if (scheduler_) {
        stop_scheduler();
        scheduler_.reset();
    }
    if (initialized_) {
        graphs_.clear(ctx_);
        lora_mgr_.shutdown();
        prefix_cache_.clear(&kv_pool_);
        shm_arc_.shutdown();
        if (arch_) {
            arch_->free_resources(ctx_);
        }
        initialized_ = false;
    }
    sleep_level_.store(0, std::memory_order_release);
    sleep_draining_.store(false, std::memory_order_release);
    scheduler_was_running_ = false;
    ctx_.shutdown();
    arch_.reset();
}

bool SybilaEngine::sleep(int level) {
    std::lock_guard<std::mutex> lk(sleep_mu_);
    if (!initialized_ || !arch_) return false;
    if (level != 1 && level != 2) return false;

    const int cur_level = sleep_level_.load(std::memory_order_acquire);
    if (cur_level == level) return true;
    if (cur_level == 2 && level == 1) return false;

    if (cur_level == 1 && level == 2) {
        if (!arch_->sleep_weights(ctx_, 2)) return false;
        sleep_level_.store(2, std::memory_order_release);
        return true;
    }

    // Reject new requests while active requests finish draining cleanly.
    sleep_draining_.store(true, std::memory_order_release);
    scheduler_was_running_ = is_scheduler_running();
    drain_and_stop_scheduler();

    ctx_.parallel_for_ranks([&](int rank) {
        const int dev = ctx_.cfg.device_ids[static_cast<size_t>(rank)];
        (void)hipSetDevice(dev);
        if (ctx_.main_streams[rank])     (void)hipStreamSynchronize(ctx_.main_streams[rank]);
        if (ctx_.aux_streams[rank])      (void)hipStreamSynchronize(ctx_.aux_streams[rank]);
        if (ctx_.main_dec_streams[rank]) (void)hipStreamSynchronize(ctx_.main_dec_streams[rank]);
    });

    graphs_.clear(ctx_);
    prefix_cache_.clear(&kv_pool_);
    kv_pool_.release_all_active_blocks();
    arch_->free_state_pools(ctx_);
    ctx_.free_root_staging_buffers();
    ctx_.free_block_table_staging();

    if (!arch_->sleep_weights(ctx_, level)) {
        // Attempt clean recovery if weight sleep failed (e.g. host OOM on L1)
        (void)ctx_.alloc_root_staging_buffers();
        if (arch_->alloc_state_pools(ctx_, saved_max_reqs_, saved_max_blocks_,
                                     saved_max_blocks_per_req_, saved_eff_pc_slots_)) {
            kv_pool_.init(saved_max_reqs_, saved_max_blocks_, saved_max_blocks_per_req_,
                          saved_pc_cfg_.kv_block_size);
            (void)ctx_.init_block_table_staging(saved_max_reqs_, saved_max_blocks_per_req_);
            prefix_cache_.init(saved_pc_cfg_);
        }
        sleep_draining_.store(false, std::memory_order_release);
        if (scheduler_was_running_) start_scheduler();
        return false;
    }

    sleep_level_.store(level, std::memory_order_release);
    sleep_draining_.store(false, std::memory_order_release);
    return true;
}

bool SybilaEngine::wake_up() {
    std::lock_guard<std::mutex> lk(sleep_mu_);
    if (!initialized_ || !arch_) return false;

    const int cur_level = sleep_level_.load(std::memory_order_acquire);
    if (cur_level == 0) return true;

    SafetensorsIndex ckpt;
    SafetensorsIndex* ckpt_ptr = nullptr;
    if (cur_level == 2) {
        std::string serr;
        if (!ckpt.open(ctx_.cfg.model_dir, &serr)) {
            std::fprintf(stderr, "[sybila] ERROR: wake_up SafetensorsIndex::open('%s') failed: %s\n",
                         ctx_.cfg.model_dir.c_str(), serr.c_str());
            return false;
        }
        ckpt_ptr = &ckpt;
    }

    if (!arch_->wake_weights(ctx_, ckpt_ptr)) {
        std::fprintf(stderr, "[sybila] ERROR: wake_up IModelArch::wake_weights failed\n");
        return false;
    }
    if (!ctx_.alloc_root_staging_buffers()) {
        std::fprintf(stderr, "[sybila] ERROR: wake_up alloc_root_staging_buffers failed\n");
        return false;
    }
    if (!arch_->alloc_state_pools(ctx_, saved_max_reqs_, saved_max_blocks_,
                                  saved_max_blocks_per_req_, saved_eff_pc_slots_)) {
        std::fprintf(stderr, "[sybila] ERROR: wake_up alloc_state_pools failed\n");
        return false;
    }

    kv_pool_.init(saved_max_reqs_, saved_max_blocks_, saved_max_blocks_per_req_,
                  saved_pc_cfg_.kv_block_size);
    (void)ctx_.init_block_table_staging(saved_max_reqs_, saved_max_blocks_per_req_);
    prefix_cache_.init(saved_pc_cfg_);
    sliding_k_.reset_all();
    ngram_drafter_.reset_all();
    slot_bias_dirty_.assign(static_cast<size_t>(saved_max_reqs_), 0u);
    slot_bitmask_dirty_.assign(static_cast<size_t>(saved_max_reqs_), 0u);

    sleep_level_.store(0, std::memory_order_release);
    if (scheduler_was_running_) {
        start_scheduler();
    }
    return true;
}

void SybilaEngine::set_spec_k(int k) {
    if (!initialized_) return;
    int eff = std::clamp(k, 0, kMaxSpecK);
    if (!arch_ || !arch_->is_spec_loaded()) eff = 0;
    ctx_.cfg.spec_k = eff;
    if (ctx_.cfg.enable_sliding_k && eff > 0) {
        sliding_k_.init(SlidingKConfig::for_family(ctx_.manifest.family, eff, saved_max_reqs_));
    }
}

void SybilaEngine::set_burst_steps(int burst) {
    ctx_.cfg.burst_steps = std::clamp(burst, 1, kRingDepth);
}

void SybilaEngine::set_hipgraph(bool enable) {
    ctx_.cfg.enable_hipgraph = enable;
}

void SybilaEngine::set_dual_stream(bool enable) {
    if (ctx_.cfg.enable_dual_stream != enable) {
        ctx_.cfg.enable_dual_stream = enable;
        if (initialized_) graphs_.clear(ctx_);
    }
}

void SybilaEngine::set_profile_stages(bool enable) {
    ctx_.cfg.profile_stages = enable;
}

void SybilaEngine::clear_prefix_cache() {
    prefix_cache_.clear(&kv_pool_);
}

bool SybilaEngine::load_lora(const std::string& name, const std::string& adapter_dir, std::string* err) {
    if (!initialized_ || !lora_mgr_.is_initialized()) {
        if (err) *err = "Dynamic LoRA is disabled (--max-loras 0) or engine not initialized";
        return false;
    }
    if (sleep_level_.load(std::memory_order_acquire) != 0) {
        if (err) *err = "Engine is sleeping; wake_up before loading LoRA";
        return false;
    }
    return lora_mgr_.load_adapter(name, adapter_dir, err);
}

bool SybilaEngine::unload_lora(const std::string& name, std::string* err) {
    if (!initialized_ || !lora_mgr_.is_initialized()) {
        if (err) *err = "Dynamic LoRA is disabled or engine not initialized";
        return false;
    }
    return lora_mgr_.unload_adapter(name, err);
}

bool SybilaEngine::has_lora(std::string_view name) const {
    return lora_mgr_.is_initialized() && lora_mgr_.has_adapter(name);
}

std::vector<LoraAdapterInfo> SybilaEngine::list_loras() const {
    if (!lora_mgr_.is_initialized()) return {};
    return lora_mgr_.list_adapters();
}

// ============================================================================
// KV Block Table Upload, Eviction & Penalty Helpers
// ============================================================================

void SybilaEngine::upload_block_tables() {
    const auto&  hbt      = kv_pool_.host_block_table();
    const int    max_reqs = kv_pool_.max_reqs();
    const int    stride   = kv_pool_.max_blocks_per_req();
    const size_t total_el = static_cast<size_t>(max_reqs) * static_cast<size_t>(stride);
    if (total_el == 0 || hbt.size() < total_el) return;

    auto& bt = ctx_.bt_staging;
    const bool has_staging =
        (bt.pinned_table != nullptr && bt.max_reqs == max_reqs && bt.max_blocks_per_req == stride);

    if (!has_staging) {
        const size_t nbytes = total_el * sizeof(int32_t);
        ctx_.parallel_for_ranks([&](int rank) {
            int32_t* dst = arch_->block_table_dev(rank);
            if (dst) {
                (void)hipMemcpyAsync(dst, hbt.data(), nbytes,
                                     hipMemcpyHostToDevice, ctx_.main_streams[rank]);
            }
        });
        kv_pool_.clear_all_dirty_rows();
        return;
    }

    auto sync_prev_bt_upload = [&]() {
        if (!bt.ev_recorded) return;
        for (int rank = 0; rank < ctx_.total_ranks; ++rank) {
            if (bt.upload_ev[rank]) {
                (void)hipEventSynchronize(bt.upload_ev[rank]);
            }
        }
        std::fill(bt.last_ev_lo.begin(), bt.last_ev_lo.end(), 0);
        std::fill(bt.last_ev_hi.begin(), bt.last_ev_hi.end(), 0);
        bt.ev_recorded = false;
    };

    if (bt.full_sync_needed || max_reqs > kMaxBatchSize) {
        sync_prev_bt_upload();
        const size_t nbytes = total_el * sizeof(int32_t);
        std::memcpy(bt.pinned_table, hbt.data(), nbytes);
        ctx_.parallel_for_ranks([&](int rank) {
            int32_t* dst = arch_->block_table_dev(rank);
            const hipStream_t st = ctx_.main_streams[rank];
            if (dst) {
                (void)hipMemcpyAsync(dst, bt.pinned_table, nbytes,
                                     hipMemcpyHostToDevice, st);
            }
            if (bt.upload_ev[rank]) {
                (void)hipEventRecord(bt.upload_ev[rank], st);
            }
        });
        std::fill(bt.last_ev_lo.begin(), bt.last_ev_lo.end(), 0);
        std::fill(bt.last_ev_hi.begin(), bt.last_ev_hi.end(), stride);
        bt.ev_recorded      = true;
        bt.full_sync_needed = false;
        kv_pool_.clear_all_dirty_rows();
        return;
    }

    // Dirty-row incremental pinned H2D: unmodified rows copy 0 bytes; growing 1 KV block
    // during 128k-1M decode copies a single 4-byte async pinned H2D with zero host sync!
    struct DirtySlice {
        int req_slot;
        int lo;
        int hi;
    };
    DirtySlice dirty_slices[kMaxBatchSize];
    int  n_dirty            = 0;
    bool overlaps_in_flight = false;

    for (int r = 0; r < max_reqs; ++r) {
        int lo = 0, hi = 0;
        if (!kv_pool_.row_dirty_range(r, lo, hi)) continue;
        dirty_slices[n_dirty++] = DirtySlice{r, lo, hi};
        const size_t ru = static_cast<size_t>(r);
        if (bt.ev_recorded && lo < bt.last_ev_hi[ru] && hi > bt.last_ev_lo[ru]) {
            overlaps_in_flight = true;
        }
    }
    if (n_dirty == 0) return;

    if (overlaps_in_flight) {
        sync_prev_bt_upload();
    }

    for (int i = 0; i < n_dirty; ++i) {
        const auto& ds = dirty_slices[i];
        const size_t off =
            static_cast<size_t>(ds.req_slot) * static_cast<size_t>(stride) +
            static_cast<size_t>(ds.lo);
        const size_t cnt = static_cast<size_t>(ds.hi - ds.lo);
        std::memcpy(bt.pinned_table + off, hbt.data() + off, cnt * sizeof(int32_t));
    }

    ctx_.parallel_for_ranks([&](int rank) {
        int32_t* dst = arch_->block_table_dev(rank);
        const hipStream_t st = ctx_.main_streams[rank];
        if (dst) {
            for (int i = 0; i < n_dirty; ++i) {
                const auto& ds = dirty_slices[i];
                const size_t off =
                    static_cast<size_t>(ds.req_slot) * static_cast<size_t>(stride) +
                    static_cast<size_t>(ds.lo);
                const size_t nbytes = static_cast<size_t>(ds.hi - ds.lo) * sizeof(int32_t);
                (void)hipMemcpyAsync(dst + off, bt.pinned_table + off, nbytes,
                                     hipMemcpyHostToDevice, st);
            }
        }
        if (bt.upload_ev[rank]) {
            (void)hipEventRecord(bt.upload_ev[rank], st);
        }
    });

    for (int i = 0; i < n_dirty; ++i) {
        const auto& ds = dirty_slices[i];
        const size_t ru = static_cast<size_t>(ds.req_slot);
        if (bt.last_ev_lo[ru] >= bt.last_ev_hi[ru]) {
            bt.last_ev_lo[ru] = ds.lo;
            bt.last_ev_hi[ru] = ds.hi;
        } else {
            if (ds.lo < bt.last_ev_lo[ru]) bt.last_ev_lo[ru] = ds.lo;
            if (ds.hi > bt.last_ev_hi[ru]) bt.last_ev_hi[ru] = ds.hi;
        }
        kv_pool_.clear_row_dirty(ds.req_slot);
    }
    bt.ev_recorded = true;
}

bool SybilaEngine::evict_one_prefix_entry(int pinned_entry_idx) {
    return prefix_cache_.evict_one_lru(kv_pool_, pinned_entry_idx);
}

bool SybilaEngine::ensure_req_kv_capacity(int req_slot, int target_len, int pinned_entry_idx) {
    hipStream_t writer_streams[4] = {};
    const int n_streams = ctx_.collect_rank0_writer_streams(writer_streams);
    auto evict_cb = [&]() -> bool { return evict_one_prefix_entry(pinned_entry_idx); };
    return kv_pool_.ensure_blocks_allocated(
        req_slot, target_len, evict_cb,
        shm_arc_.enabled() ? &shm_arc_ : nullptr,
        writer_streams, n_streams);
}

void SybilaEngine::populate_prompt_seen_bits(int req_slot, const std::vector<int32_t>& prompt) {
    const int words = ctx_.manifest.prompt_seen_words();
    const int vocab = ctx_.manifest.vocab_size;
    std::vector<uint32_t> bits(static_cast<size_t>(words), 0u);
    for (int32_t tok : prompt) {
        if (tok >= 0 && tok < vocab) {
            bits[static_cast<size_t>(tok >> 5)] |= (1u << (tok & 31));
        }
    }
    const int root = ctx_.last_stage_root();
    const int devr = ctx_.cfg.device_ids[static_cast<size_t>(root)];
    (void)hipSetDevice(devr);
    uint32_t* dst = ctx_.arena[root].prompt_seen_bits +
                    static_cast<size_t>(req_slot) * static_cast<size_t>(words);
    (void)hipMemcpyAsync(dst, bits.data(), bits.size() * sizeof(uint32_t),
                         hipMemcpyHostToDevice, ctx_.main_streams[root]);
}

void SybilaEngine::reset_slot_penalties(int req_slot) {
    const int vocab = ctx_.manifest.vocab_size;
    const int root  = ctx_.last_stage_root();
    const int devr  = ctx_.cfg.device_ids[static_cast<size_t>(root)];
    (void)hipSetDevice(devr);
    uint16_t* dst = ctx_.arena[root].gen_token_counts +
                    static_cast<size_t>(req_slot) * static_cast<size_t>(vocab);
    (void)hipMemsetAsync(dst, 0, static_cast<size_t>(vocab) * sizeof(uint16_t), ctx_.main_streams[root]);
}

void SybilaEngine::commit_tokens_to_penalties(int req_slot, const std::vector<int32_t>& tokens) {
    if (tokens.empty()) return;
    const int root  = ctx_.last_stage_root();
    auto& ar        = ctx_.arena[root];
    const int vocab = ctx_.manifest.vocab_size;
    if (!ar.gen_token_counts || !ar.logprob_chosen_ids_dev || !ar.sampling_num_accepted || !ar.step_req_slots) {
        return;
    }
    const int devr = ctx_.cfg.device_ids[static_cast<size_t>(root)];
    (void)hipSetDevice(devr);
    const hipStream_t st = ctx_.main_streams[root];
    const int chunk_cap  = std::max(1, ar.max_dec_toks);

    const int32_t rslot_i32 = req_slot;
    (void)hipMemcpyAsync(ar.step_req_slots, &rslot_i32, sizeof(int32_t), hipMemcpyHostToDevice, st);

    for (size_t off = 0; off < tokens.size(); off += static_cast<size_t>(chunk_cap)) {
        const int32_t n = static_cast<int32_t>(
            std::min<size_t>(tokens.size() - off, static_cast<size_t>(chunk_cap)));
        (void)hipMemcpyAsync(ar.logprob_chosen_ids_dev, tokens.data() + off,
                             static_cast<size_t>(n) * sizeof(int32_t), hipMemcpyHostToDevice, st);
        (void)hipMemcpyAsync(ar.sampling_num_accepted, &n, sizeof(int32_t), hipMemcpyHostToDevice, st);
        sybila_penalty_commit_sampled(
            ar.logprob_chosen_ids_dev,
            ar.sampling_num_accepted,
            ar.step_req_slots,
            ar.gen_token_counts,
            /*num_reqs=*/1,
            /*max_spec_stride=*/n,
            vocab,
            st);
        (void)hipStreamSynchronize(st);
    }
}

void SybilaEngine::reset_slot_bitmask(int req_slot, bool use_dec_stream) {
    const int root = ctx_.last_stage_root();
    auto& ar       = ctx_.arena[root];
    if (req_slot < 0 || req_slot >= ar.max_reqs) return;
    if (!ar.vocab_bitmask_dev || !ar.vocab_bitmask_host || ar.bitmask_words <= 0) return;

    // Zero-overhead fast path: alloc_root_staging_buffers() pre-fills all rows with 0xFF,
    // so skip memset + 32 KB H2D copy unless this slot was previously masked by grammar!
    if (static_cast<size_t>(req_slot) < slot_bitmask_dirty_.size() &&
        slot_bitmask_dirty_[static_cast<size_t>(req_slot)] == 0u) {
        return;
    }

    const size_t offset = static_cast<size_t>(req_slot) * static_cast<size_t>(ar.bitmask_words);
    const size_t nbytes = static_cast<size_t>(ar.bitmask_words) * sizeof(uint32_t);
    std::memset(ar.vocab_bitmask_host + offset, 0xFF, nbytes);

    (void)hipSetDevice(ctx_.cfg.device_ids[static_cast<size_t>(root)]);
    const hipStream_t st = ctx_.decode_stream(root, use_dec_stream);
    (void)hipMemcpyAsync(ar.vocab_bitmask_dev + offset, ar.vocab_bitmask_host + offset,
                         nbytes, hipMemcpyHostToDevice, st);
    if (static_cast<size_t>(req_slot) < slot_bitmask_dirty_.size()) {
        slot_bitmask_dirty_[static_cast<size_t>(req_slot)] = 0u;
    }
}

void SybilaEngine::update_slot_bitmask(int req_slot,
                                       const grammar::GrammarMatcher& matcher,
                                       const grammar::VocabIndex& vocab_idx,
                                       bool use_dec_stream) {
    const int root = ctx_.last_stage_root();
    auto& ar       = ctx_.arena[root];
    if (req_slot < 0 || req_slot >= ar.max_reqs) return;
    if (!ar.vocab_bitmask_dev || !ar.vocab_bitmask_host || ar.bitmask_words <= 0) return;

    const size_t offset = static_cast<size_t>(req_slot) * static_cast<size_t>(ar.bitmask_words);
    const size_t nbytes = static_cast<size_t>(ar.bitmask_words) * sizeof(uint32_t);
    uint32_t* host_row  = ar.vocab_bitmask_host + offset;

    // Zero all words first so any padded model vocab IDs >= vocab_idx.vocab_size() stay masked out!
    std::memset(host_row, 0, nbytes);
    const int fill_words = std::min(ar.bitmask_words, vocab_idx.num_words());
    if (fill_words > 0) {
        matcher.fill_token_bitmask(vocab_idx, host_row, fill_words);
    }

    (void)hipSetDevice(ctx_.cfg.device_ids[static_cast<size_t>(root)]);
    const hipStream_t st = ctx_.decode_stream(root, use_dec_stream);
    (void)hipMemcpyAsync(ar.vocab_bitmask_dev + offset, host_row, nbytes,
                         hipMemcpyHostToDevice, st);
    if (static_cast<size_t>(req_slot) < slot_bitmask_dirty_.size()) {
        slot_bitmask_dirty_[static_cast<size_t>(req_slot)] = 1u;
    }
}

void SybilaEngine::upload_per_row_bitmasks(const uint32_t* packed_bitmasks,
                                           int total_rows,
                                           bool use_dec_stream) {
    const int root = ctx_.last_stage_root();
    auto& ar       = ctx_.arena[root];
    if (!packed_bitmasks || total_rows <= 0 || ar.bitmask_words <= 0) return;
    if (!ar.vocab_bitmask_dev || !ar.vocab_bitmask_host) return;

    const int max_rows = std::max(ar.max_reqs, ar.max_dec_toks);
    const int rows = std::min(total_rows, max_rows);
    const size_t nbytes = static_cast<size_t>(rows) * static_cast<size_t>(ar.bitmask_words) * sizeof(uint32_t);
    std::memcpy(ar.vocab_bitmask_host, packed_bitmasks, nbytes);

    (void)hipSetDevice(ctx_.cfg.device_ids[static_cast<size_t>(root)]);
    const hipStream_t st = ctx_.decode_stream(root, use_dec_stream);
    (void)hipMemcpyAsync(ar.vocab_bitmask_dev, ar.vocab_bitmask_host, nbytes,
                         hipMemcpyHostToDevice, st);

    const int mark_n = std::min(rows, static_cast<int>(slot_bitmask_dirty_.size()));
    for (int i = 0; i < mark_n; ++i) {
        slot_bitmask_dirty_[static_cast<size_t>(i)] = 1u;
    }
}

void SybilaEngine::upload_slot_logit_bias(int req_slot,
                                          const std::vector<std::pair<int32_t, float>>& logit_bias) {
    const int root = ctx_.last_stage_root();
    auto& ar       = ctx_.arena[root];
    if (req_slot < 0 || req_slot >= ar.max_reqs) return;
    if (!ar.logit_bias_ids_dev || !ar.logit_bias_vals_dev || !ar.logit_bias_counts_dev) return;

    const bool was_dirty = (static_cast<size_t>(req_slot) < slot_bias_dirty_.size())
        ? (slot_bias_dirty_[static_cast<size_t>(req_slot)] != 0u)
        : true;

    // Zero-overhead fast path: skip hipSetDevice + H2D + hipStreamSynchronize when bias is unused!
    if (logit_bias.empty() && !was_dirty) {
        return;
    }

    int32_t ids[GpuContext::max_logit_bias_per_req];
    float   vals[GpuContext::max_logit_bias_per_req];
    int32_t cnt = 0;
    const int vocab = ctx_.manifest.vocab_size;

    for (const auto& kv : logit_bias) {
        if (cnt >= GpuContext::max_logit_bias_per_req) break;
        const int32_t tid = kv.first;
        const float   bv  = kv.second;
        if (tid >= 0 && tid < vocab && std::isfinite(bv)) {
            ids[cnt]  = tid;
            vals[cnt] = bv;
            ++cnt;
        }
    }

    (void)hipSetDevice(ctx_.cfg.device_ids[static_cast<size_t>(root)]);
    const hipStream_t st = ctx_.main_streams[root];
    if (cnt == 0) {
        // Async zero without host stall when clearing a previously biased slot!
        (void)hipMemsetAsync(ar.logit_bias_counts_dev + req_slot, 0, sizeof(int32_t), st);
        if (static_cast<size_t>(req_slot) < slot_bias_dirty_.size()) {
            slot_bias_dirty_[static_cast<size_t>(req_slot)] = 0u;
        }
        return;
    }

    const size_t base_off =
        static_cast<size_t>(req_slot) * static_cast<size_t>(GpuContext::max_logit_bias_per_req);
    (void)hipMemcpyAsync(ar.logit_bias_ids_dev + base_off, ids,
                         static_cast<size_t>(cnt) * sizeof(int32_t), hipMemcpyHostToDevice, st);
    (void)hipMemcpyAsync(ar.logit_bias_vals_dev + base_off, vals,
                         static_cast<size_t>(cnt) * sizeof(float), hipMemcpyHostToDevice, st);
    (void)hipMemcpyAsync(ar.logit_bias_counts_dev + req_slot, &cnt, sizeof(int32_t),
                         hipMemcpyHostToDevice, st);
    (void)hipStreamSynchronize(st);
    if (static_cast<size_t>(req_slot) < slot_bias_dirty_.size()) {
        slot_bias_dirty_[static_cast<size_t>(req_slot)] = 1u;
    }
}

void SybilaEngine::upload_slot_sampling_desc(int req_slot,
                                             const SamplingParams& sp,
                                             uint64_t seed,
                                             uint64_t rng_step) {
    SybilaSlotSamplingDesc desc{};
    desc.temperature        = sp.temperature;
    desc.top_p              = sp.top_p;
    desc.min_p              = sp.min_p;
    desc.repetition_penalty = sp.repetition_penalty;
    desc.presence_penalty   = sp.presence_penalty;
    desc.frequency_penalty  = sp.frequency_penalty;
    desc.top_k              = sp.top_k;
    desc._pad               = 0;
    desc.seed               = seed;
    desc.rng_step           = rng_step;

    const int root = ctx_.last_stage_root();
    const int devr = ctx_.cfg.device_ids[static_cast<size_t>(root)];
    (void)hipSetDevice(devr);
    (void)hipMemcpyAsync(ctx_.arena[root].sampling_descs + req_slot, &desc, sizeof(desc),
                         hipMemcpyHostToDevice, ctx_.main_streams[root]);
}

void SybilaEngine::snapshot_prefix_entry(int req_slot,
                                         int prefix_len,
                                         bool is_sys_anchor,
                                         const std::vector<int32_t>& prompt,
                                         const MultimodalInput* mm,
                                         int pinned_entry_idx,
                                         uint64_t lora_uid) {
    if (prefix_cache_.capacity() <= 0 || prefix_len <= 0) return;

    const int bs = kv_pool_.block_size();
    int n_full = prefix_len / bs;
    const int rem = prefix_len % bs;
    // If speculative MTP/DSpark is loaded and prefix_len is block-aligned (rem == 0),
    // resuming MTP runs a 1-token bridge at position (prefix_len - 1), which writes to
    // slot (bs - 1) of block (n_full - 1). Privatize that last block via CoW so shared
    // full_blocks stay 100% read-only across concurrent requests!
    const bool need_private_boundary = (rem > 0) || (arch_->is_spec_loaded() && n_full > 0);
    if (rem == 0 && need_private_boundary) {
        --n_full;
    }

    std::vector<int32_t> full_blocks;
    full_blocks.reserve(static_cast<size_t>(n_full));
    for (int lb = 0; lb < n_full; ++lb) {
        const int32_t pb = kv_pool_.block_at(req_slot, lb);
        if (pb < 0) return;
        full_blocks.push_back(pb);
    }

    // Allocate a PRIVATE boundary block if prefix_len is unaligned or MTP bridge may write (prefix_len - 1)
    int32_t boundary_src = -1;
    int32_t boundary_dst = -1;
    if (need_private_boundary) {
        boundary_src = kv_pool_.block_at(req_slot, n_full);
        if (boundary_src < 0) return;
        hipStream_t ws[4] = {};
        const int nws = ctx_.collect_rank0_writer_streams(ws);
        boundary_dst = kv_pool_.alloc_block(
            [&]() { return evict_one_prefix_entry(pinned_entry_idx); },
            shm_arc_.enabled() ? &shm_arc_ : nullptr, ws, nws);
        if (boundary_dst < 0) return;
    }

    int pc_slot = -1;
    bool was_existing = false;
    const std::vector<ImageHashSpan> empty_spans;
    const auto& spans = (mm && !mm->image_spans.empty()) ? mm->image_spans : empty_spans;
    const Digest256* fb_tag = (mm && mm->image_spans.empty() && !is_zero_digest256(mm->mm_tag))
        ? &mm->mm_tag : nullptr;

    const int eidx = prefix_cache_.insert(
        prompt, prefix_len, full_blocks, boundary_dst, is_sys_anchor,
        kv_pool_, spans, fb_tag, &pc_slot, pinned_entry_idx, &was_existing, lora_uid);
    // If entry already existed, skip re-snapshot and return unused boundary block to O(1) free queue!
    if (eidx < 0 || was_existing) {
        if (boundary_dst >= 0) kv_pool_.return_unused_block(boundary_dst);
        return;
    }

    ctx_.parallel_for_ranks([&](int rank) {
        arch_->snapshot_prefix_slot_rank(
            ctx_, rank, req_slot, pc_slot,
            boundary_src, boundary_dst, prefix_len, ctx_.main_streams[rank]);
    });
}

bool SybilaEngine::restore_prefix_entry(int req_slot,
                                        const PrefixMatchResult& hit,
                                        int pinned_entry_idx) {
    if (hit.entry_idx < 0) return false;

    int32_t dst_boundary = -1;
    if (hit.boundary_block >= 0) {
        hipStream_t ws[4] = {};
        const int nws = ctx_.collect_rank0_writer_streams(ws);
        dst_boundary = kv_pool_.alloc_block(
            [&]() { return evict_one_prefix_entry(pinned_entry_idx); },
            shm_arc_.enabled() ? &shm_arc_ : nullptr, ws, nws);
        if (dst_boundary < 0) return false;
    }

    kv_pool_.attach_prefix_blocks(req_slot, hit.full_blocks, dst_boundary);
    ctx_.parallel_for_ranks([&](int rank) {
        arch_->restore_prefix_slot_rank(
            ctx_, rank, hit.pc_slot, req_slot,
            hit.boundary_block, dst_boundary, ctx_.main_streams[rank]);
    });
    return true;
}

// ============================================================================
// Core Unified Decode/Verify Step (Greedy & Stochastic, 100% HIPGraph-Safe!)
// Supports both pp_size == 1 (zero-overhead single-graph fast path) and
// Hybrid PP x TP (pp_size > 1, per-stage graph + async UVA P2P handoff)!
// ============================================================================

void SybilaEngine::run_decode_verify_step_rank(int rank,
                                               int num_reqs,
                                               int spec_k,
                                               int max_step_ctx,
                                               bool stochastic_mode,
                                               bool use_rope_delta,
                                               bool graph_capture,
                                               StageProfile* prof,
                                               const DecodeStepExtras* extras) {
    run_decode_stage_rank(rank, ctx_.stage_of(rank), num_reqs, spec_k, max_step_ctx,
                          stochastic_mode, use_rope_delta, graph_capture, prof, extras);
}

void SybilaEngine::run_decode_stage_rank(int rank,
                                         int stage,
                                         int num_reqs,
                                         int spec_k,
                                         int max_step_ctx,
                                         bool stochastic_mode,
                                         bool use_rope_delta,
                                         bool graph_capture,
                                         StageProfile* prof,
                                         const DecodeStepExtras* extras) {
    auto& ar = ctx_.arena[rank];
    const DecodeStepExtras ex = (extras != nullptr) ? *extras : DecodeStepExtras{};
    const int  eff_draft_k = ex.skip_spec_draft ? 0 : ((ex.draft_k >= 0) ? ex.draft_k : spec_k);
    const int  qlen        = spec_k + 1;
    const int  num_tokens  = num_reqs * qlen;
    const bool is_last     = (stage == ctx_.pp_size - 1);

    // 1. Target Forward Pass for this pipeline stage (stage == 0..pp_size-1)
    TargetForwardArgs targs{};
    targs.num_reqs                = num_reqs;
    targs.num_tokens              = num_tokens;
    targs.qlen_uniform            = qlen;
    targs.max_ctx_len             = max_step_ctx;
    targs.prefill_mode            = 0;
    targs.capture_h_for_spec      = (is_last && !ex.skip_spec_draft && (spec_k > 0 || eff_draft_k > 0));
    targs.run_lm_head             = is_last;
    targs.lm_head_tok_offset      = 0;
    targs.lm_head_num_toks        = is_last ? num_tokens : 0;
    targs.use_mm_embeds           = false;
    targs.use_mrope               = false;
    targs.use_rope_delta          = use_rope_delta;
    targs.single_prefill_req_slot = 0;
    targs.output_full_logits      = (is_last && stochastic_mode);
    targs.graph_capture_mode      = graph_capture;
    targs.pp_stage                = stage;
    targs.pp_in_dev               = (stage > 0) ? ar.pp_act_in : nullptr;
    targs.pp_out_dev              = (!is_last)  ? ar.pp_act_out : nullptr;
    LoraRuntimeView lora_view{};
    if (ex.has_lora) {
        lora_view = lora_mgr_.runtime_view_for_rank(rank, true);
    }
    targs.lora                    = lora_view.active ? &lora_view : nullptr;
    targs.prof                    = prof;

    arch_->forward_target_rank(ctx_, rank, targs);
    if (prof != nullptr && rank == ctx_.last_stage_root() && !graph_capture) {
        prof->steps += 1;
    }

    if (is_last) {
        run_decode_verify_tail_rank(rank, num_reqs, spec_k, max_step_ctx,
                                    stochastic_mode, use_rope_delta, graph_capture, extras);
    }
}

void SybilaEngine::run_decode_verify_tail_rank(int rank,
                                               int num_reqs,
                                               int spec_k,
                                               int max_step_ctx,
                                               bool stochastic_mode,
                                               bool use_rope_delta,
                                               bool graph_capture,
                                               const DecodeStepExtras* extras) {
    const ModelCapabilities& caps = arch_->capabilities();
    const DecodeStepExtras ex = (extras != nullptr) ? *extras : DecodeStepExtras{};
    const int eff_draft_k = ex.skip_spec_draft ? 0 : ((ex.draft_k >= 0) ? ex.draft_k : spec_k);
    auto& ar = ctx_.arena[rank];
    const int  root    = ctx_.last_stage_root();
    const bool is_root = (rank == root);
    const hipStream_t stream = ctx_.decode_stream(rank);
    const int qlen        = spec_k + 1;
    const int num_tokens  = num_reqs * qlen;
    const int bt_stride   = kv_pool_.max_blocks_per_req();
    const int kv_bs       = kv_pool_.block_size();
    const int vocab_size  = ctx_.manifest.vocab_size;
    const int state_dim   = (caps.mtp_state_dim > 0) ? caps.mtp_state_dim : ctx_.manifest.hidden_size;

    // 2. Verify & Zero-Copy State Commit
    if (!stochastic_mode) {
        sybila_mtp_verify_and_commit(
            ar.pred_tokens,
            ar.step_input_ids,
            ar.step_positions,
            ar.step_req_slots,
            arch_->block_table_dev(rank),
            bt_stride,
            kv_bs,
            kStatePoolSlots,
            arch_->committed_slot_dev(rank),
            arch_->req_seq_lens_dev(rank),
            ar.emitted_ids,
            ar.num_accepted,
            ar.mtp_ext_ids,
            ar.mtp_ext_pos,
            ar.mtp_ext_kv_slots,
            ar.next_anchor_ids,
            num_reqs,
            spec_k,
            stream);
    } else {
        // Stochastic / Penalties / Grammar / Logit-Bias / Logprobs Verify on last_stage_root!
        sybila_xgmi_barrier(&ctx_.xgmi_peers[rank], stream);
        if (is_root) {
            sybila_gather_logits_f32(&ctx_.logits_peers, ar.full_logits_f32, num_tokens, stream);
            apply_logits_bitmask_and_bias(ar, ex.apply_bitmask, ex.per_row_bitmask, ex.apply_bias,
                                          num_reqs, qlen, vocab_size, stream);
            sybila_apply_penalties_and_filter_probs(
                ar.full_logits_f32,
                ar.sampling_argmax,
                ar.prompt_seen_bits,
                ar.gen_token_counts,
                ar.sampling_descs,
                ar.step_req_slots,
                ar.step_input_ids,
                qlen,
                /*lookahead_offset=*/1,
                /*fixed_lookahead_n=*/-1,
                num_reqs,
                qlen,
                vocab_size,
                stream);
            sybila_mtp_speculative_verify_rank0(
                ar.full_logits_f32,
                ar.sampling_argmax,
                ar.draft_probs_f32,
                ar.step_input_ids,
                ar.sampling_descs,
                ar.step_req_slots,
                ar.gen_token_counts,
                ar.sampling_emitted_ids,
                ar.sampling_num_accepted,
                num_reqs,
                spec_k,
                kMaxSpecK,
                vocab_size,
                stream);

            // Compute exact FP32 log-softmax logprobs BEFORE MTP overwrites local_logits_f32!
            // Re-gather from untouched local_logits_f32 + re-apply bitmask/bias so stochastic
            // softmax probabilities in full_logits_f32 never corrupt log-softmax computation.
            if (ex.compute_logprobs && ar.chosen_logprobs_dev != nullptr) {
                sybila_gather_logits_f32(&ctx_.logits_peers, ar.full_logits_f32, num_tokens, stream);
                apply_logits_bitmask_and_bias(ar, ex.apply_bitmask, ex.per_row_bitmask, ex.apply_bias,
                                              num_reqs, qlen, vocab_size, stream);
                const int top_k_lp = std::clamp(ex.top_logprobs_k, 0, GpuContext::max_top_logprobs);
                sybila_compute_token_logprobs(
                    ar.full_logits_f32,
                    ar.sampling_emitted_ids,
                    ar.chosen_logprobs_dev,
                    (top_k_lp > 0) ? ar.top_logprob_ids_dev : nullptr,
                    (top_k_lp > 0) ? ar.top_logprob_vals_dev : nullptr,
                    num_tokens,
                    vocab_size,
                    top_k_lp,
                    stream);
            }
        }
        sybila_xgmi_barrier(&ctx_.xgmi_peers[rank], stream);
        sybila_mtp_commit_from_decisions(
            ctx_.arena[root].sampling_emitted_ids,
            ctx_.arena[root].sampling_num_accepted,
            ar.step_positions,
            ar.step_req_slots,
            arch_->block_table_dev(rank),
            bt_stride,
            kv_bs,
            kStatePoolSlots,
            arch_->committed_slot_dev(rank),
            arch_->req_seq_lens_dev(rank),
            ar.emitted_ids,
            ar.num_accepted,
            ar.mtp_ext_ids,
            ar.mtp_ext_pos,
            ar.mtp_ext_kv_slots,
            ar.next_anchor_ids,
            num_reqs,
            spec_k,
            stream);
    }

    // 3. Speculative MTP Extend + Draft Steps (supports steady-state AND Sliding-K transitions!)
    if (eff_draft_k > 0 && !ex.skip_spec_draft &&
        caps.spec_mode == SpecMode::kMtp && arch_->is_spec_loaded()) {
        // 3a. Extend MTP on K_verify+1 tokens, computing LM-head ONLY on the B accepted rows!
        MtpForwardArgs ext{};
        ext.num_reqs           = num_reqs;
        ext.num_tokens         = num_tokens;
        ext.next_ids_dev       = ar.mtp_ext_ids;
        ext.h_in_dev           = arch_->final_hidden_for_spec_dev(rank);
        ext.positions_dev      = ar.mtp_ext_pos;
        ext.kv_slots_dev       = ar.mtp_ext_kv_slots;
        ext.tok_req_slot_dev   = ar.step_tok_req_slot;
        ext.max_ctx_len        = max_step_ctx;
        ext.h_out_dev          = ar.mtp_h_a;
        ext.preds_out_dev      = ar.mtp_step_preds; // B rows
        ext.use_mm_embeds      = false;
        ext.use_mrope          = false;
        ext.use_rope_delta     = use_rope_delta;
        ext.output_full_logits = stochastic_mode;
        ext.select_nacc_rows   = (spec_k > 0);
        ext.select_mtp_k       = spec_k;
        ext.is_prefill         = false;
        ext.graph_capture_mode = graph_capture;

        arch_->forward_mtp_rank(ctx_, rank, ext);

        const int32_t* d1_preds = ar.mtp_step_preds;
        if (stochastic_mode) {
            sybila_xgmi_barrier(&ctx_.xgmi_peers[rank], stream);
            if (is_root) {
                sybila_gather_logits_f32(&ctx_.logits_peers, ar.full_logits_f32, num_reqs, stream);
                if (ex.apply_bias) {
                    sybila_apply_vocab_bitmask_and_bias(
                        ar.full_logits_f32, nullptr, 0,
                        ar.logit_bias_ids_dev, ar.logit_bias_vals_dev, ar.logit_bias_counts_dev,
                        GpuContext::max_logit_bias_per_req,
                        ar.step_req_slots, num_reqs, 1, vocab_size, stream);
                }
                sybila_apply_penalties_and_filter_probs(
                    ar.full_logits_f32,
                    ar.sampling_argmax,
                    ar.prompt_seen_bits,
                    ar.gen_token_counts,
                    ar.sampling_descs,
                    ar.step_req_slots,
                    nullptr, 0, 0, 0,
                    num_reqs, 1, vocab_size, stream);
                sybila_sample_and_record_tokens(
                    ar.full_logits_f32,
                    ar.sampling_argmax,
                    ar.sampling_descs,
                    ar.step_req_slots,
                    ar.sampling_draft_preds,
                    ar.draft_probs_f32,
                    /*draft_step_k=*/0,
                    kMaxSpecK,
                    /*gen_token_counts=*/nullptr,
                    /*rng_tag=*/100u,
                    num_reqs, vocab_size, stream);
            }
            sybila_xgmi_barrier(&ctx_.xgmi_peers[rank], stream);
            d1_preds = ctx_.arena[root].sampling_draft_preds;
        }

        if (spec_k == 0) {
            // Sliding-K transition from K=0 -> eff_draft_k > 0 (recovery probe / warm-up)
            (void)hipMemcpyAsync(ar.mtp_cur_h, ar.mtp_h_a,
                                 static_cast<size_t>(num_reqs) * static_cast<size_t>(state_dim) * sizeof(uint16_t),
                                 hipMemcpyDeviceToDevice, stream);
            (void)hipMemcpyAsync(ar.mtp_cur_pos, ar.step_positions,
                                 static_cast<size_t>(num_reqs) * sizeof(int64_t),
                                 hipMemcpyDeviceToDevice, stream);
            sybila_mtp_advance_draft_step(
                d1_preds,
                ar.step_req_slots,
                arch_->block_table_dev(rank),
                bt_stride,
                kv_bs,
                ar.draft_tokens,
                ar.mtp_cur_ids,
                ar.mtp_cur_pos,
                ar.mtp_cur_kv_slots,
                /*draft_step_idx=*/0,
                num_reqs,
                eff_draft_k,
                stream);
        } else {
            sybila_mtp_select_extend_seed_from_step_preds(
                d1_preds,
                ar.mtp_h_a,
                ar.num_accepted,
                ar.step_req_slots,
                arch_->req_seq_lens_dev(rank),
                arch_->block_table_dev(rank),
                bt_stride,
                kv_bs,
                state_dim,
                ar.draft_tokens,
                ar.mtp_cur_ids,
                ar.mtp_cur_pos,
                ar.mtp_cur_kv_slots,
                ar.mtp_cur_h,
                num_reqs,
                spec_k,
                stream);
            if (eff_draft_k != spec_k) {
                (void)hipMemcpy2DAsync(
                    ar.draft_tokens,
                    static_cast<size_t>(eff_draft_k) * sizeof(int32_t),
                    d1_preds,
                    sizeof(int32_t),
                    sizeof(int32_t),
                    static_cast<size_t>(num_reqs),
                    hipMemcpyDeviceToDevice,
                    stream);
            }
        }

        // 3b. Draft steps k = 1 .. eff_draft_k - 1
        for (int dk = 1; dk < eff_draft_k; ++dk) {
            MtpForwardArgs dargs{};
            dargs.num_reqs           = num_reqs;
            dargs.num_tokens         = num_reqs;
            dargs.next_ids_dev       = ar.mtp_cur_ids;
            dargs.h_in_dev           = ar.mtp_cur_h;
            dargs.positions_dev      = ar.mtp_cur_pos;
            dargs.kv_slots_dev       = ar.mtp_cur_kv_slots;
            dargs.tok_req_slot_dev   = ar.step_req_slots;
            dargs.max_ctx_len        = max_step_ctx;
            dargs.h_out_dev          = ar.mtp_h_b;
            dargs.preds_out_dev      = ar.mtp_step_preds;
            dargs.use_rope_delta     = use_rope_delta;
            dargs.output_full_logits = stochastic_mode;
            dargs.select_nacc_rows   = false;
            dargs.select_mtp_k       = 0;
            dargs.is_prefill         = false;
            dargs.graph_capture_mode = graph_capture;

            arch_->forward_mtp_rank(ctx_, rank, dargs);
            std::swap(ar.mtp_cur_h, ar.mtp_h_b);

            const int32_t* dk_preds = ar.mtp_step_preds;
            if (stochastic_mode) {
                sybila_xgmi_barrier(&ctx_.xgmi_peers[rank], stream);
                if (is_root) {
                    sybila_gather_logits_f32(&ctx_.logits_peers, ar.full_logits_f32, num_reqs, stream);
                    if (ex.apply_bias) {
                        sybila_apply_vocab_bitmask_and_bias(
                            ar.full_logits_f32, nullptr, 0,
                            ar.logit_bias_ids_dev, ar.logit_bias_vals_dev, ar.logit_bias_counts_dev,
                            GpuContext::max_logit_bias_per_req,
                            ar.step_req_slots, num_reqs, 1, vocab_size, stream);
                    }
                    sybila_apply_penalties_and_filter_probs(
                        ar.full_logits_f32,
                        ar.sampling_argmax,
                        ar.prompt_seen_bits,
                        ar.gen_token_counts,
                        ar.sampling_descs,
                        ar.step_req_slots,
                        ar.draft_tokens,
                        eff_draft_k,
                        0,
                        dk,
                        num_reqs, 1, vocab_size, stream);
                    sybila_sample_and_record_tokens(
                        ar.full_logits_f32,
                        ar.sampling_argmax,
                        ar.sampling_descs,
                        ar.step_req_slots,
                        ar.sampling_draft_preds,
                        ar.draft_probs_f32,
                        dk,
                        kMaxSpecK,
                        nullptr,
                        static_cast<uint32_t>(100 + dk),
                        num_reqs, vocab_size, stream);
                }
                sybila_xgmi_barrier(&ctx_.xgmi_peers[rank], stream);
                dk_preds = ctx_.arena[root].sampling_draft_preds;
            }

            sybila_mtp_advance_draft_step(
                dk_preds,
                ar.step_req_slots,
                arch_->block_table_dev(rank),
                bt_stride,
                kv_bs,
                ar.draft_tokens,
                ar.mtp_cur_ids,
                ar.mtp_cur_pos,
                ar.mtp_cur_kv_slots,
                dk,
                num_reqs,
                eff_draft_k,
                stream);
        }
        // Keep mtp_cur_h pointer restored to deterministic address inside HIPGraph!
        if (((eff_draft_k - 1) & 1) != 0) {
            (void)hipMemcpyAsync(ar.mtp_h_b, ar.mtp_cur_h,
                                 static_cast<size_t>(num_reqs) * static_cast<size_t>(state_dim) * sizeof(uint16_t),
                                 hipMemcpyDeviceToDevice, stream);
            std::swap(ar.mtp_cur_h, ar.mtp_h_b);
        }
    } else if (eff_draft_k > 0 && !ex.skip_spec_draft &&
               caps.spec_mode == SpecMode::kDspark && arch_->is_spec_loaded()) {
        // DSpark 3-layer parallel draft + Rank-256 Markov head (100% HIPGraph-safe!)
        MtpForwardArgs dargs{};
        dargs.num_reqs           = num_reqs;
        dargs.num_tokens         = num_tokens;
        dargs.next_ids_dev       = ar.next_anchor_ids;
        dargs.h_in_dev           = arch_->final_hidden_for_spec_dev(rank);
        dargs.positions_dev      = ar.step_positions;
        dargs.tok_req_slot_dev   = ar.step_tok_req_slot;
        dargs.max_ctx_len        = max_step_ctx;
        dargs.preds_out_dev      = ar.draft_tokens;
        dargs.output_full_logits = stochastic_mode;
        dargs.select_mtp_k       = eff_draft_k;
        dargs.is_prefill         = false;
        dargs.graph_capture_mode = graph_capture;
        arch_->forward_mtp_rank(ctx_, rank, dargs);
    }

    if (stochastic_mode && is_root) {
        sybila_advance_rng_steps(ar.sampling_descs, ar.step_req_slots, num_reqs, stream);
    }

    // 4. Prepare next Target step + Publish to 64-bit host-pinned burst ring!
    const int32_t num_eos_ids = is_root
        ? static_cast<int32_t>(std::min<size_t>(
              !ctx_.manifest.eos_token_ids.empty()
                  ? ctx_.manifest.eos_token_ids.size()
                  : (ctx_.manifest.eos_token_id >= 0 ? 1ULL : 0ULL),
              16ULL))
        : 0;
    sybila_prepare_next_step_and_publish(
        ar.next_anchor_ids,
        (eff_draft_k == spec_k && spec_k > 0) ? ar.draft_tokens : nullptr,
        ar.emitted_ids,
        ar.num_accepted,
        ar.step_req_slots,
        arch_->req_seq_lens_dev(rank),
        arch_->block_table_dev(rank),
        bt_stride,
        kv_bs,
        ar.step_input_ids,
        ar.step_positions,
        ar.step_kv_slots,
        ar.step_tok_req_slot,
        is_root ? ctx_.arena[root].pinned_eos_ids : nullptr,
        num_eos_ids,
        is_root ? ctx_.arena[root].pinned_ring_toks : nullptr,
        is_root ? ctx_.arena[root].pinned_ring_nacc : nullptr,
        is_root ? ctx_.arena[root].pinned_ring_seq : nullptr,
        is_root ? ctx_.arena[root].device_stop_flag : nullptr,
        ar.dev_ring_seq,
        num_reqs,
        ctx_.cfg.max_batch_size,
        kMaxSpecK + 1,
        spec_k,
        stream);
}

void SybilaEngine::broadcast_stage_control_from_last(int num_tokens,
                                                     bool include_step_meta,
                                                     bool use_dec_streams) {
    if (!ctx_.is_pp_enabled()) return;
    const int last_s = ctx_.pp_size - 1;
    const size_t req_bytes = static_cast<size_t>(ctx_.cfg.max_batch_size) * sizeof(int32_t);
    const size_t tok_i32_b = static_cast<size_t>(std::max(0, num_tokens)) * sizeof(int32_t);
    const size_t tok_i64_b = static_cast<size_t>(std::max(0, num_tokens)) * sizeof(int64_t);

    // Phase 1: last_stage copies updated committed_slot / req_seq_lens (+ optional step_*) -> earlier stages
    ctx_.parallel_for_stage(last_s, [&](int src_rank) {
        const int tr      = ctx_.tp_rank_of(src_rank);
        const int src_dev = ctx_.cfg.device_ids[static_cast<size_t>(src_rank)];
        const hipStream_t src_st = ctx_.decode_stream(src_rank, use_dec_streams);
        const auto& sar = ctx_.arena[src_rank];

        for (int s = 0; s < last_s; ++s) {
            const int dst_rank = ctx_.global_rank(s, tr);
            const int dst_dev  = ctx_.cfg.device_ids[static_cast<size_t>(dst_rank)];
            auto& dar = ctx_.arena[dst_rank];

            if (arch_->committed_slot_dev(src_rank) && arch_->committed_slot_dev(dst_rank)) {
                (void)hipMemcpyPeerAsync(arch_->committed_slot_dev(dst_rank), dst_dev,
                                         arch_->committed_slot_dev(src_rank), src_dev,
                                         req_bytes, src_st);
            }
            if (arch_->req_seq_lens_dev(src_rank) && arch_->req_seq_lens_dev(dst_rank)) {
                (void)hipMemcpyPeerAsync(arch_->req_seq_lens_dev(dst_rank), dst_dev,
                                         arch_->req_seq_lens_dev(src_rank), src_dev,
                                         req_bytes, src_st);
            }
            if (include_step_meta && num_tokens > 0) {
                (void)hipMemcpyPeerAsync(dar.step_input_ids, dst_dev, sar.step_input_ids, src_dev, tok_i32_b, src_st);
                (void)hipMemcpyPeerAsync(dar.step_positions, dst_dev, sar.step_positions, src_dev, tok_i64_b, src_st);
                (void)hipMemcpyPeerAsync(dar.step_kv_slots,  dst_dev, sar.step_kv_slots,  src_dev, tok_i64_b, src_st);
                (void)hipMemcpyPeerAsync(dar.step_tok_req_slot, dst_dev, sar.step_tok_req_slot, src_dev, tok_i32_b, src_st);
            }
        }
        (void)hipEventRecord(ctx_.pp_handoff_ev[src_rank], src_st);
    });

    // Phase 2: earlier stages wait GPU-side on last_stage's control broadcast event (0 host sync!)
    ctx_.parallel_for_ranks([&](int dst_rank) {
        if (ctx_.stage_of(dst_rank) >= last_s) return;
        const int src_rank = ctx_.global_rank(last_s, ctx_.tp_rank_of(dst_rank));
        const hipStream_t dst_st = ctx_.decode_stream(dst_rank, use_dec_streams);
        (void)hipStreamWaitEvent(dst_st, ctx_.pp_handoff_ev[src_rank], 0);
    });
}

// ============================================================================
// Synchronous Batched & Single-Prompt Generation (Unified HIPGraph + Burst)
// ============================================================================

GenerateResult SybilaEngine::generate_one(const std::vector<int32_t>& prompt,
                                          int max_new_tokens,
                                          bool stop_on_eos,
                                          const TokenCallback& on_token,
                                          const MultimodalInput* mm) {
    return generate_batch_impl({prompt}, max_new_tokens, stop_on_eos, on_token, mm);
}

GenerateResult SybilaEngine::generate_batch(const std::vector<std::vector<int32_t>>& prompts,
                                            int max_new_tokens,
                                            bool stop_on_eos,
                                            const TokenCallback& on_token) {
    return generate_batch_impl(prompts, max_new_tokens, stop_on_eos, on_token, nullptr);
}

GenerateResult SybilaEngine::generate_batch_impl(
    const std::vector<std::vector<int32_t>>& prompts,
    int max_new_tokens,
    bool stop_on_eos,
    const TokenCallback& on_token,
    const MultimodalInput* mm)
{
    GenerateResult res;
    if (!initialized_ || sleep_level_.load(std::memory_order_acquire) != 0 || prompts.empty()) {
        if (sleep_level_.load(std::memory_order_acquire) != 0 && !prompts.empty()) {
            res.output_tokens.resize(prompts.size());
            res.finish_reasons.assign(prompts.size(), FinishReason::kError);
        }
        return res;
    }

    const int B = std::min(static_cast<int>(prompts.size()), ctx_.cfg.max_batch_size);
    const int K = ctx_.cfg.spec_k;
    const ModelCapabilities& caps = arch_->capabilities();
    const int hidden_size = ctx_.manifest.hidden_size;
    const int state_dim   = (caps.mtp_state_dim > 0) ? caps.mtp_state_dim : hidden_size;

    res.output_tokens.resize(static_cast<size_t>(B));
    res.finish_reasons.assign(static_cast<size_t>(B), FinishReason::kRunning);

    kv_pool_.release_all_active_blocks();

    const auto t_start = std::chrono::steady_clock::now();

    std::vector<int> cur_seq_lens(static_cast<size_t>(B), 0);
    std::vector<int32_t> cur_committed_slots(static_cast<size_t>(B), 0);
    std::vector<int32_t> first_tokens(static_cast<size_t>(B), 0);
    std::vector<int> hit_entries(static_cast<size_t>(B), -1);
    const bool has_mm = (mm != nullptr && !mm->empty() && B == 1);
    const bool has_mrope = (has_mm && caps.supports_mrope && !mm->mrope_pos_3d.empty());
    const int64_t rope_delta = has_mrope ? mm->mrope_delta : 0;
    const bool do_mtp    = (K > 0 && caps.spec_mode == SpecMode::kMtp && arch_->is_spec_loaded());
    const bool do_dspark = (K > 0 && caps.spec_mode == SpecMode::kDspark && arch_->is_spec_loaded());
    std::vector<int32_t> h_dspark_init_drafts(static_cast<size_t>(B * std::max(K, 1)), 0);
    const int  root            = ctx_.last_stage_root();
    const int  last_s          = ctx_.pp_size - 1;
    const bool profile_prefill = (ctx_.cfg.profile_stages && max_new_tokens == 1);
    const int  pf_chunk_cap    = std::min(
        std::max(1, ctx_.cfg.prefill_chunk_size),
        std::max(1, ctx_.pf_staging.capacity));

    // 1. Chunked Prefill for each request r = 0..B-1
    for (int r = 0; r < B; ++r) {
        std::vector<int32_t> prompt = prompts[static_cast<size_t>(r)];
        if (prompt.empty()) {
            prompt.push_back(ctx_.manifest.bos_token_id >= 0 ? ctx_.manifest.bos_token_id : 1);
        }
        const int P = std::min(static_cast<int>(prompt.size()), ctx_.cfg.max_seq_len - 1);
        prompt.resize(static_cast<size_t>(P));

        // Radix PrefixCache lookup
        PrefixMatchResult hit;
        if (prefix_cache_.capacity() > 0) {
            const std::vector<ImageHashSpan> empty_spans;
            const auto& spans = (has_mm && r == 0) ? mm->image_spans : empty_spans;
            const Digest256* fb_tag = (has_mm && r == 0 && spans.empty() && !is_zero_digest256(mm->mm_tag))
                ? &mm->mm_tag : nullptr;
            hit = prefix_cache_.lookup(prompt, spans, fb_tag, /*allow_exact_full=*/false);
        }
        hit_entries[static_cast<size_t>(r)] = hit.entry_idx;
        if (hit.effective_hit_toks > 0) {
            res.prefix_cache_hit_tokens += hit.effective_hit_toks;
        }

        // Reset recurrent state & zero committed_slot[r] = 0 asynchronously (no pageable H2D!)
        int32_t cslot = 0;
        ctx_.parallel_for_ranks([&](int rank) {
            const hipStream_t st = ctx_.main_streams[rank];
            arch_->reset_req_recurrent_state_rank(ctx_, rank, r, st);
            (void)hipMemsetAsync(arch_->committed_slot_dev(rank) + r, 0, sizeof(int32_t), st);
        });
        if (hit.entry_idx >= 0) {
            restore_prefix_entry(r, hit, hit.entry_idx);
        }

        const int target_alloc = std::min(ctx_.cfg.max_seq_len, P + std::min(max_new_tokens + 2 * (K + 1), 1024));
        if (!ensure_req_kv_capacity(r, target_alloc, hit.entry_idx)) {
            res.finish_reasons[static_cast<size_t>(r)] = FinishReason::kError;
            return res;
        }
        upload_block_tables();

        const auto ckpts = prefix_cache_.compute_checkpoint_lengths(P, 0);
        size_t ckpt_i = 0;
        int pos = hit.replay_start;
        bool prof_recorded_r = false;
        while (pos < P) {
            while (ckpt_i < ckpts.size() && ckpts[ckpt_i] <= pos) ++ckpt_i;
            int chunk_end = std::min(P, pos + pf_chunk_cap);
            bool save_after = false;
            if (ckpt_i < ckpts.size() && ckpts[ckpt_i] <= chunk_end) {
                chunk_end = ckpts[ckpt_i++];
                save_after = true;
            }
            const int clen = chunk_end - pos;
            const bool is_last = (chunk_end == P);

            // Double-buffered pinned host staging ring (0 heap allocs, 0 pageable H2D stalls!)
            const int stg_idx = ctx_.acquire_prefill_stage_slot();
            auto& pf_stg = ctx_.pf_staging.slots[stg_idx];

            std::memcpy(pf_stg.ids, prompt.data() + pos, static_cast<size_t>(clen) * sizeof(int32_t));
            for (int i = 0; i < clen; ++i) {
                pf_stg.pos[i]      = static_cast<int64_t>(pos + i);
                pf_stg.kv_slots[i] = kv_pool_.phys_kv_slot(r, pos + i);
                pf_stg.treq[i]     = r;
            }
            *pf_stg.req_slot      = r;
            pf_stg.q_start_loc[0] = 0;
            pf_stg.q_start_loc[1] = clen;

            const int pf_mode = (pos == 0) ? 1 : 2;
            const int32_t next_cslot = (pf_mode == 1) ? 0 : (cslot ^ 1);
            *pf_stg.cslot      = next_cslot;
            *pf_stg.bridge_pos = static_cast<int64_t>(pos - 1);
            *pf_stg.bridge_kv  = (pos > 0) ? kv_pool_.phys_kv_slot(r, pos - 1) : -1;
            *pf_stg.pf_len     = P;

            auto upload_pf_meta = [&](int rank) {
                auto& ar = ctx_.arena[rank];
                const hipStream_t st = ctx_.main_streams[rank];
                (void)hipMemcpyAsync(ar.step_input_ids, pf_stg.ids,
                                     static_cast<size_t>(clen) * sizeof(int32_t), hipMemcpyHostToDevice, st);
                (void)hipMemcpyAsync(ar.step_positions, pf_stg.pos,
                                     static_cast<size_t>(clen) * sizeof(int64_t), hipMemcpyHostToDevice, st);
                (void)hipMemcpyAsync(ar.step_kv_slots, pf_stg.kv_slots,
                                     static_cast<size_t>(clen) * sizeof(int64_t), hipMemcpyHostToDevice, st);
                (void)hipMemcpyAsync(ar.step_tok_req_slot, pf_stg.treq,
                                     static_cast<size_t>(clen) * sizeof(int32_t), hipMemcpyHostToDevice, st);
                (void)hipMemcpyAsync(ar.step_req_slots, pf_stg.req_slot,
                                     sizeof(int32_t), hipMemcpyHostToDevice, st);
                (void)hipMemcpyAsync(ar.step_q_start_loc, pf_stg.q_start_loc,
                                     2 * sizeof(int32_t), hipMemcpyHostToDevice, st);
                if (has_mm && r == 0) {
                    if (pos == hit.replay_start) {
                        (void)hipMemcpyAsync(ar.vis_embeds, mm->visual_embeds_bf16.data(),
                                             mm->visual_embeds_bf16.size() * sizeof(uint16_t),
                                             hipMemcpyHostToDevice, st);
                    }
                    (void)hipMemcpyAsync(ar.vis_map, mm->vis_map.data() + pos,
                                         static_cast<size_t>(clen) * sizeof(int32_t), hipMemcpyHostToDevice, st);
                    if (has_mrope) {
                        (void)hipMemcpyAsync(ar.step_mrope_pos_3d, mm->mrope_pos_3d.data() + pos * 3,
                                             static_cast<size_t>(clen) * 3ULL * sizeof(int64_t),
                                             hipMemcpyHostToDevice, st);
                    }
                }
            };

            auto run_pf_mtp_last_stage = [&](int rank) {
                if (do_dspark) {
                    auto& ar = ctx_.arena[rank];
                    const hipStream_t st = ctx_.main_streams[rank];
                    if (is_last) {
                        (void)hipMemcpyAsync(arch_->req_seq_lens_dev(rank) + r,
                                             pf_stg.pf_len, sizeof(int32_t),
                                             hipMemcpyHostToDevice, st);
                    }
                    MtpForwardArgs dargs{};
                    dargs.num_reqs                = 1;
                    dargs.num_tokens              = clen;
                    dargs.next_ids_dev            = is_last ? ar.pred_tokens : nullptr;
                    dargs.h_in_dev                = arch_->final_hidden_for_spec_dev(rank);
                    dargs.positions_dev           = ar.step_positions;
                    dargs.tok_req_slot_dev        = ar.step_tok_req_slot;
                    dargs.max_ctx_len             = chunk_end;
                    dargs.preds_out_dev           = is_last ? ar.draft_tokens : nullptr;
                    dargs.single_prefill_req_slot = r;
                    dargs.select_mtp_k            = is_last ? K : 0;
                    dargs.is_prefill              = true;
                    arch_->forward_mtp_rank(ctx_, rank, dargs);
                    return;
                }
                if (!do_mtp) return;
                auto& ar = ctx_.arena[rank];
                const hipStream_t st = ctx_.main_streams[rank];
                const uint8_t* prev_h_r =
                    static_cast<const uint8_t*>(ar.prefill_prev_h) +
                    static_cast<size_t>(r) * static_cast<size_t>(state_dim) * sizeof(uint16_t);
                if (pos > 0) {
                    (void)hipMemcpyAsync(ar.mtp_ext_ids, pf_stg.ids,
                                         sizeof(int32_t), hipMemcpyHostToDevice, st);
                    (void)hipMemcpyAsync(ar.mtp_ext_pos, pf_stg.bridge_pos,
                                         sizeof(int64_t), hipMemcpyHostToDevice, st);
                    (void)hipMemcpyAsync(ar.mtp_ext_kv_slots, pf_stg.bridge_kv,
                                         sizeof(int64_t), hipMemcpyHostToDevice, st);
                    if (has_mm && r == 0) {
                        (void)hipMemcpyAsync(ar.vis_map, mm->vis_map.data() + pos,
                                             sizeof(int32_t), hipMemcpyHostToDevice, st);
                        if (has_mrope) {
                            (void)hipMemcpyAsync(ar.step_mrope_pos_3d,
                                                 mm->mrope_pos_3d.data() + static_cast<size_t>(pos - 1) * 3ULL,
                                                 3ULL * sizeof(int64_t), hipMemcpyHostToDevice, st);
                        }
                    }
                    MtpForwardArgs bargs{};
                    bargs.num_reqs                = 1;
                    bargs.num_tokens              = 1;
                    bargs.next_ids_dev            = ar.mtp_ext_ids;
                    bargs.h_in_dev                = prev_h_r;
                    bargs.positions_dev           = ar.mtp_ext_pos;
                    bargs.kv_slots_dev            = ar.mtp_ext_kv_slots;
                    bargs.tok_req_slot_dev        = ar.step_tok_req_slot;
                    bargs.max_ctx_len             = pos;
                    bargs.h_out_dev               = nullptr;
                    bargs.preds_out_dev           = nullptr;
                    bargs.use_mm_embeds           = (has_mm && r == 0);
                    bargs.use_mrope               = (has_mrope && r == 0);
                    bargs.use_rope_delta          = false;
                    bargs.single_prefill_req_slot = r;
                    bargs.is_prefill              = true;
                    arch_->forward_mtp_rank(ctx_, rank, bargs);
                }
                if (clen > 1) {
                    const int mtp_cnt = clen - 1;
                    (void)hipMemcpyAsync(ar.mtp_ext_ids, pf_stg.ids + 1,
                                         static_cast<size_t>(mtp_cnt) * sizeof(int32_t),
                                         hipMemcpyHostToDevice, st);
                    if (has_mm && r == 0) {
                        (void)hipMemcpyAsync(ar.vis_map, mm->vis_map.data() + pos + 1,
                                             static_cast<size_t>(mtp_cnt) * sizeof(int32_t),
                                             hipMemcpyHostToDevice, st);
                        if (has_mrope && pos > 0) {
                            (void)hipMemcpyAsync(ar.step_mrope_pos_3d,
                                                 mm->mrope_pos_3d.data() + static_cast<size_t>(pos) * 3ULL,
                                                 static_cast<size_t>(mtp_cnt) * 3ULL * sizeof(int64_t),
                                                 hipMemcpyHostToDevice, st);
                        }
                    }
                    MtpForwardArgs cargs{};
                    cargs.num_reqs                = 1;
                    cargs.num_tokens              = mtp_cnt;
                    cargs.next_ids_dev            = ar.mtp_ext_ids;
                    cargs.h_in_dev                = arch_->final_hidden_for_spec_dev(rank);
                    cargs.positions_dev           = ar.step_positions;
                    cargs.kv_slots_dev            = ar.step_kv_slots;
                    cargs.tok_req_slot_dev        = ar.step_tok_req_slot;
                    cargs.max_ctx_len             = chunk_end - 1;
                    cargs.h_out_dev               = nullptr;
                    cargs.preds_out_dev           = nullptr;
                    cargs.use_mm_embeds           = (has_mm && r == 0);
                    cargs.use_mrope               = (has_mrope && r == 0);
                    cargs.use_rope_delta          = false;
                    cargs.single_prefill_req_slot = r;
                    cargs.is_prefill              = true;
                    arch_->forward_mtp_rank(ctx_, rank, cargs);
                }
                const uint8_t* h_src =
                    static_cast<const uint8_t*>(arch_->final_hidden_for_spec_dev(rank)) +
                    static_cast<size_t>(clen - 1) * static_cast<size_t>(state_dim) * sizeof(uint16_t);
                uint8_t* h_dst =
                    static_cast<uint8_t*>(ar.prefill_prev_h) +
                    static_cast<size_t>(r) * static_cast<size_t>(state_dim) * sizeof(uint16_t);
                (void)hipMemcpyAsync(h_dst, h_src,
                                     static_cast<size_t>(state_dim) * sizeof(uint16_t),
                                     hipMemcpyDeviceToDevice, st);
            };

            if (arch_->needs_host_step_prep()) {
                arch_->prepare_host_step(ctx_, pf_stg.ids, pf_stg.pos,
                                         pf_stg.treq, clen, /*use_dec_streams=*/false);
            }

            if (!ctx_.is_pp_enabled()) {
                // Pure-TP fast path (pp_size == 1, 0 overhead!)
                ctx_.parallel_for_ranks([&](int rank) {
                    const hipStream_t st = ctx_.main_streams[rank];
                    upload_pf_meta(rank);

                    TargetForwardArgs targs{};
                    targs.num_reqs                = 1;
                    targs.num_tokens              = clen;
                    targs.qlen_uniform            = 0;
                    targs.max_ctx_len             = chunk_end;
                    targs.prefill_mode            = pf_mode;
                    targs.capture_h_for_spec      = (do_mtp || do_dspark);
                    targs.run_lm_head             = is_last;
                    targs.lm_head_tok_offset      = is_last ? (clen - 1) : 0;
                    targs.lm_head_num_toks        = is_last ? 1 : 0;
                    targs.use_mm_embeds           = (has_mm && r == 0);
                    targs.use_mrope               = (has_mrope && r == 0);
                    targs.use_rope_delta          = false;
                    targs.single_prefill_req_slot = r;
                    targs.output_full_logits      = false;
                    targs.graph_capture_mode      = false;
                    targs.pp_stage                = 0;
                    targs.prof = (rank == root && profile_prefill) ? &res.profile : nullptr;
                    arch_->forward_target_rank(ctx_, rank, targs);
                    if (targs.prof != nullptr) prof_recorded_r = true;

                    run_pf_mtp_last_stage(rank);

                    // Flip GPU committed_slot[r] to ping-pong output slot before any prefix snapshot or next chunk!
                    (void)hipMemcpyAsync(arch_->committed_slot_dev(rank) + r, pf_stg.cslot, sizeof(int32_t),
                                         hipMemcpyHostToDevice, st);
                    if (ctx_.pf_staging.done_ev[stg_idx][rank]) {
                        (void)hipEventRecord(ctx_.pf_staging.done_ev[stg_idx][rank], st);
                    }
                });
                ctx_.mark_prefill_stage_submitted(stg_idx);
            } else {
                // Hybrid PP x TP sequential stage chain with async GPU-side UVA P2P activation handoff!
                ctx_.parallel_for_ranks(upload_pf_meta);
                for (int s = 0; s < ctx_.pp_size; ++s) {
                    const bool is_last_st = (s == last_s);
                    ctx_.parallel_for_stage(s, [&](int rank) {
                        auto& ar = ctx_.arena[rank];
                        const hipStream_t st = ctx_.main_streams[rank];
                        TargetForwardArgs targs{};
                        targs.num_reqs                = 1;
                        targs.num_tokens              = clen;
                        targs.qlen_uniform            = 0;
                        targs.max_ctx_len             = chunk_end;
                        targs.prefill_mode            = pf_mode;
                        targs.capture_h_for_spec      = ((do_mtp || do_dspark) && is_last_st);
                        targs.run_lm_head             = (is_last && is_last_st);
                        targs.lm_head_tok_offset      = (is_last && is_last_st) ? (clen - 1) : 0;
                        targs.lm_head_num_toks        = (is_last && is_last_st) ? 1 : 0;
                        targs.use_mm_embeds           = (has_mm && r == 0);
                        targs.use_mrope               = (has_mrope && r == 0);
                        targs.use_rope_delta          = false;
                        targs.single_prefill_req_slot = r;
                        targs.output_full_logits      = false;
                        targs.graph_capture_mode      = false;
                        targs.pp_stage                = s;
                        targs.pp_in_dev               = (s > 0)       ? ar.pp_act_in  : nullptr;
                        targs.pp_out_dev              = (!is_last_st) ? ar.pp_act_out : nullptr;
                        targs.prof = (rank == root && profile_prefill) ? &res.profile : nullptr;
                        arch_->forward_target_rank(ctx_, rank, targs);
                        if (targs.prof != nullptr) prof_recorded_r = true;

                        if (is_last_st) run_pf_mtp_last_stage(rank);
                        (void)hipMemcpyAsync(arch_->committed_slot_dev(rank) + r, pf_stg.cslot, sizeof(int32_t),
                                             hipMemcpyHostToDevice, st);
                        if (ctx_.pf_staging.done_ev[stg_idx][rank]) {
                            (void)hipEventRecord(ctx_.pf_staging.done_ev[stg_idx][rank], st);
                        }
                    });
                    if (!is_last_st) {
                        (void)ctx_.handoff_stage_activation(s, s + 1, clen, false, false);
                    }
                }
                ctx_.mark_prefill_stage_submitted(stg_idx);
            }
            cslot = next_cslot;

            if (save_after && !is_last) {
                snapshot_prefix_entry(r, chunk_end, false, prompt, (has_mm && r == 0) ? mm : nullptr, hit.entry_idx);
            }
            pos = chunk_end;
        }
        if (prof_recorded_r) {
            res.profile.steps += 1;
        }
        cur_committed_slots[static_cast<size_t>(r)] = cslot;

        // Read back first greedy token (and initial DSpark drafts if enabled) from last_stage_root
        int32_t* tok0_pinned = ctx_.pf_staging.tok0;
        int32_t  tok0_local  = 0;
        if (tok0_pinned) *tok0_pinned = 0;
        (void)hipSetDevice(ctx_.cfg.device_ids[static_cast<size_t>(root)]);
        (void)hipMemcpyAsync(tok0_pinned ? tok0_pinned : &tok0_local,
                             ctx_.arena[root].pred_tokens, sizeof(int32_t),
                             hipMemcpyDeviceToHost, ctx_.main_streams[root]);
        if (do_dspark) {
            (void)hipMemcpyAsync(h_dspark_init_drafts.data() + static_cast<size_t>(r * K),
                                 ctx_.arena[root].draft_tokens,
                                 static_cast<size_t>(K) * sizeof(int32_t),
                                 hipMemcpyDeviceToHost, ctx_.main_streams[root]);
        }
        (void)hipStreamSynchronize(ctx_.main_streams[root]);
        if (ctx_.total_ranks == 1) {
            ctx_.reset_prefill_stage_in_flight();
        }
        const int32_t tok0 = tok0_pinned ? *tok0_pinned : tok0_local;

        first_tokens[static_cast<size_t>(r)] = tok0;
        cur_seq_lens[static_cast<size_t>(r)] = P;
        res.output_tokens[static_cast<size_t>(r)].push_back(tok0);
        res.total_tokens += 1;

        if (on_token && !on_token(r, tok0)) {
            res.finish_reasons[static_cast<size_t>(r)] = FinishReason::kAborted;
        } else if (stop_on_eos && ctx_.manifest.is_eos_token(tok0)) {
            res.finish_reasons[static_cast<size_t>(r)] = FinishReason::kStop;
        } else if (max_new_tokens <= 1) {
            res.finish_reasons[static_cast<size_t>(r)] = FinishReason::kLength;
        }
    }

    const auto t_after_prefill = std::chrono::steady_clock::now();
    res.ttft_ms = std::chrono::duration<double, std::milli>(t_after_prefill - t_start).count();

    // Check if already finished (e.g. max_new_tokens == 1 or EOS on token 0)
    bool any_active = false;
    for (int r = 0; r < B; ++r) {
        if (res.finish_reasons[static_cast<size_t>(r)] == FinishReason::kRunning) any_active = true;
    }
    if (!any_active) {
        kv_pool_.release_all_active_blocks();
        return res;
    }

    // 2. Initialize decode step inputs & initial MTP draft tokens (is_prefill = true!)
    std::vector<int32_t> h_req_slots(static_cast<size_t>(B));
    std::vector<int32_t> h_init_ids(static_cast<size_t>(B * (K + 1)), 0);
    std::vector<int64_t> h_init_pos(static_cast<size_t>(B * (K + 1)), 0);
    std::vector<int64_t> h_init_kv(static_cast<size_t>(B * (K + 1)), -1);
    std::vector<int32_t> h_init_treq(static_cast<size_t>(B * (K + 1)), 0);
    std::vector<int64_t> h_init_deltas(static_cast<size_t>(B * (K + 1)), 0);
    std::vector<int64_t> h_mtp_deltas(static_cast<size_t>(B), 0);
    int max_cur_seq = 0;

    for (int r = 0; r < B; ++r) {
        h_req_slots[static_cast<size_t>(r)] = r;
        const int c = cur_seq_lens[static_cast<size_t>(r)];
        if (c > max_cur_seq) max_cur_seq = c;
        ensure_req_kv_capacity(r, compute_tight_kv_target_len(c, K, ctx_.cfg.max_seq_len),
                               hit_entries[static_cast<size_t>(r)]);
        h_init_ids[static_cast<size_t>(r * (K + 1))] = first_tokens[static_cast<size_t>(r)];
        const int64_t r_delta = (has_mrope && r == 0) ? rope_delta : 0;
        h_mtp_deltas[static_cast<size_t>(r)] = r_delta;
        if (do_dspark) {
            for (int dk = 0; dk < K; ++dk) {
                h_init_ids[static_cast<size_t>(r * (K + 1) + 1 + dk)] =
                    h_dspark_init_drafts[static_cast<size_t>(r * K + dk)];
            }
        }
        for (int j = 0; j <= K; ++j) {
            h_init_pos[static_cast<size_t>(r * (K + 1) + j)]    = static_cast<int64_t>(c + j);
            h_init_kv[static_cast<size_t>(r * (K + 1) + j)]     = kv_pool_.phys_kv_slot(r, c + j);
            h_init_treq[static_cast<size_t>(r * (K + 1) + j)]   = r;
            h_init_deltas[static_cast<size_t>(r * (K + 1) + j)] = r_delta;
        }
    }
    upload_block_tables();

    ctx_.parallel_for_ranks([&](int rank) {
        auto& ar = ctx_.arena[rank];
        const hipStream_t st = ctx_.main_streams[rank];
        for (int r = 0; r < B; ++r) {
            const int32_t cslot_r = cur_committed_slots[static_cast<size_t>(r)];
            const int32_t slen = cur_seq_lens[static_cast<size_t>(r)];
            (void)hipMemcpyAsync(arch_->committed_slot_dev(rank) + r, &cslot_r, sizeof(int32_t),
                                 hipMemcpyHostToDevice, st);
            (void)hipMemcpyAsync(arch_->req_seq_lens_dev(rank) + r, &slen, sizeof(int32_t),
                                 hipMemcpyHostToDevice, st);
        }
        (void)hipMemcpyAsync(ar.step_req_slots, h_req_slots.data(),
                             static_cast<size_t>(B) * sizeof(int32_t), hipMemcpyHostToDevice, st);
        (void)hipMemcpyAsync(ar.step_input_ids, h_init_ids.data(),
                             h_init_ids.size() * sizeof(int32_t), hipMemcpyHostToDevice, st);
        (void)hipMemcpyAsync(ar.step_positions, h_init_pos.data(),
                             h_init_pos.size() * sizeof(int64_t), hipMemcpyHostToDevice, st);
        (void)hipMemcpyAsync(ar.step_kv_slots, h_init_kv.data(),
                             h_init_kv.size() * sizeof(int64_t), hipMemcpyHostToDevice, st);
        (void)hipMemcpyAsync(ar.step_tok_req_slot, h_init_treq.data(),
                             h_init_treq.size() * sizeof(int32_t), hipMemcpyHostToDevice, st);
        if (has_mrope) {
            (void)hipMemcpyAsync(ar.step_rope_delta_dev, h_init_deltas.data(),
                                 h_init_deltas.size() * sizeof(int64_t), hipMemcpyHostToDevice, st);
            (void)hipMemcpyAsync(ar.mtp_rope_delta_dev, h_mtp_deltas.data(),
                                 h_mtp_deltas.size() * sizeof(int64_t), hipMemcpyHostToDevice, st);
        }
        const uint64_t zero64 = 0ULL;
        (void)hipMemcpyAsync(ar.dev_ring_seq, &zero64, sizeof(uint64_t), hipMemcpyHostToDevice, st);
        if (rank == root) {
            *ar.pinned_ring_seq  = 0ULL;
            *ar.device_stop_flag = 0u;
        }
    });

    // Seed initial K draft tokens from prefill_prev_h at position P_r - 1 on last_stage!
    if (do_mtp) {
        std::vector<int64_t> cpos(static_cast<size_t>(B));
        std::vector<int64_t> ckv(static_cast<size_t>(B));
        for (int r = 0; r < B; ++r) {
            const int last_p = std::max(0, cur_seq_lens[static_cast<size_t>(r)] - 1);
            cpos[static_cast<size_t>(r)] = static_cast<int64_t>(last_p);
            ckv[static_cast<size_t>(r)]  = kv_pool_.phys_kv_slot(r, last_p);
        }
        ctx_.parallel_for_stage(last_s, [&](int rank) {
            auto& ar = ctx_.arena[rank];
            const hipStream_t st = ctx_.main_streams[rank];
            (void)hipMemcpyAsync(ar.mtp_cur_ids, first_tokens.data(),
                                 static_cast<size_t>(B) * sizeof(int32_t), hipMemcpyHostToDevice, st);
            (void)hipMemcpyAsync(ar.mtp_cur_pos, cpos.data(),
                                 static_cast<size_t>(B) * sizeof(int64_t), hipMemcpyHostToDevice, st);
            (void)hipMemcpyAsync(ar.mtp_cur_kv_slots, ckv.data(),
                                 static_cast<size_t>(B) * sizeof(int64_t), hipMemcpyHostToDevice, st);
            (void)hipMemcpyAsync(ar.mtp_cur_h, ar.prefill_prev_h,
                                 static_cast<size_t>(B) * static_cast<size_t>(state_dim) * sizeof(uint16_t),
                                 hipMemcpyDeviceToDevice, st);
            if (has_mrope) {
                std::vector<int64_t> h_mrope_seed(static_cast<size_t>(B) * 3ULL, 0);
                for (int r = 0; r < B; ++r) {
                    const int last_pr = std::max(0, cur_seq_lens[static_cast<size_t>(r)] - 1);
                    if (r == 0 && static_cast<size_t>(last_pr + 1) * 3ULL <= mm->mrope_pos_3d.size()) {
                        h_mrope_seed[0] = mm->mrope_pos_3d[static_cast<size_t>(last_pr) * 3ULL + 0];
                        h_mrope_seed[1] = mm->mrope_pos_3d[static_cast<size_t>(last_pr) * 3ULL + 1];
                        h_mrope_seed[2] = mm->mrope_pos_3d[static_cast<size_t>(last_pr) * 3ULL + 2];
                    } else {
                        h_mrope_seed[static_cast<size_t>(r) * 3ULL + 0] = static_cast<int64_t>(last_pr);
                        h_mrope_seed[static_cast<size_t>(r) * 3ULL + 1] = static_cast<int64_t>(last_pr);
                        h_mrope_seed[static_cast<size_t>(r) * 3ULL + 2] = static_cast<int64_t>(last_pr);
                    }
                }
                (void)hipMemcpyAsync(ar.step_mrope_pos_3d, h_mrope_seed.data(),
                                     h_mrope_seed.size() * sizeof(int64_t), hipMemcpyHostToDevice, st);
                (void)hipStreamSynchronize(st);
            }

            for (int dk = 0; dk < K; ++dk) {
                MtpForwardArgs dargs{};
                dargs.num_reqs           = B;
                dargs.num_tokens         = B;
                dargs.next_ids_dev       = ar.mtp_cur_ids;
                dargs.h_in_dev           = ar.mtp_cur_h;
                dargs.positions_dev      = ar.mtp_cur_pos;
                dargs.kv_slots_dev       = ar.mtp_cur_kv_slots;
                dargs.tok_req_slot_dev   = ar.step_req_slots;
                dargs.max_ctx_len        = compute_max_step_ctx(max_cur_seq, K);
                dargs.h_out_dev          = ar.mtp_h_b;
                dargs.preds_out_dev      = ar.mtp_step_preds;
                dargs.use_mm_embeds      = false;
                dargs.use_mrope          = (dk == 0 && has_mrope);
                dargs.use_rope_delta     = (dk > 0 && has_mrope);
                dargs.is_prefill         = false;
                arch_->forward_mtp_rank(ctx_, rank, dargs);
                std::swap(ar.mtp_cur_h, ar.mtp_h_b);

                sybila_mtp_advance_draft_step(
                    ar.mtp_step_preds, ar.step_req_slots,
                    arch_->block_table_dev(rank), kv_pool_.max_blocks_per_req(), kv_pool_.block_size(),
                    ar.draft_tokens, ar.mtp_cur_ids, ar.mtp_cur_pos, ar.mtp_cur_kv_slots,
                    dk, B, K, st);
            }
            if ((K & 1) != 0) {
                (void)hipMemcpyAsync(ar.mtp_h_b, ar.mtp_cur_h,
                                     static_cast<size_t>(B) * static_cast<size_t>(state_dim) * sizeof(uint16_t),
                                     hipMemcpyDeviceToDevice, st);
                std::swap(ar.mtp_cur_h, ar.mtp_h_b);
            }
        });

        // Read initial drafts ONCE from last_stage_root and broadcast step_input_ids to ALL ranks!
        std::vector<int32_t> h_drafts(static_cast<size_t>(B * K));
        (void)hipSetDevice(ctx_.cfg.device_ids[static_cast<size_t>(root)]);
        (void)hipMemcpyAsync(h_drafts.data(), ctx_.arena[root].draft_tokens,
                             h_drafts.size() * sizeof(int32_t), hipMemcpyDeviceToHost,
                             ctx_.main_streams[root]);
        (void)hipStreamSynchronize(ctx_.main_streams[root]);
        for (int r = 0; r < B; ++r) {
            for (int dk = 0; dk < K; ++dk) {
                h_init_ids[static_cast<size_t>(r * (K + 1) + 1 + dk)] =
                    h_drafts[static_cast<size_t>(r * K + dk)];
            }
        }
        ctx_.parallel_for_ranks([&](int rank) {
            (void)hipMemcpyAsync(ctx_.arena[rank].step_input_ids, h_init_ids.data(),
                                 h_init_ids.size() * sizeof(int32_t), hipMemcpyHostToDevice,
                                 ctx_.main_streams[rank]);
        });
    }
    ctx_.parallel_for_ranks([&](int rank) {
        (void)hipStreamSynchronize(ctx_.main_streams[rank]);
    });

    // 3. Multi-Step Burst Decode Loop (Unified Single-HIPGraph!)
    const bool needs_host_prep = arch_->needs_host_step_prep();
    std::vector<int32_t> h_cur_ids   = h_init_ids;
    std::vector<int64_t> h_cur_pos   = h_init_pos;
    std::vector<int32_t> h_cur_treq  = h_init_treq;
    std::vector<int32_t> last_emitted = first_tokens;
    std::vector<int32_t> h_step_drafts(static_cast<size_t>(B * std::max(K, 1)), 0);

    const auto t_dec_start = std::chrono::steady_clock::now();
    uint64_t consumed_seq = 0ULL;
    int decode_tokens_gen = 0;
    int decode_steps = 0;

    while (true) {
        int min_rem_gen = max_new_tokens;
        int min_rem_kv  = ctx_.cfg.max_seq_len;
        int max_c       = 0;
        bool still_running = false;
        for (int r = 0; r < B; ++r) {
            if (res.finish_reasons[static_cast<size_t>(r)] != FinishReason::kRunning) continue;
            still_running = true;
            const int gen_so_far = static_cast<int>(res.output_tokens[static_cast<size_t>(r)].size());
            const int rem_gen    = max_new_tokens - gen_so_far;
            const int c          = cur_seq_lens[static_cast<size_t>(r)];
            const int rem_seq    = ctx_.cfg.max_seq_len - c - 1;
            if (rem_gen < min_rem_gen) min_rem_gen = rem_gen;
            if (rem_seq < min_rem_kv)  min_rem_kv  = rem_seq;
            if (c > max_c) max_c = c;
        }
        if (!still_running || min_rem_gen <= 0 || min_rem_kv <= 0) break;

        // Compute burst_cap safely BEFORE crossing max_new_tokens, sparse budget, or KV blocks!
        const int max_per_step = K + 1;
        int burst_cap = needs_host_prep ? 1 : std::min(ctx_.cfg.burst_steps, kRingDepth);
        burst_cap = std::min(burst_cap, std::max(1, min_rem_gen / max_per_step));
        burst_cap = std::min(burst_cap, std::max(1, min_rem_kv / max_per_step));

        // Guard sparse transition boundary cleanly (Audit Q9!)
        const int cur_step_ctx = compute_max_step_ctx(max_c, K);
        const int sparse_mode  = compute_sparse_mode(caps, ctx_.cfg.enable_short_bypass, cur_step_ctx);
        if (sparse_mode == 1) {
            const int dist_to_budget = caps.sparse_budget - cur_step_ctx;
            burst_cap = std::min(burst_cap, std::max(1, dist_to_budget / max_per_step));
        }

        // Ensure tight-KV headroom (2 * qlen + burst_cap * qlen) BEFORE launching burst!
        bool need_bt_upload = false;
        for (int r = 0; r < B; ++r) {
            const int target = compute_tight_kv_target_len(
                cur_seq_lens[static_cast<size_t>(r)] + (burst_cap - 1) * max_per_step,
                K, ctx_.cfg.max_seq_len);
            const int before_blks = kv_pool_.slot_mapped_blocks(r);
            if (!ensure_req_kv_capacity(r, target, hit_entries[static_cast<size_t>(r)])) {
                burst_cap = 1;
                break;
            }
            if (kv_pool_.slot_mapped_blocks(r) != before_blks) need_bt_upload = true;
        }
        if (need_bt_upload || kv_pool_.has_dirty_rows()) {
            upload_block_tables();
            if (ctx_.cfg.enable_track_a_cumask && ctx_.track_a_streams_ready && ctx_.bt_staging.ev_recorded) {
                ctx_.parallel_for_ranks([&](int rank) {
                    if (ctx_.main_dec_streams[rank] && ctx_.bt_staging.upload_ev[rank]) {
                        (void)hipStreamWaitEvent(ctx_.main_dec_streams[rank],
                                                 ctx_.bt_staging.upload_ev[rank], 0);
                    }
                });
            }
        }

        UnifiedGraphKey gkey{};
        gkey.num_reqs        = B;
        gkey.spec_k          = K;
        gkey.sparse_mode     = sparse_mode;
        gkey.use_rope_delta  = has_mrope;
        gkey.stochastic_mode = false;
        gkey.track_a_cumask  = ctx_.track_a_streams_ready;

        const bool use_graph = ctx_.cfg.enable_hipgraph && !ctx_.cfg.profile_stages;
        const bool use_dec_st = ctx_.cfg.enable_track_a_cumask && ctx_.track_a_streams_ready;
        if (needs_host_prep) {
            arch_->prepare_host_step(ctx_, h_cur_ids.data(), h_cur_pos.data(),
                                     h_cur_treq.data(), B * max_per_step, use_dec_st);
        }
        for (int step_b = 0; step_b < burst_cap; ++step_b) {
            const int step_ctx = compute_max_step_ctx(max_c + step_b * max_per_step, K);
            if (!ctx_.is_pp_enabled()) {
                gkey.pp_stage = -1;
                bool ran_graph = false;
                if (use_graph) {
                    ran_graph = graphs_.launch_or_capture(ctx_, gkey, [&](int rank) {
                        run_decode_verify_step_rank(rank, B, K, step_ctx,
                                                    /*stochastic_mode=*/false, has_mrope,
                                                    /*graph_capture=*/true, nullptr);
                    });
                }
                if (!ran_graph) {
                    ctx_.parallel_for_ranks([&](int rank) {
                        run_decode_verify_step_rank(rank, B, K, step_ctx,
                                                    /*stochastic_mode=*/false, has_mrope,
                                                    /*graph_capture=*/false,
                                                    (rank == root && ctx_.cfg.profile_stages) ? &res.profile : nullptr);
                    });
                }
            } else {
                // Hybrid PP x TP: per-stage graph + async UVA P2P activation handoff + control broadcast!
                for (int s = 0; s < ctx_.pp_size; ++s) {
                    gkey.pp_stage = s;
                    bool ran_graph = false;
                    if (use_graph) {
                        ran_graph = graphs_.launch_or_capture(ctx_, gkey, [&](int rank) {
                            run_decode_stage_rank(rank, s, B, K, step_ctx,
                                                  /*stochastic_mode=*/false, has_mrope,
                                                  /*graph_capture=*/true, nullptr);
                        });
                    }
                    if (!ran_graph) {
                        ctx_.parallel_for_stage(s, [&](int rank) {
                            run_decode_stage_rank(rank, s, B, K, step_ctx,
                                                  /*stochastic_mode=*/false, has_mrope,
                                                  /*graph_capture=*/false,
                                                  (rank == root && ctx_.cfg.profile_stages) ? &res.profile : nullptr);
                        });
                    }
                    if (s + 1 < ctx_.pp_size) {
                        (void)ctx_.handoff_stage_activation(s, s + 1, B * max_per_step, false, use_dec_st);
                    }
                }
                broadcast_stage_control_from_last(B * max_per_step, /*include_step_meta=*/true, use_dec_st);
            }
        }

        // Wait for burst completion and drain 64-bit host-pinned ring from last_stage_root!
        const uint64_t target_seq = consumed_seq + static_cast<uint64_t>(burst_cap);
        while (__atomic_load_n(ctx_.arena[root].pinned_ring_seq, __ATOMIC_ACQUIRE) < target_seq) {
            std::this_thread::yield();
        }

        for (uint64_t s = consumed_seq; s < target_seq; ++s) {
            bool any_running_step = false;
            for (int r = 0; r < B; ++r) {
                if (res.finish_reasons[static_cast<size_t>(r)] == FinishReason::kRunning) {
                    any_running_step = true;
                    break;
                }
            }
            if (!any_running_step) break;

            // prepare_next_step_and_publish increments dev_ring_seq (1, 2, ...) and writes slot (seq & 63)!
            const size_t slot_ring =
                static_cast<size_t>((s + 1ULL) & (static_cast<uint64_t>(kRingDepth) - 1ULL));
            const int32_t* r_nacc = ctx_.arena[root].pinned_ring_nacc +
                                    slot_ring * static_cast<size_t>(ctx_.cfg.max_batch_size);
            const int32_t* r_toks = ctx_.arena[root].pinned_ring_toks +
                                    slot_ring * static_cast<size_t>(ctx_.cfg.max_batch_size) *
                                    static_cast<size_t>(kMaxSpecK + 1);
            decode_steps += 1;

            for (int r = 0; r < B; ++r) {
                const int nacc = std::clamp(r_nacc[r], 1, K + 1);
                if (res.finish_reasons[static_cast<size_t>(r)] != FinishReason::kRunning) {
                    cur_seq_lens[static_cast<size_t>(r)] += nacc;
                    last_emitted[static_cast<size_t>(r)] =
                        r_toks[static_cast<size_t>(r) * static_cast<size_t>(kMaxSpecK + 1) + (nacc - 1)];
                    continue;
                }
                cur_seq_lens[static_cast<size_t>(r)] += nacc;
                for (int j = 0; j < nacc; ++j) {
                    const int32_t tok = r_toks[static_cast<size_t>(r) * static_cast<size_t>(kMaxSpecK + 1) + j];
                    last_emitted[static_cast<size_t>(r)] = tok;
                    res.output_tokens[static_cast<size_t>(r)].push_back(tok);
                    res.total_tokens += 1;
                    decode_tokens_gen += 1;

                    if (on_token && !on_token(r, tok)) {
                        res.finish_reasons[static_cast<size_t>(r)] = FinishReason::kAborted;
                        break;
                    }
                    if (stop_on_eos && ctx_.manifest.is_eos_token(tok)) {
                        res.finish_reasons[static_cast<size_t>(r)] = FinishReason::kStop;
                        break;
                    }
                    if (static_cast<int>(res.output_tokens[static_cast<size_t>(r)].size()) >= max_new_tokens ||
                        cur_seq_lens[static_cast<size_t>(r)] >= ctx_.cfg.max_seq_len - 1) {
                        res.finish_reasons[static_cast<size_t>(r)] = FinishReason::kLength;
                        break;
                    }
                }
            }
        }
        consumed_seq = target_seq;

        if (needs_host_prep) {
            if (K > 0) {
                (void)hipSetDevice(ctx_.cfg.device_ids[static_cast<size_t>(root)]);
                const hipStream_t dec_st0 = ctx_.decode_stream(root, use_dec_st);
                (void)hipMemcpyAsync(h_step_drafts.data(), ctx_.arena[root].draft_tokens,
                                     static_cast<size_t>(B * K) * sizeof(int32_t),
                                     hipMemcpyDeviceToHost, dec_st0);
                (void)hipStreamSynchronize(dec_st0);
            }
            for (int r = 0; r < B; ++r) {
                const int c = cur_seq_lens[static_cast<size_t>(r)];
                h_cur_ids[static_cast<size_t>(r * max_per_step)] = last_emitted[static_cast<size_t>(r)];
                for (int dk = 0; dk < K; ++dk) {
                    h_cur_ids[static_cast<size_t>(r * max_per_step + 1 + dk)] =
                        h_step_drafts[static_cast<size_t>(r * K + dk)];
                }
                for (int j = 0; j < max_per_step; ++j) {
                    h_cur_pos[static_cast<size_t>(r * max_per_step + j)]  = static_cast<int64_t>(c + j);
                    h_cur_treq[static_cast<size_t>(r * max_per_step + j)] = r;
                }
            }
        }
    }

    // Drain any in-flight rank 1..TP-1 tail work cleanly before releasing active KV blocks!
    ctx_.parallel_for_ranks([&](int rank) {
        const hipStream_t dec_st = ctx_.decode_stream(rank);
        (void)hipStreamSynchronize(dec_st);
    });

    const auto t_dec_end = std::chrono::steady_clock::now();
    res.decode_ms   = std::chrono::duration<double, std::milli>(t_dec_end - t_dec_start).count();
    res.total_steps = decode_steps;
    if (res.decode_ms > 0.0 && decode_tokens_gen > 0) {
        res.decode_tok_s   = (static_cast<double>(decode_tokens_gen) * 1000.0) / res.decode_ms;
        res.per_user_tok_s = res.decode_tok_s / static_cast<double>(B);
    }
    if (decode_steps > 0) {
        res.step_ms     = res.decode_ms / static_cast<double>(decode_steps);
        res.mean_accept = static_cast<double>(decode_tokens_gen) / static_cast<double>(decode_steps * B);
    }

    kv_pool_.release_all_active_blocks();
    return res;
}

} // namespace sybila
