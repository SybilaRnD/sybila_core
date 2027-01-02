#include "sybila/engine.hpp"

#include <atomic>
#include <cstdio>
#include <unordered_map>

namespace sybila {

namespace {

struct CapturedGraphEntry {
    int            pp_stage = -1; // -1 = all ranks; >= 0 = per-stage subset
    hipGraph_t     graphs[kMaxTp] = {};
    hipGraphExec_t execs[kMaxTp]  = {};

    void destroy(GpuContext& ctx) {
        ctx.parallel_for_ranks([&](int rank) {
            if (!execs[rank] && !graphs[rank]) return;
            const int dev = ctx.cfg.device_ids[static_cast<size_t>(rank)];
            (void)hipSetDevice(dev);
            if (execs[rank])  { (void)hipGraphExecDestroy(execs[rank]); execs[rank] = nullptr; }
            if (graphs[rank]) { (void)hipGraphDestroy(graphs[rank]);    graphs[rank] = nullptr; }
        });
        pp_stage = -1;
    }
};

} // namespace

struct UnifiedGraphCache::Impl {
    std::unordered_map<UnifiedGraphKey, CapturedGraphEntry, UnifiedGraphKeyHash> map;
};

UnifiedGraphCache::UnifiedGraphCache() : impl_(std::make_unique<Impl>()) {}

UnifiedGraphCache::~UnifiedGraphCache() = default;

size_t UnifiedGraphCache::size() const noexcept {
    return impl_ ? impl_->map.size() : 0;
}

void UnifiedGraphCache::clear(GpuContext& ctx) {
    if (!impl_) return;
    for (auto& kv : impl_->map) {
        kv.second.destroy(ctx);
    }
    impl_->map.clear();
}

void UnifiedGraphCache::clear_lora_graphs(GpuContext& ctx) {
    if (!impl_) return;
    for (auto it = impl_->map.begin(); it != impl_->map.end(); ) {
        if (it->first.has_lora) {
            it->second.destroy(ctx);
            it = impl_->map.erase(it);
        } else {
            ++it;
        }
    }
}

void* UnifiedGraphCache::get_exec_raw(const UnifiedGraphKey& key, int rank) const noexcept {
    if (!impl_ || rank < 0 || rank >= kMaxTp) return nullptr;
    auto it = impl_->map.find(key);
    if (it == impl_->map.end()) return nullptr;
    return static_cast<void*>(it->second.execs[rank]);
}

bool UnifiedGraphCache::ensure_captured(
    GpuContext& ctx,
    const UnifiedGraphKey& key,
    const std::function<void(int rank)>& record_rank_fn)
{
    if (!impl_) return false;
    if (impl_->map.find(key) != impl_->map.end()) return true;

    auto run_target = [&](const std::function<void(int)>& fn) {
        if (key.pp_stage >= 0) {
            ctx.parallel_for_stage(key.pp_stage, fn);
        } else {
            ctx.parallel_for_ranks(fn);
        }
    };

    // Synchronize target ranks cleanly, then capture in parallel with Relaxed mode
    run_target([&](int rank) {
        (void)hipStreamSynchronize(ctx.main_streams[rank]);
        if (ctx.aux_streams[rank]) (void)hipStreamSynchronize(ctx.aux_streams[rank]);
        if (ctx.track_a_streams_ready && ctx.main_dec_streams[rank]) {
            (void)hipStreamSynchronize(ctx.main_dec_streams[rank]);
        }
    });

    CapturedGraphEntry entry{};
    entry.pp_stage = key.pp_stage;
    std::atomic<bool> cap_ok{true};

    run_target([&](int rank) {
        const hipStream_t stream =
            (key.track_a_cumask && ctx.track_a_streams_ready && ctx.main_dec_streams[rank])
                ? ctx.main_dec_streams[rank]
                : ctx.main_streams[rank];

        if (hipStreamBeginCapture(stream, hipStreamCaptureModeRelaxed) != hipSuccess) {
            cap_ok.store(false);
            return;
        }
        record_rank_fn(rank);

        hipError_t end_err = hipStreamEndCapture(stream, &entry.graphs[rank]);
        if (end_err != hipSuccess || entry.graphs[rank] == nullptr) {
            cap_ok.store(false);
            return;
        }
        hipError_t inst_err = hipGraphInstantiate(&entry.execs[rank], entry.graphs[rank], nullptr, nullptr, 0);
        if (inst_err != hipSuccess || entry.execs[rank] == nullptr) {
            cap_ok.store(false);
            return;
        }
    });

    if (!cap_ok.load()) {
        std::fprintf(stderr,
            "[sybila] WARNING: Unified HIPGraph capture failed for (B=%d K=%d sparse=%d stoch=%d bias=%d skip_draft=%d lora=%d stage=%d); falling back to eager\n",
            key.num_reqs, key.spec_k, key.sparse_mode, key.stochastic_mode ? 1 : 0,
            key.apply_logit_bias ? 1 : 0, key.skip_spec_draft ? 1 : 0,
            key.has_lora ? 1 : 0, key.pp_stage);
        entry.destroy(ctx);
        return false;
    }

    impl_->map.emplace(key, entry);
    return true;
}

bool UnifiedGraphCache::launch_or_capture(
    GpuContext& ctx,
    const UnifiedGraphKey& key,
    const std::function<void(int rank)>& record_rank_fn)
{
    if (!ensure_captured(ctx, key, record_rank_fn)) return false;

    auto it = impl_->map.find(key);
    if (it == impl_->map.end()) return false;
    auto& entry = it->second;

    auto run_target = [&](const std::function<void(int)>& fn) {
        if (key.pp_stage >= 0) {
            ctx.parallel_for_stage(key.pp_stage, fn);
        } else {
            ctx.parallel_for_ranks(fn);
        }
    };

    std::atomic<bool> launch_ok{true};
    run_target([&](int rank) {
        const hipStream_t stream =
            (key.track_a_cumask && ctx.track_a_streams_ready && ctx.main_dec_streams[rank])
                ? ctx.main_dec_streams[rank]
                : ctx.main_streams[rank];
        if (!entry.execs[rank] || hipGraphLaunch(entry.execs[rank], stream) != hipSuccess) {
            launch_ok.store(false);
        }
    });
    return launch_ok.load();
}

} // namespace sybila
