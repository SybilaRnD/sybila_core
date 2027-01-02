#pragma once

// ============================================================================
// sybila_core: Shared Per-Rank Lazy HIP Event Stage Profiler
// Replaces 4 verbatim ~60-line copies across Qwen4, NemoChonk, Generic, Dsv41.
// Zero cost when `active == false` (single boolean branch, zero hipEvents!).
// ============================================================================

#include "sybila/types.hpp"

#include <cstdint>
#include <hip/hip_runtime.h>

namespace sybila::models_common {

enum class StageTag : uint8_t {
    None       = 0,
    Embed      = 1,
    EmbedPle   = Embed,
    Recurrent  = 2,
    LinearAttn = Recurrent,
    Engram     = Recurrent,
    Attn       = 3,
    FullAttn   = Attn,
    DenseFfn   = 4,
    Moe        = 5,
    CommRes    = 6,
    HcAr       = CommRes,
    MhcAr      = CommRes,
    LmHead     = 7,
};

template <int MaxMarks = 320>
struct RankStageTimer {
    static constexpr int kMaxMarks = MaxMarks;
    bool        active = false;
    hipStream_t stream = nullptr;
    int         count  = 0;
    hipEvent_t  events[MaxMarks] = {};
    StageTag    tags[MaxMarks]   = {};

    RankStageTimer(bool enable, hipStream_t s) noexcept : active(enable), stream(s) {
        if (active) mark(StageTag::None);
    }

    ~RankStageTimer() noexcept {
        for (int i = 0; i < count; ++i) {
            if (events[i]) (void)hipEventDestroy(events[i]);
        }
    }

    RankStageTimer(const RankStageTimer&) = delete;
    RankStageTimer& operator=(const RankStageTimer&) = delete;

    inline void mark(StageTag tag) noexcept {
        if (!active || count >= MaxMarks) return;
        if (hipEventCreate(&events[count]) != hipSuccess) {
            active = false;
            return;
        }
        tags[count] = tag;
        (void)hipEventRecord(events[count], stream);
        ++count;
    }

    void finalize(StageProfile* prof) noexcept {
        if (!active || !prof || count < 2) return;
        (void)hipStreamSynchronize(stream);
        float total_ms = 0.0f;
        (void)hipEventElapsedTime(&total_ms, events[0], events[count - 1]);
        prof->total_ms += static_cast<double>(total_ms);
        for (int i = 0; i + 1 < count; ++i) {
            float dt = 0.0f;
            if (hipEventElapsedTime(&dt, events[i], events[i + 1]) != hipSuccess) continue;
            const double d = static_cast<double>(dt);
            switch (tags[i + 1]) {
                case StageTag::Embed:     prof->embed_ms     += d; break;
                case StageTag::Recurrent: prof->recurrent_ms += d; break;
                case StageTag::Attn:      prof->attn_ms      += d; break;
                case StageTag::DenseFfn:  prof->dense_ffn_ms += d; break;
                case StageTag::Moe:       prof->moe_ms       += d; break;
                case StageTag::CommRes:   prof->comm_res_ms  += d; break;
                case StageTag::LmHead:    prof->lm_head_ms   += d; break;
                case StageTag::None:      break;
            }
        }
    }
};

} // namespace sybila::models_common
