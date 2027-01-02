// ============================================================================
// sybila_core: Comprehensive 0%-GPU CPU Test Suite for Attn-DP + MoE-EP
//
// Verifies (>=120 assertions, zero HIP dependency):
//   1. DpEpTopology validation, rank mapping, ExpertRange/owner round-trips,
//      KV capacity scaling (4x / 8x), and invalid topology rejection.
//   2. A2A metadata bit-packing & overflow-safe 256B-aligned scratch sizing.
//   3. DpEpStepSync: dp=1 zero-overhead fast path, stateless alignment,
//      8-thread concurrent dummy-step synchronization (64 steps, zero deadlock),
//      chunked-prefill throttling under peer decode, shutdown & timeout safety.
//   4. DpPrefixRouter: FNV-1a + Rendezvous multi-turn prefix stickiness,
//      uniformity across DP groups, bounded load-imbalance cap under stampede,
//      KV-utilization spillover, unhealthy group bypass, & multi-threaded safety.
//   5. Portable JSON profiles schema validation (`dsv41-dp8-ep8.json`,
//      `dsv41-dp4-tp2-ep8.json`, `nemochonk-dp4-ep4.json`, zero hardcoded paths!).
// ============================================================================

#include "sybila/config.hpp"
#include "sybila/dp_ep.hpp"
#include "sybila/types.hpp"
#include "runtime/mini_json.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <numeric>
#include <string>
#include <thread>
#include <vector>

namespace {

int g_pass = 0;
int g_fail = 0;

#define CHECK(cond, msg)                                                           \
    do {                                                                           \
        if (cond) {                                                                \
            ++g_pass;                                                              \
        } else {                                                                   \
            ++g_fail;                                                              \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg)); \
        }                                                                          \
    } while (0)

bool read_file_text(const std::string& path, std::string& out) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) return false;
    const std::streamsize sz = ifs.tellg();
    if (sz <= 0 || sz > 4 * 1024 * 1024) return false;
    out.resize(static_cast<size_t>(sz));
    ifs.seekg(0, std::ios::beg);
    return static_cast<bool>(ifs.read(out.data(), sz));
}

std::string find_profile_file(const std::string& filename) {
    std::vector<std::string> candidates = {
        "profiles/" + filename,
        "../profiles/" + filename,
        "../../profiles/" + filename,
    };
    if (const char* env_dir = std::getenv("SYBILA_PROFILES_DIR"); env_dir && env_dir[0] != '\0') {
        candidates.insert(candidates.begin(), std::string(env_dir) + "/" + filename);
    }
    for (const auto& p : candidates) {
        std::ifstream ifs(p);
        if (ifs.good()) return p;
    }
    return {};
}

// ============================================================================
// Test 1: DpEpTopology Validation, Mapping, Expert Partition & KV Multiplier
// ============================================================================
void test_dp_ep_topology() {
    using namespace sybila;

    // 1A. Baseline dp_size == 1 modes (zero-overhead untouched paths!)
    {
        DpEpTopology t1, t2, t3, t4;
        std::string err;
        CHECK(t1.init(1, 1, 1, 1, &err), "DP=1 TP=1 EP=1 PP=1 valid");
        CHECK(t1.valid() && !t1.is_dp_active() && !t1.needs_a2a() && t1.total_ranks() == 1,
              "DP=1 TP=1 baseline flags");
        CHECK(t1.kv_capacity_multiplier() == 1 && t1.total_unique_kv_tokens(9000000ULL) == 9000000ULL,
              "DP=1 KV multiplier == 1x");

        CHECK(t2.init(1, 8, 8, 1, &err), "Zero-A2A TP=8+EP=8 (DP=1) valid");
        CHECK(!t2.is_dp_active() && t2.is_ep_active() && !t2.needs_a2a() && t2.total_ranks() == 8,
              "Zero-A2A TP=8+EP=8 does not require A2A");
        CHECK(t2.kv_capacity_multiplier() == 1, "Pure TP+EP KV multiplier == 1x");
        CHECK(t2.map_rank(5).dp_group == 0 && t2.map_rank(5).tp_rank_in_dp == 5 && t2.map_rank(5).ep_rank == 5,
              "Zero-A2A TP=8+EP=8 rank 5 mapping");

        CHECK(t3.init(1, 2, 1, 4, &err), "PP=4 x TP=2 (DP=1) valid");
        CHECK(!t3.is_dp_active() && t3.pp_size() == 4 && t3.total_ranks() == 8, "PP=4 x TP=2 total_ranks==8");
        CHECK(t3.map_rank(5).pp_stage == 2 && t3.map_rank(5).tp_rank_in_dp == 1 && t3.map_rank(5).ep_rank == 0,
              "PP=4 x TP=2 rank 5 mapping");

        CHECK(t4.init(1, 2, 2, 4, &err), "PP=4 x TP=2 + EP=2 valid");
        CHECK(t4.ep_peer_ranks(5) == std::vector<int>({4, 5}), "PP=4 x TP=2 EP peers stay inside stage 2");
    }

    // 1B. DSV4.1 DP=8 + EP=8 (TP=1)
    {
        DpEpTopology topo;
        std::string err;
        CHECK(topo.init(8, 1, 8, 1, &err), "DSV4.1 DP=8+EP=8 init valid");
        CHECK(topo.valid() && topo.is_dp_active() && topo.is_ep_active() && topo.needs_a2a(),
              "DP=8+EP=8 active flags");
        CHECK(topo.total_ranks() == 8 && topo.dp_size() == 8 && topo.tp_size() == 1 && topo.ep_size() == 8,
              "DP=8+EP=8 dimensions");
        CHECK(topo.kv_capacity_multiplier() == 8, "DP=8+EP=8 KV capacity multiplier == 8x");
        CHECK(topo.kv_traffic_reduction_factor() == 8.0, "DP=8+EP=8 KV traffic reduction == 8.0x");
        CHECK(topo.total_unique_kv_tokens(9000000ULL) == 72000000ULL,
              "DP=8+EP=8 unlocks 72M unique KV tokens from 9M/rank");
        CHECK(topo.total_unique_kv_tokens(UINT64_MAX) == UINT64_MAX,
              "total_unique_kv_tokens overflow-clamped");

        bool map_ok = true;
        int total_exps = 0;
        for (int r = 0; r < 8; ++r) {
            auto m = topo.map_rank(r);
            if (m.global_rank != r || m.dp_group != r || m.tp_rank_in_dp != 0 || m.ep_rank != r || m.pp_stage != 0) {
                map_ok = false;
            }
            if (topo.global_rank(r, 0) != r) map_ok = false;
            if (topo.ranks_in_dp_group(r) != std::vector<int>({r})) map_ok = false;
            auto er = topo.expert_range_for_rank(r, 384);
            if (er.start != r * 48 || er.count != 48 || er.end() != (r + 1) * 48) map_ok = false;
            total_exps += er.count;
        }
        CHECK(map_ok && total_exps == 384, "DP=8+EP=8 all 8 ranks map cleanly & partition 384 experts (48/rank)");
        CHECK(topo.ep_peer_ranks(3) == std::vector<int>({0, 1, 2, 3, 4, 5, 6, 7}),
              "DP=8+EP=8 ep_peer_ranks contains all 8 ranks");

        bool inv_ok = true;
        for (int e = 0; e < 384; ++e) {
            auto ow = topo.owner_of_expert(e, 384);
            auto er = topo.expert_range_for_rank(ow.ep_rank, 384);
            if (!ow.valid() || !er.contains(e) || (er.start + ow.local_eid) != e) inv_ok = false;
        }
        CHECK(inv_ok, "DP=8+EP=8 ep_expert_owner round-trips 100% for all 384 DSV4.1 experts");
        CHECK(!topo.owner_of_expert(-1, 384).valid() && !topo.owner_of_expert(384, 384).valid(),
              "ep_expert_owner rejects out-of-range expert ids");
    }

    // 1C. DSV4.1 Hybrid DP=4 x TP=2 + EP=8
    {
        DpEpTopology topo;
        std::string err;
        CHECK(topo.init(4, 2, 8, 1, &err), "DSV4.1 DP=4 x TP=2 + EP=8 valid");
        CHECK(topo.is_dp_active() && topo.needs_a2a() && topo.total_ranks() == 8,
              "DP=4 x TP=2 + EP=8 flags");
        CHECK(topo.kv_capacity_multiplier() == 4, "DP=4 x TP=2 + EP=8 KV multiplier == 4x");
        CHECK(topo.ranks_in_dp_group(0) == std::vector<int>({0, 1}), "DP group 0 = intra-card {0,1}");
        CHECK(topo.ranks_in_dp_group(1) == std::vector<int>({2, 3}), "DP group 1 = intra-card {2,3}");
        CHECK(topo.ranks_in_dp_group(2) == std::vector<int>({4, 5}), "DP group 2 = intra-card {4,5}");
        CHECK(topo.ranks_in_dp_group(3) == std::vector<int>({6, 7}), "DP group 3 = intra-card {6,7}");
        CHECK(topo.map_rank(6).dp_group == 3 && topo.map_rank(6).tp_rank_in_dp == 0 && topo.map_rank(6).ep_rank == 6,
              "DP=4 x TP=2 + EP=8 rank 6 mapping");
        CHECK(topo.map_rank(7).dp_group == 3 && topo.map_rank(7).tp_rank_in_dp == 1 && topo.map_rank(7).ep_rank == 7,
              "DP=4 x TP=2 + EP=8 rank 7 mapping");
        CHECK(topo.global_rank(2, 1) == 5, "DP=4 x TP=2 global_rank(dp=2, tp=1) == 5");
        CHECK(topo.expert_range_for_rank(7, 384).start == 336 && topo.expert_range_for_rank(7, 384).count == 48,
              "DP=4 x TP=2 + EP=8 rank 7 owns [336, 384)");
    }

    // 1D. NemoChonk DP=4 + EP=4 (512 experts -> 128/rank)
    {
        DpEpTopology topo;
        std::string err;
        CHECK(topo.init(4, 1, 4, 1, &err), "NemoChonk DP=4+EP=4 valid");
        CHECK(topo.total_ranks() == 4 && topo.kv_capacity_multiplier() == 4, "DP=4+EP=4 total=4, KV=4x");
        bool ok = true;
        for (int r = 0; r < 4; ++r) {
            auto er = topo.expert_range_for_rank(r, 512);
            if (er.start != r * 128 || er.count != 128) ok = false;
        }
        CHECK(ok, "NemoChonk DP=4+EP=4 partitions 512 experts into 128/rank");
    }

    // 1E. Hybrid DP=4 x TP=2 + EP=4 (ep_size == dp_size mode!)
    {
        DpEpTopology topo;
        std::string err;
        CHECK(topo.init(4, 2, 4, 1, &err), "DP=4 x TP=2 + EP=4 (ep==dp) valid");
        CHECK(topo.map_rank(5).dp_group == 2 && topo.map_rank(5).tp_rank_in_dp == 1 && topo.map_rank(5).ep_rank == 2,
              "DP=4 x TP=2 + EP=4 rank 5 -> dp=2, tp=1, ep=2");
        CHECK(topo.ep_peer_ranks(0) == std::vector<int>({0, 2, 4, 6}), "tp_rank=0 EP peers across DP groups");
        CHECK(topo.ep_peer_ranks(5) == std::vector<int>({1, 3, 5, 7}), "tp_rank=1 EP peers across DP groups");
    }

    // 1F. Non-divisible expert counts round-trip (E=10, EP=4 -> 3,3,2,2 and E=3, EP=4 -> 1,1,1,0)
    {
        bool ok10 = true;
        for (int e = 0; e < 10; ++e) {
            auto ow = ep_expert_owner(e, 10, 4);
            auto er = ep_expert_range(10, 4, ow.ep_rank);
            if (!ow.valid() || !er.contains(e) || (er.start + ow.local_eid) != e) ok10 = false;
        }
        CHECK(ok10, "ep_expert_owner exact inverse for non-divisible E=10, EP=4");

        bool ok3 = true;
        for (int e = 0; e < 3; ++e) {
            auto ow = ep_expert_owner(e, 3, 4);
            auto er = ep_expert_range(3, 4, ow.ep_rank);
            if (!ow.valid() || ow.ep_rank != e || ow.local_eid != 0 || !er.contains(e)) ok3 = false;
        }
        CHECK(ok3 && ep_expert_range(3, 4, 3).count == 0,
              "ep_expert_owner exact inverse when E=3 < EP=4 (no div-by-zero!)");
    }

    // 1G. Invalid topology rejection + out-of-range queries
    {
        std::string err;
        CHECK(!DpEpTopology::validate(0, 1, 1, 1, &err) && !err.empty(), "reject dp=0");
        CHECK(!DpEpTopology::validate(3, 1, 3, 1, &err), "reject non-pow2 dp=3");
        CHECK(!DpEpTopology::validate(8, 2, 8, 1, &err), "reject dp*tp=16 > 8");
        CHECK(!DpEpTopology::validate(4, 1, 4, 2, &err), "reject dp>1 with pp>1");
        CHECK(!DpEpTopology::validate(4, 1, 1, 1, &err), "reject dp=4 with ep=1");
        CHECK(!DpEpTopology::validate(4, 2, 2, 1, &err), "reject dp=4 tp=2 ep=2 (ep!=dp && ep!=dp*tp)");
        CHECK(!DpEpTopology::validate(1, 4, 2, 1, &err), "reject dp=1 tp=4 ep=2 (ep!=1 && ep!=tp)");
        CHECK(!DpEpTopology::validate(1, 4, 4, 4, &err), "reject pp*tp=16 > 8");

        DpEpTopology valid_t;
        valid_t.init(4, 1, 4, 1);
        CHECK(valid_t.map_rank(-1).global_rank == -1 && valid_t.map_rank(4).global_rank == -1,
              "map_rank OOB returns -1");
        CHECK(valid_t.global_rank(4, 0) == -1 && valid_t.global_rank(0, 1) == -1,
              "global_rank OOB returns -1");
        CHECK(valid_t.ranks_in_dp_group(4).empty() && valid_t.ep_peer_ranks(4).empty(),
              "group queries OOB return empty");
    }

    // 1H. Additional valid DP topologies: DP=2+EP=2, DP=2xTP=2+EP=4, DP=2xTP=4+EP=8
    {
        DpEpTopology t22, t224, t248;
        std::string err;
        CHECK(t22.init(2, 1, 2, 1, &err) && t22.total_ranks() == 2 && t22.kv_capacity_multiplier() == 2,
              "DP=2+EP=2 valid");
        CHECK(t224.init(2, 2, 4, 1, &err) && t224.total_ranks() == 4 && t224.kv_capacity_multiplier() == 2,
              "DP=2 x TP=2 + EP=4 valid");
        CHECK(t224.ranks_in_dp_group(1) == std::vector<int>({2, 3}) &&
              t224.map_rank(3).dp_group == 1 && t224.map_rank(3).tp_rank_in_dp == 1 && t224.map_rank(3).ep_rank == 3,
              "DP=2 x TP=2 + EP=4 rank 3 mapping");
        CHECK(t248.init(2, 4, 8, 1, &err) && t248.total_ranks() == 8 && t248.kv_capacity_multiplier() == 2,
              "DP=2 x TP=4 + EP=8 valid");
        CHECK(t248.ranks_in_dp_group(0) == std::vector<int>({0, 1, 2, 3}) &&
              t248.ranks_in_dp_group(1) == std::vector<int>({4, 5, 6, 7}),
              "DP=2 x TP=4 + EP=8 DP group rank partition");
    }
}

// ============================================================================
// Test 2: A2A Metadata Packing & Overflow-Safe 256B-Aligned Scratch Sizing
// ============================================================================
void test_a2a_meta_and_scratch_sizing() {
    using namespace sybila;

    // 2A. Exact bit-packing round-trips
    struct Case { int32_t r; int32_t t; int32_t k; };
    const Case cases[] = {
        {0, 0, 0},
        {7, 0, 5},
        {3, 4095, 9},
        {7, 1048575, 63},
        {1, 65536, 10},
    };
    for (const auto& c : cases) {
        const uint64_t m = pack_a2a_src_meta(c.r, c.t, c.k);
        CHECK(unpack_a2a_src_rank(m) == c.r &&
              unpack_a2a_src_tok(m) == c.t &&
              unpack_a2a_src_k(m) == c.k,
              "pack/unpack a2a_src_meta round-trip exact");
    }

    // 2B. Scratch layout alignment & monotonicity (DSV4.1 DP=8+EP=8 & NemoChonk DP=4+EP=4)
    {
        auto lay = compute_xgmi_a2a_scratch_layout(/*T=*/64, /*H=*/5120, /*K=*/6, /*W=*/8);
        CHECK(lay.valid(), "DSV4.1 T=64 H=5120 K=6 W=8 layout valid");
        CHECK((lay.priv_hdr_off % 256) == 0 && lay.priv_hdr_off == 0, "priv_hdr_off 256B aligned");
        CHECK((lay.dispatch_x_off % 256) == 0 && lay.dispatch_x_off == 1024, "dispatch_x_off == 1024");
        CHECK((lay.dispatch_eid_off % 256) == 0 && lay.dispatch_eid_off > lay.dispatch_x_off, "dispatch_eid_off aligned");
        CHECK((lay.dispatch_wt_off % 256) == 0 && lay.dispatch_wt_off > lay.dispatch_eid_off, "dispatch_wt_off aligned");
        CHECK((lay.dispatch_meta_off % 256) == 0 && lay.dispatch_meta_off > lay.dispatch_wt_off, "dispatch_meta_off aligned");
        CHECK((lay.combine_x_off % 256) == 0 && lay.combine_x_off > lay.dispatch_meta_off, "combine_x_off aligned");
        CHECK((lay.total_bytes % 256) == 0 && lay.total_bytes > lay.combine_x_off, "total_bytes aligned");
        CHECK(lay.total_bytes == xgmi_a2a_scratch_bytes(64, 5120, 6, 8), "scratch_bytes matches layout.total_bytes");
        // 3072*5120*2 (30.0 MiB) + meta (~49 KiB) + 384*5120*2 (3.75 MiB) = 33.8 MiB (~35.4 MB)
        CHECK(lay.total_bytes > 33ULL * 1024ULL * 1024ULL && lay.total_bytes < 36ULL * 1024ULL * 1024ULL,
              "DSV4.1 decode A2A scratch size ~33.8 MiB (35.4 MB)");
    }
    {
        const size_t nc_bytes = xgmi_a2a_scratch_bytes(/*T=*/64, /*H=*/768, /*K=*/10, /*W=*/4);
        CHECK(nc_bytes > 4ULL * 1024ULL * 1024ULL && nc_bytes < 6ULL * 1024ULL * 1024ULL,
              "NemoChonk latent decode A2A scratch size ~4.9 MiB");
        const size_t w1_bytes = xgmi_a2a_scratch_bytes(8, 256, 4, 1);
        CHECK(w1_bytes > 1024ULL && (w1_bytes % 256) == 0, "W=1 scratch bytes valid & aligned");
    }

    // 2C. Invalid & overflow guards
    CHECK(xgmi_a2a_scratch_bytes(0, 5120, 6, 8) == 0, "reject T=0");
    CHECK(xgmi_a2a_scratch_bytes(64, 0, 6, 8) == 0, "reject H=0");
    CHECK(xgmi_a2a_scratch_bytes(64, 5120, 0, 8) == 0, "reject K=0");
    CHECK(xgmi_a2a_scratch_bytes(64, 5120, 6, 0) == 0, "reject W=0");
    CHECK(xgmi_a2a_scratch_bytes(64, 5120, 6, 9) == 0, "reject W=9 > kMaxTp");
    CHECK(xgmi_a2a_scratch_bytes(-4, 5120, 6, 8) == 0, "reject negative T");
    CHECK(xgmi_a2a_scratch_bytes(INT32_MAX, INT32_MAX, INT32_MAX, 8) == 0,
          "reject uint64 overflow in scratch_bytes safely");
}

// ============================================================================
// Test 3: DpEpStepSync (dp=1 fast path, prefill/decode align, 8-thread stress!)
// ============================================================================
void test_step_sync_alignment_and_multithread() {
    using namespace sybila;

    // 3A. Zero-overhead dp_size == 1 fast path
    {
        DpEpStepSync sync1(1);
        DpGroupStepProposal p{};
        DpGroupStepPlan plan{};

        CHECK(sync1.arrive_and_align(0, p, plan), "dp=1 idle fast path returns true");
        CHECK(plan.role == DpStepRole::kIdleAll && !plan.participate_in_moe && plan.scheduled_tokens == 0,
              "dp=1 idle -> kIdleAll");

        p.decode_tokens = 12;
        CHECK(sync1.arrive_and_align(0, p, plan), "dp=1 decode fast path");
        CHECK(plan.role == DpStepRole::kActiveDecode && plan.scheduled_tokens == 12 && plan.participate_in_moe,
              "dp=1 active decode");

        p.decode_tokens = 0;
        p.pending_prefill_toks = 8192;
        p.prefill_chunk_cap = 4096;
        CHECK(sync1.arrive_and_align(0, p, plan), "dp=1 prefill fast path");
        CHECK(plan.role == DpStepRole::kActivePrefill && plan.scheduled_tokens == 4096 && !plan.prefill_throttled,
              "dp=1 full unthrottled prefill chunk");
        CHECK(sync1.barrier_step_done(0), "dp=1 barrier_step_done no-op");
    }

    // 3B. Pure stateless compute_dp_aligned_step cases
    {
        DpStepAlignConfig cfg{};
        cfg.prefill_chunk_under_decode = 256;
        cfg.prefill_chunk_solo         = 4096;
        cfg.min_prefill_chunk          = 64;

        // Case 1: All 8 idle
        std::array<DpGroupStepProposal, 8> props{};
        std::array<DpGroupStepPlan, 8> plans{};
        compute_dp_aligned_step(props.data(), 8, cfg, plans.data(), 42ULL);
        bool all_idle = true;
        for (int g = 0; g < 8; ++g) {
            if (plans[g].role != DpStepRole::kIdleAll || plans[g].participate_in_moe || plans[g].step_id != 0ULL) {
                all_idle = false;
            }
        }
        CHECK(all_idle, "All-idle DP=8 -> kIdleAll, participate_in_moe=false");

        // Case 2: 7 decode + 1 giant prefill (4096) -> prefill throttled to 256!
        for (int g = 0; g < 7; ++g) {
            props[g] = DpGroupStepProposal{g, 2, 10, 0, 4096, false};
        }
        props[7] = DpGroupStepProposal{7, 0, 0, 100000, 4096, false};
        compute_dp_aligned_step(props.data(), 8, cfg, plans.data(), 7ULL);
        CHECK(plans[0].role == DpStepRole::kActiveDecode && plans[0].scheduled_tokens == 10,
              "7 decoding groups keep full decode_tokens");
        CHECK(plans[7].role == DpStepRole::kActivePrefill && plans[7].scheduled_tokens == 256 &&
              plans[7].aligned_chunk_cap == 256 && plans[7].prefill_throttled,
              "1 giant prefill throttled to 256 under 7 decoding peers!");
        CHECK(plans[0].global_active_groups == 8 && plans[0].global_total_tokens == 70 + 256 &&
              plans[0].global_max_tokens == 256 && plans[0].step_id == 7ULL,
              "Cluster-wide token stats consistent across all 8 plans");

        // Case 3: Pure prefill (2 prefillers + 6 idle) -> full 4096 chunk + 6 dummy MoE-only!
        props.fill(DpGroupStepProposal{});
        props[1] = DpGroupStepProposal{1, 0, 0, 50000, 4096, false};
        props[5] = DpGroupStepProposal{5, 0, 0, 1024,  4096, false};
        compute_dp_aligned_step(props.data(), 8, cfg, plans.data(), 8ULL);
        CHECK(plans[1].role == DpStepRole::kActivePrefill && plans[1].scheduled_tokens == 4096 && !plans[1].prefill_throttled,
              "Solo prefill wave allows full 4096 chunk");
        CHECK(plans[5].role == DpStepRole::kActivePrefill && plans[5].scheduled_tokens == 1024,
              "Short prefill schedules exact remaining 1024 tokens");
        bool dummy_ok = true;
        for (int g : {0, 2, 3, 4, 6, 7}) {
            if (plans[g].role != DpStepRole::kDummyMoEOnly || plans[g].scheduled_tokens != 0 ||
                !plans[g].participate_in_moe || plans[g].step_id != 8ULL) {
                dummy_ok = false;
            }
        }
        CHECK(dummy_ok, "6 idle DP groups enter kDummyMoEOnly with participate_in_moe==true");

        // Case 4: Optional balance_prefill_chunks when no decoders present
        DpStepAlignConfig bal_cfg = cfg;
        bal_cfg.balance_prefill_chunks = true;
        bal_cfg.max_prefill_skew_ratio = 4;
        props.fill(DpGroupStepProposal{});
        props[0] = DpGroupStepProposal{0, 0, 0, 100,   4096, false};
        props[1] = DpGroupStepProposal{1, 0, 0, 50000, 4096, false};
        compute_dp_aligned_step(props.data(), 8, bal_cfg, plans.data(), 9ULL);
        CHECK(plans[0].scheduled_tokens == 100 && plans[1].scheduled_tokens == 400 && plans[1].prefill_throttled,
              "balance_prefill_chunks caps skewed prefiller to 4x min_pending (400)");

        // Case 5: prefer_prefill=true with both decode & prefill present + max_tokens_per_dp clamp
        DpStepAlignConfig cap_cfg = cfg;
        cap_cfg.max_tokens_per_dp = 128;
        props.fill(DpGroupStepProposal{});
        props[0] = DpGroupStepProposal{0, 4, 200, 1000, 4096, false}; // decode clamped to 128
        props[1] = DpGroupStepProposal{1, 2, 10,  1000, 4096, true};  // prefers prefill -> throttled & clamped to 128
        compute_dp_aligned_step(props.data(), 4, cap_cfg, plans.data(), 10ULL);
        CHECK(plans[0].role == DpStepRole::kActiveDecode && plans[0].scheduled_tokens == 128,
              "max_tokens_per_dp clamps decode tokens cleanly");
        CHECK(plans[1].role == DpStepRole::kActivePrefill && plans[1].scheduled_tokens == 128 &&
              plans[2].role == DpStepRole::kDummyMoEOnly && plans[3].role == DpStepRole::kDummyMoEOnly,
              "prefer_prefill selects prefill and idle peers enter kDummyMoEOnly");
    }

    // 3C. Live 8-Thread Concurrent DpEpStepSync Stress Test (64 mixed active/idle/prefill steps, 0 deadlock!)
    {
        constexpr int kDp    = 8;
        constexpr int kSteps = 64;
        DpStepAlignConfig cfg{};
        cfg.prefill_chunk_under_decode = 256;
        cfg.prefill_chunk_solo         = 4096;
        DpEpStepSync sync(kDp, cfg);

        std::array<std::vector<DpGroupStepPlan>, kDp> recorded;
        for (int g = 0; g < kDp; ++g) recorded[g].resize(kSteps);
        std::atomic<int> failures{0};

        std::vector<std::thread> threads;
        threads.reserve(kDp);
        for (int g = 0; g < kDp; ++g) {
            threads.emplace_back([&, g]() {
                for (int s = 0; s < kSteps; ++s) {
                    DpGroupStepProposal p{};
                    p.dp_group = g;
                    p.prefill_chunk_cap = 4096;

                    const int mode = s % 4;
                    if (mode == 0) {
                        // Single active decoder (rotating group) + 7 idle dummy DP groups!
                        if (g == (s / 4) % kDp) {
                            p.active_decode_reqs = 1;
                            p.decode_tokens      = 5;
                        }
                    } else if (mode == 1) {
                        // 7 decoders + 1 giant prefiller!
                        if (g == (s % kDp)) {
                            p.pending_prefill_toks = 16384;
                        } else {
                            p.active_decode_reqs = 2;
                            p.decode_tokens      = 8;
                        }
                    } else if (mode == 2) {
                        // All 8 idle!
                    } else {
                        // 3 active prefillers + 5 idle dummy groups (no decoders -> full 4096!)
                        if (g < 3) {
                            p.pending_prefill_toks = 8192;
                        }
                    }

                    DpGroupStepPlan pl{};
                    if (!sync.arrive_and_align(g, p, pl)) {
                        failures.fetch_add(1);
                        return;
                    }
                    recorded[g][s] = pl;
                    if (!sync.barrier_step_done(g)) {
                        failures.fetch_add(1);
                        return;
                    }
                }
            });
        }
        for (auto& th : threads) th.join();

        CHECK(failures.load() == 0, "8-thread 64-step DpEpStepSync completed with 0 failures & 0 deadlocks");

        bool consensus_ok = true;
        bool roles_ok     = true;
        uint64_t expected_active_id = 0;
        for (int s = 0; s < kSteps; ++s) {
            const int mode = s % 4;
            if (mode != 2) ++expected_active_id;
            const auto& p0 = recorded[0][s];
            for (int g = 1; g < kDp; ++g) {
                const auto& pg = recorded[g][s];
                if (pg.step_id != p0.step_id ||
                    pg.global_active_groups != p0.global_active_groups ||
                    pg.global_total_tokens != p0.global_total_tokens ||
                    pg.participate_in_moe != p0.participate_in_moe) {
                    consensus_ok = false;
                }
            }
            if (mode == 0) {
                if (p0.global_active_groups != 1 || p0.step_id != expected_active_id) roles_ok = false;
                int dummy_cnt = 0;
                for (int g = 0; g < kDp; ++g) {
                    if (recorded[g][s].role == DpStepRole::kDummyMoEOnly) ++dummy_cnt;
                }
                if (dummy_cnt != 7) roles_ok = false;
            } else if (mode == 1) {
                const int pf_g = s % kDp;
                if (recorded[pf_g][s].scheduled_tokens != 256 || !recorded[pf_g][s].prefill_throttled) {
                    roles_ok = false;
                }
            } else if (mode == 2) {
                if (p0.role != DpStepRole::kIdleAll || p0.participate_in_moe || p0.step_id != 0ULL) {
                    roles_ok = false;
                }
            } else {
                if (recorded[0][s].scheduled_tokens != 4096 || recorded[7][s].role != DpStepRole::kDummyMoEOnly) {
                    roles_ok = false;
                }
            }
        }
        CHECK(consensus_ok, "All 8 threads reached identical cluster consensus on every step");
        CHECK(roles_ok, "Dummy-step, idle-tick, throttled-prefill & solo-prefill roles exact on all 64 steps");

        const auto st = sync.get_stats();
        CHECK(st.active_steps == 48 && st.idle_ticks == 16 &&
              st.dummy_group_steps == (16 * 7 + 16 * 5) && st.prefill_throttled_steps == 16,
              "DpEpStepSync telemetry counters exact (48 active, 16 idle, 192 dummy, 16 throttled)");
    }

    // 3D. Bounded timeout & clean shutdown wakeup (zero hang!)
    {
        DpEpStepSync sync(4);
        DpGroupStepProposal p{};
        p.decode_tokens = 1;
        DpGroupStepPlan pl{};
        CHECK(!sync.arrive_and_align_for(0, p, pl, std::chrono::milliseconds(15)),
              "arrive_and_align_for times out cleanly when peers do not arrive");

        // Now verify shutdown() wakes a blocked waiter immediately
        std::atomic<bool> returned_false{false};
        std::thread waiter([&]() {
            DpGroupStepPlan wpl{};
            bool ok = sync.arrive_and_align(1, p, wpl);
            returned_false.store(!ok);
        });
        std::this_thread::sleep_for(std::chrono::milliseconds(15));
        sync.shutdown();
        waiter.join();
        CHECK(returned_false.load() && sync.is_shutdown(),
              "shutdown() cleanly unblocks waiting DP thread and returns false");

        // Out-of-range group rejected
        sync.reset(4);
        CHECK(!sync.arrive_and_align(-1, p, pl) && !sync.arrive_and_align(4, p, pl),
              "arrive_and_align rejects OOB dp_group");
    }
}

// ============================================================================
// Test 4: DpPrefixRouter (Stickiness, Uniformity, Load Cap, KV Spill, MT)
// ============================================================================
void test_prefix_router() {
    using namespace sybila;

    // 4A. dp_size == 1 zero-overhead fast path
    {
        DpPrefixRouterConfig cfg{};
        cfg.dp_size = 1;
        DpPrefixRouter router(cfg);
        std::vector<int32_t> p(64, 42);
        auto d = router.route_prompt(p.data(), static_cast<int>(p.size()), true);
        CHECK(d.dp_group == 0 && d.preferred_group == 0 && !d.spilled_for_load,
              "DpPrefixRouter dp=1 always routes to group 0");
    }

    // 4B. Multi-turn agent session stickiness (growing prompt lengths sharing first 256 tokens!)
    {
        DpPrefixRouterConfig cfg{};
        cfg.dp_size = 8;
        cfg.prefix_hash_tokens = 256;
        cfg.min_prefix_tokens  = 16;
        cfg.max_load_imbalance = 2;
        DpPrefixRouter router(cfg);

        std::vector<int32_t> sys_prefix(256);
        for (int i = 0; i < 256; ++i) sys_prefix[i] = 10000 + i * 7;

        std::vector<int32_t> turn1 = sys_prefix;
        for (int i = 0; i < 64; ++i) turn1.push_back(20000 + i);

        std::vector<int32_t> turn2 = turn1;
        for (int i = 0; i < 1024; ++i) turn2.push_back(30000 + i);

        std::vector<int32_t> turn3 = turn2;
        for (int i = 0; i < 8192; ++i) turn3.push_back(40000 + i);

        auto d1 = router.route_prompt(turn1.data(), static_cast<int>(turn1.size()));
        auto d2 = router.route_prompt(turn2.data(), static_cast<int>(turn2.size()));
        auto d3 = router.route_prompt(turn3.data(), static_cast<int>(turn3.size()));

        CHECK(d1.prefix_hash == d2.prefix_hash && d2.prefix_hash == d3.prefix_hash,
              "Multi-turn prompts sharing first 256 tokens produce identical FNV-1a prefix_hash");
        CHECK(d1.dp_group == d2.dp_group && d2.dp_group == d3.dp_group &&
              d1.used_prefix_affinity && d2.used_prefix_affinity && d3.used_prefix_affinity,
              "Multi-turn agent session sticks 100% to warm DP group");
    }

    // 4C. Uniformity across 800 distinct prompts on DP=8
    {
        DpPrefixRouterConfig cfg{};
        cfg.dp_size = 8;
        DpPrefixRouter router(cfg);
        std::array<int, 8> hist{};
        for (int s = 0; s < 800; ++s) {
            std::vector<int32_t> prompt(64);
            for (int i = 0; i < 64; ++i) prompt[i] = s * 1009 + i * 31;
            auto d = router.route_prompt(prompt.data(), static_cast<int>(prompt.size()));
            if (d.dp_group >= 0 && d.dp_group < 8) ++hist[static_cast<size_t>(d.dp_group)];
        }
        int lo = *std::min_element(hist.begin(), hist.end());
        int hi = *std::max_element(hist.begin(), hist.end());
        CHECK(lo >= 55 && hi <= 145, "FNV-1a + Rendezvous distributes 800 distinct prompts evenly across DP=8");
    }

    // 4D. Bounded load-imbalance cap under hot-prefix stampede (80 identical concurrent prompts!)
    {
        DpPrefixRouterConfig cfg{};
        cfg.dp_size = 8;
        cfg.max_load_imbalance = 2;
        DpPrefixRouter router(cfg);

        std::vector<int32_t> hot_prompt(128, 777);
        int pref_group = -1;
        for (int r = 0; r < 80; ++r) {
            auto d = router.route_prompt(hot_prompt.data(), static_cast<int>(hot_prompt.size()), true);
            if (r == 0) pref_group = d.preferred_group;
            if (r < 3) {
                // First 3 requests (0->1, 1->2, 2->3 while min==0) all stick to preferred group (load 0,1,2 <= 0+2)
                CHECK(d.dp_group == pref_group && d.used_prefix_affinity && !d.spilled_for_load,
                      "Hot prefix sticks within max_load_imbalance=2");
            }
            if (r == 3) {
                // 4th request sees load[pref]=3 > min(0)+2 -> MUST spill!
                CHECK(d.dp_group != pref_group && d.spilled_for_load,
                      "4th hot-prefix request spills cleanly when imbalance cap reached");
            }
        }
        int min_l = INT_MAX, max_l = 0;
        for (int g = 0; g < 8; ++g) {
            const int a = router.get_group_load(g).active_reqs;
            min_l = std::min(min_l, a);
            max_l = std::max(max_l, a);
        }
        CHECK((max_l - min_l) <= 3 && min_l >= 8 && max_l <= 12,
              "80-request hot-prefix stampede strictly bounded across all 8 DP groups!");
        const auto st = router.get_stats();
        CHECK(st.total_routed == 80 && st.load_spills > 0 && st.prefix_hits > 0,
              "Router telemetry tracks total_routed, prefix_hits & load_spills");

        // Completing requests decrements loads cleanly without going negative
        router.on_request_completed(0, 100000);
        CHECK(router.get_group_load(0).queued_tokens == 0, "queued_tokens clamped >= 0 on completion");
    }

    // 4E. KV-utilization pressure spillover & unhealthy DP group avoidance
    {
        DpPrefixRouterConfig cfg{};
        cfg.dp_size = 4;
        cfg.max_load_imbalance    = 4;
        cfg.max_kv_util_threshold = 0.90;
        DpPrefixRouter router(cfg);

        std::vector<int32_t> p(64);
        std::iota(p.begin(), p.end(), 500);
        const int pref = router.route_prompt(p.data(), 64).preferred_group;

        router.set_group_kv_utilization(pref, 0.95);
        auto d_kv = router.route_prompt(p.data(), 64);
        CHECK(d_kv.dp_group != pref && d_kv.spilled_for_load,
              "High KV utilization (0.95 >= 0.90) triggers spillover away from preferred DP group");

        // Mark preferred + chosen unhealthy -> routes to remaining healthy group
        router.set_group_kv_utilization(pref, 0.10);
        router.set_group_healthy(pref, false);
        auto d_unh = router.route_prompt(p.data(), 64);
        CHECK(d_unh.dp_group != pref, "Unhealthy DP group skipped cleanly");

        // Short prompt (< min_prefix_tokens) routes purely by least load
        router.reset_loads();
        router.set_group_load(0, {5, 1000, 0.2, true});
        router.set_group_load(1, {5, 1000, 0.2, true});
        router.set_group_load(2, {1, 100,  0.1, true});
        router.set_group_load(3, {5, 1000, 0.2, true});
        int32_t short_toks[4] = {1, 2, 3, 4};
        auto d_short = router.route_prompt(short_toks, 4);
        CHECK(d_short.dp_group == 2 && !d_short.used_prefix_affinity,
              "Short prompt (< min_prefix_tokens) routes directly to least-loaded DP group");

        // Session key routing stickiness
        router.reset_loads();
        auto s1 = router.route_session_key("agent-session-alpha", 512);
        auto s2 = router.route_session_key("agent-session-alpha", 2048);
        CHECK(s1.dp_group == s2.dp_group && s1.prefix_hash == s2.prefix_hash && s1.used_prefix_affinity,
              "route_session_key sticks deterministically for identical session ID");

        // Stateless route_prompt_with_loads: queued_tokens tie-break & all-unhealthy fallback + NaN sanitization
        DpGroupLoad snap[4] = {
            {2, 4096, 0.3, true},
            {2, 512,  0.3, true},
            {2, 2048, 0.3, true},
            {2, 1024, 0.3, true},
        };
        auto d_stateless = router.route_prompt_with_loads(short_toks, 4, snap, 4);
        CHECK(d_stateless.dp_group == 1, "Stateless short-prompt routing breaks active_reqs tie by lowest queued_tokens");

        DpGroupLoad all_unh[4] = {
            {3, 100, std::numeric_limits<double>::quiet_NaN(), false},
            {0, 100, -0.5, false},
            {4, 100, 1.5,  false},
            {2, 100, 0.5,  false},
        };
        auto d_unh_all = router.route_prompt_with_loads(short_toks, 4, all_unh, 4);
        CHECK(d_unh_all.dp_group == 1, "All-unhealthy fallback & NaN/negative kv_util sanitization picks group 1");
    }

    // 4F. Multi-threaded DpPrefixRouter concurrency stress (8 threads x 200 routes)
    {
        DpPrefixRouterConfig cfg{};
        cfg.dp_size = 8;
        DpPrefixRouter router(cfg);
        std::vector<std::thread> ths;
        for (int t = 0; t < 8; ++t) {
            ths.emplace_back([&, t]() {
                std::vector<int32_t> p(32, 1000 + t);
                for (int i = 0; i < 200; ++i) {
                    auto d = router.route_prompt(p.data(), 32, true);
                    router.on_request_completed(d.dp_group, 32);
                }
            });
        }
        for (auto& th : ths) th.join();
        CHECK(router.get_stats().total_routed == 1600, "Multi-threaded DpPrefixRouter routed 1600 requests safely");
        bool balanced_zero = true;
        for (int g = 0; g < 8; ++g) {
            if (router.get_group_load(g).active_reqs != 0) balanced_zero = false;
        }
        CHECK(balanced_zero, "All active_reqs returned to 0 after concurrent assign/complete");
    }
}

// ============================================================================
// Test 5: Portable JSON Profiles Schema & Zero-Hardcode Validation
// ============================================================================
void test_dp_ep_json_profiles() {
    using namespace sybila;
    using namespace sybila::json;

    struct ProfileSpec {
        const char* file;
        const char* expected_name;
        int         expected_dp;
        int         expected_tp;
        int         expected_ep;
        int         expected_pp;
        int         expected_spec_k;
        bool        expect_engram;
    };

    const ProfileSpec specs[] = {
        {"dsv41-dp8-ep8.json",     "dsv41-dp8-ep8",     8, 1, 8, 1, 4, true},
        {"dsv41-dp4-tp2-ep8.json", "dsv41-dp4-tp2-ep8", 4, 2, 8, 1, 4, true},
        {"nemochonk-dp4-ep4.json", "nemochonk-dp4-ep4", 4, 1, 4, 1, 3, false},
    };

    for (const auto& sp : specs) {
        const std::string path = find_profile_file(sp.file);
        CHECK(!path.empty(), (std::string("Found profile file ") + sp.file).c_str());
        if (path.empty()) continue;

        std::string text;
        CHECK(read_file_text(path, text), (std::string("Read ") + sp.file).c_str());
        CHECK(text.find("/data/models") == std::string::npos,
              (std::string("No hardcoded /data/models in ") + sp.file).c_str());

        JsonValue root;
        std::string err;
        CHECK(parse(text.data(), text.size(), root, &err) && root.is_object(),
              (std::string("Valid JSON object in ") + sp.file).c_str());

        const auto* jname = root.get("name");
        const auto* jcat  = root.get("category");
        const auto* jdesc = root.get("description");
        const auto* jdp   = root.get("dp_size");
        const auto* jtp   = root.get("tp_size");
        const auto* jep   = root.get("ep_size");
        const auto* jpp   = root.get("pp_size");
        const auto* jseq  = root.get("max_seq_len");
        const auto* jspec = root.get("spec_k");
        const auto* jhg   = root.get("enable_hipgraph");
        const auto* jkvq  = root.get("kv_quant");

        CHECK(jname && jname->is_string() && jname->as_string() == sp.expected_name,
              (std::string("name matches in ") + sp.file).c_str());
        CHECK(jcat && jcat->is_string() && jcat->as_string() == "dp-ep",
              (std::string("category=='dp-ep' in ") + sp.file).c_str());
        CHECK(jdesc && jdesc->is_string() && !jdesc->as_string().empty(),
              (std::string("description present in ") + sp.file).c_str());
        CHECK(root.get("model") == nullptr && root.get("model_dir") == nullptr && root.get("devices") == nullptr,
              (std::string("Zero hardcoded model/devices fields in ") + sp.file).c_str());

        CHECK(jdp && jdp->as_int() == sp.expected_dp &&
              jtp && jtp->as_int() == sp.expected_tp &&
              jep && jep->as_int() == sp.expected_ep &&
              jpp && jpp->as_int() == sp.expected_pp,
              (std::string("dp/tp/ep/pp fields exact in ") + sp.file).c_str());
        CHECK(jseq && jseq->as_int() == 1048576,
              (std::string("max_seq_len==1048576 in ") + sp.file).c_str());
        CHECK(jspec && jspec->as_int() == sp.expected_spec_k,
              (std::string("spec_k exact in ") + sp.file).c_str());
        CHECK(jhg && jhg->as_bool() && jkvq && jkvq->as_bool(),
              (std::string("hipgraph & kv_quant enabled in ") + sp.file).c_str());

        if (sp.expect_engram) {
            const auto* jeng = root.get("load_engram");
            CHECK(jeng && jeng->as_bool(), (std::string("load_engram==true in ") + sp.file).c_str());
        }

        DpEpTopology topo;
        std::string terr;
        CHECK(topo.init(sp.expected_dp, sp.expected_tp, sp.expected_ep, sp.expected_pp, &terr) &&
              topo.needs_a2a() && topo.kv_capacity_multiplier() == sp.expected_dp,
              (std::string("Profile topology passes DpEpTopology validation: ") + sp.file).c_str());
    }
}

} // namespace

int main() {
    test_dp_ep_topology();
    test_a2a_meta_and_scratch_sizing();
    test_step_sync_alignment_and_multithread();
    test_prefix_router();
    test_dp_ep_json_profiles();

    std::printf("\n=== test_dp_ep_cpu SUMMARY: %d PASSED, %d FAILED ===\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
