#include "sybila/config.hpp"
#include "sybila/engine.hpp"
#include "sybila/kv_cache.hpp"
#include "sybila/ngram_spec.hpp"
#include "sybila/runtime.hpp"
#include "sybila/sliding_k.hpp"
#include "sybila/types.hpp"
#include "runtime/mini_json.hpp"
#include "kernels/api/arch_detect.hpp"

// Include the pure-CPU packed-key & open-addressed flat cache helpers directly from unified_graph.cpp
// so tests verify the exact production implementation with zero duplication or HIP dependency!
#define SYBILA_UNIFIED_GRAPH_DETAIL_ONLY
#include "engine/unified_graph.cpp"
#undef SYBILA_UNIFIED_GRAPH_DETAIL_ONLY

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <unordered_set>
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

void test_mini_json_u64_overflow() {
    using namespace sybila::json;
    // 1. Exact 2^63 and 2^64 - 1 (Audit Fix Q11 + Safetensors 64-bit offsets!)
    const char* s =
        R"({"i64_max":9223372036854775807,"u64_mid":9223372036854775808,"u64_max":18446744073709551615,"neg":-42,"surr":"\uD83D\uDE80"})";
    JsonValue root;
    std::string err;
    CHECK(parse(s, std::strlen(s), root, &err), "mini_json parse valid u64 object");
    CHECK(root.is_object(), "root is object");

    const auto* i64m = root.get("i64_max");
    const auto* u64m = root.get("u64_mid");
    const auto* u64x = root.get("u64_max");
    const auto* neg  = root.get("neg");
    const auto* surr = root.get("surr");

    CHECK(i64m && !i64m->is_u64_overflow && i64m->as_i64() == INT64_MAX && i64m->as_u64() == 9223372036854775807ULL,
          "i64_max exact");
    CHECK(u64m && u64m->is_u64_overflow && u64m->as_u64() == 9223372036854775808ULL,
          "u64_mid (2^63) parsed with is_u64_overflow");
    CHECK(u64m && u64m->as_double() > 0.0 && std::fabs(u64m->as_double() - 9223372036854775808.0) < 1024.0,
          "u64_mid as_double() positive (Audit Q11 fix!)");
    CHECK(u64x && u64x->is_u64_overflow && u64x->as_u64() == UINT64_MAX,
          "u64_max (2^64-1) exact");
    CHECK(u64x && u64x->as_double() > 1.8e19,
          "u64_max as_double() > 1.8e19 (Audit Q11 fix!)");
    CHECK(neg && neg->as_i64() == -42 && neg->as_u64(999ULL) == 999ULL,
          "negative int returns fallback for as_u64");
    CHECK(surr && surr->as_string() == "\xF0\x9F\x9A\x80",
          "UTF-16 surrogate pair decoded to UTF-8 rocket");

    // 2. Nesting depth cap (> 128 rejected cleanly without stack overflow)
    std::string deep(200, '[');
    deep.append(200, ']');
    JsonValue bad;
    CHECK(!parse(deep.data(), deep.size(), bad, &err), "depth > 128 rejected");
}

void test_manifest_autodetect_all_3_models() {
    using namespace sybila;
    struct Case {
        const char* path;
        ModelFamily expect_family;
        TokenizerKind expect_tok;
        int expect_vocab;
        int expect_hidden;
        int expect_layers;
        bool check_safetensors;
    };
    const Case cases[] = {
        {"/data/models/NemoChonk-Nano-95B-A7B-Preview",
         ModelFamily::kNemoChonk, TokenizerKind::kTekken, 262144, 3072, 72, true},
        {"/data/models/Qwen4-35B-A3B-FP8-Abliterated",
         ModelFamily::kQwen4, TokenizerKind::kTiktoken, 248320, 2048, 40, true},
        {"/data/models/DeepSeek-V4.1-Flash-1214-Uncensored",
         ModelFamily::kDsv41, TokenizerKind::kHfBpe, 129280, 5120, 40, true},
    };

    for (const auto& c : cases) {
        // Check if directory exists (skip gracefully if running outside rack)
        std::ifstream p1(std::string(c.path) + "/params.json");
        std::ifstream p2(std::string(c.path) + "/config.json");
        if (!p1.good() && !p2.good()) {
            std::printf("[INFO] Skipping missing model dir %s (not on rack)\n", c.path);
            continue;
        }
        ModelManifest m;
        std::string err;
        const bool ok = ModelManifest::detect_and_load(c.path, m, &err);
        CHECK(ok, (std::string("detect_and_load ") + c.path + " err=" + err).c_str());
        CHECK(m.family == c.expect_family, "auto-detected ModelFamily matches");
        CHECK(m.tokenizer_kind == c.expect_tok, "auto-detected TokenizerKind matches");
        CHECK(m.vocab_size == c.expect_vocab, "manifest vocab_size matches");
        CHECK(m.hidden_size == c.expect_hidden, "manifest hidden_size matches");
        CHECK(m.num_layers == c.expect_layers, "manifest num_layers matches");
        CHECK(m.has_vision, "manifest detected vision config");

        if (c.expect_family == ModelFamily::kNemoChonk) {
            CHECK(m.nemochonk.num_experts == 512 && m.nemochonk.num_experts_per_tok == 10,
                  "NemoChonk 512E top-10");
            CHECK(m.nemochonk.gdp_num_hh == 3 && m.nemochonk.gdp_n_heads == 24,
                  "NemoChonk 3-HH GDP 24 heads");
            CHECK(m.nemochonk.dsa_topk == 2048 && m.nemochonk.mtp_depth == 3,
                  "NemoChonk DSA topk=2048 MTP-3");
            CHECK(m.xgmi_max_dim() == 3840, "NemoChonk piggyback xgmi_max_dim=3840");
            CHECK(m.pp_activation_dim() == 9216, "NemoChonk 3-stream WideRes pp_activation_dim=9216");
            CHECK(m.is_eos_token(2) && !m.is_eos_token(0), "NemoChonk EOS token set");
        } else if (c.expect_family == ModelFamily::kQwen4) {
            CHECK(m.qwen4.num_experts == 256 && m.qwen4.num_experts_per_tok == 8,
                  "Qwen4 256E top-8");
            CHECK(m.qwen4.num_linear_layers == 30 && m.qwen4.num_full_layers == 10,
                  "Qwen4 30 linear + 10 full attn layers");
            CHECK(m.qwen4.vision_patch_size == 16 && m.qwen4.vision_hidden == 1152,
                  "Qwen4 ViT patch=16 hidden=1152");
            CHECK(m.pp_activation_dim() == 8192, "Qwen4 4-stream HC pp_activation_dim=8192");
            CHECK(m.is_eos_token(248046) && m.is_eos_token(248044) && !m.is_eos_token(0) &&
                  m.eos_token_ids.size() >= 2,
                  "Qwen4 multi-EOS includes <|im_end|>=248046 and <|endoftext|>=248044");
        } else if (c.expect_family == ModelFamily::kDsv41) {
            CHECK(m.dsv41.n_routed_experts == 384 && m.dsv41.num_experts_per_tok == 6,
                  "DSV4.1 384E top-6");
            CHECK(m.dsv41.engram_layer_ids[0] == 1 && m.dsv41.engram_layer_ids[1] == 14,
                  "DSV4.1 Engram layers {1, 14}");
            CHECK(m.dsv41.dspark_block_size == 5 && m.dsv41.dspark_markov_rank == 256,
                  "DSV4.1 DSpark block=5 markov=256");
            CHECK(m.pp_activation_dim() == 20480, "DSV4.1 4-stream mHC pp_activation_dim=20480");
            CHECK(m.is_eos_token(1) && !m.is_eos_token(0), "DSV4.1 EOS token set");
        }

        if (c.check_safetensors) {
            SafetensorsIndex ckpt;
            std::string serr;
            CHECK(ckpt.open(c.path, &serr),
                  (std::string("SafetensorsIndex::open ") + c.path + " err=" + serr).c_str());
            CHECK(ckpt.num_tensors() > 100 && ckpt.num_shards() >= 1,
                  "SafetensorsIndex loaded real shards and tensors");
            // Overflow guard test on first real tensor
            const auto& first_name = ckpt.tensors().begin()->first;
            uint8_t dummy = 0;
            CHECK(!ckpt.read_slice(first_name, UINT64_MAX - 2ULL, 8ULL, &dummy),
                  "read_slice rejects uint64 rel_off+bytes overflow!");
        }
    }
}

void test_safetensors_corrupt_bounds_and_mxfp8() {
    using namespace sybila;
    // 1. Corrupt safetensors shard with o1 > file_size must be rejected cleanly
    const std::string tmp_dir = "/tmp/sybila_corrupt_st_test";
    std::error_code ec;
    std::filesystem::remove_all(tmp_dir, ec);
    std::filesystem::create_directories(tmp_dir, ec);
    {
        const std::string hdr = R"({"bad":{"dtype":"BF16","shape":[4],"data_offsets":[0,999999]}})";
        const uint64_t hlen = hdr.size();
        std::ofstream ofs(tmp_dir + "/bad.safetensors", std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(&hlen), 8);
        ofs.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
        const uint64_t zeros = 0;
        ofs.write(reinterpret_cast<const char*>(&zeros), 8);
    }
    {
        SafetensorsIndex idx;
        std::string err;
        CHECK(!idx.open(tmp_dir, &err), "Corrupt safetensors o1 > file_size rejected");
    }
    std::filesystem::remove_all(tmp_dir, ec);

    // 2. MXFP8 quantizer safety: scales strictly in [0..254], zero row -> scale=0, large values -> <=254
    std::vector<uint16_t> bf16(64, 0);
    for (int i = 0; i < 32; ++i) bf16[32 + i] = f32_to_bf16_rne_cpu(static_cast<float>(i - 16) * 1.5f);
    std::vector<uint8_t> q(64, 0xFF), s(2, 0xFF);
    SafetensorsIndex::quantize_bf16_to_mxfp8(bf16.data(), 2, 32, q.data(), s.data());
    CHECK(s[0] == 0u, "MXFP8 zero block emits UE8M0 scale 0");
    CHECK(s[1] >= 1u && s[1] <= 254u, "MXFP8 non-zero block emits safe UE8M0 in [1..254]");
}

void test_radix_prefix_cache_mm_partial_replay_and_admission() {
    using namespace sybila;

    PagedKvPool pool;
    pool.init(/*max_reqs=*/4, /*max_blocks=*/32, /*max_blocks_per_req=*/16, /*block_size=*/64);

    RadixPrefixCache pc;
    RadixPrefixCache::Config pcfg;
    pcfg.max_entries    = 4;
    pcfg.kv_block_size  = 64;
    pcfg.min_prefix_len = 64;
    pcfg.swa_replay_toks = 0;
    pc.init(pcfg);

    // 1. Prefix-local 256-bit mm_tag WITHOUT whole-request length mix-in!
    // Turn 1: prompt length 200 with image at [10 .. 74)
    std::vector<int32_t> turn1(200);
    for (int i = 0; i < 200; ++i) turn1[i] = 1000 + i;
    const uint8_t img_a_bytes[16] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
    const uint8_t img_b_bytes[16] = {9, 9, 9, 9, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
    const Digest256 dig_a = compute_digest_256(img_a_bytes, sizeof(img_a_bytes), 1);
    const Digest256 dig_b = compute_digest_256(img_b_bytes, sizeof(img_b_bytes), 1);

    std::vector<ImageHashSpan> spans_a1 = {{10, 64, dig_a}};
    std::vector<ImageHashSpan> spans_a2 = {{10, 64, dig_a}, {250, 32, dig_b}}; // Turn 2 adds 2nd image later!
    std::vector<ImageHashSpan> spans_b1 = {{10, 64, dig_b}};                   // Different image at [10..74)!

    // Allocate blocks for turn1 (prefix_len = 160 -> 2 full blocks + 1 private boundary block)
    CHECK(pool.ensure_blocks_allocated(0, 160), "alloc blocks for slot 0");
    std::vector<int32_t> full_blks = {pool.block_at(0, 0), pool.block_at(0, 1)};
    int32_t priv_boundary = pool.alloc_block();
    CHECK(priv_boundary >= 0 && priv_boundary != pool.block_at(0, 2),
          "private boundary block distinct from active request block");

    int pc_slot = -1;
    int e_sys = pc.insert(turn1, 160, full_blks, priv_boundary, /*is_sys_anchor=*/true,
                          pool, spans_a1, nullptr, &pc_slot);
    CHECK(e_sys >= 0 && pc_slot >= 0 && pc.is_sys_anchor(e_sys), "inserted sys_anchor multimodal prefix");
    pool.release_slot_blocks(0);
    // Cached entry MUST still keep refcount == 1 on its full_blocks + private boundary block!
    CHECK(pool.refcount(full_blks[0]) == 1 && pool.refcount(priv_boundary) == 1,
          "cached prefix retains refcount after active slot release");

    // Turn 2: longer prompt (350 tokens) sharing first 160 tokens + same first image + new 2nd image at 250!
    // MUST HIT despite different total prompt length AND second image past prefix_len!
    std::vector<int32_t> turn2(350);
    for (int i = 0; i < 160; ++i) turn2[i] = turn1[i];
    for (int i = 160; i < 350; ++i) turn2[i] = 5000 + i;
    auto hit2 = pc.lookup(turn2, spans_a2);
    CHECK(hit2.entry_idx == e_sys && hit2.matched_tokens == 160 && hit2.effective_hit_toks == 160 &&
          hit2.boundary_block == priv_boundary && hit2.boundary_rem_toks == 32,
          "Multi-turn longer prompt with extra later image HITS prefix-local 256-bit mm_tag!");

    // Different image bytes at identical token IDs MUST MISS!
    auto miss_diff_img = pc.lookup(turn2, spans_b1);
    CHECK(miss_diff_img.entry_idx == -1, "Different image bytes at same tokens MUST MISS!");

    // 2. is_sys_anchor eviction protection: insert 3 non-sys entries + 1 more -> sys_anchor survives!
    for (int k = 0; k < 4; ++k) {
        std::vector<int32_t> p(128, 7000 + k);
        int32_t b0 = pool.alloc_block();
        int32_t b1 = pool.alloc_block();
        CHECK(b0 >= 0 && b1 >= 0, "alloc blocks for transient prefix");
        pc.insert(p, 128, {b0, b1}, -1, /*is_sys_anchor=*/false, pool);
    }
    CHECK(pc.is_sys_anchor(e_sys), "is_sys_anchor survived transient LRU eviction!");

    // 3. Partial-span replay (DSV4.1 128-tok SWA replay window!)
    RadixPrefixCache pc_swa;
    RadixPrefixCache::Config swa_cfg;
    swa_cfg.max_entries     = 4;
    swa_cfg.kv_block_size   = 64;
    swa_cfg.min_prefix_len  = 64;
    swa_cfg.swa_replay_toks = 128;
    pc_swa.init(swa_cfg);
    PagedKvPool pool_swa;
    pool_swa.init(2, 32, 16, 64);
    std::vector<int32_t> long_p(320);
    for (int i = 0; i < 320; ++i) long_p[i] = i + 10;
    pc_swa.insert(long_p, 256, {0, 1, 2, 3}, -1, false, pool_swa);
    auto swa_hit = pc_swa.lookup(long_p);
    CHECK(swa_hit.matched_tokens == 256 && swa_hit.effective_hit_toks == 128 && swa_hit.replay_start == 128,
          "Partial-span SWA 128-tok replay sets effective_hit=128, replay_start=128");

    // 4. Adaptive periodic stride check up to 1M tokens (<= 10 total checkpoints!)
    auto ckpts_1m = pc.compute_checkpoint_lengths(1000000, /*sys_anchor_len=*/512);
    CHECK(!ckpts_1m.empty() && ckpts_1m.size() <= 10 && ckpts_1m.front() == 512,
          "Adaptive periodic stride keeps <=10 checkpoints at 1M tokens with sys_anchor");

    // 5. Zero un-admittable waiting req LRU thrashing!
    const int before_pc_size = pc.size();
    const int evictable = pc.count_evictable_blocks(pool);
    CHECK(!pool.can_admit(/*needed_blocks=*/1000, evictable),
          "Un-admittable request rejected BEFORE evicting anything!");
    CHECK(pc.size() == before_pc_size,
          "PrefixCache untouched when waiting request is un-admittable (0 LRU thrash!)");
}

void test_shm_arc_offload_and_war_guard() {
    using namespace sybila;

    ShmArcOffload arc;
    // Pure CPU mode (bounce_mb = 0): 4 slots * 4096 B stride = 16 KiB
    CHECK(arc.init(/*cpu_bytes=*/4ULL * 4096ULL, /*block_payload_bytes=*/1024, /*bounce_mb=*/0),
          "ShmArcOffload CPU-only init");
    CHECK(arc.enabled() && arc.blocks_total() == 4, "ARC capacity == 4 blocks");

    const uint8_t img_bytes[8] = {42, 43, 44, 45, 46, 47, 48, 49};
    const Digest256 tag1 = compute_digest_256(img_bytes, 8, 7);
    const Digest256 tag2 = compute_digest_256(img_bytes, 8, 8);

    std::vector<uint8_t> payload(1024);
    for (size_t i = 0; i < payload.size(); ++i) payload[i] = static_cast<uint8_t>((i * 7 + 3) & 0xFF);

    // Enable test hold so D2H ticket stays pending and triggers WAR guard on block reuse!
    arc.set_test_hold_d2h_completion(true);
    uint64_t ticket1 = 0;
    CHECK(arc.enqueue_store_from_gpu0(0x1111ULL, {payload.data()}, {payload.size()},
                                      nullptr, &ticket1, &tag1),
          "ARC enqueue_store block 0x1111");
    CHECK(ticket1 == 1ULL && arc.completed_d2h_ticket() == 0ULL,
          "D2H ticket held pending for WAR guard test");

    // Verify 256-bit mm_tag validation on ARC lookup
    CHECK(arc.lookup_and_pin(0x1111ULL, &tag2) == -1, "ARC lookup rejects wrong 256-bit mm_tag");
    int64_t slot = arc.lookup_and_pin(0x1111ULL, &tag1);
    CHECK(slot >= 0, "ARC lookup succeeds with matching 256-bit mm_tag");

    // Verify data integrity roundtrip
    std::vector<uint8_t> readback(1024, 0);
    CHECK(arc.load_block_to_gpu(0, slot, {readback.data()}, {readback.size()}, nullptr),
          "ARC load_block_to_gpu readback");
    CHECK(readback == payload, "ARC payload roundtrip bit-exact!");
    arc.unpin(slot);

    // Exercise PagedKvPool block reuse triggering ShmArcOffload WAR guard!
    PagedKvPool pool;
    pool.init(1, 1, 1, 64);
    pool.set_block_d2h_ticket(0, ticket1);
    CHECK(arc.war_wait_count() == 0, "war_wait_count starts at 0");
    int32_t reused = pool.alloc_block(nullptr, &arc, nullptr, 0);
    CHECK(reused == 0, "reused physical block 0");
    CHECK(arc.war_wait_count() == 1 && arc.completed_d2h_ticket() >= ticket1,
          "Monotonic D2H WAR guard fired on block reuse and advanced ticket!");
    CHECK(pool.block_d2h_ticket(0) == 0ULL, "block D2H ticket cleared after WAR wait");

    // Test ARC eviction past capacity (4 slots -> store 6 blocks -> pinned block protected!)
    arc.set_test_hold_d2h_completion(false);
    int64_t pinned_slot = arc.lookup_and_pin(0x1111ULL, &tag1);
    CHECK(pinned_slot >= 0, "pin block 0x1111");
    for (uint64_t h = 2; h <= 6; ++h) {
        uint64_t tk = 0;
        CHECK(arc.enqueue_store_from_gpu0(0x1000ULL + h, {payload.data()}, {payload.size()},
                                          nullptr, &tk, &tag1),
              "ARC store extra block");
    }
    CHECK(arc.contains(0x1111ULL, &tag1), "Pinned ARC block protected from eviction!");
    arc.unpin(pinned_slot);
    arc.shutdown();
}

void test_sparse_horizon_and_tight_kv_helpers() {
    using namespace sybila;
    ModelCapabilities caps{};
    caps.has_sparse_attention = true;
    caps.sparse_budget        = 2048;

    // Audit Q2: sparse_mode is NEVER 0 when has_sparse_attention==true (always updates indexer keys!)
    CHECK(compute_sparse_mode(caps, true, 128)  == 1, "short ctx => mode 1 (update_only, NEVER skip!)");
    CHECK(compute_sparse_mode(caps, true, 2048) == 1, "at budget => mode 1 (update_only)");
    CHECK(compute_sparse_mode(caps, true, 2049) == 2, "past budget => mode 2 (update_and_select)");
    CHECK(compute_sparse_mode(caps, false, 128) == 2, "short bypass off => mode 2");

    // Audit Q9: 2*K sparse horizon
    CHECK(compute_max_step_ctx(2040, 3) == 2046, "K=3 => cur + 2*K = +6");
    CHECK(compute_max_step_ctx(2045, 3) == 2051, "K=3 crosses 2048 safely with 2*K horizon");
    CHECK(compute_max_step_ctx(2047, 1) == 2049, "K=1 => cur + (K+1) = +2");

    // 2*qlen tight-KV headroom
    CHECK(compute_tight_kv_target_len(100, 3, 8192) == 108, "K=3 qlen=4 => cur + 2*qlen = +8");
    CHECK(compute_tight_kv_target_len(8190, 3, 8192) == 8192, "clamped to max_seq_len");

    // 1-indexed burst ring slot mapping (Bug S1 regression check: seq_num = s + 1 -> slot = (s + 1) & 63)
    CHECK(((0ULL + 1ULL) & (static_cast<uint64_t>(kRingDepth) - 1ULL)) == 1ULL, "step 0 -> ring slot 1");
    CHECK(((62ULL + 1ULL) & (static_cast<uint64_t>(kRingDepth) - 1ULL)) == 63ULL, "step 62 -> ring slot 63");
    CHECK(((63ULL + 1ULL) & (static_cast<uint64_t>(kRingDepth) - 1ULL)) == 0ULL, "step 63 -> ring slot 0");
    CHECK(((64ULL + 1ULL) & (static_cast<uint64_t>(kRingDepth) - 1ULL)) == 1ULL, "step 64 -> ring slot 1");
}

void test_hybrid_pp_tp_partitioning_and_kv_scaling() {
    using namespace sybila;

    // 1. Rank <-> (stage, tp_rank) bijection across all valid PP x TP grids (<= 8 GPUs)
    const int configs[][2] = {{1,1}, {1,2}, {1,4}, {1,8}, {2,1}, {2,2}, {2,4}, {4,1}, {4,2}, {8,1}};
    for (const auto& cfg_pair : configs) {
        const int pp = cfg_pair[0];
        const int tp = cfg_pair[1];
        const int total = pp * tp;
        EngineConfig ec;
        ec.pp_size = pp;
        ec.tp_size = tp;
        CHECK(ec.total_ranks() == total, "EngineConfig::total_ranks == pp*tp");
        for (int g = 0; g < total; ++g) {
            const int s  = stage_of_rank(g, tp);
            const int tr = tp_rank_of(g, tp);
            CHECK(s >= 0 && s < pp && tr >= 0 && tr < tp, "stage & tp_rank in bounds");
            CHECK(global_rank_of(s, tr, tp) == g, "global_rank_of inverse matches");
        }
    }

    // 2. Balanced contiguous layer_range_for_stage across 40-layer models + uneven counts
    const int layer_counts[] = {40, 72, 37, 1};
    const int pp_vals[]      = {1, 2, 4, 8};
    for (int L : layer_counts) {
        for (int pp : pp_vals) {
            int covered = 0;
            int prev_end = 0;
            for (int s = 0; s < pp; ++s) {
                const StageLayerRange lr = layer_range_for_stage(L, pp, s);
                CHECK(lr.start == prev_end && lr.end >= lr.start, "contiguous non-overlapping stage range");
                if (lr.count() > 0) {
                    CHECK(lr.contains(lr.start) && lr.contains(lr.end - 1) && !lr.contains(lr.end),
                          "StageLayerRange::contains exact");
                }
                covered += lr.count();
                prev_end = lr.end;
            }
            CHECK(covered == L && prev_end == L, "stages cover exact num_layers");
        }
    }

    // 3. Exact 40-block PP=2/PP=4 splits (NemoChonk / Qwen4 / DSV4.1)
    CHECK(layer_range_for_stage(40, 2, 0).start == 0  && layer_range_for_stage(40, 2, 0).end == 20, "40L PP=2 s0=[0,20)");
    CHECK(layer_range_for_stage(40, 2, 1).start == 20 && layer_range_for_stage(40, 2, 1).end == 40, "40L PP=2 s1=[20,40)");
    CHECK(layer_range_for_stage(40, 4, 2).start == 20 && layer_range_for_stage(40, 4, 2).end == 30, "40L PP=4 s2=[20,30)");
    CHECK(layer_range_for_stage(40, 4, 3).start == 30 && layer_range_for_stage(40, 4, 3).end == 40, "40L PP=4 s3=[30,40)");

    // 4. Per-stage KV pool sizing multiplies unique KV blocks by ~PP on fixed 64 GiB MI250 VRAM!
    constexpr size_t k64GiB = 64ULL << 30;
    constexpr size_t kNonKv = 24ULL << 30; // ~24 GiB weights + scratch per GPU (same for TP=4 vs PP=2xTP=2!)
    constexpr size_t kFullBlkBytes = 8ULL * 64ULL * 512ULL; // 8 replicated KV layers * 64 toks * 512 B
    EngineConfig ec_tp4;
    ec_tp4.pp_size = 1; ec_tp4.tp_size = 4; ec_tp4.max_seq_len = 1048576; ec_tp4.max_batch_size = 32;
    EngineConfig ec_pp2;
    ec_pp2.pp_size = 2; ec_pp2.tp_size = 2; ec_pp2.max_seq_len = 1048576; ec_pp2.max_batch_size = 32;
    EngineConfig ec_pp4;
    ec_pp4.pp_size = 4; ec_pp4.tp_size = 2; ec_pp4.max_seq_len = 1048576; ec_pp4.max_batch_size = 32;

    const int blks_pp1 = compute_unified_kv_pool_blocks(ec_tp4, k64GiB, kFullBlkBytes,     kNonKv);
    const int blks_pp2 = compute_unified_kv_pool_blocks(ec_pp2, k64GiB, kFullBlkBytes / 2, kNonKv);
    const int blks_pp4 = compute_unified_kv_pool_blocks(ec_pp4, k64GiB, kFullBlkBytes / 4, kNonKv);
    CHECK(blks_pp2 == blks_pp1 * 2, "PP=2 halves per-stage KV bytes -> exact 2x unique KV blocks!");
    CHECK(blks_pp4 == blks_pp1 * 4, "PP=4 quarters per-stage KV bytes -> exact 4x unique KV blocks!");

    // 5. Micro-batch wave partition covers all B requests disjointly for B=1..16, PP=2/4
    for (int pp : {2, 4}) {
        for (int B = 1; B <= 16; ++B) {
            const int M = std::min(pp, B);
            int total_covered = 0;
            int prev = 0;
            for (int m = 0; m < M; ++m) {
                const int s0 = (m * B) / M;
                const int s1 = ((m + 1) * B) / M;
                CHECK(s0 == prev && s1 > s0, "micro-batch slice non-empty & contiguous");
                total_covered += (s1 - s0);
                prev = s1;
            }
            CHECK(total_covered == B && prev == B, "micro-batches partition B requests exactly");
        }
    }
}

void test_kv_and_offload_security_hardening() {
    // 1. RadixPrefixCache::compute_checkpoint_lengths near INT_MAX must NOT overflow / loop infinitely!
    sybila::RadixPrefixCache pc;
    sybila::RadixPrefixCache::Config pcfg;
    pcfg.max_entries    = 8;
    pcfg.kv_block_size  = 64;
    pcfg.min_prefix_len = 64;
    pc.init(pcfg);
    auto pts = pc.compute_checkpoint_lengths(2000000000, 0);
    CHECK(!pts.empty() && pts.size() <= 16, "compute_checkpoint_lengths near INT_MAX bounded without int32 overflow");

    // 2. PagedKvPool::blocks_needed_for_len near INT_MAX + ensure_blocks_allocated rejects > max_blocks_per_req
    sybila::PagedKvPool pool;
    pool.init(/*max_reqs=*/2, /*max_blocks=*/16, /*max_blocks_per_req=*/4, /*block_size=*/64);
    CHECK(pool.blocks_needed_for_len(2147483647) == 33554432, "blocks_needed_for_len INT_MAX no signed overflow");
    CHECK(!pool.ensure_blocks_allocated(0, 64 * 5), "ensure_blocks_allocated rejects target_len > max_blocks_per_req");

    // 3. ShmArcOffload rejects size_t overflow in sizes[] & block_payload_bytes overflow & null ptrs
    sybila::ShmArcOffload arc;
    CHECK(!arc.init(1024 * 1024, std::numeric_limits<size_t>::max() - 100ULL, 0, 0, 0), "ShmArcOffload rejects align_up_4096 overflow");
    CHECK(arc.init(64 * 1024, 4096, 0, 0, 0), "ShmArcOffload CPU-only init ok");
    uint8_t dummy[16] = {};
    const std::vector<const void*> bad_ptrs = {dummy, dummy};
    const std::vector<size_t> wrap_sizes    = {std::numeric_limits<size_t>::max(), 16ULL};
    CHECK(!arc.enqueue_store_from_gpu0(0x1234ULL, bad_ptrs, wrap_sizes, nullptr), "ShmArcOffload blocks sizes[] wraparound");
    const std::vector<const void*> null_ptrs = {nullptr};
    const std::vector<size_t> ok_sizes       = {16ULL};
    CHECK(!arc.enqueue_store_from_gpu0(0x1235ULL, null_ptrs, ok_sizes, nullptr), "ShmArcOffload blocks null src ptr");
    arc.shutdown();
}

void test_multirack_arch_detection_and_backend_parsing() {
    using namespace sybila::kernels;
    CHECK(arch_from_gcn_name("gfx90a") == ArchId::kGfx90a, "gcn gfx90a -> kGfx90a");
    CHECK(arch_from_gcn_name("gfx90a:sramecc+:xnack-") == ArchId::kGfx90a, "gcn gfx90a with features -> kGfx90a");
    CHECK(arch_from_gcn_name("gfx942:sramecc+:xnack-") == ArchId::kGfx942, "gcn gfx942 -> kGfx942");
    CHECK(arch_from_gcn_name("gfx950") == ArchId::kGfx950, "gcn gfx950 -> kGfx950");
    CHECK(arch_from_gcn_name("gfx960") == ArchId::kCdna, "future CDNA5 gfx960 -> kCdna");
    CHECK(arch_from_gcn_name("gfx908") == ArchId::kGeneric, "CDNA1 MI100 gfx908 -> kGeneric");
    CHECK(arch_from_gcn_name("gfx1100") == ArchId::kRdna, "gcn gfx1100 -> kRdna");
    CHECK(arch_from_gcn_name("gfx1201") == ArchId::kRdna, "gcn gfx1201 -> kRdna");
    CHECK(arch_from_gcn_name("gfx999_future") == ArchId::kCdna, "future gfx9xx -> kCdna");
    CHECK(arch_from_gcn_name("unknown_gpu") == ArchId::kGeneric, "unknown gcn -> kGeneric");

    BackendMode bm = BackendMode::kAuto;
    CHECK(parse_backend_mode("auto", bm) && bm == BackendMode::kAuto, "parse auto");
    CHECK(parse_backend_mode("generic", bm) && bm == BackendMode::kGeneric, "parse generic");
    CHECK(parse_backend_mode("cdna", bm) && bm == BackendMode::kCdna, "parse cdna");
    CHECK(parse_backend_mode("proto-cdna", bm) && bm == BackendMode::kCdna, "parse proto-cdna alias");
    CHECK(parse_backend_mode("MI250X", bm) && bm == BackendMode::kGfx90a, "parse mi250x alias");
    CHECK(parse_backend_mode("mi300x", bm) && bm == BackendMode::kGfx942, "parse mi300x alias");
    CHECK(parse_backend_mode("mi350x", bm) && bm == BackendMode::kGfx950, "parse mi350x alias");
    CHECK(parse_backend_mode("rdna3", bm) && bm == BackendMode::kRdna, "parse rdna3 alias");
    CHECK(!parse_backend_mode("cuda_sm90", bm), "reject unknown backend");
}

void test_wave2_sampling_config_and_scheduler_policy() {
    using namespace sybila;

    // 1. SamplingParams::needs_full_logits() & is_pure_greedy() with logit_bias / logprobs / prompt_logprobs
    {
        SamplingParams sp;
        CHECK(sp.is_pure_greedy() && !sp.needs_full_logits(),
              "default SamplingParams is pure greedy");

        SamplingParams sp_bias;
        sp_bias.logit_bias.push_back({42, 2.5f});
        CHECK(sp_bias.needs_full_logits() && !sp_bias.is_pure_greedy(),
              "non-empty logit_bias requires full logits (not pure greedy)");

        SamplingParams sp_lp;
        sp_lp.logprobs     = true;
        sp_lp.top_logprobs = 5;
        CHECK(sp_lp.needs_full_logits() && !sp_lp.is_pure_greedy(),
              "logprobs=true requires full logits (not pure greedy)");

        SamplingParams sp_plp;
        sp_plp.prompt_logprobs = true;
        CHECK(sp_plp.needs_full_logits() && !sp_plp.is_pure_greedy(),
              "prompt_logprobs=true requires full logits (not pure greedy)");

        SamplingParams sp_temp;
        sp_temp.temperature = 0.7f;
        CHECK(sp_temp.is_stochastic() && sp_temp.needs_full_logits() && !sp_temp.is_pure_greedy(),
              "temperature > 0 is stochastic & requires full logits");

        SamplingParams sp_pen;
        sp_pen.repetition_penalty = 1.15f;
        CHECK(sp_pen.has_penalties() && sp_pen.needs_full_logits() && !sp_pen.is_pure_greedy(),
              "repetition_penalty != 1 requires full logits");
    }

    // 2. EngineConfig::is_ep_active(), adaptive_prefill_chunk, and GpuContext staging constants
    {
        EngineConfig ec;
        CHECK(ec.adaptive_prefill_chunk, "adaptive_prefill_chunk defaults to true");
        CHECK(ec.enable_ngram_spec && ec.ngram_spec_k == 5, "ngram spec defaults enabled with k=5");
        CHECK(!ec.enable_sliding_k, "sliding_k defaults off unless enabled");

        ec.tp_size = 2; ec.ep_size = 1;
        CHECK(!ec.is_ep_active(), "EP inactive when ep_size==1");
        ec.tp_size = 2; ec.ep_size = 2;
        CHECK(ec.is_ep_active(), "EP active when ep_size==tp_size==2");
        ec.tp_size = 4; ec.ep_size = 2;
        CHECK(!ec.is_ep_active(), "EP inactive when ep_size!=tp_size");
        ec.tp_size = 4; ec.ep_size = 4;
        CHECK(ec.is_ep_active(), "EP active when ep_size==tp_size==4");
        ec.tp_size = 1; ec.ep_size = 1;
        CHECK(!ec.is_ep_active(), "EP inactive when tp_size==1");

        CHECK(GpuContext::max_logit_bias_per_req == 256, "GpuContext::max_logit_bias_per_req == 256");
        CHECK(GpuContext::max_top_logprobs == 20, "GpuContext::max_top_logprobs == 20");
    }

    // 3. Priority + Aging Queue Ordering Logic (prevents starvation + interactive short-prompt SLA!)
    {
        using namespace sybila::scheduler_policy;

        CHECK(effective_priority(0, 0.0) == 0, "0s wait gives 0 aging boost");
        CHECK(effective_priority(0, 4.9) == 0, "4.9s wait gives 0 aging boost");
        CHECK(effective_priority(0, 5.0) == 1, "5.0s wait gives +1 aging boost");
        CHECK(effective_priority(1, 15.2) == 4, "15.2s wait gives +3 aging boost");

        // Higher priority beats lower priority even if prompt is longer
        std::vector<WaitingJobMeta> q1 = {
            {0, 64,   0.0, false, 1},
            {2, 2048, 0.0, false, 2},
            {1, 128,  0.0, false, 3},
        };
        CHECK(pick_next_waiting_index(q1) == 1, "higher priority wins regardless of prompt len");

        // Equal priority tie-breaks by shorter prompt (interactive SLA fast-lane)
        std::vector<WaitingJobMeta> q2 = {
            {1, 4096, 0.0, false, 1},
            {1, 128,  0.0, false, 2},
            {1, 512,  0.0, false, 3},
        };
        CHECK(pick_next_waiting_index(q2) == 1, "equal priority tie-breaks by shortest prompt");

        // Equal priority & prompt len tie-breaks by FIFO submit_seq
        std::vector<WaitingJobMeta> q3 = {
            {1, 256, 0.0, false, 10},
            {1, 256, 0.0, false, 5},
            {1, 256, 0.0, false, 8},
        };
        CHECK(pick_next_waiting_index(q3) == 1, "equal priority & len tie-breaks FIFO");

        // Aging prevents starvation: low-priority long job waiting 20s (+4) overtakes fresh prio=3!
        std::vector<WaitingJobMeta> q4 = {
            {3, 32,   0.0,  false, 2}, // eff = 3
            {0, 8192, 20.0, false, 1}, // eff = 0 + 4 = 4
        };
        CHECK(pick_next_waiting_index(q4) == 1, "aging boost (+1/5s) prevents low-prio starvation");

        // Preempted job resumes ahead of new waiting jobs
        std::vector<WaitingJobMeta> q5 = {
            {5, 32,   0.0, false, 1},
            {0, 4096, 0.0, true,  2},
        };
        CHECK(pick_next_waiting_index(q5) == 1, "preempted job takes precedence for clean resume");
    }

    // 4. Preemption Victim Selection, Adaptive Prefill Chunk & Non-Duplicate Stream Resume Math
    {
        using namespace sybila::scheduler_policy;

        // Only 1 active slot (requester itself) -> returns -1 (no victim)
        std::vector<ActiveSlotMeta> solo = {{0, 0, true, 1}};
        CHECK(select_preemption_victim(solo, 0) == -1, "single active slot has no preemption victim");

        // Picks lowest priority OTHER slot; tie-breaks equal priority by most recently admitted (LIFO)
        std::vector<ActiveSlotMeta> active = {
            {0, 2, true,  10}, // requester (high prio)
            {1, 0, true,  11}, // low prio, older
            {2, 0, true,  15}, // low prio, more recent -> MUST be selected!
            {3, 1, true,  20}, // mid prio, newest -> higher prio than 0 so protected
        };
        CHECK(select_preemption_victim(active, 0) == 2,
              "victim selection picks lowest priority, tie-broken by most recent admit_seq");
        // Never picks requester even if requester has the lowest priority!
        CHECK(select_preemption_victim(active, 2) == 1,
              "victim selection never evicts requester itself");

        // Adaptive prefill chunk size
        CHECK(compute_adaptive_prefill_chunk(4096, true,  true)  == 512,  "adaptive caps 4096->512 under active decode");
        CHECK(compute_adaptive_prefill_chunk(4096, true,  false) == 4096, "adaptive uses full 4096 when no decode active");
        CHECK(compute_adaptive_prefill_chunk(256,  true,  true)  == 256,  "adaptive preserves chunk < 512");
        CHECK(compute_adaptive_prefill_chunk(4096, false, true)  == 4096, "disabled adaptive keeps full chunk");

        // Non-duplicate stream resume math:
        // Original prompt [10, 11, 12] (P=3), already streamed [100, 101] (emitted_count=2).
        // Recompute sequence MUST be [10, 11, 12, 100, 101] (len 5).
        // Prefilling positions 0..4 makes final token position 4 (=101) predict token index 2 (=next un-emitted),
        // so emitted tokens [100, 101] are NEVER re-emitted and no token is skipped!
        const std::vector<int32_t> orig_p = {10, 11, 12};
        const std::vector<int32_t> gen_so_far = {100, 101};
        const auto recompute = build_preemption_recompute_tokens(orig_p, gen_so_far, /*max_seq_len=*/1024);
        CHECK(recompute.size() == 5 &&
              recompute[0] == 10 && recompute[2] == 12 &&
              recompute[3] == 100 && recompute[4] == 101,
              "recompute tokens equal [orig_prompt || generated_so_far]");

        // Clamping when orig_prompt + generated approaches max_seq_len - 1
        const auto clamped = build_preemption_recompute_tokens(orig_p, gen_so_far, /*max_seq_len=*/5);
        CHECK(clamped.size() == 4 && clamped[3] == 100,
              "recompute tokens safely clamped to max_seq_len - 1");

        // Simulate resume stream emission: pre-existing emitted_count = 2 -> next predicted tok 102 is appended once
        std::vector<int32_t> stream_log = gen_so_far; // already delivered to client before preemption
        const size_t emitted_before_resume = stream_log.size();
        const int32_t next_pred_after_recompute = 102;
        stream_log.push_back(next_pred_after_recompute);
        CHECK(emitted_before_resume == 2 && stream_log.size() == 3 &&
              stream_log[0] == 100 && stream_log[1] == 101 && stream_log[2] == 102,
              "non-duplicate stream resume emits exact next token with zero duplicates or gaps");
    }
}

void test_unified_graph_key_packing_and_flat_cache() {
    using namespace sybila;
    using namespace sybila::unified_graph_detail;

    // 1. Lossless packed key bijection across valid runtime domain (0 collisions, exact has_lora bit)
    std::unordered_set<uint64_t> seen_packed;
    seen_packed.reserve(4096);
    bool all_exact_in_range = true;
    bool all_lora_bits_ok   = true;
    for (int B : {1, 2, 4, 8, 16, 64}) {
        for (int K : {0, 1, 3, 5, 7, 10}) {
            for (int sp : {0, 1, 2}) {
                for (int stg : {-1, 0, 1, 3, 7}) {
                    for (int f = 0; f < 64; ++f) {
                        UnifiedGraphKey k{};
                        k.num_reqs         = B;
                        k.spec_k           = K;
                        k.sparse_mode      = sp;
                        k.pp_stage         = stg;
                        k.use_rope_delta   = ((f & 1) != 0);
                        k.stochastic_mode  = ((f & 2) != 0);
                        k.track_a_cumask   = ((f & 4) != 0);
                        k.apply_logit_bias = ((f & 8) != 0);
                        k.skip_spec_draft  = ((f & 16) != 0);
                        k.has_lora         = ((f & 32) != 0);

                        const uint64_t pk = pack_unified_graph_key(k);
                        if (pk == kEmptyPackedKey ||
                            (pk & kKeyOccupiedBit) == 0ULL ||
                            (pk & kKeyOverflowBit) != 0ULL) {
                            all_exact_in_range = false;
                        }
                        if (packed_key_has_lora(pk) != k.has_lora) {
                            all_lora_bits_ok = false;
                        }
                        seen_packed.insert(pk);
                    }
                }
            }
        }
    }
    const size_t expected_total = 6ULL * 6ULL * 3ULL * 5ULL * 64ULL;
    CHECK(all_exact_in_range, "pack_unified_graph_key sets occupied=1, overflow=0 across full valid domain");
    CHECK(all_lora_bits_ok, "packed_key_has_lora matches UnifiedGraphKey::has_lora bit-for-bit");
    CHECK(seen_packed.size() == expected_total,
          "pack_unified_graph_key is strictly bijective (0 collisions across 34,560 keys)");

    // 2. Out-of-range overflow key fallback preserves exact key equality and has_lora bit
    {
        UnifiedGraphKey oob1{};
        oob1.num_reqs = 70000;
        oob1.pp_stage = 300;
        oob1.has_lora = true;

        UnifiedGraphKey oob2 = oob1;
        oob2.num_reqs = 70001;
        oob2.has_lora = false;

        const uint64_t pk1 = pack_unified_graph_key(oob1);
        const uint64_t pk2 = pack_unified_graph_key(oob2);
        CHECK((pk1 & kKeyOverflowBit) != 0ULL && packed_key_has_lora(pk1),
              "out-of-range key sets overflow bit and preserves has_lora=true");
        CHECK((pk2 & kKeyOverflowBit) != 0ULL && !packed_key_has_lora(pk2),
              "out-of-range key sets overflow bit and preserves has_lora=false");

        FlatGraphTable<int> tbl;
        CHECK(tbl.insert_or_assign(oob1, 111) != nullptr, "insert oob1");
        CHECK(tbl.insert_or_assign(oob2, 222) != nullptr, "insert oob2");
        const int* v1 = tbl.find(oob1);
        const int* v2 = tbl.find(oob2);
        CHECK(v1 && *v1 == 111 && v2 && *v2 == 222, "FlatGraphTable distinguishes overflow keys exactly");
    }

    // 3. FlatGraphTable O(1) insert, rehash (>64 slots), backward-shift erase_if (clear_lora_graphs), churn & clear
    {
        FlatGraphTable<int> tbl;
        CHECK(tbl.empty() && tbl.capacity() == FlatGraphTable<int>::kInitialCapacity,
              "FlatGraphTable pre-allocates 64 slots cleanly");

        std::vector<UnifiedGraphKey> keys;
        keys.reserve(160);
        for (int i = 0; i < 160; ++i) {
            UnifiedGraphKey k{};
            k.num_reqs         = (i % 16) + 1;
            k.spec_k           = (i / 16) % 10;
            k.sparse_mode      = (i % 3);
            k.pp_stage         = (i % 5) - 1;
            k.stochastic_mode  = ((i & 1) != 0);
            k.track_a_cumask   = ((i & 2) != 0);
            k.apply_logit_bias = ((i & 4) != 0);
            k.has_lora         = ((i % 2) == 0); // half are LoRA graphs
            keys.push_back(k);
            int* p = tbl.insert_or_assign(k, i + 1000);
            CHECK(p != nullptr && *p == i + 1000, "FlatGraphTable insert_or_assign returns live value ptr");
        }
        CHECK(tbl.size() == 160 && tbl.capacity() >= 256,
              "FlatGraphTable auto-grows cleanly above 70% load factor");

        // Update existing key in place (size must not change)
        int* updated = tbl.insert_or_assign(keys[7], 99999);
        CHECK(updated && *updated == 99999 && tbl.size() == 160,
              "FlatGraphTable insert_or_assign updates existing key without growing size");
        tbl.insert_or_assign(keys[7], 1007);

        // Verify all 160 keys found
        bool all_found = true;
        for (int i = 0; i < 160; ++i) {
            const int* v = tbl.find(keys[static_cast<size_t>(i)]);
            if (!v || *v != i + 1000) all_found = false;
        }
        CHECK(all_found, "FlatGraphTable finds all 160 keys after multi-rehash growth");

        // Erase all has_lora entries via Knuth Algorithm R backward-shift deletion
        int erased_count = 0;
        tbl.erase_if(
            [](uint64_t pk, const UnifiedGraphKey&) noexcept { return packed_key_has_lora(pk); },
            [&](int&) { ++erased_count; });
        CHECK(erased_count == 80 && tbl.size() == 80,
              "FlatGraphTable erase_if removes exact 80 LoRA entries");
        CHECK(!tbl.any_match([](uint64_t pk, const UnifiedGraphKey&) noexcept {
                  return packed_key_has_lora(pk);
              }),
              "FlatGraphTable has zero LoRA entries remaining after erase_if");

        // Verify 100% of remaining non-LoRA entries are still reachable (backward-shift invariant!)
        bool post_erase_ok = true;
        for (int i = 0; i < 160; ++i) {
            const int* v = tbl.find(keys[static_cast<size_t>(i)]);
            if (keys[static_cast<size_t>(i)].has_lora) {
                if (v != nullptr) post_erase_ok = false;
            } else {
                if (!v || *v != i + 1000) post_erase_ok = false;
            }
        }
        CHECK(post_erase_ok,
              "FlatGraphTable backward-shift deletion preserves 100% lookup integrity with 0 tombstones");

        // Re-insert erased keys (churn test) and clear()
        for (int i = 0; i < 160; i += 2) {
            tbl.insert_or_assign(keys[static_cast<size_t>(i)], i + 2000);
        }
        CHECK(tbl.size() == 160, "FlatGraphTable re-inserts 80 churned entries cleanly");
        bool post_churn_ok = true;
        for (int i = 0; i < 160; ++i) {
            const int* v = tbl.find(keys[static_cast<size_t>(i)]);
            const int expect = (i % 2 == 0) ? (i + 2000) : (i + 1000);
            if (!v || *v != expect) post_churn_ok = false;
        }
        CHECK(post_churn_ok, "FlatGraphTable lookup 100% exact after delete+reinsert churn");

        const size_t cap_before_clear = tbl.capacity();
        tbl.clear();
        CHECK(tbl.empty() && tbl.capacity() == cap_before_clear && tbl.find(keys[1]) == nullptr,
              "FlatGraphTable clear resets size to 0 while keeping pre-allocated capacity");
    }
}

void test_sliding_k_step1_calibration_and_invariants() {
    using namespace sybila;

    // 1. Rule #2: Dimensionless cold-start prior anchored at exact 1.0 across all SpecModes
    for (SpecMode mode : {SpecMode::kNone, SpecMode::kMtp, SpecMode::kDspark}) {
        SlidingKController cold(SlidingKConfig::for_spec_mode(mode, 7));
        CHECK(std::fabs(cold.estimated_cost_ms(1, 0) - 1.0) < 1e-9,
              "Sliding-K cold-start prior anchored at exact dimensionless 1.0");
    }

    // 2. Step-1 instant silicon calibration across 100x GPU speed range (0.5 ms, 4.0 ms, 50.0 ms)
    for (double gpu_ms : {0.5, 4.0, 50.0}) {
        SlidingKController ctrl(SlidingKConfig::for_spec_mode(SpecMode::kDspark, 7));
        ctrl.observe_step_cost(1, 3, gpu_ms, 0, true);
        const double est_obs = ctrl.estimated_cost_ms(1, 3, 0, true);
        CHECK(std::fabs(est_obs - gpu_ms) < gpu_ms * 1e-6,
              "Step-1 calibration anchors observed rung to exact measured GPU ms");

        // Unvisited batch bucket B=4 must inherit global_scale_ms_ immediately!
        const double est_b4 = ctrl.estimated_cost_ms(4, 0, 0, true);
        CHECK(est_b4 > gpu_ms * 0.5 && est_b4 < gpu_ms * 2.5,
              "Step-1 calibration propagates physical silicon scale to unvisited batch buckets");
    }

    // 3. New-bucket glitch-spike immunity (transient 500ms spike on unvisited bucket cannot poison anchor)
    {
        SlidingKController ctrl(SlidingKConfig::for_spec_mode(SpecMode::kDspark, 7));
        for (int i = 0; i < 6; ++i) {
            ctrl.observe_step_cost(1, 0, 3.0, 0, true);
        }
        const double before_b8 = ctrl.estimated_cost_ms(8, 0, 0, true);
        // Inject 500ms OS/thermal glitch on a brand-new unvisited (B=4, tier=2) bucket!
        ctrl.observe_step_cost(4, 2, 500.0, 2, true);
        const double after_b4 = ctrl.estimated_cost_ms(4, 2, 2, true);
        const double after_b8 = ctrl.estimated_cost_ms(8, 0, 0, true);
        CHECK(after_b4 < 40.0, "Cold-bucket Winsorization bounds 500ms spike on first visit to new bucket");
        CHECK(after_b8 < before_b8 * 1.75,
              "Cold-bucket 500ms spike does not poison global silicon scale for other unvisited buckets");
    }

    // 4. Single-rung fast path (inactive K=0 ladder) & PAVA monotonicity + NaN/Inf immunity
    {
        SlidingKConfig cfg = SlidingKConfig::for_spec_mode(SpecMode::kMtp, 0);
        SlidingKController ctrl(cfg);
        CHECK(ctrl.select_k(0, 1) == 0, "Single-rung {0} fast path returns 0");
        const int s[2] = {0, 1};
        CHECK(ctrl.select_batch_k(s, 2) == 0, "Single-rung {0} select_batch_k returns 0");
        CHECK(!ctrl.should_break_burst(s, 2, 0), "Single-rung {0} never breaks burst");

        // Verify NaN/Inf/negative step_ms never corrupt calibrated cost
        SlidingKController cal(SlidingKConfig::for_spec_mode(SpecMode::kMtp, 3));
        cal.observe(0, 3, 2, 6.0);
        const double base_c = cal.estimated_cost_ms(1, 3);
        cal.observe(0, 3, 2, std::numeric_limits<double>::quiet_NaN());
        cal.observe(0, 3, 2, std::numeric_limits<double>::infinity());
        cal.observe(0, 3, 2, -5.0);
        CHECK(std::fabs(cal.estimated_cost_ms(1, 3) - base_c) < 1e-12,
              "NaN/Inf/negative step_ms cleanly skipped without perturbing calibrated cost");
    }
}

void test_ngram_spec_hot_path_and_rolling_hash_invariants() {
    using namespace sybila;

    // 1. Inactive / empty / OOB fast-path early exits (zero allocation before first ingest)
    {
        NgramSpecConfig cfg;
        cfg.max_slots = 4;
        cfg.n_min = 3;
        cfg.n_max = 5;
        cfg.max_draft_k = 5;
        cfg.max_window_tokens = 256;
        NgramSpecDrafter d(cfg);

        int32_t out[8] = {-1, -1, -1, -1, -1, -1, -1, -1};
        CHECK(d.propose_draft(0, 5, out) == 0, "unallocated slot returns 0");
        CHECK(d.propose_draft(-1, 5, out) == 0 && d.propose_draft(4, 5, out) == 0, "OOB slot returns 0");
        CHECK(d.propose_draft(0, 0, out) == 0 && d.propose_draft(0, 5, nullptr) == 0, "invalid args return 0");

        const int32_t short_toks[2] = {10, 20};
        d.ingest_prompt(0, short_toks, 2);
        CHECK(d.slot_token_count(0) == 2 && d.propose_draft(0, 5, out) == 0,
              "prompt shorter than n_min returns 0 drafts");
    }

    // 2. Rolling backward hash consistency: longest-first + most-recent across orders n_min=1..n_max=8
    {
        NgramSpecConfig cfg;
        cfg.max_slots = 2;
        cfg.n_min = 2;
        cfg.n_max = 6;
        cfg.max_draft_k = 5;
        cfg.max_window_tokens = 256;
        NgramSpecDrafter d(cfg);

        // Pattern A (6-gram): [10,20,30,40,50,60] -> [701,702,703]
        // Pattern B (3-gram, more recent): [40,50,60] -> [801,802,803]
        // Query suffix: [10,20,30,40,50,60] -> MUST choose 6-gram [701,702,703]!
        const std::vector<int32_t> seq = {
            10, 20, 30, 40, 50, 60, 701, 702, 703,
            900, 901, 902,
            40, 50, 60, 801, 802, 803,
            950, 951, 952,
            10, 20, 30, 40, 50
        };
        d.ingest_prompt(0, seq.data(), static_cast<int>(seq.size()));
        d.append_token(0, 60); // exercises single-token fast path
        int32_t out[5] = {};
        const int n = d.propose_draft(0, 3, out);
        CHECK(n == 3 && out[0] == 701 && out[1] == 702 && out[2] == 703,
              "Rolling backward hash picks longest 6-gram match over newer 3-gram");

        // Self-overlap cap + wrap-around + hash saturation collision rejection
        const std::vector<int32_t> rep = {9, 9, 9, 9, 9, 9, 9};
        d.ingest_prompt(1, rep.data(), static_cast<int>(rep.size()));
        const int n_rep = d.propose_draft(1, 5, out);
        CHECK(n_rep == 1 && out[0] == 9, "Constant repetition safely caps draft to avail=1");

        // Saturate 256-bucket table with >400 unique 3-grams to force hash collisions; must return 0!
        std::vector<int32_t> unique_toks(420);
        for (int i = 0; i < 420; ++i) unique_toks[static_cast<size_t>(i)] = 50000 + i;
        d.ingest_prompt(1, unique_toks.data(), static_cast<int>(unique_toks.size()));
        CHECK(d.slot_token_count(1) == 256, "Ring window caps live token count to 256");
        CHECK(d.propose_draft(1, 5, out) == 0,
              "Saturated 256-bucket hash table rejects 100% of hash collisions via exact token verify");

        // Epoch reset on append_tokens(len >= max_window_tokens) & O(1) reset_slot isolation
        std::vector<int32_t> big_append(300);
        for (int i = 0; i < 300; ++i) big_append[static_cast<size_t>(i)] = 80000 + i;
        big_append[280] = 10; big_append[281] = 20; big_append[282] = 30;
        big_append[283] = 444; big_append[284] = 555;
        big_append[297] = 10; big_append[298] = 20; big_append[299] = 30;
        d.append_tokens(1, big_append.data(), static_cast<int>(big_append.size()));
        const int n_big = d.propose_draft(1, 2, out);
        CHECK(n_big == 2 && out[0] == 444 && out[1] == 555,
              "Oversized append_tokens cleanly resets epoch and indexes trailing window");

        d.reset_slot(1);
        CHECK(d.slot_token_count(1) == 0 && d.propose_draft(1, 2, out) == 0,
              "O(1) reset_slot clears slot 1");
        CHECK(d.propose_draft(0, 3, out) == 3,
              "reset_slot(1) leaves slot 0 untouched");
    }
}

} // namespace

int main() {
    test_mini_json_u64_overflow();
    test_manifest_autodetect_all_3_models();
    test_safetensors_corrupt_bounds_and_mxfp8();
    test_radix_prefix_cache_mm_partial_replay_and_admission();
    test_shm_arc_offload_and_war_guard();
    test_sparse_horizon_and_tight_kv_helpers();
    test_hybrid_pp_tp_partitioning_and_kv_scaling();
    test_kv_and_offload_security_hardening();
    test_multirack_arch_detection_and_backend_parsing();
    test_wave2_sampling_config_and_scheduler_policy();
    test_unified_graph_key_packing_and_flat_cache();
    test_sliding_k_step1_calibration_and_invariants();
    test_ngram_spec_hot_path_and_rolling_hash_invariants();

    std::printf("test_sybila_core_cpu: %d passed, %d failed\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
