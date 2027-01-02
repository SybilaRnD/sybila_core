// ============================================================================
// sybila_core: 0%-GPU CPU Test Suite for Dynamic Multi-LoRA (PEFT, TP-Slicing,
// Hot-Load/Unload State Machine, Prefix-Cache Isolation & Model:Adapter Spec)
// ============================================================================

#include "sybila/kv_cache.hpp"
#include "sybila/lora.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const char* msg) {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "  [FAIL] %s\n", msg);
    }
}

uint16_t f32_to_bf16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    const uint32_t lsb = (u >> 16) & 1u;
    return static_cast<uint16_t>((u + 0x7FFFu + lsb) >> 16);
}

float bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

// Write a minimal valid safetensors file with 2D BF16 LoRA A & B tensors
bool write_synthetic_peft_dir(const fs::path& dir,
                              int r, float alpha, bool rslora,
                              int layer, const std::string& mod_name,
                              int in_dim, int out_dim) {
    std::error_code ec;
    fs::create_directories(dir, ec);

    // 1. adapter_config.json
    {
        std::ofstream ofs(dir / "adapter_config.json", std::ios::binary);
        ofs << "{\n"
            << "  \"peft_type\": \"LORA\",\n"
            << "  \"r\": " << r << ",\n"
            << "  \"lora_alpha\": " << alpha << ",\n"
            << "  \"use_rslora\": " << (rslora ? "true" : "false") << ",\n"
            << "  \"target_modules\": [\"" << mod_name << "\"],\n"
            << "  \"base_model_name_or_path\": \"synthetic-base\"\n"
            << "}\n";
    }

    // 2. adapter_model.safetensors
    const size_t bytes_a = static_cast<size_t>(r) * static_cast<size_t>(in_dim) * 2ULL;
    const size_t bytes_b = static_cast<size_t>(out_dim) * static_cast<size_t>(r) * 2ULL;
    const std::string key_a = "base_model.model.model.layers." + std::to_string(layer) +
                              ".self_attn." + mod_name + ".lora_A.weight";
    const std::string key_b = "base_model.model.model.layers." + std::to_string(layer) +
                              ".self_attn." + mod_name + ".lora_B.weight";

    const std::string header =
        "{\"" + key_a + "\":{\"dtype\":\"BF16\",\"shape\":[" +
        std::to_string(r) + "," + std::to_string(in_dim) + "],\"data_offsets\":[0," +
        std::to_string(bytes_a) + "]},\"" + key_b +
        "\":{\"dtype\":\"BF16\",\"shape\":[" + std::to_string(out_dim) + "," +
        std::to_string(r) + "],\"data_offsets\":[" + std::to_string(bytes_a) + "," +
        std::to_string(bytes_a + bytes_b) + "]}}";

    std::vector<uint16_t> data_a(static_cast<size_t>(r * in_dim), f32_to_bf16(0.5f));
    std::vector<uint16_t> data_b(static_cast<size_t>(out_dim * r), f32_to_bf16(0.25f));

    std::ofstream ofs(dir / "adapter_model.safetensors", std::ios::binary);
    const uint64_t hlen = static_cast<uint64_t>(header.size());
    ofs.write(reinterpret_cast<const char*>(&hlen), 8);
    ofs.write(header.data(), static_cast<std::streamsize>(header.size()));
    ofs.write(reinterpret_cast<const char*>(data_a.data()), static_cast<std::streamsize>(bytes_a));
    ofs.write(reinterpret_cast<const char*>(data_b.data()), static_cast<std::streamsize>(bytes_b));
    return ofs.good();
}

} // namespace

int main() {
    using namespace sybila;

    // 1. Adapter name & CLI spec parsing
    check(is_valid_lora_name("coder-v2.1_fp8"), "valid lora name accepted");
    check(!is_valid_lora_name(""), "empty lora name rejected");
    check(!is_valid_lora_name("../escape"), "path traversal rejected");
    check(!is_valid_lora_name("a/b"), "slash in lora name rejected");
    check(!is_valid_lora_name("bad name"), "space in lora name rejected");
    check(derive_lora_name_from_path("/data/loras/qwen4-coder/") == "qwen4-coder", "derive name strips trailing slash");
    check(derive_lora_name_from_path("C:\\loras\\my_adapter") == "my_adapter", "derive name handles Windows path");

    {
        std::string b, l;
        check(split_model_lora_spec("Qwen4-35B:coder", b, l) && b == "Qwen4-35B" && l == "coder",
              "split base:lora");
        check(split_model_lora_spec("Qwen4-35B", b, l) && b == "Qwen4-35B" && l.empty(),
              "split base only");
        check(split_model_lora_spec("org/model:v1.2-lora", b, l) && b == "org/model" && l == "v1.2-lora",
              "split org/model:v1.2-lora");
    }
    {
        std::string nm, pt, err;
        check(parse_lora_cli_spec("coder=/tmp/lora_a", nm, pt, &err) && nm == "coder" && pt == "/tmp/lora_a",
              "parse name=path");
        check(parse_lora_cli_spec("/tmp/rp_v2/", nm, pt, &err) && nm == "rp_v2" && pt == "/tmp/rp_v2/",
              "parse bare path derives name");
        check(!parse_lora_cli_spec("bad/name=/tmp/x", nm, pt, &err), "reject invalid CLI lora name");
    }

    // 2. PEFT adapter_config.json parsing (standard LoRA, rsLoRA, DoRA guard)
    {
        LoraAdapterConfig cfg;
        std::string err;
        check(parse_peft_adapter_config_json(
                  R"({"peft_type":"LORA","r":16,"lora_alpha":32,"target_modules":["q_proj","v_proj"]})",
                  cfg, &err),
              "parse standard PEFT config");
        check(cfg.r == 16 && std::fabs(cfg.effective_scale() - 2.0f) < 1e-6f, "standard scale = alpha/r");
        check(cfg.target_modules.size() == 2, "parsed target_modules");

        check(parse_peft_adapter_config_json(
                  R"({"peft_type":"LORA","r":16,"lora_alpha":32,"use_rslora":true})",
                  cfg, &err),
              "parse rsLoRA PEFT config");
        check(cfg.use_rslora && std::fabs(cfg.effective_scale() - 8.0f) < 1e-6f, "rsLoRA scale = alpha/sqrt(r)");

        check(!parse_peft_adapter_config_json(
                  R"({"peft_type":"LORA","r":16,"lora_alpha":32,"use_dora":true})",
                  cfg, &err),
              "reject unsupported DoRA cleanly");
        check(!parse_peft_adapter_config_json(
                  R"({"peft_type":"PREFIX_TUNING","r":16})", cfg, &err),
              "reject non-LORA peft_type");
    }

    // 3. PEFT tensor name normalization across HF / Unsloth / VL / Megatron variants
    {
        auto p1 = parse_peft_tensor_name("base_model.model.model.layers.12.self_attn.q_proj.lora_A.weight");
        check(p1.valid && p1.layer == 12 && p1.target == LoraTarget::kQProj && !p1.is_b, "HF q_proj lora_A");

        auto p2 = parse_peft_tensor_name("base_model.model.model.layers.7.self_attn.o_proj.lora_B.default.weight");
        check(p2.valid && p2.layer == 7 && p2.target == LoraTarget::kOProj && p2.is_b, "HF .default. o_proj lora_B");

        auto p3 = parse_peft_tensor_name("base_model.model.language_model.model.layers.3.mlp.gate_proj.lora_A.weight");
        check(p3.valid && p3.layer == 3 && p3.target == LoraTarget::kGateProj && !p3.is_b, "VL language_model gate_proj");

        auto p4 = parse_peft_tensor_name("model.layers.0.self_attn.kv_a_proj_with_mqa.lora_B.weight");
        check(p4.valid && p4.layer == 0 && p4.target == LoraTarget::kKvAProj && p4.is_b, "DSV4.1 MLA kv_a_proj_with_mqa");

        auto p5 = parse_peft_tensor_name("model.layers.5.mlp.down_proj.lora_A.weight");
        check(p5.valid && p5.layer == 5 && p5.target == LoraTarget::kDownProj && !p5.is_b, "down_proj lora_A");

        auto p6 = parse_peft_tensor_name("model.layers.5.mlp.experts.0.gate_proj.lora_A.weight");
        check(!p6.valid, "per-expert tensor safely ignored by dense projection table");

        auto p7 = parse_peft_tensor_name("base_model.model.vision_model.layers.0.self_attn.q_proj.lora_A.weight");
        check(!p7.valid, "vision tower tensor safely ignored");
    }

    // 4. TP-sharding math (column-parallel vs row-parallel vs replicated)
    {
        // A: [r=2, in=8], B: [out=8, r=2]
        std::vector<uint16_t> full_a(16), full_b(16);
        for (int i = 0; i < 16; ++i) {
            full_a[static_cast<size_t>(i)] = f32_to_bf16(static_cast<float>(i + 1));
            full_b[static_cast<size_t>(i)] = f32_to_bf16(static_cast<float>(i + 10));
        }

        // Col-parallel (q_proj): A replicated, B row-sliced per rank
        std::vector<uint16_t> a0, a1, b0, b1;
        slice_lora_a_for_tp(full_a.data(), 2, 8, LoraShardMode::kColParallel, 0, 2, a0);
        slice_lora_b_for_tp(full_b.data(), 8, 2, LoraShardMode::kColParallel, 0, 2, b0);
        slice_lora_b_for_tp(full_b.data(), 8, 2, LoraShardMode::kColParallel, 1, 2, b1);
        check(a0.size() == 16, "col-parallel A replicated");
        check(b0.size() == 8 && b1.size() == 8, "col-parallel B row-sliced");
        check(bf16_to_f32(b0[0]) == 10.0f && bf16_to_f32(b1[0]) == 18.0f, "col-parallel B slice offsets exact");

        // Row-parallel (o_proj): A col-sliced per rank, B replicated -> sum_p (x_p A_p^T) B^T == (x A^T) B^T!
        slice_lora_a_for_tp(full_a.data(), 2, 8, LoraShardMode::kRowParallel, 0, 2, a0);
        slice_lora_a_for_tp(full_a.data(), 2, 8, LoraShardMode::kRowParallel, 1, 2, a1);
        slice_lora_b_for_tp(full_b.data(), 8, 2, LoraShardMode::kRowParallel, 0, 2, b0);
        check(a0.size() == 8 && a1.size() == 8 && b0.size() == 16, "row-parallel A col-sliced & B replicated");
        check(bf16_to_f32(a0[0]) == 1.0f && bf16_to_f32(a0[4]) == 9.0f, "row-parallel A rank 0 exact");
        check(bf16_to_f32(a1[0]) == 5.0f && bf16_to_f32(a1[4]) == 13.0f, "row-parallel A rank 1 exact");

        // Algebraic linearity proof: full (x @ A^T) @ B^T == sum_{rank=0..1} (x_rank @ A_rank^T) @ B^T
        const float x[8] = {1.f, -2.f, 0.5f, 3.f, -1.f, 2.f, 0.25f, -0.5f};
        float tmp_full[2] = {0.f, 0.f};
        for (int r = 0; r < 2; ++r) {
            for (int k = 0; k < 8; ++k) tmp_full[r] += x[k] * bf16_to_f32(full_a[static_cast<size_t>(r * 8 + k)]);
        }
        float y_full[8] = {};
        float y_sum[8]  = {};
        for (int n = 0; n < 8; ++n) {
            for (int r = 0; r < 2; ++r) y_full[n] += tmp_full[r] * bf16_to_f32(full_b[static_cast<size_t>(n * 2 + r)]);
        }
        for (int rank = 0; rank < 2; ++rank) {
            const auto& ar = (rank == 0) ? a0 : a1;
            float tr[2] = {0.f, 0.f};
            for (int r = 0; r < 2; ++r) {
                for (int k = 0; k < 4; ++k) {
                    tr[r] += x[rank * 4 + k] * bf16_to_f32(ar[static_cast<size_t>(r * 4 + k)]);
                }
            }
            for (int n = 0; n < 8; ++n) {
                for (int r = 0; r < 2; ++r) y_sum[n] += tr[r] * bf16_to_f32(b0[static_cast<size_t>(n * 2 + r)]);
            }
        }
        float max_err = 0.0f;
        for (int n = 0; n < 8; ++n) max_err = std::max(max_err, std::fabs(y_full[n] - y_sum[n]));
        check(max_err < 1e-4f, "TP row-parallel zero-extra-AllReduce algebraic identity exact");
    }

    // 5. Full CPU-mode LoraManager lifecycle: discover -> hot-load -> acquire/release -> deferred unload -> reload UID
    {
        const fs::path tmp_root = fs::temp_directory_path() / "sybila_test_lora_cpu";
        std::error_code ec;
        fs::remove_all(tmp_root, ec);

        check(write_synthetic_peft_dir(tmp_root / "coder", 8, 16.0f, false, 0, "q_proj", 32, 32),
              "write synthetic PEFT coder");
        check(write_synthetic_peft_dir(tmp_root / "rp_rslora", 16, 32.0f, true, 1, "o_proj", 32, 32),
              "write synthetic PEFT rp_rslora");

        auto discovered = discover_lora_adapters(tmp_root.string());
        check(discovered.size() == 2 && discovered[0].first == "coder" && discovered[1].first == "rp_rslora",
              "discover_lora_adapters finds sorted PEFT folders");

        LoraManager mgr;
        check(mgr.init(nullptr, /*num_layers=*/4, /*max_loras=*/2, /*max_rank=*/16, 128), "LoraManager CPU init");
        check(!mgr.has_any_loaded(), "no adapters loaded initially");

        std::string err;
        check(mgr.load_adapter("coder", (tmp_root / "coder").string(), &err), "hot-load coder");
        check(mgr.load_adapter("coder", (tmp_root / "coder").string(), &err), "idempotent reload same path");
        check(mgr.load_adapter("rp", (tmp_root / "rp_rslora").string(), &err), "hot-load rp");
        check(mgr.has_any_loaded() && mgr.list_adapters().size() == 2, "2 adapters listed");

        // Slot capacity enforcement
        check(!mgr.load_adapter("third", (tmp_root / "coder").string(), &err), "reject load when all slots full");

        // Acquire & deferred unload while active request holds lease
        int slot_c = -1;
        uint64_t uid_c = 0;
        check(mgr.acquire_adapter("coder", slot_c, uid_c) && slot_c == 0 && uid_c == 1, "acquire coder slot 0 uid 1");
        check(mgr.unload_adapter("coder", &err), "mark coder unloading while active");
        check(!mgr.has_adapter("coder"), "unloading adapter stops accepting new requests");
        int tmp_s = -1; uint64_t tmp_u = 0;
        check(!mgr.acquire_adapter("coder", tmp_s, tmp_u), "acquire blocked during drain");
        check(mgr.list_adapters().size() == 2, "unloading adapter still occupies slot until release");

        mgr.release_adapter(slot_c, uid_c);
        check(mgr.list_adapters().size() == 1, "slot freed automatically on last release");

        // Reload into freed slot 0 -> MUST get strictly new monotonic UID (> uid_c)!
        check(mgr.load_adapter("coder_v2", (tmp_root / "coder").string(), &err), "reload into freed slot 0");
        int slot_c2 = -1; uint64_t uid_c2 = 0;
        check(mgr.acquire_adapter("coder_v2", slot_c2, uid_c2) && slot_c2 == 0 && uid_c2 > uid_c,
              "reused slot gets strictly monotonic new UID");
        mgr.release_adapter(slot_c2, uid_c2);

        // Runtime view checks (zero overhead when batch_has_lora == false)
        auto v_off = mgr.runtime_view_for_rank(0, false);
        check(!v_off.active && !v_off.has_module(0, LoraTarget::kQProj), "runtime_view inactive when batch has no LoRA");
        auto v_on = mgr.runtime_view_for_rank(0, true);
        check(v_on.active && v_on.has_module(0, LoraTarget::kQProj), "runtime_view active for populated module");
        check(!v_on.has_module(0, LoraTarget::kKProj), "runtime_view skips unpopulated module in O(1)");
        check(v_on.has_module(1, LoraTarget::kOProj), "runtime_view active for layer 1 o_proj");

        mgr.shutdown();
        fs::remove_all(tmp_root, ec);
    }

    // 6. Dtype conversion (F32 & F16 -> BF16 RNE)
    {
        float vals[4] = {0.0f, 1.5f, -3.25f, 0.125f};
        std::vector<uint8_t> raw(sizeof(vals));
        std::memcpy(raw.data(), vals, sizeof(vals));
        std::vector<uint16_t> bf;
        std::string err;
        check(convert_tensor_bytes_to_bf16(raw, DType::kFP32, bf, &err) && bf.size() == 4, "F32 -> BF16 conversion");
        check(bf16_to_f32(bf[1]) == 1.5f && bf16_to_f32(bf[2]) == -3.25f, "F32 -> BF16 exact values");
    }

    // 7. RadixPrefixCache LoRA UID isolation (base=0, lora_uid=1, lora_uid=2 NEVER collide!)
    {
        PagedKvPool pool;
        pool.init(/*max_reqs=*/4, /*max_blocks=*/32, /*max_blocks_per_req=*/8, /*block_size=*/16);
        RadixPrefixCache cache;
        RadixPrefixCache::Config pcfg;
        pcfg.max_entries    = 8;
        pcfg.kv_block_size  = 16;
        pcfg.min_prefix_len = 16;
        cache.init(pcfg);

        std::vector<int32_t> prompt(40);
        for (int i = 0; i < 40; ++i) prompt[static_cast<size_t>(i)] = 100 + i;

        const int32_t b0 = pool.alloc_block();
        const int32_t b1 = pool.alloc_block();
        const int32_t b2 = pool.alloc_block();
        int pc0 = -1, pc1 = -1;
        check(cache.insert(prompt, 32, {b0, b1}, -1, false, pool, {}, nullptr, &pc0, -1, nullptr, /*lora_uid=*/0ULL) >= 0,
              "insert base prefix uid=0");
        check(cache.insert(prompt, 32, {b2}, -1, false, pool, {}, nullptr, &pc1, -1, nullptr, /*lora_uid=*/1ULL) >= 0,
              "insert lora prefix uid=1");

        auto h_base  = cache.lookup(prompt, {}, nullptr, false, 0ULL);
        auto h_lora1 = cache.lookup(prompt, {}, nullptr, false, 1ULL);
        auto h_lora2 = cache.lookup(prompt, {}, nullptr, false, 2ULL);
        check(h_base.entry_idx >= 0 && h_base.full_blocks.size() == 2, "base lookup hits uid=0 entry");
        check(h_lora1.entry_idx >= 0 && h_lora1.full_blocks.size() == 1 && h_lora1.full_blocks[0] == b2,
              "lora uid=1 hits its own isolated entry");
        check(h_lora2.entry_idx < 0, "lora uid=2 misses both base and lora uid=1 (zero poisoning!)");

        const uint64_t ch0 = RadixPrefixCache::compute_block_chain_hash(0ULL, prompt.data(), 16, kZeroDigest256, 0ULL);
        const uint64_t ch1 = RadixPrefixCache::compute_block_chain_hash(0ULL, prompt.data(), 16, kZeroDigest256, 1ULL);
        const uint64_t ch2 = RadixPrefixCache::compute_block_chain_hash(0ULL, prompt.data(), 16, kZeroDigest256, 2ULL);
        check(ch0 != ch1 && ch1 != ch2 && ch0 != ch2, "ARC block chain hash isolates LoRA UIDs");
    }

    std::printf("test_lora_cpu: %d passed, %d failed\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
