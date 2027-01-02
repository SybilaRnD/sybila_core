#include "sybila/chat_tools.hpp"
#include "sybila/config.hpp"
#include "sybila/engine.hpp"
#include "sybila/presets.hpp"
#include "sybila/server.hpp"
#include "sybila/tokenizer.hpp"
#include "sybila/vision.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include <hip/hip_runtime.h>

namespace {

using sybila::server::parse_csv_ints;
using sybila::server::select_safe_default_devices;

struct CliOpts {
    std::string preset_name;
    std::string profile_file;
    std::string model_dir;
    std::string opt_dir;
    std::string kernel_backend = "auto";
    int tp_size              = 2;
    int pp_size              = 1;
    int dp_size              = 1;
    int ep_size              = 1;
    std::vector<int> devices;
    int spec_k               = -1; // -1 = model default
    bool enable_sliding_k    = false;
    bool enable_ngram_spec   = true;
    int ngram_spec_k         = 5;
    int batch_size           = 1;
    int max_tokens           = 128;
    int max_seq_len          = 8192;
    int kv_pool_tokens       = 0;
    int max_batch_cap        = 16;
    int prefill_chunk_size   = 4096;
    int prefix_cache_slots   = 64;
    uint64_t cpu_offload_bytes = 0;
    int burst_steps          = 16;
    bool burst_explicit      = false;
    bool enable_hipgraph     = true;
    bool enable_dual_stream  = false; // zero-jitter MI250 HIPGraph default
    bool enable_track_a_cumask = false;
    int  track_a_main_cus    = 96;
    bool load_spec           = true;
    bool load_ple            = true;
    bool ple_on_host         = true;
    bool load_engram         = true;
    bool enable_hsaco        = true;
    bool kv_quant            = true;
    bool idx_fp8             = true;
    bool enable_short_bypass = true;
    bool use_mxfp8_decode    = true;
    bool quant_lm_head_mxfp8 = false;
    bool profile_stages      = false;
    bool verbose             = false;
    bool stop_on_eos         = true;
    bool run_sweep           = false;
    bool chat_wrap           = false;
    std::vector<int> prefill_lens;
    std::vector<int> concurrent_batches;
    std::string reasoning_effort;
    std::string prompt_text = "def fibonacci(n: int) -> int:\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n";
    std::vector<int32_t> prompt_ids;
    std::string image_path;
    std::string dump_layers_dir;
    std::string verify_oracle_dir;
};

void print_usage(const char* prog) {
    std::fprintf(stderr,
        "Usage: %s [--preset <name> | --model <dir>] [options]\n"
        "  --preset <name>           One-command preset (run --list-presets to inspect)\n"
        "  --profile-file <path>     Load custom JSON inference profile\n"
        "  --list-presets            List all built-in + profiles/*.json presets and exit\n"
        "  --model <dir>             Checkpoint directory (auto-detects NemoChonk/Qwen4/DSV4.1; alias --model-dir)\n"
        "  --opt-dir <dir>           Optional HSACO/prepack dir (DSV4.1)\n"
        "  --tp <1|2|4|8>            Tensor-parallel degree (default: 2)\n"
        "  --pp <1|2|4|8>            Pipeline-parallel stages (default: 1; hybrid PP x TP <= 8)\n"
        "  --ep <1|2|4|8>            Zero-All-to-All Expert Parallelism (1=off or == --tp)\n"
        "  --devices <csv>           GPU device IDs (default: 0..pp*tp-1)\n"
        "  --spec-k <0..10>          Speculative draft depth (alias: --mtp-k; -1=auto)\n"
        "  --sliding-k / --no-sliding-k Enable or disable adaptive Sliding-K speculative depth\n"
        "  --ngram-spec / --no-ngram-spec Enable or disable prompt-lookup N-gram drafter\n"
        "  --ngram-k <0..10>         Max N-gram speculative lookahead (default: 5)\n"
        "  --batch <B>               Batch size (default: 1)\n"
        "  --max-batch <N>           Engine max batch capacity (default: 16)\n"
        "  --max-tokens <N>          Max new tokens to generate (default: 128)\n"
        "  --max-seq-len <N>         Max context length (default: 8192)\n"
        "  --kv-pool-tokens <N>      Explicit KV pool tokens (default: 0 = auto)\n"
        "  --prefill-chunk <N>       Chunked prefill chunk size (default: 4096)\n"
        "  --prefix-cache-slots <N>  Radix prefix cache slots (default: 64, 0 = disable)\n"
        "  --cpu-offload-gib <G>     Optional /dev/shm ARC offload GiB (default: 0)\n"
        "  --burst <N>               HIPGraph multi-step burst length (default: 16)\n"
        "  --hipgraph / --no-hipgraph Enable or disable HIPGraph capture\n"
        "  --dual-stream             Enable dual-stream overlap (default: off)\n"
        "  --no-dual-stream          Disable dual-stream overlap\n"
        "  --track-a-cumask          Enable Track-A-v2 CU-masked decode streams\n"
        "  --track-a-main-cus <N>    Track-A main decode stream CU count (default: 96)\n"
        "  --no-spec                 Skip loading MTP/DSpark weights (alias: --no-mtp)\n"
        "  --kv-bf16 / --kv-quant    Use BF16 or FP8/NVFP4 KV cache\n"
        "  --idx-bf16                Use BF16 indexer cache instead of FP8\n"
        "  --no-short-bypass         Disable short-context dense bypass (aliases: --no-dsa-bypass, --no-qsa-bypass)\n"
        "  --no-mxfp8-decode         Disable MXFP8 decode GEMM & draft-only lm_head\n"
        "  --quant-lm-head-mxfp8     Opt-in online BF16->MXFP8 lm_head quantization (50%% VRAM, ~2x speed)\n"
        "  --quant-lm-head <mxfp8|bf16> Select lm_head quantization mode (default: bf16)\n"
        "  --no-ple / --no-ple-host  Disable or GPU-place Qwen4 PLE table\n"
        "  --no-engram / --no-hsaco  Disable DSV4.1 Engram / HSACO fast path\n"
        "  --no-stop-eos             Ignore EOS stop tokens (alias: --no-eos)\n"
        "  --profile                 Enable per-stage GPU timing breakdown\n"
        "  --verbose                 Verbose diagnostics\n"
        "  --prompt <text>           Text prompt (auto-tokenized)\n"
        "  --prompt-ids <csv>        Exact comma-separated token IDs\n"
        "  --chat                    Wrap --prompt in family chat template\n"
        "  --reasoning-effort <lvl>  Reasoning effort for --chat\n"
        "  --image <path|data-uri>   Optional multimodal image input\n"
        "  --dump-layers <dir>       Dump intermediate layer tensors to <dir>\n"
        "  --verify-oracle <dir>     Verify bit-exact greedy parity against <dir>/full_model_bin/\n"
        "  --sweep                   Zero-reload benchmark sweep (K x B=1..32)\n"
        "  --prefill-lens <csv>      Measure prefill tok/s at exact lengths (e.g. 4096,16384)\n"
        "  --concurrent-batch <csv>  True wave-pipelined continuous-batching benchmark via scheduler\n",
        prog);
}

bool read_bin_i32(const std::string& path, std::vector<int32_t>& out) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) return false;
    const std::streamsize sz = ifs.tellg();
    if (sz <= 0 || (sz % 4) != 0) return false;
    out.resize(static_cast<size_t>(sz / 4));
    ifs.seekg(0, std::ios::beg);
    return static_cast<bool>(ifs.read(reinterpret_cast<char*>(out.data()), sz));
}

void apply_preset_to_bench_opts(const sybila::PresetConfig& p, CliOpts& o) {
    if (p.model_dir)             o.model_dir             = *p.model_dir;
    if (p.opt_dir)               o.opt_dir               = *p.opt_dir;
    if (p.kernel_backend)        o.kernel_backend        = *p.kernel_backend;
    if (p.tp_size)               o.tp_size               = *p.tp_size;
    if (p.pp_size)               o.pp_size               = *p.pp_size;
    if (p.dp_size)               o.dp_size               = *p.dp_size;
    if (p.ep_size)               o.ep_size               = *p.ep_size;
    if (p.devices)               o.devices               = *p.devices;
    if (p.spec_k)                o.spec_k                = *p.spec_k;
    if (p.max_batch_size)        o.max_batch_cap         = std::max(1, *p.max_batch_size);
    if (p.max_seq_len)           o.max_seq_len           = std::max(64, *p.max_seq_len);
    if (p.kv_pool_tokens)        o.kv_pool_tokens        = std::max(0, *p.kv_pool_tokens);
    if (p.prefill_chunk_size)    o.prefill_chunk_size    = std::max(64, *p.prefill_chunk_size);
    if (p.prefix_cache_slots)    o.prefix_cache_slots    = std::max(0, *p.prefix_cache_slots);
    if (p.cpu_offload_gib)       o.cpu_offload_bytes     = static_cast<uint64_t>(std::max(0.0, *p.cpu_offload_gib) * 1024.0 * 1024.0 * 1024.0);
    if (p.burst_steps)           o.burst_steps           = std::max(1, *p.burst_steps);
    if (p.enable_hipgraph)       o.enable_hipgraph       = *p.enable_hipgraph;
    if (p.enable_dual_stream)    o.enable_dual_stream    = *p.enable_dual_stream;
    if (p.enable_track_a_cumask) o.enable_track_a_cumask = *p.enable_track_a_cumask;
    if (p.track_a_main_cus)      o.track_a_main_cus      = *p.track_a_main_cus;
    if (p.load_spec)             o.load_spec             = *p.load_spec;
    if (p.load_ple)              o.load_ple              = *p.load_ple;
    if (p.ple_on_host)           o.ple_on_host           = *p.ple_on_host;
    if (p.load_engram)           o.load_engram           = *p.load_engram;
    if (p.enable_hsaco)          o.enable_hsaco          = *p.enable_hsaco;
    if (p.kv_quant)              o.kv_quant              = *p.kv_quant;
    if (p.idx_fp8)               o.idx_fp8               = *p.idx_fp8;
    if (p.enable_short_bypass)   o.enable_short_bypass   = *p.enable_short_bypass;
    if (p.use_mxfp8_decode)      o.use_mxfp8_decode      = *p.use_mxfp8_decode;
    if (p.quant_lm_head_mxfp8)   o.quant_lm_head_mxfp8   = *p.quant_lm_head_mxfp8;
    if (p.verbose)               o.verbose               = *p.verbose;
}

bool parse_args(int argc, char** argv, CliOpts& o, int visible_dev_count, size_t vram_bytes_per_gpu = 0) {
    // Pass 1: --help, --list-presets, --preset, --profile-file, --model
    std::string preset_name, profile_file, cli_model_dir;
    for (int i = 1; i < argc; ++i) {
        std::string a(argv[i]);
        auto peek = [&](const char* flag) -> const char* {
            if (i + 1 >= argc) { std::fprintf(stderr, "Missing value for %s\n", flag); return nullptr; }
            return argv[++i];
        };
        if (a == "-h" || a == "--help") { print_usage(argv[0]); std::exit(0); }
        if (a == "--list-presets") {
            auto dirs = sybila::default_profile_search_dirs(argv[0]);
            std::printf("%s", sybila::format_presets_table(sybila::list_all_presets(dirs)).c_str());
            std::exit(0);
        }
        if (a == "--preset") { auto* v = peek("--preset"); if (!v) return false; preset_name = v; }
        else if (a == "--profile-file") { auto* v = peek("--profile-file"); if (!v) return false; profile_file = v; }
        else if (a == "--model" || a == "--model-dir") { auto* v = peek(a.c_str()); if (!v) return false; cli_model_dir = v; }
    }

    // Layer 2: Resolve & apply preset / profile-file (strictly before explicit CLI overrides!)
    const auto dirs = sybila::default_profile_search_dirs(argv[0]);
    sybila::PresetConfig active_preset;
    bool has_preset = false;
    std::string perr;
    if (!preset_name.empty()) {
        if (!sybila::resolve_preset(preset_name, active_preset, &perr, dirs)) {
            std::fprintf(stderr, "[sybila_bench] ERROR: %s\n", perr.c_str());
            return false;
        }
        has_preset = true;
    }
    if (!profile_file.empty()) {
        sybila::PresetConfig fp;
        if (!sybila::load_preset_file(profile_file, fp, &perr, dirs)) {
            std::fprintf(stderr, "[sybila_bench] ERROR: %s\n", perr.c_str());
            return false;
        }
        if (has_preset) sybila::merge_preset_overlay(active_preset, fp);
        else active_preset = std::move(fp);
        has_preset = true;
    }
    if (has_preset) {
        const std::string probe_model = !cli_model_dir.empty()
            ? cli_model_dir
            : (active_preset.model_dir ? *active_preset.model_dir : std::string{});
        if (active_preset.is_adaptive_mode && !probe_model.empty()) {
            sybila::ModelManifest tmp_m;
            if (sybila::ModelManifest::detect_and_load(probe_model, tmp_m, nullptr)) {
                sybila::adapt_preset_for_family(active_preset, tmp_m.family, visible_dev_count, vram_bytes_per_gpu);
            }
        }
        apply_preset_to_bench_opts(active_preset, o);
        o.preset_name  = !preset_name.empty() ? preset_name : active_preset.name;
        o.profile_file = profile_file;
    }

    // Layer 3: Replay ALL explicit CLI flags ON TOP of preset!
    bool cli_devices_explicit = false;
    for (int i = 1; i < argc; ++i) {
        std::string a(argv[i]);
        auto need = [&](const char* flag) -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Missing value for %s\n", flag);
                return nullptr;
            }
            return argv[++i];
        };
        if (a == "--preset" || a == "--profile-file") { if (!need(a.c_str())) return false; }
        else if (a == "--model" || a == "--model-dir") { auto* v = need(a.c_str()); if (!v) return false; o.model_dir = v; }
        else if (a == "--opt-dir") { auto* v = need("--opt-dir"); if (!v) return false; o.opt_dir = v; }
        else if (a == "--kernel-backend") { auto* v = need("--kernel-backend"); if (!v) return false; o.kernel_backend = v; }
        else if (a == "--tp") { auto* v = need("--tp"); if (!v) return false; o.tp_size = std::atoi(v); }
        else if (a == "--pp") { auto* v = need("--pp"); if (!v) return false; o.pp_size = std::atoi(v); }
        else if (a == "--dp") { auto* v = need("--dp"); if (!v) return false; o.dp_size = std::atoi(v); }
        else if (a == "--ep") { auto* v = need("--ep"); if (!v) return false; o.ep_size = std::atoi(v); }
        else if (a == "--devices") { auto* v = need("--devices"); if (!v) return false; o.devices = parse_csv_ints(v); cli_devices_explicit = true; }
        else if (a == "--spec-k" || a == "--mtp-k") { auto* v = need(a.c_str()); if (!v) return false; o.spec_k = std::atoi(v); }
        else if (a == "--sliding-k") { o.enable_sliding_k = true; }
        else if (a == "--no-sliding-k") { o.enable_sliding_k = false; }
        else if (a == "--ngram-spec") { o.enable_ngram_spec = true; }
        else if (a == "--no-ngram-spec") { o.enable_ngram_spec = false; }
        else if (a == "--ngram-k") {
            auto* v = need("--ngram-k"); if (!v) return false;
            char* ep = nullptr;
            const long nk = std::strtol(v, &ep, 10);
            if (ep == v || *ep != '\0' || nk < 0 || nk > sybila::kMaxSpecK) {
                std::fprintf(stderr, "ERROR: --ngram-k must be an integer in [0, 10]\n");
                return false;
            }
            o.ngram_spec_k = static_cast<int>(nk);
        }
        else if (a == "--batch") { auto* v = need("--batch"); if (!v) return false; o.batch_size = std::max(1, std::atoi(v)); }
        else if (a == "--max-batch" || a == "--max-batch-size") { auto* v = need(a.c_str()); if (!v) return false; o.max_batch_cap = std::max(1, std::atoi(v)); }
        else if (a == "--max-tokens") { auto* v = need("--max-tokens"); if (!v) return false; o.max_tokens = std::max(1, std::atoi(v)); }
        else if (a == "--max-seq-len") { auto* v = need("--max-seq-len"); if (!v) return false; o.max_seq_len = std::max(64, std::atoi(v)); }
        else if (a == "--kv-pool-tokens") { auto* v = need("--kv-pool-tokens"); if (!v) return false; o.kv_pool_tokens = std::max(0, std::atoi(v)); }
        else if (a == "--prefill-chunk" || a == "--prefill-chunk-size") { auto* v = need(a.c_str()); if (!v) return false; o.prefill_chunk_size = std::max(64, std::atoi(v)); }
        else if (a == "--prefix-cache-slots") { auto* v = need("--prefix-cache-slots"); if (!v) return false; o.prefix_cache_slots = std::max(0, std::atoi(v)); }
        else if (a == "--cpu-offload-gib") { auto* v = need("--cpu-offload-gib"); if (!v) return false; double g = std::max(0.0, std::atof(v)); o.cpu_offload_bytes = static_cast<uint64_t>(g * 1024.0 * 1024.0 * 1024.0); }
        else if (a == "--burst") { auto* v = need("--burst"); if (!v) return false; o.burst_steps = std::max(1, std::atoi(v)); o.burst_explicit = true; }
        else if (a == "--hipgraph") { o.enable_hipgraph = true; }
        else if (a == "--no-hipgraph") { o.enable_hipgraph = false; }
        else if (a == "--dual-stream") { o.enable_dual_stream = true; }
        else if (a == "--no-dual-stream") { o.enable_dual_stream = false; }
        else if (a == "--track-a-cumask") { o.enable_track_a_cumask = true; }
        else if (a == "--track-a-main-cus") { auto* v = need("--track-a-main-cus"); if (!v) return false; o.track_a_main_cus = std::atoi(v); }
        else if (a == "--no-spec" || a == "--no-mtp") { o.load_spec = false; o.spec_k = 0; }
        else if (a == "--kv-bf16") { o.kv_quant = false; }
        else if (a == "--kv-quant" || a == "--kv-nvfp4" || a == "--kv-fp8") { o.kv_quant = true; }
        else if (a == "--idx-bf16") { o.idx_fp8 = false; }
        else if (a == "--no-short-bypass" || a == "--no-dsa-bypass" || a == "--no-qsa-bypass") { o.enable_short_bypass = false; }
        else if (a == "--no-mxfp8-decode") { o.use_mxfp8_decode = false; }
        else if (a == "--quant-lm-head-mxfp8") { o.quant_lm_head_mxfp8 = true; }
        else if (a == "--no-quant-lm-head-mxfp8") { o.quant_lm_head_mxfp8 = false; }
        else if (a == "--quant-lm-head") {
            auto* v = need("--quant-lm-head"); if (!v) return false;
            const std::string ql = sybila::server::to_lower_ascii(v);
            if (ql == "mxfp8") o.quant_lm_head_mxfp8 = true;
            else if (ql == "bf16") o.quant_lm_head_mxfp8 = false;
            else {
                std::fprintf(stderr, "ERROR: --quant-lm-head must be 'mxfp8' or 'bf16'\n");
                return false;
            }
        }
        else if (a == "--no-ple") { o.load_ple = false; }
        else if (a == "--no-ple-host") { o.ple_on_host = false; }
        else if (a == "--ple-host") { o.ple_on_host = true; }
        else if (a == "--no-engram") { o.load_engram = false; }
        else if (a == "--no-hsaco") { o.enable_hsaco = false; }
        else if (a == "--no-stop-eos" || a == "--no-eos") { o.stop_on_eos = false; }
        else if (a == "--profile") { o.profile_stages = true; }
        else if (a == "--verbose") { o.verbose = true; }
        else if (a == "--chat") { o.chat_wrap = true; }
        else if (a == "--reasoning-effort") { auto* v = need("--reasoning-effort"); if (!v) return false; o.reasoning_effort = v; }
        else if (a == "--prompt") { auto* v = need("--prompt"); if (!v) return false; o.prompt_text = v; }
        else if (a == "--prompt-ids") {
            auto* v = need("--prompt-ids"); if (!v) return false;
            auto ints = parse_csv_ints(v);
            o.prompt_ids.assign(ints.begin(), ints.end());
        }
        else if (a == "--image") { auto* v = need("--image"); if (!v) return false; o.image_path = v; }
        else if (a == "--dump-layers") { auto* v = need("--dump-layers"); if (!v) return false; o.dump_layers_dir = v; }
        else if (a == "--verify-oracle") { auto* v = need("--verify-oracle"); if (!v) return false; o.verify_oracle_dir = v; }
        else if (a == "--sweep" || a == "--sweep-all") { o.run_sweep = true; }
        else if (a == "--prefill-lens") { auto* v = need("--prefill-lens"); if (!v) return false; o.prefill_lens = parse_csv_ints(v); }
        else if (a == "--concurrent-batch") { auto* v = need("--concurrent-batch"); if (!v) return false; o.concurrent_batches = parse_csv_ints(v); }
        else {
            std::fprintf(stderr, "Unknown option: %s\n", a.c_str());
            return false;
        }
    }
    if (o.model_dir.empty()) {
        std::fprintf(stderr, "ERROR: --model <dir> (or a rack --preset <name>) is required\n");
        return false;
    }
    std::string topo_err;
    if (!sybila::validate_parallel_topology(o.dp_size, o.tp_size, o.ep_size, o.pp_size, &topo_err, /*cli_names=*/true)) {
        std::fprintf(stderr, "ERROR: %s\n", topo_err.c_str());
        return false;
    }
    const int total_ranks = (o.dp_size > 1) ? (o.dp_size * o.tp_size) : (o.pp_size * o.tp_size);
    if (!cli_devices_explicit && !o.devices.empty() && visible_dev_count > 0 && visible_dev_count >= total_ranks) {
        bool out_of_range = false;
        for (int d : o.devices) {
            if (d < 0 || d >= visible_dev_count) { out_of_range = true; break; }
        }
        if (out_of_range) {
            o.devices.resize(static_cast<size_t>(total_ranks));
            for (int r = 0; r < total_ranks; ++r) o.devices[static_cast<size_t>(r)] = r;
        }
    }
    if ((!o.enable_hipgraph || o.profile_stages) && !o.burst_explicit) o.burst_steps = 1;
    if (!o.load_spec) o.spec_k = 0;
    return true;
}

void print_result(const char* label, const sybila::GenerateResult& res,
                  const sybila::ITokenizer* tok, bool show_text, bool show_profile) {
    std::printf("[%s] B=%zu ttft=%.2fms decode=%.2fms step=%.2fms "
                "agg=%.1f tok/s user=%.1f tok/s accept=%.2f steps=%d toks=%d pc_hit=%d arc_hit=%d\n",
                label, res.output_tokens.size(), res.ttft_ms, res.decode_ms, res.step_ms,
                res.decode_tok_s, res.per_user_tok_s, res.mean_accept,
                res.total_steps, res.total_tokens, res.prefix_cache_hit_tokens, res.cpu_arc_hit_tokens);
    if (show_profile) {
        if (res.profile.steps > 0) {
            const double s = static_cast<double>(res.profile.steps);
            std::printf("  [profile/step] total=%.2fms embed=%.2f rec=%.2f attn=%.2f "
                        "dense=%.2f moe=%.2f comm_res=%.2f lm=%.2f spec=%.2f (n=%d)\n",
                        res.profile.total_ms / s, res.profile.embed_ms / s,
                        res.profile.recurrent_ms / s, res.profile.attn_ms / s,
                        res.profile.dense_ffn_ms / s, res.profile.moe_ms / s,
                        res.profile.comm_res_ms / s, res.profile.lm_head_ms / s,
                        res.profile.spec_ms / s, res.profile.steps);
        } else {
            std::printf("  [profile/step] step=%.2fms ttft=%.2fms decode=%.2fms steps=%d "
                        "(per-stage arch timers: 0 samples recorded)\n",
                        res.step_ms, res.ttft_ms, res.decode_ms, res.total_steps);
        }
    }
    if (show_text && !res.output_tokens.empty()) {
        const auto& t0 = res.output_tokens[0];
        std::printf("  tokens[0] (%zu):", t0.size());
        for (size_t i = 0; i < std::min<size_t>(t0.size(), 16); ++i) {
            std::printf(" %d", t0[i]);
        }
        std::printf("\n");
        if (tok && tok->is_loaded()) {
            const std::string txt = tok->decode(t0, false);
            std::printf("  text[0]: %s\n", txt.c_str());
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    int dev_cnt = 0;
    (void)hipGetDeviceCount(&dev_cnt);
    size_t vram_per_gpu = 0;
    if (dev_cnt > 0) {
        hipDeviceProp_t prop{};
        if (hipGetDeviceProperties(&prop, 0) == hipSuccess) {
            vram_per_gpu = prop.totalGlobalMem;
        }
    }

    CliOpts opt;
    if (!parse_args(argc, argv, opt, dev_cnt, vram_per_gpu)) return 1;

    sybila::ModelManifest manifest;
    std::string err;
    if (!sybila::ModelManifest::detect_and_load(opt.model_dir, manifest, &err)) {
        std::fprintf(stderr, "[sybila_bench] ERROR: ModelManifest failed: %s\n", err.c_str());
        return 1;
    }
    std::fprintf(stderr, "[sybila_bench] preset=%s family=%s tokenizer=%s vocab=%d hidden=%d layers=%d PP=%d TP=%d EP=%d sliding_k=%d ngram=%d\n",
                 opt.preset_name.empty() ? "custom" : opt.preset_name.c_str(),
                 sybila::model_family_name(manifest.family),
                 sybila::tokenizer_kind_name(manifest.tokenizer_kind),
                 manifest.vocab_size, manifest.hidden_size, manifest.num_layers,
                 opt.pp_size, opt.tp_size, opt.ep_size,
                 opt.enable_sliding_k ? 1 : 0, opt.enable_ngram_spec ? 1 : 0);

    auto tok = sybila::ITokenizer::load_from_dir(opt.model_dir, &err);
    if (!tok || !tok->is_loaded()) {
        std::fprintf(stderr, "[sybila_bench] WARNING: Tokenizer load failed (%s)\n", err.c_str());
    }

    sybila::EngineConfig cfg;
    cfg.model_dir      = opt.model_dir;
    cfg.opt_dir        = opt.opt_dir;
    cfg.kernel_backend = opt.kernel_backend;
    cfg.tp_size        = opt.tp_size;
    cfg.pp_size        = opt.pp_size;
    cfg.dp_size        = opt.dp_size;
    cfg.ep_size        = opt.ep_size;
    const int total_ranks = cfg.total_ranks();
    if (!select_safe_default_devices(total_ranks, dev_cnt, opt.devices, cfg.device_ids, &err)) {
        std::fprintf(stderr, "[sybila_bench] ERROR: %s\n", err.c_str());
        return 1;
    }
    cfg.max_batch_size        = std::max(opt.max_batch_cap, opt.batch_size);
    cfg.max_seq_len           = opt.max_seq_len;
    cfg.kv_pool_tokens        = opt.kv_pool_tokens;
    cfg.prefill_chunk_size    = opt.prefill_chunk_size;
    cfg.max_batched_tokens    = std::max(opt.prefill_chunk_size, cfg.max_batch_size * (sybila::kMaxSpecK + 1));
    cfg.prefix_cache_slots    = opt.prefix_cache_slots;
    cfg.cpu_offload_bytes     = opt.cpu_offload_bytes;
    cfg.spec_k                = opt.spec_k;
    cfg.load_spec             = opt.load_spec;
    cfg.load_ple              = opt.load_ple;
    cfg.ple_on_host           = opt.ple_on_host;
    cfg.load_engram           = opt.load_engram;
    cfg.load_vision           = false;
    cfg.kv_quant              = opt.kv_quant;
    cfg.idx_fp8               = opt.idx_fp8;
    cfg.use_mxfp8_decode      = opt.use_mxfp8_decode;
    cfg.quant_lm_head_mxfp8   = opt.quant_lm_head_mxfp8;
    cfg.enable_short_bypass   = opt.enable_short_bypass;
    cfg.enable_hipgraph       = opt.enable_hipgraph && !opt.profile_stages;
    cfg.enable_dual_stream    = opt.enable_dual_stream;
    cfg.enable_track_a_cumask = opt.enable_track_a_cumask;
    cfg.track_a_main_cus      = opt.track_a_main_cus;
    cfg.enable_hsaco          = opt.enable_hsaco;
    cfg.enable_sliding_k      = opt.enable_sliding_k;
    cfg.enable_ngram_spec     = opt.enable_ngram_spec;
    cfg.ngram_spec_k          = opt.ngram_spec_k;
    cfg.profile_stages        = opt.profile_stages;
    cfg.burst_steps           = opt.burst_steps;

    sybila::VisionFrontend vision;
    if (!opt.image_path.empty()) {
        if (!vision.init(manifest, cfg.device_ids[0], 0)) {
            std::fprintf(stderr, "[sybila_bench] ERROR: VisionFrontend::init failed\n");
            return 1;
        }
    }

    sybila::SybilaEngine engine;
    if (!engine.init(cfg)) {
        std::fprintf(stderr, "[sybila_bench] ERROR: SybilaEngine::init failed!\n");
        vision.shutdown();
        return 1;
    }
    {
        const auto m = engine.metrics();
        const uint64_t cap_toks = m.kv_blocks_total * static_cast<uint64_t>(sybila::kKvBlockSize);
        std::printf("[kv_pool] blocks=%llu capacity_toks=%llu (%.2fM) PP=%d TP=%d EP=%d engram=%d spec=%d\n",
                    static_cast<unsigned long long>(m.kv_blocks_total),
                    static_cast<unsigned long long>(cap_toks),
                    static_cast<double>(cap_toks) / 1.0e6,
                    cfg.pp_size, cfg.tp_size, cfg.ep_size, cfg.load_engram ? 1 : 0, cfg.load_spec ? 1 : 0);
    }

    if (!opt.dump_layers_dir.empty()) {
        engine.gpu_ctx().dump_cfg.enabled  = true;
        engine.gpu_ctx().dump_cfg.dump_dir = opt.dump_layers_dir;
        engine.gpu_ctx().dump_cfg.step_idx = 0;
    }

    if (!opt.verify_oracle_dir.empty()) {
        std::vector<int32_t> o_prompt, o_gen;
        const std::string fdir = opt.verify_oracle_dir + "/full_model_bin";
        if (!read_bin_i32(fdir + "/prompt_ids.bin", o_prompt) ||
            !read_bin_i32(fdir + "/gen_tokens.bin", o_gen)) {
            std::fprintf(stderr, "[sybila_bench] ERROR: Failed reading oracle bins from %s\n", fdir.c_str());
            engine.shutdown();
            vision.shutdown();
            return 1;
        }
        engine.clear_prefix_cache();
        auto res = engine.generate_one(o_prompt, static_cast<int>(o_gen.size()), /*stop_on_eos=*/false);
        print_result("oracle_verify", res, tok.get(), true, opt.profile_stages);
        int matches = 0;
        const auto& got = res.output_tokens.empty() ? std::vector<int32_t>{} : res.output_tokens[0];
        for (size_t i = 0; i < o_gen.size() && i < got.size(); ++i) {
            if (got[i] == o_gen[i]) ++matches;
            else std::printf("  [MISMATCH] step %zu: got=%d expected=%d\n", i, got[i], o_gen[i]);
        }
        std::printf("=== ORACLE PARITY: %d / %zu EXACT TOKENS ===\n", matches, o_gen.size());
        engine.shutdown();
        vision.shutdown();
        return (matches == static_cast<int>(o_gen.size())) ? 0 : 2;
    }

    std::vector<int32_t> prompt = opt.prompt_ids;
    sybila::MultimodalInput mm;
    if (prompt.empty()) {
        if (tok && tok->is_loaded() && (opt.chat_wrap || !opt.image_path.empty())) {
            auto codec = sybila::proto::IChatToolCodec::create(manifest.family);
            std::string msgs_json;
            if (!opt.image_path.empty()) {
                msgs_json = "[{\"role\":\"user\",\"content\":["
                            "{\"type\":\"image_url\",\"image_url\":{\"url\":" +
                            sybila::proto::json_quote(opt.image_path) + "}},"
                            "{\"type\":\"text\",\"text\":" +
                            sybila::proto::json_quote(opt.prompt_text) + "}]}]";
            } else {
                msgs_json = "[{\"role\":\"user\",\"content\":" +
                            sybila::proto::json_quote(opt.prompt_text) + "}]";
            }
            sybila::json::JsonValue msgs;
            if (!sybila::json::parse(msgs_json.data(), msgs_json.size(), msgs, &err)) {
                std::fprintf(stderr, "[sybila_bench] ERROR: chat JSON build failed: %s\n", err.c_str());
                engine.shutdown();
                vision.shutdown();
                return 1;
            }

            sybila::proto::ChatRenderOptions ropts;
            ropts.reasoning_effort = opt.reasoning_effort;
            auto rendered = codec->render_conversation(msgs, *tok, ropts);
            if (!rendered.ok) {
                std::fprintf(stderr, "[sybila_bench] ERROR: chat render failed: %s\n", rendered.error.c_str());
                engine.shutdown();
                vision.shutdown();
                return 1;
            }
            if (!rendered.image_urls.empty()) {
                if (!vision.prepare_multimodal_prompt(
                        rendered.unexpanded_tokens, rendered.image_urls,
                        prompt, mm, &err, /*allow_local_files=*/true)) {
                    std::fprintf(stderr, "[sybila_bench] ERROR: multimodal prep failed: %s\n", err.c_str());
                    engine.shutdown();
                    vision.shutdown();
                    return 1;
                }
            } else {
                prompt = std::move(rendered.unexpanded_tokens);
            }
        } else if (tok && tok->is_loaded()) {
            const bool add_bos = (manifest.family != sybila::ModelFamily::kQwen4);
            prompt = tok->encode(opt.prompt_text, add_bos, /*add_eos=*/false);
        } else {
            prompt = {1, 2884, 17973, 83009, 4444, 1058, 2105, 1041, 5130, 2105};
        }
    }

    bool ran_special = false;

    if (!opt.prefill_lens.empty()) {
        ran_special = true;
        const int saved_k = engine.config().spec_k;
        engine.set_spec_k(0);
        for (int L : opt.prefill_lens) {
            if (L <= 0 || L >= cfg.max_seq_len) continue;
            std::vector<int32_t> lp;
            lp.reserve(static_cast<size_t>(L));
            while (static_cast<int>(lp.size()) < L) {
                for (int32_t id : prompt) {
                    lp.push_back(id);
                    if (static_cast<int>(lp.size()) >= L) break;
                }
            }
            engine.clear_prefix_cache();
            (void)engine.generate_one(lp, 1, /*stop_on_eos=*/false);
            engine.clear_prefix_cache();
            auto res = engine.generate_one(lp, 1, /*stop_on_eos=*/false);
            const double pf_tps = (res.ttft_ms > 0.0) ? (static_cast<double>(L) * 1000.0 / res.ttft_ms) : 0.0;
            std::printf("[prefill_L%d] len=%d ttft=%.2fms prefill=%.1f tok/s\n",
                        L, L, res.ttft_ms, pf_tps);
        }
        engine.set_spec_k(saved_k);
    }

    if (opt.run_sweep) {
        ran_special = true;
        std::vector<int> ks;
        if (!opt.load_spec) {
            ks = {0};
        } else if (manifest.family == sybila::ModelFamily::kDsv41) {
            ks = {0, 4, 7};
        } else if (manifest.family == sybila::ModelFamily::kQwen4) {
            ks = {0, 2};
        } else {
            ks = {0, 3};
        }
        std::vector<int> bs = {1, 2, 4, 8, 16, 32};
        for (int k : ks) {
            engine.set_spec_k(k);
            for (int b : bs) {
                if (b > cfg.max_batch_size) continue;
                std::vector<std::vector<int32_t>> batch(static_cast<size_t>(b), prompt);
                engine.clear_prefix_cache();
                (void)engine.generate_batch(batch, std::min(opt.max_tokens, 32), opt.stop_on_eos);
                engine.clear_prefix_cache();
                auto res = engine.generate_batch(batch, opt.max_tokens, opt.stop_on_eos);
                char lbl[64];
                std::snprintf(lbl, sizeof(lbl), "sweep_K%d_B%d", k, b);
                print_result(lbl, res, tok.get(), (b == 1), opt.profile_stages);
            }
        }
    }

    if (!opt.concurrent_batches.empty()) {
        ran_special = true;
        engine.start_scheduler();
        std::vector<int> ks;
        if (!opt.load_spec) {
            ks = {0};
        } else if (opt.spec_k >= 0) {
            ks = {opt.spec_k};
        } else if (manifest.family == sybila::ModelFamily::kDsv41) {
            ks = {0, 4};
        } else {
            ks = {0, engine.config().spec_k};
        }
        for (int k : ks) {
            engine.set_spec_k(k);
            for (int b : opt.concurrent_batches) {
                if (b <= 0 || b > cfg.max_batch_size) continue;
                auto run_wave = [&](int gen_toks, double& out_e2e_ms, double& out_dec_ms,
                                    double& out_mean_ttft, int& out_total_toks, int& out_total_steps,
                                    std::vector<int32_t>& sample0) {
                    engine.clear_prefix_cache();
                    std::vector<sybila::GenerateResult> results(static_cast<size_t>(b));
                    std::vector<std::thread> threads;
                    threads.reserve(static_cast<size_t>(b));
                    std::atomic<int> ready{0};
                    std::atomic<bool> go{false};
                    for (int i = 0; i < b; ++i) {
                        threads.emplace_back([&, i]() {
                            sybila::AsyncRequest req;
                            req.prompt = prompt;
                            // Vary tail token per concurrent agent so each has an independent session
                            if (!req.prompt.empty() && i > 0) {
                                req.prompt.push_back(static_cast<int32_t>(100 + (i % 50)));
                            }
                            req.max_new_tokens = gen_toks;
                            req.stop_on_eos    = opt.stop_on_eos;
                            ready.fetch_add(1, std::memory_order_release);
                            while (!go.load(std::memory_order_acquire)) std::this_thread::yield();
                            results[static_cast<size_t>(i)] = engine.submit_and_wait(std::move(req));
                        });
                    }
                    while (ready.load(std::memory_order_acquire) < b) std::this_thread::yield();
                    const auto tw0 = std::chrono::steady_clock::now();
                    go.store(true, std::memory_order_release);
                    for (auto& th : threads) th.join();
                    const auto tw1 = std::chrono::steady_clock::now();
                    out_e2e_ms = std::chrono::duration<double, std::milli>(tw1 - tw0).count();

                    double sum_ttft = 0.0, max_dec = 0.0;
                    out_total_toks  = 0;
                    out_total_steps = 0;
                    for (int i = 0; i < b; ++i) {
                        const auto& r = results[static_cast<size_t>(i)];
                        sum_ttft += r.ttft_ms;
                        if (r.decode_ms > max_dec) max_dec = r.decode_ms;
                        out_total_toks  += r.total_tokens;
                        out_total_steps += r.total_steps;
                    }
                    out_mean_ttft = sum_ttft / static_cast<double>(b);
                    out_dec_ms    = (max_dec > 0.0) ? max_dec : out_e2e_ms;
                    if (!results[0].output_tokens.empty()) sample0 = results[0].output_tokens[0];
                };

                double w_e2e = 0, w_dec = 0, w_ttft = 0;
                int w_toks = 0, w_steps = 0;
                std::vector<int32_t> s0;
                run_wave(std::min(opt.max_tokens, 32), w_e2e, w_dec, w_ttft, w_toks, w_steps, s0);

                double e2e_ms = 0, dec_ms = 0, mean_ttft = 0;
                int tot_toks = 0, tot_steps = 0;
                s0.clear();
                run_wave(opt.max_tokens, e2e_ms, dec_ms, mean_ttft, tot_toks, tot_steps, s0);

                const int dec_toks = std::max(0, tot_toks - b);
                const double agg_dec_tps = (dec_ms > 0.0) ? (static_cast<double>(dec_toks) * 1000.0 / dec_ms) : 0.0;
                const double agg_e2e_tps = (e2e_ms > 0.0) ? (static_cast<double>(tot_toks) * 1000.0 / e2e_ms) : 0.0;
                const double usr_dec_tps = agg_dec_tps / static_cast<double>(b);
                const double accept      = (tot_steps > 0) ? (static_cast<double>(dec_toks) / static_cast<double>(tot_steps)) : 1.0;
                std::printf("[concurrent_K%d_B%d] B=%d mean_ttft=%.2fms wall_e2e=%.2fms wall_dec=%.2fms "
                            "agg_dec=%.1f tok/s user_dec=%.1f tok/s agg_e2e=%.1f tok/s accept=%.2f toks=%d\n",
                            k, b, b, mean_ttft, e2e_ms, dec_ms,
                            agg_dec_tps, usr_dec_tps, agg_e2e_tps, accept, tot_toks);
                if (b == 1 && tok && tok->is_loaded() && !s0.empty()) {
                    std::printf("  text[0]: %s\n", tok->decode(s0, false).c_str());
                }
            }
        }
        engine.stop_scheduler();
    }

    if (ran_special) {
        engine.shutdown();
        vision.shutdown();
        return 0;
    }

    if (!mm.empty()) {
        auto res = engine.generate_one(prompt, opt.max_tokens, opt.stop_on_eos, nullptr, &mm);
        print_result("run_mm", res, tok.get(), true, opt.profile_stages);
    } else {
        std::vector<std::vector<int32_t>> batch(static_cast<size_t>(opt.batch_size), prompt);
        auto res = engine.generate_batch(batch, opt.max_tokens, opt.stop_on_eos);
        print_result("run", res, tok.get(), true, opt.profile_stages);
    }

    engine.shutdown();
    vision.shutdown();
    return 0;
}
