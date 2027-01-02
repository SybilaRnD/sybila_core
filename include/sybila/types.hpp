#pragma once

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace sybila {

namespace grammar {
class CompiledGrammar;
class VocabIndex;
} // namespace grammar

// ============================================================================
// Core Unified Constants & Model Taxonomy (Zero HIP Dependency!)
// ============================================================================

constexpr int kMaxTp            = 8;
constexpr int kMaxBatchSize     = 64;
constexpr int kMaxSpecK         = 10;              // covers NemoChonk (K<=6), Qwen4 (K<=7), DSV4.1 (K<=10)
constexpr int kStatePoolSlots   = kMaxSpecK + 2;   // 12 zero-copy recurrent state slots per request
constexpr int kKvBlockSize      = 64;              // unified paged KV block size (tokens)
constexpr int kRingDepth        = 64;              // host-pinned burst ring depth (kRingMaxToks=64)
constexpr int kRingMaxToks      = 64;              // burst ring max steps/tokens horizon
constexpr int kRingMinRows      = 512;             // minimum scratch rows for ring/decode arenas
constexpr size_t kIndexerScratchBytes = 32ULL * 1024ULL * 1024ULL; // 32 MiB unified indexer scratch

// Dynamic PCI BDF -> NUMA node lookup (/sys/bus/pci/devices/<bdf>/numa_node).
// Returns NUMA node >= 0 when available on Linux, or -1 if unavailable/unknown.
// Zero hardcoded cluster/rack NUMA tables!
inline int query_pci_numa_node(const char* pci_bdf) noexcept {
#ifdef __linux__
    if (pci_bdf == nullptr || pci_bdf[0] == '\0') return -1;
    char lower_bdf[32];
    size_t len = 0;
    for (; pci_bdf[len] != '\0' && len + 1 < sizeof(lower_bdf); ++len) {
        lower_bdf[len] = static_cast<char>(std::tolower(static_cast<unsigned char>(pci_bdf[len])));
    }
    lower_bdf[len] = '\0';
    char path[96];
    const int n = std::snprintf(path, sizeof(path), "/sys/bus/pci/devices/%s/numa_node", lower_bdf);
    if (n <= 0 || static_cast<size_t>(n) >= sizeof(path)) return -1;
    std::FILE* fp = std::fopen(path, "r");
    if (!fp) return -1;
    int node = -1;
    const int ok = std::fscanf(fp, "%d", &node);
    std::fclose(fp);
    return (ok == 1 && node >= 0) ? node : -1;
#else
    (void)pci_bdf;
    return -1;
#endif
}

inline int query_pci_numa_node(int domain, int bus, int dev, int func = 0) noexcept {
#ifdef __linux__
    if (domain < 0 || bus < 0 || dev < 0 || func < 0) return -1;
    char bdf[32];
    const int n = std::snprintf(bdf, sizeof(bdf), "%04x:%02x:%02x.%x",
                                domain & 0xFFFF, bus & 0xFF, dev & 0xFF, func & 0xF);
    if (n <= 0 || static_cast<size_t>(n) >= sizeof(bdf)) return -1;
    return query_pci_numa_node(bdf);
#else
    (void)domain;
    (void)bus;
    (void)dev;
    (void)func;
    return -1;
#endif
}

// xGMI SybilaXgmiPeers::topo_mode bitfield encoding (100% backward-compatible with 0/1/2):
//   bits [3:0]: base topology mode
//     0 = Auto (probe via KFD sysfs + HIP P2P attributes)
//     1 = Force Tree4 (asymmetric 2-OAM bridge)
//     2 = Force Butterfly / Symmetric Hypercube
//     3 = Full Mesh (all-pairs direct 1-hop xGMI -> 1-shot direct all-to-all push)
//     4 = Tree4 Hub (asymmetric TP=4: this rank is an inter-OAM hub)
//     5 = Tree4 Leaf (asymmetric TP=4: this rank is an intra-OAM leaf)
//   bit 4 (0x10): has valid 3-bit RS+AG hypercube coordinate in bits [7:5] (c2<<2 | c1<<1 | c0)
//   bit 8 (0x100): zero-copy coherent host-staged fallback (non-P2P PCIe racks, hipHostMallocCoherent)
constexpr int32_t kXgmiTopoMask         = 0x0F;
constexpr int32_t kXgmiTopoAuto         = 0;
constexpr int32_t kXgmiTopoForceTree4   = 1;
constexpr int32_t kXgmiTopoButterfly    = 2;
constexpr int32_t kXgmiTopoFullMesh     = 3;
constexpr int32_t kXgmiTopoTree4Hub     = 4;
constexpr int32_t kXgmiTopoTree4Leaf    = 5;
constexpr int32_t kXgmiTopoHasCubeCoord = 0x10;
constexpr int32_t kXgmiTopoCoordShift   = 5;
constexpr int32_t kXgmiTopoCoordMask    = 0x07;
constexpr int32_t kXgmiTopoHostStaged   = 0x100; // bit 8 (bits [7:5] are 3-bit RS+AG cube coord!)

inline constexpr int32_t xgmi_topo_base_mode(int32_t topo_mode) noexcept {
    return (topo_mode & ~kXgmiTopoHostStaged) & kXgmiTopoMask;
}

inline constexpr bool xgmi_topo_is_host_staged(int32_t topo_mode) noexcept {
    return (topo_mode & kXgmiTopoHostStaged) != 0;
}

enum class ModelFamily : uint8_t {
    kUnknown   = 0,
    kNemoChonk = 1, // Mistral Large 5 / NemoChonk-Nano-95B-A7B (3-stream WideRes, 3-HH GDP, DSA NoPE, MXFP4/8, MTP-3)
    kQwen4     = 2, // Qwen4-35B-A3B-FP8 (4-stream HC, GDN, QSA M-RoPE, 128-shard PLE, FP8 MoE, NVFP4 KV, MTP-1)
    kDsv41     = 3, // DeepSeek-V4.1-Flash (4-stream mHC, MLA-Sparse, Engram, MXFP4/8, DSpark+Markov, /dev/shm ARC)
    kGeneric   = 4, // Universal Parametric Dense & MoE Transformer (Llama 2/3/4, Qwen2/2.5/3, Mistral/Mixtral, Gemma 2/3)
};

inline const char* model_family_name(ModelFamily f) noexcept {
    switch (f) {
        case ModelFamily::kNemoChonk: return "nemochonk";
        case ModelFamily::kQwen4:     return "qwen4";
        case ModelFamily::kDsv41:     return "dsv41";
        case ModelFamily::kGeneric:   return "generic";
        default:                      return "unknown";
    }
}

enum class TokenizerKind : uint8_t {
    kUnknown  = 0,
    kTekken   = 1, // Mistral Tekken v15 (tekken.json)
    kTiktoken = 2, // Qwen4 Tiktoken (tiktoken.model)
    kHfBpe    = 3, // HuggingFace BPE (tokenizer.json)
};

inline const char* tokenizer_kind_name(TokenizerKind k) noexcept {
    switch (k) {
        case TokenizerKind::kTekken:   return "tekken";
        case TokenizerKind::kTiktoken: return "tiktoken";
        case TokenizerKind::kHfBpe:    return "hf_bpe";
        default:                       return "unknown";
    }
}

enum class ResidualKind : uint8_t {
    kStandard         = 0,
    kWideResidual3    = 1, // 3-stream Wide Residual (NemoChonk)
    kHyperConnection4 = 2, // 4-stream HC / mHC (Qwen4 & DSV4.1)
};

enum class SpecMode : uint8_t {
    kNone   = 0,
    kMtp    = 1, // Autoregressive MTP-K (NemoChonk K=3, Qwen4 K=1..5)
    kDspark = 2, // Parallel block-noise DSpark + Markov + Sliding-K (DSV4.1)
};

enum class DType : uint8_t {
    kUnknown     = 0,
    kBF16        = 1,
    kFP32        = 2,
    kFP16        = 3,
    kFP8_E4M3FN  = 4,
    kMXFP8_UE8M0 = 5,
    kMXFP4_E2M1  = 6,
    kNVFP4_E2M1  = 7,
    kU8          = 8,
    kI8          = 9,
    kI32         = 10,
    kI64         = 11,
};

inline size_t dtype_elem_bytes(DType dt) noexcept {
    switch (dt) {
        case DType::kBF16:
        case DType::kFP16:       return 2;
        case DType::kFP32:
        case DType::kI32:        return 4;
        case DType::kI64:        return 8;
        case DType::kFP8_E4M3FN:
        case DType::kMXFP8_UE8M0:
        case DType::kMXFP4_E2M1:
        case DType::kNVFP4_E2M1:
        case DType::kU8:
        case DType::kI8:         return 1;
        default:                 return 0;
    }
}

enum class FinishReason : uint8_t {
    kRunning = 0,
    kStop    = 1,
    kLength  = 2,
    kAborted = 3,
    kError   = 4,
};

// ============================================================================
// Pure-CPU IEEE-754 BF16 <-> FP32 & Collision-Free 256-bit Digest Primitives
// ============================================================================

inline uint16_t f32_to_bf16_rne_cpu(float x) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &x, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

inline float bf16_to_f32_cpu(uint16_t b) noexcept {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

using Digest256 = std::array<uint64_t, 4>;

inline constexpr Digest256 kZeroDigest256 = {0ULL, 0ULL, 0ULL, 0ULL};

inline bool is_zero_digest256(const Digest256& d) noexcept {
    return (d[0] | d[1] | d[2] | d[3]) == 0ULL;
}

inline uint64_t splitmix64(uint64_t x) noexcept {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

inline void sponge256_permute(uint64_t s[4]) noexcept {
    const uint64_t t0 = splitmix64(s[0] ^ ((s[1] << 13) | (s[1] >> 51)));
    const uint64_t t1 = splitmix64(s[1] ^ ((s[2] << 29) | (s[2] >> 35)));
    const uint64_t t2 = splitmix64(s[2] ^ ((s[3] << 43) | (s[3] >> 21)));
    const uint64_t t3 = splitmix64(s[3] ^ ((s[0] << 17) | (s[0] >> 47)));
    s[0] = t0 ^ t2;
    s[1] = t1 ^ t3;
    s[2] = t2 ^ t1;
    s[3] = t3 ^ t0;
}

inline void sponge256_absorb(uint64_t s[4], const uint8_t* data, size_t nbytes, uint64_t domain_tag) noexcept {
    s[0] ^= domain_tag;
    s[1] ^= static_cast<uint64_t>(nbytes);
    sponge256_permute(s);
    size_t i = 0;
    while (i + 32 <= nbytes) {
        uint64_t w0 = 0, w1 = 0, w2 = 0, w3 = 0;
        std::memcpy(&w0, data + i,      8);
        std::memcpy(&w1, data + i + 8,  8);
        std::memcpy(&w2, data + i + 16, 8);
        std::memcpy(&w3, data + i + 24, 8);
        s[0] = splitmix64(s[0] ^ w0);
        s[1] = splitmix64(s[1] ^ w1);
        s[2] = splitmix64(s[2] ^ w2);
        s[3] = splitmix64(s[3] ^ w3);
        const uint64_t m0 = s[0] ^ ((s[1] << 11) | (s[1] >> 53));
        const uint64_t m1 = s[1] ^ ((s[2] << 23) | (s[2] >> 41));
        const uint64_t m2 = s[2] ^ ((s[3] << 37) | (s[3] >> 27));
        const uint64_t m3 = s[3] ^ ((s[0] << 51) | (s[0] >> 13));
        s[0] = m0; s[1] = m1; s[2] = m2; s[3] = m3;
        i += 32;
    }
    if (i < nbytes) {
        uint64_t tail[4] = {0, 0, 0, 0};
        std::memcpy(tail, data + i, nbytes - i);
        s[0] ^= tail[0];
        s[1] ^= tail[1];
        s[2] ^= tail[2];
        s[3] ^= tail[3] ^ (static_cast<uint64_t>(nbytes - i) << 8) ^ domain_tag;
        sponge256_permute(s);
    }
}

inline Digest256 compute_digest_256(const uint8_t* data, size_t len, uint64_t domain_salt = 0) noexcept {
    uint64_t s[4] = {
        0x243F6A8885A308D3ULL ^ domain_salt,
        0x13198A2E03707344ULL ^ (static_cast<uint64_t>(len) * 0x9E3779B97F4A7C15ULL),
        0xA4093822299F31D0ULL ^ (domain_salt >> 1),
        0x082EFA98EC4E6C89ULL ^ static_cast<uint64_t>(len),
    };
    sponge256_permute(s);
    if (data && len > 0) {
        sponge256_absorb(s, data, len, 0x535942494C413235ULL ^ domain_salt);
    }
    sponge256_permute(s);
    sponge256_permute(s);
    return Digest256{s[0], s[1], s[2], s[3]};
}

// Per-image span digest inside a prompt (enables exact prefix-local 256-bit mm_tag WITHOUT mixing
// whole-request token count so multi-turn follow-ups always hit the shared multimodal prefix!)
struct ImageHashSpan {
    int32_t   token_start = 0; // start position inside expanded prompt_ids
    int32_t   token_len   = 0; // number of tokens spanned by this image
    Digest256 digest      = kZeroDigest256;
};

// Compute prefix-local 256-bit multimodal tag for tokens [0 .. prefix_len).
// Strictly depends ONLY on image spans intersecting [0 .. prefix_len) and their clipped ranges —
// NEVER mixes in whole-request length so prefixes of different-length multi-turn prompts match!
inline Digest256 compute_prefix_mm_tag(
    const std::vector<ImageHashSpan>& spans,
    int32_t prefix_len) noexcept
{
    if (spans.empty() || prefix_len <= 0) return kZeroDigest256;
    uint64_t s[4] = {
        0x535942494C414D4DULL, // "SYBILAMM"
        0x5052454649585447ULL, // "PREFIXTG"
        0xA5A5A5A55A5A5A5AULL,
        0x0123456789ABCDEFULL,
    };
    bool any = false;
    for (const auto& sp : spans) {
        if (sp.token_len <= 0) continue;
        const int32_t sp_end = sp.token_start + sp.token_len;
        if (sp.token_start >= prefix_len) continue;
        const int32_t ov_start = std::max<int32_t>(0, sp.token_start);
        const int32_t ov_end   = std::min<int32_t>(prefix_len, sp_end);
        if (ov_end <= ov_start) continue;
        any = true;
        uint64_t meta[6] = {
            sp.digest[0],
            sp.digest[1],
            sp.digest[2],
            sp.digest[3],
            (static_cast<uint64_t>(static_cast<uint32_t>(ov_start)) << 32) |
                static_cast<uint64_t>(static_cast<uint32_t>(ov_end - ov_start)),
            (static_cast<uint64_t>(static_cast<uint32_t>(sp.token_start)) << 32) |
                static_cast<uint64_t>(static_cast<uint32_t>(sp.token_len)),
        };
        sponge256_absorb(s, reinterpret_cast<const uint8_t*>(meta), sizeof(meta), 0x494D475350414EULL);
    }
    if (!any) return kZeroDigest256;
    sponge256_permute(s);
    sponge256_permute(s);
    return Digest256{s[0], s[1], s[2], s[3]};
}

// ============================================================================
// Unified Request, Sampling, Multimodal & Result Types
// ============================================================================

struct TopLogprobEntry {
    int32_t token_id = -1;
    float   logprob  = 0.0f;
};

struct TokenLogprobInfo {
    int32_t                      token_id = -1;
    float                        logprob  = 0.0f;
    std::vector<TopLogprobEntry> top_logprobs;
};

struct SamplingParams {
    float                temperature        = 0.0f;  // <= 0 -> greedy; > 0 -> softmax(logits / T)
    float                top_p              = 1.0f;  // (0, 1], 1.0 = disabled
    int32_t              top_k              = -1;    // <= 0 = disabled
    float                min_p              = 0.0f;  // [0, 1], 0.0 = disabled
    float                repetition_penalty = 1.0f;  // > 0, 1.0 = disabled (prompt + generated)
    float                presence_penalty   = 0.0f;  // [-2, 2], 0.0 = disabled (generated only)
    float                frequency_penalty  = 0.0f;  // [-2, 2], 0.0 = disabled (generated only)
    bool                 has_seed           = false;
    uint64_t             seed               = 0ULL;
    bool                 ignore_eos         = false;
    int32_t              thinking_budget    = 0;     // 0 = disabled
    int32_t              think_end_token_id = -1;
    std::vector<int32_t> stop_token_ids;
    std::vector<std::pair<int32_t, float>> logit_bias; // sparse token_id -> additive logit bias (max 256)
    bool                 logprobs           = false;
    int32_t              top_logprobs       = 0;     // 0..20
    bool                 prompt_logprobs    = false;

    bool has_penalties() const noexcept {
        return (repetition_penalty != 1.0f) ||
               (presence_penalty != 0.0f) ||
               (frequency_penalty != 0.0f);
    }
    bool is_stochastic() const noexcept {
        return (temperature >= 1.0e-6f) && (temperature == temperature);
    }
    bool needs_full_logits() const noexcept {
        return is_stochastic() || has_penalties() || !logit_bias.empty() || logprobs || prompt_logprobs;
    }
    bool is_pure_greedy() const noexcept {
        return !needs_full_logits();
    }
};

struct MultimodalInput {
    std::vector<uint16_t>      visual_embeds_bf16; // [num_vis_tokens * hidden_size] BF16
    std::vector<int32_t>       vis_map;            // [prompt_len], -1 for text, 0..num_vis-1 for visual
    std::vector<int64_t>       mrope_pos_3d;       // optional [prompt_len * 3] (T, H, W) for Qwen4 M-RoPE
    int64_t                    mrope_delta = 0;    // Qwen4 decode RoPE + QSA delta
    std::vector<ImageHashSpan> image_spans;        // per-image spans for prefix-local 256-bit mm_tag
    Digest256                  mm_tag = kZeroDigest256; // optional fallback tag if image_spans is empty

    bool empty() const noexcept { return visual_embeds_bf16.empty(); }
};

// Streaming callback: return true to continue generating, false to abort early.
using TokenCallback = std::function<bool(int req_idx, int32_t token_id)>;
// Extended streaming callback carrying optional logprob info (when sampling.logprobs == true).
using TokenLogprobCallback = std::function<bool(int req_idx, int32_t token_id, const TokenLogprobInfo* lp)>;

struct StageProfile {
    double total_ms     = 0.0;
    double embed_ms     = 0.0;
    double recurrent_ms = 0.0; // GDP / GDN / PLE / Engram
    double attn_ms      = 0.0; // DSA / QSA / MLA-Sparse
    double dense_ffn_ms = 0.0;
    double moe_ms       = 0.0;
    double comm_res_ms  = 0.0; // xGMI AR + WideRes / HC / mHC
    double lm_head_ms   = 0.0;
    double spec_ms      = 0.0; // MTP / DSpark
    int    steps        = 0;
};

struct AsyncRequest {
    std::vector<int32_t> prompt;
    int                  max_new_tokens = 256;
    bool                 stop_on_eos    = true;
    int                  sys_anchor_len = 0; // optional system-prompt prefix length to protect in PrefixCache
    int                  priority       = 0; // higher value = higher scheduling priority (SLA fast-lane)
    int                  n              = 1; // parallel Best-of-N branches (1..8) sharing 1 prefill
    SamplingParams       sampling;
    TokenCallback        on_token;
    TokenLogprobCallback on_token_ex;        // optional logprobs-aware callback (overrides on_token if set)
    MultimodalInput      mm;
    std::string          lora_name; // optional dynamic LoRA adapter name (empty = base model)
    std::shared_ptr<const grammar::CompiledGrammar> grammar; // optional constrained decoding grammar
    const grammar::VocabIndex* vocab_index = nullptr;        // non-owning server VocabIndex (when grammar != nullptr)
};

struct GenerateResult {
    std::vector<std::vector<int32_t>>          output_tokens;         // [branch][generated_len]
    std::vector<FinishReason>                  finish_reasons;
    std::vector<std::vector<TokenLogprobInfo>> output_logprobs;       // [branch][generated_len] when sampling.logprobs
    std::vector<TokenLogprobInfo>              prompt_token_logprobs; // populated when sampling.prompt_logprobs
    double       ttft_ms                 = 0.0;
    double       decode_ms               = 0.0;
    double       decode_tok_s            = 0.0;
    double       per_user_tok_s          = 0.0;
    double       step_ms                 = 0.0;
    double       mean_accept             = 1.0;
    int          total_steps             = 0;
    int          total_tokens            = 0;
    int          prefix_cache_hit_tokens = 0;
    int          cpu_arc_hit_tokens      = 0;
    int          jump_forward_tokens     = 0;
    int          ngram_accepted_tokens   = 0;
    int          kv_preemptions          = 0;
    StageProfile profile;
};

struct LayerDumpConfig {
    bool        enabled  = false;
    std::string dump_dir;
    int         step_idx = 0;
};

struct EngineMetrics {
    uint64_t total_requests          = 0;
    uint64_t active_requests         = 0;
    uint64_t waiting_requests        = 0;
    uint64_t total_prompt_tokens     = 0;
    uint64_t total_gen_tokens        = 0;
    uint64_t kv_blocks_used          = 0;
    uint64_t kv_blocks_total         = 0;
    uint64_t cpu_arc_blocks_used     = 0;
    uint64_t cpu_arc_blocks_total    = 0;
    uint64_t prefix_cache_gpu_hits   = 0;
    uint64_t prefix_cache_cpu_hits   = 0;
    uint64_t kv_preemptions_total    = 0;
    uint64_t spec_draft_tokens_total = 0;
    uint64_t spec_accepted_tokens_total = 0;
    double   last_step_ms            = 0.0;
    double   avg_step_ms             = 0.0;
    double   boot_seconds            = 0.0;
    int      sleep_level             = 0; // 0 = awake, 1 = L1 host RAM, 2 = L2 freed
    bool     ready                   = false;
};

} // namespace sybila
