#pragma once

#include "sybila/tokenizer.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace sybila::grammar {

// ============================================================================
// Hard DoS & Safety Limits (Zero External Dependencies, Pure C++20)
// ============================================================================
constexpr int    kMaxSchemaDepth  = 32;
constexpr size_t kMaxStates       = 65536ULL;
constexpr size_t kMaxInputBytes   = 256ULL * 1024ULL;
constexpr int    kMaxRuntimeDepth = 64;
constexpr size_t kMaxActiveThreads = 256ULL;

// ============================================================================
// Grammar Kind & Specification
// ============================================================================
enum class GrammarKind : uint8_t {
    kNone       = 0,
    kJsonObject = 1,
    kJsonSchema = 2,
    kRegex      = 3,
    kToolCall   = 4,
};

inline const char* grammar_kind_name(GrammarKind k) noexcept {
    switch (k) {
        case GrammarKind::kNone:       return "none";
        case GrammarKind::kJsonObject: return "json_object";
        case GrammarKind::kJsonSchema: return "json_schema";
        case GrammarKind::kRegex:      return "regex";
        case GrammarKind::kToolCall:   return "tool_call";
        default:                       return "unknown";
    }
}

// Optional per-tool schema entry for kToolCall with tool_choice="required".
struct ToolSchemaSpec {
    std::string name;        // tool function name
    std::string schema_json; // JSON Schema for arguments (empty => arbitrary JSON object {})
};

struct GrammarSpec {
    GrammarKind kind = GrammarKind::kNone;
    std::string schema_json;
    std::string regex_pattern;
    std::string forced_tool_name;
    std::string tool_call_prefix;
    std::string tool_call_suffix;

    // Optional extensions (defaulted so aggregate init of the 6 core fields works):
    std::vector<ToolSchemaSpec> allowed_tools;    // for tool_choice="required" across multiple tools
    std::string                 tool_args_prefix; // optional separator between name and args (e.g. "[ARGS]")
    bool                        allow_whitespace = true; // allow RFC 8259 insignificant whitespace inside JSON
};

// ============================================================================
// Bitmask Helpers (LSB-first: bit tid -> words[tid >> 5] & (1u << (tid & 31)))
// ============================================================================
inline int bitmask_num_words(int vocab_size) noexcept {
    return (vocab_size > 0) ? ((vocab_size + 31) / 32) : 0;
}

inline bool bitmask_test(const uint32_t* words, int num_words, int32_t tid) noexcept {
    if (!words || num_words <= 0 || tid < 0) return false;
    const int w = tid >> 5;
    if (w >= num_words) return false;
    return ((words[w] >> (tid & 31)) & 1u) != 0u;
}

// ============================================================================
// Token Property Classification Flags (Computed Once in VocabIndex::build)
// ============================================================================
enum TokenPropFlags : uint16_t {
    kTokNone            = 0u,
    kTokValid           = 1u << 0,  // non-empty, non-special byte piece
    kTokSpecial         = 1u << 1,  // special or control token
    kTokEos             = 1u << 2,  // EOS / stop token
    kTokAscii           = 1u << 3,  // all bytes < 0x80
    kTokUtf8Valid       = 1u << 4,  // complete valid RFC 3629 UTF-8 sequence
    kTokWhitespace      = 1u << 5,  // non-empty, all bytes in {' ', '\t', '\r', '\n'}
    kTokJsonStructural  = 1u << 6,  // contains any of { } [ ] : , " \ .
    kTokJsonStringSafe  = 1u << 7,  // non-empty, valid UTF-8, no < 0x20, no '"', no '\\'
    kTokAsciiStringSafe = 1u << 8,  // non-empty, ASCII [0x20..0x7E] excluding '"' and '\\'
    kTokDigits          = 1u << 9,  // non-empty, all bytes in '0'..'9'
    kTokHasControl      = 1u << 10, // contains any byte < 0x20
};

// ============================================================================
// VocabIndex: Pre-Indexed Byte Radix-Trie & Category Bitmasks (Built Once!)
// Enables <100us per-step bitmask fill across 150k-250k token vocabularies.
// ============================================================================
class VocabIndex {
public:
    VocabIndex() = default;

    // Pre-extract raw token byte pieces, classify properties, and build compressed
    // radix tries + category bitmasks. If vocab_size <= 0, uses tok.vocab_size().
    bool build(const ITokenizer& tok, int vocab_size = 0);

    void clear();

    bool is_built()   const noexcept { return built_; }
    int  vocab_size() const noexcept { return vocab_size_; }
    int  num_words()  const noexcept { return num_words_; }

    std::string_view token_bytes(int32_t tid) const noexcept;
    uint16_t         token_flags(int32_t tid) const noexcept;
    bool             is_eos(int32_t tid)      const noexcept;
    bool             is_special(int32_t tid)  const noexcept;

    const std::vector<int32_t>&  eos_ids()               const noexcept { return eos_ids_; }
    const std::vector<uint32_t>& mask_all_valid()        const noexcept { return mask_all_valid_; }
    const std::vector<uint32_t>& mask_json_string_safe() const noexcept { return mask_json_string_safe_; }
    const std::vector<uint32_t>& mask_ascii_string_safe()const noexcept { return mask_ascii_string_safe_; }
    const std::vector<uint32_t>& mask_whitespace()       const noexcept { return mask_whitespace_; }
    const std::vector<uint32_t>& mask_digits()           const noexcept { return mask_digits_; }
    size_t                       trie_node_count()       const noexcept { return full_trie_.nodes.size(); }

    // Internal compressed radix-trie structures (read-only after build)
    struct TokenSpan {
        uint32_t off   = 0;
        uint16_t len   = 0;
        uint16_t flags = 0;
    };

    struct TrieNode {
        uint32_t edge_off          = 0;
        uint16_t edge_len          = 0;
        uint16_t child_count       = 0;
        uint32_t child_start       = 0;
        uint32_t tok_start         = 0;
        uint16_t tok_count         = 0;
        uint8_t  first_byte        = 0;
        uint8_t  _pad              = 0;
        uint32_t subtree_tok_begin = 0;
        uint32_t subtree_tok_end   = 0;
        uint16_t subtree_all_flags = 0;
        uint16_t _pad2             = 0;
    };

    struct RadixTrie {
        std::vector<TrieNode>       nodes;
        std::vector<int32_t>        sorted_tids;
        std::array<int32_t, 256>    root_child{};
    };

    struct SpecialPiece {
        int32_t     tid = -1;
        std::string piece;
    };

    const std::string&               byte_pool()            const noexcept { return byte_pool_; }
    const RadixTrie&                 full_trie()            const noexcept { return full_trie_; }
    const RadixTrie&                 non_string_safe_trie() const noexcept { return non_string_safe_trie_; }
    const std::vector<SpecialPiece>& special_pieces()       const noexcept { return special_pieces_; }

private:
    void build_radix_trie(const std::vector<int32_t>& tids, RadixTrie& out) const;

    bool                      built_      = false;
    int                       vocab_size_ = 0;
    int                       num_words_  = 0;

    std::string               byte_pool_;
    std::vector<TokenSpan>    spans_;
    std::vector<int32_t>      eos_ids_;
    std::vector<SpecialPiece> special_pieces_;

    std::vector<uint32_t>     mask_all_valid_;
    std::vector<uint32_t>     mask_json_string_safe_;
    std::vector<uint32_t>     mask_ascii_string_safe_;
    std::vector<uint32_t>     mask_whitespace_;
    std::vector<uint32_t>     mask_digits_;

    RadixTrie                 full_trie_;
    RadixTrie                 non_string_safe_trie_;
};

// ============================================================================
// CompiledGrammar: Immutable Compiled Byte-Level PDA / DFA Representation
// Thread-safe to share across concurrent GrammarMatcher instances.
// ============================================================================
class CompiledGrammar {
public:
    struct Impl;

    CompiledGrammar() = default;

    // Compile a GrammarSpec into an immutable CompiledGrammar.
    // Returns nullptr (or false) and populates *err on invalid syntax or DoS cap violation.
    static std::shared_ptr<const CompiledGrammar> compile(
        const GrammarSpec& spec,
        std::string* err = nullptr);

    static bool compile(
        const GrammarSpec& spec,
        CompiledGrammar& out,
        std::string* err = nullptr);

    bool               is_valid()    const noexcept { return impl_ != nullptr; }
    GrammarKind        kind()        const noexcept;
    const GrammarSpec& spec()        const noexcept;
    size_t             state_count() const noexcept;

    const std::shared_ptr<const Impl>& impl() const noexcept { return impl_; }

private:
    explicit CompiledGrammar(std::shared_ptr<const Impl> impl) : impl_(std::move(impl)) {}
    std::shared_ptr<const Impl> impl_;
};

// ============================================================================
// GrammarMatcher: Stateful Streaming Decoder, Jump-Forward & Speculative Verify
// ============================================================================
class GrammarMatcher {
public:
    struct StateImpl;

    // O(1) Copy-On-Write rollback handle for speculative decoding & beam search.
    struct Checkpoint {
        std::shared_ptr<const StateImpl> state;
        bool valid() const noexcept { return state != nullptr; }
    };

    GrammarMatcher() = default;
    explicit GrammarMatcher(const CompiledGrammar& grammar);
    explicit GrammarMatcher(std::shared_ptr<const CompiledGrammar> grammar);

    void reset();

    bool        is_valid()      const noexcept { return grammar_ != nullptr; }
    GrammarKind kind()          const noexcept;

    // Sets bit `tid` to 1 iff token `tid` can validly advance the matcher
    // (and allows EOS whenever the matcher can terminate).
    // Guaranteed NEVER to return an all-zero mask if vocab_size > 0 (fail-safe allows EOS).
    void fill_token_bitmask(const VocabIndex& idx,
                            uint32_t* out_mask_words,
                            int num_words) const;

    // Advance state by one token ID (atomic: unchanged on false).
    bool advance_token(const VocabIndex& idx, int32_t tid);

    // Advance state by raw UTF-8/byte sequence (atomic: unchanged on false).
    bool advance_bytes(std::string_view bytes);

    // Jump-Forward API: returns the exact deterministic literal byte prefix when
    // only 1 next byte is valid along a chain of non-terminating states
    // (e.g. `{"name":"`, `","arguments":{`), up to max_bytes.
    std::string compute_jump_forward_bytes(size_t max_bytes = 128) const;

    // Speculative Decoding API: non-mutating check returning valid prefix count [0..k].
    int verify_draft_tokens(const VocabIndex& idx,
                            const int32_t* draft_ids,
                            int k) const;

    // O(1) Copy-On-Write checkpoint & rollback.
    Checkpoint checkpoint() const;
    void       restore(const Checkpoint& cp);

    // can_terminate(): true iff the bytes consumed so far form a complete valid match (EOS valid).
    // is_terminated(): true iff EOS has been accepted OR (can_terminate() && no further byte can advance).
    bool can_terminate() const noexcept;
    bool is_terminated() const noexcept;

private:
    std::shared_ptr<const CompiledGrammar::Impl> grammar_;
    std::shared_ptr<const StateImpl>             state_;
};

} // namespace sybila::grammar
