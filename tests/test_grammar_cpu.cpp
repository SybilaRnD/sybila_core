#include "sybila/grammar.hpp"
#include "sybila/tokenizer.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

using namespace sybila;
using namespace sybila::grammar;

namespace {

int g_checks = 0;
int g_fails  = 0;

#define CHECK(cond) do { \
    ++g_checks; \
    if (!(cond)) { \
        ++g_fails; \
        std::fprintf(stderr, "  [FAIL] %s:%d: %s\n", __FILE__, __LINE__, #cond); \
    } \
} while (0)

#define CHECK_EQ(a, b) do { \
    ++g_checks; \
    auto _a = (a); auto _b = (b); \
    if (!(_a == _b)) { \
        ++g_fails; \
        std::fprintf(stderr, "  [FAIL] %s:%d: %s != %s\n", __FILE__, __LINE__, #a, #b); \
    } \
} while (0)

// ============================================================================
// Realistic Mock Tokenizer (~160+ JSON / Code / UTF-8 / Special Tokens)
// ============================================================================
class MockTokenizer final : public ITokenizer {
public:
    struct Entry {
        std::string bytes;
        bool        is_special = false;
        bool        is_control = false;
    };

    MockTokenizer() = default;

    static MockTokenizer make_realistic() {
        MockTokenizer t;
        // 0..8: special / control / stop tokens
        t.add("<unk>",        true, true);  // 0
        t.add("<s>",          true, true);  // 1 (BOS)
        t.add("</s>",         true, true);  // 2 (EOS)
        t.add("<|im_end|>",   true, true);  // 3 (extra stop token)
        t.add("<pad>",        true, true);  // 4
        t.add("<tool_call>",  true, false); // 5 (special wrapper)
        t.add("</tool_call>", true, false); // 6 (special wrapper)
        t.add("[TOOL_CALLS]", true, true);  // 7 (Mistral wrapper)
        t.add("[ARGS]",       true, true);  // 8 (Mistral wrapper)

        t.bos_id_  = 1;
        t.eos_id_  = 2;
        t.pad_id_  = 4;
        t.unk_id_  = 0;
        t.stops_   = {2, 3};

        // Single-byte ASCII structural, whitespace, punctuation
        const char* singles[] = {
            "{", "}", "[", "]", ":", ",", "\"", "\\",
            "-", "+", ".", "/", " ", "\n", "\t", "\r",
            "_", "<", ">", "=", "!", "?", "@", "#", "$", "%", "(", ")", ";"
        };
        for (const char* s : singles) t.add(s);

        // Digits 0..9
        for (char c = '0'; c <= '9'; ++c) t.add(std::string(1, c));
        // Lowercase a..z
        for (char c = 'a'; c <= 'z'; ++c) t.add(std::string(1, c));
        // Uppercase A..Z (subset + key letters)
        for (char c = 'A'; c <= 'Z'; ++c) t.add(std::string(1, c));

        // Realistic multi-byte BPE JSON / code / tool tokens
        const char* merged[] = {
            "{\"", "\"}", "\":", "\": ", "\",", "\", ", "\":\"", "\",\"",
            "{\"name\":\"", "\",\"arguments\":{", "\",\"arguments\":",
            "true", "false", "null", " true", " false", " null",
            "\\\"", "\\\\", "\\n", "\\t", "\\u0041", "\\x",
            "name", "age", "city", "tags", "status", "active", "score",
            "items", "user", "email", "id", "kind", "value", "expr", "query",
            "get_weather", "search_web", "calculate", "get_",
            "Paris", "Tokyo", "Alice", "Bob", "ok", "error", "pending",
            "hello", "world", " 123", " \"hi\"", "00", "01", "123", "456",
            "3.14", "-42", "1e-5", "1.", "foo\", \"", "bar\"}", "baz\\",
            "end</tool_call>", "ID-", "-OK", "status_", "cat_a", "cat_b",
            "    ", "  ", "\n  ", "2026-04-15", "ab", "abc", "abcd",
            "ok" // intentional duplicate byte piece to test duplicate-token handling!
        };
        for (const char* m : merged) t.add(m);

        // Control byte token (illegal unescaped inside JSON string)
        t.add(std::string(1, '\x01'));
        t.add(std::string("bad\x07ctrl", 8));

        // Complete UTF-8 multi-byte tokens
        t.add("caf\xC3\xA9");                 // café
        t.add("\xE6\x9D\xB1\xE4\xBA\xAC");    // 東京
        t.add("\xF0\x9F\x9A\x80");            // 🚀 (complete 4-byte emoji)

        // Split UTF-8 BPE token halves (forming 🚀 across 2 tokens!)
        t.add("\xF0\x9F");                    // first 2 bytes of 🚀
        t.add("\x9A\x80");                    // last 2 bytes of 🚀

        // Invalid UTF-8 byte tokens (must be rejected inside JSON strings!)
        t.add("\xFF");                        // invalid byte
        t.add("\xC0\xAF");                    // overlong '/'
        t.add("\xED\xA0\x80");                // UTF-16 high surrogate U+D800
        t.add("\xF5\x80\x80\x80");            // > U+10FFFF

        return t;
    }

    static MockTokenizer make_large_synthetic(int target_vocab) {
        MockTokenizer t = make_realistic();
        t.entries_.reserve(static_cast<size_t>(target_vocab));

        static constexpr char kAlpha[] = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_";
        uint64_t rng = 0x123456789ABCDEF0ULL;
        auto next_u64 = [&]() {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            return rng;
        };

        // Generate realistic BPE distribution (~85% string-safe ASCII words / space-prefixed words,
        // ~10% JSON structural/quote/backslash combos, ~5% UTF-8 / numbers / whitespace)
        while (static_cast<int>(t.entries_.size()) < target_vocab) {
            const uint64_t r = next_u64();
            const uint32_t bucket = static_cast<uint32_t>(r % 100u);
            std::string s;
            if (bucket < 75) {
                // Ordinary word or space-prefixed word
                if (bucket < 35) s.push_back(' ');
                const int len = 2 + static_cast<int>((r >> 8) % 8u);
                for (int i = 0; i < len; ++i) {
                    s.push_back(kAlpha[(next_u64() >> 4) % (sizeof(kAlpha) - 1)]);
                }
            } else if (bucket < 85) {
                // Digits / numeric fragments
                const int len = 1 + static_cast<int>((r >> 8) % 5u);
                for (int i = 0; i < len; ++i) {
                    s.push_back(static_cast<char>('0' + (next_u64() % 10u)));
                }
            } else if (bucket < 93) {
                // Structural / quoted fragments
                static constexpr const char* kPre[] = {"\"", "\",", "\":", "{\"", "}", "[", "\\", " \""};
                s = kPre[(r >> 8) % 8u];
                const int len = 1 + static_cast<int>((r >> 16) % 4u);
                for (int i = 0; i < len; ++i) {
                    s.push_back(kAlpha[(next_u64() >> 4) % 26u]);
                }
            } else if (bucket < 98) {
                // Valid 2-byte UTF-8 sequence (Latin Extended)
                const uint8_t b0 = static_cast<uint8_t>(0xC3u + ((r >> 8) % 4u));
                const uint8_t b1 = static_cast<uint8_t>(0x80u + ((r >> 16) % 64u));
                s.push_back(static_cast<char>(b0));
                s.push_back(static_cast<char>(b1));
            } else {
                // Whitespace / newline combos
                const int len = 1 + static_cast<int>((r >> 8) % 4u);
                s.assign(static_cast<size_t>(len), (r & 1u) ? ' ' : '\n');
            }
            t.entries_.push_back(Entry{std::move(s), false, false});
        }
        return t;
    }

    int32_t add(std::string bytes, bool is_special = false, bool is_control = false) {
        const int32_t id = static_cast<int32_t>(entries_.size());
        if (is_special) {
            special_map_[bytes] = id;
        } else if (!piece_map_.count(bytes)) {
            piece_map_[bytes] = id;
        }
        entries_.push_back(Entry{std::move(bytes), is_special, is_control});
        return id;
    }

    int32_t id_of(std::string_view piece) const {
        auto it = piece_map_.find(std::string(piece));
        if (it != piece_map_.end()) return it->second;
        auto sit = special_map_.find(std::string(piece));
        return (sit != special_map_.end()) ? sit->second : -1;
    }

    TokenizerKind kind() const override { return TokenizerKind::kUnknown; }
    const char* kind_name() const override { return "mock"; }
    bool is_loaded() const override { return true; }
    int32_t vocab_size() const override { return static_cast<int32_t>(entries_.size()); }
    int32_t num_base_tokens() const override { return vocab_size() - num_special_tokens(); }
    int32_t num_special_tokens() const override { return static_cast<int32_t>(special_map_.size()); }

    std::vector<int32_t> encode(std::string_view text, bool add_bos, bool add_eos, bool allow_special) const override {
        std::vector<int32_t> out;
        if (add_bos && bos_id_ >= 0) out.push_back(bos_id_);
        size_t i = 0;
        while (i < text.size()) {
            int32_t best_id = -1;
            size_t best_len = 0;
            for (int32_t id = 0; id < static_cast<int32_t>(entries_.size()); ++id) {
                const auto& e = entries_[static_cast<size_t>(id)];
                if (e.is_special && !allow_special) continue;
                if (!e.bytes.empty() && e.bytes.size() > best_len &&
                    i + e.bytes.size() <= text.size() &&
                    text.substr(i, e.bytes.size()) == e.bytes)
                {
                    best_len = e.bytes.size();
                    best_id  = id;
                }
            }
            if (best_id >= 0) {
                out.push_back(best_id);
                i += best_len;
            } else {
                ++i;
            }
        }
        if (add_eos && eos_id_ >= 0) out.push_back(eos_id_);
        return out;
    }

    std::string decode(const std::vector<int32_t>& ids, bool skip_special_tokens) const override {
        std::string out;
        for (int32_t id : ids) out += decode_token_bytes(id, skip_special_tokens);
        return out;
    }

    std::string decode_token_bytes(int32_t id, bool skip_special_tokens) const override {
        if (id < 0 || id >= static_cast<int32_t>(entries_.size())) return {};
        const auto& e = entries_[static_cast<size_t>(id)];
        if (skip_special_tokens && e.is_special) return {};
        return e.bytes;
    }

    int32_t special_token_id(std::string_view tok) const override {
        auto it = special_map_.find(std::string(tok));
        return (it != special_map_.end()) ? it->second : -1;
    }

    bool is_special_token(int32_t id) const override {
        if (id < 0 || id >= static_cast<int32_t>(entries_.size())) return false;
        return entries_[static_cast<size_t>(id)].is_special;
    }

    bool is_control_token(int32_t id) const override {
        if (id < 0 || id >= static_cast<int32_t>(entries_.size())) return false;
        return entries_[static_cast<size_t>(id)].is_control;
    }

    int32_t bos_id() const override { return bos_id_; }
    int32_t eos_id() const override { return eos_id_; }
    int32_t pad_id() const override { return pad_id_; }
    int32_t unk_id() const override { return unk_id_; }
    std::vector<int32_t> stop_token_ids() const override { return stops_; }

private:
    std::vector<Entry> entries_;
    std::unordered_map<std::string, int32_t> piece_map_;
    std::unordered_map<std::string, int32_t> special_map_;
    int32_t bos_id_ = -1;
    int32_t eos_id_ = -1;
    int32_t pad_id_ = -1;
    int32_t unk_id_ = -1;
    std::vector<int32_t> stops_;
};

// ============================================================================
// Brute-Force Bitmask Oracle Verifier:
// Asserts fill_token_bitmask() matches exact per-token advance_token() on EVERY
// single token in the vocabulary!
// ============================================================================
void verify_bitmask_oracle(const GrammarMatcher& matcher,
                           const VocabIndex& idx,
                           const char* label)
{
    const int nwords = idx.num_words();
    std::vector<uint32_t> mask(static_cast<size_t>(nwords), 0u);
    matcher.fill_token_bitmask(idx, mask.data(), nwords);

    // Mask must NEVER be all-zero
    uint32_t any_bits = 0u;
    for (uint32_t w : mask) any_bits |= w;
    CHECK(any_bits != 0u);

    // If matcher is already EOS-accepted, fail-safe allows EOS (skip brute-force advance check)
    if (matcher.is_terminated() && matcher.can_terminate()) {
        // Verify EOS is set and no non-EOS tokens are set
        for (int32_t tid = 0; tid < idx.vocab_size(); ++tid) {
            const bool bit = bitmask_test(mask.data(), nwords, tid);
            if (idx.is_eos(tid)) {
                CHECK(bit);
            } else {
                CHECK(!bit);
            }
        }
        return;
    }

    int mismatches = 0;
    for (int32_t tid = 0; tid < idx.vocab_size(); ++tid) {
        const bool bit = bitmask_test(mask.data(), nwords, tid);
        GrammarMatcher probe = matcher;
        const bool adv = probe.advance_token(idx, tid);
        if (bit != adv) {
            ++mismatches;
            if (mismatches <= 5) {
                std::fprintf(stderr,
                    "  [ORACLE MISMATCH] %s: tid=%d piece='%.*s' mask=%d advance=%d\n",
                    label, tid,
                    static_cast<int>(idx.token_bytes(tid).size()), idx.token_bytes(tid).data(),
                    bit ? 1 : 0, adv ? 1 : 0);
            }
        }
    }
    CHECK_EQ(mismatches, 0);
}

bool matches_full_bytes(const CompiledGrammar& g, std::string_view text) {
    GrammarMatcher m(g);
    if (!m.advance_bytes(text)) return false;
    return m.can_terminate();
}

} // namespace

int main() {
    std::printf("=== sybila_core Constrained / Structured Decoding CPU Tests (0%% GPU) ===\n");

    const MockTokenizer tok = MockTokenizer::make_realistic();
    CHECK(tok.vocab_size() >= 150);

    VocabIndex vidx;
    CHECK(vidx.build(tok, tok.vocab_size()));
    CHECK(vidx.is_built());
    CHECK_EQ(vidx.vocab_size(), tok.vocab_size());
    CHECK_EQ(vidx.num_words(), bitmask_num_words(tok.vocab_size()));

    // ========================================================================
    // TEST 1: VocabIndex Classification, Duplicate Pieces & kNone Mode
    // ========================================================================
    std::printf("[TEST 1] VocabIndex classification, UTF-8/structural flags & kNone ...\n");
    {
        CHECK(vidx.is_eos(2));
        CHECK(vidx.is_eos(3));
        CHECK(!vidx.is_eos(1));
        CHECK(vidx.is_special(0));
        CHECK(vidx.is_special(5));
        CHECK(!vidx.is_special(tok.id_of("{")));

        CHECK((vidx.token_flags(tok.id_of("{")) & kTokJsonStructural) != 0);
        CHECK((vidx.token_flags(tok.id_of(" ")) & kTokWhitespace) != 0);
        CHECK((vidx.token_flags(tok.id_of("123")) & kTokDigits) != 0);
        CHECK((vidx.token_flags(tok.id_of("hello")) & kTokJsonStringSafe) != 0);
        CHECK((vidx.token_flags(tok.id_of("hello")) & kTokAsciiStringSafe) != 0);
        CHECK((vidx.token_flags(tok.id_of("caf\xC3\xA9")) & kTokUtf8Valid) != 0);
        CHECK((vidx.token_flags(tok.id_of("caf\xC3\xA9")) & kTokJsonStringSafe) != 0);
        CHECK((vidx.token_flags(tok.id_of("caf\xC3\xA9")) & kTokAscii) == 0);
        CHECK((vidx.token_flags(tok.id_of("\xF0\x9F")) & kTokUtf8Valid) == 0);
        CHECK((vidx.token_flags(tok.id_of("\xFF")) & kTokUtf8Valid) == 0);
        CHECK((vidx.token_flags(tok.id_of(std::string(1, '\x01'))) & kTokHasControl) != 0);
        CHECK((vidx.token_flags(tok.id_of(std::string(1, '\x01'))) & kTokJsonStringSafe) == 0);

        // kNone grammar allows all valid non-special tokens + EOS
        GrammarSpec spec;
        spec.kind = GrammarKind::kNone;
        CompiledGrammar g;
        std::string err;
        CHECK(CompiledGrammar::compile(spec, g, &err));
        CHECK(g.is_valid());
        CHECK_EQ(g.kind(), GrammarKind::kNone);

        GrammarMatcher m(g);
        CHECK(m.can_terminate());
        CHECK(!m.is_terminated());
        verify_bitmask_oracle(m, vidx, "kNone_start");
        CHECK(m.advance_bytes("anything goes 123 !@#"));
        CHECK(m.advance_token(vidx, 2)); // EOS
        CHECK(m.is_terminated());
        CHECK(!m.advance_bytes("x"));
    }

    // ========================================================================
    // TEST 2: kJsonObject (Arbitrary RFC 8259 JSON Object + Split UTF-8 + Oracle)
    // ========================================================================
    std::printf("[TEST 2] kJsonObject (RFC 8259, escapes, split UTF-8, invalid rejects, oracle) ...\n");
    {
        GrammarSpec spec;
        spec.kind = GrammarKind::kJsonObject;
        CompiledGrammar g;
        std::string err;
        CHECK(CompiledGrammar::compile(spec, g, &err));
        CHECK(g.is_valid());

        // Valid arbitrary JSON objects
        CHECK(matches_full_bytes(g, "{}"));
        CHECK(matches_full_bytes(g, "{ \n\t }"));
        CHECK(matches_full_bytes(g, "{\"a\":1,\"b\":-0,\"c\":3.14,\"d\":1e-5,\"e\":2E+10}"));
        CHECK(matches_full_bytes(g, "{\"t\":true,\"f\":false,\"n\":null,\"arr\":[1,{\"x\":[]},\"hi\"]}"));
        CHECK(matches_full_bytes(g, "{\"esc\":\"\\\"\\\\\\/\\b\\f\\n\\r\\t\\u0041\"}"));
        CHECK(matches_full_bytes(g, "{\"utf8\":\"caf\xC3\xA9 \xE6\x9D\xB1\xE4\xBA\xAC \xF0\x9F\x9A\x80\"}"));
        CHECK(matches_full_bytes(g, "{\"nested\":{\"a\":{\"b\":{\"c\":[1,2,3]}}}}"));

        // Invalid JSON objects MUST be rejected
        CHECK(!matches_full_bytes(g, ""));
        CHECK(!matches_full_bytes(g, "[1,2,3]"));
        CHECK(!matches_full_bytes(g, "\"hello\""));
        CHECK(!matches_full_bytes(g, "123"));
        CHECK(!matches_full_bytes(g, "{"));
        CHECK(!matches_full_bytes(g, "{\"a\":1,}"));
        CHECK(!matches_full_bytes(g, "{\"a\":}"));
        CHECK(!matches_full_bytes(g, "{a:1}"));
        CHECK(!matches_full_bytes(g, "{\"a\":01}"));
        CHECK(!matches_full_bytes(g, "{\"a\":-01}"));
        CHECK(!matches_full_bytes(g, "{\"a\":1.}"));
        CHECK(!matches_full_bytes(g, "{\"a\":.5}"));
        CHECK(!matches_full_bytes(g, "{\"a\":+1}"));
        CHECK(!matches_full_bytes(g, "{\"a\":1e}"));
        CHECK(!matches_full_bytes(g, "{\"a\":\"\\x\"}"));
        CHECK(!matches_full_bytes(g, "{\"a\":\"\\u123\"}"));
        CHECK(!matches_full_bytes(g, "{\"a\":\"\x01\"}"));
        CHECK(!matches_full_bytes(g, "{\"a\":\"\xFF\"}"));
        CHECK(!matches_full_bytes(g, "{\"a\":\"\xC0\xAF\"}"));
        CHECK(!matches_full_bytes(g, "{\"a\":\"\xED\xA0\x80\"}"));
        CHECK(!matches_full_bytes(g, "{\"a\":\"\xF0\x9F\"}")); // truncated UTF-8 before closing quote
        CHECK(!matches_full_bytes(g, "{} "));                  // trailing whitespace after root '}'

        // Step-by-step oracle + split UTF-8 emoji across 2 tokens!
        GrammarMatcher m(g);
        verify_bitmask_oracle(m, vidx, "json_obj_start");
        CHECK(!m.can_terminate());
        CHECK(!m.is_terminated());
        CHECK(m.advance_token(vidx, tok.id_of("{\"")));
        verify_bitmask_oracle(m, vidx, "json_obj_in_key");
        CHECK(m.advance_token(vidx, tok.id_of("city")));
        CHECK(m.advance_token(vidx, tok.id_of("\":\"")));
        verify_bitmask_oracle(m, vidx, "json_obj_in_str");

        // Advance first half of 4-byte emoji 🚀 (\xF0\x9F)
        CHECK(m.advance_token(vidx, tok.id_of("\xF0\x9F")));
        verify_bitmask_oracle(m, vidx, "json_obj_mid_utf8_emoji");
        // Closing quote MUST be forbidden mid-UTF-8!
        CHECK(!m.advance_token(vidx, tok.id_of("\"")));
        // Second half (\x9A\x80) completes 🚀!
        CHECK(m.advance_token(vidx, tok.id_of("\x9A\x80")));
        verify_bitmask_oracle(m, vidx, "json_obj_after_utf8_emoji");
        CHECK(m.advance_token(vidx, tok.id_of("\"}")));
        CHECK(m.can_terminate());
        CHECK(m.is_terminated());
        verify_bitmask_oracle(m, vidx, "json_obj_done");
    }

    // ========================================================================
    // TEST 3: Nested kJsonSchema (properties, required, additionalProperties,
    //         enum, const, items, min/maxItems, min/maxLength, pattern,
    //         anyOf, oneOf, multi-type, $defs/$ref)
    // ========================================================================
    std::printf("[TEST 3] Nested kJsonSchema (all keywords + oracle) ...\n");
    {
        const std::string schema = R"({
            "$defs": {
                "tag": { "type": "string", "minLength": 2, "maxLength": 5, "pattern": "^[a-z0-9_-]+$" }
            },
            "type": "object",
            "properties": {
                "name":   { "type": "string", "minLength": 1, "maxLength": 10 },
                "age":    { "type": "integer" },
                "score":  { "type": "number" },
                "active": { "type": "boolean" },
                "status": { "enum": ["ok", "error", "pending"] },
                "kind":   { "const": "user" },
                "note":   { "type": ["string", "null"] },
                "tags":   { "type": "array", "items": { "$ref": "#/$defs/tag" }, "minItems": 1, "maxItems": 3 },
                "extra":  {
                    "type": "object",
                    "additionalProperties": { "type": "integer" }
                }
            },
            "required": ["name", "age", "status", "kind", "tags"],
            "additionalProperties": false
        })";

        GrammarSpec spec;
        spec.kind        = GrammarKind::kJsonSchema;
        spec.schema_json = schema;
        CompiledGrammar g;
        std::string err;
        CHECK(CompiledGrammar::compile(spec, g, &err));
        if (!g.is_valid()) std::fprintf(stderr, "  Schema compile err: %s\n", err.c_str());

        // Valid instances (including arbitrary key order & spaces!)
        CHECK(matches_full_bytes(g,
            R"({"name":"Alice","age":30,"status":"ok","kind":"user","tags":["ab","c_1"]})"));
        CHECK(matches_full_bytes(g,
            R"({"tags": ["a-1"], "kind": "user", "status": "pending", "age": -5, "name": "Bob", "note": null, "active": true, "score": 3.14, "extra": {"k1": 1, "k2": -2}})"));
        CHECK(matches_full_bytes(g,
            R"({"name":"Alice","age":0,"status":"error","kind":"user","tags":["a1","b2","c3"],"note":"hi"})"));

        // Invalid: missing required field "tags"
        CHECK(!matches_full_bytes(g,
            R"({"name":"Alice","age":30,"status":"ok","kind":"user"})"));
        // Invalid: extra field when additionalProperties=false
        CHECK(!matches_full_bytes(g,
            R"({"name":"Alice","age":30,"status":"ok","kind":"user","tags":["ab"],"bogus":1})"));
        // Invalid: duplicate property key
        CHECK(!matches_full_bytes(g,
            R"({"name":"Alice","name":"Bob","age":30,"status":"ok","kind":"user","tags":["ab"]})"));
        // Invalid: float where integer required
        CHECK(!matches_full_bytes(g,
            R"({"name":"Alice","age":30.5,"status":"ok","kind":"user","tags":["ab"]})"));
        // Invalid: enum mismatch
        CHECK(!matches_full_bytes(g,
            R"({"name":"Alice","age":30,"status":"unknown","kind":"user","tags":["ab"]})"));
        // Invalid: const mismatch
        CHECK(!matches_full_bytes(g,
            R"({"name":"Alice","age":30,"status":"ok","kind":"admin","tags":["ab"]})"));
        // Invalid: minItems=1 violated
        CHECK(!matches_full_bytes(g,
            R"({"name":"Alice","age":30,"status":"ok","kind":"user","tags":[]})"));
        // Invalid: maxItems=3 violated
        CHECK(!matches_full_bytes(g,
            R"({"name":"Alice","age":30,"status":"ok","kind":"user","tags":["a1","b2","c3","d4"]})"));
        // Invalid: minLength=2 violated on tag
        CHECK(!matches_full_bytes(g,
            R"({"name":"Alice","age":30,"status":"ok","kind":"user","tags":["a"]})"));
        // Invalid: maxLength=5 violated on tag
        CHECK(!matches_full_bytes(g,
            R"({"name":"Alice","age":30,"status":"ok","kind":"user","tags":["abcdef"]})"));
        // Invalid: pattern ^[a-z0-9_-]+$ violated (uppercase 'A')
        CHECK(!matches_full_bytes(g,
            R"({"name":"Alice","age":30,"status":"ok","kind":"user","tags":["Abc"]})"));
        // Invalid: additionalProperties schema mismatch ("x" instead of integer)
        CHECK(!matches_full_bytes(g,
            R"({"name":"Alice","age":30,"status":"ok","kind":"user","tags":["ab"],"extra":{"k1":"x"}})"));
        // Invalid: minLength=1 violated on name
        CHECK(!matches_full_bytes(g,
            R"({"name":"","age":30,"status":"ok","kind":"user","tags":["ab"]})"));

        // Oracle verification across schema decoding steps
        GrammarMatcher m(g);
        verify_bitmask_oracle(m, vidx, "schema_start");
        CHECK(m.advance_bytes("{\"name\":\"Alice\",\"age\":"));
        verify_bitmask_oracle(m, vidx, "schema_expect_int");
        CHECK(m.advance_bytes("30,\"status\":\""));
        verify_bitmask_oracle(m, vidx, "schema_expect_enum");
        CHECK(m.advance_bytes("ok\",\"kind\":\"user\",\"tags\":[\""));
        verify_bitmask_oracle(m, vidx, "schema_expect_tag_pattern");
        CHECK(m.advance_bytes("ab\"]}"));
        CHECK(m.is_terminated());
        verify_bitmask_oracle(m, vidx, "schema_done");

        // Test anyOf discriminated union with shared prefix `{"kind":"`
        {
            GrammarSpec uspec;
            uspec.kind = GrammarKind::kJsonSchema;
            uspec.schema_json = R"({
                "anyOf": [
                    {"type":"object","properties":{"kind":{"const":"a"},"x":{"type":"integer"}},"required":["kind","x"],"additionalProperties":false},
                    {"type":"object","properties":{"kind":{"const":"b"},"y":{"type":"string"}},"required":["kind","y"],"additionalProperties":false}
                ]
            })";
            CompiledGrammar ug;
            CHECK(CompiledGrammar::compile(uspec, ug, &err));
            CHECK(matches_full_bytes(ug, R"({"kind":"a","x":42})"));
            CHECK(matches_full_bytes(ug, R"({"kind":"b","y":"hello"})"));
            CHECK(!matches_full_bytes(ug, R"({"kind":"a","y":"hello"})"));
            CHECK(!matches_full_bytes(ug, R"({"kind":"b","x":42})"));

            GrammarMatcher um(ug);
            CHECK(um.advance_bytes("{\"kind\":\""));
            verify_bitmask_oracle(um, vidx, "anyof_shared_prefix");
        }

        // Test exact oneOf semantics (overlapping number vs integer!)
        {
            GrammarSpec ospec;
            ospec.kind = GrammarKind::kJsonSchema;
            ospec.schema_json = R"({
                "type": "object",
                "properties": {
                    "v": { "oneOf": [ {"type": "number"}, {"type": "integer"} ] }
                },
                "required": ["v"],
                "additionalProperties": false
            })";
            CompiledGrammar og;
            CHECK(CompiledGrammar::compile(ospec, og, &err));
            // 5 matches BOTH number and integer -> rejected by oneOf!
            CHECK(!matches_full_bytes(og, R"({"v":5})"));
            // 5.5 matches ONLY number -> accepted by oneOf!
            CHECK(matches_full_bytes(og, R"({"v":5.5})"));
        }

        // Test JSON string pattern with escaped newline & quote
        {
            GrammarSpec pspec;
            pspec.kind = GrammarKind::kJsonSchema;
            pspec.schema_json = R"({"type":"string","pattern":"^[a-z]+\\n\"[0-9]+\"$"})";
            CompiledGrammar pg;
            CHECK(CompiledGrammar::compile(pspec, pg, &err));
            CHECK(matches_full_bytes(pg, "\"abc\\n\\\"123\\\"\""));
            CHECK(!matches_full_bytes(pg, "\"abc\\\"123\\\"\""));
        }
    }

    // ========================================================================
    // TEST 4: kRegex Engine (Full Feature Coverage + Oracle)
    // ========================================================================
    std::printf("[TEST 4] kRegex engine (classes, escapes, quantifiers, grouping, UTF-8, oracle) ...\n");
    {
        std::string err;

        // ISO Date YYYY-MM-DD
        {
            GrammarSpec s;
            s.kind          = GrammarKind::kRegex;
            s.regex_pattern = R"(^\d{4}-(0[1-9]|1[0-2])-(0[1-9]|[12]\d|3[01])$)";
            CompiledGrammar g;
            CHECK(CompiledGrammar::compile(s, g, &err));
            CHECK(matches_full_bytes(g, "2026-04-15"));
            CHECK(matches_full_bytes(g, "1999-12-31"));
            CHECK(!matches_full_bytes(g, "2026-00-15"));
            CHECK(!matches_full_bytes(g, "2026-13-01"));
            CHECK(!matches_full_bytes(g, "2026-04-32"));
            CHECK(!matches_full_bytes(g, "26-04-15"));

            GrammarMatcher m(g);
            verify_bitmask_oracle(m, vidx, "regex_date_start");
            CHECK(m.advance_bytes("2026-"));
            verify_bitmask_oracle(m, vidx, "regex_date_month");
        }

        // Character classes, negated classes, escapes (\w \s \n \t \" \\), quantifiers * + ? {m,n}
        {
            GrammarSpec s;
            s.kind          = GrammarKind::kRegex;
            s.regex_pattern = R"([a-z0-9_-]{2,4}\s+[^0-9]+\t\"\\(foo|bar)+?)";
            CompiledGrammar g;
            CHECK(CompiledGrammar::compile(s, g, &err));
            CHECK(matches_full_bytes(g, "a_1   hello\t\"\\foo"));
            CHECK(matches_full_bytes(g, "ab-9\nworld\t\"\\foobarfoo"));
            CHECK(!matches_full_bytes(g, "a hello\t\"\\foo"));     // too short (<2)
            CHECK(!matches_full_bytes(g, "abcde hello\t\"\\foo")); // too long (>4)
            CHECK(!matches_full_bytes(g, "ab 123\t\"\\foo"));      // [^0-9]+ failed
            CHECK(!matches_full_bytes(g, "ab hi\t\"\\baz"));       // alternation failed
        }

        // Dot '.' matches ASCII & multi-byte UTF-8, rejects '\n'
        {
            GrammarSpec s;
            s.kind          = GrammarKind::kRegex;
            s.regex_pattern = "a.b";
            CompiledGrammar g;
            CHECK(CompiledGrammar::compile(s, g, &err));
            CHECK(matches_full_bytes(g, "axb"));
            CHECK(matches_full_bytes(g, "a\xC3\xA9" "b"));
            CHECK(matches_full_bytes(g, "a\xF0\x9F\x9A\x80" "b"));
            CHECK(!matches_full_bytes(g, "a\nb"));
            CHECK(!matches_full_bytes(g, "ab"));
        }

        // Multi-byte UTF-8 atom repetition (🚀+)
        {
            GrammarSpec s;
            s.kind          = GrammarKind::kRegex;
            s.regex_pattern = "\xF0\x9F\x9A\x80+";
            CompiledGrammar g;
            CHECK(CompiledGrammar::compile(s, g, &err));
            CHECK(matches_full_bytes(g, "\xF0\x9F\x9A\x80"));
            CHECK(matches_full_bytes(g, "\xF0\x9F\x9A\x80\xF0\x9F\x9A\x80"));
            CHECK(!matches_full_bytes(g, "\xF0\x9F\x9A\x80\x80"));
        }

        // Extensible regex EOS gating: [a-z]+
        {
            GrammarSpec s;
            s.kind          = GrammarKind::kRegex;
            s.regex_pattern = "[a-z]+";
            CompiledGrammar g;
            CHECK(CompiledGrammar::compile(s, g, &err));
            GrammarMatcher m(g);
            CHECK(!m.can_terminate());
            CHECK(!m.is_terminated());
            verify_bitmask_oracle(m, vidx, "regex_plus_start");
            CHECK(!m.advance_token(vidx, 2)); // EOS rejected before match

            CHECK(m.advance_bytes("abc"));
            CHECK(m.can_terminate());
            CHECK(!m.is_terminated()); // can still accept more [a-z]
            verify_bitmask_oracle(m, vidx, "regex_plus_mid");

            std::vector<uint32_t> mask(static_cast<size_t>(vidx.num_words()), 0u);
            m.fill_token_bitmask(vidx, mask.data(), vidx.num_words());
            CHECK(bitmask_test(mask.data(), vidx.num_words(), 2));                // EOS allowed!
            CHECK(bitmask_test(mask.data(), vidx.num_words(), tok.id_of("a")));   // 'a' allowed!
            CHECK(!bitmask_test(mask.data(), vidx.num_words(), tok.id_of("1")));  // '1' forbidden!

            CHECK(m.advance_token(vidx, 2)); // accept EOS
            CHECK(m.is_terminated());
            CHECK(!m.advance_token(vidx, tok.id_of("a")));
        }

        // Empty regex "" matches empty string only
        {
            GrammarSpec s;
            s.kind          = GrammarKind::kRegex;
            s.regex_pattern = "";
            CompiledGrammar g;
            CHECK(CompiledGrammar::compile(s, g, &err));
            GrammarMatcher m(g);
            CHECK(m.can_terminate());
            CHECK(m.is_terminated());
            CHECK(!m.advance_bytes("a"));
        }
    }

    // ========================================================================
    // TEST 5: kToolCall (Forced Tool, Mistral Wrapper, tool_choice="required")
    // ========================================================================
    std::printf("[TEST 5] kToolCall (forced tool, special wrappers, tool_choice=required, oracle) ...\n");
    {
        std::string err;
        const std::string weather_schema = R"({
            "type": "object",
            "properties": { "city": { "type": "string", "minLength": 1 } },
            "required": ["city"],
            "additionalProperties": false
        })";
        const std::string calc_schema = R"({
            "type": "object",
            "properties": { "expr": { "type": "string", "minLength": 1 } },
            "required": ["expr"],
            "additionalProperties": false
        })";

        // 5a. Forced tool call with Qwen-style <tool_call>...</tool_call> wrapper
        {
            GrammarSpec spec;
            spec.kind             = GrammarKind::kToolCall;
            spec.forced_tool_name = "get_weather";
            spec.tool_call_prefix = "<tool_call>";
            spec.tool_call_suffix = "</tool_call>";
            spec.schema_json      = weather_schema;

            CompiledGrammar g;
            CHECK(CompiledGrammar::compile(spec, g, &err));
            CHECK(matches_full_bytes(g,
                R"(<tool_call>{"name":"get_weather","arguments":{"city":"Paris"}}</tool_call>)"));
            CHECK(!matches_full_bytes(g,
                R"(<tool_call>{"name":"search_web","arguments":{"city":"Paris"}}</tool_call>)"));
            CHECK(!matches_full_bytes(g,
                R"(<tool_call>{"name":"get_weather","arguments":{}}</tool_call>)"));

            // Verify special token <tool_call> (id=5) IS allowed at wrapper start,
            // and FORBIDDEN inside JSON string value!
            GrammarMatcher m(g);
            verify_bitmask_oracle(m, vidx, "tool_forced_start");
            std::vector<uint32_t> mask(static_cast<size_t>(vidx.num_words()), 0u);
            m.fill_token_bitmask(vidx, mask.data(), vidx.num_words());
            CHECK(bitmask_test(mask.data(), vidx.num_words(), 5));  // <tool_call> special allowed
            CHECK(!bitmask_test(mask.data(), vidx.num_words(), 6)); // </tool_call> forbidden

            CHECK(m.advance_token(vidx, 5)); // advance via special token <tool_call>
            CHECK(m.advance_bytes("{\"name\":\"get_weather\",\"arguments\":{\"city\":\""));
            verify_bitmask_oracle(m, vidx, "tool_forced_in_arg_string");
            m.fill_token_bitmask(vidx, mask.data(), vidx.num_words());
            CHECK(!bitmask_test(mask.data(), vidx.num_words(), 5)); // special forbidden inside JSON!
            CHECK(!bitmask_test(mask.data(), vidx.num_words(), 6));
            CHECK(m.advance_bytes("Paris\"}}"));
            verify_bitmask_oracle(m, vidx, "tool_forced_before_suffix");
            CHECK(m.advance_token(vidx, 6)); // advance via special token </tool_call>
            CHECK(m.is_terminated());
        }

        // 5b. Mistral-style wrapper ([TOOL_CALLS]get_weather[ARGS]{...})
        {
            GrammarSpec spec;
            spec.kind             = GrammarKind::kToolCall;
            spec.forced_tool_name = "get_weather";
            spec.tool_call_prefix = "[TOOL_CALLS]";
            spec.tool_args_prefix = "[ARGS]";
            spec.schema_json      = weather_schema;

            CompiledGrammar g;
            CHECK(CompiledGrammar::compile(spec, g, &err));
            GrammarMatcher m(g);
            CHECK(m.advance_token(vidx, 7)); // [TOOL_CALLS]
            CHECK(m.advance_token(vidx, tok.id_of("get_weather")));
            CHECK(m.advance_token(vidx, 8)); // [ARGS]
            CHECK(m.advance_bytes("{\"city\":\"Tokyo\"}"));
            CHECK(m.is_terminated());
        }

        // 5c. tool_choice="required" across multiple allowed_tools
        {
            GrammarSpec spec;
            spec.kind          = GrammarKind::kToolCall;
            spec.allowed_tools = {
                ToolSchemaSpec{"get_weather", weather_schema},
                ToolSchemaSpec{"calculate",   calc_schema},
            };

            CompiledGrammar g;
            CHECK(CompiledGrammar::compile(spec, g, &err));
            CHECK(matches_full_bytes(g, R"({"name":"get_weather","arguments":{"city":"Paris"}})"));
            CHECK(matches_full_bytes(g, R"({"name":"calculate","arguments":{"expr":"2+2"}})"));
            // Crossed schemas MUST be rejected!
            CHECK(!matches_full_bytes(g, R"({"name":"get_weather","arguments":{"expr":"2+2"}})"));
            CHECK(!matches_full_bytes(g, R"({"name":"calculate","arguments":{"city":"Paris"}})"));
            // Unlisted tool name rejected!
            CHECK(!matches_full_bytes(g, R"({"name":"search_web","arguments":{}})"));

            GrammarMatcher m(g);
            verify_bitmask_oracle(m, vidx, "tool_required_start");
            CHECK(m.advance_bytes("{\"name\":\""));
            verify_bitmask_oracle(m, vidx, "tool_required_choose_name");
        }

        // 5d. tool_choice="required" via JSON array in schema_json
        {
            GrammarSpec spec;
            spec.kind        = GrammarKind::kToolCall;
            spec.schema_json = R"([
                {"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"],"additionalProperties":false}}},
                {"type":"function","function":{"name":"search_web","parameters":{"type":"object","properties":{"query":{"type":"string"}},"required":["query"],"additionalProperties":false}}}
            ])";
            CompiledGrammar g;
            CHECK(CompiledGrammar::compile(spec, g, &err));
            CHECK(matches_full_bytes(g, R"({"name":"get_weather","arguments":{"city":"Paris"}})"));
            CHECK(matches_full_bytes(g, R"({"name":"search_web","arguments":{"query":"sybila"}})"));
            CHECK(!matches_full_bytes(g, R"({"name":"search_web","arguments":{"city":"Paris"}})"));
        }
    }

    // ========================================================================
    // TEST 6: Jump-Forward Exact String API
    // ========================================================================
    std::printf("[TEST 6] Jump-Forward API (exact deterministic literal chains) ...\n");
    {
        std::string err;

        // 6a. tool_choice="required": exact `{"name":"` and `","arguments":{`
        {
            GrammarSpec spec;
            spec.kind = GrammarKind::kToolCall;
            spec.allowed_tools = {
                ToolSchemaSpec{"get_weather", R"({"type":"object","properties":{"city":{"type":"string"}},"required":["city"],"additionalProperties":false})"},
                ToolSchemaSpec{"search_web",  R"({"type":"object","properties":{"query":{"type":"string"}},"required":["query"],"additionalProperties":false})"},
            };
            CompiledGrammar g;
            CHECK(CompiledGrammar::compile(spec, g, &err));
            GrammarMatcher m(g);

            // Exact jump-forward #1: `{"name":"`
            const std::string jf1 = m.compute_jump_forward_bytes();
            CHECK_EQ(jf1, std::string("{\"name\":\""));
            // Calling jump-forward must NOT mutate matcher!
            CHECK_EQ(m.compute_jump_forward_bytes(4), std::string("{\"na"));
            CHECK(m.advance_bytes(jf1));

            // Model emits "get_weather"
            CHECK(m.advance_token(vidx, tok.id_of("get_weather")));

            // Exact jump-forward #2: `","arguments":{`
            const std::string jf2 = m.compute_jump_forward_bytes();
            CHECK_EQ(jf2, std::string("\",\"arguments\":{"));
            CHECK(m.advance_bytes(jf2));

            CHECK(m.advance_bytes("\"city\":\"Paris\"}"));
            // Exact jump-forward #3: closing `}`
            CHECK_EQ(m.compute_jump_forward_bytes(), std::string("}"));
            CHECK(m.advance_bytes("}"));
            CHECK(m.is_terminated());
            CHECK_EQ(m.compute_jump_forward_bytes(), std::string(""));
        }

        // 6b. Forced tool call jump-forward with compact JSON schema
        {
            GrammarSpec spec;
            spec.kind             = GrammarKind::kToolCall;
            spec.forced_tool_name = "get_weather";
            spec.tool_call_prefix = "<tool_call>";
            spec.tool_call_suffix = "</tool_call>";
            spec.allow_whitespace = false;
            spec.schema_json      = R"({"type":"object","properties":{"city":{"type":"string"}},"required":["city"],"additionalProperties":false})";

            CompiledGrammar g;
            CHECK(CompiledGrammar::compile(spec, g, &err));
            GrammarMatcher m(g);
            CHECK_EQ(m.compute_jump_forward_bytes(),
                     std::string("<tool_call>{\"name\":\"get_weather\",\"arguments\":{\"city\":\""));
        }

        // 6c. Regex jump-forward stops cleanly at optional/terminating states
        {
            GrammarSpec s;
            s.kind          = GrammarKind::kRegex;
            s.regex_pattern = "ID-[0-9]{4}-OK";
            CompiledGrammar g;
            CHECK(CompiledGrammar::compile(s, g, &err));
            GrammarMatcher m(g);
            CHECK_EQ(m.compute_jump_forward_bytes(), std::string("ID-"));
            CHECK(m.advance_bytes("ID-1234"));
            CHECK_EQ(m.compute_jump_forward_bytes(), std::string("-OK"));
        }
        {
            GrammarSpec s;
            s.kind          = GrammarKind::kRegex;
            s.regex_pattern = "abc?";
            CompiledGrammar g;
            CHECK(CompiledGrammar::compile(s, g, &err));
            GrammarMatcher m(g);
            // Must stop at "ab" because at "ab" can_terminate() is true (EOS is valid!)
            CHECK_EQ(m.compute_jump_forward_bytes(), std::string("ab"));
        }
    }

    // ========================================================================
    // TEST 7: Speculative Decoding API (verify_draft_tokens + O(1) Checkpoint/Restore)
    // ========================================================================
    std::printf("[TEST 7] Speculative verify_draft_tokens & O(1) checkpoint/restore ...\n");
    {
        GrammarSpec spec;
        spec.kind        = GrammarKind::kJsonSchema;
        spec.schema_json = R"({
            "type": "object",
            "properties": {
                "city": { "type": "string" },
                "age":  { "type": "integer" }
            },
            "required": ["city", "age"],
            "additionalProperties": false
        })";
        CompiledGrammar g;
        std::string err;
        CHECK(CompiledGrammar::compile(spec, g, &err));

        GrammarMatcher m(g);
        const auto cp0 = m.checkpoint();
        CHECK(cp0.valid());

        // Draft 1: valid 5-token prefix followed by invalid 6th token ("3.14" for integer age!)
        const int32_t draft1[] = {
            tok.id_of("{\""),
            tok.id_of("city"),
            tok.id_of("\":\""),
            tok.id_of("Paris"),
            tok.id_of("\",\""),
            tok.id_of("age"),
            tok.id_of("\":"),
            tok.id_of("3.14"), // INVALID: age must be integer!
            tok.id_of("}"),
        };
        // Non-mutating check returns exact valid prefix length = 7!
        CHECK_EQ(m.verify_draft_tokens(vidx, draft1, 9), 7);
        // Matcher must still be at initial state!
        CHECK_EQ(m.compute_jump_forward_bytes(), std::string("{"));

        // Advance first 5 tokens and take checkpoint cp1
        for (int i = 0; i < 5; ++i) CHECK(m.advance_token(vidx, draft1[i]));
        const auto cp1 = m.checkpoint();

        // Advance 2 more tokens ("age", "\":") and take checkpoint cp2
        CHECK(m.advance_token(vidx, draft1[5]));
        CHECK(m.advance_token(vidx, draft1[6]));
        const auto cp2 = m.checkpoint();

        // Complete with valid integer + "}" + EOS + trailing junk
        const int32_t draft_end[] = {
            tok.id_of("123"),
            tok.id_of("}"),
            2,                // EOS (valid!)
            tok.id_of("a"),   // invalid after EOS!
        };
        CHECK_EQ(m.verify_draft_tokens(vidx, draft_end, 4), 3);
        CHECK_EQ(m.verify_draft_tokens(vidx, draft_end, 0), 0);
        CHECK_EQ(m.verify_draft_tokens(vidx, nullptr, 3), 0);

        // Advance to termination
        CHECK(m.advance_token(vidx, tok.id_of("123")));
        CHECK(m.advance_token(vidx, tok.id_of("}")));
        CHECK(m.is_terminated());

        // Rollback to cp2 -> advance different integer "-42"
        m.restore(cp2);
        CHECK(!m.is_terminated());
        CHECK(!m.can_terminate());
        CHECK(m.advance_token(vidx, tok.id_of("-42")));
        CHECK(m.advance_token(vidx, tok.id_of("}")));
        CHECK(m.is_terminated());

        // Rollback all the way to cp0 -> advance keys in REVERSED order ("age" then "city")
        m.restore(cp0);
        CHECK(!m.is_terminated());
        CHECK(m.advance_bytes("{\"age\":123,\"city\":\"Tokyo\"}"));
        CHECK(m.is_terminated());

        // Rollback to cp1 (verifies COW didn't clobber cp1!)
        m.restore(cp1);
        CHECK(!m.is_terminated());
        CHECK(m.advance_bytes("age\":0}"));
        CHECK(m.is_terminated());

        // Out-of-bounds token ID rejected cleanly
        m.restore(cp0);
        const int32_t bad_ids[] = {-1, 999999};
        CHECK_EQ(m.verify_draft_tokens(vidx, bad_ids, 2), 0);
    }

    // ========================================================================
    // TEST 8: EOS Gating & Never-All-Zero Bitmask Fail-Safe
    // ========================================================================
    std::printf("[TEST 8] EOS gating & fail-safe non-zero bitmask guarantee ...\n");
    {
        GrammarSpec spec;
        spec.kind          = GrammarKind::kRegex;
        spec.regex_pattern = "ok";
        CompiledGrammar g;
        std::string err;
        CHECK(CompiledGrammar::compile(spec, g, &err));
        GrammarMatcher m(g);

        std::vector<uint32_t> mask(static_cast<size_t>(vidx.num_words()), 0u);
        m.fill_token_bitmask(vidx, mask.data(), vidx.num_words());
        CHECK(!bitmask_test(mask.data(), vidx.num_words(), 2)); // EOS gated OFF before "ok"
        CHECK(!bitmask_test(mask.data(), vidx.num_words(), 3));

        // Duplicate "ok" tokens BOTH must be set!
        int ok_count = 0;
        for (int32_t tid = 0; tid < vidx.vocab_size(); ++tid) {
            if (vidx.token_bytes(tid) == "ok" && bitmask_test(mask.data(), vidx.num_words(), tid)) {
                ++ok_count;
            }
        }
        CHECK_EQ(ok_count, 2);

        CHECK(m.advance_bytes("ok"));
        CHECK(m.can_terminate());
        CHECK(m.is_terminated());
        m.fill_token_bitmask(vidx, mask.data(), vidx.num_words());
        CHECK(bitmask_test(mask.data(), vidx.num_words(), 2)); // EOS gated ON!
        CHECK(bitmask_test(mask.data(), vidx.num_words(), 3)); // stop token ON!
        CHECK(!bitmask_test(mask.data(), vidx.num_words(), tok.id_of("a")));

        // Even after EOS is consumed, fill_token_bitmask MUST remain non-zero (fail-safe EOS)!
        CHECK(m.advance_token(vidx, 2));
        m.fill_token_bitmask(vidx, mask.data(), vidx.num_words());
        uint32_t any_bits = 0u;
        for (uint32_t w : mask) any_bits |= w;
        CHECK(any_bits != 0u);
        CHECK(bitmask_test(mask.data(), vidx.num_words(), 2));
    }

    // ========================================================================
    // TEST 9: DoS Caps & Malformed Schema / Regex Rejection
    // ========================================================================
    std::printf("[TEST 9] DoS caps (depth/states/input size) & malformed input rejection ...\n");
    {
        auto expect_compile_fail = [](const GrammarSpec& s, const char* what) {
            CompiledGrammar g;
            std::string err;
            const bool ok = CompiledGrammar::compile(s, g, &err);
            CHECK(!ok);
            CHECK(!g.is_valid());
            CHECK(!err.empty());
            if (ok) std::fprintf(stderr, "  Expected compile failure for: %s\n", what);
        };

        // Malformed JSON schemas
        { GrammarSpec s; s.kind = GrammarKind::kJsonSchema; s.schema_json = "";       expect_compile_fail(s, "empty schema"); }
        { GrammarSpec s; s.kind = GrammarKind::kJsonSchema; s.schema_json = "{bad";   expect_compile_fail(s, "truncated schema"); }
        { GrammarSpec s; s.kind = GrammarKind::kJsonSchema; s.schema_json = "123";    expect_compile_fail(s, "numeric root schema"); }
        { GrammarSpec s; s.kind = GrammarKind::kJsonSchema; s.schema_json = "[]";     expect_compile_fail(s, "array root schema"); }
        { GrammarSpec s; s.kind = GrammarKind::kJsonSchema; s.schema_json = R"({"type":"bogus"})"; expect_compile_fail(s, "unknown type"); }
        { GrammarSpec s; s.kind = GrammarKind::kJsonSchema; s.schema_json = R"({"enum":[]})"; expect_compile_fail(s, "empty enum"); }
        { GrammarSpec s; s.kind = GrammarKind::kJsonSchema; s.schema_json = R"({"anyOf":[]})"; expect_compile_fail(s, "empty anyOf"); }
        { GrammarSpec s; s.kind = GrammarKind::kJsonSchema; s.schema_json = R"({"type":"string","minLength":-1})"; expect_compile_fail(s, "neg minLength"); }
        { GrammarSpec s; s.kind = GrammarKind::kJsonSchema; s.schema_json = R"({"type":"string","minLength":5,"maxLength":2})"; expect_compile_fail(s, "min>max length"); }
        { GrammarSpec s; s.kind = GrammarKind::kJsonSchema; s.schema_json = R"({"type":"array","minItems":4,"maxItems":2})"; expect_compile_fail(s, "min>max items"); }
        {
            GrammarSpec s;
            s.kind        = GrammarKind::kJsonSchema;
            s.schema_json = R"({"type":"object","properties":{"a":{"type":"integer"}},"required":["b"],"additionalProperties":false})";
            expect_compile_fail(s, "unsatisfiable required key");
        }

        // Cyclic $ref DoS (must hit max depth <= 32 cleanly without stack overflow!)
        {
            GrammarSpec s;
            s.kind        = GrammarKind::kJsonSchema;
            s.schema_json = R"({"$defs":{"loop":{"$ref":"#/$defs/loop"}},"$ref":"#/$defs/loop"})";
            expect_compile_fail(s, "cyclic $ref");
        }

        // Deeply nested schema (> kMaxSchemaDepth = 32)
        {
            std::string deep;
            for (int i = 0; i < 40; ++i) deep += R"({"type":"array","items":)";
            deep += R"({"type":"integer"})";
            for (int i = 0; i < 40; ++i) deep += "}";
            GrammarSpec s;
            s.kind        = GrammarKind::kJsonSchema;
            s.schema_json = deep;
            expect_compile_fail(s, "schema depth > 32");
        }

        // Input size > 256 KiB DoS
        {
            GrammarSpec s;
            s.kind        = GrammarKind::kJsonSchema;
            s.schema_json = std::string(kMaxInputBytes + 64ULL, ' ');
            expect_compile_fail(s, "schema > 256 KiB");
        }
        {
            GrammarSpec s;
            s.kind          = GrammarKind::kRegex;
            s.regex_pattern = std::string(kMaxInputBytes + 64ULL, 'a');
            expect_compile_fail(s, "regex > 256 KiB");
        }

        // Malformed regexes & DFA exponential state-explosion DoS
        { GrammarSpec s; s.kind = GrammarKind::kRegex; s.regex_pattern = "(abc";      expect_compile_fail(s, "unclosed paren"); }
        { GrammarSpec s; s.kind = GrammarKind::kRegex; s.regex_pattern = "[a-z";      expect_compile_fail(s, "unclosed bracket"); }
        { GrammarSpec s; s.kind = GrammarKind::kRegex; s.regex_pattern = "abc\\";     expect_compile_fail(s, "trailing backslash"); }
        { GrammarSpec s; s.kind = GrammarKind::kRegex; s.regex_pattern = "[z-a]";     expect_compile_fail(s, "reversed range"); }
        { GrammarSpec s; s.kind = GrammarKind::kRegex; s.regex_pattern = "a{5,2}";    expect_compile_fail(s, "reversed quant"); }
        { GrammarSpec s; s.kind = GrammarKind::kRegex; s.regex_pattern = "*abc";      expect_compile_fail(s, "unattached *"); }
        { GrammarSpec s; s.kind = GrammarKind::kRegex; s.regex_pattern = "a**";       expect_compile_fail(s, "stacked **"); }
        { GrammarSpec s; s.kind = GrammarKind::kRegex; s.regex_pattern = "a{100000}"; expect_compile_fail(s, "huge repeat"); }
        {
            // Classic 2^20 DFA subset-explosion DoS -> must hit kMaxStates = 65536 cleanly!
            GrammarSpec s;
            s.kind          = GrammarKind::kRegex;
            s.regex_pattern = "[ab]*a[ab]{20}";
            expect_compile_fail(s, "exponential DFA state blowup");
        }

        // Runtime nesting depth cap on arbitrary kJsonObject (> kMaxRuntimeDepth = 64)
        {
            GrammarSpec s;
            s.kind = GrammarKind::kJsonObject;
            CompiledGrammar g;
            std::string err;
            CHECK(CompiledGrammar::compile(s, g, &err));
            std::string nested;
            for (int i = 0; i < 70; ++i) nested += "{\"a\":";
            GrammarMatcher m(g);
            CHECK(!m.advance_bytes(nested));
        }
    }

    // ========================================================================
    // TEST 10: 160,000-Token Vocab Latency Benchmark (<100us Bitmask Fill!)
    // ========================================================================
    std::printf("[TEST 10] 160k-vocab bitmask latency benchmark (byte-trie + prefix pruning) ...\n");
    {
        constexpr int kLargeVocab = 160000;
        const MockTokenizer big_tok = MockTokenizer::make_large_synthetic(kLargeVocab);
        VocabIndex big_idx;
        const auto t_b0 = std::chrono::steady_clock::now();
        CHECK(big_idx.build(big_tok, kLargeVocab));
        const auto t_b1 = std::chrono::steady_clock::now();
        const double build_ms = std::chrono::duration<double, std::milli>(t_b1 - t_b0).count();

        std::vector<uint32_t> mask(static_cast<size_t>(big_idx.num_words()), 0u);

        auto bench_us = [&](const GrammarMatcher& m, int iters) -> double {
            // Warmup
            m.fill_token_bitmask(big_idx, mask.data(), big_idx.num_words());
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < iters; ++i) {
                m.fill_token_bitmask(big_idx, mask.data(), big_idx.num_words());
            }
            const auto t1 = std::chrono::steady_clock::now();
            return std::chrono::duration<double, std::micro>(t1 - t0).count() / static_cast<double>(iters);
        };

        // 1. kJsonSchema: start, key, integer value, open string value
        GrammarSpec js;
        js.kind        = GrammarKind::kJsonSchema;
        js.schema_json = R"({"type":"object","properties":{"name":{"type":"string"},"age":{"type":"integer"}},"required":["name","age"],"additionalProperties":false})";
        CompiledGrammar g_js;
        CHECK(CompiledGrammar::compile(js, g_js));
        GrammarMatcher m_js(g_js);

        const double us_start = bench_us(m_js, 100);
        CHECK(m_js.advance_bytes("{\"name\":\""));
        const double us_in_str = bench_us(m_js, 50);
        CHECK(m_js.advance_bytes("Alice\",\"age\":"));
        const double us_in_int = bench_us(m_js, 100);

        // 2. kRegex: ISO date
        GrammarSpec rs;
        rs.kind          = GrammarKind::kRegex;
        rs.regex_pattern = R"(\d{4}-\d{2}-\d{2})";
        CompiledGrammar g_re;
        CHECK(CompiledGrammar::compile(rs, g_re));
        GrammarMatcher m_re(g_re);
        const double us_regex = bench_us(m_re, 100);

        // 3. kToolCall: tool_choice="required"
        GrammarSpec ts;
        ts.kind = GrammarKind::kToolCall;
        ts.allowed_tools = {
            ToolSchemaSpec{"get_weather", R"({"type":"object","properties":{"city":{"type":"string"}},"required":["city"]})"},
            ToolSchemaSpec{"search_web",  R"({"type":"object","properties":{"query":{"type":"string"}},"required":["query"]})"},
        };
        CompiledGrammar g_tc;
        CHECK(CompiledGrammar::compile(ts, g_tc));
        GrammarMatcher m_tc(g_tc);
        const double us_tc = bench_us(m_tc, 100);

        std::printf(
            "  160k vocab build=%.1f ms (nodes=%zu) | mask fill: start=%.1f us, in_str=%.1f us, in_int=%.1f us, regex=%.1f us, tool_call=%.1f us\n",
            build_ms, big_idx.trie_node_count(),
            us_start, us_in_str, us_in_int, us_regex, us_tc);

        // Sanity bounds (generous for debug/CI/VM noise while verifying sub-millisecond fast paths)
        CHECK(us_start  < 500.0);
        CHECK(us_in_int < 500.0);
        CHECK(us_regex  < 500.0);
        CHECK(us_tc     < 500.0);
        CHECK(us_in_str < 5000.0);
    }

    std::printf("=== Summary: %d checks, %d failures ===\n", g_checks, g_fails);
    return (g_fails == 0) ? 0 : 1;
}
