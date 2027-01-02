#include "sybila/grammar.hpp"
#include "sybila/mixed_batch.hpp"
#include "sybila/spec_grammar.hpp"
#include "sybila/tokenizer.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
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
// Realistic Mock Tokenizer for Zero-GPU Grammar & Speculative Tests
// ============================================================================
class MockTokenizer final : public ITokenizer {
public:
    struct Entry {
        std::string bytes;
        bool        is_special = false;
        bool        is_control = false;
    };

    static MockTokenizer make_realistic() {
        MockTokenizer t;
        t.add("<unk>",        true, true);  // 0
        t.add("<s>",          true, true);  // 1 (BOS)
        t.add("</s>",         true, true);  // 2 (EOS)
        t.add("<|im_end|>",   true, true);  // 3 (extra stop)
        t.add("<pad>",        true, true);  // 4
        t.add("<tool_call>",  true, false); // 5
        t.add("</tool_call>", true, false); // 6

        t.bos_id_ = 1;
        t.eos_id_ = 2;
        t.pad_id_ = 4;
        t.unk_id_ = 0;
        t.stops_  = {2, 3};

        const char* singles[] = {
            "{", "}", "[", "]", ":", ",", "\"", "\\",
            "-", "+", ".", "/", " ", "\n", "\t", "\r", "_"
        };
        for (const char* s : singles) t.add(s);

        for (char c = '0'; c <= '9'; ++c) t.add(std::string(1, c));
        for (char c = 'a'; c <= 'z'; ++c) t.add(std::string(1, c));
        for (char c = 'A'; c <= 'Z'; ++c) t.add(std::string(1, c));

        const char* merged[] = {
            "{\"", "\"}", "\":", "\": ", "\",", "\", ", "\":\"", "\",\"",
            "{\"name\":\"", "\",\"arguments\":{", "\",\"arguments\":",
            "true", "false", "null",
            "name", "age", "city", "status", "ok", "error", "pending",
            "get_weather", "Alice", "Bob", "Paris", "Tokyo",
            "42", "123", "99", "ID-", "-OK", "aa", "aaa", "ab", "abc", "bad",
            "\"city\":\"", "\"}"
        };
        for (const char* m : merged) t.add(m);

        // Split UTF-8 BPE token halves (forming 🚀 across 2 tokens) + invalid UTF-8 byte
        t.add("\xF0\x9F"); // first 2 bytes of 🚀
        t.add("\x9A\x80"); // last 2 bytes of 🚀
        t.add("\xFF");     // invalid UTF-8 byte

        return t;
    }

    static MockTokenizer make_large_synthetic(int target_vocab) {
        MockTokenizer t = make_realistic();
        t.entries_.reserve(static_cast<size_t>(target_vocab));
        static constexpr char kAlpha[] = "abcdefghijklmnopqrstuvwxyz0123456789_";
        uint64_t rng = 0x535942494C417777ULL;
        auto next_u64 = [&]() {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            return rng;
        };
        while (static_cast<int>(t.entries_.size()) < target_vocab) {
            const uint64_t r = next_u64();
            std::string s;
            const int len = 2 + static_cast<int>((r >> 8) % 6u);
            for (int i = 0; i < len; ++i) {
                s.push_back(kAlpha[(next_u64() >> 4) % (sizeof(kAlpha) - 1)]);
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

// Exhaustive ground-truth verification that row_mask matches `advance_token` on every vocab ID.
void check_row_bitmask_exhaustive(const GrammarMatcher& expected_state,
                                  const VocabIndex&     vocab,
                                  const uint32_t*       mask_row,
                                  int                   mask_words)
{
    CHECK(mask_row != nullptr);
    if (!mask_row) return;
    int mismatches = 0;
    for (int32_t tid = 0; tid < vocab.vocab_size(); ++tid) {
        GrammarMatcher probe = expected_state;
        const bool can_adv   = probe.advance_token(vocab, tid);
        const bool bit_set   = bitmask_test(mask_row, mask_words, tid);
        if (can_adv != bit_set) {
            ++mismatches;
            if (mismatches <= 5) {
                std::fprintf(stderr, "    bitmask mismatch tid=%d bytes='%.*s' can_adv=%d bit=%d\n",
                             tid, static_cast<int>(vocab.token_bytes(tid).size()),
                             vocab.token_bytes(tid).data(), can_adv ? 1 : 0, bit_set ? 1 : 0);
            }
        }
    }
    CHECK_EQ(mismatches, 0);
}

// ============================================================================
// PART A TESTS: SpecGrammarVerifier (Speculative Decoding over Constrained Decoding)
// ============================================================================

void test_spec_grammar_json_schema_truncation(const MockTokenizer& tok, const VocabIndex& vocab) {
    std::printf("[Test A1] JSON Schema draft prefix truncation (valid_k = 0, 1, 2, 3, 4)...\n");

    GrammarSpec spec;
    spec.kind = GrammarKind::kJsonSchema;
    spec.allow_whitespace = false;
    spec.schema_json = R"({
        "type": "object",
        "properties": {
            "name":   {"type": "string"},
            "age":    {"type": "integer"},
            "status": {"type": "string", "enum": ["ok", "error"]}
        },
        "required": ["name", "age", "status"],
        "additionalProperties": false
    })";

    std::string err;
    auto cg = CompiledGrammar::compile(spec, &err);
    CHECK(cg != nullptr && cg->is_valid());

    GrammarMatcher m(cg);
    const int32_t t_open_q  = tok.id_of("{\"");
    const int32_t t_name    = tok.id_of("name");
    const int32_t t_col_q   = tok.id_of("\":\"");
    const int32_t t_alice   = tok.id_of("Alice");
    const int32_t t_bad_rb  = tok.id_of("]");
    const int32_t t_bad_num = tok.id_of("42");

    CHECK(t_open_q >= 0 && t_name >= 0 && t_col_q >= 0 && t_alice >= 0);

    // valid_k = 0: first draft invalid
    {
        const int32_t drafts[3] = {t_bad_rb, t_name, t_col_q};
        SpecGrammarPlan plan;
        SpecGrammarVerifier::plan_draft_verification(m, vocab, drafts, 3, plan);
        CHECK_EQ(plan.valid_k, 0);
        CHECK_EQ(plan.qlen, 1);
        CHECK_EQ(plan.stop_reason, SpecGrammarStopReason::kInvalidDraft);
        CHECK_EQ(plan.first_invalid_token, t_bad_rb);
        CHECK(!plan.base_can_terminate);
        CHECK(!plan.end_terminated);
        CHECK_EQ(static_cast<int>(plan.bitmasks.size()), plan.bitmask_words);
        CHECK(plan.is_token_allowed_at(0, t_open_q));
        CHECK(!plan.is_token_allowed_at(0, t_bad_rb));
        check_row_bitmask_exhaustive(m, vocab, plan.row_mask(0), plan.bitmask_words);
    }

    // valid_k = 1: draft[0] valid, draft[1] invalid
    {
        const int32_t drafts[3] = {t_open_q, t_bad_num, t_col_q};
        SpecGrammarPlan plan;
        SpecGrammarVerifier::plan_draft_verification(m, vocab, drafts, 3, plan);
        CHECK_EQ(plan.valid_k, 1);
        CHECK_EQ(plan.qlen, 2);
        CHECK_EQ(plan.stop_reason, SpecGrammarStopReason::kInvalidDraft);
        CHECK_EQ(plan.first_invalid_token, t_bad_num);
        CHECK_EQ(static_cast<int>(plan.bitmasks.size()), 2 * plan.bitmask_words);
        CHECK(plan.is_token_allowed_at(0, t_open_q));
        CHECK(plan.is_token_allowed_at(1, t_name));
        CHECK(!plan.is_token_allowed_at(1, t_bad_num));
    }

    // valid_k = 2: draft[0..1] valid, draft[2] invalid
    {
        const int32_t drafts[3] = {t_open_q, t_name, t_bad_rb};
        SpecGrammarPlan plan;
        SpecGrammarVerifier::plan_draft_verification(m, vocab, drafts, 3, plan);
        CHECK_EQ(plan.valid_k, 2);
        CHECK_EQ(plan.qlen, 3);
        CHECK_EQ(plan.stop_reason, SpecGrammarStopReason::kInvalidDraft);
        CHECK_EQ(plan.first_invalid_token, t_bad_rb);
        CHECK(plan.is_token_allowed_at(2, t_col_q));
        CHECK(!plan.is_token_allowed_at(2, t_bad_rb));
    }

    // valid_k = 3: all 3 drafts valid!
    {
        const int32_t drafts[3] = {t_open_q, t_name, t_col_q};
        SpecGrammarPlan plan;
        SpecGrammarVerifier::plan_draft_verification(m, vocab, drafts, 3, plan);
        CHECK_EQ(plan.valid_k, 3);
        CHECK_EQ(plan.qlen, 4);
        CHECK_EQ(plan.stop_reason, SpecGrammarStopReason::kAllValid);
        CHECK_EQ(plan.first_invalid_token, -1);

        // Exhaustive bitmask verification across ALL 4 positions!
        GrammarMatcher gt = m;
        for (int j = 0; j < 4; ++j) {
            check_row_bitmask_exhaustive(gt, vocab, plan.row_mask(j), plan.bitmask_words);
            if (j < 3) {
                CHECK(plan.is_token_allowed_at(j, drafts[j]));
                CHECK(gt.advance_token(vocab, drafts[j]));
            }
        }
        CHECK(plan.is_token_allowed_at(3, t_alice));
    }

    // valid_k = 4 with padded vocab stride (> vocab.num_words())!
    {
        const int32_t drafts[4] = {t_open_q, t_name, t_col_q, t_alice};
        const int padded_words  = vocab.num_words() + 4;
        SpecGrammarPlan plan;
        SpecGrammarVerifier::plan_draft_verification(m, vocab, drafts, 4, plan, padded_words);
        CHECK_EQ(plan.valid_k, 4);
        CHECK_EQ(plan.qlen, 5);
        CHECK_EQ(plan.bitmask_words, padded_words);
        CHECK_EQ(static_cast<int>(plan.bitmasks.size()), 5 * padded_words);
        for (int j = 0; j < 5; ++j) {
            const uint32_t* row = plan.row_mask(j);
            CHECK(row != nullptr);
            for (int w = vocab.num_words(); w < padded_words; ++w) {
                CHECK_EQ(row[w], 0u);
            }
        }
    }

    // Out-of-range negative & >= vocab_size draft tokens rejected cleanly
    {
        const int32_t drafts_neg[2] = {t_open_q, -7};
        SpecGrammarPlan p1;
        SpecGrammarVerifier::plan_draft_verification(m, vocab, drafts_neg, 2, p1);
        CHECK_EQ(p1.valid_k, 1);
        CHECK_EQ(p1.stop_reason, SpecGrammarStopReason::kInvalidDraft);
        CHECK_EQ(p1.first_invalid_token, -7);

        const int32_t drafts_oob[2] = {t_open_q, vocab.vocab_size() + 10};
        SpecGrammarPlan p2;
        SpecGrammarVerifier::plan_draft_verification(m, vocab, drafts_oob, 2, p2);
        CHECK_EQ(p2.valid_k, 1);
        CHECK_EQ(p2.stop_reason, SpecGrammarStopReason::kInvalidDraft);
    }

    // Confirm base_matcher was NEVER mutated by any planning call!
    CHECK(m.advance_token(vocab, t_open_q));
}

void test_spec_grammar_regex_and_termination(const MockTokenizer& tok, const VocabIndex& vocab) {
    std::printf("[Test A2] Regex drafts, mid-draft termination & EOS handling...\n");

    // 1. Exact terminating regex ^ID-[0-9]{2,4}-OK$
    {
        GrammarSpec spec;
        spec.kind          = GrammarKind::kRegex;
        spec.regex_pattern = "^ID-[0-9]{2,4}-OK$";
        auto cg = CompiledGrammar::compile(spec);
        CHECK(cg != nullptr && cg->is_valid());
        GrammarMatcher m(cg);

        const int32_t t_id  = tok.id_of("ID-");
        const int32_t t_42  = tok.id_of("42");
        const int32_t t_ok  = tok.id_of("-OK");
        const int32_t t_x   = tok.id_of("x");
        const int32_t t_eos = tok.eos_id();

        // Premature EOS draft before termination -> kInvalidDraft
        {
            const int32_t drafts[3] = {t_id, t_eos, t_ok};
            SpecGrammarPlan plan;
            SpecGrammarVerifier::plan_draft_verification(m, vocab, drafts, 3, plan);
            CHECK_EQ(plan.valid_k, 1);
            CHECK_EQ(plan.stop_reason, SpecGrammarStopReason::kInvalidDraft);
            CHECK_EQ(plan.first_invalid_token, t_eos);
            CHECK(!plan.is_token_allowed_at(1, t_eos));
        }

        // Draft terminates grammar on index 2 ("-OK"), extra invalid draft "x" at index 3 ignored!
        {
            const int32_t drafts[4] = {t_id, t_42, t_ok, t_x};
            SpecGrammarPlan plan;
            SpecGrammarVerifier::plan_draft_verification(m, vocab, drafts, 4, plan);
            CHECK_EQ(plan.valid_k, 3);
            CHECK_EQ(plan.qlen, 4);
            CHECK_EQ(plan.stop_reason, SpecGrammarStopReason::kTerminated);
            CHECK(plan.end_terminated);

            // Row 3 (after "ID-42-OK") MUST allow EOS and forbid non-EOS tokens!
            CHECK(plan.is_token_allowed_at(3, t_eos));
            CHECK(!plan.is_token_allowed_at(3, t_x));
            CHECK(!plan.is_token_allowed_at(3, t_42));

            // Exhaustive check on all 4 rows
            GrammarMatcher gt = m;
            for (int j = 0; j < 4; ++j) {
                check_row_bitmask_exhaustive(gt, vocab, plan.row_mask(j), plan.bitmask_words);
                if (j < 3) CHECK(gt.advance_token(vocab, drafts[j]));
            }
        }

        // Base matcher ALREADY terminated -> valid_k = 0, row 0 allows ONLY EOS
        {
            GrammarMatcher done = m;
            CHECK(done.advance_token(vocab, t_id));
            CHECK(done.advance_token(vocab, t_42));
            CHECK(done.advance_token(vocab, t_ok));
            CHECK(done.is_terminated());

            const int32_t drafts[2] = {t_eos, t_x};
            SpecGrammarPlan plan;
            SpecGrammarVerifier::plan_draft_verification(done, vocab, drafts, 2, plan);
            CHECK_EQ(plan.valid_k, 0);
            CHECK_EQ(plan.qlen, 1);
            CHECK_EQ(plan.stop_reason, SpecGrammarStopReason::kTerminated);
            CHECK(plan.end_terminated);
            CHECK(plan.is_token_allowed_at(0, t_eos));
            CHECK(!plan.is_token_allowed_at(0, t_x));
        }
    }

    // 2. Non-terminating-yet regex `a+` where BOTH 'a' and EOS are valid after "a"
    {
        GrammarSpec spec;
        spec.kind          = GrammarKind::kRegex;
        spec.regex_pattern = "^a+$";
        auto cg = CompiledGrammar::compile(spec);
        CHECK(cg != nullptr && cg->is_valid());
        GrammarMatcher m(cg);

        const int32_t t_a   = tok.id_of("a");
        const int32_t t_aa  = tok.id_of("aa");
        const int32_t t_eos = tok.eos_id();

        CHECK(m.advance_token(vocab, t_a));
        CHECK(m.can_terminate());
        CHECK(!m.is_terminated());

        // Drafts = ["aa", EOS, "a"]: stops cleanly BEFORE EOS (valid_k = 1, kEosDraft),
        // because row 1 ALREADY permits EOS directly as bonus token!
        const int32_t drafts[3] = {t_aa, t_eos, t_a};
        SpecGrammarPlan plan;
        SpecGrammarVerifier::plan_draft_verification(m, vocab, drafts, 3, plan);
        CHECK_EQ(plan.valid_k, 1);
        CHECK_EQ(plan.qlen, 2);
        CHECK_EQ(plan.stop_reason, SpecGrammarStopReason::kEosDraft);
        CHECK_EQ(plan.first_invalid_token, t_eos);
        CHECK(plan.base_can_terminate);
        CHECK(!plan.end_terminated);
        CHECK(plan.is_token_allowed_at(0, t_aa));
        CHECK(plan.is_token_allowed_at(0, t_eos));
        CHECK(plan.is_token_allowed_at(1, t_eos));
        CHECK(plan.is_token_allowed_at(1, t_a));
    }

    // 3. Inactive / empty drafts edge cases
    {
        GrammarMatcher invalid_m;
        SpecGrammarPlan p_inact;
        const int32_t d[1] = {5};
        SpecGrammarVerifier::plan_draft_verification(invalid_m, vocab, d, 1, p_inact);
        CHECK_EQ(p_inact.valid_k, 0);
        CHECK_EQ(p_inact.stop_reason, SpecGrammarStopReason::kInactive);
        CHECK(p_inact.bitmasks.empty());

        GrammarSpec spec;
        spec.kind          = GrammarKind::kRegex;
        spec.regex_pattern = "^abc$";
        auto cg = CompiledGrammar::compile(spec);
        GrammarMatcher m(cg);
        SpecGrammarPlan p_nodraft;
        SpecGrammarVerifier::plan_draft_verification(m, vocab, nullptr, 0, p_nodraft);
        CHECK_EQ(p_nodraft.valid_k, 0);
        CHECK_EQ(p_nodraft.qlen, 1);
        CHECK_EQ(p_nodraft.stop_reason, SpecGrammarStopReason::kNoDrafts);
        CHECK(p_nodraft.is_token_allowed_at(0, tok.id_of("abc")));
        CHECK(!p_nodraft.is_token_allowed_at(0, tok.id_of("bad")));
    }
}

void test_spec_grammar_verify_commit_and_jump_forward(const MockTokenizer& tok, const VocabIndex& vocab) {
    std::printf("[Test A3] Simulated GPU bitmask + verify_and_advance_emitted + Jump-Forward...\n");

    // Forced tool_call grammar: <tool_call>{"name":"get_weather","arguments":{"city":"..."}}</tool_call>
    GrammarSpec spec;
    spec.kind             = GrammarKind::kToolCall;
    spec.forced_tool_name = "get_weather";
    spec.tool_call_prefix = "<tool_call>";
    spec.tool_call_suffix = "</tool_call>";
    spec.allow_whitespace = false;
    spec.schema_json      = R"({
        "type": "object",
        "properties": {"city": {"type": "string", "enum": ["Paris", "Tokyo"]}},
        "required": ["city"],
        "additionalProperties": false
    })";

    std::string err;
    auto cg = CompiledGrammar::compile(spec, &err);
    CHECK(cg != nullptr && cg->is_valid());
    GrammarMatcher m(cg);

    const int32_t t_tc_open  = tok.id_of("<tool_call>");
    const int32_t t_tc_close = tok.id_of("</tool_call>");
    const int32_t t_open_nm  = tok.id_of("{\"name\":\"");
    const int32_t t_gw       = tok.id_of("get_weather");
    const int32_t t_args     = tok.id_of("\",\"arguments\":{");
    const int32_t t_paris    = tok.id_of("Paris");
    const int32_t t_bad      = tok.id_of("bad");
    const int32_t t_eos      = tok.eos_id();

    CHECK(t_tc_open >= 0 && t_tc_close >= 0 && t_open_nm >= 0 && t_gw >= 0 && t_args >= 0);

    // Step 1: Speculatively verify 2 valid drafts [<tool_call>, {"name":"] with adversarial logits
    // trying to boost `t_bad` to +100.0f on EVERY row!
    {
        const int32_t drafts[3] = {t_tc_open, t_open_nm, t_bad};
        SpecGrammarPlan plan;
        SpecGrammarVerifier::plan_draft_verification(m, vocab, drafts, 3, plan);
        CHECK_EQ(plan.valid_k, 2);
        CHECK_EQ(plan.qlen, 3);

        const int V = vocab.vocab_size();
        std::vector<float> logits(static_cast<size_t>(plan.qlen * V), -10.0f);
        for (int row = 0; row < plan.qlen; ++row) {
            logits[static_cast<size_t>(row * V + t_bad)] = 100.0f; // adversarial invalid token!
        }
        // Valid target preferences on rows 0, 1, 2
        logits[static_cast<size_t>(0 * V + t_tc_open)] = 5.0f;
        logits[static_cast<size_t>(1 * V + t_open_nm)] = 5.0f;
        logits[static_cast<size_t>(2 * V + t_gw)]      = 5.0f;

        // Apply per-row GPU bitmask twin
        SpecGrammarVerifier::apply_per_row_bitmask_cpu(
            logits.data(), plan.bitmasks.data(), plan.bitmask_words, plan.qlen, V);

        // Verify adversarial token is strictly -INFINITY on ALL 3 rows!
        for (int row = 0; row < plan.qlen; ++row) {
            CHECK(std::isinf(logits[static_cast<size_t>(row * V + t_bad)]) &&
                  logits[static_cast<size_t>(row * V + t_bad)] < 0.0f);
        }

        // Simulate greedy speculative verification: all 2 drafts + bonus token accepted!
        auto argmax_row = [&](int row) -> int32_t {
            int32_t best = 0;
            float best_v = -std::numeric_limits<float>::infinity();
            for (int v = 0; v < V; ++v) {
                const float x = logits[static_cast<size_t>(row * V + v)];
                if (x > best_v) { best_v = x; best = v; }
            }
            return best;
        };
        int32_t emitted[3] = {argmax_row(0), argmax_row(1), argmax_row(2)};
        CHECK_EQ(emitted[0], t_tc_open);
        CHECK_EQ(emitted[1], t_open_nm);
        CHECK_EQ(emitted[2], t_gw);

        int safe_cnt = -1;
        EmittedVerifyResult det{};
        const int ret = SpecGrammarVerifier::verify_and_advance_emitted(
            m, vocab, emitted, 3, &safe_cnt, &det);
        CHECK_EQ(ret, 3);
        CHECK_EQ(safe_cnt, 3);
        CHECK(det.all_accepted);
        CHECK(!det.terminated_on_eos);
        CHECK(!det.matcher_terminated);
        CHECK(det.ready_for_jump_forward);

        // Seamless Jump-Forward right after speculative commit!
        const std::string jf = m.compute_jump_forward_bytes(128);
        CHECK_EQ(jf, "\",\"arguments\":{\"city\":\"");
        CHECK(m.advance_bytes(jf));
    }

    // Step 2: Speculate ["Paris", "\"}", "}", "</tool_call>"] -> hits termination cleanly!
    {
        const int32_t t_close_str = tok.id_of("\"}");
        const int32_t t_rb        = tok.id_of("}");
        const int32_t drafts[4]   = {t_paris, t_close_str, t_rb, t_tc_close};
        SpecGrammarPlan plan;
        SpecGrammarVerifier::plan_draft_verification(m, vocab, drafts, 4, plan);
        CHECK_EQ(plan.valid_k, 4);
        CHECK_EQ(plan.qlen, 5);
        CHECK_EQ(plan.stop_reason, SpecGrammarStopReason::kTerminated);
        CHECK(plan.end_terminated);
        CHECK(plan.is_token_allowed_at(4, t_eos));

        // Emit all 4 + bonus EOS + inject a trailing bogus token to test EOS stop guard!
        const int32_t emitted[6] = {t_paris, t_close_str, t_rb, t_tc_close, t_eos, t_bad};
        int safe_cnt = -1;
        EmittedVerifyResult det{};
        const int ret = SpecGrammarVerifier::verify_and_advance_emitted(
            m, vocab, emitted, 6, &safe_cnt, &det);
        CHECK_EQ(ret, 5);
        CHECK_EQ(safe_cnt, 5);
        CHECK(!det.all_accepted);
        CHECK(det.terminated_on_eos);
        CHECK(det.matcher_terminated);
        CHECK(!det.ready_for_jump_forward);
    }

    // Step 3: Defensive rollback & GDN/GDP committed_slot reconciliation when corrupted token arrives
    {
        GrammarSpec rspec;
        rspec.kind          = GrammarKind::kRegex;
        rspec.regex_pattern = "^abc$";
        auto rcg = CompiledGrammar::compile(rspec);
        GrammarMatcher rm(rcg);

        const int32_t emitted_corrupt[3] = {tok.id_of("a"), t_bad, tok.id_of("c")};
        int safe_cnt = -1;
        EmittedVerifyResult det{};
        const int ret = SpecGrammarVerifier::verify_and_advance_emitted(
            rm, vocab, emitted_corrupt, 3, &safe_cnt, &det);
        CHECK_EQ(ret, 1);
        CHECK_EQ(safe_cnt, 1);
        CHECK(!det.all_accepted);
        CHECK_EQ(det.first_rejected_index, 1);
        CHECK_EQ(det.first_rejected_token, t_bad);

        // Matcher was NOT corrupted by t_bad — advancing 'b' then 'c' still succeeds!
        CHECK(rm.advance_token(vocab, tok.id_of("b")));
        CHECK(rm.advance_token(vocab, tok.id_of("c")));
        CHECK(rm.is_terminated());

        // Recurrent state pool ping-pong slot math
        CHECK_EQ(SpecGrammarVerifier::compute_safe_committed_slot(0, 3, kStatePoolSlots), 3);
        CHECK_EQ(SpecGrammarVerifier::compute_safe_committed_slot(10, 4, kStatePoolSlots), 2);
        CHECK_EQ(SpecGrammarVerifier::compute_safe_committed_slot(11, 1, kStatePoolSlots), 0);
    }
}

void test_spec_grammar_mixed_batch_and_latency(const MockTokenizer& tok, const VocabIndex& vocab) {
    std::printf("[Test A4] Mixed batch (grammar + unconstrained), zero-overhead bypass & CPU latency...\n");

    GrammarSpec jspec;
    jspec.kind             = GrammarKind::kJsonObject;
    jspec.allow_whitespace = false;
    auto cg_json = CompiledGrammar::compile(jspec);
    CHECK(cg_json != nullptr && cg_json->is_valid());

    GrammarSpec rspec;
    rspec.kind          = GrammarKind::kRegex;
    rspec.regex_pattern = "^ID-[0-9]{2,4}-OK$";
    auto cg_rx = CompiledGrammar::compile(rspec);
    CHECK(cg_rx != nullptr && cg_rx->is_valid());

    // 1. Pure unconstrained batch -> ZERO overhead bypass!
    {
        const int32_t d0[4] = {10, 11, 12, 13};
        const int32_t d1[3] = {14, 15, 16};
        BatchSlotSpecInput inputs[2];
        inputs[0] = BatchSlotSpecInput{0, nullptr, nullptr, d0, 4};
        inputs[1] = BatchSlotSpecInput{3, nullptr, nullptr, d1, 3};

        BatchSpecGrammarPlan bplan;
        SpecGrammarVerifier::plan_batch_verification(inputs, 2, 4, bplan);
        CHECK(!bplan.has_any_grammar);
        CHECK_EQ(bplan.num_reqs, 2);
        CHECK_EQ(bplan.batch_verify_k, 3);
        CHECK_EQ(bplan.qlen, 4);
        CHECK_EQ(bplan.total_rows, 8);
        CHECK(!bplan.use_per_row_bitmask);
        CHECK(bplan.packed_bitmasks.empty()); // zero allocation!
    }

    // 2. Mixed batch: Slot 0 (JSON valid_k=3), Slot 1 (unconstrained k=4), Slot 2 (Regex valid_k=2)
    {
        GrammarMatcher m_json(cg_json);
        GrammarMatcher m_rx(cg_rx);

        const int32_t d_json[4] = {tok.id_of("{\""), tok.id_of("name"), tok.id_of("\":\""), tok.id_of("Alice")};
        const int32_t d_free[4] = {tok.id_of("bad"),  tok.id_of("a"),    tok.id_of("b"),     tok.id_of("c")};
        const int32_t d_rx[4]   = {tok.id_of("ID-"),  tok.id_of("42"),   tok.id_of("bad"),   tok.id_of("-OK")};

        BatchSlotSpecInput inputs[3];
        inputs[0] = BatchSlotSpecInput{2, &m_json, &vocab, d_json, 4};
        inputs[1] = BatchSlotSpecInput{5, nullptr, nullptr, d_free, 4};
        inputs[2] = BatchSlotSpecInput{7, &m_rx,   &vocab, d_rx,   4};

        BatchSpecGrammarPlan bplan;
        SpecGrammarVerifier::plan_batch_verification(inputs, 3, 4, bplan);
        CHECK(bplan.has_any_grammar);
        CHECK_EQ(bplan.num_reqs, 3);
        CHECK_EQ(bplan.slot_valid_k[0], 4);
        CHECK_EQ(bplan.slot_valid_k[1], 4);
        CHECK_EQ(bplan.slot_valid_k[2], 2);
        CHECK_EQ(bplan.batch_verify_k, 2); // min(4, 4, 2) = 2!
        CHECK_EQ(bplan.qlen, 3);
        CHECK_EQ(bplan.total_rows, 9);
        CHECK(bplan.use_per_row_bitmask);
        CHECK_EQ(static_cast<int>(bplan.packed_bitmasks.size()), 9 * bplan.bitmask_words);

        // Unconstrained slot (idx 1): EVERY word across ALL 3 rows MUST be 0xFFFFFFFFu!
        for (int j = 0; j < 3; ++j) {
            const uint32_t* row = bplan.row_mask(1, j);
            CHECK(row != nullptr);
            bool all_ones = true;
            for (int w = 0; w < bplan.bitmask_words; ++w) {
                if (row[w] != 0xFFFFFFFFu) { all_ones = false; break; }
            }
            CHECK(all_ones);
        }

        // Grammar slot 0 (JSON) & slot 2 (Regex): exact per-row bitmask soundness!
        GrammarMatcher gt0 = m_json;
        GrammarMatcher gt2 = m_rx;
        for (int j = 0; j < 3; ++j) {
            check_row_bitmask_exhaustive(gt0, vocab, bplan.row_mask(0, j), bplan.bitmask_words);
            check_row_bitmask_exhaustive(gt2, vocab, bplan.row_mask(2, j), bplan.bitmask_words);
            if (j < 2) {
                CHECK(gt0.advance_token(vocab, d_json[j]));
                CHECK(gt2.advance_token(vocab, d_rx[j]));
            }
        }
    }

    // 3. Mixed batch fallback to verify_k = 0 when ONE grammar slot has valid_k == 0
    {
        GrammarMatcher m_json(cg_json);
        GrammarMatcher m_rx(cg_rx);
        const int32_t d_ok[3]  = {tok.id_of("{\""), tok.id_of("name"), tok.id_of("\":\"")};
        const int32_t d_bad[3] = {tok.id_of("bad"),  tok.id_of("42"),   tok.id_of("-OK")};

        BatchSlotSpecInput inputs[2];
        inputs[0] = BatchSlotSpecInput{0, &m_json, &vocab, d_ok,  3};
        inputs[1] = BatchSlotSpecInput{1, &m_rx,   &vocab, d_bad, 3};

        BatchSpecGrammarPlan bplan;
        SpecGrammarVerifier::plan_batch_verification(inputs, 2, 3, bplan);
        CHECK(bplan.has_any_grammar);
        CHECK_EQ(bplan.batch_verify_k, 0);
        CHECK_EQ(bplan.qlen, 1);
        CHECK_EQ(bplan.total_rows, 2);
        CHECK(!bplan.use_per_row_bitmask);
        CHECK(bplan.is_token_allowed_at(0, 0, tok.id_of("{\"")));
        CHECK(bplan.is_token_allowed_at(1, 0, tok.id_of("ID-")));
        CHECK(!bplan.is_token_allowed_at(1, 0, tok.id_of("bad")));
    }

    // 4. Lightweight COW probe latency check on 16k synthetic vocab
    {
        MockTokenizer big_tok = MockTokenizer::make_large_synthetic(16384);
        VocabIndex big_vocab;
        CHECK(big_vocab.build(big_tok));

        GrammarMatcher m_rx(cg_rx);
        const int32_t d_rx[3] = {big_tok.id_of("ID-"), big_tok.id_of("42"), big_tok.id_of("-OK")};

        // Warmup
        for (int i = 0; i < 10; ++i) {
            volatile int k = SpecGrammarVerifier::probe_valid_draft_prefix(m_rx, big_vocab, d_rx, 3);
            (void)k;
        }

        const auto t0 = std::chrono::steady_clock::now();
        constexpr int kIters = 200;
        int sum_k = 0;
        for (int i = 0; i < kIters; ++i) {
            sum_k += SpecGrammarVerifier::probe_valid_draft_prefix(m_rx, big_vocab, d_rx, 3);
        }
        const double avg_us = std::chrono::duration<double, std::micro>(
            std::chrono::steady_clock::now() - t0).count() / static_cast<double>(kIters);
        CHECK_EQ(sum_k, kIters * 3);
        std::printf("  [Bench] probe_valid_draft_prefix (16k vocab, K=3): %.2f us/call\n", avg_us);
        CHECK(avg_us < 200.0); // generous CI bound; typically < 5 us!
    }
}

void test_spec_grammar_stochastic_utf8_and_direct_staging(const MockTokenizer& tok, const VocabIndex& vocab) {
    std::printf("[Test A5] Stochastic residual soundness, split UTF-8 drafts & direct staging fill...\n");

    // 1. Split UTF-8 BPE draft tokens inside JSON string: "{\"name\":\"\xF0\x9F\x9A\x80\"}"
    {
        GrammarSpec spec;
        spec.kind             = GrammarKind::kJsonObject;
        spec.allow_whitespace = false;
        auto cg = CompiledGrammar::compile(spec);
        CHECK(cg != nullptr && cg->is_valid());
        GrammarMatcher m(cg);

        const int32_t t_open   = tok.id_of("{\"");
        const int32_t t_name   = tok.id_of("name");
        const int32_t t_colq   = tok.id_of("\":\"");
        const int32_t t_u0     = tok.id_of("\xF0\x9F");
        const int32_t t_u1     = tok.id_of("\x9A\x80");
        const int32_t t_badu   = tok.id_of("\xFF");
        const int32_t t_close  = tok.id_of("\"}");
        CHECK(t_u0 >= 0 && t_u1 >= 0 && t_badu >= 0);

        CHECK(m.advance_token(vocab, t_open));
        CHECK(m.advance_token(vocab, t_name));
        CHECK(m.advance_token(vocab, t_colq));

        // Valid split UTF-8 across 2 draft tokens + closing "}": all 3 accepted & terminates!
        const int32_t good_utf8[3] = {t_u0, t_u1, t_close};
        SpecGrammarPlan p_good;
        SpecGrammarVerifier::plan_draft_verification(m, vocab, good_utf8, 3, p_good);
        CHECK_EQ(p_good.valid_k, 3);
        CHECK_EQ(p_good.stop_reason, SpecGrammarStopReason::kTerminated);
        CHECK(p_good.end_terminated);
        CHECK(p_good.is_token_allowed_at(1, t_u1));
        CHECK(!p_good.is_token_allowed_at(1, t_close)); // cannot close string mid-UTF-8 codepoint!
        CHECK(!p_good.is_token_allowed_at(1, t_badu));

        // Invalid second half (\xFF) rejected cleanly -> valid_k = 1
        const int32_t bad_utf8[2] = {t_u0, t_badu};
        SpecGrammarPlan p_bad;
        SpecGrammarVerifier::plan_draft_verification(m, vocab, bad_utf8, 2, p_bad);
        CHECK_EQ(p_bad.valid_k, 1);
        CHECK_EQ(p_bad.stop_reason, SpecGrammarStopReason::kInvalidDraft);
        CHECK_EQ(p_bad.first_invalid_token, t_badu);

        // Direct fill_per_position_bitmasks into caller-owned staging buffer matches plan exactly!
        std::vector<uint32_t> direct_buf(static_cast<size_t>(p_good.qlen * p_good.bitmask_words), 0xDEADBEEFu);
        const int filled = SpecGrammarVerifier::fill_per_position_bitmasks(
            m, vocab, good_utf8, p_good.valid_k, direct_buf.data(), p_good.bitmask_words);
        CHECK_EQ(filled, p_good.qlen);
        CHECK(direct_buf == p_good.bitmasks);
    }

    // 2. Stochastic Leviathan rejection sampling soundness over 100 seeded trials:
    //    Unconstrained drafter puts high probability mass on INVALID tokens; masked target
    //    places 0 mass on invalid tokens -> residual max(0, p_target - q_draft) NEVER emits invalid!
    {
        GrammarSpec spec;
        spec.kind          = GrammarKind::kRegex;
        spec.regex_pattern = "^(ok|error)$";
        auto cg = CompiledGrammar::compile(spec);
        CHECK(cg != nullptr && cg->is_valid());
        GrammarMatcher base_m(cg);

        const int V = vocab.vocab_size();
        const int32_t t_ok    = tok.id_of("ok");
        const int32_t t_error = tok.id_of("error");
        const int32_t t_bad   = tok.id_of("bad");
        const int32_t t_eos   = tok.eos_id();

        const int32_t draft[1] = {t_ok};
        SpecGrammarPlan plan;
        SpecGrammarVerifier::plan_draft_verification(base_m, vocab, draft, 1, plan);
        CHECK_EQ(plan.valid_k, 1);
        CHECK_EQ(plan.stop_reason, SpecGrammarStopReason::kTerminated);

        // Construct raw logits with huge invalid logit on t_bad and competing valid logits on ok/error
        std::vector<float> logits(static_cast<size_t>(2 * V), -5.0f);
        logits[static_cast<size_t>(0 * V + t_bad)]   = 50.0f; // invalid!
        logits[static_cast<size_t>(0 * V + t_ok)]    = 0.5f;
        logits[static_cast<size_t>(0 * V + t_error)] = 1.5f;
        logits[static_cast<size_t>(1 * V + t_bad)]   = 50.0f; // invalid!
        logits[static_cast<size_t>(1 * V + t_eos)]   = 2.0f;

        SpecGrammarVerifier::apply_per_row_bitmask_cpu(
            logits.data(), plan.bitmasks.data(), plan.bitmask_words, 2, V);

        // Softmax on row 0 (constrained p_target) vs unconstrained draft q (heavy on t_bad & t_ok)
        std::vector<double> p0(static_cast<size_t>(V), 0.0);
        double max0 = -std::numeric_limits<double>::infinity();
        for (int v = 0; v < V; ++v) max0 = std::max(max0, static_cast<double>(logits[static_cast<size_t>(v)]));
        double sum0 = 0.0;
        for (int v = 0; v < V; ++v) {
            if (std::isfinite(logits[static_cast<size_t>(v)])) {
                p0[static_cast<size_t>(v)] = std::exp(static_cast<double>(logits[static_cast<size_t>(v)]) - max0);
                sum0 += p0[static_cast<size_t>(v)];
            }
        }
        for (int v = 0; v < V; ++v) p0[static_cast<size_t>(v)] /= sum0;
        CHECK_EQ(p0[static_cast<size_t>(t_bad)], 0.0);

        // Unconstrained q_draft gives 0.60 to t_bad and 0.40 to t_ok
        std::vector<double> q0(static_cast<size_t>(V), 0.0);
        q0[static_cast<size_t>(t_bad)] = 0.60;
        q0[static_cast<size_t>(t_ok)]  = 0.40;

        // Compute residual distribution norm(max(0, p0 - q0))
        std::vector<double> res(static_cast<size_t>(V), 0.0);
        double rsum = 0.0;
        for (int v = 0; v < V; ++v) {
            const double d = p0[static_cast<size_t>(v)] - q0[static_cast<size_t>(v)];
            if (d > 0.0) { res[static_cast<size_t>(v)] = d; rsum += d; }
        }
        CHECK(rsum > 0.0);
        CHECK_EQ(res[static_cast<size_t>(t_bad)], 0.0);

        // Run 100 deterministic trials of rejection sampling -> 100% grammar-valid!
        uint64_t rng = 0xCAFEBABE12345678ULL;
        auto next_u01 = [&]() -> double {
            rng = splitmix64(rng);
            return static_cast<double>(rng >> 11) * (1.0 / 9007199254740992.0);
        };
        int all_valid_trials = 0;
        for (int tr = 0; tr < 100; ++tr) {
            GrammarMatcher m_tr = base_m;
            const double acc_prob = std::min(1.0, p0[static_cast<size_t>(t_ok)] / q0[static_cast<size_t>(t_ok)]);
            if (next_u01() < acc_prob) {
                const int32_t em[2] = {t_ok, t_eos};
                const int cnt = SpecGrammarVerifier::verify_and_advance_emitted(m_tr, vocab, em, 2);
                if (cnt == 2 && m_tr.is_terminated()) ++all_valid_trials;
            } else {
                const double u = next_u01() * rsum;
                double cdf = 0.0;
                int32_t picked = t_error;
                for (int v = 0; v < V; ++v) {
                    cdf += res[static_cast<size_t>(v)];
                    if (cdf >= u && res[static_cast<size_t>(v)] > 0.0) { picked = v; break; }
                }
                const int32_t em[1] = {picked};
                const int cnt = SpecGrammarVerifier::verify_and_advance_emitted(m_tr, vocab, em, 1);
                if (cnt == 1) ++all_valid_trials;
            }
        }
        CHECK_EQ(all_valid_trials, 100);
    }
}

// ============================================================================
// PART B TESTS: MixedBatchPlanner & MixedBatchPacking (Sarathi / vLLM V1 Style)
// ============================================================================

void test_mixed_batch_idle_decode_and_budget() {
    std::printf("[Test B1] MixedBatchPlanner: idle, decode-only bypass, token budget & small tail...\n");

    MixedBatchConfig cfg;
    cfg.token_budget      = 512;
    cfg.min_prefill_chunk = 64;
    cfg.max_prefill_chunk = 4096;
    cfg.enable_mixed_step = true;
    cfg.target_tbt_ratio  = 1.5;

    MixedBatchPlanner planner(cfg);
    MixedBatchRuntimeCaps stateless_caps{};
    stateless_caps.supports_recurrent_state = false;
    stateless_caps.is_pp_enabled            = false;
    stateless_caps.decode_hipgraph_active   = false;
    stateless_caps.max_dec_toks             = 512;

    // 1. Completely idle (0 decode, 0 prefill)
    {
        CHECK(!MixedBatchPlanner::needs_planning(0));
        const MixedStepPlan p = planner.plan(nullptr, 0, nullptr, 0, stateless_caps);
        CHECK_EQ(p.mode, MixedStepMode::kIdle);
        CHECK_EQ(p.prefill_slot_id, -1);
        CHECK_EQ(p.prefill_chunk_len, 0);
        CHECK(!p.can_fuse_in_single_step);
        CHECK(!p.interleave_small_chunk);
    }

    // 2. Decode-only (strict zero-overhead bypass!)
    {
        std::vector<ActiveDecodeSlotInfo> decs = {
            {0, 128, 4, 0},
            {1, 256, 4, 0},
        };
        const MixedStepPlan p = planner.plan(decs, {}, stateless_caps);
        CHECK_EQ(p.mode, MixedStepMode::kDecodeOnly);
        CHECK_EQ(p.prefill_slot_id, -1);
        CHECK_EQ(p.prefill_chunk_len, 0);
        CHECK_EQ(p.decode_slot_count, 2);
        CHECK_EQ(p.decode_tokens, 8);
        CHECK(!p.can_fuse_in_single_step);
        CHECK(!p.interleave_small_chunk);
    }

    // 3. Prefill-only (no active decode -> full 4096 chunk!)
    {
        CHECK(MixedBatchPlanner::needs_planning(1));
        std::vector<ActivePrefillSlotInfo> pfs = {
            {3, 0, 12000, -1, 0, false, false, false},
        };
        const MixedStepPlan p = planner.plan({}, pfs, stateless_caps);
        CHECK_EQ(p.mode, MixedStepMode::kPrefillOnly);
        CHECK_EQ(p.prefill_slot_id, 3);
        CHECK_EQ(p.prefill_chunk_len, 4096);
        CHECK_EQ(p.total_step_tokens, 4096);
        CHECK(!p.can_fuse_in_single_step);
        CHECK(!p.interleave_small_chunk);
        CHECK(!p.is_final_prefill_chunk);
        CHECK(!p.hits_prefix_ckpt);
    }

    // 4. Active decode + long prefill on stateless arch -> FUSED mixed step capped at token_budget!
    {
        std::vector<ActiveDecodeSlotInfo> decs = {
            {0, 100, 4, 0},
            {1, 200, 4, 0},
            {2, 300, 4, 0},
            {4, 400, 4, 0},
        }; // 4 * 4 = 16 decode tokens
        std::vector<ActivePrefillSlotInfo> pfs = {
            {5, 0, 2000, -1, 0, false, false, false},
        };
        const MixedStepPlan p = planner.plan(decs, pfs, stateless_caps);
        CHECK_EQ(p.mode, MixedStepMode::kFusedMixed);
        CHECK_EQ(p.fallback_reason, MixedFallbackReason::kNone);
        CHECK(p.can_fuse_in_single_step);
        CHECK(!p.interleave_small_chunk);
        CHECK_EQ(p.prefill_slot_id, 5);
        CHECK_EQ(p.decode_tokens, 16);
        CHECK_EQ(p.prefill_chunk_len, 512 - 16);
        CHECK_EQ(p.total_step_tokens, 512);
        CHECK(!p.is_final_prefill_chunk);
    }

    // 5. Small prefill tail (< min_prefill_chunk) fitting inside remaining budget STILL fuses!
    {
        std::vector<ActiveDecodeSlotInfo> decs = {{0, 100, 4, 0}, {1, 100, 4, 0}};
        std::vector<ActivePrefillSlotInfo> pfs = {{7, 980, 20, -1, 0, false, false, false}};
        const MixedStepPlan p = planner.plan(decs, pfs, stateless_caps);
        CHECK_EQ(p.mode, MixedStepMode::kFusedMixed);
        CHECK(p.can_fuse_in_single_step);
        CHECK_EQ(p.prefill_chunk_len, 20);
        CHECK_EQ(p.total_step_tokens, 28);
        CHECK(p.is_final_prefill_chunk);
    }

    // 6. Heavy decode exceeding token_budget -> interleave_small_chunk fallback (no starvation!)
    {
        std::vector<ActiveDecodeSlotInfo> decs;
        for (int i = 0; i < 64; ++i) decs.push_back({i, 500, 9, 0}); // 576 decode tokens > 512!
        std::vector<ActivePrefillSlotInfo> pfs = {{65, 0, 1000, -1, 0, false, false, false}};
        const MixedStepPlan p = planner.plan(decs, pfs, stateless_caps);
        CHECK_EQ(p.mode, MixedStepMode::kInterleaveChunk);
        CHECK_EQ(p.fallback_reason, MixedFallbackReason::kBudgetExceeded);
        CHECK(!p.can_fuse_in_single_step);
        CHECK(p.interleave_small_chunk);
        CHECK_EQ(p.prefill_chunk_len, 64); // bounded at min_prefill_chunk!
    }
}

void test_mixed_batch_checkpoints_priority_and_prompt_lp() {
    std::printf("[Test B2] MixedBatchPlanner: prefix checkpoints, priority & prompt_logprobs cap...\n");

    MixedBatchConfig cfg;
    cfg.token_budget      = 512;
    cfg.min_prefill_chunk = 64;
    cfg.max_prefill_chunk = 4096;
    MixedBatchPlanner planner(cfg);

    MixedBatchRuntimeCaps caps{};
    caps.max_dec_toks = 512;

    std::vector<ActiveDecodeSlotInfo> decs = {{0, 128, 4, 0}, {1, 256, 4, 0}}; // 8 decode toks

    // 1. Prefix checkpoint inside fused chunk snaps cleanly
    {
        std::vector<ActivePrefillSlotInfo> pfs = {
            {2, 64, 1000, 320, 0, false, false, false}, // dist_to_ckpt = 256 <= 504
        };
        const MixedStepPlan p = planner.plan(decs, pfs, caps);
        CHECK_EQ(p.mode, MixedStepMode::kFusedMixed);
        CHECK(p.can_fuse_in_single_step);
        CHECK_EQ(p.prefill_chunk_len, 256);
        CHECK(p.hits_prefix_ckpt);
        CHECK(!p.is_final_prefill_chunk);
        CHECK_EQ(p.total_step_tokens, 264);
    }

    // 2. Prefix checkpoint beyond chunk does NOT snap
    {
        std::vector<ActivePrefillSlotInfo> pfs = {
            {2, 64, 2000, 1024, 0, false, false, false}, // dist_to_ckpt = 960 > 504
        };
        const MixedStepPlan p = planner.plan(decs, pfs, caps);
        CHECK_EQ(p.prefill_chunk_len, 504);
        CHECK(!p.hits_prefix_ckpt);
    }

    // 3. Prefix checkpoint on idle prefill snaps even inside 4096 chunk
    {
        std::vector<ActivePrefillSlotInfo> pfs = {
            {2, 512, 5000, 2048, 0, false, false, false},
        };
        const MixedStepPlan p = planner.plan({}, pfs, caps);
        CHECK_EQ(p.mode, MixedStepMode::kPrefillOnly);
        CHECK_EQ(p.prefill_chunk_len, 1536);
        CHECK(p.hits_prefix_ckpt);
    }

    // 4. prompt_logprobs safety cap (idle + tight arena + active decode interleave)
    {
        std::vector<ActivePrefillSlotInfo> pfs = {
            {4, 0, 2000, -1, 0, false, /*want_prompt_lp=*/true, false},
        };
        // Idle with max_dec_toks=512 -> capped at 511
        const MixedStepPlan p_idle = planner.plan({}, pfs, caps);
        CHECK_EQ(p_idle.mode, MixedStepMode::kPrefillOnly);
        CHECK_EQ(p_idle.prefill_chunk_len, 511);

        // Idle with smaller arena max_dec_toks=256 -> capped at 255
        MixedBatchRuntimeCaps tight_caps = caps;
        tight_caps.max_dec_toks = 256;
        const MixedStepPlan p_tight = planner.plan({}, pfs, tight_caps);
        CHECK_EQ(p_tight.prefill_chunk_len, 255);

        // Under active decode -> interleave fallback + capped <= 255!
        const MixedStepPlan p_dec = planner.plan(decs, pfs, tight_caps);
        CHECK_EQ(p_dec.mode, MixedStepMode::kInterleaveChunk);
        CHECK_EQ(p_dec.fallback_reason, MixedFallbackReason::kPromptLogprobs);
        CHECK(!p_dec.can_fuse_in_single_step);
        CHECK(p_dec.interleave_small_chunk);
        CHECK(p_dec.prefill_chunk_len <= 255);
    }

    // 5. Priority & shortest-remaining selection across multiple prefills
    {
        std::vector<ActivePrefillSlotInfo> pfs = {
            {1, 0, 1000, -1, /*prio=*/0, false, false, false},
            {2, 0,  300, -1, /*prio=*/0, false, false, false}, // shorter at prio 0
            {3, 0, 2000, -1, /*prio=*/5, false, false, false}, // higher prio wins!
        };
        const MixedStepPlan p1 = planner.plan(decs, pfs, caps);
        CHECK_EQ(p1.prefill_slot_id, 3);
        CHECK_EQ(p1.prefill_input_index, 2);

        // Equal priority -> shorter remaining wins!
        pfs[2].priority = 0;
        const MixedStepPlan p2 = planner.plan(decs, pfs, caps);
        CHECK_EQ(p2.prefill_slot_id, 2);
        CHECK_EQ(p2.prefill_input_index, 1);
    }
}

void test_mixed_batch_recurrent_hipgraph_fallbacks() {
    std::printf("[Test B3] MixedBatchPlanner: recurrent / HIPGraph / PP / MM fallback invariance...\n");

    MixedBatchConfig cfg;
    cfg.token_budget      = 512;
    cfg.min_prefill_chunk = 64;
    cfg.enable_mixed_step = true;
    MixedBatchPlanner planner(cfg);

    std::vector<ActiveDecodeSlotInfo>  decs = {{0, 100, 4, 0}, {1, 200, 4, 0}};
    std::vector<ActivePrefillSlotInfo> pfs  = {{2, 0, 1024, -1, 0, false, false, false}};

    // 1. Recurrent arch (Qwen4 GDN / NemoChonk GDP) -> MUST interleave!
    {
        MixedBatchRuntimeCaps caps{};
        caps.supports_recurrent_state = true;
        const MixedStepPlan p = planner.plan(decs, pfs, caps);
        CHECK_EQ(p.mode, MixedStepMode::kInterleaveChunk);
        CHECK_EQ(p.fallback_reason, MixedFallbackReason::kRecurrentArch);
        CHECK(!p.can_fuse_in_single_step);
        CHECK(p.interleave_small_chunk);
        CHECK_EQ(p.prefill_chunk_len, 504);
    }

    // 2. HIPGraph-locked decode batch -> MUST interleave so HIPGraph stays 100% active!
    {
        MixedBatchRuntimeCaps caps{};
        caps.decode_hipgraph_active = true;
        const MixedStepPlan p = planner.plan(decs, pfs, caps);
        CHECK_EQ(p.mode, MixedStepMode::kInterleaveChunk);
        CHECK_EQ(p.fallback_reason, MixedFallbackReason::kHipGraphLocked);
        CHECK(!p.can_fuse_in_single_step);
        CHECK(p.interleave_small_chunk);
    }

    // 3. Pipeline Parallel (pp_size > 1) -> MUST interleave!
    {
        MixedBatchRuntimeCaps caps{};
        caps.is_pp_enabled = true;
        const MixedStepPlan p = planner.plan(decs, pfs, caps);
        CHECK_EQ(p.mode, MixedStepMode::kInterleaveChunk);
        CHECK_EQ(p.fallback_reason, MixedFallbackReason::kPipelineParallel);
        CHECK(!p.can_fuse_in_single_step);
        CHECK(p.interleave_small_chunk);
    }

    // 4. Multimodal prefill -> MUST interleave!
    {
        MixedBatchRuntimeCaps caps{};
        auto mm_pfs = pfs;
        mm_pfs[0].is_mm = true;
        const MixedStepPlan p = planner.plan(decs, mm_pfs, caps);
        CHECK_EQ(p.mode, MixedStepMode::kInterleaveChunk);
        CHECK_EQ(p.fallback_reason, MixedFallbackReason::kMultimodalPrefill);
        CHECK(!p.can_fuse_in_single_step);
        CHECK(p.interleave_small_chunk);
    }

    // 5. Disabled via config -> MUST interleave!
    {
        MixedBatchConfig off_cfg = cfg;
        off_cfg.enable_mixed_step = false;
        MixedBatchPlanner off_planner(off_cfg);
        MixedBatchRuntimeCaps caps{};
        const MixedStepPlan p = off_planner.plan(decs, pfs, caps);
        CHECK_EQ(p.mode, MixedStepMode::kInterleaveChunk);
        CHECK_EQ(p.fallback_reason, MixedFallbackReason::kDisabledByConfig);
        CHECK(!p.can_fuse_in_single_step);
        CHECK(p.interleave_small_chunk);
    }
}

void test_mixed_batch_dimensionless_tbt_feedback() {
    std::printf("[Test B4] MixedBatchPlanner: dimensionless TBT guard (shrink, recover, scale-invariance, NaN-safety)...\n");

    MixedBatchConfig cfg;
    cfg.token_budget        = 512;
    cfg.min_prefill_chunk   = 64;
    cfg.target_tbt_ratio    = 1.5;
    cfg.grow_cooldown_steps = 2;

    // 1. Strict scale invariance: 2.0 ms GPU vs 50.0 ms GPU (25x speed difference) produce IDENTICAL budgets!
    {
        MixedBatchPlanner fast_gpu(cfg);
        MixedBatchPlanner slow_gpu(cfg);

        // Before pure-decode anchor, mixed observations must NOT spuriously shrink budget
        fast_gpu.observe_mixed_step(999.0, 256, 16);
        CHECK_EQ(fast_gpu.current_token_budget(), 512);

        // Anchor pure-decode baselines (2.0 ms vs 50.0 ms)
        for (int i = 0; i < 5; ++i) {
            fast_gpu.observe_pure_decode_step(2.0);
            slow_gpu.observe_pure_decode_step(50.0);
        }

        // Phase A: TBT spike at ratio = 2.2x (> 1.5) -> both shrink identically to min_prefill_chunk!
        int prev_b = fast_gpu.current_token_budget();
        for (int step = 0; step < 12; ++step) {
            fast_gpu.observe_mixed_step(2.0 * 2.2, 256, 16);
            slow_gpu.observe_mixed_step(50.0 * 2.2, 256, 16);
            CHECK_EQ(fast_gpu.current_token_budget(), slow_gpu.current_token_budget());
            CHECK(fast_gpu.current_token_budget() <= prev_b);
            CHECK(fast_gpu.current_token_budget() >= cfg.min_prefill_chunk);
            prev_b = fast_gpu.current_token_budget();
        }
        CHECK_EQ(fast_gpu.current_token_budget(), cfg.min_prefill_chunk);
        CHECK(fast_gpu.telemetry().shrink_events > 0);

        // Phase B: Deadband ratio = 1.40 (in (1.275, 1.5]) -> stays steady without oscillating!
        const int b_before_dead = fast_gpu.current_token_budget();
        for (int step = 0; step < 6; ++step) {
            fast_gpu.observe_mixed_step(2.0 * 1.40, 64, 16);
            slow_gpu.observe_mixed_step(50.0 * 1.40, 64, 16);
            CHECK_EQ(fast_gpu.current_token_budget(), b_before_dead);
            CHECK_EQ(slow_gpu.current_token_budget(), b_before_dead);
        }

        // Phase C: Smooth ratio = 1.10 (<= 1.275) -> both recover smoothly back to 512!
        int prev_up = fast_gpu.current_token_budget();
        for (int step = 0; step < 40; ++step) {
            fast_gpu.observe_mixed_step(2.0 * 1.10, 128, 16);
            slow_gpu.observe_mixed_step(50.0 * 1.10, 128, 16);
            CHECK_EQ(fast_gpu.current_token_budget(), slow_gpu.current_token_budget());
            CHECK(fast_gpu.current_token_budget() >= prev_up);
            CHECK(fast_gpu.current_token_budget() <= cfg.token_budget);
            prev_up = fast_gpu.current_token_budget();
        }
        CHECK_EQ(fast_gpu.current_token_budget(), cfg.token_budget);
        CHECK(fast_gpu.telemetry().grow_events > 0);
    }

    // 2. Verify live TBT-shrunk budget immediately shrinks `plan().prefill_chunk_len`!
    {
        MixedBatchPlanner planner(cfg);
        planner.observe_pure_decode_step(10.0);
        planner.observe_mixed_step(30.0, 400, 16); // ratio 3.0 -> shrinks budget from 512 to 256!
        const int shrunk = planner.current_token_budget();
        CHECK(shrunk < 512 && shrunk >= 64);

        std::vector<ActiveDecodeSlotInfo>  decs = {{0, 100, 4, 0}, {1, 100, 4, 0}}; // 8 toks
        std::vector<ActivePrefillSlotInfo> pfs  = {{2, 0, 2000, -1, 0, false, false, false}};
        MixedBatchRuntimeCaps caps{};
        const MixedStepPlan p = planner.plan(decs, pfs, caps);
        CHECK_EQ(p.mode, MixedStepMode::kFusedMixed);
        CHECK_EQ(p.effective_token_budget, shrunk);
        CHECK_EQ(p.prefill_chunk_len, shrunk - 8);
        CHECK_EQ(p.total_step_tokens, shrunk);
    }

    // 3. NaN / Inf / <= 0 safety + reset_tbt_state()
    {
        MixedBatchPlanner planner(cfg);
        planner.observe_pure_decode_step(10.0);
        const double qnan = std::numeric_limits<double>::quiet_NaN();
        const double inf  = std::numeric_limits<double>::infinity();
        planner.observe_pure_decode_step(qnan);
        planner.observe_pure_decode_step(inf);
        planner.observe_pure_decode_step(-5.0);
        planner.observe_pure_decode_step(0.0);
        CHECK_EQ(planner.telemetry().pure_decode_obs, 1ULL);

        planner.observe_mixed_step(qnan, 100, 8);
        planner.observe_mixed_step(inf,  100, 8);
        planner.observe_mixed_step(-1.0, 100, 8);
        planner.observe_mixed_step(0.0,  100, 8);
        planner.observe_mixed_step(50.0, 0,   8); // 0 prefill toks ignored
        planner.observe_mixed_step(50.0, 100, 0); // 0 decode toks ignored
        CHECK_EQ(planner.telemetry().mixed_step_obs, 0ULL);
        CHECK_EQ(planner.current_token_budget(), 512);

        planner.observe_mixed_step(25.0, 200, 8);
        CHECK(planner.current_token_budget() < 512);
        planner.reset_tbt_state();
        CHECK_EQ(planner.current_token_budget(), 512);
        CHECK_EQ(planner.telemetry().pure_decode_obs, 0ULL);
    }

    // 4. Adversarial config sanitization (NaN/Inf/inverted bounds never crash or divide by zero)
    {
        MixedBatchConfig bad{};
        bad.token_budget        = -100;
        bad.min_prefill_chunk   = 0;
        bad.max_prefill_chunk   = -5;
        bad.target_tbt_ratio    = std::numeric_limits<double>::quiet_NaN();
        bad.ema_alpha           = 99.0;
        bad.shrink_factor       = 1.5;
        bad.grow_factor         = 0.5;
        bad.smooth_margin       = -2.0;
        bad.grow_cooldown_steps = 0;

        MixedBatchPlanner safe(bad);
        CHECK(safe.config().min_prefill_chunk >= 1);
        CHECK(safe.config().token_budget >= safe.config().min_prefill_chunk);
        CHECK(safe.config().max_prefill_chunk >= safe.config().token_budget);
        CHECK(safe.config().target_tbt_ratio >= 1.05);
        CHECK(safe.config().ema_alpha > 0.0 && safe.config().ema_alpha <= 1.0);
        CHECK(safe.config().shrink_factor > 0.1 && safe.config().shrink_factor < 1.0);
        CHECK(safe.config().grow_factor > 1.0);
        CHECK(safe.config().grow_cooldown_steps >= 1);
    }
}

void test_mixed_batch_packing_layouts() {
    std::printf("[Test B5] MixedBatchPacking: packed arrays, q_start_loc, KV slots & LM-head extraction...\n");

    auto fake_kv = [](int req_slot, int pos) -> int64_t {
        return static_cast<int64_t>(req_slot) * 100000LL + static_cast<int64_t>(pos);
    };

    // 1. Fused non-final prefill (clen=128) + 3 decode slots (qlen=4, 4, 4)
    {
        std::vector<int32_t> pf_toks(128);
        for (int i = 0; i < 128; ++i) pf_toks[static_cast<size_t>(i)] = 1000 + i;
        PrefillPackInput pf{};
        pf.req_slot       = 5;
        pf.tokens         = pf_toks.data();
        pf.start_pos      = 256;
        pf.chunk_len      = 128;
        pf.is_final_chunk = false;
        pf.want_prompt_lp = false;

        int32_t d0[4] = {10, 11, 12, 13};
        int32_t d1[4] = {20, 21, 22, 23};
        int32_t d2[4] = {30, 31, 32, 33};
        DecodePackInput decs[3] = {
            {1, 500, d0, 4, nullptr},
            {2, 600, d1, 4, nullptr},
            {4, 700, d2, 4, nullptr},
        };

        MixedPackedBatch packed;
        CHECK(MixedBatchPacking::pack_with_kv(&pf, decs, 3, packed, fake_kv));
        CHECK(!packed.empty());
        CHECK_EQ(packed.total_tokens, 140);
        CHECK_EQ(packed.num_reqs, 4);
        CHECK_EQ(packed.prefill_tok_offset, 0);
        CHECK_EQ(packed.prefill_tok_count, 128);
        CHECK_EQ(packed.decode_tok_offset, 128);
        CHECK_EQ(packed.decode_tok_count, 12);

        // Contiguous LM-head slice covers ONLY the 12 decode tokens [128..139]!
        CHECK_EQ(packed.lm_head_tok_offset, 128);
        CHECK_EQ(packed.lm_head_num_toks, 12);
        CHECK_EQ(packed.prefill_lm_out_row, -1);
        CHECK_EQ(packed.decode_lm_out_offset, 0);
        CHECK_EQ(packed.decode_req_lm_start.size(), 3ULL);
        CHECK_EQ(packed.decode_req_lm_start[0], 0);
        CHECK_EQ(packed.decode_req_lm_start[1], 4);
        CHECK_EQ(packed.decode_req_lm_start[2], 8);

        // q_start_loc = {0, 128, 132, 136, 140}
        CHECK_EQ(packed.q_start_loc.size(), 5ULL);
        CHECK_EQ(packed.q_start_loc[0], 0);
        CHECK_EQ(packed.q_start_loc[1], 128);
        CHECK_EQ(packed.q_start_loc[2], 132);
        CHECK_EQ(packed.q_start_loc[3], 136);
        CHECK_EQ(packed.q_start_loc[4], 140);

        CHECK_EQ(packed.req_slots.size(), 4ULL);
        CHECK_EQ(packed.req_slots[0], 5);
        CHECK_EQ(packed.req_slots[1], 1);
        CHECK_EQ(packed.req_slots[2], 2);
        CHECK_EQ(packed.req_slots[3], 4);

        // Verify exact token/pos/kv/req_slot entries at boundaries
        CHECK_EQ(packed.input_ids[0], 1000);
        CHECK_EQ(packed.positions[0], 256);
        CHECK_EQ(packed.kv_slots[0], fake_kv(5, 256));
        CHECK_EQ(packed.tok_req_slot[0], 5);

        CHECK_EQ(packed.input_ids[127], 1127);
        CHECK_EQ(packed.positions[127], 383);
        CHECK_EQ(packed.kv_slots[127], fake_kv(5, 383));

        CHECK_EQ(packed.input_ids[128], 10);
        CHECK_EQ(packed.positions[128], 500);
        CHECK_EQ(packed.kv_slots[128], fake_kv(1, 500));
        CHECK_EQ(packed.tok_req_slot[128], 1);

        CHECK_EQ(packed.input_ids[139], 33);
        CHECK_EQ(packed.positions[139], 703);
        CHECK_EQ(packed.kv_slots[139], fake_kv(4, 703));
        CHECK_EQ(packed.tok_req_slot[139], 4);

        // max_ctx_len includes 2*K sparse horizon (700 + 2*3 = 706)!
        CHECK_EQ(packed.max_ctx_len, 706);

        // Verify lm_row_to_tok_idx contiguous mapping
        CHECK_EQ(packed.lm_row_to_tok_idx.size(), 12ULL);
        for (int i = 0; i < 12; ++i) {
            CHECK_EQ(packed.lm_row_to_tok_idx[static_cast<size_t>(i)], 128 + i);
        }
    }

    // 2. Fused FINAL prefill (clen=64) + 2 decode slots (qlen=3, 3) -> ZERO-GATHER contiguous LM head!
    {
        std::vector<int32_t> pf_toks(64, 77);
        pf_toks[63] = 888;
        PrefillPackInput pf{};
        pf.req_slot       = 3;
        pf.tokens         = pf_toks.data();
        pf.start_pos      = 0;
        pf.chunk_len      = 64;
        pf.is_final_chunk = true;

        int32_t d0[3] = {101, 102, 103};
        int32_t d1[3] = {201, 202, 203};
        int64_t kv0[3] = {9001, 9002, 9003}; // pre-resolved kv_slots test
        DecodePackInput decs[2] = {
            {0, 10, d0, 3, kv0},
            {2, 20, d1, 3, nullptr},
        };

        MixedPackedBatch packed;
        CHECK(MixedBatchPacking::pack_with_kv(&pf, decs, 2, packed, fake_kv));
        CHECK_EQ(packed.total_tokens, 70);
        CHECK_EQ(packed.lm_head_tok_offset, 63); // final prefill tok [63] + decode [64..69]
        CHECK_EQ(packed.lm_head_num_toks, 7);
        CHECK_EQ(packed.prefill_lm_out_row, 0);
        CHECK_EQ(packed.decode_lm_out_offset, 1);
        CHECK_EQ(packed.decode_req_lm_start[0], 1);
        CHECK_EQ(packed.decode_req_lm_start[1], 4);
        CHECK_EQ(packed.lm_row_to_tok_idx[0], 63);
        CHECK_EQ(packed.input_ids[static_cast<size_t>(packed.lm_row_to_tok_idx[0])], 888);
        CHECK_EQ(packed.lm_row_to_tok_idx[1], 64);
        CHECK_EQ(packed.input_ids[static_cast<size_t>(packed.lm_row_to_tok_idx[1])], 101);
        CHECK_EQ(packed.kv_slots[64], 9001); // used pre-resolved kv0!
        CHECK_EQ(packed.kv_slots[67], fake_kv(2, 20)); // used fake_kv!
        CHECK_EQ(packed.max_ctx_len, 64); // prefill end 64 > decode 20 + 2*2 = 24
    }

    // 3. Decode-only, Prefill-only (non-final, final, prompt_logprobs), and invalid-input rejection
    {
        int32_t d0[2] = {5, 6};
        DecodePackInput dec{1, 40, d0, 2, nullptr};
        MixedPackedBatch p_dec;
        CHECK(MixedBatchPacking::pack(nullptr, &dec, 1, p_dec));
        CHECK_EQ(p_dec.total_tokens, 2);
        CHECK_EQ(p_dec.prefill_tok_offset, -1);
        CHECK_EQ(p_dec.decode_tok_offset, 0);
        CHECK_EQ(p_dec.lm_head_tok_offset, 0);
        CHECK_EQ(p_dec.lm_head_num_toks, 2);
        CHECK_EQ(p_dec.prefill_lm_out_row, -1);
        CHECK_EQ(p_dec.decode_lm_out_offset, 0);
        CHECK_EQ(p_dec.kv_slots[0], -1); // no kv_fn / no kv_slots -> -1 sentinel

        std::vector<int32_t> pft(32, 9);
        PrefillPackInput pf_nf{0, pft.data(), 0, 32, false, false, nullptr};
        MixedPackedBatch p_nf;
        CHECK(MixedBatchPacking::pack(&pf_nf, nullptr, 0, p_nf));
        CHECK_EQ(p_nf.lm_head_num_toks, 0);
        CHECK_EQ(p_nf.prefill_lm_out_row, -1);

        PrefillPackInput pf_lp{0, pft.data(), 0, 32, true, true, nullptr};
        MixedPackedBatch p_lp;
        CHECK(MixedBatchPacking::pack(&pf_lp, nullptr, 0, p_lp));
        CHECK_EQ(p_lp.lm_head_tok_offset, 0);
        CHECK_EQ(p_lp.lm_head_num_toks, 32);
        CHECK_EQ(p_lp.prefill_lm_out_row, 31);
        CHECK_EQ(p_lp.decode_lm_out_offset, -1);

        // Invalid inputs return false cleanly
        PrefillPackInput bad_pf{-1, pft.data(), 0, 32, false, false, nullptr};
        MixedPackedBatch p_bad;
        CHECK(!MixedBatchPacking::pack(&bad_pf, nullptr, 0, p_bad));
        CHECK(!MixedBatchPacking::pack(nullptr, nullptr, 2, p_bad));
        DecodePackInput bad_dec{0, 10, nullptr, 2, nullptr};
        CHECK(!MixedBatchPacking::pack(nullptr, &bad_dec, 1, p_bad));
    }
}

} // namespace

int main() {
    std::printf("=== sybila_core CPU Test Suite: SpecGrammarVerifier & MixedBatchPlanner ===\n");

    MockTokenizer tok = MockTokenizer::make_realistic();
    VocabIndex vocab;
    CHECK(vocab.build(tok));
    CHECK(vocab.is_built());

    test_spec_grammar_json_schema_truncation(tok, vocab);
    test_spec_grammar_regex_and_termination(tok, vocab);
    test_spec_grammar_verify_commit_and_jump_forward(tok, vocab);
    test_spec_grammar_mixed_batch_and_latency(tok, vocab);
    test_spec_grammar_stochastic_utf8_and_direct_staging(tok, vocab);

    test_mixed_batch_idle_decode_and_budget();
    test_mixed_batch_checkpoints_priority_and_prompt_lp();
    test_mixed_batch_recurrent_hipgraph_fallbacks();
    test_mixed_batch_dimensionless_tbt_feedback();
    test_mixed_batch_packing_layouts();

    std::printf("\n=== Summary: %d/%d checks passed (%d failed) ===\n",
                g_checks - g_fails, g_checks, g_fails);
    return (g_fails == 0) ? 0 : 1;
}
