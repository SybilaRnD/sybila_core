#pragma once

#include "runtime/mini_json.hpp"
#include "sybila/tokenizer.hpp"
#include "sybila/types.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace sybila::proto {

// ============================================================================
// RFC 8259 JSON Serialization Helpers (Python ensure_ascii=False compatible)
// ============================================================================
void escape_json_string(std::string_view s, std::string& out);
std::string json_quote(std::string_view s);
void serialize_json_value(const json::JsonValue& v, std::string& out, bool python_spaces = true);
std::string serialize_json_value(const json::JsonValue& v, bool python_spaces = true);

// ============================================================================
// Streaming UTF-8 Incremental Decoder (zero U+FFFD splits across BPE tokens)
// ============================================================================
class Utf8StreamDecoder {
public:
    std::string push(std::string_view bytes);
    std::string flush();
    void reset() { buf_.clear(); }

private:
    std::string buf_;
    std::string emit_complete(bool force_flush);
};

// ============================================================================
// Multi-String Streaming Stop Matcher (exact suffix holdback, O(N * |stops|))
// ============================================================================
class StopMatcher {
public:
    explicit StopMatcher(std::vector<std::string> stops = {});

    // Feed decoded UTF-8 text; returns safe text strictly before any matched stop string.
    std::string push(std::string_view text);
    // Flush held-back suffix on normal EOS (emits nothing if already stopped).
    std::string flush();

    bool stopped() const noexcept { return stopped_; }
    const std::string& matched_stop() const noexcept { return matched_; }

private:
    std::vector<std::string> stops_;
    size_t max_stop_len_ = 0;
    std::string buf_;
    bool stopped_ = false;
    std::string matched_;
};

// ============================================================================
// Unified Chat Render Options, Rendered Conversation & Output Parsing Types
// ============================================================================
struct ChatRenderOptions {
    std::string reasoning_effort;           // Mistral: low/high/max/none; Qwen4: off/low/high/xhigh; DSV4.1: none/low/high/xhigh/max/1..100
    bool has_enable_thinking     = false;
    bool enable_thinking         = false;
    bool default_thinking        = false;
    bool preserve_thinking       = true;    // Qwen4 multi-turn reasoning preservation
    bool drop_thinking           = true;    // DSV4.1 drop prior-turn thinking when no tools
    bool add_generation_prompt   = true;
    bool continue_final_message  = false;
    int32_t thinking_budget      = 0;       // optional hard thinking token budget (0 = unlimited)

    const json::JsonValue* tools           = nullptr;
    const json::JsonValue* tool_choice     = nullptr;
    const json::JsonValue* response_format = nullptr;
};

struct RenderedChat {
    std::vector<int32_t>     unexpanded_tokens;  // 1 placeholder image_token_id per image
    std::vector<std::string> image_urls;         // ordered 1-to-1 with placeholders
    std::string              effective_effort;
    bool                     effective_thinking = false;
    bool                     starts_in_thinking = false;
    int32_t                  sys_anchor_len     = 0; // leading system+tools tokens for PrefixCache
    int32_t                  effective_thinking_budget = 0; // 0 when thinking disabled
    bool                     ok                 = true;
    std::string              error;
};

struct ParsedToolCall {
    int         index = 0;
    std::string id;
    std::string name;
    std::string arguments; // strict RFC 8259 JSON string
};

struct StreamToolCallDelta {
    int         index = 0;
    std::string id;              // non-empty on opening delta for this tool call
    std::string name;            // non-empty on opening delta for this tool call
    std::string arguments_delta; // incremental JSON fragment (always emitted as "" on opening delta!)
    bool        is_opening = false;
};

struct StreamParseDelta {
    std::string                      reasoning_delta;
    std::string                      content_delta;
    std::vector<StreamToolCallDelta> tool_deltas;
};

struct ParsedOutput {
    std::string                 reasoning_content;
    std::string                 content;
    std::vector<ParsedToolCall> tool_calls;
    bool                        saw_reasoning = false;
};

// ============================================================================
// Unified Polymorphic Streaming Output Parser & IChatToolCodec
// ============================================================================
class IStreamOutputParser {
public:
    virtual ~IStreamOutputParser() = default;

    // Preferred token-ID-driven API: unambiguous on Tekken v15, Qwen4 (<think> token IDs!), and DSV4.1!
    virtual StreamParseDelta push_token(int32_t token_id, const ITokenizer& tok) = 0;

    // String-driven API for offline / text-level tests & fallback parsing.
    virtual StreamParseDelta push_text(std::string_view text) = 0;

    // Flush UTF-8, stop-matcher holdback, and finalize any open tool call cleanly.
    virtual StreamParseDelta finish() = 0;

    virtual bool has_tool_calls() const = 0;
    virtual bool saw_reasoning() const = 0;
    virtual bool stopped_by_user_stop() const { return false; }
    virtual const std::vector<ParsedToolCall>& parsed_calls() const = 0;
};

class IChatToolCodec {
public:
    virtual ~IChatToolCodec() = default;

    virtual ModelFamily family() const = 0;

    virtual RenderedChat render_conversation(
        const json::JsonValue& jmsgs,
        const ITokenizer& tok,
        const ChatRenderOptions& opts = {}) const = 0;

    virtual std::unique_ptr<IStreamOutputParser> create_stream_parser(
        const ITokenizer& tok,
        const ChatRenderOptions& opts,
        bool starts_in_thinking,
        uint64_t call_id_seed = 1,
        std::vector<std::string> stop_strings = {}) const = 0;

    virtual ParsedOutput parse_output_tokens(
        const std::vector<int32_t>& ids,
        const ITokenizer& tok,
        const ChatRenderOptions& opts,
        bool starts_in_thinking,
        uint64_t call_id_seed = 1) const;

    // Factory: returns Mistral v15 (kNemoChonk), Qwen4 (kQwen4), or DSV4.1 DSML (kDsv41) codec.
    static std::unique_ptr<IChatToolCodec> create(ModelFamily family);
};

// Convenience helpers for reasoning effort normalization (also unit-tested directly)
std::string resolve_mistral_reasoning_effort(std::string_view requested,
                                             std::string_view default_effort = "high");

} // namespace sybila::proto
