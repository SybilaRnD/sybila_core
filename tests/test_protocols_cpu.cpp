#include "runtime/mini_json.hpp"
#include "sybila/anthropic_proto.hpp"
#include "sybila/responses_proto.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <string_view>
#include <vector>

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
    auto _a = (a); \
    auto _b = (b); \
    if (!(_a == _b)) { \
        ++g_fails; \
        std::fprintf(stderr, "  [FAIL] %s:%d: %s != %s\n", __FILE__, __LINE__, #a, #b); \
    } \
} while (0)

bool parse_json(std::string_view s, sybila::json::JsonValue& out) {
    std::string err;
    return sybila::json::parse(s.data(), s.size(), out, &err);
}

struct SseFrame {
    std::string event;
    std::string data_raw;
    sybila::json::JsonValue data;
};

// Strict SSE parser: enforces `event: <name>\ndata: <single-line valid JSON>\n\n`
bool parse_sse_stream(std::string_view stream, std::vector<SseFrame>& frames) {
    frames.clear();
    size_t pos = 0;
    while (pos < stream.size()) {
        const size_t sep = stream.find("\n\n", pos);
        if (sep == std::string_view::npos) return false;
        const std::string_view block = stream.substr(pos, sep - pos);
        pos = sep + 2;

        const size_t nl = block.find('\n');
        if (nl == std::string_view::npos) return false;
        // Must have exactly 2 lines (no unescaped newline inside JSON data!)
        if (block.find('\n', nl + 1) != std::string_view::npos) return false;
        if (block.find('\r') != std::string_view::npos) return false;

        const std::string_view line1 = block.substr(0, nl);
        const std::string_view line2 = block.substr(nl + 1);
        if (line1.rfind("event: ", 0) != 0 || line2.rfind("data: ", 0) != 0) return false;

        SseFrame f;
        f.event.assign(line1.substr(7));
        f.data_raw.assign(line2.substr(6));
        if (!parse_json(f.data_raw, f.data) || !f.data.is_object()) return false;
        frames.push_back(std::move(f));
    }
    return true;
}

// ============================================================================
// 1. Anthropic /v1/messages Request Translation Tests
// ============================================================================
void test_anthropic_request_basic_and_cache_control() {
    std::printf("[TEST 1] Anthropic /v1/messages request translation, system & cache_control ...\n");
    using namespace sybila::anthropic;

    // 1a. System array with cache_control + thinking + tools + tool_choice + stop_sequences + metadata
    const std::string body = R"({
        "model": "claude-sonnet-4",
        "max_tokens": 2048,
        "system": [
            {"type": "text", "text": "You are a precise engineer."},
            {"type": "text", "text": "Always cite line numbers.", "cache_control": {"type": "ephemeral", "ttl": "5m"}}
        ],
        "messages": [
            {"role": "user", "content": "Inspect main.cpp"},
            {"role": "assistant", "content": [
                {"type": "thinking", "thinking": "Let me read the file first."},
                {"type": "redacted_thinking", "data": "opaque_blob"},
                {"type": "text", "text": "Reading main.cpp now."},
                {"type": "tool_use", "id": "toolu_01", "name": "read_file", "input": {"path": "main.cpp", "line": 10}}
            ]},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "toolu_01", "content": "int main() { return 0; }", "cache_control": {"type": "ephemeral"}},
                {"type": "text", "text": "Explain what it does."}
            ]}
        ],
        "tools": [
            {
                "name": "read_file",
                "description": "Read a source file",
                "input_schema": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}, "line": {"type": "integer"}},
                    "required": ["path"]
                },
                "cache_control": {"type": "ephemeral"}
            }
        ],
        "tool_choice": {"type": "tool", "name": "read_file", "disable_parallel_tool_use": true},
        "thinking": {"type": "enabled", "budget_tokens": 4096},
        "stop_sequences": ["</DONE>", "STOP_HERE"],
        "temperature": 0.6,
        "top_p": 0.9,
        "top_k": 40,
        "stream": true,
        "metadata": {"user_id": "usr_42"}
    })";

    sybila::json::JsonValue root;
    CHECK(parse_json(body, root));

    TranslatedAnthropicRequest out;
    std::string err;
    CHECK(translate_messages_request(root, out, err));
    CHECK(err.empty());

    CHECK_EQ(out.model, std::string("claude-sonnet-4"));
    CHECK_EQ(out.max_tokens, 2048);
    CHECK(out.stream);
    CHECK(out.has_metadata);
    CHECK_EQ(out.metadata_user_id, std::string("usr_42"));
    CHECK(!out.continue_final_message);

    // Cache control tracking: system (idx 0) and tool_result (idx 3)
    CHECK(out.has_cache_control);
    CHECK(out.system_has_cache_control);
    CHECK(out.tools_have_cache_control);
    CHECK_EQ(out.cache_breakpoint_msg_idx, 3);
    CHECK_EQ(out.cache_breakpoint_msg_indices.size(), 2u);
    CHECK_EQ(out.cache_breakpoint_msg_indices[0], 0);
    CHECK_EQ(out.cache_breakpoint_msg_indices[1], 3);
    const auto prefix_msgs = out.build_cache_prefix_messages();
    CHECK(prefix_msgs.is_array() && prefix_msgs.aval.size() == 4u);
    CHECK_EQ(prefix_msgs.aval[3].get("role")->sval, std::string("tool"));

    // Canonical OpenAI messages: [0:system, 1:user, 2:assistant, 3:tool, 4:user]
    CHECK(out.messages.is_array());
    CHECK_EQ(out.messages.aval.size(), 5u);

    CHECK_EQ(out.messages.aval[0].get("role")->sval, std::string("system"));
    CHECK_EQ(out.messages.aval[0].get("content")->sval,
             std::string("You are a precise engineer.\n\nAlways cite line numbers."));

    CHECK_EQ(out.messages.aval[1].get("role")->sval, std::string("user"));
    CHECK_EQ(out.messages.aval[1].get("content")->sval, std::string("Inspect main.cpp"));

    const auto& asst = out.messages.aval[2];
    CHECK_EQ(asst.get("role")->sval, std::string("assistant"));
    CHECK_EQ(asst.get("content")->sval, std::string("Reading main.cpp now."));
    CHECK(asst.get("reasoning_content") != nullptr);
    CHECK_EQ(asst.get("reasoning_content")->sval, std::string("Let me read the file first."));
    const auto* tcs = asst.get("tool_calls");
    CHECK(tcs != nullptr && tcs->is_array() && tcs->aval.size() == 1u);
    CHECK_EQ(tcs->aval[0].get("id")->sval, std::string("toolu_01"));
    CHECK_EQ(tcs->aval[0].get("type")->sval, std::string("function"));
    CHECK_EQ(tcs->aval[0].get("function")->get("name")->sval, std::string("read_file"));
    sybila::json::JsonValue parsed_args;
    CHECK(parse_json(tcs->aval[0].get("function")->get("arguments")->sval, parsed_args));
    CHECK(parsed_args.is_object());
    CHECK_EQ(parsed_args.get("path")->sval, std::string("main.cpp"));
    CHECK_EQ(parsed_args.get("line")->ival, 10);

    CHECK_EQ(out.messages.aval[3].get("role")->sval, std::string("tool"));
    CHECK_EQ(out.messages.aval[3].get("tool_call_id")->sval, std::string("toolu_01"));
    CHECK_EQ(out.messages.aval[3].get("content")->sval, std::string("int main() { return 0; }"));

    CHECK_EQ(out.messages.aval[4].get("role")->sval, std::string("user"));
    CHECK_EQ(out.messages.aval[4].get("content")->sval, std::string("Explain what it does."));

    // Tools translation -> OpenAI function wrapper
    CHECK(out.has_tools);
    CHECK_EQ(out.tools.aval.size(), 1u);
    CHECK_EQ(out.tools.aval[0].get("type")->sval, std::string("function"));
    const auto* tfn = out.tools.aval[0].get("function");
    CHECK(tfn != nullptr);
    CHECK_EQ(tfn->get("name")->sval, std::string("read_file"));
    CHECK_EQ(tfn->get("description")->sval, std::string("Read a source file"));
    CHECK(tfn->get("parameters") != nullptr && tfn->get("parameters")->is_object());

    // tool_choice translation
    CHECK(out.has_tool_choice);
    CHECK(out.disable_parallel_tool_use);
    CHECK(out.tool_choice.is_object());
    CHECK_EQ(out.tool_choice.get("type")->sval, std::string("function"));
    CHECK_EQ(out.tool_choice.get("function")->get("name")->sval, std::string("read_file"));

    // thinking & sampling
    CHECK(out.has_thinking && out.enable_thinking);
    CHECK_EQ(out.thinking_budget, 4096);
    CHECK_EQ(out.stop_sequences.size(), 2u);
    CHECK_EQ(out.stop_sequences[0], std::string("</DONE>"));
    CHECK_EQ(out.stop_sequences[1], std::string("STOP_HERE"));
    CHECK(out.temperature.has_value() && std::fabs(*out.temperature - 0.6f) < 1e-5f);
    CHECK(out.top_p.has_value() && std::fabs(*out.top_p - 0.9f) < 1e-5f);
    CHECK(out.top_k.has_value() && *out.top_k == 40);

    sybila::SamplingParams sp;
    out.apply_sampling_overrides(sp);
    CHECK(std::fabs(sp.temperature - 0.6f) < 1e-5f);
    CHECK(std::fabs(sp.top_p - 0.9f) < 1e-5f);
    CHECK_EQ(sp.top_k, 40);

    sybila::proto::ChatRenderOptions ropts;
    out.fill_chat_render_options(sybila::ModelFamily::kQwen4, ropts);
    CHECK(ropts.tools == &out.tools);
    CHECK(ropts.tool_choice == &out.tool_choice);
    CHECK(ropts.has_enable_thinking && ropts.enable_thinking);
    CHECK_EQ(ropts.thinking_budget, 4096);

    // 1b. Tool choice variants + thinking disabled + max_tokens cap + assistant prefill + string system
    {
        const std::string b2 = R"({
            "max_tokens": 99999999,
            "system": "Brief system prompt",
            "messages": [
                {"role": "user", "content": "Hi"},
                {"role": "assistant", "content": "Hello, "}
            ],
            "tool_choice": {"type": "any"},
            "thinking": {"type": "disabled"},
            "top_k": 0
        })";
        sybila::json::JsonValue r2;
        CHECK(parse_json(b2, r2));
        TranslatedAnthropicRequest o2;
        CHECK(translate_messages_request(r2, o2, err));
        CHECK_EQ(o2.max_tokens, kMaxTokensCap);
        CHECK(o2.continue_final_message);
        CHECK(o2.has_tool_choice && o2.tool_choice.is_string() && o2.tool_choice.sval == "required");
        CHECK(o2.has_thinking && !o2.enable_thinking && o2.thinking_budget == 0);
        CHECK(!o2.has_cache_control && o2.cache_breakpoint_msg_idx == -1);
        sybila::SamplingParams sp2;
        sp2.top_k = 50;
        o2.apply_sampling_overrides(sp2);
        CHECK_EQ(sp2.top_k, -1); // top_k=0 maps cleanly to disabled (-1)
    }

    // 1c. tool_choice auto & none
    for (const char* kind : {"auto", "none"}) {
        const std::string b3 = std::string(R"({"max_tokens":64,"messages":[{"role":"user","content":"x"}],"tool_choice":{"type":")") + kind + R"("}})";
        sybila::json::JsonValue r3;
        CHECK(parse_json(b3, r3));
        TranslatedAnthropicRequest o3;
        CHECK(translate_messages_request(r3, o3, err));
        CHECK(o3.has_tool_choice && o3.tool_choice.is_string() && o3.tool_choice.sval == kind);
    }

    // 1d. Assistant tool_use without text -> content is null
    {
        const std::string b4 = R"({
            "max_tokens": 128,
            "messages": [
                {"role": "user", "content": "check"},
                {"role": "assistant", "content": [
                    {"type": "tool_use", "id": "t1", "name": "ping", "input": {}}
                ]}
            ]
        })";
        sybila::json::JsonValue r4;
        CHECK(parse_json(b4, r4));
        TranslatedAnthropicRequest o4;
        CHECK(translate_messages_request(r4, o4, err));
        CHECK(!o4.continue_final_message);
        CHECK(o4.messages.aval[1].get("content")->is_null());
        CHECK_EQ(o4.messages.aval[1].get("tool_calls")->aval[0].get("function")->get("arguments")->sval, std::string("{}"));
    }
}

// ============================================================================
// 2. Anthropic Multimodal Base64 Validation & SSRF URL Rejection Tests
// ============================================================================
void test_anthropic_multimodal_and_ssrf() {
    std::printf("[TEST 2] Anthropic multimodal base64 allowlist & URL SSRF rejection ...\n");
    using namespace sybila::anthropic;

    // All 4 allowlisted media types (including uppercase normalization + embedded whitespace in b64)
    const char* allowed_mts[] = {"image/png", "image/jpeg", "image/webp", "image/gif", "IMAGE/PNG"};
    const char* expected_mts[] = {"image/png", "image/jpeg", "image/webp", "image/gif", "image/png"};
    for (size_t i = 0; i < 5; ++i) {
        const std::string body =
            std::string(R"({"max_tokens":64,"messages":[{"role":"user","content":[)"
                        R"({"type":"text","text":"Describe:"},)"
                        R"({"type":"image","source":{"type":"base64","media_type":")") +
            allowed_mts[i] + R"(","data":"iVBORw0K\nGg=="}}]}]})";
        sybila::json::JsonValue root;
        CHECK(parse_json(body, root));
        TranslatedAnthropicRequest out;
        std::string err;
        CHECK(translate_messages_request(root, out, err));
        CHECK_EQ(out.image_count, 1u);
        const auto* c = out.messages.aval[0].get("content");
        CHECK(c != nullptr && c->is_array() && c->aval.size() == 2u);
        CHECK_EQ(c->aval[1].get("type")->sval, std::string("image_url"));
        const std::string exp_url = std::string("data:") + expected_mts[i] + ";base64,iVBORw0KGg==";
        CHECK_EQ(c->aval[1].get("image_url")->get("url")->sval, exp_url);
    }

    // Multimodal image inside tool_result array content
    {
        const std::string body = R"({
            "max_tokens": 64,
            "messages": [{"role": "user", "content": [{
                "type": "tool_result",
                "tool_use_id": "t_img",
                "content": [
                    {"type": "text", "text": "Screenshot:"},
                    {"type": "image", "source": {"type": "base64", "media_type": "image/webp", "data": "UklGRg=="}}
                ]
            }]}]
        })";
        sybila::json::JsonValue root;
        CHECK(parse_json(body, root));
        TranslatedAnthropicRequest out;
        std::string err;
        CHECK(translate_messages_request(root, out, err));
        CHECK_EQ(out.image_count, 1u);
        CHECK_EQ(out.messages.aval[0].get("role")->sval, std::string("tool"));
        const auto* tc = out.messages.aval[0].get("content");
        CHECK(tc != nullptr && tc->is_array() && tc->aval.size() == 2u);
        CHECK_EQ(tc->aval[1].get("image_url")->get("url")->sval, std::string("data:image/webp;base64,UklGRg=="));
    }

    // Reject SSRF URL image sources, disallowed MIME types, and invalid base64
    const std::vector<std::string> bad_images = {
        // SSRF URL source
        R"({"max_tokens":64,"messages":[{"role":"user","content":[{"type":"image","source":{"type":"url","url":"http://169.254.169.254/latest/meta-data/"}}]}]})",
        R"({"max_tokens":64,"messages":[{"role":"user","content":[{"type":"image","source":{"type":"url","url":"https://example.com/a.png"}}]}]})",
        R"({"max_tokens":64,"messages":[{"role":"user","content":[{"type":"image","source":{"type":"file","path":"/etc/passwd"}}]}]})",
        // Disallowed MIME types
        R"({"max_tokens":64,"messages":[{"role":"user","content":[{"type":"image","source":{"type":"base64","media_type":"image/svg+xml","data":"AAAA"}}]}]})",
        R"({"max_tokens":64,"messages":[{"role":"user","content":[{"type":"image","source":{"type":"base64","media_type":"text/html","data":"AAAA"}}]}]})",
        R"({"max_tokens":64,"messages":[{"role":"user","content":[{"type":"image","source":{"type":"base64","media_type":"image/png;evil=1","data":"AAAA"}}]}]})",
        // Malformed base64 payloads
        R"({"max_tokens":64,"messages":[{"role":"user","content":[{"type":"image","source":{"type":"base64","media_type":"image/png","data":""}}]}]})",
        R"({"max_tokens":64,"messages":[{"role":"user","content":[{"type":"image","source":{"type":"base64","media_type":"image/png","data":"A"}}]}]})",
        R"({"max_tokens":64,"messages":[{"role":"user","content":[{"type":"image","source":{"type":"base64","media_type":"image/png","data":"not!valid@b64"}}]}]})",
        R"({"max_tokens":64,"messages":[{"role":"user","content":[{"type":"image","source":{"type":"base64","media_type":"image/png","data":"AA=A"}}]}]})",
        R"({"max_tokens":64,"messages":[{"role":"user","content":[{"type":"image","source":{"type":"base64","media_type":"image/png","data":"AAA=="}}]}]})",
        R"({"max_tokens":64,"messages":[{"role":"user","content":[{"type":"image","source":{"type":"base64","media_type":"image/png","data":"A==="}}]}]})",
        // SSRF inside tool_result
        R"({"max_tokens":64,"messages":[{"role":"user","content":[{"type":"tool_result","tool_use_id":"t1","content":[{"type":"image","source":{"type":"url","url":"http://127.0.0.1/secret"}}]}]}]})"
    };
    for (const auto& bad : bad_images) {
        sybila::json::JsonValue root;
        CHECK(parse_json(bad, root));
        TranslatedAnthropicRequest out;
        std::string err;
        CHECK(!translate_messages_request(root, out, err));
        CHECK(!err.empty());
    }

    // Reject > 64 images
    {
        std::string many = R"({"max_tokens":64,"messages":[{"role":"user","content":[)";
        for (int i = 0; i < 65; ++i) {
            if (i > 0) many += ",";
            many += R"({"type":"image","source":{"type":"base64","media_type":"image/png","data":"AAAA"}})";
        }
        many += "]}]}";
        sybila::json::JsonValue root;
        CHECK(parse_json(many, root));
        TranslatedAnthropicRequest out;
        std::string err;
        CHECK(!translate_messages_request(root, out, err));
    }
}

// ============================================================================
// 3. Anthropic Malformed Input Rejection Tests
// ============================================================================
void test_anthropic_malformed_requests() {
    std::printf("[TEST 3] Anthropic malformed request rejection ...\n");
    using namespace sybila::anthropic;

    const std::vector<std::string> bad_reqs = {
        R"([])", // non-object root
        R"({"messages":[{"role":"user","content":"hi"}]})", // missing max_tokens
        R"({"max_tokens":0,"messages":[{"role":"user","content":"hi"}]})", // zero max_tokens
        R"({"max_tokens":-5,"messages":[{"role":"user","content":"hi"}]})", // negative max_tokens
        R"({"max_tokens":12.5,"messages":[{"role":"user","content":"hi"}]})", // float max_tokens
        R"({"max_tokens":"64","messages":[{"role":"user","content":"hi"}]})", // string max_tokens
        R"({"max_tokens":64,"messages":[]})", // empty messages
        R"({"max_tokens":64,"messages":[{"role":"system","content":"nope"}]})", // system inside messages
        R"({"max_tokens":64,"messages":[{"role":"user","content":[]}]})", // empty content array
        R"({"max_tokens":64,"system":[{"type":"image","source":{}}],"messages":[{"role":"user","content":"hi"}]})",
        R"({"max_tokens":64,"system":[{"type":"text","text":"ok","cache_control":{"type":"permanent"}}],"messages":[{"role":"user","content":"hi"}]})",
        R"({"max_tokens":64,"messages":[{"role":"user","content":[{"type":"tool_use","id":"1","name":"f","input":{}}]}]})", // tool_use in user
        R"({"max_tokens":64,"messages":[{"role":"assistant","content":[{"type":"tool_result","tool_use_id":"1","content":"x"}]}]})", // tool_result in assistant
        R"({"max_tokens":64,"messages":[{"role":"assistant","content":[{"type":"tool_use","id":"1","name":"f","input":"not_object"}]}]})", // non-object input
        R"({"max_tokens":64,"messages":[{"role":"user","content":"hi"}],"tools":[{"name":"f"}]})", // missing input_schema
        R"({"max_tokens":64,"messages":[{"role":"user","content":"hi"}],"tool_choice":"auto"})", // string tool_choice
        R"({"max_tokens":64,"messages":[{"role":"user","content":"hi"}],"tool_choice":{"type":"tool"}})", // missing tool name
        R"({"max_tokens":64,"messages":[{"role":"user","content":"hi"}],"thinking":{"type":"enabled"}})", // missing budget_tokens
        R"({"max_tokens":64,"messages":[{"role":"user","content":"hi"}],"thinking":{"type":"enabled","budget_tokens":0}})",
        R"({"max_tokens":64,"messages":[{"role":"user","content":"hi"}],"thinking":{"type":"bogus"}})",
        R"({"max_tokens":64,"messages":[{"role":"user","content":"hi"}],"temperature":-0.1})",
        R"({"max_tokens":64,"messages":[{"role":"user","content":"hi"}],"top_p":0.0})",
        R"({"max_tokens":64,"messages":[{"role":"user","content":"hi"}],"top_p":1.1})",
        R"({"max_tokens":64,"messages":[{"role":"user","content":"hi"}],"top_k":-1})",
        R"({"max_tokens":64,"messages":[{"role":"user","content":"hi"}],"stream":"yes"})",
        R"({"max_tokens":64,"messages":[{"role":"user","content":"hi"}],"stop_sequences":[123]})"
    };

    for (size_t i = 0; i < bad_reqs.size(); ++i) {
        sybila::json::JsonValue root;
        CHECK(parse_json(bad_reqs[i], root));
        TranslatedAnthropicRequest out;
        std::string err;
        CHECK(!translate_messages_request(root, out, err));
        CHECK(!err.empty());
    }
}

// ============================================================================
// 4. Anthropic Non-Streaming Response & SSE Streaming Encoder Tests
// ============================================================================
void test_anthropic_response_and_sse() {
    std::printf("[TEST 4] Anthropic non-streaming JSON & SSE state machine ...\n");
    using namespace sybila::anthropic;

    // 4a. Non-streaming JSON with thinking + text + tool_use (including escaping & malformed args fallback)
    MessagesResponseInput in;
    in.id = make_message_id(101);
    in.model = "Qwen4-35B";
    in.reasoning_content = "Analyze \"quotes\" & line\nbreak\t\x01";
    in.content = "Calling tools with UTF-8: Привет 🚀";
    in.tool_calls = {
        sybila::proto::ParsedToolCall{0, "toolu_a", "get_weather", R"({"city":"Paris","units":"c"})"},
        sybila::proto::ParsedToolCall{1, "toolu_b", "broken_args", R"(not_valid_json)"}
    };
    in.stop_reason = map_stop_reason(sybila::FinishReason::kStop, /*has_tool_calls=*/true, false);
    in.usage = MessagesUsage{512, 88, 384, 128};

    const std::string json_str = build_messages_response_json(in);
    sybila::json::JsonValue resp;
    CHECK(parse_json(json_str, resp));
    CHECK_EQ(resp.get("id")->sval, std::string("msg_101"));
    CHECK_EQ(resp.get("type")->sval, std::string("message"));
    CHECK_EQ(resp.get("role")->sval, std::string("assistant"));
    CHECK_EQ(resp.get("model")->sval, std::string("Qwen4-35B"));
    CHECK_EQ(resp.get("stop_reason")->sval, std::string("tool_use"));
    CHECK(resp.get("stop_sequence")->is_null());

    const auto* content = resp.get("content");
    CHECK(content != nullptr && content->is_array() && content->aval.size() == 4u);
    CHECK_EQ(content->aval[0].get("type")->sval, std::string("thinking"));
    CHECK_EQ(content->aval[0].get("thinking")->sval, in.reasoning_content);
    CHECK_EQ(content->aval[1].get("type")->sval, std::string("text"));
    CHECK_EQ(content->aval[1].get("text")->sval, in.content);
    CHECK_EQ(content->aval[2].get("type")->sval, std::string("tool_use"));
    CHECK_EQ(content->aval[2].get("id")->sval, std::string("toolu_a"));
    CHECK_EQ(content->aval[2].get("name")->sval, std::string("get_weather"));
    CHECK(content->aval[2].get("input")->is_object());
    CHECK_EQ(content->aval[2].get("input")->get("city")->sval, std::string("Paris"));
    CHECK(content->aval[3].get("input")->is_object());
    CHECK_EQ(content->aval[3].get("input")->get("_raw")->sval, std::string("not_valid_json"));

    const auto* usage = resp.get("usage");
    CHECK_EQ(usage->get("input_tokens")->ival, 512);
    CHECK_EQ(usage->get("output_tokens")->ival, 88);
    CHECK_EQ(usage->get("cache_read_input_tokens")->ival, 384);
    CHECK_EQ(usage->get("cache_creation_input_tokens")->ival, 128);

    // Stop-sequence non-streaming response
    {
        MessagesResponseInput s2;
        s2.id = "msg_stop";
        s2.model = "m";
        s2.content = "Hello";
        s2.stop_reason = map_stop_reason(sybila::FinishReason::kStop, false, /*hit_stop_sequence=*/true);
        s2.stop_sequence = "</END>";
        sybila::json::JsonValue r2;
        CHECK(parse_json(build_messages_response_json(s2), r2));
        CHECK_EQ(r2.get("stop_reason")->sval, std::string("stop_sequence"));
        CHECK_EQ(r2.get("stop_sequence")->sval, std::string("</END>"));
        CHECK_EQ(std::string(map_stop_reason(sybila::FinishReason::kLength, false, false)), std::string("max_tokens"));
        CHECK_EQ(std::string(map_stop_reason(sybila::FinishReason::kStop, false, false)), std::string("end_turn"));
    }

    // 4b. Streaming SSE state machine: thinking (idx 0) -> text (idx 1) -> tool_use #0 (idx 2) -> tool_use #1 (idx 3)
    AnthropicSseEncoder sse("msg_sse_1", "DeepSeek-V4.1", /*input_tokens=*/250, /*cache_read=*/200, /*cache_create=*/50);
    std::string stream;
    stream += sse.emit_message_start();
    stream += sse.emit_message_start(); // idempotent, must not duplicate

    sybila::proto::StreamParseDelta d1;
    d1.reasoning_delta = "Step 1:\n";
    stream += sse.push_delta(d1);

    sybila::proto::StreamParseDelta d2;
    d2.reasoning_delta = "Check \"temp\"";
    stream += sse.push_delta(d2);

    sybila::proto::StreamParseDelta d3;
    d3.content_delta = "Sure, checking ";
    stream += sse.push_delta(d3);

    // Combined content + opening tool delta in one StreamParseDelta
    sybila::proto::StreamParseDelta d4;
    d4.content_delta = "now.\n";
    d4.tool_deltas.push_back(sybila::proto::StreamToolCallDelta{0, "toolu_0", "weather", "", true});
    stream += sse.push_delta(d4);

    // Incremental tool_use #0 argument fragments
    sybila::proto::StreamParseDelta d5;
    d5.tool_deltas.push_back(sybila::proto::StreamToolCallDelta{0, "", "", R"({"city":")", false});
    d5.tool_deltas.push_back(sybila::proto::StreamToolCallDelta{0, "", "", R"(Tokyo"})", false});
    stream += sse.push_delta(d5);

    // Second tool_use with inline opening args (Mistral style)
    sybila::proto::StreamParseDelta d6;
    d6.tool_deltas.push_back(sybila::proto::StreamToolCallDelta{1, "toolu_1", "clock", R"({"tz":"JST"})", true});
    stream += sse.push_delta(d6);

    stream += sse.finish("tool_use", 42);
    stream += sse.finish("end_turn", 99); // post-finish must be no-op

    CHECK(sse.started() && sse.finished());
    CHECK_EQ(sse.blocks_opened(), 4);

    std::vector<SseFrame> frames;
    CHECK(parse_sse_stream(stream, frames));

    // Expected exact frame sequence (18 frames):
    // 0: message_start
    // 1: content_block_start (0, thinking)
    // 2: content_block_delta (0, thinking_delta)
    // 3: content_block_delta (0, thinking_delta)
    // 4: content_block_stop  (0)
    // 5: content_block_start (1, text)
    // 6: content_block_delta (1, text_delta)
    // 7: content_block_delta (1, text_delta)
    // 8: content_block_stop  (1)
    // 9: content_block_start (2, tool_use toolu_0)
    // 10: content_block_delta (2, input_json_delta)
    // 11: content_block_delta (2, input_json_delta)
    // 12: content_block_stop  (2)
    // 13: content_block_start (3, tool_use toolu_1)
    // 14: content_block_delta (3, input_json_delta)
    // 15: content_block_stop  (3)
    // 16: message_delta
    // 17: message_stop
    CHECK_EQ(frames.size(), 18u);
    for (const auto& f : frames) {
        CHECK_EQ(f.event, f.data.get("type")->sval);
    }
    CHECK_EQ(frames[0].event, std::string("message_start"));
    CHECK_EQ(frames[0].data.get("message")->get("usage")->get("input_tokens")->ival, 250);
    CHECK_EQ(frames[0].data.get("message")->get("usage")->get("cache_read_input_tokens")->ival, 200);
    CHECK_EQ(frames[0].data.get("message")->get("usage")->get("cache_creation_input_tokens")->ival, 50);

    // Reconstruct blocks from SSE deltas
    std::string rec_think, rec_text, rec_args0, rec_args1;
    for (const auto& f : frames) {
        if (f.event == "content_block_delta") {
            const int idx = static_cast<int>(f.data.get("index")->ival);
            const auto* dl = f.data.get("delta");
            const std::string& dt = dl->get("type")->sval;
            if (idx == 0 && dt == "thinking_delta") rec_think += dl->get("thinking")->sval;
            else if (idx == 1 && dt == "text_delta") rec_text += dl->get("text")->sval;
            else if (idx == 2 && dt == "input_json_delta") rec_args0 += dl->get("partial_json")->sval;
            else if (idx == 3 && dt == "input_json_delta") rec_args1 += dl->get("partial_json")->sval;
        }
    }
    CHECK_EQ(rec_think, std::string("Step 1:\nCheck \"temp\""));
    CHECK_EQ(rec_text, std::string("Sure, checking now.\n"));
    CHECK_EQ(rec_args0, std::string(R"({"city":"Tokyo"})"));
    CHECK_EQ(rec_args1, std::string(R"({"tz":"JST"})"));

    CHECK_EQ(frames[9].data.get("content_block")->get("name")->sval, std::string("weather"));
    CHECK(frames[9].data.get("content_block")->get("input")->is_object());
    CHECK_EQ(frames[13].data.get("content_block")->get("id")->sval, std::string("toolu_1"));
    CHECK_EQ(frames[16].event, std::string("message_delta"));
    CHECK_EQ(frames[16].data.get("delta")->get("stop_reason")->sval, std::string("tool_use"));
    CHECK_EQ(frames[16].data.get("usage")->get("output_tokens")->ival, 42);
    CHECK_EQ(frames[17].event, std::string("message_stop"));

    // Empty stream + ping + error helpers
    AnthropicSseEncoder empty_sse("msg_empty", "m", 10);
    std::vector<SseFrame> empty_frames;
    CHECK(parse_sse_stream(empty_sse.finish("end_turn", 0), empty_frames));
    CHECK_EQ(empty_frames.size(), 3u);
    CHECK_EQ(empty_frames[0].event, std::string("message_start"));
    CHECK_EQ(empty_frames[1].event, std::string("message_delta"));
    CHECK_EQ(empty_frames[2].event, std::string("message_stop"));

    std::vector<SseFrame> aux_frames;
    CHECK(parse_sse_stream(AnthropicSseEncoder::emit_ping() +
                           AnthropicSseEncoder::emit_error("overloaded_error", "busy"),
                           aux_frames));
    CHECK_EQ(aux_frames.size(), 2u);
    CHECK_EQ(aux_frames[0].event, std::string("ping"));
    CHECK_EQ(aux_frames[1].event, std::string("error"));
    CHECK_EQ(aux_frames[1].data.get("error")->get("type")->sval, std::string("overloaded_error"));
}

// ============================================================================
// 5. OpenAI Responses (/v1/responses) Request Translation Tests
// ============================================================================
void test_responses_request_translation() {
    std::printf("[TEST 5] OpenAI /v1/responses request translation, tools, text.format & reasoning ...\n");
    using namespace sybila::responses;

    // 5a. Simple string input + instructions + json_object
    {
        const std::string body = R"({
            "model": "NemoChonk-95B",
            "instructions": "Respond concisely in JSON.",
            "input": "List 2 colors",
            "max_output_tokens": 512,
            "text": {"format": {"type": "json_object"}},
            "reasoning": {"effort": "high", "budget_tokens": 2048, "summary": "detailed"},
            "temperature": 0.4,
            "top_p": 0.95,
            "stream": true,
            "store": false
        })";
        sybila::json::JsonValue root;
        CHECK(parse_json(body, root));
        TranslatedResponsesRequest out;
        std::string err;
        CHECK(translate_responses_request(root, out, err));
        CHECK(err.empty());
        CHECK_EQ(out.model, std::string("NemoChonk-95B"));
        CHECK_EQ(out.max_output_tokens, 512);
        CHECK(out.has_max_output_tokens);
        CHECK(out.stream);
        CHECK(out.has_store && !out.store);
        CHECK_EQ(out.messages.aval.size(), 2u);
        CHECK_EQ(out.messages.aval[0].get("role")->sval, std::string("system"));
        CHECK_EQ(out.messages.aval[0].get("content")->sval, std::string("Respond concisely in JSON."));
        CHECK_EQ(out.messages.aval[1].get("role")->sval, std::string("user"));
        CHECK_EQ(out.messages.aval[1].get("content")->sval, std::string("List 2 colors"));
        CHECK(out.has_response_format);
        CHECK_EQ(out.response_format.get("type")->sval, std::string("json_object"));
        CHECK_EQ(out.reasoning_effort, std::string("high"));
        CHECK(out.has_enable_thinking && out.enable_thinking);
        CHECK_EQ(out.thinking_budget, 2048);
        CHECK_EQ(out.reasoning_summary, std::string("detailed"));
    }

    // 5b. Full agentic multi-item input + flattened & nested tools + json_schema + multimodal input_image
    {
        const std::string body = R"({
            "model": "Qwen4-35B",
            "instructions": "You are an agent.",
            "input": [
                {"role": "developer", "content": "Prefer SI units."},
                {"type": "message", "role": "user", "content": [
                    {"type": "input_text", "text": "What is in this image?"},
                    {"type": "input_image", "image_url": "DATA:IMAGE/PNG;BASE64,iVBORw0K"}
                ]},
                {"type": "reasoning", "summary": [{"type": "summary_text", "text": "Looks like a chart."}]},
                {"type": "message", "role": "assistant", "content": [
                    {"type": "output_text", "text": "Checking telemetry."}
                ]},
                {"type": "function_call", "call_id": "call_1", "name": "fetch_metric", "arguments": "{\"id\":1}"},
                {"type": "function_call", "call_id": "call_2", "name": "fetch_metric", "arguments": {"id": 2}},
                {"type": "function_call_output", "call_id": "call_1", "output": "42.0"},
                {"type": "function_call_output", "call_id": "call_2", "output": [
                    {"type": "input_text", "text": "snapshot"},
                    {"type": "input_image", "image_url": {"url": "data:image/jpeg;base64,/9j/4AAQ"}}
                ]}
            ],
            "tools": [
                {
                    "type": "function",
                    "name": "fetch_metric",
                    "description": "Flattened Responses tool",
                    "parameters": {"type": "object", "properties": {"id": {"type": "integer"}}},
                    "strict": true
                },
                {
                    "type": "function",
                    "function": {
                        "name": "legacy_nested",
                        "description": "Nested Chat Completions tool",
                        "parameters": {"type": "object", "properties": {}}
                    }
                }
            ],
            "tool_choice": {"type": "function", "name": "fetch_metric"},
            "text": {
                "format": {
                    "type": "json_schema",
                    "name": "metric_report",
                    "strict": true,
                    "schema": {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]}
                }
            }
        })";
        sybila::json::JsonValue root;
        CHECK(parse_json(body, root));
        TranslatedResponsesRequest out;
        std::string err;
        CHECK(translate_responses_request(root, out, err));
        CHECK(err.empty());

        // Messages: [0:system(instructions), 1:system(developer), 2:user(text+img),
        //            3:assistant(reasoning+content+2 merged tool_calls), 4:tool(call_1), 5:tool(call_2)]
        CHECK_EQ(out.messages.aval.size(), 6u);
        CHECK_EQ(out.image_count, 2u);
        CHECK_EQ(out.messages.aval[0].get("role")->sval, std::string("system"));
        CHECK_EQ(out.messages.aval[1].get("role")->sval, std::string("system"));
        CHECK_EQ(out.messages.aval[2].get("content")->aval[1].get("image_url")->get("url")->sval,
                 std::string("data:image/png;base64,iVBORw0K"));

        const auto& asst = out.messages.aval[3];
        CHECK_EQ(asst.get("role")->sval, std::string("assistant"));
        CHECK_EQ(asst.get("reasoning_content")->sval, std::string("Looks like a chart."));
        CHECK_EQ(asst.get("content")->sval, std::string("Checking telemetry."));
        CHECK_EQ(asst.get("tool_calls")->aval.size(), 2u);
        CHECK_EQ(asst.get("tool_calls")->aval[0].get("id")->sval, std::string("call_1"));
        CHECK_EQ(asst.get("tool_calls")->aval[1].get("id")->sval, std::string("call_2"));
        CHECK_EQ(asst.get("tool_calls")->aval[1].get("function")->get("arguments")->sval, std::string("{\"id\":2}"));

        CHECK_EQ(out.messages.aval[4].get("role")->sval, std::string("tool"));
        CHECK_EQ(out.messages.aval[4].get("tool_call_id")->sval, std::string("call_1"));
        CHECK_EQ(out.messages.aval[4].get("content")->sval, std::string("42.0"));
        CHECK_EQ(out.messages.aval[5].get("role")->sval, std::string("tool"));
        CHECK_EQ(out.messages.aval[5].get("content")->aval[1].get("image_url")->get("url")->sval,
                 std::string("data:image/jpeg;base64,/9j/4AAQ"));

        // Both flattened and nested tools canonicalized to nested OpenAI form
        CHECK(out.has_tools && out.tools.aval.size() == 2u);
        CHECK_EQ(out.tools.aval[0].get("function")->get("name")->sval, std::string("fetch_metric"));
        CHECK(out.tools.aval[0].get("function")->get("strict")->bval);
        CHECK_EQ(out.tools.aval[1].get("function")->get("name")->sval, std::string("legacy_nested"));

        // Flattened tool_choice canonicalized to nested OpenAI form
        CHECK(out.has_tool_choice);
        CHECK_EQ(out.tool_choice.get("type")->sval, std::string("function"));
        CHECK_EQ(out.tool_choice.get("function")->get("name")->sval, std::string("fetch_metric"));

        // Flattened text.format json_schema canonicalized to response_format.json_schema.schema
        CHECK(out.has_response_format);
        CHECK_EQ(out.response_format.get("type")->sval, std::string("json_schema"));
        const auto* js = out.response_format.get("json_schema");
        CHECK(js != nullptr && js->is_object());
        CHECK_EQ(js->get("name")->sval, std::string("metric_report"));
        CHECK(js->get("strict")->bval);
        CHECK(js->get("schema") != nullptr && js->get("schema")->is_object());

        sybila::proto::ChatRenderOptions ropts;
        out.fill_chat_render_options(sybila::ModelFamily::kNemoChonk, ropts);
        CHECK(ropts.tools == &out.tools);
        CHECK(ropts.tool_choice == &out.tool_choice);
        CHECK(ropts.response_format == &out.response_format);
    }

    // 5b2. Family-aware reasoning_effort normalization across Qwen4, NemoChonk, and DSV4.1
    {
        auto check_effort = [](const char* req_eff, const char* exp_q4, const char* exp_nc, const char* exp_ds) {
            const std::string b = std::string(R"({"input":"hi","reasoning":{"effort":)") + req_eff + "}}";
            sybila::json::JsonValue r;
            CHECK(parse_json(b, r));
            TranslatedResponsesRequest o;
            std::string e;
            CHECK(translate_responses_request(r, o, e));
            sybila::proto::ChatRenderOptions q4, nc, ds;
            o.fill_chat_render_options(sybila::ModelFamily::kQwen4, q4);
            o.fill_chat_render_options(sybila::ModelFamily::kNemoChonk, nc);
            o.fill_chat_render_options(sybila::ModelFamily::kDsv41, ds);
            CHECK_EQ(q4.reasoning_effort, std::string(exp_q4));
            CHECK_EQ(nc.reasoning_effort, std::string(exp_nc));
            CHECK_EQ(ds.reasoning_effort, std::string(exp_ds));
        };
        check_effort(R"("none")",    "off",   "none", "none");
        check_effort(R"("off")",     "off",   "none", "none");
        check_effort(R"("minimal")", "low",   "low",  "minimal");
        check_effort(R"("medium")",  "high",  "high", "medium");
        check_effort(R"("max")",     "xhigh", "max",  "max");
        check_effort(R"(85)",        "xhigh", "max",  "85");
        check_effort(R"(20)",        "low",   "low",  "20");
    }

    // 5c. SSRF & malformed Responses request rejection
    const std::vector<std::string> bad_resp_reqs = {
        R"({})", // missing input
        R"({"input":[]})", // empty input array
        R"({"input":123})", // invalid input type
        R"({"input":"hi","max_output_tokens":0})",
        R"({"input":"hi","max_output_tokens":-1})",
        R"({"input":"hi","max_output_tokens":1.5})",
        // SSRF image URLs
        R"({"input":[{"role":"user","content":[{"type":"input_image","image_url":"http://169.254.169.254/"}]}]})",
        R"({"input":[{"role":"user","content":[{"type":"input_image","image_url":"https://evil.test/x.png"}]}]})",
        R"({"input":[{"role":"user","content":[{"type":"input_image","image_url":"file:///etc/passwd"}]}]})",
        R"({"input":[{"role":"user","content":[{"type":"input_image","image_url":"/etc/shadow"}]}]})",
        R"({"input":[{"role":"user","content":[{"type":"input_image","image_url":"data:image/svg+xml;base64,AAAA"}]}]})",
        R"({"input":[{"role":"user","content":[{"type":"input_image","image_url":"data:image/png,raw"}]}]})",
        R"({"input":[{"role":"user","content":[{"type":"input_image","image_url":"data:image/png;base64,bad!"}]}]})",
        R"({"input":[{"role":"user","content":[{"type":"input_image","file_id":"file-123"}]}]})",
        // Image in system/developer message
        R"({"input":[{"role":"developer","content":[{"type":"input_image","image_url":"data:image/png;base64,AAAA"}]}]})",
        // Malformed function_call / function_call_output / tools / text.format / reasoning
        R"({"input":[{"type":"function_call","name":"f","arguments":"{}"}]})", // missing call_id
        R"({"input":[{"type":"function_call_output","call_id":"c1"}]})", // missing output
        R"({"input":"hi","tools":[{"type":"web_search_preview"}]})",
        R"({"input":"hi","tool_choice":"bogus"})",
        R"({"input":"hi","text":{"format":{"type":"json_schema","name":"x"}}})", // missing schema
        R"({"input":"hi","reasoning":{"effort":"none","budget_tokens":100}})", // conflict
        R"({"input":"hi","reasoning":{"effort":"turbo"}})",
        R"({"input":"hi","reasoning":{"budget_tokens":-5}})",
        R"({"input":"hi","temperature":-1})",
        R"({"input":"hi","top_p":0.0})",
        R"({"input":"hi","store":"yes"})"
    };
    for (const auto& bad : bad_resp_reqs) {
        sybila::json::JsonValue root;
        CHECK(parse_json(bad, root));
        TranslatedResponsesRequest out;
        std::string err;
        CHECK(!translate_responses_request(root, out, err));
        CHECK(!err.empty());
    }
}

// ============================================================================
// 6. OpenAI Responses Non-Streaming JSON & SSE Streaming Encoder Tests
// ============================================================================
void test_responses_build_and_sse() {
    std::printf("[TEST 6] OpenAI /v1/responses non-streaming JSON & SSE state machine ...\n");
    using namespace sybila::responses;

    // 6a. Non-streaming completed response with reasoning + message + function_call + cached_tokens
    ResponsesBuildInput in;
    in.id = make_response_id(77);
    in.created_at = 1767225600;
    in.model = "DeepSeek-V4.1-Flash";
    in.status = map_response_status(sybila::FinishReason::kStop, true, false);
    in.reasoning_content = "Plan:\n1. Call \"search\"";
    in.content = "Searching for \"C++20\"...\nDone!";
    in.tool_calls = {
        sybila::proto::ParsedToolCall{0, "call_xyz", "search", R"({"q":"C++20"})"}
    };
    in.usage = ResponsesUsage{/*input=*/1000, /*cached=*/768, /*output=*/120, /*reasoning=*/45};

    const std::string json_str = build_responses_json(in);
    sybila::json::JsonValue resp;
    CHECK(parse_json(json_str, resp));
    CHECK_EQ(resp.get("id")->sval, std::string("resp_77"));
    CHECK_EQ(resp.get("object")->sval, std::string("response"));
    CHECK_EQ(resp.get("created_at")->ival, 1767225600);
    CHECK_EQ(resp.get("status")->sval, std::string("completed"));
    CHECK(resp.get("error")->is_null());
    CHECK(resp.get("incomplete_details")->is_null());
    CHECK_EQ(resp.get("model")->sval, std::string("DeepSeek-V4.1-Flash"));
    CHECK_EQ(resp.get("output_text")->sval, in.content);

    const auto* output = resp.get("output");
    CHECK(output != nullptr && output->is_array() && output->aval.size() == 3u);
    CHECK_EQ(output->aval[0].get("type")->sval, std::string("reasoning"));
    CHECK_EQ(output->aval[0].get("summary")->aval[0].get("type")->sval, std::string("summary_text"));
    CHECK_EQ(output->aval[0].get("summary")->aval[0].get("text")->sval, in.reasoning_content);

    CHECK_EQ(output->aval[1].get("type")->sval, std::string("message"));
    CHECK_EQ(output->aval[1].get("role")->sval, std::string("assistant"));
    CHECK_EQ(output->aval[1].get("content")->aval[0].get("type")->sval, std::string("output_text"));
    CHECK_EQ(output->aval[1].get("content")->aval[0].get("text")->sval, in.content);

    CHECK_EQ(output->aval[2].get("type")->sval, std::string("function_call"));
    CHECK_EQ(output->aval[2].get("call_id")->sval, std::string("call_xyz"));
    CHECK_EQ(output->aval[2].get("name")->sval, std::string("search"));
    CHECK_EQ(output->aval[2].get("arguments")->sval, std::string(R"({"q":"C++20"})"));

    const auto* usage = resp.get("usage");
    CHECK_EQ(usage->get("input_tokens")->ival, 1000);
    CHECK_EQ(usage->get("input_tokens_details")->get("cached_tokens")->ival, 768);
    CHECK_EQ(usage->get("output_tokens")->ival, 120);
    CHECK_EQ(usage->get("output_tokens_details")->get("reasoning_tokens")->ival, 45);
    CHECK_EQ(usage->get("total_tokens")->ival, 1120);

    // 6b. Incomplete response
    {
        ResponsesBuildInput inc;
        inc.id = "resp_inc";
        inc.model = "m";
        inc.status = map_response_status(sybila::FinishReason::kLength, false, false);
        inc.content = "Truncated...";
        sybila::json::JsonValue r2;
        CHECK(parse_json(build_responses_json(inc), r2));
        CHECK_EQ(r2.get("status")->sval, std::string("incomplete"));
        CHECK_EQ(r2.get("incomplete_details")->get("reason")->sval, std::string("max_output_tokens"));
    }

    // 6c. Streaming SSE state machine: reasoning -> message -> function_call -> completed
    ResponsesSseEncoder sse("resp_sse_1", "Qwen4-35B", 1767225700);
    std::string stream;
    stream += sse.emit_created();

    sybila::proto::StreamParseDelta d1;
    d1.reasoning_delta = "Think A\n";
    stream += sse.push_delta(d1);

    sybila::proto::StreamParseDelta d2;
    d2.reasoning_delta = "Think B";
    stream += sse.push_delta(d2);

    sybila::proto::StreamParseDelta d3;
    d3.content_delta = "Hello \"world\"";
    stream += sse.push_delta(d3);

    sybila::proto::StreamParseDelta d4;
    d4.content_delta = "!\t\x07";
    d4.tool_deltas.push_back(sybila::proto::StreamToolCallDelta{0, "call_0", "lookup", "", true});
    stream += sse.push_delta(d4);

    sybila::proto::StreamParseDelta d5;
    d5.tool_deltas.push_back(sybila::proto::StreamToolCallDelta{0, "", "", R"({"k":)", false});
    d5.tool_deltas.push_back(sybila::proto::StreamToolCallDelta{0, "", "", R"(123})", false});
    stream += sse.push_delta(d5);

    ResponsesUsage u{400, 320, 60, 20};
    stream += sse.finish(u, "completed");
    stream += sse.finish(u, "completed"); // idempotent no-op

    CHECK(sse.started() && sse.finished());
    CHECK_EQ(sse.output_items_opened(), 3);

    std::vector<SseFrame> frames;
    CHECK(parse_sse_stream(stream, frames));
    CHECK(frames.size() >= 14u);

    // Check monotonic sequence_number (0..N-1) and event == data.type
    for (size_t i = 0; i < frames.size(); ++i) {
        CHECK_EQ(frames[i].event, frames[i].data.get("type")->sval);
        CHECK_EQ(frames[i].data.get("sequence_number")->ival, static_cast<int64_t>(i));
    }

    CHECK_EQ(frames.front().event, std::string("response.created"));
    CHECK_EQ(frames.back().event, std::string("response.completed"));

    // Verify all required delta & item events appeared and reconstruct payload
    int n_added = 0, n_done = 0;
    std::string rec_r, rec_t, rec_a;
    for (const auto& f : frames) {
        if (f.event == "response.output_item.added") ++n_added;
        else if (f.event == "response.output_item.done") ++n_done;
        else if (f.event == "response.reasoning_summary_text.delta") rec_r += f.data.get("delta")->sval;
        else if (f.event == "response.output_text.delta") rec_t += f.data.get("delta")->sval;
        else if (f.event == "response.function_call_arguments.delta") rec_a += f.data.get("delta")->sval;
    }
    CHECK_EQ(n_added, 3);
    CHECK_EQ(n_done, 3);
    CHECK_EQ(rec_r, std::string("Think A\nThink B"));
    CHECK_EQ(rec_t, std::string("Hello \"world\"!\t\x07"));
    CHECK_EQ(rec_a, std::string(R"({"k":123})"));

    // Verify final response.completed payload carries complete output + usage + cached_tokens
    const auto* fin_resp = frames.back().data.get("response");
    CHECK(fin_resp != nullptr);
    CHECK_EQ(fin_resp->get("status")->sval, std::string("completed"));
    CHECK_EQ(fin_resp->get("output")->aval.size(), 3u);
    CHECK_EQ(fin_resp->get("output_text")->sval, std::string("Hello \"world\"!\t\x07"));
    CHECK_EQ(fin_resp->get("usage")->get("input_tokens")->ival, 400);
    CHECK_EQ(fin_resp->get("usage")->get("input_tokens_details")->get("cached_tokens")->ival, 320);
    CHECK_EQ(fin_resp->get("usage")->get("output_tokens")->ival, 60);
    CHECK_EQ(fin_resp->get("usage")->get("total_tokens")->ival, 460);

    // 6d. Incomplete SSE stream
    ResponsesSseEncoder inc_sse("resp_sse_inc", "m", 10);
    std::string inc_stream = inc_sse.push_text("Partial");
    inc_stream += inc_sse.finish(ResponsesUsage{10, 8, 5, 0}, "incomplete");
    std::vector<SseFrame> inc_frames;
    CHECK(parse_sse_stream(inc_stream, inc_frames));
    CHECK_EQ(inc_frames.back().event, std::string("response.incomplete"));
    CHECK_EQ(inc_frames.back().data.get("response")->get("status")->sval, std::string("incomplete"));
    CHECK_EQ(inc_frames.back().data.get("response")->get("incomplete_details")->get("reason")->sval,
             std::string("max_output_tokens"));
    CHECK_EQ(inc_frames.back().data.get("response")->get("usage")->get("input_tokens_details")->get("cached_tokens")->ival, 8);
}

} // namespace

int main() {
    std::printf("=== sybila_core Protocol Codecs CPU Tests (Anthropic /v1/messages & OpenAI /v1/responses) ===\n");
    test_anthropic_request_basic_and_cache_control();
    test_anthropic_multimodal_and_ssrf();
    test_anthropic_malformed_requests();
    test_anthropic_response_and_sse();
    test_responses_request_translation();
    test_responses_build_and_sse();

    std::printf("\nResult: %d/%d checks PASSED (%d failed)\n", g_checks - g_fails, g_checks, g_fails);
    return (g_fails == 0) ? 0 : 1;
}
