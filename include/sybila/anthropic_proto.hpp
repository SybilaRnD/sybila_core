#pragma once

#include "runtime/mini_json.hpp"
#include "sybila/chat_tools.hpp"
#include "sybila/types.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace sybila::anthropic {

// ============================================================================
// Anthropic Messages API (/v1/messages) Protocol Codec (Pure C++20 Header-Only)
// Zero external deps, zero GPU deps, zero link deps, 100% IChatToolCodec-ready.
// ============================================================================

constexpr int32_t kMaxTokensCap           = 1048576;
constexpr int32_t kMaxThinkingBudgetCap   = 1000000;
constexpr size_t  kMaxStopSequences       = 64;
constexpr size_t  kMaxImagesPerRequest    = 64;
constexpr size_t  kMaxRawImageBytes       = 128ULL * 1024ULL * 1024ULL;

namespace detail {

inline std::string to_lower_ascii(std::string_view s) {
    std::string out(s.size(), '\0');
    for (size_t i = 0; i < s.size(); ++i) {
        out[i] = static_cast<char>(std::tolower(static_cast<unsigned char>(s[i])));
    }
    return out;
}

inline void escape_json_string(std::string_view s, std::string& out) {
    out.reserve(out.size() + s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b";  break;
            case '\f': out += "\\f";  break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:
                if (c < 0x20u) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
}

inline std::string json_quote(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 4);
    out.push_back('"');
    escape_json_string(s, out);
    out.push_back('"');
    return out;
}

inline void append_json_double(double d, std::string& out) {
    if (!std::isfinite(d)) {
        out += "null";
        return;
    }
    if (d == 0.0) {
        out += std::signbit(d) ? "-0.0" : "0.0";
        return;
    }
    char buf[64];
    static constexpr const char* kFmts[] = {"%.15g", "%.16g", "%.17g"};
    bool matched = false;
    for (const char* fmt : kFmts) {
        std::snprintf(buf, sizeof(buf), fmt, d);
        char* ep = nullptr;
        if (std::strtod(buf, &ep) == d && ep != buf) {
            matched = true;
            break;
        }
    }
    if (!matched) std::snprintf(buf, sizeof(buf), "%.17g", d);
    out += buf;
    if (!std::strchr(buf, '.') && !std::strchr(buf, 'e') && !std::strchr(buf, 'E')) {
        out += ".0";
    }
}

inline void serialize_json(const json::JsonValue& v, std::string& out) {
    using T = json::JsonValue::Type;
    switch (v.type) {
        case T::Null: out += "null"; break;
        case T::Bool: out += v.bval ? "true" : "false"; break;
        case T::Int:
            if (v.is_u64_overflow) out += std::to_string(static_cast<uint64_t>(v.ival));
            else out += std::to_string(v.ival);
            break;
        case T::Double: append_json_double(v.dval, out); break;
        case T::String:
            out.push_back('"');
            escape_json_string(v.sval, out);
            out.push_back('"');
            break;
        case T::Array:
            out.push_back('[');
            for (size_t i = 0; i < v.aval.size(); ++i) {
                if (i > 0) out.push_back(',');
                serialize_json(v.aval[i], out);
            }
            out.push_back(']');
            break;
        case T::Object: {
            out.push_back('{');
            std::vector<const std::string*> keys;
            keys.reserve(v.oval.size());
            if (v.okeys.size() == v.oval.size()) {
                for (const auto& k : v.okeys) {
                    if (v.oval.find(k) != v.oval.end()) keys.push_back(&k);
                }
            }
            if (keys.size() != v.oval.size()) {
                keys.clear();
                for (const auto& kv : v.oval) keys.push_back(&kv.first);
                std::sort(keys.begin(), keys.end(),
                          [](const std::string* a, const std::string* b) { return *a < *b; });
            }
            for (size_t i = 0; i < keys.size(); ++i) {
                if (i > 0) out.push_back(',');
                out.push_back('"');
                escape_json_string(*keys[i], out);
                out += "\":";
                serialize_json(v.oval.at(*keys[i]), out);
            }
            out.push_back('}');
            break;
        }
    }
}

inline std::string serialize_json(const json::JsonValue& v) {
    std::string out;
    serialize_json(v, out);
    return out;
}

inline json::JsonValue make_null() {
    json::JsonValue v;
    v.type = json::JsonValue::Type::Null;
    return v;
}

inline json::JsonValue make_string(std::string s) {
    json::JsonValue v;
    v.type = json::JsonValue::Type::String;
    v.sval = std::move(s);
    return v;
}

inline json::JsonValue make_array() {
    json::JsonValue v;
    v.type = json::JsonValue::Type::Array;
    return v;
}

inline json::JsonValue make_object() {
    json::JsonValue v;
    v.type = json::JsonValue::Type::Object;
    return v;
}

inline void obj_set(json::JsonValue& obj, std::string key, json::JsonValue val) {
    if (obj.oval.find(key) == obj.oval.end()) {
        obj.okeys.push_back(key);
    }
    obj.oval.insert_or_assign(std::move(key), std::move(val));
}

inline bool is_allowed_image_media_type(std::string_view mt, std::string& normalized) {
    normalized = to_lower_ascii(mt);
    return normalized == "image/png"  ||
           normalized == "image/jpeg" ||
           normalized == "image/webp" ||
           normalized == "image/gif";
}

inline bool validate_base64_payload(std::string_view data, std::string& clean_out, std::string& err) {
    static constexpr std::array<int8_t, 256> kTable = []() {
        std::array<int8_t, 256> t{};
        for (int i = 0; i < 256; ++i) t[static_cast<size_t>(i)] = -1;
        for (int c = 'A'; c <= 'Z'; ++c) t[static_cast<size_t>(c)] = 1;
        for (int c = 'a'; c <= 'z'; ++c) t[static_cast<size_t>(c)] = 1;
        for (int c = '0'; c <= '9'; ++c) t[static_cast<size_t>(c)] = 1;
        t[static_cast<unsigned char>('+')] = 1;
        t[static_cast<unsigned char>('/')] = 1;
        t[static_cast<unsigned char>('-')] = 1;
        t[static_cast<unsigned char>('_')] = 1;
        t[static_cast<unsigned char>('=')] = 2;
        return t;
    }();

    clean_out.clear();
    clean_out.reserve(data.size());
    size_t data_chars = 0;
    size_t pad_chars  = 0;
    for (char ch : data) {
        const unsigned char uc = static_cast<unsigned char>(ch);
        if (uc == ' ' || uc == '\t' || uc == '\r' || uc == '\n') continue;
        const int8_t cls = kTable[uc];
        if (cls == 2) {
            ++pad_chars;
            if (pad_chars > 2) {
                err = "Invalid base64 image data: excessive padding";
                return false;
            }
            clean_out.push_back('=');
            continue;
        }
        if (cls != 1 || pad_chars > 0) {
            err = "Invalid base64 character in image source.data";
            return false;
        }
        ++data_chars;
        clean_out.push_back(ch);
        // Quick anti-DoS cap: 4 base64 chars -> 3 decoded bytes
        if ((data_chars / 4u) * 3u > kMaxRawImageBytes) {
            err = "Base64 image payload exceeds 128 MiB limit";
            return false;
        }
    }
    if (data_chars < 2 || (data_chars % 4u) == 1u) {
        err = "Invalid or empty base64 image payload";
        return false;
    }
    if (pad_chars > 0 && ((data_chars + pad_chars) % 4u) != 0u) {
        err = "Invalid base64 padding alignment in image source.data";
        return false;
    }
    const size_t decoded_bytes = (data_chars / 4u) * 3u +
                                 ((data_chars % 4u == 2u) ? 1u : (data_chars % 4u == 3u ? 2u : 0u));
    if (decoded_bytes == 0 || decoded_bytes > kMaxRawImageBytes) {
        err = "Base64 image decoded size out of bounds";
        return false;
    }
    return true;
}

// Validate optional Anthropic cache_control object: {"type": "ephemeral", "ttl"?: "5m"|"1h"}
inline bool check_cache_control(const json::JsonValue& obj, bool& seen_cc, std::string& err) {
    const auto* jcc = obj.get("cache_control");
    if (!jcc || jcc->is_null()) return true;
    if (!jcc->is_object()) {
        err = "'cache_control' must be a JSON object";
        return false;
    }
    const auto* jt = jcc->get("type");
    if (!jt || !jt->is_string() || jt->sval != "ephemeral") {
        err = "'cache_control.type' must be \"ephemeral\"";
        return false;
    }
    if (const auto* jttl = jcc->get("ttl"); jttl && !jttl->is_null()) {
        if (!jttl->is_string() || (jttl->sval != "5m" && jttl->sval != "1h")) {
            err = "'cache_control.ttl' must be \"5m\" or \"1h\"";
            return false;
        }
    }
    seen_cc = true;
    return true;
}

// Translate Anthropic image block -> OpenAI {"type":"image_url","image_url":{"url":"data:<mt>;base64,<data>"}}
inline bool translate_image_block(
    const json::JsonValue& blk,
    size_t& image_count,
    json::JsonValue& out_part,
    std::string& err)
{
    const auto* jsrc = blk.get("source");
    if (!jsrc || !jsrc->is_object()) {
        err = "Anthropic image block missing 'source' object";
        return false;
    }
    const auto* jst = jsrc->get("type");
    if (!jst || !jst->is_string()) {
        err = "Anthropic image block missing 'source.type'";
        return false;
    }
    if (jst->sval == "url") {
        err = "External URL image sources (source.type=\"url\") are rejected for SSRF safety; use base64";
        return false;
    }
    if (jst->sval != "base64") {
        err = "Unsupported Anthropic image source.type '" + jst->sval + "'; only \"base64\" is allowed";
        return false;
    }
    const auto* jmt = jsrc->get("media_type");
    if (!jmt || !jmt->is_string()) {
        err = "Anthropic base64 image missing 'source.media_type'";
        return false;
    }
    std::string norm_mt;
    if (!is_allowed_image_media_type(jmt->sval, norm_mt)) {
        err = "Unsupported image media_type '" + jmt->sval +
              "'; allowed: image/png, image/jpeg, image/webp, image/gif";
        return false;
    }
    const auto* jdata = jsrc->get("data");
    if (!jdata || !jdata->is_string()) {
        err = "Anthropic base64 image missing string 'source.data'";
        return false;
    }
    std::string clean_b64;
    if (!validate_base64_payload(jdata->sval, clean_b64, err)) {
        return false;
    }
    if (++image_count > kMaxImagesPerRequest) {
        err = "Too many images in request (max 64)";
        return false;
    }

    std::string data_uri;
    data_uri.reserve(5 + norm_mt.size() + 8 + clean_b64.size());
    data_uri += "data:";
    data_uri += norm_mt;
    data_uri += ";base64,";
    data_uri += clean_b64;

    json::JsonValue img_url = make_object();
    obj_set(img_url, "url", make_string(std::move(data_uri)));

    out_part = make_object();
    obj_set(out_part, "type", make_string("image_url"));
    obj_set(out_part, "image_url", std::move(img_url));
    return true;
}

} // namespace detail

// ============================================================================
// Translated Anthropic Request Structure
// ============================================================================

struct TranslatedAnthropicRequest {
    std::string model;

    // Canonical OpenAI-style messages array directly consumable by IChatToolCodec::render_conversation!
    json::JsonValue messages;

    // Canonical OpenAI-style tools array (empty array if no tools provided)
    json::JsonValue tools;
    bool            has_tools = false;

    // Canonical OpenAI-style tool_choice ("auto" | "required" | "none" | {"type":"function","function":{"name":...}})
    json::JsonValue tool_choice;
    bool            has_tool_choice           = false;
    bool            disable_parallel_tool_use = false;

    // Required positive output cap (clamped to max_tokens_cap)
    int32_t max_tokens = 0;

    // Thinking / extended reasoning controls
    bool    has_thinking    = false;
    bool    enable_thinking = false;
    int32_t thinking_budget = 0;

    // Assistant prefill detection (final Anthropic message is role=="assistant" without tool_calls)
    bool continue_final_message = false;

    // Anthropic prompt caching (cache_control: {type: "ephemeral"}) metadata -> maps to sys_anchor_len!
    bool             has_cache_control        = false;
    bool             system_has_cache_control = false;
    bool             tools_have_cache_control = false;
    int              cache_breakpoint_msg_idx = -1; // deepest index in `messages` covered by cache_control (-1 if none)
    std::vector<int> cache_breakpoint_msg_indices;  // all message indices marked with cache_control

    // Stop sequences & sampling overrides
    std::vector<std::string> stop_sequences;
    std::optional<float>     temperature;
    std::optional<float>     top_p;
    std::optional<int32_t>   top_k;

    // Streaming & metadata
    bool            stream = false;
    bool            has_metadata = false;
    json::JsonValue metadata;
    std::string     metadata_user_id;

    size_t image_count = 0;

    // Apply client-specified sampling fields on top of model/server defaults
    void apply_sampling_overrides(SamplingParams& sp) const noexcept {
        if (temperature) sp.temperature = *temperature;
        if (top_p)       sp.top_p       = *top_p;
        if (top_k)       sp.top_k       = (*top_k == 0) ? -1 : *top_k;
    }

    // Bind translated fields into ChatRenderOptions (valid while this struct stays alive)
    void fill_chat_render_options(ModelFamily family, proto::ChatRenderOptions& opts) const {
        opts = proto::ChatRenderOptions{};
        opts.default_thinking = (family == ModelFamily::kDsv41 || family == ModelFamily::kQwen4);
        if (has_tools)       opts.tools       = &tools;
        if (has_tool_choice) opts.tool_choice = &tool_choice;
        if (has_thinking) {
            opts.has_enable_thinking = true;
            opts.enable_thinking     = enable_thinking;
            opts.thinking_budget     = enable_thinking ? thinking_budget : 0;
        }
        opts.continue_final_message = continue_final_message;
    }

    // Slice messages[0 .. cache_breakpoint_msg_idx] so server can compute exact sys_anchor_len
    // for RadixPrefixCache when cache_control marks a breakpoint past the system prompt.
    json::JsonValue build_cache_prefix_messages() const {
        json::JsonValue prefix = detail::make_array();
        if (!has_cache_control || cache_breakpoint_msg_idx < 0 || !messages.is_array()) {
            return prefix;
        }
        const size_t limit = std::min<size_t>(
            static_cast<size_t>(cache_breakpoint_msg_idx) + 1u,
            messages.aval.size());
        prefix.aval.reserve(limit);
        for (size_t i = 0; i < limit; ++i) {
            prefix.aval.push_back(messages.aval[i]);
        }
        return prefix;
    }
};

// ============================================================================
// Request Translator: Anthropic /v1/messages JSON -> Canonical OpenAI Request
// ============================================================================

inline bool translate_messages_request(
    const json::JsonValue& root,
    TranslatedAnthropicRequest& out,
    std::string& err,
    int32_t max_tokens_cap = kMaxTokensCap)
{
    out = TranslatedAnthropicRequest{};
    err.clear();

    if (!root.is_object()) {
        err = "Anthropic Messages request body must be a JSON object";
        return false;
    }
    if (max_tokens_cap <= 0) max_tokens_cap = kMaxTokensCap;

    // 1. Optional model
    if (const auto* jm = root.get("model"); jm && !jm->is_null()) {
        if (!jm->is_string()) {
            err = "'model' must be a string";
            return false;
        }
        out.model = jm->sval;
    }

    // 2. Required positive integer max_tokens
    const auto* jmax = root.get("max_tokens");
    if (!jmax || jmax->is_null()) {
        err = "'max_tokens' is required in Anthropic Messages API";
        return false;
    }
    if (!jmax->is_int() || jmax->is_u64_overflow || jmax->ival <= 0) {
        err = "'max_tokens' must be a positive integer";
        return false;
    }
    out.max_tokens = static_cast<int32_t>(
        std::min<int64_t>(jmax->ival, static_cast<int64_t>(max_tokens_cap)));

    // 3. Required non-empty messages array
    const auto* jmsgs = root.get("messages");
    if (!jmsgs || !jmsgs->is_array() || jmsgs->aval.empty()) {
        err = "'messages' must be a non-empty array";
        return false;
    }

    out.messages = detail::make_array();
    auto record_cache_bp = [&](int msg_idx) {
        out.has_cache_control = true;
        if (msg_idx >= 0) {
            if (out.cache_breakpoint_msg_indices.empty() ||
                out.cache_breakpoint_msg_indices.back() != msg_idx) {
                out.cache_breakpoint_msg_indices.push_back(msg_idx);
            }
            if (msg_idx > out.cache_breakpoint_msg_idx) {
                out.cache_breakpoint_msg_idx = msg_idx;
            }
        }
    };

    // 4. Optional top-level system (string OR array of text blocks with optional cache_control)
    bool has_system_msg = false;
    if (const auto* jsys = root.get("system"); jsys && !jsys->is_null()) {
        std::string sys_text;
        bool sys_cc = false;
        if (jsys->is_string()) {
            sys_text = jsys->sval;
        } else if (jsys->is_array()) {
            bool first_blk = true;
            for (const auto& blk : jsys->aval) {
                if (!blk.is_object()) {
                    err = "'system' array elements must be objects";
                    return false;
                }
                const auto* bt = blk.get("type");
                if (!bt || !bt->is_string() || bt->sval != "text") {
                    err = "'system' content blocks must have type \"text\"";
                    return false;
                }
                const auto* btxt = blk.get("text");
                if (!btxt || !btxt->is_string()) {
                    err = "'system' text block missing string 'text'";
                    return false;
                }
                if (!detail::check_cache_control(blk, sys_cc, err)) return false;
                if (!first_blk) sys_text += "\n\n";
                first_blk = false;
                sys_text += btxt->sval;
            }
        } else {
            err = "'system' must be a string or array of text blocks";
            return false;
        }
        if (!sys_text.empty() || sys_cc) {
            json::JsonValue sm = detail::make_object();
            detail::obj_set(sm, "role", detail::make_string("system"));
            detail::obj_set(sm, "content", detail::make_string(std::move(sys_text)));
            out.messages.aval.push_back(std::move(sm));
            has_system_msg = true;
            if (sys_cc) {
                out.system_has_cache_control = true;
                record_cache_bp(0);
            }
        }
    }

    // 5. Translate Anthropic messages[] -> canonical OpenAI messages[]
    bool last_is_assistant_prefill = false;
    for (size_t mi = 0; mi < jmsgs->aval.size(); ++mi) {
        const auto& jm = jmsgs->aval[mi];
        if (!jm.is_object()) {
            err = "messages[" + std::to_string(mi) + "] must be a JSON object";
            return false;
        }
        const auto* jrole = jm.get("role");
        if (!jrole || !jrole->is_string()) {
            err = "messages[" + std::to_string(mi) + "] missing string 'role'";
            return false;
        }
        const std::string& role = jrole->sval;
        if (role != "user" && role != "assistant") {
            err = "Anthropic messages[" + std::to_string(mi) +
                  "].role must be \"user\" or \"assistant\" (got \"" + role + "\")";
            return false;
        }

        const auto* jcontent = jm.get("content");
        if (!jcontent || jcontent->is_null()) {
            err = "messages[" + std::to_string(mi) + "] missing 'content'";
            return false;
        }

        if (role == "user") {
            last_is_assistant_prefill = false;
            if (jcontent->is_string()) {
                json::JsonValue um = detail::make_object();
                detail::obj_set(um, "role", detail::make_string("user"));
                detail::obj_set(um, "content", detail::make_string(jcontent->sval));
                out.messages.aval.push_back(std::move(um));
                continue;
            }
            if (!jcontent->is_array() || jcontent->aval.empty()) {
                err = "messages[" + std::to_string(mi) + "].content must be a string or non-empty array";
                return false;
            }

            std::vector<json::JsonValue> pending_parts;
            bool pending_has_image = false;
            bool pending_has_cc    = false;

            auto flush_pending_user = [&]() {
                if (pending_parts.empty()) return;
                const int msg_idx = static_cast<int>(out.messages.aval.size());
                json::JsonValue um = detail::make_object();
                detail::obj_set(um, "role", detail::make_string("user"));
                if (!pending_has_image && pending_parts.size() == 1) {
                    const auto* jtxt = pending_parts[0].get("text");
                    detail::obj_set(um, "content", detail::make_string(jtxt ? jtxt->sval : std::string{}));
                } else {
                    json::JsonValue arr = detail::make_array();
                    arr.aval = std::move(pending_parts);
                    detail::obj_set(um, "content", std::move(arr));
                }
                out.messages.aval.push_back(std::move(um));
                if (pending_has_cc) record_cache_bp(msg_idx);
                pending_parts.clear();
                pending_has_image = false;
                pending_has_cc    = false;
            };

            for (size_t bi = 0; bi < jcontent->aval.size(); ++bi) {
                const auto& blk = jcontent->aval[bi];
                if (!blk.is_object()) {
                    err = "messages[" + std::to_string(mi) + "].content[" + std::to_string(bi) + "] must be an object";
                    return false;
                }
                const auto* jbt = blk.get("type");
                if (!jbt || !jbt->is_string()) {
                    err = "messages[" + std::to_string(mi) + "].content[" + std::to_string(bi) + "] missing string 'type'";
                    return false;
                }
                const std::string& btype = jbt->sval;
                bool blk_cc = false;
                if (!detail::check_cache_control(blk, blk_cc, err)) return false;

                if (btype == "text") {
                    const auto* jtxt = blk.get("text");
                    if (!jtxt || !jtxt->is_string()) {
                        err = "text block missing string 'text'";
                        return false;
                    }
                    json::JsonValue tp = detail::make_object();
                    detail::obj_set(tp, "type", detail::make_string("text"));
                    detail::obj_set(tp, "text", detail::make_string(jtxt->sval));
                    pending_parts.push_back(std::move(tp));
                    if (blk_cc) pending_has_cc = true;
                } else if (btype == "image") {
                    json::JsonValue ip;
                    if (!detail::translate_image_block(blk, out.image_count, ip, err)) return false;
                    pending_parts.push_back(std::move(ip));
                    pending_has_image = true;
                    if (blk_cc) pending_has_cc = true;
                } else if (btype == "tool_result") {
                    flush_pending_user();

                    const auto* jtid = blk.get("tool_use_id");
                    if (!jtid || !jtid->is_string() || jtid->sval.empty()) {
                        err = "tool_result block missing non-empty string 'tool_use_id'";
                        return false;
                    }
                    if (const auto* jerr = blk.get("is_error"); jerr && !jerr->is_null() && !jerr->is_bool()) {
                        err = "tool_result 'is_error' must be a boolean";
                        return false;
                    }

                    json::JsonValue tr_content;
                    const auto* jtc = blk.get("content");
                    if (!jtc || jtc->is_null()) {
                        tr_content = detail::make_string("");
                    } else if (jtc->is_string()) {
                        tr_content = detail::make_string(jtc->sval);
                    } else if (jtc->is_array()) {
                        std::vector<json::JsonValue> tr_parts;
                        bool tr_has_img = false;
                        std::string tr_text_joined;
                        bool first_txt = true;
                        for (const auto& sub : jtc->aval) {
                            if (!sub.is_object()) {
                                err = "tool_result.content elements must be objects";
                                return false;
                            }
                            const auto* st = sub.get("type");
                            if (!st || !st->is_string()) {
                                err = "tool_result.content block missing string 'type'";
                                return false;
                            }
                            if (!detail::check_cache_control(sub, blk_cc, err)) return false;
                            if (st->sval == "text") {
                                const auto* sx = sub.get("text");
                                if (!sx || !sx->is_string()) {
                                    err = "tool_result text block missing string 'text'";
                                    return false;
                                }
                                if (!first_txt) tr_text_joined += "\n\n";
                                first_txt = false;
                                tr_text_joined += sx->sval;
                                json::JsonValue sp = detail::make_object();
                                detail::obj_set(sp, "type", detail::make_string("text"));
                                detail::obj_set(sp, "text", detail::make_string(sx->sval));
                                tr_parts.push_back(std::move(sp));
                            } else if (st->sval == "image") {
                                json::JsonValue ip;
                                if (!detail::translate_image_block(sub, out.image_count, ip, err)) return false;
                                tr_parts.push_back(std::move(ip));
                                tr_has_img = true;
                            } else {
                                err = "Unsupported tool_result content block type: '" + st->sval + "'";
                                return false;
                            }
                        }
                        if (!tr_has_img) {
                            tr_content = detail::make_string(std::move(tr_text_joined));
                        } else {
                            tr_content = detail::make_array();
                            tr_content.aval = std::move(tr_parts);
                        }
                    } else {
                        err = "tool_result 'content' must be a string or array of blocks";
                        return false;
                    }

                    const int tool_msg_idx = static_cast<int>(out.messages.aval.size());
                    json::JsonValue tm = detail::make_object();
                    detail::obj_set(tm, "role", detail::make_string("tool"));
                    detail::obj_set(tm, "tool_call_id", detail::make_string(jtid->sval));
                    detail::obj_set(tm, "content", std::move(tr_content));
                    out.messages.aval.push_back(std::move(tm));
                    if (blk_cc) record_cache_bp(tool_msg_idx);
                } else {
                    err = "Unsupported block type '" + btype + "' in user message";
                    return false;
                }
            }
            flush_pending_user();
        } else {
            // role == "assistant"
            if (jcontent->is_string()) {
                json::JsonValue am = detail::make_object();
                detail::obj_set(am, "role", detail::make_string("assistant"));
                detail::obj_set(am, "content", detail::make_string(jcontent->sval));
                out.messages.aval.push_back(std::move(am));
                last_is_assistant_prefill = true;
                continue;
            }
            if (!jcontent->is_array() || jcontent->aval.empty()) {
                err = "messages[" + std::to_string(mi) + "].content must be a string or non-empty array";
                return false;
            }

            std::string text_acc;
            bool has_text = false;
            std::string thinking_acc;
            bool has_thinking_blk = false;
            json::JsonValue tool_calls = detail::make_array();
            bool msg_cc = false;

            for (size_t bi = 0; bi < jcontent->aval.size(); ++bi) {
                const auto& blk = jcontent->aval[bi];
                if (!blk.is_object()) {
                    err = "messages[" + std::to_string(mi) + "].content[" + std::to_string(bi) + "] must be an object";
                    return false;
                }
                const auto* jbt = blk.get("type");
                if (!jbt || !jbt->is_string()) {
                    err = "messages[" + std::to_string(mi) + "].content[" + std::to_string(bi) + "] missing string 'type'";
                    return false;
                }
                const std::string& btype = jbt->sval;
                if (!detail::check_cache_control(blk, msg_cc, err)) return false;

                if (btype == "text") {
                    const auto* jtxt = blk.get("text");
                    if (!jtxt || !jtxt->is_string()) {
                        err = "assistant text block missing string 'text'";
                        return false;
                    }
                    if (has_text && !text_acc.empty() && !jtxt->sval.empty()) text_acc += "\n\n";
                    text_acc += jtxt->sval;
                    has_text = true;
                } else if (btype == "thinking") {
                    const auto* jth = blk.get("thinking");
                    if (!jth || !jth->is_string()) {
                        err = "thinking block missing string 'thinking'";
                        return false;
                    }
                    if (has_thinking_blk && !thinking_acc.empty() && !jth->sval.empty()) {
                        thinking_acc += "\n\n";
                    }
                    thinking_acc += jth->sval;
                    has_thinking_blk = true;
                } else if (btype == "redacted_thinking") {
                    // Safely ignore opaque Anthropic redacted_thinking blocks during round-trip
                } else if (btype == "tool_use") {
                    const auto* jid = blk.get("id");
                    if (!jid || !jid->is_string() || jid->sval.empty()) {
                        err = "tool_use block missing non-empty string 'id'";
                        return false;
                    }
                    const auto* jnm = blk.get("name");
                    if (!jnm || !jnm->is_string() || jnm->sval.empty()) {
                        err = "tool_use block missing non-empty string 'name'";
                        return false;
                    }
                    const auto* jin = blk.get("input");
                    if (!jin || !jin->is_object()) {
                        err = "tool_use block 'input' must be a JSON object";
                        return false;
                    }
                    std::string args_str = detail::serialize_json(*jin);

                    json::JsonValue fn = detail::make_object();
                    detail::obj_set(fn, "name", detail::make_string(jnm->sval));
                    detail::obj_set(fn, "arguments", detail::make_string(std::move(args_str)));

                    json::JsonValue tc = detail::make_object();
                    detail::obj_set(tc, "id", detail::make_string(jid->sval));
                    detail::obj_set(tc, "type", detail::make_string("function"));
                    detail::obj_set(tc, "function", std::move(fn));
                    tool_calls.aval.push_back(std::move(tc));
                } else {
                    err = "Unsupported block type '" + btype + "' in assistant message";
                    return false;
                }
            }

            const int asst_idx = static_cast<int>(out.messages.aval.size());
            json::JsonValue am = detail::make_object();
            detail::obj_set(am, "role", detail::make_string("assistant"));
            if (!has_text && !tool_calls.aval.empty()) {
                detail::obj_set(am, "content", detail::make_null());
            } else {
                detail::obj_set(am, "content", detail::make_string(std::move(text_acc)));
            }
            if (has_thinking_blk && !thinking_acc.empty()) {
                detail::obj_set(am, "reasoning_content", detail::make_string(std::move(thinking_acc)));
            }
            const bool has_tcs = !tool_calls.aval.empty();
            if (has_tcs) {
                detail::obj_set(am, "tool_calls", std::move(tool_calls));
            }
            out.messages.aval.push_back(std::move(am));
            if (msg_cc) record_cache_bp(asst_idx);
            last_is_assistant_prefill = !has_tcs;
        }
    }
    out.continue_final_message = last_is_assistant_prefill;

    // 6. Optional Anthropic tools[] -> OpenAI tools[]
    out.tools = detail::make_array();
    if (const auto* jtools = root.get("tools"); jtools && !jtools->is_null()) {
        if (!jtools->is_array()) {
            err = "'tools' must be an array";
            return false;
        }
        bool tools_cc = false;
        for (size_t ti = 0; ti < jtools->aval.size(); ++ti) {
            const auto& t = jtools->aval[ti];
            if (!t.is_object()) {
                err = "tools[" + std::to_string(ti) + "] must be a JSON object";
                return false;
            }
            if (const auto* jt = t.get("type"); jt && !jt->is_null()) {
                if (!jt->is_string() || (jt->sval != "custom" && jt->sval != "function")) {
                    err = "tools[" + std::to_string(ti) + "] has unsupported tool type";
                    return false;
                }
            }
            const auto* jname = t.get("name");
            if (!jname || !jname->is_string() || jname->sval.empty()) {
                err = "tools[" + std::to_string(ti) + "] missing non-empty string 'name'";
                return false;
            }
            std::string desc;
            if (const auto* jdesc = t.get("description"); jdesc && !jdesc->is_null()) {
                if (!jdesc->is_string()) {
                    err = "tools[" + std::to_string(ti) + "].description must be a string";
                    return false;
                }
                desc = jdesc->sval;
            }
            const auto* jschema = t.get("input_schema");
            if (!jschema || !jschema->is_object()) {
                err = "tools[" + std::to_string(ti) + "] missing object 'input_schema'";
                return false;
            }
            if (!detail::check_cache_control(t, tools_cc, err)) return false;

            json::JsonValue fn = detail::make_object();
            detail::obj_set(fn, "name", detail::make_string(jname->sval));
            detail::obj_set(fn, "description", detail::make_string(std::move(desc)));
            detail::obj_set(fn, "parameters", *jschema);

            json::JsonValue oai_tool = detail::make_object();
            detail::obj_set(oai_tool, "type", detail::make_string("function"));
            detail::obj_set(oai_tool, "function", std::move(fn));
            out.tools.aval.push_back(std::move(oai_tool));
        }
        out.has_tools = !out.tools.aval.empty();
        if (tools_cc) {
            out.tools_have_cache_control = true;
            out.has_cache_control = true;
            if (out.cache_breakpoint_msg_idx < 0 && has_system_msg) {
                record_cache_bp(0);
            }
        }
    }

    // 7. Optional Anthropic tool_choice -> OpenAI tool_choice
    if (const auto* jtc = root.get("tool_choice"); jtc && !jtc->is_null()) {
        if (!jtc->is_object()) {
            err = "'tool_choice' must be a JSON object in Anthropic Messages API";
            return false;
        }
        const auto* jt = jtc->get("type");
        if (!jt || !jt->is_string()) {
            err = "'tool_choice.type' must be a string";
            return false;
        }
        if (const auto* jdp = jtc->get("disable_parallel_tool_use"); jdp && !jdp->is_null()) {
            if (!jdp->is_bool()) {
                err = "'tool_choice.disable_parallel_tool_use' must be a boolean";
                return false;
            }
            out.disable_parallel_tool_use = jdp->bval;
        }
        if (jt->sval == "auto") {
            out.tool_choice = detail::make_string("auto");
        } else if (jt->sval == "any") {
            out.tool_choice = detail::make_string("required");
        } else if (jt->sval == "none") {
            out.tool_choice = detail::make_string("none");
        } else if (jt->sval == "tool") {
            const auto* jnm = jtc->get("name");
            if (!jnm || !jnm->is_string() || jnm->sval.empty()) {
                err = "'tool_choice' with type=\"tool\" requires non-empty string 'name'";
                return false;
            }
            json::JsonValue fn = detail::make_object();
            detail::obj_set(fn, "name", detail::make_string(jnm->sval));
            out.tool_choice = detail::make_object();
            detail::obj_set(out.tool_choice, "type", detail::make_string("function"));
            detail::obj_set(out.tool_choice, "function", std::move(fn));
        } else {
            err = "Unsupported Anthropic tool_choice.type: '" + jt->sval + "'";
            return false;
        }
        out.has_tool_choice = true;
    }

    // 8. Optional Anthropic thinking -> thinking_budget + enable_thinking
    if (const auto* jthk = root.get("thinking"); jthk && !jthk->is_null()) {
        if (!jthk->is_object()) {
            err = "'thinking' must be a JSON object";
            return false;
        }
        const auto* jt = jthk->get("type");
        if (!jt || !jt->is_string()) {
            err = "'thinking.type' must be a string";
            return false;
        }
        if (jt->sval == "enabled") {
            const auto* jbt = jthk->get("budget_tokens");
            if (!jbt || !jbt->is_int() || jbt->is_u64_overflow || jbt->ival <= 0) {
                err = "'thinking.budget_tokens' must be a positive integer when thinking.type=\"enabled\"";
                return false;
            }
            out.has_thinking    = true;
            out.enable_thinking = true;
            out.thinking_budget = static_cast<int32_t>(
                std::min<int64_t>(jbt->ival, static_cast<int64_t>(kMaxThinkingBudgetCap)));
        } else if (jt->sval == "disabled") {
            out.has_thinking    = true;
            out.enable_thinking = false;
            out.thinking_budget = 0;
        } else if (jt->sval == "adaptive") {
            out.has_thinking    = true;
            out.enable_thinking = true;
            out.thinking_budget = 0;
            if (const auto* jbt = jthk->get("budget_tokens"); jbt && !jbt->is_null()) {
                if (!jbt->is_int() || jbt->is_u64_overflow || jbt->ival < 0) {
                    err = "'thinking.budget_tokens' must be a non-negative integer";
                    return false;
                }
                out.thinking_budget = static_cast<int32_t>(
                    std::min<int64_t>(jbt->ival, static_cast<int64_t>(kMaxThinkingBudgetCap)));
            }
        } else {
            err = "Unsupported thinking.type: '" + jt->sval + "' (expected enabled, disabled, or adaptive)";
            return false;
        }
    }

    // 9. Optional stop_sequences -> stop_strings
    if (const auto* jstops = root.get("stop_sequences"); jstops && !jstops->is_null()) {
        if (!jstops->is_array()) {
            err = "'stop_sequences' must be an array of strings";
            return false;
        }
        if (jstops->aval.size() > kMaxStopSequences) {
            err = "At most 64 stop_sequences are allowed";
            return false;
        }
        out.stop_sequences.reserve(jstops->aval.size());
        for (const auto& s : jstops->aval) {
            if (!s.is_string()) {
                err = "'stop_sequences' elements must be strings";
                return false;
            }
            if (!s.sval.empty()) out.stop_sequences.push_back(s.sval);
        }
    }

    // 10. Sampling params: temperature, top_p, top_k
    if (const auto* j = root.get("temperature"); j && !j->is_null()) {
        if (!j->is_number()) {
            err = "'temperature' must be a number";
            return false;
        }
        const float v = j->as_float(-1.0f);
        if (!std::isfinite(v) || v < 0.0f) {
            err = "'temperature' must be finite and >= 0";
            return false;
        }
        out.temperature = v;
    }
    if (const auto* j = root.get("top_p"); j && !j->is_null()) {
        if (!j->is_number()) {
            err = "'top_p' must be a number";
            return false;
        }
        const float v = j->as_float(-1.0f);
        if (!std::isfinite(v) || v <= 0.0f || v > 1.0f) {
            err = "'top_p' must be in (0, 1]";
            return false;
        }
        out.top_p = v;
    }
    if (const auto* j = root.get("top_k"); j && !j->is_null()) {
        if (!j->is_int() || j->is_u64_overflow || j->ival < 0 ||
            j->ival > static_cast<int64_t>(std::numeric_limits<int32_t>::max())) {
            err = "'top_k' must be a non-negative integer";
            return false;
        }
        out.top_k = static_cast<int32_t>(j->ival);
    }

    // 11. Optional stream & metadata
    if (const auto* js = root.get("stream"); js && !js->is_null()) {
        if (!js->is_bool()) {
            err = "'stream' must be a boolean";
            return false;
        }
        out.stream = js->bval;
    }
    if (const auto* jmd = root.get("metadata"); jmd && !jmd->is_null()) {
        if (!jmd->is_object()) {
            err = "'metadata' must be a JSON object";
            return false;
        }
        out.has_metadata = true;
        out.metadata     = *jmd;
        if (const auto* juid = jmd->get("user_id"); juid && !juid->is_null()) {
            if (!juid->is_string()) {
                err = "'metadata.user_id' must be a string";
                return false;
            }
            out.metadata_user_id = juid->sval;
        }
    }

    return true;
}

// ============================================================================
// Anthropic Stop Reason Mapping & Error Builder
// ============================================================================

inline const char* map_stop_reason(
    FinishReason eng_reason,
    bool has_tool_calls,
    bool hit_stop_sequence) noexcept
{
    if (has_tool_calls)                  return "tool_use";
    if (hit_stop_sequence)               return "stop_sequence";
    if (eng_reason == FinishReason::kLength) return "max_tokens";
    return "end_turn";
}

inline std::string make_message_id(uint64_t seq) {
    return "msg_" + std::to_string(seq);
}

inline std::string build_error_json(std::string_view type, std::string_view message) {
    return "{\"type\":\"error\",\"error\":{\"type\":" + detail::json_quote(type) +
           ",\"message\":" + detail::json_quote(message) + "}}";
}

// ============================================================================
// Non-Streaming Response Builder: Anthropic /v1/messages JSON
// ============================================================================

struct MessagesUsage {
    int input_tokens                = 0;
    int output_tokens               = 0;
    int cache_read_input_tokens     = 0;
    int cache_creation_input_tokens = 0;
};

struct MessagesResponseInput {
    std::string                        id;           // e.g. "msg_..."
    std::string                        model;
    std::string                        reasoning_content;
    std::string                        content;
    std::vector<proto::ParsedToolCall> tool_calls;
    std::string                        stop_reason = "end_turn"; // end_turn | max_tokens | stop_sequence | tool_use
    std::string                        stop_sequence;            // empty -> JSON null
    MessagesUsage                      usage;
};

namespace detail {

inline std::string serialize_tool_input_object(std::string_view raw_args) {
    size_t b = 0;
    size_t e = raw_args.size();
    while (b < e && std::isspace(static_cast<unsigned char>(raw_args[b]))) ++b;
    while (e > b && std::isspace(static_cast<unsigned char>(raw_args[e - 1]))) --e;
    if (b >= e) return "{}";

    std::string_view trimmed = raw_args.substr(b, e - b);
    json::JsonValue parsed;
    if (json::parse(trimmed.data(), trimmed.size(), parsed) && parsed.is_object()) {
        return serialize_json(parsed);
    }
    // Guarantee Anthropic spec invariant: tool_use.input is ALWAYS a JSON object
    return "{\"_raw\":" + json_quote(trimmed) + "}";
}

inline void append_usage_json(const MessagesUsage& u, std::string& out) {
    const int in_tok   = std::max(0, u.input_tokens);
    const int out_tok  = std::max(0, u.output_tokens);
    const int cr_tok   = std::max(0, u.cache_read_input_tokens);
    const int cc_tok   = std::max(0, u.cache_creation_input_tokens);
    out += "{\"input_tokens\":" + std::to_string(in_tok) +
           ",\"output_tokens\":" + std::to_string(out_tok) +
           ",\"cache_read_input_tokens\":" + std::to_string(cr_tok) +
           ",\"cache_creation_input_tokens\":" + std::to_string(cc_tok) + "}";
}

} // namespace detail

inline std::string build_messages_response_json(const MessagesResponseInput& in) {
    std::string out;
    out.reserve(256 + in.reasoning_content.size() + in.content.size() + in.tool_calls.size() * 128);

    const std::string_view msg_id = in.id.empty() ? std::string_view("msg_0") : std::string_view(in.id);
    out += "{\"id\":" + detail::json_quote(msg_id) +
           ",\"type\":\"message\",\"role\":\"assistant\",\"model\":" + detail::json_quote(in.model) +
           ",\"content\":[";

    bool first_block = true;
    if (!in.reasoning_content.empty()) {
        out += "{\"type\":\"thinking\",\"thinking\":" + detail::json_quote(in.reasoning_content) + "}";
        first_block = false;
    }
    if (!in.content.empty()) {
        if (!first_block) out.push_back(',');
        out += "{\"type\":\"text\",\"text\":" + detail::json_quote(in.content) + "}";
        first_block = false;
    }
    for (size_t i = 0; i < in.tool_calls.size(); ++i) {
        const auto& tc = in.tool_calls[i];
        if (!first_block) out.push_back(',');
        first_block = false;
        const std::string fallback_id = tc.id.empty() ? ("toolu_" + std::to_string(i)) : tc.id;
        out += "{\"type\":\"tool_use\",\"id\":" + detail::json_quote(fallback_id) +
               ",\"name\":" + detail::json_quote(tc.name) +
               ",\"input\":" + detail::serialize_tool_input_object(tc.arguments) + "}";
    }

    out += "],\"stop_reason\":";
    out += in.stop_reason.empty() ? "null" : detail::json_quote(in.stop_reason);
    out += ",\"stop_sequence\":";
    out += in.stop_sequence.empty() ? "null" : detail::json_quote(in.stop_sequence);
    out += ",\"usage\":";
    detail::append_usage_json(in.usage, out);
    out.push_back('}');
    return out;
}

// ============================================================================
// Streaming SSE State Machine: Anthropic /v1/messages SSE Encoder
// Emits exact `event: <name>\ndata: <json>\n\n` frames:
//   message_start -> (content_block_start / content_block_delta / content_block_stop)* ->
//   message_delta -> message_stop
// ============================================================================

class AnthropicSseEncoder {
public:
    AnthropicSseEncoder(
        std::string message_id,
        std::string model,
        int input_tokens = 0,
        int cache_read_input_tokens = 0,
        int cache_creation_input_tokens = 0)
        : msg_id_(message_id.empty() ? "msg_0" : std::move(message_id)),
          model_(std::move(model)),
          input_tokens_(std::max(0, input_tokens)),
          cache_read_input_tokens_(std::max(0, cache_read_input_tokens)),
          cache_creation_input_tokens_(std::max(0, cache_creation_input_tokens)) {}

    // Emit opening `message_start` frame once. Safe if called explicitly or lazily by push_*/finish.
    std::string emit_message_start() {
        std::string out;
        ensure_started(out);
        return out;
    }

    std::string push_thinking(std::string_view delta) {
        if (finished_ || delta.empty()) return {};
        std::string out;
        ensure_started(out);
        if (active_kind_ != BlockKind::Thinking) {
            close_active_block(out);
            open_block(BlockKind::Thinking, -1, "", "", out);
        }
        append_event(out, "content_block_delta",
            "{\"type\":\"content_block_delta\",\"index\":" + std::to_string(active_block_index_) +
            ",\"delta\":{\"type\":\"thinking_delta\",\"thinking\":" + detail::json_quote(delta) + "}}");
        return out;
    }

    std::string push_text(std::string_view delta) {
        if (finished_ || delta.empty()) return {};
        std::string out;
        ensure_started(out);
        if (active_kind_ != BlockKind::Text) {
            close_active_block(out);
            open_block(BlockKind::Text, -1, "", "", out);
        }
        append_event(out, "content_block_delta",
            "{\"type\":\"content_block_delta\",\"index\":" + std::to_string(active_block_index_) +
            ",\"delta\":{\"type\":\"text_delta\",\"text\":" + detail::json_quote(delta) + "}}");
        return out;
    }

    std::string push_tool_delta(const proto::StreamToolCallDelta& td) {
        if (finished_) return {};
        std::string out;
        ensure_started(out);

        const bool starts_new =
            td.is_opening ||
            !td.id.empty() ||
            active_kind_ != BlockKind::ToolUse ||
            td.index != active_tool_idx_;

        if (starts_new) {
            close_active_block(out);
            const std::string cid = td.id.empty()
                ? ("toolu_" + std::to_string(next_block_index_))
                : td.id;
            open_block(BlockKind::ToolUse, td.index, cid, td.name, out);
        }
        if (!td.arguments_delta.empty()) {
            append_event(out, "content_block_delta",
                "{\"type\":\"content_block_delta\",\"index\":" + std::to_string(active_block_index_) +
                ",\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":" +
                detail::json_quote(td.arguments_delta) + "}}");
        }
        return out;
    }

    // Unified entry point consuming StreamParseDelta directly from IStreamOutputParser
    std::string push_delta(const proto::StreamParseDelta& delta) {
        if (finished_) return {};
        std::string out;
        if (!delta.reasoning_delta.empty()) out += push_thinking(delta.reasoning_delta);
        if (!delta.content_delta.empty())   out += push_text(delta.content_delta);
        for (const auto& td : delta.tool_deltas) {
            out += push_tool_delta(td);
        }
        return out;
    }

    // Finalize stream: closes any open content block, emits `message_delta` + `message_stop`.
    std::string finish(
        std::string_view stop_reason,
        int output_tokens,
        std::string_view stop_sequence = {})
    {
        if (finished_) return {};
        std::string out;
        ensure_started(out);
        close_active_block(out);

        const int out_toks = std::max(0, output_tokens);
        const std::string sr_json = stop_reason.empty() ? "null" : detail::json_quote(stop_reason);
        const std::string ss_json = stop_sequence.empty() ? "null" : detail::json_quote(stop_sequence);

        append_event(out, "message_delta",
            "{\"type\":\"message_delta\",\"delta\":{\"stop_reason\":" + sr_json +
            ",\"stop_sequence\":" + ss_json +
            "},\"usage\":{\"output_tokens\":" + std::to_string(out_toks) + "}}");
        append_event(out, "message_stop", "{\"type\":\"message_stop\"}");
        finished_ = true;
        return out;
    }

    static std::string emit_ping() {
        return "event: ping\ndata: {\"type\":\"ping\"}\n\n";
    }

    static std::string emit_error(std::string_view type, std::string_view message) {
        return "event: error\ndata: " + build_error_json(type, message) + "\n\n";
    }

    bool started() const noexcept          { return started_; }
    bool finished() const noexcept         { return finished_; }
    int  open_block_index() const noexcept { return active_block_index_; }
    int  blocks_opened() const noexcept    { return next_block_index_; }

private:
    enum class BlockKind : uint8_t { None, Thinking, Text, ToolUse };

    std::string msg_id_;
    std::string model_;
    int         input_tokens_                = 0;
    int         cache_read_input_tokens_     = 0;
    int         cache_creation_input_tokens_ = 0;

    bool      started_            = false;
    bool      finished_           = false;
    BlockKind active_kind_        = BlockKind::None;
    int       active_block_index_ = -1;
    int       active_tool_idx_    = -1;
    int       next_block_index_   = 0;

    static void append_event(std::string& out, std::string_view event_name, std::string_view data_json) {
        out += "event: ";
        out.append(event_name.data(), event_name.size());
        out += "\ndata: ";
        out.append(data_json.data(), data_json.size());
        out += "\n\n";
    }

    void ensure_started(std::string& out) {
        if (started_) return;
        started_ = true;
        MessagesUsage u{input_tokens_, 0, cache_read_input_tokens_, cache_creation_input_tokens_};
        std::string payload =
            "{\"type\":\"message_start\",\"message\":{\"id\":" + detail::json_quote(msg_id_) +
            ",\"type\":\"message\",\"role\":\"assistant\",\"content\":[],\"model\":" +
            detail::json_quote(model_) +
            ",\"stop_reason\":null,\"stop_sequence\":null,\"usage\":";
        detail::append_usage_json(u, payload);
        payload += "}}";
        append_event(out, "message_start", payload);
    }

    void open_block(BlockKind kind, int tool_idx, std::string_view tool_id,
                    std::string_view tool_name, std::string& out)
    {
        active_kind_        = kind;
        active_block_index_ = next_block_index_++;
        active_tool_idx_    = (kind == BlockKind::ToolUse) ? tool_idx : -1;

        std::string cb;
        if (kind == BlockKind::Thinking) {
            cb = "{\"type\":\"thinking\",\"thinking\":\"\"}";
        } else if (kind == BlockKind::Text) {
            cb = "{\"type\":\"text\",\"text\":\"\"}";
        } else {
            cb = "{\"type\":\"tool_use\",\"id\":" + detail::json_quote(tool_id) +
                 ",\"name\":" + detail::json_quote(tool_name) + ",\"input\":{}}";
        }
        append_event(out, "content_block_start",
            "{\"type\":\"content_block_start\",\"index\":" + std::to_string(active_block_index_) +
            ",\"content_block\":" + cb + "}");
    }

    void close_active_block(std::string& out) {
        if (active_kind_ == BlockKind::None) return;
        append_event(out, "content_block_stop",
            "{\"type\":\"content_block_stop\",\"index\":" + std::to_string(active_block_index_) + "}");
        active_kind_        = BlockKind::None;
        active_block_index_ = -1;
        active_tool_idx_    = -1;
    }
};

} // namespace sybila::anthropic
