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
#include <cstdlib>
#include <cstring>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace sybila::responses {

// ============================================================================
// OpenAI Responses API (/v1/responses) Protocol Codec (Pure C++20 Header-Only)
// Zero external deps, zero GPU deps, zero link deps, 100% IChatToolCodec-ready.
// ============================================================================

constexpr int32_t kDefaultMaxOutputTokens = 4096;
constexpr int32_t kMaxOutputTokensCap     = 1048576;
constexpr int32_t kMaxThinkingBudgetCap   = 1000000;
constexpr size_t  kMaxStopStrings         = 16;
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

inline std::string_view trim_ws_view(std::string_view s) noexcept {
    size_t b = 0;
    size_t e = s.size();
    while (b < e && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
    while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
    return s.substr(b, e - b);
}

inline bool starts_with_icase(std::string_view s, std::string_view pfx) noexcept {
    if (s.size() < pfx.size()) return false;
    for (size_t i = 0; i < pfx.size(); ++i) {
        if (std::tolower(static_cast<unsigned char>(s[i])) !=
            std::tolower(static_cast<unsigned char>(pfx[i]))) {
            return false;
        }
    }
    return true;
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

inline json::JsonValue make_bool(bool b) {
    json::JsonValue v;
    v.type = json::JsonValue::Type::Bool;
    v.bval = b;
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
            err = "Invalid base64 character in input_image data URI";
            return false;
        }
        ++data_chars;
        clean_out.push_back(ch);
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
        err = "Invalid base64 padding alignment in input_image data URI";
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

// Strict SSRF-safe validation for Responses API input_image URLs:
// ONLY accepts `data:image/{png,jpeg,webp,gif};base64,<valid_base64>`!
inline bool validate_and_canonicalize_image_uri(
    std::string_view raw_url,
    std::string& canonical_uri,
    std::string& err)
{
    const std::string_view sv = trim_ws_view(raw_url);
    if (sv.empty()) {
        err = "input_image URL must not be empty";
        return false;
    }
    if (starts_with_icase(sv, "http://") || starts_with_icase(sv, "https://")) {
        err = "External http(s) image URLs are rejected for SSRF safety; pass data:image/<fmt>;base64,...";
        return false;
    }
    if (starts_with_icase(sv, "file://") || sv.front() == '/' ||
        (sv.size() >= 2 && std::isalpha(static_cast<unsigned char>(sv[0])) && sv[1] == ':')) {
        err = "Local file image URLs are rejected for security; pass data:image/<fmt>;base64,...";
        return false;
    }
    if (!starts_with_icase(sv, "data:")) {
        err = "Unsupported input_image URI scheme; only data:image/<fmt>;base64,... is allowed";
        return false;
    }
    const size_t comma = sv.find(',');
    if (comma == std::string_view::npos) {
        err = "Malformed data: URI in input_image (missing comma)";
        return false;
    }
    const std::string header = to_lower_ascii(sv.substr(5, comma - 5));
    const size_t semi = header.find(';');
    if (semi == std::string::npos) {
        err = "input_image data: URI must specify ;base64 encoding";
        return false;
    }
    const std::string_view mime = std::string_view(header).substr(0, semi);
    const std::string_view params = std::string_view(header).substr(semi);
    if (mime != "image/png" && mime != "image/jpeg" && mime != "image/webp" && mime != "image/gif") {
        err = "Unsupported input_image media_type '" + std::string(mime) +
              "'; allowed: image/png, image/jpeg, image/webp, image/gif";
        return false;
    }
    if (params != ";base64") {
        err = "input_image data: URI must use exact ;base64 encoding";
        return false;
    }

    std::string clean_b64;
    if (!validate_base64_payload(sv.substr(comma + 1), clean_b64, err)) {
        return false;
    }

    canonical_uri.clear();
    canonical_uri.reserve(5 + mime.size() + 8 + clean_b64.size());
    canonical_uri += "data:";
    canonical_uri.append(mime.data(), mime.size());
    canonical_uri += ";base64,";
    canonical_uri += clean_b64;
    return true;
}

inline bool translate_input_image_part(
    const json::JsonValue& part,
    size_t& image_count,
    json::JsonValue& out_part,
    std::string& err)
{
    std::string_view raw_url;
    if (const auto* ju = part.get("image_url"); ju && !ju->is_null()) {
        if (ju->is_string()) {
            raw_url = ju->sval;
        } else if (ju->is_object()) {
            const auto* u = ju->get("url");
            if (!u || !u->is_string()) {
                err = "input_image.image_url object missing string 'url'";
                return false;
            }
            raw_url = u->sval;
        } else {
            err = "input_image 'image_url' must be a string or object with 'url'";
            return false;
        }
    } else if (part.get("file_id") != nullptr) {
        err = "input_image 'file_id' is not supported; pass data:image/<fmt>;base64,... in 'image_url'";
        return false;
    } else {
        err = "input_image missing 'image_url'";
        return false;
    }

    std::string canonical_uri;
    if (!validate_and_canonicalize_image_uri(raw_url, canonical_uri, err)) {
        return false;
    }
    if (++image_count > kMaxImagesPerRequest) {
        err = "Too many images in request (max 64)";
        return false;
    }

    json::JsonValue img_url = make_object();
    obj_set(img_url, "url", make_string(std::move(canonical_uri)));

    out_part = make_object();
    obj_set(out_part, "type", make_string("image_url"));
    obj_set(out_part, "image_url", std::move(img_url));
    return true;
}

inline bool translate_message_content_parts(
    const json::JsonValue& jcontent,
    bool allow_images,
    size_t& image_count,
    json::JsonValue& out_content,
    std::string& err)
{
    if (jcontent.is_string()) {
        out_content = make_string(jcontent.sval);
        return true;
    }
    if (!jcontent.is_array()) {
        err = "message 'content' must be a string or array of content parts";
        return false;
    }
    std::vector<json::JsonValue> parts;
    parts.reserve(jcontent.aval.size());
    bool has_image = false;

    for (size_t i = 0; i < jcontent.aval.size(); ++i) {
        const auto& p = jcontent.aval[i];
        if (!p.is_object()) {
            err = "content[" + std::to_string(i) + "] must be a JSON object";
            return false;
        }
        const auto* jt = p.get("type");
        if (!jt || !jt->is_string()) {
            err = "content[" + std::to_string(i) + "] missing string 'type'";
            return false;
        }
        const std::string& ptype = jt->sval;
        if (ptype == "input_text" || ptype == "output_text" || ptype == "text") {
            const auto* jx = p.get("text");
            if (!jx || !jx->is_string()) {
                err = "content part '" + ptype + "' missing string 'text'";
                return false;
            }
            json::JsonValue tp = make_object();
            obj_set(tp, "type", make_string("text"));
            obj_set(tp, "text", make_string(jx->sval));
            parts.push_back(std::move(tp));
        } else if (ptype == "refusal") {
            const auto* jr = p.get("refusal");
            if (!jr || !jr->is_string()) {
                err = "refusal content part missing string 'refusal'";
                return false;
            }
            json::JsonValue tp = make_object();
            obj_set(tp, "type", make_string("text"));
            obj_set(tp, "text", make_string(jr->sval));
            parts.push_back(std::move(tp));
        } else if (ptype == "input_image" || ptype == "image_url") {
            if (!allow_images) {
                err = "Images are not allowed in system/developer messages";
                return false;
            }
            json::JsonValue ip;
            if (!translate_input_image_part(p, image_count, ip, err)) return false;
            parts.push_back(std::move(ip));
            has_image = true;
        } else {
            err = "Unsupported Responses content part type: '" + ptype + "'";
            return false;
        }
    }

    if (parts.empty()) {
        out_content = make_string("");
    } else if (!has_image && parts.size() == 1) {
        const auto* jx = parts[0].get("text");
        out_content = make_string(jx ? jx->sval : std::string{});
    } else {
        out_content = make_array();
        out_content.aval = std::move(parts);
    }
    return true;
}

inline bool is_valid_reasoning_effort(std::string_view s) {
    const std::string lo = to_lower_ascii(trim_ws_view(s));
    if (lo == "none" || lo == "off" || lo == "minimal" || lo == "low" ||
        lo == "medium" || lo == "high" || lo == "xhigh" || lo == "max") {
        return true;
    }
    if (!lo.empty()) {
        char* ep = nullptr;
        const long v = std::strtol(lo.c_str(), &ep, 10);
        if (ep == lo.c_str() + lo.size() && v >= 1 && v <= 100) return true;
    }
    return false;
}

} // namespace detail

// ============================================================================
// Translated OpenAI Responses Request Structure
// ============================================================================

struct TranslatedResponsesRequest {
    std::string model;

    // Canonical OpenAI-style messages array directly consumable by IChatToolCodec::render_conversation!
    json::JsonValue messages;

    // Canonical OpenAI-style nested tools array ([{"type":"function","function":{...}}])
    json::JsonValue tools;
    bool            has_tools = false;

    // Canonical OpenAI-style tool_choice ("auto" | "none" | "required" | {"type":"function","function":{"name":...}})
    json::JsonValue tool_choice;
    bool            has_tool_choice     = false;
    bool            parallel_tool_calls = true;

    // Canonical OpenAI-style response_format (translated from Responses API text.format!)
    json::JsonValue response_format;
    bool            has_response_format = false;

    // Output token limit
    int32_t max_output_tokens     = kDefaultMaxOutputTokens;
    bool    has_max_output_tokens = false;

    // Reasoning controls
    std::string reasoning_effort;
    std::string reasoning_summary;
    bool        has_enable_thinking = false;
    bool        enable_thinking     = false;
    int32_t     thinking_budget     = 0;

    // Sampling & request controls
    std::optional<float>     temperature;
    std::optional<float>     top_p;
    std::optional<uint64_t>  seed;
    std::vector<std::string> stop_strings;

    bool        stream    = false;
    bool        store     = true;
    bool        has_store = false;
    std::string previous_response_id;

    bool            has_metadata = false;
    json::JsonValue metadata;

    size_t image_count = 0;

    void apply_sampling_overrides(SamplingParams& sp) const noexcept {
        if (temperature) sp.temperature = *temperature;
        if (top_p)       sp.top_p       = *top_p;
        if (seed) {
            sp.has_seed = true;
            sp.seed     = *seed;
        }
    }

    void fill_chat_render_options(ModelFamily family, proto::ChatRenderOptions& opts) const {
        opts = proto::ChatRenderOptions{};
        opts.default_thinking = (family == ModelFamily::kDsv41 || family == ModelFamily::kQwen4);
        if (has_tools)           opts.tools           = &tools;
        if (has_tool_choice)     opts.tool_choice     = &tool_choice;
        if (has_response_format) opts.response_format = &response_format;
        if (!reasoning_effort.empty()) {
            const std::string& lo = reasoning_effort;
            if (family == ModelFamily::kQwen4) {
                if (lo == "none" || lo == "off") {
                    opts.reasoning_effort = "off";
                } else if (lo == "minimal" || lo == "low") {
                    opts.reasoning_effort = "low";
                } else if (lo == "medium" || lo == "high") {
                    opts.reasoning_effort = "high";
                } else if (lo == "xhigh" || lo == "max") {
                    opts.reasoning_effort = "xhigh";
                } else {
                    const long v = std::strtol(lo.c_str(), nullptr, 10);
                    opts.reasoning_effort = (v <= 33) ? "low" : ((v <= 75) ? "high" : "xhigh");
                }
            } else if (family == ModelFamily::kNemoChonk) {
                if (lo == "none" || lo == "off") {
                    opts.reasoning_effort = "none";
                } else if (lo == "minimal" || lo == "low") {
                    opts.reasoning_effort = "low";
                } else if (lo == "medium" || lo == "high") {
                    opts.reasoning_effort = "high";
                } else if (lo == "xhigh" || lo == "max") {
                    opts.reasoning_effort = "max";
                } else {
                    const long v = std::strtol(lo.c_str(), nullptr, 10);
                    opts.reasoning_effort = (v <= 50) ? "low" : ((v <= 80) ? "high" : "max");
                }
            } else if (family == ModelFamily::kDsv41) {
                opts.reasoning_effort = (lo == "off") ? "none" : lo;
            } else {
                opts.reasoning_effort = lo;
            }
        }
        if (has_enable_thinking) {
            opts.has_enable_thinking = true;
            opts.enable_thinking     = enable_thinking;
        }
        if (thinking_budget > 0) {
            opts.thinking_budget = thinking_budget;
        }
    }
};

// ============================================================================
// Request Translator: OpenAI /v1/responses JSON -> Canonical OpenAI Request
// ============================================================================

inline bool translate_responses_request(
    const json::JsonValue& root,
    TranslatedResponsesRequest& out,
    std::string& err,
    int32_t max_tokens_cap = kMaxOutputTokensCap)
{
    out = TranslatedResponsesRequest{};
    err.clear();

    if (!root.is_object()) {
        err = "Responses request body must be a JSON object";
        return false;
    }
    if (max_tokens_cap <= 0) max_tokens_cap = kMaxOutputTokensCap;

    // 1. Optional model
    if (const auto* jm = root.get("model"); jm && !jm->is_null()) {
        if (!jm->is_string()) {
            err = "'model' must be a string";
            return false;
        }
        out.model = jm->sval;
    }

    out.messages = detail::make_array();

    // 2. Optional instructions (system prompt)
    if (const auto* jinst = root.get("instructions"); jinst && !jinst->is_null()) {
        if (!jinst->is_string()) {
            err = "'instructions' must be a string";
            return false;
        }
        if (!jinst->sval.empty()) {
            json::JsonValue sm = detail::make_object();
            detail::obj_set(sm, "role", detail::make_string("system"));
            detail::obj_set(sm, "content", detail::make_string(jinst->sval));
            out.messages.aval.push_back(std::move(sm));
        }
    }

    // 3. Required input (string OR non-empty array of Responses input items)
    const auto* jinput = root.get("input");
    if (!jinput || jinput->is_null()) {
        err = "'input' is required in OpenAI Responses API";
        return false;
    }

    if (jinput->is_string()) {
        json::JsonValue um = detail::make_object();
        detail::obj_set(um, "role", detail::make_string("user"));
        detail::obj_set(um, "content", detail::make_string(jinput->sval));
        out.messages.aval.push_back(std::move(um));
    } else if (jinput->is_array()) {
        if (jinput->aval.empty()) {
            err = "'input' array must not be empty";
            return false;
        }

        std::string pending_reasoning;
        auto flush_orphan_reasoning = [&]() {
            if (pending_reasoning.empty()) return;
            json::JsonValue am = detail::make_object();
            detail::obj_set(am, "role", detail::make_string("assistant"));
            detail::obj_set(am, "content", detail::make_string(""));
            detail::obj_set(am, "reasoning_content", detail::make_string(std::move(pending_reasoning)));
            pending_reasoning.clear();
            out.messages.aval.push_back(std::move(am));
        };

        for (size_t idx = 0; idx < jinput->aval.size(); ++idx) {
            const auto& item = jinput->aval[idx];
            if (!item.is_object()) {
                err = "input[" + std::to_string(idx) + "] must be a JSON object";
                return false;
            }
            std::string itype;
            if (const auto* jt = item.get("type"); jt && !jt->is_null()) {
                if (!jt->is_string()) {
                    err = "input[" + std::to_string(idx) + "].type must be a string";
                    return false;
                }
                itype = jt->sval;
            }

            if (itype.empty() || itype == "message") {
                const auto* jrole = item.get("role");
                if (!jrole || !jrole->is_string()) {
                    err = "input[" + std::to_string(idx) + "] message item missing string 'role'";
                    return false;
                }
                std::string role = detail::to_lower_ascii(jrole->sval);
                if (role == "developer") role = "system";
                if (role != "system" && role != "user" && role != "assistant") {
                    err = "input[" + std::to_string(idx) + "] unsupported role '" + jrole->sval + "'";
                    return false;
                }
                if (role != "assistant") flush_orphan_reasoning();

                const auto* jcontent = item.get("content");
                json::JsonValue norm_content = detail::make_string("");
                if (jcontent && !jcontent->is_null()) {
                    if (!detail::translate_message_content_parts(
                            *jcontent, role != "system", out.image_count, norm_content, err)) {
                        return false;
                    }
                }

                json::JsonValue msg = detail::make_object();
                detail::obj_set(msg, "role", detail::make_string(role));
                detail::obj_set(msg, "content", std::move(norm_content));
                if (role == "assistant" && !pending_reasoning.empty()) {
                    detail::obj_set(msg, "reasoning_content", detail::make_string(std::move(pending_reasoning)));
                    pending_reasoning.clear();
                }
                out.messages.aval.push_back(std::move(msg));
            } else if (itype == "reasoning") {
                std::string rtxt;
                auto append_r_parts = [&](const json::JsonValue* arr) -> bool {
                    if (!arr || arr->is_null()) return true;
                    if (arr->is_string()) {
                        if (!rtxt.empty() && !arr->sval.empty()) rtxt += "\n\n";
                        rtxt += arr->sval;
                        return true;
                    }
                    if (!arr->is_array()) {
                        err = "reasoning item text field must be a string or array";
                        return false;
                    }
                    for (const auto& part : arr->aval) {
                        if (!part.is_object()) {
                            err = "reasoning item array elements must be objects";
                            return false;
                        }
                        if (const auto* jx = part.get("text"); jx && jx->is_string() && !jx->sval.empty()) {
                            if (!rtxt.empty()) rtxt += "\n\n";
                            rtxt += jx->sval;
                        }
                    }
                    return true;
                };
                if (!append_r_parts(item.get("content"))) return false;
                if (rtxt.empty()) {
                    if (!append_r_parts(item.get("summary"))) return false;
                }
                if (!rtxt.empty()) {
                    if (!pending_reasoning.empty()) pending_reasoning += "\n\n";
                    pending_reasoning += rtxt;
                }
            } else if (itype == "function_call") {
                const auto* jcid = item.get("call_id");
                if (!jcid || !jcid->is_string() || jcid->sval.empty()) {
                    err = "input[" + std::to_string(idx) + "] function_call missing non-empty string 'call_id'";
                    return false;
                }
                const auto* jname = item.get("name");
                if (!jname || !jname->is_string() || jname->sval.empty()) {
                    err = "input[" + std::to_string(idx) + "] function_call missing non-empty string 'name'";
                    return false;
                }
                const auto* jargs = item.get("arguments");
                std::string args_str;
                if (!jargs || jargs->is_null()) {
                    err = "input[" + std::to_string(idx) + "] function_call missing 'arguments'";
                    return false;
                } else if (jargs->is_string()) {
                    args_str = jargs->sval.empty() ? "{}" : jargs->sval;
                } else if (jargs->is_object()) {
                    args_str = detail::serialize_json(*jargs);
                } else {
                    err = "input[" + std::to_string(idx) + "] function_call 'arguments' must be a JSON string or object";
                    return false;
                }

                json::JsonValue fn = detail::make_object();
                detail::obj_set(fn, "name", detail::make_string(jname->sval));
                detail::obj_set(fn, "arguments", detail::make_string(std::move(args_str)));

                json::JsonValue tc = detail::make_object();
                detail::obj_set(tc, "id", detail::make_string(jcid->sval));
                detail::obj_set(tc, "type", detail::make_string("function"));
                detail::obj_set(tc, "function", std::move(fn));

                // Merge consecutive function_call items into preceding assistant message cleanly
                bool merged = false;
                if (pending_reasoning.empty() && !out.messages.aval.empty()) {
                    auto& prev = out.messages.aval.back();
                    if (const auto* pr = prev.get("role"); pr && pr->is_string() && pr->sval == "assistant") {
                        auto it_tc = prev.oval.find("tool_calls");
                        if (it_tc != prev.oval.end() && it_tc->second.is_array()) {
                            it_tc->second.aval.push_back(std::move(tc));
                        } else {
                            json::JsonValue tcs = detail::make_array();
                            tcs.aval.push_back(std::move(tc));
                            detail::obj_set(prev, "tool_calls", std::move(tcs));
                        }
                        merged = true;
                    }
                }
                if (!merged) {
                    json::JsonValue am = detail::make_object();
                    detail::obj_set(am, "role", detail::make_string("assistant"));
                    detail::obj_set(am, "content", detail::make_null());
                    if (!pending_reasoning.empty()) {
                        detail::obj_set(am, "reasoning_content", detail::make_string(std::move(pending_reasoning)));
                        pending_reasoning.clear();
                    }
                    json::JsonValue tcs = detail::make_array();
                    tcs.aval.push_back(std::move(tc));
                    detail::obj_set(am, "tool_calls", std::move(tcs));
                    out.messages.aval.push_back(std::move(am));
                }
            } else if (itype == "function_call_output") {
                flush_orphan_reasoning();

                const auto* jcid = item.get("call_id");
                if (!jcid || !jcid->is_string() || jcid->sval.empty()) {
                    err = "input[" + std::to_string(idx) + "] function_call_output missing non-empty string 'call_id'";
                    return false;
                }
                const auto* jout = item.get("output");
                if (!jout || jout->is_null()) {
                    err = "input[" + std::to_string(idx) + "] function_call_output missing 'output'";
                    return false;
                }
                json::JsonValue norm_out;
                if (jout->is_string()) {
                    norm_out = detail::make_string(jout->sval);
                } else if (jout->is_array()) {
                    if (!detail::translate_message_content_parts(
                            *jout, /*allow_images=*/true, out.image_count, norm_out, err)) {
                        return false;
                    }
                } else {
                    err = "input[" + std::to_string(idx) + "] function_call_output 'output' must be a string or array";
                    return false;
                }

                json::JsonValue tm = detail::make_object();
                detail::obj_set(tm, "role", detail::make_string("tool"));
                detail::obj_set(tm, "tool_call_id", detail::make_string(jcid->sval));
                detail::obj_set(tm, "content", std::move(norm_out));
                out.messages.aval.push_back(std::move(tm));
            } else {
                err = "Unsupported Responses input[" + std::to_string(idx) + "] item type: '" + itype + "'";
                return false;
            }
        }
        flush_orphan_reasoning();
    } else {
        err = "'input' must be a string or an array of items";
        return false;
    }

    if (out.messages.aval.empty()) {
        err = "Responses request produced zero conversation messages";
        return false;
    }

    // 4. Optional max_output_tokens
    if (const auto* jmax = root.get("max_output_tokens"); jmax && !jmax->is_null()) {
        if (!jmax->is_int() || jmax->is_u64_overflow || jmax->ival <= 0) {
            err = "'max_output_tokens' must be a positive integer";
            return false;
        }
        out.max_output_tokens = static_cast<int32_t>(
            std::min<int64_t>(jmax->ival, static_cast<int64_t>(max_tokens_cap)));
        out.has_max_output_tokens = true;
    }

    // 5. Optional tools[] (supports BOTH flattened Responses form AND nested Chat Completions form!)
    out.tools = detail::make_array();
    if (const auto* jtools = root.get("tools"); jtools && !jtools->is_null()) {
        if (!jtools->is_array()) {
            err = "'tools' must be an array";
            return false;
        }
        for (size_t ti = 0; ti < jtools->aval.size(); ++ti) {
            const auto& t = jtools->aval[ti];
            if (!t.is_object()) {
                err = "tools[" + std::to_string(ti) + "] must be a JSON object";
                return false;
            }
            if (const auto* jt = t.get("type"); jt && !jt->is_null()) {
                if (!jt->is_string() || jt->sval != "function") {
                    err = "tools[" + std::to_string(ti) + "] only type=\"function\" is supported";
                    return false;
                }
            }
            const json::JsonValue* fn_src = &t;
            if (const auto* jfn = t.get("function"); jfn && !jfn->is_null()) {
                if (!jfn->is_object()) {
                    err = "tools[" + std::to_string(ti) + "].function must be a JSON object";
                    return false;
                }
                fn_src = jfn;
            }
            const auto* jname = fn_src->get("name");
            if (!jname || !jname->is_string() || jname->sval.empty()) {
                err = "tools[" + std::to_string(ti) + "] missing non-empty string 'name'";
                return false;
            }
            std::string desc;
            if (const auto* jdesc = fn_src->get("description"); jdesc && !jdesc->is_null()) {
                if (!jdesc->is_string()) {
                    err = "tools[" + std::to_string(ti) + "].description must be a string";
                    return false;
                }
                desc = jdesc->sval;
            }
            json::JsonValue params = detail::make_object();
            if (const auto* jp = fn_src->get("parameters"); jp && !jp->is_null()) {
                if (!jp->is_object()) {
                    err = "tools[" + std::to_string(ti) + "].parameters must be a JSON object";
                    return false;
                }
                params = *jp;
            }
            const json::JsonValue* jstrict = fn_src->get("strict");
            if (!jstrict && fn_src != &t) jstrict = t.get("strict");
            if (jstrict && !jstrict->is_null() && !jstrict->is_bool()) {
                err = "tools[" + std::to_string(ti) + "].strict must be a boolean";
                return false;
            }

            json::JsonValue fn = detail::make_object();
            detail::obj_set(fn, "name", detail::make_string(jname->sval));
            detail::obj_set(fn, "description", detail::make_string(std::move(desc)));
            detail::obj_set(fn, "parameters", std::move(params));
            if (jstrict && jstrict->is_bool()) {
                detail::obj_set(fn, "strict", detail::make_bool(jstrict->bval));
            }

            json::JsonValue oai_tool = detail::make_object();
            detail::obj_set(oai_tool, "type", detail::make_string("function"));
            detail::obj_set(oai_tool, "function", std::move(fn));
            out.tools.aval.push_back(std::move(oai_tool));
        }
        out.has_tools = !out.tools.aval.empty();
    }

    // 6. Optional tool_choice & parallel_tool_calls
    if (const auto* jtc = root.get("tool_choice"); jtc && !jtc->is_null()) {
        if (jtc->is_string()) {
            if (jtc->sval != "auto" && jtc->sval != "none" && jtc->sval != "required") {
                err = "Unsupported tool_choice string '" + jtc->sval +
                      "' (expected auto, none, or required)";
                return false;
            }
            out.tool_choice = detail::make_string(jtc->sval);
        } else if (jtc->is_object()) {
            const auto* jt = jtc->get("type");
            if (!jt || !jt->is_string() || jt->sval != "function") {
                err = "Object 'tool_choice' must have type=\"function\"";
                return false;
            }
            std::string fn_name;
            if (const auto* jfn = jtc->get("function"); jfn && jfn->is_object()) {
                if (const auto* jn = jfn->get("name"); jn && jn->is_string()) fn_name = jn->sval;
            } else if (const auto* jn = jtc->get("name"); jn && jn->is_string()) {
                fn_name = jn->sval;
            }
            if (fn_name.empty()) {
                err = "Object 'tool_choice' missing non-empty function 'name'";
                return false;
            }
            json::JsonValue fn = detail::make_object();
            detail::obj_set(fn, "name", detail::make_string(std::move(fn_name)));
            out.tool_choice = detail::make_object();
            detail::obj_set(out.tool_choice, "type", detail::make_string("function"));
            detail::obj_set(out.tool_choice, "function", std::move(fn));
        } else {
            err = "'tool_choice' must be a string or object";
            return false;
        }
        out.has_tool_choice = true;
    }

    if (const auto* jptc = root.get("parallel_tool_calls"); jptc && !jptc->is_null()) {
        if (!jptc->is_bool()) {
            err = "'parallel_tool_calls' must be a boolean";
            return false;
        }
        out.parallel_tool_calls = jptc->bval;
    }

    // 7. Optional text.format -> canonical response_format
    if (const auto* jtext = root.get("text"); jtext && !jtext->is_null()) {
        if (!jtext->is_object()) {
            err = "'text' must be a JSON object";
            return false;
        }
        if (const auto* jfmt = jtext->get("format"); jfmt && !jfmt->is_null()) {
            if (!jfmt->is_object()) {
                err = "'text.format' must be a JSON object";
                return false;
            }
            const auto* jft = jfmt->get("type");
            if (!jft || !jft->is_string()) {
                err = "'text.format.type' must be a string";
                return false;
            }
            if (jft->sval == "text") {
                out.response_format = detail::make_object();
                detail::obj_set(out.response_format, "type", detail::make_string("text"));
                out.has_response_format = true;
            } else if (jft->sval == "json_object") {
                out.response_format = detail::make_object();
                detail::obj_set(out.response_format, "type", detail::make_string("json_object"));
                out.has_response_format = true;
            } else if (jft->sval == "json_schema") {
                // Support both flattened Responses format and nested Chat Completions format
                const json::JsonValue* js_src = jfmt;
                if (const auto* nested = jfmt->get("json_schema"); nested && !nested->is_null()) {
                    if (!nested->is_object()) {
                        err = "'text.format.json_schema' must be a JSON object";
                        return false;
                    }
                    js_src = nested;
                }
                const auto* jschema = js_src->get("schema");
                if (!jschema || !jschema->is_object()) {
                    err = "'text.format' with type=\"json_schema\" requires object 'schema'";
                    return false;
                }
                std::string sname = "response_schema";
                if (const auto* jn = js_src->get("name"); jn && !jn->is_null()) {
                    if (!jn->is_string() || jn->sval.empty()) {
                        err = "'text.format.name' must be a non-empty string";
                        return false;
                    }
                    sname = jn->sval;
                }

                json::JsonValue js_obj = detail::make_object();
                detail::obj_set(js_obj, "name", detail::make_string(std::move(sname)));
                if (const auto* jd = js_src->get("description"); jd && !jd->is_null()) {
                    if (!jd->is_string()) {
                        err = "'text.format.description' must be a string";
                        return false;
                    }
                    detail::obj_set(js_obj, "description", detail::make_string(jd->sval));
                }
                detail::obj_set(js_obj, "schema", *jschema);
                if (const auto* jst = js_src->get("strict"); jst && !jst->is_null()) {
                    if (!jst->is_bool()) {
                        err = "'text.format.strict' must be a boolean";
                        return false;
                    }
                    detail::obj_set(js_obj, "strict", detail::make_bool(jst->bval));
                }

                out.response_format = detail::make_object();
                detail::obj_set(out.response_format, "type", detail::make_string("json_schema"));
                detail::obj_set(out.response_format, "json_schema", std::move(js_obj));
                out.has_response_format = true;
            } else {
                err = "Unsupported text.format.type: '" + jft->sval +
                      "' (expected text, json_object, or json_schema)";
                return false;
            }
        }
    }

    // 8. Optional reasoning.{effort, budget_tokens, summary}
    if (const auto* jr = root.get("reasoning"); jr && !jr->is_null()) {
        if (!jr->is_object()) {
            err = "'reasoning' must be a JSON object";
            return false;
        }
        if (const auto* je = jr->get("effort"); je && !je->is_null()) {
            std::string eff;
            if (je->is_string()) {
                eff = je->sval;
            } else if (je->is_int() && !je->is_u64_overflow && je->ival >= 1 && je->ival <= 100) {
                eff = std::to_string(je->ival);
            } else {
                err = "'reasoning.effort' must be a valid effort string or integer [1..100]";
                return false;
            }
            if (!detail::is_valid_reasoning_effort(eff)) {
                err = "Unsupported reasoning.effort: '" + eff + "'";
                return false;
            }
            const std::string lo = detail::to_lower_ascii(detail::trim_ws_view(eff));
            out.reasoning_effort    = lo;
            out.has_enable_thinking = true;
            out.enable_thinking     = (lo != "none" && lo != "off");
        }
        if (const auto* jbt = jr->get("budget_tokens"); jbt && !jbt->is_null()) {
            if (!jbt->is_int() || jbt->is_u64_overflow || jbt->ival < 0) {
                err = "'reasoning.budget_tokens' must be a non-negative integer";
                return false;
            }
            out.thinking_budget = static_cast<int32_t>(
                std::min<int64_t>(jbt->ival, static_cast<int64_t>(kMaxThinkingBudgetCap)));
            if (out.thinking_budget > 0) {
                if (out.has_enable_thinking && !out.enable_thinking) {
                    err = "Conflicting reasoning.effort=\"none\" and positive reasoning.budget_tokens";
                    return false;
                }
                out.has_enable_thinking = true;
                out.enable_thinking     = true;
            }
        }
        if (const auto* js = jr->get("summary"); js && !js->is_null()) {
            if (!js->is_string() ||
                (js->sval != "auto" && js->sval != "concise" && js->sval != "detailed")) {
                err = "'reasoning.summary' must be \"auto\", \"concise\", or \"detailed\"";
                return false;
            }
            out.reasoning_summary = js->sval;
        }
    }

    // 9. Optional sampling & misc fields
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
    if (const auto* j = root.get("seed"); j && !j->is_null()) {
        if (!j->is_int()) {
            err = "'seed' must be an integer";
            return false;
        }
        out.seed = j->as_u64(0ULL);
    }
    if (const auto* js = root.get("stop"); js && !js->is_null()) {
        if (js->is_string()) {
            if (!js->sval.empty()) out.stop_strings.push_back(js->sval);
        } else if (js->is_array()) {
            if (js->aval.size() > kMaxStopStrings) {
                err = "At most 16 stop strings are allowed";
                return false;
            }
            for (const auto& s : js->aval) {
                if (!s.is_string()) {
                    err = "'stop' array elements must be strings";
                    return false;
                }
                if (!s.sval.empty()) out.stop_strings.push_back(s.sval);
            }
        } else {
            err = "'stop' must be a string or array of strings";
            return false;
        }
    }
    if (const auto* js = root.get("stream"); js && !js->is_null()) {
        if (!js->is_bool()) {
            err = "'stream' must be a boolean";
            return false;
        }
        out.stream = js->bval;
    }
    if (const auto* jst = root.get("store"); jst && !jst->is_null()) {
        if (!jst->is_bool()) {
            err = "'store' must be a boolean";
            return false;
        }
        out.store     = jst->bval;
        out.has_store = true;
    }
    if (const auto* jpr = root.get("previous_response_id"); jpr && !jpr->is_null()) {
        if (!jpr->is_string()) {
            err = "'previous_response_id' must be a string";
            return false;
        }
        out.previous_response_id = jpr->sval;
    }
    if (const auto* jmd = root.get("metadata"); jmd && !jmd->is_null()) {
        if (!jmd->is_object()) {
            err = "'metadata' must be a JSON object";
            return false;
        }
        out.has_metadata = true;
        out.metadata     = *jmd;
    }

    return true;
}

// ============================================================================
// Response Status, Usage & Non-Streaming OpenAI Responses JSON Builder
// ============================================================================

inline const char* map_response_status(
    FinishReason eng_reason,
    bool has_tool_calls,
    bool hit_stop_sequence) noexcept
{
    if (has_tool_calls || hit_stop_sequence) return "completed";
    if (eng_reason == FinishReason::kLength) return "incomplete";
    return "completed";
}

inline std::string make_response_id(uint64_t seq) {
    return "resp_" + std::to_string(seq);
}

struct ResponsesUsage {
    int input_tokens     = 0;
    int cached_tokens    = 0;
    int output_tokens    = 0;
    int reasoning_tokens = 0;
};

struct ResponsesBuildInput {
    std::string                        id;         // e.g. "resp_..."
    int64_t                            created_at = 0;
    std::string                        model;
    std::string                        status = "completed"; // "completed" | "incomplete"
    std::string                        incomplete_reason = "max_output_tokens";
    std::string                        reasoning_content;
    std::string                        content;
    std::vector<proto::ParsedToolCall> tool_calls;
    ResponsesUsage                     usage;
};

namespace detail {

inline void append_responses_usage_json(const ResponsesUsage& u, std::string& out) {
    const int in_tok  = std::max(0, u.input_tokens);
    const int c_tok   = std::max(0, u.cached_tokens);
    const int out_tok = std::max(0, u.output_tokens);
    const int r_tok   = std::max(0, u.reasoning_tokens);
    out += "{\"input_tokens\":" + std::to_string(in_tok) +
           ",\"input_tokens_details\":{\"cached_tokens\":" + std::to_string(c_tok) + "}" +
           ",\"output_tokens\":" + std::to_string(out_tok) +
           ",\"output_tokens_details\":{\"reasoning_tokens\":" + std::to_string(r_tok) + "}" +
           ",\"total_tokens\":" + std::to_string(in_tok + out_tok) + "}";
}

inline std::string build_reasoning_item_json(
    std::string_view item_id,
    std::string_view status,
    std::string_view reasoning_text,
    bool empty_summary = false)
{
    std::string s = "{\"id\":" + json_quote(item_id) +
                    ",\"type\":\"reasoning\",\"status\":" + json_quote(status) +
                    ",\"summary\":[";
    if (!empty_summary) {
        s += "{\"type\":\"summary_text\",\"text\":" + json_quote(reasoning_text) + "}";
    }
    s += "]}";
    return s;
}

inline std::string build_message_item_json(
    std::string_view item_id,
    std::string_view status,
    std::string_view text,
    bool empty_content = false)
{
    std::string s = "{\"id\":" + json_quote(item_id) +
                    ",\"type\":\"message\",\"status\":" + json_quote(status) +
                    ",\"role\":\"assistant\",\"content\":[";
    if (!empty_content) {
        s += "{\"type\":\"output_text\",\"text\":" + json_quote(text) + ",\"annotations\":[]}";
    }
    s += "]}";
    return s;
}

inline std::string build_function_call_item_json(
    std::string_view item_id,
    std::string_view status,
    std::string_view call_id,
    std::string_view name,
    std::string_view arguments)
{
    return "{\"id\":" + json_quote(item_id) +
           ",\"type\":\"function_call\",\"status\":" + json_quote(status) +
           ",\"call_id\":" + json_quote(call_id) +
           ",\"name\":" + json_quote(name) +
           ",\"arguments\":" + json_quote(arguments) + "}";
}

} // namespace detail

inline std::string build_responses_json(const ResponsesBuildInput& in) {
    const std::string_view resp_id = in.id.empty() ? std::string_view("resp_0") : std::string_view(in.id);
    const std::string_view status  = in.status.empty() ? std::string_view("completed") : std::string_view(in.status);
    const bool is_incomplete       = (status == "incomplete");

    std::string out;
    out.reserve(512 + in.reasoning_content.size() + in.content.size() * 2 + in.tool_calls.size() * 160);

    out += "{\"id\":" + detail::json_quote(resp_id) +
           ",\"object\":\"response\",\"created_at\":" + std::to_string(in.created_at) +
           ",\"status\":" + detail::json_quote(status) +
           ",\"error\":null,\"incomplete_details\":";
    if (is_incomplete) {
        const std::string_view reason = in.incomplete_reason.empty()
            ? std::string_view("max_output_tokens")
            : std::string_view(in.incomplete_reason);
        out += "{\"reason\":" + detail::json_quote(reason) + "}";
    } else {
        out += "null";
    }
    out += ",\"model\":" + detail::json_quote(in.model) + ",\"output\":[";

    int item_idx = 0;
    bool first_item = true;
    auto sep = [&]() {
        if (!first_item) out.push_back(',');
        first_item = false;
    };

    if (!in.reasoning_content.empty()) {
        sep();
        const std::string item_id = "rs_" + std::string(resp_id) + "_" + std::to_string(item_idx++);
        out += detail::build_reasoning_item_json(item_id, "completed", in.reasoning_content);
    }

    if (!in.content.empty() || (in.tool_calls.empty() && in.reasoning_content.empty())) {
        sep();
        const std::string item_id = "msg_" + std::string(resp_id) + "_" + std::to_string(item_idx++);
        out += detail::build_message_item_json(item_id, status, in.content);
    }

    for (size_t i = 0; i < in.tool_calls.size(); ++i) {
        sep();
        const auto& tc = in.tool_calls[i];
        const std::string item_id = "fc_" + std::string(resp_id) + "_" + std::to_string(item_idx++);
        const std::string call_id = tc.id.empty() ? ("call_" + std::to_string(i)) : tc.id;
        const std::string_view args = tc.arguments.empty() ? std::string_view("{}") : std::string_view(tc.arguments);
        out += detail::build_function_call_item_json(item_id, "completed", call_id, tc.name, args);
    }

    out += "],\"output_text\":" + detail::json_quote(in.content) + ",\"usage\":";
    detail::append_responses_usage_json(in.usage, out);
    out.push_back('}');
    return out;
}

// ============================================================================
// Streaming SSE Encoder: OpenAI /v1/responses SSE State Machine
// Emits exact `event: <type>\ndata: <json>\n\n` frames:
//   response.created ->
//   (response.output_item.added / *.delta / *.done / response.output_item.done)* ->
//   response.completed (or response.incomplete) with full output + usage + cached_tokens
// ============================================================================

class ResponsesSseEncoder {
public:
    ResponsesSseEncoder(
        std::string response_id,
        std::string model,
        int64_t created_at = 0)
        : resp_id_(response_id.empty() ? "resp_0" : std::move(response_id)),
          model_(std::move(model)),
          created_at_(created_at) {}

    std::string emit_created() {
        std::string out;
        ensure_started(out);
        return out;
    }

    std::string push_reasoning(std::string_view delta) {
        if (finished_ || delta.empty()) return {};
        std::string out;
        ensure_started(out);
        if (active_kind_ != ItemKind::Reasoning) {
            close_active_item(out);
            open_reasoning_item(out);
        }
        active_text_.append(delta.data(), delta.size());
        append_event(out, "response.reasoning_summary_text.delta",
            "{\"type\":\"response.reasoning_summary_text.delta\",\"sequence_number\":" +
            std::to_string(next_seq_++) +
            ",\"item_id\":" + detail::json_quote(active_item_id_) +
            ",\"output_index\":" + std::to_string(active_output_idx_) +
            ",\"summary_index\":0,\"delta\":" + detail::json_quote(delta) + "}");
        return out;
    }

    std::string push_text(std::string_view delta) {
        if (finished_ || delta.empty()) return {};
        std::string out;
        ensure_started(out);
        if (active_kind_ != ItemKind::Message) {
            close_active_item(out);
            open_message_item(out);
        }
        active_text_.append(delta.data(), delta.size());
        total_output_text_.append(delta.data(), delta.size());
        append_event(out, "response.output_text.delta",
            "{\"type\":\"response.output_text.delta\",\"sequence_number\":" +
            std::to_string(next_seq_++) +
            ",\"item_id\":" + detail::json_quote(active_item_id_) +
            ",\"output_index\":" + std::to_string(active_output_idx_) +
            ",\"content_index\":0,\"delta\":" + detail::json_quote(delta) + "}");
        return out;
    }

    std::string push_tool_delta(const proto::StreamToolCallDelta& td) {
        if (finished_) return {};
        std::string out;
        ensure_started(out);

        const bool starts_new =
            td.is_opening ||
            !td.id.empty() ||
            active_kind_ != ItemKind::FunctionCall ||
            td.index != active_tool_idx_;

        if (starts_new) {
            close_active_item(out);
            const std::string cid = td.id.empty()
                ? ("call_" + std::to_string(next_output_idx_))
                : td.id;
            open_function_call_item(td.index, cid, td.name, out);
        }
        if (!td.arguments_delta.empty()) {
            active_text_.append(td.arguments_delta.data(), td.arguments_delta.size());
            append_event(out, "response.function_call_arguments.delta",
                "{\"type\":\"response.function_call_arguments.delta\",\"sequence_number\":" +
                std::to_string(next_seq_++) +
                ",\"item_id\":" + detail::json_quote(active_item_id_) +
                ",\"output_index\":" + std::to_string(active_output_idx_) +
                ",\"delta\":" + detail::json_quote(td.arguments_delta) + "}");
        }
        return out;
    }

    // Unified entry point consuming StreamParseDelta directly from IStreamOutputParser
    std::string push_delta(const proto::StreamParseDelta& delta) {
        if (finished_) return {};
        std::string out;
        if (!delta.reasoning_delta.empty()) out += push_reasoning(delta.reasoning_delta);
        if (!delta.content_delta.empty())   out += push_text(delta.content_delta);
        for (const auto& td : delta.tool_deltas) {
            out += push_tool_delta(td);
        }
        return out;
    }

    // Finalize stream: closes any open item, emits `response.completed` (or `response.incomplete`)
    // containing full output array, output_text, and usage + input_tokens_details.cached_tokens.
    std::string finish(
        const ResponsesUsage& usage,
        std::string_view status = "completed",
        std::string_view incomplete_reason = "max_output_tokens")
    {
        if (finished_) return {};
        std::string out;
        ensure_started(out);
        close_active_item(out);

        const std::string_view eff_status = status.empty() ? std::string_view("completed") : status;
        const bool is_incomplete = (eff_status == "incomplete");
        const std::string_view ev_name = is_incomplete ? "response.incomplete" : "response.completed";

        std::string resp_obj =
            "{\"id\":" + detail::json_quote(resp_id_) +
            ",\"object\":\"response\",\"created_at\":" + std::to_string(created_at_) +
            ",\"status\":" + detail::json_quote(eff_status) +
            ",\"error\":null,\"incomplete_details\":";
        if (is_incomplete) {
            const std::string_view r = incomplete_reason.empty()
                ? std::string_view("max_output_tokens")
                : incomplete_reason;
            resp_obj += "{\"reason\":" + detail::json_quote(r) + "}";
        } else {
            resp_obj += "null";
        }
        resp_obj += ",\"model\":" + detail::json_quote(model_) + ",\"output\":[";
        for (size_t i = 0; i < completed_items_json_.size(); ++i) {
            if (i > 0) resp_obj.push_back(',');
            resp_obj += completed_items_json_[i];
        }
        resp_obj += "],\"output_text\":" + detail::json_quote(total_output_text_) + ",\"usage\":";
        detail::append_responses_usage_json(usage, resp_obj);
        resp_obj.push_back('}');

        append_event(out, ev_name,
            "{\"type\":" + detail::json_quote(ev_name) +
            ",\"sequence_number\":" + std::to_string(next_seq_++) +
            ",\"response\":" + resp_obj + "}");

        finished_ = true;
        return out;
    }

    bool started() const noexcept             { return started_; }
    bool finished() const noexcept            { return finished_; }
    int  output_items_opened() const noexcept { return next_output_idx_; }
    int  sequence_number() const noexcept     { return next_seq_; }

private:
    enum class ItemKind : uint8_t { None, Reasoning, Message, FunctionCall };

    std::string resp_id_;
    std::string model_;
    int64_t     created_at_ = 0;

    bool        started_           = false;
    bool        finished_          = false;
    int         next_seq_          = 0;
    int         next_output_idx_   = 0;
    ItemKind    active_kind_       = ItemKind::None;
    int         active_output_idx_ = -1;
    int         active_tool_idx_   = -1;
    std::string active_item_id_;
    std::string active_call_id_;
    std::string active_call_name_;
    std::string active_text_;

    std::string              total_output_text_;
    std::vector<std::string> completed_items_json_;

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
        const std::string resp_obj =
            "{\"id\":" + detail::json_quote(resp_id_) +
            ",\"object\":\"response\",\"created_at\":" + std::to_string(created_at_) +
            ",\"status\":\"in_progress\",\"error\":null,\"incomplete_details\":null,\"model\":" +
            detail::json_quote(model_) + ",\"output\":[],\"output_text\":\"\",\"usage\":null}";
        append_event(out, "response.created",
            "{\"type\":\"response.created\",\"sequence_number\":" + std::to_string(next_seq_++) +
            ",\"response\":" + resp_obj + "}");
    }

    void open_reasoning_item(std::string& out) {
        active_kind_       = ItemKind::Reasoning;
        active_output_idx_ = next_output_idx_++;
        active_tool_idx_   = -1;
        active_item_id_    = "rs_" + resp_id_ + "_" + std::to_string(active_output_idx_);
        active_call_id_.clear();
        active_call_name_.clear();
        active_text_.clear();

        const std::string item_json = detail::build_reasoning_item_json(
            active_item_id_, "in_progress", "", /*empty_summary=*/true);
        append_event(out, "response.output_item.added",
            "{\"type\":\"response.output_item.added\",\"sequence_number\":" +
            std::to_string(next_seq_++) +
            ",\"output_index\":" + std::to_string(active_output_idx_) +
            ",\"item\":" + item_json + "}");
    }

    void open_message_item(std::string& out) {
        active_kind_       = ItemKind::Message;
        active_output_idx_ = next_output_idx_++;
        active_tool_idx_   = -1;
        active_item_id_    = "msg_" + resp_id_ + "_" + std::to_string(active_output_idx_);
        active_call_id_.clear();
        active_call_name_.clear();
        active_text_.clear();

        const std::string item_json = detail::build_message_item_json(
            active_item_id_, "in_progress", "", /*empty_content=*/true);
        append_event(out, "response.output_item.added",
            "{\"type\":\"response.output_item.added\",\"sequence_number\":" +
            std::to_string(next_seq_++) +
            ",\"output_index\":" + std::to_string(active_output_idx_) +
            ",\"item\":" + item_json + "}");

        append_event(out, "response.content_part.added",
            "{\"type\":\"response.content_part.added\",\"sequence_number\":" +
            std::to_string(next_seq_++) +
            ",\"item_id\":" + detail::json_quote(active_item_id_) +
            ",\"output_index\":" + std::to_string(active_output_idx_) +
            ",\"content_index\":0,\"part\":{\"type\":\"output_text\",\"text\":\"\",\"annotations\":[]}}");
    }

    void open_function_call_item(int tool_idx, std::string_view call_id,
                                 std::string_view name, std::string& out)
    {
        active_kind_       = ItemKind::FunctionCall;
        active_output_idx_ = next_output_idx_++;
        active_tool_idx_   = tool_idx;
        active_item_id_    = "fc_" + resp_id_ + "_" + std::to_string(active_output_idx_);
        active_call_id_.assign(call_id.data(), call_id.size());
        active_call_name_.assign(name.data(), name.size());
        active_text_.clear();

        const std::string item_json = detail::build_function_call_item_json(
            active_item_id_, "in_progress", active_call_id_, active_call_name_, "");
        append_event(out, "response.output_item.added",
            "{\"type\":\"response.output_item.added\",\"sequence_number\":" +
            std::to_string(next_seq_++) +
            ",\"output_index\":" + std::to_string(active_output_idx_) +
            ",\"item\":" + item_json + "}");
    }

    void close_active_item(std::string& out) {
        if (active_kind_ == ItemKind::None) return;

        std::string done_item_json;
        if (active_kind_ == ItemKind::Reasoning) {
            append_event(out, "response.reasoning_summary_text.done",
                "{\"type\":\"response.reasoning_summary_text.done\",\"sequence_number\":" +
                std::to_string(next_seq_++) +
                ",\"item_id\":" + detail::json_quote(active_item_id_) +
                ",\"output_index\":" + std::to_string(active_output_idx_) +
                ",\"summary_index\":0,\"text\":" + detail::json_quote(active_text_) + "}");
            done_item_json = detail::build_reasoning_item_json(active_item_id_, "completed", active_text_);
        } else if (active_kind_ == ItemKind::Message) {
            append_event(out, "response.output_text.done",
                "{\"type\":\"response.output_text.done\",\"sequence_number\":" +
                std::to_string(next_seq_++) +
                ",\"item_id\":" + detail::json_quote(active_item_id_) +
                ",\"output_index\":" + std::to_string(active_output_idx_) +
                ",\"content_index\":0,\"text\":" + detail::json_quote(active_text_) + "}");
            append_event(out, "response.content_part.done",
                "{\"type\":\"response.content_part.done\",\"sequence_number\":" +
                std::to_string(next_seq_++) +
                ",\"item_id\":" + detail::json_quote(active_item_id_) +
                ",\"output_index\":" + std::to_string(active_output_idx_) +
                ",\"content_index\":0,\"part\":{\"type\":\"output_text\",\"text\":" +
                detail::json_quote(active_text_) + ",\"annotations\":[]}}");
            done_item_json = detail::build_message_item_json(active_item_id_, "completed", active_text_);
        } else {
            const std::string_view final_args =
                active_text_.empty() ? std::string_view("{}") : std::string_view(active_text_);
            append_event(out, "response.function_call_arguments.done",
                "{\"type\":\"response.function_call_arguments.done\",\"sequence_number\":" +
                std::to_string(next_seq_++) +
                ",\"item_id\":" + detail::json_quote(active_item_id_) +
                ",\"output_index\":" + std::to_string(active_output_idx_) +
                ",\"name\":" + detail::json_quote(active_call_name_) +
                ",\"arguments\":" + detail::json_quote(final_args) + "}");
            done_item_json = detail::build_function_call_item_json(
                active_item_id_, "completed", active_call_id_, active_call_name_, final_args);
        }

        append_event(out, "response.output_item.done",
            "{\"type\":\"response.output_item.done\",\"sequence_number\":" +
            std::to_string(next_seq_++) +
            ",\"output_index\":" + std::to_string(active_output_idx_) +
            ",\"item\":" + done_item_json + "}");
        completed_items_json_.push_back(std::move(done_item_json));

        active_kind_       = ItemKind::None;
        active_output_idx_ = -1;
        active_tool_idx_   = -1;
        active_item_id_.clear();
        active_call_id_.clear();
        active_call_name_.clear();
        active_text_.clear();
    }
};

} // namespace sybila::responses
