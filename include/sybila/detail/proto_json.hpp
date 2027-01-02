#pragma once

// ============================================================================
// sybila_core: Shared Protocol JSON Builder, Escaper, Serializer & Base64 Utils
// Pure C++20, zero GPU deps, zero link deps.
// ============================================================================

#include "runtime/mini_json.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace sybila::proto_detail {

inline constexpr size_t kDefaultMaxRawImageBytes = 128ULL * 1024ULL * 1024ULL;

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

inline std::string trim_ws(std::string_view s) {
    return std::string(trim_ws_view(s));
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

// Compile-time HtmlSafe=true also escapes '<', '>', '&' (for browser/gateway JSON safety).
template <bool HtmlSafe = false>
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
                if constexpr (HtmlSafe) {
                    if (c == '<') { out += "\\u003c"; break; }
                    if (c == '>') { out += "\\u003e"; break; }
                    if (c == '&') { out += "\\u0026"; break; }
                }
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

template <bool HtmlSafe = false>
inline std::string json_quote(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 4);
    out.push_back('"');
    escape_json_string<HtmlSafe>(s, out);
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
            escape_json_string<false>(v.sval, out);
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
                escape_json_string<false>(*keys[i], out);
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

inline bool is_allowed_image_media_type(std::string_view mt, std::string& normalized) {
    normalized = to_lower_ascii(mt);
    return normalized == "image/png"  ||
           normalized == "image/jpeg" ||
           normalized == "image/webp" ||
           normalized == "image/gif";
}

inline bool validate_base64_payload(std::string_view data,
                                    std::string& clean_out,
                                    std::string& err,
                                    const char* field_label = "image source.data",
                                    size_t max_raw_bytes = kDefaultMaxRawImageBytes)
{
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
            err = std::string("Invalid base64 character in ") + (field_label ? field_label : "payload");
            return false;
        }
        ++data_chars;
        clean_out.push_back(ch);
        if ((data_chars / 4u) * 3u > max_raw_bytes) {
            err = "Base64 image payload exceeds 128 MiB limit";
            return false;
        }
    }
    if (data_chars < 2 || (data_chars % 4u) == 1u) {
        err = "Invalid or empty base64 image payload";
        return false;
    }
    if (pad_chars > 0 && ((data_chars + pad_chars) % 4u) != 0u) {
        err = std::string("Invalid base64 padding alignment in ") + (field_label ? field_label : "payload");
        return false;
    }
    const size_t decoded_bytes = (data_chars / 4u) * 3u +
                                 ((data_chars % 4u == 2u) ? 1u : (data_chars % 4u == 3u ? 2u : 0u));
    if (decoded_bytes == 0 || decoded_bytes > max_raw_bytes) {
        err = "Base64 image decoded size out of bounds";
        return false;
    }
    return true;
}

inline void append_sse_event(std::string& out, std::string_view event_name, std::string_view data_json) {
    out += "event: ";
    out.append(event_name.data(), event_name.size());
    out += "\ndata: ";
    out.append(data_json.data(), data_json.size());
    out += "\n\n";
}

} // namespace sybila::proto_detail
