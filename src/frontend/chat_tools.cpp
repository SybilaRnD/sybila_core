#include "sybila/chat_tools.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace sybila::proto {

// ============================================================================
// Shared RFC 8259 JSON Serialization & String Helpers
// ============================================================================

void escape_json_string(std::string_view s, std::string& out) {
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

std::string json_quote(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 4);
    out.push_back('"');
    escape_json_string(s, out);
    out.push_back('"');
    return out;
}

namespace {

inline void append_json_double(double d, std::string& out) {
    if (!std::isfinite(d)) { out += "null"; return; }
    if (d == 0.0) { out += std::signbit(d) ? "-0.0" : "0.0"; return; }
    char buf[64];
    static constexpr const char* kFmts[] = {"%.15g", "%.16g", "%.17g"};
    bool matched = false;
    for (const char* fmt : kFmts) {
        std::snprintf(buf, sizeof(buf), fmt, d);
        char* ep = nullptr;
        if (std::strtod(buf, &ep) == d && ep != buf) { matched = true; break; }
    }
    if (!matched) std::snprintf(buf, sizeof(buf), "%.17g", d);
    out += buf;
    if (!std::strchr(buf, '.') && !std::strchr(buf, 'e') && !std::strchr(buf, 'E')) {
        out += ".0";
    }
}

inline std::string to_lower_ascii(std::string_view s) {
    std::string out(s.size(), '\0');
    for (size_t i = 0; i < s.size(); ++i) {
        out[i] = static_cast<char>(std::tolower(static_cast<unsigned char>(s[i])));
    }
    return out;
}

inline std::string strip_ascii_ws(std::string_view s) {
    size_t b = 0;
    while (b < s.size() && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
    size_t e = s.size();
    while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
    return std::string(s.substr(b, e - b));
}

inline std::string rstrip_spaces(std::string_view s) {
    size_t end = s.size();
    while (end > 0 && s[end - 1] == ' ') --end;
    return std::string(s.substr(0, end));
}

inline bool is_unicode_ws_at(std::string_view s, size_t pos, size_t& clen) {
    const unsigned char b0 = static_cast<unsigned char>(s[pos]);
    if (b0 < 0x80u) {
        clen = 1;
        return b0 == ' ' || b0 == '\t' || b0 == '\n' || b0 == '\r' || b0 == '\v' || b0 == '\f' ||
               b0 == 0x1Cu || b0 == 0x1Du || b0 == 0x1Eu || b0 == 0x1Fu;
    }
    if ((b0 & 0xE0u) == 0xC0u && pos + 1 < s.size()) {
        const unsigned char b1 = static_cast<unsigned char>(s[pos + 1]);
        if ((b1 & 0xC0u) == 0x80u) {
            uint32_t cp = (static_cast<uint32_t>(b0 & 0x1Fu) << 6) | static_cast<uint32_t>(b1 & 0x3Fu);
            clen = 2;
            return cp == 0x0085u || cp == 0x00A0u;
        }
    } else if ((b0 & 0xF0u) == 0xE0u && pos + 2 < s.size()) {
        const unsigned char b1 = static_cast<unsigned char>(s[pos + 1]);
        const unsigned char b2 = static_cast<unsigned char>(s[pos + 2]);
        if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u) {
            uint32_t cp = (static_cast<uint32_t>(b0 & 0x0Fu) << 12) |
                          (static_cast<uint32_t>(b1 & 0x3Fu) << 6) |
                          static_cast<uint32_t>(b2 & 0x3Fu);
            clen = 3;
            return cp == 0x1680u || (cp >= 0x2000u && cp <= 0x200Au) ||
                   cp == 0x2028u || cp == 0x2029u || cp == 0x202Fu ||
                   cp == 0x205Fu || cp == 0x3000u;
        }
    }
    clen = 1;
    return false;
}

inline std::string lstrip_unicode(std::string_view s) {
    size_t i = 0;
    while (i < s.size()) {
        size_t cl = 1;
        if (!is_unicode_ws_at(s, i, cl)) break;
        i += cl;
    }
    return std::string(s.substr(i));
}

inline std::string rstrip_unicode(std::string_view s) {
    size_t end = s.size();
    while (end > 0) {
        size_t start = end - 1, back = 0;
        while (start > 0 && back < 3 && (static_cast<unsigned char>(s[start]) & 0xC0u) == 0x80u) {
            --start; ++back;
        }
        size_t cl = 1;
        if (is_unicode_ws_at(s, start, cl) && start + cl == end) end = start;
        else break;
    }
    return std::string(s.substr(0, end));
}

inline std::string strip_unicode(std::string_view s) {
    return rstrip_unicode(lstrip_unicode(s));
}

inline std::string make_mistral_call_id(uint64_t seed_counter) {
    static constexpr char kAlphaNum[] =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789";
    uint64_t x = seed_counter * 0x9E3779B97F4A7C15ULL ^ 0xBF58476D1CE4E5B9ULL;
    std::string id(9, 'a');
    for (int i = 0; i < 9; ++i) {
        x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
        uint64_t r = x * 0x2545F4914F6CDD1DULL;
        id[static_cast<size_t>(i)] = kAlphaNum[r % 62u];
    }
    return id;
}

inline size_t find_first_json_value_end(std::string_view s) {
    size_t i = 0;
    const size_t n = s.size();
    while (i < n && std::isspace(static_cast<unsigned char>(s[i]))) ++i;
    if (i >= n) return std::string::npos;

    char c = s[i];
    if (c == '{' || c == '[') {
        int depth = 0;
        bool in_str = false, esc = false;
        for (; i < n; ++i) {
            char ch = s[i];
            if (in_str) {
                if (esc) { esc = false; continue; }
                if (ch == '\\') { esc = true; continue; }
                if (ch == '"') in_str = false;
            } else {
                if (ch == '"') in_str = true;
                else if (ch == '{' || ch == '[') ++depth;
                else if (ch == '}' || ch == ']') {
                    --depth;
                    if (depth == 0) return i + 1;
                    if (depth < 0) return std::string::npos;
                }
            }
        }
        return std::string::npos;
    }
    if (c == '"') {
        bool esc = false;
        for (++i; i < n; ++i) {
            if (esc) { esc = false; continue; }
            if (s[i] == '\\') { esc = true; continue; }
            if (s[i] == '"') return i + 1;
        }
        return std::string::npos;
    }
    if (n - i >= 4 && s.substr(i, 4) == "true")  return i + 4;
    if (n - i >= 5 && s.substr(i, 5) == "false") return i + 5;
    if (n - i >= 4 && s.substr(i, 4) == "null")  return i + 4;
    if (c == '-' || std::isdigit(static_cast<unsigned char>(c))) {
        size_t j = i + 1;
        while (j < n && (std::isdigit(static_cast<unsigned char>(s[j])) ||
                         s[j] == '.' || s[j] == 'e' || s[j] == 'E' ||
                         s[j] == '+' || s[j] == '-')) {
            ++j;
        }
        return j;
    }
    return std::string::npos;
}

inline void append_tokens(std::vector<int32_t>& dst, const std::vector<int32_t>& src) {
    dst.insert(dst.end(), src.begin(), src.end());
}

inline std::string json_as_text(const json::JsonValue& v) {
    if (v.is_string()) return v.as_string();
    return serialize_json_value(v, /*python_spaces=*/true);
}

inline std::string json_id_to_string(const json::JsonValue& v) {
    if (v.is_string()) return v.as_string();
    if (v.is_signed_int()) return std::to_string(v.ival);
    if (v.is_int()) return std::to_string(static_cast<uint64_t>(v.ival));
    if (v.is_bool()) return v.bval ? "True" : "False";
    return serialize_json_value(v, /*python_spaces=*/true);
}

inline void serialize_ordered_object(
    const std::vector<std::pair<std::string, json::JsonValue>>& pairs,
    std::string& out, bool python_spaces = true) {
    const char* colon = python_spaces ? ": " : ":";
    const char* comma = python_spaces ? ", " : ",";
    out.push_back('{');
    for (size_t i = 0; i < pairs.size(); ++i) {
        if (i > 0) out += comma;
        out.push_back('"');
        escape_json_string(pairs[i].first, out);
        out.push_back('"');
        out += colon;
        serialize_json_value(pairs[i].second, out, python_spaces);
    }
    out.push_back('}');
}

inline size_t partial_suffix_holdback(std::string_view buf,
                                      const std::string_view* tags, size_t n_tags) {
    size_t hold = 0;
    for (size_t m = 0; m < n_tags; ++m) {
        const auto mk = tags[m];
        if (mk.size() <= 1) continue;
        const size_t max_k = std::min(mk.size() - 1, buf.size());
        for (size_t k = max_k; k > hold; --k) {
            if (std::memcmp(buf.data() + buf.size() - k, mk.data(), k) == 0) {
                hold = k;
                break;
            }
        }
    }
    return hold;
}

} // namespace

void serialize_json_value(const json::JsonValue& v, std::string& out, bool python_spaces) {
    using T = json::JsonValue::Type;
    const char* colon = python_spaces ? ": " : ":";
    const char* comma = python_spaces ? ", " : ",";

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
                if (i > 0) out += comma;
                serialize_json_value(v.aval[i], out, python_spaces);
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
                if (i > 0) out += comma;
                out.push_back('"');
                escape_json_string(*keys[i], out);
                out.push_back('"');
                out += colon;
                serialize_json_value(v.oval.at(*keys[i]), out, python_spaces);
            }
            out.push_back('}');
            break;
        }
    }
}

std::string serialize_json_value(const json::JsonValue& v, bool python_spaces) {
    std::string out;
    serialize_json_value(v, out, python_spaces);
    return out;
}

// ============================================================================
// Utf8StreamDecoder & StopMatcher
// ============================================================================

std::string Utf8StreamDecoder::push(std::string_view bytes) {
    buf_.append(bytes.data(), bytes.size());
    return emit_complete(false);
}

std::string Utf8StreamDecoder::flush() {
    return emit_complete(true);
}

std::string Utf8StreamDecoder::emit_complete(bool force_flush) {
    std::string out;
    size_t i = 0;
    const size_t n = buf_.size();
    while (i < n) {
        const uint8_t b0 = static_cast<uint8_t>(buf_[i]);
        if (b0 < 0x80u) { out.push_back(static_cast<char>(b0)); ++i; continue; }
        size_t need = 0;
        if (b0 >= 0xC2u && b0 <= 0xDFu) need = 2;
        else if (b0 >= 0xE0u && b0 <= 0xEFu) need = 3;
        else if (b0 >= 0xF0u && b0 <= 0xF4u) need = 4;
        else { out += "\xEF\xBF\xBD"; ++i; continue; }
        if (i + need > n) {
            if (!force_flush) {
                // Fail fast if already-available continuation bytes are invalid!
                bool partial_ok = true;
                for (size_t k = 1; i + k < n; ++k) {
                    const uint8_t bk = static_cast<uint8_t>(buf_[i + k]);
                    if ((bk & 0xC0u) != 0x80u) { partial_ok = false; break; }
                    if (k == 1) {
                        if (b0 == 0xE0u && bk < 0xA0u) { partial_ok = false; break; }
                        if (b0 == 0xEDu && bk >= 0xA0u) { partial_ok = false; break; } // surrogate
                        if (b0 == 0xF0u && bk < 0x90u) { partial_ok = false; break; }
                        if (b0 == 0xF4u && bk >= 0x90u) { partial_ok = false; break; } // > U+10FFFF
                    }
                }
                if (partial_ok) break;
                out += "\xEF\xBF\xBD";
                ++i;
                continue;
            }
            out += "\xEF\xBF\xBD";
            ++i;
            continue;
        }
        bool valid = true;
        for (size_t k = 1; k < need; ++k) {
            if ((static_cast<uint8_t>(buf_[i + k]) & 0xC0u) != 0x80u) { valid = false; break; }
        }
        if (valid) {
            uint32_t cp = 0;
            if (need == 2) {
                cp = (static_cast<uint32_t>(b0 & 0x1Fu) << 6) |
                     static_cast<uint32_t>(static_cast<uint8_t>(buf_[i + 1]) & 0x3Fu);
                if (cp < 0x80u) valid = false;
            } else if (need == 3) {
                cp = (static_cast<uint32_t>(b0 & 0x0Fu) << 12) |
                     (static_cast<uint32_t>(static_cast<uint8_t>(buf_[i + 1]) & 0x3Fu) << 6) |
                     static_cast<uint32_t>(static_cast<uint8_t>(buf_[i + 2]) & 0x3Fu);
                if (cp < 0x800u || (cp >= 0xD800u && cp <= 0xDFFFu)) valid = false;
            } else {
                cp = (static_cast<uint32_t>(b0 & 0x07u) << 18) |
                     (static_cast<uint32_t>(static_cast<uint8_t>(buf_[i + 1]) & 0x3Fu) << 12) |
                     (static_cast<uint32_t>(static_cast<uint8_t>(buf_[i + 2]) & 0x3Fu) << 6) |
                     static_cast<uint32_t>(static_cast<uint8_t>(buf_[i + 3]) & 0x3Fu);
                if (cp < 0x10000u || cp > 0x10FFFFu) valid = false;
            }
        }
        if (valid) { out.append(buf_.data() + i, need); i += need; }
        else { out += "\xEF\xBF\xBD"; ++i; }
    }
    buf_.erase(0, i);
    return out;
}

StopMatcher::StopMatcher(std::vector<std::string> stops) {
    for (auto& s : stops) {
        if (!s.empty()) {
            max_stop_len_ = std::max(max_stop_len_, s.size());
            stops_.push_back(std::move(s));
        }
    }
}

std::string StopMatcher::push(std::string_view text) {
    if (stopped_ || text.empty()) return {};
    if (stops_.empty()) return std::string(text);

    buf_.append(text.data(), text.size());
    size_t best_pos = std::string::npos;
    size_t best_idx = 0;
    for (size_t idx = 0; idx < stops_.size(); ++idx) {
        size_t p = buf_.find(stops_[idx]);
        if (p != std::string::npos &&
            (p < best_pos || (p == best_pos && stops_[idx].size() > stops_[best_idx].size()))) {
            best_pos = p;
            best_idx = idx;
        }
    }
    if (best_pos != std::string::npos) {
        stopped_ = true;
        matched_ = stops_[best_idx];
        std::string safe = buf_.substr(0, best_pos);
        buf_.clear();
        return safe;
    }
    size_t hold = 0;
    for (const auto& st : stops_) {
        const size_t max_k = std::min(st.size() - 1, buf_.size());
        for (size_t k = max_k; k > hold; --k) {
            if (std::memcmp(buf_.data() + buf_.size() - k, st.data(), k) == 0) {
                hold = k;
                break;
            }
        }
    }
    const size_t emit_n = buf_.size() - hold;
    if (emit_n == 0) return {};
    std::string out = buf_.substr(0, emit_n);
    buf_.erase(0, emit_n);
    return out;
}

std::string StopMatcher::flush() {
    if (stopped_ || buf_.empty()) { buf_.clear(); return {}; }
    std::string out;
    out.swap(buf_);
    return out;
}

ParsedOutput IChatToolCodec::parse_output_tokens(
    const std::vector<int32_t>& ids,
    const ITokenizer& tok,
    const ChatRenderOptions& opts,
    bool starts_in_thinking,
    uint64_t call_id_seed) const
{
    auto parser = create_stream_parser(tok, opts, starts_in_thinking, call_id_seed);
    ParsedOutput out;
    for (int32_t id : ids) {
        auto d = parser->push_token(id, tok);
        out.reasoning_content += d.reasoning_delta;
        out.content += d.content_delta;
        if (parser->stopped_by_user_stop()) break;
    }
    auto fin = parser->finish();
    out.reasoning_content += fin.reasoning_delta;
    out.content += fin.content_delta;
    out.tool_calls = parser->parsed_calls();
    out.saw_reasoning = parser->saw_reasoning();
    return out;
}

std::string resolve_mistral_reasoning_effort(std::string_view requested,
                                             std::string_view default_effort) {
    if (requested.empty()) return std::string(default_effort.empty() ? "high" : default_effort);
    const std::string lo = to_lower_ascii(requested);
    if (lo == "low" || lo == "high" || lo == "max" || lo == "none") return lo;
    if (lo == "off" || lo == "false" || lo == "disabled" || lo == "0") return "none";
    if (lo == "minimal" || lo == "fast") return "low";
    if (lo == "medium" || lo == "default" || lo == "on" || lo == "true" || lo == "1") return "high";
    if (lo == "xhigh" || lo == "maximum") return "max";
    return std::string(default_effort.empty() ? "high" : default_effort);
}

// ============================================================================
// FAMILY 1: MISTRAL TEKKEN v15 CODEC (NemoChonk-95B)
// ============================================================================
namespace {

std::string serialize_mistral_tools_json(const json::JsonValue& jtools) {
    if (!jtools.is_array() || jtools.aval.empty()) return {};
    std::string out;
    out.push_back('[');
    bool first_tool = true;
    for (const auto& item : jtools.aval) {
        if (!item.is_object()) continue;
        const json::JsonValue* jfn = item.get("function");
        const json::JsonValue* fn_obj = (jfn && jfn->is_object()) ? jfn : &item;
        const json::JsonValue* jname = fn_obj->get("name");
        if (!jname || !jname->is_string() || jname->sval.empty()) continue;

        if (!first_tool) out += ", ";
        first_tool = false;

        std::string ttype = "function";
        if (const auto* jt = item.get("type"); jt && jt->is_string() && !jt->sval.empty()) {
            ttype = jt->sval;
        }
        out += "{\"type\": ";
        out += json_quote(ttype);
        out += ", \"function\": {\"name\": ";
        out += json_quote(jname->sval);
        if (const auto* jdesc = fn_obj->get("description"); jdesc && jdesc->is_string()) {
            out += ", \"description\": ";
            out += json_quote(jdesc->sval);
        } else {
            out += ", \"description\": \"\"";
        }
        out += ", \"parameters\": ";
        if (const auto* jparams = fn_obj->get("parameters"); jparams && jparams->is_object()) {
            serialize_json_value(*jparams, out, true);
        } else {
            out += "{}";
        }
        out += "}}";
    }
    out.push_back(']');
    return first_tool ? std::string{} : out;
}

std::string extract_image_url_common(const json::JsonValue& ch) {
    if (const auto* ju = ch.get("image_url")) {
        if (ju->is_string()) return ju->sval;
        if (ju->is_object()) {
            if (const auto* u = ju->get("url"); u && u->is_string()) return u->sval;
        }
    }
    if (const auto* ju = ch.get("url"); ju && ju->is_string()) return ju->sval;
    if (const auto* ju = ch.get("image"); ju && ju->is_string()) return ju->sval;
    if (const auto* js = ch.get("source"); js && js->is_object()) {
        if (const auto* jt = js->get("type"); jt && jt->is_string() && jt->sval == "base64") {
            if (const auto* jd = js->get("data"); jd && jd->is_string()) {
                std::string mt = "image/png";
                if (const auto* jmt = js->get("media_type"); jmt && jmt->is_string()) mt = jmt->sval;
                return "data:" + mt + ";base64," + jd->sval;
            }
        }
        if (const auto* ju = js->get("url"); ju && ju->is_string()) return ju->sval;
    }
    return {};
}

class MistralStreamParser final : public IStreamOutputParser {
public:
    MistralStreamParser(bool parse_reasoning, bool parse_tools, uint64_t call_id_seed,
                        std::vector<std::string> stops, bool starts_in_thinking = false)
        : parse_reasoning_(parse_reasoning),
          parse_tools_(parse_tools),
          call_id_counter_(call_id_seed),
          state_(starts_in_thinking ? State::Reasoning : State::Content),
          saw_reasoning_(starts_in_thinking),
          stop_matcher_(std::move(stops)) {}

    StreamParseDelta push_token(int32_t token_id, const ITokenizer& tok) override {
        StreamParseDelta delta;
        if (stop_matcher_.stopped()) return delta;
        if (token_id < 0 || token_id == tok.eos_id() || token_id == tok.bos_id()) return delta;

        const auto* ttok = dynamic_cast<const TekkenTokenizer*>(&tok);
        const int32_t tid_think_s = ttok ? ttok->think_start_id() : tok.think_start_id();
        const int32_t tid_think_e = ttok ? ttok->think_end_id()   : tok.think_end_id();
        const int32_t tid_tc      = ttok ? ttok->tool_calls_id()  : tok.special_token_id("[TOOL_CALLS]");
        const int32_t tid_cid     = ttok ? ttok->call_id_token()  : tok.special_token_id("[CALL_ID]");
        const int32_t tid_args    = ttok ? ttok->args_id()        : tok.special_token_id("[ARGS]");

        if (parse_reasoning_ && tid_think_s >= 0 && token_id == tid_think_s) {
            if (state_ == State::Content) {
                flush_utf8_and_stop(delta);
                if (stop_matcher_.stopped()) return delta;
                state_ = State::Reasoning;
                saw_reasoning_ = true;
            }
            return delta;
        }
        if (parse_reasoning_ && tid_think_e >= 0 && token_id == tid_think_e) {
            if (state_ == State::Reasoning) {
                flush_utf8_and_stop(delta);
                if (stop_matcher_.stopped()) return delta;
                state_ = State::Content;
            }
            return delta;
        }
        if (parse_tools_ && tid_tc >= 0 && token_id == tid_tc) {
            flush_utf8_and_stop(delta);
            if (stop_matcher_.stopped()) return delta;
            begin_new_tool_call(delta);
            return delta;
        }
        if (parse_tools_ && tid_cid >= 0 && token_id == tid_cid && state_ == State::ToolName) {
            flush_utf8_and_stop(delta);
            if (stop_matcher_.stopped()) return delta;
            state_ = State::ToolCallId;
            return delta;
        }
        if (parse_tools_ && tid_args >= 0 && token_id == tid_args &&
            (state_ == State::ToolName || state_ == State::ToolCallId)) {
            flush_utf8_and_stop(delta);
            if (stop_matcher_.stopped()) return delta;
            transition_to_tool_args(delta, "");
            return delta;
        }
        if (tok.is_special_token(token_id)) return delta;

        std::string raw = tok.decode_token_bytes(token_id, /*skip_special_tokens=*/true);
        if (raw.empty()) return delta;
        std::string utf8 = utf8_.push(raw);
        if (!utf8.empty()) {
            std::string safe = stop_matcher_.push(utf8);
            if (!safe.empty()) feed_plain_text(safe, delta);
        }
        return delta;
    }

    StreamParseDelta push_text(std::string_view text) override {
        StreamParseDelta delta;
        if (stop_matcher_.stopped()) return delta;
        std::string safe = stop_matcher_.push(text);
        if (!safe.empty()) {
            text_buf_.append(safe.data(), safe.size());
            drain_text_buffer(delta, false);
        }
        return delta;
    }

    StreamParseDelta finish() override {
        StreamParseDelta delta;
        if (!stop_matcher_.stopped()) {
            std::string tail_u8 = utf8_.flush();
            if (!tail_u8.empty()) {
                std::string safe = stop_matcher_.push(tail_u8);
                if (!safe.empty()) feed_plain_text(safe, delta);
            }
            std::string stop_tail = stop_matcher_.flush();
            if (!stop_tail.empty()) {
                if (!text_buf_.empty()) text_buf_.append(stop_tail);
                else feed_plain_text(stop_tail, delta);
            }
        }
        if (!text_buf_.empty()) drain_text_buffer(delta, true);
        if (state_ == State::ToolName || state_ == State::ToolCallId || state_ == State::ToolArgs) {
            finalize_current_tool_call(delta);
        }
        state_ = State::Content;
        return delta;
    }

    bool has_tool_calls() const override { return !calls_.empty(); }
    bool saw_reasoning() const override { return saw_reasoning_; }
    bool stopped_by_user_stop() const override { return stop_matcher_.stopped(); }
    const std::vector<ParsedToolCall>& parsed_calls() const override { return calls_; }

private:
    enum class State : uint8_t { Content, Reasoning, ToolName, ToolCallId, ToolArgs };

    bool parse_reasoning_ = true;
    bool parse_tools_ = true;
    uint64_t call_id_counter_ = 1;
    State state_ = State::Content;
    bool saw_reasoning_ = false;
    Utf8StreamDecoder utf8_;
    StopMatcher stop_matcher_;
    std::string text_buf_;

    std::string cur_name_, cur_id_, cur_args_;
    bool cur_header_emitted_ = false;
    int cur_index_ = -1;
    std::vector<ParsedToolCall> calls_;

    void flush_utf8_and_stop(StreamParseDelta& delta) {
        std::string tail = utf8_.flush();
        if (!tail.empty()) {
            std::string safe = stop_matcher_.push(tail);
            if (!safe.empty()) feed_plain_text(safe, delta);
        }
        if (!stop_matcher_.stopped()) {
            std::string st = stop_matcher_.flush();
            if (!st.empty()) feed_plain_text(st, delta);
        }
    }

    void begin_new_tool_call(StreamParseDelta& delta) {
        if (state_ == State::ToolName || state_ == State::ToolCallId || state_ == State::ToolArgs) {
            finalize_current_tool_call(delta);
        }
        cur_name_.clear(); cur_id_.clear(); cur_args_.clear();
        cur_header_emitted_ = false;
        cur_index_ = static_cast<int>(calls_.size());
        state_ = State::ToolName;
    }

    void transition_to_tool_args(StreamParseDelta& delta, std::string_view opening_chunk) {
        cur_name_ = strip_ascii_ws(cur_name_);
        if (cur_name_.empty()) {
            // Reject empty tool name cleanly (e.g. malformed [TOOL_CALLS][ARGS]{})
            cur_id_.clear();
            cur_args_.clear();
            cur_header_emitted_ = false;
            state_ = State::Content;
            return;
        }
        cur_id_ = strip_ascii_ws(cur_id_);
        if (cur_id_.empty()) cur_id_ = make_mistral_call_id(++call_id_counter_);
        state_ = State::ToolArgs;
        if (!cur_header_emitted_) {
            StreamToolCallDelta td;
            td.index = cur_index_;
            td.id = cur_id_;
            td.name = cur_name_;
            td.is_opening = true;
            if (!opening_chunk.empty()) {
                td.arguments_delta.assign(opening_chunk.data(), opening_chunk.size());
                cur_args_.append(opening_chunk.data(), opening_chunk.size());
            }
            delta.tool_deltas.push_back(std::move(td));
            cur_header_emitted_ = true;
        } else if (!opening_chunk.empty()) {
            StreamToolCallDelta td;
            td.index = cur_index_;
            td.arguments_delta.assign(opening_chunk.data(), opening_chunk.size());
            cur_args_.append(opening_chunk.data(), opening_chunk.size());
            delta.tool_deltas.push_back(std::move(td));
        }
    }

    void finalize_current_tool_call(StreamParseDelta& delta) {
        if (!cur_header_emitted_) {
            cur_name_ = strip_ascii_ws(cur_name_);
            if (cur_name_.empty()) return;
            // Support legacy Mistral JSON-array tool calls: [TOOL_CALLS][{"name": ..., "arguments": ...}]
            if (cur_name_.front() == '[') {
                json::JsonValue arr;
                if (json::parse(cur_name_.data(), cur_name_.size(), arr) && arr.is_array()) {
                    for (const auto& item : arr.aval) {
                        if (!item.is_object()) continue;
                        const auto* jn = item.get("name");
                        if (!jn || !jn->is_string() || jn->sval.empty()) continue;
                        std::string cid;
                        if (const auto* jid = item.get("id"); jid && jid->is_string() && !jid->sval.empty()) {
                            cid = jid->sval;
                        } else {
                            cid = make_mistral_call_id(++call_id_counter_);
                        }
                        std::string ajson = "{}";
                        if (const auto* ja = item.get("arguments"); ja && !ja->is_null()) {
                            if (ja->is_string()) {
                                std::string at = strip_ascii_ws(ja->sval);
                                ajson = at.empty() ? "{}" : at;
                            } else {
                                ajson = serialize_json_value(*ja, true);
                            }
                        }
                        const int idx = static_cast<int>(calls_.size());
                        StreamToolCallDelta open_d;
                        open_d.index = idx;
                        open_d.id = cid;
                        open_d.name = jn->sval;
                        open_d.arguments_delta = "";
                        open_d.is_opening = true;
                        delta.tool_deltas.push_back(std::move(open_d));
                        StreamToolCallDelta args_d;
                        args_d.index = idx;
                        args_d.arguments_delta = ajson;
                        delta.tool_deltas.push_back(std::move(args_d));
                        calls_.push_back(ParsedToolCall{idx, std::move(cid), jn->sval, std::move(ajson)});
                    }
                    cur_name_.clear(); cur_id_.clear(); cur_args_.clear();
                    cur_header_emitted_ = false;
                    return;
                }
            }
            cur_id_ = strip_ascii_ws(cur_id_);
            if (cur_id_.empty()) cur_id_ = make_mistral_call_id(++call_id_counter_);
            StreamToolCallDelta td;
            td.index = cur_index_;
            td.id = cur_id_;
            td.name = cur_name_;
            td.arguments_delta = "{}";
            td.is_opening = true;
            delta.tool_deltas.push_back(std::move(td));
            cur_header_emitted_ = true;
            cur_args_ = "{}";
        }
        std::string trimmed = strip_ascii_ws(cur_args_);
        std::string final_args = "{}";
        if (trimmed.empty()) {
            // Align streaming output with finalized "{}" when header was emitted with empty args
            StreamToolCallDelta td;
            td.index = cur_index_;
            td.arguments_delta = "{}";
            delta.tool_deltas.push_back(std::move(td));
        } else {
            size_t end = find_first_json_value_end(trimmed);
            final_args = (end != std::string::npos) ? trimmed.substr(0, end) : trimmed;
        }
        calls_.push_back(ParsedToolCall{cur_index_, cur_id_, cur_name_, std::move(final_args)});
        cur_name_.clear(); cur_id_.clear(); cur_args_.clear();
        cur_header_emitted_ = false;
    }

    void feed_plain_text(std::string_view s, StreamParseDelta& delta) {
        if (s.empty()) return;
        switch (state_) {
            case State::Content:   delta.content_delta.append(s.data(), s.size()); break;
            case State::Reasoning: delta.reasoning_delta.append(s.data(), s.size()); break;
            case State::ToolName: {
                const std::string trimmed_cur = strip_ascii_ws(cur_name_);
                bool is_json_arr = !trimmed_cur.empty() && trimmed_cur.front() == '[';
                if (!is_json_arr && trimmed_cur.empty()) {
                    const std::string trimmed_s = strip_ascii_ws(s);
                    if (!trimmed_s.empty() && trimmed_s.front() == '[') is_json_arr = true;
                }
                if (is_json_arr) {
                    cur_name_.append(s.data(), s.size());
                    break;
                }
                size_t brace = s.find('{');
                if (brace != std::string_view::npos) {
                    cur_name_.append(s.data(), brace);
                    transition_to_tool_args(delta, s.substr(brace));
                } else {
                    cur_name_.append(s.data(), s.size());
                }
                break;
            }
            case State::ToolCallId: {
                size_t brace = s.find('{');
                if (brace != std::string_view::npos) {
                    cur_id_.append(s.data(), brace);
                    transition_to_tool_args(delta, s.substr(brace));
                } else {
                    cur_id_.append(s.data(), s.size());
                }
                break;
            }
            case State::ToolArgs: {
                cur_args_.append(s.data(), s.size());
                StreamToolCallDelta td;
                td.index = cur_index_;
                td.arguments_delta.assign(s.data(), s.size());
                delta.tool_deltas.push_back(std::move(td));
                break;
            }
        }
    }

    void drain_text_buffer(StreamParseDelta& delta, bool eof) {
        static constexpr std::string_view kMarkers[5] = {
            "[THINK]", "[/THINK]", "[TOOL_CALLS]", "[CALL_ID]", "[ARGS]"
        };
        auto marker_active = [&](int m) -> bool {
            if (m == 0) return parse_reasoning_ && state_ == State::Content;
            if (m == 1) return parse_reasoning_ && state_ == State::Reasoning;
            if (m == 2) return parse_tools_;
            if (m == 3) return parse_tools_ && state_ == State::ToolName;
            if (m == 4) return parse_tools_ && (state_ == State::ToolName || state_ == State::ToolCallId);
            return false;
        };
        while (!text_buf_.empty()) {
            size_t best_pos = std::string::npos;
            int best_m = -1;
            for (int m = 0; m < 5; ++m) {
                if (!marker_active(m)) continue;
                size_t p = text_buf_.find(kMarkers[m]);
                if (p != std::string::npos && p < best_pos) { best_pos = p; best_m = m; }
            }
            if (best_m >= 0) {
                if (best_pos > 0) feed_plain_text(std::string_view(text_buf_.data(), best_pos), delta);
                text_buf_.erase(0, best_pos + kMarkers[best_m].size());
                if (best_m == 0 && state_ == State::Content) { state_ = State::Reasoning; saw_reasoning_ = true; }
                else if (best_m == 1 && state_ == State::Reasoning) state_ = State::Content;
                else if (best_m == 2) begin_new_tool_call(delta);
                else if (best_m == 3 && state_ == State::ToolName) state_ = State::ToolCallId;
                else if (best_m == 4 && (state_ == State::ToolName || state_ == State::ToolCallId)) {
                    transition_to_tool_args(delta, "");
                }
                continue;
            }
            if (eof) { feed_plain_text(text_buf_, delta); text_buf_.clear(); break; }
            std::string_view active[5];
            size_t na = 0;
            for (int m = 0; m < 5; ++m) {
                if (!marker_active(m)) continue;
                active[na++] = kMarkers[m];
            }
            size_t hold = (na > 0) ? partial_suffix_holdback(text_buf_, active, na) : 0;
            size_t emit_n = text_buf_.size() - hold;
            if (emit_n > 0) {
                feed_plain_text(std::string_view(text_buf_.data(), emit_n), delta);
                text_buf_.erase(0, emit_n);
            }
            break;
        }
    }
};

class MistralChatCodec final : public IChatToolCodec {
public:
    ModelFamily family() const override { return ModelFamily::kNemoChonk; }

    RenderedChat render_conversation(const json::JsonValue& jmsgs,
                                     const ITokenizer& tok,
                                     const ChatRenderOptions& opts) const override {
        RenderedChat res;
        if (!tok.is_loaded()) { res.ok = false; res.error = "Tokenizer not loaded"; return res; }
        if (!jmsgs.is_array() || jmsgs.aval.empty()) {
            res.ok = false; res.error = "messages must be a non-empty JSON array"; return res;
        }
        const auto* ttok = dynamic_cast<const TekkenTokenizer*>(&tok);
        const TekkenModelSettingsConfig default_msc{};
        const TekkenModelSettingsConfig& msc = ttok ? ttok->model_settings_config() : default_msc;

        auto in_allowed_efforts = [&](std::string_view e) -> bool {
            for (const auto& a : msc.allowed_reasoning_efforts) {
                if (a == e) return true;
            }
            return false;
        };
        const bool none_is_allowed = in_allowed_efforts("none");

        // Resolve requested / default reasoning_effort against Tekken model_settings_builder
        std::string eff;
        if (!opts.reasoning_effort.empty()) {
            const std::string lo = to_lower_ascii(opts.reasoning_effort);
            if (in_allowed_efforts(lo)) {
                eff = lo;
            } else if (lo == "off" || lo == "false" || lo == "disabled" || lo == "0" || lo == "none") {
                eff = "none";
            } else if (lo == "minimal" || lo == "fast") {
                eff = "low";
            } else if (lo == "medium" || lo == "default" || lo == "on" || lo == "true" || lo == "1") {
                eff = "high";
            } else if (lo == "xhigh" || lo == "maximum") {
                eff = "max";
            } else {
                eff = lo;
            }
        } else if (opts.has_enable_thinking) {
            if (!opts.enable_thinking) {
                eff = "none";
            } else if (!msc.default_reasoning_effort.empty() && msc.default_reasoning_effort != "none") {
                eff = msc.default_reasoning_effort;
            } else {
                eff = "high";
            }
        } else {
            if (!msc.default_reasoning_effort.empty()) {
                eff = msc.default_reasoning_effort;
            } else if (none_is_allowed) {
                eff = "none";
            } else {
                eff = "";
            }
        }

        bool emit_effort_setting = false;
        if (!eff.empty()) {
            if (msc.allowed_reasoning_efforts.empty()) {
                // Model has reasoning_effort disabled (e.g. reasoning_effort: null)
                if (eff != "none") {
                    res.ok = false;
                    res.error = "reasoning_effort is not supported by this tokenizer: '" + eff + "'";
                    return res;
                }
                emit_effort_setting = false;
            } else if (in_allowed_efforts(eff)) {
                // Value is explicitly in allowed_reasoning_efforts (including "none" for v15 templates!)
                emit_effort_setting = true;
            } else if (eff == "none" && msc.reasoning_effort_accepts_none) {
                // Model accepts None/absent reasoning_effort by omitting it from [MODEL_SETTINGS]
                emit_effort_setting = false;
            } else {
                res.ok = false;
                res.error = "unsupported Mistral reasoning_effort: '" + eff + "'";
                return res;
            }
        }

        res.effective_effort = eff.empty() ? "none" : eff;
        res.effective_thinking = (!eff.empty() && eff != "none");
        res.effective_thinking_budget = res.effective_thinking ? std::max(0, opts.thinking_budget) : 0;

        struct NormChunk { enum class Kind : uint8_t { Text, Think, Image } kind; std::string text; bool closed = true; };
        struct NormToolCall { std::string id, name, args_json; };
        struct NormMsg {
            std::string role;
            std::vector<NormChunk> chunks;
            bool plain_string = false;
            std::vector<NormToolCall> tool_calls;
            std::string tool_call_id;
            bool prefix = false;
        };

        std::vector<NormMsg> raw_msgs;
        raw_msgs.reserve(jmsgs.aval.size());
        for (const auto& jm : jmsgs.aval) {
            if (!jm.is_object()) continue;
            const auto* jrole = jm.get("role");
            if (!jrole || !jrole->is_string()) continue;
            std::string role = to_lower_ascii(jrole->sval);
            if (role == "developer") role = "system";

            NormMsg nm;
            nm.role = role;
            if (const auto* jp = jm.get("prefix"); jp && jp->is_bool()) nm.prefix = jp->bval;
            if (const auto* jid = jm.get("tool_call_id"); jid && jid->is_string() && !jid->sval.empty()) {
                nm.tool_call_id = jid->sval;
            } else if (const auto* jcid = jm.get("call_id"); jcid && jcid->is_string() && !jcid->sval.empty()) {
                nm.tool_call_id = jcid->sval;
            }

            if (role == "assistant") {
                const auto* jr = jm.get("reasoning_content");
                if (!jr || !jr->is_string()) jr = jm.get("reasoning");
                if (jr && jr->is_string() && !jr->sval.empty()) {
                    nm.chunks.push_back(NormChunk{NormChunk::Kind::Think, jr->sval, true});
                }
            }
            if (const auto* jc = jm.get("content"); jc && !jc->is_null()) {
                if (jc->is_string()) {
                    if (role == "assistant" && nm.chunks.empty() && jc->sval.rfind("[THINK]", 0) == 0) {
                        size_t cp = jc->sval.find("[/THINK]", 7);
                        if (cp != std::string::npos) {
                            nm.chunks.push_back(NormChunk{NormChunk::Kind::Think, jc->sval.substr(7, cp - 7), true});
                            std::string rest = jc->sval.substr(cp + 8);
                            if (!rest.empty()) nm.chunks.push_back(NormChunk{NormChunk::Kind::Text, std::move(rest), true});
                        } else if (!jc->sval.empty()) {
                            nm.chunks.push_back(NormChunk{NormChunk::Kind::Text, jc->sval, true});
                            nm.plain_string = true;
                        }
                    } else if (!jc->sval.empty()) {
                        nm.chunks.push_back(NormChunk{NormChunk::Kind::Text, jc->sval, true});
                        if (nm.chunks.size() == 1) nm.plain_string = true;
                    }
                } else if (jc->is_array()) {
                    for (const auto& item : jc->aval) {
                        if (item.is_string()) {
                            if (!item.sval.empty()) nm.chunks.push_back(NormChunk{NormChunk::Kind::Text, item.sval, true});
                            continue;
                        }
                        if (!item.is_object()) continue;
                        std::string type = "text";
                        if (const auto* jt = item.get("type"); jt && jt->is_string()) type = jt->sval;
                        if (type == "text" || type == "input_text" || type == "output_text") {
                            if (const auto* jtxt = item.get("text"); jtxt && jtxt->is_string()) {
                                nm.chunks.push_back(NormChunk{NormChunk::Kind::Text, jtxt->sval, true});
                            }
                        } else if (type == "thinking" || type == "think" || type == "reasoning") {
                            std::string t;
                            if (const auto* jt = item.get("thinking"); jt && jt->is_string()) t = jt->sval;
                            else if (const auto* jt2 = item.get("text"); jt2 && jt2->is_string()) t = jt2->sval;
                            bool closed = true;
                            if (const auto* jcl = item.get("closed"); jcl && jcl->is_bool()) closed = jcl->bval;
                            nm.chunks.push_back(NormChunk{NormChunk::Kind::Think, std::move(t), closed});
                        } else if (type == "image_url" || type == "image" || type == "input_image") {
                            std::string url = extract_image_url_common(item);
                            if (url.empty()) { res.ok = false; res.error = "Image chunk missing url"; return res; }
                            nm.chunks.push_back(NormChunk{NormChunk::Kind::Image, std::move(url), true});
                        }
                    }
                } else {
                    res.ok = false; res.error = "Unsupported message content JSON type"; return res;
                }
            }
            if (role != "assistant") {
                for (const auto& ch : nm.chunks) {
                    if (ch.kind == NormChunk::Kind::Think) {
                        res.ok = false; res.error = "ThinkChunk is only supported in assistant messages"; return res;
                    }
                    if (role == "system" && ch.kind == NormChunk::Kind::Image) {
                        res.ok = false; res.error = "System messages cannot contain images"; return res;
                    }
                }
            }
            if (role == "assistant") {
                if (const auto* jtc = jm.get("tool_calls"); jtc && jtc->is_array()) {
                    for (const auto& tc : jtc->aval) {
                        if (!tc.is_object()) continue;
                        const auto* jfn = tc.get("function");
                        const auto* fn = (jfn && jfn->is_object()) ? jfn : &tc;
                        const auto* jname = fn->get("name");
                        if (!jname || !jname->is_string() || jname->sval.empty()) continue;
                        NormToolCall ntc;
                        if (const auto* tid = tc.get("id"); tid && tid->is_string()) ntc.id = tid->sval;
                        ntc.name = jname->sval;
                        const auto* jargs = fn->get("arguments");
                        if (!jargs || jargs->is_null()) ntc.args_json = "{}";
                        else if (jargs->is_string()) {
                            std::string trimmed_a = strip_ascii_ws(jargs->sval);
                            if (trimmed_a.empty()) {
                                ntc.args_json = "{}";
                            } else {
                                json::JsonValue parsed;
                                if (json::parse(trimmed_a.data(), trimmed_a.size(), parsed)) {
                                    ntc.args_json = serialize_json_value(parsed, true);
                                } else {
                                    ntc.args_json = json_quote(jargs->sval);
                                }
                            }
                        } else {
                            ntc.args_json = serialize_json_value(*jargs, true);
                        }
                        nm.tool_calls.push_back(std::move(ntc));
                    }
                }
            }
            raw_msgs.push_back(std::move(nm));
        }

        if (raw_msgs.empty()) {
            res.ok = false; res.error = "messages contains no valid message objects"; return res;
        }

        // Aggregate consecutive user messages and consecutive assistant messages (per mistral-common v15!)
        {
            std::vector<NormMsg> agg;
            agg.reserve(raw_msgs.size());
            for (size_t i = 0; i < raw_msgs.size();) {
                const std::string& r = raw_msgs[i].role;
                if (r != "user" && r != "assistant") {
                    agg.push_back(std::move(raw_msgs[i]));
                    ++i;
                    continue;
                }
                size_t j = i + 1;
                while (j < raw_msgs.size() && raw_msgs[j].role == r) ++j;
                if (j - i == 1) {
                    agg.push_back(std::move(raw_msgs[i]));
                    i = j;
                    continue;
                }
                NormMsg merged;
                merged.role = r;
                merged.prefix = raw_msgs[j - 1].prefix;
                bool has_non_text = false;
                std::vector<std::string> pending_text;
                auto flush_pending_text = [&]() {
                    if (pending_text.empty()) return;
                    std::string joined;
                    for (size_t p = 0; p < pending_text.size(); ++p) {
                        if (p > 0) joined += "\n\n";
                        joined += pending_text[p];
                    }
                    merged.chunks.push_back(NormChunk{NormChunk::Kind::Text, std::move(joined), true});
                    pending_text.clear();
                };
                for (size_t k = i; k < j; ++k) {
                    auto& src = raw_msgs[k];
                    std::string msg_text;
                    for (auto& ch : src.chunks) {
                        if (ch.kind == NormChunk::Kind::Text) {
                            msg_text += ch.text;
                        } else {
                            if (!msg_text.empty()) {
                                pending_text.push_back(std::move(msg_text));
                                msg_text.clear();
                            }
                            flush_pending_text();
                            merged.chunks.push_back(std::move(ch));
                            has_non_text = true;
                        }
                    }
                    if (!msg_text.empty()) {
                        pending_text.push_back(std::move(msg_text));
                    }
                    for (auto& tc : src.tool_calls) merged.tool_calls.push_back(std::move(tc));
                }
                flush_pending_text();
                merged.plain_string = (!has_non_text && merged.chunks.size() == 1 &&
                                       merged.chunks[0].kind == NormChunk::Kind::Text);
                agg.push_back(std::move(merged));
                i = j;
            }
            raw_msgs = std::move(agg);
        }

        // Honor continue_final_message (treats final assistant turn as prefix without trailing </s>)
        if (opts.continue_final_message) {
            if (raw_msgs.empty() || raw_msgs.back().role != "assistant") {
                res.ok = false;
                res.error = "continue_final_message requires the final message to have role 'assistant'";
                return res;
            }
            raw_msgs.back().prefix = true;
        }

        // Reorder consecutive tool results to match preceding assistant tool_calls
        std::vector<std::string> latest_call_ids;
        for (size_t i = 0; i < raw_msgs.size();) {
            if (raw_msgs[i].role == "assistant") {
                latest_call_ids.clear();
                for (const auto& tc : raw_msgs[i].tool_calls) {
                    if (!tc.id.empty()) latest_call_ids.push_back(tc.id);
                }
                ++i;
            } else if (raw_msgs[i].role == "tool") {
                size_t j = i;
                while (j < raw_msgs.size() && raw_msgs[j].role == "tool") ++j;
                if (j - i > 1 && !latest_call_ids.empty()) {
                    std::unordered_map<std::string, size_t> ord;
                    for (size_t k = 0; k < latest_call_ids.size(); ++k) ord[latest_call_ids[k]] = k;
                    std::stable_sort(raw_msgs.begin() + static_cast<ptrdiff_t>(i),
                                     raw_msgs.begin() + static_cast<ptrdiff_t>(j),
                                     [&](const NormMsg& a, const NormMsg& b) {
                                         auto ia = ord.find(a.tool_call_id);
                                         auto ib = ord.find(b.tool_call_id);
                                         size_t ra = (ia != ord.end()) ? ia->second : latest_call_ids.size();
                                         size_t rb = (ib != ord.end()) ? ib->second : latest_call_ids.size();
                                         return ra < rb;
                                     });
                }
                i = j;
            } else {
                ++i;
            }
        }

        const int32_t id_bos   = tok.bos_id();
        const int32_t id_eos   = tok.eos_id();
        const int32_t id_inst  = ttok ? ttok->inst_start_id()           : kTekkenInstStartId;
        const int32_t id_einst = ttok ? ttok->inst_end_id()             : kTekkenInstEndId;
        const int32_t id_sys   = ttok ? ttok->sys_start_id()            : kTekkenSysPromptStartId;
        const int32_t id_esys  = ttok ? ttok->sys_end_id()              : kTekkenSysPromptEndId;
        const int32_t id_at    = ttok ? ttok->avail_tools_start_id()    : kTekkenAvailToolsStartId;
        const int32_t id_eat   = ttok ? ttok->avail_tools_end_id()      : kTekkenAvailToolsEndId;
        const int32_t id_tr    = ttok ? ttok->tool_results_start_id()   : kTekkenToolResultsStartId;
        const int32_t id_etr   = ttok ? ttok->tool_results_end_id()     : kTekkenToolResultsEndId;
        const int32_t id_tc    = ttok ? ttok->tool_calls_id()           : kTekkenToolCallsId;
        const int32_t id_args  = ttok ? ttok->args_id()                 : kTekkenArgsId;
        const int32_t id_thk   = ttok ? ttok->think_start_id()          : kTekkenThinkStartId;
        const int32_t id_ethk  = ttok ? ttok->think_end_id()            : kTekkenThinkEndId;
        const int32_t id_ms    = ttok ? ttok->model_settings_start_id() : kTekkenModelSettingsStartId;
        const int32_t id_ems   = ttok ? ttok->model_settings_end_id()   : kTekkenModelSettingsEndId;
        const int32_t id_img   = ttok ? ttok->img_id()                  : kTekkenImgId;

        const bool tools_disabled =
            (opts.tool_choice && opts.tool_choice->is_string() && opts.tool_choice->sval == "none");

        std::vector<int32_t> tools_settings_tokens;
        if (!tools_disabled && opts.tools && opts.tools->is_array() && !opts.tools->aval.empty()) {
            std::string tj = serialize_mistral_tools_json(*opts.tools);
            if (!tj.empty()) {
                tools_settings_tokens.push_back(id_at);
                append_tokens(tools_settings_tokens, tok.encode(tj, false, false, false));
                tools_settings_tokens.push_back(id_eat);
            }
        }
        std::string schema_json;
        if (opts.response_format && opts.response_format->is_object()) {
            std::string rf_type = "text";
            if (const auto* jt = opts.response_format->get("type"); jt && !jt->is_null()) {
                if (!jt->is_string()) {
                    res.ok = false; res.error = "response_format.type must be a string"; return res;
                }
                rf_type = jt->sval;
            }
            if (rf_type == "text") {
                // No schema emitted
            } else if (rf_type == "json_object") {
                schema_json = "{\"anyOf\": [{\"type\": \"object\"}, {\"type\": \"array\"}]}";
            } else if (rf_type == "json_schema") {
                const auto* jso = opts.response_format->get("json_schema");
                const auto* inner = (jso && jso->is_object()) ? jso->get("schema") : nullptr;
                if (!inner || !inner->is_object()) {
                    res.ok = false;
                    res.error = "response_format 'json_schema' must define a 'schema' object";
                    return res;
                }
                schema_json = serialize_json_value(*inner, true);
            } else {
                res.ok = false;
                res.error = "response_format type must be 'text', 'json_object', or 'json_schema', got '" + rf_type + "'";
                return res;
            }
        }
        const bool has_schema = !schema_json.empty();
        if (emit_effort_setting || has_schema) {
            std::string ms = "{";
            bool f = true;
            if (has_schema) { ms += "\"json_schema\": " + schema_json; f = false; }
            if (emit_effort_setting) { if (!f) ms += ", "; ms += "\"reasoning_effort\": " + json_quote(eff); }
            ms.push_back('}');
            tools_settings_tokens.push_back(id_ms);
            append_tokens(tools_settings_tokens, tok.encode(ms, false, false, false));
            tools_settings_tokens.push_back(id_ems);
        }

        size_t first_user_idx = raw_msgs.size();
        for (size_t i = 0; i < raw_msgs.size(); ++i) {
            if (raw_msgs[i].role == "user") { first_user_idx = i; break; }
        }

        auto& out = res.unexpanded_tokens;
        out.reserve(256);
        out.push_back(id_bos);

        // Coalesce adjacent Text chunks before BPE encoding so multi-part text never introduces split artifacts!
        auto encode_chunks = [&](const std::vector<NormChunk>& chunks, bool allow_img) {
            std::string text_acc;
            auto flush_text = [&]() {
                if (!text_acc.empty()) {
                    append_tokens(out, tok.encode(text_acc, false, false, false));
                    text_acc.clear();
                }
            };
            for (const auto& ch : chunks) {
                if (ch.kind == NormChunk::Kind::Text) {
                    text_acc += ch.text;
                } else if (ch.kind == NormChunk::Kind::Think) {
                    flush_text();
                    out.push_back(id_thk);
                    if (!ch.text.empty()) append_tokens(out, tok.encode(ch.text, false, false, false));
                    if (ch.closed) out.push_back(id_ethk);
                } else if (ch.kind == NormChunk::Kind::Image && allow_img) {
                    flush_text();
                    res.image_urls.push_back(ch.text);
                    out.push_back(id_img);
                }
            }
            flush_text();
        };

        // force_img_first: when chunks contain 1 image preceded by >=1 non-empty text chunk and no non-empty content after it
        auto apply_force_img_first = [](std::vector<NormChunk>& chunks) {
            int img_idx = -1;
            int non_empty_texts_before = 0;
            bool valid = true;
            for (size_t c = 0; c < chunks.size(); ++c) {
                if (chunks[c].kind == NormChunk::Kind::Text) {
                    if (!chunks[c].text.empty()) {
                        if (img_idx >= 0) { valid = false; break; }
                        ++non_empty_texts_before;
                    }
                } else if (chunks[c].kind == NormChunk::Kind::Image && img_idx < 0) {
                    img_idx = static_cast<int>(c);
                } else {
                    valid = false;
                    break;
                }
            }
            if (valid && img_idx > 0 && non_empty_texts_before > 0) {
                NormChunk img = std::move(chunks[static_cast<size_t>(img_idx)]);
                chunks.erase(chunks.begin() + img_idx);
                chunks.insert(chunks.begin(), std::move(img));
            }
        };

        for (size_t idx = 0; idx < raw_msgs.size(); ++idx) {
            auto& m = raw_msgs[idx];
            if (m.role == "system") {
                out.push_back(id_sys);
                encode_chunks(m.chunks, false);
                out.push_back(id_esys);
                if (idx == 0) res.sys_anchor_len = static_cast<int32_t>(out.size());
            } else if (m.role == "user") {
                if (idx == first_user_idx && !tools_settings_tokens.empty()) {
                    append_tokens(out, tools_settings_tokens);
                    res.sys_anchor_len = static_cast<int32_t>(out.size());
                }
                apply_force_img_first(m.chunks);
                out.push_back(id_inst);
                encode_chunks(m.chunks, true);
                out.push_back(id_einst);
            } else if (m.role == "assistant") {
                // Per mistral-common: strip trailing spaces on plain-string assistant message ONLY when prefix == true!
                if (m.plain_string && m.chunks.size() == 1 &&
                    m.chunks[0].kind == NormChunk::Kind::Text && m.prefix) {
                    append_tokens(out, tok.encode(rstrip_spaces(m.chunks[0].text), false, false, false));
                } else {
                    encode_chunks(m.chunks, false);
                }
                for (const auto& tc : m.tool_calls) {
                    out.push_back(id_tc);
                    append_tokens(out, tok.encode(tc.name, false, false, false));
                    out.push_back(id_args);
                    append_tokens(out, tok.encode(tc.args_json, false, false, false));
                }
                if (!m.prefix) out.push_back(id_eos);
                if (idx + 1 == raw_msgs.size() && m.prefix && m.tool_calls.empty() &&
                    !m.chunks.empty() && m.chunks.back().kind == NormChunk::Kind::Think && !m.chunks.back().closed) {
                    res.starts_in_thinking = true;
                }
            } else if (m.role == "tool") {
                apply_force_img_first(m.chunks);
                out.push_back(id_tr);
                encode_chunks(m.chunks, true);
                out.push_back(id_etr);
            }
        }
        if (first_user_idx == raw_msgs.size() && !tools_settings_tokens.empty()) {
            append_tokens(out, tools_settings_tokens);
            res.sys_anchor_len = static_cast<int32_t>(out.size());
        }
        return res;
    }

    std::unique_ptr<IStreamOutputParser> create_stream_parser(
        const ITokenizer&, const ChatRenderOptions& opts, bool starts_in_thinking,
        uint64_t call_id_seed, std::vector<std::string> stops) const override {
        const bool parse_tools =
            !(opts.tool_choice && opts.tool_choice->is_string() && opts.tool_choice->sval == "none");
        return std::make_unique<MistralStreamParser>(
            true, parse_tools, call_id_seed, std::move(stops), starts_in_thinking);
    }
};

// ============================================================================
// FAMILY 2: QWEN4 CODEC (Token-ID-Aware <think> Splitter + Linear-Time O(N) XML Tools)
// ============================================================================
namespace qwen4_detail {

constexpr const char* kImStart       = "<|im_start|>";
constexpr const char* kImEnd         = "<|im_end|>";
constexpr const char* kToolCallOpen  = "<tool_call>";
constexpr const char* kToolCallClose = "</tool_call>";
constexpr const char* kThinkOpen     = "<think>";
constexpr const char* kThinkClose    = "</think>";
constexpr const char* kVisionStart   = "<|vision_start|>";
constexpr const char* kVisionEnd     = "<|vision_end|>";
constexpr const char* kImagePad      = "<|image_pad|>";

struct EncodeSegment {
    std::string text;
    bool allow_special = false;
};

std::string infer_schema_type(const json::JsonValue* schema) {
    if (!schema || !schema->is_object()) return {};
    if (const auto* direct = schema->get("type")) {
        if (direct->is_string()) return to_lower_ascii(direct->sval);
        if (direct->is_array()) {
            for (const auto& it : direct->aval) {
                if (it.is_string() && it.sval != "null") return to_lower_ascii(it.sval);
                if (!it.is_null() && !it.is_string()) return to_lower_ascii(json_as_text(it));
            }
            return "null";
        }
    }
    for (const char* uk : {"anyOf", "oneOf"}) {
        if (const auto* ch = schema->get(uk); ch && ch->is_array()) {
            for (const auto& c : ch->aval) {
                std::string t = infer_schema_type(&c);
                if (!t.empty() && t != "null") return t;
            }
            return {};
        }
    }
    if (schema->get("properties")) return "object";
    if (schema->get("items")) return "array";
    if (const auto* je = schema->get("enum"); je && je->is_array()) {
        bool a_str = true, a_bool = true, a_int = true, a_num = true, any = false;
        for (const auto& it : je->aval) {
            if (it.is_null()) continue;
            any = true;
            if (!it.is_string()) a_str = false;
            if (!it.is_bool())   a_bool = false;
            if (!it.is_int())    a_int = false;
            if (!it.is_number()) a_num = false;
        }
        if (!any) return "null";
        if (a_str) return "string";
        if (a_bool) return "boolean";
        if (a_int) return "integer";
        if (a_num) return "number";
    }
    return {};
}

json::JsonValue decode_param_value(const std::string& raw, const json::JsonValue* schema) {
    auto make_str = [](const std::string& s) {
        json::JsonValue v; v.type = json::JsonValue::Type::String; v.sval = s; return v;
    };
    const std::string kind = infer_schema_type(schema);
    if (kind == "string") return make_str(raw);
    json::JsonValue val;
    if (!json::parse(raw.data(), raw.size(), val)) return make_str(raw);
    if (kind == "integer") {
        if (val.is_int()) return val;
        if (val.type == json::JsonValue::Type::Double && std::isfinite(val.dval) &&
            std::trunc(val.dval) == val.dval &&
            val.dval >= -9223372036854775808.0 && val.dval < 9223372036854775808.0) {
            json::JsonValue iv; iv.type = json::JsonValue::Type::Int;
            iv.ival = static_cast<int64_t>(val.dval); return iv;
        }
        return make_str(raw);
    }
    if (kind == "number")  return val.is_number() ? val : make_str(raw);
    if (kind == "boolean") return val.is_bool()   ? val : make_str(raw);
    if (kind == "object")  return val.is_object() ? val : make_str(raw);
    if (kind == "array")   return val.is_array()  ? val : make_str(raw);
    if (kind == "null")    return val.is_null()   ? val : make_str(raw);
    return val;
}

const json::JsonValue* lookup_tool_props(const std::string& fn_name, const json::JsonValue* tools) {
    if (!tools || !tools->is_array()) return nullptr;
    for (const auto& t : tools->aval) {
        if (!t.is_object()) continue;
        const auto* jt = t.get("type");
        if (jt && (!jt->is_string() || jt->sval != "function")) continue;
        const auto* fn = t.get("function");
        if (!fn && !jt) fn = &t;
        if (!fn || !fn->is_object()) continue;
        const auto* jn = fn->get("name");
        if (!jn || !jn->is_string() || jn->sval != fn_name) continue;
        const auto* params = fn->get("parameters");
        if (!params || !params->is_object()) return nullptr;
        const auto* props = params->get("properties");
        return (props && props->is_object()) ? props : nullptr;
    }
    return nullptr;
}

inline size_t match_eol(std::string_view s, size_t pos) {
    if (pos < s.size() && s[pos] == '\n') return pos + 1;
    if (pos + 1 < s.size() && s[pos] == '\r' && s[pos + 1] == '\n') return pos + 2;
    return std::string_view::npos;
}

bool decode_xml_call(std::string_view raw_name, std::string_view raw_body,
                     const json::JsonValue* tools,
                     std::string& out_name, std::string& out_args_json) {
    out_name = strip_unicode(raw_name);
    if (out_name.empty()) return false;
    std::string body;
    body.reserve(raw_body.size());
    for (size_t i = 0; i < raw_body.size(); ++i) {
        if (raw_body[i] == '\r' && i + 1 < raw_body.size() && raw_body[i + 1] == '\n') continue;
        body.push_back(raw_body[i]);
    }
    const auto* props = lookup_tool_props(out_name, tools);
    static constexpr std::string_view kPOpen = "<parameter=";
    static constexpr std::string_view kPClose = "\n</parameter>";
    std::vector<std::pair<std::string, json::JsonValue>> ordered;
    size_t pos = 0;
    const size_t n = body.size();
    while (pos < n) {
        size_t tag = std::string::npos;
        if (pos == 0 && body.compare(0, kPOpen.size(), kPOpen) == 0) {
            tag = 0;
        } else {
            size_t s = pos;
            while (s < n) {
                size_t nl = body.find('\n', s);
                if (nl == std::string::npos) break;
                if (nl + 1 + kPOpen.size() <= n && body.compare(nl + 1, kPOpen.size(), kPOpen) == 0) {
                    tag = nl + 1;
                    break;
                }
                s = nl + 1;
            }
        }
        if (tag == std::string::npos) break;
        size_t ks = tag + kPOpen.size();
        size_t ke = body.find(">\n", ks);
        if (ke == std::string::npos) break;
        size_t vs = ke + 2;
        size_t ce = body.find(kPClose, vs);
        if (ce == std::string::npos) break;
        std::string key = body.substr(ks, ke - ks);
        std::string raw_val = body.substr(vs, ce - vs);
        json::JsonValue dec = decode_param_value(raw_val, props ? props->get(key) : nullptr);
        bool upd = false;
        for (auto& kv : ordered) if (kv.first == key) { kv.second = std::move(dec); upd = true; break; }
        if (!upd) ordered.emplace_back(std::move(key), std::move(dec));
        pos = ce + kPClose.size();
    }
    out_args_json.clear();
    serialize_ordered_object(ordered, out_args_json, true);
    return true;
}

struct XmlCallMatch {
    std::string_view name, body;
    size_t match_start = 0, match_end = 0;
};

// Strictly linear-time O(N) scan for <tool_call>\r?\n<function=...>\r?\n...</function>\r?\n</tool_call>
bool find_next_xml_call(std::string_view text, size_t start_pos, XmlCallMatch& out) {
    static constexpr std::string_view kOpen = kToolCallOpen, kClose = kToolCallClose;
    static constexpr std::string_view kFnO = "<function=", kFnC = "</function>";
    size_t search = start_pos;
    while (search < text.size()) {
        size_t op = text.find(kOpen, search);
        if (op == std::string_view::npos) return false;
        size_t ao = match_eol(text, op + kOpen.size());
        if (ao == std::string_view::npos || ao + kFnO.size() > text.size() ||
            text.substr(ao, kFnO.size()) != kFnO) {
            search = op + 1;
            continue;
        }
        size_t ns = ao + kFnO.size();
        size_t gt = ns, ne = std::string_view::npos, bs = std::string_view::npos;
        while (gt < text.size()) {
            gt = text.find('>', gt);
            if (gt == std::string_view::npos) break;
            size_t ag = match_eol(text, gt + 1);
            if (ag != std::string_view::npos) { ne = gt; bs = ag; break; }
            ++gt;
        }
        if (bs == std::string_view::npos) return false;
        size_t fs = bs, fp = std::string_view::npos, me = std::string_view::npos;
        while (fs < text.size()) {
            size_t cand = text.find(kFnC, fs);
            if (cand == std::string_view::npos) break;
            size_t af = match_eol(text, cand + kFnC.size());
            if (af != std::string_view::npos && af + kClose.size() <= text.size() &&
                text.substr(af, kClose.size()) == kClose) {
                fp = cand; me = af + kClose.size(); break;
            }
            fs = cand + 1;
        }
        if (me == std::string_view::npos) return false;
        out.name = text.substr(ns, ne - ns);
        out.body = text.substr(bs, fp - bs);
        out.match_start = op;
        out.match_end = me;
        return true;
    }
    return false;
}

class Qwen4StreamParser final : public IStreamOutputParser {
public:
    Qwen4StreamParser(const ITokenizer& tok, const json::JsonValue* tools_snapshot,
                      bool parse_tools, bool starts_in_thinking,
                      uint64_t call_id_seed, std::vector<std::string> stops)
        : in_thinking_(starts_in_thinking),
          saw_reasoning_(starts_in_thinking),
          parse_tools_(parse_tools),
          think_start_id_(tok.think_start_id()),
          think_end_id_(tok.think_end_id()),
          tool_start_id_(tok.special_token_id("<tool_call>")),
          tool_end_id_(tok.special_token_id("</tool_call>")),
          im_end_id_(tok.special_token_id("<|im_end|>")),
          id_prefix_("call_q4_" + std::to_string(call_id_seed) + "_"),
          stop_matcher_(std::move(stops)) {
        if (tools_snapshot && tools_snapshot->is_array()) {
            tools_copy_ = *tools_snapshot;
            has_tools_copy_ = true;
        }
    }

    // TOKEN-ID-AWARE <think> & <tool_call> splitter: regular text tokens spelling
    // "<think>" / "</think>" / "<tool_call>" / "</tool_call>" NEVER hijack reasoning
    // or tool parsing; ONLY real special token IDs trigger protocol transitions!
    StreamParseDelta push_token(int32_t token_id, const ITokenizer& tok) override {
        StreamParseDelta delta;
        if (stop_matcher_.stopped()) return delta;
        if (token_id < 0 || token_id == tok.eos_id() || token_id == tok.pad_id() || token_id == im_end_id_) {
            return delta;
        }

        if (think_start_id_ >= 0 && token_id == think_start_id_ && !in_token_tool_call_) {
            flush_utf8_for_mode_switch(delta);
            if (stop_matcher_.stopped()) return delta;
            in_thinking_ = true;
            saw_reasoning_ = true;
            return delta;
        }
        if (think_end_id_ >= 0 && token_id == think_end_id_ && !in_token_tool_call_) {
            flush_utf8_for_mode_switch(delta);
            if (stop_matcher_.stopped()) return delta;
            in_thinking_ = false;
            return delta;
        }

        const bool use_token_tool_isolation = (parse_tools_ && tool_start_id_ >= 0 && tool_end_id_ >= 0);
        if (use_token_tool_isolation && !in_thinking_) {
            if (token_id == tool_start_id_) {
                if (!in_token_tool_call_) {
                    flush_utf8_for_mode_switch(delta);
                    if (stop_matcher_.stopped()) return delta;
                }
                in_token_tool_call_ = true;
                token_tool_buf_ = kToolCallOpen;
                return delta;
            }
            if (token_id == tool_end_id_) {
                if (in_token_tool_call_) {
                    std::string tail = utf8_.flush();
                    if (!tail.empty()) {
                        std::string safe = stop_matcher_.push(tail);
                        token_tool_buf_.append(safe);
                    }
                    if (!stop_matcher_.stopped()) {
                        std::string st = stop_matcher_.flush();
                        token_tool_buf_.append(st);
                    }
                    token_tool_buf_.append(kToolCallClose);
                    emit_isolated_token_tool_call(delta);
                    token_tool_buf_.clear();
                    in_token_tool_call_ = false;
                }
                return delta;
            }
        }

        const bool is_tool_ctrl = !use_token_tool_isolation && parse_tools_ && !in_thinking_ &&
                                  ((tool_start_id_ >= 0 && token_id == tool_start_id_) ||
                                   (tool_end_id_ >= 0 && token_id == tool_end_id_));
        if (!is_tool_ctrl && tok.is_special_token(token_id)) return delta;

        std::string raw = tok.decode_token_bytes(token_id, /*skip_special_tokens=*/!is_tool_ctrl);
        if (raw.empty()) return delta;
        std::string utf8 = utf8_.push(raw);
        if (utf8.empty()) return delta;
        std::string safe = stop_matcher_.push(utf8);
        if (safe.empty()) return delta;

        if (use_token_tool_isolation) {
            if (in_thinking_) {
                delta.reasoning_delta.append(safe);
            } else if (in_token_tool_call_) {
                token_tool_buf_.append(safe);
            } else {
                delta.content_delta.append(safe);
            }
        } else {
            route_decoded_text(safe, delta);
        }
        return delta;
    }

    // String-driven API (parses literal <think> / </think> for offline text tests)
    StreamParseDelta push_text(std::string_view text) override {
        StreamParseDelta delta;
        if (stop_matcher_.stopped() || text.empty()) return delta;
        std::string safe = stop_matcher_.push(text);
        if (safe.empty()) return delta;
        text_think_buf_.append(safe);
        drain_text_think_buf(delta, false);
        return delta;
    }

    StreamParseDelta finish() override {
        StreamParseDelta delta;
        if (in_token_tool_call_) {
            // Truncated <tool_call> without matching </tool_call>: drop incomplete XML cleanly
            utf8_.reset();
            token_tool_buf_.clear();
            in_token_tool_call_ = false;
            return delta;
        }
        if (!stop_matcher_.stopped()) {
            std::string tail_u8 = utf8_.flush();
            if (!tail_u8.empty()) {
                std::string safe = stop_matcher_.push(tail_u8);
                if (!safe.empty()) {
                    if (parse_tools_ && tool_start_id_ >= 0 && tool_end_id_ >= 0 && text_think_buf_.empty() && tool_buf_.empty()) {
                        if (in_thinking_) delta.reasoning_delta.append(safe);
                        else delta.content_delta.append(safe);
                    } else {
                        route_decoded_text(safe, delta);
                    }
                }
            }
            std::string st = stop_matcher_.flush();
            if (!st.empty()) {
                if (!text_think_buf_.empty()) text_think_buf_.append(st);
                else if (parse_tools_ && tool_start_id_ >= 0 && tool_end_id_ >= 0 && tool_buf_.empty()) {
                    if (in_thinking_) delta.reasoning_delta.append(st);
                    else delta.content_delta.append(st);
                } else {
                    route_decoded_text(st, delta);
                }
            }
        }
        if (!text_think_buf_.empty()) drain_text_think_buf(delta, true);
        if (parse_tools_ && !tool_buf_.empty()) finish_tool_parser(delta);
        return delta;
    }

    bool has_tool_calls() const override { return !parsed_calls_.empty(); }
    bool saw_reasoning() const override { return saw_reasoning_; }
    bool stopped_by_user_stop() const override { return stop_matcher_.stopped(); }
    const std::vector<ParsedToolCall>& parsed_calls() const override { return parsed_calls_; }

private:
    bool in_thinking_ = false;
    bool saw_reasoning_ = false;
    bool parse_tools_ = false;
    bool in_token_tool_call_ = false;
    int32_t think_start_id_ = -1;
    int32_t think_end_id_ = -1;
    int32_t tool_start_id_ = -1;
    int32_t tool_end_id_ = -1;
    int32_t im_end_id_ = -1;
    std::string id_prefix_;
    json::JsonValue tools_copy_;
    bool has_tools_copy_ = false;

    Utf8StreamDecoder utf8_;
    StopMatcher stop_matcher_;
    std::string text_think_buf_;
    std::string token_tool_buf_;

    // Linear-time O(N) XML tool parser state (used for push_text / fallback without control IDs)
    std::string tool_buf_;
    size_t normal_pos_ = 0;
    size_t open_pos_ = std::string::npos;
    size_t scan_pos_ = 0;
    size_t close_search_pos_ = 0;
    std::vector<ParsedToolCall> parsed_calls_;

    void emit_isolated_token_tool_call(StreamParseDelta& delta) {
        XmlCallMatch m;
        const json::JsonValue* tptr = has_tools_copy_ ? &tools_copy_ : nullptr;
        if (find_next_xml_call(token_tool_buf_, 0, m)) {
            std::string fn_name, args_json;
            if (decode_xml_call(m.name, m.body, tptr, fn_name, args_json)) {
                const int idx = static_cast<int>(parsed_calls_.size());
                const std::string cid = id_prefix_ + std::to_string(idx);
                parsed_calls_.push_back(ParsedToolCall{idx, cid, fn_name, args_json});
                StreamToolCallDelta open_d;
                open_d.index = idx;
                open_d.id = cid;
                open_d.name = fn_name;
                open_d.arguments_delta = "";
                open_d.is_opening = true;
                delta.tool_deltas.push_back(std::move(open_d));
                if (!args_json.empty()) {
                    StreamToolCallDelta args_d;
                    args_d.index = idx;
                    args_d.arguments_delta = args_json;
                    delta.tool_deltas.push_back(std::move(args_d));
                }
            }
        }
    }

    void flush_utf8_for_mode_switch(StreamParseDelta& delta) {
        auto emit_chunk = [&](std::string_view s) {
            if (s.empty()) return;
            if (parse_tools_ && tool_start_id_ >= 0 && tool_end_id_ >= 0 && tool_buf_.empty()) {
                if (in_thinking_) delta.reasoning_delta.append(s.data(), s.size());
                else if (in_token_tool_call_) token_tool_buf_.append(s.data(), s.size());
                else delta.content_delta.append(s.data(), s.size());
            } else {
                route_decoded_text(s, delta);
            }
        };
        std::string tail = utf8_.flush();
        if (!tail.empty()) {
            std::string safe = stop_matcher_.push(tail);
            emit_chunk(safe);
        }
        if (!stop_matcher_.stopped()) {
            std::string st = stop_matcher_.flush();
            emit_chunk(st);
        }
    }

    void route_decoded_text(std::string_view s, StreamParseDelta& delta) {
        if (s.empty()) return;
        if (in_thinking_) {
            delta.reasoning_delta.append(s.data(), s.size());
        } else if (parse_tools_) {
            feed_tool_parser(s, delta);
        } else {
            delta.content_delta.append(s.data(), s.size());
        }
    }

    void drain_text_think_buf(StreamParseDelta& delta, bool eof) {
        static constexpr std::string_view kTags[2] = {kThinkOpen, kThinkClose};
        while (!text_think_buf_.empty()) {
            size_t p_open  = text_think_buf_.find(kThinkOpen);
            size_t p_close = text_think_buf_.find(kThinkClose);
            size_t pos = std::string::npos;
            int which = -1;
            if (p_open != std::string::npos && (p_close == std::string::npos || p_open < p_close)) {
                pos = p_open; which = 0;
            } else if (p_close != std::string::npos) {
                pos = p_close; which = 1;
            }
            if (which >= 0) {
                if (pos > 0) route_decoded_text(std::string_view(text_think_buf_.data(), pos), delta);
                text_think_buf_.erase(0, pos + kTags[which].size());
                if (which == 0) { in_thinking_ = true; saw_reasoning_ = true; }
                else { in_thinking_ = false; }
                continue;
            }
            if (eof) { route_decoded_text(text_think_buf_, delta); text_think_buf_.clear(); break; }
            size_t hold = partial_suffix_holdback(text_think_buf_, kTags, 2);
            size_t emit_n = text_think_buf_.size() - hold;
            if (emit_n > 0) {
                route_decoded_text(std::string_view(text_think_buf_.data(), emit_n), delta);
                text_think_buf_.erase(0, emit_n);
            }
            break;
        }
    }

    void emit_normal_upto(size_t limit, StreamParseDelta& delta) {
        if (limit == std::string::npos) {
            static constexpr std::string_view kOpenTag[1] = {kToolCallOpen};
            size_t partial = partial_suffix_holdback(tool_buf_, kOpenTag, 1);
            limit = tool_buf_.size() - partial;
        }
        if (limit <= normal_pos_) return;
        delta.content_delta.append(tool_buf_.data() + normal_pos_, limit - normal_pos_);
        normal_pos_ = limit;
    }

    void feed_tool_parser(std::string_view chunk, StreamParseDelta& delta) {
        if (!chunk.empty()) tool_buf_.append(chunk.data(), chunk.size());
        if (open_pos_ == std::string::npos) {
            // Only scan from max(0, normal_pos_ - kToolCallOpen.len) -> O(N) total!
            size_t search_from = (normal_pos_ >= 12) ? (normal_pos_ - 12) : 0;
            size_t found = tool_buf_.find(kToolCallOpen, search_from);
            if (found == std::string::npos) {
                emit_normal_upto(std::string::npos, delta);
                return;
            }
            open_pos_ = found;
            scan_pos_ = found;
            close_search_pos_ = found;
        }
        emit_normal_upto(open_pos_, delta);
        // Strictly O(N): only scan for newly arrived </tool_call> from close_search_pos_!
        const size_t cpos = tool_buf_.find(kToolCallClose, std::max(scan_pos_, close_search_pos_));
        if (cpos == std::string::npos) {
            close_search_pos_ = (tool_buf_.size() > 12) ? (tool_buf_.size() - 12) : 0;
            return;
        }
        XmlCallMatch m;
        const json::JsonValue* tptr = has_tools_copy_ ? &tools_copy_ : nullptr;
        while (find_next_xml_call(tool_buf_, scan_pos_, m)) {
            std::string fn_name, args_json;
            if (decode_xml_call(m.name, m.body, tptr, fn_name, args_json)) {
                int idx = static_cast<int>(parsed_calls_.size());
                std::string cid = id_prefix_ + std::to_string(idx);
                parsed_calls_.push_back(ParsedToolCall{idx, cid, fn_name, args_json});
                // Opening delta with empty arguments + arguments delta (OpenAI SSE convention)
                StreamToolCallDelta open_d;
                open_d.index = idx;
                open_d.id = cid;
                open_d.name = fn_name;
                open_d.arguments_delta = "";
                open_d.is_opening = true;
                delta.tool_deltas.push_back(std::move(open_d));
                if (!args_json.empty()) {
                    StreamToolCallDelta args_d;
                    args_d.index = idx;
                    args_d.arguments_delta = args_json;
                    delta.tool_deltas.push_back(std::move(args_d));
                }
            }
            scan_pos_ = m.match_end;
        }
        close_search_pos_ = std::max(scan_pos_, (tool_buf_.size() > 12) ? (tool_buf_.size() - 12) : 0);
    }

    void finish_tool_parser(StreamParseDelta& delta) {
        feed_tool_parser("", delta);
        if (open_pos_ == std::string::npos && normal_pos_ < tool_buf_.size()) {
            delta.content_delta.append(tool_buf_, normal_pos_, tool_buf_.size() - normal_pos_);
            normal_pos_ = tool_buf_.size();
        }
    }
};

// Preserves JSON insertion order (matching Python json.dumps(t, ensure_ascii=False) in encoding_qwen4.py!)
void serialize_qwen4_tool_spec(const json::JsonValue& tool, std::string& out) {
    serialize_json_value(tool, out, /*python_spaces=*/true);
}

std::string qwen4_reasoning_to_text(const json::JsonValue* r) {
    if (!r || r->is_null()) return {};
    if (r->is_string()) return r->sval;
    if (r->is_array()) {
        std::string out;
        for (const auto& part : r->aval) {
            if (part.is_string()) {
                out += part.sval;
            } else if (part.is_object()) {
                const auto* jt = part.get("type");
                if (!jt || jt->is_null() || (jt->is_string() && jt->sval == "text")) {
                    if (const auto* jx = part.get("text"); jx && jx->is_string()) out += jx->sval;
                } else {
                    out += json_as_text(part);
                }
            } else {
                out += json_as_text(part);
            }
        }
        return out;
    }
    return json_as_text(*r);
}

bool append_qwen4_obj_pairs(const json::JsonValue& obj,
                            std::vector<std::pair<std::string, json::JsonValue>>& pairs) {
    if (!obj.is_object()) return false;
    if (!obj.okeys.empty()) {
        for (const auto& k : obj.okeys) {
            auto it = obj.oval.find(k);
            if (it != obj.oval.end()) pairs.emplace_back(it->first, it->second);
        }
    } else {
        std::vector<const std::string*> ks;
        ks.reserve(obj.oval.size());
        for (const auto& kv : obj.oval) ks.push_back(&kv.first);
        std::sort(ks.begin(), ks.end(), [](const std::string* a, const std::string* b) { return *a < *b; });
        for (const std::string* k : ks) pairs.emplace_back(*k, obj.oval.at(*k));
    }
    return true;
}

class Qwen4ChatCodec final : public IChatToolCodec {
public:
    ModelFamily family() const override { return ModelFamily::kQwen4; }

    RenderedChat render_conversation(const json::JsonValue& jmsgs,
                                     const ITokenizer& tok,
                                     const ChatRenderOptions& opts) const override {
        RenderedChat res;
        if (!tok.is_loaded()) { res.ok = false; res.error = "Tokenizer not loaded"; return res; }
        if (!jmsgs.is_array() || jmsgs.aval.empty()) {
            res.ok = false; res.error = "messages must be a non-empty JSON array"; return res;
        }
        if (opts.thinking_budget < 0) {
            res.ok = false; res.error = "thinking_budget must be >= 0"; return res;
        }

        const bool has_eff = !opts.reasoning_effort.empty();
        if (has_eff && opts.reasoning_effort != "off" && opts.reasoning_effort != "low" &&
            opts.reasoning_effort != "high" && opts.reasoning_effort != "xhigh") {
            res.ok = false;
            res.error = "unsupported Qwen4 reasoning_effort: '" + opts.reasoning_effort + "'";
            return res;
        }
        std::string eff;
        if (!opts.has_enable_thinking && !has_eff) eff = "high";
        else if (!opts.has_enable_thinking) eff = opts.reasoning_effort;
        else if (!has_eff) eff = opts.enable_thinking ? "high" : "off";
        else {
            if ((!opts.enable_thinking && opts.reasoning_effort != "off") ||
                (opts.enable_thinking && opts.reasoning_effort == "off")) {
                res.ok = false; res.error = "conflicting enable_thinking and reasoning_effort"; return res;
            }
            eff = opts.reasoning_effort;
        }
        res.effective_effort = eff;
        res.effective_thinking = (eff != "off");
        res.effective_thinking_budget = res.effective_thinking ? opts.thinking_budget : 0;

        struct NormMsg {
            std::string role;
            const json::JsonValue* content = nullptr;
            const json::JsonValue* reasoning = nullptr;
            const json::JsonValue* tool_calls = nullptr;
            const json::JsonValue* tool_call_id = nullptr;
            bool clear_reasoning = false;
            bool synthetic = false;
            std::string synthetic_text;
        };
        std::vector<NormMsg> msgs;
        msgs.reserve(jmsgs.aval.size() + 2);
        for (const auto& m : jmsgs.aval) {
            if (!m.is_object()) { res.ok = false; res.error = "message must be JSON object"; return res; }
            const auto* jr = m.get("role");
            if (!jr || !jr->is_string()) { res.ok = false; res.error = "message missing role"; return res; }
            std::string role = jr->sval;
            if (role == "developer") role = "system";
            if (role != "system" && role != "user" && role != "assistant" && role != "tool") {
                res.ok = false; res.error = "unsupported role: " + role; return res;
            }
            NormMsg nm;
            nm.role = std::move(role);
            nm.content = m.get("content");
            nm.reasoning = m.get("reasoning_content") ? m.get("reasoning_content") : m.get("reasoning");
            nm.tool_calls = m.get("tool_calls");
            nm.tool_call_id = m.get("tool_call_id") ? m.get("tool_call_id") : m.get("id");
            msgs.push_back(std::move(nm));
        }

        if (!opts.preserve_thinking) {
            int last_user = -1;
            for (int i = static_cast<int>(msgs.size()) - 1; i >= 0; --i) {
                if (msgs[static_cast<size_t>(i)].role == "user") { last_user = i; break; }
            }
            for (int i = 0; i < last_user; ++i) {
                if (msgs[static_cast<size_t>(i)].role == "assistant") msgs[static_cast<size_t>(i)].clear_reasoning = true;
            }
        }

        // Reorder consecutive tool results to match preceding assistant tool_calls[].id
        {
            std::unordered_map<std::string, int> id_ord;
            for (size_t i = 0; i < msgs.size();) {
                if (msgs[i].role == "assistant") {
                    id_ord.clear();
                    if (msgs[i].tool_calls && msgs[i].tool_calls->is_array()) {
                        int p = 0;
                        for (const auto& tc : msgs[i].tool_calls->aval) {
                            ++p;
                            if (tc.is_object()) {
                                if (const auto* cid = tc.get("id"); cid && !cid->is_null()) {
                                    id_ord.emplace(json_id_to_string(*cid), p);
                                }
                            }
                        }
                    }
                    ++i;
                } else if (msgs[i].role == "tool") {
                    size_t j = i;
                    while (j < msgs.size() && msgs[j].role == "tool") ++j;
                    if (j - i > 1 && !id_ord.empty()) {
                        bool all_resolved = true;
                        for (size_t k = i; k < j; ++k) {
                            if (!msgs[k].tool_call_id || msgs[k].tool_call_id->is_null() ||
                                id_ord.find(json_id_to_string(*msgs[k].tool_call_id)) == id_ord.end()) {
                                all_resolved = false; break;
                            }
                        }
                        if (all_resolved) {
                            std::stable_sort(msgs.begin() + static_cast<ptrdiff_t>(i),
                                             msgs.begin() + static_cast<ptrdiff_t>(j),
                                             [&](const NormMsg& a, const NormMsg& b) {
                                                 return id_ord[json_id_to_string(*a.tool_call_id)] <
                                                        id_ord[json_id_to_string(*b.tool_call_id)];
                                             });
                        }
                    }
                    i = j;
                } else {
                    ++i;
                }
            }
        }

        // Parse tool_choice & normalize tools
        enum class TcMode { Auto, None, Required, Forced } tc_mode = TcMode::Auto;
        std::string forced_fn;
        if (opts.tool_choice && !opts.tool_choice->is_null()) {
            if (opts.tool_choice->is_string()) {
                const auto& s = opts.tool_choice->sval;
                if (s == "none") tc_mode = TcMode::None;
                else if (s == "required") tc_mode = TcMode::Required;
                else if (s != "auto") { res.ok = false; res.error = "unsupported tool_choice: " + s; return res; }
            } else if (opts.tool_choice->is_object()) {
                if (const auto* jf = opts.tool_choice->get("function"); jf && jf->is_object()) {
                    if (const auto* jn = jf->get("name"); jn && jn->is_string()) forced_fn = jn->sval;
                } else if (const auto* jn = opts.tool_choice->get("name"); jn && jn->is_string()) {
                    forced_fn = jn->sval;
                }
                if (forced_fn.empty()) { res.ok = false; res.error = "tool_choice missing function name"; return res; }
                tc_mode = TcMode::Forced;
            }
        }

        std::vector<json::JsonValue> tools_norm;
        if (opts.tools && !opts.tools->is_null() && tc_mode != TcMode::None) {
            if (!opts.tools->is_array()) { res.ok = false; res.error = "tools must be array"; return res; }
            for (const auto& t : opts.tools->aval) {
                if (!t.is_object()) continue;
                const auto* jt = t.get("type");
                const auto* jf = t.get("function");
                if (jt && jt->is_string() && jt->sval == "function" && jf) {
                    tools_norm.push_back(t);
                } else {
                    json::JsonValue w; w.type = json::JsonValue::Type::Object;
                    json::JsonValue tv; tv.type = json::JsonValue::Type::String; tv.sval = "function";
                    w.oval.emplace("type", std::move(tv));
                    w.oval.emplace("function", jf ? *jf : t);
                    w.okeys = {"type", "function"};
                    tools_norm.push_back(std::move(w));
                }
            }
        }

        if (opts.continue_final_message) {
            if (msgs.empty() || msgs.back().role != "assistant") {
                res.ok = false;
                res.error = "continue_final_message requires the final message to have role 'assistant'";
                return res;
            }
        }

        // Per official encoding_qwen4.py: ALWAYS prepend the reasoning effort system turn for all 4 levels!
        {
            NormMsg em; em.role = "system"; em.synthetic = true;
            em.synthetic_text = "Reasoning effort is set to " + eff + ".";
            msgs.insert(msgs.begin(), std::move(em));
        }
        int tools_target = -1;
        if (!tools_norm.empty()) {
            tools_target = 0; // msgs[0] is always the leading synthetic effort system turn
        }

        std::vector<EncodeSegment> segs;
        auto push_sp = [&](std::string t) { if (!t.empty()) segs.push_back({std::move(t), true}); };
        auto push_dt = [&](std::string t) { if (!t.empty()) segs.push_back({std::move(t), false}); };

        auto render_content = [&](std::vector<EncodeSegment>& dst, const json::JsonValue* c) -> bool {
            if (!c || c->is_null()) return true;
            if (c->is_string()) { if (!c->sval.empty()) dst.push_back({c->sval, false}); return true; }
            if (c->is_array()) {
                for (const auto& p : c->aval) {
                    if (p.is_string()) { if (!p.sval.empty()) dst.push_back({p.sval, false}); continue; }
                    if (!p.is_object()) { res.error = "invalid content part"; return false; }
                    const auto* jt = p.get("type");
                    if (!jt || !jt->is_string()) { res.error = "content part missing type"; return false; }
                    if (jt->sval == "text" || jt->sval == "input_text" || jt->sval == "output_text") {
                        if (const auto* jx = p.get("text"); jx && jx->is_string() && !jx->sval.empty()) {
                            dst.push_back({jx->sval, false});
                        }
                    } else if (jt->sval == "image" || jt->sval == "image_url" || jt->sval == "input_image") {
                        dst.push_back({std::string(kVisionStart) + kImagePad + kVisionEnd, true});
                        res.image_urls.push_back(extract_image_url_common(p));
                    } else {
                        res.error = "unsupported Qwen4 content part type: " + jt->sval;
                        return false;
                    }
                }
                return true;
            }
            dst.push_back({json_as_text(*c), false});
            return true;
        };

        size_t sys_end_seg_idx = 0;
        for (size_t i = 0; i < msgs.size(); ++i) {
            const auto& m = msgs[i];
            if (m.role == "system") {
                push_sp(std::string(kImStart) + "system\n");
                std::vector<EncodeSegment> csegs;
                if (m.synthetic) { if (!m.synthetic_text.empty()) csegs.push_back({m.synthetic_text, false}); }
                else if (!render_content(csegs, m.content)) { res.ok = false; return res; }
                bool nonempty = false;
                for (auto& s : csegs) { if (!s.text.empty()) nonempty = true; segs.push_back(std::move(s)); }
                if (static_cast<int>(i) == tools_target && !tools_norm.empty()) {
                    if (nonempty) push_sp("\n\n");
                    push_sp("# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
                            "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n");
                    for (const auto& t : tools_norm) {
                        std::string sj; serialize_qwen4_tool_spec(t, sj);
                        push_dt(std::move(sj)); push_sp("\n");
                    }
                    push_sp("</tools>\n\nIf you choose to call a function, use exactly this format:\n");
                    push_sp(std::string(kToolCallOpen) + "\n");
                    push_dt("<function={function-name}>\n<parameter={parameter-name}>\n"
                            "{parameter-value}\n</parameter>\n</function>\n");
                    push_sp(kToolCallClose);
                    if (tc_mode == TcMode::Required) {
                        push_sp("\n\n"); push_dt("You MUST call at least one of the provided functions.");
                    } else if (tc_mode == TcMode::Forced) {
                        push_sp("\n\n"); push_dt("You MUST call the function \"" + forced_fn + "\".");
                    }
                }
                push_sp(std::string(kImEnd) + "\n");
                if (i == 0 || i == 1) sys_end_seg_idx = segs.size();
            } else if (m.role == "user") {
                push_sp(std::string(kImStart) + "user\n");
                if (!render_content(segs, m.content)) { res.ok = false; return res; }
                push_sp(std::string(kImEnd) + "\n");
            } else if (m.role == "tool") {
                push_sp(std::string(kImStart) + "tool\n");
                if (!render_content(segs, m.content)) { res.ok = false; return res; }
                push_sp(std::string("\n") + kImEnd + "\n");
            } else if (m.role == "assistant") {
                const bool is_continued_final = opts.continue_final_message && (i + 1 == msgs.size());
                push_sp(std::string(kImStart) + "assistant\n");
                std::vector<EncodeSegment> cb;
                if (!render_content(cb, m.content)) { res.ok = false; return res; }
                for (auto& s : cb) { if (!s.text.empty()) { if (!s.allow_special) s.text = lstrip_unicode(s.text); if (!s.text.empty()) break; } }
                if (!is_continued_final) {
                    for (auto it = cb.rbegin(); it != cb.rend(); ++it) {
                        if (!it->text.empty()) { if (!it->allow_special) it->text = rstrip_unicode(it->text); if (!it->text.empty()) break; }
                    }
                }
                std::string rtxt;
                if (!m.clear_reasoning && m.reasoning && !m.reasoning->is_null()) {
                    rtxt = strip_unicode(qwen4_reasoning_to_text(m.reasoning));
                }
                push_sp(kThinkOpen);
                push_dt(rtxt);
                push_sp(kThinkClose);
                for (auto& s : cb) if (!s.text.empty()) segs.push_back(std::move(s));
                if (m.tool_calls && m.tool_calls->is_array()) {
                    for (const auto& tc : m.tool_calls->aval) {
                        if (!tc.is_object()) continue;
                        std::string name;
                        const json::JsonValue* args = nullptr;
                        if (const auto* fn = tc.get("function"); fn && fn->is_object()) {
                            if (const auto* jn = fn->get("name"); jn && jn->is_string()) name = jn->sval;
                            args = fn->get("arguments");
                        } else {
                            if (const auto* jn = tc.get("name"); jn && jn->is_string()) name = jn->sval;
                            args = tc.get("arguments");
                        }
                        std::vector<std::pair<std::string, json::JsonValue>> pairs;
                        if (args && !args->is_null()) {
                            auto expand_parsed = [&](const json::JsonValue& val) -> bool {
                                if (val.is_object()) {
                                    return append_qwen4_obj_pairs(val, pairs);
                                }
                                if (val.is_array()) {
                                    for (const auto& el : val.aval) {
                                        if (!el.is_object()) {
                                            res.error = "Qwen4 list argument element must be an object";
                                            return false;
                                        }
                                        append_qwen4_obj_pairs(el, pairs);
                                    }
                                    return true;
                                }
                                res.error = "unsupported Qwen4 tool arguments type";
                                return false;
                            };
                            if (args->is_string()) {
                                std::string tr = strip_unicode(args->sval);
                                if (!tr.empty()) {
                                    json::JsonValue parsed;
                                    if (!json::parse(tr.data(), tr.size(), parsed, &res.error)) {
                                        res.ok = false; return res;
                                    }
                                    if (!expand_parsed(parsed)) { res.ok = false; return res; }
                                }
                            } else {
                                if (!expand_parsed(*args)) { res.ok = false; return res; }
                            }
                        }
                        std::string body = "<function=" + name + ">\n";
                        for (const auto& kv : pairs) {
                            body += "<parameter=" + kv.first + ">\n" + json_as_text(kv.second) + "\n</parameter>\n";
                        }
                        body += "</function>\n";
                        push_sp(std::string(kToolCallOpen) + "\n");
                        push_dt(std::move(body));
                        push_sp(kToolCallClose);
                    }
                }
                if (!is_continued_final) {
                    push_sp(std::string(kImEnd) + "\n");
                }
            }
        }

        if (opts.add_generation_prompt && !opts.continue_final_message) {
            push_sp(std::string(kImStart) + "assistant\n");
            push_sp(kThinkOpen);
            if (!res.effective_thinking) push_sp(kThinkClose);
            res.starts_in_thinking = res.effective_thinking &&
                                     (tok.think_start_id() >= 0 && tok.think_end_id() >= 0);
        }

        res.unexpanded_tokens.reserve(segs.size() * 8);
        for (size_t idx = 0; idx < segs.size(); ++idx) {
            if (!segs[idx].text.empty()) {
                append_tokens(res.unexpanded_tokens, tok.encode(segs[idx].text, false, false, segs[idx].allow_special));
            }
            if (idx + 1 == sys_end_seg_idx) {
                res.sys_anchor_len = static_cast<int32_t>(res.unexpanded_tokens.size());
            }
        }
        return res;
    }

    std::unique_ptr<IStreamOutputParser> create_stream_parser(
        const ITokenizer& tok, const ChatRenderOptions& opts,
        bool starts_in_thinking, uint64_t call_id_seed,
        std::vector<std::string> stops) const override {
        const bool parse_tools = (opts.tools && opts.tools->is_array() && !opts.tools->aval.empty()) &&
                                 !(opts.tool_choice && opts.tool_choice->is_string() && opts.tool_choice->sval == "none");
        return std::make_unique<Qwen4StreamParser>(
            tok, parse_tools ? opts.tools : nullptr, parse_tools, starts_in_thinking, call_id_seed, std::move(stops));
    }
};

} // namespace qwen4_detail

// ============================================================================
// FAMILY 3: DEEPSEEK-V4.1 DSML CODEC (Fixed thinking_budget & next_tool_index!)
// ============================================================================
namespace dsv41_detail {

constexpr const char* kBosToken       = "<｜begin▁of▁sentence｜>";
constexpr const char* kEosToken       = "<｜end▁of▁sentence｜>";
constexpr const char* kThinkStart     = "<think>";
constexpr const char* kThinkEnd       = "</think>";
constexpr const char* kDsmlToken      = "｜DSML｜";
constexpr const char* kSystemSp       = "<｜System｜>";
constexpr const char* kUserSp         = "<｜User｜>";
constexpr const char* kAssistantSp    = "<｜Assistant｜>";
constexpr const char* kReminderSp     = "<｜latest_reminder｜>";
constexpr const char* kImagePh        = "<｜deepseek_image｜>";

constexpr std::string_view kDsmlToolStartNl    = "\n\n<｜DSML｜ calls>";
constexpr std::string_view kDsmlToolStartVarNl = "\n\n<｜DSML｜ tool_calls>";
constexpr std::string_view kDsmlToolStart      = "<｜DSML｜ calls>";
constexpr std::string_view kDsmlToolStartVar   = "<｜DSML｜ tool_calls>";
constexpr std::string_view kDsmlToolEnd        = "</｜DSML｜ calls>";
constexpr std::string_view kDsmlToolEndVar     = "</｜DSML｜ tool_calls>";
constexpr std::string_view kDsmlInvokePre      = "<｜DSML｜ invoke name=\"";
constexpr std::string_view kDsmlInvokeNameE    = "\">";
constexpr std::string_view kDsmlInvokeEnd      = "</｜DSML｜ invoke>";
constexpr std::string_view kDsmlParamStart     = "<｜DSML｜ parameter";
constexpr std::string_view kDsmlParamClose     = "</｜DSML｜ parameter>";

// Official DSV4.1 grounding markers allowed in assistant text/reasoning/tool args
constexpr std::array<std::string_view, 8> kGroundingTokens = {
    "<｜/polygon｜>", "<｜polygon｜>",
    "<｜/point｜>",   "<｜point｜>",
    "<｜/box｜>",     "<｜box｜>",
    "<｜/ref｜>",     "<｜ref｜>"
};

// Official DSV4.1 quick-instruction task tokens
inline const char* dsv41_task_special_token(std::string_view task) noexcept {
    if (task == "action")    return "<｜action｜>";
    if (task == "query")     return "<｜query｜>";
    if (task == "authority") return "<｜authority｜>";
    if (task == "domain")    return "<｜domain｜>";
    if (task == "title")     return "<｜title｜>";
    if (task == "read_url")  return "<｜read_url｜>";
    return nullptr;
}

// Split/validate "ns::name" against optional explicit namespace (string or {"name":..., "description":...})
bool qualify_dsv41_tool_name(std::string_view raw_name,
                             const json::JsonValue* ns_val,
                             std::string& out_qualified,
                             std::string& out_ns_desc,
                             std::string& err) {
    std::string ns;
    out_ns_desc.clear();
    if (ns_val && !ns_val->is_null()) {
        if (ns_val->is_string()) {
            ns = ns_val->sval;
        } else if (ns_val->is_object()) {
            const auto* jn = ns_val->get("name");
            if (!jn || !jn->is_string()) {
                err = "Tool namespace object missing string 'name'";
                return false;
            }
            ns = jn->sval;
            if (const auto* jd = ns_val->get("description"); jd && jd->is_string()) {
                out_ns_desc = jd->sval;
            }
        } else {
            err = "Tool namespace must be a string or object";
            return false;
        }
    }
    std::string bare(raw_name);
    size_t sep = raw_name.find("::");
    if (sep != std::string_view::npos) {
        std::string prefix(raw_name.substr(0, sep));
        bare.assign(raw_name.substr(sep + 2));
        if (!ns.empty() && ns != prefix) {
            err = "Conflicting tool namespaces: " + ns + " != " + prefix;
            return false;
        }
        ns = std::move(prefix);
    }
    if (bare.find("::") != std::string::npos) {
        err = "Tool name must not contain '::': " + bare;
        return false;
    }
    if (ns.find("::") != std::string::npos) {
        err = "Tool namespace must not contain '::': " + ns;
        return false;
    }
    out_qualified = ns.empty() ? bare : (ns + "::" + bare);
    return true;
}

// Parse DSV4.1 reasoning_effort -> budget in [1..100] or 75 with is_none=true for "none".
bool parse_dsv41_effort(std::string_view req, int& out_budget, bool& out_is_none, std::string& err) {
    out_is_none = false;
    if (req.empty()) { out_budget = 75; return true; }
    std::string lo = to_lower_ascii(strip_ascii_ws(req));
    if (lo == "none")    { out_is_none = true; out_budget = 75; return true; }
    if (lo == "minimal" || lo == "low") { out_budget = 50; return true; }
    if (lo == "medium" || lo == "high" || lo == "xhigh") { out_budget = 75; return true; }
    if (lo == "max")     { out_budget = 100; return true; }
    char* ep = nullptr;
    long v = std::strtol(lo.c_str(), &ep, 10);
    if (ep == lo.c_str() + lo.size() && v >= 1 && v <= 100) {
        out_budget = static_cast<int>(v);
        return true;
    }
    err = "DeepSeek-V4.1 reasoning_effort must be none, minimal, low, medium, high, xhigh, max, or integer [1, 100]";
    return false;
}

// Hand-written linear-time DSML parameter head matcher (zero std::regex overhead/backtracking!):
// Matches: <｜DSML｜ parameter\s+name="([^"]+)"(?:\s+string="([^"]*)")?\s*>
struct ParamHeadMatch {
    size_t start = 0;
    size_t end = 0;
    std::string name;
    bool has_string_attr = false;
    std::string string_attr;
};

bool find_dsml_param_head(std::string_view s, size_t from, ParamHeadMatch& out) {
    size_t pos = from;
    while (pos < s.size()) {
        size_t p = s.find(kDsmlParamStart, pos);
        if (p == std::string_view::npos) return false;
        size_t cur = p + kDsmlParamStart.size();
        size_t ws0 = cur;
        while (cur < s.size() && std::isspace(static_cast<unsigned char>(s[cur]))) ++cur;
        if (cur == ws0 || cur + 6 > s.size() || s.substr(cur, 6) != "name=\"") {
            pos = p + 1; continue;
        }
        cur += 6;
        size_t q_end = s.find('"', cur);
        if (q_end == std::string_view::npos || q_end == cur) { pos = p + 1; continue; }
        std::string pname(s.substr(cur, q_end - cur));
        cur = q_end + 1;

        bool has_sa = false;
        std::string sa;
        size_t ws1 = cur;
        while (cur < s.size() && std::isspace(static_cast<unsigned char>(s[cur]))) ++cur;
        if (cur > ws1 && cur + 8 <= s.size() && s.substr(cur, 8) == "string=\"") {
            cur += 8;
            size_t sq_end = s.find('"', cur);
            if (sq_end == std::string_view::npos) { pos = p + 1; continue; }
            has_sa = true;
            sa.assign(s.substr(cur, sq_end - cur));
            cur = sq_end + 1;
            while (cur < s.size() && std::isspace(static_cast<unsigned char>(s[cur]))) ++cur;
        }
        if (cur >= s.size() || s[cur] != '>') { pos = p + 1; continue; }
        out.start = p;
        out.end = cur + 1;
        out.name = std::move(pname);
        out.has_string_attr = has_sa;
        out.string_attr = std::move(sa);
        return true;
    }
    return false;
}

class Dsv41StreamParser final : public IStreamOutputParser {
public:
    Dsv41StreamParser(const ITokenizer& tok, const json::JsonValue* tools,
                      bool starts_in_thinking, int32_t thinking_budget,
                      uint64_t call_id_seed, std::vector<std::string> stops)
        : state_(starts_in_thinking ? State::Reasoning : State::Content),
          saw_reasoning_(starts_in_thinking),
          think_start_id_(tok.think_start_id()),
          think_end_id_(tok.think_end_id()),
          dsml_id_(tok.special_token_id(kDsmlToken)),
          thinking_budget_(std::max(0, thinking_budget)),
          id_prefix_("call_ds_" + std::to_string(call_id_seed) + "_"),
          stop_matcher_(std::move(stops)) {
        for (size_t gi = 0; gi < kGroundingTokens.size(); ++gi) {
            grounding_ids_[gi] = tok.special_token_id(kGroundingTokens[gi]);
        }
        if (tools && tools->is_array()) {
            for (const auto& t : tools->aval) {
                if (!t.is_object()) continue;
                const auto* fn = t.get("function") ? t.get("function") : &t;
                if (!fn->is_object()) continue;
                const auto* jn = fn->get("name");
                if (!jn || !jn->is_string()) continue;
                const auto* params = fn->get("parameters") ? fn->get("parameters") : fn->get("input_schema");
                if (!params || !params->is_object()) continue;
                const auto* props = params->get("properties");
                if (!props || !props->is_object()) continue;
                std::string qname = jn->sval, ns_desc, qerr;
                const json::JsonValue* ns_v = t.get("namespace") ? t.get("namespace") : fn->get("namespace");
                if (!qualify_dsv41_tool_name(jn->sval, ns_v, qname, ns_desc, qerr)) qname = jn->sval;
                auto& set = tool_props_[qname];
                for (const auto& kv : props->oval) set.insert(kv.first);
            }
        }
    }

    StreamParseDelta push_token(int32_t token_id, const ITokenizer& tok) override {
        StreamParseDelta delta;
        if (stop_matcher_.stopped()) return delta;
        if (token_id < 0 || token_id == tok.eos_id() || token_id == tok.bos_id()) return delta;

        const bool in_text_or_think = (state_ == State::Content || state_ == State::Reasoning);
        if (in_text_or_think && think_start_id_ >= 0 && token_id == think_start_id_) {
            flush_utf8_and_drain(delta, /*flush_stop=*/true);
            if (state_ == State::Content) { state_ = State::Reasoning; saw_reasoning_ = true; }
            return delta;
        }
        if (in_text_or_think && think_end_id_ >= 0 && token_id == think_end_id_) {
            flush_utf8_and_drain(delta, /*flush_stop=*/true);
            if (state_ == State::Reasoning) state_ = State::Content;
            return delta;
        }

        const bool is_dsml_or_grounding =
            (dsml_id_ >= 0 && token_id == dsml_id_) || is_grounding_id(token_id);
        const bool is_think_in_tool =
            !in_text_or_think &&
            ((think_start_id_ >= 0 && token_id == think_start_id_) ||
             (think_end_id_ >= 0 && token_id == think_end_id_));
        const bool is_passthrough = is_dsml_or_grounding || is_think_in_tool;
        if (!is_passthrough && tok.is_special_token(token_id)) return delta;

        // Track thinking_budget cleanly on reasoning tokens
        if (state_ == State::Reasoning && thinking_budget_ > 0) {
            ++reasoning_tokens_seen_;
        }

        std::string raw = tok.decode_token_bytes(token_id, /*skip_special_tokens=*/!is_passthrough);
        if (raw.empty()) return delta;
        std::string utf8 = utf8_.push(raw);
        if (utf8.empty()) return delta;
        std::string safe = stop_matcher_.push(utf8);
        if (!safe.empty()) feed_dsml_text(safe, delta, /*parse_text_think_tags=*/false);
        return delta;
    }

    StreamParseDelta push_text(std::string_view text) override {
        StreamParseDelta delta;
        if (stop_matcher_.stopped() || text.empty()) return delta;
        std::string safe = stop_matcher_.push(text);
        if (!safe.empty()) feed_dsml_text(safe, delta, /*parse_text_think_tags=*/true);
        return delta;
    }

    StreamParseDelta finish() override {
        StreamParseDelta delta;
        if (!stop_matcher_.stopped()) {
            std::string tail_u8 = utf8_.flush();
            if (!tail_u8.empty()) {
                std::string safe = stop_matcher_.push(tail_u8);
                if (!safe.empty()) buf_.append(safe);
            }
            std::string st = stop_matcher_.flush();
            if (!st.empty()) buf_.append(st);
        }
        if (!buf_.empty()) {
            std::string rem;
            rem.swap(buf_);
            emit_state_text(rem, delta);
        }
        if (state_ == State::Reasoning) {
            state_ = State::Content;
        } else if (state_ == State::ToolName) {
            // FIXED next_tool_index bug: unterminated ToolName drops cleanly WITHOUT
            // having incremented next_tool_index_!
            has_active_tool_ = false;
            active_tool_ = ActiveTool{};
            state_ = State::ToolBetween;
        } else if (state_ == State::ToolArgs) {
            finalize_active_tool(delta);
            state_ = State::ToolBetween;
        }
        return delta;
    }

    // FIXED: strictly reflects actually emitted / completed tool calls!
    bool has_tool_calls() const override { return next_tool_index_ > 0; }
    bool saw_reasoning() const override { return saw_reasoning_; }
    bool stopped_by_user_stop() const override { return stop_matcher_.stopped(); }
    const std::vector<ParsedToolCall>& parsed_calls() const override { return completed_tools_; }

private:
    enum class State : uint8_t { Content, Reasoning, ToolPreamble, ToolName, ToolArgs, ToolBetween };
    enum class TermKind : uint8_t { ThinkS, ThinkE, ToolS, ToolE, InvokePre, InvokeNameE, InvokeE };

    struct ActiveTool {
        int index = -1;
        std::string id;
        std::string name;
        std::string raw_args;
        std::string emitted_json;
        bool started_emitted = false;
        // Incremental O(N) streaming state
        size_t parsed_cursor = 0;
        std::unordered_set<std::string> emitted_keys;
        bool has_emitted_any_kv = false;
        bool in_open_str = false;
        std::string open_str_name;
        size_t open_str_val_start = 0;
        size_t open_str_emitted_until = 0;
        size_t open_close_scan_pos = 0;
        size_t open_next_scan_pos = 0;
        bool wrapper_deferred = false;
    };

    State state_ = State::Content;
    bool saw_reasoning_ = false;
    int32_t think_start_id_ = -1;
    int32_t think_end_id_ = -1;
    int32_t dsml_id_ = -1;
    std::array<int32_t, 8> grounding_ids_{-1, -1, -1, -1, -1, -1, -1, -1};
    int32_t thinking_budget_ = 0;
    int32_t reasoning_tokens_seen_ = 0;
    std::string id_prefix_;

    bool is_grounding_id(int32_t id) const noexcept {
        if (id < 0) return false;
        for (int32_t g : grounding_ids_) if (g == id) return true;
        return false;
    }

    Utf8StreamDecoder utf8_;
    StopMatcher stop_matcher_;
    std::string buf_;

    std::unordered_map<std::string, std::unordered_set<std::string>> tool_props_;
    int next_tool_index_ = 0;
    bool has_active_tool_ = false;
    ActiveTool active_tool_;
    std::vector<ParsedToolCall> completed_tools_;

    void flush_utf8_and_drain(StreamParseDelta& delta, bool flush_stop = false) {
        std::string tail = utf8_.flush();
        if (!tail.empty()) {
            std::string safe = stop_matcher_.push(tail);
            if (!safe.empty()) feed_dsml_text(safe, delta, false);
        }
        if (flush_stop && !stop_matcher_.stopped()) {
            std::string st = stop_matcher_.flush();
            if (!st.empty()) feed_dsml_text(st, delta, false);
        }
        if (!buf_.empty()) {
            std::string rem;
            rem.swap(buf_);
            emit_state_text(rem, delta);
        }
    }

    struct Term { std::string_view pat; TermKind kind; };

    void get_terms(bool parse_think, std::vector<Term>& out) const {
        out.clear();
        switch (state_) {
            case State::Content:
                if (parse_think) {
                    out.push_back({kThinkStart, TermKind::ThinkS});
                    out.push_back({kThinkEnd,   TermKind::ThinkE});
                }
                out.push_back({kDsmlToolStartNl,    TermKind::ToolS});
                out.push_back({kDsmlToolStartVarNl, TermKind::ToolS});
                out.push_back({kDsmlToolStart,      TermKind::ToolS});
                out.push_back({kDsmlToolStartVar,   TermKind::ToolS});
                out.push_back({kDsmlInvokePre,      TermKind::InvokePre});
                break;
            case State::Reasoning:
                if (parse_think) {
                    out.push_back({kThinkStart, TermKind::ThinkS});
                    out.push_back({kThinkEnd,   TermKind::ThinkE});
                }
                out.push_back({kDsmlToolStartNl,    TermKind::ToolS});
                out.push_back({kDsmlToolStartVarNl, TermKind::ToolS});
                out.push_back({kDsmlToolStart,      TermKind::ToolS});
                out.push_back({kDsmlToolStartVar,   TermKind::ToolS});
                break;
            case State::ToolPreamble:
                out.push_back({kDsmlInvokePre,  TermKind::InvokePre});
                out.push_back({kDsmlToolEnd,    TermKind::ToolE});
                out.push_back({kDsmlToolEndVar, TermKind::ToolE});
                break;
            case State::ToolName:
                out.push_back({kDsmlInvokeNameE, TermKind::InvokeNameE});
                out.push_back({kDsmlInvokeEnd,   TermKind::InvokeE});
                out.push_back({kDsmlToolEnd,     TermKind::ToolE});
                out.push_back({kDsmlToolEndVar,  TermKind::ToolE});
                break;
            case State::ToolArgs:
                out.push_back({kDsmlInvokeEnd,  TermKind::InvokeE});
                out.push_back({kDsmlToolEnd,    TermKind::ToolE});
                out.push_back({kDsmlToolEndVar, TermKind::ToolE});
                break;
            case State::ToolBetween:
                out.push_back({kDsmlInvokePre,      TermKind::InvokePre});
                out.push_back({kDsmlToolEnd,        TermKind::ToolE});
                out.push_back({kDsmlToolEndVar,     TermKind::ToolE});
                out.push_back({kDsmlToolStartNl,    TermKind::ToolS});
                out.push_back({kDsmlToolStartVarNl, TermKind::ToolS});
                out.push_back({kDsmlToolStart,      TermKind::ToolS});
                out.push_back({kDsmlToolStartVar,   TermKind::ToolS});
                break;
        }
    }

    void feed_dsml_text(std::string_view chunk, StreamParseDelta& delta, bool parse_think) {
        buf_.append(chunk.data(), chunk.size());
        std::vector<Term> terms;
        while (!buf_.empty()) {
            get_terms(parse_think, terms);
            size_t best_pos = std::string::npos, best_len = 0;
            TermKind best_k = TermKind::ThinkS;
            for (const auto& t : terms) {
                size_t p = buf_.find(t.pat);
                if (p != std::string::npos &&
                    (p < best_pos || (p == best_pos && t.pat.size() > best_len))) {
                    best_pos = p; best_len = t.pat.size(); best_k = t.kind;
                }
            }
            if (best_pos != std::string::npos) {
                if (best_pos > 0) emit_state_text(std::string_view(buf_.data(), best_pos), delta);
                buf_.erase(0, best_pos + best_len);
                apply_transition(best_k, delta);
                continue;
            }
            std::string_view pats[12];
            size_t np = 0;
            for (const auto& t : terms) if (np < 12) pats[np++] = t.pat;
            size_t hold = partial_suffix_holdback(buf_, pats, np);
            size_t emit_n = buf_.size() - hold;
            if (emit_n > 0) {
                emit_state_text(std::string_view(buf_.data(), emit_n), delta);
                buf_.erase(0, emit_n);
            }
            break;
        }
    }

    void emit_state_text(std::string_view text, StreamParseDelta& delta) {
        if (text.empty()) return;
        switch (state_) {
            case State::Content:      delta.content_delta.append(text.data(), text.size()); break;
            case State::Reasoning:    delta.reasoning_delta.append(text.data(), text.size()); break;
            case State::ToolPreamble:
            case State::ToolBetween:  break;
            case State::ToolName:
                if (has_active_tool_) active_tool_.name.append(text.data(), text.size());
                break;
            case State::ToolArgs:
                if (has_active_tool_) {
                    active_tool_.raw_args.append(text.data(), text.size());
                    sync_streaming_args(delta);
                }
                break;
        }
    }

    void apply_transition(TermKind kind, StreamParseDelta& delta) {
        if (state_ == State::Content && kind == TermKind::ThinkS) {
            state_ = State::Reasoning; saw_reasoning_ = true;
        } else if (state_ == State::Reasoning && kind == TermKind::ThinkE) {
            state_ = State::Content;
        } else if ((state_ == State::Content || state_ == State::Reasoning || state_ == State::ToolBetween) &&
                   kind == TermKind::ToolS) {
            state_ = State::ToolPreamble;
        } else if ((state_ == State::ToolPreamble || state_ == State::Content || state_ == State::ToolBetween) &&
                   kind == TermKind::InvokePre) {
            // FIXED: Do NOT increment next_tool_index_ yet! Only stage draft ActiveTool!
            active_tool_ = ActiveTool{};
            has_active_tool_ = true;
            state_ = State::ToolName;
        } else if (state_ == State::ToolName && kind == TermKind::InvokeNameE) {
            if (has_active_tool_) {
                active_tool_.name = strip_ascii_ws(active_tool_.name);
                if (active_tool_.name.empty()) {
                    // Empty tool name -> discard cleanly without bumping next_tool_index_!
                    has_active_tool_ = false;
                    active_tool_ = ActiveTool{};
                    state_ = State::ToolBetween;
                    return;
                }
                // Allocate contiguous index ONLY when a valid tool actually begins!
                active_tool_.index = next_tool_index_++;
                active_tool_.id = id_prefix_ + std::to_string(active_tool_.index);
                active_tool_.started_emitted = true;
                StreamToolCallDelta td;
                td.index = active_tool_.index;
                td.id = active_tool_.id;
                td.name = active_tool_.name;
                td.arguments_delta = "";
                td.is_opening = true;
                delta.tool_deltas.push_back(std::move(td));
            }
            state_ = State::ToolArgs;
        } else if (state_ == State::ToolName && (kind == TermKind::InvokeE || kind == TermKind::ToolE)) {
            has_active_tool_ = false;
            active_tool_ = ActiveTool{};
            state_ = State::ToolBetween;
        } else if (state_ == State::ToolArgs && (kind == TermKind::InvokeE || kind == TermKind::ToolE)) {
            finalize_active_tool(delta);
            state_ = State::ToolBetween;
        } else if ((state_ == State::ToolPreamble || state_ == State::ToolBetween) && kind == TermKind::ToolE) {
            state_ = State::ToolBetween;
        }
    }

    static json::JsonValue decode_dsml_param_val(bool is_str_true, std::string_view raw) {
        if (is_str_true) {
            json::JsonValue v; v.type = json::JsonValue::Type::String; v.sval.assign(raw.data(), raw.size()); return v;
        }
        json::JsonValue parsed;
        if (json::parse(raw.data(), raw.size(), parsed)) return parsed;
        json::JsonValue v; v.type = json::JsonValue::Type::String; v.sval.assign(raw.data(), raw.size()); return v;
    }

    struct OpenParam { std::string name; bool is_str_true = false; std::string_view raw_val; };

    void parse_dsml_params(std::string_view raw,
                           std::vector<std::pair<std::string, json::JsonValue>>& complete,
                           bool& has_open, OpenParam& open_out) const {
        complete.clear();
        has_open = false;
        size_t cursor = 0;
        while (cursor < raw.size()) {
            ParamHeadMatch hm;
            if (!find_dsml_param_head(raw, cursor, hm)) break;
            size_t head_end = hm.end;
            std::string_view rest = raw.substr(head_end);
            size_t close_pos = rest.find(kDsmlParamClose);
            ParamHeadMatch next_hm;
            bool has_next = find_dsml_param_head(rest, 0, next_hm);
            size_t next_pos = has_next ? next_hm.start : std::string_view::npos;

            bool is_str_true = (hm.has_string_attr && hm.string_attr == "true");
            if (close_pos != std::string_view::npos && (next_pos == std::string_view::npos || close_pos <= next_pos)) {
                complete.emplace_back(std::move(hm.name), decode_dsml_param_val(is_str_true, rest.substr(0, close_pos)));
                cursor = head_end + close_pos + kDsmlParamClose.size();
            } else if (next_pos != std::string_view::npos) {
                complete.emplace_back(std::move(hm.name), decode_dsml_param_val(is_str_true, rest.substr(0, next_pos)));
                cursor = head_end + next_pos;
            } else {
                has_open = true;
                open_out = OpenParam{std::move(hm.name), is_str_true, rest};
                return;
            }
        }
    }

    bool could_unwrap_wrapper(const std::string& fn, const std::string& pname) const {
        if (pname != "arguments" && pname != "input") return false;
        auto it = tool_props_.find(fn);
        if (it == tool_props_.end() || it->second.empty()) return false;
        return it->second.find(pname) == it->second.end();
    }

    void emit_args_delta(StreamParseDelta& delta, std::string_view frag) {
        if (frag.empty()) return;
        active_tool_.emitted_json.append(frag.data(), frag.size());
        StreamToolCallDelta td;
        td.index = active_tool_.index;
        td.arguments_delta.assign(frag.data(), frag.size());
        delta.tool_deltas.push_back(std::move(td));
    }

    void sync_streaming_args(StreamParseDelta& delta) {
        if (!has_active_tool_ || !active_tool_.started_emitted) return;
        std::string_view raw(active_tool_.raw_args);
        static constexpr std::string_view kHoldTags[5] = {
            kDsmlParamClose, kDsmlParamStart, kDsmlInvokeEnd, kDsmlToolEnd, kDsmlToolEndVar
        };
        static constexpr size_t kMaxTagLen = 32;

        while (active_tool_.parsed_cursor < raw.size()) {
            // Fast path: already streaming an open string="true" parameter!
            if (active_tool_.in_open_str) {
                const size_t vs = active_tool_.open_str_val_start;
                const size_t scan_c = std::max(vs, active_tool_.open_close_scan_pos);
                const size_t cp_rel = raw.substr(scan_c).find(kDsmlParamClose);
                const size_t close_abs = (cp_rel == std::string_view::npos) ? std::string_view::npos : (scan_c + cp_rel);

                ParamHeadMatch next_hm;
                const size_t scan_n = std::max(vs, active_tool_.open_next_scan_pos);
                const bool has_next = find_dsml_param_head(raw, scan_n, next_hm);
                const size_t next_abs = has_next ? next_hm.start : std::string_view::npos;

                if (close_abs != std::string_view::npos && (next_abs == std::string_view::npos || close_abs <= next_abs)) {
                    // Close out open string parameter cleanly!
                    if (close_abs > active_tool_.open_str_emitted_until) {
                        std::string esc;
                        escape_json_string(raw.substr(active_tool_.open_str_emitted_until, close_abs - active_tool_.open_str_emitted_until), esc);
                        emit_args_delta(delta, esc);
                    }
                    emit_args_delta(delta, "\"");
                    active_tool_.in_open_str = false;
                    active_tool_.parsed_cursor = close_abs + kDsmlParamClose.size();
                    continue;
                }
                if (next_abs != std::string_view::npos) {
                    if (next_abs > active_tool_.open_str_emitted_until) {
                        std::string esc;
                        escape_json_string(raw.substr(active_tool_.open_str_emitted_until, next_abs - active_tool_.open_str_emitted_until), esc);
                        emit_args_delta(delta, esc);
                    }
                    emit_args_delta(delta, "\"");
                    active_tool_.in_open_str = false;
                    active_tool_.parsed_cursor = next_abs;
                    continue;
                }
                // Still open: advance incremental scan cursors without skipping partial long parameter heads!
                active_tool_.open_close_scan_pos = (raw.size() > kMaxTagLen) ? (raw.size() - kMaxTagLen) : vs;
                const size_t last_param_start = raw.rfind(kDsmlParamStart);
                if (last_param_start != std::string_view::npos && last_param_start >= scan_n) {
                    active_tool_.open_next_scan_pos = last_param_start;
                } else {
                    active_tool_.open_next_scan_pos = (raw.size() > kDsmlParamStart.size())
                        ? (raw.size() - kDsmlParamStart.size()) : vs;
                }
                std::string_view tail = raw.substr(active_tool_.open_str_emitted_until);
                size_t hold = partial_suffix_holdback(tail, kHoldTags, 5);
                if (tail.size() > hold) {
                    std::string_view safe_chunk = tail.substr(0, tail.size() - hold);
                    // Avoid emitting a partial `<｜DSML｜ parameter...` prefix if an unclosed head started
                    size_t partial_p = safe_chunk.find(kDsmlParamStart);
                    if (partial_p != std::string_view::npos) safe_chunk = safe_chunk.substr(0, partial_p);
                    if (!safe_chunk.empty()) {
                        std::string esc;
                        escape_json_string(safe_chunk, esc);
                        emit_args_delta(delta, esc);
                        active_tool_.open_str_emitted_until += safe_chunk.size();
                    }
                }
                return;
            }

            // Look for next parameter head at/after parsed_cursor
            ParamHeadMatch hm;
            if (!find_dsml_param_head(raw, active_tool_.parsed_cursor, hm)) return;

            // Defer single potential wrapper parameter ("arguments"/"input") until finalize or 2nd param
            if (!active_tool_.has_emitted_any_kv && could_unwrap_wrapper(active_tool_.name, hm.name)) {
                // Only proceed if a second parameter head appears after this one
                ParamHeadMatch second_hm;
                if (!find_dsml_param_head(raw, hm.end, second_hm)) {
                    active_tool_.wrapper_deferred = true;
                    return;
                }
                active_tool_.wrapper_deferred = false;
            }

            const bool is_str_true = (hm.has_string_attr && hm.string_attr == "true");
            const size_t vs = hm.end;
            const size_t cp_rel = raw.substr(vs).find(kDsmlParamClose);
            const size_t close_abs = (cp_rel == std::string_view::npos) ? std::string_view::npos : (vs + cp_rel);
            ParamHeadMatch next_hm;
            const bool has_next = find_dsml_param_head(raw, vs, next_hm);
            const size_t next_abs = has_next ? next_hm.start : std::string_view::npos;

            if (close_abs != std::string_view::npos && (next_abs == std::string_view::npos || close_abs <= next_abs)) {
                if (active_tool_.emitted_keys.insert(hm.name).second) {
                    std::string frag;
                    frag += active_tool_.has_emitted_any_kv ? ", " : "{";
                    active_tool_.has_emitted_any_kv = true;
                    frag += json_quote(hm.name) + ": ";
                    serialize_json_value(decode_dsml_param_val(is_str_true, raw.substr(vs, close_abs - vs)), frag, true);
                    emit_args_delta(delta, frag);
                }
                active_tool_.parsed_cursor = close_abs + kDsmlParamClose.size();
                continue;
            }
            if (next_abs != std::string_view::npos) {
                if (active_tool_.emitted_keys.insert(hm.name).second) {
                    std::string frag;
                    frag += active_tool_.has_emitted_any_kv ? ", " : "{";
                    active_tool_.has_emitted_any_kv = true;
                    frag += json_quote(hm.name) + ": ";
                    serialize_json_value(decode_dsml_param_val(is_str_true, raw.substr(vs, next_abs - vs)), frag, true);
                    emit_args_delta(delta, frag);
                }
                active_tool_.parsed_cursor = next_abs;
                continue;
            }

            // Open parameter at end of raw_args
            if (is_str_true && active_tool_.emitted_keys.insert(hm.name).second) {
                std::string frag;
                frag += active_tool_.has_emitted_any_kv ? ", " : "{";
                active_tool_.has_emitted_any_kv = true;
                frag += json_quote(hm.name) + ": \"";
                emit_args_delta(delta, frag);
                active_tool_.in_open_str = true;
                active_tool_.open_str_name = std::move(hm.name);
                active_tool_.open_str_val_start = vs;
                active_tool_.open_str_emitted_until = vs;
                active_tool_.open_close_scan_pos = vs;
                active_tool_.open_next_scan_pos = vs;
                continue; // loop once to flush safe prefix immediately
            }
            return;
        }
    }

    void finalize_active_tool(StreamParseDelta& delta) {
        if (!has_active_tool_) return;
        ActiveTool tool = std::move(active_tool_);
        has_active_tool_ = false;
        active_tool_ = ActiveTool{};
        if (!tool.started_emitted) return;

        std::vector<std::pair<std::string, json::JsonValue>> complete;
        bool has_open = false;
        OpenParam open_p;
        parse_dsml_params(tool.raw_args, complete, has_open, open_p);
        if (has_open) {
            size_t gt = open_p.raw_val.rfind('>');
            size_t sf = (gt == std::string_view::npos) ? 0 : (gt + 1);
            size_t cut = open_p.raw_val.find(kDsmlParamStart, sf);
            std::string_view tv = (cut != std::string_view::npos) ? open_p.raw_val.substr(0, cut) : open_p.raw_val;
            if (open_p.is_str_true) {
                json::JsonValue sv; sv.type = json::JsonValue::Type::String; sv.sval.assign(tv.data(), tv.size());
                complete.emplace_back(std::move(open_p.name), std::move(sv));
            } else {
                json::JsonValue pv;
                if (json::parse(tv.data(), tv.size(), pv)) complete.emplace_back(std::move(open_p.name), std::move(pv));
            }
        }

        std::vector<std::pair<std::string, json::JsonValue>> final_pairs;
        if (tool.emitted_json.empty()) {
            std::unordered_map<std::string, size_t> imap;
            for (auto& kv : complete) {
                auto it = imap.find(kv.first);
                if (it != imap.end()) final_pairs[it->second].second = std::move(kv.second);
                else { imap[kv.first] = final_pairs.size(); final_pairs.push_back(std::move(kv)); }
            }
            // Wrapper unwrapping ("arguments"/"input") if schema matches
            if (final_pairs.size() == 1 && could_unwrap_wrapper(tool.name, final_pairs[0].first)) {
                json::JsonValue inner = final_pairs[0].second;
                if (inner.is_string()) {
                    json::JsonValue p;
                    if (json::parse(inner.sval.data(), inner.sval.size(), p)) inner = std::move(p);
                }
                if (inner.is_object()) {
                    const auto& allowed = tool_props_.at(tool.name);
                    bool all_ok = true;
                    for (const auto& kv : inner.oval) if (allowed.find(kv.first) == allowed.end()) { all_ok = false; break; }
                    if (all_ok) {
                        std::vector<const std::string*> ks;
                        for (const auto& kv : inner.oval) ks.push_back(&kv.first);
                        std::sort(ks.begin(), ks.end(), [](const std::string* a, const std::string* b) { return *a < *b; });
                        final_pairs.clear();
                        for (const std::string* k : ks) final_pairs.emplace_back(*k, inner.oval.at(*k));
                    }
                }
            }
        } else {
            std::unordered_set<std::string> seen;
            for (auto& kv : complete) if (seen.insert(kv.first).second) final_pairs.push_back(std::move(kv));
        }

        std::string final_json;
        serialize_ordered_object(final_pairs, final_json, true);

        std::string fdelta;
        if (tool.in_open_str) {
            // Close the incrementally streamed open string cleanly + closing brace!
            std::string_view rem_raw(tool.raw_args);
            std::string_view tail = (tool.open_str_emitted_until <= rem_raw.size())
                ? rem_raw.substr(tool.open_str_emitted_until)
                : std::string_view{};
            size_t cut = tail.find(kDsmlParamStart);
            if (cut != std::string_view::npos) tail = tail.substr(0, cut);
            escape_json_string(tail, fdelta);
            fdelta += "\"}";
        } else if (final_json.size() >= tool.emitted_json.size() &&
            final_json.compare(0, tool.emitted_json.size(), tool.emitted_json) == 0) {
            fdelta = final_json.substr(tool.emitted_json.size());
        } else if (tool.emitted_json.empty()) {
            fdelta = final_json;
        } else {
            fdelta = "}";
        }
        if (!fdelta.empty()) {
            tool.emitted_json += fdelta;
            StreamToolCallDelta td;
            td.index = tool.index;
            td.arguments_delta = std::move(fdelta);
            delta.tool_deltas.push_back(std::move(td));
        }
        completed_tools_.push_back(ParsedToolCall{tool.index, std::move(tool.id), std::move(tool.name), std::move(tool.emitted_json)});
    }
};

class Dsv41ChatCodec final : public IChatToolCodec {
public:
    ModelFamily family() const override { return ModelFamily::kDsv41; }

    RenderedChat render_conversation(const json::JsonValue& jmsgs,
                                     const ITokenizer& tok,
                                     const ChatRenderOptions& opts) const override {
        RenderedChat res;
        if (!tok.is_loaded()) { res.ok = false; res.error = "Tokenizer not loaded"; return res; }
        if (!jmsgs.is_array() || jmsgs.aval.empty()) {
            res.ok = false; res.error = "messages must be a non-empty JSON array"; return res;
        }
        if (opts.thinking_budget < 0) {
            res.ok = false; res.error = "thinking_budget must be >= 0"; return res;
        }

        int eff_budget = 75;
        bool is_none = false;
        if (!parse_dsv41_effort(opts.reasoning_effort, eff_budget, is_none, res.error)) {
            res.ok = false; return res;
        }
        // Official precedence: explicit thinking_mode/enable_thinking/thinking wins;
        // otherwise reasoning_effort=="none" switches to chat mode, else default thinking=true.
        bool thinking = opts.has_enable_thinking ? opts.enable_thinking : !is_none;
        res.effective_thinking = thinking;
        res.effective_effort = thinking ? std::to_string(eff_budget) : "none";
        // FIXED thinking_budget: strictly 0 when thinking mode is disabled!
        res.effective_thinking_budget = thinking ? opts.thinking_budget : 0;

        struct Block {
            bool is_tool_result = false;
            std::string tool_use_id;
            std::string text;
            std::vector<size_t> img_idxs;
        };
        struct NormMsg {
            std::string role;
            std::string content;
            bool has_blocks = false;
            std::vector<Block> blocks;
            std::vector<json::JsonValue> tools;
            bool has_rf = false;
            json::JsonValue rf;
            std::vector<json::JsonValue> tool_calls;
            std::string tool_call_id;
            std::string reasoning;
            std::string task;
            bool wo_eos = false;
            std::vector<size_t> img_idxs;
        };

        std::vector<std::string> all_images;
        std::vector<NormMsg> conv;
        conv.reserve(jmsgs.aval.size() + 1);

        auto check_no_img_ph = [&](std::string_view s) -> bool {
            if (s.find(kImagePh) != std::string_view::npos) {
                res.ok = false;
                res.error = "Message text contains raw <｜deepseek_image｜>; pass images as content parts";
                return false;
            }
            return true;
        };

        auto parse_content_parts = [&](const json::JsonValue& arr,
                                       std::string& out_text,
                                       std::vector<size_t>& out_imgs) -> bool {
            std::vector<std::string> parts;
            for (const auto& it : arr.aval) {
                if (!it.is_object()) { res.ok = false; res.error = "content part must be object"; return false; }
                std::string pt;
                if (const auto* jpt = it.get("type"); jpt && jpt->is_string()) pt = jpt->sval;
                if (pt == "text" || pt == "input_text" || pt == "output_text") {
                    std::string t = (it.get("text") && it.get("text")->is_string()) ? it.get("text")->sval : "";
                    if (!check_no_img_ph(t)) return false;
                    parts.push_back(std::move(t));
                } else if (pt == "image" || pt == "image_url" || pt == "input_image") {
                    out_imgs.push_back(all_images.size());
                    all_images.push_back(extract_image_url_common(it));
                    parts.push_back(kImagePh);
                } else {
                    res.ok = false; res.error = "Unsupported DSV4.1 content part: " + pt; return false;
                }
            }
            out_text.clear();
            for (size_t pi = 0; pi < parts.size(); ++pi) {
                if (pi > 0) out_text += "\n\n";
                out_text += parts[pi];
            }
            return true;
        };

        for (const auto& jm : jmsgs.aval) {
            if (!jm.is_object()) { res.ok = false; res.error = "message must be JSON object"; return res; }
            const auto* jr = jm.get("role");
            if (!jr || !jr->is_string()) { res.ok = false; res.error = "message missing role"; return res; }
            const std::string& raw_role = jr->sval;
            if (raw_role != "system" && raw_role != "developer" && raw_role != "user" &&
                raw_role != "assistant" && raw_role != "tool" && raw_role != "latest_reminder") {
                res.ok = false; res.error = "Invalid DSV4.1 role: " + raw_role; return res;
            }

            NormMsg nm;
            // OpenAI `developer` maps cleanly to DSV4.1 `<｜System｜>` (never dropped or coerced to User!)
            nm.role = (raw_role == "developer") ? "system" : raw_role;
            if (const auto* jrc = jm.get("reasoning_content"); jrc && jrc->is_string()) nm.reasoning = jrc->sval;
            else if (const auto* jrc2 = jm.get("reasoning"); jrc2 && jrc2->is_string()) nm.reasoning = jrc2->sval;
            else if (const auto* jrc3 = jm.get("thinking"); jrc3 && jrc3->is_string()) nm.reasoning = jrc3->sval;
            if (!check_no_img_ph(nm.reasoning)) return res;

            if (const auto* jtask = jm.get("task"); jtask && !jtask->is_null()) {
                if (!jtask->is_string() || dsv41_task_special_token(jtask->sval) == nullptr) {
                    res.ok = false;
                    res.error = "Invalid DSV4.1 task: must be one of action, query, authority, domain, title, read_url";
                    return res;
                }
                nm.task = jtask->sval;
            }

            const json::JsonValue* jc = jm.get("content");
            const json::JsonValue* jcb = jm.get("content_blocks");
            if (nm.role == "user" && jcb && jcb->is_array()) {
                nm.has_blocks = true;
                for (const auto& b : jcb->aval) {
                    if (!b.is_object()) { res.ok = false; res.error = "content_block must be object"; return res; }
                    std::string bt;
                    if (const auto* jbt = b.get("type"); jbt && jbt->is_string()) bt = jbt->sval;
                    if (bt == "tool_result") {
                        Block tb;
                        tb.is_tool_result = true;
                        if (const auto* jid = b.get("tool_use_id"); jid && jid->is_string()) tb.tool_use_id = jid->sval;
                        if (const auto* bc = b.get("content"); bc && !bc->is_null()) {
                            if (bc->is_string()) {
                                if (!check_no_img_ph(bc->sval)) return res;
                                tb.text = bc->sval;
                            } else if (bc->is_array()) {
                                if (!parse_content_parts(*bc, tb.text, tb.img_idxs)) return res;
                            }
                        }
                        nm.blocks.push_back(std::move(tb));
                    } else if (bt == "text" || bt == "input_text") {
                        std::string t = (b.get("text") && b.get("text")->is_string()) ? b.get("text")->sval : "";
                        if (!check_no_img_ph(t)) return res;
                        nm.blocks.push_back(Block{false, "", std::move(t), {}});
                    } else if (bt == "image" || bt == "image_url" || bt == "input_image") {
                        Block tb;
                        tb.is_tool_result = false;
                        tb.img_idxs.push_back(all_images.size());
                        all_images.push_back(extract_image_url_common(b));
                        tb.text = kImagePh;
                        nm.blocks.push_back(std::move(tb));
                    } else {
                        res.ok = false; res.error = "Unsupported DSV4.1 content_block type: " + bt; return res;
                    }
                }
            } else if (nm.role == "tool" && jcb && jcb->is_array() && (!jc || !jc->is_string())) {
                if (!parse_content_parts(*jcb, nm.content, nm.img_idxs)) return res;
            } else if (jc && !jc->is_null()) {
                if (jc->is_string()) {
                    if (!check_no_img_ph(jc->sval)) return res;
                    nm.content = jc->sval;
                } else if (jc->is_array()) {
                    if (!parse_content_parts(*jc, nm.content, nm.img_idxs)) return res;
                } else {
                    res.ok = false; res.error = "Unsupported content type"; return res;
                }
            }

            if (const auto* jmt = jm.get("tools"); jmt && jmt->is_array()) nm.tools = jmt->aval;
            if (const auto* jmrf = jm.get("response_format"); jmrf && !jmrf->is_null()) {
                nm.has_rf = true;
                nm.rf = *jmrf;
            }
            if (const auto* jtc = jm.get("tool_calls"); jtc && jtc->is_array()) nm.tool_calls = jtc->aval;
            if (const auto* jtid = jm.get("tool_call_id"); jtid && jtid->is_string()) nm.tool_call_id = jtid->sval;
            if (const auto* jwe = jm.get("wo_eos"); jwe && jwe->is_bool()) nm.wo_eos = jwe->bval;
            conv.push_back(std::move(nm));
        }

        if (opts.continue_final_message && (conv.empty() || conv.back().role != "assistant")) {
            res.ok = false; res.error = "continue_final_message requires final assistant message"; return res;
        }

        // Respect OpenAI tool_choice == "none" for top-level tools
        const bool suppress_top_tools =
            (opts.tool_choice && opts.tool_choice->is_string() && opts.tool_choice->sval == "none");

        // Official top-level tools attach ONLY to leading message[0] if role=="system" and no tools yet,
        // otherwise prepend a new empty system message (never overwrite mid-conversation system messages!).
        if (!suppress_top_tools && opts.tools && opts.tools->is_array() && !opts.tools->aval.empty()) {
            if (!conv.empty() && conv[0].role == "system") {
                if (conv[0].tools.empty()) conv[0].tools = opts.tools->aval;
            } else {
                NormMsg sys; sys.role = "system"; sys.tools = opts.tools->aval;
                conv.insert(conv.begin(), std::move(sys));
            }
        }
        if (opts.response_format && !opts.response_format->is_null()) {
            if (!conv.empty() && conv[0].role == "system") {
                if (!conv[0].has_rf) { conv[0].has_rf = true; conv[0].rf = *opts.response_format; }
            } else {
                NormMsg sys; sys.role = "system"; sys.has_rf = true; sys.rf = *opts.response_format;
                conv.insert(conv.begin(), std::move(sys));
            }
        }

        // Merge tool messages & consecutive user turns (unless previous user carries a quick-instruction `task`)
        std::vector<NormMsg> merged;
        for (auto& m : conv) {
            if (m.role == "tool") {
                Block tb{true, m.tool_call_id, m.content, std::move(m.img_idxs)};
                if (!merged.empty() && merged.back().role == "user" && merged.back().has_blocks) {
                    merged.back().blocks.push_back(std::move(tb));
                } else {
                    NormMsg um; um.role = "user"; um.has_blocks = true; um.blocks.push_back(std::move(tb));
                    merged.push_back(std::move(um));
                }
            } else if (m.role == "user") {
                if (m.has_blocks) {
                    if (!merged.empty() && merged.back().role == "user" &&
                        merged.back().has_blocks && merged.back().task.empty()) {
                        for (auto& b : m.blocks) merged.back().blocks.push_back(std::move(b));
                        if (!m.task.empty()) merged.back().task = std::move(m.task);
                    } else {
                        merged.push_back(std::move(m));
                    }
                } else {
                    Block tb{false, "", m.content, std::move(m.img_idxs)};
                    if (!merged.empty() && merged.back().role == "user" &&
                        merged.back().has_blocks && merged.back().task.empty()) {
                        merged.back().blocks.push_back(std::move(tb));
                        if (!m.task.empty()) merged.back().task = std::move(m.task);
                    } else {
                        m.has_blocks = true; m.blocks.push_back(std::move(tb));
                        merged.push_back(std::move(m));
                    }
                }
            } else {
                merged.push_back(std::move(m));
            }
        }

        // Sort tool_result blocks by preceding assistant tool_calls order
        {
            std::unordered_map<std::string, size_t> ord;
            for (auto& m : merged) {
                if (m.role == "assistant" && !m.tool_calls.empty()) {
                    ord.clear();
                    for (size_t i = 0; i < m.tool_calls.size(); ++i) {
                        std::string cid;
                        if (const auto* jid = m.tool_calls[i].get("id"); jid && jid->is_string()) cid = jid->sval;
                        else if (const auto* jfn = m.tool_calls[i].get("function"); jfn && jfn->is_object()) {
                            if (const auto* fid = jfn->get("id"); fid && fid->is_string()) cid = fid->sval;
                        }
                        if (!cid.empty()) ord[cid] = i;
                    }
                } else if (m.role == "user" && m.has_blocks && !ord.empty()) {
                    std::vector<Block> tblocks;
                    for (const auto& b : m.blocks) if (b.is_tool_result) tblocks.push_back(b);
                    if (tblocks.size() > 1) {
                        std::stable_sort(tblocks.begin(), tblocks.end(), [&](const Block& a, const Block& b) {
                            auto ia = ord.find(a.tool_use_id), ib = ord.find(b.tool_use_id);
                            return (ia != ord.end() ? ia->second : 0) < (ib != ord.end() ? ib->second : 0);
                        });
                        size_t ti = 0;
                        for (auto& slot : m.blocks) if (slot.is_tool_result) slot = std::move(tblocks[ti++]);
                    }
                }
            }
        }

        auto find_last_user = [](const std::vector<NormMsg>& ms) -> int {
            for (int i = static_cast<int>(ms.size()) - 1; i >= 0; --i) {
                const auto& r = ms[static_cast<size_t>(i)].role;
                if (r == "user" || (r == "system" && i > 0)) {
                    if (ms[static_cast<size_t>(i)].has_blocks && !ms[static_cast<size_t>(i)].blocks.empty()) {
                        bool has_text = false;
                        for (const auto& b : ms[static_cast<size_t>(i)].blocks) {
                            if (!b.is_tool_result) { has_text = true; break; }
                        }
                        if (!has_text) continue;
                    }
                    return i;
                }
            }
            return -1;
        };

        bool has_any_tools = false;
        for (const auto& m : merged) if (!m.tools.empty()) { has_any_tools = true; break; }
        bool eff_drop_thinking = has_any_tools ? false : opts.drop_thinking;
        if (thinking && eff_drop_thinking) {
            int lu = find_last_user(merged);
            std::vector<NormMsg> filtered;
            for (int i = 0; i < static_cast<int>(merged.size()); ++i) {
                auto& m = merged[static_cast<size_t>(i)];
                bool after = (lu >= 0 && i >= lu);
                if (m.role == "user" || m.role == "system" || m.role == "tool" ||
                    m.role == "latest_reminder" || after) {
                    filtered.push_back(std::move(m));
                } else if (m.role == "assistant") {
                    m.reasoning.clear();
                    filtered.push_back(std::move(m));
                }
            }
            merged = std::move(filtered);
        }

        const int lu = find_last_user(merged);
        const bool add_gen = opts.continue_final_message ? false : opts.add_generation_prompt;

        // Exact `_Prompt` coalesced segmentation (matches official `encoding.py:tokenize_prompt`):
        //   - allow_special=true ONLY for exact control tokens (BOS, EOS, System, User, Assistant,
        //     <think>, </think>, ｜DSML｜, <｜deepseek_image｜>, <｜latest_reminder｜>, task tokens,
        //     and grounding tokens inside assistant text/reasoning/tool-arg keys & values).
        //   - ALL adjacent ordinary text fragments are coalesced into a SINGLE contiguous string so
        //     BPE merges across segment boundaries match HuggingFace `tokenize_prompt` 100% token-for-token!
        struct DsSeg { std::string text; bool allow_special = false; };
        std::vector<DsSeg> segs;
        segs.reserve(merged.size() * 8 + 8);
        auto push_sp = [&](std::string_view t) {
            if (!t.empty()) segs.push_back({std::string(t), true});
        };
        auto push_dt = [&](std::string_view t) {
            if (t.empty()) return;
            if (!segs.empty() && !segs.back().allow_special) {
                segs.back().text.append(t.data(), t.size());
            } else {
                segs.push_back({std::string(t), false});
            }
        };
        auto push_content_with_img_ph = [&](std::string_view t) {
            size_t cur = 0;
            constexpr std::string_view kPh = kImagePh;
            while (cur < t.size()) {
                size_t p = t.find(kPh, cur);
                if (p == std::string_view::npos) {
                    push_dt(t.substr(cur));
                    break;
                }
                if (p > cur) push_dt(t.substr(cur, p - cur));
                push_sp(kPh);
                cur = p + kPh.size();
            }
        };
        auto push_assistant_text = [&](std::string_view t) {
            size_t cur = 0;
            while (cur < t.size()) {
                size_t best_pos = std::string_view::npos;
                std::string_view best_tok;
                for (std::string_view g : kGroundingTokens) {
                    size_t p = t.find(g, cur);
                    if (p != std::string_view::npos &&
                        (p < best_pos || (p == best_pos && g.size() > best_tok.size()))) {
                        best_pos = p;
                        best_tok = g;
                    }
                }
                if (best_pos == std::string_view::npos) {
                    push_content_with_img_ph(t.substr(cur));
                    break;
                }
                if (best_pos > cur) push_content_with_img_ph(t.substr(cur, best_pos - cur));
                push_sp(best_tok);
                cur = best_pos + best_tok.size();
            }
        };

        auto push_dsv41_tools_segs = [&](const std::vector<json::JsonValue>& tools) -> bool {
            std::string schemas;
            for (size_t ti = 0; ti < tools.size(); ++ti) {
                if (ti > 0) schemas.push_back('\n');
                const auto& tool = tools[ti];
                const auto* fn = (tool.is_object() && tool.get("function") && tool.get("function")->is_object())
                    ? tool.get("function") : &tool;
                if (!fn->is_object()) {
                    serialize_json_value(*fn, schemas, true);
                    continue;
                }
                const json::JsonValue* ns_val = tool.get("namespace");
                if (!ns_val || ns_val->is_null()) ns_val = fn->get("namespace");
                const auto* jn = fn->get("name");
                std::string qname, ns_desc;
                if (jn && jn->is_string()) {
                    if (!qualify_dsv41_tool_name(jn->sval, ns_val, qname, ns_desc, res.error)) {
                        res.ok = false;
                        return false;
                    }
                }
                // Serialize tool function preserving insertion order, dropping "namespace",
                // applying qualified name and optional namespace description prefix!
                std::vector<std::pair<std::string, json::JsonValue>> pairs;
                std::vector<const std::string*> keys;
                if (fn->okeys.size() == fn->oval.size()) {
                    for (const auto& k : fn->okeys) if (fn->oval.find(k) != fn->oval.end()) keys.push_back(&k);
                }
                if (keys.size() != fn->oval.size()) {
                    keys.clear();
                    for (const auto& kv : fn->oval) keys.push_back(&kv.first);
                    std::sort(keys.begin(), keys.end(), [](const std::string* a, const std::string* b) { return *a < *b; });
                }
                bool saw_desc = false;
                for (const std::string* kp : keys) {
                    if (*kp == "namespace") continue;
                    json::JsonValue val = fn->oval.at(*kp);
                    if (*kp == "name" && !qname.empty()) {
                        val = json::JsonValue{};
                        val.type = json::JsonValue::Type::String;
                        val.sval = qname;
                    } else if (*kp == "description" && !ns_desc.empty()) {
                        saw_desc = true;
                        std::string old_d = val.is_string() ? val.sval : "";
                        val = json::JsonValue{};
                        val.type = json::JsonValue::Type::String;
                        val.sval = ns_desc + "\n" + old_d;
                    }
                    pairs.emplace_back(*kp, std::move(val));
                }
                if (!ns_desc.empty() && !saw_desc) {
                    json::JsonValue dv;
                    dv.type = json::JsonValue::Type::String;
                    dv.sval = ns_desc + "\n";
                    pairs.emplace_back("description", std::move(dv));
                }
                serialize_ordered_object(pairs, schemas, /*python_spaces=*/true);
            }

            // Exact special-token spans matching `encoding.py:render_tools`: ONLY `｜DSML｜`, `<think>`, `</think>`!
            push_dt("## Tools\n\n"
                    "You have access to a set of tools to help answer the user's question. You can invoke tools by writing a \"<");
            push_sp(kDsmlToken);
            push_dt(" calls>\" block like the following:\n\n<");
            push_sp(kDsmlToken);
            push_dt(" calls>\n<");
            push_sp(kDsmlToken);
            push_dt(" invoke name=\"$TOOL_NAME\">\n<");
            push_sp(kDsmlToken);
            push_dt(" parameter name=\"$PARAMETER_NAME\" string=\"true|false\">$PARAMETER_VALUE</");
            push_sp(kDsmlToken);
            push_dt(" parameter>\n...\n</");
            push_sp(kDsmlToken);
            push_dt(" invoke>\n<");
            push_sp(kDsmlToken);
            push_dt(" invoke name=\"$TOOL_NAME2\">\n...\n</");
            push_sp(kDsmlToken);
            push_dt(" invoke>\n</");
            push_sp(kDsmlToken);
            push_dt(" calls>\n\n"
                    "String parameters should be specified as is and set `string=\"true\"`. For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and set `string=\"false\"`.\n\n"
                    "If thinking_mode is enabled (triggered by ");
            push_sp(kThinkStart);
            push_dt("), you MUST output your complete reasoning inside ");
            push_sp(kThinkStart);
            push_dt("...");
            push_sp(kThinkEnd);
            push_dt(" BEFORE any tool calls or final response.\n\n"
                    "Otherwise, output directly after ");
            push_sp(kThinkEnd);
            push_dt(" with tool calls or final response.\n\n"
                    "### Available Tool Schemas\n\n");
            push_dt(schemas);
            push_dt("\n\nYou MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.\n");
            return true;
        };

        auto push_dsv41_encoded_args = [&](const json::JsonValue* raw_args) {
            json::JsonValue cur;
            if (raw_args) cur = *raw_args;
            if (!cur.is_object()) {
                for (int iter = 0; iter < 2; ++iter) {
                    if (cur.is_string()) {
                        json::JsonValue parsed;
                        if (json::parse(cur.sval.data(), cur.sval.size(), parsed)) cur = std::move(parsed);
                        else break;
                    } else break;
                }
            }
            if (!cur.is_object()) {
                json::JsonValue fb; fb.type = json::JsonValue::Type::Object;
                fb.okeys.push_back("arguments");
                fb.oval.emplace("arguments", raw_args ? *raw_args : json::JsonValue{});
                cur = std::move(fb);
            }
            std::vector<const std::string*> keys;
            if (cur.okeys.size() == cur.oval.size()) {
                for (const auto& k : cur.okeys) if (cur.oval.find(k) != cur.oval.end()) keys.push_back(&k);
            }
            if (keys.size() != cur.oval.size()) {
                keys.clear();
                for (const auto& kv : cur.oval) keys.push_back(&kv.first);
                std::sort(keys.begin(), keys.end(), [](const std::string* a, const std::string* b) { return *a < *b; });
            }
            for (size_t ki = 0; ki < keys.size(); ++ki) {
                if (ki > 0) push_dt("\n");
                const auto& val = cur.oval.at(*keys[ki]);
                const bool is_s = val.is_string();
                push_dt("<");
                push_sp(kDsmlToken);
                push_dt(" parameter name=\"");
                push_assistant_text(*keys[ki]);
                push_dt(is_s ? "\" string=\"true\">" : "\" string=\"false\">");
                push_assistant_text(is_s ? val.sval : serialize_json_value(val, true));
                push_dt("</");
                push_sp(kDsmlToken);
                push_dt(" parameter>");
            }
        };

        push_sp(kBosToken);
        size_t sys_anchor_seg = 0;
        std::vector<size_t> img_order;

        for (size_t i = 0; i < merged.size(); ++i) {
            const auto& m = merged[i];
            const bool is_last = (i + 1 == merged.size());
            const bool wo_eos = m.wo_eos || (is_last && opts.continue_final_message);

            if (m.role == "user" && m.has_blocks) {
                for (const auto& b : m.blocks) img_order.insert(img_order.end(), b.img_idxs.begin(), b.img_idxs.end());
            } else {
                img_order.insert(img_order.end(), m.img_idxs.begin(), m.img_idxs.end());
            }

            std::string effort_pfx;
            if (i == 0 && thinking) {
                effort_pfx = "Reasoning Effort: " + std::to_string(eff_budget) +
                             " (range 1-100, the higher the value, the more thorough the reasoning)\n\n";
            }
            if (i == 0 && (!effort_pfx.empty() || m.role == "system")) push_sp(kSystemSp);
            push_dt(effort_pfx);

            if (m.role == "system") {
                if (i > 0) push_sp(kSystemSp);
                push_content_with_img_ph(m.content);
                if (!m.tools.empty()) {
                    push_dt("\n\n");
                    if (!push_dsv41_tools_segs(m.tools)) return res;
                }
                if (m.has_rf) {
                    std::string rf_s = "\n\n## Response Format:\n\nYou MUST strictly adhere to the following schema to reply:\n";
                    serialize_json_value(m.rf, rf_s, true);
                    push_dt(rf_s);
                }
                if (i == 0) sys_anchor_seg = segs.size();
            } else if (m.role == "user") {
                push_sp(kUserSp);
                if (m.has_blocks) {
                    for (size_t bi = 0; bi < m.blocks.size(); ++bi) {
                        if (bi > 0) push_dt("\n\n");
                        if (m.blocks[bi].is_tool_result) {
                            push_dt("<tool_result>");
                            push_content_with_img_ph(m.blocks[bi].text);
                            push_dt("</tool_result>");
                        } else {
                            push_content_with_img_ph(m.blocks[bi].text);
                        }
                    }
                } else {
                    push_content_with_img_ph(m.content);
                }
            } else if (m.role == "latest_reminder") {
                push_sp(kReminderSp);
                push_content_with_img_ph(m.content);
            } else if (m.role == "assistant") {
                const bool has_tcs = !m.tool_calls.empty();
                const bool prev_has_task = (i > 0 && !merged[i - 1].task.empty());
                if (thinking && !prev_has_task) {
                    bool after = (lu < 0 || static_cast<int>(i) > lu);
                    if (!eff_drop_thinking || after) {
                        if (is_last && opts.continue_final_message && !m.reasoning.empty() &&
                            m.content.empty() && !has_tcs) {
                            push_assistant_text(m.reasoning);
                            res.starts_in_thinking = true;
                        } else {
                            push_assistant_text(m.reasoning);
                            push_sp(kThinkEnd);
                        }
                    }
                }
                push_assistant_text(m.content);
                if (has_tcs) {
                    push_dt("\n\n<");
                    push_sp(kDsmlToken);
                    push_dt(" calls>\n");
                    for (size_t ti = 0; ti < m.tool_calls.size(); ++ti) {
                        if (ti > 0) push_dt("\n");
                        const auto& tc = m.tool_calls[ti];
                        const auto* fn = (tc.is_object() && tc.get("function") && tc.get("function")->is_object())
                            ? tc.get("function") : &tc;
                        std::string raw_nm = (fn->get("name") && fn->get("name")->is_string()) ? fn->get("name")->sval : "";
                        const json::JsonValue* ns_v = tc.get("namespace");
                        if (!ns_v || ns_v->is_null()) ns_v = fn->get("namespace");
                        std::string nm, ns_desc;
                        if (!qualify_dsv41_tool_name(raw_nm, ns_v, nm, ns_desc, res.error)) {
                            res.ok = false;
                            return res;
                        }
                        push_dt("<");
                        push_sp(kDsmlToken);
                        push_dt(" invoke name=\"");
                        push_dt(nm);
                        push_dt("\">\n");
                        push_dsv41_encoded_args(fn->get("arguments"));
                        push_dt("\n</");
                        push_sp(kDsmlToken);
                        push_dt(" invoke>");
                    }
                    push_dt("\n</");
                    push_sp(kDsmlToken);
                    push_dt(" calls>");
                }
                if (!wo_eos) push_sp(kEosToken);
            }

            if (is_last && !add_gen) continue;
            if (i + 1 < merged.size()) {
                const auto& nr = merged[i + 1].role;
                if (nr != "assistant" && nr != "latest_reminder") continue;
            }
            if (!m.task.empty()) {
                const char* task_sp = dsv41_task_special_token(m.task);
                if (m.task == "action") {
                    push_sp(kAssistantSp);
                    if (thinking) {
                        push_sp(kThinkStart);
                        if (is_last) res.starts_in_thinking = true;
                    } else {
                        push_sp(kThinkEnd);
                    }
                }
                push_sp(task_sp);
            } else if (m.role == "user" || (m.role == "system" && i > 0)) {
                push_sp(kAssistantSp);
                bool at_or_after = (lu < 0 || static_cast<int>(i) >= lu);
                if ((!eff_drop_thinking && thinking) || (eff_drop_thinking && thinking && at_or_after)) {
                    push_sp(kThinkStart);
                    if (is_last) res.starts_in_thinking = true;
                } else {
                    push_sp(kThinkEnd);
                }
            }
        }

        for (size_t idx : img_order) {
            if (idx < all_images.size()) res.image_urls.push_back(all_images[idx]);
        }

        res.unexpanded_tokens.reserve(segs.size() * 8);
        for (size_t idx = 0; idx < segs.size(); ++idx) {
            if (!segs[idx].text.empty()) {
                append_tokens(res.unexpanded_tokens,
                              tok.encode(segs[idx].text, /*add_bos=*/false, /*add_eos=*/false, segs[idx].allow_special));
            }
            if (idx + 1 == sys_anchor_seg) {
                res.sys_anchor_len = static_cast<int32_t>(res.unexpanded_tokens.size());
            }
        }
        return res;
    }

    std::unique_ptr<IStreamOutputParser> create_stream_parser(
        const ITokenizer& tok, const ChatRenderOptions& opts,
        bool starts_in_thinking, uint64_t call_id_seed,
        std::vector<std::string> stops) const override {
        return std::make_unique<Dsv41StreamParser>(
            tok, opts.tools, starts_in_thinking, opts.thinking_budget, call_id_seed, std::move(stops));
    }
};

} // namespace dsv41_detail

} // namespace

std::unique_ptr<IChatToolCodec> IChatToolCodec::create(ModelFamily family) {
    switch (family) {
        case ModelFamily::kNemoChonk: return std::make_unique<MistralChatCodec>();
        case ModelFamily::kQwen4:     return std::make_unique<qwen4_detail::Qwen4ChatCodec>();
        case ModelFamily::kDsv41:     return std::make_unique<dsv41_detail::Dsv41ChatCodec>();
        case ModelFamily::kGeneric:   return std::make_unique<qwen4_detail::Qwen4ChatCodec>();
        default:                      return std::make_unique<MistralChatCodec>();
    }
}

} // namespace sybila::proto
