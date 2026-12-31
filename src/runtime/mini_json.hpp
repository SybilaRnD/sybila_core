#pragma once

#include <cctype>
#include <cerrno>
#include <cfloat>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace sybila::json {

// Hardened, zero-dependency JSON parser with 64-bit u64 overflow tracking (Audit Fix Q11!):
//   - Values in [2^63, 2^64-1] set `is_u64_overflow = true`
//   - `as_u64()` returns exact uint64_t
//   - `as_double()` correctly converts overflowed u64 via `static_cast<uint64_t>(ival)`!
struct JsonValue {
    enum class Type : uint8_t { Null, Bool, Int, Double, String, Array, Object };

    Type type = Type::Null;
    bool bval = false;
    bool is_u64_overflow = false;
    int64_t ival = 0;
    double dval = 0.0;
    std::string sval;
    std::vector<JsonValue> aval;
    std::unordered_map<std::string, JsonValue> oval;
    std::vector<std::string> okeys; // insertion order preserved by Parser::parse_object

    bool is_null()       const noexcept { return type == Type::Null; }
    bool is_bool()       const noexcept { return type == Type::Bool; }
    bool is_int()        const noexcept { return type == Type::Int; }
    bool is_signed_int() const noexcept { return type == Type::Int && !is_u64_overflow; }
    bool is_number()     const noexcept { return type == Type::Int || type == Type::Double; }
    bool is_string()     const noexcept { return type == Type::String; }
    bool is_array()      const noexcept { return type == Type::Array; }
    bool is_object()     const noexcept { return type == Type::Object; }

    bool as_bool(bool def = false) const noexcept {
        return type == Type::Bool ? bval : def;
    }

    int64_t as_i64(int64_t def = 0) const noexcept {
        if (type == Type::Int) {
            return is_u64_overflow ? def : ival;
        }
        if (type == Type::Double) {
            if (std::isfinite(dval) &&
                dval >= -9223372036854775808.0 &&
                dval < 9223372036854775808.0) {
                return static_cast<int64_t>(dval);
            }
            return def;
        }
        return def;
    }

    uint64_t as_u64(uint64_t def = 0) const noexcept {
        if (type == Type::Int) {
            if (is_u64_overflow) return static_cast<uint64_t>(ival);
            if (ival >= 0) return static_cast<uint64_t>(ival);
            return def;
        }
        if (type == Type::Double && std::isfinite(dval) &&
            dval >= 0.0 && dval < 18446744073709551616.0) {
            return static_cast<uint64_t>(dval);
        }
        return def;
    }

    int as_int(int def = 0) const noexcept {
        const int64_t v = as_i64(static_cast<int64_t>(def));
        if (v < static_cast<int64_t>(INT_MIN) || v > static_cast<int64_t>(INT_MAX)) {
            return def;
        }
        return static_cast<int>(v);
    }

    double as_double(double def = 0.0) const noexcept {
        if (type == Type::Double) return dval;
        if (type == Type::Int) {
            return is_u64_overflow
                ? static_cast<double>(static_cast<uint64_t>(ival))
                : static_cast<double>(ival);
        }
        return def;
    }

    float as_float(float def = 0.0f) const noexcept {
        const double d = as_double(static_cast<double>(def));
        if (!std::isfinite(d) || std::fabs(d) > static_cast<double>(FLT_MAX)) {
            return def;
        }
        return static_cast<float>(d);
    }

    const std::string& as_string() const noexcept { return sval; }
    const std::vector<JsonValue>& as_array() const noexcept { return aval; }
    const std::unordered_map<std::string, JsonValue>& as_object() const noexcept { return oval; }

    const JsonValue* get(const std::string& key) const {
        if (type != Type::Object) return nullptr;
        auto it = oval.find(key);
        return it == oval.end() ? nullptr : &it->second;
    }
};

class Parser {
public:
    Parser(const char* data, size_t len) : p_(data), end_(data + len) {}

    bool parse(JsonValue& out, std::string* err = nullptr) {
        out = JsonValue{};
        skip_ws();
        if (!parse_value(out, 0)) {
            if (err) *err = err_;
            return false;
        }
        skip_ws();
        if (p_ != end_) {
            set_err("Trailing characters after JSON root");
            if (err) *err = err_;
            return false;
        }
        return true;
    }

private:
    static constexpr int    kMaxDepth      = 128;
    static constexpr size_t kMaxValues     = 1000000ULL; // anti-amplification cap (1M JSON nodes)
    static constexpr size_t kMaxObjectKeys = 65536ULL;   // anti-hash-flooding cap per object
    const char* p_;
    const char* end_;
    size_t value_count_ = 0;
    std::string err_;

    void set_err(const std::string& msg) {
        if (err_.empty()) err_ = msg;
    }

    void skip_ws() {
        while (p_ < end_ && (*p_ == ' ' || *p_ == '\t' || *p_ == '\r' || *p_ == '\n')) {
            ++p_;
        }
    }

    bool parse_value(JsonValue& out, int depth) {
        if (depth > kMaxDepth) {
            set_err("JSON nesting depth exceeded");
            return false;
        }
        if (++value_count_ > kMaxValues) {
            set_err("JSON node count limit exceeded");
            return false;
        }
        skip_ws();
        if (p_ >= end_) {
            set_err("Unexpected end of JSON input");
            return false;
        }
        char c = *p_;
        if (c == '{') return parse_object(out, depth + 1);
        if (c == '[') return parse_array(out, depth + 1);
        if (c == '"') {
            out.type = JsonValue::Type::String;
            return parse_string(out.sval);
        }
        if (c == 't') return parse_literal("true",  JsonValue::Type::Bool, true,  out);
        if (c == 'f') return parse_literal("false", JsonValue::Type::Bool, false, out);
        if (c == 'n') return parse_literal("null",  JsonValue::Type::Null, false, out);
        if (c == '-' || (c >= '0' && c <= '9')) return parse_number(out);
        set_err(std::string("Unexpected character in JSON: '") + c + "'");
        return false;
    }

    bool parse_literal(const char* lit, JsonValue::Type t, bool b, JsonValue& out) {
        const size_t n = std::strlen(lit);
        if (static_cast<size_t>(end_ - p_) < n || std::memcmp(p_, lit, n) != 0) {
            set_err(std::string("Invalid literal, expected ") + lit);
            return false;
        }
        p_ += n;
        out.type = t;
        out.bval = b;
        return true;
    }

    static bool decode_hex4(const char* s, uint32_t& out) {
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            char c = s[i];
            v <<= 4;
            if (c >= '0' && c <= '9') v |= static_cast<uint32_t>(c - '0');
            else if (c >= 'a' && c <= 'f') v |= static_cast<uint32_t>(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') v |= static_cast<uint32_t>(c - 'A' + 10);
            else return false;
        }
        out = v;
        return true;
    }

    static void append_utf8(std::string& out, uint32_t cp) {
        if (cp <= 0x7Fu) {
            out.push_back(static_cast<char>(cp));
        } else if (cp <= 0x7FFu) {
            out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else if (cp <= 0xFFFFu) {
            out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else if (cp <= 0x10FFFFu) {
            out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        }
    }

    bool parse_string(std::string& out) {
        if (p_ >= end_ || *p_ != '"') {
            set_err("Expected '\"'");
            return false;
        }
        ++p_;
        out.clear();
        while (p_ < end_) {
            unsigned char c = static_cast<unsigned char>(*p_++);
            if (c == '"') return true;
            if (c < 0x20u) {
                set_err("Unescaped control character in JSON string");
                return false;
            }
            if (c != '\\') {
                out.push_back(static_cast<char>(c));
                continue;
            }
            if (p_ >= end_) {
                set_err("Unterminated escape in JSON string");
                return false;
            }
            char esc = *p_++;
            switch (esc) {
                case '"':  out.push_back('"');  break;
                case '\\': out.push_back('\\'); break;
                case '/':  out.push_back('/');  break;
                case 'b':  out.push_back('\b'); break;
                case 'f':  out.push_back('\f'); break;
                case 'n':  out.push_back('\n'); break;
                case 'r':  out.push_back('\r'); break;
                case 't':  out.push_back('\t'); break;
                case 'u': {
                    if (end_ - p_ < 4) {
                        set_err("Incomplete \\uXXXX escape");
                        return false;
                    }
                    uint32_t cp = 0;
                    if (!decode_hex4(p_, cp)) {
                        set_err("Invalid \\uXXXX hex digits");
                        return false;
                    }
                    p_ += 4;
                    if (cp >= 0xD800u && cp <= 0xDBFFu &&
                        end_ - p_ >= 6 && p_[0] == '\\' && p_[1] == 'u') {
                        uint32_t low = 0;
                        if (decode_hex4(p_ + 2, low) && low >= 0xDC00u && low <= 0xDFFFu) {
                            p_ += 6;
                            cp = 0x10000u + (((cp - 0xD800u) << 10) | (low - 0xDC00u));
                        } else {
                            cp = 0xFFFDu; // replace lone high surrogate (prevents invalid CESU-8)
                        }
                    } else if (cp >= 0xD800u && cp <= 0xDFFFu) {
                        cp = 0xFFFDu; // replace lone surrogate
                    }
                    append_utf8(out, cp);
                    break;
                }
                default:
                    set_err("Invalid escape character in JSON string");
                    return false;
            }
        }
        set_err("Unterminated JSON string");
        return false;
    }

    bool parse_number(JsonValue& out) {
        const char* start = p_;
        bool neg = false;
        if (p_ < end_ && *p_ == '-') {
            neg = true;
            ++p_;
        }
        if (p_ >= end_ || !(*p_ >= '0' && *p_ <= '9')) {
            set_err("Invalid JSON number");
            return false;
        }
        if (*p_ == '0') {
            ++p_;
        } else {
            while (p_ < end_ && (*p_ >= '0' && *p_ <= '9')) ++p_;
        }
        bool is_float = false;
        if (p_ < end_ && *p_ == '.') {
            is_float = true;
            ++p_;
            if (p_ >= end_ || !(*p_ >= '0' && *p_ <= '9')) {
                set_err("Invalid fraction in JSON number");
                return false;
            }
            while (p_ < end_ && (*p_ >= '0' && *p_ <= '9')) ++p_;
        }
        if (p_ < end_ && (*p_ == 'e' || *p_ == 'E')) {
            is_float = true;
            ++p_;
            if (p_ < end_ && (*p_ == '+' || *p_ == '-')) ++p_;
            if (p_ >= end_ || !(*p_ >= '0' && *p_ <= '9')) {
                set_err("Invalid exponent in JSON number");
                return false;
            }
            while (p_ < end_ && (*p_ >= '0' && *p_ <= '9')) ++p_;
        }

        std::string num_str(start, static_cast<size_t>(p_ - start));
        if (!is_float) {
            errno = 0;
            char* ep = nullptr;
            long long sv = std::strtoll(num_str.c_str(), &ep, 10);
            if (errno == 0 && ep == num_str.c_str() + num_str.size()) {
                out.type = JsonValue::Type::Int;
                out.is_u64_overflow = false;
                out.ival = static_cast<int64_t>(sv);
                return true;
            }
            if (!neg) {
                errno = 0;
                ep = nullptr;
                unsigned long long uv = std::strtoull(num_str.c_str(), &ep, 10);
                if (errno == 0 && ep == num_str.c_str() + num_str.size()) {
                    out.type = JsonValue::Type::Int;
                    out.is_u64_overflow = true;
                    out.ival = static_cast<int64_t>(uv);
                    return true;
                }
            }
        }
        errno = 0;
        char* ep = nullptr;
        double dv = std::strtod(num_str.c_str(), &ep);
        if (ep != num_str.c_str() + num_str.size() || !std::isfinite(dv)) {
            set_err("Out-of-range JSON number");
            return false;
        }
        out.type = JsonValue::Type::Double;
        out.dval = dv;
        return true;
    }

    bool parse_array(JsonValue& out, int depth) {
        ++p_; // skip '['
        out.type = JsonValue::Type::Array;
        out.aval.clear();
        skip_ws();
        if (p_ < end_ && *p_ == ']') {
            ++p_;
            return true;
        }
        while (p_ < end_) {
            JsonValue elem;
            if (!parse_value(elem, depth)) return false;
            out.aval.push_back(std::move(elem));
            skip_ws();
            if (p_ >= end_) {
                set_err("Unterminated JSON array");
                return false;
            }
            if (*p_ == ']') {
                ++p_;
                return true;
            }
            if (*p_ != ',') {
                set_err("Expected ',' or ']' in JSON array");
                return false;
            }
            ++p_;
        }
        set_err("Unterminated JSON array");
        return false;
    }

    bool parse_object(JsonValue& out, int depth) {
        ++p_; // skip '{'
        out.type = JsonValue::Type::Object;
        out.oval.clear();
        out.okeys.clear();
        skip_ws();
        if (p_ < end_ && *p_ == '}') {
            ++p_;
            return true;
        }
        std::string key;
        while (p_ < end_) {
            skip_ws();
            if (p_ >= end_ || *p_ != '"') {
                set_err("Expected object key string");
                return false;
            }
            if (!parse_string(key)) return false;
            skip_ws();
            if (p_ >= end_ || *p_ != ':') {
                set_err("Expected ':' after object key");
                return false;
            }
            ++p_;
            JsonValue val;
            if (!parse_value(val, depth)) return false;
            const bool is_new = (out.oval.find(key) == out.oval.end());
            if (is_new && out.oval.size() >= kMaxObjectKeys) {
                set_err("JSON object key count limit exceeded");
                return false;
            }
            if (is_new) out.okeys.push_back(key);
            out.oval.insert_or_assign(std::move(key), std::move(val));
            skip_ws();
            if (p_ >= end_) {
                set_err("Unterminated JSON object");
                return false;
            }
            if (*p_ == '}') {
                ++p_;
                return true;
            }
            if (*p_ != ',') {
                set_err("Expected ',' or '}' in JSON object");
                return false;
            }
            ++p_;
        }
        set_err("Unterminated JSON object");
        return false;
    }
};

inline bool parse(const char* data, size_t len, JsonValue& out, std::string* err = nullptr) {
    Parser parser(data, len);
    return parser.parse(out, err);
}

inline bool parse_file(const std::string& path, JsonValue& out, std::string* err = nullptr) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        if (err) *err = "Failed to open file: " + path;
        return false;
    }
    const std::streamsize sz = ifs.tellg();
    if (sz < 0) {
        if (err) *err = "Failed to stat file: " + path;
        return false;
    }
    std::string buf(static_cast<size_t>(sz), '\0');
    ifs.seekg(0, std::ios::beg);
    if (sz > 0 && !ifs.read(buf.data(), sz)) {
        if (err) *err = "Failed to read file: " + path;
        return false;
    }
    return parse(buf.data(), buf.size(), out, err);
}

} // namespace sybila::json
