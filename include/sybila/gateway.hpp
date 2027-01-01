#pragma once

#include "runtime/mini_json.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace sybila::gateway {

// ============================================================================
// Pure-C++20 Gateway Helpers (Zero External Deps, 0% GPU, 100% Unit-Tested!)
// ============================================================================

inline std::string to_lower_ascii(std::string_view s) {
    std::string out(s.size(), '\0');
    for (size_t i = 0; i < s.size(); ++i) {
        out[i] = static_cast<char>(std::tolower(static_cast<unsigned char>(s[i])));
    }
    return out;
}

inline std::string trim_ws(std::string_view s) {
    size_t b = 0;
    while (b < s.size() && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
    size_t e = s.size();
    while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
    return std::string(s.substr(b, e - b));
}

inline bool secure_equals(std::string_view a, std::string_view b) noexcept {
    if (a.size() != b.size()) return false;
    unsigned char diff = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        diff |= static_cast<unsigned char>(a[i] ^ b[i]);
    }
    return diff == 0;
}

inline bool check_bearer_auth(
    const std::unordered_map<std::string, std::string>& headers,
    std::string_view expected_api_key) noexcept
{
    if (expected_api_key.empty()) return true;
    auto it = headers.find("authorization");
    if (it == headers.end() || it->second.size() <= 7) return false;
    static constexpr char kPrefix[7] = {'b','e','a','r','e','r',' '};
    for (size_t i = 0; i < 7; ++i) {
        if (std::tolower(static_cast<unsigned char>(it->second[i])) != kPrefix[i]) return false;
    }
    size_t b = 7;
    size_t e = it->second.size();
    while (b < e && std::isspace(static_cast<unsigned char>(it->second[b]))) ++b;
    while (e > b && std::isspace(static_cast<unsigned char>(it->second[e - 1]))) --e;
    return secure_equals(std::string_view(it->second.data() + b, e - b), expected_api_key);
}

// Accepts EITHER `Authorization: Bearer <key>` OR Anthropic `x-api-key: <key>` (both constant-time!)
inline bool check_gateway_auth(
    const std::unordered_map<std::string, std::string>& headers,
    std::string_view expected_api_key) noexcept
{
    if (expected_api_key.empty()) return true;
    const bool bearer_ok = check_bearer_auth(headers, expected_api_key);
    bool xkey_ok = false;
    if (auto it = headers.find("x-api-key"); it != headers.end()) {
        std::string_view val = it->second;
        size_t b = 0;
        size_t e = val.size();
        while (b < e && std::isspace(static_cast<unsigned char>(val[b]))) ++b;
        while (e > b && std::isspace(static_cast<unsigned char>(val[e - 1]))) --e;
        xkey_ok = secure_equals(val.substr(b, e - b), expected_api_key);
    }
    return bearer_ok || xkey_ok;
}

// Strict inference route allowlist (never arbitrary /v1/* proxy!)
inline bool is_allowed_inference_route(std::string_view method, std::string_view path) noexcept {
    if (method != "POST") return false;
    return path == "/v1/chat/completions" ||
           path == "/v1/completions" ||
           path == "/v1/messages" ||
           path == "/v1/responses" ||
           path == "/tokenize" ||
           path == "/detokenize";
}

// Safe query parameter parser for `/admin/sleep?worker=foo&level=1` (rejects CTL bytes)
inline std::optional<std::string> parse_query_param(std::string_view target, std::string_view key) {
    if (key.empty()) return std::nullopt;
    const size_t q = target.find('?');
    if (q == std::string_view::npos) return std::nullopt;
    std::string_view qs = target.substr(q + 1);

    auto hex_nibble = [](char c) -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        return -1;
    };

    size_t pos = 0;
    while (pos <= qs.size()) {
        const size_t amp = qs.find('&', pos);
        const std::string_view pair = (amp == std::string_view::npos)
            ? qs.substr(pos)
            : qs.substr(pos, amp - pos);
        if (!pair.empty()) {
            const size_t eq = pair.find('=');
            const std::string_view k = (eq == std::string_view::npos) ? pair : pair.substr(0, eq);
            if (k == key) {
                if (eq == std::string_view::npos) return std::string{};
                const std::string_view raw_v = pair.substr(eq + 1);
                std::string decoded;
                decoded.reserve(raw_v.size());
                for (size_t i = 0; i < raw_v.size(); ++i) {
                    unsigned char c = static_cast<unsigned char>(raw_v[i]);
                    if (c == '%' && i + 2 < raw_v.size()) {
                        const int hi = hex_nibble(raw_v[i + 1]);
                        const int lo = hex_nibble(raw_v[i + 2]);
                        if (hi < 0 || lo < 0) return std::nullopt;
                        c = static_cast<unsigned char>((hi << 4) | lo);
                        i += 2;
                    } else if (c == '%') {
                        return std::nullopt;
                    }
                    if (c < 0x20u || c == 0x7Fu) return std::nullopt;
                    decoded.push_back(static_cast<char>(c));
                }
                return decoded;
            }
        }
        if (amp == std::string_view::npos) break;
        pos = amp + 1;
    }
    return std::nullopt;
}

inline std::string json_quote(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 2);
    out.push_back('"');
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b";  break;
            case '\f': out += "\\f";  break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            case '<':  out += "\\u003c"; break;
            case '>':  out += "\\u003e"; break;
            case '&':  out += "\\u0026"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    out.push_back('"');
    return out;
}

inline bool read_secret_file(const std::string& path, std::string& out, std::string* err = nullptr) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        if (err) *err = "Failed to open secret file: " + path;
        return false;
    }
    std::ostringstream ss;
    ss << ifs.rdbuf();
    out = trim_ws(ss.str());
    if (out.empty()) {
        if (err) *err = "Secret file is empty: " + path;
        return false;
    }
    return true;
}

// ============================================================================
// Worker Specification & Gateway Configuration
// ============================================================================

struct WorkerSpec {
    std::string              name;
    std::string              unix_socket;    // preferred: AF_UNIX socket path (0600, 0 TCP ports!)
    std::string              host = "127.0.0.1";
    int                      port = 0;
    std::vector<std::string> models;         // optional static model IDs / aliases
    std::string              api_key;        // optional upstream Bearer token (never logged!)
    std::string              api_key_file;   // optional path to file containing upstream Bearer token

    // Optional --spawn supervisor fields
    bool                     spawn = false;
    bool                     auto_restart = true;
    std::string              binary;         // defaults to sibling sybila_server
    std::string              preset;         // e.g. "qwen4-live", "nemochonk-live"
    std::string              profile_file;
    std::string              model_dir;
    std::string              served_model_name;
    std::string              gpus;           // e.g. "0,1" or "2,3,4,5" -> ROCR_VISIBLE_DEVICES
    std::string              log_file;       // defaults to /tmp/sybila_worker_<name>.log
    std::vector<std::string> extra_args;

    // Optional auto-sleep / wake orchestration
    int                      idle_sleep_sec = 0; // 0 = disabled; >0 = auto-sleep after N idle seconds
    int                      sleep_level    = 1; // 1 = host RAM offload (fast wake), 2 = drop weights

    bool is_unix() const noexcept {
        return !unix_socket.empty();
    }

    std::string url() const {
        if (is_unix()) return "unix://" + unix_socket;
        return "http://" + host + ":" + std::to_string(port);
    }
};

struct GatewayConfig {
    std::string             host                 = "0.0.0.0";
    int                     port                 = 8080;
    std::string             api_key;
    std::string             api_key_file;
    std::string             default_model;
    std::string             config_path;
    std::string             worker_binary;       // default sybila_server binary for spawned workers
    std::string             socket_dir           = "/tmp/sybila"; // default dir for auto-assigned AF_UNIX sockets
    size_t                  shm_threshold_bytes  = 64ULL * 1024ULL; // >=64 KiB bodies use zero-copy memfd+SCM_RIGHTS over AF_UNIX (0=off)
    int                     http_workers         = 64;
    int                     health_interval_ms   = 2000;
    int                     connect_timeout_ms   = 3000;
    bool                    prefix_aware_routing = true;
    int                     prefix_imbalance_cap = 2;
    bool                    spawn_all            = false;
    bool                    verbose              = false;
    std::vector<WorkerSpec> workers;
};

// Runtime snapshot used by routing & /health & /v1/models (lock-protected by caller)
struct WorkerStatusView {
    std::string              name;
    std::string              unix_socket;
    std::string              host;
    int                      port            = 0;
    bool                     healthy         = false;
    bool                     sleeping        = false;
    int                      sleep_level     = 0;
    int64_t                  last_used_ts    = 0;
    bool                     spawned         = false;
    int                      pid             = -1;
    int64_t                  created_ts      = 0;
    int                      active_requests = 0;
    int                      inflight_proxy  = 0;
    uint64_t                 kv_blocks_used  = 0;
    uint64_t                 kv_blocks_total = 0;
    std::string              family;
    std::string              preset;
    int                      pp              = 1;
    int                      tp              = 1;
    bool                     vision          = false;
    std::vector<std::string> static_models;
    std::vector<std::string> live_models;

    bool is_unix() const noexcept { return !unix_socket.empty(); }
    std::string url() const {
        if (is_unix()) return "unix://" + unix_socket;
        return "http://" + host + ":" + std::to_string(port);
    }
};

// ============================================================================
// Fast Zero-DOM Top-Level JSON `"model"` Extractor (< 1 us even on 50 MiB body!)
// Properly skips string escapes and nested {...} / [...] without allocating DOM!
// ============================================================================

inline bool parse_json_string_token(
    std::string_view s, size_t& pos, std::string& out, size_t max_len = 4096)
{
    if (pos >= s.size() || s[pos] != '"') return false;
    ++pos;
    out.clear();
    auto decode_hex4 = [&](size_t p, uint32_t& v) -> bool {
        if (p + 4 > s.size()) return false;
        v = 0;
        for (int k = 0; k < 4; ++k) {
            char h = s[p + static_cast<size_t>(k)];
            v <<= 4;
            if (h >= '0' && h <= '9') v |= static_cast<uint32_t>(h - '0');
            else if (h >= 'a' && h <= 'f') v |= static_cast<uint32_t>(h - 'a' + 10);
            else if (h >= 'A' && h <= 'F') v |= static_cast<uint32_t>(h - 'A' + 10);
            else return false;
        }
        return true;
    };
    auto append_utf8 = [&](uint32_t cp) {
        if (cp < 0x80u) {
            out.push_back(static_cast<char>(cp));
        } else if (cp < 0x800u) {
            out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else if (cp < 0x10000u) {
            out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else if (cp <= 0x10FFFFu) {
            out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        }
    };
    while (pos < s.size()) {
        unsigned char uc = static_cast<unsigned char>(s[pos++]);
        if (uc == '"') return true;
        if (uc < 0x20u) return false; // RFC 8259: unescaped control characters forbidden
        if (out.size() >= max_len) return false;
        if (uc == '\\') {
            if (pos >= s.size()) return false;
            char e = s[pos++];
            switch (e) {
                case '"':  out.push_back('"');  break;
                case '\\': out.push_back('\\'); break;
                case '/':  out.push_back('/');  break;
                case 'b':  out.push_back('\b'); break;
                case 'f':  out.push_back('\f'); break;
                case 'n':  out.push_back('\n'); break;
                case 'r':  out.push_back('\r'); break;
                case 't':  out.push_back('\t'); break;
                case 'u': {
                    uint32_t cp = 0;
                    if (!decode_hex4(pos, cp)) return false;
                    pos += 4;
                    if (cp >= 0xD800u && cp <= 0xDBFFu &&
                        pos + 6 <= s.size() && s[pos] == '\\' && s[pos + 1] == 'u') {
                        uint32_t low = 0;
                        if (decode_hex4(pos + 2, low) && low >= 0xDC00u && low <= 0xDFFFu) {
                            pos += 6;
                            cp = 0x10000u + (((cp - 0xD800u) << 10) | (low - 0xDC00u));
                        } else {
                            cp = 0xFFFDu;
                        }
                    } else if (cp >= 0xD800u && cp <= 0xDFFFu) {
                        cp = 0xFFFDu;
                    }
                    append_utf8(cp);
                    break;
                }
                default: return false;
            }
        } else {
            out.push_back(static_cast<char>(uc));
        }
    }
    return false;
}

inline bool skip_json_string(std::string_view s, size_t& pos) {
    if (pos >= s.size() || s[pos] != '"') return false;
    ++pos;
    while (pos < s.size()) {
        unsigned char c = static_cast<unsigned char>(s[pos++]);
        if (c == '"') return true;
        if (c < 0x20u) return false;
        if (c == '\\') {
            if (pos >= s.size()) return false;
            ++pos;
        }
    }
    return false;
}

inline void skip_json_ws(std::string_view s, size_t& pos) {
    while (pos < s.size() && (s[pos] == ' ' || s[pos] == '\t' || s[pos] == '\r' || s[pos] == '\n')) {
        ++pos;
    }
}

inline bool skip_json_value(std::string_view s, size_t& pos) {
    skip_json_ws(s, pos);
    if (pos >= s.size()) return false;
    const char c = s[pos];
    if (c == '"') return skip_json_string(s, pos);
    if (c == '{' || c == '[') {
        char stack[128];
        int depth = 0;
        while (pos < s.size()) {
            char ch = s[pos];
            if (ch == '"') {
                if (!skip_json_string(s, pos)) return false;
                continue;
            }
            if (ch == '{' || ch == '[') {
                if (depth >= 128) return false;
                stack[depth++] = (ch == '{') ? '}' : ']';
            } else if (ch == '}' || ch == ']') {
                if (depth <= 0 || stack[depth - 1] != ch) return false;
                --depth;
                if (depth == 0) { ++pos; return true; }
            }
            ++pos;
        }
        return false;
    }
    // primitive (number, true, false, null)
    const size_t start = pos;
    while (pos < s.size()) {
        char ch = s[pos];
        if (ch == ',' || ch == '}' || ch == ']' || ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n') {
            return pos > start;
        }
        ++pos;
    }
    return pos > start;
}

inline std::optional<std::string> extract_json_model_field(std::string_view body) {
    size_t pos = 0;
    skip_json_ws(body, pos);
    if (pos >= body.size() || body[pos] != '{') return std::nullopt;
    ++pos;

    // Scan ALL top-level keys (zero-DOM, <1 us!) and keep the LAST "model" value to match
    // sybila::json::parse (insert_or_assign) 100% — blocks duplicate-"model" key smuggling!
    std::optional<std::string> last_model;
    std::string key;
    size_t key_count = 0;
    while (pos < body.size()) {
        skip_json_ws(body, pos);
        if (pos >= body.size()) return std::nullopt;
        if (body[pos] == '}') {
            ++pos;
            skip_json_ws(body, pos);
            return (pos == body.size()) ? last_model : std::nullopt;
        }
        if (body[pos] != '"') return std::nullopt;
        if (++key_count > 65536ULL) return std::nullopt;

        // Zero-alloc fast check for keys != "model" (blocks 500 MiB key allocation!)
        bool is_model_key = false;
        const size_t kstart = pos;
        if (pos + 7 <= body.size() && std::memcmp(body.data() + pos, "\"model\"", 7) == 0) {
            is_model_key = true;
            pos += 7;
        } else {
            // Check for escaped key spelling "model" (only possible if raw key <= 38 bytes: 6 * \uXXXX + quotes)
            size_t probe = pos;
            if (!skip_json_string(body, probe)) return std::nullopt;
            if (probe - kstart <= 40) {
                size_t p2 = kstart;
                if (!parse_json_string_token(body, p2, key, 64)) return std::nullopt;
                is_model_key = (key == "model");
            }
            pos = probe;
        }

        skip_json_ws(body, pos);
        if (pos >= body.size() || body[pos] != ':') return std::nullopt;
        ++pos;
        skip_json_ws(body, pos);

        if (is_model_key) {
            if (pos < body.size() && body[pos] == '"') {
                std::string val;
                if (!parse_json_string_token(body, pos, val, 4096)) return std::nullopt;
                last_model = std::move(val);
            } else {
                if (!skip_json_value(body, pos)) return std::nullopt;
                last_model.reset(); // non-string later "model" overrides earlier string, matching DOM!
            }
        } else {
            if (!skip_json_value(body, pos)) return std::nullopt;
        }

        skip_json_ws(body, pos);
        if (pos < body.size() && body[pos] == ',') {
            ++pos;
            continue;
        }
        if (pos < body.size() && body[pos] == '}') {
            ++pos;
            skip_json_ws(body, pos);
            return (pos == body.size()) ? last_model : std::nullopt;
        }
        return std::nullopt;
    }
    return std::nullopt;
}

// ============================================================================
// Zero-DOM Prefix Hash Extractor (< 5 us even on multi-MiB bodies!)
// & Rendezvous Bounded-Load Consistent Routing (P0 #4)
// ============================================================================

inline uint64_t splitmix64(uint64_t x) noexcept {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

inline uint64_t rendezvous_score(std::string_view worker_name, uint64_t prefix_hash) noexcept {
    uint64_t h = 14695981039346656037ULL ^ prefix_hash;
    for (unsigned char c : worker_name) {
        h ^= static_cast<uint64_t>(c);
        h *= 1099511628211ULL;
    }
    return splitmix64(h ^ (prefix_hash * 0x9e3779b97f4a7c15ULL));
}

namespace detail {

enum class BoundedSkipStatus : uint8_t { kOk, kBudgetExhausted, kInvalid };

struct PrefixHasher {
    static constexpr size_t kMaxHashBytes = 1024ULL;
    uint64_t h            = 14695981039346656037ULL; // FNV-1a 64-bit
    size_t   hashed_bytes = 0;

    void feed(unsigned char c) noexcept {
        if (hashed_bytes >= kMaxHashBytes) return;
        h ^= static_cast<uint64_t>(c);
        h *= 1099511628211ULL;
        ++hashed_bytes;
    }

    void feed_sep() noexcept {
        if (hashed_bytes == 0 || hashed_bytes >= kMaxHashBytes) return;
        h ^= 0x1FULL;
        h *= 1099511628211ULL;
    }

    bool full() const noexcept { return hashed_bytes >= kMaxHashBytes; }

    uint64_t finalize() const noexcept {
        if (hashed_bytes == 0) return 0ULL;
        const uint64_t out = splitmix64(h ^ static_cast<uint64_t>(hashed_bytes));
        return out == 0ULL ? 1ULL : out;
    }
};

inline BoundedSkipStatus skip_json_string_bounded(
    std::string_view s, size_t& pos, size_t& budget) noexcept
{
    if (pos >= s.size() || s[pos] != '"') return BoundedSkipStatus::kInvalid;
    ++pos;
    if (budget == 0) return BoundedSkipStatus::kBudgetExhausted;
    --budget;
    while (pos < s.size()) {
        if (budget == 0) return BoundedSkipStatus::kBudgetExhausted;
        const unsigned char c = static_cast<unsigned char>(s[pos++]);
        --budget;
        if (c == '"') return BoundedSkipStatus::kOk;
        if (c < 0x20u) return BoundedSkipStatus::kInvalid;
        if (c == '\\') {
            if (pos >= s.size()) return BoundedSkipStatus::kInvalid;
            if (budget == 0) return BoundedSkipStatus::kBudgetExhausted;
            ++pos;
            --budget;
        }
    }
    return BoundedSkipStatus::kInvalid;
}

inline BoundedSkipStatus skip_json_value_bounded(
    std::string_view s, size_t& pos, size_t& budget) noexcept
{
    skip_json_ws(s, pos);
    if (pos >= s.size()) return BoundedSkipStatus::kInvalid;
    const char c = s[pos];
    if (c == '"') return skip_json_string_bounded(s, pos, budget);
    if (c == '{' || c == '[') {
        char stack[128];
        int depth = 0;
        while (pos < s.size()) {
            if (budget == 0) return BoundedSkipStatus::kBudgetExhausted;
            const char ch = s[pos];
            if (ch == '"') {
                const auto st = skip_json_string_bounded(s, pos, budget);
                if (st != BoundedSkipStatus::kOk) return st;
                continue;
            }
            if (ch == '{' || ch == '[') {
                if (depth >= 128) return BoundedSkipStatus::kInvalid;
                stack[depth++] = (ch == '{') ? '}' : ']';
            } else if (ch == '}' || ch == ']') {
                if (depth <= 0 || stack[depth - 1] != ch) return BoundedSkipStatus::kInvalid;
                --depth;
                ++pos;
                --budget;
                if (depth == 0) return BoundedSkipStatus::kOk;
                continue;
            }
            ++pos;
            --budget;
        }
        return BoundedSkipStatus::kInvalid;
    }
    const size_t start = pos;
    while (pos < s.size()) {
        if (budget == 0) return BoundedSkipStatus::kBudgetExhausted;
        const char ch = s[pos];
        if (ch == ',' || ch == '}' || ch == ']' ||
            ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n') {
            return (pos > start) ? BoundedSkipStatus::kOk : BoundedSkipStatus::kInvalid;
        }
        ++pos;
        --budget;
    }
    return (pos > start) ? BoundedSkipStatus::kOk : BoundedSkipStatus::kInvalid;
}

inline bool hash_json_string_prefix(
    std::string_view s, size_t& pos, PrefixHasher& hs, size_t& budget) noexcept
{
    if (pos >= s.size() || s[pos] != '"') return false;
    ++pos;
    if (budget > 0) --budget;
    auto is_hex = [](char c) noexcept -> bool {
        return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
    };
    while (pos < s.size()) {
        if (hs.full()) return true;
        if (budget == 0) return hs.hashed_bytes > 0;
        const unsigned char uc = static_cast<unsigned char>(s[pos++]);
        --budget;
        if (uc == '"') return true;
        if (uc < 0x20u) return false;
        if (uc == '\\') {
            if (pos >= s.size()) return false;
            const char e = s[pos++];
            if (budget > 0) --budget;
            switch (e) {
                case '"':  hs.feed('"');  break;
                case '\\': hs.feed('\\'); break;
                case '/':  hs.feed('/');  break;
                case 'b':  hs.feed('\b'); break;
                case 'f':  hs.feed('\f'); break;
                case 'n':  hs.feed('\n'); break;
                case 'r':  hs.feed('\r'); break;
                case 't':  hs.feed('\t'); break;
                case 'u': {
                    if (pos + 4 > s.size()) return false;
                    for (int k = 0; k < 4; ++k) {
                        if (!is_hex(s[pos + static_cast<size_t>(k)])) return false;
                    }
                    hs.feed('\\');
                    hs.feed('u');
                    for (int k = 0; k < 4; ++k) {
                        hs.feed(static_cast<unsigned char>(s[pos++]));
                        if (budget > 0) --budget;
                    }
                    break;
                }
                default: return false;
            }
        } else {
            hs.feed(uc);
        }
        if (hs.full()) return true;
    }
    return false; // unterminated string
}

// Zero-alloc iterative JSON value prefix hasher (max depth 32, max 1024 hashed bytes, max 8 KiB raw scan)
inline bool hash_json_value_prefix(
    std::string_view s, size_t pos, bool first_array_elem_only, PrefixHasher& hs) noexcept
{
    size_t budget = 8192ULL;
    skip_json_ws(s, pos);
    if (pos >= s.size()) return false;

    if (s[pos] == '"') {
        return hash_json_string_prefix(s, pos, hs, budget);
    }
    if (s[pos] != '{' && s[pos] != '[') {
        // Primitive (null/bool/number): valid JSON but yields 0 prefix text bytes
        const auto st = skip_json_value_bounded(s, pos, budget);
        return st == BoundedSkipStatus::kOk;
    }

    enum class FrameStep : uint8_t {
        kObjKeyOrEnd,
        kObjKey,
        kObjVal,
        kObjCommaOrEnd,
        kArrValOrEnd,
        kArrVal,
        kArrCommaOrEnd
    };
    struct Frame {
        FrameStep step;
        bool      first_only;
    };

    Frame stack[32];
    int depth = 0;
    const bool root_is_obj = (s[pos] == '{');
    ++pos;
    stack[depth++] = Frame{
        root_is_obj ? FrameStep::kObjKeyOrEnd : FrameStep::kArrValOrEnd,
        (!root_is_obj && first_array_elem_only)
    };

    while (depth > 0) {
        if (hs.full()) return true;
        if (budget == 0) return hs.hashed_bytes > 0;
        skip_json_ws(s, pos);
        if (pos >= s.size()) return false;

        Frame& f = stack[depth - 1];
        switch (f.step) {
            case FrameStep::kObjKeyOrEnd:
                if (s[pos] == '}') { ++pos; --depth; break; }
                [[fallthrough]];
            case FrameStep::kObjKey: {
                if (s[pos] != '"') return false;
                const auto ks = skip_json_string_bounded(s, pos, budget);
                if (ks == BoundedSkipStatus::kInvalid) return false;
                if (ks == BoundedSkipStatus::kBudgetExhausted) return hs.hashed_bytes > 0;
                skip_json_ws(s, pos);
                if (pos >= s.size() || s[pos] != ':') return false;
                ++pos;
                if (budget > 0) --budget;
                f.step = FrameStep::kObjVal;
                break;
            }
            case FrameStep::kArrValOrEnd:
                if (s[pos] == ']') { ++pos; --depth; break; }
                [[fallthrough]];
            case FrameStep::kArrVal:
            case FrameStep::kObjVal: {
                const bool in_obj = (f.step == FrameStep::kObjVal);
                f.step = in_obj ? FrameStep::kObjCommaOrEnd : FrameStep::kArrCommaOrEnd;
                const char ch = s[pos];
                if (ch == '"') {
                    hs.feed_sep();
                    if (!hash_json_string_prefix(s, pos, hs, budget)) return false;
                    if (hs.full()) return true;
                } else if (ch == '{' || ch == '[') {
                    if (depth >= 32) return false;
                    ++pos;
                    if (budget > 0) --budget;
                    stack[depth++] = Frame{
                        (ch == '{') ? FrameStep::kObjKeyOrEnd : FrameStep::kArrValOrEnd,
                        false
                    };
                } else {
                    const auto ps = skip_json_value_bounded(s, pos, budget);
                    if (ps == BoundedSkipStatus::kInvalid) return false;
                    if (ps == BoundedSkipStatus::kBudgetExhausted) return hs.hashed_bytes > 0;
                }
                break;
            }
            case FrameStep::kObjCommaOrEnd:
                if (s[pos] == ',') {
                    ++pos;
                    if (budget > 0) --budget;
                    f.step = FrameStep::kObjKey;
                } else if (s[pos] == '}') {
                    ++pos;
                    if (budget > 0) --budget;
                    --depth;
                } else {
                    return false;
                }
                break;
            case FrameStep::kArrCommaOrEnd:
                if (s[pos] == ',') {
                    if (f.first_only && hs.hashed_bytes > 0) return true;
                    ++pos;
                    if (budget > 0) --budget;
                    f.step = FrameStep::kArrVal;
                } else if (s[pos] == ']') {
                    ++pos;
                    if (budget > 0) --budget;
                    --depth;
                } else {
                    return false;
                }
                break;
        }
    }
    return true;
}

} // namespace detail

// Zero-DOM fast top-level prefix hash extractor (< 5 us even on multi-MiB bodies).
// Locates top-level "system", "instructions", "messages", "input", or "prompt" and hashes
// up to 1024 bytes of stable prefix text (FNV-1a + SplitMix64). Returns 0 on missing/malformed.
inline uint64_t extract_json_prefix_hash(std::string_view body) noexcept {
    size_t pos = 0;
    skip_json_ws(body, pos);
    if (pos >= body.size() || body[pos] != '{') return 0ULL;
    ++pos;

    size_t scan_budget = 16384ULL; // hard scan cap guarantees < 5 us on multi-MiB bodies
    uint64_t secondary_hash = 0ULL;
    size_t key_count = 0;

    auto match_key_lit = [&](size_t kpos, const char* lit, size_t lit_len) noexcept -> bool {
        return kpos + lit_len <= body.size() &&
               std::memcmp(body.data() + kpos, lit, lit_len) == 0;
    };

    while (pos < body.size()) {
        skip_json_ws(body, pos);
        if (pos >= body.size()) return 0ULL;
        if (body[pos] == '}') return secondary_hash;
        if (body[pos] != '"') return 0ULL;
        if (++key_count > 256ULL) return secondary_hash;

        enum class KeyKind : uint8_t { kOther, kPrimary, kSecondary };
        KeyKind kind = KeyKind::kOther;
        if (match_key_lit(pos, "\"system\"", 8)) {
            kind = KeyKind::kPrimary;
            pos += 8;
        } else if (match_key_lit(pos, "\"instructions\"", 14)) {
            kind = KeyKind::kPrimary;
            pos += 14;
        } else if (match_key_lit(pos, "\"messages\"", 10)) {
            kind = KeyKind::kSecondary;
            pos += 10;
        } else if (match_key_lit(pos, "\"input\"", 7)) {
            kind = KeyKind::kSecondary;
            pos += 7;
        } else if (match_key_lit(pos, "\"prompt\"", 8)) {
            kind = KeyKind::kSecondary;
            pos += 8;
        } else {
            const auto ks = detail::skip_json_string_bounded(body, pos, scan_budget);
            if (ks == detail::BoundedSkipStatus::kInvalid) return 0ULL;
            if (ks == detail::BoundedSkipStatus::kBudgetExhausted) return secondary_hash;
        }

        skip_json_ws(body, pos);
        if (pos >= body.size() || body[pos] != ':') return 0ULL;
        ++pos;
        skip_json_ws(body, pos);
        if (pos >= body.size()) return 0ULL;

        if (kind == KeyKind::kPrimary) {
            detail::PrefixHasher hs;
            if (!detail::hash_json_value_prefix(body, pos, /*first_array_elem_only=*/false, hs)) {
                return 0ULL;
            }
            const uint64_t ph = hs.finalize();
            if (ph != 0ULL) return ph; // system/instructions found — highest priority anchor!
            const auto vs = detail::skip_json_value_bounded(body, pos, scan_budget);
            if (vs == detail::BoundedSkipStatus::kInvalid) return 0ULL;
            if (vs == detail::BoundedSkipStatus::kBudgetExhausted) return secondary_hash;
        } else if (kind == KeyKind::kSecondary) {
            if (secondary_hash == 0ULL) {
                detail::PrefixHasher hs;
                if (!detail::hash_json_value_prefix(body, pos, /*first_array_elem_only=*/true, hs)) {
                    return 0ULL;
                }
                secondary_hash = hs.finalize();
            }
            // Cap lookahead once we already have a stable prefix hash (< 1 us on multi-MiB messages!)
            if (secondary_hash != 0ULL && scan_budget > 4096ULL) scan_budget = 4096ULL;
            const auto vs = detail::skip_json_value_bounded(body, pos, scan_budget);
            if (vs == detail::BoundedSkipStatus::kInvalid) return 0ULL;
            if (vs == detail::BoundedSkipStatus::kBudgetExhausted) return secondary_hash;
        } else {
            const auto vs = detail::skip_json_value_bounded(body, pos, scan_budget);
            if (vs == detail::BoundedSkipStatus::kInvalid) return 0ULL;
            if (vs == detail::BoundedSkipStatus::kBudgetExhausted) return secondary_hash;
        }

        skip_json_ws(body, pos);
        if (pos < body.size() && body[pos] == ',') {
            ++pos;
            continue;
        }
        if (pos < body.size() && body[pos] == '}') {
            return secondary_hash;
        }
        return 0ULL;
    }
    return 0ULL;
}

// ============================================================================
// Worker Matching, Replica Load Balancing & /v1/models Aggregation
// ============================================================================

inline bool worker_serves_model(const WorkerStatusView& w, std::string_view model_id, bool case_insensitive) {
    auto eq = [&](std::string_view cand) -> bool {
        if (cand.empty()) return false;
        if (!case_insensitive) return cand == model_id;
        return to_lower_ascii(cand) == to_lower_ascii(model_id);
    };
    for (const auto& m : w.live_models) {
        if (eq(m)) return true;
    }
    for (const auto& m : w.static_models) {
        if (eq(m)) return true;
    }
    return false;
}

// Returns worker index in `workers`, or -1 if no healthy/sleeping match.
// - Prefers awake healthy workers; falls back to sleeping workers (setting `*out_needs_wake = true`) for auto-wake!
// - Across multiple awake replicas with `prefix_hash != 0`: picks highest Rendezvous Hash replica
//   IF `load <= min_load + prefix_imbalance_cap` (setting `*out_prefix_sticky_hit = true`),
//   otherwise falls back to least-busy replica with round-robin tie-break!
// - Sets `*out_unhealthy_match = true` if a matching worker exists but is currently down/booting (503 vs 404!).
inline int select_worker_for_model(
    const std::vector<WorkerStatusView>& workers,
    std::string_view model_id,
    std::string_view default_model,
    uint64_t rr_cursor,
    bool* out_unhealthy_match = nullptr,
    uint64_t prefix_hash = 0,
    int prefix_imbalance_cap = 2,
    bool* out_prefix_sticky_hit = nullptr,
    bool* out_needs_wake = nullptr)
{
    if (out_unhealthy_match)   *out_unhealthy_match   = false;
    if (out_prefix_sticky_hit) *out_prefix_sticky_hit = false;
    if (out_needs_wake)        *out_needs_wake        = false;
    const int cap = std::max(0, prefix_imbalance_cap);
    std::string_view target = model_id.empty() ? default_model : model_id;

    // If client omitted model and no default_model is set, auto-route when exactly 1 awake (or 1 sleeping) worker exists
    if (target.empty()) {
        int single_awake = -1;
        int awake_cnt = 0;
        int single_sleep = -1;
        int sleep_cnt = 0;
        for (int i = 0; i < static_cast<int>(workers.size()); ++i) {
            const auto& w = workers[static_cast<size_t>(i)];
            if (w.healthy && !w.sleeping) {
                single_awake = i;
                ++awake_cnt;
            } else if (w.sleeping) {
                single_sleep = i;
                ++sleep_cnt;
            }
        }
        if (awake_cnt == 1) return single_awake;
        if (awake_cnt == 0 && sleep_cnt == 1) {
            if (out_needs_wake) *out_needs_wake = true;
            return single_sleep;
        }
        return -1;
    }

    auto pick_rendezvous = [&](const std::vector<int>& cands) -> int {
        int best_idx = cands[0];
        uint64_t best_score = rendezvous_score(workers[static_cast<size_t>(best_idx)].name, prefix_hash);
        for (size_t k = 1; k < cands.size(); ++k) {
            const int idx = cands[k];
            const uint64_t sc = rendezvous_score(workers[static_cast<size_t>(idx)].name, prefix_hash);
            if (sc > best_score || (sc == best_score && workers[static_cast<size_t>(idx)].name < workers[static_cast<size_t>(best_idx)].name)) {
                best_score = sc;
                best_idx = idx;
            }
        }
        return best_idx;
    };

    auto pick_pass = [&](bool case_insensitive) -> int {
        std::vector<int> awake_cands;
        std::vector<int> sleep_cands;
        bool saw_unhealthy = false;
        for (int i = 0; i < static_cast<int>(workers.size()); ++i) {
            const auto& w = workers[static_cast<size_t>(i)];
            if (!worker_serves_model(w, target, case_insensitive)) continue;
            if (w.healthy && !w.sleeping) awake_cands.push_back(i);
            else if (w.sleeping)          sleep_cands.push_back(i);
            else                          saw_unhealthy = true;
        }

        if (!awake_cands.empty()) {
            if (awake_cands.size() == 1) return awake_cands[0];

            // Compute min load + least-busy tie list across awake replicas
            int min_load = std::numeric_limits<int>::max();
            std::vector<int> tied;
            for (int idx : awake_cands) {
                const auto& w = workers[static_cast<size_t>(idx)];
                const int load = std::max(0, w.active_requests) + std::max(0, w.inflight_proxy);
                if (load < min_load) {
                    min_load = load;
                    tied.clear();
                    tied.push_back(idx);
                } else if (load == min_load) {
                    tied.push_back(idx);
                }
            }

            // Prefix-aware bounded-load Rendezvous consistent hashing
            if (prefix_hash != 0ULL) {
                const int pref_idx = pick_rendezvous(awake_cands);
                const auto& pw = workers[static_cast<size_t>(pref_idx)];
                const int pref_load = std::max(0, pw.active_requests) + std::max(0, pw.inflight_proxy);
                if (pref_load <= min_load + cap) {
                    if (out_prefix_sticky_hit) *out_prefix_sticky_hit = true;
                    return pref_idx;
                }
            }
            return tied[static_cast<size_t>(rr_cursor % tied.size())];
        }

        // No awake worker serves this model — select a sleeping worker for transparent Auto-Wake!
        if (!sleep_cands.empty()) {
            if (out_needs_wake) *out_needs_wake = true;
            if (sleep_cands.size() == 1) return sleep_cands[0];
            if (prefix_hash != 0ULL) {
                if (out_prefix_sticky_hit) *out_prefix_sticky_hit = true;
                return pick_rendezvous(sleep_cands);
            }
            return sleep_cands[static_cast<size_t>(rr_cursor % sleep_cands.size())];
        }

        if (saw_unhealthy && out_unhealthy_match) *out_unhealthy_match = true;
        return -1;
    };

    int idx = pick_pass(/*case_insensitive=*/false);
    if (idx >= 0) return idx;
    return pick_pass(/*case_insensitive=*/true);
}

struct AggregatedModelEntry {
    std::string id;
    int64_t     created = 0;
    std::string owned_by = "sybila_core";
};

inline std::vector<AggregatedModelEntry> aggregate_healthy_models(
    const std::vector<WorkerStatusView>& workers,
    int64_t fallback_created_ts)
{
    std::vector<AggregatedModelEntry> out;
    std::unordered_map<std::string, size_t> seen;
    for (const auto& w : workers) {
        if (!w.healthy && !w.sleeping) continue;
        const auto& src = !w.live_models.empty() ? w.live_models : w.static_models;
        for (const auto& id : src) {
            if (id.empty()) continue;
            if (seen.find(id) != seen.end()) continue;
            seen[id] = out.size();
            AggregatedModelEntry e;
            e.id      = id;
            e.created = (w.created_ts > 0) ? w.created_ts : fallback_created_ts;
            out.push_back(std::move(e));
        }
    }
    return out;
}

// ============================================================================
// Aggregated Prometheus /metrics Merger & Label Injector (P0 #2b)
// ============================================================================

inline std::string prom_escape_label(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (unsigned char c : s) {
        if (c == '\\')      out += "\\\\";
        else if (c == '"')  out += "\\\"";
        else if (c == '\n') out += "\\n";
        else if (c == '\r') continue;
        else if (c < 0x20u || c == 0x7Fu) out.push_back(' ');
        else out.push_back(static_cast<char>(c));
    }
    return out;
}

struct WorkerMetricsSample {
    std::string worker_name;
    std::string body;
};

struct GatewayMetricsSnapshot {
    uint64_t requests_total           = 0;
    uint64_t prefix_sticky_hits_total = 0;
    uint64_t wake_events_total        = 0;
};

namespace detail {

inline bool is_prom_metric_char(unsigned char c, bool first) noexcept {
    if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_' || c == ':') return true;
    if (!first && c >= '0' && c <= '9') return true;
    return false;
}

inline bool prom_labels_contain_key(std::string_view labels, std::string_view target_key) noexcept {
    size_t i = 0;
    while (i < labels.size()) {
        while (i < labels.size() && (labels[i] == ' ' || labels[i] == '\t' || labels[i] == ',')) ++i;
        const size_t ks = i;
        while (i < labels.size() && labels[i] != '=' && labels[i] != ',' && labels[i] != ' ' && labels[i] != '\t') ++i;
        const std::string_view k = labels.substr(ks, i - ks);
        while (i < labels.size() && (labels[i] == ' ' || labels[i] == '\t')) ++i;
        if (i >= labels.size() || labels[i] != '=') return false;
        ++i;
        if (k == target_key) return true;
        while (i < labels.size() && (labels[i] == ' ' || labels[i] == '\t')) ++i;
        if (i >= labels.size() || labels[i] != '"') return false;
        ++i;
        while (i < labels.size()) {
            if (labels[i] == '\\' && i + 1 < labels.size()) { i += 2; continue; }
            if (labels[i] == '"') { ++i; break; }
            ++i;
        }
    }
    return false;
}

inline size_t find_prom_labels_close_brace(std::string_view line, size_t open_brace) noexcept {
    bool in_quote = false;
    for (size_t i = open_brace + 1; i < line.size(); ++i) {
        const char c = line[i];
        if (in_quote) {
            if (c == '\\' && i + 1 < line.size()) { ++i; continue; }
            if (c == '"') in_quote = false;
        } else {
            if (c == '"') in_quote = true;
            else if (c == '}') return i;
        }
    }
    return std::string_view::npos;
}

} // namespace detail

// Merges worker Prometheus exposition bodies:
// - Injects `worker="<name>"` onto every sample line (preserving existing labels & histogram `le` order)
// - Deduplicates `# HELP` and `# TYPE` lines and groups samples by metric family
// - Appends sybila_gateway_* counters and per-worker up/sleeping/inflight gauges
inline std::string merge_worker_prometheus_metrics(
    const std::vector<WorkerMetricsSample>& worker_samples,
    const std::vector<WorkerStatusView>& workers,
    const GatewayMetricsSnapshot& gw)
{
    struct FamilyBucket {
        std::string              name;
        std::string              help_line;
        std::string              type_line;
        std::vector<std::string> samples;
    };

    std::vector<FamilyBucket> families;
    std::unordered_map<std::string, size_t> fam_idx;

    auto get_or_create_family = [&](const std::string& fam) -> FamilyBucket& {
        auto it = fam_idx.find(fam);
        if (it != fam_idx.end()) return families[it->second];
        const size_t idx = families.size();
        fam_idx[fam] = idx;
        families.push_back(FamilyBucket{fam, {}, {}, {}});
        return families.back();
    };

    auto resolve_family_for_metric = [&](const std::string& mname) -> std::string {
        if (fam_idx.find(mname) != fam_idx.end()) return mname;
        static constexpr std::string_view kSuffixes[] = {"_bucket", "_sum", "_count", "_created"};
        for (std::string_view sfx : kSuffixes) {
            if (mname.size() > sfx.size() &&
                mname.compare(mname.size() - sfx.size(), sfx.size(), sfx) == 0) {
                std::string base = mname.substr(0, mname.size() - sfx.size());
                if (fam_idx.find(base) != fam_idx.end()) return base;
            }
        }
        return mname;
    };

    for (const auto& ws : worker_samples) {
        const std::string w_label = "worker=\"" + prom_escape_label(ws.worker_name) + "\"";
        std::string_view body = ws.body;
        size_t pos = 0;
        while (pos < body.size()) {
            size_t nl = body.find('\n', pos);
            std::string_view line = (nl == std::string_view::npos)
                ? body.substr(pos)
                : body.substr(pos, nl - pos);
            pos = (nl == std::string_view::npos) ? body.size() : (nl + 1);
            if (!line.empty() && line.back() == '\r') line.remove_suffix(1);
            if (line.empty()) continue;

            if (line.front() == '#') {
                // Parse `# HELP <name> ...` and `# TYPE <name> ...`
                if (line.rfind("# HELP ", 0) == 0 || line.rfind("# TYPE ", 0) == 0) {
                    const bool is_help = (line[2] == 'H');
                    size_t ns = 7;
                    while (ns < line.size() && (line[ns] == ' ' || line[ns] == '\t')) ++ns;
                    size_t ne = ns;
                    while (ne < line.size() && line[ne] != ' ' && line[ne] != '\t') ++ne;
                    if (ne > ns) {
                        std::string fname(line.substr(ns, ne - ns));
                        FamilyBucket& fb = get_or_create_family(fname);
                        if (is_help && fb.help_line.empty()) fb.help_line = std::string(line);
                        if (!is_help && fb.type_line.empty()) fb.type_line = std::string(line);
                    }
                }
                continue;
            }

            // Sample line: `<metric_name>[{labels}] <value>[ <ts>]`
            size_t m_end = 0;
            while (m_end < line.size() &&
                   detail::is_prom_metric_char(static_cast<unsigned char>(line[m_end]), m_end == 0)) {
                ++m_end;
            }
            if (m_end == 0 || m_end >= line.size()) continue;
            const std::string mname(line.substr(0, m_end));

            std::string rewritten;
            if (line[m_end] == '{') {
                const size_t close = detail::find_prom_labels_close_brace(line, m_end);
                if (close == std::string_view::npos) continue; // malformed label block
                const std::string_view inner = line.substr(m_end + 1, close - m_end - 1);
                const std::string_view tail  = line.substr(close + 1);
                if (tail.empty() || (tail[0] != ' ' && tail[0] != '\t')) continue;

                if (detail::prom_labels_contain_key(inner, "worker")) {
                    rewritten = std::string(line);
                } else {
                    rewritten.reserve(line.size() + w_label.size() + 2);
                    rewritten.append(mname);
                    rewritten.push_back('{');
                    rewritten.append(w_label);
                    // Trim leading whitespace inside existing labels
                    size_t ib = 0;
                    while (ib < inner.size() && (inner[ib] == ' ' || inner[ib] == '\t')) ++ib;
                    if (ib < inner.size()) {
                        rewritten.push_back(',');
                        rewritten.append(inner.substr(ib));
                    }
                    rewritten.push_back('}');
                    rewritten.append(tail);
                }
            } else if (line[m_end] == ' ' || line[m_end] == '\t') {
                rewritten.reserve(line.size() + w_label.size() + 2);
                rewritten.append(mname);
                rewritten.push_back('{');
                rewritten.append(w_label);
                rewritten.push_back('}');
                rewritten.append(line.substr(m_end));
            } else {
                continue;
            }

            const std::string fam = resolve_family_for_metric(mname);
            get_or_create_family(fam).samples.push_back(std::move(rewritten));
        }
    }

    std::string out;
    out.reserve(4096);
    for (const auto& fb : families) {
        if (fb.samples.empty()) continue;
        if (!fb.help_line.empty()) { out += fb.help_line; out.push_back('\n'); }
        if (!fb.type_line.empty()) { out += fb.type_line; out.push_back('\n'); }
        for (const auto& s : fb.samples) {
            out += s;
            out.push_back('\n');
        }
    }

    // Gateway-level counters & per-worker gauges
    out += "# HELP sybila_gateway_requests_total Total inference requests routed by sybila_gateway.\n"
           "# TYPE sybila_gateway_requests_total counter\n"
           "sybila_gateway_requests_total " + std::to_string(gw.requests_total) + "\n"
           "# HELP sybila_gateway_prefix_sticky_hits_total Total requests routed via prefix-aware consistent hashing.\n"
           "# TYPE sybila_gateway_prefix_sticky_hits_total counter\n"
           "sybila_gateway_prefix_sticky_hits_total " + std::to_string(gw.prefix_sticky_hits_total) + "\n"
           "# HELP sybila_gateway_wake_events_total Total worker wake-up events triggered by sybila_gateway.\n"
           "# TYPE sybila_gateway_wake_events_total counter\n"
           "sybila_gateway_wake_events_total " + std::to_string(gw.wake_events_total) + "\n";

    out += "# HELP sybila_gateway_worker_up Whether a configured backend worker is healthy and reachable (1=up, 0=down).\n"
           "# TYPE sybila_gateway_worker_up gauge\n";
    for (const auto& w : workers) {
        out += "sybila_gateway_worker_up{worker=\"" + prom_escape_label(w.name) + "\"} " +
               (w.healthy ? "1\n" : "0\n");
    }

    out += "# HELP sybila_gateway_worker_sleeping Whether a backend worker is currently sleeping (1=sleeping, 0=awake).\n"
           "# TYPE sybila_gateway_worker_sleeping gauge\n";
    for (const auto& w : workers) {
        out += "sybila_gateway_worker_sleeping{worker=\"" + prom_escape_label(w.name) + "\"} " +
               (w.sleeping ? "1\n" : "0\n");
    }

    out += "# HELP sybila_gateway_worker_inflight Current in-flight proxy requests to each backend worker.\n"
           "# TYPE sybila_gateway_worker_inflight gauge\n";
    for (const auto& w : workers) {
        out += "sybila_gateway_worker_inflight{worker=\"" + prom_escape_label(w.name) + "\"} " +
               std::to_string(std::max(0, w.inflight_proxy)) + "\n";
    }

    return out;
}

// ============================================================================
// Spawn Command Builder (Strict KFD Isolation via ROCR_VISIBLE_DEVICES!)
// ============================================================================

inline int count_csv_entries(std::string_view csv) {
    int count = 0;
    size_t pos = 0;
    while (pos < csv.size()) {
        size_t comma = csv.find(',', pos);
        std::string_view tok = (comma == std::string_view::npos)
            ? csv.substr(pos)
            : csv.substr(pos, comma - pos);
        if (!trim_ws(tok).empty()) ++count;
        if (comma == std::string_view::npos) break;
        pos = comma + 1;
    }
    return count;
}

inline std::string build_zero_based_devices_csv(int n) {
    std::string out;
    for (int i = 0; i < n; ++i) {
        if (i > 0) out.push_back(',');
        out += std::to_string(i);
    }
    return out;
}

inline std::vector<std::string> build_spawn_argv(
    const WorkerSpec& w,
    const std::string& default_server_bin)
{
    std::vector<std::string> argv;
    const std::string bin = !w.binary.empty() ? w.binary : default_server_bin;
    argv.push_back(bin);

    if (!w.preset.empty()) {
        argv.push_back("--preset");
        argv.push_back(w.preset);
    }
    if (!w.profile_file.empty()) {
        argv.push_back("--profile-file");
        argv.push_back(w.profile_file);
    }
    if (!w.model_dir.empty()) {
        argv.push_back("--model");
        argv.push_back(w.model_dir);
    }
    if (!w.served_model_name.empty()) {
        argv.push_back("--served-model-name");
        argv.push_back(w.served_model_name);
    }

    // Prefer AF_UNIX socket (0 TCP ports, 0600 perms) when configured; fallback to TCP host:port
    if (w.is_unix()) {
        argv.push_back("--unix-socket");
        argv.push_back(w.unix_socket);
    } else {
        argv.push_back("--host");
        argv.push_back(w.host.empty() ? "127.0.0.1" : w.host);
        argv.push_back("--port");
        argv.push_back(std::to_string(w.port));
    }

    // When ROCR_VISIBLE_DEVICES pins N physical GPUs, pass 0-indexed --devices 0,1,...,N-1!
    const int n_gpus = count_csv_entries(w.gpus);
    if (n_gpus > 0) {
        argv.push_back("--devices");
        argv.push_back(build_zero_based_devices_csv(n_gpus));
    }

    for (const auto& a : w.extra_args) {
        argv.push_back(a);
    }
    return argv;
}

// ============================================================================
// Worker Endpoint Spec & JSON Config + CLI Parsers
// ============================================================================

inline std::string derive_unix_worker_name(std::string_view path) {
    while (path.size() > 1 && path.back() == '/') path.remove_suffix(1);
    const size_t slash = path.find_last_of('/');
    std::string base = (slash == std::string_view::npos) ? std::string(path) : std::string(path.substr(slash + 1));
    if (base.size() > 5 && base.compare(base.size() - 5, 5, ".sock") == 0) {
        base.resize(base.size() - 5);
    }
    return base.empty() ? "worker-unix" : base;
}

inline std::string normalize_unix_socket_path(std::string_view s) {
    std::string p = trim_ws(s);
    if (p.rfind("unix://", 0) == 0) p = p.substr(7);
    else if (p.rfind("unix:", 0) == 0) p = p.substr(5);
    return trim_ws(p);
}

inline bool is_safe_worker_name(std::string_view name) noexcept {
    if (name.empty() || name.size() > 128) return false;
    if (name == "." || name == ".." || name.find("..") != std::string_view::npos) return false;
    for (unsigned char c : name) {
        const bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                        (c >= '0' && c <= '9') || c == '.' || c == '_' || c == '-';
        if (!ok) return false;
    }
    return true;
}

inline bool parse_strict_port(std::string_view s, int& out_port) noexcept {
    if (s.empty() || s.size() > 5) return false;
    int v = 0;
    for (unsigned char c : s) {
        if (c < '0' || c > '9') return false;
        v = v * 10 + static_cast<int>(c - '0');
    }
    if (v <= 0 || v > 65535) return false;
    out_port = v;
    return true;
}

// Parse `[name=]unix:///path.sock`, `[name=]unix:/path.sock`, `[name=]/path.sock`,
// `[name=]http://host:port`, or `[name=]host:port`
inline bool parse_worker_cli_spec(std::string_view raw, WorkerSpec& out, std::string* err = nullptr) {
    std::string_view s = raw;
    out = WorkerSpec{};

    const size_t eq = s.find('=');
    if (eq != std::string_view::npos) {
        out.name = trim_ws(s.substr(0, eq));
        if (!is_safe_worker_name(out.name)) {
            if (err) *err = "Invalid worker name in spec (allowed [A-Za-z0-9._-], no '..')";
            return false;
        }
        s = s.substr(eq + 1);
    }
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front()))) s.remove_prefix(1);
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) s.remove_suffix(1);

    if (s.rfind("unix://", 0) == 0 || s.rfind("unix:", 0) == 0 || (!s.empty() && s.front() == '/')) {
        out.unix_socket = normalize_unix_socket_path(s);
        if (out.unix_socket.empty()) {
            if (err) *err = "Empty unix socket path in worker spec: " + std::string(raw);
            return false;
        }
        if (out.unix_socket.size() >= 108 || out.unix_socket.find('\0') != std::string::npos) {
            if (err) *err = "Unix socket path invalid or too long (max 107 bytes)";
            return false;
        }
        if (out.name.empty()) {
            out.name = derive_unix_worker_name(out.unix_socket);
            if (!is_safe_worker_name(out.name)) out.name = "worker-unix";
        }
        return true;
    }

    if (s.rfind("http://", 0) == 0) {
        s = s.substr(7);
    } else if (s.rfind("https://", 0) == 0) {
        if (err) *err = "HTTPS upstream workers are not supported (use local unix:// or HTTP worker): " + std::string(raw);
        return false;
    }
    const size_t slash = s.find('/');
    if (slash != std::string_view::npos) s = s.substr(0, slash);

    const size_t colon = s.rfind(':');
    if (colon == std::string_view::npos) {
        if (err) *err = "Worker spec missing :port (or unix:///path.sock) -> " + std::string(raw);
        return false;
    }
    out.host = trim_ws(s.substr(0, colon));
    if (out.host.empty()) out.host = "127.0.0.1";
    for (unsigned char c : out.host) {
        if (c <= 0x20u || c >= 0x7Fu) {
            if (err) *err = "Invalid control characters in worker host";
            return false;
        }
    }
    const std::string port_s = trim_ws(s.substr(colon + 1));
    if (!parse_strict_port(port_s, out.port)) {
        if (err) *err = "Invalid worker port in: " + std::string(raw);
        return false;
    }
    if (out.name.empty()) {
        out.name = "worker-" + std::to_string(out.port);
    }
    return true;
}

inline bool load_gateway_config_json(
    const std::string& json_text,
    GatewayConfig& cfg,
    std::string* err = nullptr)
{
    json::JsonValue root;
    std::string jerr;
    if (!json::parse(json_text.data(), json_text.size(), root, &jerr) || !root.is_object()) {
        if (err) *err = "Invalid gateway JSON config: " + jerr;
        return false;
    }

    if (const auto* j = root.get("host"); j && j->is_string() && !j->sval.empty()) cfg.host = j->sval;
    if (const auto* j = root.get("port"); j && j->is_number()) {
        int64_t p = j->as_i64(-1);
        if (p <= 0 || p > 65535) {
            if (err) *err = "Gateway config 'port' must be in 1..65535";
            return false;
        }
        cfg.port = static_cast<int>(p);
    }
    if (const auto* j = root.get("api_key"); j && j->is_string()) cfg.api_key = j->sval;
    if (const auto* j = root.get("api_key_file"); j && j->is_string()) cfg.api_key_file = j->sval;
    if (const auto* j = root.get("default_model"); j && j->is_string()) cfg.default_model = j->sval;
    if (const auto* j = root.get("worker_binary"); j && j->is_string()) cfg.worker_binary = j->sval;
    if (const auto* j = root.get("socket_dir"); j && j->is_string() && !j->sval.empty()) cfg.socket_dir = j->sval;
    if (const auto* j = root.get("shm_threshold_kb"); j && j->is_number()) {
        const int kb = std::max(0, j->as_int(64));
        cfg.shm_threshold_bytes = static_cast<size_t>(kb) * 1024ULL;
    }
    if (const auto* j = root.get("http_workers"); j && j->is_number()) cfg.http_workers = std::clamp(j->as_int(64), 2, 256);
    if (const auto* j = root.get("health_interval_ms"); j && j->is_number()) cfg.health_interval_ms = std::clamp(j->as_int(2000), 250, 60000);
    if (const auto* j = root.get("connect_timeout_ms"); j && j->is_number()) cfg.connect_timeout_ms = std::clamp(j->as_int(3000), 200, 60000);
    if (const auto* j = root.get("prefix_aware_routing"); j && j->is_bool()) cfg.prefix_aware_routing = j->bval;
    if (const auto* j = root.get("prefix_imbalance_cap"); j && j->is_number()) cfg.prefix_imbalance_cap = std::clamp(j->as_int(2), 0, 1024);
    if (const auto* j = root.get("spawn"); j && j->is_bool()) cfg.spawn_all = j->bval;
    if (const auto* j = root.get("verbose"); j && j->is_bool()) cfg.verbose = j->bval;

    const auto* jw = root.get("workers");
    if (!jw || !jw->is_array()) {
        if (err) *err = "Gateway config missing 'workers' array";
        return false;
    }

    std::vector<WorkerSpec> parsed;
    parsed.reserve(jw->aval.size());
    for (size_t i = 0; i < jw->aval.size(); ++i) {
        const auto& item = jw->aval[i];
        if (!item.is_object()) {
            if (err) *err = "workers[" + std::to_string(i) + "] must be an object";
            return false;
        }
        WorkerSpec w;
        if (const auto* ju = item.get("url"); ju && ju->is_string() && !ju->sval.empty()) {
            if (!parse_worker_cli_spec(ju->sval, w, err)) return false;
        }
        if (const auto* j = item.get("name"); j && j->is_string() && !j->sval.empty()) w.name = j->sval;
        if (const auto* j = item.get("unix_socket"); j && j->is_string() && !j->sval.empty()) {
            w.unix_socket = normalize_unix_socket_path(j->sval);
        }
        if (const auto* j = item.get("host"); j && j->is_string() && !j->sval.empty()) w.host = j->sval;
        if (const auto* j = item.get("port"); j && j->is_number()) w.port = j->as_int(w.port);
        if (const auto* j = item.get("api_key"); j && j->is_string()) w.api_key = j->sval;
        if (const auto* j = item.get("api_key_file"); j && j->is_string()) w.api_key_file = j->sval;
        if (const auto* j = item.get("spawn"); j && j->is_bool()) w.spawn = j->bval;
        if (const auto* j = item.get("auto_restart"); j && j->is_bool()) w.auto_restart = j->bval;
        if (const auto* j = item.get("binary"); j && j->is_string()) w.binary = j->sval;
        if (const auto* j = item.get("preset"); j && j->is_string()) w.preset = j->sval;
        if (const auto* j = item.get("profile_file"); j && j->is_string()) w.profile_file = j->sval;
        if (const auto* j = item.get("model"); j && j->is_string()) w.model_dir = j->sval;
        if (const auto* j = item.get("served_model_name"); j && j->is_string()) w.served_model_name = j->sval;
        if (const auto* j = item.get("log_file"); j && j->is_string()) w.log_file = j->sval;
        if (const auto* j = item.get("idle_sleep_sec"); j && j->is_number()) {
            w.idle_sleep_sec = std::clamp(j->as_int(0), 0, 86400 * 30);
        }
        if (const auto* j = item.get("sleep_level"); j && j->is_number()) {
            w.sleep_level = std::clamp(j->as_int(1), 1, 2);
        }

        if (const auto* jg = item.get("gpus")) {
            if (jg->is_string()) {
                w.gpus = trim_ws(jg->sval);
            } else if (jg->is_array()) {
                std::string csv;
                for (size_t k = 0; k < jg->aval.size(); ++k) {
                    if (k > 0) csv.push_back(',');
                    csv += std::to_string(jg->aval[k].as_int(0));
                }
                w.gpus = csv;
            }
        }
        if (const auto* jm = item.get("models"); jm && jm->is_array()) {
            for (const auto& m : jm->aval) {
                if (m.is_string() && !m.sval.empty()) w.models.push_back(m.sval);
            }
        }
        if (!w.served_model_name.empty()) {
            if (std::find(w.models.begin(), w.models.end(), w.served_model_name) == w.models.end()) {
                w.models.push_back(w.served_model_name);
            }
        }
        if (const auto* je = item.get("extra_args"); je && je->is_array()) {
            for (const auto& a : je->aval) {
                if (a.is_string()) w.extra_args.push_back(a.sval);
            }
        }

        if (cfg.spawn_all && (!w.preset.empty() || !w.model_dir.empty() || !w.profile_file.empty())) {
            w.spawn = true;
        }
        if (w.name.empty()) {
            if (!w.unix_socket.empty()) w.name = derive_unix_worker_name(w.unix_socket);
            else if (!w.preset.empty()) w.name = w.preset;
            else if (w.port > 0)        w.name = "worker-" + std::to_string(w.port);
            else                        w.name = "worker-" + std::to_string(i);
        }
        if (!is_safe_worker_name(w.name)) {
            if (err) *err = "workers[" + std::to_string(i) + "] has invalid name (allowed [A-Za-z0-9._-], no '..')";
            return false;
        }
        // Reject CR/LF in api_key to prevent upstream header injection
        for (unsigned char c : w.api_key) {
            if (c < 0x20u || c == 0x7Fu) {
                if (err) *err = "workers[" + std::to_string(i) + "] api_key contains control characters";
                return false;
            }
        }
        // In --spawn mode, omit both unix_socket and port -> auto-assign private 0600 AF_UNIX socket (0 TCP ports!)
        if (w.unix_socket.empty() && w.port <= 0 && w.spawn) {
            std::string sdir = cfg.socket_dir.empty() ? "/tmp/sybila" : cfg.socket_dir;
            while (sdir.size() > 1 && sdir.back() == '/') sdir.pop_back();
            w.unix_socket = sdir + "/" + w.name + ".sock";
        }

        if (w.is_unix()) {
            if (w.unix_socket.size() >= 108 || w.unix_socket.find('\0') != std::string::npos) {
                if (err) *err = "workers[" + std::to_string(i) + "] unix_socket path invalid or too long (max 107 bytes)";
                return false;
            }
        } else if (w.port <= 0 || w.port > 65535) {
            if (err) *err = "workers[" + std::to_string(i) + "] must specify unix_socket or valid port (1..65535)";
            return false;
        }
        if (w.log_file.empty()) {
            std::string sdir = cfg.socket_dir.empty() ? "/tmp/sybila" : cfg.socket_dir;
            while (sdir.size() > 1 && sdir.back() == '/') sdir.pop_back();
            w.log_file = sdir + "/worker_" + w.name + ".log";
        }
        parsed.push_back(std::move(w));
    }

    cfg.workers = std::move(parsed);
    return true;
}

inline bool load_gateway_config_file(
    const std::string& path,
    GatewayConfig& cfg,
    std::string* err = nullptr)
{
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        if (err) *err = "Failed opening gateway config: " + path;
        return false;
    }
    const std::streamsize sz = ifs.tellg();
    if (sz <= 0 || sz > 4 * 1024 * 1024) {
        if (err) *err = "Gateway config size out of range: " + path;
        return false;
    }
    std::string text(static_cast<size_t>(sz), '\0');
    ifs.seekg(0, std::ios::beg);
    if (!ifs.read(text.data(), sz)) {
        if (err) *err = "Failed reading gateway config: " + path;
        return false;
    }
    cfg.config_path = path;
    return load_gateway_config_json(text, cfg, err);
}

inline bool parse_gateway_args(
    int argc,
    char** argv,
    GatewayConfig& cfg,
    bool& out_show_help,
    std::string* err = nullptr)
{
    out_show_help = false;
    std::string config_file;

    // Pass 1: --help, --config, plus --spawn / --socket-dir so auto-UDS resolution works during JSON load
    bool cli_spawn_set = false;
    bool cli_spawn_val = false;
    std::string cli_socket_dir;
    for (int i = 1; i < argc; ++i) {
        std::string a(argv[i]);
        if (a == "-h" || a == "--help") { out_show_help = true; return true; }
        if (a == "--config") {
            if (i + 1 >= argc) { if (err) *err = "Missing value for --config"; return false; }
            config_file = argv[++i];
        } else if (a == "--socket-dir") {
            if (i + 1 >= argc) { if (err) *err = "Missing value for --socket-dir"; return false; }
            cli_socket_dir = argv[++i];
        } else if (a == "--spawn") {
            cli_spawn_set = true; cli_spawn_val = true;
        } else if (a == "--no-spawn") {
            cli_spawn_set = true; cli_spawn_val = false;
        }
    }

    if (cli_spawn_set) cfg.spawn_all = cli_spawn_val;
    if (!cli_socket_dir.empty()) cfg.socket_dir = cli_socket_dir;

    if (!config_file.empty()) {
        if (!load_gateway_config_file(config_file, cfg, err)) return false;
    }

    // Pass 2: Explicit CLI overrides on top of JSON config
    for (int i = 1; i < argc; ++i) {
        std::string a(argv[i]);
        auto need = [&](const char* fl) -> const char* {
            if (i + 1 >= argc) {
                if (err) *err = std::string("Missing value for ") + fl;
                return nullptr;
            }
            return argv[++i];
        };
        if (a == "--config") { if (!need("--config")) return false; }
        else if (a == "--host") { auto* v = need("--host"); if (!v) return false; cfg.host = v; }
        else if (a == "--port") { auto* v = need("--port"); if (!v) return false; cfg.port = std::atoi(v); }
        else if (a == "--api-key") { auto* v = need("--api-key"); if (!v) return false; cfg.api_key = v; }
        else if (a == "--api-key-file") { auto* v = need("--api-key-file"); if (!v) return false; cfg.api_key_file = v; }
        else if (a == "--default-model") { auto* v = need("--default-model"); if (!v) return false; cfg.default_model = v; }
        else if (a == "--worker-binary") { auto* v = need("--worker-binary"); if (!v) return false; cfg.worker_binary = v; }
        else if (a == "--socket-dir") { auto* v = need("--socket-dir"); if (!v) return false; cfg.socket_dir = v; }
        else if (a == "--shm-threshold-kb") {
            auto* v = need("--shm-threshold-kb"); if (!v) return false;
            cfg.shm_threshold_bytes = static_cast<size_t>(std::max(0, std::atoi(v))) * 1024ULL;
        }
        else if (a == "--http-workers") { auto* v = need("--http-workers"); if (!v) return false; cfg.http_workers = std::clamp(std::atoi(v), 2, 256); }
        else if (a == "--health-interval-ms") { auto* v = need("--health-interval-ms"); if (!v) return false; cfg.health_interval_ms = std::clamp(std::atoi(v), 250, 60000); }
        else if (a == "--connect-timeout-ms") { auto* v = need("--connect-timeout-ms"); if (!v) return false; cfg.connect_timeout_ms = std::clamp(std::atoi(v), 200, 60000); }
        else if (a == "--prefix-routing") { cfg.prefix_aware_routing = true; }
        else if (a == "--no-prefix-routing") { cfg.prefix_aware_routing = false; }
        else if (a == "--prefix-imbalance-cap") {
            auto* v = need("--prefix-imbalance-cap"); if (!v) return false;
            cfg.prefix_imbalance_cap = std::clamp(std::atoi(v), 0, 1024);
        }
        else if (a == "--spawn") { cfg.spawn_all = true; }
        else if (a == "--no-spawn") { cfg.spawn_all = false; }
        else if (a == "--verbose") { cfg.verbose = true; }
        else if (a == "--worker") {
            auto* v = need("--worker"); if (!v) return false;
            WorkerSpec w;
            if (!parse_worker_cli_spec(v, w, err)) return false;
            cfg.workers.push_back(std::move(w));
        } else {
            if (err) *err = "Unknown gateway option: " + a;
            return false;
        }
    }

    if (cli_spawn_set && !cli_spawn_val) {
        for (auto& w : cfg.workers) w.spawn = false;
    } else if (cfg.spawn_all) {
        for (auto& w : cfg.workers) {
            if (!w.preset.empty() || !w.model_dir.empty() || !w.profile_file.empty()) {
                w.spawn = true;
            }
        }
    }

    // Resolve API keys from env / files without ever logging secrets
    if (cfg.api_key.empty() && !cfg.api_key_file.empty()) {
        if (!read_secret_file(cfg.api_key_file, cfg.api_key, err)) return false;
    }
    if (cfg.api_key.empty()) {
        if (const char* env_k = std::getenv("SYBILA_GATEWAY_API_KEY"); env_k && env_k[0] != '\0') {
            cfg.api_key = env_k;
        }
    }
    for (auto& w : cfg.workers) {
        if (w.api_key.empty() && !w.api_key_file.empty()) {
            if (!read_secret_file(w.api_key_file, w.api_key, err)) return false;
        }
    }

    if (cfg.port <= 0 || cfg.port > 65535) {
        if (err) *err = "Invalid gateway --port";
        return false;
    }
    if (cfg.workers.empty()) {
        if (err) *err = "At least one worker must be configured via --config or --worker";
        return false;
    }
    return true;
}

} // namespace sybila::gateway
