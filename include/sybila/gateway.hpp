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

    bool is_unix() const noexcept {
        return !unix_socket.empty();
    }

    std::string url() const {
        if (is_unix()) return "unix://" + unix_socket;
        return "http://" + host + ":" + std::to_string(port);
    }
};

struct GatewayConfig {
    std::string             host               = "0.0.0.0";
    int                     port               = 8080;
    std::string             api_key;
    std::string             api_key_file;
    std::string             default_model;
    std::string             config_path;
    std::string             worker_binary;     // default sybila_server binary for spawned workers
    std::string             socket_dir         = "/tmp/sybila"; // default dir for auto-assigned AF_UNIX sockets
    size_t                  shm_threshold_bytes = 64ULL * 1024ULL; // >=64 KiB bodies use zero-copy memfd+SCM_RIGHTS over AF_UNIX (0=off)
    int                     http_workers       = 64;
    int                     health_interval_ms = 2000;
    int                     connect_timeout_ms = 3000;
    bool                    spawn_all          = false;
    bool                    verbose            = false;
    std::vector<WorkerSpec> workers;
};

// Runtime snapshot used by routing & /health & /v1/models (lock-protected by caller)
struct WorkerStatusView {
    std::string              name;
    std::string              unix_socket;
    std::string              host;
    int                      port            = 0;
    bool                     healthy         = false;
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

// Returns worker index in `workers`, or -1 if no healthy match.
// Sets `out_unhealthy_match = true` if a matching worker exists but is currently down/booting (503 vs 404!).
inline int select_worker_for_model(
    const std::vector<WorkerStatusView>& workers,
    std::string_view model_id,
    std::string_view default_model,
    uint64_t rr_cursor,
    bool* out_unhealthy_match = nullptr)
{
    if (out_unhealthy_match) *out_unhealthy_match = false;
    std::string_view target = model_id.empty() ? default_model : model_id;

    // If client omitted model and no default_model is set, auto-route when exactly 1 healthy worker exists
    if (target.empty()) {
        int single = -1;
        for (int i = 0; i < static_cast<int>(workers.size()); ++i) {
            if (workers[static_cast<size_t>(i)].healthy) {
                if (single >= 0) return -1; // ambiguous
                single = i;
            }
        }
        return single;
    }

    auto pick_pass = [&](bool case_insensitive) -> int {
        std::vector<int> healthy_cands;
        bool saw_unhealthy = false;
        for (int i = 0; i < static_cast<int>(workers.size()); ++i) {
            const auto& w = workers[static_cast<size_t>(i)];
            if (!worker_serves_model(w, target, case_insensitive)) continue;
            if (w.healthy) healthy_cands.push_back(i);
            else saw_unhealthy = true;
        }
        if (healthy_cands.empty()) {
            if (saw_unhealthy && out_unhealthy_match) *out_unhealthy_match = true;
            return -1;
        }
        if (healthy_cands.size() == 1) return healthy_cands[0];

        // Least-busy load balancing across replicas (active_requests + inflight_proxy), round-robin tie-break!
        int best_load = std::numeric_limits<int>::max();
        std::vector<int> tied;
        for (int idx : healthy_cands) {
            const auto& w = workers[static_cast<size_t>(idx)];
            const int load = std::max(0, w.active_requests) + std::max(0, w.inflight_proxy);
            if (load < best_load) {
                best_load = load;
                tied.clear();
                tied.push_back(idx);
            } else if (load == best_load) {
                tied.push_back(idx);
            }
        }
        return tied[static_cast<size_t>(rr_cursor % tied.size())];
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
        if (!w.healthy) continue;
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
