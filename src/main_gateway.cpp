// sybila_gateway — Pure-C++20 Multi-Model Reverse Proxy, /v1/models Aggregator & Worker Supervisor
//
// Zero external dependencies, 0% GPU / 0 KFD handles, < 50 us proxy overhead!
//   - Aggregates GET /v1/models (+ /v1/models/<id>) across all healthy sybila_server workers
//   - Routes POST /v1/chat/completions & /v1/completions by top-level JSON "model" (<1 us scan)
//   - Zero-buffering raw TCP/SSE streaming pass-through (TCP_NODELAY, immediate client-abort stop)
//   - Least-busy load balancing across multi-replica workers serving the same model
//   - Optional --spawn POSIX supervisor (fork/setsid/execv, strict ROCR_VISIBLE_DEVICES isolation,
//     auto-restart with backoff, clean SIGTERM teardown of all children on exit)
//   - SIGHUP & POST /admin/reload live config reload for external workers

#include "sybila/detail/http_common.hpp"
#include "sybila/gateway.hpp"
#include "sybila/uds_shm.hpp"
#include "runtime/mini_json.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <deque>
#include <filesystem>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include <arpa/inet.h>
#include <fcntl.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <signal.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <sys/types.h>
#include <sys/un.h>
#include <sys/wait.h>
#include <unistd.h>

extern char** environ;

#ifndef MSG_NOSIGNAL
#define MSG_NOSIGNAL 0
#endif

namespace {

using namespace sybila::gateway;
using sybila::json::JsonValue;

constexpr size_t kMaxHeaderBytes        = 64ULL * 1024ULL;
constexpr size_t kMaxHeaders            = 128ULL;
constexpr size_t kMaxBodyBytes          = 512ULL * 1024ULL * 1024ULL; // 512 MiB (video/multi-image/1M ctx via memfd zero-copy!)
constexpr size_t kMaxTotalInflightBytes = 1024ULL * 1024ULL * 1024ULL; // 1 GiB global cap across concurrent bodies
constexpr int    kHeaderTimeoutMs       = 10000;                       // 10s absolute anti-Slowloris header deadline
constexpr int    kBodyTimeoutMs         = 120000;                      // 120s absolute body deadline
constexpr int    kMaxTrailerLines       = 64;
constexpr size_t kMaxQueuedConns        = 512;

std::atomic<bool>     g_shutdown{false};
std::atomic<bool>     g_reload_req{false};
std::atomic<int>      g_listen_fd{-1};
std::atomic<uint64_t> g_rr_cursor{0};
std::atomic<uint64_t> g_shm_tx_transfers{0};
std::atomic<uint64_t> g_shm_tx_bytes{0};
std::atomic<size_t>   g_inflight_body_bytes{0};
std::atomic<uint64_t> g_gateway_requests_total{0};
std::atomic<uint64_t> g_gateway_prefix_sticky_hits_total{0};
std::atomic<uint64_t> g_gateway_wake_events_total{0};

void on_term_signal(int) {
    const int saved_errno = errno;
    g_shutdown.store(true, std::memory_order_release);
    errno = saved_errno;
}

void on_hup_signal(int) {
    const int saved_errno = errno;
    g_reload_req.store(true, std::memory_order_release);
    errno = saved_errno;
}

void print_usage(const char* prog) {
    std::fprintf(stderr,
        "Usage: %s [--config <gateway.json> | --worker [name=]unix:///path.sock|host:port ...] [options]\n"
        "  --config <path.json>        Gateway JSON config (supports SIGHUP / POST /admin/reload)\n"
        "  --worker <spec>             Attach worker: [name=]unix:///path.sock or [name=]host:port\n"
        "  --host <ip>                 Bind address (default: 0.0.0.0)\n"
        "  --port <port>               Bind port (default: 8080)\n"
        "  --api-key <secret>          Gateway Bearer token (or SYBILA_GATEWAY_API_KEY env)\n"
        "  --api-key-file <path>       Read Gateway Bearer token from file (never logged)\n"
        "  --default-model <id>        Optional fallback model when client omits \"model\"\n"
        "  --spawn                     Spawn configured workers as isolated children (AF_UNIX 0600 by default)\n"
        "  --no-spawn                  Attach-only mode (do not spawn child workers)\n"
        "  --socket-dir <dir>          Default dir for auto-assigned AF_UNIX worker sockets (default: /tmp/sybila)\n"
        "  --shm-threshold-kb <N>      Zero-copy memfd+SCM_RIGHTS body threshold in KiB (default: 64; 0=off)\n"
        "  --worker-binary <path>      Path to sybila_server binary (default: sibling of gateway)\n"
        "  --http-workers <N>          Bounded HTTP proxy threads (default: 64)\n"
        "  --health-interval-ms <ms>   Worker health & /v1/models poll interval (default: 2000)\n"
        "  --connect-timeout-ms <ms>   Upstream connect timeout (default: 3000)\n"
        "  --prefix-routing / --no-prefix-routing  Enable/disable prefix-aware consistent routing (default: on)\n"
        "  --prefix-imbalance-cap <N>  Max load delta above min_load for prefix sticky hit (default: 2)\n"
        "  --verbose                   Verbose routing & health logs\n",
        prog);
}

// ============================================================================
// Socket I/O Helpers
// ============================================================================

struct HttpReq {
    std::string method;
    std::string path;        // path without query
    std::string target;      // raw request target (path + optional ?query)
    std::vector<std::pair<std::string, std::string>> raw_headers;
    std::unordered_map<std::string, std::string>     headers_lc;
    std::string body;
    sybila::ipc::ShmBuffer shm_body; // zero-copy sealed memfd when Content-Length >= shm_threshold_bytes

    std::string_view body_view() const noexcept {
        if (shm_body.valid()) return shm_body.view();
        return std::string_view(body);
    }
};

bool send_all(int fd, const char* data, size_t len, int timeout_ms = 60000) {
    size_t sent = 0;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(std::max(1, timeout_ms));
    while (sent < len) {
        if (g_shutdown.load(std::memory_order_acquire)) return false;
        ssize_t n = ::send(fd, data + sent, len - sent, MSG_NOSIGNAL | MSG_DONTWAIT);
        if (n > 0) {
            sent += static_cast<size_t>(n);
            continue;
        }
        if (n < 0 && errno == EINTR) continue;
        if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
            const auto now = std::chrono::steady_clock::now();
            if (now >= deadline) return false;
            const auto rem = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count();
            struct pollfd pfd{fd, POLLOUT, 0};
            int pr = ::poll(&pfd, 1, static_cast<int>(std::min<int64_t>(500, std::max<int64_t>(1, rem))));
            if (pr < 0 && errno != EINTR) return false;
            if (pr > 0 && (pfd.revents & (POLLERR | POLLHUP | POLLNVAL))) return false;
            continue;
        }
        return false;
    }
    return true;
}

bool send_all(int fd, std::string_view sv, int timeout_ms = 60000) {
    return send_all(fd, sv.data(), sv.size(), timeout_ms);
}

bool recv_more_until(int fd, std::string& buf, size_t max_bytes, std::chrono::steady_clock::time_point deadline) {
    if (buf.size() >= max_bytes) return false;
    char tmp[8192];
    const size_t to_read = std::min(sizeof(tmp), max_bytes - buf.size());
    while (true) {
        if (g_shutdown.load(std::memory_order_acquire)) return false;
        const auto now = std::chrono::steady_clock::now();
        if (now >= deadline) return false;
        const auto rem = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count();
        struct pollfd pfd{fd, POLLIN, 0};
        int pr = ::poll(&pfd, 1, static_cast<int>(std::min<int64_t>(500, std::max<int64_t>(1, rem))));
        if (pr == 0) continue;
        if (pr < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        ssize_t n = ::recv(fd, tmp, to_read, 0);
        if (n > 0) {
            buf.append(tmp, static_cast<size_t>(n));
            return true;
        }
        if (n < 0 && (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK)) continue;
        return false;
    }
}

bool recv_exact_into(int fd, char* dst, size_t total, std::chrono::steady_clock::time_point deadline) {
    size_t got = 0;
    while (got < total) {
        if (g_shutdown.load(std::memory_order_acquire)) return false;
        const auto now = std::chrono::steady_clock::now();
        if (now >= deadline) return false;
        const auto rem = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count();
        struct pollfd pfd{fd, POLLIN, 0};
        int pr = ::poll(&pfd, 1, static_cast<int>(std::min<int64_t>(500, std::max<int64_t>(1, rem))));
        if (pr == 0) continue;
        if (pr < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        const size_t chunk = std::min<size_t>(65536ULL, total - got);
        ssize_t n = ::recv(fd, dst + got, chunk, 0);
        if (n > 0) {
            got += static_cast<size_t>(n);
        } else if (n < 0 && (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK)) {
            continue;
        } else {
            return false;
        }
    }
    return true;
}

struct BodyBudgetGuard {
    size_t reserved = 0;
    ~BodyBudgetGuard() { release(); }
    bool try_reserve(size_t n) noexcept {
        if (n == 0) return true;
        size_t cur = g_inflight_body_bytes.load(std::memory_order_relaxed);
        while (true) {
            if (cur > kMaxTotalInflightBytes || n > kMaxTotalInflightBytes - cur) return false;
            if (g_inflight_body_bytes.compare_exchange_weak(cur, cur + n, std::memory_order_acq_rel)) {
                reserved += n;
                return true;
            }
        }
    }
    void release() noexcept {
        if (reserved > 0) {
            g_inflight_body_bytes.fetch_sub(reserved, std::memory_order_acq_rel);
            reserved = 0;
        }
    }
};

// Strict RFC 9112 chunk-size parser: 1*HEXDIG only (forbids '-', '+', '0x', spaces, overflow!)
bool parse_strict_hex_size(std::string_view s, uint64_t& out) noexcept {
    if (s.empty() || s.size() > 16) return false;
    uint64_t v = 0;
    for (unsigned char c : s) {
        uint64_t d = 0;
        if (c >= '0' && c <= '9') d = static_cast<uint64_t>(c - '0');
        else if (c >= 'a' && c <= 'f') d = static_cast<uint64_t>(c - 'a' + 10);
        else if (c >= 'A' && c <= 'F') d = static_cast<uint64_t>(c - 'A' + 10);
        else return false;
        if (v > (std::numeric_limits<uint64_t>::max() - d) / 16ULL) return false;
        v = (v << 4) | d;
    }
    out = v;
    return true;
}

bool read_chunked_body(
    int fd, std::string& raw, size_t& cur, std::string& out,
    BodyBudgetGuard& budget, std::chrono::steady_clock::time_point deadline,
    int& err_code, std::string& err_msg)
{
    out.clear();
    while (true) {
        size_t eol = std::string::npos;
        size_t scan = cur;
        while ((eol = raw.find("\r\n", scan)) == std::string::npos) {
            if (raw.size() - cur > 4096) { err_code = 400; err_msg = "Malformed chunked header"; return false; }
            scan = (raw.size() > cur) ? (raw.size() - 1) : cur;
            if (!recv_more_until(fd, raw, cur + 8192, deadline)) { err_code = 400; err_msg = "Truncated chunked body"; return false; }
        }
        std::string sz_line = raw.substr(cur, eol - cur);
        cur = eol + 2;
        if (const size_t semi = sz_line.find(';'); semi != std::string::npos) sz_line.resize(semi);
        // RFC 9112 allows BWS (SP/HTAB) only before ';', never signs or '0x'
        while (!sz_line.empty() && (sz_line.back() == ' ' || sz_line.back() == '\t')) sz_line.pop_back();
        uint64_t csz = 0;
        if (!parse_strict_hex_size(sz_line, csz)) { err_code = 400; err_msg = "Invalid chunk size"; return false; }
        if (csz == 0ULL) {
            for (int t = 0; t <= kMaxTrailerLines; ++t) {
                size_t tscan = cur;
                while ((eol = raw.find("\r\n", tscan)) == std::string::npos) {
                    if (raw.size() - cur > 4096) { err_code = 400; err_msg = "Oversized chunk trailer"; return false; }
                    tscan = (raw.size() > cur) ? (raw.size() - 1) : cur;
                    if (!recv_more_until(fd, raw, cur + 8192, deadline)) {
                        err_code = 400; err_msg = "Truncated chunk trailer"; return false;
                    }
                }
                if (eol == cur) { cur += 2; return true; }
                cur = eol + 2;
            }
            err_code = 400; err_msg = "Too many chunk trailer lines"; return false;
        }
        if (csz > kMaxBodyBytes || out.size() + static_cast<size_t>(csz) > kMaxBodyBytes) {
            err_code = 413; err_msg = "Request body exceeds 512 MiB limit"; return false;
        }
        if (!budget.try_reserve(static_cast<size_t>(csz))) {
            out.clear();
            err_code = 503; err_msg = "Server memory budget exceeded for concurrent bodies"; return false;
        }
        const size_t need = cur + static_cast<size_t>(csz) + 2;
        while (raw.size() < need) {
            if (!recv_more_until(fd, raw, need, deadline)) { err_code = 400; err_msg = "Truncated chunk payload"; return false; }
        }
        out.append(raw.data() + cur, static_cast<size_t>(csz));
        cur += static_cast<size_t>(csz);
        if (raw[cur] != '\r' || raw[cur + 1] != '\n') { err_code = 400; err_msg = "Missing chunk CRLF"; return false; }
        cur += 2;
        if (cur > 65536) { raw.erase(0, cur); cur = 0; }
    }
}

bool is_http_tchar(unsigned char c) noexcept {
    if ((c >= '0' && c <= '9') || (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z')) return true;
    switch (c) {
        case '!': case '#': case '$': case '%': case '&': case '\'': case '*':
        case '+': case '-': case '.': case '^': case '_': case '`': case '|': case '~':
            return true;
        default: return false;
    }
}

bool is_valid_header_name(std::string_view s) noexcept {
    if (s.empty() || s.size() > 256) return false;
    for (unsigned char c : s) {
        if (!is_http_tchar(c)) return false;
    }
    return true;
}

bool has_ctl_or_crlf(std::string_view s) noexcept {
    for (unsigned char c : s) {
        if (c < 0x20u && c != '\t') return true;
        if (c == 0x7Fu) return true;
    }
    return false;
}

std::string trim_http_ows(std::string_view s) {
    size_t b = 0, e = s.size();
    while (b < e && (s[b] == ' ' || s[b] == '\t')) ++b;
    while (e > b && (s[e - 1] == ' ' || s[e - 1] == '\t')) --e;
    return std::string(s.substr(b, e - b));
}

bool is_safe_http_target(std::string_view target) noexcept {
    if (target.empty() || target.front() != '/' || target.size() > 4096) return false;
    for (unsigned char c : target) {
        if (c <= 0x20u || c >= 0x7Fu || c == '\\') return false;
    }
    if (target.find("..") != std::string_view::npos) return false;
    return true;
}

bool is_loopback_peer(int fd) noexcept {
    struct sockaddr_storage ss{};
    socklen_t len = sizeof(ss);
    if (::getpeername(fd, reinterpret_cast<struct sockaddr*>(&ss), &len) != 0) return false;
    if (ss.ss_family == AF_INET) {
        const auto* s4 = reinterpret_cast<const struct sockaddr_in*>(&ss);
        return (ntohl(s4->sin_addr.s_addr) & 0xFF000000u) == 0x7F000000u; // 127.0.0.0/8
    }
    if (ss.ss_family == AF_INET6) {
        const auto* s6 = reinterpret_cast<const struct sockaddr_in6*>(&ss);
        if (IN6_IS_ADDR_LOOPBACK(&s6->sin6_addr)) return true;
        if (IN6_IS_ADDR_V4MAPPED(&s6->sin6_addr) && s6->sin6_addr.s6_addr[12] == 127u) return true;
    }
    return false;
}

// Phase 1: Read & strictly validate HTTP headers ONLY (10s ABSOLUTE anti-Slowloris deadline, 0 body bytes read before auth!)
bool read_http_headers(
    int fd, HttpReq& req, std::string& raw, size_t& body_cur,
    bool& out_is_chunked, size_t& out_content_len,
    int& err_code, std::string& err_msg)
{
    raw.clear();
    raw.reserve(4096);
    out_is_chunked = false;
    out_content_len = 0;

    const auto hdr_deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(kHeaderTimeoutMs);
    size_t hdr_end = std::string::npos;
    size_t scan_from = 0;
    while ((hdr_end = raw.find("\r\n\r\n", scan_from)) == std::string::npos) {
        if (raw.size() >= kMaxHeaderBytes) { err_code = 431; err_msg = "Headers exceed 64 KiB"; return false; }
        scan_from = (raw.size() >= 3) ? (raw.size() - 3) : 0;
        if (!recv_more_until(fd, raw, kMaxHeaderBytes, hdr_deadline)) {
            err_code = 400; err_msg = "Incomplete or timed-out HTTP headers"; return false;
        }
    }

    const size_t rl_end = raw.find("\r\n");
    if (rl_end == std::string::npos || rl_end > hdr_end) { err_code = 400; err_msg = "Bad request line"; return false; }
    std::string_view rl(raw.data(), rl_end);
    // RFC 9112: request-line MUST NOT contain CTLs (including bare LF/CR/NUL) and MUST use exact single SP!
    for (unsigned char c : rl) {
        if (c < 0x20u || c >= 0x7Fu) { err_code = 400; err_msg = "Invalid control byte in request line"; return false; }
    }
    const size_t sp1 = rl.find(' ');
    const size_t sp2 = (sp1 == std::string_view::npos) ? std::string_view::npos : rl.find(' ', sp1 + 1);
    if (sp1 == std::string_view::npos || sp2 == std::string_view::npos || rl.find(' ', sp2 + 1) != std::string_view::npos) {
        err_code = 400; err_msg = "Malformed request line"; return false;
    }
    req.method.assign(rl.substr(0, sp1));
    req.target.assign(rl.substr(sp1 + 1, sp2 - sp1 - 1));
    const std::string_view http_ver = rl.substr(sp2 + 1);
    if (http_ver != "HTTP/1.1" && http_ver != "HTTP/1.0") {
        err_code = 400; err_msg = "Unsupported or invalid HTTP version"; return false;
    }
    if (req.method.empty() || req.method.size() > 16 || !is_safe_http_target(req.target)) {
        err_code = 400; err_msg = "Invalid HTTP method or target"; return false;
    }
    for (unsigned char c : req.method) {
        if (c < 'A' || c > 'Z') { err_code = 400; err_msg = "Invalid HTTP method"; return false; }
    }
    req.path = req.target;
    if (const size_t q = req.path.find('?'); q != std::string::npos) req.path.resize(q);

    bool seen_cl = false;
    bool seen_te = false;
    bool seen_host = false;
    bool seen_auth = false;
    bool seen_x_api_key = false;
    size_t hdr_count = 0;
    size_t pos = rl_end + 2;
    while (pos < hdr_end) {
        if (++hdr_count > kMaxHeaders) {
            err_code = 431; err_msg = "Too many HTTP headers"; return false;
        }
        const size_t eol = raw.find("\r\n", pos);
        const size_t end = (eol == std::string::npos || eol > hdr_end) ? hdr_end : eol;
        const size_t col = raw.find(':', pos);
        if (col == std::string::npos || col >= end) {
            err_code = 400; err_msg = "Malformed HTTP header line"; return false;
        }
        // RFC 9112 §5.1: NO whitespace allowed between field-name and ':' (strict tchar check BEFORE trim!)
        const std::string_view k_raw(raw.data() + pos, col - pos);
        const std::string_view v_raw(raw.data() + col + 1, end - (col + 1));
        if (!is_valid_header_name(k_raw) || has_ctl_or_crlf(v_raw)) {
            err_code = 400; err_msg = "Invalid HTTP header name or control characters"; return false;
        }
        std::string k(k_raw);
        std::string v = trim_http_ows(v_raw);
        const std::string kl = to_lower_ascii(k);
        if (kl == "content-length") {
            if (seen_cl) { err_code = 400; err_msg = "Duplicate Content-Length rejected (RFC 9112)"; return false; }
            seen_cl = true;
        } else if (kl == "transfer-encoding") {
            if (seen_te) { err_code = 400; err_msg = "Duplicate Transfer-Encoding rejected (RFC 9112)"; return false; }
            seen_te = true;
        } else if (kl == "host") {
            if (seen_host) { err_code = 400; err_msg = "Duplicate Host header rejected"; return false; }
            seen_host = true;
        } else if (kl == "authorization") {
            if (seen_auth) { err_code = 400; err_msg = "Duplicate Authorization header rejected"; return false; }
            seen_auth = true;
        } else if (kl == "x-api-key") {
            if (seen_x_api_key) { err_code = 400; err_msg = "Duplicate x-api-key header rejected"; return false; }
            seen_x_api_key = true;
        }
        req.raw_headers.emplace_back(std::move(k), v);
        req.headers_lc[kl] = std::move(v);
        pos = end + 2;
    }

    // RFC 9112 anti-smuggling: reject requests carrying BOTH Transfer-Encoding and Content-Length!
    if (seen_te && seen_cl) {
        err_code = 400; err_msg = "Conflicting Transfer-Encoding and Content-Length rejected"; return false;
    }
    if (seen_te) {
        const std::string te_lc = to_lower_ascii(req.headers_lc["transfer-encoding"]);
        if (te_lc != "chunked") {
            err_code = 400; err_msg = "Only Transfer-Encoding: chunked is supported"; return false;
        }
        out_is_chunked = true;
    } else if (seen_cl) {
        const std::string& cl_s = req.headers_lc["content-length"];
        if (cl_s.empty()) { err_code = 400; err_msg = "Empty Content-Length"; return false; }
        for (unsigned char c : cl_s) {
            if (c < '0' || c > '9') { err_code = 400; err_msg = "Non-numeric Content-Length"; return false; }
        }
        errno = 0;
        char* ep = nullptr;
        unsigned long long v = std::strtoull(cl_s.c_str(), &ep, 10);
        if (errno != 0 || ep != cl_s.c_str() + cl_s.size() || v > kMaxBodyBytes) {
            err_code = 413; err_msg = "Invalid or >512 MiB Content-Length"; return false;
        }
        out_content_len = static_cast<size_t>(v);
    }

    body_cur = hdr_end + 4;
    return true;
}

// Phase 2: Read HTTP body ONLY AFTER auth + route allowlist pass (bounded by global 1 GiB RAM budget + absolute deadline!)
bool read_http_body(
    int fd, HttpReq& req, std::string& raw, size_t body_cur,
    bool is_chunked, size_t content_len, size_t shm_threshold_bytes,
    BodyBudgetGuard& budget, int& err_code, std::string& err_msg)
{
    const auto body_deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(kBodyTimeoutMs);

    if (!is_chunked && content_len > 0) {
        if (!budget.try_reserve(content_len)) {
            err_code = 503; err_msg = "Server memory budget exceeded for concurrent bodies"; return false;
        }
    }

    if (auto it = req.headers_lc.find("expect");
        it != req.headers_lc.end() && to_lower_ascii(it->second).find("100-continue") != std::string::npos) {
        if (!send_all(fd, std::string_view("HTTP/1.1 100 Continue\r\n\r\n"), 5000)) { err_code = 400; err_msg = "Failed 100-continue"; return false; }
    }

    if (is_chunked) {
        const bool ok = read_chunked_body(fd, raw, body_cur, req.body, budget, body_deadline, err_code, err_msg);
        std::string().swap(raw); // immediately free header/chunk staging RAM
        return ok;
    }

    if (content_len == 0) {
        std::string().swap(raw);
        return true;
    }

    // Large payloads (>= shm_threshold_bytes): stream straight from TCP into kernel memfd (1x RAM, 0 heap copies!)
    if (shm_threshold_bytes > 0 && content_len >= shm_threshold_bytes) {
        if (req.shm_body.create_writable(content_len, "sybila_req")) {
            char* dst = req.shm_body.mutable_data();
            const size_t avail = (raw.size() > body_cur) ? std::min(content_len, raw.size() - body_cur) : 0;
            if (avail > 0) std::memcpy(dst, raw.data() + body_cur, avail);
            std::string().swap(raw); // free header buffer immediately
            if (avail < content_len) {
                if (!recv_exact_into(fd, dst + avail, content_len - avail, body_deadline)) {
                    req.shm_body.reset();
                    err_code = 400; err_msg = "Truncated HTTP body (memfd)"; return false;
                }
            }
            if (req.shm_body.seal_readonly()) {
                return true;
            }
            req.shm_body.reset();
            err_code = 500; err_msg = "Failed sealing memfd body"; return false;
        }
    }

    const size_t need = body_cur + content_len;
    while (raw.size() < need) {
        if (!recv_more_until(fd, raw, need, body_deadline)) { err_code = 400; err_msg = "Truncated HTTP body"; return false; }
    }
    req.body.assign(raw.data() + body_cur, content_len);
    std::string().swap(raw); // release staging buffer immediately
    return true;
}

const char* status_text(int code) {
    switch (code) {
        case 200: return "OK";
        case 204: return "No Content";
        case 400: return "Bad Request";
        case 401: return "Unauthorized";
        case 403: return "Forbidden";
        case 404: return "Not Found";
        case 413: return "Payload Too Large";
        case 431: return "Request Header Fields Too Large";
        case 502: return "Bad Gateway";
        case 503: return "Service Unavailable";
        case 504: return "Gateway Timeout";
        default:  return "Internal Server Error";
    }
}

void send_json_response(int fd, int status, std::string_view body) {
    std::string hdr =
        "HTTP/1.1 " + std::to_string(status) + " " + status_text(status) + "\r\n"
        "Content-Type: application/json; charset=utf-8\r\n"
        "Content-Length: " + std::to_string(body.size()) + "\r\n"
        "X-Content-Type-Options: nosniff\r\n"
        "Content-Security-Policy: default-src 'none'; frame-ancestors 'none'\r\n"
        "Cache-Control: no-store\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Access-Control-Allow-Headers: Authorization, x-api-key, anthropic-version, Content-Type\r\n"
        "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
        "Connection: close\r\n\r\n";
    (void)send_all(fd, hdr);
    if (!body.empty()) (void)send_all(fd, body);
}

void send_text_response(int fd, int status, std::string_view content_type, std::string_view body) {
    std::string hdr =
        "HTTP/1.1 " + std::to_string(status) + " " + status_text(status) + "\r\n"
        "Content-Type: " + std::string(content_type) + "\r\n"
        "Content-Length: " + std::to_string(body.size()) + "\r\n"
        "X-Content-Type-Options: nosniff\r\n"
        "Content-Security-Policy: default-src 'none'; frame-ancestors 'none'\r\n"
        "Cache-Control: no-store\r\n"
        "Connection: close\r\n\r\n";
    (void)send_all(fd, hdr);
    if (!body.empty()) (void)send_all(fd, body);
}

void send_error_json(int fd, int status, std::string_view msg, std::string_view type = "invalid_request_error") {
    std::string body = "{\"error\":{\"message\":" + json_quote(msg) +
                       ",\"type\":" + json_quote(type) +
                       ",\"code\":" + std::to_string(status) + "}}";
    send_json_response(fd, status, body);
}

// Non-blocking connect with exact timeout_ms + TCP_NODELAY
int connect_tcp(const std::string& host, int port, int timeout_ms) {
    struct addrinfo hints{};
    hints.ai_family   = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    struct addrinfo* res = nullptr;
    const std::string port_s = std::to_string(port);
    if (::getaddrinfo(host.c_str(), port_s.c_str(), &hints, &res) != 0 || !res) {
        return -1;
    }

    int sock = -1;
    for (struct addrinfo* rp = res; rp != nullptr; rp = rp->ai_next) {
        int fd = ::socket(rp->ai_family, rp->ai_socktype | SOCK_CLOEXEC, rp->ai_protocol);
        if (fd < 0) continue;

        int flags = ::fcntl(fd, F_GETFL, 0);
        if (flags >= 0) (void)::fcntl(fd, F_SETFL, flags | O_NONBLOCK);

        int rc = ::connect(fd, rp->ai_addr, rp->ai_addrlen);
        if (rc < 0 && errno == EINPROGRESS) {
            struct pollfd pfd{fd, POLLOUT, 0};
            int pr = ::poll(&pfd, 1, timeout_ms);
            if (pr > 0) {
                int so_err = 0;
                socklen_t slen = sizeof(so_err);
                if (::getsockopt(fd, SOL_SOCKET, SO_ERROR, &so_err, &slen) == 0 && so_err == 0) {
                    rc = 0;
                }
            }
        }
        if (rc == 0) {
            if (flags >= 0) (void)::fcntl(fd, F_SETFL, flags);
            int one = 1;
            (void)::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
            sock = fd;
            break;
        }
        ::close(fd);
    }
    ::freeaddrinfo(res);
    return sock;
}

// Non-blocking AF_UNIX connect with exact timeout_ms (zero TCP ports, kernel-local IPC!)
int connect_unix(const std::string& sock_path, int timeout_ms) {
    struct sockaddr_un uaddr{};
    if (sock_path.empty() || sock_path.size() >= sizeof(uaddr.sun_path)) return -1;

    int fd = ::socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
    if (fd < 0) return -1;

    uaddr.sun_family = AF_UNIX;
    std::memcpy(uaddr.sun_path, sock_path.data(), sock_path.size() + 1);

    int flags = ::fcntl(fd, F_GETFL, 0);
    if (flags >= 0) (void)::fcntl(fd, F_SETFL, flags | O_NONBLOCK);

    int rc = ::connect(fd, reinterpret_cast<struct sockaddr*>(&uaddr), sizeof(uaddr));
    if (rc < 0 && (errno == EINPROGRESS || errno == EAGAIN)) {
        struct pollfd pfd{fd, POLLOUT, 0};
        int pr = ::poll(&pfd, 1, timeout_ms);
        if (pr > 0) {
            int so_err = 0;
            socklen_t slen = sizeof(so_err);
            if (::getsockopt(fd, SOL_SOCKET, SO_ERROR, &so_err, &slen) == 0 && so_err == 0) {
                rc = 0;
            }
        }
    }
    if (rc == 0) {
        if (flags >= 0) (void)::fcntl(fd, F_SETFL, flags);
        return fd;
    }
    ::close(fd);
    return -1;
}

int connect_worker(const WorkerSpec& spec, int timeout_ms) {
    if (spec.is_unix()) return connect_unix(spec.unix_socket, timeout_ms);
    return connect_tcp(spec.host, spec.port, timeout_ms);
}

std::string worker_host_header(const WorkerSpec& spec) {
    if (spec.is_unix()) return "localhost";
    return spec.host + ":" + std::to_string(spec.port);
}

// Lightweight HTTP request helper for internal /health, /v1/models, /metrics, /admin/*
bool http_request_worker(
    const WorkerSpec& spec, std::string_view method, std::string_view path,
    int connect_timeout_ms, int io_timeout_ms,
    int& out_status, std::string& out_body,
    std::string_view json_body = {},
    bool is_json_content = false)
{
    out_status = 0;
    out_body.clear();
    int fd = connect_worker(spec, connect_timeout_ms);
    if (fd < 0) return false;

    std::string req = std::string(method) + " " + std::string(path) + " HTTP/1.1\r\n"
                      "Host: " + worker_host_header(spec) + "\r\n";
    if (is_json_content) {
        req += "Content-Type: application/json\r\n";
    }
    req += "Connection: close\r\n";
    if (!spec.api_key.empty()) {
        req += "Authorization: Bearer " + spec.api_key + "\r\n";
    }
    if (method == "POST" || !json_body.empty()) {
        req += "Content-Length: " + std::to_string(json_body.size()) + "\r\n";
    }
    req += "\r\n";

    if (!send_all(fd, req, connect_timeout_ms) ||
        (!json_body.empty() && !send_all(fd, json_body, io_timeout_ms))) {
        ::close(fd);
        return false;
    }

    std::string resp;
    resp.reserve(4096);
    char buf[4096];
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(std::max(250, io_timeout_ms));
    while (resp.size() < 4 * 1024 * 1024) {
        if (g_shutdown.load(std::memory_order_acquire)) break;
        const auto now = std::chrono::steady_clock::now();
        if (now >= deadline) break;
        const auto rem = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count();
        struct pollfd pfd{fd, POLLIN, 0};
        int pr = ::poll(&pfd, 1, static_cast<int>(std::min<int64_t>(250, std::max<int64_t>(1, rem))));
        if (pr == 0) continue;
        if (pr < 0) {
            if (errno == EINTR) continue;
            break;
        }
        ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n > 0) {
            resp.append(buf, static_cast<size_t>(n));
        } else if (n == 0) {
            break;
        } else if (errno != EINTR && errno != EAGAIN && errno != EWOULDBLOCK) {
            break;
        }
    }
    ::close(fd);

    const size_t sep = resp.find("\r\n\r\n");
    if (sep == std::string::npos) return false;
    const size_t sp1 = resp.find(' ');
    if (sp1 == std::string::npos || sp1 > sep) return false;
    out_status = std::atoi(resp.c_str() + sp1 + 1);
    out_body   = resp.substr(sep + 4);
    return out_status > 0;
}

bool http_get_json(
    const WorkerSpec& spec, std::string_view path,
    int timeout_ms,
    int& out_status, std::string& out_body)
{
    return http_request_worker(spec, "GET", path, timeout_ms, timeout_ms, out_status, out_body);
}

bool http_post_worker(
    const WorkerSpec& spec, std::string_view path,
    int connect_timeout_ms, int io_timeout_ms,
    int& out_status, std::string& out_body)
{
    return http_request_worker(spec, "POST", path, connect_timeout_ms, io_timeout_ms, out_status, out_body);
}

bool http_post_json_worker(
    const WorkerSpec& spec, std::string_view path,
    std::string_view json_body,
    int connect_timeout_ms, int io_timeout_ms,
    int& out_status, std::string& out_body)
{
    return http_request_worker(spec, "POST", path, connect_timeout_ms, io_timeout_ms,
                               out_status, out_body, json_body, /*is_json_content=*/true);
}

// ============================================================================
// Worker Runtime State & POSIX Supervisor
// ============================================================================

struct WorkerNode {
    WorkerSpec             spec;
    std::atomic<int>       inflight{0};
    std::atomic<int64_t>   last_used_ts{0};
    std::atomic<int>       idle_sleep_sec{0};
    std::atomic<int>       sleep_level_cfg{1};
    std::mutex             sleep_wake_mu; // Lock order: ALWAYS sleep_wake_mu BEFORE gs.mu!
    pid_t                  child_pid = -1;
    int                    restart_count = 0;
    std::chrono::steady_clock::time_point next_spawn_at{};

    // Snapshot fields guarded by GatewayState::mu
    bool                     healthy           = false;
    bool                     sleeping          = false;
    int                      sleep_level       = 0;
    bool                     sleep_in_progress = false;
    int64_t                  created_ts        = 0;
    int                      active_requests   = 0;
    uint64_t                 kv_blocks_used    = 0;
    uint64_t                 kv_blocks_total   = 0;
    std::string              family;
    std::string              preset_live;
    int                      pp                = 1;
    int                      tp                = 1;
    bool                     vision            = false;
    std::vector<std::string> live_models;
    std::vector<std::string> live_loras;

    WorkerStatusView snapshot_locked() const {
        WorkerStatusView v;
        v.name            = spec.name;
        v.unix_socket     = spec.unix_socket;
        v.host            = spec.host;
        v.port            = spec.port;
        v.healthy         = healthy;
        v.sleeping        = sleeping;
        v.sleep_level     = sleep_level;
        v.last_used_ts    = last_used_ts.load(std::memory_order_relaxed);
        v.spawned         = spec.spawn;
        v.pid             = static_cast<int>(child_pid);
        v.created_ts      = created_ts;
        v.active_requests = active_requests;
        v.inflight_proxy  = inflight.load(std::memory_order_relaxed);
        v.kv_blocks_used  = kv_blocks_used;
        v.kv_blocks_total = kv_blocks_total;
        v.family          = family;
        v.preset          = !preset_live.empty() ? preset_live : spec.preset;
        v.pp              = pp;
        v.tp              = tp;
        v.vision          = vision;
        v.static_models   = spec.models;
        v.live_models     = live_models;
        v.live_loras      = live_loras;
        return v;
    }
};

struct GatewayState {
    GatewayConfig                             cfg;
    std::string                               default_server_bin;
    int64_t                                   boot_ts = 0;
    std::mutex                                mu;
    std::vector<std::shared_ptr<WorkerNode>>  workers;
};

std::string resolve_default_server_bin(const char* argv0) {
    namespace fs = std::filesystem;
    std::error_code ec;
    fs::path exe = fs::read_symlink("/proc/self/exe", ec);
    if (ec || exe.empty()) exe = fs::path(argv0 ? argv0 : "sybila_gateway");
    fs::path cand = exe.parent_path() / "sybila_server";
    if (fs::exists(cand, ec)) return cand.string();
    return "sybila_server";
}

bool spawn_worker_process(WorkerNode& node, const std::string& default_bin) {
    const auto argv_s = build_spawn_argv(node.spec, default_bin);
    if (argv_s.empty()) return false;

    if (node.spec.is_unix()) {
        namespace fs = std::filesystem;
        fs::path sp(node.spec.unix_socket);
        if (sp.has_parent_path()) {
            std::error_code ec;
            if (fs::create_directories(sp.parent_path(), ec)) {
                (void)::chmod(sp.parent_path().c_str(), 0700);
            }
        }
    }

    const std::string log_path = !node.spec.log_file.empty()
        ? node.spec.log_file
        : ("/tmp/sybila_worker_" + node.spec.name + ".log");

    // Pre-build argv BEFORE fork() so child executes ONLY async-signal-safe syscalls!
    std::vector<char*> cargv;
    cargv.reserve(argv_s.size() + 1);
    for (const auto& s : argv_s) cargv.push_back(const_cast<char*>(s.c_str()));
    cargv.push_back(nullptr);

    // Pre-build environment BEFORE fork() (no unsetenv/setenv/malloc in child!)
    std::vector<std::string> env_store;
    if (environ) {
        for (char** ep = environ; *ep != nullptr; ++ep) {
            std::string_view kv(*ep);
            if (kv.rfind("HIP_VISIBLE_DEVICES=", 0) == 0) continue;
            if (!node.spec.gpus.empty() && kv.rfind("ROCR_VISIBLE_DEVICES=", 0) == 0) continue;
            env_store.emplace_back(*ep);
        }
    }
    if (!node.spec.gpus.empty()) {
        env_store.push_back("ROCR_VISIBLE_DEVICES=" + node.spec.gpus);
    }
    std::vector<char*> cenvp;
    cenvp.reserve(env_store.size() + 1);
    for (auto& s : env_store) cenvp.push_back(s.data());
    cenvp.push_back(nullptr);

    const char* log_cstr = log_path.c_str();
    const char* bin_cstr = cargv[0];

    sigset_t block_all{}, old_mask{};
    sigemptyset(&block_all);
    sigaddset(&block_all, SIGINT);
    sigaddset(&block_all, SIGTERM);
    sigaddset(&block_all, SIGHUP);
    (void)::pthread_sigmask(SIG_BLOCK, &block_all, &old_mask);

    pid_t pid = ::fork();
    if (pid < 0) {
        (void)::pthread_sigmask(SIG_SETMASK, &old_mask, nullptr);
        std::fprintf(stderr, "[sybila_gateway] ERROR: fork() failed for worker '%s': %s\n",
                     node.spec.name.c_str(), std::strerror(errno));
        return false;
    }
    if (pid == 0) {
        // Child process: strictly async-signal-safe syscalls ONLY!
        ::signal(SIGINT, SIG_DFL);
        ::signal(SIGTERM, SIG_DFL);
        ::signal(SIGHUP, SIG_DFL);
        ::signal(SIGPIPE, SIG_DFL);
        (void)::pthread_sigmask(SIG_SETMASK, &old_mask, nullptr);
        (void)::setsid();

        int devnull = ::open("/dev/null", O_RDONLY | O_CLOEXEC);
        if (devnull >= 0) { ::dup2(devnull, STDIN_FILENO); ::close(devnull); }
        int logfd = ::open(log_cstr, O_WRONLY | O_CREAT | O_APPEND | O_NOFOLLOW | O_CLOEXEC, 0600);
        if (logfd >= 0) {
            struct stat lst{};
            if (::fstat(logfd, &lst) == 0 && S_ISREG(lst.st_mode)) {
                ::dup2(logfd, STDOUT_FILENO);
                ::dup2(logfd, STDERR_FILENO);
            }
            ::close(logfd);
        }

        // Close ALL inherited fds >= 3 cleanly via close_range (or fallback)
#ifdef SYS_close_range
        if (::syscall(SYS_close_range, 3U, ~0U, 0U) != 0)
#endif
        {
            const long max_fd = ::sysconf(_SC_OPEN_MAX);
            const int cap = (max_fd > 0 && max_fd < 65536) ? static_cast<int>(max_fd) : 4096;
            for (int fd = 3; fd < cap; ++fd) ::close(fd);
        }

        ::execve(bin_cstr, cargv.data(), cenvp.data());
        ::_exit(127);
    }

    (void)::pthread_sigmask(SIG_SETMASK, &old_mask, nullptr);
    node.child_pid = pid;
    std::fprintf(stderr,
        "[sybila_gateway] Spawned worker '%s' (PID=%d, %s, ROCR_VISIBLE_DEVICES=%s, log=%s)\n",
        node.spec.name.c_str(), static_cast<int>(pid),
        node.spec.url().c_str(),
        node.spec.gpus.empty() ? "<inherit>" : node.spec.gpus.c_str(),
        log_path.c_str());
    return true;
}

void stop_all_spawned_workers(GatewayState& gs) {
    struct KidInfo {
        std::string name;
        pid_t       pid;
        std::string unix_socket;
    };
    std::vector<KidInfo> kids;
    {
        std::lock_guard<std::mutex> lk(gs.mu);
        for (auto& wn : gs.workers) {
            if (wn->spec.spawn && wn->child_pid > 0) {
                kids.push_back({wn->spec.name, wn->child_pid, wn->spec.unix_socket});
                ::kill(-wn->child_pid, SIGTERM);
            }
        }
    }
    if (kids.empty()) return;
    std::fprintf(stderr, "[sybila_gateway] Sending SIGTERM to %zu spawned worker(s)...\n", kids.size());

    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(15);
    while (std::chrono::steady_clock::now() < deadline) {
        bool any_alive = false;
        for (auto& k : kids) {
            if (k.pid <= 0) continue;
            int st = 0;
            pid_t r = ::waitpid(k.pid, &st, WNOHANG);
            if (r == k.pid || (r < 0 && errno == ECHILD)) {
                k.pid = -1;
            } else {
                any_alive = true;
            }
        }
        if (!any_alive) break;
        std::this_thread::sleep_for(std::chrono::milliseconds(150));
    }

    for (auto& k : kids) {
        if (k.pid > 0) {
            std::fprintf(stderr, "[sybila_gateway] Worker '%s' (PID=%d) did not exit; sending SIGKILL\n",
                         k.name.c_str(), static_cast<int>(k.pid));
            ::kill(-k.pid, SIGKILL);
            int st = 0;
            (void)::waitpid(k.pid, &st, 0);
        }
        if (!k.unix_socket.empty()) {
            (void)::unlink(k.unix_socket.c_str());
        }
    }
}

void probe_single_worker(WorkerNode& wn, GatewayState& gs) {
    const int timeout_ms = gs.cfg.connect_timeout_ms;
    int st_h = 0;
    std::string body_h;
    const bool ok_h_raw = http_get_json(wn.spec, "/health", timeout_ms, st_h, body_h);
    bool ok_h = ok_h_raw && (st_h == 200);

    bool ok_m = false;
    std::vector<std::string> found_models;
    std::vector<std::string> found_loras;
    int64_t created_ts = 0;
    int act_req = 0, pp = 1, tp = 1;
    uint64_t kv_used = 0, kv_tot = 0;
    std::string family, preset_live;
    bool vision = false;
    bool sleeping = false;
    int sleep_lvl = 0;

    if (ok_h_raw && (st_h == 200 || st_h == 503)) {
        JsonValue jh;
        if (sybila::json::parse(body_h.data(), body_h.size(), jh, nullptr) && jh.is_object()) {
            if (const auto* j = jh.get("family"); j && j->is_string()) family = j->sval;
            if (const auto* j = jh.get("preset"); j && j->is_string()) preset_live = j->sval;
            if (const auto* j = jh.get("pp"); j && j->is_number()) pp = j->as_int(1);
            if (const auto* j = jh.get("tp"); j && j->is_number()) tp = j->as_int(1);
            if (const auto* j = jh.get("vision"); j && j->is_bool()) vision = j->bval;
            if (const auto* j = jh.get("active_requests"); j && j->is_number()) act_req = j->as_int(0);
            if (const auto* j = jh.get("kv_blocks_used"); j && j->is_number()) kv_used = j->as_u64(0);
            if (const auto* j = jh.get("kv_blocks_total"); j && j->is_number()) kv_tot = j->as_u64(0);
            if (const auto* j = jh.get("sleeping"); j && j->is_bool()) sleeping = j->bval;
            if (const auto* j = jh.get("sleep_level"); j && j->is_number()) sleep_lvl = j->as_int(0);
            if (const auto* j = jh.get("status"); j && j->is_string() && j->sval == "sleeping") {
                sleeping = true;
            }
            if (sleeping) {
                if (sleep_lvl <= 0) sleep_lvl = std::clamp(wn.sleep_level_cfg.load(std::memory_order_relaxed), 1, 2);
                ok_h = true; // Reachable sleeping worker (not crashed!) -> eligible for Auto-Wake
            } else {
                sleep_lvl = 0;
            }
            if (const auto* j = jh.get("model"); j && j->is_string() && !j->sval.empty()) {
                found_models.push_back(j->sval);
            }
            if (const auto* jl = jh.get("loras"); jl && jl->is_array()) {
                for (const auto& item : jl->aval) {
                    if (item.is_string() && !item.sval.empty()) found_loras.push_back(item.sval);
                }
            }
        }
    }

    if (ok_h) {
        int st_m = 0;
        std::string body_m;
        if (http_get_json(wn.spec, "/v1/models", timeout_ms, st_m, body_m)
            && st_m == 200) {
            JsonValue jm;
            if (sybila::json::parse(body_m.data(), body_m.size(), jm, nullptr) && jm.is_object()) {
                if (const auto* jd = jm.get("data"); jd && jd->is_array()) {
                    ok_m = true;
                    found_models.clear();
                    for (const auto& item : jd->aval) {
                        if (!item.is_object()) continue;
                        if (const auto* jid = item.get("id"); jid && jid->is_string() && !jid->sval.empty()) {
                            found_models.push_back(jid->sval);
                        }
                        if (created_ts == 0) {
                            if (const auto* jc = item.get("created"); jc && jc->is_number()) {
                                created_ts = jc->as_i64(0);
                            }
                        }
                    }
                }
            }
        }
    }

    bool transitioned = false;
    bool became_healthy = false;
    bool now_healthy  = ok_h && (ok_m || !found_models.empty() || !wn.spec.models.empty());
    {
        std::lock_guard<std::mutex> lk(gs.mu);
        transitioned       = (wn.healthy != now_healthy);
        became_healthy     = (!wn.healthy && now_healthy);
        wn.healthy         = now_healthy;
        wn.active_requests = act_req;
        wn.kv_blocks_used  = kv_used;
        wn.kv_blocks_total = kv_tot;
        wn.family          = family;
        wn.preset_live     = preset_live;
        wn.pp              = pp;
        wn.tp              = tp;
        wn.vision          = vision;
        if (!wn.sleep_in_progress) {
            if (now_healthy) {
                wn.sleeping    = sleeping;
                wn.sleep_level = sleeping ? sleep_lvl : 0;
            } else {
                wn.sleeping    = false;
                wn.sleep_level = 0;
            }
        }
        if (created_ts > 0) wn.created_ts = created_ts;
        if (now_healthy && !found_models.empty()) wn.live_models = found_models;
        if (now_healthy) wn.live_loras = found_loras;
        else wn.live_loras.clear();
    }
    if (became_healthy) {
        wn.last_used_ts.store(static_cast<int64_t>(std::time(nullptr)), std::memory_order_relaxed);
    }

    if (transitioned) {
        std::string mlist;
        for (size_t i = 0; i < found_models.size(); ++i) {
            if (i > 0) mlist += ",";
            mlist += found_models[i];
        }
        std::fprintf(stderr, "[sybila_gateway] Worker '%s' (%s) -> %s%s (models=[%s])\n",
                     wn.spec.name.c_str(), wn.spec.url().c_str(),
                     now_healthy ? "HEALTHY" : "UNHEALTHY",
                     (now_healthy && sleeping) ? " (SLEEPING)" : "",
                     mlist.c_str());
    }
}

// Single-flight sleep helper (Lock order: ALWAYS wn->sleep_wake_mu BEFORE gs.mu)
bool sleep_worker(
    const std::shared_ptr<WorkerNode>& wn,
    int level,
    bool is_auto,
    GatewayState& gs,
    int& out_up_status,
    std::string& out_err)
{
    out_up_status = 0;
    out_err.clear();
    level = std::clamp(level, 1, 2);

    std::lock_guard<std::mutex> wlk(wn->sleep_wake_mu);
    const int64_t now_ts = static_cast<int64_t>(std::time(nullptr));
    {
        std::lock_guard<std::mutex> lk(gs.mu);
        if (is_auto) {
            const int idle_sec = wn->idle_sleep_sec.load(std::memory_order_relaxed);
            const int64_t last_ts = wn->last_used_ts.load(std::memory_order_relaxed);
            if (idle_sec <= 0 || !wn->healthy || wn->sleeping || wn->active_requests > 0 ||
                wn->inflight.load(std::memory_order_acquire) > 0 ||
                last_ts <= 0 || (now_ts - last_ts) < idle_sec) {
                return false;
            }
        }
        wn->sleep_in_progress = true;
    }

    // Dekker re-check after setting sleep_in_progress: abort auto-sleep if a request just entered InflightGuard!
    if (is_auto && wn->inflight.load(std::memory_order_acquire) > 0) {
        std::lock_guard<std::mutex> lk(gs.mu);
        wn->sleep_in_progress = false;
        return false;
    }

    const std::string target_path = "/admin/sleep?level=" + std::to_string(level);
    std::string resp_body;
    const bool ok = http_post_worker(wn->spec, target_path, gs.cfg.connect_timeout_ms, 120000, out_up_status, resp_body)
                    && (out_up_status >= 200 && out_up_status < 300);

    {
        std::lock_guard<std::mutex> lk(gs.mu);
        wn->sleep_in_progress = false;
        if (ok) {
            wn->sleeping    = true;
            wn->sleep_level = level;
        }
    }

    if (!ok) {
        out_err = "Upstream worker '" + wn->spec.name + "' sleep failed (HTTP " + std::to_string(out_up_status) + ")";
        return false;
    }
    std::fprintf(stderr, "[sybila_gateway] %s worker '%s' (%s, level=%d)\n",
                 is_auto ? "Auto-slept idle" : "Slept",
                 wn->spec.name.c_str(), wn->spec.url().c_str(), level);
    return true;
}

// Single-flight wake helper: 10 concurrent requests on a sleeping worker trigger ONLY 1 POST /admin/wake_up!
bool wake_worker(
    const std::shared_ptr<WorkerNode>& wn,
    bool force,
    GatewayState& gs,
    int& out_up_status,
    std::string& out_err)
{
    out_up_status = 200;
    out_err.clear();

    if (!force) {
        std::lock_guard<std::mutex> lk(gs.mu);
        if (wn->healthy && !wn->sleeping && !wn->sleep_in_progress) return true;
    }

    std::lock_guard<std::mutex> wlk(wn->sleep_wake_mu);
    if (!force) {
        std::lock_guard<std::mutex> lk(gs.mu);
        if (wn->healthy && !wn->sleeping) return true;
        if (!wn->sleeping) {
            out_up_status = 503;
            out_err = "Worker '" + wn->spec.name + "' is not healthy";
            return false;
        }
    }

    std::string resp_body;
    const bool ok = http_post_worker(wn->spec, "/admin/wake_up", gs.cfg.connect_timeout_ms, 120000, out_up_status, resp_body)
                    && (out_up_status >= 200 && out_up_status < 300);
    if (!ok) {
        out_err = "Upstream worker '" + wn->spec.name + "' wake_up failed (HTTP " + std::to_string(out_up_status) + ")";
        return false;
    }

    const int64_t now_ts = static_cast<int64_t>(std::time(nullptr));
    wn->last_used_ts.store(now_ts, std::memory_order_relaxed);
    {
        std::lock_guard<std::mutex> lk(gs.mu);
        wn->sleeping    = false;
        wn->sleep_level = 0;
        wn->healthy     = true;
    }
    g_gateway_wake_events_total.fetch_add(1, std::memory_order_relaxed);
    std::fprintf(stderr, "[sybila_gateway] %s worker '%s' (%s)\n",
                 force ? "Woke" : "Auto-woke",
                 wn->spec.name.c_str(), wn->spec.url().c_str());
    return true;
}

bool reload_external_workers_from_config(GatewayState& gs, std::string& out_msg) {
    if (gs.cfg.config_path.empty()) {
        out_msg = "No --config file set; cannot reload";
        return false;
    }
    GatewayConfig fresh;
    std::string err;
    if (!load_gateway_config_file(gs.cfg.config_path, fresh, &err)) {
        out_msg = err;
        return false;
    }
    for (auto& w : fresh.workers) {
        if (w.api_key.empty() && !w.api_key_file.empty()) {
            if (!read_secret_file(w.api_key_file, w.api_key, &err)) {
                out_msg = err;
                return false;
            }
        }
    }

    // Preserve existing spawned children; hot-replace changed specs via fresh immutable WorkerNode (zero UAF/race!)
    std::vector<std::shared_ptr<WorkerNode>> next_list;
    std::vector<std::shared_ptr<WorkerNode>> to_spawn;
    {
        std::lock_guard<std::mutex> lk(gs.mu);
        for (const auto& w : fresh.workers) {
            std::shared_ptr<WorkerNode> keep;
            for (const auto& cur : gs.workers) {
                if (cur->spec.name == w.name &&
                    cur->spec.unix_socket == w.unix_socket &&
                    cur->spec.host == w.host &&
                    cur->spec.port == w.port &&
                    cur->spec.models == w.models &&
                    cur->spec.api_key == w.api_key &&
                    cur->spec.api_key_file == w.api_key_file) {
                    keep = cur;
                    break;
                }
            }
            if (keep) {
                keep->idle_sleep_sec.store(w.idle_sleep_sec, std::memory_order_relaxed);
                keep->sleep_level_cfg.store(w.sleep_level, std::memory_order_relaxed);
                next_list.push_back(std::move(keep));
            } else {
                auto node = std::make_shared<WorkerNode>();
                node->spec = w;
                node->last_used_ts.store(static_cast<int64_t>(std::time(nullptr)), std::memory_order_relaxed);
                node->idle_sleep_sec.store(w.idle_sleep_sec, std::memory_order_relaxed);
                node->sleep_level_cfg.store(w.sleep_level, std::memory_order_relaxed);
                if (node->spec.spawn) {
                    to_spawn.push_back(node);
                }
                next_list.push_back(std::move(node));
            }
        }
        gs.workers = std::move(next_list);
        if (!fresh.default_model.empty()) gs.cfg.default_model = fresh.default_model;
        gs.cfg.prefix_aware_routing = fresh.prefix_aware_routing;
        gs.cfg.prefix_imbalance_cap = fresh.prefix_imbalance_cap;
    }
    // Spawn outside gs.mu!
    for (auto& wn : to_spawn) {
        (void)spawn_worker_process(*wn, gs.default_server_bin);
    }

    // Probe immediately so /v1/models reflects changes without waiting 2s
    std::vector<std::shared_ptr<WorkerNode>> snap;
    {
        std::lock_guard<std::mutex> lk(gs.mu);
        snap = gs.workers;
    }
    for (auto& wn : snap) probe_single_worker(*wn, gs);
    out_msg = "Reloaded " + std::to_string(snap.size()) + " worker(s)";
    std::fprintf(stderr, "[sybila_gateway] %s from %s\n", out_msg.c_str(), gs.cfg.config_path.c_str());
    return true;
}

void supervisor_and_health_loop(GatewayState& gs) {
    while (!g_shutdown.load(std::memory_order_acquire)) {
        if (g_reload_req.exchange(false, std::memory_order_acq_rel)) {
            std::string msg;
            (void)reload_external_workers_from_config(gs, msg);
        }

        std::vector<std::shared_ptr<WorkerNode>> snap;
        {
            std::lock_guard<std::mutex> lk(gs.mu);
            snap = gs.workers;
        }

        const auto now = std::chrono::steady_clock::now();
        for (auto& wn : snap) {
            if (g_shutdown.load(std::memory_order_acquire)) break;

            // Reap / auto-restart crashed spawned workers
            if (wn->spec.spawn) {
                if (wn->child_pid > 0) {
                    int wstatus = 0;
                    pid_t r = ::waitpid(wn->child_pid, &wstatus, WNOHANG);
                    if (r == wn->child_pid || (r < 0 && errno == ECHILD)) {
                        std::fprintf(stderr, "[sybila_gateway] WARNING: Spawned worker '%s' (PID=%d) exited (status=%d)\n",
                                     wn->spec.name.c_str(), static_cast<int>(wn->child_pid), wstatus);
                        wn->child_pid = -1;
                        {
                            std::lock_guard<std::mutex> lk(gs.mu);
                            wn->healthy     = false;
                            wn->sleeping    = false;
                            wn->sleep_level = 0;
                        }
                        if (wn->spec.auto_restart) {
                            const int delay_s = std::min(10, 2 + wn->restart_count * 3);
                            wn->restart_count += 1;
                            wn->next_spawn_at = now + std::chrono::seconds(delay_s);
                        }
                    }
                }
                if (wn->child_pid <= 0 && wn->spec.auto_restart && now >= wn->next_spawn_at) {
                    (void)spawn_worker_process(*wn, gs.default_server_bin);
                }
            }

            probe_single_worker(*wn, gs);

            // Auto-Sleep Background Monitor: put idle workers to sleep when configured
            const int idle_sec = wn->idle_sleep_sec.load(std::memory_order_relaxed);
            if (idle_sec > 0) {
                const int64_t now_ts = static_cast<int64_t>(std::time(nullptr));
                const int64_t last_ts = wn->last_used_ts.load(std::memory_order_relaxed);
                bool should_sleep = false;
                {
                    std::lock_guard<std::mutex> lk(gs.mu);
                    should_sleep = wn->healthy && !wn->sleeping && !wn->sleep_in_progress &&
                                   wn->active_requests == 0 &&
                                   wn->inflight.load(std::memory_order_acquire) == 0 &&
                                   last_ts > 0 && (now_ts - last_ts) >= idle_sec;
                }
                if (should_sleep) {
                    int st = 0;
                    std::string serr;
                    const int lvl = wn->sleep_level_cfg.load(std::memory_order_relaxed);
                    if (!sleep_worker(wn, lvl, /*is_auto=*/true, gs, st, serr) && !serr.empty()) {
                        std::fprintf(stderr, "[sybila_gateway] WARNING: %s\n", serr.c_str());
                    }
                }
            }
        }

        const int sleep_ms = std::clamp(gs.cfg.health_interval_ms, 250, 60000);
        for (int s = 0; s < sleep_ms && !g_shutdown.load(std::memory_order_acquire); s += 100) {
            if (g_reload_req.load(std::memory_order_acquire)) break;
            std::this_thread::sleep_for(std::chrono::milliseconds(std::min(100, sleep_ms - s)));
        }
    }
}

// ============================================================================
// Zero-Buffering Raw HTTP/1.1 + SSE Proxy Forwarder
// ============================================================================

struct InflightGuard {
    std::shared_ptr<WorkerNode> node;
    explicit InflightGuard(std::shared_ptr<WorkerNode> n) : node(std::move(n)) {
        if (node) {
            node->inflight.fetch_add(1, std::memory_order_acq_rel);
            node->last_used_ts.store(static_cast<int64_t>(std::time(nullptr)), std::memory_order_relaxed);
        }
    }
    ~InflightGuard() {
        if (node) {
            node->last_used_ts.store(static_cast<int64_t>(std::time(nullptr)), std::memory_order_relaxed);
            node->inflight.fetch_sub(1, std::memory_order_acq_rel);
        }
    }
};

void proxy_request_to_worker(int client_fd, const HttpReq& req, const std::shared_ptr<WorkerNode>& wn, GatewayState& gs) {
    int up_fd = connect_worker(wn->spec, gs.cfg.connect_timeout_ms);
    if (up_fd < 0) {
        send_error_json(client_fd, 502, "Failed connecting to upstream worker '" + wn->spec.name + "'", "upstream_error");
        return;
    }

    // Build clean forwarded HTTP/1.1 request (strip client Authorization, x-api-key & internal SHM headers, rewrite Host)
    const std::string_view bv = req.body_view();
    sybila::ipc::ShmBuffer chunked_shm;
    int pass_fd = -1;
    if (wn->spec.is_unix() && gs.cfg.shm_threshold_bytes > 0 && bv.size() >= gs.cfg.shm_threshold_bytes) {
        if (req.shm_body.valid() && req.shm_body.is_sealed()) {
            pass_fd = req.shm_body.fd();
        } else if (chunked_shm.create_writable(bv.size(), "sybila_chunk")) {
            std::memcpy(chunked_shm.mutable_data(), bv.data(), bv.size());
            if (chunked_shm.seal_readonly()) pass_fd = chunked_shm.fd();
        }
    }

    std::string out_hdr;
    out_hdr.reserve(512 + req.raw_headers.size() * 64);
    out_hdr += req.method + " " + req.target + " HTTP/1.1\r\n";
    out_hdr += "Host: " + worker_host_header(wn->spec) + "\r\n";
    out_hdr += "Connection: close\r\n";
    for (const auto& [k, v] : req.raw_headers) {
        const std::string kl = to_lower_ascii(k);
        if (kl == "host" || kl == "connection" || kl == "authorization" || kl == "x-api-key" ||
            kl == "transfer-encoding" || kl == "content-length" || kl == "expect" ||
            kl == "keep-alive" || kl == "proxy-connection" || kl == "proxy-authorization" ||
            kl == "te" || kl == "trailer" || kl == "upgrade" ||
            kl == "x-sybila-body-fd" || kl == "x-sybila-body-size") {
            continue;
        }
        out_hdr += k + ": " + v + "\r\n";
    }
    if (!wn->spec.api_key.empty()) {
        out_hdr += "Authorization: Bearer " + wn->spec.api_key + "\r\n";
        if (req.path == "/v1/messages" || req.headers_lc.find("x-api-key") != req.headers_lc.end()) {
            out_hdr += "x-api-key: " + wn->spec.api_key + "\r\n";
        }
    }
    if (pass_fd >= 0) {
        out_hdr += "X-Sybila-Body-Fd: 1\r\n";
        out_hdr += "X-Sybila-Body-Size: " + std::to_string(bv.size()) + "\r\n";
        out_hdr += "Content-Length: 0\r\n";
    } else if (!bv.empty()) {
        out_hdr += "Content-Length: " + std::to_string(bv.size()) + "\r\n";
    }
    out_hdr += "\r\n";

    bool sent_ok = false;
    if (pass_fd >= 0) {
        sent_ok = sybila::ipc::send_all_with_fd(up_fd, out_hdr.data(), out_hdr.size(), pass_fd, &g_shutdown);
        if (sent_ok) {
            g_shm_tx_transfers.fetch_add(1, std::memory_order_relaxed);
            g_shm_tx_bytes.fetch_add(static_cast<uint64_t>(bv.size()), std::memory_order_relaxed);
        }
    } else {
        sent_ok = send_all(up_fd, out_hdr) && (bv.empty() || send_all(up_fd, bv));
    }
    if (!sent_ok) {
        ::close(up_fd);
        send_error_json(client_fd, 502, "Failed sending request to upstream worker '" + wn->spec.name + "'", "upstream_error");
        return;
    }

    // Stream raw upstream HTTP response bytes (normal JSON OR SSE text/event-stream) immediately with zero buffering!
    char buf[16384];
    bool sent_any = false;
    while (!g_shutdown.load(std::memory_order_acquire)) {
        struct pollfd pfds[2];
        pfds[0] = {up_fd, POLLIN, 0};
        pfds[1] = {client_fd, POLLRDHUP | POLLERR | POLLHUP, 0};
        int pr = ::poll(pfds, 2, 1000);
        if (pr == 0) continue;
        if (pr < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (pfds[1].revents & (POLLERR | POLLHUP | POLLRDHUP)) {
            // Client disconnected -> close upstream immediately so worker cancels stream!
            break;
        }
        if (pfds[0].revents & (POLLERR | POLLNVAL)) {
            break;
        }
        if (pfds[0].revents & (POLLIN | POLLHUP)) {
            ssize_t n = ::recv(up_fd, buf, sizeof(buf), 0);
            if (n > 0) {
                sent_any = true;
                if (!send_all(client_fd, buf, static_cast<size_t>(n))) break;
            } else if (n == 0) {
                break;
            } else if (errno != EINTR && errno != EAGAIN && errno != EWOULDBLOCK) {
                break;
            }
        }
    }

    ::close(up_fd);
    if (!sent_any) {
        send_error_json(client_fd, 502, "Empty response from upstream worker '" + wn->spec.name + "'", "upstream_error");
    }
}

// ============================================================================
// HTTP Route Dispatch
// ============================================================================

void handle_client(int fd, GatewayState& gs) {
    int one = 1;
    (void)::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
    struct timeval tv{300, 0};
    (void)::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    (void)::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));

    HttpReq req;
    std::string raw_hdr_buf;
    size_t body_cur = 0;
    bool is_chunked = false;
    size_t content_len = 0;
    int err_code = 400;
    std::string err_msg;
    if (!read_http_headers(fd, req, raw_hdr_buf, body_cur, is_chunked, content_len, err_code, err_msg)) {
        send_error_json(fd, err_code, err_msg);
        ::close(fd);
        return;
    }

    if (req.method == "OPTIONS") {
        send_json_response(fd, 204, "");
        ::close(fd);
        return;
    }

    const bool peer_local = is_loopback_peer(fd);
    const bool is_authed  = check_gateway_auth(req.headers_lc, gs.cfg.api_key);

    // Snapshot workers & routing config once under lock (zero reload race!)
    std::vector<std::shared_ptr<WorkerNode>> nodes;
    std::vector<WorkerStatusView> views;
    std::string default_model_snap;
    bool prefix_routing_snap = true;
    int  prefix_cap_snap     = 2;
    {
        std::lock_guard<std::mutex> lk(gs.mu);
        nodes = gs.workers;
        default_model_snap  = gs.cfg.default_model;
        prefix_routing_snap = gs.cfg.prefix_aware_routing;
        prefix_cap_snap     = gs.cfg.prefix_imbalance_cap;
        views.reserve(nodes.size());
        for (const auto& wn : nodes) views.push_back(wn->snapshot_locked());
    }

    if (req.method == "GET" && req.path == "/health") {
        int healthy_cnt = 0;
        for (const auto& v : views) if (v.healthy) ++healthy_cnt;
        // Public unauthenticated /health returns minimal liveness only (hides socket paths, PIDs, KV stats!)
        if (!is_authed && !peer_local) {
            std::string b = "{\"status\":" + json_quote(healthy_cnt > 0 ? "ok" : "degraded") +
                            ",\"healthy_workers\":" + std::to_string(healthy_cnt) +
                            ",\"total_workers\":" + std::to_string(views.size()) + "}";
            send_json_response(fd, healthy_cnt > 0 ? 200 : 503, b);
            ::close(fd);
            return;
        }
        const auto models = aggregate_healthy_models(views, gs.boot_ts);

        std::string b = "{\"status\":" + json_quote(healthy_cnt > 0 ? "ok" : "degraded") +
                        ",\"role\":\"sybila_gateway\""
                        ",\"port\":" + std::to_string(gs.cfg.port) +
                        ",\"healthy_workers\":" + std::to_string(healthy_cnt) +
                        ",\"total_workers\":" + std::to_string(views.size()) +
                        ",\"prefix_aware_routing\":" + (prefix_routing_snap ? "true" : "false") +
                        ",\"prefix_imbalance_cap\":" + std::to_string(prefix_cap_snap) +
                        ",\"requests_total\":" + std::to_string(g_gateway_requests_total.load(std::memory_order_relaxed)) +
                        ",\"prefix_sticky_hits_total\":" + std::to_string(g_gateway_prefix_sticky_hits_total.load(std::memory_order_relaxed)) +
                        ",\"wake_events_total\":" + std::to_string(g_gateway_wake_events_total.load(std::memory_order_relaxed)) +
                        ",\"shm_threshold_bytes\":" + std::to_string(gs.cfg.shm_threshold_bytes) +
                        ",\"shm_tx_transfers\":" + std::to_string(g_shm_tx_transfers.load(std::memory_order_relaxed)) +
                        ",\"shm_tx_bytes\":" + std::to_string(g_shm_tx_bytes.load(std::memory_order_relaxed)) +
                        ",\"models\":[";
        for (size_t i = 0; i < models.size(); ++i) {
            if (i > 0) b += ",";
            b += json_quote(models[i].id);
        }
        b += "],\"workers\":[";
        for (size_t i = 0; i < views.size(); ++i) {
            const auto& v = views[i];
            if (i > 0) b += ",";
            b += "{\"name\":" + json_quote(v.name) +
                 ",\"transport\":" + json_quote(v.is_unix() ? "unix" : "tcp") +
                 ",\"url\":" + json_quote(v.url()) +
                 ",\"healthy\":" + (v.healthy ? "true" : "false") +
                 ",\"sleeping\":" + (v.sleeping ? "true" : "false") +
                 ",\"sleep_level\":" + std::to_string(v.sleep_level) +
                 ",\"last_used_ts\":" + std::to_string(v.last_used_ts) +
                 ",\"idle_sleep_sec\":" + std::to_string(nodes[i]->idle_sleep_sec.load(std::memory_order_relaxed)) +
                 ",\"spawned\":" + (v.spawned ? "true" : "false");
            if (v.pid > 0) b += ",\"pid\":" + std::to_string(v.pid);
            b += ",\"family\":" + json_quote(v.family) +
                 ",\"preset\":" + json_quote(v.preset) +
                 ",\"pp\":" + std::to_string(v.pp) +
                 ",\"tp\":" + std::to_string(v.tp) +
                 ",\"vision\":" + (v.vision ? "true" : "false") +
                 ",\"active_requests\":" + std::to_string(v.active_requests) +
                 ",\"inflight_proxy\":" + std::to_string(v.inflight_proxy) +
                 ",\"kv_blocks_used\":" + std::to_string(v.kv_blocks_used) +
                 ",\"kv_blocks_total\":" + std::to_string(v.kv_blocks_total) +
                 ",\"models\":[";
            const auto& ml = !v.live_models.empty() ? v.live_models : v.static_models;
            for (size_t k = 0; k < ml.size(); ++k) {
                if (k > 0) b += ",";
                b += json_quote(ml[k]);
            }
            b += "],\"loras\":[";
            for (size_t k = 0; k < v.live_loras.size(); ++k) {
                if (k > 0) b += ",";
                b += json_quote(v.live_loras[k]);
            }
            b += "]}";
        }
        b += "]}";
        send_json_response(fd, healthy_cnt > 0 ? 200 : 503, b);
        ::close(fd);
        return;
    }

    // Aggregated Prometheus GET /metrics (requires auth if api_key is set, except loopback 127.0.0.1/::1 scrape)
    if (req.method == "GET" && req.path == "/metrics") {
        if (!is_authed && !peer_local) {
            send_error_json(fd, 401, "Invalid or missing API key", "authentication_error");
            ::close(fd);
            return;
        }
        std::vector<WorkerMetricsSample> samples;
        samples.reserve(nodes.size());
        const int scrape_timeout_ms = std::min(gs.cfg.connect_timeout_ms, 2000);
        for (size_t i = 0; i < nodes.size(); ++i) {
            if (!views[i].healthy) continue;
            int st = 0;
            std::string body_m;
            if (http_get_json(nodes[i]->spec, "/metrics", scrape_timeout_ms, st, body_m) && st == 200) {
                samples.push_back(WorkerMetricsSample{nodes[i]->spec.name, std::move(body_m)});
            }
        }
        GatewayMetricsSnapshot gw_snap;
        gw_snap.requests_total           = g_gateway_requests_total.load(std::memory_order_relaxed);
        gw_snap.prefix_sticky_hits_total = g_gateway_prefix_sticky_hits_total.load(std::memory_order_relaxed);
        gw_snap.wake_events_total        = g_gateway_wake_events_total.load(std::memory_order_relaxed);
        const std::string prom_text = merge_worker_prometheus_metrics(samples, views, gw_snap);
        send_text_response(fd, 200, "text/plain; version=0.0.4; charset=utf-8", prom_text);
        ::close(fd);
        return;
    }

    // AUTH GATE STRICTLY BEFORE READING ANY REQUEST BODY (blocks pre-auth 512 MiB memfd OOM DoS!)
    if (!is_authed) {
        send_error_json(fd, 401, "Invalid or missing API key", "authentication_error");
        ::close(fd);
        return;
    }

    if (req.method == "GET" && (req.path == "/v1/models" || req.path == "/v1/models/")) {
        const auto models = aggregate_healthy_models(views, gs.boot_ts);
        std::string b = "{\"object\":\"list\",\"data\":[";
        for (size_t i = 0; i < models.size(); ++i) {
            if (i > 0) b += ",";
            b += "{\"id\":" + json_quote(models[i].id) +
                 ",\"object\":\"model\",\"created\":" + std::to_string(models[i].created) +
                 ",\"owned_by\":" + json_quote(models[i].owned_by) + "}";
        }
        b += "]}";
        send_json_response(fd, 200, b);
        ::close(fd);
        return;
    }

    if (req.method == "GET" && req.path.rfind("/v1/models/", 0) == 0) {
        const std::string want = req.path.substr(11);
        const auto models = aggregate_healthy_models(views, gs.boot_ts);
        for (const auto& m : models) {
            if (m.id == want || to_lower_ascii(m.id) == to_lower_ascii(want)) {
                std::string b = "{\"id\":" + json_quote(m.id) +
                                ",\"object\":\"model\",\"created\":" + std::to_string(m.created) +
                                ",\"owned_by\":" + json_quote(m.owned_by) + "}";
                send_json_response(fd, 200, b);
                ::close(fd);
                return;
            }
        }
        send_error_json(fd, 404, "Model not found", "model_not_found");
        ::close(fd);
        return;
    }

    if (req.method == "POST" && req.path == "/admin/reload") {
        if (!peer_local) {
            send_error_json(fd, 403, "Admin reload is restricted to localhost loopback", "permission_error");
            ::close(fd);
            return;
        }
        std::string msg;
        if (reload_external_workers_from_config(gs, msg)) {
            send_json_response(fd, 200, "{\"status\":\"ok\",\"message\":" + json_quote(msg) + "}");
        } else {
            send_error_json(fd, 400, msg);
        }
        ::close(fd);
        return;
    }

    if (req.method == "POST" && req.path == "/admin/sleep") {
        if (!peer_local) {
            send_error_json(fd, 403, "Admin sleep is restricted to localhost loopback", "permission_error");
            ::close(fd);
            return;
        }
        const auto wname_opt = parse_query_param(req.target, "worker");
        if (!wname_opt.has_value() || !is_safe_worker_name(*wname_opt)) {
            send_error_json(fd, 400, "Missing or invalid ?worker=<name> query parameter");
            ::close(fd);
            return;
        }
        std::shared_ptr<WorkerNode> target_wn;
        for (const auto& wn : nodes) {
            if (wn->spec.name == *wname_opt) { target_wn = wn; break; }
        }
        if (!target_wn) {
            send_error_json(fd, 404, "Worker not found: " + *wname_opt, "not_found");
            ::close(fd);
            return;
        }
        int level = target_wn->sleep_level_cfg.load(std::memory_order_relaxed);
        if (const auto lvl_opt = parse_query_param(req.target, "level"); lvl_opt.has_value() && !lvl_opt->empty()) {
            if (*lvl_opt == "1") level = 1;
            else if (*lvl_opt == "2") level = 2;
            else {
                send_error_json(fd, 400, "Invalid ?level=<1|2> query parameter");
                ::close(fd);
                return;
            }
        }
        int up_st = 0;
        std::string serr;
        if (sleep_worker(target_wn, level, /*is_auto=*/false, gs, up_st, serr)) {
            send_json_response(fd, 200,
                "{\"status\":\"ok\",\"worker\":" + json_quote(target_wn->spec.name) +
                ",\"sleeping\":true,\"sleep_level\":" + std::to_string(level) + "}");
        } else {
            send_error_json(fd, (up_st >= 400 && up_st < 600) ? up_st : 502, serr, "upstream_error");
        }
        ::close(fd);
        return;
    }

    if (req.method == "POST" && req.path == "/admin/wake_up") {
        if (!peer_local) {
            send_error_json(fd, 403, "Admin wake_up is restricted to localhost loopback", "permission_error");
            ::close(fd);
            return;
        }
        const auto wname_opt = parse_query_param(req.target, "worker");
        if (!wname_opt.has_value() || !is_safe_worker_name(*wname_opt)) {
            send_error_json(fd, 400, "Missing or invalid ?worker=<name> query parameter");
            ::close(fd);
            return;
        }
        std::shared_ptr<WorkerNode> target_wn;
        for (const auto& wn : nodes) {
            if (wn->spec.name == *wname_opt) { target_wn = wn; break; }
        }
        if (!target_wn) {
            send_error_json(fd, 404, "Worker not found: " + *wname_opt, "not_found");
            ::close(fd);
            return;
        }
        int up_st = 0;
        std::string werr;
        if (wake_worker(target_wn, /*force=*/true, gs, up_st, werr)) {
            send_json_response(fd, 200,
                "{\"status\":\"ok\",\"worker\":" + json_quote(target_wn->spec.name) +
                ",\"sleeping\":false,\"sleep_level\":0}");
        } else {
            send_error_json(fd, (up_st >= 400 && up_st < 600) ? up_st : 502, werr, "upstream_error");
        }
        ::close(fd);
        return;
    }

    if (req.method == "GET" && req.path == "/admin/lora/list") {
        if (!peer_local) {
            send_error_json(fd, 403, "Admin LoRA endpoints are restricted to localhost loopback", "permission_error");
            ::close(fd);
            return;
        }
        const auto wname_opt = parse_query_param(req.target, "worker");
        std::string b = "{\"workers\":[";
        bool first = true;
        for (size_t i = 0; i < nodes.size(); ++i) {
            if (wname_opt && !wname_opt->empty() && nodes[i]->spec.name != *wname_opt) continue;
            if (!views[i].healthy) continue;
            int st = 0;
            std::string body_l;
            if (http_get_json(nodes[i]->spec, "/admin/lora/list", gs.cfg.connect_timeout_ms, st, body_l) && st == 200) {
                if (!first) b.push_back(',');
                first = false;
                b += "{\"worker\":" + json_quote(nodes[i]->spec.name) + ",\"data\":" + body_l + "}";
            }
        }
        b += "]}";
        send_json_response(fd, 200, b);
        ::close(fd);
        return;
    }

    if (req.method == "POST" && (req.path == "/admin/lora/load" || req.path == "/admin/lora/unload")) {
        if (!peer_local) {
            send_error_json(fd, 403, "Admin LoRA endpoints are restricted to localhost loopback", "permission_error");
            ::close(fd);
            return;
        }
        BodyBudgetGuard budget;
        if (!read_http_body(fd, req, raw_hdr_buf, body_cur, is_chunked, content_len,
                            0, budget, err_code, err_msg)) {
            send_error_json(fd, err_code, err_msg);
            ::close(fd);
            return;
        }
        const std::string_view bv = req.body_view();
        std::string want_worker = parse_query_param(req.target, "worker").value_or("");
        std::string want_model;
        if (!bv.empty()) {
            JsonValue bj;
            if (sybila::json::parse(bv.data(), bv.size(), bj, nullptr) && bj.is_object()) {
                if (want_worker.empty()) {
                    if (const auto* jw = bj.get("worker"); jw && jw->is_string()) want_worker = jw->sval;
                }
                if (const auto* jm = bj.get("model"); jm && jm->is_string()) want_model = jm->sval;
            }
        }
        std::shared_ptr<WorkerNode> target_wn;
        if (!want_worker.empty()) {
            for (const auto& wn : nodes) {
                if (wn->spec.name == want_worker) { target_wn = wn; break; }
            }
        } else if (!want_model.empty()) {
            const int idx = select_worker_for_model(views, want_model, default_model_snap, 0);
            if (idx >= 0) target_wn = nodes[static_cast<size_t>(idx)];
        } else {
            int healthy_idx = -1, healthy_cnt = 0;
            for (size_t i = 0; i < views.size(); ++i) {
                if (views[i].healthy) { healthy_idx = static_cast<int>(i); ++healthy_cnt; }
            }
            if (healthy_cnt == 1) target_wn = nodes[static_cast<size_t>(healthy_idx)];
        }
        if (!target_wn) {
            send_error_json(fd, 400, "Specify target ?worker=<name> or JSON {\"worker\":\"...\"} / {\"model\":\"...\"}");
            ::close(fd);
            return;
        }
        int up_st = 0;
        std::string up_body;
        if (!http_post_json_worker(target_wn->spec, req.target, bv, gs.cfg.connect_timeout_ms, 120000, up_st, up_body)) {
            send_error_json(fd, 502, "Failed forwarding " + req.path + " to worker '" + target_wn->spec.name + "'", "upstream_error");
            ::close(fd);
            return;
        }
        // Immediately refresh /health & /v1/models so gateway routes the hot-loaded/unloaded LoRA in <1ms!
        probe_single_worker(*target_wn, gs);
        send_json_response(fd, (up_st >= 100 && up_st < 600) ? up_st : 200, up_body);
        ::close(fd);
        return;
    }

    // Strict allowlist of forwarded inference routes (OpenAI Chat/Completions/Responses, Anthropic Messages, Tokenize/Detokenize)
    if (is_allowed_inference_route(req.method, req.path)) {
        g_gateway_requests_total.fetch_add(1, std::memory_order_relaxed);
        BodyBudgetGuard budget;
        if (!read_http_body(fd, req, raw_hdr_buf, body_cur, is_chunked, content_len,
                            gs.cfg.shm_threshold_bytes, budget, err_code, err_msg)) {
            send_error_json(fd, err_code, err_msg);
            ::close(fd);
            return;
        }
        const std::string_view bv = req.body_view();
        const auto model_opt = extract_json_model_field(bv);
        const std::string model_id = model_opt.value_or("");
        uint64_t prefix_hash = prefix_routing_snap ? extract_json_prefix_hash(bv) : 0ULL;
        if (prefix_hash != 0ULL && model_id.find(':') != std::string::npos) {
            prefix_hash = rendezvous_score(model_id, prefix_hash);
        }

        bool saw_unhealthy = false;
        bool sticky_hit    = false;
        bool needs_wake    = false;
        const uint64_t cur = g_rr_cursor.fetch_add(1, std::memory_order_relaxed);
        const int idx = select_worker_for_model(
            views, model_id, default_model_snap, cur,
            &saw_unhealthy, prefix_hash, prefix_cap_snap, &sticky_hit, &needs_wake);
        if (idx < 0) {
            if (saw_unhealthy) {
                send_error_json(fd, 503,
                    "Model '" + model_id + "' worker is starting or currently unhealthy",
                    "service_unavailable");
            } else {
                const auto avail = aggregate_healthy_models(views, gs.boot_ts);
                std::string avail_s;
                for (size_t i = 0; i < avail.size(); ++i) {
                    if (i > 0) avail_s += ", ";
                    avail_s += avail[i].id;
                }
                send_error_json(fd, 404,
                    "Unknown model. Available models: [" + avail_s + "]",
                    "model_not_found");
            }
            ::close(fd);
            return;
        }

        if (sticky_hit) {
            g_gateway_prefix_sticky_hits_total.fetch_add(1, std::memory_order_relaxed);
        }

        const auto& target_wn = nodes[static_cast<size_t>(idx)];
        // Hold InflightGuard BEFORE auto-wake check so background auto-sleep sees inflight > 0!
        InflightGuard guard(target_wn);

        bool check_wake = needs_wake;
        if (!check_wake) {
            std::lock_guard<std::mutex> lk(gs.mu);
            check_wake = target_wn->sleeping || target_wn->sleep_in_progress;
        }
        if (check_wake) {
            int up_st = 0;
            std::string werr;
            if (!wake_worker(target_wn, /*force=*/false, gs, up_st, werr)) {
                send_error_json(fd, 503,
                    werr.empty() ? ("Worker '" + target_wn->spec.name + "' failed to wake up") : werr,
                    "service_unavailable");
                ::close(fd);
                return;
            }
        }

        if (gs.cfg.verbose) {
            std::fprintf(stderr, "[sybila_gateway] %s %s model=%s prefix=0x%llx sticky=%d wake=%d -> worker '%s' (%s)\n",
                         req.method.c_str(), req.path.c_str(),
                         model_id.c_str(),
                         static_cast<unsigned long long>(prefix_hash),
                         sticky_hit ? 1 : 0,
                         check_wake ? 1 : 0,
                         target_wn->spec.name.c_str(),
                         target_wn->spec.url().c_str());
        }
        proxy_request_to_worker(fd, req, target_wn, gs);
        ::close(fd);
        return;
    }

    send_error_json(fd, 404, "Endpoint not found");
    ::close(fd);
}

void send_gateway_busy_nonblocking(int fd) {
    // Non-blocking single-shot 503 so accept thread NEVER freezes on a slow peer!
    static constexpr const char kBusyResp[] =
        "HTTP/1.1 503 Service Unavailable\r\n"
        "Content-Type: application/json; charset=utf-8\r\n"
        "X-Content-Type-Options: nosniff\r\n"
        "Content-Security-Policy: default-src 'none'; frame-ancestors 'none'\r\n"
        "Content-Length: 74\r\n"
        "Connection: close\r\n\r\n"
        "{\"error\":{\"message\":\"Gateway busy\",\"type\":\"server_error\",\"code\":503}}";
    (void)::send(fd, kBusyResp, sizeof(kBusyResp) - 1, MSG_NOSIGNAL | MSG_DONTWAIT);
}

} // namespace

int main(int argc, char** argv) {
    ::signal(SIGPIPE, SIG_IGN);
    {
        struct sigaction sa_term{};
        sa_term.sa_handler = on_term_signal;
        sigemptyset(&sa_term.sa_mask);
        sa_term.sa_flags = 0; // no SA_RESTART so poll/accept returns promptly
        ::sigaction(SIGINT,  &sa_term, nullptr);
        ::sigaction(SIGTERM, &sa_term, nullptr);

        struct sigaction sa_hup{};
        sa_hup.sa_handler = on_hup_signal;
        sigemptyset(&sa_hup.sa_mask);
        sa_hup.sa_flags = 0;
        ::sigaction(SIGHUP, &sa_hup, nullptr);
    }

    GatewayState gs;
    gs.boot_ts = static_cast<int64_t>(std::time(nullptr));

    bool show_help = false;
    std::string err;
    if (!parse_gateway_args(argc, argv, gs.cfg, show_help, &err)) {
        std::fprintf(stderr, "[sybila_gateway] ERROR: %s\n", err.c_str());
        return 1;
    }
    if (show_help) {
        print_usage(argv[0]);
        return 0;
    }

    gs.default_server_bin = !gs.cfg.worker_binary.empty()
        ? gs.cfg.worker_binary
        : resolve_default_server_bin(argv[0]);

    // Initialize worker nodes + spawn any configured --spawn children
    for (const auto& ws : gs.cfg.workers) {
        auto node = std::make_shared<WorkerNode>();
        node->spec = ws;
        node->last_used_ts.store(gs.boot_ts, std::memory_order_relaxed);
        node->idle_sleep_sec.store(ws.idle_sleep_sec, std::memory_order_relaxed);
        node->sleep_level_cfg.store(ws.sleep_level, std::memory_order_relaxed);
        if (node->spec.spawn) {
            (void)spawn_worker_process(*node, gs.default_server_bin);
        }
        gs.workers.push_back(std::move(node));
    }

    // Initial synchronous probe so attached workers show up immediately on boot!
    for (auto& wn : gs.workers) probe_single_worker(*wn, gs);

    // Start background health & supervisor thread
    std::thread sup_thread([&]() { supervisor_and_health_loop(gs); });

    // Bind TCP listening socket (SOCK_CLOEXEC so children never inherit lfd!)
    int lfd = ::socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
    if (lfd < 0) {
        std::fprintf(stderr, "[sybila_gateway] ERROR: socket() failed: %s\n", std::strerror(errno));
        g_shutdown.store(true);
        sup_thread.join();
        stop_all_spawned_workers(gs);
        return 1;
    }
    int one = 1;
    (void)::setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));

    struct sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port   = htons(static_cast<uint16_t>(gs.cfg.port));
    if (::inet_pton(AF_INET, gs.cfg.host.c_str(), &addr.sin_addr) != 1) {
        std::fprintf(stderr, "[sybila_gateway] ERROR: Invalid bind host '%s'\n", gs.cfg.host.c_str());
        ::close(lfd);
        g_shutdown.store(true);
        sup_thread.join();
        stop_all_spawned_workers(gs);
        return 1;
    }
    if (::bind(lfd, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) != 0 ||
        ::listen(lfd, 256) != 0) {
        std::fprintf(stderr, "[sybila_gateway] ERROR: bind/listen %s:%d failed: %s\n",
                     gs.cfg.host.c_str(), gs.cfg.port, std::strerror(errno));
        ::close(lfd);
        g_shutdown.store(true);
        sup_thread.join();
        stop_all_spawned_workers(gs);
        return 1;
    }
    g_listen_fd.store(lfd, std::memory_order_release);

    std::fprintf(stderr,
        "[sybila_gateway] Listening on http://%s:%d (workers=%zu, auth=%s, http_workers=%d, health=%dms)\n",
        gs.cfg.host.c_str(), gs.cfg.port, gs.workers.size(),
        gs.cfg.api_key.empty() ? "open" : "bearer",
        gs.cfg.http_workers, gs.cfg.health_interval_ms);

    {
        sybila::http_detail::BoundedSocketWorkerPool pool(
            gs.cfg.http_workers, kMaxQueuedConns, "sybila_gateway",
            [&gs](int fd) { handle_client(fd, gs); },
            send_gateway_busy_nonblocking);
        while (!g_shutdown.load(std::memory_order_acquire)) {
            struct pollfd lpfd{lfd, POLLIN, 0};
            int pr = ::poll(&lpfd, 1, 250);
            if (pr == 0) continue;
            if (pr < 0) {
                if (errno == EINTR) continue;
                if (g_shutdown.load(std::memory_order_acquire)) break;
                continue;
            }
            struct sockaddr_in caddr{};
            socklen_t clen = sizeof(caddr);
            int cfd = ::accept4(lfd, reinterpret_cast<struct sockaddr*>(&caddr), &clen, SOCK_CLOEXEC);
            if (cfd < 0) {
                if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) continue;
                if (errno == EMFILE || errno == ENFILE) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(50));
                    continue;
                }
                if (g_shutdown.load(std::memory_order_acquire)) break;
                continue;
            }
            pool.enqueue(cfd);
        }
        pool.stop();
    }

    int rem = g_listen_fd.exchange(-1, std::memory_order_acq_rel);
    if (rem >= 0) ::close(rem);

    g_shutdown.store(true, std::memory_order_release);
    if (sup_thread.joinable()) sup_thread.join();
    stop_all_spawned_workers(gs);
    std::fprintf(stderr, "[sybila_gateway] Clean shutdown complete.\n");
    return 0;
}
