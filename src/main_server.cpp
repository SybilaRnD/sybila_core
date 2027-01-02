#include "sybila/detail/http_common.hpp"
#include "sybila/server.hpp"
#include "sybila/anthropic_proto.hpp"
#include "sybila/chat_tools.hpp"
#include "sybila/config.hpp"
#include "sybila/engine.hpp"
#include "sybila/grammar.hpp"
#include "sybila/metrics.hpp"
#include "sybila/responses_proto.hpp"
#include "sybila/tokenizer.hpp"
#include "sybila/vision.hpp"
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
#include <future>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include <hip/hip_runtime.h>

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <signal.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <sys/un.h>
#include <unistd.h>

#ifndef MSG_NOSIGNAL
#define MSG_NOSIGNAL 0
#endif

namespace {

using sybila::json::JsonValue;
using sybila::proto::json_quote;
using namespace sybila::server;

std::atomic<bool>     g_shutdown_requested{false};
std::atomic<int>      g_listen_fd{-1};
std::atomic<uint64_t> g_req_counter{1};
std::atomic<uint64_t> g_tool_seed{1};
std::atomic<uint64_t> g_shm_rx_transfers{0};
std::atomic<uint64_t> g_shm_rx_bytes{0};

void handle_signal(int) {
    const int saved_errno = errno;
    g_shutdown_requested.store(true, std::memory_order_release);
    errno = saved_errno;
}

void print_usage(const char* prog) {
    std::fprintf(stderr,
        "Usage: %s [--preset <name> | --model <dir>] [options]\n"
        "  --preset <name>             One-command preset (alias: --profile; run --list-presets)\n"
        "  --profile-file <path.json>  Load custom JSON inference profile\n"
        "  --list-presets              List all built-in + profiles/*.json presets and exit\n"
        "  --model <dir>               Model checkpoint directory (alias: --model-dir)\n"
        "  --served-model-name <name>  Public OpenAI model ID (default: model basename)\n"
        "  --opt-dir <dir>             Optional HSACO/prepack dir (DSV4.1)\n"
        "  --host <ip>                 Bind address (default: 0.0.0.0)\n"
        "  --port <port>               Bind port (default: 8001)\n"
        "  --unix-socket <path>        Listen on AF_UNIX socket (mode 0600, 0 TCP ports; alias: --uds)\n"
        "  --api-key <secret>          Optional Bearer token (or SYBILA_API_KEY env)\n"
        "  --tp <1|2|4|8>              Tensor-parallel size (default: 2)\n"
        "  --pp <1|2|4|8>              Pipeline-parallel stages (default: 1; hybrid PP x TP <= 8)\n"
        "  --ep <1|2|4|8>              Zero-All-to-All Expert Parallelism (1=off or == --tp)\n"
        "  --devices <csv>             GPU device IDs (safe default: 0..pp*tp-1)\n"
        "  --spec-k <0..10>            Speculative draft depth (alias: --mtp-k; -1=auto)\n"
        "  --sliding-k / --no-sliding-k Enable or disable adaptive Sliding-K speculative depth\n"
        "  --ngram-spec / --no-ngram-spec Enable or disable prompt-lookup N-gram drafter\n"
        "  --ngram-k <0..10>           Max N-gram speculative lookahead (default: 5)\n"
        "  --adaptive-chunk / --no-adaptive-chunk Enable or disable adaptive prefill chunking\n"
        "  --no-grammar                Disable constrained decoding (JSON schema/regex/tool grammar)\n"
        "  --max-batch-size <N>        Continuous batching capacity (default: 16)\n"
        "  --max-seq-len <N>           Max sequence length (default: 65536, up to 1048576)\n"
        "  --kv-pool-tokens <N>        Explicit KV pool tokens (0 = auto)\n"
        "  --prefill-chunk-size <N>    Chunked prefill chunk size (default: 4096)\n"
        "  --prefix-cache-slots <N>    Radix prefix cache slots (default: 64)\n"
        "  --cpu-offload-gib <G>       Optional /dev/shm ARC offload GiB (default: 0)\n"
        "  --burst <N>                 HIPGraph multi-step burst length (default: 16)\n"
        "  --http-workers <N>          Bounded joinable HTTP worker pool size (default: 32)\n"
        "  --hipgraph / --no-hipgraph  Enable or disable HIPGraph capture\n"
        "  --dual-stream               Enable dual-stream overlap (default: off for 0 jitter)\n"
        "  --no-dual-stream            Disable dual-stream overlap\n"
        "  --track-a-cumask            Enable Track-A-v2 CU-masked decode streams\n"
        "  --track-a-main-cus <N>      CU count for Track-A main decode stream (default: 96)\n"
        "  --no-spec                   Skip loading MTP/DSpark weights (alias: --no-mtp)\n"
        "  --vision / --no-vision      Enable or skip multimodal vision tower\n"
        "  --vision-max-size <N>       Override vision max_image_size / max_pixels / max_tokens\n"
        "  --kv-bf16 / --kv-quant      Use BF16 or FP8/NVFP4 KV cache\n"
        "  --idx-bf16                  Use BF16 indexer cache instead of FP8\n"
        "  --no-short-bypass           Disable exact dense short-context bypass (aliases: --no-dsa-bypass, --no-qsa-bypass)\n"
        "  --no-mxfp8-decode           Disable MXFP8 decode GEMM & draft-only lm_head\n"
        "  --quant-lm-head-mxfp8       Opt-in online BF16->MXFP8 lm_head quantization (50%% VRAM, ~2x speed)\n"
        "  --quant-lm-head <mxfp8|bf16> Select lm_head quantization mode (default: bf16)\n"
        "  --no-ple / --no-ple-host    Disable or GPU-place Qwen4 PLE table\n"
        "  --no-engram / --no-hsaco    Disable DSV4.1 Engram / HSACO fast path\n"
        "  --default-temperature <F>   Override default temperature when client omits it\n"
        "  --default-top-p <F>         Override default top_p when client omits it\n"
        "  --default-top-k <I>         Override default top_k when client omits it\n"
        "  --default-min-p <F>         Override default min_p when client omits it\n"
        "  --lora <name=dir|dir>       Pre-load HF PEFT LoRA adapter (repeatable; hot-load via /admin/lora/load)\n"
        "  --lora-dir <dir>            Auto-discover & load all HF PEFT LoRA subdirectories\n"
        "  --lora-merge <dir>          Merge a single PEFT LoRA into BF16 base weights at startup (0%% overhead)\n"
        "  --max-loras <N>             Max concurrent dynamic LoRA adapters (default: 8, 0=disable)\n"
        "  --max-lora-rank <N>         Max supported LoRA rank r (default: 64)\n"
        "  --verbose                   Verbose startup/request diagnostics\n",
        prog);
}

// ============================================================================
// Shutdown-Aware Socket I/O + Bounded Chunked HTTP/1.1 Reader
// ============================================================================

bool send_all(int fd, const char* data, size_t len) {
    size_t sent = 0;
    int waited_ms = 0;
    while (sent < len) {
        if (g_shutdown_requested.load(std::memory_order_acquire)) return false;
        ssize_t n = ::send(fd, data + sent, len - sent, MSG_NOSIGNAL);
        if (n > 0) {
            sent += static_cast<size_t>(n);
            waited_ms = 0;
        } else if (n < 0 && errno == EINTR) {
            continue;
        } else if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
            waited_ms += 1000;
            if (waited_ms >= 300000) return false;
            continue;
        } else {
            return false;
        }
    }
    return true;
}

bool send_all(int fd, std::string_view sv) {
    return send_all(fd, sv.data(), sv.size());
}

bool recv_more(int fd, std::string& buf, size_t max_bytes, int timeout_ms = 300000) {
    if (buf.size() >= max_bytes) return false;
    char tmp[8192];
    const size_t to_read = std::min(sizeof(tmp), max_bytes - buf.size());
    int waited_ms = 0;
    while (true) {
        if (g_shutdown_requested.load(std::memory_order_acquire)) return false;
        struct pollfd pfd{};
        pfd.fd = fd;
        pfd.events = POLLIN;
        int pr = ::poll(&pfd, 1, 500);
        if (pr == 0) {
            waited_ms += 500;
            if (waited_ms >= timeout_ms) return false;
            continue;
        }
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

bool parse_strict_hex_u64(std::string_view s, uint64_t& out) noexcept {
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

bool parse_strict_dec_u64(std::string_view s, uint64_t& out) noexcept {
    if (s.empty() || s.size() > 20) return false;
    uint64_t v = 0;
    for (unsigned char c : s) {
        if (c < '0' || c > '9') return false;
        uint64_t d = static_cast<uint64_t>(c - '0');
        if (v > (std::numeric_limits<uint64_t>::max() - d) / 10ULL) return false;
        v = v * 10ULL + d;
    }
    out = v;
    return true;
}

bool is_valid_hdr_name_srv(std::string_view s) noexcept {
    if (s.empty() || s.size() > 256) return false;
    for (unsigned char c : s) {
        bool ok = (c >= '0' && c <= '9') || (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') ||
                  c == '!' || c == '#' || c == '$' || c == '%' || c == '&' || c == '\'' ||
                  c == '*' || c == '+' || c == '-' || c == '.' || c == '^' || c == '_' ||
                  c == '`' || c == '|' || c == '~';
        if (!ok) return false;
    }
    return true;
}

bool has_ctl_srv(std::string_view s) noexcept {
    for (unsigned char c : s) {
        if ((c < 0x20u && c != '\t') || c == 0x7Fu) return true;
    }
    return false;
}

bool read_chunked_body(int fd, std::string& raw_buf, size_t& cursor,
                       std::string& out_body, int& err_status, std::string& err_msg) {
    out_body.clear();
    auto ensure_line = [&](std::string& line) -> bool {
        while (true) {
            const size_t crlf = raw_buf.find("\r\n", cursor);
            if (crlf != std::string::npos) {
                line.assign(raw_buf.data() + cursor, crlf - cursor);
                cursor = crlf + 2;
                return true;
            }
            if (raw_buf.size() - cursor > 8192) {
                err_status = 400;
                err_msg = "Malformed chunked transfer encoding: line too long";
                return false;
            }
            if (!recv_more(fd, raw_buf, cursor + 16384)) {
                err_status = 400;
                err_msg = "Unexpected EOF while reading chunked body";
                return false;
            }
        }
    };

    while (true) {
        std::string size_line;
        if (!ensure_line(size_line)) return false;
        const size_t semi = size_line.find(';');
        std::string hex_str = (semi == std::string::npos) ? size_line : size_line.substr(0, semi);
        while (!hex_str.empty() && (hex_str.back() == ' ' || hex_str.back() == '\t')) hex_str.pop_back();
        uint64_t chunk_len = 0;
        if (!parse_strict_hex_u64(hex_str, chunk_len)) {
            err_status = 400;
            err_msg = "Invalid chunk size hex";
            return false;
        }
        if (chunk_len == 0) {
            // Bounded trailer drain (Audit Fix Q11: <= 64 trailer lines!)
            for (int t = 0; t < kMaxTrailerLines; ++t) {
                std::string trailer;
                if (!ensure_line(trailer)) return false;
                if (trailer.empty()) return true;
            }
            err_status = 400;
            err_msg = "Too many chunked trailer lines";
            return false;
        }
        if (chunk_len > kMaxBodyBytes || out_body.size() + static_cast<size_t>(chunk_len) > kMaxBodyBytes) {
            err_status = 413;
            err_msg = "Request body too large";
            return false;
        }
        const size_t need = static_cast<size_t>(chunk_len) + 2;
        while (raw_buf.size() - cursor < need) {
            if (!recv_more(fd, raw_buf, cursor + need + 8192)) {
                err_status = 400;
                err_msg = "Unexpected EOF in chunked payload";
                return false;
            }
        }
        out_body.append(raw_buf.data() + cursor, static_cast<size_t>(chunk_len));
        cursor += static_cast<size_t>(chunk_len);
        if (raw_buf[cursor] != '\r' || raw_buf[cursor + 1] != '\n') {
            err_status = 400;
            err_msg = "Missing CRLF after chunk payload";
            return false;
        }
        cursor += 2;
        if (cursor > 65536) {
            raw_buf.erase(0, cursor);
            cursor = 0;
        }
    }
}

struct ScopedFd {
    int fd = -1;
    ~ScopedFd() { if (fd >= 0) (void)::close(fd); }
    int release() noexcept { int f = fd; fd = -1; return f; }
};

bool read_http_headers(
    int fd, HttpRequest& req, bool allow_scm_rights,
    std::string& buf, size_t& body_start, ScopedFd& rx_body_fd,
    bool& out_is_chunked, size_t& out_clen,
    int& err_status, std::string& err_msg)
{
    constexpr int kHdrTimeoutMs = 10000;
    buf.clear();
    buf.reserve(4096);
    out_is_chunked = false;
    out_clen = 0;

    size_t hdr_end = std::string::npos;
    while (true) {
        hdr_end = buf.find("\r\n\r\n");
        if (hdr_end != std::string::npos) break;
        if (buf.size() >= kMaxHeaderBytes) {
            err_status = 431;
            err_msg = "Request headers too large";
            return false;
        }
        bool ok = allow_scm_rights
            ? sybila::ipc::recv_more_with_fd(fd, buf, kMaxHeaderBytes, rx_body_fd.fd, &g_shutdown_requested, kHdrTimeoutMs)
            : recv_more(fd, buf, kMaxHeaderBytes, kHdrTimeoutMs);
        if (!ok) {
            err_status = 400;
            err_msg = "Connection closed or timed out before HTTP headers completed";
            return false;
        }
    }

    const size_t line_end = buf.find("\r\n");
    if (line_end == std::string::npos || line_end > hdr_end) {
        err_status = 400;
        err_msg = "Malformed request line";
        return false;
    }
    const std::string_view req_line(buf.data(), line_end);
    for (unsigned char c : req_line) {
        if (c < 0x20u || c >= 0x7Fu) {
            err_status = 400;
            err_msg = "Invalid control byte in request line";
            return false;
        }
    }
    const size_t sp1 = req_line.find(' ');
    const size_t sp2 = (sp1 == std::string_view::npos) ? std::string_view::npos : req_line.find(' ', sp1 + 1);
    if (sp1 == std::string_view::npos || sp2 == std::string_view::npos ||
        req_line.find(' ', sp2 + 1) != std::string_view::npos) {
        err_status = 400;
        err_msg = "Malformed HTTP request line";
        return false;
    }
    req.method.assign(req_line.substr(0, sp1));
    const std::string_view full_target = req_line.substr(sp1 + 1, sp2 - sp1 - 1);
    const std::string_view http_ver = req_line.substr(sp2 + 1);
    if (http_ver != "HTTP/1.1" && http_ver != "HTTP/1.0") {
        err_status = 400;
        err_msg = "Unsupported or invalid HTTP version";
        return false;
    }
    if (full_target.empty() || full_target.front() != '/' || full_target.size() > 4096 ||
        full_target.find("..") != std::string_view::npos) {
        err_status = 400;
        err_msg = "Invalid HTTP target";
        return false;
    }
    const size_t qpos = full_target.find('?');
    req.target.assign(full_target);
    req.path.assign((qpos == std::string_view::npos) ? full_target : full_target.substr(0, qpos));

    bool seen_cl = false;
    bool seen_te = false;
    size_t hdr_cnt = 0;
    size_t pos = line_end + 2;
    while (pos < hdr_end) {
        if (++hdr_cnt > 128) {
            err_status = 431;
            err_msg = "Too many HTTP headers";
            return false;
        }
        const size_t next = buf.find("\r\n", pos);
        if (next == std::string::npos || next > hdr_end) break;
        const size_t colon = buf.find(':', pos);
        if (colon == std::string::npos || colon >= next) {
            err_status = 400;
            err_msg = "Malformed HTTP header";
            return false;
        }
        const std::string_view k_raw(buf.data() + pos, colon - pos);
        const std::string_view v_raw(buf.data() + colon + 1, next - colon - 1);
        if (!is_valid_hdr_name_srv(k_raw) || has_ctl_srv(v_raw)) {
            err_status = 400;
            err_msg = "Invalid HTTP header name or control characters";
            return false;
        }
        std::string k = to_lower_ascii(k_raw);
        std::string v = trim_ws(v_raw);
        if (k == "content-length") {
            if (seen_cl) { err_status = 400; err_msg = "Duplicate Content-Length"; return false; }
            seen_cl = true;
        } else if (k == "transfer-encoding") {
            if (seen_te) { err_status = 400; err_msg = "Duplicate Transfer-Encoding"; return false; }
            seen_te = true;
        }
        req.headers[std::move(k)] = std::move(v);
        pos = next + 2;
    }
    if (seen_te && seen_cl) {
        err_status = 400;
        err_msg = "Conflicting Transfer-Encoding and Content-Length";
        return false;
    }
    if (seen_te) {
        if (to_lower_ascii(req.headers["transfer-encoding"]) != "chunked") {
            err_status = 400;
            err_msg = "Unsupported Transfer-Encoding";
            return false;
        }
        out_is_chunked = true;
    } else if (seen_cl) {
        const std::string& cl_s = req.headers["content-length"];
        if (cl_s.empty()) { err_status = 400; err_msg = "Empty Content-Length"; return false; }
        for (unsigned char c : cl_s) {
            if (c < '0' || c > '9') { err_status = 400; err_msg = "Invalid Content-Length"; return false; }
        }
        char* ep = nullptr;
        errno = 0;
        const unsigned long long clen = std::strtoull(cl_s.c_str(), &ep, 10);
        if (errno != 0 || ep != cl_s.c_str() + cl_s.size()) {
            err_status = 400;
            err_msg = "Invalid Content-Length";
            return false;
        }
        if (clen > kMaxBodyBytes) {
            err_status = 413;
            err_msg = "Request body exceeds 512 MiB limit";
            return false;
        }
        out_clen = static_cast<size_t>(clen);
    }

    body_start = hdr_end + 4;
    return true;
}

bool read_http_body(
    int fd, HttpRequest& req, bool allow_scm_rights,
    std::string& buf, size_t body_start, ScopedFd& rx_body_fd,
    bool is_chunked, size_t clen,
    int& err_status, std::string& err_msg)
{
    if (auto it = req.headers.find("expect"); it != req.headers.end() &&
        to_lower_ascii(it->second).find("100-continue") != std::string::npos) {
        if (!send_all(fd, "HTTP/1.1 100 Continue\r\n\r\n")) return false;
    }

    // Zero-copy AF_UNIX SCM_RIGHTS memfd body fast-path (0 userspace copies!)
    if (allow_scm_rights) {
        auto it_fd = req.headers.find("x-sybila-body-fd");
        if (it_fd != req.headers.end() && it_fd->second == "1") {
            auto it_sz = req.headers.find("x-sybila-body-size");
            if (it_sz == req.headers.end()) {
                err_status = 400;
                err_msg = "Missing X-Sybila-Body-Size for SCM_RIGHTS body";
                return false;
            }
            uint64_t bsz = 0;
            if (!parse_strict_dec_u64(it_sz->second, bsz) || bsz == 0) {
                err_status = 400;
                err_msg = "Invalid X-Sybila-Body-Size";
                return false;
            }
            if (bsz > kMaxBodyBytes) {
                err_status = 413;
                err_msg = "SCM_RIGHTS body exceeds 512 MiB limit";
                return false;
            }
            std::string shm_err;
            if (!req.shm_body.adopt_readonly_fd(rx_body_fd.release(), static_cast<size_t>(bsz), kMaxBodyBytes, &shm_err)) {
                err_status = 400;
                err_msg = shm_err;
                return false;
            }
            g_shm_rx_transfers.fetch_add(1, std::memory_order_relaxed);
            g_shm_rx_bytes.fetch_add(static_cast<uint64_t>(bsz), std::memory_order_relaxed);
            return true;
        }
    }

    if (is_chunked) {
        return read_chunked_body(fd, buf, body_start, req.body, err_status, err_msg);
    }

    if (clen > 0) {
        const size_t target_sz = body_start + clen;
        while (buf.size() < target_sz) {
            if (!recv_more(fd, buf, target_sz)) {
                err_status = 400;
                err_msg = "Unexpected EOF while reading request body";
                return false;
            }
        }
        req.body.assign(buf.data() + body_start, clen);
    }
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
        case 405: return "Method Not Allowed";
        case 413: return "Payload Too Large";
        case 431: return "Request Header Fields Too Large";
        case 500: return "Internal Server Error";
        case 503: return "Service Unavailable";
        default:  return "Error";
    }
}

bool is_local_or_uds_peer(int fd, bool using_uds) noexcept {
    if (using_uds) return true;
    struct sockaddr_storage ss{};
    socklen_t len = sizeof(ss);
    if (::getpeername(fd, reinterpret_cast<struct sockaddr*>(&ss), &len) != 0) return false;
    if (ss.ss_family == AF_UNIX) return true;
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

void send_json_response(int fd, int status, std::string_view body) {
    std::string hdr = "HTTP/1.1 " + std::to_string(status) + " " + status_text(status) +
        "\r\nContent-Type: application/json; charset=utf-8\r\n"
        "X-Content-Type-Options: nosniff\r\n"
        "Content-Security-Policy: default-src 'none'; frame-ancestors 'none'\r\n"
        "Cache-Control: no-store\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Access-Control-Allow-Headers: Authorization, x-api-key, anthropic-version, Content-Type\r\n"
        "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
        "Connection: close\r\nContent-Length: " + std::to_string(body.size()) + "\r\n\r\n";
    if (!send_all(fd, hdr)) return;
    if (!body.empty()) (void)send_all(fd, body);
}

void send_text_response(int fd, int status, std::string_view content_type, std::string_view body) {
    std::string hdr = "HTTP/1.1 " + std::to_string(status) + " " + status_text(status) +
        "\r\nContent-Type: " + std::string(content_type) + "\r\n"
        "X-Content-Type-Options: nosniff\r\n"
        "Content-Security-Policy: default-src 'none'; frame-ancestors 'none'\r\n"
        "Cache-Control: no-store\r\n"
        "Connection: close\r\nContent-Length: " + std::to_string(body.size()) + "\r\n\r\n";
    if (!send_all(fd, hdr)) return;
    if (!body.empty()) (void)send_all(fd, body);
}

void send_error_json(int fd, int status, std::string_view msg, std::string_view type = "invalid_request_error") {
    std::string b = "{\"error\":{\"message\":" + json_quote(msg) +
                    ",\"type\":" + json_quote(type) + ",\"code\":null}}";
    send_json_response(fd, status, b);
}

void send_anthropic_error_json(int fd, int status, std::string_view type, std::string_view msg) {
    send_json_response(fd, status, sybila::anthropic::build_error_json(type, msg));
}

bool send_sse_headers(int fd) {
    static constexpr std::string_view kHdr =
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: text/event-stream; charset=utf-8\r\n"
        "X-Content-Type-Options: nosniff\r\n"
        "Cache-Control: no-cache\r\n"
        "Connection: close\r\n"
        "X-Accel-Buffering: no\r\n"
        "Access-Control-Allow-Origin: *\r\n\r\n";
    return send_all(fd, kHdr);
}

// ============================================================================
// Unified Server Context & OpenAI Route Handlers
// ============================================================================
struct ServerContext {
    ServerOpts                                     opt;
    sybila::ModelManifest                          manifest;
    sybila::SamplingParams                         default_sampling;
    bool                                           default_sampling_from_gen_cfg = false;
    std::unique_ptr<sybila::ITokenizer>            tok;
    std::unique_ptr<sybila::proto::IChatToolCodec> codec;
    sybila::grammar::VocabIndex                    vocab_index;
    sybila::VisionFrontend                         vision;
    sybila::SybilaEngine                           engine;
    int64_t                                        boot_ts = 0;

    std::mutex vis_metrics_mu;
    uint64_t   synced_vis_hits   = 0;
    uint64_t   synced_vis_misses = 0;
};

void sync_vision_cache_metrics(ServerContext& sctx) {
    const uint64_t cur_h = sctx.vision.cache_hits();
    const uint64_t cur_m = sctx.vision.cache_misses();
    std::lock_guard<std::mutex> lk(sctx.vis_metrics_mu);
    while (sctx.synced_vis_hits < cur_h) {
        sctx.engine.metrics_registry().inc_vision_cache(true);
        ++sctx.synced_vis_hits;
    }
    while (sctx.synced_vis_misses < cur_m) {
        sctx.engine.metrics_registry().inc_vision_cache(false);
        ++sctx.synced_vis_misses;
    }
}

bool attach_optional_grammar(
    const JsonValue& root,
    ServerContext& sctx,
    sybila::proto::ChatRenderOptions& ropts,
    sybila::AsyncRequest& areq,
    std::string& err)
{
    sybila::grammar::GrammarSpec gspec;
    if (!build_grammar_spec_from_request(root, sctx.manifest.family, ropts, gspec, err)) {
        return false;
    }
    if (gspec.kind == sybila::grammar::GrammarKind::kNone) return true;
    if (!sctx.opt.enable_grammar || !sctx.vocab_index.is_built()) {
        err = "Constrained decoding grammar is disabled on this server (--no-grammar)";
        return false;
    }
    auto compiled = sybila::grammar::CompiledGrammar::compile(gspec, &err);
    if (!compiled) {
        if (err.empty()) err = "Failed compiling grammar/schema";
        return false;
    }
    areq.grammar     = std::move(compiled);
    areq.vocab_index = &sctx.vocab_index;

    // On thinking-by-default models (Qwen4/DSV4.1), byte-level grammar starts at token 0;
    // unless caller explicitly opted into thinking/reasoning, avoid auto-opening <think>.
    if ((sctx.manifest.family == sybila::ModelFamily::kQwen4 ||
         sctx.manifest.family == sybila::ModelFamily::kDsv41) &&
        !ropts.has_enable_thinking && ropts.reasoning_effort.empty()) {
        ropts.has_enable_thinking = true;
        ropts.enable_thinking     = false;
    }
    return true;
}

std::string fmt_json_float(float v) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%.6g", static_cast<double>(v));
    return std::string(buf);
}

void handle_tokenize(int fd, const HttpRequest& req, ServerContext& sctx) {
    JsonValue root;
    std::string jerr;
    const std::string_view bv = req.body_view();
    if (!sybila::json::parse(bv.data(), bv.size(), root, &jerr) || !root.is_object()) {
        send_error_json(fd, 400, "Invalid JSON body: " + jerr);
        return;
    }

    bool add_special_tokens = true;
    if (const auto* jas = root.get("add_special_tokens"); jas && !jas->is_null()) {
        if (!jas->is_bool()) {
            send_error_json(fd, 400, "'add_special_tokens' must be a boolean");
            return;
        }
        add_special_tokens = jas->bval;
    }

    const JsonValue* jprompt = root.get("prompt");
    const JsonValue* jmsgs   = root.get("messages");
    const bool has_prompt = (jprompt && !jprompt->is_null());
    const bool has_msgs   = (jmsgs   && !jmsgs->is_null());
    if (has_prompt == has_msgs) {
        send_error_json(fd, 400, "Provide exactly one of 'prompt' (string) or 'messages' (array)");
        return;
    }

    std::vector<int32_t> tokens;
    if (has_prompt) {
        if (!jprompt->is_string()) {
            send_error_json(fd, 400, "'prompt' must be a string");
            return;
        }
        const bool add_bos = add_special_tokens && (sctx.manifest.family != sybila::ModelFamily::kQwen4);
        tokens = sctx.tok->encode(jprompt->sval, add_bos, /*add_eos=*/false, /*allow_special=*/false);
    } else {
        if (!jmsgs->is_array() || jmsgs->aval.empty()) {
            send_error_json(fd, 400, "'messages' must be a non-empty array");
            return;
        }
        sybila::proto::ChatRenderOptions ropts;
        std::string opt_err;
        if (!parse_chat_render_options(root, sctx.manifest.family, ropts, opt_err)) {
            send_error_json(fd, 400, opt_err);
            return;
        }
        auto rendered = sctx.codec->render_conversation(*jmsgs, *sctx.tok, ropts);
        if (!rendered.ok) {
            send_error_json(fd, 400, "Failed rendering conversation: " + rendered.error);
            return;
        }
        tokens = std::move(rendered.unexpanded_tokens);
    }

    std::string resp;
    resp.reserve(64 + tokens.size() * 8);
    resp += "{\"tokens\":[";
    for (size_t i = 0; i < tokens.size(); ++i) {
        if (i > 0) resp.push_back(',');
        resp += std::to_string(tokens[i]);
    }
    resp += "],\"count\":" + std::to_string(tokens.size()) +
            ",\"max_model_len\":" + std::to_string(sctx.engine.config().max_seq_len) + "}";
    send_json_response(fd, 200, resp);
}

void handle_detokenize(int fd, const HttpRequest& req, ServerContext& sctx) {
    JsonValue root;
    std::string jerr;
    const std::string_view bv = req.body_view();
    if (!sybila::json::parse(bv.data(), bv.size(), root, &jerr) || !root.is_object()) {
        send_error_json(fd, 400, "Invalid JSON body: " + jerr);
        return;
    }

    const JsonValue* jtoks = root.get("tokens");
    if (!jtoks || !jtoks->is_array()) {
        send_error_json(fd, 400, "Missing or non-array 'tokens'");
        return;
    }
    bool skip_special = false;
    if (const auto* jss = root.get("skip_special_tokens"); jss && !jss->is_null()) {
        if (!jss->is_bool()) {
            send_error_json(fd, 400, "'skip_special_tokens' must be a boolean");
            return;
        }
        skip_special = jss->bval;
    }

    const size_t max_toks = static_cast<size_t>(std::max(sctx.engine.config().max_seq_len, 1048576));
    if (jtoks->aval.size() > max_toks) {
        send_error_json(fd, 400, "'tokens' array exceeds maximum allowed length");
        return;
    }

    const int vocab_size = sctx.manifest.vocab_size;
    std::vector<int32_t> ids;
    ids.reserve(jtoks->aval.size());
    for (size_t i = 0; i < jtoks->aval.size(); ++i) {
        const auto& v = jtoks->aval[i];
        if (!v.is_int() || v.is_u64_overflow || v.ival < 0 ||
            (vocab_size > 0 && v.ival >= static_cast<int64_t>(vocab_size))) {
            send_error_json(fd, 400, "'tokens' entry at index " + std::to_string(i) +
                            " out of bounds [0, " + std::to_string(vocab_size) + ")");
            return;
        }
        ids.push_back(static_cast<int32_t>(v.ival));
    }

    const std::string prompt = sctx.tok->decode(ids, skip_special);
    send_json_response(fd, 200, "{\"prompt\":" + json_quote(prompt) + "}");
}

void handle_chat_completions(int fd, const HttpRequest& req, ServerContext& sctx) {
    JsonValue root;
    std::string jerr;
    const std::string_view bv = req.body_view();
    if (!sybila::json::parse(bv.data(), bv.size(), root, &jerr) || !root.is_object()) {
        send_error_json(fd, 400, "Invalid JSON body: " + jerr);
        return;
    }

    const JsonValue* jmsgs = root.get("messages");
    if (!jmsgs || !jmsgs->is_array() || jmsgs->aval.empty()) {
        send_error_json(fd, 400, "Missing or empty 'messages' array");
        return;
    }

    sybila::proto::ChatRenderOptions ropts;
    std::string opt_err;
    if (!parse_chat_render_options(root, sctx.manifest.family, ropts, opt_err)) {
        send_error_json(fd, 400, opt_err);
        return;
    }

    std::vector<std::string> stop_strings;
    if (!parse_stop_strings(root, stop_strings, opt_err)) {
        send_error_json(fd, 400, opt_err);
        return;
    }

    int req_n = 1;
    if (!parse_request_n(root, req_n, opt_err)) {
        send_error_json(fd, 400, opt_err);
        return;
    }
    int req_priority = 0;
    if (!parse_request_priority(root, req_priority, opt_err)) {
        send_error_json(fd, 400, opt_err);
        return;
    }

    sybila::AsyncRequest areq;
    areq.stop_on_eos = true;
    areq.priority    = req_priority;
    areq.n           = req_n;

    std::string response_model_name;
    if (!resolve_requested_lora(
            root, sctx.opt.served_model_name,
            [&](std::string_view nm) { return sctx.engine.has_lora(nm); },
            areq.lora_name, response_model_name, opt_err)) {
        send_error_json(fd, 404, opt_err, "model_not_found");
        return;
    }

    if (!attach_optional_grammar(root, sctx, ropts, areq, opt_err)) {
        send_error_json(fd, 400, opt_err);
        return;
    }

    auto rendered = sctx.codec->render_conversation(*jmsgs, *sctx.tok, ropts);
    if (!rendered.ok) {
        send_error_json(fd, 400, "Failed rendering conversation: " + rendered.error);
        return;
    }
    areq.sys_anchor_len = rendered.sys_anchor_len;

    // Unified multimodal preparation (HTTP strictly enforces data:image/...;base64,... and <= 64 images!)
    if (!rendered.image_urls.empty()) {
        if (rendered.image_urls.size() > 64) {
            send_error_json(fd, 400, "Too many images in a single request (max 64)");
            return;
        }
        std::string mm_err;
        if (!sctx.vision.prepare_multimodal_prompt(
                rendered.unexpanded_tokens, rendered.image_urls,
                areq.prompt, areq.mm, &mm_err, /*allow_local_files=*/false)) {
            sync_vision_cache_metrics(sctx);
            send_error_json(fd, 400, mm_err);
            return;
        }
        sync_vision_cache_metrics(sctx);
    } else {
        areq.prompt = std::move(rendered.unexpanded_tokens);
    }

    const int max_seq = sctx.engine.config().max_seq_len;
    const int prompt_tokens = static_cast<int>(areq.prompt.size());
    if (prompt_tokens <= 0 || prompt_tokens >= max_seq) {
        send_error_json(fd, 400, "Prompt length (" + std::to_string(prompt_tokens) +
                        ") exceeds max_seq_len (" + std::to_string(max_seq) + ")");
        return;
    }

    int max_new = 4096;
    const JsonValue* jm = root.get("max_completion_tokens");
    if (!jm || jm->is_null()) jm = root.get("max_tokens");
    if (jm && !jm->is_null()) {
        if (!jm->is_number()) { send_error_json(fd, 400, "max_tokens must be an integer"); return; }
        max_new = jm->as_int(4096);
        if (max_new <= 0) { send_error_json(fd, 400, "max_tokens must be >= 1"); return; }
    }
    areq.max_new_tokens = std::min(max_new, max_seq - prompt_tokens);

    areq.sampling = sctx.default_sampling;
    std::string sp_err;
    if (!parse_sampling_params(root, areq.sampling, sp_err, sctx.manifest.vocab_size)) {
        send_error_json(fd, 400, sp_err);
        return;
    }
    if (areq.sampling.ignore_eos) areq.stop_on_eos = false;
    if (rendered.effective_thinking_budget > 0) {
        areq.sampling.thinking_budget    = rendered.effective_thinking_budget;
        areq.sampling.think_end_token_id = sctx.tok->think_end_token_id();
    }

    const bool want_logprobs        = areq.sampling.logprobs;
    const bool want_prompt_logprobs = areq.sampling.prompt_logprobs;

    bool stream = false;
    if (const auto* js = root.get("stream"); js && js->is_bool()) stream = js->bval;
    bool include_usage = false;
    if (const auto* jso = root.get("stream_options"); jso && jso->is_object()) {
        if (const auto* ju = jso->get("include_usage"); ju && ju->is_bool()) include_usage = ju->bval;
    }

    const uint64_t rid_num = g_req_counter.fetch_add(1, std::memory_order_relaxed);
    const std::string req_id = std::string("chatcmpl-") + sybila::model_family_name(sctx.manifest.family) +
                               "-" + std::to_string(rid_num);
    const int64_t created = static_cast<int64_t>(std::time(nullptr));
    const std::string& model_name = response_model_name;
    const uint64_t tc_seed = g_tool_seed.fetch_add(static_cast<uint64_t>(req_n) * 100ULL, std::memory_order_relaxed);

    std::fprintf(stderr,
        "[sybila_server] req=%s /v1/chat/completions stream=%d n=%d prio=%d grammar=%d logprobs=%d prompt=%d max_new=%d temp=%.3f top_p=%.3f top_k=%d min_p=%.4f\n",
        req_id.c_str(), stream ? 1 : 0, req_n, req_priority,
        areq.grammar ? 1 : 0, want_logprobs ? 1 : 0,
        prompt_tokens, areq.max_new_tokens,
        areq.sampling.temperature, areq.sampling.top_p, areq.sampling.top_k, areq.sampling.min_p);

    if (!stream) {
        std::vector<std::unique_ptr<sybila::proto::IStreamOutputParser>> parsers;
        parsers.reserve(static_cast<size_t>(req_n));
        for (int b = 0; b < req_n; ++b) {
            parsers.push_back(sctx.codec->create_stream_parser(
                *sctx.tok, ropts, rendered.starts_in_thinking,
                tc_seed + static_cast<uint64_t>(b) * 100ULL, stop_strings));
        }
        std::vector<std::string> reasonings(static_cast<size_t>(req_n));
        std::vector<std::string> contents(static_cast<size_t>(req_n));

        sybila::GenerateResult res;
        if (!stop_strings.empty()) {
            auto q = std::make_shared<SseEventQueue>();
            areq.on_token = [q](int b, int32_t tid) -> bool { return q->push(b, tid, nullptr); };
            auto fut = std::async(std::launch::async, [&sctx, req_copy = std::move(areq), q]() mutable {
                auto r = sctx.engine.submit_and_wait(std::move(req_copy));
                q->mark_done();
                return r;
            });
            std::vector<SseTokenEvent> batch_evs;
            std::vector<uint8_t> stopped_b(static_cast<size_t>(req_n), 0);
            int stopped_cnt = 0;
            while (q->pop_batch(batch_evs)) {
                for (const auto& ev : batch_evs) {
                    const int b = (ev.branch_idx >= 0 && ev.branch_idx < req_n) ? ev.branch_idx : 0;
                    if (stopped_b[static_cast<size_t>(b)]) continue;
                    auto d = parsers[static_cast<size_t>(b)]->push_token(ev.token_id, *sctx.tok);
                    reasonings[static_cast<size_t>(b)] += d.reasoning_delta;
                    contents[static_cast<size_t>(b)]   += d.content_delta;
                    if (parsers[static_cast<size_t>(b)]->stopped_by_user_stop()) {
                        stopped_b[static_cast<size_t>(b)] = 1;
                        ++stopped_cnt;
                        q->cancel_branch(b);
                        if (stopped_cnt >= req_n) {
                            q->cancel();
                            break;
                        }
                    }
                }
            }
            res = fut.get();
            for (int b = 0; b < req_n; ++b) {
                auto fdlt = parsers[static_cast<size_t>(b)]->finish();
                reasonings[static_cast<size_t>(b)] += fdlt.reasoning_delta;
                contents[static_cast<size_t>(b)]   += fdlt.content_delta;
            }
        } else {
            res = sctx.engine.submit_and_wait(std::move(areq));
            const int nb = std::min(req_n, static_cast<int>(res.output_tokens.size()));
            for (int b = 0; b < nb; ++b) {
                const auto& toks = res.output_tokens[static_cast<size_t>(b)];
                auto& p = parsers[static_cast<size_t>(b)];
                for (int32_t tid : toks) {
                    auto d = p->push_token(tid, *sctx.tok);
                    reasonings[static_cast<size_t>(b)] += d.reasoning_delta;
                    contents[static_cast<size_t>(b)]   += d.content_delta;
                }
                auto fdlt = p->finish();
                reasonings[static_cast<size_t>(b)] += fdlt.reasoning_delta;
                contents[static_cast<size_t>(b)]   += fdlt.content_delta;
            }
        }

        const int num_choices = std::max(1, std::min(req_n, static_cast<int>(res.output_tokens.size())));
        int total_comp_tokens = 0;
        std::string choices_json = "[";
        for (int b = 0; b < num_choices; ++b) {
            if (b > 0) choices_json.push_back(',');
            const auto& toks = (b < static_cast<int>(res.output_tokens.size()))
                ? res.output_tokens[static_cast<size_t>(b)]
                : std::vector<int32_t>{};
            const auto eng_fr = (b < static_cast<int>(res.finish_reasons.size()))
                ? res.finish_reasons[static_cast<size_t>(b)]
                : sybila::FinishReason::kRunning;
            const auto& p      = parsers[static_cast<size_t>(b)];
            const auto& tcalls = p->parsed_calls();
            const std::string fin = determine_finish_reason(
                eng_fr, toks, sctx.tok.get(), !tcalls.empty(), p->stopped_by_user_stop());
            total_comp_tokens += static_cast<int>(toks.size());

            std::string msg = "{\"role\":\"assistant\",\"content\":";
            if (contents[static_cast<size_t>(b)].empty() && !tcalls.empty()) {
                msg += "null";
            } else {
                msg += json_quote(contents[static_cast<size_t>(b)]);
            }
            if (p->saw_reasoning() || !reasonings[static_cast<size_t>(b)].empty()) {
                msg += ",\"reasoning_content\":" + json_quote(reasonings[static_cast<size_t>(b)]);
            }
            if (!tcalls.empty()) {
                msg += ",\"tool_calls\":[";
                for (size_t i = 0; i < tcalls.size(); ++i) {
                    if (i > 0) msg.push_back(',');
                    const auto& tc = tcalls[i];
                    msg += "{\"id\":" + json_quote(tc.id) +
                           ",\"type\":\"function\",\"function\":{\"name\":" + json_quote(tc.name) +
                           ",\"arguments\":" + json_quote(tc.arguments) + "}}";
                }
                msg.push_back(']');
            }
            msg.push_back('}');

            std::string lp_field = "null";
            if (want_logprobs) {
                const auto& lps = (b < static_cast<int>(res.output_logprobs.size()))
                    ? res.output_logprobs[static_cast<size_t>(b)]
                    : std::vector<sybila::TokenLogprobInfo>{};
                lp_field = format_chat_logprobs_json(lps, *sctx.tok);
            }

            choices_json += "{\"index\":" + std::to_string(b) +
                            ",\"message\":" + msg +
                            ",\"logprobs\":" + lp_field +
                            ",\"finish_reason\":" + json_quote(fin) + "}";
        }
        choices_json.push_back(']');

        const int cached_tokens = std::max(0, res.prefix_cache_hit_tokens + res.cpu_arc_hit_tokens);
        std::string resp = "{\"id\":" + json_quote(req_id) +
            ",\"object\":\"chat.completion\",\"created\":" + std::to_string(created) +
            ",\"model\":" + json_quote(model_name) +
            ",\"choices\":" + choices_json +
            ",\"usage\":" + build_usage_json(prompt_tokens, total_comp_tokens, cached_tokens);
        if (want_prompt_logprobs && !res.prompt_token_logprobs.empty()) {
            resp += ",\"prompt_logprobs\":" + format_chat_logprobs_json(res.prompt_token_logprobs, *sctx.tok);
        }
        resp.push_back('}');
        send_json_response(fd, 200, resp);
        return;
    }

    // Streaming SSE via non-blocking SseEventQueue (GPU scheduler NEVER touches socket fd!)
    if (!send_sse_headers(fd)) return;
    for (int b = 0; b < req_n; ++b) {
        if (!send_all(fd, build_chat_sse_chunk(req_id, created, model_name, "{\"role\":\"assistant\"}",
                                               nullptr, false, 0, 0, 0, b))) {
            return;
        }
    }

    auto q = std::make_shared<SseEventQueue>();
    if (want_logprobs) {
        areq.on_token_ex = [q](int b, int32_t tid, const sybila::TokenLogprobInfo* lp) -> bool {
            return q->push(b, tid, lp);
        };
    } else {
        areq.on_token = [q](int b, int32_t tid) -> bool {
            return q->push(b, tid, nullptr);
        };
    }

    auto fut = std::async(std::launch::async, [&sctx, req_copy = std::move(areq), q]() mutable {
        auto r = sctx.engine.submit_and_wait(std::move(req_copy));
        q->mark_done();
        return r;
    });

    std::vector<std::unique_ptr<sybila::proto::IStreamOutputParser>> parsers;
    parsers.reserve(static_cast<size_t>(req_n));
    for (int b = 0; b < req_n; ++b) {
        parsers.push_back(sctx.codec->create_stream_parser(
            *sctx.tok, ropts, rendered.starts_in_thinking,
            tc_seed + static_cast<uint64_t>(b) * 100ULL, stop_strings));
    }

    std::vector<SseTokenEvent> batch_evs;
    std::vector<uint8_t> stopped_b(static_cast<size_t>(req_n), 0);
    int stopped_cnt = 0;
    bool client_ok = true;

    auto emit_delta = [&](int b, const sybila::proto::StreamParseDelta& d, std::string_view lp_json) -> bool {
        bool lp_emitted = false;
        auto take_lp = [&]() -> std::string_view {
            if (!lp_emitted && !lp_json.empty()) {
                lp_emitted = true;
                return lp_json;
            }
            return {};
        };
        if (!d.reasoning_delta.empty()) {
            std::string dj = "{\"reasoning_content\":" + json_quote(d.reasoning_delta) + "}";
            if (!send_all(fd, build_chat_sse_chunk(req_id, created, model_name, dj, nullptr,
                                                   false, 0, 0, 0, b, take_lp()))) return false;
        }
        if (!d.content_delta.empty()) {
            std::string dj = "{\"content\":" + json_quote(d.content_delta) + "}";
            if (!send_all(fd, build_chat_sse_chunk(req_id, created, model_name, dj, nullptr,
                                                   false, 0, 0, 0, b, take_lp()))) return false;
        }
        for (const auto& td : d.tool_deltas) {
            if (!send_all(fd, build_chat_sse_chunk(req_id, created, model_name, build_tool_delta_json(td), nullptr,
                                                   false, 0, 0, 0, b, take_lp()))) {
                return false;
            }
        }
        if (!lp_emitted && !lp_json.empty()) {
            if (!send_all(fd, build_chat_sse_chunk(req_id, created, model_name, "{}", nullptr,
                                                   false, 0, 0, 0, b, lp_json))) return false;
        }
        return true;
    };

    while (q->pop_batch(batch_evs)) {
        for (const auto& ev : batch_evs) {
            if (!client_ok) break;
            const int b = (ev.branch_idx >= 0 && ev.branch_idx < req_n) ? ev.branch_idx : 0;
            if (stopped_b[static_cast<size_t>(b)]) continue;
            auto d = parsers[static_cast<size_t>(b)]->push_token(ev.token_id, *sctx.tok);
            std::string lp_json;
            if (want_logprobs && ev.has_lp && !sctx.tok->is_eos_token(ev.token_id)) {
                lp_json = "{\"content\":[" + format_single_token_logprob_json(ev.lp, *sctx.tok) + "]}";
            }
            if (!emit_delta(b, d, lp_json)) {
                client_ok = false;
                q->cancel();
                break;
            }
            if (parsers[static_cast<size_t>(b)]->stopped_by_user_stop()) {
                stopped_b[static_cast<size_t>(b)] = 1;
                ++stopped_cnt;
                q->cancel_branch(b);
                if (stopped_cnt >= req_n) {
                    q->cancel();
                    break;
                }
            }
        }
        if (!client_ok || stopped_cnt >= req_n) break;
    }

    auto res = fut.get();
    const int num_choices = std::max(1, std::min(req_n, static_cast<int>(res.output_tokens.size())));
    if (client_ok) {
        int total_comp_tokens = 0;
        for (int b = 0; b < num_choices && client_ok; ++b) {
            auto fin_delta = parsers[static_cast<size_t>(b)]->finish();
            client_ok = emit_delta(b, fin_delta, {});
            if (!client_ok) break;
            const auto& toks = (b < static_cast<int>(res.output_tokens.size()))
                ? res.output_tokens[static_cast<size_t>(b)]
                : std::vector<int32_t>{};
            const auto eng_fr = (b < static_cast<int>(res.finish_reasons.size()))
                ? res.finish_reasons[static_cast<size_t>(b)]
                : sybila::FinishReason::kRunning;
            const std::string fin = determine_finish_reason(
                eng_fr, toks, sctx.tok.get(),
                parsers[static_cast<size_t>(b)]->has_tool_calls(),
                parsers[static_cast<size_t>(b)]->stopped_by_user_stop());
            total_comp_tokens += static_cast<int>(toks.size());
            client_ok = send_all(fd, build_chat_sse_chunk(req_id, created, model_name, "{}", fin.c_str(),
                                                          false, 0, 0, 0, b));
        }
        if (client_ok && include_usage) {
            const int cached_tokens = std::max(0, res.prefix_cache_hit_tokens + res.cpu_arc_hit_tokens);
            std::string u = "data: {\"id\":" + json_quote(req_id) +
                ",\"object\":\"chat.completion.chunk\",\"created\":" + std::to_string(created) +
                ",\"model\":" + json_quote(model_name) + ",\"choices\":[]" +
                ",\"usage\":" + build_usage_json(prompt_tokens, total_comp_tokens, cached_tokens) + "}\n\n";
            (void)send_all(fd, u);
        }
        if (client_ok) (void)send_all(fd, "data: [DONE]\n\n");
    }
}

void handle_completions(int fd, const HttpRequest& req, ServerContext& sctx) {
    JsonValue root;
    std::string jerr;
    const std::string_view bv = req.body_view();
    if (!sybila::json::parse(bv.data(), bv.size(), root, &jerr) || !root.is_object()) {
        send_error_json(fd, 400, "Invalid JSON body: " + jerr);
        return;
    }

    int req_n = 1;
    std::string sp_err;
    if (!parse_request_n(root, req_n, sp_err)) {
        send_error_json(fd, 400, sp_err);
        return;
    }
    int req_priority = 0;
    if (!parse_request_priority(root, req_priority, sp_err)) {
        send_error_json(fd, 400, sp_err);
        return;
    }

    sybila::AsyncRequest areq;
    areq.stop_on_eos = true;
    areq.priority    = req_priority;
    areq.n           = req_n;

    std::string response_model_name;
    if (!resolve_requested_lora(
            root, sctx.opt.served_model_name,
            [&](std::string_view nm) { return sctx.engine.has_lora(nm); },
            areq.lora_name, response_model_name, sp_err)) {
        send_error_json(fd, 404, sp_err, "model_not_found");
        return;
    }

    sybila::proto::ChatRenderOptions dummy_ropts;
    if (!attach_optional_grammar(root, sctx, dummy_ropts, areq, sp_err)) {
        send_error_json(fd, 400, sp_err);
        return;
    }

    const JsonValue* jp = root.get("prompt");
    if (!jp || jp->is_null()) {
        send_error_json(fd, 400, "Missing 'prompt'");
        return;
    }
    if (jp->is_string()) {
        const bool add_bos = (sctx.manifest.family != sybila::ModelFamily::kQwen4);
        areq.prompt = sctx.tok->encode(jp->sval, add_bos, /*add_eos=*/false);
    } else if (jp->is_array()) {
        std::string verr;
        if (!validate_completion_token_ids(*jp, sctx.manifest.vocab_size, areq.prompt, verr)) {
            send_error_json(fd, 400, verr);
            return;
        }
    } else {
        send_error_json(fd, 400, "'prompt' must be a string or token-ID array");
        return;
    }

    const int max_seq = sctx.engine.config().max_seq_len;
    const int prompt_tokens = static_cast<int>(areq.prompt.size());
    if (prompt_tokens <= 0 || prompt_tokens >= max_seq) {
        send_error_json(fd, 400, "Prompt length out of range");
        return;
    }

    int max_new = 256;
    if (const auto* jm = root.get("max_tokens"); jm && !jm->is_null()) {
        if (!jm->is_number()) { send_error_json(fd, 400, "max_tokens must be an integer"); return; }
        max_new = jm->as_int(256);
        if (max_new <= 0) { send_error_json(fd, 400, "max_tokens must be >= 1"); return; }
    }
    areq.max_new_tokens = std::min(max_new, max_seq - prompt_tokens);

    areq.sampling = sctx.default_sampling;
    if (!parse_sampling_params(root, areq.sampling, sp_err, sctx.manifest.vocab_size)) {
        send_error_json(fd, 400, sp_err);
        return;
    }
    if (areq.sampling.ignore_eos) areq.stop_on_eos = false;
    const bool want_logprobs = areq.sampling.logprobs;

    std::vector<std::string> stop_strings;
    if (!parse_stop_strings(root, stop_strings, sp_err)) {
        send_error_json(fd, 400, sp_err);
        return;
    }

    bool stream = false;
    if (const auto* js = root.get("stream"); js && js->is_bool()) stream = js->bval;
    bool include_usage = false;
    if (const auto* jso = root.get("stream_options"); jso && jso->is_object()) {
        if (const auto* ju = jso->get("include_usage"); ju && ju->is_bool()) include_usage = ju->bval;
    }

    const uint64_t rid_num = g_req_counter.fetch_add(1, std::memory_order_relaxed);
    const std::string req_id = std::string("cmpl-") + sybila::model_family_name(sctx.manifest.family) +
                               "-" + std::to_string(rid_num);
    const int64_t created = static_cast<int64_t>(std::time(nullptr));
    const std::string& model_name = response_model_name;

    std::fprintf(stderr,
        "[sybila_server] req=%s /v1/completions stream=%d n=%d prio=%d grammar=%d logprobs=%d prompt=%d max_new=%d temp=%.3f top_p=%.3f top_k=%d min_p=%.4f\n",
        req_id.c_str(), stream ? 1 : 0, req_n, req_priority,
        areq.grammar ? 1 : 0, want_logprobs ? 1 : 0,
        prompt_tokens, areq.max_new_tokens,
        areq.sampling.temperature, areq.sampling.top_p, areq.sampling.top_k, areq.sampling.min_p);

    if (!stream) {
        std::vector<sybila::proto::Utf8StreamDecoder> u8s(static_cast<size_t>(req_n));
        std::vector<sybila::proto::StopMatcher> sms;
        sms.reserve(static_cast<size_t>(req_n));
        for (int b = 0; b < req_n; ++b) sms.emplace_back(stop_strings);
        std::vector<std::string> txts(static_cast<size_t>(req_n));
        sybila::GenerateResult res;

        if (!stop_strings.empty()) {
            auto q = std::make_shared<SseEventQueue>();
            areq.on_token = [q](int b, int32_t tid) -> bool { return q->push(b, tid, nullptr); };
            auto fut = std::async(std::launch::async, [&sctx, req_copy = std::move(areq), q]() mutable {
                auto r = sctx.engine.submit_and_wait(std::move(req_copy));
                q->mark_done();
                return r;
            });
            std::vector<SseTokenEvent> batch_evs;
            std::vector<uint8_t> stopped_b(static_cast<size_t>(req_n), 0);
            int stopped_cnt = 0;
            while (q->pop_batch(batch_evs)) {
                for (const auto& ev : batch_evs) {
                    const int b = (ev.branch_idx >= 0 && ev.branch_idx < req_n) ? ev.branch_idx : 0;
                    if (stopped_b[static_cast<size_t>(b)]) continue;
                    if (sctx.tok->is_eos_token(ev.token_id)) continue;
                    std::string p = u8s[static_cast<size_t>(b)].push(sctx.tok->decode_token_bytes(ev.token_id, true));
                    if (!p.empty()) txts[static_cast<size_t>(b)] += sms[static_cast<size_t>(b)].push(p);
                    if (sms[static_cast<size_t>(b)].stopped()) {
                        stopped_b[static_cast<size_t>(b)] = 1;
                        ++stopped_cnt;
                        q->cancel_branch(b);
                        if (stopped_cnt >= req_n) {
                            q->cancel();
                            break;
                        }
                    }
                }
            }
            res = fut.get();
            for (int b = 0; b < req_n; ++b) {
                if (!sms[static_cast<size_t>(b)].stopped()) {
                    std::string tail = u8s[static_cast<size_t>(b)].flush();
                    if (!tail.empty()) txts[static_cast<size_t>(b)] += sms[static_cast<size_t>(b)].push(tail);
                    txts[static_cast<size_t>(b)] += sms[static_cast<size_t>(b)].flush();
                }
            }
        } else {
            res = sctx.engine.submit_and_wait(std::move(areq));
            const int nb = std::min(req_n, static_cast<int>(res.output_tokens.size()));
            for (int b = 0; b < nb; ++b) {
                txts[static_cast<size_t>(b)] = sctx.tok->decode(res.output_tokens[static_cast<size_t>(b)], true);
            }
        }

        const int num_choices = std::max(1, std::min(req_n, static_cast<int>(res.output_tokens.size())));
        int total_comp_tokens = 0;
        std::string choices_json = "[";
        for (int b = 0; b < num_choices; ++b) {
            if (b > 0) choices_json.push_back(',');
            const auto& toks = (b < static_cast<int>(res.output_tokens.size()))
                ? res.output_tokens[static_cast<size_t>(b)]
                : std::vector<int32_t>{};
            const auto eng_fr = (b < static_cast<int>(res.finish_reasons.size()))
                ? res.finish_reasons[static_cast<size_t>(b)]
                : sybila::FinishReason::kRunning;
            const std::string fin = determine_finish_reason(
                eng_fr, toks, sctx.tok.get(), false, sms[static_cast<size_t>(b)].stopped());
            total_comp_tokens += static_cast<int>(toks.size());

            std::string lp_field = "null";
            if (want_logprobs) {
                const auto& lps = (b < static_cast<int>(res.output_logprobs.size()))
                    ? res.output_logprobs[static_cast<size_t>(b)]
                    : std::vector<sybila::TokenLogprobInfo>{};
                lp_field = format_legacy_completions_logprobs_json(lps, *sctx.tok);
            }

            choices_json += "{\"text\":" + json_quote(txts[static_cast<size_t>(b)]) +
                            ",\"index\":" + std::to_string(b) +
                            ",\"logprobs\":" + lp_field +
                            ",\"finish_reason\":" + json_quote(fin) + "}";
        }
        choices_json.push_back(']');

        const int cached_tokens = std::max(0, res.prefix_cache_hit_tokens + res.cpu_arc_hit_tokens);
        std::string resp = "{\"id\":" + json_quote(req_id) +
            ",\"object\":\"text_completion\",\"created\":" + std::to_string(created) +
            ",\"model\":" + json_quote(model_name) +
            ",\"choices\":" + choices_json +
            ",\"usage\":" + build_usage_json(prompt_tokens, total_comp_tokens, cached_tokens) + "}";
        send_json_response(fd, 200, resp);
        return;
    }

    if (!send_sse_headers(fd)) return;
    auto q = std::make_shared<SseEventQueue>();
    if (want_logprobs) {
        areq.on_token_ex = [q](int b, int32_t tid, const sybila::TokenLogprobInfo* lp) -> bool {
            return q->push(b, tid, lp);
        };
    } else {
        areq.on_token = [q](int b, int32_t tid) -> bool {
            return q->push(b, tid, nullptr);
        };
    }

    auto fut = std::async(std::launch::async, [&sctx, req_copy = std::move(areq), q]() mutable {
        auto r = sctx.engine.submit_and_wait(std::move(req_copy));
        q->mark_done();
        return r;
    });

    std::vector<sybila::proto::Utf8StreamDecoder> u8s(static_cast<size_t>(req_n));
    std::vector<sybila::proto::StopMatcher> sms;
    sms.reserve(static_cast<size_t>(req_n));
    for (int b = 0; b < req_n; ++b) sms.emplace_back(stop_strings);
    std::vector<SseTokenEvent> batch_evs;
    std::vector<uint8_t> stopped_b(static_cast<size_t>(req_n), 0);
    int stopped_cnt = 0;
    bool client_ok = true;

    while (q->pop_batch(batch_evs)) {
        for (const auto& ev : batch_evs) {
            if (!client_ok) break;
            const int b = (ev.branch_idx >= 0 && ev.branch_idx < req_n) ? ev.branch_idx : 0;
            if (stopped_b[static_cast<size_t>(b)]) continue;
            if (sctx.tok->is_eos_token(ev.token_id)) continue;
            std::string piece = u8s[static_cast<size_t>(b)].push(sctx.tok->decode_token_bytes(ev.token_id, true));
            if (!piece.empty() && !stop_strings.empty()) piece = sms[static_cast<size_t>(b)].push(piece);
            std::string lp_json;
            if (want_logprobs && ev.has_lp) {
                lp_json = format_legacy_completions_logprobs_json({ev.lp}, *sctx.tok);
            }
            if ((!piece.empty() || !lp_json.empty()) &&
                !send_all(fd, build_text_sse_chunk(req_id, created, model_name, piece, nullptr,
                                                   false, 0, 0, 0, b, lp_json))) {
                client_ok = false;
                q->cancel();
                break;
            }
            if (sms[static_cast<size_t>(b)].stopped()) {
                stopped_b[static_cast<size_t>(b)] = 1;
                ++stopped_cnt;
                q->cancel_branch(b);
                if (stopped_cnt >= req_n) {
                    q->cancel();
                    break;
                }
            }
        }
        if (!client_ok || stopped_cnt >= req_n) break;
    }

    auto res = fut.get();
    const int num_choices = std::max(1, std::min(req_n, static_cast<int>(res.output_tokens.size())));
    if (client_ok) {
        const int cached_tokens = std::max(0, res.prefix_cache_hit_tokens + res.cpu_arc_hit_tokens);
        int total_comp_tokens = 0;
        for (int b = 0; b < num_choices && client_ok; ++b) {
            std::string tail;
            if (!sms[static_cast<size_t>(b)].stopped()) {
                std::string u = u8s[static_cast<size_t>(b)].flush();
                if (!stop_strings.empty()) {
                    if (!u.empty()) tail += sms[static_cast<size_t>(b)].push(u);
                    tail += sms[static_cast<size_t>(b)].flush();
                } else {
                    tail = std::move(u);
                }
            }
            const auto& toks = (b < static_cast<int>(res.output_tokens.size()))
                ? res.output_tokens[static_cast<size_t>(b)]
                : std::vector<int32_t>{};
            const auto eng_fr = (b < static_cast<int>(res.finish_reasons.size()))
                ? res.finish_reasons[static_cast<size_t>(b)]
                : sybila::FinishReason::kRunning;
            const std::string fin = determine_finish_reason(
                eng_fr, toks, sctx.tok.get(), false, sms[static_cast<size_t>(b)].stopped());
            total_comp_tokens += static_cast<int>(toks.size());
            const bool emit_u_here = include_usage && (b + 1 == num_choices);
            client_ok = send_all(fd, build_text_sse_chunk(req_id, created, model_name, tail, fin.c_str(),
                                                          emit_u_here, prompt_tokens, total_comp_tokens,
                                                          cached_tokens, b));
        }
        if (client_ok) (void)send_all(fd, "data: [DONE]\n\n");
    }
}

void handle_anthropic_messages(int fd, const HttpRequest& req, ServerContext& sctx) {
    JsonValue root;
    std::string jerr;
    const std::string_view bv = req.body_view();
    if (!sybila::json::parse(bv.data(), bv.size(), root, &jerr) || !root.is_object()) {
        send_anthropic_error_json(fd, 400, "invalid_request_error", "Invalid JSON body: " + jerr);
        return;
    }

    const int max_seq = sctx.engine.config().max_seq_len;
    sybila::anthropic::TranslatedAnthropicRequest tr;
    std::string terr;
    if (!sybila::anthropic::translate_messages_request(root, tr, terr, max_seq)) {
        send_anthropic_error_json(fd, 400, "invalid_request_error", terr);
        return;
    }

    sybila::proto::ChatRenderOptions ropts;
    tr.fill_chat_render_options(sctx.manifest.family, ropts);

    int req_priority = 0;
    if (!parse_request_priority(root, req_priority, terr)) {
        send_anthropic_error_json(fd, 400, "invalid_request_error", terr);
        return;
    }

    sybila::AsyncRequest areq;
    areq.stop_on_eos = true;
    areq.priority    = req_priority;
    areq.n           = 1;

    std::string response_model_name;
    if (!resolve_requested_lora(
            root, sctx.opt.served_model_name,
            [&](std::string_view nm) { return sctx.engine.has_lora(nm); },
            areq.lora_name, response_model_name, terr)) {
        send_anthropic_error_json(fd, 404, "not_found_error", terr);
        return;
    }

    if (!attach_optional_grammar(root, sctx, ropts, areq, terr)) {
        send_anthropic_error_json(fd, 400, "invalid_request_error", terr);
        return;
    }

    auto rendered = sctx.codec->render_conversation(tr.messages, *sctx.tok, ropts);
    if (!rendered.ok) {
        send_anthropic_error_json(fd, 400, "invalid_request_error",
                                  "Failed rendering conversation: " + rendered.error);
        return;
    }

    int32_t anchor_len = rendered.sys_anchor_len;
    int32_t cc_unexp_len = 0;
    size_t  cc_img_cnt   = 0;
    if (tr.has_cache_control && tr.cache_breakpoint_msg_idx >= 0) {
        auto pfx_msgs = tr.build_cache_prefix_messages();
        if (pfx_msgs.is_array() && !pfx_msgs.aval.empty()) {
            sybila::proto::ChatRenderOptions pfx_opts = ropts;
            pfx_opts.add_generation_prompt  = false;
            pfx_opts.continue_final_message = false;
            auto pfx_ren = sctx.codec->render_conversation(pfx_msgs, *sctx.tok, pfx_opts);
            if (pfx_ren.ok && !pfx_ren.unexpanded_tokens.empty()) {
                cc_unexp_len = static_cast<int32_t>(pfx_ren.unexpanded_tokens.size());
                cc_img_cnt   = pfx_ren.image_urls.size();
            }
        }
    }

    if (!rendered.image_urls.empty()) {
        if (rendered.image_urls.size() > 64) {
            send_anthropic_error_json(fd, 400, "invalid_request_error",
                                      "Too many images in a single request (max 64)");
            return;
        }
        std::string mm_err;
        if (!sctx.vision.prepare_multimodal_prompt(
                rendered.unexpanded_tokens, rendered.image_urls,
                areq.prompt, areq.mm, &mm_err, /*allow_local_files=*/false)) {
            sync_vision_cache_metrics(sctx);
            send_anthropic_error_json(fd, 400, "invalid_request_error", mm_err);
            return;
        }
        sync_vision_cache_metrics(sctx);
        if (cc_unexp_len > 0) {
            int64_t expanded_cc = cc_unexp_len;
            const size_t nspans = std::min(cc_img_cnt, areq.mm.image_spans.size());
            for (size_t i = 0; i < nspans; ++i) {
                expanded_cc += std::max<int64_t>(0, static_cast<int64_t>(areq.mm.image_spans[i].token_len) - 1);
            }
            anchor_len = std::max<int32_t>(
                anchor_len,
                static_cast<int32_t>(std::min<int64_t>(expanded_cc, static_cast<int64_t>(areq.prompt.size()))));
        }
    } else {
        areq.prompt = std::move(rendered.unexpanded_tokens);
        if (cc_unexp_len > 0) {
            anchor_len = std::max<int32_t>(
                anchor_len,
                std::min<int32_t>(cc_unexp_len, static_cast<int32_t>(areq.prompt.size())));
        }
    }

    const int prompt_tokens = static_cast<int>(areq.prompt.size());
    if (prompt_tokens <= 0 || prompt_tokens >= max_seq) {
        send_anthropic_error_json(fd, 400, "invalid_request_error",
                                  "Prompt length (" + std::to_string(prompt_tokens) +
                                  ") exceeds max_seq_len (" + std::to_string(max_seq) + ")");
        return;
    }

    areq.sys_anchor_len = std::clamp<int>(anchor_len, 0, prompt_tokens);
    areq.max_new_tokens = std::min<int>(tr.max_tokens, max_seq - prompt_tokens);
    areq.sampling       = sctx.default_sampling;
    tr.apply_sampling_overrides(areq.sampling);
    if (rendered.effective_thinking_budget > 0) {
        areq.sampling.thinking_budget    = rendered.effective_thinking_budget;
        areq.sampling.think_end_token_id = sctx.tok->think_end_token_id();
    }

    const uint64_t rid_num    = g_req_counter.fetch_add(1, std::memory_order_relaxed);
    const std::string msg_id  = sybila::anthropic::make_message_id(rid_num);
    const std::string& model_name = response_model_name;
    const uint64_t tc_seed    = g_tool_seed.fetch_add(100, std::memory_order_relaxed);

    std::fprintf(stderr,
        "[sybila_server] req=%s /v1/messages stream=%d prio=%d grammar=%d anchor=%d prompt=%d max_new=%d temp=%.3f\n",
        msg_id.c_str(), tr.stream ? 1 : 0, req_priority, areq.grammar ? 1 : 0,
        areq.sys_anchor_len, prompt_tokens, areq.max_new_tokens, areq.sampling.temperature);

    if (!tr.stream) {
        auto parser = sctx.codec->create_stream_parser(
            *sctx.tok, ropts, rendered.starts_in_thinking, tc_seed, tr.stop_sequences);
        std::string reasoning, content;
        sybila::GenerateResult res;

        if (!tr.stop_sequences.empty()) {
            auto q = std::make_shared<SseEventQueue>();
            areq.on_token = [q](int, int32_t tid) -> bool { return q->push(0, tid, nullptr); };
            auto fut = std::async(std::launch::async, [&sctx, req_copy = std::move(areq), q]() mutable {
                auto r = sctx.engine.submit_and_wait(std::move(req_copy));
                q->mark_done();
                return r;
            });
            std::vector<SseTokenEvent> batch_evs;
            while (q->pop_batch(batch_evs)) {
                for (const auto& ev : batch_evs) {
                    auto d = parser->push_token(ev.token_id, *sctx.tok);
                    reasoning += d.reasoning_delta;
                    content   += d.content_delta;
                    if (parser->stopped_by_user_stop()) {
                        q->cancel();
                        break;
                    }
                }
            }
            res = fut.get();
            auto fdlt = parser->finish();
            reasoning += fdlt.reasoning_delta;
            content   += fdlt.content_delta;
        } else {
            res = sctx.engine.submit_and_wait(std::move(areq));
            const auto& toks = res.output_tokens.empty() ? std::vector<int32_t>{} : res.output_tokens[0];
            for (int32_t tid : toks) {
                auto d = parser->push_token(tid, *sctx.tok);
                reasoning += d.reasoning_delta;
                content   += d.content_delta;
            }
            auto fdlt = parser->finish();
            reasoning += fdlt.reasoning_delta;
            content   += fdlt.content_delta;
        }

        const auto& toks   = res.output_tokens.empty() ? std::vector<int32_t>{} : res.output_tokens[0];
        const auto eng_fr  = res.finish_reasons.empty() ? sybila::FinishReason::kRunning : res.finish_reasons[0];
        const auto& tcalls = parser->parsed_calls();
        const int comp_tokens   = static_cast<int>(toks.size());
        const int cached_tokens = std::max(0, res.prefix_cache_hit_tokens + res.cpu_arc_hit_tokens);

        sybila::anthropic::MessagesResponseInput resp_in;
        resp_in.id                = msg_id;
        resp_in.model             = model_name;
        resp_in.reasoning_content = std::move(reasoning);
        resp_in.content           = std::move(content);
        resp_in.tool_calls        = tcalls;
        resp_in.stop_reason       = sybila::anthropic::map_stop_reason(
            eng_fr, !tcalls.empty(), parser->stopped_by_user_stop());
        if (parser->stopped_by_user_stop() && tr.stop_sequences.size() == 1) {
            resp_in.stop_sequence = tr.stop_sequences[0];
        }
        resp_in.usage.input_tokens                = prompt_tokens;
        resp_in.usage.output_tokens               = comp_tokens;
        resp_in.usage.cache_read_input_tokens     = cached_tokens;
        resp_in.usage.cache_creation_input_tokens =
            tr.has_cache_control ? std::max(0, areq.sys_anchor_len - cached_tokens) : 0;

        send_json_response(fd, 200, sybila::anthropic::build_messages_response_json(resp_in));
        return;
    }

    // Anthropic SSE streaming
    if (!send_sse_headers(fd)) return;
    sybila::anthropic::AnthropicSseEncoder sse(msg_id, model_name, prompt_tokens, 0, 0);
    if (!send_all(fd, sse.emit_message_start())) return;

    auto q = std::make_shared<SseEventQueue>();
    areq.on_token = [q](int, int32_t tid) -> bool { return q->push(0, tid, nullptr); };

    auto fut = std::async(std::launch::async, [&sctx, req_copy = std::move(areq), q]() mutable {
        auto r = sctx.engine.submit_and_wait(std::move(req_copy));
        q->mark_done();
        return r;
    });

    auto parser = sctx.codec->create_stream_parser(
        *sctx.tok, ropts, rendered.starts_in_thinking, tc_seed, tr.stop_sequences);
    std::vector<SseTokenEvent> batch_evs;
    bool client_ok = true;

    while (q->pop_batch(batch_evs)) {
        for (const auto& ev : batch_evs) {
            if (!client_ok) break;
            auto d = parser->push_token(ev.token_id, *sctx.tok);
            std::string frame = sse.push_delta(d);
            if (!frame.empty() && !send_all(fd, frame)) {
                client_ok = false;
                q->cancel();
                break;
            }
            if (parser->stopped_by_user_stop()) {
                q->cancel();
                break;
            }
        }
        if (!client_ok || parser->stopped_by_user_stop()) break;
    }

    auto res = fut.get();
    if (client_ok) {
        auto fin_delta = parser->finish();
        std::string tail = sse.push_delta(fin_delta);
        if (!tail.empty()) client_ok = send_all(fd, tail);
    }
    if (client_ok) {
        const auto& toks  = res.output_tokens.empty() ? std::vector<int32_t>{} : res.output_tokens[0];
        const auto eng_fr = res.finish_reasons.empty() ? sybila::FinishReason::kRunning : res.finish_reasons[0];
        const char* sr = sybila::anthropic::map_stop_reason(
            eng_fr, parser->has_tool_calls(), parser->stopped_by_user_stop());
        std::string_view matched_ss;
        if (parser->stopped_by_user_stop() && tr.stop_sequences.size() == 1) {
            matched_ss = tr.stop_sequences[0];
        }
        (void)send_all(fd, sse.finish(sr, static_cast<int>(toks.size()), matched_ss));
    }
}

void handle_openai_responses(int fd, const HttpRequest& req, ServerContext& sctx) {
    JsonValue root;
    std::string jerr;
    const std::string_view bv = req.body_view();
    if (!sybila::json::parse(bv.data(), bv.size(), root, &jerr) || !root.is_object()) {
        send_error_json(fd, 400, "Invalid JSON body: " + jerr);
        return;
    }

    const int max_seq = sctx.engine.config().max_seq_len;
    sybila::responses::TranslatedResponsesRequest tr;
    std::string terr;
    if (!sybila::responses::translate_responses_request(root, tr, terr, max_seq)) {
        send_error_json(fd, 400, terr);
        return;
    }

    sybila::proto::ChatRenderOptions ropts;
    tr.fill_chat_render_options(sctx.manifest.family, ropts);

    int req_priority = 0;
    if (!parse_request_priority(root, req_priority, terr)) {
        send_error_json(fd, 400, terr);
        return;
    }

    sybila::AsyncRequest areq;
    areq.stop_on_eos = true;
    areq.priority    = req_priority;
    areq.n           = 1;

    std::string response_model_name;
    if (!resolve_requested_lora(
            root, sctx.opt.served_model_name,
            [&](std::string_view nm) { return sctx.engine.has_lora(nm); },
            areq.lora_name, response_model_name, terr)) {
        send_error_json(fd, 404, terr, "model_not_found");
        return;
    }

    if (!attach_optional_grammar(root, sctx, ropts, areq, terr)) {
        send_error_json(fd, 400, terr);
        return;
    }

    auto rendered = sctx.codec->render_conversation(tr.messages, *sctx.tok, ropts);
    if (!rendered.ok) {
        send_error_json(fd, 400, "Failed rendering conversation: " + rendered.error);
        return;
    }
    areq.sys_anchor_len = rendered.sys_anchor_len;

    if (!rendered.image_urls.empty()) {
        if (rendered.image_urls.size() > 64) {
            send_error_json(fd, 400, "Too many images in a single request (max 64)");
            return;
        }
        std::string mm_err;
        if (!sctx.vision.prepare_multimodal_prompt(
                rendered.unexpanded_tokens, rendered.image_urls,
                areq.prompt, areq.mm, &mm_err, /*allow_local_files=*/false)) {
            sync_vision_cache_metrics(sctx);
            send_error_json(fd, 400, mm_err);
            return;
        }
        sync_vision_cache_metrics(sctx);
    } else {
        areq.prompt = std::move(rendered.unexpanded_tokens);
    }

    const int prompt_tokens = static_cast<int>(areq.prompt.size());
    if (prompt_tokens <= 0 || prompt_tokens >= max_seq) {
        send_error_json(fd, 400, "Prompt length (" + std::to_string(prompt_tokens) +
                        ") exceeds max_seq_len (" + std::to_string(max_seq) + ")");
        return;
    }

    areq.max_new_tokens = std::min<int>(tr.max_output_tokens, max_seq - prompt_tokens);
    areq.sampling       = sctx.default_sampling;
    tr.apply_sampling_overrides(areq.sampling);
    if (rendered.effective_thinking_budget > 0) {
        areq.sampling.thinking_budget    = rendered.effective_thinking_budget;
        areq.sampling.think_end_token_id = sctx.tok->think_end_token_id();
    }

    const uint64_t rid_num     = g_req_counter.fetch_add(1, std::memory_order_relaxed);
    const std::string resp_id  = sybila::responses::make_response_id(rid_num);
    const int64_t created_at   = static_cast<int64_t>(std::time(nullptr));
    const std::string& model_name = response_model_name;
    const uint64_t tc_seed     = g_tool_seed.fetch_add(100, std::memory_order_relaxed);

    std::fprintf(stderr,
        "[sybila_server] req=%s /v1/responses stream=%d prio=%d grammar=%d prompt=%d max_new=%d temp=%.3f\n",
        resp_id.c_str(), tr.stream ? 1 : 0, req_priority, areq.grammar ? 1 : 0,
        prompt_tokens, areq.max_new_tokens, areq.sampling.temperature);

    if (!tr.stream) {
        auto parser = sctx.codec->create_stream_parser(
            *sctx.tok, ropts, rendered.starts_in_thinking, tc_seed, tr.stop_strings);
        std::string reasoning, content;
        sybila::GenerateResult res;

        if (!tr.stop_strings.empty()) {
            auto q = std::make_shared<SseEventQueue>();
            areq.on_token = [q](int, int32_t tid) -> bool { return q->push(0, tid, nullptr); };
            auto fut = std::async(std::launch::async, [&sctx, req_copy = std::move(areq), q]() mutable {
                auto r = sctx.engine.submit_and_wait(std::move(req_copy));
                q->mark_done();
                return r;
            });
            std::vector<SseTokenEvent> batch_evs;
            while (q->pop_batch(batch_evs)) {
                for (const auto& ev : batch_evs) {
                    auto d = parser->push_token(ev.token_id, *sctx.tok);
                    reasoning += d.reasoning_delta;
                    content   += d.content_delta;
                    if (parser->stopped_by_user_stop()) {
                        q->cancel();
                        break;
                    }
                }
            }
            res = fut.get();
            auto fdlt = parser->finish();
            reasoning += fdlt.reasoning_delta;
            content   += fdlt.content_delta;
        } else {
            res = sctx.engine.submit_and_wait(std::move(areq));
            const auto& toks = res.output_tokens.empty() ? std::vector<int32_t>{} : res.output_tokens[0];
            for (int32_t tid : toks) {
                auto d = parser->push_token(tid, *sctx.tok);
                reasoning += d.reasoning_delta;
                content   += d.content_delta;
            }
            auto fdlt = parser->finish();
            reasoning += fdlt.reasoning_delta;
            content   += fdlt.content_delta;
        }

        const auto& toks   = res.output_tokens.empty() ? std::vector<int32_t>{} : res.output_tokens[0];
        const auto eng_fr  = res.finish_reasons.empty() ? sybila::FinishReason::kRunning : res.finish_reasons[0];
        const auto& tcalls = parser->parsed_calls();
        const int comp_tokens   = static_cast<int>(toks.size());
        const int cached_tokens = std::max(0, res.prefix_cache_hit_tokens + res.cpu_arc_hit_tokens);
        const int reasoning_toks = reasoning.empty()
            ? 0
            : static_cast<int>(sctx.tok->encode(reasoning, false, false, false).size());

        sybila::responses::ResponsesBuildInput bin;
        bin.id                = resp_id;
        bin.created_at        = created_at;
        bin.model             = model_name;
        bin.status            = sybila::responses::map_response_status(
            eng_fr, !tcalls.empty(), parser->stopped_by_user_stop());
        bin.reasoning_content = std::move(reasoning);
        bin.content           = std::move(content);
        bin.tool_calls        = tcalls;
        bin.usage             = sybila::responses::ResponsesUsage{
            prompt_tokens, cached_tokens, comp_tokens, reasoning_toks
        };
        send_json_response(fd, 200, sybila::responses::build_responses_json(bin));
        return;
    }

    // OpenAI Responses SSE streaming
    if (!send_sse_headers(fd)) return;
    sybila::responses::ResponsesSseEncoder sse(resp_id, model_name, created_at);
    if (!send_all(fd, sse.emit_created())) return;

    auto q = std::make_shared<SseEventQueue>();
    areq.on_token = [q](int, int32_t tid) -> bool { return q->push(0, tid, nullptr); };

    auto fut = std::async(std::launch::async, [&sctx, req_copy = std::move(areq), q]() mutable {
        auto r = sctx.engine.submit_and_wait(std::move(req_copy));
        q->mark_done();
        return r;
    });

    auto parser = sctx.codec->create_stream_parser(
        *sctx.tok, ropts, rendered.starts_in_thinking, tc_seed, tr.stop_strings);
    std::vector<SseTokenEvent> batch_evs;
    std::string reasoning_accum;
    bool client_ok = true;

    while (q->pop_batch(batch_evs)) {
        for (const auto& ev : batch_evs) {
            if (!client_ok) break;
            auto d = parser->push_token(ev.token_id, *sctx.tok);
            reasoning_accum += d.reasoning_delta;
            std::string frame = sse.push_delta(d);
            if (!frame.empty() && !send_all(fd, frame)) {
                client_ok = false;
                q->cancel();
                break;
            }
            if (parser->stopped_by_user_stop()) {
                q->cancel();
                break;
            }
        }
        if (!client_ok || parser->stopped_by_user_stop()) break;
    }

    auto res = fut.get();
    if (client_ok) {
        auto fin_delta = parser->finish();
        reasoning_accum += fin_delta.reasoning_delta;
        std::string tail = sse.push_delta(fin_delta);
        if (!tail.empty()) client_ok = send_all(fd, tail);
    }
    if (client_ok) {
        const auto& toks   = res.output_tokens.empty() ? std::vector<int32_t>{} : res.output_tokens[0];
        const auto eng_fr  = res.finish_reasons.empty() ? sybila::FinishReason::kRunning : res.finish_reasons[0];
        const int comp_tokens    = static_cast<int>(toks.size());
        const int cached_tokens  = std::max(0, res.prefix_cache_hit_tokens + res.cpu_arc_hit_tokens);
        const int reasoning_toks = reasoning_accum.empty()
            ? 0
            : static_cast<int>(sctx.tok->encode(reasoning_accum, false, false, false).size());
        const char* status = sybila::responses::map_response_status(
            eng_fr, parser->has_tool_calls(), parser->stopped_by_user_stop());
        (void)send_all(fd, sse.finish(
            sybila::responses::ResponsesUsage{prompt_tokens, cached_tokens, comp_tokens, reasoning_toks},
            status));
    }
}

void handle_connection(int fd, ServerContext& sctx) {
    struct timeval tv{};
    tv.tv_sec = 1;
    tv.tv_usec = 0;
    (void)::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    (void)::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
    int one = 1;
    if (sctx.opt.unix_socket.empty()) {
        (void)::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
    }

    HttpRequest req;
    std::string raw_hdr_buf;
    size_t body_start = 0;
    ScopedFd rx_body_fd;
    bool is_chunked = false;
    size_t clen = 0;
    int err_status = 400;
    std::string err_msg;
    const bool allow_scm_rights = !sctx.opt.unix_socket.empty();
    if (!read_http_headers(fd, req, allow_scm_rights, raw_hdr_buf, body_start, rx_body_fd,
                           is_chunked, clen, err_status, err_msg)) {
        send_error_json(fd, err_status, err_msg);
        ::close(fd);
        return;
    }

    if (req.method == "OPTIONS") {
        send_json_response(fd, 204, "");
        ::close(fd);
        return;
    }

    const bool peer_local = is_local_or_uds_peer(fd, allow_scm_rights);
    const bool is_authed  = check_server_auth(req.headers, sctx.opt.api_key);

    if (req.method == "GET" && req.path == "/health") {
        const auto& c       = sctx.engine.config();
        const auto m        = sctx.engine.metrics();
        const int sleep_lvl = sctx.engine.sleep_level();
        const bool sleeping = (sleep_lvl > 0);
        std::string b = "{\"status\":" + json_quote(sleeping ? "sleeping" : "ok") +
            ",\"sleeping\":" + (sleeping ? "true" : "false") +
            ",\"sleep_level\":" + std::to_string(sleep_lvl) +
            ",\"family\":" + json_quote(sybila::model_family_name(sctx.manifest.family)) +
            ",\"tokenizer\":" + json_quote(sybila::tokenizer_kind_name(sctx.manifest.tokenizer_kind)) +
            ",\"model\":" + json_quote(sctx.opt.served_model_name) +
            ",\"preset\":" + json_quote(sctx.opt.preset_name) +
            ",\"pp\":" + std::to_string(sctx.opt.pp_size) +
            ",\"dp\":" + std::to_string(c.dp_size) +
            ",\"tp\":" + std::to_string(c.tp_size) +
            ",\"ep\":" + std::to_string(c.ep_size) +
            ",\"spec_k\":" + std::to_string(c.spec_k) +
            ",\"sliding_k\":" + (c.enable_sliding_k ? "true" : "false") +
            ",\"ngram_spec\":" + (c.enable_ngram_spec ? "true" : "false") +
            ",\"grammar\":" + (sctx.vocab_index.is_built() ? "true" : "false") +
            ",\"max_seq_len\":" + std::to_string(c.max_seq_len) +
            ",\"vision\":" + (sctx.vision.is_loaded() ? "true" : "false") +
            ",\"default_temperature\":" + fmt_json_float(sctx.default_sampling.temperature) +
            ",\"default_top_p\":" + fmt_json_float(sctx.default_sampling.top_p) +
            ",\"default_top_k\":" + std::to_string(sctx.default_sampling.top_k) +
            ",\"default_min_p\":" + fmt_json_float(sctx.default_sampling.min_p) +
            ",\"active_requests\":" + std::to_string(m.active_requests) +
            ",\"kv_blocks_used\":" + std::to_string(m.kv_blocks_used) +
            ",\"kv_blocks_total\":" + std::to_string(m.kv_blocks_total) +
            ",\"shm_rx_transfers\":" + std::to_string(g_shm_rx_transfers.load(std::memory_order_relaxed)) +
            ",\"shm_rx_bytes\":" + std::to_string(g_shm_rx_bytes.load(std::memory_order_relaxed)) +
            ",\"loras\":[";
        const auto active_loras = sctx.engine.list_loras();
        bool first_l = true;
        for (const auto& li : active_loras) {
            if (li.unloading) continue;
            if (!first_l) b.push_back(',');
            first_l = false;
            b += json_quote(li.name);
        }
        b += "]}";
        send_json_response(fd, 200, b);
        ::close(fd);
        return;
    }

    // Prometheus / OpenMetrics scrape endpoint (loopback/AF_UNIX OR authenticated Bearer/x-api-key)
    if (req.method == "GET" && req.path == "/metrics") {
        if (!peer_local && !is_authed) {
            send_error_json(fd, 401, "Invalid or missing API key", "authentication_error");
            ::close(fd);
            return;
        }
        sync_vision_cache_metrics(sctx);
        const auto snap = sctx.engine.metrics();
        const std::string prom = sctx.engine.metrics_registry().render_prometheus(
            sctx.opt.served_model_name,
            sybila::model_family_name(sctx.manifest.family),
            snap,
            sctx.engine.sleep_level());
        send_text_response(fd, 200, "text/plain; version=0.0.4; charset=utf-8", prom);
        ::close(fd);
        return;
    }

    // AUTH CHECK STRICTLY BEFORE READING REQUEST BODY OR MAPPING SCM_RIGHTS MEMFD!
    if (!is_authed) {
        if (req.path == "/v1/messages") {
            send_anthropic_error_json(fd, 401, "authentication_error", "Invalid or missing API key");
        } else {
            send_error_json(fd, 401, "Invalid or missing API key", "authentication_error");
        }
        ::close(fd);
        return;
    }

    if (req.method == "GET" && req.path == "/v1/models") {
        std::string b = "{\"object\":\"list\",\"data\":[{\"id\":" +
            json_quote(sctx.opt.served_model_name) +
            ",\"object\":\"model\",\"created\":" + std::to_string(sctx.boot_ts) +
            ",\"owned_by\":\"sybila_core\"}";
        for (const auto& li : sctx.engine.list_loras()) {
            if (li.unloading) continue;
            const std::string full_id = sctx.opt.served_model_name + ":" + li.name;
            b += ",{\"id\":" + json_quote(full_id) +
                 ",\"object\":\"model\",\"created\":" + std::to_string(sctx.boot_ts) +
                 ",\"owned_by\":\"sybila_core\",\"parent\":" + json_quote(sctx.opt.served_model_name) +
                 ",\"root\":" + json_quote(sctx.opt.served_model_name) + "}";
        }
        b += "]}";
        send_json_response(fd, 200, b);
    } else if (req.method == "GET" && req.path == "/admin/lora/list") {
        if (!peer_local) {
            send_error_json(fd, 403, "Admin endpoints are restricted to localhost loopback or AF_UNIX", "permission_error");
            ::close(fd);
            return;
        }
        const auto adapters = sctx.engine.list_loras();
        std::string b = "{\"model\":" + json_quote(sctx.opt.served_model_name) +
                        ",\"max_loras\":" + std::to_string(sctx.engine.lora_manager().max_loras()) +
                        ",\"max_rank\":" + std::to_string(sctx.engine.lora_manager().max_rank()) +
                        ",\"loras\":[";
        for (size_t i = 0; i < adapters.size(); ++i) {
            const auto& li = adapters[i];
            if (i > 0) b.push_back(',');
            b += "{\"name\":" + json_quote(li.name) +
                 ",\"model_id\":" + json_quote(sctx.opt.served_model_name + ":" + li.name) +
                 ",\"path\":" + json_quote(li.path) +
                 ",\"slot_id\":" + std::to_string(li.slot_id) +
                 ",\"uid\":" + std::to_string(li.uid) +
                 ",\"rank\":" + std::to_string(li.rank) +
                 ",\"alpha\":" + fmt_json_float(li.alpha) +
                 ",\"scale\":" + fmt_json_float(li.scale) +
                 ",\"use_rslora\":" + (li.use_rslora ? "true" : "false") +
                 ",\"active_requests\":" + std::to_string(li.active_requests) +
                 ",\"num_modules\":" + std::to_string(li.num_modules) +
                 ",\"vram_bytes\":" + std::to_string(li.vram_bytes) +
                 ",\"unloading\":" + (li.unloading ? "true" : "false") + "}";
        }
        b += "]}";
        send_json_response(fd, 200, b);
    } else if (req.method == "POST" && req.path == "/admin/lora/load") {
        if (!peer_local) {
            send_error_json(fd, 403, "Admin endpoints are restricted to localhost loopback or AF_UNIX", "permission_error");
            ::close(fd);
            return;
        }
        if (!read_http_body(fd, req, allow_scm_rights, raw_hdr_buf, body_start, rx_body_fd,
                            is_chunked, clen, err_status, err_msg)) {
            send_error_json(fd, err_status, err_msg);
            ::close(fd);
            return;
        }
        JsonValue body_j;
        std::string jerr;
        const std::string_view bv = req.body_view();
        if (!sybila::json::parse(bv.data(), bv.size(), body_j, &jerr) || !body_j.is_object()) {
            send_error_json(fd, 400, "Invalid JSON body: " + jerr);
            ::close(fd);
            return;
        }
        std::string lpath, lname;
        if (const auto* jp = body_j.get("path"); jp && jp->is_string()) lpath = jp->sval;
        else if (const auto* jp2 = body_j.get("lora_path"); jp2 && jp2->is_string()) lpath = jp2->sval;
        if (const auto* jn = body_j.get("name"); jn && jn->is_string()) lname = jn->sval;
        else if (const auto* jn2 = body_j.get("lora_name"); jn2 && jn2->is_string()) lname = jn2->sval;
        if (lpath.empty()) {
            send_error_json(fd, 400, "Missing 'path' (HF PEFT adapter directory)");
            ::close(fd);
            return;
        }
        if (lname.empty()) {
            lname = sybila::derive_lora_name_from_path(lpath);
        }
        std::string lerr;
        if (!sctx.engine.load_lora(lname, lpath, &lerr)) {
            send_error_json(fd, 400, lerr);
        } else {
            send_json_response(fd, 200,
                "{\"status\":\"loaded\",\"name\":" + json_quote(lname) +
                ",\"model_id\":" + json_quote(sctx.opt.served_model_name + ":" + lname) +
                ",\"path\":" + json_quote(lpath) + "}");
        }
    } else if (req.method == "POST" && req.path == "/admin/lora/unload") {
        if (!peer_local) {
            send_error_json(fd, 403, "Admin endpoints are restricted to localhost loopback or AF_UNIX", "permission_error");
            ::close(fd);
            return;
        }
        if (!read_http_body(fd, req, allow_scm_rights, raw_hdr_buf, body_start, rx_body_fd,
                            is_chunked, clen, err_status, err_msg)) {
            send_error_json(fd, err_status, err_msg);
            ::close(fd);
            return;
        }
        std::string lname;
        if (const auto qn = parse_query_string_param(req.target, "name"); qn && !qn->empty()) {
            lname = *qn;
        } else {
            const std::string_view bv = req.body_view();
            if (!bv.empty()) {
                JsonValue body_j;
                if (sybila::json::parse(bv.data(), bv.size(), body_j, nullptr) && body_j.is_object()) {
                    if (const auto* jn = body_j.get("name"); jn && jn->is_string()) lname = jn->sval;
                    else if (const auto* jn2 = body_j.get("lora_name"); jn2 && jn2->is_string()) lname = jn2->sval;
                }
            }
        }
        if (lname.empty()) {
            send_error_json(fd, 400, "Missing adapter 'name' in JSON body or ?name= query");
            ::close(fd);
            return;
        }
        std::string lerr;
        if (!sctx.engine.unload_lora(lname, &lerr)) {
            send_error_json(fd, 404, lerr, "not_found");
        } else {
            send_json_response(fd, 200,
                "{\"status\":\"unloaded\",\"name\":" + json_quote(lname) + "}");
        }
    } else if (req.method == "POST" && req.path == "/admin/sleep") {
        if (!peer_local) {
            send_error_json(fd, 403, "Admin endpoints are restricted to localhost loopback or AF_UNIX", "permission_error");
            ::close(fd);
            return;
        }
        int level = 1;
        if (const auto lvl_opt = parse_query_string_param(req.target, "level"); lvl_opt.has_value() && !lvl_opt->empty()) {
            if (*lvl_opt == "1") level = 1;
            else if (*lvl_opt == "2") level = 2;
            else {
                send_error_json(fd, 400, "Invalid ?level=<1|2> query parameter");
                ::close(fd);
                return;
            }
        }
        if (!sctx.engine.sleep(level)) {
            send_error_json(fd, 500, "Engine sleep failed", "server_error");
        } else {
            send_json_response(fd, 200,
                "{\"status\":\"sleeping\",\"sleep_level\":" + std::to_string(sctx.engine.sleep_level()) + "}");
        }
    } else if (req.method == "POST" && req.path == "/admin/wake_up") {
        if (!peer_local) {
            send_error_json(fd, 403, "Admin endpoints are restricted to localhost loopback or AF_UNIX", "permission_error");
            ::close(fd);
            return;
        }
        if (!sctx.engine.wake_up()) {
            send_error_json(fd, 500, "Engine wake_up failed", "server_error");
        } else {
            send_json_response(fd, 200, "{\"status\":\"awake\",\"sleep_level\":0}");
        }
    } else if (req.method == "POST" && (req.path == "/tokenize" || req.path == "/detokenize")) {
        if (!read_http_body(fd, req, allow_scm_rights, raw_hdr_buf, body_start, rx_body_fd,
                            is_chunked, clen, err_status, err_msg)) {
            send_error_json(fd, err_status, err_msg);
            ::close(fd);
            return;
        }
        if (req.path == "/tokenize") handle_tokenize(fd, req, sctx);
        else handle_detokenize(fd, req, sctx);
    } else if (req.method == "POST" &&
               (req.path == "/v1/chat/completions" || req.path == "/v1/completions" ||
                req.path == "/v1/messages" || req.path == "/v1/responses")) {
        if (sctx.engine.is_sleeping()) {
            if (req.path == "/v1/messages") {
                send_anthropic_error_json(fd, 503, "overloaded_error",
                                          "Worker is sleeping; call /admin/wake_up");
            } else {
                send_error_json(fd, 503, "Worker is sleeping; call /admin/wake_up",
                                "service_unavailable_error");
            }
            ::close(fd);
            return;
        }
        if (!read_http_body(fd, req, allow_scm_rights, raw_hdr_buf, body_start, rx_body_fd,
                            is_chunked, clen, err_status, err_msg)) {
            if (req.path == "/v1/messages") {
                send_anthropic_error_json(fd, err_status, "invalid_request_error", err_msg);
            } else {
                send_error_json(fd, err_status, err_msg);
            }
            ::close(fd);
            return;
        }
        if (req.path == "/v1/chat/completions")      handle_chat_completions(fd, req, sctx);
        else if (req.path == "/v1/completions")      handle_completions(fd, req, sctx);
        else if (req.path == "/v1/messages")         handle_anthropic_messages(fd, req, sctx);
        else                                         handle_openai_responses(fd, req, sctx);
    } else {
        send_error_json(fd, 404, "Endpoint not found");
    }
    ::close(fd);
}

void send_server_busy(int fd) {
    struct timeval tv{0, 200000};
    (void)::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
    send_error_json(fd, 503, "Server busy: HTTP connection queue full");
}

} // namespace

int main(int argc, char** argv) {
    ::signal(SIGPIPE, SIG_IGN);
    {
        struct sigaction sa{};
        sa.sa_handler = handle_signal;
        sigemptyset(&sa.sa_mask);
        sa.sa_flags = 0;
        ::sigaction(SIGINT, &sa, nullptr);
        ::sigaction(SIGTERM, &sa, nullptr);
    }

    ServerContext sctx;
    sctx.boot_ts = static_cast<int64_t>(std::time(nullptr));

    int dev_cnt = 0;
    (void)hipGetDeviceCount(&dev_cnt);
    size_t vram_per_gpu = 0;
    if (dev_cnt > 0) {
        hipDeviceProp_t prop{};
        if (hipGetDeviceProperties(&prop, 0) == hipSuccess) {
            vram_per_gpu = prop.totalGlobalMem;
        }
    }
    bool list_presets = false, show_help = false;
    std::string err;
    if (!parse_server_args(argc, argv, sctx.opt, list_presets, show_help, &err, dev_cnt, {}, true, vram_per_gpu)) {
        std::fprintf(stderr, "[sybila_server] ERROR: %s\n", err.c_str());
        return 1;
    }
    if (show_help) {
        print_usage(argv[0]);
        return 0;
    }
    if (list_presets) {
        auto dirs = sybila::default_profile_search_dirs(argv[0]);
        std::printf("%s", sybila::format_presets_table(sybila::list_all_presets(dirs)).c_str());
        return 0;
    }

    // 1. Auto-detect model family & load manifest
    if (!sybila::ModelManifest::detect_and_load(sctx.opt.model_dir, sctx.manifest, &err)) {
        std::fprintf(stderr, "[sybila_server] ERROR: ModelManifest detect_and_load failed: %s\n", err.c_str());
        return 1;
    }
    sctx.default_sampling = resolve_default_sampling(
        sctx.manifest.family, sctx.opt.model_dir, sctx.opt, &sctx.default_sampling_from_gen_cfg);

    // 2. Auto-load tokenizer & chat/tool codec
    sctx.tok = sybila::ITokenizer::load_from_dir(sctx.opt.model_dir, &err);
    if (!sctx.tok || !sctx.tok->is_loaded()) {
        std::fprintf(stderr, "[sybila_server] ERROR: Tokenizer load failed: %s\n", err.c_str());
        return 1;
    }
    sctx.codec = sybila::proto::IChatToolCodec::create(sctx.manifest.family);
    if (!sctx.codec) {
        std::fprintf(stderr, "[sybila_server] ERROR: Unsupported model family for chat codec\n");
        return 1;
    }
    if (sctx.opt.enable_grammar) {
        const auto gt0 = std::chrono::steady_clock::now();
        if (sctx.vocab_index.build(*sctx.tok, sctx.manifest.vocab_size)) {
            const double gms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - gt0).count();
            std::fprintf(stderr,
                "[sybila_server] Built grammar VocabIndex (vocab=%d, trie_nodes=%zu, %.1f ms)\n",
                sctx.vocab_index.vocab_size(), sctx.vocab_index.trie_node_count(), gms);
        } else {
            std::fprintf(stderr, "[sybila_server] WARNING: VocabIndex build failed; constrained decoding disabled\n");
        }
    }

    // 3. Configure EngineConfig with sequential/explicit GPU selection (PP x TP <= 8)
    sybila::EngineConfig cfg;
    cfg.model_dir      = sctx.opt.model_dir;
    cfg.opt_dir        = sctx.opt.opt_dir;
    cfg.kernel_backend = sctx.opt.kernel_backend;
    cfg.tp_size        = sctx.opt.tp_size;
    cfg.pp_size        = sctx.opt.pp_size;
    cfg.dp_size        = sctx.opt.dp_size;
    cfg.ep_size        = sctx.opt.ep_size;
    const int total_ranks = cfg.total_ranks();
    if (!select_safe_default_devices(total_ranks, dev_cnt, sctx.opt.devices, cfg.device_ids, &err)) {
        std::fprintf(stderr, "[sybila_server] ERROR: %s\n", err.c_str());
        return 1;
    }
    cfg.max_batch_size         = sctx.opt.max_batch_size;
    cfg.max_seq_len            = sctx.opt.max_seq_len;
    cfg.kv_pool_tokens         = sctx.opt.kv_pool_tokens;
    cfg.prefill_chunk_size     = sctx.opt.prefill_chunk_size;
    cfg.max_batched_tokens     = std::max(sctx.opt.prefill_chunk_size, cfg.max_batch_size * (sybila::kMaxSpecK + 1));
    cfg.prefix_cache_slots     = sctx.opt.prefix_cache_slots;
    cfg.cpu_offload_bytes      = sctx.opt.cpu_offload_bytes;
    cfg.spec_k                 = sctx.opt.spec_k;
    cfg.load_spec              = sctx.opt.load_spec;
    cfg.load_ple               = sctx.opt.load_ple;
    cfg.ple_on_host            = sctx.opt.ple_on_host;
    cfg.load_engram            = sctx.opt.load_engram;
    cfg.load_vision            = false; // external VisionFrontend initialized BEFORE engine.init()!
    cfg.kv_quant               = sctx.opt.kv_quant;
    cfg.idx_fp8                = sctx.opt.idx_fp8;
    cfg.use_mxfp8_decode       = sctx.opt.use_mxfp8_decode;
    cfg.quant_lm_head_mxfp8    = sctx.opt.quant_lm_head_mxfp8;
    cfg.enable_short_bypass    = sctx.opt.enable_short_bypass;
    cfg.enable_hipgraph        = sctx.opt.enable_hipgraph;
    cfg.enable_dual_stream     = sctx.opt.enable_dual_stream;
    cfg.enable_track_a_cumask  = sctx.opt.enable_track_a_cumask;
    cfg.track_a_main_cus       = sctx.opt.track_a_main_cus;
    cfg.enable_hsaco           = sctx.opt.enable_hsaco;
    cfg.enable_sliding_k       = sctx.opt.enable_sliding_k;
    cfg.enable_ngram_spec      = sctx.opt.enable_ngram_spec;
    cfg.ngram_spec_k           = sctx.opt.ngram_spec_k;
    cfg.adaptive_prefill_chunk = sctx.opt.adaptive_prefill_chunk;
    cfg.burst_steps            = sctx.opt.burst_steps;
    cfg.max_loras              = sctx.opt.max_loras;
    cfg.max_lora_rank          = sctx.opt.max_lora_rank;
    cfg.initial_loras          = sctx.opt.loras;
    cfg.lora_dir               = sctx.opt.lora_dir;
    cfg.lora_merge_path        = sctx.opt.lora_merge_path;

    // 4. PRE-ALLOCATE Vision weights + VisionScratch BEFORE engine.init() (Audit Fix Q10!)
    if (sctx.opt.load_vision && sctx.manifest.has_vision) {
        const int vis_dev = cfg.device_ids[static_cast<size_t>(std::min(sctx.opt.vision_device_idx, cfg.tp_size - 1))];
        if (!sctx.vision.init(sctx.manifest, vis_dev, sctx.opt.vision_max_size)) {
            std::fprintf(stderr, "[sybila_server] WARNING: VisionFrontend init failed; continuing text-only\n");
        }
    }

    // 5. Initialize SybilaEngine, attach tokenizer & start continuous batching scheduler
    if (!sctx.engine.init(cfg)) {
        std::fprintf(stderr, "[sybila_server] ERROR: SybilaEngine::init failed!\n");
        sctx.vision.shutdown();
        return 1;
    }
    sctx.engine.set_tokenizer(sctx.tok.get());
    sctx.engine.start_scheduler();

    // 6. Bind & serve OpenAI HTTP/SSE (AF_UNIX 0600 with 0 TCP ports, or TCP AF_INET)
    const bool using_uds = !sctx.opt.unix_socket.empty();
    int lfd = -1;
    std::string listen_endpoint;

    if (using_uds) {
        namespace fs = std::filesystem;
        const std::string& spath = sctx.opt.unix_socket;
        struct sockaddr_un uaddr{};
        if (spath.size() >= sizeof(uaddr.sun_path)) {
            std::fprintf(stderr, "[sybila_server] ERROR: --unix-socket path too long (%zu >= %zu)\n",
                         spath.size(), sizeof(uaddr.sun_path));
            sctx.engine.shutdown();
            sctx.vision.shutdown();
            return 1;
        }
        fs::path p(spath);
        if (p.has_parent_path()) {
            std::error_code ec;
            const bool created = fs::create_directories(p.parent_path(), ec);
            if (ec) {
                std::fprintf(stderr, "[sybila_server] ERROR: failed creating parent dir for %s: %s\n",
                             spath.c_str(), ec.message().c_str());
                sctx.engine.shutdown();
                sctx.vision.shutdown();
                return 1;
            }
            if (created) {
                (void)::chmod(p.parent_path().c_str(), 0700);
            }
        }
        struct stat st{};
        if (::lstat(spath.c_str(), &st) == 0) {
            if (!S_ISSOCK(st.st_mode)) {
                std::fprintf(stderr, "[sybila_server] ERROR: --unix-socket '%s' exists and is not a socket\n",
                             spath.c_str());
                sctx.engine.shutdown();
                sctx.vision.shutdown();
                return 1;
            }
            (void)::unlink(spath.c_str());
        }

        lfd = ::socket(AF_UNIX, SOCK_STREAM, 0);
        if (lfd < 0) {
            std::fprintf(stderr, "[sybila_server] ERROR: socket(AF_UNIX) failed: %s\n", std::strerror(errno));
            sctx.engine.shutdown();
            sctx.vision.shutdown();
            return 1;
        }
        uaddr.sun_family = AF_UNIX;
        std::memcpy(uaddr.sun_path, spath.data(), spath.size() + 1);

        // Create socket with restrictive umask (0600) from birth — zero permission race window!
        const mode_t old_mask = ::umask(0177);
        const int brc = ::bind(lfd, reinterpret_cast<struct sockaddr*>(&uaddr), sizeof(uaddr));
        ::umask(old_mask);
        if (brc < 0 || ::listen(lfd, 128) < 0) {
            std::fprintf(stderr, "[sybila_server] ERROR: bind/listen unix://%s failed: %s\n",
                         spath.c_str(), std::strerror(errno));
            ::close(lfd);
            (void)::unlink(spath.c_str());
            sctx.engine.shutdown();
            sctx.vision.shutdown();
            return 1;
        }
        (void)::chmod(spath.c_str(), 0600);
        listen_endpoint = "unix://" + spath + " (mode=0600, 0 TCP ports)";
    } else {
        lfd = ::socket(AF_INET, SOCK_STREAM, 0);
        if (lfd < 0) {
            std::fprintf(stderr, "[sybila_server] ERROR: socket() failed: %s\n", std::strerror(errno));
            sctx.engine.shutdown();
            sctx.vision.shutdown();
            return 1;
        }
        int optval = 1;
        (void)::setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &optval, sizeof(optval));

        struct sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port   = htons(static_cast<uint16_t>(sctx.opt.port));
        if (::inet_pton(AF_INET, sctx.opt.host.c_str(), &addr.sin_addr) <= 0) {
            std::fprintf(stderr, "[sybila_server] ERROR: Invalid bind host '%s'\n", sctx.opt.host.c_str());
            ::close(lfd);
            sctx.engine.shutdown();
            sctx.vision.shutdown();
            return 1;
        }
        if (::bind(lfd, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) < 0 ||
            ::listen(lfd, 128) < 0) {
            std::fprintf(stderr, "[sybila_server] ERROR: bind/listen %s:%d failed: %s\n",
                         sctx.opt.host.c_str(), sctx.opt.port, std::strerror(errno));
            ::close(lfd);
            sctx.engine.shutdown();
            sctx.vision.shutdown();
            return 1;
        }
        listen_endpoint = "http://" + sctx.opt.host + ":" + std::to_string(sctx.opt.port);
    }
    g_listen_fd.store(lfd, std::memory_order_release);

    sybila::http_detail::BoundedSocketWorkerPool pool(
        sctx.opt.http_workers, kMaxQueuedConns, "sybila_server",
        [&sctx](int fd) { handle_connection(fd, sctx); },
        send_server_busy);
    std::fprintf(stderr,
        "[sybila_server] Listening on %s (preset=%s, family=%s, model=%s, PP=%d, DP=%d, TP=%d, EP=%d, spec_k=%d, sliding_k=%d, ngram=%d, grammar=%s, vision=%s, auth=%s, default_sampling[%s]: temp=%.3f top_p=%.3f top_k=%d min_p=%.4f)\n",
        listen_endpoint.c_str(),
        sctx.opt.preset_name.empty() ? "custom" : sctx.opt.preset_name.c_str(),
        sybila::model_family_name(sctx.manifest.family),
        sctx.opt.served_model_name.c_str(),
        sctx.opt.pp_size, cfg.dp_size, cfg.tp_size, cfg.ep_size, sctx.engine.config().spec_k,
        cfg.enable_sliding_k ? 1 : 0, cfg.enable_ngram_spec ? 1 : 0,
        sctx.vocab_index.is_built() ? "on" : "off",
        sctx.vision.is_loaded() ? "on" : "off",
        sctx.opt.api_key.empty() ? "open" : "bearer+x-api-key",
        sctx.default_sampling_from_gen_cfg ? "generation_config.json" : "family",
        sctx.default_sampling.temperature, sctx.default_sampling.top_p,
        sctx.default_sampling.top_k, sctx.default_sampling.min_p);

    while (!g_shutdown_requested.load(std::memory_order_acquire)) {
        struct pollfd pfd{};
        pfd.fd = lfd;
        pfd.events = POLLIN;
        int pr = ::poll(&pfd, 1, 250);
        if (pr <= 0) continue;
        struct sockaddr_storage cli{};
        socklen_t clilen = sizeof(cli);
        int cfd = ::accept(lfd, reinterpret_cast<struct sockaddr*>(&cli), &clilen);
        if (cfd >= 0) {
            pool.enqueue(cfd);
        } else if (errno == EMFILE || errno == ENFILE) {
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
        }
    }

    std::fprintf(stderr, "[sybila_server] Shutting down cleanly...\n");
    int old_fd = g_listen_fd.exchange(-1, std::memory_order_acq_rel);
    if (old_fd >= 0) ::close(old_fd);
    // Stop scheduler FIRST so any active submit_and_wait() unblocks cleanly with kAborted instead of stalling pool.stop()!
    sctx.engine.stop_scheduler();
    pool.stop();
    if (using_uds) {
        (void)::unlink(sctx.opt.unix_socket.c_str());
    }
    sctx.engine.shutdown();
    sctx.vision.shutdown();
    return 0;
}
