#include "sybila/server.hpp"
#include "sybila/chat_tools.hpp"
#include "sybila/config.hpp"
#include "sybila/engine.hpp"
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
        "  --devices <csv>             GPU device IDs (safe default: 6 for TP1, 2..5 for TP2/4)\n"
        "  --spec-k <0..10>            Speculative draft depth (alias: --mtp-k; -1=auto)\n"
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
        "  --no-ple / --no-ple-host    Disable or GPU-place Qwen4 PLE table\n"
        "  --no-engram / --no-hsaco    Disable DSV4.1 Engram / HSACO fast path\n"
        "  --default-temperature <F>   Override default temperature when client omits it\n"
        "  --default-top-p <F>         Override default top_p when client omits it\n"
        "  --default-top-k <I>         Override default top_k when client omits it\n"
        "  --default-min-p <F>         Override default min_p when client omits it\n"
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
        case 404: return "Not Found";
        case 405: return "Method Not Allowed";
        case 413: return "Payload Too Large";
        case 431: return "Request Header Fields Too Large";
        case 500: return "Internal Server Error";
        case 503: return "Service Unavailable";
        default:  return "Error";
    }
}

void send_json_response(int fd, int status, std::string_view body) {
    std::string hdr = "HTTP/1.1 " + std::to_string(status) + " " + status_text(status) +
        "\r\nContent-Type: application/json; charset=utf-8\r\n"
        "X-Content-Type-Options: nosniff\r\n"
        "Content-Security-Policy: default-src 'none'; frame-ancestors 'none'\r\n"
        "Cache-Control: no-store\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Access-Control-Allow-Headers: Authorization, Content-Type\r\n"
        "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
        "Connection: close\r\nContent-Length: " + std::to_string(body.size()) + "\r\n\r\n";
    if (!send_all(fd, hdr)) return;
    if (!body.empty()) (void)send_all(fd, body);
}

void send_error_json(int fd, int status, std::string_view msg, std::string_view type = "invalid_request_error") {
    std::string b = "{\"error\":{\"message\":" + json_quote(msg) +
                    ",\"type\":" + json_quote(type) + ",\"code\":null}}";
    send_json_response(fd, status, b);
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
    ServerOpts                               opt;
    sybila::ModelManifest                    manifest;
    sybila::SamplingParams                   default_sampling;
    bool                                     default_sampling_from_gen_cfg = false;
    std::unique_ptr<sybila::ITokenizer>      tok;
    std::unique_ptr<sybila::proto::IChatToolCodec> codec;
    sybila::VisionFrontend                   vision;
    sybila::SybilaEngine                     engine;
    int64_t                                  boot_ts = 0;
};

std::string fmt_json_float(float v) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%.6g", static_cast<double>(v));
    return std::string(buf);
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

    auto rendered = sctx.codec->render_conversation(*jmsgs, *sctx.tok, ropts);
    if (!rendered.ok) {
        send_error_json(fd, 400, "Failed rendering conversation: " + rendered.error);
        return;
    }

    sybila::AsyncRequest areq;
    areq.stop_on_eos    = true;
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
            send_error_json(fd, 400, mm_err);
            return;
        }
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
    const std::string& model_name = sctx.opt.served_model_name;
    const uint64_t tc_seed = g_tool_seed.fetch_add(100, std::memory_order_relaxed);

    std::fprintf(stderr,
        "[sybila_server] req=%s /v1/chat/completions stream=%d prompt=%d max_new=%d temp=%.3f top_p=%.3f top_k=%d min_p=%.4f\n",
        req_id.c_str(), stream ? 1 : 0, prompt_tokens, areq.max_new_tokens,
        areq.sampling.temperature, areq.sampling.top_p, areq.sampling.top_k, areq.sampling.min_p);

    if (!stream) {
        auto parser = sctx.codec->create_stream_parser(
            *sctx.tok, ropts, rendered.starts_in_thinking, tc_seed, stop_strings);
        std::string reasoning, content;
        auto q = std::make_shared<SseTokenQueue>();
        if (!stop_strings.empty()) {
            areq.on_token = [q](int, int32_t tid) -> bool { return q->push(tid); };
        }

        sybila::GenerateResult res;
        if (!stop_strings.empty()) {
            auto fut = std::async(std::launch::async, [&sctx, req_copy = std::move(areq), q]() mutable {
                auto r = sctx.engine.submit_and_wait(std::move(req_copy));
                q->mark_done();
                return r;
            });
            std::vector<int32_t> batch_ids;
            while (q->pop_batch(batch_ids)) {
                for (int32_t tid : batch_ids) {
                    auto d = parser->push_token(tid, *sctx.tok);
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

        const auto& toks = res.output_tokens.empty() ? std::vector<int32_t>{} : res.output_tokens[0];
        const auto eng_fr = res.finish_reasons.empty() ? sybila::FinishReason::kRunning : res.finish_reasons[0];
        const auto& tcalls = parser->parsed_calls();
        const std::string fin = determine_finish_reason(
            eng_fr, toks, sctx.tok.get(), !tcalls.empty(), parser->stopped_by_user_stop());
        const int comp_tokens = static_cast<int>(toks.size());

        std::string msg = "{\"role\":\"assistant\",\"content\":";
        if (content.empty() && !tcalls.empty()) {
            msg += "null";
        } else {
            msg += json_quote(content);
        }
        if (parser->saw_reasoning() || !reasoning.empty()) {
            msg += ",\"reasoning_content\":" + json_quote(reasoning);
        }
        if (!tcalls.empty()) {
            msg += ",\"tool_calls\":[";
            for (size_t i = 0; i < tcalls.size(); ++i) {
                if (i > 0) msg += ",";
                const auto& tc = tcalls[i];
                msg += "{\"id\":" + json_quote(tc.id) +
                       ",\"type\":\"function\",\"function\":{\"name\":" + json_quote(tc.name) +
                       ",\"arguments\":" + json_quote(tc.arguments) + "}}";
            }
            msg += "]";
        }
        msg += "}";

        std::string resp = "{\"id\":" + json_quote(req_id) +
            ",\"object\":\"chat.completion\",\"created\":" + std::to_string(created) +
            ",\"model\":" + json_quote(model_name) +
            ",\"choices\":[{\"index\":0,\"message\":" + msg + ",\"finish_reason\":" + json_quote(fin) + "}]"
            ",\"usage\":{\"prompt_tokens\":" + std::to_string(prompt_tokens) +
            ",\"completion_tokens\":" + std::to_string(comp_tokens) +
            ",\"total_tokens\":" + std::to_string(prompt_tokens + comp_tokens) + "}}";
        send_json_response(fd, 200, resp);
        return;
    }

    // Streaming SSE via non-blocking SseTokenQueue (GPU scheduler NEVER touches socket fd!)
    if (!send_sse_headers(fd)) return;
    if (!send_all(fd, build_chat_sse_chunk(req_id, created, model_name, "{\"role\":\"assistant\"}", nullptr))) {
        return;
    }

    auto q = std::make_shared<SseTokenQueue>();
    areq.on_token = [q](int, int32_t tid) -> bool { return q->push(tid); };

    auto fut = std::async(std::launch::async, [&sctx, req_copy = std::move(areq), q]() mutable {
        auto r = sctx.engine.submit_and_wait(std::move(req_copy));
        q->mark_done();
        return r;
    });

    auto parser = sctx.codec->create_stream_parser(
        *sctx.tok, ropts, rendered.starts_in_thinking, tc_seed, stop_strings);
    std::vector<int32_t> batch_ids;
    bool client_ok = true;

    auto emit_delta = [&](const sybila::proto::StreamParseDelta& d) -> bool {
        if (!d.reasoning_delta.empty()) {
            std::string dj = "{\"reasoning_content\":" + json_quote(d.reasoning_delta) + "}";
            if (!send_all(fd, build_chat_sse_chunk(req_id, created, model_name, dj, nullptr))) return false;
        }
        if (!d.content_delta.empty()) {
            std::string dj = "{\"content\":" + json_quote(d.content_delta) + "}";
            if (!send_all(fd, build_chat_sse_chunk(req_id, created, model_name, dj, nullptr))) return false;
        }
        for (const auto& td : d.tool_deltas) {
            if (!send_all(fd, build_chat_sse_chunk(req_id, created, model_name, build_tool_delta_json(td), nullptr))) {
                return false;
            }
        }
        return true;
    };

    while (q->pop_batch(batch_ids)) {
        for (int32_t tid : batch_ids) {
            if (!client_ok) break;
            auto d = parser->push_token(tid, *sctx.tok);
            if (!emit_delta(d)) {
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
        client_ok = emit_delta(fin_delta);
    }
    if (client_ok) {
        const auto& toks = res.output_tokens.empty() ? std::vector<int32_t>{} : res.output_tokens[0];
        const auto eng_fr = res.finish_reasons.empty() ? sybila::FinishReason::kRunning : res.finish_reasons[0];
        const std::string fin = determine_finish_reason(
            eng_fr, toks, sctx.tok.get(), parser->has_tool_calls(), parser->stopped_by_user_stop());
        const int comp_tokens = static_cast<int>(toks.size());
        (void)send_all(fd, build_chat_sse_chunk(req_id, created, model_name, "{}", fin.c_str(), false));
        if (include_usage) {
            std::string u = "data: {\"id\":" + json_quote(req_id) +
                ",\"object\":\"chat.completion.chunk\",\"created\":" + std::to_string(created) +
                ",\"model\":" + json_quote(model_name) + ",\"choices\":[]" +
                ",\"usage\":{\"prompt_tokens\":" + std::to_string(prompt_tokens) +
                ",\"completion_tokens\":" + std::to_string(comp_tokens) +
                ",\"total_tokens\":" + std::to_string(prompt_tokens + comp_tokens) + "}}\n\n";
            (void)send_all(fd, u);
        }
        (void)send_all(fd, "data: [DONE]\n\n");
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

    sybila::AsyncRequest areq;
    areq.stop_on_eos = true;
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
    std::string sp_err;
    if (!parse_sampling_params(root, areq.sampling, sp_err, sctx.manifest.vocab_size)) {
        send_error_json(fd, 400, sp_err);
        return;
    }
    if (areq.sampling.ignore_eos) areq.stop_on_eos = false;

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
    const std::string& model_name = sctx.opt.served_model_name;

    std::fprintf(stderr,
        "[sybila_server] req=%s /v1/completions stream=%d prompt=%d max_new=%d temp=%.3f top_p=%.3f top_k=%d min_p=%.4f\n",
        req_id.c_str(), stream ? 1 : 0, prompt_tokens, areq.max_new_tokens,
        areq.sampling.temperature, areq.sampling.top_p, areq.sampling.top_k, areq.sampling.min_p);

    if (!stream) {
        sybila::proto::Utf8StreamDecoder u8;
        sybila::proto::StopMatcher sm(stop_strings);
        std::string txt;
        sybila::GenerateResult res;

        if (!stop_strings.empty()) {
            auto q = std::make_shared<SseTokenQueue>();
            areq.on_token = [q](int, int32_t tid) -> bool { return q->push(tid); };
            auto fut = std::async(std::launch::async, [&sctx, req_copy = std::move(areq), q]() mutable {
                auto r = sctx.engine.submit_and_wait(std::move(req_copy));
                q->mark_done();
                return r;
            });
            std::vector<int32_t> batch_ids;
            while (q->pop_batch(batch_ids)) {
                for (int32_t tid : batch_ids) {
                    if (sctx.tok->is_eos_token(tid)) continue;
                    std::string p = u8.push(sctx.tok->decode_token_bytes(tid, true));
                    if (!p.empty()) txt += sm.push(p);
                    if (sm.stopped()) { q->cancel(); break; }
                }
            }
            res = fut.get();
            if (!sm.stopped()) {
                std::string tail = u8.flush();
                if (!tail.empty()) txt += sm.push(tail);
                txt += sm.flush();
            }
        } else {
            res = sctx.engine.submit_and_wait(std::move(areq));
            const auto& toks = res.output_tokens.empty() ? std::vector<int32_t>{} : res.output_tokens[0];
            txt = sctx.tok->decode(toks, /*skip_special_tokens=*/true);
        }

        const auto& toks = res.output_tokens.empty() ? std::vector<int32_t>{} : res.output_tokens[0];
        const auto eng_fr = res.finish_reasons.empty() ? sybila::FinishReason::kRunning : res.finish_reasons[0];
        const std::string fin = determine_finish_reason(eng_fr, toks, sctx.tok.get(), false, sm.stopped());
        const int comp_tokens = static_cast<int>(toks.size());

        std::string resp = "{\"id\":" + json_quote(req_id) +
            ",\"object\":\"text_completion\",\"created\":" + std::to_string(created) +
            ",\"model\":" + json_quote(model_name) +
            ",\"choices\":[{\"text\":" + json_quote(txt) +
            ",\"index\":0,\"logprobs\":null,\"finish_reason\":" + json_quote(fin) + "}]"
            ",\"usage\":{\"prompt_tokens\":" + std::to_string(prompt_tokens) +
            ",\"completion_tokens\":" + std::to_string(comp_tokens) +
            ",\"total_tokens\":" + std::to_string(prompt_tokens + comp_tokens) + "}}";
        send_json_response(fd, 200, resp);
        return;
    }

    if (!send_sse_headers(fd)) return;
    auto q = std::make_shared<SseTokenQueue>();
    areq.on_token = [q](int, int32_t tid) -> bool { return q->push(tid); };

    auto fut = std::async(std::launch::async, [&sctx, req_copy = std::move(areq), q]() mutable {
        auto r = sctx.engine.submit_and_wait(std::move(req_copy));
        q->mark_done();
        return r;
    });

    sybila::proto::Utf8StreamDecoder u8;
    sybila::proto::StopMatcher sm(stop_strings);
    std::vector<int32_t> batch_ids;
    bool client_ok = true;
    while (q->pop_batch(batch_ids)) {
        for (int32_t tid : batch_ids) {
            if (sctx.tok->is_eos_token(tid)) continue;
            std::string piece = u8.push(sctx.tok->decode_token_bytes(tid, true));
            if (!piece.empty() && !stop_strings.empty()) piece = sm.push(piece);
            if (!piece.empty() && !send_all(fd, build_text_sse_chunk(req_id, created, model_name, piece, nullptr))) {
                client_ok = false;
                q->cancel();
                break;
            }
            if (sm.stopped()) {
                q->cancel();
                break;
            }
        }
        if (!client_ok || sm.stopped()) break;
    }

    auto res = fut.get();
    if (client_ok) {
        std::string tail;
        if (!sm.stopped()) {
            std::string u = u8.flush();
            if (!stop_strings.empty()) {
                if (!u.empty()) tail += sm.push(u);
                tail += sm.flush();
            } else {
                tail = std::move(u);
            }
        }
        const auto& toks = res.output_tokens.empty() ? std::vector<int32_t>{} : res.output_tokens[0];
        const auto eng_fr = res.finish_reasons.empty() ? sybila::FinishReason::kRunning : res.finish_reasons[0];
        const std::string fin = determine_finish_reason(eng_fr, toks, sctx.tok.get(), false, sm.stopped());
        const int comp_tokens = static_cast<int>(toks.size());
        (void)send_all(fd, build_text_sse_chunk(req_id, created, model_name, tail, fin.c_str(),
                                                include_usage, prompt_tokens, comp_tokens));
        (void)send_all(fd, "data: [DONE]\n\n");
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

    if (req.method == "GET" && req.path == "/health") {
        const auto& c = sctx.engine.config();
        const auto m  = sctx.engine.metrics();
        std::string b = "{\"status\":\"ok\",\"family\":" +
            json_quote(sybila::model_family_name(sctx.manifest.family)) +
            ",\"tokenizer\":" + json_quote(sybila::tokenizer_kind_name(sctx.manifest.tokenizer_kind)) +
            ",\"model\":" + json_quote(sctx.opt.served_model_name) +
            ",\"preset\":" + json_quote(sctx.opt.preset_name) +
            ",\"pp\":" + std::to_string(sctx.opt.pp_size) +
            ",\"tp\":" + std::to_string(c.tp_size) +
            ",\"spec_k\":" + std::to_string(c.spec_k) +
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
            ",\"shm_rx_bytes\":" + std::to_string(g_shm_rx_bytes.load(std::memory_order_relaxed)) + "}";
        send_json_response(fd, 200, b);
        ::close(fd);
        return;
    }

    // AUTH CHECK STRICTLY BEFORE READING REQUEST BODY OR MAPPING SCM_RIGHTS MEMFD!
    if (!check_bearer_auth(req.headers, sctx.opt.api_key)) {
        send_error_json(fd, 401, "Invalid or missing Bearer API key", "authentication_error");
        ::close(fd);
        return;
    }

    if (req.method == "GET" && req.path == "/v1/models") {
        std::string b = "{\"object\":\"list\",\"data\":[{\"id\":" +
            json_quote(sctx.opt.served_model_name) +
            ",\"object\":\"model\",\"created\":" + std::to_string(sctx.boot_ts) +
            ",\"owned_by\":\"sybila_core\"}]}";
        send_json_response(fd, 200, b);
    } else if (req.method == "POST" && (req.path == "/v1/chat/completions" || req.path == "/v1/completions")) {
        if (!read_http_body(fd, req, allow_scm_rights, raw_hdr_buf, body_start, rx_body_fd,
                            is_chunked, clen, err_status, err_msg)) {
            send_error_json(fd, err_status, err_msg);
            ::close(fd);
            return;
        }
        if (req.path == "/v1/chat/completions") handle_chat_completions(fd, req, sctx);
        else handle_completions(fd, req, sctx);
    } else {
        send_error_json(fd, 404, "Endpoint not found");
    }
    ::close(fd);
}

// Bounded joinable HTTP worker pool (Audit Fix Q4: zero detached threads, <1s clean shutdown!)
class HttpWorkerPool {
public:
    HttpWorkerPool(int n_workers, ServerContext& sctx) : sctx_(sctx) {
        workers_.reserve(static_cast<size_t>(n_workers));
        for (int i = 0; i < n_workers; ++i) {
            workers_.emplace_back([this]() { worker_loop(); });
        }
    }

    ~HttpWorkerPool() { stop(); }

    void enqueue(int fd) {
        bool overflow = false;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (stopping_) { ::close(fd); return; }
            if (fds_.size() >= kMaxQueuedConns) overflow = true;
            else fds_.push_back(fd);
        }
        if (overflow) {
            struct timeval tv{0, 200000};
            (void)::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
            send_error_json(fd, 503, "Server busy: HTTP connection queue full");
            ::close(fd);
            return;
        }
        cv_.notify_one();
    }

    void stop() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (stopping_) return;
            stopping_ = true;
            while (!fds_.empty()) {
                ::close(fds_.front());
                fds_.pop_front();
            }
        }
        cv_.notify_all();
        for (auto& th : workers_) {
            if (th.joinable()) th.join();
        }
        workers_.clear();
    }

private:
    void worker_loop() {
        while (true) {
            int fd = -1;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&]() { return stopping_ || !fds_.empty(); });
                if (stopping_ && fds_.empty()) return;
                fd = fds_.front();
                fds_.pop_front();
            }
            if (fd >= 0) {
                try {
                    handle_connection(fd, sctx_);
                } catch (const std::exception& e) {
                    std::fprintf(stderr, "[sybila_server] ERROR: unhandled exception in HTTP worker: %s\n", e.what());
                    ::close(fd);
                } catch (...) {
                    ::close(fd);
                }
            }
        }
    }

    ServerContext&          sctx_;
    std::mutex              mu_;
    std::condition_variable cv_;
    std::deque<int>         fds_;
    bool                    stopping_ = false;
    std::vector<std::thread> workers_;
};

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

    // 3. Configure EngineConfig with sequential/explicit GPU selection (PP x TP <= 8)
    sybila::EngineConfig cfg;
    cfg.model_dir      = sctx.opt.model_dir;
    cfg.opt_dir        = sctx.opt.opt_dir;
    cfg.kernel_backend = sctx.opt.kernel_backend;
    cfg.tp_size        = sctx.opt.tp_size;
    cfg.pp_size   = sctx.opt.pp_size;
    const int total_ranks = cfg.total_ranks();
    if (!select_safe_default_devices(total_ranks, dev_cnt, sctx.opt.devices, cfg.device_ids, &err)) {
        std::fprintf(stderr, "[sybila_server] ERROR: %s\n", err.c_str());
        return 1;
    }
    cfg.max_batch_size        = sctx.opt.max_batch_size;
    cfg.max_seq_len           = sctx.opt.max_seq_len;
    cfg.kv_pool_tokens        = sctx.opt.kv_pool_tokens;
    cfg.prefill_chunk_size    = sctx.opt.prefill_chunk_size;
    cfg.max_batched_tokens    = std::max(sctx.opt.prefill_chunk_size, cfg.max_batch_size * (sybila::kMaxSpecK + 1));
    cfg.prefix_cache_slots    = sctx.opt.prefix_cache_slots;
    cfg.cpu_offload_bytes     = sctx.opt.cpu_offload_bytes;
    cfg.spec_k                = sctx.opt.spec_k;
    cfg.load_spec             = sctx.opt.load_spec;
    cfg.load_ple              = sctx.opt.load_ple;
    cfg.ple_on_host           = sctx.opt.ple_on_host;
    cfg.load_engram           = sctx.opt.load_engram;
    cfg.load_vision           = false; // external VisionFrontend initialized BEFORE engine.init()!
    cfg.kv_quant              = sctx.opt.kv_quant;
    cfg.idx_fp8               = sctx.opt.idx_fp8;
    cfg.use_mxfp8_decode      = sctx.opt.use_mxfp8_decode;
    cfg.enable_short_bypass   = sctx.opt.enable_short_bypass;
    cfg.enable_hipgraph       = sctx.opt.enable_hipgraph;
    cfg.enable_dual_stream    = sctx.opt.enable_dual_stream;
    cfg.enable_track_a_cumask = sctx.opt.enable_track_a_cumask;
    cfg.track_a_main_cus      = sctx.opt.track_a_main_cus;
    cfg.enable_hsaco          = sctx.opt.enable_hsaco;
    cfg.burst_steps           = sctx.opt.burst_steps;

    // 4. PRE-ALLOCATE Vision weights + VisionScratch BEFORE engine.init() (Audit Fix Q10!)
    if (sctx.opt.load_vision && sctx.manifest.has_vision) {
        const int vis_dev = cfg.device_ids[static_cast<size_t>(std::min(sctx.opt.vision_device_idx, cfg.tp_size - 1))];
        if (!sctx.vision.init(sctx.manifest, vis_dev, sctx.opt.vision_max_size)) {
            std::fprintf(stderr, "[sybila_server] WARNING: VisionFrontend init failed; continuing text-only\n");
        }
    }

    // 5. Initialize SybilaEngine & start continuous batching scheduler
    if (!sctx.engine.init(cfg)) {
        std::fprintf(stderr, "[sybila_server] ERROR: SybilaEngine::init failed!\n");
        sctx.vision.shutdown();
        return 1;
    }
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

    HttpWorkerPool pool(sctx.opt.http_workers, sctx);
    std::fprintf(stderr,
        "[sybila_server] Listening on %s (preset=%s, family=%s, model=%s, PP=%d, TP=%d, spec_k=%d, vision=%s, auth=%s, default_sampling[%s]: temp=%.3f top_p=%.3f top_k=%d min_p=%.4f)\n",
        listen_endpoint.c_str(),
        sctx.opt.preset_name.empty() ? "custom" : sctx.opt.preset_name.c_str(),
        sybila::model_family_name(sctx.manifest.family),
        sctx.opt.served_model_name.c_str(),
        sctx.opt.pp_size, cfg.tp_size, sctx.engine.config().spec_k,
        sctx.vision.is_loaded() ? "on" : "off",
        sctx.opt.api_key.empty() ? "open" : "bearer",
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
