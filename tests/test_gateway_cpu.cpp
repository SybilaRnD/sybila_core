#include "sybila/gateway.hpp"
#include "sybila/uds_shm.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <sys/socket.h>
#include <unistd.h>

using namespace sybila::gateway;

namespace {

int g_pass = 0;
int g_fail = 0;

#define CHECK(cond, msg) do { \
    if (cond) { ++g_pass; } \
    else { ++g_fail; std::fprintf(stderr, "[FAIL] line %d: %s\n", __LINE__, (msg)); } \
} while (0)

void test_extract_json_model_field() {
    // 1. Simple leading key
    auto m1 = extract_json_model_field(R"({"model": "Qwen4-35B-A3B-FP8-Abliterated", "messages": []})");
    CHECK(m1.has_value() && *m1 == "Qwen4-35B-A3B-FP8-Abliterated", "leading model key");

    // 2. Model key AFTER nested messages containing a fake "model" key!
    auto m2 = extract_json_model_field(
        R"({"messages":[{"role":"user","content":"{\"model\":\"fake-nested\"}"}, {"role":"assistant","content":"ok"}], "temperature":0.7, "model":"NemoChonk-Nano-95B-A7B-Uncensored"})");
    CHECK(m2.has_value() && *m2 == "NemoChonk-Nano-95B-A7B-Uncensored", "nested decoy ignored + trailing model found");

    // 3. Nested object with real key named "model" must be skipped
    auto m3 = extract_json_model_field(
        R"({"meta":{"model":"inner-decoy","arr":[1,2,{"model":"deeper"}]},"model":"DeepSeek-V4.1-Flash"})");
    CHECK(m3.has_value() && *m3 == "DeepSeek-V4.1-Flash", "nested object decoy skipped");

    // 4. Escaped characters in model ID
    auto m4 = extract_json_model_field(R"({"model":"org\/my-model\"v1"})");
    CHECK(m4.has_value() && *m4 == "org/my-model\"v1", "escaped model ID");

    // 5. Missing model key
    auto m5 = extract_json_model_field(R"({"messages":[{"role":"user","content":"hi"}]})");
    CHECK(!m5.has_value(), "missing model returns nullopt");

    // 6. Non-string model value returns nullopt
    auto m6 = extract_json_model_field(R"({"model": 123})");
    CHECK(!m6.has_value(), "non-string model returns nullopt");

    // 7. Duplicate "model" key smuggling: must match mini_json (LAST key wins!)
    auto m7 = extract_json_model_field(R"({"model":"qwen4","model":"nemochonk"})");
    CHECK(m7.has_value() && *m7 == "nemochonk", "duplicate model key matches DOM last-wins semantics");
    auto m7b = extract_json_model_field(R"({"model":"qwen4","model":123})");
    CHECK(!m7b.has_value(), "later non-string model overrides earlier string model");

    // 8. UTF-16 surrogate pair + lone surrogate -> U+FFFD + unescaped control byte rejected
    auto m8 = extract_json_model_field(R"({"model":"\uD800\uD83D\uDE00"})");
    CHECK(m8.has_value() && *m8 == "\xEF\xBF\xBD\xF0\x9F\x98\x80", "lone surrogate -> U+FFFD and valid pair decoded");
    std::string ctl_body = std::string("{\"model\":\"a") + '\x01' + "b\"}";
    CHECK(!extract_json_model_field(ctl_body).has_value(), "unescaped control byte rejected in model field");

    // 9. HTML-safe json_quote
    const std::string hq = json_quote("<script>&</script>");
    CHECK(hq.find('<') == std::string::npos && hq.find('>') == std::string::npos && hq.find('&') == std::string::npos,
          "json_quote escapes <, >, & for XSS safety");
}

void test_routing_and_load_balancing() {
    std::vector<WorkerStatusView> ws(3);
    ws[0].name = "qwen-a"; ws[0].healthy = true;  ws[0].live_models = {"Qwen4-35B-A3B-FP8-Abliterated"}; ws[0].active_requests = 2; ws[0].inflight_proxy = 1;
    ws[1].name = "qwen-b"; ws[1].healthy = true;  ws[1].live_models = {"Qwen4-35B-A3B-FP8-Abliterated"}; ws[1].active_requests = 0; ws[1].inflight_proxy = 0;
    ws[2].name = "chonk";  ws[2].healthy = false; ws[2].static_models = {"NemoChonk-Nano-95B-A7B-Uncensored"};

    // Least-busy picks qwen-b (load 0 vs 3)
    bool un = false;
    int r0 = select_worker_for_model(ws, "Qwen4-35B-A3B-FP8-Abliterated", "", 0, &un);
    CHECK(r0 == 1 && !un, "least-busy selects idle replica qwen-b");

    // Equal load -> round-robin alternates between replicas 0 and 1
    ws[0].active_requests = 0; ws[0].inflight_proxy = 0;
    int rr0 = select_worker_for_model(ws, "Qwen4-35B-A3B-FP8-Abliterated", "", 0, &un);
    int rr1 = select_worker_for_model(ws, "Qwen4-35B-A3B-FP8-Abliterated", "", 1, &un);
    CHECK(rr0 == 0 && rr1 == 1, "round-robin tie break across equal-load replicas");

    // Case-insensitive fallback
    int ci = select_worker_for_model(ws, "qwen4-35b-a3b-fp8-abliterated", "", 0, &un);
    CHECK(ci == 0, "case-insensitive model routing");

    // Unhealthy match reports saw_unhealthy=true (503 instead of 404!)
    int r_down = select_worker_for_model(ws, "NemoChonk-Nano-95B-A7B-Uncensored", "", 0, &un);
    CHECK(r_down == -1 && un, "unhealthy worker flags 503");

    // Unknown model reports saw_unhealthy=false (404)
    int r_unk = select_worker_for_model(ws, "NonExistent-Model", "", 0, &un);
    CHECK(r_unk == -1 && !un, "unknown model flags 404");

    // Aggregated /v1/models deduplicates replicas and skips unhealthy workers
    ws[0].created_ts = 1000; ws[1].created_ts = 2000;
    auto agg = aggregate_healthy_models(ws, 999);
    CHECK(agg.size() == 1 && agg[0].id == "Qwen4-35B-A3B-FP8-Abliterated" && agg[0].created == 1000,
          "aggregated /v1/models deduplicated & healthy-only");
}

void test_config_and_spawn_argv() {
    const std::string cfg_json = R"({
      "host": "0.0.0.0",
      "port": 8080,
      "http_workers": 48,
      "spawn": true,
      "workers": [
        {
          "name": "qwen4",
          "host": "127.0.0.1",
          "port": 8100,
          "preset": "qwen4-live",
          "served_model_name": "Qwen4-35B-A3B-FP8-Abliterated",
          "gpus": [0, 1]
        },
        {
          "name": "nemochonk",
          "url": "http://127.0.0.1:8101",
          "preset": "nemochonk-live",
          "served_model_name": "NemoChonk-Nano-95B-A7B-Uncensored",
          "gpus": "2,3,4,5",
          "extra_args": ["--verbose"]
        }
      ]
    })";
    GatewayConfig cfg;
    std::string err;
    CHECK(load_gateway_config_json(cfg_json, cfg, &err), "load_gateway_config_json succeeds");
    CHECK(cfg.port == 8080 && cfg.http_workers == 48 && cfg.workers.size() == 2, "top-level config parsed");
    CHECK(cfg.workers[0].spawn && cfg.workers[0].gpus == "0,1", "array gpus -> csv + spawn enabled");
    CHECK(cfg.workers[1].spawn && cfg.workers[1].port == 8101 && cfg.workers[1].gpus == "2,3,4,5", "url + string gpus parsed");

    auto argv0 = build_spawn_argv(cfg.workers[0], "/opt/sybila_server");
    auto argv1 = build_spawn_argv(cfg.workers[1], "/opt/sybila_server");
    auto has_pair = [](const std::vector<std::string>& a, const std::string& k, const std::string& v) {
        for (size_t i = 0; i + 1 < a.size(); ++i) if (a[i] == k && a[i + 1] == v) return true;
        return false;
    };
    CHECK(argv0[0] == "/opt/sybila_server", "default server binary used");
    CHECK(has_pair(argv0, "--preset", "qwen4-live"), "preset forwarded");
    CHECK(has_pair(argv0, "--devices", "0,1"), "2 GPUs -> 0-indexed --devices 0,1");
    CHECK(has_pair(argv1, "--devices", "0,1,2,3"), "4 GPUs -> 0-indexed --devices 0,1,2,3");
    CHECK(has_pair(argv1, "--port", "8101"), "port forwarded");
    CHECK(!argv1.empty() && argv1.back() == "--verbose", "extra_args appended");

    // CLI worker spec parser (TCP + AF_UNIX variants!)
    WorkerSpec cw;
    CHECK(parse_worker_cli_spec("myqwen=http://127.0.0.1:8000/", cw, &err), "parse named http worker");
    CHECK(cw.name == "myqwen" && !cw.is_unix() && cw.host == "127.0.0.1" && cw.port == 8000, "named http worker fields");

    WorkerSpec u1, u2, u3;
    CHECK(parse_worker_cli_spec("qwen4=unix:///tmp/sybila/qwen4.sock", u1, &err), "parse named unix:// worker");
    CHECK(u1.name == "qwen4" && u1.is_unix() && u1.unix_socket == "/tmp/sybila/qwen4.sock" && u1.url() == "unix:///tmp/sybila/qwen4.sock", "named unix:// fields");
    CHECK(parse_worker_cli_spec("unix:/tmp/sybila/nemochonk.sock", u2, &err), "parse unnamed unix: worker");
    CHECK(u2.name == "nemochonk" && u2.is_unix() && u2.unix_socket == "/tmp/sybila/nemochonk.sock", "derived unix worker name");
    CHECK(parse_worker_cli_spec("/tmp/sybila/dsv41.sock", u3, &err), "parse bare /path.sock worker");
    CHECK(u3.name == "dsv41" && u3.unix_socket == "/tmp/sybila/dsv41.sock", "bare path unix worker");
    WorkerSpec u_long;
    CHECK(!parse_worker_cli_spec("unix:///" + std::string(120, 'a') + ".sock", u_long, &err), "reject >=108-byte AF_UNIX path");

    // JSON config with explicit unix_socket + auto-assigned AF_UNIX socket in --spawn mode (0 TCP ports!)
    const std::string uds_json = R"({
      "host": "0.0.0.0",
      "port": 8000,
      "socket_dir": "/tmp/sybila_test_uds",
      "spawn": true,
      "workers": [
        {
          "name": "qwen4-live",
          "unix_socket": "/tmp/sybila_test_uds/qwen4.sock",
          "preset": "qwen4-live",
          "gpus": "0,1"
        },
        {
          "name": "nemochonk-live",
          "preset": "nemochonk-live",
          "gpus": "2,3,4,5"
        }
      ]
    })";
    GatewayConfig ucfg;
    CHECK(load_gateway_config_json(uds_json, ucfg, &err), "load UDS gateway config");
    CHECK(ucfg.workers.size() == 2 && ucfg.workers[0].is_unix() && ucfg.workers[1].is_unix(), "both spawned workers use AF_UNIX");
    CHECK(ucfg.workers[0].unix_socket == "/tmp/sybila_test_uds/qwen4.sock", "explicit unix_socket preserved");
    CHECK(ucfg.workers[1].unix_socket == "/tmp/sybila_test_uds/nemochonk-live.sock", "auto-assigned AF_UNIX socket path");
    auto uargv = build_spawn_argv(ucfg.workers[1], "/opt/sybila_server");
    auto has_flag = [](const std::vector<std::string>& a, const std::string& f) {
        for (const auto& x : a) if (x == f) return true;
        return false;
    };
    CHECK(has_pair(uargv, "--unix-socket", "/tmp/sybila_test_uds/nemochonk-live.sock"), "spawn argv uses --unix-socket");
    CHECK(!has_flag(uargv, "--host") && !has_flag(uargv, "--port"), "UDS spawn argv opens ZERO TCP ports");

    // Bearer auth check
    std::unordered_map<std::string, std::string> hdrs;
    hdrs["authorization"] = "Bearer top-secret-key";
    CHECK(check_bearer_auth(hdrs, "top-secret-key"), "valid bearer accepted");
    CHECK(!check_bearer_auth(hdrs, "wrong-key"), "invalid bearer rejected");
    CHECK(check_bearer_auth({}, ""), "open mode accepts empty headers");

    // Security regressions: worker name path traversal, invalid port, strict CLI port parsing
    {
        WorkerSpec bad_w;
        CHECK(!parse_worker_cli_spec("127.0.0.1:8000abc", bad_w, &err), "reject trailing junk in CLI worker port");
        CHECK(!parse_worker_cli_spec("127.0.0.1:99999999999999999999", bad_w, &err), "reject overflowing CLI worker port");
        CHECK(!parse_worker_cli_spec("../../evil=http://127.0.0.1:8000", bad_w, &err), "reject path traversal in CLI worker name");

        GatewayConfig bad_cfg;
        const std::string trav_json = R"({"port":8080,"spawn":true,"workers":[{"name":"../../etc/evil","preset":"qwen4-live"}]})";
        CHECK(!load_gateway_config_json(trav_json, bad_cfg, &err), "reject worker name path traversal in JSON config");
        const std::string bad_port_json = R"({"port":99999,"workers":[{"url":"http://127.0.0.1:8000"}]})";
        CHECK(!load_gateway_config_json(bad_port_json, bad_cfg, &err), "reject out-of-range gateway port in JSON config");
    }
}

void test_memfd_scm_rights_zero_copy() {
    // 1. Create a 4 MiB memfd payload (simulating image/video/long-ctx body), seal immutable, pass over AF_UNIX!
    constexpr size_t kSz = 4ULL * 1024ULL * 1024ULL;
    sybila::ipc::ShmBuffer tx;
    CHECK(tx.create_writable(kSz, "test_4mb_video"), "memfd_create 4 MiB writable");
    char* p = tx.mutable_data();
    CHECK(p != nullptr, "writable mmap pointer valid");
    for (size_t i = 0; i < kSz; ++i) p[i] = static_cast<char>((i * 131U + 17U) & 0xFFU);
    CHECK(tx.seal_readonly(), "memfd sealed immutable (SHRINK|GROW|WRITE|SEAL)");
    CHECK(tx.is_sealed() && tx.mutable_data() == nullptr && tx.view().size() == kSz, "sealed read-only view valid");
    // Verify F_SEAL_WRITE actually prevents ftruncate shrink!
    CHECK(::ftruncate(tx.fd(), 1024) != 0, "F_SEAL_SHRINK blocks truncation (0 SIGBUS risk)");

    int sv[2] = {-1, -1};
    CHECK(::socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0, "AF_UNIX socketpair created");
    const std::string hdr = "POST /v1/chat/completions HTTP/1.1\r\nX-Sybila-Body-Fd: 1\r\nX-Sybila-Body-Size: " +
                            std::to_string(kSz) + "\r\nContent-Length: 0\r\n\r\n";
    CHECK(sybila::ipc::send_all_with_fd(sv[0], hdr.data(), hdr.size(), tx.fd()), "SCM_RIGHTS sendmsg succeeded");
    // Close sender memfd BEFORE receiver adopts it — kernel must keep backing pages alive!
    tx.reset();

    std::string rx_hdr;
    int rx_fd = -1;
    CHECK(sybila::ipc::recv_more_with_fd(sv[1], rx_hdr, 4096, rx_fd), "SCM_RIGHTS recvmsg succeeded");
    CHECK(rx_hdr == hdr && rx_fd >= 0, "header intact and valid fd received");

    sybila::ipc::ShmBuffer rx;
    std::string err;
    CHECK(rx.adopt_readonly_fd(rx_fd, kSz, 512ULL * 1024ULL * 1024ULL, &err), "adopt_readonly_fd mmap succeeded");
    CHECK(rx.size() == kSz, "adopted size matches 4 MiB");

    bool exact = true;
    const char* rp = rx.data();
    for (size_t i = 0; i < kSz; ++i) {
        if (rp[i] != static_cast<char>((i * 131U + 17U) & 0xFFU)) { exact = false; break; }
    }
    CHECK(exact, "4 MiB zero-copy memfd payload 100% bit-exact after sender close");

    // Verify unsealed & partial-seal memfd is rejected (SIGBUS & shared-mem TOCTOU defense!)
    sybila::ipc::ShmBuffer unsealed;
    CHECK(unsealed.create_writable(4096, "test_unsealed"), "unsealed memfd created");
    int dup_fd = ::dup(unsealed.fd());
    sybila::ipc::ShmBuffer bad_rx;
    CHECK(!bad_rx.adopt_readonly_fd(dup_fd, 4096, 1024 * 1024, &err), "unsealed memfd rejected safely");

    // Partial seal (F_SEAL_SHRINK only, missing F_SEAL_WRITE|F_SEAL_GROW|F_SEAL_SEAL) must also be rejected!
    int pfd = sybila::ipc::create_memfd_raw("test_partial_seal", MFD_CLOEXEC | MFD_ALLOW_SEALING);
    CHECK(pfd >= 0 && ::ftruncate(pfd, 4096) == 0 && ::fcntl(pfd, F_ADD_SEALS, F_SEAL_SHRINK) == 0, "partial-seal memfd created");
    CHECK(!bad_rx.adopt_readonly_fd(pfd, 4096, 1024 * 1024, &err), "partial-seal memfd without F_SEAL_WRITE rejected");

    ::close(sv[0]);
    ::close(sv[1]);
}

} // namespace

int main() {
    test_extract_json_model_field();
    test_routing_and_load_balancing();
    test_config_and_spawn_argv();
    test_memfd_scm_rights_zero_copy();
    std::printf("=== test_gateway_cpu SUMMARY: %d PASSED, %d FAILED ===\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
