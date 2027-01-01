#include "sybila/gateway.hpp"
#include "sybila/uds_shm.hpp"

#include <chrono>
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

void test_prefix_hash_extraction() {
    // 1. OpenAI chat messages: multi-turn conversation keeps IDENTICAL prefix hash (messages[0] invariant!)
    const std::string turn1 = R"({"model":"qwen4","messages":[{"role":"system","content":"You are an expert systems engineer specializing in C++20 and GPU kernels."},{"role":"user","content":"Question 1"}]})";
    const std::string turn2 = R"({"model":"qwen4","messages":[{"role":"system","content":"You are an expert systems engineer specializing in C++20 and GPU kernels."},{"role":"user","content":"Question 1"},{"role":"assistant","content":"Answer 1"},{"role":"user","content":"Question 2"}]})";
    const std::string diff_sys = R"({"model":"qwen4","messages":[{"role":"system","content":"You are a pirate captain."},{"role":"user","content":"Question 1"}]})";
    const uint64_t h1 = extract_json_prefix_hash(turn1);
    const uint64_t h2 = extract_json_prefix_hash(turn2);
    const uint64_t h3 = extract_json_prefix_hash(diff_sys);
    CHECK(h1 != 0ULL && h1 == h2, "multi-turn chat produces identical prefix hash");
    CHECK(h3 != 0ULL && h3 != h1, "different system messages produce different prefix hashes");

    // 2. Anthropic top-level "system" (string AND array blocks) takes priority over "messages"
    const std::string anth_a = R"({"model":"qwen4","system":"Strict Anthropic system anchor","messages":[{"role":"user","content":"A"}]})";
    const std::string anth_b = R"({"model":"qwen4","messages":[{"role":"user","content":"B"}],"system":"Strict Anthropic system anchor"})";
    const uint64_t ha = extract_json_prefix_hash(anth_a);
    const uint64_t hb = extract_json_prefix_hash(anth_b);
    CHECK(ha != 0ULL && ha == hb, "Anthropic top-level system matches regardless of key order & user turn");

    const std::string anth_arr = R"({"model":"qwen4","system":[{"type":"text","text":"Block one"},{"type":"text","text":"Block two"}],"messages":[{"role":"user","content":"hi"}]})";
    CHECK(extract_json_prefix_hash(anth_arr) != 0ULL, "Anthropic system content-block array hashed");

    // 3. OpenAI Responses API "instructions" & "input"
    const std::string resp_a = R"({"model":"qwen4","instructions":"Always output JSON.","input":"First question"})";
    const std::string resp_b = R"({"model":"qwen4","instructions":"Always output JSON.","input":"Second question"})";
    const std::string resp_inp = R"({"model":"qwen4","input":"Standalone responses input"})";
    CHECK(extract_json_prefix_hash(resp_a) != 0ULL &&
          extract_json_prefix_hash(resp_a) == extract_json_prefix_hash(resp_b),
          "Responses API instructions produces stable prefix hash");
    CHECK(extract_json_prefix_hash(resp_inp) != 0ULL &&
          extract_json_prefix_hash(resp_inp) != extract_json_prefix_hash(resp_a),
          "Responses API input hashed when instructions absent");

    // 4. Completions "prompt" capped at ~1024 bytes: identical 1024-byte prefix + different tail => same hash!
    const std::string common_prefix(1200, 'P');
    const std::string p_short_tail = std::string(R"({"model":"qwen4","prompt":")") + common_prefix + R"(TAIL_ONE"})";
    const std::string p_huge_tail  = std::string(R"({"model":"qwen4","prompt":")") + common_prefix + std::string(8ULL * 1024ULL * 1024ULL, 'X') + R"("})";
    const uint64_t hp1 = extract_json_prefix_hash(p_short_tail);
    const auto t0 = std::chrono::steady_clock::now();
    const uint64_t hp2 = extract_json_prefix_hash(p_huge_tail);
    const auto t1 = std::chrono::steady_clock::now();
    const auto us = std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count();
    CHECK(hp1 != 0ULL && hp1 == hp2, "8 MiB prompt matches 1024-byte prefix hash identically");
    CHECK(us < 500, "8 MiB extract_json_prefix_hash runs in bounded O(1) microseconds");

    // 5. Escaped characters & missing prefix fields
    CHECK(extract_json_prefix_hash(R"({"model":"qwen4","prompt":"line1\nline2\"quoted\""})") != 0ULL,
          "escaped prompt string hashed cleanly");
    CHECK(extract_json_prefix_hash(R"({"model":"qwen4","tokens":[1,2,3]})") == 0ULL,
          "body without prefix fields returns 0");
    CHECK(extract_json_prefix_hash(R"({"model":"qwen4","messages":[]})") == 0ULL,
          "empty messages array returns 0");
    CHECK(extract_json_prefix_hash(R"({"model":"qwen4","system":""})") == 0ULL,
          "empty system string returns 0");

    // 6. Malformed & deeply nested JSON (must never crash/overflow stack and return 0!)
    CHECK(extract_json_prefix_hash("") == 0ULL, "empty body returns 0");
    CHECK(extract_json_prefix_hash("[1,2,3]") == 0ULL, "non-object JSON returns 0");
    CHECK(extract_json_prefix_hash(R"({"prompt":"unterminated)") == 0ULL, "unterminated string returns 0");
    CHECK(extract_json_prefix_hash(R"({"prompt": "bad\xescape"})") == 0ULL, "invalid escape returns 0");
    const std::string ctl_prompt = std::string(R"({"prompt":"a)") + '\x02' + R"(b"})";
    CHECK(extract_json_prefix_hash(ctl_prompt) == 0ULL, "unescaped control byte rejected");
    const std::string deep_prefix = std::string(R"({"a":)") + std::string(300, '[') + std::string(300, ']') + R"(,"prompt":"hi"})";
    CHECK(extract_json_prefix_hash(deep_prefix) == 0ULL, "300-deep nested pre-field safely returns 0");
    const std::string deep_msgs = std::string(R"({"messages":)") + std::string(100, '[') + R"("hi")" + std::string(100, ']') + "}";
    CHECK(extract_json_prefix_hash(deep_msgs) == 0ULL, "100-deep nested messages safely returns 0");
}

void test_rendezvous_routing_and_bounded_imbalance() {
    std::vector<WorkerStatusView> ws(4);
    for (int i = 0; i < 4; ++i) {
        ws[static_cast<size_t>(i)].name = "qwen-" + std::to_string(i);
        ws[static_cast<size_t>(i)].healthy = true;
        ws[static_cast<size_t>(i)].live_models = {"Qwen4-35B"};
    }

    const uint64_t ph = extract_json_prefix_hash(R"({"model":"Qwen4-35B","system":"Stable prefix prompt for agent A"})");
    CHECK(ph != 0ULL, "non-zero prefix hash generated");

    // 1. Sticky routing: repeated requests with different rr_cursor MUST land on the SAME preferred worker!
    bool un = false, sticky = false, wake = false;
    const int pref = select_worker_for_model(ws, "Qwen4-35B", "", 0, &un, ph, 2, &sticky, &wake);
    CHECK(pref >= 0 && sticky && !un && !wake, "initial prefix routing hits sticky preferred worker");
    for (uint64_t cur = 1; cur < 16; ++cur) {
        bool s2 = false;
        const int r = select_worker_for_model(ws, "Qwen4-35B", "", cur, &un, ph, 2, &s2, &wake);
        CHECK(r == pref && s2, "same prefix stays sticky across varying rr_cursor");
    }

    // 2. Bounded imbalance: load == min_load + cap (2 <= 0 + 2) STILL sticks!
    ws[static_cast<size_t>(pref)].active_requests = 2;
    ws[static_cast<size_t>(pref)].inflight_proxy = 0;
    {
        bool s_bound = false;
        const int r = select_worker_for_model(ws, "Qwen4-35B", "", 0, &un, ph, 2, &s_bound, &wake);
        CHECK(r == pref && s_bound, "preferred worker within imbalance cap (load=2 <= 0+2) stays sticky");
    }

    // 3. Exceeding cap: load == min_load + cap + 1 (3 > 0 + 2) falls back to least-busy replica!
    ws[static_cast<size_t>(pref)].active_requests = 2;
    ws[static_cast<size_t>(pref)].inflight_proxy = 1; // total load = 3 > 2
    {
        bool s_over = false;
        const int r = select_worker_for_model(ws, "Qwen4-35B", "", 0, &un, ph, 2, &s_over, &wake);
        CHECK(r >= 0 && r != pref && !s_over, "overloaded preferred worker spills to least-busy replica");
    }

    // 4. Rendezvous stability when an unrelated worker leaves: keys not owned by removed worker stay put!
    for (auto& w : ws) { w.active_requests = 0; w.inflight_proxy = 0; }
    int stay_count = 0;
    int tested = 0;
    for (uint64_t k = 1; k <= 64; ++k) {
        const uint64_t h = splitmix64(k * 0x1234567ULL);
        const int before = select_worker_for_model(ws, "Qwen4-35B", "", 0, nullptr, h, 2);
        if (before == 3) continue; // worker 3 is the one we will take down
        ++tested;
        ws[3].healthy = false;
        const int after = select_worker_for_model(ws, "Qwen4-35B", "", 0, nullptr, h, 2);
        ws[3].healthy = true;
        if (before == after) ++stay_count;
    }
    CHECK(tested > 20 && stay_count == tested, "rendezvous hashing keeps 100% of unaffected keys on same worker when another leaves");
}

void test_auth_and_route_allowlist() {
    // 1. Both Authorization: Bearer and Anthropic x-api-key accepted in constant time
    std::unordered_map<std::string, std::string> h_bearer{{"authorization", "Bearer sk-ant-secret-123"}};
    std::unordered_map<std::string, std::string> h_xkey{{"x-api-key", "sk-ant-secret-123"}};
    std::unordered_map<std::string, std::string> h_xkey_ws{{"x-api-key", "  sk-ant-secret-123 \t"}};
    std::unordered_map<std::string, std::string> h_wrong{{"x-api-key", "sk-ant-secret-124"}};
    std::unordered_map<std::string, std::string> h_short{{"x-api-key", "sk-ant"}};
    std::unordered_map<std::string, std::string> h_empty{};

    CHECK(check_gateway_auth(h_bearer, "sk-ant-secret-123"), "gateway auth accepts Bearer token");
    CHECK(check_gateway_auth(h_xkey, "sk-ant-secret-123"), "gateway auth accepts Anthropic x-api-key");
    CHECK(check_gateway_auth(h_xkey_ws, "sk-ant-secret-123"), "gateway auth trims whitespace around x-api-key");
    CHECK(!check_gateway_auth(h_wrong, "sk-ant-secret-123"), "gateway auth rejects mismatched x-api-key");
    CHECK(!check_gateway_auth(h_short, "sk-ant-secret-123"), "gateway auth rejects prefix-truncated x-api-key");
    CHECK(!check_gateway_auth(h_empty, "sk-ant-secret-123"), "gateway auth rejects missing auth header");
    CHECK(check_gateway_auth(h_empty, ""), "gateway auth allows empty headers when api_key unset");

    // 2. Strict inference route allowlist
    CHECK(is_allowed_inference_route("POST", "/v1/chat/completions"), "allow POST /v1/chat/completions");
    CHECK(is_allowed_inference_route("POST", "/v1/completions"), "allow POST /v1/completions");
    CHECK(is_allowed_inference_route("POST", "/v1/messages"), "allow POST /v1/messages");
    CHECK(is_allowed_inference_route("POST", "/v1/responses"), "allow POST /v1/responses");
    CHECK(is_allowed_inference_route("POST", "/tokenize"), "allow POST /tokenize");
    CHECK(is_allowed_inference_route("POST", "/detokenize"), "allow POST /detokenize");

    CHECK(!is_allowed_inference_route("GET", "/v1/messages"), "reject GET /v1/messages");
    CHECK(!is_allowed_inference_route("GET", "/tokenize"), "reject GET /tokenize");
    CHECK(!is_allowed_inference_route("POST", "/v1/files"), "reject non-allowlisted /v1/files");
    CHECK(!is_allowed_inference_route("POST", "/admin/sleep"), "reject /admin/sleep on inference allowlist");
    CHECK(!is_allowed_inference_route("POST", "/v1/messages/extra"), "reject suffix path traversal");

    // 3. Query param parsing for /admin/sleep & /admin/wake_up
    auto q1 = parse_query_param("/admin/sleep?worker=qwen-a&level=2", "worker");
    auto q2 = parse_query_param("/admin/sleep?worker=qwen-a&level=2", "level");
    auto q3 = parse_query_param("/admin/sleep?worker=qwen%2Da", "worker");
    auto q_miss = parse_query_param("/admin/sleep?worker=qwen-a", "level");
    auto q_ctl = parse_query_param("/admin/sleep?worker=bad%0d%0aheader", "worker");
    CHECK(q1.has_value() && *q1 == "qwen-a", "parse worker query param");
    CHECK(q2.has_value() && *q2 == "2", "parse level query param");
    CHECK(q3.has_value() && *q3 == "qwen-a", "percent-decode safe query param");
    CHECK(!q_miss.has_value(), "missing query param returns nullopt");
    CHECK(!q_ctl.has_value(), "CR/LF in percent-encoded query param rejected");
}

void test_prometheus_metrics_merge() {
    std::vector<WorkerMetricsSample> samples;
    samples.push_back(WorkerMetricsSample{
        "qwen-a",
        "# HELP sybila_requests_total Total requests\n"
        "# TYPE sybila_requests_total counter\n"
        "sybila_requests_total{model=\"Qwen4\"} 10\n"
        "# HELP sybila_kv_cache_usage_ratio KV ratio\n"
        "# TYPE sybila_kv_cache_usage_ratio gauge\n"
        "sybila_kv_cache_usage_ratio 0.42\n"
        "# HELP sybila_ttft_sec TTFT\n"
        "# TYPE sybila_ttft_sec histogram\n"
        "sybila_ttft_sec_bucket{model=\"a}b\",le=\"0.1\"} 4\n"
        "sybila_ttft_sec_bucket{model=\"a}b\",le=\"+Inf\"} 10\n"
        "sybila_ttft_sec_sum{model=\"a}b\"} 1.25\n"
        "sybila_ttft_sec_count{model=\"a}b\"} 10\n"
    });
    samples.push_back(WorkerMetricsSample{
        "qwen-b",
        "# HELP sybila_requests_total Total requests\n"
        "# TYPE sybila_requests_total counter\n"
        "sybila_requests_total{model=\"Qwen4\"} 7\n"
        "# HELP sybila_kv_cache_usage_ratio KV ratio\n"
        "# TYPE sybila_kv_cache_usage_ratio gauge\n"
        "sybila_kv_cache_usage_ratio 0.15\n"
        "# HELP sybila_ttft_sec TTFT\n"
        "# TYPE sybila_ttft_sec histogram\n"
        "sybila_ttft_sec_bucket{model=\"Qwen4\",le=\"0.1\"} 3\n"
        "sybila_ttft_sec_count{model=\"Qwen4\"} 7\n"
    });

    std::vector<WorkerStatusView> ws(2);
    ws[0].name = "qwen-a"; ws[0].healthy = true;  ws[0].sleeping = false; ws[0].inflight_proxy = 3;
    ws[1].name = "qwen-b"; ws[1].healthy = true;  ws[1].sleeping = true;  ws[1].inflight_proxy = 0;

    GatewayMetricsSnapshot gw;
    gw.requests_total = 17;
    gw.prefix_sticky_hits_total = 12;
    gw.wake_events_total = 2;

    const std::string out = merge_worker_prometheus_metrics(samples, ws, gw);

    auto count_substr = [](const std::string& hay, const std::string& needle) -> size_t {
        size_t c = 0, p = 0;
        while ((p = hay.find(needle, p)) != std::string::npos) { ++c; p += needle.size(); }
        return c;
    };

    // Deduplicated # HELP and # TYPE headers across workers!
    CHECK(count_substr(out, "# HELP sybila_requests_total") == 1, "HELP header deduplicated across workers");
    CHECK(count_substr(out, "# TYPE sybila_requests_total counter") == 1, "TYPE header deduplicated across workers");
    CHECK(count_substr(out, "# HELP sybila_ttft_sec") == 1, "histogram HELP header deduplicated");

    // worker="<name>" injected on both labeled and unlabeled metrics, including quoted '}' in label value!
    CHECK(out.find("sybila_requests_total{worker=\"qwen-a\",model=\"Qwen4\"} 10\n") != std::string::npos,
          "worker label injected onto labeled metric (worker a)");
    CHECK(out.find("sybila_requests_total{worker=\"qwen-b\",model=\"Qwen4\"} 7\n") != std::string::npos,
          "worker label injected onto labeled metric (worker b)");
    CHECK(out.find("sybila_kv_cache_usage_ratio{worker=\"qwen-a\"} 0.42\n") != std::string::npos,
          "worker label injected onto unlabeled metric (worker a)");
    CHECK(out.find("sybila_kv_cache_usage_ratio{worker=\"qwen-b\"} 0.15\n") != std::string::npos,
          "worker label injected onto unlabeled metric (worker b)");
    CHECK(out.find("sybila_ttft_sec_bucket{worker=\"qwen-a\",model=\"a}b\",le=\"0.1\"} 4\n") != std::string::npos,
          "quoted brace inside label value handled cleanly");

    // Gateway counters & per-worker gauges present
    CHECK(out.find("sybila_gateway_requests_total 17\n") != std::string::npos, "gateway requests_total emitted");
    CHECK(out.find("sybila_gateway_prefix_sticky_hits_total 12\n") != std::string::npos, "gateway prefix_sticky_hits_total emitted");
    CHECK(out.find("sybila_gateway_wake_events_total 2\n") != std::string::npos, "gateway wake_events_total emitted");
    CHECK(out.find("sybila_gateway_worker_up{worker=\"qwen-a\"} 1\n") != std::string::npos, "worker_up emitted");
    CHECK(out.find("sybila_gateway_worker_sleeping{worker=\"qwen-a\"} 0\n") != std::string::npos, "awake worker_sleeping=0");
    CHECK(out.find("sybila_gateway_worker_sleeping{worker=\"qwen-b\"} 1\n") != std::string::npos, "sleeping worker_sleeping=1");
    CHECK(out.find("sybila_gateway_worker_inflight{worker=\"qwen-a\"} 3\n") != std::string::npos, "worker_inflight emitted");
}

void test_sleep_wake_selection_and_config() {
    // 1. Config parsing for prefix routing & idle_sleep_sec / sleep_level
    const std::string cfg_json = R"({
      "port": 8080,
      "prefix_aware_routing": false,
      "prefix_imbalance_cap": 5,
      "workers": [
        {
          "name": "qwen-sleepy",
          "url": "http://127.0.0.1:8100",
          "models": ["Qwen4-35B"],
          "idle_sleep_sec": 300,
          "sleep_level": 2
        }
      ]
    })";
    GatewayConfig cfg;
    std::string err;
    CHECK(load_gateway_config_json(cfg_json, cfg, &err), "load config with prefix routing & sleep fields");
    CHECK(!cfg.prefix_aware_routing && cfg.prefix_imbalance_cap == 5, "prefix routing config fields parsed");
    CHECK(cfg.workers.size() == 1 && cfg.workers[0].idle_sleep_sec == 300 && cfg.workers[0].sleep_level == 2,
          "worker idle_sleep_sec & sleep_level parsed");

    // 2. Sleeping worker selection: prefers awake replica when available, selects sleeping for auto-wake when none awake!
    std::vector<WorkerStatusView> ws(3);
    ws[0].name = "qwen-awake"; ws[0].healthy = true;  ws[0].sleeping = false; ws[0].live_models = {"Qwen4"};
    ws[1].name = "qwen-sleep"; ws[1].healthy = true;  ws[1].sleeping = true;  ws[1].sleep_level = 1; ws[1].live_models = {"Qwen4"};
    ws[2].name = "chonk-sleep"; ws[2].healthy = true; ws[2].sleeping = true;  ws[2].sleep_level = 1; ws[2].live_models = {"NemoChonk"};

    bool un = false, sticky = false, wake = false;
    int r_qwen = select_worker_for_model(ws, "Qwen4", "", 0, &un, 0xABCDULL, 2, &sticky, &wake);
    CHECK(r_qwen == 0 && !wake && !un, "awake worker preferred over sleeping replica");

    int r_chonk = select_worker_for_model(ws, "NemoChonk", "", 0, &un, 0xABCDULL, 2, &sticky, &wake);
    CHECK(r_chonk == 2 && wake && !un, "sleeping worker selected with out_needs_wake=true");

    // Both Qwen replicas sleeping -> selects sleeping replica for auto-wake!
    ws[0].sleeping = true;
    int r_qwen_wake = select_worker_for_model(ws, "Qwen4", "", 0, &un, 0xABCDULL, 2, &sticky, &wake);
    CHECK((r_qwen_wake == 0 || r_qwen_wake == 1) && wake && !un, "all-sleeping replicas select one with needs_wake=true");

    // Crashed worker (healthy=false, sleeping=false) is NOT selected for auto-wake (returns -1 + 503!)
    ws[2].healthy = false;
    ws[2].sleeping = false;
    int r_crashed = select_worker_for_model(ws, "NemoChonk", "", 0, &un, 0, 2, &sticky, &wake);
    CHECK(r_crashed == -1 && un && !wake, "crashed worker returns 503, never triggers wake");

    // Aggregated /v1/models still advertises sleeping workers (for transparent auto-wake) but skips crashed ones!
    auto agg = aggregate_healthy_models(ws, 1234);
    CHECK(agg.size() == 1 && agg[0].id == "Qwen4", "sleeping models advertised in /v1/models, crashed excluded");

    // Single sleeping worker auto-routes when client omits model
    std::vector<WorkerStatusView> solo(1);
    solo[0].name = "solo-sleep"; solo[0].healthy = true; solo[0].sleeping = true; solo[0].live_models = {"SoloModel"};
    int r_solo = select_worker_for_model(solo, "", "", 0, &un, 0, 2, &sticky, &wake);
    CHECK(r_solo == 0 && wake && !un, "single sleeping worker auto-routes with needs_wake=true");
}

} // namespace

int main() {
    test_extract_json_model_field();
    test_routing_and_load_balancing();
    test_config_and_spawn_argv();
    test_memfd_scm_rights_zero_copy();
    test_prefix_hash_extraction();
    test_rendezvous_routing_and_bounded_imbalance();
    test_auth_and_route_allowlist();
    test_prometheus_metrics_merge();
    test_sleep_wake_selection_and_config();
    std::printf("=== test_gateway_cpu SUMMARY: %d PASSED, %d FAILED ===\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
