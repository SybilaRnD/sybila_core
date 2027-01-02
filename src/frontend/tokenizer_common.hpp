#pragma once

#include <array>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <functional>
#include <limits>
#include <queue>
#include <string>
#include <string_view>
#include <sys/stat.h>
#include <utility>
#include <vector>

namespace sybila::tokenizer_detail {

// ============================================================================
// UTF-8 Decoder (lossless byte advance on invalid UTF-8)
// ============================================================================
inline void decode_utf8_cp(const uint8_t* s, size_t len, size_t pos,
                           uint32_t& cp, size_t& clen) noexcept {
    const uint8_t b0 = s[pos];
    if (b0 < 0x80u) {
        cp = b0;
        clen = 1;
        return;
    }
    if ((b0 & 0xE0u) == 0xC0u && pos + 1 < len && (s[pos + 1] & 0xC0u) == 0x80u) {
        const uint32_t v = (static_cast<uint32_t>(b0 & 0x1Fu) << 6) |
                           static_cast<uint32_t>(s[pos + 1] & 0x3Fu);
        if (v >= 0x80u) { cp = v; clen = 2; return; }
    } else if ((b0 & 0xF0u) == 0xE0u && pos + 2 < len &&
               (s[pos + 1] & 0xC0u) == 0x80u && (s[pos + 2] & 0xC0u) == 0x80u) {
        const uint32_t v = (static_cast<uint32_t>(b0 & 0x0Fu) << 12) |
                           (static_cast<uint32_t>(s[pos + 1] & 0x3Fu) << 6) |
                           static_cast<uint32_t>(s[pos + 2] & 0x3Fu);
        if (v >= 0x800u && (v < 0xD800u || v > 0xDFFFu)) { cp = v; clen = 3; return; }
    } else if ((b0 & 0xF8u) == 0xF0u && pos + 3 < len &&
               (s[pos + 1] & 0xC0u) == 0x80u && (s[pos + 2] & 0xC0u) == 0x80u &&
               (s[pos + 3] & 0xC0u) == 0x80u) {
        const uint32_t v = (static_cast<uint32_t>(b0 & 0x07u) << 18) |
                           (static_cast<uint32_t>(s[pos + 1] & 0x3Fu) << 12) |
                           (static_cast<uint32_t>(s[pos + 2] & 0x3Fu) << 6) |
                           static_cast<uint32_t>(s[pos + 3] & 0x3Fu);
        if (v >= 0x10000u && v <= 0x10FFFFu) { cp = v; clen = 4; return; }
    }
    cp = 0xFFFDu;
    clen = 1;
}

// ============================================================================
// Hash, Base64 & Filesystem Helpers
// ============================================================================
inline uint64_t hash_bytes(const char* data, size_t len) noexcept {
    uint64_t h = 14695981039346656037ULL;
    const auto* p = reinterpret_cast<const uint8_t*>(data);
    for (size_t i = 0; i < len; ++i) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= 1099511628211ULL;
    }
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdULL;
    h ^= h >> 33;
    return h;
}

inline bool base64_decode(std::string_view in, std::vector<uint8_t>& out) {
    static constexpr std::array<int8_t, 256> kDec = []() {
        std::array<int8_t, 256> t{};
        for (int i = 0; i < 256; ++i) t[static_cast<size_t>(i)] = -1;
        for (int c = 'A'; c <= 'Z'; ++c) t[static_cast<size_t>(c)] = static_cast<int8_t>(c - 'A');
        for (int c = 'a'; c <= 'z'; ++c) t[static_cast<size_t>(c)] = static_cast<int8_t>(26 + c - 'a');
        for (int c = '0'; c <= '9'; ++c) t[static_cast<size_t>(c)] = static_cast<int8_t>(52 + c - '0');
        t[static_cast<unsigned char>('+')] = 62;
        t[static_cast<unsigned char>('/')] = 63;
        t[static_cast<unsigned char>('=')] = -2;
        return t;
    }();

    out.clear();
    if (in.empty()) return true;
    out.reserve((in.size() * 3) / 4 + 3);
    uint32_t acc = 0;
    int bits = 0;
    for (char ch : in) {
        const int8_t v = kDec[static_cast<unsigned char>(ch)];
        if (v == -2) break;
        if (v < 0) return false;
        acc = (acc << 6) | static_cast<uint32_t>(v);
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out.push_back(static_cast<uint8_t>((acc >> bits) & 0xFFu));
        }
    }
    return true;
}

inline bool is_directory_path(const std::string& p) noexcept {
    struct stat st{};
    return (::stat(p.c_str(), &st) == 0) && S_ISDIR(st.st_mode);
}

inline std::string join_path(const std::string& dir, const std::string& rel) {
    if (dir.empty()) return rel;
    if (dir.back() == '/' || dir.back() == '\\') return dir + rel;
    return dir + "/" + rel;
}

inline bool read_file_to_string(const std::string& path, std::string& out, size_t max_bytes = 0) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) return false;
    const std::streamsize sz = ifs.tellg();
    if (sz < 0) return false;
    if (max_bytes > 0 && static_cast<size_t>(sz) > max_bytes) return false;
    out.resize(static_cast<size_t>(sz));
    ifs.seekg(0, std::ios::beg);
    if (sz > 0 && !ifs.read(out.data(), sz)) return false;
    return true;
}

// ============================================================================
// Zero-DOM Streaming JSON Reader (used by Tekken, HF BPE, Tiktoken)
// ============================================================================
struct StreamJson {
    const char* s = nullptr;
    size_t n = 0;
    size_t i = 0;

    void skip_ws() noexcept {
        while (i < n && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r')) ++i;
    }

    bool consume(char c) noexcept {
        skip_ws();
        if (i < n && s[i] == c) { ++i; return true; }
        return false;
    }

    static void append_utf8(std::string& out, uint32_t cp) {
        if (cp < 0x80u) {
            out.push_back(static_cast<char>(cp));
        } else if (cp < 0x800u) {
            out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else if (cp < 0x10000u) {
            out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else {
            out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        }
    }

    bool parse_hex4(uint32_t& out) noexcept {
        if (i + 4 > n) return false;
        uint32_t v = 0;
        for (int k = 0; k < 4; ++k) {
            const char c = s[i++];
            v <<= 4;
            if (c >= '0' && c <= '9') v |= static_cast<uint32_t>(c - '0');
            else if (c >= 'a' && c <= 'f') v |= static_cast<uint32_t>(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') v |= static_cast<uint32_t>(c - 'A' + 10);
            else return false;
        }
        out = v;
        return true;
    }

    bool parse_string(std::string& out) {
        skip_ws();
        if (i >= n || s[i] != '"') return false;
        ++i;
        out.clear();
        const size_t start = i;
        while (i < n && static_cast<unsigned char>(s[i]) >= 0x20u && s[i] != '"' && s[i] != '\\') {
            ++i;
        }
        if (i < n && s[i] == '"') {
            out.assign(s + start, i - start);
            ++i;
            return true;
        }
        out.assign(s + start, i - start);
        while (i < n) {
            const char c = s[i++];
            if (c == '"') return true;
            if (c == '\\') {
                if (i >= n) return false;
                const char e = s[i++];
                switch (e) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        uint32_t u1 = 0;
                        if (!parse_hex4(u1)) return false;
                        if (u1 >= 0xD800u && u1 <= 0xDBFFu &&
                            i + 2 <= n && s[i] == '\\' && s[i + 1] == 'u') {
                            i += 2;
                            uint32_t u2 = 0;
                            if (!parse_hex4(u2)) return false;
                            if (u2 >= 0xDC00u && u2 <= 0xDFFFu) {
                                const uint32_t cp = 0x10000u + (((u1 - 0xD800u) << 10) | (u2 - 0xDC00u));
                                append_utf8(out, cp);
                                break;
                            }
                        }
                        append_utf8(out, u1);
                        break;
                    }
                    default: return false;
                }
            } else {
                out.push_back(c);
            }
        }
        return false;
    }

    // Zero-alloc raw string view when string has no escapes (fast path for base64 token_bytes!)
    bool parse_simple_string_view(std::string_view& sv, std::string& scratch) {
        skip_ws();
        if (i >= n || s[i] != '"') return false;
        ++i;
        const size_t start = i;
        while (i < n && s[i] != '"' && s[i] != '\\') ++i;
        if (i < n && s[i] == '"') {
            sv = std::string_view(s + start, i - start);
            ++i;
            return true;
        }
        i = start - 1;
        if (!parse_string(scratch)) return false;
        sv = scratch;
        return true;
    }

    bool parse_int64(int64_t& out) noexcept {
        skip_ws();
        if (i >= n) return false;
        bool neg = false;
        if (s[i] == '-') { neg = true; ++i; }
        if (i >= n || s[i] < '0' || s[i] > '9') return false;
        uint64_t uv = 0;
        const uint64_t lim = neg ? (static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) + 1ULL)
                                 : static_cast<uint64_t>(std::numeric_limits<int64_t>::max());
        while (i < n && s[i] >= '0' && s[i] <= '9') {
            const uint64_t d = static_cast<uint64_t>(s[i++] - '0');
            if (uv > (lim - d) / 10ULL) return false;
            uv = uv * 10ULL + d;
        }
        if (i < n && s[i] == '.') { ++i; while (i < n && s[i] >= '0' && s[i] <= '9') ++i; }
        if (i < n && (s[i] == 'e' || s[i] == 'E')) {
            ++i;
            if (i < n && (s[i] == '+' || s[i] == '-')) ++i;
            while (i < n && s[i] >= '0' && s[i] <= '9') ++i;
        }
        if (neg) {
            out = (uv == static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) + 1ULL)
                ? std::numeric_limits<int64_t>::min()
                : -static_cast<int64_t>(uv);
        } else {
            out = static_cast<int64_t>(uv);
        }
        return true;
    }

    bool parse_bool(bool& out) noexcept {
        skip_ws();
        if (i + 4 <= n && std::memcmp(s + i, "true", 4) == 0) { i += 4; out = true; return true; }
        if (i + 5 <= n && std::memcmp(s + i, "false", 5) == 0) { i += 5; out = false; return true; }
        return false;
    }

    bool skip_string() noexcept {
        skip_ws();
        if (i >= n || s[i] != '"') return false;
        ++i;
        while (i < n) {
            const char c = s[i++];
            if (c == '"') return true;
            if (c == '\\') { if (i >= n) return false; ++i; }
        }
        return false;
    }

    bool skip_number() noexcept {
        skip_ws();
        if (i >= n) return false;
        if (s[i] == '-') ++i;
        if (i >= n || s[i] < '0' || s[i] > '9') return false;
        while (i < n && s[i] >= '0' && s[i] <= '9') ++i;
        if (i < n && s[i] == '.') { ++i; while (i < n && s[i] >= '0' && s[i] <= '9') ++i; }
        if (i < n && (s[i] == 'e' || s[i] == 'E')) {
            ++i;
            if (i < n && (s[i] == '+' || s[i] == '-')) ++i;
            while (i < n && s[i] >= '0' && s[i] <= '9') ++i;
        }
        return true;
    }

    bool skip_value(int depth = 0) noexcept {
        if (depth > 128) return false;
        skip_ws();
        if (i >= n) return false;
        const char c = s[i];
        if (c == '"') return skip_string();
        if (c == '{') {
            ++i;
            skip_ws();
            if (i < n && s[i] == '}') { ++i; return true; }
            while (i < n) {
                if (!skip_string() || !consume(':') || !skip_value(depth + 1)) return false;
                skip_ws();
                if (i < n && s[i] == ',') { ++i; continue; }
                if (i < n && s[i] == '}') { ++i; return true; }
                return false;
            }
            return false;
        }
        if (c == '[') {
            ++i;
            skip_ws();
            if (i < n && s[i] == ']') { ++i; return true; }
            while (i < n) {
                if (!skip_value(depth + 1)) return false;
                skip_ws();
                if (i < n && s[i] == ',') { ++i; continue; }
                if (i < n && s[i] == ']') { ++i; return true; }
                return false;
            }
            return false;
        }
        if (c == 't' && i + 4 <= n && std::memcmp(s + i, "true", 4) == 0) { i += 4; return true; }
        if (c == 'f' && i + 5 <= n && std::memcmp(s + i, "false", 5) == 0) { i += 5; return true; }
        if (c == 'n' && i + 4 <= n && std::memcmp(s + i, "null", 4) == 0) { i += 4; return true; }
        if (c == '-' || (c >= '0' && c <= '9')) return skip_number();
        return false;
    }
};

// ============================================================================
// Shared Rank-Based Byte-Pair Encoding (Stack <= 64 B + O(L log L) Heap > 64 B)
// Shared by TekkenTokenizer (ByteFallback=true) & TiktokenTokenizer (ByteFallback=false).
// ============================================================================
template <bool ByteFallback, typename LookupRankFn>
inline void bpe_encode_rank_based(const char* chunk,
                                  size_t len,
                                  int32_t id_offset,
                                  std::vector<int32_t>& out,
                                  LookupRankFn&& lookup_rank) {
    if (len == 0) return;

    const int32_t whole = lookup_rank(chunk, len);
    if (whole >= 0) {
        out.push_back(whole + id_offset);
        return;
    }
    if (len == 1) {
        if constexpr (ByteFallback) {
            out.push_back(static_cast<int32_t>(static_cast<uint8_t>(chunk[0])) + id_offset);
        }
        return;
    }

    constexpr uint32_t kInf = std::numeric_limits<uint32_t>::max();

    auto emit_span = [&](size_t a, size_t b) {
        const int32_t r = lookup_rank(chunk + a, b - a);
        if (r >= 0) {
            out.push_back(r + id_offset);
        } else if constexpr (ByteFallback) {
            for (size_t k = a; k < b; ++k) {
                out.push_back(static_cast<int32_t>(static_cast<uint8_t>(chunk[k])) + id_offset);
            }
        }
    };

    // Small-chunk zero-heap stack path (len <= 64 covers >99.9% of pre-tokenized pieces)
    if (len <= 64) {
        uint32_t pos[65];
        uint32_t rnk[65];
        size_t m = len + 1;
        for (size_t i = 0; i <= len; ++i) {
            pos[i] = static_cast<uint32_t>(i);
            rnk[i] = kInf;
        }
        auto pair_rank = [&](size_t idx) -> uint32_t {
            if (idx + 2 >= m) return kInf;
            const int32_t r = lookup_rank(chunk + pos[idx], pos[idx + 2] - pos[idx]);
            return (r >= 0) ? static_cast<uint32_t>(r) : kInf;
        };
        for (size_t i = 0; i + 2 < m; ++i) rnk[i] = pair_rank(i);
        while (m > 2) {
            uint32_t best_r = kInf;
            size_t best_i = 0;
            for (size_t i = 0; i + 2 < m; ++i) {
                if (rnk[i] < best_r) { best_r = rnk[i]; best_i = i; }
            }
            if (best_r == kInf) break;
            for (size_t j = best_i + 1; j + 1 < m; ++j) {
                pos[j] = pos[j + 1];
                rnk[j] = rnk[j + 1];
            }
            --m;
            rnk[best_i] = pair_rank(best_i);
            if (best_i > 0) rnk[best_i - 1] = pair_rank(best_i - 1);
        }
        for (size_t i = 0; i + 1 < m; ++i) emit_span(pos[i], pos[i + 1]);
        return;
    }

    // Large-chunk O(L log L) doubly-linked-list + min-heap BPE (leftmost tie-break exact!)
    std::vector<int32_t> prev_node(len + 1);
    std::vector<int32_t> next_node(len + 1);
    std::vector<uint8_t> alive(len + 1, 1);
    std::vector<uint32_t> cur_rank(len + 1, kInf);
    for (size_t i = 0; i <= len; ++i) {
        prev_node[i] = static_cast<int32_t>(i) - 1;
        next_node[i] = (i < len) ? static_cast<int32_t>(i + 1) : -1;
    }

    struct HeapItem {
        uint32_t rank;
        uint32_t node;
        bool operator>(const HeapItem& o) const noexcept {
            return (rank != o.rank) ? (rank > o.rank) : (node > o.node);
        }
    };
    std::priority_queue<HeapItem, std::vector<HeapItem>, std::greater<HeapItem>> pq;

    auto eval_and_push = [&](int32_t a) {
        if (a < 0 || !alive[static_cast<size_t>(a)]) return;
        const int32_t b = next_node[static_cast<size_t>(a)];
        if (b < 0) { cur_rank[static_cast<size_t>(a)] = kInf; return; }
        const int32_t c = next_node[static_cast<size_t>(b)];
        if (c < 0) { cur_rank[static_cast<size_t>(a)] = kInf; return; }
        const int32_t r = lookup_rank(chunk + a, static_cast<size_t>(c - a));
        const uint32_t ur = (r >= 0) ? static_cast<uint32_t>(r) : kInf;
        cur_rank[static_cast<size_t>(a)] = ur;
        if (ur != kInf) pq.push(HeapItem{ur, static_cast<uint32_t>(a)});
    };

    for (size_t i = 0; i + 1 < len; ++i) eval_and_push(static_cast<int32_t>(i));

    while (!pq.empty()) {
        const HeapItem top = pq.top();
        pq.pop();
        const int32_t a = static_cast<int32_t>(top.node);
        if (!alive[static_cast<size_t>(a)] || cur_rank[static_cast<size_t>(a)] != top.rank) continue;
        const int32_t b = next_node[static_cast<size_t>(a)];
        if (b < 0 || !alive[static_cast<size_t>(b)]) continue;
        const int32_t c = next_node[static_cast<size_t>(b)];
        if (c < 0) continue;

        alive[static_cast<size_t>(b)] = 0;
        next_node[static_cast<size_t>(a)] = c;
        prev_node[static_cast<size_t>(c)] = a;

        eval_and_push(a);
        eval_and_push(prev_node[static_cast<size_t>(a)]);
    }

    for (int32_t a = 0; a >= 0 && next_node[static_cast<size_t>(a)] >= 0;
         a = next_node[static_cast<size_t>(a)]) {
        emit_span(static_cast<size_t>(a), static_cast<size_t>(next_node[static_cast<size_t>(a)]));
    }
}

// ============================================================================
// Shared Greedy Longest-First Special-Token Bucket Scanner (All 3 Tokenizers)
// ============================================================================
template <typename PlainFn>
inline void encode_with_special_buckets(
    std::string_view text,
    bool allow_special,
    const std::vector<std::pair<std::string, int32_t>>& special_list,
    const std::array<std::vector<size_t>, 256>& buckets,
    std::vector<int32_t>& out,
    PlainFn&& encode_plain)
{
    if (text.empty()) return;
    if (!allow_special || special_list.empty()) {
        encode_plain(text, out);
        return;
    }
    const size_t n = text.size();
    size_t plain_start = 0;
    size_t i = 0;
    while (i < n) {
        const auto& bucket = buckets[static_cast<unsigned char>(text[i])];
        bool matched = false;
        for (size_t idx : bucket) {
            const auto& sp = special_list[idx];
            const size_t tlen = sp.first.size();
            if (i + tlen <= n && std::memcmp(text.data() + i, sp.first.data(), tlen) == 0) {
                if (i > plain_start) {
                    encode_plain(text.substr(plain_start, i - plain_start), out);
                }
                out.push_back(sp.second);
                i += tlen;
                plain_start = i;
                matched = true;
                break;
            }
        }
        if (!matched) ++i;
    }
    if (plain_start < n) {
        encode_plain(text.substr(plain_start), out);
    }
}

} // namespace sybila::tokenizer_detail
