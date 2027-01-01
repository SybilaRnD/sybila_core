#include "sybila/grammar.hpp"
#include "runtime/mini_json.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace sybila::grammar {

namespace {

// ============================================================================
// 256-Bit ByteSet & 256-Bit Property Bitset (Zero Heap Allocation)
// ============================================================================
struct ByteSet {
    std::array<uint64_t, 4> w{0ULL, 0ULL, 0ULL, 0ULL};

    constexpr void clear() noexcept { w = {0ULL, 0ULL, 0ULL, 0ULL}; }
    constexpr void set(uint8_t b) noexcept { w[b >> 6] |= (1ULL << (b & 63)); }
    constexpr void reset(uint8_t b) noexcept { w[b >> 6] &= ~(1ULL << (b & 63)); }
    constexpr bool test(uint8_t b) const noexcept { return ((w[b >> 6] >> (b & 63)) & 1ULL) != 0ULL; }

    void set_range(uint8_t lo, uint8_t hi) noexcept {
        for (uint32_t b = lo; b <= hi; ++b) set(static_cast<uint8_t>(b));
    }

    constexpr bool any() const noexcept { return (w[0] | w[1] | w[2] | w[3]) != 0ULL; }

    int count() const noexcept {
        return std::popcount(w[0]) + std::popcount(w[1]) +
               std::popcount(w[2]) + std::popcount(w[3]);
    }

    int first_bit() const noexcept {
        for (int i = 0; i < 4; ++i) {
            if (w[static_cast<size_t>(i)] != 0ULL) {
                return (i << 6) + std::countr_zero(w[static_cast<size_t>(i)]);
            }
        }
        return -1;
    }

    ByteSet& operator|=(const ByteSet& o) noexcept {
        for (size_t i = 0; i < 4; ++i) w[i] |= o.w[i];
        return *this;
    }

    ByteSet& operator&=(const ByteSet& o) noexcept {
        for (size_t i = 0; i < 4; ++i) w[i] &= o.w[i];
        return *this;
    }

    ByteSet operator&(const ByteSet& o) const noexcept {
        ByteSet r;
        for (size_t i = 0; i < 4; ++i) r.w[i] = w[i] & o.w[i];
        return r;
    }

    ByteSet operator~() const noexcept {
        ByteSet r;
        for (size_t i = 0; i < 4; ++i) r.w[i] = ~w[i];
        return r;
    }

    bool operator==(const ByteSet& o) const noexcept { return w == o.w; }
};

struct PropBitset {
    std::array<uint64_t, 4> w{0ULL, 0ULL, 0ULL, 0ULL};

    constexpr void clear() noexcept { w = {0ULL, 0ULL, 0ULL, 0ULL}; }
    constexpr void set(uint32_t idx) noexcept { w[idx >> 6] |= (1ULL << (idx & 63)); }
    constexpr bool test(uint32_t idx) const noexcept { return ((w[idx >> 6] >> (idx & 63)) & 1ULL) != 0ULL; }
    constexpr bool any() const noexcept { return (w[0] | w[1] | w[2] | w[3]) != 0ULL; }

    bool contains_all(const PropBitset& req) const noexcept {
        for (size_t i = 0; i < 4; ++i) {
            if ((w[i] & req.w[i]) != req.w[i]) return false;
        }
        return true;
    }

    bool intersects(const PropBitset& o) const noexcept {
        return ((w[0] & o.w[0]) | (w[1] & o.w[1]) | (w[2] & o.w[2]) | (w[3] & o.w[3])) != 0ULL;
    }

    PropBitset& operator|=(const PropBitset& o) noexcept {
        for (size_t i = 0; i < 4; ++i) w[i] |= o.w[i];
        return *this;
    }

    PropBitset diff(const PropBitset& seen) const noexcept {
        PropBitset r;
        for (size_t i = 0; i < 4; ++i) r.w[i] = w[i] & ~seen.w[i];
        return r;
    }

    bool operator==(const PropBitset& o) const noexcept { return w == o.w; }
};

constexpr size_t kMaxPropsPerObject = 256ULL;
constexpr uint16_t kDeadState = 0xFFFFu;

inline uint64_t mix64(uint64_t x) noexcept {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

inline bool is_json_ws(uint8_t b) noexcept {
    return b == ' ' || b == '\t' || b == '\n' || b == '\r';
}

inline bool is_hex_digit(uint8_t b) noexcept {
    return (b >= '0' && b <= '9') || (b >= 'a' && b <= 'f') || (b >= 'A' && b <= 'F');
}

inline ByteSet make_json_ws_set() noexcept {
    ByteSet s;
    s.set(' ');
    s.set('\t');
    s.set('\n');
    s.set('\r');
    return s;
}

inline ByteSet make_hex_set() noexcept {
    ByteSet s;
    s.set_range('0', '9');
    s.set_range('a', 'f');
    s.set_range('A', 'F');
    return s;
}

inline ByteSet make_json_escape_set() noexcept {
    ByteSet s;
    s.set('"');
    s.set('\\');
    s.set('/');
    s.set('b');
    s.set('f');
    s.set('n');
    s.set('r');
    s.set('t');
    s.set('u');
    return s;
}

inline ByteSet make_json_value_first_set() noexcept {
    ByteSet s;
    s.set('{');
    s.set('[');
    s.set('"');
    s.set('t');
    s.set('f');
    s.set('n');
    s.set('-');
    s.set_range('0', '9');
    return s;
}

// ============================================================================
// Exact RFC 3629 8-State UTF-8 Byte Automaton
//   0: codepoint boundary
//   1: need 1 byte in [0x80..0xBF] -> 0
//   2: need 2 bytes in [0x80..0xBF] -> 1 -> 0
//   3: after 0xE0, need [0xA0..0xBF] -> 1
//   4: after 0xED, need [0x80..0x9F] -> 1
//   5: after 0xF0, need [0x90..0xBF] -> 2
//   6: after 0xF1..0xF3, need [0x80..0xBF] -> 2
//   7: after 0xF4, need [0x80..0x8F] -> 2
// ============================================================================
inline int utf8_step(uint8_t st, uint8_t b) noexcept {
    switch (st) {
        case 0:
            if (b <= 0x7Fu) return 0;
            if (b >= 0xC2u && b <= 0xDFu) return 1;
            if (b == 0xE0u) return 3;
            if ((b >= 0xE1u && b <= 0xECu) || (b >= 0xEEu && b <= 0xEFu)) return 2;
            if (b == 0xEDu) return 4;
            if (b == 0xF0u) return 5;
            if (b >= 0xF1u && b <= 0xF3u) return 6;
            if (b == 0xF4u) return 7;
            return -1;
        case 1:
            return (b >= 0x80u && b <= 0xBFu) ? 0 : -1;
        case 2:
            return (b >= 0x80u && b <= 0xBFu) ? 1 : -1;
        case 3:
            return (b >= 0xA0u && b <= 0xBFu) ? 1 : -1;
        case 4:
            return (b >= 0x80u && b <= 0x9Fu) ? 1 : -1;
        case 5:
            return (b >= 0x90u && b <= 0xBFu) ? 2 : -1;
        case 6:
            return (b >= 0x80u && b <= 0xBFu) ? 2 : -1;
        case 7:
            return (b >= 0x80u && b <= 0x8Fu) ? 2 : -1;
        default:
            return -1;
    }
}

inline ByteSet utf8_cont_allowed(uint8_t st) noexcept {
    ByteSet s;
    switch (st) {
        case 1:
        case 2:
        case 6:
            s.set_range(0x80u, 0xBFu);
            break;
        case 3:
            s.set_range(0xA0u, 0xBFu);
            break;
        case 4:
            s.set_range(0x80u, 0x9Fu);
            break;
        case 5:
            s.set_range(0x90u, 0xBFu);
            break;
        case 7:
            s.set_range(0x80u, 0x8Fu);
            break;
        default:
            break;
    }
    return s;
}

inline bool is_valid_utf8(std::string_view sv) noexcept {
    int st = 0;
    for (unsigned char b : sv) {
        st = utf8_step(static_cast<uint8_t>(st), b);
        if (st < 0) return false;
    }
    return st == 0;
}

inline ByteSet make_json_string_char_first_set() noexcept {
    ByteSet s;
    s.set_range(0x20u, 0x7Fu);
    s.reset('"');
    s.reset('\\');
    s.set_range(0xC2u, 0xF4u);
    return s;
}

inline void json_escape_body(std::string_view raw, std::string& out) {
    out.reserve(out.size() + raw.size() + 4);
    for (unsigned char c : raw) {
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

inline bool format_json_primitive(const json::JsonValue& v, std::string& out) {
    switch (v.type) {
        case json::JsonValue::Type::Null:
            out += "null";
            return true;
        case json::JsonValue::Type::Bool:
            out += v.bval ? "true" : "false";
            return true;
        case json::JsonValue::Type::Int:
            if (v.is_u64_overflow) {
                out += std::to_string(static_cast<uint64_t>(v.ival));
            } else {
                out += std::to_string(v.ival);
            }
            return true;
        case json::JsonValue::Type::Double: {
            if (!std::isfinite(v.dval)) return false;
            if (v.dval == 0.0) {
                out += std::signbit(v.dval) ? "-0" : "0";
                return true;
            }
            char buf[64];
            static constexpr const char* kFmts[] = {"%.15g", "%.16g", "%.17g"};
            bool matched = false;
            for (const char* fmt : kFmts) {
                std::snprintf(buf, sizeof(buf), fmt, v.dval);
                char* ep = nullptr;
                if (std::strtod(buf, &ep) == v.dval && ep != buf) {
                    matched = true;
                    break;
                }
            }
            if (!matched) std::snprintf(buf, sizeof(buf), "%.17g", v.dval);
            out += buf;
            return true;
        }
        case json::JsonValue::Type::String:
            out.push_back('"');
            json_escape_body(v.sval, out);
            out.push_back('"');
            return true;
        default:
            return false;
    }
}

// ============================================================================
// Self-Loop Property Flags for ByteDfa States
// ============================================================================
enum DfaSelfLoopFlags : uint8_t {
    kSelfLoopNone            = 0u,
    kSelfLoopAsciiStringSafe = 1u << 0, // all [0x20..0x7E] \ {'"', '\\'} loop s -> s
    kSelfLoopDigits          = 1u << 1, // all '0'..'9' loop s -> s
    kSelfLoopWhitespace      = 1u << 2, // all {' ', '\t', '\r', '\n'} loop s -> s
};

// ============================================================================
// Alphabet-Compressed, Dead-State-Pruned ByteDfa
// ============================================================================
struct ByteDfa {
    uint16_t                  num_states    = 0;
    uint16_t                  num_classes   = 0;
    uint16_t                  start_state   = kDeadState;
    bool                      allow_special = false;
    std::array<uint8_t, 256>  byte_to_class{};
    std::vector<uint16_t>     trans;          // [state * num_classes + cls]
    std::vector<uint8_t>      accepting;      // [state]
    std::vector<uint8_t>      has_outgoing;   // [state]
    std::vector<uint8_t>      self_loop;      // [state] DfaSelfLoopFlags
    std::vector<int16_t>      only_byte;      // [state] 0..255 if !accepting && unique valid byte, else -1
    std::vector<ByteSet>      allowed_bytes;  // [state]

    uint16_t next(uint16_t s, uint8_t b) const noexcept {
        if (s >= num_states) return kDeadState;
        return trans[static_cast<size_t>(s) * num_classes + byte_to_class[b]];
    }

    void compute_metadata() {
        has_outgoing.assign(num_states, 0);
        self_loop.assign(num_states, 0);
        only_byte.assign(num_states, -1);
        allowed_bytes.assign(num_states, ByteSet{});

        // Precompute class member masks
        std::vector<ByteSet> cls_mask(num_classes);
        for (int b = 0; b < 256; ++b) {
            cls_mask[byte_to_class[static_cast<size_t>(b)]].set(static_cast<uint8_t>(b));
        }

        for (uint16_t s = 0; s < num_states; ++s) {
            ByteSet allowed;
            ByteSet loops;
            const size_t base = static_cast<size_t>(s) * num_classes;
            for (uint16_t c = 0; c < num_classes; ++c) {
                const uint16_t ns = trans[base + c];
                if (ns != kDeadState) {
                    allowed |= cls_mask[c];
                    if (ns == s) loops |= cls_mask[c];
                }
            }
            allowed_bytes[s] = allowed;
            has_outgoing[s]  = allowed.any() ? 1 : 0;
            if (!accepting[s] && allowed.count() == 1) {
                only_byte[s] = static_cast<int16_t>(allowed.first_bit());
            }

            uint8_t sl = kSelfLoopNone;
            bool ok_ascii_safe = true;
            for (uint8_t b = 0x20u; b <= 0x7Eu; ++b) {
                if (b == '"' || b == '\\') continue;
                if (!loops.test(b)) { ok_ascii_safe = false; break; }
            }
            if (ok_ascii_safe) sl |= kSelfLoopAsciiStringSafe;

            bool ok_digits = true;
            for (uint8_t b = '0'; b <= '9'; ++b) {
                if (!loops.test(b)) { ok_digits = false; break; }
            }
            if (ok_digits) sl |= kSelfLoopDigits;

            if (loops.test(' ') && loops.test('\t') && loops.test('\r') && loops.test('\n')) {
                sl |= kSelfLoopWhitespace;
            }
            self_loop[s] = sl;
        }
    }
};

// Build direct deterministic DFA for a single exact byte literal (O(L) states, zero NFA overhead).
bool build_literal_dfa(std::string_view lit,
                       bool allow_special,
                       size_t max_states,
                       ByteDfa& out,
                       std::string* err)
{
    const size_t nstates = lit.size() + 1;
    if (nstates > max_states || nstates >= kDeadState) {
        if (err) *err = "Grammar state limit exceeded while compiling literal";
        return false;
    }

    // Assign compact byte equivalence classes (class 0 = unused bytes)
    out = ByteDfa{};
    out.allow_special = allow_special;
    out.byte_to_class.fill(0);
    uint16_t next_cls = 1;
    for (unsigned char b : lit) {
        if (out.byte_to_class[b] == 0) {
            out.byte_to_class[b] = static_cast<uint8_t>(next_cls++);
        }
    }
    out.num_classes = next_cls;
    out.num_states  = static_cast<uint16_t>(nstates);
    out.start_state = 0;
    out.trans.assign(static_cast<size_t>(out.num_states) * out.num_classes, kDeadState);
    out.accepting.assign(out.num_states, 0);
    out.accepting[lit.size()] = 1;

    for (size_t i = 0; i < lit.size(); ++i) {
        const uint8_t cls = out.byte_to_class[static_cast<unsigned char>(lit[i])];
        out.trans[i * out.num_classes + cls] = static_cast<uint16_t>(i + 1);
    }
    out.compute_metadata();
    return true;
}

// Build direct deterministic prefix-trie DFA for a finite non-empty set of byte literals.
bool build_literal_union_dfa(const std::vector<std::string>& lits,
                             bool allow_special,
                             size_t max_states,
                             ByteDfa& out,
                             std::string* err)
{
    if (lits.empty()) {
        if (err) *err = "Empty literal union";
        return false;
    }
    struct RawNode {
        std::vector<std::pair<uint8_t, uint16_t>> edges;
        bool accept = false;
    };
    std::vector<RawNode> nodes(1);
    std::array<uint8_t, 256> b2c{};
    b2c.fill(0);
    uint16_t next_cls = 1;

    for (const std::string& lit : lits) {
        uint16_t cur = 0;
        for (unsigned char b : lit) {
            if (b2c[b] == 0) {
                b2c[b] = static_cast<uint8_t>(next_cls++);
            }
            uint16_t nxt = kDeadState;
            for (const auto& kv : nodes[cur].edges) {
                if (kv.first == b) { nxt = kv.second; break; }
            }
            if (nxt == kDeadState) {
                if (nodes.size() >= max_states || nodes.size() >= kDeadState) {
                    if (err) *err = "Grammar state limit exceeded while compiling enum/union";
                    return false;
                }
                nxt = static_cast<uint16_t>(nodes.size());
                nodes[cur].edges.emplace_back(b, nxt);
                nodes.emplace_back();
            }
            cur = nxt;
        }
        nodes[cur].accept = true;
    }

    out = ByteDfa{};
    out.allow_special = allow_special;
    out.byte_to_class = b2c;
    out.num_classes   = next_cls;
    out.num_states    = static_cast<uint16_t>(nodes.size());
    out.start_state   = 0;
    out.trans.assign(static_cast<size_t>(out.num_states) * out.num_classes, kDeadState);
    out.accepting.assign(out.num_states, 0);

    for (size_t s = 0; s < nodes.size(); ++s) {
        out.accepting[s] = nodes[s].accept ? 1 : 0;
        for (const auto& kv : nodes[s].edges) {
            out.trans[s * out.num_classes + b2c[kv.first]] = kv.second;
        }
    }
    out.compute_metadata();
    return true;
}

// ============================================================================
// Regex AST -> Thompson Byte-NFA -> Alphabet-Compressed Subset Byte-DFA
// ============================================================================
struct RegexNfa {
    struct State {
        bool    has_byte = false;
        ByteSet bytes{};
        int32_t target = -1;
        int32_t eps0   = -1;
        int32_t eps1   = -1;
    };
    std::vector<State> states;
    int32_t start  = -1;
    int32_t accept = -1;
};

struct RegexAstNode {
    enum class Kind : uint8_t {
        kEmpty,
        kConcat,
        kAlt,
        kRepeat,
        kByteSeq,   // exact 1..4 byte UTF-8 or ASCII literal
        kCharClass, // ASCII ByteSet + optional non-ASCII UTF-8 + optional extra UTF-8 codepoints
    };

    Kind kind = Kind::kEmpty;
    std::vector<uint32_t> children;
    uint32_t min_rep = 0;
    uint32_t max_rep = 0; // UINT32_MAX = unbounded
    std::string literal_bytes;
    ByteSet ascii_set{};
    bool match_non_ascii_utf8 = false;
    bool negated              = false;
    std::vector<std::string> extra_utf8_chars; // explicit multi-byte UTF-8 atoms in [...]
};

class RegexCompiler {
public:
    RegexCompiler(std::string_view pat, bool json_string_mode, size_t max_states)
        : pat_(pat), json_mode_(json_string_mode), max_states_(max_states) {}

    bool compile(ByteDfa& out, std::string* err) {
        if (pat_.size() > kMaxInputBytes) {
            if (err) *err = "Regex pattern exceeds maximum input size (256 KiB)";
            return false;
        }
        uint32_t root = 0;
        if (!parse_expr(root, 0, err)) return false;
        if (pos_ != pat_.size()) {
            if (err) *err = "Unexpected character in regex at position " + std::to_string(pos_);
            return false;
        }

        RegexNfa nfa;
        const size_t nfa_cap = std::min<size_t>(kMaxStates, std::max<size_t>(max_states_ * 4ULL, 4096ULL));
        Frag f;
        if (!emit_ast(root, nfa, nfa_cap, f, err)) return false;
        nfa.start  = f.start;
        nfa.accept = f.accept;
        return determinize_nfa(nfa, max_states_, out, err);
    }

private:
    static constexpr int      kMaxParenDepth    = 64;
    static constexpr uint32_t kMaxQuantCount    = 4096u;
    static constexpr uint32_t kUnbounded        = UINT32_MAX;

    struct Frag {
        int32_t start  = -1;
        int32_t accept = -1;
    };

    std::string_view          pat_;
    size_t                    pos_        = 0;
    bool                      json_mode_  = false;
    size_t                    max_states_ = kMaxStates;
    std::vector<RegexAstNode> ast_;

    uint32_t add_ast(RegexAstNode n) {
        const uint32_t id = static_cast<uint32_t>(ast_.size());
        ast_.push_back(std::move(n));
        return id;
    }

    static bool decode_hex2(std::string_view s, size_t p, uint8_t& out) noexcept {
        if (p + 2 > s.size()) return false;
        auto hexv = [](char c) -> int {
            if (c >= '0' && c <= '9') return c - '0';
            if (c >= 'a' && c <= 'f') return c - 'a' + 10;
            if (c >= 'A' && c <= 'F') return c - 'A' + 10;
            return -1;
        };
        const int hi = hexv(s[p]);
        const int lo = hexv(s[p + 1]);
        if (hi < 0 || lo < 0) return false;
        out = static_cast<uint8_t>((hi << 4) | lo);
        return true;
    }

    static void add_word_class(ByteSet& s) noexcept {
        s.set_range('0', '9');
        s.set_range('A', 'Z');
        s.set_range('a', 'z');
        s.set('_');
    }

    static void add_space_class(ByteSet& s) noexcept {
        s.set(' ');
        s.set('\t');
        s.set('\r');
        s.set('\n');
        s.set('\f');
        s.set('\v');
    }

    static void add_digit_class(ByteSet& s) noexcept {
        s.set_range('0', '9');
    }

    static ByteSet ascii_complement(const ByteSet& s) noexcept {
        ByteSet r;
        for (uint8_t b = 0; b < 0x80u; ++b) {
            if (!s.test(b)) r.set(b);
        }
        return r;
    }

    bool parse_expr(uint32_t& out, int depth, std::string* err) {
        if (depth > kMaxParenDepth) {
            if (err) *err = "Regex parenthesis nesting depth exceeded";
            return false;
        }
        std::vector<uint32_t> branches;
        uint32_t first = 0;
        if (!parse_branch(first, depth, err)) return false;
        branches.push_back(first);
        while (pos_ < pat_.size() && pat_[pos_] == '|') {
            ++pos_;
            uint32_t br = 0;
            if (!parse_branch(br, depth, err)) return false;
            branches.push_back(br);
        }
        if (branches.size() == 1) {
            out = branches[0];
        } else {
            RegexAstNode node;
            node.kind     = RegexAstNode::Kind::kAlt;
            node.children = std::move(branches);
            out           = add_ast(std::move(node));
        }
        return true;
    }

    bool parse_branch(uint32_t& out, int depth, std::string* err) {
        std::vector<uint32_t> items;
        while (pos_ < pat_.size()) {
            const char c = pat_[pos_];
            if (c == '|' || c == ')') break;
            if (c == '*' || c == '+' || c == '?') {
                if (err) *err = std::string("Unattached regex quantifier '") + c + "'";
                return false;
            }
            // Anchors ^ at branch start and $ at branch end (full-match anchored semantics)
            if (c == '^') {
                ++pos_;
                continue;
            }
            if (c == '$') {
                ++pos_;
                continue;
            }
            uint32_t atom = 0;
            if (!parse_atom(atom, depth, err)) return false;
            uint32_t piece = atom;
            if (!parse_quantifier(atom, piece, err)) return false;
            items.push_back(piece);
        }
        if (items.empty()) {
            RegexAstNode node;
            node.kind = RegexAstNode::Kind::kEmpty;
            out = add_ast(std::move(node));
        } else if (items.size() == 1) {
            out = items[0];
        } else {
            RegexAstNode node;
            node.kind     = RegexAstNode::Kind::kConcat;
            node.children = std::move(items);
            out           = add_ast(std::move(node));
        }
        return true;
    }

    bool parse_quantifier(uint32_t atom, uint32_t& out, std::string* err) {
        out = atom;
        if (pos_ >= pat_.size()) return true;
        const char c = pat_[pos_];
        uint32_t lo = 0, hi = 0;
        if (c == '*') {
            ++pos_;
            lo = 0; hi = kUnbounded;
        } else if (c == '+') {
            ++pos_;
            lo = 1; hi = kUnbounded;
        } else if (c == '?') {
            ++pos_;
            lo = 0; hi = 1;
        } else if (c == '{') {
            const size_t save = pos_;
            ++pos_;
            if (!parse_uint(lo)) {
                // Not a numeric quantifier; treat '{' as literal in next atom
                pos_ = save;
                return true;
            }
            if (pos_ < pat_.size() && pat_[pos_] == '}') {
                ++pos_;
                hi = lo;
            } else if (pos_ < pat_.size() && pat_[pos_] == ',') {
                ++pos_;
                if (pos_ < pat_.size() && pat_[pos_] == '}') {
                    ++pos_;
                    hi = kUnbounded;
                } else {
                    if (!parse_uint(hi) || pos_ >= pat_.size() || pat_[pos_] != '}') {
                        if (err) *err = "Malformed regex {m,n} quantifier";
                        return false;
                    }
                    ++pos_;
                }
            } else {
                if (err) *err = "Malformed regex {m,n} quantifier";
                return false;
            }
            if (hi != kUnbounded && lo > hi) {
                if (err) *err = "Invalid regex quantifier range {m,n} with m > n";
                return false;
            }
            if (lo > kMaxQuantCount || (hi != kUnbounded && hi > kMaxQuantCount)) {
                if (err) *err = "Regex quantifier repetition count exceeds safety limit";
                return false;
            }
        } else {
            return true;
        }

        // Optional lazy modifier (e.g. *?, +?, ??, {m,n}?) - identical regular language
        if (pos_ < pat_.size() && pat_[pos_] == '?') {
            ++pos_;
        }
        // Reject stacked quantifiers like a** or a++
        if (pos_ < pat_.size() && (pat_[pos_] == '*' || pat_[pos_] == '+' || pat_[pos_] == '?')) {
            if (err) *err = "Stacked regex quantifiers are not allowed";
            return false;
        }

        RegexAstNode rep;
        rep.kind     = RegexAstNode::Kind::kRepeat;
        rep.children = {atom};
        rep.min_rep  = lo;
        rep.max_rep  = hi;
        out          = add_ast(std::move(rep));
        return true;
    }

    bool parse_uint(uint32_t& out) noexcept {
        if (pos_ >= pat_.size() || !std::isdigit(static_cast<unsigned char>(pat_[pos_]))) {
            return false;
        }
        uint64_t v = 0;
        while (pos_ < pat_.size() && std::isdigit(static_cast<unsigned char>(pat_[pos_]))) {
            v = v * 10ULL + static_cast<uint64_t>(pat_[pos_] - '0');
            if (v > 1000000ULL) v = 1000000ULL;
            ++pos_;
        }
        out = static_cast<uint32_t>(v);
        return true;
    }

    bool parse_utf8_atom(std::string& out_bytes, std::string* err) {
        const unsigned char b0 = static_cast<unsigned char>(pat_[pos_]);
        if (b0 < 0x80u) {
            out_bytes.assign(1, static_cast<char>(b0));
            ++pos_;
            return true;
        }
        int st = utf8_step(0, b0);
        if (st < 0) {
            if (err) *err = "Invalid UTF-8 lead byte in regex";
            return false;
        }
        const size_t start = pos_++;
        while (st != 0) {
            if (pos_ >= pat_.size()) {
                if (err) *err = "Truncated UTF-8 sequence in regex";
                return false;
            }
            st = utf8_step(static_cast<uint8_t>(st), static_cast<unsigned char>(pat_[pos_]));
            if (st < 0) {
                if (err) *err = "Invalid UTF-8 continuation byte in regex";
                return false;
            }
            ++pos_;
        }
        out_bytes.assign(pat_.data() + start, pos_ - start);
        return true;
    }

    bool parse_atom(uint32_t& out, int depth, std::string* err) {
        const char c = pat_[pos_];
        if (c == '(') {
            ++pos_;
            // Support non-capturing group (?:...)
            if (pos_ + 1 < pat_.size() && pat_[pos_] == '?' && pat_[pos_ + 1] == ':') {
                pos_ += 2;
            } else if (pos_ < pat_.size() && pat_[pos_] == '?') {
                if (err) *err = "Unsupported regex group extension '(?...'";
                return false;
            }
            if (!parse_expr(out, depth + 1, err)) return false;
            if (pos_ >= pat_.size() || pat_[pos_] != ')') {
                if (err) *err = "Unclosed '(' in regex";
                return false;
            }
            ++pos_;
            return true;
        }
        if (c == '[') {
            return parse_char_class(out, err);
        }
        if (c == '.') {
            ++pos_;
            RegexAstNode n;
            n.kind = RegexAstNode::Kind::kCharClass;
            n.ascii_set.set_range(0x00u, 0x7Fu);
            n.ascii_set.reset('\n');
            n.match_non_ascii_utf8 = true;
            out = add_ast(std::move(n));
            return true;
        }
        if (c == '\\') {
            return parse_escape_atom(out, err);
        }
        // Regular UTF-8 codepoint literal
        RegexAstNode n;
        n.kind = RegexAstNode::Kind::kByteSeq;
        if (!parse_utf8_atom(n.literal_bytes, err)) return false;
        out = add_ast(std::move(n));
        return true;
    }

    bool parse_escape_atom(uint32_t& out, std::string* err) {
        ++pos_; // skip '\'
        if (pos_ >= pat_.size()) {
            if (err) *err = "Trailing backslash in regex";
            return false;
        }
        const char e = pat_[pos_++];
        auto make_class = [&](ByteSet s, bool non_ascii) {
            RegexAstNode n;
            n.kind                 = RegexAstNode::Kind::kCharClass;
            n.ascii_set            = s;
            n.match_non_ascii_utf8 = non_ascii;
            out = add_ast(std::move(n));
        };
        auto make_lit = [&](char ch) {
            RegexAstNode n;
            n.kind = RegexAstNode::Kind::kByteSeq;
            n.literal_bytes.assign(1, ch);
            out = add_ast(std::move(n));
        };

        switch (e) {
            case 'd': { ByteSet s; add_digit_class(s); make_class(s, false); return true; }
            case 'D': { ByteSet s; add_digit_class(s); make_class(ascii_complement(s), true); return true; }
            case 'w': { ByteSet s; add_word_class(s);  make_class(s, false); return true; }
            case 'W': { ByteSet s; add_word_class(s);  make_class(ascii_complement(s), true); return true; }
            case 's': { ByteSet s; add_space_class(s); make_class(s, false); return true; }
            case 'S': { ByteSet s; add_space_class(s); make_class(ascii_complement(s), true); return true; }
            case 'n': make_lit('\n'); return true;
            case 'r': make_lit('\r'); return true;
            case 't': make_lit('\t'); return true;
            case 'f': make_lit('\f'); return true;
            case 'v': make_lit('\v'); return true;
            case 'b': make_lit('\b'); return true;
            case 'x': {
                uint8_t b = 0;
                if (!decode_hex2(pat_, pos_, b)) {
                    if (err) *err = "Invalid \\xHH hex escape in regex";
                    return false;
                }
                pos_ += 2;
                make_lit(static_cast<char>(b));
                return true;
            }
            default:
                make_lit(e);
                return true;
        }
    }

    bool parse_class_item(uint8_t& out_ascii,
                          bool& is_single_ascii,
                          ByteSet& out_set,
                          bool& out_non_ascii_all,
                          std::string& out_utf8,
                          std::string* err)
    {
        is_single_ascii   = false;
        out_non_ascii_all = false;
        out_utf8.clear();
        if (pos_ >= pat_.size()) {
            if (err) *err = "Unclosed '[' character class in regex";
            return false;
        }
        if (pat_[pos_] == '\\') {
            ++pos_;
            if (pos_ >= pat_.size()) {
                if (err) *err = "Unterminated escape in regex character class";
                return false;
            }
            const char e = pat_[pos_++];
            switch (e) {
                case 'd': add_digit_class(out_set); return true;
                case 'D': out_set |= ascii_complement([](){ ByteSet s; add_digit_class(s); return s; }()); out_non_ascii_all = true; return true;
                case 'w': add_word_class(out_set); return true;
                case 'W': out_set |= ascii_complement([](){ ByteSet s; add_word_class(s); return s; }()); out_non_ascii_all = true; return true;
                case 's': add_space_class(out_set); return true;
                case 'S': out_set |= ascii_complement([](){ ByteSet s; add_space_class(s); return s; }()); out_non_ascii_all = true; return true;
                case 'n': out_ascii = '\n'; is_single_ascii = true; return true;
                case 'r': out_ascii = '\r'; is_single_ascii = true; return true;
                case 't': out_ascii = '\t'; is_single_ascii = true; return true;
                case 'f': out_ascii = '\f'; is_single_ascii = true; return true;
                case 'v': out_ascii = '\v'; is_single_ascii = true; return true;
                case 'b': out_ascii = '\b'; is_single_ascii = true; return true;
                case 'x': {
                    uint8_t b = 0;
                    if (!decode_hex2(pat_, pos_, b)) {
                        if (err) *err = "Invalid \\xHH escape in regex character class";
                        return false;
                    }
                    pos_ += 2;
                    out_ascii = b;
                    is_single_ascii = (b < 0x80u);
                    if (!is_single_ascii) out_set.set(b);
                    return true;
                }
                default:
                    out_ascii = static_cast<uint8_t>(e);
                    is_single_ascii = (out_ascii < 0x80u);
                    if (!is_single_ascii) out_set.set(out_ascii);
                    return true;
            }
        }
        const unsigned char b0 = static_cast<unsigned char>(pat_[pos_]);
        if (b0 < 0x80u) {
            ++pos_;
            out_ascii = b0;
            is_single_ascii = true;
            return true;
        }
        return parse_utf8_atom(out_utf8, err);
    }

    bool parse_char_class(uint32_t& out, std::string* err) {
        ++pos_; // skip '['
        if (pos_ >= pat_.size()) {
            if (err) *err = "Unclosed '[' character class in regex";
            return false;
        }
        bool neg = false;
        if (pat_[pos_] == '^') {
            neg = true;
            ++pos_;
        }
        ByteSet ascii_set;
        bool non_ascii_in_set = false;
        std::vector<std::string> extra_utf8;
        bool first = true;
        while (pos_ < pat_.size()) {
            if (pat_[pos_] == ']' && !first) {
                ++pos_;
                RegexAstNode n;
                n.kind    = RegexAstNode::Kind::kCharClass;
                n.negated = neg;
                if (neg) {
                    n.ascii_set            = ascii_complement(ascii_set);
                    n.match_non_ascii_utf8 = !non_ascii_in_set;
                } else {
                    n.ascii_set            = ascii_set;
                    n.match_non_ascii_utf8 = non_ascii_in_set;
                    n.extra_utf8_chars     = std::move(extra_utf8);
                }
                out = add_ast(std::move(n));
                return true;
            }
            first = false;
            uint8_t lo = 0;
            bool lo_is_ascii = false;
            bool item_non_ascii = false;
            std::string lo_utf8;
            if (!parse_class_item(lo, lo_is_ascii, ascii_set, item_non_ascii, lo_utf8, err)) return false;
            if (item_non_ascii) non_ascii_in_set = true;

            if (lo_is_ascii && pos_ + 1 < pat_.size() && pat_[pos_] == '-' && pat_[pos_ + 1] != ']') {
                ++pos_; // skip '-'
                uint8_t hi = 0;
                bool hi_is_ascii = false;
                bool hi_non_ascii = false;
                std::string hi_utf8;
                ByteSet dummy;
                if (!parse_class_item(hi, hi_is_ascii, dummy, hi_non_ascii, hi_utf8, err)) return false;
                if (!hi_is_ascii || lo > hi) {
                    if (err) *err = "Invalid character range in regex [...]";
                    return false;
                }
                ascii_set.set_range(lo, hi);
            } else if (lo_is_ascii) {
                ascii_set.set(lo);
            } else if (!lo_utf8.empty()) {
                extra_utf8.push_back(std::move(lo_utf8));
            }
        }
        if (err) *err = "Unclosed '[' character class in regex";
        return false;
    }

    static bool alloc_state(RegexNfa& nfa, size_t cap, int32_t& out_id, std::string* err) {
        if (nfa.states.size() >= cap) {
            if (err) *err = "Regex NFA state limit exceeded (max 65536)";
            return false;
        }
        out_id = static_cast<int32_t>(nfa.states.size());
        nfa.states.emplace_back();
        return true;
    }

    static bool emit_byte_set(RegexNfa& nfa, size_t cap, const ByteSet& bs, Frag& out, std::string* err) {
        int32_t s = -1, a = -1;
        if (!alloc_state(nfa, cap, s, err) || !alloc_state(nfa, cap, a, err)) return false;
        nfa.states[static_cast<size_t>(s)].has_byte = true;
        nfa.states[static_cast<size_t>(s)].bytes    = bs;
        nfa.states[static_cast<size_t>(s)].target   = a;
        out = {s, a};
        return true;
    }

    static bool emit_byte_seq(RegexNfa& nfa, size_t cap, std::string_view seq, Frag& out, std::string* err) {
        if (seq.empty()) {
            int32_t s = -1;
            if (!alloc_state(nfa, cap, s, err)) return false;
            out = {s, s};
            return true;
        }
        int32_t first = -1, cur = -1;
        if (!alloc_state(nfa, cap, first, err)) return false;
        cur = first;
        for (unsigned char b : seq) {
            int32_t nxt = -1;
            if (!alloc_state(nfa, cap, nxt, err)) return false;
            nfa.states[static_cast<size_t>(cur)].has_byte = true;
            nfa.states[static_cast<size_t>(cur)].bytes.set(b);
            nfa.states[static_cast<size_t>(cur)].target   = nxt;
            cur = nxt;
        }
        out = {first, cur};
        return true;
    }

    // Emit NFA accepting any valid 2-, 3-, or 4-byte RFC 3629 UTF-8 codepoint.
    static bool emit_non_ascii_utf8(RegexNfa& nfa, size_t cap, Frag& out, std::string* err) {
        int32_t s = -1, a = -1, c1 = -1, c2 = -1, e0 = -1, ed = -1, f0 = -1, f13 = -1, f4 = -1;
        if (!alloc_state(nfa, cap, s, err)   || !alloc_state(nfa, cap, a, err)  ||
            !alloc_state(nfa, cap, c1, err)  || !alloc_state(nfa, cap, c2, err) ||
            !alloc_state(nfa, cap, e0, err)  || !alloc_state(nfa, cap, ed, err) ||
            !alloc_state(nfa, cap, f0, err)  || !alloc_state(nfa, cap, f13, err)||
            !alloc_state(nfa, cap, f4, err)) {
            return false;
        }
        ByteSet cont;
        cont.set_range(0x80u, 0xBFu);
        nfa.states[static_cast<size_t>(c1)].has_byte = true;
        nfa.states[static_cast<size_t>(c1)].bytes    = cont;
        nfa.states[static_cast<size_t>(c1)].target   = a;

        nfa.states[static_cast<size_t>(c2)].has_byte = true;
        nfa.states[static_cast<size_t>(c2)].bytes    = cont;
        nfa.states[static_cast<size_t>(c2)].target   = c1;

        nfa.states[static_cast<size_t>(e0)].has_byte = true;
        nfa.states[static_cast<size_t>(e0)].bytes.set_range(0xA0u, 0xBFu);
        nfa.states[static_cast<size_t>(e0)].target   = c1;

        nfa.states[static_cast<size_t>(ed)].has_byte = true;
        nfa.states[static_cast<size_t>(ed)].bytes.set_range(0x80u, 0x9Fu);
        nfa.states[static_cast<size_t>(ed)].target   = c1;

        nfa.states[static_cast<size_t>(f0)].has_byte = true;
        nfa.states[static_cast<size_t>(f0)].bytes.set_range(0x90u, 0xBFu);
        nfa.states[static_cast<size_t>(f0)].target   = c2;

        nfa.states[static_cast<size_t>(f13)].has_byte = true;
        nfa.states[static_cast<size_t>(f13)].bytes    = cont;
        nfa.states[static_cast<size_t>(f13)].target   = c2;

        nfa.states[static_cast<size_t>(f4)].has_byte = true;
        nfa.states[static_cast<size_t>(f4)].bytes.set_range(0x80u, 0x8Fu);
        nfa.states[static_cast<size_t>(f4)].target   = c2;

        // 7 lead-byte branches from s -> {c1, c2, e0, ed, f0, f13, f4}
        struct LeadBranch { uint8_t lo1, hi1, lo2, hi2; int32_t dst; };
        const LeadBranch branches[7] = {
            {0xC2u, 0xDFu, 1u, 0u, c1},
            {0xE1u, 0xECu, 0xEEu, 0xEFu, c2},
            {0xE0u, 0xE0u, 1u, 0u, e0},
            {0xEDu, 0xEDu, 1u, 0u, ed},
            {0xF0u, 0xF0u, 1u, 0u, f0},
            {0xF1u, 0xF3u, 1u, 0u, f13},
            {0xF4u, 0xF4u, 1u, 0u, f4},
        };
        int32_t prev = s;
        for (int i = 0; i < 7; ++i) {
            int32_t br = -1;
            if (!alloc_state(nfa, cap, br, err)) return false;
            nfa.states[static_cast<size_t>(br)].has_byte = true;
            nfa.states[static_cast<size_t>(br)].bytes.set_range(branches[i].lo1, branches[i].hi1);
            if (branches[i].lo2 <= branches[i].hi2) {
                nfa.states[static_cast<size_t>(br)].bytes.set_range(branches[i].lo2, branches[i].hi2);
            }
            nfa.states[static_cast<size_t>(br)].target = branches[i].dst;

            if (i == 6) {
                nfa.states[static_cast<size_t>(prev)].eps1 = br;
            } else {
                int32_t chain = -1;
                if (!alloc_state(nfa, cap, chain, err)) return false;
                nfa.states[static_cast<size_t>(prev)].eps0 = br;
                nfa.states[static_cast<size_t>(prev)].eps1 = chain;
                prev = chain;
            }
        }
        out = {s, a};
        return true;
    }

    static bool emit_alt_frags(RegexNfa& nfa, size_t cap, const std::vector<Frag>& frags, Frag& out, std::string* err) {
        if (frags.empty()) {
            // Unmatchable empty class -> dead state pair
            int32_t s = -1, a = -1;
            if (!alloc_state(nfa, cap, s, err) || !alloc_state(nfa, cap, a, err)) return false;
            out = {s, a};
            return true;
        }
        if (frags.size() == 1) {
            out = frags[0];
            return true;
        }
        int32_t start = -1, accept = -1;
        if (!alloc_state(nfa, cap, start, err) || !alloc_state(nfa, cap, accept, err)) return false;
        int32_t cur = start;
        for (size_t i = 0; i < frags.size(); ++i) {
            nfa.states[static_cast<size_t>(frags[i].accept)].eps0 = accept;
            if (i + 1 == frags.size()) {
                nfa.states[static_cast<size_t>(cur)].eps1 = frags[i].start;
            } else if (i + 2 == frags.size()) {
                nfa.states[static_cast<size_t>(cur)].eps0 = frags[i].start;
            } else {
                int32_t nxt = -1;
                if (!alloc_state(nfa, cap, nxt, err)) return false;
                nfa.states[static_cast<size_t>(cur)].eps0 = frags[i].start;
                nfa.states[static_cast<size_t>(cur)].eps1 = nxt;
                cur = nxt;
            }
        }
        out = {start, accept};
        return true;
    }

    bool emit_json_escaped_byte(RegexNfa& nfa, size_t cap, uint8_t b, Frag& out, std::string* err) const {
        if (b == '"')  return emit_byte_seq(nfa, cap, "\\\"", out, err);
        if (b == '\\') return emit_byte_seq(nfa, cap, "\\\\", out, err);
        if (b == '\n') return emit_byte_seq(nfa, cap, "\\n",  out, err);
        if (b == '\r') return emit_byte_seq(nfa, cap, "\\r",  out, err);
        if (b == '\t') return emit_byte_seq(nfa, cap, "\\t",  out, err);
        if (b == '\b') return emit_byte_seq(nfa, cap, "\\b",  out, err);
        if (b == '\f') return emit_byte_seq(nfa, cap, "\\f",  out, err);
        if (b < 0x20u) {
            char buf[8];
            std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(b));
            return emit_byte_seq(nfa, cap, buf, out, err);
        }
        ByteSet bs;
        bs.set(b);
        return emit_byte_set(nfa, cap, bs, out, err);
    }

    bool emit_ast(uint32_t id, RegexNfa& nfa, size_t cap, Frag& out, std::string* err) const {
        const RegexAstNode& node = ast_[id];
        switch (node.kind) {
            case RegexAstNode::Kind::kEmpty: {
                int32_t s = -1;
                if (!alloc_state(nfa, cap, s, err)) return false;
                out = {s, s};
                return true;
            }
            case RegexAstNode::Kind::kByteSeq: {
                if (json_mode_ && node.literal_bytes.size() == 1) {
                    return emit_json_escaped_byte(nfa, cap,
                        static_cast<unsigned char>(node.literal_bytes[0]), out, err);
                }
                return emit_byte_seq(nfa, cap, node.literal_bytes, out, err);
            }
            case RegexAstNode::Kind::kCharClass: {
                std::vector<Frag> parts;
                if (json_mode_) {
                    ByteSet direct = node.ascii_set;
                    for (uint8_t b = 0; b < 0x20u; ++b) direct.reset(b);
                    direct.reset('"');
                    direct.reset('\\');
                    if (direct.any()) {
                        Frag f;
                        if (!emit_byte_set(nfa, cap, direct, f, err)) return false;
                        parts.push_back(f);
                    }
                    static constexpr uint8_t kEscChars[] = {'"', '\\', '\n', '\r', '\t', '\b', '\f'};
                    for (uint8_t ec : kEscChars) {
                        if (node.ascii_set.test(ec)) {
                            Frag f;
                            if (!emit_json_escaped_byte(nfa, cap, ec, f, err)) return false;
                            parts.push_back(f);
                        }
                    }
                } else {
                    if (node.ascii_set.any()) {
                        Frag f;
                        if (!emit_byte_set(nfa, cap, node.ascii_set, f, err)) return false;
                        parts.push_back(f);
                    }
                }
                if (node.match_non_ascii_utf8) {
                    Frag f;
                    if (!emit_non_ascii_utf8(nfa, cap, f, err)) return false;
                    parts.push_back(f);
                }
                for (const std::string& u : node.extra_utf8_chars) {
                    Frag f;
                    if (!emit_byte_seq(nfa, cap, u, f, err)) return false;
                    parts.push_back(f);
                }
                return emit_alt_frags(nfa, cap, parts, out, err);
            }
            case RegexAstNode::Kind::kConcat: {
                Frag acc{-1, -1};
                for (size_t i = 0; i < node.children.size(); ++i) {
                    Frag sub;
                    if (!emit_ast(node.children[i], nfa, cap, sub, err)) return false;
                    if (i == 0) {
                        acc = sub;
                    } else {
                        nfa.states[static_cast<size_t>(acc.accept)].eps0 = sub.start;
                        acc.accept = sub.accept;
                    }
                }
                out = acc;
                return true;
            }
            case RegexAstNode::Kind::kAlt: {
                std::vector<Frag> branches;
                branches.reserve(node.children.size());
                for (uint32_t cid : node.children) {
                    Frag sub;
                    if (!emit_ast(cid, nfa, cap, sub, err)) return false;
                    branches.push_back(sub);
                }
                return emit_alt_frags(nfa, cap, branches, out, err);
            }
            case RegexAstNode::Kind::kRepeat: {
                const uint32_t child = node.children[0];
                const uint32_t lo    = node.min_rep;
                const uint32_t hi    = node.max_rep;

                int32_t cur_start = -1, cur_end = -1;
                if (!alloc_state(nfa, cap, cur_start, err)) return false;
                cur_end = cur_start;

                // Mandatory `lo` copies
                for (uint32_t i = 0; i < lo; ++i) {
                    Frag sub;
                    if (!emit_ast(child, nfa, cap, sub, err)) return false;
                    nfa.states[static_cast<size_t>(cur_end)].eps0 = sub.start;
                    cur_end = sub.accept;
                }

                if (hi == kUnbounded) {
                    // Append child*
                    Frag sub;
                    if (!emit_ast(child, nfa, cap, sub, err)) return false;
                    int32_t split = -1, done = -1;
                    if (!alloc_state(nfa, cap, split, err) || !alloc_state(nfa, cap, done, err)) return false;
                    nfa.states[static_cast<size_t>(cur_end)].eps0    = split;
                    nfa.states[static_cast<size_t>(split)].eps0      = sub.start;
                    nfa.states[static_cast<size_t>(split)].eps1      = done;
                    nfa.states[static_cast<size_t>(sub.accept)].eps0 = split;
                    cur_end = done;
                } else {
                    // Optional (hi - lo) copies
                    for (uint32_t i = lo; i < hi; ++i) {
                        Frag sub;
                        if (!emit_ast(child, nfa, cap, sub, err)) return false;
                        int32_t split = -1, join = -1;
                        if (!alloc_state(nfa, cap, split, err) || !alloc_state(nfa, cap, join, err)) return false;
                        nfa.states[static_cast<size_t>(cur_end)].eps0    = split;
                        nfa.states[static_cast<size_t>(split)].eps0      = sub.start;
                        nfa.states[static_cast<size_t>(split)].eps1      = join;
                        nfa.states[static_cast<size_t>(sub.accept)].eps0 = join;
                        cur_end = join;
                    }
                }
                out = {cur_start, cur_end};
                return true;
            }
        }
        return false;
    }

    static bool determinize_nfa(const RegexNfa& nfa, size_t max_states, ByteDfa& out, std::string* err) {
        const size_t n = nfa.states.size();
        if (n == 0 || nfa.start < 0 || nfa.accept < 0) {
            if (err) *err = "Empty NFA";
            return false;
        }

        // 1. Partition bytes 0..255 into exact equivalence classes
        std::vector<ByteSet> classes(1);
        classes[0].set_range(0, 255);
        for (const auto& st : nfa.states) {
            if (!st.has_byte) continue;
            const ByteSet& bs = st.bytes;
            const size_t cur_sz = classes.size();
            for (size_t c = 0; c < cur_sz; ++c) {
                ByteSet inter = classes[c] & bs;
                if (!inter.any()) continue;
                ByteSet diff = classes[c] & (~bs);
                if (!diff.any()) continue;
                classes[c] = inter;
                classes.push_back(diff);
            }
            if (classes.size() == 256) break;
        }

        const uint16_t num_classes = static_cast<uint16_t>(classes.size());
        std::array<uint8_t, 256> b2c{};
        std::vector<uint8_t> cls_rep(num_classes, 0);
        for (uint16_t c = 0; c < num_classes; ++c) {
            const int rep = classes[c].first_bit();
            cls_rep[c] = static_cast<uint8_t>(rep >= 0 ? rep : 0);
            for (int b = 0; b < 256; ++b) {
                if (classes[c].test(static_cast<uint8_t>(b))) {
                    b2c[static_cast<size_t>(b)] = static_cast<uint8_t>(c);
                }
            }
        }

        // 2. Subset construction with NFA-state bitset hashing
        const size_t nwords = (n + 63) / 64;
        struct BitVec {
            std::vector<uint64_t> w;
            uint64_t h = 0;
            bool operator==(const BitVec& o) const noexcept { return h == o.h && w == o.w; }
        };
        struct BitVecHash {
            size_t operator()(const BitVec& b) const noexcept { return static_cast<size_t>(b.h); }
        };

        auto compute_hash = [](BitVec& bv) {
            uint64_t h = 0x243F6A8885A308D3ULL;
            for (uint64_t x : bv.w) h = mix64(h ^ x);
            bv.h = h;
        };

        std::vector<int32_t> work;
        work.reserve(64);
        auto eps_closure = [&](BitVec& bv) {
            work.clear();
            for (size_t wi = 0; wi < nwords; ++wi) {
                uint64_t m = bv.w[wi];
                while (m != 0ULL) {
                    const int bit = std::countr_zero(m);
                    work.push_back(static_cast<int32_t>((wi << 6) + static_cast<size_t>(bit)));
                    m &= (m - 1ULL);
                }
            }
            while (!work.empty()) {
                const int32_t u = work.back();
                work.pop_back();
                const auto& st = nfa.states[static_cast<size_t>(u)];
                if (st.eps0 >= 0) {
                    const size_t idx = static_cast<size_t>(st.eps0);
                    if (((bv.w[idx >> 6] >> (idx & 63)) & 1ULL) == 0ULL) {
                        bv.w[idx >> 6] |= (1ULL << (idx & 63));
                        work.push_back(st.eps0);
                    }
                }
                if (st.eps1 >= 0) {
                    const size_t idx = static_cast<size_t>(st.eps1);
                    if (((bv.w[idx >> 6] >> (idx & 63)) & 1ULL) == 0ULL) {
                        bv.w[idx >> 6] |= (1ULL << (idx & 63));
                        work.push_back(st.eps1);
                    }
                }
            }
            compute_hash(bv);
        };

        // Pre-index byte-transition NFA states per class for fast transitions
        std::vector<std::vector<int32_t>> byte_states_for_cls(num_classes);
        for (size_t u = 0; u < n; ++u) {
            if (!nfa.states[u].has_byte) continue;
            for (uint16_t c = 0; c < num_classes; ++c) {
                if (nfa.states[u].bytes.test(cls_rep[c])) {
                    byte_states_for_cls[c].push_back(static_cast<int32_t>(u));
                }
            }
        }

        const size_t hard_cap = std::min<size_t>(max_states, static_cast<size_t>(kDeadState));
        std::unordered_map<BitVec, uint16_t, BitVecHash> state_map;
        std::vector<BitVec> dfa_sets;
        std::vector<uint16_t> raw_trans;
        std::vector<uint8_t> raw_accept;

        BitVec init;
        init.w.assign(nwords, 0ULL);
        init.w[static_cast<size_t>(nfa.start) >> 6] |= (1ULL << (static_cast<size_t>(nfa.start) & 63));
        eps_closure(init);

        state_map.emplace(init, static_cast<uint16_t>(0));
        dfa_sets.push_back(std::move(init));
        raw_accept.push_back(
            ((dfa_sets[0].w[static_cast<size_t>(nfa.accept) >> 6] >> (static_cast<size_t>(nfa.accept) & 63)) & 1ULL)
                ? 1 : 0);
        raw_trans.resize(num_classes, kDeadState);

        BitVec nxt;
        for (size_t s = 0; s < dfa_sets.size(); ++s) {
            // Collect active byte-emitting NFA states in dfa_sets[s]
            std::vector<int32_t> active_byte_states;
            for (size_t wi = 0; wi < nwords; ++wi) {
                uint64_t m = dfa_sets[s].w[wi];
                while (m != 0ULL) {
                    const size_t u = (wi << 6) + static_cast<size_t>(std::countr_zero(m));
                    if (nfa.states[u].has_byte) active_byte_states.push_back(static_cast<int32_t>(u));
                    m &= (m - 1ULL);
                }
            }
            if (active_byte_states.empty()) continue;

            for (uint16_t c = 0; c < num_classes; ++c) {
                const uint8_t rep = cls_rep[c];
                bool any = false;
                nxt.w.assign(nwords, 0ULL);
                for (int32_t u : active_byte_states) {
                    const auto& st = nfa.states[static_cast<size_t>(u)];
                    if (st.bytes.test(rep)) {
                        const size_t dst = static_cast<size_t>(st.target);
                        nxt.w[dst >> 6] |= (1ULL << (dst & 63));
                        any = true;
                    }
                }
                if (!any) continue;
                eps_closure(nxt);
                auto it = state_map.find(nxt);
                uint16_t dst_id = kDeadState;
                if (it != state_map.end()) {
                    dst_id = it->second;
                } else {
                    if (dfa_sets.size() >= hard_cap) {
                        if (err) *err = "Regex/grammar DFA state limit exceeded (max 65536)";
                        return false;
                    }
                    dst_id = static_cast<uint16_t>(dfa_sets.size());
                    const uint8_t acc =
                        ((nxt.w[static_cast<size_t>(nfa.accept) >> 6] >> (static_cast<size_t>(nfa.accept) & 63)) & 1ULL)
                            ? 1 : 0;
                    state_map.emplace(nxt, dst_id);
                    dfa_sets.push_back(nxt);
                    raw_accept.push_back(acc);
                    raw_trans.resize(dfa_sets.size() * num_classes, kDeadState);
                }
                raw_trans[s * num_classes + c] = dst_id;
            }
        }

        // 3. Dead-state pruning (co-accessibility reverse BFS from accepting states)
        const size_t raw_n = dfa_sets.size();
        std::vector<std::vector<uint16_t>> rev(raw_n);
        for (size_t s = 0; s < raw_n; ++s) {
            for (uint16_t c = 0; c < num_classes; ++c) {
                const uint16_t dst = raw_trans[s * num_classes + c];
                if (dst != kDeadState) rev[dst].push_back(static_cast<uint16_t>(s));
            }
        }
        std::vector<uint8_t> live(raw_n, 0);
        std::vector<uint16_t> q;
        for (size_t s = 0; s < raw_n; ++s) {
            if (raw_accept[s]) {
                live[s] = 1;
                q.push_back(static_cast<uint16_t>(s));
            }
        }
        for (size_t qi = 0; qi < q.size(); ++qi) {
            for (uint16_t src : rev[q[qi]]) {
                if (!live[src]) {
                    live[src] = 1;
                    q.push_back(src);
                }
            }
        }

        if (!live[0]) {
            if (err) *err = "Regex matches empty language (unsatisfiable)";
            return false;
        }

        std::vector<uint16_t> remap(raw_n, kDeadState);
        uint16_t live_cnt = 0;
        for (size_t s = 0; s < raw_n; ++s) {
            if (live[s]) remap[s] = live_cnt++;
        }

        out = ByteDfa{};
        out.byte_to_class = b2c;
        out.num_classes   = num_classes;
        out.num_states    = live_cnt;
        out.start_state   = remap[0];
        out.trans.assign(static_cast<size_t>(live_cnt) * num_classes, kDeadState);
        out.accepting.assign(live_cnt, 0);

        for (size_t s = 0; s < raw_n; ++s) {
            if (!live[s]) continue;
            const uint16_t ns = remap[s];
            out.accepting[ns] = raw_accept[s];
            for (uint16_t c = 0; c < num_classes; ++c) {
                const uint16_t dst = raw_trans[s * num_classes + c];
                if (dst != kDeadState && live[dst]) {
                    out.trans[static_cast<size_t>(ns) * num_classes + c] = remap[dst];
                }
            }
        }
        out.compute_metadata();
        return true;
    }
};

// ============================================================================
// Compiled Grammar Node IR
// ============================================================================
enum class NodeKind : uint8_t {
    kAny        = 0,
    kDfa        = 1,
    kJsonAny    = 2,
    kJsonString = 3,
    kJsonObject = 4,
    kJsonArray  = 5,
    kSequence   = 6,
    kUnion      = 7,
};

enum class AddlPropsMode : uint8_t {
    kNone   = 0,
    kAny    = 1,
    kSchema = 2,
};

struct KeyTrieNode {
    uint32_t   child_start   = 0;
    uint16_t   child_count   = 0;
    int16_t    terminal_prop = -1;
    uint8_t    byte          = 0;
    PropBitset subtree_mask{};
};

struct GrammarNode {
    NodeKind kind = NodeKind::kAny;

    // kDfa / kJsonString(pattern)
    int32_t dfa_id = -1;

    // kJsonString / kJsonArray bounds
    uint32_t min_count = 0;
    uint32_t max_count = UINT32_MAX;

    // kJsonArray
    uint32_t item_node = 0;

    // kJsonObject
    std::vector<uint32_t> prop_val_nodes;
    PropBitset            required_mask{};
    PropBitset            all_props_mask{};
    AddlPropsMode         addl_mode     = AddlPropsMode::kAny;
    uint32_t              addl_val_node = 0;
    uint32_t              kt_start      = 0; // offset into CompiledGrammar::Impl::key_trie
    uint32_t              kt_count      = 0;
    bool                  allow_ws      = true;

    // kSequence / kUnion
    std::vector<uint32_t> children;
    bool                  is_one_of = false;

    // Precomputed static reachability
    ByteSet first_bytes{};
    bool    can_be_empty = false;

    bool is_unrestricted_string() const noexcept {
        return kind == NodeKind::kJsonString &&
               min_count == 0 && max_count == UINT32_MAX && dfa_id < 0;
    }
};

// ============================================================================
// PDA Frame & Execution Thread
// ============================================================================
enum FramePhase : uint8_t {
    // Generic / kDfa / kAny / kJsonAny
    kPhaseStart = 0,
    // kJsonString
    kStrOpen = 0,
    kStrBody = 1,
    kStrEsc  = 2,
    kStrHex4 = 3,
    // kJsonArray
    kArrOpen         = 0,
    kArrFirstOrClose = 1,
    kArrAfterItem    = 2,
    kArrExpectItem   = 3,
    // kJsonObject
    kObjOpen         = 0,
    kObjFirstOrClose = 1,
    kObjKeyBody      = 2,
    kObjKeyEsc       = 3,
    kObjKeyHex4      = 4,
    kObjColon        = 5,
    kObjPreVal       = 6,
    kObjAfterVal     = 7,
    kObjExpectKey    = 8,
    // kUnion oneOf guard marker
    kOneOfGuard = 250,
};

struct Frame {
    uint32_t   node_id = 0;
    uint8_t    phase   = 0;
    uint8_t    utf8_st = 0; // UTF-8 state (0..7) or remaining hex digits (1..4)
    uint16_t   aux16   = 0; // DFA state, sequence next idx, key_trie local idx, prop_idx, or oneOf branch_idx
    uint32_t   count   = 0; // string codepoint count or array item count
    PropBitset seen{};      // seen properties bitmask (only used by kJsonObject)

    bool operator==(const Frame& o) const noexcept {
        return node_id == o.node_id &&
               phase   == o.phase   &&
               utf8_st == o.utf8_st &&
               aux16   == o.aux16   &&
               count   == o.count   &&
               seen    == o.seen;
    }

    uint64_t hash() const noexcept {
        uint64_t h = (static_cast<uint64_t>(node_id) << 32) |
                     (static_cast<uint64_t>(aux16) << 16) |
                     (static_cast<uint64_t>(phase) << 8) |
                     static_cast<uint64_t>(utf8_st);
        h = mix64(h ^ count);
        if (seen.any()) {
            h = mix64(h ^ seen.w[0]);
            h = mix64(h ^ seen.w[1]);
            h = mix64(h ^ seen.w[2]);
            h = mix64(h ^ seen.w[3]);
        }
        return h;
    }
};

struct FrameStack {
    static constexpr size_t kInlineCap = 8;

    std::array<Frame, kInlineCap> inl{};
    std::vector<Frame>            ext;
    uint32_t                      sz = 0;

    FrameStack() = default;

    FrameStack(const FrameStack& o) : ext(o.ext), sz(o.sz) {
        const size_t n = std::min<size_t>(sz, kInlineCap);
        for (size_t i = 0; i < n; ++i) inl[i] = o.inl[i];
    }

    FrameStack& operator=(const FrameStack& o) {
        if (this == &o) return *this;
        sz = o.sz;
        const size_t n = std::min<size_t>(sz, kInlineCap);
        for (size_t i = 0; i < n; ++i) inl[i] = o.inl[i];
        if (sz > kInlineCap) {
            ext = o.ext;
        } else if (!ext.empty()) {
            ext.clear();
        }
        return *this;
    }

    FrameStack(FrameStack&& o) noexcept : ext(std::move(o.ext)), sz(o.sz) {
        const size_t n = std::min<size_t>(sz, kInlineCap);
        for (size_t i = 0; i < n; ++i) inl[i] = o.inl[i];
        o.sz = 0;
    }

    FrameStack& operator=(FrameStack&& o) noexcept {
        if (this == &o) return *this;
        sz = o.sz;
        const size_t n = std::min<size_t>(sz, kInlineCap);
        for (size_t i = 0; i < n; ++i) inl[i] = o.inl[i];
        ext = std::move(o.ext);
        o.sz = 0;
        return *this;
    }

    bool   empty() const noexcept { return sz == 0; }
    size_t size()  const noexcept { return sz; }

    Frame& operator[](size_t i) noexcept {
        return (i < kInlineCap) ? inl[i] : ext[i - kInlineCap];
    }
    const Frame& operator[](size_t i) const noexcept {
        return (i < kInlineCap) ? inl[i] : ext[i - kInlineCap];
    }
    Frame& back() noexcept { return (*this)[sz - 1]; }
    const Frame& back() const noexcept { return (*this)[sz - 1]; }

    void push_back(const Frame& f) {
        if (sz < kInlineCap) {
            inl[sz++] = f;
        } else {
            ext.push_back(f);
            ++sz;
        }
    }

    void pop_back() noexcept {
        if (sz == 0) return;
        --sz;
        if (sz >= kInlineCap) ext.pop_back();
    }

    void clear() noexcept {
        sz = 0;
        ext.clear();
    }

    bool operator==(const FrameStack& o) const noexcept {
        if (sz != o.sz) return false;
        const size_t inl_n = std::min<size_t>(sz, kInlineCap);
        for (size_t i = 0; i < inl_n; ++i) {
            if (!(inl[i] == o.inl[i])) return false;
        }
        return ext == o.ext;
    }
};

struct Thread {
    FrameStack stack;

    bool operator==(const Thread& o) const noexcept { return stack == o.stack; }

    uint64_t hash() const noexcept {
        uint64_t h = 0x535942494C414752ULL ^ stack.size();
        for (size_t i = 0; i < stack.size(); ++i) h = mix64(h ^ stack[i].hash());
        return h;
    }
};

uint64_t hash_stack_prefix(const FrameStack& st, size_t len) noexcept {
    uint64_t h = 0xA5A5A5A55A5A5A5AULL ^ len;
    for (size_t i = 0; i < len; ++i) h = mix64(h ^ st[i].hash());
    return h;
}

} // namespace

// ============================================================================
// CompiledGrammar::Impl & GrammarMatcher::StateImpl Definitions
// ============================================================================
struct CompiledGrammar::Impl {
    GrammarSpec              spec;
    std::vector<GrammarNode> nodes;
    std::vector<ByteDfa>     dfas;
    std::vector<KeyTrieNode> key_trie;
    uint32_t                 root_node = 0;
    size_t                   total_states = 0;

    // Shared built-in JSON primitive nodes
    uint32_t node_json_any = UINT32_MAX;
    uint32_t node_json_obj = UINT32_MAX;
    uint32_t node_json_arr = UINT32_MAX;
    uint32_t node_json_str = UINT32_MAX;
    uint32_t node_null     = UINT32_MAX;
    uint32_t node_bool     = UINT32_MAX;
    uint32_t node_int      = UINT32_MAX;
    uint32_t node_num      = UINT32_MAX;

    bool reserve_states(size_t add, std::string* err) {
        if (total_states + add > kMaxStates) {
            if (err) *err = "Grammar state limit exceeded (max 65536)";
            return false;
        }
        total_states += add;
        return true;
    }

    size_t remaining_budget() const noexcept {
        return (total_states < kMaxStates) ? (kMaxStates - total_states) : 0ULL;
    }

    bool alloc_node(GrammarNode node, uint32_t& out_id, std::string* err) {
        if (!reserve_states(1, err)) return false;
        out_id = static_cast<uint32_t>(nodes.size());
        nodes.push_back(std::move(node));
        return true;
    }

    bool add_dfa(ByteDfa dfa, int32_t& out_id, std::string* err) {
        if (!reserve_states(dfa.num_states, err)) return false;
        out_id = static_cast<int32_t>(dfas.size());
        dfas.push_back(std::move(dfa));
        return true;
    }

    bool ensure_json_primitives(std::string* err) {
        if (node_json_any != UINT32_MAX) return true;

        // 1. null DFA
        {
            ByteDfa d;
            if (!build_literal_dfa("null", false, remaining_budget(), d, err)) return false;
            int32_t did = -1;
            if (!add_dfa(std::move(d), did, err)) return false;
            GrammarNode n;
            n.kind   = NodeKind::kDfa;
            n.dfa_id = did;
            if (!alloc_node(std::move(n), node_null, err)) return false;
        }
        // 2. bool DFA
        {
            ByteDfa d;
            if (!build_literal_union_dfa({"true", "false"}, false, remaining_budget(), d, err)) return false;
            int32_t did = -1;
            if (!add_dfa(std::move(d), did, err)) return false;
            GrammarNode n;
            n.kind   = NodeKind::kDfa;
            n.dfa_id = did;
            if (!alloc_node(std::move(n), node_bool, err)) return false;
        }
        // 3. integer DFA: -?(0|[1-9][0-9]*)
        {
            ByteDfa d;
            RegexCompiler rc("-?(0|[1-9][0-9]*)", false, remaining_budget());
            if (!rc.compile(d, err)) return false;
            int32_t did = -1;
            if (!add_dfa(std::move(d), did, err)) return false;
            GrammarNode n;
            n.kind   = NodeKind::kDfa;
            n.dfa_id = did;
            if (!alloc_node(std::move(n), node_int, err)) return false;
        }
        // 4. number DFA: -?(0|[1-9][0-9]*)(\.[0-9]+)?([eE][+-]?[0-9]+)?
        {
            ByteDfa d;
            RegexCompiler rc("-?(0|[1-9][0-9]*)(\\.[0-9]+)?([eE][+-]?[0-9]+)?", false, remaining_budget());
            if (!rc.compile(d, err)) return false;
            int32_t did = -1;
            if (!add_dfa(std::move(d), did, err)) return false;
            GrammarNode n;
            n.kind   = NodeKind::kDfa;
            n.dfa_id = did;
            if (!alloc_node(std::move(n), node_num, err)) return false;
        }
        // 5. Unrestricted JSON string
        {
            GrammarNode n;
            n.kind = NodeKind::kJsonString;
            if (!alloc_node(std::move(n), node_json_str, err)) return false;
        }
        // 6. kJsonAny placeholder (filled right after obj/arr exist)
        {
            GrammarNode n;
            n.kind = NodeKind::kJsonAny;
            if (!alloc_node(std::move(n), node_json_any, err)) return false;
        }
        // 7. Arbitrary RFC 8259 JSON object
        {
            GrammarNode n;
            n.kind          = NodeKind::kJsonObject;
            n.addl_mode     = AddlPropsMode::kAny;
            n.addl_val_node = node_json_any;
            n.allow_ws      = true;
            if (!alloc_node(std::move(n), node_json_obj, err)) return false;
        }
        // 8. Arbitrary RFC 8259 JSON array
        {
            GrammarNode n;
            n.kind      = NodeKind::kJsonArray;
            n.item_node = node_json_any;
            n.min_count = 0;
            n.max_count = UINT32_MAX;
            n.allow_ws  = true;
            if (!alloc_node(std::move(n), node_json_arr, err)) return false;
        }
        return true;
    }

    // Build compact property key trie for an object node's declared keys.
    bool build_object_key_trie(const std::vector<std::string>& escaped_keys,
                               uint32_t& out_kt_start,
                               uint32_t& out_kt_count,
                               std::string* err)
    {
        if (escaped_keys.empty()) {
            out_kt_start = 0;
            out_kt_count = 0;
            return true;
        }
        struct RawKt {
            std::vector<std::pair<uint8_t, uint32_t>> edges;
            int16_t    terminal_prop = -1;
            PropBitset subtree_mask{};
        };
        std::vector<RawKt> raw(1);

        for (size_t i = 0; i < escaped_keys.size(); ++i) {
            uint32_t cur = 0;
            raw[0].subtree_mask.set(static_cast<uint32_t>(i));
            for (unsigned char b : escaped_keys[i]) {
                uint32_t nxt = UINT32_MAX;
                for (const auto& kv : raw[cur].edges) {
                    if (kv.first == b) { nxt = kv.second; break; }
                }
                if (nxt == UINT32_MAX) {
                    if (raw.size() >= remaining_budget() || raw.size() >= 65534ULL) {
                        if (err) *err = "Grammar state limit exceeded building object key trie";
                        return false;
                    }
                    nxt = static_cast<uint32_t>(raw.size());
                    raw[cur].edges.emplace_back(b, nxt);
                    raw.emplace_back();
                }
                cur = nxt;
                raw[cur].subtree_mask.set(static_cast<uint32_t>(i));
            }
            raw[cur].terminal_prop = static_cast<int16_t>(i);
        }

        // Flatten into contiguous BFS-ordered children inside key_trie
        if (!reserve_states(raw.size(), err)) return false;
        out_kt_start = static_cast<uint32_t>(key_trie.size());
        out_kt_count = static_cast<uint32_t>(raw.size());
        key_trie.resize(key_trie.size() + raw.size());

        std::vector<uint32_t> raw_to_flat(raw.size(), UINT32_MAX);
        std::vector<uint32_t> bfs_order;
        bfs_order.reserve(raw.size());

        uint32_t next_flat = 1;
        raw_to_flat[0] = 0;
        bfs_order.push_back(0);
        key_trie[out_kt_start].terminal_prop = raw[0].terminal_prop;
        key_trie[out_kt_start].subtree_mask  = raw[0].subtree_mask;

        for (size_t qi = 0; qi < bfs_order.size(); ++qi) {
            const uint32_t ridx = bfs_order[qi];
            const uint32_t fidx = raw_to_flat[ridx];
            auto edges = raw[ridx].edges;
            std::sort(edges.begin(), edges.end(),
                      [](const auto& a, const auto& b) { return a.first < b.first; });

            key_trie[out_kt_start + fidx].child_start = next_flat;
            key_trie[out_kt_start + fidx].child_count = static_cast<uint16_t>(edges.size());
            for (const auto& kv : edges) {
                const uint32_t child_flat = next_flat++;
                raw_to_flat[kv.second] = child_flat;
                KeyTrieNode& dst = key_trie[out_kt_start + child_flat];
                dst.byte          = kv.first;
                dst.terminal_prop = raw[kv.second].terminal_prop;
                dst.subtree_mask  = raw[kv.second].subtree_mask;
                bfs_order.push_back(kv.second);
            }
        }
        return true;
    }

    void finalize_first_bytes() {
        const ByteSet ws = make_json_ws_set();
        const ByteSet val_first = make_json_value_first_set();

        for (auto& n : nodes) {
            n.first_bytes.clear();
            n.can_be_empty = false;
            switch (n.kind) {
                case NodeKind::kAny:
                    n.first_bytes.set_range(0, 255);
                    n.can_be_empty = true;
                    break;
                case NodeKind::kDfa:
                    if (n.dfa_id >= 0) {
                        const auto& d = dfas[static_cast<size_t>(n.dfa_id)];
                        if (d.start_state < d.num_states) {
                            n.first_bytes  = d.allowed_bytes[d.start_state];
                            n.can_be_empty = (d.accepting[d.start_state] != 0);
                        }
                    }
                    break;
                case NodeKind::kJsonAny:
                    n.first_bytes = val_first;
                    break;
                case NodeKind::kJsonString:
                    n.first_bytes.set('"');
                    break;
                case NodeKind::kJsonObject:
                    n.first_bytes.set('{');
                    break;
                case NodeKind::kJsonArray:
                    n.first_bytes.set('[');
                    break;
                case NodeKind::kSequence:
                case NodeKind::kUnion:
                    break;
            }
        }
        (void)ws;

        // Fixed-point propagation for kSequence and kUnion
        bool changed = true;
        for (size_t iter = 0; iter < nodes.size() + 2 && changed; ++iter) {
            changed = false;
            for (auto& n : nodes) {
                if (n.kind == NodeKind::kSequence) {
                    ByteSet fb;
                    bool empty = true;
                    for (uint32_t cid : n.children) {
                        fb |= nodes[cid].first_bytes;
                        if (!nodes[cid].can_be_empty) {
                            empty = false;
                            break;
                        }
                    }
                    if (!(fb == n.first_bytes) || empty != n.can_be_empty) {
                        n.first_bytes  = fb;
                        n.can_be_empty = empty;
                        changed = true;
                    }
                } else if (n.kind == NodeKind::kUnion) {
                    ByteSet fb;
                    bool empty = false;
                    for (uint32_t cid : n.children) {
                        fb |= nodes[cid].first_bytes;
                        if (nodes[cid].can_be_empty) empty = true;
                    }
                    if (!(fb == n.first_bytes) || empty != n.can_be_empty) {
                        n.first_bytes  = fb;
                        n.can_be_empty = empty;
                        changed = true;
                    }
                }
            }
        }
    }
};

struct GrammarMatcher::StateImpl {
    std::vector<Thread> threads;
    bool                eos_accepted = false;
    bool                stuck        = false;
};

// ============================================================================
// JSON Schema Compiler Helpers
// ============================================================================
namespace {

const json::JsonValue* resolve_json_pointer(const json::JsonValue& root, std::string_view ref) {
    if (ref.empty() || ref[0] != '#') return nullptr;
    if (ref.size() == 1) return &root;
    if (ref[1] != '/') return nullptr;

    const json::JsonValue* cur = &root;
    size_t i = 2;
    while (i <= ref.size()) {
        size_t slash = ref.find('/', i);
        if (slash == std::string_view::npos) slash = ref.size();
        std::string_view raw_tok = ref.substr(i, slash - i);
        std::string tok;
        tok.reserve(raw_tok.size());
        for (size_t j = 0; j < raw_tok.size(); ++j) {
            if (raw_tok[j] == '~' && j + 1 < raw_tok.size()) {
                if (raw_tok[j + 1] == '1') { tok.push_back('/'); ++j; continue; }
                if (raw_tok[j + 1] == '0') { tok.push_back('~'); ++j; continue; }
            }
            tok.push_back(raw_tok[j]);
        }
        if (cur->is_object()) {
            cur = cur->get(tok);
            if (!cur) return nullptr;
        } else if (cur->is_array()) {
            if (tok.empty()) return nullptr;
            char* ep = nullptr;
            unsigned long idx = std::strtoul(tok.c_str(), &ep, 10);
            if (ep != tok.c_str() + tok.size() || idx >= cur->aval.size()) return nullptr;
            cur = &cur->aval[idx];
        } else {
            return nullptr;
        }
        if (slash == ref.size()) break;
        i = slash + 1;
    }
    return cur;
}

bool read_nonneg_u32(const json::JsonValue& v, const char* field, uint32_t& out, std::string* err) {
    if (!v.is_int() || v.is_u64_overflow || v.ival < 0 || v.ival > static_cast<int64_t>(UINT32_MAX)) {
        if (err) *err = std::string("JSON schema '") + field + "' must be a non-negative 32-bit integer";
        return false;
    }
    out = static_cast<uint32_t>(v.ival);
    return true;
}

bool compile_const_value(CompiledGrammar::Impl& g,
                         const json::JsonValue& val,
                         int depth,
                         bool allow_ws,
                         uint32_t& out_node,
                         std::string* err)
{
    if (depth > kMaxSchemaDepth) {
        if (err) *err = "JSON schema recursion depth exceeded (max 32)";
        return false;
    }
    if (val.is_null() || val.is_bool() || val.is_number() || val.is_string()) {
        std::string lit;
        if (!format_json_primitive(val, lit)) {
            if (err) *err = "Invalid non-finite number in JSON schema const/enum";
            return false;
        }
        ByteDfa d;
        if (!build_literal_dfa(lit, false, g.remaining_budget(), d, err)) return false;
        int32_t did = -1;
        if (!g.add_dfa(std::move(d), did, err)) return false;
        GrammarNode n;
        n.kind   = NodeKind::kDfa;
        n.dfa_id = did;
        return g.alloc_node(std::move(n), out_node, err);
    }
    if (val.is_array()) {
        // Exact sequence: '[' ws elem0 ws ',' ws elem1 ... ws ']'
        std::vector<uint32_t> seq;
        auto push_lit = [&](std::string_view s) -> bool {
            ByteDfa d;
            if (!build_literal_dfa(s, false, g.remaining_budget(), d, err)) return false;
            int32_t did = -1;
            if (!g.add_dfa(std::move(d), did, err)) return false;
            GrammarNode ln;
            ln.kind   = NodeKind::kDfa;
            ln.dfa_id = did;
            uint32_t lid = 0;
            if (!g.alloc_node(std::move(ln), lid, err)) return false;
            seq.push_back(lid);
            return true;
        };
        auto push_opt_ws = [&]() -> bool {
            if (!allow_ws) return true;
            ByteDfa d;
            RegexCompiler rc("[ \\t\\r\\n]*", false, g.remaining_budget());
            if (!rc.compile(d, err)) return false;
            int32_t did = -1;
            if (!g.add_dfa(std::move(d), did, err)) return false;
            GrammarNode wn;
            wn.kind   = NodeKind::kDfa;
            wn.dfa_id = did;
            uint32_t wid = 0;
            if (!g.alloc_node(std::move(wn), wid, err)) return false;
            seq.push_back(wid);
            return true;
        };

        if (!push_lit("[")) return false;
        if (!push_opt_ws()) return false;
        for (size_t i = 0; i < val.aval.size(); ++i) {
            if (i > 0) {
                if (!push_opt_ws() || !push_lit(",") || !push_opt_ws()) return false;
            }
            uint32_t elem_id = 0;
            if (!compile_const_value(g, val.aval[i], depth + 1, allow_ws, elem_id, err)) return false;
            seq.push_back(elem_id);
        }
        if (!push_opt_ws() || !push_lit("]")) return false;

        GrammarNode sn;
        sn.kind     = NodeKind::kSequence;
        sn.children = std::move(seq);
        return g.alloc_node(std::move(sn), out_node, err);
    }
    if (val.is_object()) {
        if (val.okeys.size() > kMaxPropsPerObject) {
            if (err) *err = "JSON schema const object exceeds max properties (256)";
            return false;
        }
        GrammarNode obj;
        obj.kind      = NodeKind::kJsonObject;
        obj.addl_mode = AddlPropsMode::kNone;
        obj.allow_ws  = allow_ws;
        std::vector<std::string> esc_keys;
        esc_keys.reserve(val.okeys.size());
        for (size_t i = 0; i < val.okeys.size(); ++i) {
            const std::string& k = val.okeys[i];
            std::string ek;
            json_escape_body(k, ek);
            esc_keys.push_back(std::move(ek));
            uint32_t vid = 0;
            if (!compile_const_value(g, val.oval.at(k), depth + 1, allow_ws, vid, err)) return false;
            obj.prop_val_nodes.push_back(vid);
            obj.all_props_mask.set(static_cast<uint32_t>(i));
            obj.required_mask.set(static_cast<uint32_t>(i));
        }
        if (!g.build_object_key_trie(esc_keys, obj.kt_start, obj.kt_count, err)) return false;
        return g.alloc_node(std::move(obj), out_node, err);
    }
    if (err) *err = "Unsupported const value type";
    return false;
}

bool compile_schema_node(CompiledGrammar::Impl& g,
                         const json::JsonValue& root,
                         const json::JsonValue& schema,
                         int depth,
                         bool allow_ws,
                         std::string_view forced_type,
                         uint32_t& out_node,
                         std::string* err);

bool compile_schema_typed(CompiledGrammar::Impl& g,
                          const json::JsonValue& root,
                          const json::JsonValue& schema,
                          std::string_view type_name,
                          int depth,
                          bool allow_ws,
                          uint32_t& out_node,
                          std::string* err)
{
    if (type_name == "null")    { out_node = g.node_null; return true; }
    if (type_name == "boolean") { out_node = g.node_bool; return true; }
    if (type_name == "integer") { out_node = g.node_int;  return true; }
    if (type_name == "number")  { out_node = g.node_num;  return true; }

    if (type_name == "string") {
        uint32_t min_len = 0;
        uint32_t max_len = UINT32_MAX;
        if (const auto* jmin = schema.get("minLength")) {
            if (!read_nonneg_u32(*jmin, "minLength", min_len, err)) return false;
        }
        if (const auto* jmax = schema.get("maxLength")) {
            if (!read_nonneg_u32(*jmax, "maxLength", max_len, err)) return false;
        }
        if (min_len > max_len) {
            if (err) *err = "JSON schema string minLength > maxLength";
            return false;
        }
        int32_t pat_dfa = -1;
        if (const auto* jpat = schema.get("pattern")) {
            if (!jpat->is_string()) {
                if (err) *err = "JSON schema 'pattern' must be a string";
                return false;
            }
            ByteDfa d;
            RegexCompiler rc(jpat->sval, /*json_string_mode=*/true, g.remaining_budget());
            if (!rc.compile(d, err)) return false;
            if (!g.add_dfa(std::move(d), pat_dfa, err)) return false;
        }
        if (min_len == 0 && max_len == UINT32_MAX && pat_dfa < 0) {
            out_node = g.node_json_str;
            return true;
        }
        GrammarNode n;
        n.kind      = NodeKind::kJsonString;
        n.min_count = min_len;
        n.max_count = max_len;
        n.dfa_id    = pat_dfa;
        return g.alloc_node(std::move(n), out_node, err);
    }

    if (type_name == "array") {
        uint32_t min_items = 0;
        uint32_t max_items = UINT32_MAX;
        if (const auto* jmin = schema.get("minItems")) {
            if (!read_nonneg_u32(*jmin, "minItems", min_items, err)) return false;
        }
        if (const auto* jmax = schema.get("maxItems")) {
            if (!read_nonneg_u32(*jmax, "maxItems", max_items, err)) return false;
        }
        if (min_items > max_items) {
            if (err) *err = "JSON schema array minItems > maxItems";
            return false;
        }
        uint32_t item_node = g.node_json_any;
        if (const auto* jitems = schema.get("items")) {
            if (jitems->is_bool()) {
                if (!jitems->bval) {
                    if (min_items > 0) {
                        if (err) *err = "JSON schema array has items=false with minItems > 0";
                        return false;
                    }
                    max_items = 0;
                }
            } else {
                if (!compile_schema_node(g, root, *jitems, depth + 1, allow_ws, "", item_node, err)) {
                    return false;
                }
            }
        }
        GrammarNode n;
        n.kind      = NodeKind::kJsonArray;
        n.item_node = item_node;
        n.min_count = min_items;
        n.max_count = max_items;
        n.allow_ws  = allow_ws;
        return g.alloc_node(std::move(n), out_node, err);
    }

    if (type_name == "object") {
        AddlPropsMode addl_mode = AddlPropsMode::kAny;
        uint32_t addl_val_node  = g.node_json_any;
        if (const auto* jap = schema.get("additionalProperties")) {
            if (jap->is_bool()) {
                addl_mode = jap->bval ? AddlPropsMode::kAny : AddlPropsMode::kNone;
            } else if (jap->is_object()) {
                addl_mode = AddlPropsMode::kSchema;
                if (!compile_schema_node(g, root, *jap, depth + 1, allow_ws, "", addl_val_node, err)) {
                    return false;
                }
            } else {
                if (err) *err = "JSON schema 'additionalProperties' must be boolean or schema object";
                return false;
            }
        }

        std::vector<std::string> prop_names;
        std::vector<uint32_t>    prop_val_nodes;
        std::unordered_map<std::string, uint32_t> name_to_idx;

        if (const auto* jprops = schema.get("properties")) {
            if (!jprops->is_object()) {
                if (err) *err = "JSON schema 'properties' must be an object";
                return false;
            }
            if (jprops->okeys.size() > kMaxPropsPerObject) {
                if (err) *err = "JSON schema object exceeds max properties limit (256)";
                return false;
            }
            prop_names.reserve(jprops->okeys.size());
            prop_val_nodes.reserve(jprops->okeys.size());
            for (const std::string& k : jprops->okeys) {
                uint32_t vid = 0;
                if (!compile_schema_node(g, root, jprops->oval.at(k), depth + 1, allow_ws, "", vid, err)) {
                    return false;
                }
                const uint32_t idx = static_cast<uint32_t>(prop_names.size());
                name_to_idx[k] = idx;
                prop_names.push_back(k);
                prop_val_nodes.push_back(vid);
            }
        }

        PropBitset required_mask{};
        if (const auto* jreq = schema.get("required")) {
            if (!jreq->is_array()) {
                if (err) *err = "JSON schema 'required' must be an array of strings";
                return false;
            }
            for (const auto& item : jreq->aval) {
                if (!item.is_string()) {
                    if (err) *err = "JSON schema 'required' elements must be strings";
                    return false;
                }
                auto it = name_to_idx.find(item.sval);
                if (it != name_to_idx.end()) {
                    required_mask.set(it->second);
                } else {
                    if (addl_mode == AddlPropsMode::kNone) {
                        if (err) *err = "JSON schema required property '" + item.sval +
                                        "' is not in properties while additionalProperties=false";
                        return false;
                    }
                    if (prop_names.size() >= kMaxPropsPerObject) {
                        if (err) *err = "JSON schema object exceeds max properties limit (256)";
                        return false;
                    }
                    const uint32_t idx = static_cast<uint32_t>(prop_names.size());
                    name_to_idx[item.sval] = idx;
                    prop_names.push_back(item.sval);
                    prop_val_nodes.push_back(addl_val_node);
                    required_mask.set(idx);
                }
            }
        }

        std::vector<std::string> esc_keys;
        esc_keys.reserve(prop_names.size());
        PropBitset all_props_mask{};
        for (size_t i = 0; i < prop_names.size(); ++i) {
            std::string ek;
            json_escape_body(prop_names[i], ek);
            esc_keys.push_back(std::move(ek));
            all_props_mask.set(static_cast<uint32_t>(i));
        }

        GrammarNode obj;
        obj.kind           = NodeKind::kJsonObject;
        obj.prop_val_nodes = std::move(prop_val_nodes);
        obj.required_mask  = required_mask;
        obj.all_props_mask = all_props_mask;
        obj.addl_mode      = addl_mode;
        obj.addl_val_node  = addl_val_node;
        obj.allow_ws       = allow_ws;
        if (!g.build_object_key_trie(esc_keys, obj.kt_start, obj.kt_count, err)) return false;
        return g.alloc_node(std::move(obj), out_node, err);
    }

    if (err) *err = "Unsupported JSON schema type: '" + std::string(type_name) + "'";
    return false;
}

bool compile_schema_node(CompiledGrammar::Impl& g,
                         const json::JsonValue& root,
                         const json::JsonValue& schema,
                         int depth,
                         bool allow_ws,
                         std::string_view forced_type,
                         uint32_t& out_node,
                         std::string* err)
{
    if (depth > kMaxSchemaDepth) {
        if (err) *err = "JSON schema recursion depth exceeded (max 32)";
        return false;
    }
    if (schema.is_bool()) {
        if (schema.bval) {
            out_node = g.node_json_any;
            return true;
        }
        if (err) *err = "Boolean JSON schema 'false' is unsatisfiable";
        return false;
    }
    if (!schema.is_object()) {
        if (err) *err = "JSON schema must be a JSON object";
        return false;
    }

    // 1. Local $ref resolution
    if (const auto* jref = schema.get("$ref")) {
        if (!jref->is_string()) {
            if (err) *err = "JSON schema '$ref' must be a string";
            return false;
        }
        const json::JsonValue* target = resolve_json_pointer(root, jref->sval);
        if (!target) {
            if (err) *err = "Unresolved JSON schema '$ref': " + jref->sval;
            return false;
        }
        return compile_schema_node(g, root, *target, depth + 1, allow_ws, forced_type, out_node, err);
    }

    // 2. const
    if (const auto* jconst = schema.get("const")) {
        return compile_const_value(g, *jconst, depth + 1, allow_ws, out_node, err);
    }

    // 3. enum
    if (const auto* jenum = schema.get("enum")) {
        if (!jenum->is_array() || jenum->aval.empty()) {
            if (err) *err = "JSON schema 'enum' must be a non-empty array";
            return false;
        }
        bool all_prim = true;
        for (const auto& item : jenum->aval) {
            if (item.is_object() || item.is_array()) { all_prim = false; break; }
        }
        if (all_prim) {
            std::vector<std::string> lits;
            lits.reserve(jenum->aval.size());
            for (const auto& item : jenum->aval) {
                std::string s;
                if (!format_json_primitive(item, s)) {
                    if (err) *err = "Invalid enum primitive value";
                    return false;
                }
                lits.push_back(std::move(s));
            }
            ByteDfa d;
            if (!build_literal_union_dfa(lits, false, g.remaining_budget(), d, err)) return false;
            int32_t did = -1;
            if (!g.add_dfa(std::move(d), did, err)) return false;
            GrammarNode n;
            n.kind   = NodeKind::kDfa;
            n.dfa_id = did;
            return g.alloc_node(std::move(n), out_node, err);
        }
        std::vector<uint32_t> branches;
        branches.reserve(jenum->aval.size());
        for (const auto& item : jenum->aval) {
            uint32_t cid = 0;
            if (!compile_const_value(g, item, depth + 1, allow_ws, cid, err)) return false;
            branches.push_back(cid);
        }
        if (branches.size() == 1) {
            out_node = branches[0];
            return true;
        }
        GrammarNode u;
        u.kind      = NodeKind::kUnion;
        u.children  = std::move(branches);
        u.is_one_of = false;
        return g.alloc_node(std::move(u), out_node, err);
    }

    // 4. anyOf / oneOf
    const auto* jany = schema.get("anyOf");
    const auto* jone = schema.get("oneOf");
    if (jany || jone) {
        const json::JsonValue* jlist = jone ? jone : jany;
        const bool is_one_of         = (jone != nullptr);
        if (!jlist->is_array() || jlist->aval.empty()) {
            if (err) *err = std::string("JSON schema '") + (is_one_of ? "oneOf" : "anyOf") +
                            "' must be a non-empty array";
            return false;
        }
        std::vector<uint32_t> branches;
        branches.reserve(jlist->aval.size());
        for (const auto& sub : jlist->aval) {
            uint32_t cid = 0;
            if (!compile_schema_node(g, root, sub, depth + 1, allow_ws, "", cid, err)) return false;
            branches.push_back(cid);
        }
        if (branches.size() == 1) {
            out_node = branches[0];
            return true;
        }
        GrammarNode u;
        u.kind      = NodeKind::kUnion;
        u.children  = std::move(branches);
        u.is_one_of = is_one_of;
        return g.alloc_node(std::move(u), out_node, err);
    }

    // 5. Explicit forced_type (from type array expansion)
    if (!forced_type.empty()) {
        return compile_schema_typed(g, root, schema, forced_type, depth, allow_ws, out_node, err);
    }

    // 6. type keyword
    if (const auto* jtype = schema.get("type")) {
        if (jtype->is_string()) {
            return compile_schema_typed(g, root, schema, jtype->sval, depth, allow_ws, out_node, err);
        }
        if (jtype->is_array()) {
            if (jtype->aval.empty()) {
                if (err) *err = "JSON schema 'type' array must be non-empty";
                return false;
            }
            std::vector<uint32_t> branches;
            branches.reserve(jtype->aval.size());
            for (const auto& item : jtype->aval) {
                if (!item.is_string()) {
                    if (err) *err = "JSON schema 'type' array elements must be strings";
                    return false;
                }
                uint32_t cid = 0;
                if (!compile_schema_typed(g, root, schema, item.sval, depth + 1, allow_ws, cid, err)) {
                    return false;
                }
                branches.push_back(cid);
            }
            if (branches.size() == 1) {
                out_node = branches[0];
                return true;
            }
            GrammarNode u;
            u.kind      = NodeKind::kUnion;
            u.children  = std::move(branches);
            u.is_one_of = false;
            return g.alloc_node(std::move(u), out_node, err);
        }
        if (err) *err = "JSON schema 'type' must be a string or array of strings";
        return false;
    }

    // 7. Implicit type inference from structural keywords
    if (schema.get("properties") || schema.get("required") || schema.get("additionalProperties")) {
        return compile_schema_typed(g, root, schema, "object", depth, allow_ws, out_node, err);
    }
    if (schema.get("items") || schema.get("minItems") || schema.get("maxItems")) {
        return compile_schema_typed(g, root, schema, "array", depth, allow_ws, out_node, err);
    }
    if (schema.get("minLength") || schema.get("maxLength") || schema.get("pattern")) {
        return compile_schema_typed(g, root, schema, "string", depth, allow_ws, out_node, err);
    }

    // Empty / unconstrained schema `{}` matches any valid JSON value
    out_node = g.node_json_any;
    return true;
}

bool compile_args_schema_str(CompiledGrammar::Impl& g,
                             std::string_view schema_json,
                             bool allow_ws,
                             uint32_t& out_node,
                             std::string* err)
{
    if (schema_json.empty()) {
        // Default tool arguments: arbitrary JSON object `{...}`
        if (allow_ws) {
            out_node = g.node_json_obj;
            return true;
        }
        GrammarNode n;
        n.kind          = NodeKind::kJsonObject;
        n.addl_mode     = AddlPropsMode::kAny;
        n.addl_val_node = g.node_json_any;
        n.allow_ws      = false;
        return g.alloc_node(std::move(n), out_node, err);
    }
    if (schema_json.size() > kMaxInputBytes) {
        if (err) *err = "JSON schema exceeds maximum input size (256 KiB)";
        return false;
    }
    json::JsonValue root;
    std::string perr;
    if (!json::parse(schema_json.data(), schema_json.size(), root, &perr)) {
        if (err) *err = "Malformed JSON schema: " + perr;
        return false;
    }
    return compile_schema_node(g, root, root, 0, allow_ws, "", out_node, err);
}

bool make_lit_node(CompiledGrammar::Impl& g,
                   std::string_view lit,
                   bool allow_special,
                   uint32_t& out_node,
                   std::string* err)
{
    ByteDfa d;
    if (!build_literal_dfa(lit, allow_special, g.remaining_budget(), d, err)) return false;
    int32_t did = -1;
    if (!g.add_dfa(std::move(d), did, err)) return false;
    GrammarNode n;
    n.kind   = NodeKind::kDfa;
    n.dfa_id = did;
    return g.alloc_node(std::move(n), out_node, err);
}

// ============================================================================
// PDA Runtime Operations (Pure Functions Operating on CompiledGrammar::Impl)
// ============================================================================
struct OneOfExit {
    uint32_t oneof_node  = 0;
    uint64_t parent_hash = 0;
    uint16_t branch_idx  = 0;
};

struct StepCandidate {
    Thread                 thread;
    std::vector<OneOfExit> exits;
};

inline bool thread_can_continue_frame(const CompiledGrammar::Impl& g, const Frame& f) noexcept {
    const GrammarNode& n = g.nodes[f.node_id];
    switch (n.kind) {
        case NodeKind::kAny:
            return true;
        case NodeKind::kDfa: {
            const auto& d = g.dfas[static_cast<size_t>(n.dfa_id)];
            return f.aux16 < d.num_states && d.has_outgoing[f.aux16] != 0;
        }
        default:
            return true;
    }
}

inline bool frame_is_accepting(const CompiledGrammar::Impl& g, const Frame& f) noexcept {
    const GrammarNode& n = g.nodes[f.node_id];
    switch (n.kind) {
        case NodeKind::kAny:
            return true;
        case NodeKind::kDfa: {
            const auto& d = g.dfas[static_cast<size_t>(n.dfa_id)];
            return f.aux16 < d.num_states && d.accepting[f.aux16] != 0;
        }
        default:
            return false;
    }
}

inline Frame make_initial_frame(const CompiledGrammar::Impl& g, uint32_t node_id) noexcept {
    Frame f;
    f.node_id = node_id;
    f.phase   = kPhaseStart;
    const GrammarNode& n = g.nodes[node_id];
    if (n.kind == NodeKind::kDfa && n.dfa_id >= 0) {
        f.aux16 = g.dfas[static_cast<size_t>(n.dfa_id)].start_state;
    }
    return f;
}

// Expand kSequence, kUnion, and non-continuable accepting frames (stopping before crossing
// kOneOfGuard when record_exits is active, or recording exits cleanly).
void epsilon_close_candidates(const CompiledGrammar::Impl& g,
                              std::vector<StepCandidate>& work,
                              std::vector<StepCandidate>& out)
{
    out.clear();
    std::unordered_set<uint64_t> seen_hashes;
    std::vector<Thread> dedup_threads;

    while (!work.empty()) {
        StepCandidate cand = std::move(work.back());
        work.pop_back();

        if (cand.thread.stack.empty()) {
            out.push_back(std::move(cand));
            continue;
        }
        if (cand.thread.stack.size() > static_cast<size_t>(kMaxRuntimeDepth)) {
            continue;
        }

        Frame& top = cand.thread.stack.back();

        // Cross a kOneOfGuard when a child already popped back to it
        if (top.phase == kOneOfGuard) {
            const uint32_t nid = top.node_id;
            const uint16_t br  = top.aux16;
            cand.thread.stack.pop_back();
            const uint64_t ph = hash_stack_prefix(cand.thread.stack, cand.thread.stack.size());
            cand.exits.push_back(OneOfExit{nid, ph, br});
            work.push_back(std::move(cand));
            continue;
        }

        const GrammarNode& n = g.nodes[top.node_id];
        if (n.kind == NodeKind::kSequence) {
            if (top.aux16 < n.children.size()) {
                const uint32_t child_id = n.children[top.aux16];
                ++top.aux16;
                if (cand.thread.stack.size() + 1 <= static_cast<size_t>(kMaxRuntimeDepth)) {
                    cand.thread.stack.push_back(make_initial_frame(g, child_id));
                    work.push_back(std::move(cand));
                }
            } else {
                cand.thread.stack.pop_back();
                work.push_back(std::move(cand));
            }
            continue;
        }
        if (n.kind == NodeKind::kUnion) {
            const uint32_t nid = top.node_id;
            const bool is_one  = n.is_one_of;
            cand.thread.stack.pop_back();
            for (size_t bi = n.children.size(); bi-- > 0;) {
                StepCandidate fork = cand;
                if (is_one) {
                    Frame guard;
                    guard.node_id = nid;
                    guard.phase   = kOneOfGuard;
                    guard.aux16   = static_cast<uint16_t>(bi);
                    fork.thread.stack.push_back(guard);
                }
                if (fork.thread.stack.size() + 1 <= static_cast<size_t>(kMaxRuntimeDepth)) {
                    fork.thread.stack.push_back(make_initial_frame(g, n.children[bi]));
                    work.push_back(std::move(fork));
                }
            }
            continue;
        }
        if (n.kind == NodeKind::kDfa &&
            frame_is_accepting(g, top) &&
            !thread_can_continue_frame(g, top))
        {
            // Accepting DFA with zero outgoing transitions -> pop immediately!
            cand.thread.stack.pop_back();
            work.push_back(std::move(cand));
            continue;
        }

        out.push_back(std::move(cand));
        if (out.size() >= kMaxActiveThreads * 2ULL) break;
    }
}

void filter_oneof_and_dedup(std::vector<StepCandidate>& cands, std::vector<Thread>& out_threads) {
    out_threads.clear();
    if (cands.empty()) return;

    // Detect any (oneof_node, parent_hash) exited by >= 2 distinct branch indices
    bool any_exits = false;
    for (const auto& c : cands) {
        if (!c.exits.empty()) { any_exits = true; break; }
    }

    std::vector<std::pair<uint32_t, uint64_t>> cancelled;
    if (any_exits) {
        struct BranchTrack {
            uint32_t oneof_node;
            uint64_t parent_hash;
            uint16_t first_branch;
            bool     conflict = false;
        };
        std::vector<BranchTrack> tracks;
        for (const auto& c : cands) {
            for (const auto& ex : c.exits) {
                bool found = false;
                for (auto& tr : tracks) {
                    if (tr.oneof_node == ex.oneof_node && tr.parent_hash == ex.parent_hash) {
                        found = true;
                        if (tr.first_branch != ex.branch_idx) tr.conflict = true;
                        break;
                    }
                }
                if (!found) {
                    tracks.push_back(BranchTrack{ex.oneof_node, ex.parent_hash, ex.branch_idx, false});
                }
            }
        }
        for (const auto& tr : tracks) {
            if (tr.conflict) cancelled.emplace_back(tr.oneof_node, tr.parent_hash);
        }
    }

    // Deduplicate surviving threads
    out_threads.reserve(std::min<size_t>(cands.size(), kMaxActiveThreads));
    for (auto& c : cands) {
        if (!cancelled.empty()) {
            bool drop = false;
            for (const auto& ex : c.exits) {
                for (const auto& bad : cancelled) {
                    if (ex.oneof_node == bad.first && ex.parent_hash == bad.second) {
                        drop = true;
                        break;
                    }
                }
                if (drop) break;
            }
            if (drop) continue;
        }

        bool dup = false;
        for (const auto& existing : out_threads) {
            if (existing == c.thread) { dup = true; break; }
        }
        if (!dup) {
            out_threads.push_back(std::move(c.thread));
            if (out_threads.size() >= kMaxActiveThreads) break;
        }
    }
}

inline int32_t key_trie_step(const CompiledGrammar::Impl& g,
                             const GrammarNode& obj,
                             uint16_t local_idx,
                             uint8_t b,
                             const PropBitset* unseen_filter) noexcept
{
    if (obj.kt_count == 0 || local_idx >= obj.kt_count) return -1;
    const KeyTrieNode& u = g.key_trie[obj.kt_start + local_idx];
    for (uint16_t i = 0; i < u.child_count; ++i) {
        const uint32_t c_local = u.child_start + i;
        const KeyTrieNode& c   = g.key_trie[obj.kt_start + c_local];
        if (c.byte == b) {
            if (unseen_filter && !c.subtree_mask.intersects(*unseen_filter)) return -1;
            return static_cast<int32_t>(c_local);
        }
        if (c.byte > b) break; // children sorted by byte
    }
    return -1;
}

inline bool obj_can_start_key(const GrammarNode& obj, const PropBitset& seen) noexcept {
    if (obj.addl_mode != AddlPropsMode::kNone) return true;
    return obj.all_props_mask.diff(seen).any();
}

// Compute bytes accepted by top frame alone (without lazy-popping accepting frames).
ByteSet frame_direct_allowed_bytes(const CompiledGrammar::Impl& g, const Frame& f) noexcept {
    ByteSet out;
    const GrammarNode& n = g.nodes[f.node_id];
    switch (n.kind) {
        case NodeKind::kAny:
            out.set_range(0, 255);
            return out;
        case NodeKind::kDfa: {
            const auto& d = g.dfas[static_cast<size_t>(n.dfa_id)];
            if (f.aux16 < d.num_states) return d.allowed_bytes[f.aux16];
            return out;
        }
        case NodeKind::kJsonAny:
            return make_json_value_first_set();
        case NodeKind::kJsonString: {
            const ByteDfa* pdfa = (n.dfa_id >= 0) ? &g.dfas[static_cast<size_t>(n.dfa_id)] : nullptr;
            if (f.phase == kStrOpen) {
                out.set('"');
                return out;
            }
            if (f.phase == kStrBody) {
                if (f.utf8_st != 0) {
                    out = utf8_cont_allowed(f.utf8_st);
                    if (pdfa) out &= pdfa->allowed_bytes[f.aux16];
                    return out;
                }
                if (f.count < n.max_count) {
                    out = make_json_string_char_first_set();
                    out.set('\\');
                    if (pdfa) out &= pdfa->allowed_bytes[f.aux16];
                }
                if (f.count >= n.min_count && f.count <= n.max_count) {
                    if (!pdfa || (f.aux16 < pdfa->num_states && pdfa->accepting[f.aux16])) {
                        out.set('"');
                    }
                }
                return out;
            }
            if (f.phase == kStrEsc) {
                out = make_json_escape_set();
                if (pdfa) out &= pdfa->allowed_bytes[f.aux16];
                return out;
            }
            if (f.phase == kStrHex4) {
                out = make_hex_set();
                if (pdfa) out &= pdfa->allowed_bytes[f.aux16];
                return out;
            }
            return out;
        }
        case NodeKind::kJsonArray: {
            if (f.phase == kArrOpen) {
                out.set('[');
                return out;
            }
            if (n.allow_ws) out |= make_json_ws_set();
            if (f.phase == kArrFirstOrClose) {
                if (n.min_count == 0) out.set(']');
                if (n.max_count > 0) out |= g.nodes[n.item_node].first_bytes;
                return out;
            }
            if (f.phase == kArrAfterItem) {
                if (f.count >= n.min_count) out.set(']');
                if (f.count < n.max_count) out.set(',');
                return out;
            }
            if (f.phase == kArrExpectItem) {
                out |= g.nodes[n.item_node].first_bytes;
                return out;
            }
            return out;
        }
        case NodeKind::kJsonObject: {
            if (f.phase == kObjOpen) {
                out.set('{');
                return out;
            }
            if (f.phase == kObjFirstOrClose) {
                if (n.allow_ws) out |= make_json_ws_set();
                if (f.seen.contains_all(n.required_mask)) out.set('}');
                if (obj_can_start_key(n, f.seen)) out.set('"');
                return out;
            }
            if (f.phase == kObjKeyBody) {
                if (n.addl_mode == AddlPropsMode::kNone) {
                    if (f.aux16 < n.kt_count) {
                        const PropBitset unseen = n.all_props_mask.diff(f.seen);
                        const KeyTrieNode& u = g.key_trie[n.kt_start + f.aux16];
                        if (u.terminal_prop >= 0 && !f.seen.test(static_cast<uint32_t>(u.terminal_prop))) {
                            out.set('"');
                        }
                        for (uint16_t i = 0; i < u.child_count; ++i) {
                            const KeyTrieNode& c = g.key_trie[n.kt_start + u.child_start + i];
                            if (c.subtree_mask.intersects(unseen)) out.set(c.byte);
                        }
                    }
                    return out;
                }
                if (f.utf8_st != 0) return utf8_cont_allowed(f.utf8_st);
                out = make_json_string_char_first_set();
                out.set('\\');
                bool can_close = true;
                if (f.aux16 < n.kt_count) {
                    const KeyTrieNode& u = g.key_trie[n.kt_start + f.aux16];
                    if (u.terminal_prop >= 0 && f.seen.test(static_cast<uint32_t>(u.terminal_prop))) {
                        can_close = false; // disallow duplicate declared property
                    }
                }
                if (can_close) out.set('"');
                return out;
            }
            if (f.phase == kObjKeyEsc) return make_json_escape_set();
            if (f.phase == kObjKeyHex4) return make_hex_set();
            if (f.phase == kObjColon) {
                if (n.allow_ws) out |= make_json_ws_set();
                out.set(':');
                return out;
            }
            if (f.phase == kObjPreVal) {
                if (n.allow_ws) out |= make_json_ws_set();
                const uint32_t vnode = (f.aux16 == 0xFFFFu) ? n.addl_val_node : n.prop_val_nodes[f.aux16];
                out |= g.nodes[vnode].first_bytes;
                return out;
            }
            if (f.phase == kObjAfterVal) {
                if (n.allow_ws) out |= make_json_ws_set();
                if (f.seen.contains_all(n.required_mask)) out.set('}');
                if (obj_can_start_key(n, f.seen)) out.set(',');
                return out;
            }
            if (f.phase == kObjExpectKey) {
                if (n.allow_ws) out |= make_json_ws_set();
                out.set('"');
                return out;
            }
            return out;
        }
        default:
            return out;
    }
}

// Advance one candidate thread by a single byte `b`, pushing resulting un-closed candidates into `out_work`.
void step_single_candidate(const CompiledGrammar::Impl& g,
                           const StepCandidate& cand,
                           uint8_t b,
                           bool require_allow_special,
                           std::vector<StepCandidate>& out_work)
{
    if (cand.thread.stack.empty()) return;
    const Frame& top     = cand.thread.stack.back();
    const GrammarNode& n = g.nodes[top.node_id];

    // Lazy-pop path: if top frame is currently accepting, also explore popping it and
    // delivering `b` to the parent frame!
    if (frame_is_accepting(g, top)) {
        StepCandidate popped = cand;
        popped.thread.stack.pop_back();
        std::vector<StepCandidate> seed;
        seed.push_back(std::move(popped));
        std::vector<StepCandidate> closed;
        epsilon_close_candidates(g, seed, closed);
        for (const auto& pc : closed) {
            if (!pc.thread.stack.empty()) {
                step_single_candidate(g, pc, b, require_allow_special, out_work);
            }
        }
    }

    if (require_allow_special) {
        if (n.kind != NodeKind::kDfa || !g.dfas[static_cast<size_t>(n.dfa_id)].allow_special) {
            return;
        }
    }

    switch (n.kind) {
        case NodeKind::kAny: {
            out_work.push_back(cand);
            return;
        }
        case NodeKind::kDfa: {
            const auto& d = g.dfas[static_cast<size_t>(n.dfa_id)];
            const uint16_t ns = d.next(top.aux16, b);
            if (ns == kDeadState) return;
            StepCandidate nxt = cand;
            nxt.thread.stack.back().aux16 = ns;
            out_work.push_back(std::move(nxt));
            return;
        }
        case NodeKind::kJsonAny: {
            uint32_t target_node = UINT32_MAX;
            if (b == '{')                         target_node = g.node_json_obj;
            else if (b == '[')                    target_node = g.node_json_arr;
            else if (b == '"')                    target_node = g.node_json_str;
            else if (b == 't' || b == 'f')        target_node = g.node_bool;
            else if (b == 'n')                    target_node = g.node_null;
            else if (b == '-' || (b >= '0' && b <= '9')) target_node = g.node_num;
            if (target_node == UINT32_MAX) return;

            StepCandidate nxt = cand;
            nxt.thread.stack.back() = make_initial_frame(g, target_node);
            step_single_candidate(g, nxt, b, false, out_work);
            return;
        }
        case NodeKind::kJsonString: {
            const ByteDfa* pdfa = (n.dfa_id >= 0) ? &g.dfas[static_cast<size_t>(n.dfa_id)] : nullptr;
            if (top.phase == kStrOpen) {
                if (b != '"') return;
                StepCandidate nxt = cand;
                Frame& f = nxt.thread.stack.back();
                f.phase   = kStrBody;
                f.utf8_st = 0;
                f.count   = 0;
                f.aux16   = pdfa ? pdfa->start_state : 0;
                out_work.push_back(std::move(nxt));
                return;
            }
            if (top.phase == kStrBody) {
                if (top.utf8_st != 0) {
                    const int nst = utf8_step(top.utf8_st, b);
                    if (nst < 0) return;
                    uint16_t dnext = top.aux16;
                    if (pdfa) {
                        dnext = pdfa->next(dnext, b);
                        if (dnext == kDeadState) return;
                    }
                    StepCandidate nxt = cand;
                    Frame& f = nxt.thread.stack.back();
                    f.utf8_st = static_cast<uint8_t>(nst);
                    f.aux16   = dnext;
                    if (nst == 0 && (n.min_count > 0 || n.max_count < UINT32_MAX)) ++f.count;
                    out_work.push_back(std::move(nxt));
                    return;
                }
                if (b == '"') {
                    if (top.count < n.min_count || top.count > n.max_count) return;
                    if (pdfa && (top.aux16 >= pdfa->num_states || !pdfa->accepting[top.aux16])) return;
                    StepCandidate nxt = cand;
                    nxt.thread.stack.pop_back();
                    out_work.push_back(std::move(nxt));
                    return;
                }
                if (top.count >= n.max_count) return;
                if (b == '\\') {
                    uint16_t dnext = top.aux16;
                    if (pdfa) {
                        dnext = pdfa->next(dnext, '\\');
                        if (dnext == kDeadState) return;
                    }
                    StepCandidate nxt = cand;
                    Frame& f = nxt.thread.stack.back();
                    f.phase = kStrEsc;
                    f.aux16 = dnext;
                    out_work.push_back(std::move(nxt));
                    return;
                }
                if (b < 0x20u) return;
                if (b < 0x80u) {
                    uint16_t dnext = top.aux16;
                    if (pdfa) {
                        dnext = pdfa->next(dnext, b);
                        if (dnext == kDeadState) return;
                    }
                    StepCandidate nxt = cand;
                    Frame& f = nxt.thread.stack.back();
                    f.aux16 = dnext;
                    if (n.min_count > 0 || n.max_count < UINT32_MAX) ++f.count;
                    out_work.push_back(std::move(nxt));
                    return;
                }
                const int nst = utf8_step(0, b);
                if (nst <= 0) return;
                uint16_t dnext = top.aux16;
                if (pdfa) {
                    dnext = pdfa->next(dnext, b);
                    if (dnext == kDeadState) return;
                }
                StepCandidate nxt = cand;
                Frame& f = nxt.thread.stack.back();
                f.utf8_st = static_cast<uint8_t>(nst);
                f.aux16   = dnext;
                out_work.push_back(std::move(nxt));
                return;
            }
            if (top.phase == kStrEsc) {
                if (!(b == '"' || b == '\\' || b == '/' || b == 'b' || b == 'f' ||
                      b == 'n' || b == 'r'  || b == 't' || b == 'u')) {
                    return;
                }
                uint16_t dnext = top.aux16;
                if (pdfa) {
                    dnext = pdfa->next(dnext, b);
                    if (dnext == kDeadState) return;
                }
                StepCandidate nxt = cand;
                Frame& f = nxt.thread.stack.back();
                f.aux16 = dnext;
                if (b == 'u') {
                    f.phase   = kStrHex4;
                    f.utf8_st = 4;
                } else {
                    f.phase   = kStrBody;
                    f.utf8_st = 0;
                    if (n.min_count > 0 || n.max_count < UINT32_MAX) ++f.count;
                }
                out_work.push_back(std::move(nxt));
                return;
            }
            if (top.phase == kStrHex4) {
                if (!is_hex_digit(b)) return;
                uint16_t dnext = top.aux16;
                if (pdfa) {
                    dnext = pdfa->next(dnext, b);
                    if (dnext == kDeadState) return;
                }
                StepCandidate nxt = cand;
                Frame& f = nxt.thread.stack.back();
                f.aux16 = dnext;
                --f.utf8_st;
                if (f.utf8_st == 0) {
                    f.phase = kStrBody;
                    if (n.min_count > 0 || n.max_count < UINT32_MAX) ++f.count;
                }
                out_work.push_back(std::move(nxt));
                return;
            }
            return;
        }
        case NodeKind::kJsonArray: {
            if (top.phase == kArrOpen) {
                if (b != '[') return;
                StepCandidate nxt = cand;
                Frame& f = nxt.thread.stack.back();
                f.phase = kArrFirstOrClose;
                f.count = 0;
                out_work.push_back(std::move(nxt));
                return;
            }
            if (n.allow_ws && is_json_ws(b)) {
                out_work.push_back(cand);
                return;
            }
            if (top.phase == kArrFirstOrClose) {
                if (b == ']') {
                    if (n.min_count > 0) return;
                    StepCandidate nxt = cand;
                    nxt.thread.stack.pop_back();
                    out_work.push_back(std::move(nxt));
                    return;
                }
                if (n.max_count == 0) return;
                if (cand.thread.stack.size() + 1 > static_cast<size_t>(kMaxRuntimeDepth)) return;
                StepCandidate pushed = cand;
                pushed.thread.stack.back().phase = kArrAfterItem;
                pushed.thread.stack.back().count = 1;
                pushed.thread.stack.push_back(make_initial_frame(g, n.item_node));
                std::vector<StepCandidate> seed, closed;
                seed.push_back(std::move(pushed));
                epsilon_close_candidates(g, seed, closed);
                for (const auto& cc : closed) {
                    step_single_candidate(g, cc, b, false, out_work);
                }
                return;
            }
            if (top.phase == kArrAfterItem) {
                if (b == ']') {
                    if (top.count < n.min_count) return;
                    StepCandidate nxt = cand;
                    nxt.thread.stack.pop_back();
                    out_work.push_back(std::move(nxt));
                    return;
                }
                if (b == ',') {
                    if (top.count >= n.max_count) return;
                    StepCandidate nxt = cand;
                    nxt.thread.stack.back().phase = kArrExpectItem;
                    out_work.push_back(std::move(nxt));
                    return;
                }
                return;
            }
            if (top.phase == kArrExpectItem) {
                if (cand.thread.stack.size() + 1 > static_cast<size_t>(kMaxRuntimeDepth)) return;
                StepCandidate pushed = cand;
                pushed.thread.stack.back().phase = kArrAfterItem;
                ++pushed.thread.stack.back().count;
                pushed.thread.stack.push_back(make_initial_frame(g, n.item_node));
                std::vector<StepCandidate> seed, closed;
                seed.push_back(std::move(pushed));
                epsilon_close_candidates(g, seed, closed);
                for (const auto& cc : closed) {
                    step_single_candidate(g, cc, b, false, out_work);
                }
                return;
            }
            return;
        }
        case NodeKind::kJsonObject: {
            if (top.phase == kObjOpen) {
                if (b != '{') return;
                StepCandidate nxt = cand;
                Frame& f = nxt.thread.stack.back();
                f.phase = kObjFirstOrClose;
                f.seen.clear();
                out_work.push_back(std::move(nxt));
                return;
            }
            if (top.phase == kObjFirstOrClose) {
                if (n.allow_ws && is_json_ws(b)) { out_work.push_back(cand); return; }
                if (b == '}') {
                    if (!top.seen.contains_all(n.required_mask)) return;
                    StepCandidate nxt = cand;
                    nxt.thread.stack.pop_back();
                    out_work.push_back(std::move(nxt));
                    return;
                }
                if (b == '"') {
                    if (!obj_can_start_key(n, top.seen)) return;
                    StepCandidate nxt = cand;
                    Frame& f = nxt.thread.stack.back();
                    f.phase   = kObjKeyBody;
                    f.aux16   = (n.kt_count > 0) ? 0 : 0xFFFFu;
                    f.utf8_st = 0;
                    out_work.push_back(std::move(nxt));
                    return;
                }
                return;
            }
            if (top.phase == kObjKeyBody) {
                if (n.addl_mode == AddlPropsMode::kNone) {
                    if (top.aux16 >= n.kt_count) return;
                    const KeyTrieNode& u = g.key_trie[n.kt_start + top.aux16];
                    if (b == '"') {
                        if (u.terminal_prop < 0 || top.seen.test(static_cast<uint32_t>(u.terminal_prop))) {
                            return;
                        }
                        StepCandidate nxt = cand;
                        Frame& f = nxt.thread.stack.back();
                        f.seen.set(static_cast<uint32_t>(u.terminal_prop));
                        f.aux16 = static_cast<uint16_t>(u.terminal_prop);
                        f.phase = kObjColon;
                        out_work.push_back(std::move(nxt));
                        return;
                    }
                    const PropBitset unseen = n.all_props_mask.diff(top.seen);
                    const int32_t c_local   = key_trie_step(g, n, top.aux16, b, &unseen);
                    if (c_local < 0) return;
                    StepCandidate nxt = cand;
                    nxt.thread.stack.back().aux16 = static_cast<uint16_t>(c_local);
                    out_work.push_back(std::move(nxt));
                    return;
                }
                // Additional properties allowed
                auto adv_kt = [&](uint16_t cur_kt, uint8_t ch) -> uint16_t {
                    if (cur_kt >= n.kt_count) return 0xFFFFu;
                    const int32_t c_local = key_trie_step(g, n, cur_kt, ch, nullptr);
                    return (c_local >= 0) ? static_cast<uint16_t>(c_local) : 0xFFFFu;
                };
                if (top.utf8_st != 0) {
                    const int nst = utf8_step(top.utf8_st, b);
                    if (nst < 0) return;
                    StepCandidate nxt = cand;
                    Frame& f = nxt.thread.stack.back();
                    f.utf8_st = static_cast<uint8_t>(nst);
                    f.aux16   = adv_kt(f.aux16, b);
                    out_work.push_back(std::move(nxt));
                    return;
                }
                if (b == '"') {
                    StepCandidate nxt = cand;
                    Frame& f = nxt.thread.stack.back();
                    if (top.aux16 < n.kt_count) {
                        const KeyTrieNode& u = g.key_trie[n.kt_start + top.aux16];
                        if (u.terminal_prop >= 0) {
                            if (top.seen.test(static_cast<uint32_t>(u.terminal_prop))) return;
                            f.seen.set(static_cast<uint32_t>(u.terminal_prop));
                            f.aux16 = static_cast<uint16_t>(u.terminal_prop);
                        } else {
                            f.aux16 = 0xFFFFu;
                        }
                    } else {
                        f.aux16 = 0xFFFFu;
                    }
                    f.phase = kObjColon;
                    out_work.push_back(std::move(nxt));
                    return;
                }
                if (b == '\\') {
                    StepCandidate nxt = cand;
                    Frame& f = nxt.thread.stack.back();
                    f.phase = kObjKeyEsc;
                    f.aux16 = adv_kt(f.aux16, '\\');
                    out_work.push_back(std::move(nxt));
                    return;
                }
                if (b < 0x20u) return;
                if (b < 0x80u) {
                    StepCandidate nxt = cand;
                    nxt.thread.stack.back().aux16 = adv_kt(top.aux16, b);
                    out_work.push_back(std::move(nxt));
                    return;
                }
                const int nst = utf8_step(0, b);
                if (nst <= 0) return;
                StepCandidate nxt = cand;
                Frame& f = nxt.thread.stack.back();
                f.utf8_st = static_cast<uint8_t>(nst);
                f.aux16   = adv_kt(f.aux16, b);
                out_work.push_back(std::move(nxt));
                return;
            }
            if (top.phase == kObjKeyEsc) {
                if (!(b == '"' || b == '\\' || b == '/' || b == 'b' || b == 'f' ||
                      b == 'n' || b == 'r'  || b == 't' || b == 'u')) {
                    return;
                }
                StepCandidate nxt = cand;
                Frame& f = nxt.thread.stack.back();
                if (f.aux16 < n.kt_count) {
                    const int32_t cl = key_trie_step(g, n, f.aux16, b, nullptr);
                    f.aux16 = (cl >= 0) ? static_cast<uint16_t>(cl) : 0xFFFFu;
                }
                if (b == 'u') {
                    f.phase   = kObjKeyHex4;
                    f.utf8_st = 4;
                } else {
                    f.phase   = kObjKeyBody;
                    f.utf8_st = 0;
                }
                out_work.push_back(std::move(nxt));
                return;
            }
            if (top.phase == kObjKeyHex4) {
                if (!is_hex_digit(b)) return;
                StepCandidate nxt = cand;
                Frame& f = nxt.thread.stack.back();
                if (f.aux16 < n.kt_count) {
                    const int32_t cl = key_trie_step(g, n, f.aux16, b, nullptr);
                    f.aux16 = (cl >= 0) ? static_cast<uint16_t>(cl) : 0xFFFFu;
                }
                --f.utf8_st;
                if (f.utf8_st == 0) f.phase = kObjKeyBody;
                out_work.push_back(std::move(nxt));
                return;
            }
            if (top.phase == kObjColon) {
                if (n.allow_ws && is_json_ws(b)) { out_work.push_back(cand); return; }
                if (b != ':') return;
                StepCandidate nxt = cand;
                if (!n.allow_ws) {
                    if (nxt.thread.stack.size() + 1 > static_cast<size_t>(kMaxRuntimeDepth)) return;
                    const uint32_t vnode = (top.aux16 == 0xFFFFu) ? n.addl_val_node : n.prop_val_nodes[top.aux16];
                    nxt.thread.stack.back().phase = kObjAfterVal;
                    nxt.thread.stack.push_back(make_initial_frame(g, vnode));
                } else {
                    nxt.thread.stack.back().phase = kObjPreVal;
                }
                out_work.push_back(std::move(nxt));
                return;
            }
            if (top.phase == kObjPreVal) {
                if (n.allow_ws && is_json_ws(b)) { out_work.push_back(cand); return; }
                if (cand.thread.stack.size() + 1 > static_cast<size_t>(kMaxRuntimeDepth)) return;
                const uint32_t vnode = (top.aux16 == 0xFFFFu) ? n.addl_val_node : n.prop_val_nodes[top.aux16];
                StepCandidate pushed = cand;
                pushed.thread.stack.back().phase = kObjAfterVal;
                pushed.thread.stack.push_back(make_initial_frame(g, vnode));
                std::vector<StepCandidate> seed, closed;
                seed.push_back(std::move(pushed));
                epsilon_close_candidates(g, seed, closed);
                for (const auto& cc : closed) {
                    step_single_candidate(g, cc, b, false, out_work);
                }
                return;
            }
            if (top.phase == kObjAfterVal) {
                if (n.allow_ws && is_json_ws(b)) { out_work.push_back(cand); return; }
                if (b == '}') {
                    if (!top.seen.contains_all(n.required_mask)) return;
                    StepCandidate nxt = cand;
                    nxt.thread.stack.pop_back();
                    out_work.push_back(std::move(nxt));
                    return;
                }
                if (b == ',') {
                    if (!obj_can_start_key(n, top.seen)) return;
                    StepCandidate nxt = cand;
                    nxt.thread.stack.back().phase = kObjExpectKey;
                    out_work.push_back(std::move(nxt));
                    return;
                }
                return;
            }
            if (top.phase == kObjExpectKey) {
                if (n.allow_ws && is_json_ws(b)) { out_work.push_back(cand); return; }
                if (b != '"') return;
                StepCandidate nxt = cand;
                Frame& f = nxt.thread.stack.back();
                f.phase   = kObjKeyBody;
                f.aux16   = (n.kt_count > 0) ? 0 : 0xFFFFu;
                f.utf8_st = 0;
                out_work.push_back(std::move(nxt));
                return;
            }
            return;
        }
        default:
            return;
    }
}

bool step_state_byte(const CompiledGrammar::Impl& g,
                     const GrammarMatcher::StateImpl& cur,
                     uint8_t b,
                     bool require_allow_special,
                     GrammarMatcher::StateImpl& next)
{
    next.eos_accepted = false;
    next.stuck        = false;
    if (cur.eos_accepted || cur.stuck || cur.threads.empty()) {
        next.threads.clear();
        return false;
    }

    // Zero-allocation single-thread fast paths (handles >99% of JSON/schema/DFA trie steps!)
    if (!require_allow_special && cur.threads.size() == 1 && !cur.threads[0].stack.empty()) {
        const Thread& th     = cur.threads[0];
        const Frame& top     = th.stack.back();
        const GrammarNode& n = g.nodes[top.node_id];

        auto assign_single = [&](const Thread& src) -> Thread& {
            next.threads.resize(1);
            next.threads[0] = src;
            return next.threads[0];
        };

        if (n.kind == NodeKind::kAny) {
            assign_single(th);
            return true;
        }
        if (n.kind == NodeKind::kJsonString && n.is_unrestricted_string() &&
            top.phase == kStrBody && top.utf8_st == 0 && b >= 0x20u && b < 0x80u &&
            b != '"' && b != '\\')
        {
            assign_single(th);
            return true;
        }
        if (n.kind == NodeKind::kDfa && n.dfa_id >= 0) {
            const auto& d = g.dfas[static_cast<size_t>(n.dfa_id)];
            const bool is_acc = (top.aux16 < d.num_states && d.accepting[top.aux16] != 0);
            bool parent_could_accept = false;
            if (is_acc && th.stack.size() >= 2) {
                const Frame& par = th.stack[th.stack.size() - 2];
                if (par.phase == kOneOfGuard || g.nodes[par.node_id].kind == NodeKind::kSequence) {
                    parent_could_accept = true;
                } else {
                    parent_could_accept = frame_direct_allowed_bytes(g, par).test(b);
                }
            }
            if (!parent_could_accept) {
                const uint16_t ns = d.next(top.aux16, b);
                if (ns == kDeadState) {
                    next.threads.clear();
                    return false;
                }
                if (!d.accepting[ns] || d.has_outgoing[ns]) {
                    Thread& dst = assign_single(th);
                    dst.stack.back().aux16 = ns;
                    return true;
                }
                // Accepting with zero outgoing -> fall through to epsilon_close to pop cleanly!
            }
        }
        if (n.kind == NodeKind::kJsonObject) {
            if (n.allow_ws && is_json_ws(b) &&
                (top.phase == kObjFirstOrClose || top.phase == kObjColon ||
                 top.phase == kObjPreVal || top.phase == kObjAfterVal || top.phase == kObjExpectKey))
            {
                assign_single(th);
                return true;
            }
            if (top.phase == kObjPreVal && !is_json_ws(b)) {
                const uint32_t vnode = (top.aux16 == 0xFFFFu) ? n.addl_val_node : n.prop_val_nodes[top.aux16];
                const GrammarNode& vn = g.nodes[vnode];
                if (vn.kind == NodeKind::kDfa && vn.dfa_id >= 0 &&
                    th.stack.size() + 1 <= static_cast<size_t>(kMaxRuntimeDepth))
                {
                    const auto& d = g.dfas[static_cast<size_t>(vn.dfa_id)];
                    const uint16_t ns = d.next(d.start_state, b);
                    if (ns == kDeadState) {
                        next.threads.clear();
                        return false;
                    }
                    if (!d.accepting[ns] || d.has_outgoing[ns]) {
                        Thread& dst = assign_single(th);
                        dst.stack.back().phase = kObjAfterVal;
                        Frame cf = make_initial_frame(g, vnode);
                        cf.aux16 = ns;
                        dst.stack.push_back(cf);
                        return true;
                    }
                }
            }
        }
        if (n.kind == NodeKind::kJsonArray) {
            if (n.allow_ws && is_json_ws(b) &&
                (top.phase == kArrFirstOrClose || top.phase == kArrAfterItem || top.phase == kArrExpectItem))
            {
                assign_single(th);
                return true;
            }
        }
    }

    next.threads.clear();
    std::vector<StepCandidate> raw_work;
    raw_work.reserve(cur.threads.size() * 2ULL);
    for (const auto& th : cur.threads) {
        StepCandidate sc;
        sc.thread = th;
        step_single_candidate(g, sc, b, require_allow_special, raw_work);
    }
    if (raw_work.empty()) return false;

    std::vector<StepCandidate> closed;
    epsilon_close_candidates(g, raw_work, closed);
    filter_oneof_and_dedup(closed, next.threads);
    return !next.threads.empty();
}

// Compute exact can_terminate (including kOneOfGuard simultaneous-completion cancellation).
bool compute_can_terminate(const CompiledGrammar::Impl& g, const GrammarMatcher::StateImpl& st) {
    if (st.eos_accepted) return true;
    if (st.stuck || st.threads.empty()) return false;

    std::vector<StepCandidate> finished;
    for (const auto& th : st.threads) {
        std::vector<StepCandidate> work;
        StepCandidate sc;
        sc.thread = th;
        work.push_back(std::move(sc));

        while (!work.empty()) {
            StepCandidate cur = std::move(work.back());
            work.pop_back();
            if (cur.thread.stack.empty()) {
                finished.push_back(std::move(cur));
                continue;
            }
            const Frame& top = cur.thread.stack.back();
            if (top.phase == kOneOfGuard || frame_is_accepting(g, top)) {
                if (top.phase == kOneOfGuard) {
                    const uint32_t nid = top.node_id;
                    const uint16_t br  = top.aux16;
                    cur.thread.stack.pop_back();
                    const uint64_t ph = hash_stack_prefix(cur.thread.stack, cur.thread.stack.size());
                    cur.exits.push_back(OneOfExit{nid, ph, br});
                } else {
                    cur.thread.stack.pop_back();
                }
                std::vector<StepCandidate> seed, closed;
                seed.push_back(std::move(cur));
                epsilon_close_candidates(g, seed, closed);
                for (auto& cc : closed) work.push_back(std::move(cc));
            }
        }
    }

    std::vector<Thread> surviving;
    filter_oneof_and_dedup(finished, surviving);
    return !surviving.empty();
}

// Compute allowed next bytes across all active threads (including lazy-popped parents).
ByteSet compute_allowed_bytes(const CompiledGrammar::Impl& g, const GrammarMatcher::StateImpl& st) {
    ByteSet out;
    if (st.eos_accepted || st.stuck || st.threads.empty()) return out;

    for (const auto& th : st.threads) {
        if (th.stack.empty()) continue;
        const Frame& top = th.stack.back();
        out |= frame_direct_allowed_bytes(g, top);

        if (frame_is_accepting(g, top)) {
            // Zero-allocation fast path: parent is a normal non-accepting container (e.g. kObjAfterVal / kArrAfterItem)
            if (th.stack.size() >= 2) {
                const Frame& par = th.stack[th.stack.size() - 2];
                if (par.phase != kOneOfGuard &&
                    g.nodes[par.node_id].kind != NodeKind::kSequence &&
                    !frame_is_accepting(g, par))
                {
                    out |= frame_direct_allowed_bytes(g, par);
                    continue;
                }
            }
            if (th.stack.size() == 1) continue;

            std::vector<StepCandidate> work;
            StepCandidate sc;
            sc.thread = th;
            sc.thread.stack.pop_back();
            work.push_back(std::move(sc));
            while (!work.empty()) {
                std::vector<StepCandidate> seed, closed;
                seed.push_back(std::move(work.back()));
                work.pop_back();
                epsilon_close_candidates(g, seed, closed);
                for (auto& cc : closed) {
                    if (cc.thread.stack.empty()) continue;
                    const Frame& ft = cc.thread.stack.back();
                    out |= frame_direct_allowed_bytes(g, ft);
                    if (frame_is_accepting(g, ft)) {
                        cc.thread.stack.pop_back();
                        work.push_back(std::move(cc));
                    }
                }
            }
        }
    }
    return out;
}

// Check if single-thread state has a sound subtree-skipping self-loop property flag.
uint16_t detect_subtree_self_loop_flag(const CompiledGrammar::Impl& g,
                                       const GrammarMatcher::StateImpl& st) noexcept
{
    if (st.threads.size() != 1 || st.threads[0].stack.empty()) return kTokNone;
    const Frame& top = st.threads[0].stack.back();
    const GrammarNode& n = g.nodes[top.node_id];

    if (n.kind == NodeKind::kAny) return kTokValid;
    if (n.kind == NodeKind::kJsonString && n.is_unrestricted_string() &&
        top.phase == kStrBody && top.utf8_st == 0)
    {
        return kTokJsonStringSafe;
    }
    if (n.kind == NodeKind::kJsonObject && n.addl_mode != AddlPropsMode::kNone &&
        n.prop_val_nodes.empty() && top.phase == kObjKeyBody && top.utf8_st == 0)
    {
        return kTokJsonStringSafe;
    }
    if (n.kind == NodeKind::kDfa && n.dfa_id >= 0) {
        const auto& d = g.dfas[static_cast<size_t>(n.dfa_id)];
        if (top.aux16 < d.num_states) {
            const uint8_t sl = d.self_loop[top.aux16];
            if (sl & kSelfLoopAsciiStringSafe) return kTokAsciiStringSafe;
            if (sl & kSelfLoopDigits)          return kTokDigits;
            if (sl & kSelfLoopWhitespace)      return kTokWhitespace;
        }
    }
    return kTokNone;
}

inline bool state_allows_special_tokens(const CompiledGrammar::Impl& g,
                                        const GrammarMatcher::StateImpl& st) noexcept
{
    if (g.spec.kind != GrammarKind::kToolCall) return false;
    for (const auto& th : st.threads) {
        if (th.stack.empty()) continue;
        const Frame& top = th.stack.back();
        const GrammarNode& n = g.nodes[top.node_id];
        if (n.kind == NodeKind::kDfa && n.dfa_id >= 0 &&
            g.dfas[static_cast<size_t>(n.dfa_id)].allow_special)
        {
            return true;
        }
    }
    return false;
}

} // namespace

// ============================================================================
// VocabIndex Implementation
// ============================================================================
void VocabIndex::clear() {
    built_      = false;
    vocab_size_ = 0;
    num_words_  = 0;
    byte_pool_.clear();
    spans_.clear();
    eos_ids_.clear();
    special_pieces_.clear();
    mask_all_valid_.clear();
    mask_json_string_safe_.clear();
    mask_ascii_string_safe_.clear();
    mask_whitespace_.clear();
    mask_digits_.clear();
    full_trie_            = RadixTrie{};
    non_string_safe_trie_ = RadixTrie{};
}

bool VocabIndex::build(const ITokenizer& tok, int vocab_size) {
    clear();
    const int vsz = (vocab_size > 0) ? vocab_size : static_cast<int>(tok.vocab_size());
    if (vsz <= 0) return false;

    vocab_size_ = vsz;
    num_words_  = bitmask_num_words(vsz);
    spans_.assign(static_cast<size_t>(vsz), TokenSpan{});
    mask_all_valid_.assign(static_cast<size_t>(num_words_), 0u);
    mask_json_string_safe_.assign(static_cast<size_t>(num_words_), 0u);
    mask_ascii_string_safe_.assign(static_cast<size_t>(num_words_), 0u);
    mask_whitespace_.assign(static_cast<size_t>(num_words_), 0u);
    mask_digits_.assign(static_cast<size_t>(num_words_), 0u);

    byte_pool_.reserve(static_cast<size_t>(vsz) * 6ULL);

    // Collect EOS / stop token IDs
    {
        std::vector<int32_t> stops = tok.stop_token_ids();
        if (tok.eos_id() >= 0) stops.push_back(tok.eos_id());
        std::sort(stops.begin(), stops.end());
        stops.erase(std::unique(stops.begin(), stops.end()), stops.end());
        for (int32_t id : stops) {
            if (id >= 0 && id < vsz) eos_ids_.push_back(id);
        }
    }

    std::vector<int32_t> valid_tids;
    std::vector<int32_t> non_safe_tids;
    valid_tids.reserve(static_cast<size_t>(vsz));
    non_safe_tids.reserve(static_cast<size_t>(vsz) / 4ULL);

    for (int32_t tid = 0; tid < vsz; ++tid) {
        const bool is_e = tok.is_eos_token(tid);
        const bool is_s = tok.is_special_token(tid) || tok.is_control_token(tid);

        uint16_t flags = kTokNone;
        if (is_e) flags |= kTokEos;
        if (is_s) flags |= kTokSpecial;

        if (is_e) {
            spans_[static_cast<size_t>(tid)].flags = flags;
            continue;
        }
        if (is_s) {
            spans_[static_cast<size_t>(tid)].flags = flags;
            std::string piece = tok.id_to_piece(tid);
            if (!piece.empty() && piece.size() <= 4096ULL) {
                special_pieces_.push_back(SpecialPiece{tid, std::move(piece)});
            }
            continue;
        }

        std::string piece = tok.decode_token_bytes(tid, /*skip_special_tokens=*/true);
        if (piece.empty() || piece.size() > 65535ULL) {
            spans_[static_cast<size_t>(tid)].flags = flags;
            continue;
        }

        flags |= kTokValid;
        bool all_ascii  = true;
        bool all_ws     = true;
        bool all_digits = true;
        bool has_struct = false;
        bool has_ctrl   = false;
        bool has_q_bs   = false;
        bool has_del    = false;

        for (unsigned char b : piece) {
            if (b >= 0x80u) all_ascii = false;
            if (!is_json_ws(b)) all_ws = false;
            if (b < '0' || b > '9') all_digits = false;
            if (b < 0x20u) has_ctrl = true;
            if (b == 0x7Fu) has_del = true;
            if (b == '"' || b == '\\') {
                has_q_bs   = true;
                has_struct = true;
            } else if (b == '{' || b == '}' || b == '[' || b == ']' || b == ':' || b == ',') {
                has_struct = true;
            }
        }

        const bool utf8_ok = all_ascii ? true : is_valid_utf8(piece);
        if (all_ascii)  flags |= kTokAscii;
        if (utf8_ok)    flags |= kTokUtf8Valid;
        if (all_ws)     flags |= kTokWhitespace;
        if (has_struct) flags |= kTokJsonStructural;
        if (has_ctrl)   flags |= kTokHasControl;
        if (all_digits) flags |= kTokDigits;

        const bool json_str_safe  = utf8_ok && !has_ctrl && !has_q_bs;
        const bool ascii_str_safe = all_ascii && !has_ctrl && !has_del && !has_q_bs;
        if (json_str_safe)  flags |= kTokJsonStringSafe;
        if (ascii_str_safe) flags |= kTokAsciiStringSafe;

        const uint32_t off = static_cast<uint32_t>(byte_pool_.size());
        byte_pool_.append(piece);
        spans_[static_cast<size_t>(tid)] = TokenSpan{off, static_cast<uint16_t>(piece.size()), flags};

        const size_t w = static_cast<size_t>(tid >> 5);
        const uint32_t bit = 1u << (tid & 31);
        mask_all_valid_[w] |= bit;
        if (json_str_safe)  mask_json_string_safe_[w]  |= bit;
        if (ascii_str_safe) mask_ascii_string_safe_[w] |= bit;
        if (all_ws)         mask_whitespace_[w]        |= bit;
        if (all_digits)     mask_digits_[w]            |= bit;

        valid_tids.push_back(tid);
        if (!json_str_safe) non_safe_tids.push_back(tid);
    }

    build_radix_trie(valid_tids, full_trie_);
    build_radix_trie(non_safe_tids, non_string_safe_trie_);
    built_ = true;
    return true;
}

void VocabIndex::build_radix_trie(const std::vector<int32_t>& tids, RadixTrie& out) const {
    out = RadixTrie{};
    out.root_child.fill(-1);
    if (tids.empty()) return;

    out.sorted_tids = tids;
    auto piece_of = [&](int32_t tid) noexcept -> std::string_view {
        const TokenSpan& sp = spans_[static_cast<size_t>(tid)];
        return std::string_view(byte_pool_.data() + sp.off, sp.len);
    };

    std::sort(out.sorted_tids.begin(), out.sorted_tids.end(), [&](int32_t a, int32_t b) {
        const std::string_view sa = piece_of(a);
        const std::string_view sb = piece_of(b);
        if (sa != sb) return sa < sb;
        return a < b;
    });

    struct BuildTask {
        uint32_t node_idx;
        uint32_t lo;
        uint32_t hi;
        uint32_t depth;
    };

    out.nodes.reserve(tids.size() + 16);
    out.nodes.emplace_back(); // root = 0

    std::vector<BuildTask> queue;
    queue.reserve(tids.size());
    queue.push_back(BuildTask{0u, 0u, static_cast<uint32_t>(out.sorted_tids.size()), 0u});

    for (size_t qi = 0; qi < queue.size(); ++qi) {
        const BuildTask task = queue[qi];
        const std::string_view first_sv = piece_of(out.sorted_tids[task.lo]);
        const std::string_view last_sv  = piece_of(out.sorted_tids[task.hi - 1]);

        uint32_t lcp = 0;
        if (task.node_idx != 0u) {
            const size_t max_lcp = std::min(first_sv.size(), last_sv.size()) - task.depth;
            while (lcp < max_lcp && first_sv[task.depth + lcp] == last_sv[task.depth + lcp]) {
                ++lcp;
            }
        }

        const uint32_t split_depth = task.depth + lcp;
        uint32_t tok_end = task.lo;
        while (tok_end < task.hi && spans_[static_cast<size_t>(out.sorted_tids[tok_end])].len == split_depth) {
            ++tok_end;
        }

        // Count child groups before resizing nodes_
        std::vector<std::tuple<uint8_t, uint32_t, uint32_t>> groups;
        uint32_t p = tok_end;
        while (p < task.hi) {
            const uint8_t b = static_cast<uint8_t>(piece_of(out.sorted_tids[p])[split_depth]);
            uint32_t q = p + 1;
            while (q < task.hi &&
                   static_cast<uint8_t>(piece_of(out.sorted_tids[q])[split_depth]) == b)
            {
                ++q;
            }
            groups.emplace_back(b, p, q);
            p = q;
        }

        const uint32_t child_start = static_cast<uint32_t>(out.nodes.size());
        const uint16_t child_count = static_cast<uint16_t>(groups.size());
        const uint32_t edge_off    = spans_[static_cast<size_t>(out.sorted_tids[task.lo])].off + task.depth;

        {
            TrieNode& cur = out.nodes[task.node_idx];
            cur.edge_off          = edge_off;
            cur.edge_len          = static_cast<uint16_t>(lcp);
            cur.child_start       = child_start;
            cur.child_count       = child_count;
            cur.tok_start         = task.lo;
            cur.tok_count         = static_cast<uint16_t>(std::min<uint32_t>(tok_end - task.lo, 65535u));
            cur.subtree_tok_begin = task.lo;
            cur.subtree_tok_end   = task.hi;
        }

        if (child_count > 0) {
            out.nodes.resize(static_cast<size_t>(child_start) + child_count);
            for (uint16_t ci = 0; ci < child_count; ++ci) {
                const uint32_t cidx = child_start + ci;
                const uint8_t  cb   = std::get<0>(groups[ci]);
                const uint32_t clo  = std::get<1>(groups[ci]);
                const uint32_t chi  = std::get<2>(groups[ci]);
                out.nodes[cidx].first_byte = cb;
                if (task.node_idx == 0u) {
                    out.root_child[cb] = static_cast<int32_t>(cidx);
                }
                queue.push_back(BuildTask{cidx, clo, chi, split_depth});
            }
        }
    }

    // Bottom-up O(N) pass to compute subtree_all_flags (since child_idx > parent_idx always)
    for (size_t i = out.nodes.size(); i-- > 0;) {
        TrieNode& n = out.nodes[i];
        uint16_t acc = 0xFFFFu;
        for (uint16_t ti = 0; ti < n.tok_count; ++ti) {
            acc &= spans_[static_cast<size_t>(out.sorted_tids[n.tok_start + ti])].flags;
        }
        for (uint16_t ci = 0; ci < n.child_count; ++ci) {
            acc &= out.nodes[n.child_start + ci].subtree_all_flags;
        }
        n.subtree_all_flags = (n.tok_count > 0 || n.child_count > 0) ? acc : 0u;
    }
}

std::string_view VocabIndex::token_bytes(int32_t tid) const noexcept {
    if (tid < 0 || tid >= vocab_size_) return {};
    const TokenSpan& sp = spans_[static_cast<size_t>(tid)];
    if (sp.len == 0) return {};
    return std::string_view(byte_pool_.data() + sp.off, sp.len);
}

uint16_t VocabIndex::token_flags(int32_t tid) const noexcept {
    if (tid < 0 || tid >= vocab_size_) return kTokNone;
    return spans_[static_cast<size_t>(tid)].flags;
}

bool VocabIndex::is_eos(int32_t tid) const noexcept {
    return (token_flags(tid) & kTokEos) != 0u;
}

bool VocabIndex::is_special(int32_t tid) const noexcept {
    return (token_flags(tid) & kTokSpecial) != 0u;
}

// ============================================================================
// CompiledGrammar Implementation
// ============================================================================
GrammarKind CompiledGrammar::kind() const noexcept {
    return impl_ ? impl_->spec.kind : GrammarKind::kNone;
}

const GrammarSpec& CompiledGrammar::spec() const noexcept {
    static const GrammarSpec kEmptySpec{};
    return impl_ ? impl_->spec : kEmptySpec;
}

size_t CompiledGrammar::state_count() const noexcept {
    return impl_ ? impl_->total_states : 0ULL;
}

bool CompiledGrammar::compile(const GrammarSpec& spec, CompiledGrammar& out, std::string* err) {
    auto ptr = compile(spec, err);
    if (!ptr) {
        out = CompiledGrammar{};
        return false;
    }
    out = *ptr;
    return true;
}

std::shared_ptr<const CompiledGrammar> CompiledGrammar::compile(const GrammarSpec& spec, std::string* err) {
    auto impl = std::make_shared<Impl>();
    impl->spec = spec;

    // Input size DoS guard
    const size_t wrapper_sz = spec.tool_call_prefix.size() + spec.tool_call_suffix.size() +
                              spec.forced_tool_name.size() + spec.tool_args_prefix.size();
    if (spec.schema_json.size() > kMaxInputBytes ||
        spec.regex_pattern.size() > kMaxInputBytes ||
        wrapper_sz > kMaxInputBytes)
    {
        if (err) *err = "Grammar specification exceeds maximum input size (256 KiB)";
        return nullptr;
    }
    size_t tools_total_sz = 0;
    for (const auto& t : spec.allowed_tools) {
        tools_total_sz += t.name.size() + t.schema_json.size();
        if (tools_total_sz > kMaxInputBytes) {
            if (err) *err = "Allowed tools schema input exceeds maximum input size (256 KiB)";
            return nullptr;
        }
    }

    switch (spec.kind) {
        case GrammarKind::kNone: {
            GrammarNode n;
            n.kind = NodeKind::kAny;
            if (!impl->alloc_node(std::move(n), impl->root_node, err)) return nullptr;
            break;
        }
        case GrammarKind::kJsonObject: {
            if (!impl->ensure_json_primitives(err)) return nullptr;
            if (spec.allow_whitespace) {
                impl->root_node = impl->node_json_obj;
            } else {
                GrammarNode n;
                n.kind          = NodeKind::kJsonObject;
                n.addl_mode     = AddlPropsMode::kAny;
                n.addl_val_node = impl->node_json_any;
                n.allow_ws      = false;
                if (!impl->alloc_node(std::move(n), impl->root_node, err)) return nullptr;
            }
            break;
        }
        case GrammarKind::kJsonSchema: {
            if (spec.schema_json.empty()) {
                if (err) *err = "Empty schema_json for kJsonSchema";
                return nullptr;
            }
            if (!impl->ensure_json_primitives(err)) return nullptr;
            json::JsonValue root;
            std::string perr;
            if (!json::parse(spec.schema_json.data(), spec.schema_json.size(), root, &perr)) {
                if (err) *err = "Malformed JSON schema: " + perr;
                return nullptr;
            }
            if (!root.is_object()) {
                if (err) *err = "Root JSON schema must be a JSON object";
                return nullptr;
            }
            if (!compile_schema_node(*impl, root, root, 0, spec.allow_whitespace, "", impl->root_node, err)) {
                return nullptr;
            }
            break;
        }
        case GrammarKind::kRegex: {
            ByteDfa dfa;
            RegexCompiler rc(spec.regex_pattern, /*json_string_mode=*/false, impl->remaining_budget());
            if (!rc.compile(dfa, err)) return nullptr;
            int32_t did = -1;
            if (!impl->add_dfa(std::move(dfa), did, err)) return nullptr;
            GrammarNode n;
            n.kind   = NodeKind::kDfa;
            n.dfa_id = did;
            if (!impl->alloc_node(std::move(n), impl->root_node, err)) return nullptr;
            break;
        }
        case GrammarKind::kToolCall: {
            if (!impl->ensure_json_primitives(err)) return nullptr;

            // Optional convenience: if allowed_tools is empty, forced_tool_name is empty,
            // and schema_json is a JSON array of tool descriptors [{"name":..., "parameters":...}],
            // parse it into effective_tools!
            std::vector<ToolSchemaSpec> effective_tools = spec.allowed_tools;
            bool schema_was_tool_array = false;
            if (effective_tools.empty() && spec.forced_tool_name.empty() && !spec.schema_json.empty()) {
                size_t p = 0;
                while (p < spec.schema_json.size() && is_json_ws(static_cast<uint8_t>(spec.schema_json[p]))) ++p;
                if (p < spec.schema_json.size() && spec.schema_json[p] == '[') {
                    json::JsonValue jarr;
                    std::string perr;
                    if (!json::parse(spec.schema_json.data(), spec.schema_json.size(), jarr, &perr) ||
                        !jarr.is_array() || jarr.aval.empty())
                    {
                        if (err) *err = "Invalid tool list JSON array in kToolCall: " + perr;
                        return nullptr;
                    }
                    schema_was_tool_array = true;
                    for (const auto& item : jarr.aval) {
                        const json::JsonValue* fn = item.get("function") ? item.get("function") : &item;
                        const auto* jn = fn->get("name");
                        if (!jn || !jn->is_string() || jn->sval.empty()) {
                            if (err) *err = "Tool descriptor missing valid 'name'";
                            return nullptr;
                        }
                        ToolSchemaSpec ts;
                        ts.name = jn->sval;
                        // Store raw sub-schema via re-compilation directly below if needed
                        effective_tools.push_back(std::move(ts));
                    }
                }
            }

            // Mode 1 & 2: Forced single tool name
            if (!spec.forced_tool_name.empty()) {
                std::string chosen_schema = spec.schema_json;
                if (!effective_tools.empty()) {
                    bool found = false;
                    for (const auto& t : effective_tools) {
                        if (t.name == spec.forced_tool_name) {
                            found = true;
                            if (chosen_schema.empty()) chosen_schema = t.schema_json;
                            break;
                        }
                    }
                    if (!found) {
                        if (err) *err = "forced_tool_name '" + spec.forced_tool_name +
                                        "' not found in allowed_tools";
                        return nullptr;
                    }
                }

                uint32_t args_node = 0;
                if (!compile_args_schema_str(*impl, chosen_schema, spec.allow_whitespace, args_node, err)) {
                    return nullptr;
                }

                std::string open_lit;
                std::string close_lit;
                if (spec.tool_args_prefix.empty()) {
                    open_lit = spec.tool_call_prefix + "{\"name\":\"";
                    json_escape_body(spec.forced_tool_name, open_lit);
                    open_lit += "\",\"arguments\":";
                    close_lit = "}" + spec.tool_call_suffix;
                } else {
                    open_lit  = spec.tool_call_prefix + spec.forced_tool_name + spec.tool_args_prefix;
                    close_lit = spec.tool_call_suffix;
                }

                std::vector<uint32_t> seq;
                if (!open_lit.empty()) {
                    uint32_t oid = 0;
                    if (!make_lit_node(*impl, open_lit, /*allow_special=*/true, oid, err)) return nullptr;
                    seq.push_back(oid);
                }
                seq.push_back(args_node);
                if (!close_lit.empty()) {
                    uint32_t cid = 0;
                    if (!make_lit_node(*impl, close_lit, /*allow_special=*/true, cid, err)) return nullptr;
                    seq.push_back(cid);
                }
                if (seq.size() == 1) {
                    impl->root_node = seq[0];
                } else {
                    GrammarNode sn;
                    sn.kind     = NodeKind::kSequence;
                    sn.children = std::move(seq);
                    if (!impl->alloc_node(std::move(sn), impl->root_node, err)) return nullptr;
                }
                break;
            }

            // Mode 3: tool_choice="required" across allowed_tools (1 or more tools)
            if (!effective_tools.empty()) {
                // If parsed from JSON array in schema_json, parse the array once to compile each tool's parameters
                json::JsonValue parsed_tool_arr;
                if (schema_was_tool_array) {
                    json::parse(spec.schema_json.data(), spec.schema_json.size(), parsed_tool_arr, nullptr);
                }

                std::vector<uint32_t> branches;
                branches.reserve(effective_tools.size());
                for (size_t i = 0; i < effective_tools.size(); ++i) {
                    const auto& t = effective_tools[i];
                    if (t.name.empty()) {
                        if (err) *err = "Allowed tool has empty name";
                        return nullptr;
                    }
                    uint32_t args_node = 0;
                    if (schema_was_tool_array) {
                        const json::JsonValue& item = parsed_tool_arr.aval[i];
                        const json::JsonValue* fn   = item.get("function") ? item.get("function") : &item;
                        const json::JsonValue* jp   = fn->get("parameters");
                        if (jp && jp->is_object()) {
                            if (!compile_schema_node(*impl, *jp, *jp, 0, spec.allow_whitespace, "", args_node, err)) {
                                return nullptr;
                            }
                        } else {
                            if (!compile_args_schema_str(*impl, "", spec.allow_whitespace, args_node, err)) {
                                return nullptr;
                            }
                        }
                    } else {
                        if (!compile_args_schema_str(*impl, t.schema_json, spec.allow_whitespace, args_node, err)) {
                            return nullptr;
                        }
                    }

                    std::string mid_lit;
                    if (spec.tool_args_prefix.empty()) {
                        json_escape_body(t.name, mid_lit);
                        mid_lit += "\",\"arguments\":";
                    } else {
                        mid_lit = t.name + spec.tool_args_prefix;
                    }
                    uint32_t mid_id = 0;
                    if (!make_lit_node(*impl, mid_lit, /*allow_special=*/true, mid_id, err)) return nullptr;

                    GrammarNode bseq;
                    bseq.kind     = NodeKind::kSequence;
                    bseq.children = {mid_id, args_node};
                    uint32_t bid = 0;
                    if (!impl->alloc_node(std::move(bseq), bid, err)) return nullptr;
                    branches.push_back(bid);
                }

                uint32_t body_node = 0;
                if (branches.size() == 1) {
                    body_node = branches[0];
                } else {
                    GrammarNode un;
                    un.kind      = NodeKind::kUnion;
                    un.children  = std::move(branches);
                    un.is_one_of = false;
                    if (!impl->alloc_node(std::move(un), body_node, err)) return nullptr;
                }

                const std::string open_lit = spec.tool_args_prefix.empty()
                    ? (spec.tool_call_prefix + "{\"name\":\"")
                    : spec.tool_call_prefix;
                const std::string close_lit = spec.tool_args_prefix.empty()
                    ? ("}" + spec.tool_call_suffix)
                    : spec.tool_call_suffix;

                std::vector<uint32_t> seq;
                if (!open_lit.empty()) {
                    uint32_t oid = 0;
                    if (!make_lit_node(*impl, open_lit, /*allow_special=*/true, oid, err)) return nullptr;
                    seq.push_back(oid);
                }
                seq.push_back(body_node);
                if (!close_lit.empty()) {
                    uint32_t cid = 0;
                    if (!make_lit_node(*impl, close_lit, /*allow_special=*/true, cid, err)) return nullptr;
                    seq.push_back(cid);
                }
                if (seq.size() == 1) {
                    impl->root_node = seq[0];
                } else {
                    GrammarNode sn;
                    sn.kind     = NodeKind::kSequence;
                    sn.children = std::move(seq);
                    if (!impl->alloc_node(std::move(sn), impl->root_node, err)) return nullptr;
                }
                break;
            }

            // Mode 4: Raw wrapper prefix + arguments schema + suffix
            uint32_t args_node = 0;
            if (!compile_args_schema_str(*impl, spec.schema_json, spec.allow_whitespace, args_node, err)) {
                return nullptr;
            }
            std::vector<uint32_t> seq;
            if (!spec.tool_call_prefix.empty()) {
                uint32_t pid = 0;
                if (!make_lit_node(*impl, spec.tool_call_prefix, /*allow_special=*/true, pid, err)) {
                    return nullptr;
                }
                seq.push_back(pid);
            }
            seq.push_back(args_node);
            if (!spec.tool_call_suffix.empty()) {
                uint32_t sid = 0;
                if (!make_lit_node(*impl, spec.tool_call_suffix, /*allow_special=*/true, sid, err)) {
                    return nullptr;
                }
                seq.push_back(sid);
            }
            if (seq.size() == 1) {
                impl->root_node = seq[0];
            } else {
                GrammarNode sn;
                sn.kind     = NodeKind::kSequence;
                sn.children = std::move(seq);
                if (!impl->alloc_node(std::move(sn), impl->root_node, err)) return nullptr;
            }
            break;
        }
        default:
            if (err) *err = "Unknown GrammarKind";
            return nullptr;
    }

    impl->finalize_first_bytes();
    return std::shared_ptr<const CompiledGrammar>(new CompiledGrammar(std::move(impl)));
}

// ============================================================================
// GrammarMatcher Implementation
// ============================================================================
GrammarMatcher::GrammarMatcher(const CompiledGrammar& grammar)
    : grammar_(grammar.impl())
{
    reset();
}

GrammarMatcher::GrammarMatcher(std::shared_ptr<const CompiledGrammar> grammar)
    : grammar_(grammar ? grammar->impl() : nullptr)
{
    reset();
}

void GrammarMatcher::reset() {
    if (!grammar_) {
        state_.reset();
        return;
    }
    auto st = std::make_shared<StateImpl>();
    StepCandidate init;
    init.thread.stack.push_back(make_initial_frame(*grammar_, grammar_->root_node));
    std::vector<StepCandidate> work, closed;
    work.push_back(std::move(init));
    epsilon_close_candidates(*grammar_, work, closed);
    filter_oneof_and_dedup(closed, st->threads);
    st->stuck = st->threads.empty();
    state_    = std::move(st);
}

GrammarKind GrammarMatcher::kind() const noexcept {
    return grammar_ ? grammar_->spec.kind : GrammarKind::kNone;
}

bool GrammarMatcher::can_terminate() const noexcept {
    if (!grammar_ || !state_) return true;
    return compute_can_terminate(*grammar_, *state_);
}

bool GrammarMatcher::is_terminated() const noexcept {
    if (!grammar_ || !state_) return true;
    if (state_->eos_accepted) return true;
    if (state_->stuck) return false;
    if (!compute_can_terminate(*grammar_, *state_)) return false;
    return !compute_allowed_bytes(*grammar_, *state_).any();
}

GrammarMatcher::Checkpoint GrammarMatcher::checkpoint() const {
    return Checkpoint{state_};
}

void GrammarMatcher::restore(const Checkpoint& cp) {
    if (cp.state) {
        state_ = cp.state;
    }
}

bool GrammarMatcher::advance_bytes(std::string_view bytes) {
    if (!grammar_ || !state_) return false;
    if (state_->eos_accepted || state_->stuck) return false;
    if (bytes.empty()) return true;

    // Atomic stepping: work on scratch copies so failure leaves `state_` untouched!
    StateImpl cur = *state_;
    StateImpl nxt;
    for (unsigned char b : bytes) {
        if (!step_state_byte(*grammar_, cur, b, /*require_allow_special=*/false, nxt)) {
            return false;
        }
        cur = std::move(nxt);
    }

    // Copy-On-Write commit (in-place when no external checkpoints hold state_)
    if (state_.use_count() == 1) {
        *const_cast<StateImpl*>(state_.get()) = std::move(cur);
    } else {
        state_ = std::make_shared<const StateImpl>(std::move(cur));
    }
    return true;
}

bool GrammarMatcher::advance_token(const VocabIndex& idx, int32_t tid) {
    if (!grammar_ || !state_ || !idx.is_built()) return false;
    if (tid < 0 || tid >= idx.vocab_size()) return false;
    if (state_->eos_accepted) return false;

    if (idx.is_eos(tid)) {
        if (!can_terminate() && !state_->stuck) return false;
        StateImpl nxt = *state_;
        nxt.eos_accepted = true;
        if (state_.use_count() == 1) {
            *const_cast<StateImpl*>(state_.get()) = std::move(nxt);
        } else {
            state_ = std::make_shared<const StateImpl>(std::move(nxt));
        }
        return true;
    }

    if (state_->stuck) return false;

    if (idx.is_special(tid)) {
        if (!state_allows_special_tokens(*grammar_, *state_)) return false;
        std::string_view piece;
        for (const auto& sp : idx.special_pieces()) {
            if (sp.tid == tid) { piece = sp.piece; break; }
        }
        if (piece.empty()) return false;
        StateImpl cur = *state_;
        StateImpl nxt;
        for (size_t i = 0; i < piece.size(); ++i) {
            if (!step_state_byte(*grammar_, cur, static_cast<unsigned char>(piece[i]), true, nxt)) {
                return false;
            }
            cur = std::move(nxt);
        }
        if (state_.use_count() == 1) {
            *const_cast<StateImpl*>(state_.get()) = std::move(cur);
        } else {
            state_ = std::make_shared<const StateImpl>(std::move(cur));
        }
        return true;
    }

    const std::string_view bytes = idx.token_bytes(tid);
    if (bytes.empty()) return false;
    return advance_bytes(bytes);
}

std::string GrammarMatcher::compute_jump_forward_bytes(size_t max_bytes) const {
    if (!grammar_ || !state_ || max_bytes == 0) return {};
    if (state_->eos_accepted || state_->stuck || state_->threads.empty()) return {};

    std::string out;
    out.reserve(std::min<size_t>(max_bytes, 128ULL));
    StateImpl cur = *state_;
    StateImpl nxt;

    for (size_t step = 0; step < max_bytes; ++step) {
        if (compute_can_terminate(*grammar_, cur)) break;
        const ByteSet allowed = compute_allowed_bytes(*grammar_, cur);
        if (allowed.count() != 1) break;
        const uint8_t b = static_cast<uint8_t>(allowed.first_bit());
        if (!step_state_byte(*grammar_, cur, b, /*require_allow_special=*/false, nxt)) break;
        out.push_back(static_cast<char>(b));
        cur = std::move(nxt);
    }
    return out;
}

int GrammarMatcher::verify_draft_tokens(const VocabIndex& idx,
                                        const int32_t* draft_ids,
                                        int k) const
{
    if (!grammar_ || !state_ || !idx.is_built() || !draft_ids || k <= 0) return 0;

    GrammarMatcher probe;
    probe.grammar_ = grammar_;
    probe.state_   = state_; // O(1) COW share; probe mutates its own copy on first advance!

    int accepted = 0;
    for (int i = 0; i < k; ++i) {
        if (!probe.advance_token(idx, draft_ids[i])) break;
        ++accepted;
    }
    return accepted;
}

void GrammarMatcher::fill_token_bitmask(const VocabIndex& idx,
                                        uint32_t* out_mask_words,
                                        int num_words) const
{
    if (!out_mask_words || num_words <= 0) return;
    std::memset(out_mask_words, 0, static_cast<size_t>(num_words) * sizeof(uint32_t));
    if (!idx.is_built()) return;

    const int eff_words = std::min(num_words, idx.num_words());
    if (eff_words <= 0) return;

    auto set_bit = [&](int32_t tid) noexcept {
        const int w = tid >> 5;
        if (tid >= 0 && w < eff_words) {
            out_mask_words[w] |= (1u << (tid & 31));
        }
    };

    auto allow_eos = [&]() noexcept -> bool {
        bool any = false;
        for (int32_t eid : idx.eos_ids()) {
            const int w = eid >> 5;
            if (eid >= 0 && w < eff_words) {
                out_mask_words[w] |= (1u << (eid & 31));
                any = true;
            }
        }
        return any;
    };

    auto ensure_non_zero = [&]() noexcept {
        for (int w = 0; w < eff_words; ++w) {
            if (out_mask_words[w] != 0u) return;
        }
        if (!allow_eos() && idx.vocab_size() > 0) {
            out_mask_words[0] |= 1u; // ultimate guard if tokenizer has no EOS ID
        }
    };

    if (!grammar_ || !state_) {
        std::memcpy(out_mask_words, idx.mask_all_valid().data(),
                    static_cast<size_t>(eff_words) * sizeof(uint32_t));
        allow_eos();
        ensure_non_zero();
        return;
    }

    if (state_->eos_accepted || state_->stuck || state_->threads.empty()) {
        allow_eos();
        ensure_non_zero();
        return;
    }

    const bool can_stop = compute_can_terminate(*grammar_, *state_);
    if (can_stop) allow_eos();

    // Fast Path 1: Unconstrained kNone / kAny
    if (state_->threads.size() == 1 && !state_->threads[0].stack.empty() &&
        grammar_->nodes[state_->threads[0].stack.back().node_id].kind == NodeKind::kAny)
    {
        std::memcpy(out_mask_words, idx.mask_all_valid().data(),
                    static_cast<size_t>(eff_words) * sizeof(uint32_t));
        allow_eos();
        ensure_non_zero();
        return;
    }

    // Fast Path 1b: Pure single-frame ByteDfa (100% of kRegex! Zero heap allocations!)
    if (state_->threads.size() == 1 && state_->threads[0].stack.size() == 1 &&
        grammar_->nodes[state_->threads[0].stack[0].node_id].kind == NodeKind::kDfa &&
        !grammar_->dfas[static_cast<size_t>(grammar_->nodes[state_->threads[0].stack[0].node_id].dfa_id)].allow_special)
    {
        const Frame& top = state_->threads[0].stack[0];
        const ByteDfa& dfa = grammar_->dfas[static_cast<size_t>(grammar_->nodes[top.node_id].dfa_id)];
        const uint16_t start_s = top.aux16;
        const auto& trie = idx.full_trie();
        if (!trie.nodes.empty() && start_s < dfa.num_states && dfa.has_outgoing[start_s]) {
            struct DfaDfsFrame {
                uint32_t node_idx;
                uint16_t dfa_state;
            };
            std::vector<DfaDfsFrame> dstack;
            dstack.reserve(256);

            const ByteSet root_al = dfa.allowed_bytes[start_s];
            for (int wi = 0; wi < 4; ++wi) {
                uint64_t m = root_al.w[static_cast<size_t>(wi)];
                while (m != 0ULL) {
                    const int b = (wi << 6) + std::countr_zero(m);
                    const int32_t cidx = trie.root_child[static_cast<size_t>(b)];
                    if (cidx >= 0) dstack.push_back(DfaDfsFrame{static_cast<uint32_t>(cidx), start_s});
                    m &= (m - 1ULL);
                }
            }

            const std::string& pool = idx.byte_pool();
            const auto& nodes       = trie.nodes;
            const auto& sorted_tids = trie.sorted_tids;
            const uint16_t stride   = dfa.num_classes;
            const uint16_t* trans   = dfa.trans.data();
            const uint8_t* b2c      = dfa.byte_to_class.data();

            while (!dstack.empty()) {
                const DfaDfsFrame df = dstack.back();
                dstack.pop_back();
                const VocabIndex::TrieNode& tn = nodes[df.node_idx];

                uint16_t s = df.dfa_state;
                const char* ep = pool.data() + tn.edge_off;
                for (uint16_t ei = 0; ei < tn.edge_len; ++ei) {
                    s = trans[static_cast<size_t>(s) * stride + b2c[static_cast<unsigned char>(ep[ei])]];
                    if (s == kDeadState) break;
                }
                if (s == kDeadState) continue;

                for (uint16_t ti = 0; ti < tn.tok_count; ++ti) {
                    set_bit(sorted_tids[tn.tok_start + ti]);
                }
                if (tn.child_count == 0 || !dfa.has_outgoing[s]) continue;

                const uint8_t sl = dfa.self_loop[s];
                uint16_t req_flag = kTokNone;
                if (sl & kSelfLoopAsciiStringSafe) req_flag = kTokAsciiStringSafe;
                else if (sl & kSelfLoopDigits)     req_flag = kTokDigits;
                else if (sl & kSelfLoopWhitespace) req_flag = kTokWhitespace;
                if (req_flag != kTokNone && (tn.subtree_all_flags & req_flag) == req_flag) {
                    for (uint32_t k = tn.subtree_tok_begin; k < tn.subtree_tok_end; ++k) {
                        set_bit(sorted_tids[k]);
                    }
                    continue;
                }

                const ByteSet& cal = dfa.allowed_bytes[s];
                for (uint16_t ci = 0; ci < tn.child_count; ++ci) {
                    const uint32_t cidx = tn.child_start + ci;
                    if (cal.test(nodes[cidx].first_byte)) {
                        dstack.push_back(DfaDfsFrame{cidx, s});
                    }
                }
            }
        }
        ensure_non_zero();
        return;
    }

    // Fast Path 2: Unrestricted open JSON string or object key at UTF-8 boundary
    // ORs precomputed mask_json_string_safe (~90% of vocab in 1.5us) and traverses
    // ONLY the compact residual non_string_safe_trie (~10% of vocab)!
    const VocabIndex::RadixTrie* trie = &idx.full_trie();
    const uint16_t root_loop_flag     = detect_subtree_self_loop_flag(*grammar_, *state_);
    if (root_loop_flag == kTokJsonStringSafe) {
        const auto& safe_mask = idx.mask_json_string_safe();
        for (int w = 0; w < eff_words; ++w) out_mask_words[w] |= safe_mask[static_cast<size_t>(w)];
        trie = &idx.non_string_safe_trie();
    }

    const ByteSet root_allowed = compute_allowed_bytes(*grammar_, *state_);

    // Iterative compressed radix-trie DFS with pre-allocated per-depth state buffers
    if (!trie->nodes.empty() && root_allowed.any()) {
        struct DfsFrame {
            uint32_t node_idx;
            uint32_t parent_depth;
        };

        std::vector<StateImpl> depth_states(32);
        depth_states[0] = *state_;
        StateImpl scratch;

        std::vector<DfsFrame> stack;
        stack.reserve(256);

        // Seed only root children whose lead byte is allowed!
        for (int wi = 0; wi < 4; ++wi) {
            uint64_t m = root_allowed.w[static_cast<size_t>(wi)];
            while (m != 0ULL) {
                const int b = (wi << 6) + std::countr_zero(m);
                const int32_t cidx = trie->root_child[static_cast<size_t>(b)];
                if (cidx >= 0) {
                    stack.push_back(DfsFrame{static_cast<uint32_t>(cidx), 0u});
                }
                m &= (m - 1ULL);
            }
        }

        const std::string& pool = idx.byte_pool();
        const auto& nodes       = trie->nodes;
        const auto& sorted_tids = trie->sorted_tids;

        while (!stack.empty()) {
            const DfsFrame df = stack.back();
            stack.pop_back();

            const VocabIndex::TrieNode& tn = nodes[df.node_idx];
            const uint32_t my_depth        = df.parent_depth + 1u;
            if (my_depth >= depth_states.size()) {
                depth_states.resize(static_cast<size_t>(my_depth) + 16ULL);
            }

            // Advance along compressed edge [edge_off .. edge_off + edge_len)
            bool ok = true;
            if (tn.edge_len > 0) {
                const char* ep = pool.data() + tn.edge_off;
                if (!step_state_byte(*grammar_, depth_states[df.parent_depth],
                                     static_cast<unsigned char>(ep[0]), false, depth_states[my_depth]))
                {
                    ok = false;
                }
                for (uint16_t ei = 1; ok && ei < tn.edge_len; ++ei) {
                    if (!step_state_byte(*grammar_, depth_states[my_depth],
                                         static_cast<unsigned char>(ep[ei]), false, scratch))
                    {
                        ok = false;
                    } else {
                        std::swap(depth_states[my_depth], scratch);
                    }
                }
            } else {
                depth_states[my_depth] = depth_states[df.parent_depth];
            }

            if (!ok) continue;

            // Emit all tokens terminating at this radix-trie node
            for (uint16_t ti = 0; ti < tn.tok_count; ++ti) {
                set_bit(sorted_tids[tn.tok_start + ti]);
            }
            if (tn.child_count == 0) continue;

            // Subtree self-loop short-circuit: emit entire subtree in a tight loop!
            const uint16_t loop_flag = detect_subtree_self_loop_flag(*grammar_, depth_states[my_depth]);
            if (loop_flag != kTokNone && (tn.subtree_all_flags & loop_flag) == loop_flag) {
                for (uint32_t k = tn.subtree_tok_begin; k < tn.subtree_tok_end; ++k) {
                    set_bit(sorted_tids[k]);
                }
                continue;
            }

            // Prune children by allowed next bytes
            const ByteSet child_allowed = compute_allowed_bytes(*grammar_, depth_states[my_depth]);
            if (!child_allowed.any()) continue;

            for (uint16_t ci = 0; ci < tn.child_count; ++ci) {
                const uint32_t cidx = tn.child_start + ci;
                if (child_allowed.test(nodes[cidx].first_byte)) {
                    stack.push_back(DfsFrame{cidx, my_depth});
                }
            }
        }
    }

    // Special token wrapper support for kToolCall (e.g. [TOOL_CALLS], [ARGS], <tool_call>, </tool_call>)
    if (state_allows_special_tokens(*grammar_, *state_) && !idx.special_pieces().empty()) {
        for (const auto& sp : idx.special_pieces()) {
            if (sp.piece.empty()) continue;
            if (!root_allowed.test(static_cast<unsigned char>(sp.piece[0]))) continue;
            StateImpl cur = *state_;
            StateImpl nxt;
            bool ok = true;
            for (size_t i = 0; i < sp.piece.size(); ++i) {
                if (!step_state_byte(*grammar_, cur, static_cast<unsigned char>(sp.piece[i]), true, nxt)) {
                    ok = false;
                    break;
                }
                cur = std::move(nxt);
            }
            if (ok) set_bit(sp.tid);
        }
    }

    // Fail-safe guarantee: NEVER return an all-zero mask
    ensure_non_zero();
}

} // namespace sybila::grammar
