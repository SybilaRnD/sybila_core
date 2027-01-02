#include "sybila/tokenizer.hpp"
#include "tokenizer_common.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <queue>
#include <string>
#include <string_view>
#include <vector>

namespace sybila {

namespace {

using tokenizer_detail::base64_decode;
using tokenizer_detail::decode_utf8_cp;
using tokenizer_detail::hash_bytes;
using tokenizer_detail::join_path;
using tokenizer_detail::read_file_to_string;
using ConfigJson = tokenizer_detail::StreamJson;

// ============================================================================
// Unicode Character Classifiers for Qwen4 / GPT-4 Pre-Tokenizer
// Pattern (from Qwen4 tokenizer_config.json):
//   (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}|
//    ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
// ============================================================================

inline bool is_newline(uint32_t cp) {
    return cp == '\r' || cp == '\n';
}

inline bool is_unicode_space(uint32_t cp) {
    if (cp <= 0x7Fu) {
        return cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == '\v' || cp == '\f';
    }
    return cp == 0x0085u || cp == 0x00A0u || cp == 0x1680u ||
           (cp >= 0x2000u && cp <= 0x200Au) || cp == 0x2028u || cp == 0x2029u ||
           cp == 0x202Fu || cp == 0x205Fu || cp == 0x3000u;
}

inline bool is_unicode_number(uint32_t cp) {
    if (cp >= '0' && cp <= '9') return true;
    if (cp < 0x80u) return false;
    if (cp == 0x00B2u || cp == 0x00B3u || cp == 0x00B9u || (cp >= 0x00BCu && cp <= 0x00BEu)) return true;
    if ((cp >= 0x0660u && cp <= 0x0669u) || (cp >= 0x06F0u && cp <= 0x06F9u)) return true;
    if ((cp >= 0x0966u && cp <= 0x096Fu) || (cp >= 0x09E6u && cp <= 0x09EFu) ||
        (cp >= 0x0A66u && cp <= 0x0A6Fu) || (cp >= 0x0AE6u && cp <= 0x0AEFu) ||
        (cp >= 0x0B66u && cp <= 0x0B6Fu) || (cp >= 0x0BE6u && cp <= 0x0BEFu) ||
        (cp >= 0x0C66u && cp <= 0x0C6Fu) || (cp >= 0x0CE6u && cp <= 0x0CEFu) ||
        (cp >= 0x0D66u && cp <= 0x0D6Fu) || (cp >= 0x0DE6u && cp <= 0x0DEFu)) return true;
    if ((cp >= 0x0E50u && cp <= 0x0E59u) || (cp >= 0x0ED0u && cp <= 0x0ED9u) ||
        (cp >= 0x0F20u && cp <= 0x0F33u) || (cp >= 0x1040u && cp <= 0x1049u) ||
        (cp >= 0x17E0u && cp <= 0x17E9u)) return true;
    if (cp == 0x2070u || (cp >= 0x2074u && cp <= 0x2079u) || (cp >= 0x2080u && cp <= 0x2089u)) return true;
    if ((cp >= 0x2150u && cp <= 0x2189u) || (cp >= 0x2460u && cp <= 0x249Bu) ||
        (cp >= 0x24EAu && cp <= 0x24FFu)) return true;
    if (cp == 0x3007u || (cp >= 0xFF10u && cp <= 0xFF19u) ||
        (cp >= 0x1D7CEu && cp <= 0x1D7FFu)) return true;
    return false;
}

inline bool is_unicode_mark(uint32_t cp) {
    if (cp < 0x300u) return false;
    return (cp >= 0x0300u && cp <= 0x036Fu) ||
           (cp >= 0x0483u && cp <= 0x0489u) ||
           (cp >= 0x0591u && cp <= 0x05BDu) || cp == 0x05BFu || cp == 0x05C1u || cp == 0x05C2u ||
           cp == 0x05C4u || cp == 0x05C5u || cp == 0x05C7u ||
           (cp >= 0x0610u && cp <= 0x061Au) || (cp >= 0x064Bu && cp <= 0x065Fu) || cp == 0x0670u ||
           (cp >= 0x06D6u && cp <= 0x06DCu) || (cp >= 0x06DFu && cp <= 0x06E4u) ||
           cp == 0x06E7u || cp == 0x06E8u || (cp >= 0x06EAu && cp <= 0x06EDu) ||
           (cp >= 0x0900u && cp <= 0x0903u) || (cp >= 0x093Au && cp <= 0x094Fu) ||
           (cp >= 0x0951u && cp <= 0x0957u) || (cp >= 0x0962u && cp <= 0x0963u) ||
           (cp >= 0x0981u && cp <= 0x0983u) || cp == 0x09BCu || (cp >= 0x09BEu && cp <= 0x09CDu) ||
           cp == 0x09D7u || (cp >= 0x09E2u && cp <= 0x09E3u) ||
           (cp >= 0x0A01u && cp <= 0x0A03u) || (cp >= 0x0A3Cu && cp <= 0x0A51u) ||
           (cp >= 0x0A70u && cp <= 0x0A71u) ||
           (cp >= 0x0A81u && cp <= 0x0A83u) || (cp >= 0x0ABCu && cp <= 0x0ACDu) ||
           (cp >= 0x0B01u && cp <= 0x0B03u) || (cp >= 0x0B3Cu && cp <= 0x0B57u) ||
           cp == 0x0B82u || (cp >= 0x0BBEu && cp <= 0x0BCDu) || cp == 0x0BD7u ||
           (cp >= 0x0C00u && cp <= 0x0C04u) || (cp >= 0x0C3Eu && cp <= 0x0C56u) ||
           (cp >= 0x0C81u && cp <= 0x0C83u) || (cp >= 0x0CBCu && cp <= 0x0CD6u) ||
           (cp >= 0x0D00u && cp <= 0x0D03u) || (cp >= 0x0D3Bu && cp <= 0x0D4Du) || cp == 0x0D57u ||
           (cp >= 0x0D81u && cp <= 0x0D83u) || (cp >= 0x0DCAu && cp <= 0x0DDFu) ||
           (cp >= 0x0DF2u && cp <= 0x0DF3u) ||
           cp == 0x0E31u || (cp >= 0x0E34u && cp <= 0x0E3Au) || (cp >= 0x0E47u && cp <= 0x0E4Eu) ||
           cp == 0x0EB1u || (cp >= 0x0EB4u && cp <= 0x0EBCu) || (cp >= 0x0EC8u && cp <= 0x0ECEu) ||
           (cp >= 0x0F18u && cp <= 0x0F19u) || cp == 0x0F35u || cp == 0x0F37u || cp == 0x0F39u ||
           (cp >= 0x0F3Eu && cp <= 0x0F3Fu) || (cp >= 0x0F71u && cp <= 0x0F84u) ||
           (cp >= 0x0F86u && cp <= 0x0F87u) || (cp >= 0x0F8Du && cp <= 0x0FBCu) ||
           (cp >= 0x102Bu && cp <= 0x103Eu) || (cp >= 0x1056u && cp <= 0x1059u) ||
           (cp >= 0x105Eu && cp <= 0x1060u) || (cp >= 0x1062u && cp <= 0x1064u) ||
           (cp >= 0x1067u && cp <= 0x106Du) || (cp >= 0x1071u && cp <= 0x1074u) ||
           (cp >= 0x1082u && cp <= 0x108Du) ||
           (cp >= 0x1712u && cp <= 0x1715u) || (cp >= 0x17B4u && cp <= 0x17D3u) || cp == 0x17DDu ||
           (cp >= 0x1AB0u && cp <= 0x1AFFu) ||
           (cp >= 0x1DC0u && cp <= 0x1DFFu) ||
           (cp >= 0x20D0u && cp <= 0x20FFu) ||
           cp == 0x3099u || cp == 0x309Au ||
           (cp >= 0xFE00u && cp <= 0xFE0Fu) ||
           (cp >= 0xFE20u && cp <= 0xFE2Fu) ||
           (cp >= 0xE0100u && cp <= 0xE01EFu);
}

inline bool is_unicode_letter(uint32_t cp) {
    if (cp < 0x80u) {
        return (cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z');
    }
    if ((cp >= 0x00C0u && cp <= 0x00D6u) || (cp >= 0x00D8u && cp <= 0x00F6u) ||
        (cp >= 0x00F8u && cp <= 0x02AFu) || (cp >= 0x02B0u && cp <= 0x02C1u) ||
        (cp >= 0x02C6u && cp <= 0x02D1u) || (cp >= 0x02E0u && cp <= 0x02E4u)) {
        return true;
    }
    if ((cp >= 0x0370u && cp <= 0x0377u) || (cp >= 0x037Au && cp <= 0x037Du) || cp == 0x037Fu ||
        cp == 0x0386u || (cp >= 0x0388u && cp <= 0x038Au) || cp == 0x038Cu ||
        (cp >= 0x038Eu && cp <= 0x03A1u) || (cp >= 0x03A3u && cp <= 0x03F5u) ||
        (cp >= 0x03F7u && cp <= 0x03FFu) ||
        (cp >= 0x0400u && cp <= 0x0481u) || (cp >= 0x048Au && cp <= 0x052Fu) ||
        (cp >= 0x0531u && cp <= 0x0556u) || (cp >= 0x0560u && cp <= 0x0588u) ||
        (cp >= 0x05D0u && cp <= 0x05EAu) || (cp >= 0x05EFu && cp <= 0x05F2u) ||
        (cp >= 0x0620u && cp <= 0x064Au) || (cp >= 0x066Eu && cp <= 0x066Fu) ||
        (cp >= 0x0671u && cp <= 0x06D3u) || cp == 0x06D5u || (cp >= 0x06E5u && cp <= 0x06E6u) ||
        (cp >= 0x06EEu && cp <= 0x06EFu) || (cp >= 0x06FAu && cp <= 0x06FCu) || cp == 0x06FFu ||
        (cp >= 0x0750u && cp <= 0x077Fu) || (cp >= 0x08A0u && cp <= 0x08FFu) ||
        (cp >= 0x0904u && cp <= 0x0939u) || cp == 0x093Du || cp == 0x0950u ||
        (cp >= 0x0958u && cp <= 0x0961u) || (cp >= 0x0971u && cp <= 0x0980u) ||
        (cp >= 0x0985u && cp <= 0x09B9u) || cp == 0x09BDu || cp == 0x09CEu ||
        (cp >= 0x09DCu && cp <= 0x09DFu) || (cp >= 0x09F0u && cp <= 0x09F1u) ||
        (cp >= 0x0A05u && cp <= 0x0A39u) || (cp >= 0x0A59u && cp <= 0x0A5Eu) ||
        (cp >= 0x0A72u && cp <= 0x0A74u) || (cp >= 0x0A85u && cp <= 0x0AB9u) ||
        cp == 0x0ABDu || cp == 0x0AD0u || (cp >= 0x0AE0u && cp <= 0x0AE1u) ||
        (cp >= 0x0B05u && cp <= 0x0B39u) || cp == 0x0B3Du || (cp >= 0x0B5Cu && cp <= 0x0B61u) ||
        cp == 0x0B71u || (cp >= 0x0B83u && cp <= 0x0BB9u) || cp == 0x0BD0u ||
        (cp >= 0x0C05u && cp <= 0x0C39u) || cp == 0x0C3Du || (cp >= 0x0C58u && cp <= 0x0C61u) ||
        (cp >= 0x0C85u && cp <= 0x0CB9u) || cp == 0x0CBDu || cp == 0x0CDEu ||
        (cp >= 0x0CE0u && cp <= 0x0CE1u) || (cp >= 0x0D05u && cp <= 0x0D3Au) ||
        cp == 0x0D3Du || cp == 0x0D4Eu || (cp >= 0x0D54u && cp <= 0x0D61u) ||
        (cp >= 0x0D7Au && cp <= 0x0D7Fu) || (cp >= 0x0D85u && cp <= 0x0DC6u) ||
        (cp >= 0x0E01u && cp <= 0x0E30u) || (cp >= 0x0E32u && cp <= 0x0E33u) ||
        (cp >= 0x0E40u && cp <= 0x0E46u) || (cp >= 0x0E81u && cp <= 0x0EB0u) ||
        (cp >= 0x0EB2u && cp <= 0x0EB3u) || cp == 0x0EBDu || (cp >= 0x0EC0u && cp <= 0x0EC6u) ||
        (cp >= 0x0EDCu && cp <= 0x0EDFu) || cp == 0x0F00u || (cp >= 0x0F40u && cp <= 0x0F6Cu) ||
        (cp >= 0x0F88u && cp <= 0x0F8Cu) || (cp >= 0x1000u && cp <= 0x102Au) || cp == 0x103Fu ||
        (cp >= 0x1050u && cp <= 0x1055u) || (cp >= 0x105Au && cp <= 0x105Du) || cp == 0x1061u ||
        (cp >= 0x1065u && cp <= 0x1066u) || (cp >= 0x106Eu && cp <= 0x1070u) ||
        (cp >= 0x1075u && cp <= 0x1081u) || cp == 0x108Eu ||
        (cp >= 0x10A0u && cp <= 0x10FFu) || (cp >= 0x1100u && cp <= 0x11FFu) ||
        (cp >= 0x1200u && cp <= 0x137Fu) || (cp >= 0x13A0u && cp <= 0x13FDu) ||
        (cp >= 0x1780u && cp <= 0x17B3u) || cp == 0x17D7u || cp == 0x17DCu ||
        (cp >= 0x1E00u && cp <= 0x1EFFu) || (cp >= 0x1F00u && cp <= 0x1FFFu)) {
        return true;
    }
    if (cp == 0x3005u || cp == 0x3006u || (cp >= 0x3031u && cp <= 0x3035u) ||
        (cp >= 0x303Bu && cp <= 0x303Cu) || (cp >= 0x3041u && cp <= 0x3096u) ||
        (cp >= 0x309Du && cp <= 0x309Fu) || (cp >= 0x30A1u && cp <= 0x30FAu) ||
        cp == 0x30FCu || (cp >= 0x30FDu && cp <= 0x30FFu) ||
        (cp >= 0x3105u && cp <= 0x312Fu) || (cp >= 0x3131u && cp <= 0x318Eu) ||
        (cp >= 0x3400u && cp <= 0x4DBFu) || (cp >= 0x4E00u && cp <= 0x9FFFu) ||
        (cp >= 0xAC00u && cp <= 0xD7AFu) || (cp >= 0xF900u && cp <= 0xFAFFu) ||
        (cp >= 0xFF21u && cp <= 0xFF3Au) || (cp >= 0xFF41u && cp <= 0xFF5Au) ||
        (cp >= 0xFF66u && cp <= 0xFFDCu) || (cp >= 0x1D400u && cp <= 0x1D7CBu) ||
        (cp >= 0x20000u && cp <= 0x323AFu)) {
        return true;
    }
    return false;
}

inline bool is_letter_or_mark(uint32_t cp) {
    return is_unicode_letter(cp) || is_unicode_mark(cp);
}

inline size_t match_english_contraction(const uint8_t* s, size_t len, size_t pos) {
    if (s[pos] != '\'' || pos + 1 >= len) return 0;
    auto lower = [](uint8_t c) -> uint8_t {
        return (c >= 'A' && c <= 'Z') ? static_cast<uint8_t>(c + 32) : c;
    };
    uint8_t c1 = lower(s[pos + 1]);
    if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') return 2;
    if (pos + 2 < len) {
        uint8_t c2 = lower(s[pos + 2]);
        if ((c1 == 'r' && c2 == 'e') ||
            (c1 == 'v' && c2 == 'e') ||
            (c1 == 'l' && c2 == 'l')) {
            return 3;
        }
    }
    return 0;
}

size_t next_qwen4_pretoken_end(const uint8_t* s, size_t len, size_t pos) {
    // Branch 1: (?i:'s|'t|'re|'ve|'m|'ll|'d)
    if (size_t cl = match_english_contraction(s, len, pos)) {
        return pos + cl;
    }

    uint32_t cp0 = 0;
    size_t len0 = 0;
    decode_utf8_cp(s, len, pos, cp0, len0);

    // Branch 2: [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
    if (is_letter_or_mark(cp0)) {
        size_t p = pos + len0;
        while (p < len) {
            uint32_t cp = 0; size_t cl = 0;
            decode_utf8_cp(s, len, p, cp, cl);
            if (!is_letter_or_mark(cp)) break;
            p += cl;
        }
        return p;
    }
    if (!is_newline(cp0) && !is_unicode_letter(cp0) && !is_unicode_number(cp0) && pos + len0 < len) {
        uint32_t cp1 = 0; size_t len1 = 0;
        decode_utf8_cp(s, len, pos + len0, cp1, len1);
        if (is_letter_or_mark(cp1)) {
            size_t p = pos + len0 + len1;
            while (p < len) {
                uint32_t cp = 0; size_t cl = 0;
                decode_utf8_cp(s, len, p, cp, cl);
                if (!is_letter_or_mark(cp)) break;
                p += cl;
            }
            return p;
        }
    }

    // Branch 3: \p{N} (single digit)
    if (is_unicode_number(cp0)) {
        return pos + len0;
    }

    // Branch 4:  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
    auto is_punct_other = [](uint32_t cp) -> bool {
        return !is_unicode_space(cp) && !is_letter_or_mark(cp) && !is_unicode_number(cp);
    };
    size_t p4 = pos;
    bool matched4 = false;
    if (cp0 == ' ' && pos + len0 < len) {
        uint32_t cp1 = 0; size_t len1 = 0;
        decode_utf8_cp(s, len, pos + len0, cp1, len1);
        if (is_punct_other(cp1)) {
            p4 = pos + len0 + len1;
            matched4 = true;
        }
    } else if (is_punct_other(cp0)) {
        p4 = pos + len0;
        matched4 = true;
    }
    if (matched4) {
        while (p4 < len) {
            uint32_t cp = 0; size_t cl = 0;
            decode_utf8_cp(s, len, p4, cp, cl);
            if (!is_punct_other(cp)) break;
            p4 += cl;
        }
        while (p4 < len && (s[p4] == '\r' || s[p4] == '\n')) ++p4;
        return p4;
    }

    // Branches 5, 6, 7: \s*[\r\n]+ | \s+(?!\S) | \s+
    if (is_unicode_space(cp0)) {
        size_t ws_end = pos;
        size_t last_nl_end = 0;
        size_t last_ws_start = pos;
        size_t ws_count = 0;
        while (ws_end < len) {
            uint32_t cp = 0; size_t cl = 0;
            decode_utf8_cp(s, len, ws_end, cp, cl);
            if (!is_unicode_space(cp)) break;
            last_ws_start = ws_end;
            ws_end += cl;
            ++ws_count;
            if (is_newline(cp)) last_nl_end = ws_end;
        }
        if (last_nl_end > pos) return last_nl_end;
        if (ws_end == len) return ws_end;
        if (ws_count > 1) return last_ws_start;
        return ws_end;
    }

    return pos + len0;
}

} // namespace

// ============================================================================
// TiktokenTokenizer Implementation (Upgraded to O(L log L) Heap BPE!)
// ============================================================================

void TiktokenTokenizer::clear() {
    loaded_ = false;
    num_base_tokens_ = 0;
    byte_pool_.clear();
    id_spans_.clear();
    is_special_.clear();
    ht_ids_.clear();
    ht_mask_ = 0;
    special_list_.clear();
    special_map_.clear();
    for (auto& b : special_buckets_) b.clear();
    eos_id_ = kQwen4DefaultEosId;
    pad_id_ = kQwen4DefaultEosId;
    im_start_id_ = kQwen4DefaultImStartId;
    im_end_id_ = kQwen4DefaultImEndId;
    think_start_id_ = -1;
    think_end_id_ = -1;
    tool_call_start_id_ = -1;
    tool_call_end_id_ = -1;
    image_pad_id_ = kQwen4DefaultImagePadId;
}

void TiktokenTokenizer::register_token_bytes(int32_t id, const uint8_t* data, size_t len) {
    if (id < 0 || id > 10000000) return;
    size_t uid = static_cast<size_t>(id);
    if (uid >= id_spans_.size()) {
        id_spans_.resize(uid + 1);
        is_special_.resize(uid + 1, 0);
    }
    uint32_t off = static_cast<uint32_t>(byte_pool_.size());
    if (len > 0) {
        byte_pool_.insert(byte_pool_.end(), data, data + len);
    }
    id_spans_[uid] = Span{off, static_cast<uint32_t>(len)};
}

void TiktokenTokenizer::register_special(const std::string& content, int32_t id, bool true_special) {
    if (content.empty() || id < 0) return;
    register_token_bytes(id, reinterpret_cast<const uint8_t*>(content.data()), content.size());
    is_special_[static_cast<size_t>(id)] = true_special ? 1u : 0u;
    special_map_[content] = id;

    if (content == "<|endoftext|>") { eos_id_ = id; pad_id_ = id; }
    else if (content == "<|im_start|>") im_start_id_ = id;
    else if (content == "<|im_end|>") im_end_id_ = id;
    else if (content == "<think>") think_start_id_ = id;
    else if (content == "</think>") think_end_id_ = id;
    else if (content == "<tool_call>") tool_call_start_id_ = id;
    else if (content == "</tool_call>") tool_call_end_id_ = id;
    else if (content == "<|image_pad|>") image_pad_id_ = id;
}

void TiktokenTokenizer::build_base_hash_table() {
    size_t cap = 64;
    size_t target = static_cast<size_t>(num_base_tokens_) * 2 + 32;
    while (cap < target) cap <<= 1;
    ht_ids_.assign(cap, -1);
    ht_mask_ = static_cast<uint32_t>(cap - 1);

    for (size_t id = 0; id < id_spans_.size(); ++id) {
        const Span& sp = id_spans_[id];
        if (!sp.valid() || is_special_[id]) continue;
        const char* p = reinterpret_cast<const char*>(byte_pool_.data() + sp.off);
        uint32_t slot = static_cast<uint32_t>(hash_bytes(p, sp.len)) & ht_mask_;
        while (ht_ids_[slot] >= 0) {
            const Span& csp = id_spans_[static_cast<size_t>(ht_ids_[slot])];
            if (csp.len == sp.len &&
                (sp.len == 0 || std::memcmp(byte_pool_.data() + csp.off, p, sp.len) == 0)) {
                break;
            }
            slot = (slot + 1u) & ht_mask_;
        }
        if (ht_ids_[slot] < 0) ht_ids_[slot] = static_cast<int32_t>(id);
    }
}

void TiktokenTokenizer::finalize_special_index() {
    special_list_.clear();
    special_list_.reserve(special_map_.size());
    for (const auto& kv : special_map_) {
        special_list_.emplace_back(kv.first, kv.second);
    }
    std::sort(special_list_.begin(), special_list_.end(),
              [](const auto& a, const auto& b) {
                  if (a.first.size() != b.first.size()) return a.first.size() > b.first.size();
                  return a.second < b.second;
              });
    for (auto& b : special_buckets_) b.clear();
    for (size_t i = 0; i < special_list_.size(); ++i) {
        special_buckets_[static_cast<uint8_t>(special_list_[i].first[0])].push_back(i);
    }
}

bool TiktokenTokenizer::load(const std::string& model_dir) {
    static constexpr const char* kTiktokenNames[] = {
        "tiktoken.model", "qwen.tiktoken", "tokenizer.model"
    };
    std::string tiktoken_path;
    for (const char* name : kTiktokenNames) {
        std::string cand = join_path(model_dir, name);
        std::ifstream test(cand, std::ios::binary);
        if (test.good()) { tiktoken_path = cand; break; }
    }
    if (tiktoken_path.empty()) {
        std::fprintf(stderr, "[tiktoken] ERROR: tiktoken.model not found in %s\n", model_dir.c_str());
        return false;
    }

    std::string cfg_path = join_path(model_dir, "tokenizer_config.json");
    {
        std::ifstream test(cfg_path, std::ios::binary);
        if (!test.good()) cfg_path.clear();
    }
    return load_files(tiktoken_path, cfg_path);
}

bool TiktokenTokenizer::load_files(const std::string& tiktoken_path,
                                   const std::string& config_json_path) {
    std::string tk_buf;
    if (!read_file_to_string(tiktoken_path, tk_buf)) {
        std::fprintf(stderr, "[tiktoken] ERROR: Failed to read %s\n", tiktoken_path.c_str());
        return false;
    }
    std::string cfg_buf;
    if (!config_json_path.empty() && !read_file_to_string(config_json_path, cfg_buf)) {
        cfg_buf.clear();
    }
    return load_from_memory(tk_buf, cfg_buf);
}

bool TiktokenTokenizer::load_from_memory(const std::string& tiktoken_content,
                                         const std::string& config_json_content) {
    clear();
    byte_pool_.reserve(tiktoken_content.size());
    id_spans_.reserve(kQwen4DefaultVocabSize);
    is_special_.reserve(kQwen4DefaultVocabSize);

    std::vector<uint8_t> decoded;
    decoded.reserve(64);

    const char* p = tiktoken_content.data();
    const char* end = p + tiktoken_content.size();
    int32_t parsed_base = 0;

    while (p < end) {
        const char* line_end = static_cast<const char*>(std::memchr(p, '\n', static_cast<size_t>(end - p)));
        const char* next_p = line_end ? (line_end + 1) : end;
        size_t line_len = static_cast<size_t>((line_end ? line_end : end) - p);
        while (line_len > 0 && (p[line_len - 1] == '\r' || p[line_len - 1] == ' ' || p[line_len - 1] == '\t')) {
            --line_len;
        }
        if (line_len > 0) {
            const char* sp = static_cast<const char*>(std::memchr(p, ' ', line_len));
            if (!sp) { clear(); return false; }
            std::string_view b64(p, static_cast<size_t>(sp - p));
            const char* rank_str = sp + 1;
            while (rank_str < p + line_len && *rank_str == ' ') ++rank_str;
            char* ep = nullptr;
            long rank = std::strtol(rank_str, &ep, 10);
            if (ep == rank_str || rank < 0 || rank > 10000000L) { clear(); return false; }
            if (!base64_decode(b64, decoded)) { clear(); return false; }
            register_token_bytes(static_cast<int32_t>(rank), decoded.data(), decoded.size());
            ++parsed_base;
        }
        p = next_p;
    }

    if (parsed_base == 0) { clear(); return false; }
    num_base_tokens_ = parsed_base;
    build_base_hash_table();

    bool parsed_added = false;
    std::string eos_name;
    if (!config_json_content.empty()) {
        ConfigJson js{config_json_content.data(), config_json_content.size(), 0};
        if (js.consume('{')) {
            js.skip_ws();
            if (js.i < js.n && js.s[js.i] != '}') {
                std::string k, id_k, fk, content;
                while (true) {
                    if (!js.parse_string(k) || !js.consume(':')) break;
                    if (k == "added_tokens_decoder") {
                        if (!js.consume('{')) break;
                        js.skip_ws();
                        if (js.i < js.n && js.s[js.i] != '}') {
                            while (true) {
                                if (!js.parse_string(id_k) || !js.consume(':')) break;
                                char* ep = nullptr;
                                long tid = std::strtol(id_k.c_str(), &ep, 10);
                                if (!js.consume('{')) break;
                                content.clear();
                                bool is_spec = true;
                                js.skip_ws();
                                if (js.i < js.n && js.s[js.i] != '}') {
                                    while (true) {
                                        if (!js.parse_string(fk) || !js.consume(':')) break;
                                        if (fk == "content") {
                                            if (!js.parse_string(content)) break;
                                        } else if (fk == "special") {
                                            if (!js.parse_bool(is_spec)) break;
                                        } else {
                                            if (!js.skip_value()) break;
                                        }
                                        js.skip_ws();
                                        if (js.i < js.n && js.s[js.i] == ',') { ++js.i; continue; }
                                        if (js.i < js.n && js.s[js.i] == '}') { ++js.i; break; }
                                        break;
                                    }
                                } else {
                                    (void)js.consume('}');
                                }
                                if (ep != id_k.c_str() && tid >= 0 && tid <= 10000000L && !content.empty()) {
                                    register_special(content, static_cast<int32_t>(tid), is_spec);
                                    parsed_added = true;
                                }
                                js.skip_ws();
                                if (js.i < js.n && js.s[js.i] == ',') { ++js.i; continue; }
                                if (js.i < js.n && js.s[js.i] == '}') { ++js.i; break; }
                                break;
                            }
                        } else {
                            (void)js.consume('}');
                        }
                    } else if (k == "eos_token") {
                        js.skip_ws();
                        if (js.i < js.n && js.s[js.i] == '"') {
                            (void)js.parse_string(eos_name);
                        } else if (js.i < js.n && js.s[js.i] == '{') {
                            ++js.i;
                            js.skip_ws();
                            if (js.i < js.n && js.s[js.i] != '}') {
                                while (true) {
                                    if (!js.parse_string(fk) || !js.consume(':')) break;
                                    if (fk == "content") (void)js.parse_string(eos_name);
                                    else if (!js.skip_value()) break;
                                    js.skip_ws();
                                    if (js.i < js.n && js.s[js.i] == ',') { ++js.i; continue; }
                                    if (js.i < js.n && js.s[js.i] == '}') { ++js.i; break; }
                                    break;
                                }
                            } else {
                                (void)js.consume('}');
                            }
                        } else {
                            (void)js.skip_value();
                        }
                    } else {
                        if (!js.skip_value()) break;
                    }
                    js.skip_ws();
                    if (js.i < js.n && js.s[js.i] == ',') { ++js.i; continue; }
                    if (js.i < js.n && js.s[js.i] == '}') { ++js.i; break; }
                    break;
                }
            }
        }
    }

    if (!eos_name.empty()) {
        auto it = special_map_.find(eos_name);
        if (it != special_map_.end()) eos_id_ = it->second;
    }

    if (!parsed_added) {
        // Fallback core Qwen4 special tokens when tokenizer_config.json is absent
        struct FallbackSp { const char* tok; int32_t id; };
        static constexpr FallbackSp kCoreSp[] = {
            {"<|endoftext|>",     248044},
            {"<|im_start|>",      248045},
            {"<|im_end|>",        248046},
            {"<|vision_start|>",  248053},
            {"<|vision_end|>",    248054},
            {"<|vision_pad|>",    248055},
            {"<|image_pad|>",     248056},
            {"<|video_pad|>",     248057},
            {"<tool_call>",       248058},
            {"</tool_call>",      248059},
            {"<tool_response>",   248066},
            {"</tool_response>",  248067},
            {"<think>",           248068},
            {"</think>",          248069},
            {"<|audio_start|>",   248070},
            {"<|audio_end|>",     248071},
            {"<|audio_pad|>",     248076},
        };
        for (const auto& sp : kCoreSp) {
            if (special_map_.find(sp.tok) == special_map_.end()) {
                register_special(sp.tok, sp.id, true);
            }
        }
    }

    // Official Qwen4Tokenizer pads 248044 base + 276 special/reserved slots -> 248320 vocab_size
    if (num_base_tokens_ == kQwen4DefaultEosId) {
        constexpr int32_t kFinalVocab = kQwen4DefaultVocabSize; // 248320
        for (int32_t tid = num_base_tokens_; tid < kFinalVocab; ++tid) {
            const size_t uid = static_cast<size_t>(tid);
            if (uid >= id_spans_.size() || !id_spans_[uid].valid()) {
                register_special("<|reserved_token_" + std::to_string(tid) + "|>", tid, true);
            }
        }
    }

    finalize_special_index();
    loaded_ = true;
    return true;
}

int32_t TiktokenTokenizer::find_base_token(const char* data, size_t len) const {
    if (ht_ids_.empty()) return -1;
    uint32_t slot = static_cast<uint32_t>(hash_bytes(data, len)) & ht_mask_;
    while (true) {
        int32_t id = ht_ids_[slot];
        if (id < 0) return -1;
        const Span& sp = id_spans_[static_cast<size_t>(id)];
        if (sp.len == len &&
            (len == 0 || std::memcmp(byte_pool_.data() + sp.off, data, len) == 0)) {
            return id;
        }
        slot = (slot + 1u) & ht_mask_;
    }
}

void TiktokenTokenizer::bpe_encode_piece(const char* chunk, size_t len,
                                         std::vector<int32_t>& out) const {
    tokenizer_detail::bpe_encode_rank_based</*ByteFallback=*/false>(
        chunk, len, 0, out,
        [this](const char* p, size_t n) { return find_base_token(p, n); });
}

void TiktokenTokenizer::encode_plain_segment(std::string_view seg, std::vector<int32_t>& out) const {
    const auto* s = reinterpret_cast<const uint8_t*>(seg.data());
    const size_t len = seg.size();
    size_t pos = 0;
    while (pos < len) {
        size_t next = next_qwen4_pretoken_end(s, len, pos);
        if (next <= pos) next = pos + 1;
        bpe_encode_piece(seg.data() + pos, next - pos, out);
        pos = next;
    }
}

std::vector<int32_t> TiktokenTokenizer::encode(std::string_view text,
                                               bool add_bos,
                                               bool add_eos,
                                               bool allow_special) const {
    std::vector<int32_t> ids;
    if (!loaded_) return ids;
    ids.reserve(text.size() / 3 + 8);
    if (add_bos && bos_id() >= 0) ids.push_back(bos_id());

    tokenizer_detail::encode_with_special_buckets(
        text, allow_special, special_list_, special_buckets_, ids,
        [this](std::string_view seg, std::vector<int32_t>& dst) { encode_plain_segment(seg, dst); });

    if (add_eos && eos_id_ >= 0) ids.push_back(eos_id_);
    return ids;
}

std::string TiktokenTokenizer::decode_token_bytes(int32_t id, bool skip_special_tokens) const {
    if (id < 0 || static_cast<size_t>(id) >= id_spans_.size()) return {};
    if (skip_special_tokens && is_special_[static_cast<size_t>(id)]) return {};
    const Span& sp = id_spans_[static_cast<size_t>(id)];
    if (!sp.valid() || sp.len == 0) return {};
    return std::string(reinterpret_cast<const char*>(byte_pool_.data() + sp.off), sp.len);
}

std::string TiktokenTokenizer::decode(const std::vector<int32_t>& ids,
                                      bool skip_special_tokens) const {
    std::string out;
    out.reserve(ids.size() * 4);
    for (int32_t id : ids) {
        if (id < 0 || static_cast<size_t>(id) >= id_spans_.size()) continue;
        if (skip_special_tokens && is_special_[static_cast<size_t>(id)]) continue;
        const Span& sp = id_spans_[static_cast<size_t>(id)];
        if (!sp.valid() || sp.len == 0) continue;
        out.append(reinterpret_cast<const char*>(byte_pool_.data() + sp.off), sp.len);
    }
    return out;
}

int32_t TiktokenTokenizer::special_token_id(std::string_view tok) const {
    auto it = special_map_.find(std::string(tok));
    return (it == special_map_.end()) ? -1 : it->second;
}

bool TiktokenTokenizer::is_special_token(int32_t id) const {
    if (id < 0 || static_cast<size_t>(id) >= is_special_.size()) return false;
    return is_special_[static_cast<size_t>(id)] != 0;
}

std::vector<int32_t> TiktokenTokenizer::stop_token_ids() const {
    std::vector<int32_t> stops;
    auto push_unique = [&](int32_t id) {
        if (id < 0) return;
        for (int32_t x : stops) if (x == id) return;
        stops.push_back(id);
    };
    push_unique(im_end_id_);
    push_unique(eos_id_);
    push_unique(pad_id_);
    return stops;
}

} // namespace sybila
