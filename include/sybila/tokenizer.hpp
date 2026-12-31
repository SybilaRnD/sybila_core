#pragma once

#include "sybila/types.hpp"

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace sybila {

// ============================================================================
// Unified Polymorphic ITokenizer Interface (TokenizerKind defined in types.hpp)
// ============================================================================
class ITokenizer {
public:
    virtual ~ITokenizer() = default;

    virtual TokenizerKind kind() const = 0;
    virtual const char* kind_name() const = 0;
    virtual bool is_loaded() const = 0;

    virtual int32_t vocab_size() const = 0;
    virtual int32_t num_base_tokens() const = 0;
    virtual int32_t num_special_tokens() const = 0;

    // Encode UTF-8 text into token IDs.
    //   allow_special=false : encode raw text strictly without splitting on special/added literals
    //                         (exact Tekkenizer default contract & Qwen4 anti-injection data segments).
    //   allow_special=true  : match named special/added tokens longest-first before BPE.
    virtual std::vector<int32_t> encode(std::string_view text,
                                        bool add_bos = false,
                                        bool add_eos = false,
                                        bool allow_special = false) const = 0;

    std::vector<int32_t> encode_ordinary(std::string_view text) const {
        return encode(text, false, false, false);
    }

    std::vector<int32_t> encode_with_special(std::string_view text,
                                             bool add_bos = false,
                                             bool add_eos = false) const {
        return encode(text, add_bos, add_eos, true);
    }

    virtual std::string decode(const std::vector<int32_t>& ids,
                               bool skip_special_tokens = true) const = 0;

    virtual std::string decode_token_bytes(int32_t id,
                                           bool skip_special_tokens = true) const = 0;

    std::string decode_token(int32_t id, bool skip_special_tokens = true) const {
        return decode_token_bytes(id, skip_special_tokens);
    }

    std::string id_to_piece(int32_t id) const {
        return decode_token_bytes(id, /*skip_special_tokens=*/false);
    }

    virtual int32_t special_token_id(std::string_view tok) const = 0;
    virtual bool is_special_token(int32_t id) const = 0;
    virtual bool is_control_token(int32_t id) const { return is_special_token(id); }

    bool has_special_token(std::string_view tok) const { return special_token_id(tok) >= 0; }

    virtual int32_t bos_id() const = 0;
    virtual int32_t eos_id() const = 0;
    virtual int32_t pad_id() const { return -1; }
    virtual int32_t unk_id() const { return -1; }
    virtual int32_t think_start_id() const { return -1; }
    virtual int32_t think_end_id() const { return -1; }
    virtual int32_t image_token_id() const { return -1; }

    virtual std::vector<int32_t> stop_token_ids() const {
        std::vector<int32_t> out;
        if (eos_id() >= 0) out.push_back(eos_id());
        return out;
    }

    bool is_eos_token(int32_t id) const {
        if (id < 0) return false;
        if (id == eos_id()) return true;
        for (int32_t s : stop_token_ids()) {
            if (s == id) return true;
        }
        return false;
    }

    int32_t think_end_token_id() const { return think_end_id(); }

    // Auto-detects tokenizer from model_dir:
    //   1. tekken.json                               -> TekkenTokenizer
    //   2. tiktoken.model / qwen.tiktoken            -> TiktokenTokenizer
    //   3. tokenizer.json                            -> HfBpeTokenizer
    static std::unique_ptr<ITokenizer> load_from_dir(const std::string& model_dir,
                                                     std::string* err = nullptr);
};

// ============================================================================
// 1. Mistral Tekken v15 BPE Tokenizer (NemoChonk-Nano-95B)
// ============================================================================
constexpr int32_t kTekkenDefaultVocabSize      = 262144;
constexpr int32_t kTekkenDefaultNumSpecials    = 1000;
constexpr int32_t kTekkenUnkId                 = 0;
constexpr int32_t kTekkenBosId                 = 1;
constexpr int32_t kTekkenEosId                 = 2;
constexpr int32_t kTekkenInstStartId           = 3;
constexpr int32_t kTekkenInstEndId             = 4;
constexpr int32_t kTekkenAvailToolsStartId     = 5;
constexpr int32_t kTekkenAvailToolsEndId       = 6;
constexpr int32_t kTekkenToolResultsStartId    = 7;
constexpr int32_t kTekkenToolResultsEndId      = 8;
constexpr int32_t kTekkenToolCallsId           = 9;
constexpr int32_t kTekkenImgId                 = 10;
constexpr int32_t kTekkenPadId                 = 11;
constexpr int32_t kTekkenImgBreakId            = 12;
constexpr int32_t kTekkenImgEndId              = 13;
constexpr int32_t kTekkenPrefixId              = 14;
constexpr int32_t kTekkenMiddleId              = 15;
constexpr int32_t kTekkenSuffixId              = 16;
constexpr int32_t kTekkenSysPromptStartId      = 17;
constexpr int32_t kTekkenSysPromptEndId        = 18;
constexpr int32_t kTekkenToolContentId         = 19;
constexpr int32_t kTekkenAudioId               = 24;
constexpr int32_t kTekkenBeginAudioId          = 25;
constexpr int32_t kTekkenArgsId                = 32;
constexpr int32_t kTekkenCallIdToken           = 33;
constexpr int32_t kTekkenThinkStartId          = 34;
constexpr int32_t kTekkenThinkEndId            = 35;
constexpr int32_t kTekkenModelSettingsStartId  = 36;
constexpr int32_t kTekkenModelSettingsEndId    = 37;

struct TekkenImageConfig {
    int image_patch_size   = 14;
    int max_image_size     = 1540;
    int spatial_merge_size = 2;
};

struct TekkenModelSettingsConfig {
    std::string default_reasoning_effort = "high";
    std::vector<std::string> allowed_reasoning_efforts = {"low", "high", "max"};
    bool reasoning_effort_accepts_none = true;
    bool supports_json_schema = true;
};

class TekkenTokenizer final : public ITokenizer {
public:
    TekkenTokenizer() = default;

    // Accepts either a model directory containing `tekken.json` or a direct path to `tekken.json`.
    bool load(const std::string& model_dir_or_file);
    // Loads a Tekken JSON buffer directly from memory (used by standalone unit tests).
    bool load_from_memory(const std::string& json_text);

    TokenizerKind kind() const override { return TokenizerKind::kTekken; }
    const char* kind_name() const override { return "tekken"; }
    bool is_loaded() const override { return loaded_; }
    const std::string& version() const { return version_; }

    int32_t vocab_size() const override { return vocab_size_; }
    int32_t num_special_tokens() const override { return num_special_tokens_; }
    int32_t num_base_tokens() const override { return num_base_tokens_; }

    std::vector<int32_t> encode(std::string_view text,
                                bool add_bos = false,
                                bool add_eos = false,
                                bool allow_special = false) const override;

    std::string decode(const std::vector<int32_t>& ids,
                       bool skip_special_tokens = true) const override;

    std::string decode_token_bytes(int32_t id,
                                   bool skip_special_tokens = true) const override;

    int32_t special_token_id(std::string_view tok) const override;

    bool is_special_token(int32_t id) const override {
        return id >= 0 && id < num_special_tokens_;
    }

    bool is_control_token(int32_t id) const override {
        if (id < 0 || id >= static_cast<int32_t>(special_is_control_.size())) return false;
        return special_is_control_[static_cast<size_t>(id)] != 0;
    }

    int32_t unk_id() const override { return unk_id_; }
    int32_t bos_id() const override { return bos_id_; }
    int32_t eos_id() const override { return eos_id_; }
    int32_t pad_id() const override { return pad_id_; }
    int32_t think_start_id() const override { return think_start_id_; }
    int32_t think_end_id() const override { return think_end_id_; }
    int32_t image_token_id() const override { return img_id_; }

    int32_t inst_start_id() const { return inst_start_id_; }
    int32_t inst_end_id() const { return inst_end_id_; }
    int32_t sys_start_id() const { return sys_start_id_; }
    int32_t sys_end_id() const { return sys_end_id_; }
    int32_t avail_tools_start_id() const { return avail_tools_start_id_; }
    int32_t avail_tools_end_id() const { return avail_tools_end_id_; }
    int32_t tool_results_start_id() const { return tool_results_start_id_; }
    int32_t tool_results_end_id() const { return tool_results_end_id_; }
    int32_t tool_calls_id() const { return tool_calls_id_; }
    int32_t tool_content_id() const { return tool_content_id_; }
    int32_t args_id() const { return args_id_; }
    int32_t call_id_token() const { return call_id_token_; }
    int32_t img_id() const { return img_id_; }
    int32_t img_break_id() const { return img_break_id_; }
    int32_t img_end_id() const { return img_end_id_; }
    int32_t model_settings_start_id() const { return model_settings_start_id_; }
    int32_t model_settings_end_id() const { return model_settings_end_id_; }
    int32_t prefix_id() const { return prefix_id_; }
    int32_t middle_id() const { return middle_id_; }
    int32_t suffix_id() const { return suffix_id_; }

    const TekkenImageConfig& image_config() const { return image_cfg_; }
    const TekkenModelSettingsConfig& model_settings_config() const { return settings_cfg_; }

private:
    struct Span {
        uint32_t offset = 0;
        uint32_t length = 0;
    };

    void clear();
    int32_t lookup_rank(const char* data, size_t len) const;
    void bpe_encode_chunk(const char* chunk, size_t len, std::vector<int32_t>& out) const;
    void encode_ordinary_into(std::string_view text, std::vector<int32_t>& out) const;

    bool loaded_ = false;
    std::string version_ = "v15";
    int32_t vocab_size_ = kTekkenDefaultVocabSize;
    int32_t num_special_tokens_ = kTekkenDefaultNumSpecials;
    int32_t num_base_tokens_ = 0;

    std::string byte_pool_;
    std::vector<Span> rank_spans_;

    std::vector<int32_t> ht_ranks_;
    uint32_t ht_mask_ = 0;

    std::vector<std::string> special_strs_;
    std::vector<uint8_t> special_is_control_;
    std::unordered_map<std::string, int32_t> special_map_;
    std::vector<std::pair<std::string, int32_t>> named_special_list_;
    std::array<std::vector<size_t>, 256> special_buckets_;

    int32_t unk_id_                 = kTekkenUnkId;
    int32_t bos_id_                 = kTekkenBosId;
    int32_t eos_id_                 = kTekkenEosId;
    int32_t pad_id_                 = kTekkenPadId;
    int32_t inst_start_id_          = kTekkenInstStartId;
    int32_t inst_end_id_            = kTekkenInstEndId;
    int32_t sys_start_id_           = kTekkenSysPromptStartId;
    int32_t sys_end_id_             = kTekkenSysPromptEndId;
    int32_t avail_tools_start_id_   = kTekkenAvailToolsStartId;
    int32_t avail_tools_end_id_     = kTekkenAvailToolsEndId;
    int32_t tool_results_start_id_  = kTekkenToolResultsStartId;
    int32_t tool_results_end_id_    = kTekkenToolResultsEndId;
    int32_t tool_calls_id_          = kTekkenToolCallsId;
    int32_t tool_content_id_        = kTekkenToolContentId;
    int32_t args_id_                = kTekkenArgsId;
    int32_t call_id_token_          = kTekkenCallIdToken;
    int32_t think_start_id_         = kTekkenThinkStartId;
    int32_t think_end_id_           = kTekkenThinkEndId;
    int32_t model_settings_start_id_= kTekkenModelSettingsStartId;
    int32_t model_settings_end_id_  = kTekkenModelSettingsEndId;
    int32_t img_id_                 = kTekkenImgId;
    int32_t img_break_id_           = kTekkenImgBreakId;
    int32_t img_end_id_             = kTekkenImgEndId;
    int32_t prefix_id_              = kTekkenPrefixId;
    int32_t middle_id_              = kTekkenMiddleId;
    int32_t suffix_id_              = kTekkenSuffixId;

    TekkenImageConfig image_cfg_;
    TekkenModelSettingsConfig settings_cfg_;
};

// ============================================================================
// 2. Qwen4 Tiktoken BPE Tokenizer (O(L log L) Heap BPE, zero O(L^2) stalls!)
// ============================================================================
constexpr int32_t kQwen4DefaultVocabSize   = 248320;
constexpr int32_t kQwen4DefaultEosId       = 248044;
constexpr int32_t kQwen4DefaultImStartId   = 248045;
constexpr int32_t kQwen4DefaultImEndId     = 248046;
constexpr int32_t kQwen4DefaultImagePadId  = 248056;

class TiktokenTokenizer final : public ITokenizer {
public:
    TiktokenTokenizer() = default;

    bool load(const std::string& model_dir);
    bool load_files(const std::string& tiktoken_path, const std::string& config_json_path = "");
    bool load_from_memory(const std::string& tiktoken_content,
                          const std::string& config_json_content = "");

    TokenizerKind kind() const override { return TokenizerKind::kTiktoken; }
    const char* kind_name() const override { return "tiktoken"; }
    bool is_loaded() const override { return loaded_; }

    int32_t vocab_size() const override { return static_cast<int32_t>(id_spans_.size()); }
    int32_t num_base_tokens() const override { return num_base_tokens_; }
    int32_t num_special_tokens() const override { return static_cast<int32_t>(special_list_.size()); }

    std::vector<int32_t> encode(std::string_view text,
                                bool add_bos = false,
                                bool add_eos = false,
                                bool allow_special = true) const override;

    std::string decode(const std::vector<int32_t>& ids,
                       bool skip_special_tokens = true) const override;

    std::string decode_token_bytes(int32_t id,
                                   bool skip_special_tokens = true) const override;

    int32_t special_token_id(std::string_view tok) const override;
    bool is_special_token(int32_t id) const override;

    int32_t bos_id() const override { return -1; }
    int32_t eos_id() const override { return eos_id_; }
    int32_t pad_id() const override { return pad_id_; }
    int32_t think_start_id() const override { return think_start_id_; }
    int32_t think_end_id() const override { return think_end_id_; }
    int32_t image_token_id() const override { return image_pad_id_; }

    int32_t im_start_id() const { return im_start_id_; }
    int32_t im_end_id() const { return im_end_id_; }
    int32_t tool_call_start_id() const { return tool_call_start_id_; }
    int32_t tool_call_end_id() const { return tool_call_end_id_; }

    std::vector<int32_t> stop_token_ids() const override;

private:
    struct Span {
        static constexpr uint32_t kInvalid = 0xFFFFFFFFu;
        uint32_t off = 0;
        uint32_t len = kInvalid;
        bool valid() const { return len != kInvalid; }
    };

    void clear();
    void register_token_bytes(int32_t id, const uint8_t* data, size_t len);
    void register_special(const std::string& content, int32_t id, bool true_special);
    void build_base_hash_table();
    void finalize_special_index();

    int32_t find_base_token(const char* data, size_t len) const;
    void encode_plain_segment(std::string_view seg, std::vector<int32_t>& out) const;
    void bpe_encode_piece(const char* chunk, size_t len, std::vector<int32_t>& out) const;

    bool loaded_ = false;
    int32_t num_base_tokens_ = 0;

    std::vector<uint8_t> byte_pool_;
    std::vector<Span> id_spans_;
    std::vector<uint8_t> is_special_;

    std::vector<int32_t> ht_ids_;
    uint32_t ht_mask_ = 0;

    std::vector<std::pair<std::string, int32_t>> special_list_;
    std::unordered_map<std::string, int32_t> special_map_;
    std::array<std::vector<size_t>, 256> special_buckets_;

    int32_t eos_id_             = kQwen4DefaultEosId;
    int32_t pad_id_             = kQwen4DefaultEosId;
    int32_t im_start_id_        = kQwen4DefaultImStartId;
    int32_t im_end_id_          = kQwen4DefaultImEndId;
    int32_t think_start_id_     = -1;
    int32_t think_end_id_       = -1;
    int32_t tool_call_start_id_ = -1;
    int32_t tool_call_end_id_   = -1;
    int32_t image_pad_id_       = kQwen4DefaultImagePadId;
};

// ============================================================================
// 3. HuggingFace ByteLevel BPE Tokenizer (tokenizer.json, DeepSeek-V4.1)
// ============================================================================
constexpr int32_t kDsv41DefaultVocabSize   = 129280;
constexpr int32_t kDsv41DefaultBosId       = 0;
constexpr int32_t kDsv41DefaultEosId       = 1;
constexpr int32_t kDsv41DefaultPadId       = 2;
constexpr int32_t kDsv41DefaultImageTokId  = 129264;

class HfBpeTokenizer final : public ITokenizer {
public:
    HfBpeTokenizer() = default;

    // Accepts either a model directory containing `tokenizer.json` or a direct path.
    bool load(const std::string& model_dir_or_file);
    bool load_from_memory(std::string_view tokenizer_json_content);

    TokenizerKind kind() const override { return TokenizerKind::kHfBpe; }
    const char* kind_name() const override { return "hf_bpe"; }
    bool is_loaded() const override { return loaded_; }

    int32_t vocab_size() const override { return vocab_size_; }
    int32_t num_base_tokens() const override { return num_base_tokens_; }
    int32_t num_special_tokens() const override { return static_cast<int32_t>(added_list_.size()); }

    std::vector<int32_t> encode(std::string_view text,
                                bool add_bos = false,
                                bool add_eos = false,
                                bool allow_special = true) const override;

    std::string decode(const std::vector<int32_t>& ids,
                       bool skip_special_tokens = true) const override;

    std::string decode_token_bytes(int32_t id,
                                   bool skip_special_tokens = true) const override;

    int32_t special_token_id(std::string_view tok) const override;
    bool is_special_token(int32_t id) const override;

    int32_t bos_id() const override { return bos_id_; }
    int32_t eos_id() const override { return eos_id_; }
    int32_t pad_id() const override { return pad_id_; }
    int32_t think_start_id() const override { return think_start_id_; }
    int32_t think_end_id() const override { return think_end_id_; }
    int32_t image_token_id() const override { return image_token_id_; }

    std::vector<int32_t> stop_token_ids() const override;

private:
    struct Span {
        static constexpr uint32_t kInvalid = 0xFFFFFFFFu;
        uint32_t off = 0;
        uint32_t len = kInvalid;
        bool valid() const { return len != kInvalid; }
    };

    struct MergeSlot {
        uint64_t key = 0xFFFFFFFFFFFFFFFFULL; // (uint64_t(left_id) << 32) | right_id
        uint32_t rank = 0;
        int32_t merged_id = -1;
    };

    void clear();
    void set_token_bytes(int32_t id, const uint8_t* data, size_t len, bool is_special_flag);
    bool lookup_merge(int32_t left_id, int32_t right_id, uint32_t& out_rank, int32_t& out_merged) const;
    void bpe_encode_piece(const uint8_t* data, size_t len, std::vector<int32_t>& out) const;
    void encode_plain_segment(std::string_view seg, std::vector<int32_t>& out) const;

    bool loaded_ = false;
    bool use_dsv41_pretok_ = true;
    int32_t vocab_size_ = 0;
    int32_t num_base_tokens_ = 0;

    // Raw decoded bytes per token ID (GPT-2 ByteLevel already converted back to raw bytes!)
    std::vector<uint8_t> byte_pool_;
    std::vector<Span> id_spans_;
    std::vector<uint8_t> is_special_;     // 1 only for added_tokens with special==true
    std::array<int32_t, 256> byte_to_id_{};

    // Open-addressing hash table: (left_id, right_id) -> (merge_rank, merged_id)
    std::vector<MergeSlot> merge_ht_;
    uint32_t merge_mask_ = 0;

    // Added tokens matched before pre-tokenization (sorted longest-first per lead byte)
    std::vector<std::pair<std::string, int32_t>> added_list_;
    std::unordered_map<std::string, int32_t> added_map_;
    std::array<std::vector<size_t>, 256> added_buckets_;

    int32_t bos_id_         = kDsv41DefaultBosId;
    int32_t eos_id_         = kDsv41DefaultEosId;
    int32_t pad_id_         = kDsv41DefaultPadId;
    int32_t think_start_id_ = -1;
    int32_t think_end_id_   = -1;
    int32_t image_token_id_ = kDsv41DefaultImageTokId;
};

} // namespace sybila
