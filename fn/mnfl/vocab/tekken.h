#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace mnfl::vocab {

enum class special_token_policy {
    IGNORE,
    KEEP,
    RAISE,
};

struct special_token_info {
    int32_t     id         = -1;
    std::string text;
    bool        is_control = true;
};

struct model_settings_spec {
    bool                     has_reasoning_effort          = false;
    bool                     reasoning_effort_accepts_none = false;
    std::string              reasoning_effort_default;
    std::vector<std::string> reasoning_effort_values;

    bool                     has_json_schema               = false;
    bool                     json_schema_accepts_none      = false;
};

// Known Tekken v15 special token IDs (also resolved dynamically from tekken.json).
struct tekken_special_ids {
    int32_t unk               = 0;
    int32_t bos               = 1;
    int32_t eos               = 2;
    int32_t begin_inst        = 3;
    int32_t end_inst          = 4;
    int32_t begin_tools       = 5;
    int32_t end_tools         = 6;
    int32_t begin_tool_results = 7;
    int32_t end_tool_results  = 8;
    int32_t tool_calls        = 9;
    int32_t img               = 10;
    int32_t pad               = 11;
    int32_t img_break         = 12;
    int32_t img_end           = 13;
    int32_t prefix            = 14;
    int32_t middle            = 15;
    int32_t suffix            = 16;
    int32_t begin_system      = 17;
    int32_t end_system        = 18;
    int32_t tool_content      = 19;
    int32_t args              = 32;
    int32_t call_id           = 33;
    int32_t begin_think       = 34;
    int32_t end_think         = 35;
    int32_t begin_settings    = 36;
    int32_t end_settings      = 37;
};

// Incremental UTF-8 byte-stream decoder for streaming token-by-token detokenization.
class utf8_stream_decoder {
  public:
    // Append raw token bytes and return any complete valid UTF-8 prefix.
    // Incomplete trailing multi-byte sequences are buffered until more bytes arrive.
    std::string push_bytes(std::string_view bytes);

    // Flush any buffered incomplete bytes as U+FFFD replacement characters.
    std::string flush();

    void reset() { pending_.clear(); }
    bool has_pending() const noexcept { return !pending_.empty(); }

  private:
    std::string pending_;
};

class tekken_tokenizer {
  public:
    tekken_tokenizer() = default;

    // Load a tekken.json file (v15). Returns true on success; populates err on failure.
    bool load_file(const std::string & path, std::string * err = nullptr);

    bool loaded() const noexcept { return loaded_; }

    const std::string & version() const noexcept { return version_; }
    const std::string & pattern() const noexcept { return pattern_; }
    int32_t             vocab_size() const noexcept { return vocab_size_; }
    int32_t             num_special_tokens() const noexcept { return num_special_tokens_; }

    const tekken_special_ids &  special_ids() const noexcept { return special_ids_; }
    const model_settings_spec & model_settings() const noexcept { return model_settings_; }

    bool is_special(int32_t token_id) const noexcept {
        return token_id >= 0 && token_id < num_special_tokens_;
    }

    // Lookup special token ID by string (returns -1 if not found).
    int32_t find_special_token(std::string_view text) const;

    // Raw bytes for a regular (non-special) token ID; empty view if out of range or special.
    std::string_view token_bytes(int32_t token_id) const noexcept;

    // Special token text for a special token ID; empty view if not special or unknown.
    std::string_view special_token_text(int32_t token_id) const noexcept;

    // Pre-tokenize UTF-8 text into pieces matching the Tekken v15 regex pattern.
    void pretokenize(std::string_view text, std::vector<std::string_view> & out) const;

    // Encode ordinary text (never matches special token strings, matching tiktoken encode_ordinary).
    std::vector<int32_t> encode(std::string_view text, bool add_bos = false, bool add_eos = false) const;
    void                 encode_append(std::string_view text, std::vector<int32_t> & out) const;

    // Decode token IDs to UTF-8 string under the requested SpecialTokenPolicy.
    // Throws std::invalid_argument if policy == RAISE and a special token is encountered.
    std::string decode(const std::vector<int32_t> & tokens,
                       special_token_policy         policy = special_token_policy::IGNORE) const;
    std::string decode(const int32_t *      tokens,
                       size_t               count,
                       special_token_policy policy = special_token_policy::IGNORE) const;

    // Decode a single token incrementally using a caller-owned utf8_stream_decoder.
    std::string decode_token_incremental(int32_t               token_id,
                                         utf8_stream_decoder & utf8_state,
                                         special_token_policy  policy = special_token_policy::IGNORE) const;

  private:
    struct byte_span {
        uint32_t offset = 0;
        uint32_t length = 0;
    };

    struct hash_slot {
        uint64_t hash = 0;
        uint32_t rank = 0xFFFFFFFFu;
    };

    uint32_t lookup_rank(const uint8_t * data, size_t len) const noexcept;
    void     bpe_encode_chunk(const uint8_t * data, size_t len, std::vector<int32_t> & out) const;

    bool                loaded_             = false;
    std::string         version_;
    std::string         pattern_;
    int32_t             vocab_size_         = 0;
    int32_t             num_special_tokens_ = 0;
    tekken_special_ids  special_ids_{};
    model_settings_spec model_settings_{};

    std::vector<special_token_info>          specials_;
    std::unordered_map<std::string, int32_t> special_by_str_;

    // Contiguous byte arena + span table indexed by BPE rank (0 .. vocab_size - num_special - 1).
    std::vector<uint8_t>   bytes_arena_;
    std::vector<byte_span> vocab_spans_;

    // Open-addressed hash table mapping byte sequence -> BPE rank.
    std::vector<hash_slot> rank_table_;
    size_t                 rank_mask_ = 0;
};

}  // namespace mnfl::vocab
