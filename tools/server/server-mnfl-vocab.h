#pragma once

// Isolated bridge between mnfl-server and fn/mnfl/vocab (Mistral Tekken v15).
// Keeps all fn/mnfl/vocab headers out of tools/server/ headers so incremental
// server rebuilds stay fast and include boundaries remain clean.

#include "chat.h"
#include "json.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

struct server_mnfl_vocab {
    server_mnfl_vocab();
    ~server_mnfl_vocab();

    server_mnfl_vocab(const server_mnfl_vocab &) = delete;
    server_mnfl_vocab & operator=(const server_mnfl_vocab &) = delete;

    // Detect an MNFL safetensors model directory (containing tekken.json) or a
    // file inside one (params.json, tekken.json, *.safetensors).
    // Returns true and populates model_dir + tekken_path when detected.
    static bool is_mnfl_model_path(const std::string & path,
                                   std::string &       model_dir,
                                   std::string &       tekken_path);

    bool load(const std::string & tekken_path, std::string & err);
    bool loaded() const;

    int32_t vocab_size() const;
    int32_t bos_token() const;
    int32_t eos_token() const;
    int32_t think_open_token() const;
    int32_t think_close_token() const;
    int32_t tool_calls_token() const;

    bool is_eog(int32_t tok) const;
    bool is_special(int32_t tok) const;
    std::vector<int32_t> eog_tokens() const;

    int32_t find_special_token(const std::string & text) const;

    std::vector<int32_t> tokenize(const std::string & text,
                                  bool                add_bos       = false,
                                  bool                add_eos       = false,
                                  bool                parse_special = false) const;

    std::string detokenize(const std::vector<int32_t> & tokens,
                           bool                         keep_special = false) const;

    // Raw bytes for a regular token, or special token text if keep_special.
    std::string token_piece(int32_t token, bool keep_special = false) const;

    // Build UTF-8 incomplete-character table for reasoning budget deferral.
    std::shared_ptr<const std::vector<uint32_t>> build_think_utf8_table(
        bool       special,
        uint32_t (*entry_fn)(int32_t, const char *, size_t)) const;

    // Thread-safe LRU bidirectional mapping between external OpenAI/Anthropic
    // tool_call_id strings (e.g. "toolu_01...", "call_...") and Mistral 9-char
    // alphanumeric [a-zA-Z0-9]{9} IDs.
    std::string map_tool_id_to_mistral(const std::string & ext_id);
    std::string map_tool_id_to_external(const std::string & mistral_id) const;
    std::string generate_tool_call_id();

    // Encode an OpenAI-format chat completion JSON body (including Anthropic
    // requests already converted via server_chat_convert_anthropic_to_oai) into
    // exact Mistral v15 Tekken token IDs. Throws std::invalid_argument on bad
    // input.
    // Optional default_reasoning_effort overrides tokenizer default when request
    // omits effort (falls back to MNFL_REASONING_EFFORT env if empty).
    // Optional thinking_disabled_out is set true when thinking is explicitly disabled.
    std::vector<int32_t> encode_oai_chat_v15(const common_json & oai_body,
                                             bool                default_enable_thinking,
                                             const std::string & default_reasoning_effort = "",
                                             bool *              thinking_disabled_out    = nullptr);

    struct impl;
    const impl * raw() const { return impl_.get(); }

  private:
    std::unique_ptr<impl> impl_;
};

// Per-request token-ID-driven streaming parser state for Mistral v15 outputs.
struct server_mnfl_stream_state {
    explicit server_mnfl_stream_state(std::shared_ptr<server_mnfl_vocab> vocab);
    ~server_mnfl_stream_state();

    server_mnfl_stream_state(const server_mnfl_stream_state &) = delete;
    server_mnfl_stream_state & operator=(const server_mnfl_stream_state &) = delete;

    // Feed newly generated token IDs, updating msg in place and appending diffs.
    void push_tokens(const std::vector<int32_t> &      tokens,
                     common_chat_msg &                 msg,
                     std::vector<common_chat_msg_diff> & diffs);

    // Flush pending UTF-8 / close active reasoning and tool blocks at end of stream.
    void finish(common_chat_msg &                   msg,
                std::vector<common_chat_msg_diff> & diffs);

  private:
    struct impl;
    std::unique_ptr<impl> impl_;
};
