#pragma once

#include "mistral_chat.h"
#include "tekken.h"

#include <cstdint>
#include <string>
#include <vector>

namespace mnfl::vocab {

enum class stream_parser_state {
    CONTENT,
    REASONING,
    TOOL_NAME,
    TOOL_CALL_ID,
    TOOL_ARGS,
};

enum class stream_event_type {
    TEXT_DELTA,
    REASONING_DELTA,
    REASONING_END,
    TOOL_CALL_START,
    TOOL_CALL_ARGS_DELTA,
    TOOL_CALL_END,
};

struct stream_event {
    stream_event_type type             = stream_event_type::TEXT_DELTA;
    std::string       text;             // TEXT_DELTA, REASONING_DELTA, TOOL_CALL_ARGS_DELTA
    int               tool_index       = -1;
    std::string       tool_id;          // TOOL_CALL_START
    std::string       tool_name;        // TOOL_CALL_START
    bool              tool_id_explicit = false;  // true if model emitted [CALL_ID]
};

struct stream_parser_options {
    bool drop_whitespace_only_content_before_tools = true;
};

// Token-ID-driven incremental streaming parser for Mistral v15 outputs
// ([THINK], [/THINK], [TOOL_CALLS], [CALL_ID], [ARGS], parallel calls, OPEN_BRACE fallback, </s>).
class mistral_stream_parser {
  public:
    explicit mistral_stream_parser(const tekken_tokenizer & tok,
                                   tool_call_id_map *       id_map  = nullptr,
                                   stream_parser_options    options = {});

    // Feed a single generated token ID and append resulting deltas to out_events.
    void push_token(int32_t token_id, std::vector<stream_event> & out_events);

    // Flush any pending UTF-8 bytes and close open reasoning/tool-call blocks at end-of-stream.
    void finish(std::vector<stream_event> & out_events);

    // Reset state for a new generation turn.
    void reset();

    stream_parser_state state() const noexcept { return state_; }
    bool                finished() const noexcept { return finished_; }
    int                 tool_call_count() const noexcept { return next_tool_index_; }

  private:
    void emit_content_text(std::string_view text, std::vector<stream_event> & out_events);
    void flush_buffered_content_ws(std::vector<stream_event> & out_events);
    void emit_tool_call_start(std::vector<stream_event> & out_events);
    void close_active_tool_call(std::vector<stream_event> & out_events);
    std::string resolve_tool_call_id();

    const tekken_tokenizer & tok_;
    tool_call_id_map         local_id_map_;
    tool_call_id_map *       id_map_ = nullptr;
    stream_parser_options    options_{};

    stream_parser_state state_                  = stream_parser_state::CONTENT;
    bool                finished_               = false;
    bool                emitted_non_ws_content_ = false;
    bool                saw_any_tool_call_      = false;
    std::string         pending_content_ws_;

    utf8_stream_decoder utf8_;
    std::string         cur_tool_name_;
    std::string         cur_tool_call_id_;
    int                 cur_tool_index_  = -1;
    int                 next_tool_index_ = 0;
};

}  // namespace mnfl::vocab
