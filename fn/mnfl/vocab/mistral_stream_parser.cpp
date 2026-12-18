#include "mistral_stream_parser.h"

#include <cctype>

namespace mnfl::vocab {

namespace {

bool is_ascii_whitespace_only(std::string_view s) noexcept {
    for (unsigned char c : s) {
        if (c != ' ' && c != '\t' && c != '\r' && c != '\n') {
            return false;
        }
    }
    return true;
}

std::string trim_ascii_ws(std::string_view s) {
    size_t b = 0;
    while (b < s.size() && (s[b] == ' ' || s[b] == '\t' || s[b] == '\r' || s[b] == '\n')) {
        ++b;
    }
    size_t e = s.size();
    while (e > b && (s[e - 1] == ' ' || s[e - 1] == '\t' || s[e - 1] == '\r' || s[e - 1] == '\n')) {
        --e;
    }
    return std::string(s.substr(b, e - b));
}

}  // namespace

mistral_stream_parser::mistral_stream_parser(const tekken_tokenizer & tok,
                                             tool_call_id_map *       id_map,
                                             stream_parser_options    options)
    : tok_(tok), id_map_(id_map != nullptr ? id_map : &local_id_map_), options_(options) {}

void mistral_stream_parser::reset() {
    state_                  = stream_parser_state::CONTENT;
    finished_               = false;
    emitted_non_ws_content_ = false;
    saw_any_tool_call_      = false;
    pending_content_ws_.clear();
    utf8_.reset();
    cur_tool_name_.clear();
    cur_tool_call_id_.clear();
    cur_tool_index_  = -1;
    next_tool_index_ = 0;
}

void mistral_stream_parser::flush_buffered_content_ws(std::vector<stream_event> & out_events) {
    if (!pending_content_ws_.empty()) {
        stream_event ev;
        ev.type = stream_event_type::TEXT_DELTA;
        ev.text = std::move(pending_content_ws_);
        pending_content_ws_.clear();
        out_events.push_back(std::move(ev));
    }
}

void mistral_stream_parser::emit_content_text(std::string_view text, std::vector<stream_event> & out_events) {
    if (text.empty()) {
        return;
    }
    if (options_.drop_whitespace_only_content_before_tools && !emitted_non_ws_content_ && !saw_any_tool_call_) {
        if (is_ascii_whitespace_only(text)) {
            pending_content_ws_.append(text.data(), text.size());
            return;
        }
        emitted_non_ws_content_ = true;
        if (!pending_content_ws_.empty()) {
            std::string combined = std::move(pending_content_ws_);
            pending_content_ws_.clear();
            combined.append(text.data(), text.size());
            stream_event ev;
            ev.type = stream_event_type::TEXT_DELTA;
            ev.text = std::move(combined);
            out_events.push_back(std::move(ev));
            return;
        }
    } else {
        if (!is_ascii_whitespace_only(text)) {
            emitted_non_ws_content_ = true;
        }
    }
    stream_event ev;
    ev.type = stream_event_type::TEXT_DELTA;
    ev.text.assign(text.data(), text.size());
    out_events.push_back(std::move(ev));
}

std::string mistral_stream_parser::resolve_tool_call_id() {
    std::string id = trim_ascii_ws(cur_tool_call_id_);
    if (id.empty()) {
        return id_map_->generate_fresh_id();
    }
    if (!tool_call_id_map::is_valid_mistral_id(id)) {
        return id_map_->to_mistral(id);
    }
    return id;
}

void mistral_stream_parser::emit_tool_call_start(std::vector<stream_event> & out_events) {
    cur_tool_index_ = next_tool_index_++;
    stream_event ev;
    ev.type             = stream_event_type::TOOL_CALL_START;
    ev.tool_index       = cur_tool_index_;
    ev.tool_name        = trim_ascii_ws(cur_tool_name_);
    ev.tool_id_explicit = !trim_ascii_ws(cur_tool_call_id_).empty();
    ev.tool_id          = resolve_tool_call_id();
    out_events.push_back(std::move(ev));
    cur_tool_name_.clear();
    cur_tool_call_id_.clear();
}

void mistral_stream_parser::close_active_tool_call(std::vector<stream_event> & out_events) {
    if (cur_tool_index_ >= 0) {
        stream_event ev;
        ev.type       = stream_event_type::TOOL_CALL_END;
        ev.tool_index = cur_tool_index_;
        out_events.push_back(std::move(ev));
        cur_tool_index_ = -1;
    }
}

void mistral_stream_parser::push_token(int32_t token_id, std::vector<stream_event> & out_events) {
    if (finished_ || !tok_.loaded()) {
        return;
    }

    const tekken_special_ids & sp = tok_.special_ids();

    // EOS terminates stream cleanly.
    if (token_id == sp.eos) {
        finish(out_events);
        return;
    }

    // Special token transitions (token-ID driven, never regex over decoded text).
    if (token_id == sp.begin_think) {
        if (state_ == stream_parser_state::CONTENT) {
            const std::string tail = utf8_.flush();
            if (!tail.empty()) {
                emit_content_text(tail, out_events);
            }
            state_ = stream_parser_state::REASONING;
        }
        // Duplicate [THINK] inside REASONING (or elsewhere) is absorbed.
        return;
    }

    if (token_id == sp.end_think) {
        if (state_ == stream_parser_state::REASONING) {
            const std::string tail = utf8_.flush();
            if (!tail.empty()) {
                stream_event ev;
                ev.type = stream_event_type::REASONING_DELTA;
                ev.text = tail;
                out_events.push_back(std::move(ev));
            }
            stream_event end_ev;
            end_ev.type = stream_event_type::REASONING_END;
            out_events.push_back(std::move(end_ev));
            state_ = stream_parser_state::CONTENT;
        }
        // Stray [/THINK] outside REASONING is absorbed.
        return;
    }

    if (token_id == sp.tool_calls) {
        const std::string tail = utf8_.flush();
        if (state_ == stream_parser_state::REASONING) {
            if (!tail.empty()) {
                stream_event ev;
                ev.type = stream_event_type::REASONING_DELTA;
                ev.text = tail;
                out_events.push_back(std::move(ev));
            }
            stream_event end_ev;
            end_ev.type = stream_event_type::REASONING_END;
            out_events.push_back(std::move(end_ev));
        } else if (state_ == stream_parser_state::CONTENT) {
            if (!tail.empty()) {
                emit_content_text(tail, out_events);
            }
            if (options_.drop_whitespace_only_content_before_tools && !emitted_non_ws_content_) {
                pending_content_ws_.clear();
            } else {
                flush_buffered_content_ws(out_events);
            }
        } else if (state_ == stream_parser_state::TOOL_ARGS) {
            if (!tail.empty() && cur_tool_index_ >= 0) {
                stream_event ev;
                ev.type       = stream_event_type::TOOL_CALL_ARGS_DELTA;
                ev.tool_index = cur_tool_index_;
                ev.text       = tail;
                out_events.push_back(std::move(ev));
            }
            close_active_tool_call(out_events);
        } else if (state_ == stream_parser_state::TOOL_NAME || state_ == stream_parser_state::TOOL_CALL_ID) {
            if (state_ == stream_parser_state::TOOL_NAME) {
                cur_tool_name_.append(tail);
            } else {
                cur_tool_call_id_.append(tail);
            }
            if (!trim_ascii_ws(cur_tool_name_).empty()) {
                emit_tool_call_start(out_events);
                close_active_tool_call(out_events);
            } else {
                cur_tool_name_.clear();
                cur_tool_call_id_.clear();
            }
        }
        saw_any_tool_call_ = true;
        cur_tool_name_.clear();
        cur_tool_call_id_.clear();
        state_ = stream_parser_state::TOOL_NAME;
        return;
    }

    if (token_id == sp.call_id) {
        if (state_ == stream_parser_state::TOOL_NAME) {
            cur_tool_name_.append(utf8_.flush());
            state_ = stream_parser_state::TOOL_CALL_ID;
        }
        return;
    }

    if (token_id == sp.args) {
        if (state_ == stream_parser_state::TOOL_NAME) {
            cur_tool_name_.append(utf8_.flush());
            emit_tool_call_start(out_events);
            state_ = stream_parser_state::TOOL_ARGS;
        } else if (state_ == stream_parser_state::TOOL_CALL_ID) {
            cur_tool_call_id_.append(utf8_.flush());
            emit_tool_call_start(out_events);
            state_ = stream_parser_state::TOOL_ARGS;
        }
        return;
    }

    // Ignore any other special/control tokens cleanly (after flushing pending UTF-8 if needed).
    if (tok_.is_special(token_id)) {
        return;
    }

    // Regular BPE token: decode incrementally through UTF-8 stream decoder.
    const std::string chunk = utf8_.push_bytes(tok_.token_bytes(token_id));
    if (chunk.empty()) {
        return;
    }

    switch (state_) {
        case stream_parser_state::CONTENT:
            emit_content_text(chunk, out_events);
            break;

        case stream_parser_state::REASONING: {
            stream_event ev;
            ev.type = stream_event_type::REASONING_DELTA;
            ev.text = chunk;
            out_events.push_back(std::move(ev));
            break;
        }

        case stream_parser_state::TOOL_NAME: {
            const size_t brace = chunk.find('{');
            if (brace != std::string::npos) {
                // OPEN_BRACE fallback: model emitted "func_name{...}" without [ARGS].
                cur_tool_name_.append(chunk.data(), brace);
                emit_tool_call_start(out_events);
                state_ = stream_parser_state::TOOL_ARGS;
                stream_event args_ev;
                args_ev.type       = stream_event_type::TOOL_CALL_ARGS_DELTA;
                args_ev.tool_index = cur_tool_index_;
                args_ev.text       = chunk.substr(brace);
                out_events.push_back(std::move(args_ev));
            } else {
                cur_tool_name_.append(chunk);
            }
            break;
        }

        case stream_parser_state::TOOL_CALL_ID: {
            const size_t brace = chunk.find('{');
            if (brace != std::string::npos) {
                // OPEN_BRACE fallback after [CALL_ID] without [ARGS].
                cur_tool_call_id_.append(chunk.data(), brace);
                emit_tool_call_start(out_events);
                state_ = stream_parser_state::TOOL_ARGS;
                stream_event args_ev;
                args_ev.type       = stream_event_type::TOOL_CALL_ARGS_DELTA;
                args_ev.tool_index = cur_tool_index_;
                args_ev.text       = chunk.substr(brace);
                out_events.push_back(std::move(args_ev));
            } else {
                cur_tool_call_id_.append(chunk);
            }
            break;
        }

        case stream_parser_state::TOOL_ARGS: {
            if (cur_tool_index_ >= 0) {
                stream_event ev;
                ev.type       = stream_event_type::TOOL_CALL_ARGS_DELTA;
                ev.tool_index = cur_tool_index_;
                ev.text       = chunk;
                out_events.push_back(std::move(ev));
            }
            break;
        }
    }
}

void mistral_stream_parser::finish(std::vector<stream_event> & out_events) {
    if (finished_) {
        return;
    }
    finished_ = true;

    const std::string tail = utf8_.flush();
    switch (state_) {
        case stream_parser_state::CONTENT:
            if (!tail.empty()) {
                emit_content_text(tail, out_events);
            }
            if (!saw_any_tool_call_) {
                flush_buffered_content_ws(out_events);
            } else {
                pending_content_ws_.clear();
            }
            break;

        case stream_parser_state::REASONING:
            if (!tail.empty()) {
                stream_event ev;
                ev.type = stream_event_type::REASONING_DELTA;
                ev.text = tail;
                out_events.push_back(std::move(ev));
            }
            {
                stream_event end_ev;
                end_ev.type = stream_event_type::REASONING_END;
                out_events.push_back(std::move(end_ev));
            }
            break;

        case stream_parser_state::TOOL_NAME:
            cur_tool_name_.append(tail);
            if (!trim_ascii_ws(cur_tool_name_).empty()) {
                emit_tool_call_start(out_events);
                close_active_tool_call(out_events);
            }
            break;

        case stream_parser_state::TOOL_CALL_ID:
            cur_tool_call_id_.append(tail);
            if (!trim_ascii_ws(cur_tool_name_).empty()) {
                emit_tool_call_start(out_events);
                close_active_tool_call(out_events);
            }
            break;

        case stream_parser_state::TOOL_ARGS:
            if (!tail.empty() && cur_tool_index_ >= 0) {
                stream_event ev;
                ev.type       = stream_event_type::TOOL_CALL_ARGS_DELTA;
                ev.tool_index = cur_tool_index_;
                ev.text       = tail;
                out_events.push_back(std::move(ev));
            }
            close_active_tool_call(out_events);
            break;
    }
}

}  // namespace mnfl::vocab
