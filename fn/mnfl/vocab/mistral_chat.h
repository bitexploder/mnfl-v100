#pragma once

#include "tekken.h"

#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace mnfl::vocab {

// Bidirectional, deterministic mapping between arbitrary OpenAI/Anthropic tool_call_id strings
// (e.g. "call_abc123...", "toolu_01...") and Mistral's 9-char alphanumeric [a-zA-Z0-9]{9} IDs.
class tool_call_id_map {
  public:
    static bool is_valid_mistral_id(std::string_view id) noexcept;

    // Map an external tool_call_id to a unique 9-char alphanumeric Mistral ID.
    // Already-valid 9-char alphanumeric IDs are preserved unchanged unless colliding.
    std::string to_mistral(std::string_view external_id);

    // Reverse lookup: map a Mistral ID back to the original external ID (or return mistral_id if unmapped).
    std::string to_external(std::string_view mistral_id) const;

    // Generate a fresh, collision-free 9-char alphanumeric ID for model-emitted tool calls.
    std::string generate_fresh_id();

    void clear();

  private:
    std::unordered_map<std::string, std::string> ext_to_mistral_;
    std::unordered_map<std::string, std::string> mistral_to_ext_;
    std::unordered_set<std::string>              used_mistral_;
    uint64_t                                     gen_counter_ = 0;
};

enum class chat_role {
    SYSTEM,
    USER,
    ASSISTANT,
    TOOL,
};

struct tool_call_spec {
    std::string id;
    std::string name;
    std::string arguments;  // JSON object string (empty -> normalized to "{}")
};

struct chat_message {
    chat_role                   role            = chat_role::USER;
    std::string                 content;
    bool                        has_thinking    = false;
    std::string                 thinking;
    bool                        thinking_closed = true;
    std::vector<tool_call_spec> tool_calls;
    std::string                 tool_call_id;
    std::string                 tool_name;
    bool                        prefix          = false;  // continue_final_message (assistant only)
};

struct tool_definition {
    std::string name;
    std::string description;
    std::string parameters_json = "{}";  // JSON schema object preserving caller property order
};

enum class response_format_type {
    TEXT,
    JSON_OBJECT,
    JSON_SCHEMA,
};

struct response_format_spec {
    response_format_type type = response_format_type::TEXT;
    std::string          schema_json;  // Used when type == JSON_SCHEMA
};

struct chat_request {
    std::vector<chat_message>    messages;
    std::vector<tool_definition> tools;
    std::string                  reasoning_effort;          // empty -> tokenizer default (e.g. "high")
    bool                         disable_reasoning_effort = false; // explicit disable -> omit key (accepts_none: true)
    response_format_spec         response_format{};
};

// Format JSON with Python's json.dumps(obj, ensure_ascii=False) conventions (", " and ": " separators),
// preserving original object key insertion order.
std::string format_python_json(std::string_view json_text, bool * ok = nullptr);

// Encode a normalized Mistral v15 chat completion request into exact Tekken token IDs.
// Throws std::invalid_argument on invalid settings (e.g. unsupported reasoning_effort).
std::vector<int32_t> encode_chat_completion_v15(const tekken_tokenizer & tok,
                                                const chat_request &     req,
                                                tool_call_id_map *       id_map = nullptr);

}  // namespace mnfl::vocab
