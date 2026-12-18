#include "mistral_chat.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <unordered_map>

namespace mnfl::vocab {

namespace {

using ordered_json = nlohmann::ordered_json;

constexpr char k_base62[] = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";

uint64_t fnv1a_64(std::string_view s, uint64_t seed) noexcept {
    uint64_t h = 14695981039346656037ull ^ seed;
    for (unsigned char c : s) {
        h ^= static_cast<uint64_t>(c);
        h *= 1099511628211ull;
    }
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdull;
    h ^= h >> 33;
    h *= 0xc4ceb9fe1a85ec53ull;
    h ^= h >> 33;
    return h;
}

std::string encode_base62_9(uint64_t v) {
    std::string out(9, '0');
    for (int i = 8; i >= 0; --i) {
        out[static_cast<size_t>(i)] = k_base62[v % 62u];
        v /= 62u;
    }
    return out;
}

// Serialize ordered_json identically to Python json.dumps(obj, ensure_ascii=False).
void dump_py_json_impl(const ordered_json & j, std::string & out) {
    if (j.is_object()) {
        out.push_back('{');
        bool first = true;
        for (auto it = j.begin(); it != j.end(); ++it) {
            if (!first) {
                out.append(", ");
            }
            first = false;
            out.append(ordered_json(it.key()).dump(-1, ' ', false));
            out.append(": ");
            dump_py_json_impl(it.value(), out);
        }
        out.push_back('}');
    } else if (j.is_array()) {
        out.push_back('[');
        for (size_t i = 0; i < j.size(); ++i) {
            if (i > 0) {
                out.append(", ");
            }
            dump_py_json_impl(j[i], out);
        }
        out.push_back(']');
    } else {
        out.append(j.dump(-1, ' ', false));
    }
}

std::string dump_py_json(const ordered_json & j) {
    std::string out;
    dump_py_json_impl(j, out);
    return out;
}

std::string normalize_tool_args_json(std::string_view args) {
    if (args.empty()) {
        return "{}";
    }
    bool        ok   = false;
    std::string norm = format_python_json(args, &ok);
    return ok ? norm : std::string(args);
}

std::string rstrip_spaces(std::string_view s) {
    size_t end = s.size();
    while (end > 0 && s[end - 1] == ' ') {
        --end;
    }
    return std::string(s.substr(0, end));
}

}  // namespace

// tool_call_id_map ---

bool tool_call_id_map::is_valid_mistral_id(std::string_view id) noexcept {
    if (id.size() != 9u) {
        return false;
    }
    for (unsigned char c : id) {
        const bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9');
        if (!ok) {
            return false;
        }
    }
    return true;
}

std::string tool_call_id_map::to_mistral(std::string_view external_id) {
    const std::string key(external_id);
    auto              it = ext_to_mistral_.find(key);
    if (it != ext_to_mistral_.end()) {
        return it->second;
    }

    if (is_valid_mistral_id(external_id) && used_mistral_.find(key) == used_mistral_.end()) {
        ext_to_mistral_[key] = key;
        mistral_to_ext_[key] = key;
        used_mistral_.insert(key);
        return key;
    }

    uint64_t salt = 0;
    for (;;) {
        const uint64_t h   = fnv1a_64(external_id, salt * 0x9e3779b97f4a7c15ull);
        std::string    mid = encode_base62_9(h);
        if (used_mistral_.find(mid) == used_mistral_.end()) {
            ext_to_mistral_[key] = mid;
            mistral_to_ext_[mid] = key;
            used_mistral_.insert(mid);
            return mid;
        }
        ++salt;
    }
}

std::string tool_call_id_map::to_external(std::string_view mistral_id) const {
    auto it = mistral_to_ext_.find(std::string(mistral_id));
    if (it != mistral_to_ext_.end()) {
        return it->second;
    }
    return std::string(mistral_id);
}

std::string tool_call_id_map::generate_fresh_id() {
    for (;;) {
        const uint64_t seq = ++gen_counter_;
        const uint64_t h   = fnv1a_64("mnfl_tc", seq * 0x9e3779b97f4a7c15ull);
        std::string    mid = encode_base62_9(h);
        if (used_mistral_.find(mid) == used_mistral_.end()) {
            used_mistral_.insert(mid);
            return mid;
        }
    }
}

void tool_call_id_map::clear() {
    ext_to_mistral_.clear();
    mistral_to_ext_.clear();
    used_mistral_.clear();
    gen_counter_ = 0;
}

// JSON formatting ---

std::string format_python_json(std::string_view json_text, bool * ok) {
    try {
        const auto parsed = ordered_json::parse(json_text.begin(), json_text.end());
        if (ok) *ok = true;
        return dump_py_json(parsed);
    } catch (...) {
        if (ok) *ok = false;
        return std::string(json_text);
    }
}

// Mistral v15 chat encoder ---

std::vector<int32_t> encode_chat_completion_v15(const tekken_tokenizer & tok,
                                                const chat_request &     req,
                                                tool_call_id_map *       id_map) {
    if (!tok.loaded()) {
        throw std::invalid_argument("encode_chat_completion_v15: tekken tokenizer not loaded");
    }

    tool_call_id_map   local_id_map;
    tool_call_id_map & ids = (id_map != nullptr) ? *id_map : local_id_map;

    // Step 1: Normalize messages identically to InstructRequestNormalizerV15.
    // Consecutive system messages stay separate.
    // Consecutive user messages coalesce with "\n\n".
    // Consecutive assistant messages coalesce text/thinking/tool_calls/prefix.
    // Consecutive tool messages are reordered to match latest assistant tool_call IDs.
    std::vector<chat_message> norm;
    std::vector<std::string>  latest_call_ids;

    auto flush_run = [&](std::vector<chat_message> & run) {
        if (run.empty()) {
            return;
        }
        const chat_role role = run[0].role;
        if (role == chat_role::SYSTEM) {
            for (const auto & m : run) {
                norm.push_back(m);
            }
        } else if (role == chat_role::USER) {
            chat_message agg;
            agg.role = chat_role::USER;
            for (const auto & m : run) {
                if (m.content.empty()) {
                    continue;
                }
                if (!agg.content.empty()) {
                    agg.content.append("\n\n");
                }
                agg.content.append(m.content);
            }
            norm.push_back(std::move(agg));
        } else if (role == chat_role::ASSISTANT) {
            chat_message agg;
            agg.role = chat_role::ASSISTANT;
            for (const auto & m : run) {
                if (m.has_thinking) {
                    if (agg.has_thinking) {
                        agg.thinking.append(m.thinking);
                    } else {
                        agg.has_thinking = true;
                        agg.thinking     = m.thinking;
                    }
                    agg.thinking_closed = m.thinking_closed;
                }
                if (!m.content.empty()) {
                    if (!agg.content.empty()) {
                        agg.content.append("\n\n");
                    }
                    agg.content.append(m.content);
                }
                for (const auto & tc : m.tool_calls) {
                    tool_call_spec ntc;
                    ntc.id        = tc.id.empty() ? ids.generate_fresh_id() : ids.to_mistral(tc.id);
                    ntc.name      = tc.name;
                    ntc.arguments = normalize_tool_args_json(tc.arguments);
                    agg.tool_calls.push_back(std::move(ntc));
                }
                agg.prefix = agg.prefix || m.prefix;
            }
            for (const auto & tc : agg.tool_calls) {
                latest_call_ids.push_back(tc.id);
            }
            norm.push_back(std::move(agg));
        } else if (role == chat_role::TOOL) {
            std::vector<chat_message> tmsgs;
            tmsgs.reserve(run.size());
            for (const auto & m : run) {
                chat_message tm = m;
                if (!tm.tool_call_id.empty()) {
                    tm.tool_call_id = ids.to_mistral(tm.tool_call_id);
                }
                tmsgs.push_back(std::move(tm));
            }
            std::unordered_map<std::string, size_t> call_rank;
            for (size_t i = 0; i < latest_call_ids.size(); ++i) {
                call_rank[latest_call_ids[i]] = i;
            }
            std::vector<size_t> orig_idx(tmsgs.size());
            for (size_t i = 0; i < tmsgs.size(); ++i) {
                orig_idx[i] = i;
            }
            std::stable_sort(orig_idx.begin(), orig_idx.end(), [&](size_t a, size_t b) {
                auto         ita = call_rank.find(tmsgs[a].tool_call_id);
                auto         itb = call_rank.find(tmsgs[b].tool_call_id);
                const size_t ra  = (ita == call_rank.end()) ? std::numeric_limits<size_t>::max() : ita->second;
                const size_t rb  = (itb == call_rank.end()) ? std::numeric_limits<size_t>::max() : itb->second;
                if (ra != rb) {
                    return ra < rb;
                }
                return a < b;
            });
            for (size_t idx : orig_idx) {
                norm.push_back(std::move(tmsgs[idx]));
            }
            latest_call_ids.clear();
        }
        run.clear();
    };

    std::vector<chat_message> current_run;
    for (const auto & m : req.messages) {
        if (!current_run.empty() && current_run[0].role != m.role) {
            flush_run(current_run);
        }
        current_run.push_back(m);
    }
    flush_run(current_run);

    // Step 2: Build v15 ModelSettings JSON (top-level keys sorted alphabetically: json_schema, reasoning_effort).
    const model_settings_spec & msb = tok.model_settings();
    ordered_json                settings_obj = ordered_json::object();

    // json_schema first (alphabetically before reasoning_effort).
    if (req.response_format.type == response_format_type::JSON_SCHEMA) {
        if (req.response_format.schema_json.empty()) {
            throw std::invalid_argument("response_format json_schema requires non-empty schema_json");
        }
        settings_obj["json_schema"] =
            ordered_json::parse(req.response_format.schema_json.begin(), req.response_format.schema_json.end());
    } else if (req.response_format.type == response_format_type::JSON_OBJECT) {
        ordered_json any_of = ordered_json::array();
        any_of.push_back(ordered_json{{"type", "object"}});
        any_of.push_back(ordered_json{{"type", "array"}});
        settings_obj["json_schema"] = ordered_json{{"anyOf", std::move(any_of)}};
    }

    // reasoning_effort second.
    if (msb.has_reasoning_effort) {
        if (req.disable_reasoning_effort) {
            if (!msb.reasoning_effort_accepts_none) {
                throw std::invalid_argument("reasoning_effort cannot be disabled for this model");
            }
            // Explicitly disabled: omit "reasoning_effort" from [MODEL_SETTINGS] (honors accepts_none: true).
        } else {
            std::string effort = req.reasoning_effort;
            if (effort.empty()) {
                effort = msb.reasoning_effort_default;
            }
            if (!effort.empty()) {
                if (!msb.reasoning_effort_values.empty()) {
                    const bool valid = std::find(msb.reasoning_effort_values.begin(),
                                                 msb.reasoning_effort_values.end(),
                                                 effort) != msb.reasoning_effort_values.end();
                    if (!valid) {
                        throw std::invalid_argument("Unsupported reasoning_effort: " + effort);
                    }
                }
                settings_obj["reasoning_effort"] = effort;
            }
        }
    }

    // Step 3: Build [AVAILABLE_TOOLS] JSON payload if tools are provided.
    std::string tools_json_str;
    if (!req.tools.empty()) {
        ordered_json arr = ordered_json::array();
        for (const auto & t : req.tools) {
            ordered_json fn = ordered_json::object();
            fn["name"]        = t.name;
            fn["description"] = t.description;
            if (t.parameters_json.empty()) {
                fn["parameters"] = ordered_json::object();
            } else {
                fn["parameters"] = ordered_json::parse(t.parameters_json.begin(), t.parameters_json.end());
            }
            ordered_json item = ordered_json::object();
            item["type"]      = "function";
            item["function"]  = std::move(fn);
            arr.push_back(std::move(item));
        }
        tools_json_str = dump_py_json(arr);
    }

    const std::string settings_json_str = settings_obj.empty() ? std::string() : dump_py_json(settings_obj);

    // Step 4: Emit exact Mistral v15 token ID stream.
    const tekken_special_ids & sp = tok.special_ids();
    std::vector<int32_t>       out;
    out.push_back(sp.bos);

    bool seen_first_user = false;
    for (const auto & m : norm) {
        switch (m.role) {
            case chat_role::SYSTEM: {
                out.push_back(sp.begin_system);
                tok.encode_append(m.content, out);
                out.push_back(sp.end_system);
                break;
            }
            case chat_role::USER: {
                const bool is_first = !seen_first_user;
                seen_first_user     = true;
                if (is_first) {
                    if (!tools_json_str.empty()) {
                        out.push_back(sp.begin_tools);
                        tok.encode_append(tools_json_str, out);
                        out.push_back(sp.end_tools);
                    }
                    if (!settings_json_str.empty()) {
                        out.push_back(sp.begin_settings);
                        tok.encode_append(settings_json_str, out);
                        out.push_back(sp.end_settings);
                    }
                }
                out.push_back(sp.begin_inst);
                tok.encode_append(m.content, out);
                out.push_back(sp.end_inst);
                break;
            }
            case chat_role::ASSISTANT: {
                if (m.has_thinking) {
                    out.push_back(sp.begin_think);
                    tok.encode_append(m.thinking, out);
                    if (m.thinking_closed) {
                        out.push_back(sp.end_think);
                    }
                }
                if (!m.content.empty()) {
                    if (!m.has_thinking && m.prefix) {
                        const std::string trimmed = rstrip_spaces(m.content);
                        tok.encode_append(trimmed, out);
                    } else {
                        tok.encode_append(m.content, out);
                    }
                }
                for (const auto & tc : m.tool_calls) {
                    out.push_back(sp.tool_calls);
                    tok.encode_append(tc.name, out);
                    out.push_back(sp.args);
                    tok.encode_append(tc.arguments, out);
                }
                if (!m.prefix) {
                    out.push_back(sp.eos);
                }
                break;
            }
            case chat_role::TOOL: {
                out.push_back(sp.begin_tool_results);
                tok.encode_append(m.content, out);
                out.push_back(sp.end_tool_results);
                break;
            }
        }
    }

    return out;
}

}  // namespace mnfl::vocab
