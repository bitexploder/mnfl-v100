#include "mistral_chat.h"
#include "mistral_stream_parser.h"
#include "tekken.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

namespace {

using mnfl::vocab::chat_message;
using mnfl::vocab::chat_request;
using mnfl::vocab::chat_role;
using mnfl::vocab::encode_chat_completion_v15;
using mnfl::vocab::mistral_stream_parser;
using mnfl::vocab::response_format_type;
using mnfl::vocab::special_token_policy;
using mnfl::vocab::stream_event;
using mnfl::vocab::stream_event_type;
using mnfl::vocab::stream_parser_state;
using mnfl::vocab::tekken_special_ids;
using mnfl::vocab::tekken_tokenizer;
using mnfl::vocab::tool_call_id_map;
using mnfl::vocab::tool_call_spec;
using mnfl::vocab::tool_definition;
using mnfl::vocab::utf8_stream_decoder;

using ordered_json = nlohmann::ordered_json;

int g_pass = 0;
int g_fail = 0;

void report_pass(const std::string & name) {
    ++g_pass;
    std::printf("  [PASS] %s\n", name.c_str());
}

void report_fail(const std::string & name, const std::string & detail) {
    ++g_fail;
    std::fprintf(stderr, "  [FAIL] %s: %s\n", name.c_str(), detail.c_str());
}

bool check_tokens_equal(const std::string &          name,
                        const std::vector<int32_t> & got,
                        const std::vector<int32_t> & want,
                        const tekken_tokenizer &     tok) {
    if (got == want) {
        return true;
    }
    size_t diff_idx = 0;
    while (diff_idx < got.size() && diff_idx < want.size() && got[diff_idx] == want[diff_idx]) {
        ++diff_idx;
    }
    std::string msg = "len got=" + std::to_string(got.size()) + " want=" + std::to_string(want.size()) +
                      " first_diff@" + std::to_string(diff_idx);
    if (diff_idx < got.size()) {
        msg += " got_id=" + std::to_string(got[diff_idx]);
    }
    if (diff_idx < want.size()) {
        msg += " want_id=" + std::to_string(want[diff_idx]);
    }
    msg += "\n    got_keep : " + tok.decode(got, special_token_policy::KEEP);
    msg += "\n    want_keep: " + tok.decode(want, special_token_policy::KEEP);
    report_fail(name, msg);
    return false;
}

chat_request parse_golden_chat_request(const ordered_json & rj) {
    chat_request req;

    if (rj.contains("reasoning_effort") && rj["reasoning_effort"].is_string()) {
        req.reasoning_effort = rj["reasoning_effort"].get<std::string>();
    }

    if (rj.contains("response_format") && rj["response_format"].is_object()) {
        const auto & rf   = rj["response_format"];
        const auto   type = rf.value("type", std::string("text"));
        if (type == "json_object") {
            req.response_format.type = response_format_type::JSON_OBJECT;
        } else if (type == "json_schema") {
            req.response_format.type        = response_format_type::JSON_SCHEMA;
            req.response_format.schema_json = rf.at("json_schema").at("schema").dump();
        }
    }

    if (rj.contains("tools") && rj["tools"].is_array()) {
        for (const auto & tj : rj["tools"]) {
            tool_definition td;
            td.name            = tj.at("name").get<std::string>();
            td.description     = tj.value("description", std::string());
            td.parameters_json = tj.contains("parameters") ? tj["parameters"].dump() : "{}";
            req.tools.push_back(std::move(td));
        }
    }

    for (const auto & mj : rj.at("messages")) {
        chat_message m;
        const auto   role = mj.at("role").get<std::string>();
        if (role == "system") {
            m.role = chat_role::SYSTEM;
        } else if (role == "user") {
            m.role = chat_role::USER;
        } else if (role == "assistant") {
            m.role = chat_role::ASSISTANT;
        } else if (role == "tool") {
            m.role = chat_role::TOOL;
        } else {
            throw std::invalid_argument("unknown role: " + role);
        }

        if (mj.contains("content") && mj["content"].is_string()) {
            m.content = mj["content"].get<std::string>();
        }
        if (mj.contains("thinking") && mj["thinking"].is_string()) {
            m.has_thinking    = true;
            m.thinking        = mj["thinking"].get<std::string>();
            m.thinking_closed = mj.value("thinking_closed", true);
        }
        if (mj.contains("prefix") && mj["prefix"].is_boolean()) {
            m.prefix = mj["prefix"].get<bool>();
        }
        if (mj.contains("tool_call_id") && mj["tool_call_id"].is_string()) {
            m.tool_call_id = mj["tool_call_id"].get<std::string>();
        }
        if (mj.contains("name") && mj["name"].is_string()) {
            m.tool_name = mj["name"].get<std::string>();
        }
        if (mj.contains("tool_calls") && mj["tool_calls"].is_array()) {
            for (const auto & tcj : mj["tool_calls"]) {
                tool_call_spec tc;
                tc.id        = tcj.value("id", std::string());
                tc.name      = tcj.at("name").get<std::string>();
                tc.arguments = tcj.value("arguments", std::string());
                m.tool_calls.push_back(std::move(tc));
            }
        }
        req.messages.push_back(std::move(m));
    }

    return req;
}

void run_golden_suite(const tekken_tokenizer & tok, const std::string & golden_path) {
    std::printf("\n=== Golden Parity Suite (%s) ===\n", golden_path.c_str());
    std::ifstream ifs(golden_path);
    if (!ifs) {
        report_fail("open_golden_json", "cannot open " + golden_path);
        return;
    }
    ordered_json doc;
    ifs >> doc;

    // Raw BPE cases
    const auto & raw_cases = doc.at("raw_cases");
    for (const auto & c : raw_cases) {
        const std::string          name       = "raw/" + c.at("name").get<std::string>();
        const std::string          text       = c.at("text").get<std::string>();
        const bool                 bos        = c.at("bos").get<bool>();
        const bool                 eos        = c.at("eos").get<bool>();
        const std::vector<int32_t> want       = c.at("tokens").get<std::vector<int32_t>>();
        const std::string          want_keep  = c.at("decode_keep").get<std::string>();
        const std::string          want_ign   = c.at("decode_ignore").get<std::string>();

        const std::vector<int32_t> got = tok.encode(text, bos, eos);
        if (!check_tokens_equal(name, got, want, tok)) {
            continue;
        }
        const std::string got_keep = tok.decode(got, special_token_policy::KEEP);
        const std::string got_ign  = tok.decode(got, special_token_policy::IGNORE);
        if (got_keep != want_keep) {
            report_fail(name, "decode_keep mismatch: got='" + got_keep + "' want='" + want_keep + "'");
            continue;
        }
        if (got_ign != want_ign) {
            report_fail(name, "decode_ignore mismatch: got='" + got_ign + "' want='" + want_ign + "'");
            continue;
        }
        report_pass(name + " (" + std::to_string(got.size()) + " toks)");
    }

    // Chat v15 cases
    const auto & chat_cases = doc.at("chat_cases");
    for (const auto & c : chat_cases) {
        const std::string          name      = "chat/" + c.at("name").get<std::string>();
        const std::vector<int32_t> want      = c.at("tokens").get<std::vector<int32_t>>();
        const std::string          want_keep = c.at("decode_keep").get<std::string>();
        const std::string          want_ign  = c.at("decode_ignore").get<std::string>();

        const chat_request         req = parse_golden_chat_request(c.at("request"));
        const std::vector<int32_t> got = encode_chat_completion_v15(tok, req);
        if (!check_tokens_equal(name, got, want, tok)) {
            continue;
        }
        const std::string got_keep = tok.decode(got, special_token_policy::KEEP);
        const std::string got_ign  = tok.decode(got, special_token_policy::IGNORE);
        if (got_keep != want_keep) {
            report_fail(name, "decode_keep mismatch");
            continue;
        }
        if (got_ign != want_ign) {
            report_fail(name, "decode_ignore mismatch");
            continue;
        }
        report_pass(name + " (" + std::to_string(got.size()) + " toks)");
    }
}

void run_unit_tests(const tekken_tokenizer & tok) {
    std::printf("\n=== Unit Tests (Policies, Round-Trip, tool_call_id_map, Stream Parser) ===\n");
    const tekken_special_ids & sp = tok.special_ids();

    // 1. SpecialTokenPolicy::RAISE behavior
    {
        bool threw_on_special = false;
        try {
            (void)tok.decode({sp.bos, 1065}, special_token_policy::RAISE);
        } catch (const std::invalid_argument &) {
            threw_on_special = true;
        }
        const std::string reg_ok = tok.decode(tok.encode("hello", false, false), special_token_policy::RAISE);
        if (threw_on_special && reg_ok == "hello") {
            report_pass("unit/special_token_policy_raise");
        } else {
            report_fail("unit/special_token_policy_raise", "unexpected RAISE behavior");
        }
    }

    // 2. Single-byte fallback ranks 0..255 (token IDs 1000..1255)
    {
        bool ok = true;
        for (int b = 0; b < 256; ++b) {
            const std::string_view sv = tok.token_bytes(tok.num_special_tokens() + b);
            if (sv.size() != 1u || static_cast<unsigned char>(sv[0]) != static_cast<unsigned char>(b)) {
                ok = false;
                break;
            }
        }
        if (ok) {
            report_pass("unit/byte_fallback_0_255");
        } else {
            report_fail("unit/byte_fallback_0_255", "byte fallback mismatch");
        }
    }

    // 3. Invalid reasoning_effort rejected + explicit disable_reasoning_effort omits key (accepts_none: true)
    {
        chat_request req;
        req.messages.push_back(chat_message{chat_role::USER, "hi", false, {}, true, {}, {}, {}, false});
        req.reasoning_effort = "none";
        bool threw           = false;
        try {
            (void)encode_chat_completion_v15(tok, req);
        } catch (const std::invalid_argument &) {
            threw = true;
        }
        if (threw) {
            report_pass("unit/reject_invalid_reasoning_effort");
        } else {
            report_fail("unit/reject_invalid_reasoning_effort", "expected invalid_argument for effort='none'");
        }

        chat_request req_off;
        req_off.messages.push_back(chat_message{chat_role::USER, "hi", false, {}, true, {}, {}, {}, false});
        req_off.disable_reasoning_effort = true;
        const auto        ids_off  = encode_chat_completion_v15(tok, req_off);
        const std::string wire_off = tok.decode(ids_off, special_token_policy::KEEP);
        if (wire_off.find("reasoning_effort") == std::string::npos &&
            wire_off.find("[MODEL_SETTINGS]") == std::string::npos) {
            report_pass("unit/disable_reasoning_effort_omits_key");
        } else {
            report_fail("unit/disable_reasoning_effort_omits_key", "wire=" + wire_off);
        }
    }

    // 4. tool_call_id_map: valid preservation, OpenAI/Anthropic normalization, uniqueness, reverse lookup
    {
        tool_call_id_map m;
        const std::string keep = m.to_mistral("abc123XYZ");
        const std::string oai  = m.to_mistral("call_9876543210abcdef_long_id");
        const std::string ant  = m.to_mistral("toolu_01A2B3C4D5E6F7G8H9");
        const std::string oai2 = m.to_mistral("call_9876543210abcdef_long_id");

        bool ok = (keep == "abc123XYZ") && tool_call_id_map::is_valid_mistral_id(oai) &&
                  tool_call_id_map::is_valid_mistral_id(ant) && (oai == oai2) && (oai != ant) &&
                  (m.to_external(oai) == "call_9876543210abcdef_long_id") &&
                  (m.to_external(ant) == "toolu_01A2B3C4D5E6F7G8H9");

        std::unordered_set<std::string> seen;
        seen.insert(keep);
        seen.insert(oai);
        seen.insert(ant);
        for (int i = 0; i < 1000 && ok; ++i) {
            const std::string ext = "call_batch_" + std::to_string(i);
            const std::string mid = m.to_mistral(ext);
            if (!tool_call_id_map::is_valid_mistral_id(mid) || !seen.insert(mid).second || m.to_external(mid) != ext) {
                ok = false;
            }
        }
        for (int i = 0; i < 100 && ok; ++i) {
            const std::string fid = m.generate_fresh_id();
            if (!tool_call_id_map::is_valid_mistral_id(fid) || !seen.insert(fid).second) {
                ok = false;
            }
        }
        if (ok) {
            report_pass("unit/tool_call_id_map_bijection_and_uniqueness");
        } else {
            report_fail("unit/tool_call_id_map_bijection_and_uniqueness", "mapping/collision invariant failed");
        }
    }

    // 5. External OpenAI/Anthropic tool_call_id normalization + tool result reordering inside v15 chat encoder
    {
        tool_call_id_map id_map;
        chat_request     req;
        req.reasoning_effort = "low";
        req.messages.push_back(chat_message{chat_role::USER, "Run two tools.", false, {}, true, {}, {}, {}, false});
        chat_message asst;
        asst.role = chat_role::ASSISTANT;
        asst.tool_calls.push_back(tool_call_spec{"toolu_01AAA_FIRST", "fn_a", "{\"x\":1}"});
        asst.tool_calls.push_back(tool_call_spec{"call_openai_SECOND", "fn_b", "{\"y\":2}"});
        req.messages.push_back(asst);
        // Supply tool results in reverse order with original external IDs -> encoder must sort to [res_a, res_b].
        chat_message tr2;
        tr2.role         = chat_role::TOOL;
        tr2.tool_call_id = "call_openai_SECOND";
        tr2.content      = "RES_B";
        chat_message tr1;
        tr1.role         = chat_role::TOOL;
        tr1.tool_call_id = "toolu_01AAA_FIRST";
        tr1.content      = "RES_A";
        req.messages.push_back(tr2);
        req.messages.push_back(tr1);

        const auto        ids  = encode_chat_completion_v15(tok, req, &id_map);
        const std::string wire = tok.decode(ids, special_token_policy::KEEP);
        const size_t      pa   = wire.find("[TOOL_RESULTS]RES_A[/TOOL_RESULTS]");
        const size_t      pb   = wire.find("[TOOL_RESULTS]RES_B[/TOOL_RESULTS]");
        if (pa != std::string::npos && pb != std::string::npos && pa < pb) {
            report_pass("unit/v15_external_id_reordering");
        } else {
            report_fail("unit/v15_external_id_reordering", "wire=" + wire);
        }
    }

    // Helper to feed token sequence through mistral_stream_parser
    auto run_stream = [&](const std::vector<int32_t> & seq,
                          bool                         call_finish = true,
                          tool_call_id_map *           id_map      = nullptr) {
        mistral_stream_parser     parser(tok, id_map);
        std::vector<stream_event> events;
        for (int32_t id : seq) {
            parser.push_token(id, events);
        }
        if (call_finish) {
            parser.finish(events);
        }
        return events;
    };

    auto collect_text = [](const std::vector<stream_event> & evs, stream_event_type t) {
        std::string out;
        for (const auto & e : evs) {
            if (e.type == t) {
                out.append(e.text);
            }
        }
        return out;
    };

    // 6. Stream parser: plain text content
    {
        auto seq = tok.encode("Hello streaming world!", false, true);
        auto evs = run_stream(seq);
        if (collect_text(evs, stream_event_type::TEXT_DELTA) == "Hello streaming world!" &&
            collect_text(evs, stream_event_type::REASONING_DELTA).empty()) {
            report_pass("stream/plain_text");
        } else {
            report_fail("stream/plain_text", "content mismatch");
        }
    }

    // 7. Stream parser: [THINK] ... [/THINK] + content
    {
        std::vector<int32_t> seq;
        seq.push_back(sp.begin_think);
        tok.encode_append("Let me compute 6*7.", seq);
        seq.push_back(sp.end_think);
        tok.encode_append("The answer is 42.", seq);
        seq.push_back(sp.eos);

        auto evs       = run_stream(seq);
        bool saw_r_end = false;
        for (const auto & e : evs) {
            if (e.type == stream_event_type::REASONING_END) saw_r_end = true;
        }
        if (saw_r_end && collect_text(evs, stream_event_type::REASONING_DELTA) == "Let me compute 6*7." &&
            collect_text(evs, stream_event_type::TEXT_DELTA) == "The answer is 42.") {
            report_pass("stream/think_then_content");
        } else {
            report_fail("stream/think_then_content", "reasoning/content split failed");
        }
    }

    // 8. Stream parser: multi-byte UTF-8 split across individual raw byte tokens (rocket emoji U+1F680 = F0 9F 9A 80)
    {
        std::vector<int32_t> seq = {
            tok.num_special_tokens() + 0xF0,
            tok.num_special_tokens() + 0x9F,
            tok.num_special_tokens() + 0x9A,
            tok.num_special_tokens() + 0x80,
            sp.eos,
        };
        mistral_stream_parser     parser(tok);
        std::vector<stream_event> evs;
        parser.push_token(seq[0], evs);
        const bool empty_after_1 = evs.empty();
        parser.push_token(seq[1], evs);
        const bool empty_after_2 = evs.empty();
        parser.push_token(seq[2], evs);
        const bool empty_after_3 = evs.empty();
        parser.push_token(seq[3], evs);
        const bool emitted_on_4 = (evs.size() == 1 && evs[0].text == "\xF0\x9F\x9A\x80");
        parser.push_token(seq[4], evs);
        if (empty_after_1 && empty_after_2 && empty_after_3 && emitted_on_4) {
            report_pass("stream/split_multibyte_utf8_buffering");
        } else {
            report_fail("stream/split_multibyte_utf8_buffering", "UTF-8 buffering failed");
        }
    }

    // 9. Stream parser: duplicate [THINK] absorbed inside REASONING
    {
        std::vector<int32_t> seq;
        seq.push_back(sp.begin_think);
        tok.encode_append("part1 ", seq);
        seq.push_back(sp.begin_think);
        tok.encode_append("part2", seq);
        seq.push_back(sp.end_think);
        tok.encode_append("done", seq);
        seq.push_back(sp.eos);

        auto evs = run_stream(seq);
        if (collect_text(evs, stream_event_type::REASONING_DELTA) == "part1 part2" &&
            collect_text(evs, stream_event_type::TEXT_DELTA) == "done") {
            report_pass("stream/duplicate_think_absorbed");
        } else {
            report_fail("stream/duplicate_think_absorbed", "duplicate [THINK] mishandled");
        }
    }

    // 10. Stream parser: stray [/THINK] absorbed in CONTENT
    {
        std::vector<int32_t> seq;
        tok.encode_append("before", seq);
        seq.push_back(sp.end_think);
        tok.encode_append("after", seq);
        seq.push_back(sp.eos);

        auto evs       = run_stream(seq);
        bool saw_r_end = false;
        for (const auto & e : evs) {
            if (e.type == stream_event_type::REASONING_END) saw_r_end = true;
        }
        if (!saw_r_end && collect_text(evs, stream_event_type::TEXT_DELTA) == "beforeafter") {
            report_pass("stream/stray_end_think_absorbed");
        } else {
            report_fail("stream/stray_end_think_absorbed", "stray [/THINK] mishandled");
        }
    }

    // 11. Stream parser: implicit [THINK] -> [TOOL_CALLS] closes reasoning before tool call
    {
        std::vector<int32_t> seq;
        seq.push_back(sp.begin_think);
        tok.encode_append("Need weather.", seq);
        seq.push_back(sp.tool_calls);
        tok.encode_append("get_weather", seq);
        seq.push_back(sp.args);
        tok.encode_append("{\"city\": \"Paris\"}", seq);
        seq.push_back(sp.eos);

        auto evs       = run_stream(seq);
        int  r_end_pos = -1;
        int  tc_pos    = -1;
        int  tc_end    = -1;
        std::string tc_name, tc_id, tc_args;
        for (size_t i = 0; i < evs.size(); ++i) {
            if (evs[i].type == stream_event_type::REASONING_END) r_end_pos = static_cast<int>(i);
            if (evs[i].type == stream_event_type::TOOL_CALL_START) {
                tc_pos  = static_cast<int>(i);
                tc_name = evs[i].tool_name;
                tc_id   = evs[i].tool_id;
            }
            if (evs[i].type == stream_event_type::TOOL_CALL_ARGS_DELTA) tc_args += evs[i].text;
            if (evs[i].type == stream_event_type::TOOL_CALL_END) tc_end = static_cast<int>(i);
        }
        if (r_end_pos >= 0 && tc_pos > r_end_pos && tc_end > tc_pos &&
            collect_text(evs, stream_event_type::REASONING_DELTA) == "Need weather." && tc_name == "get_weather" &&
            tool_call_id_map::is_valid_mistral_id(tc_id) && tc_args == "{\"city\": \"Paris\"}") {
            report_pass("stream/implicit_think_to_tool_calls");
        } else {
            report_fail("stream/implicit_think_to_tool_calls", "implicit close transition failed");
        }
    }

    // 12. Stream parser: explicit [CALL_ID] + [ARGS]
    {
        std::vector<int32_t> seq;
        seq.push_back(sp.tool_calls);
        tok.encode_append("read_file", seq);
        seq.push_back(sp.call_id);
        tok.encode_append("aBcDeF123", seq);
        seq.push_back(sp.args);
        tok.encode_append("{\"path\": \"README.md\"}", seq);
        seq.push_back(sp.eos);

        auto        evs = run_stream(seq);
        std::string name, id, args;
        for (const auto & e : evs) {
            if (e.type == stream_event_type::TOOL_CALL_START) {
                name = e.tool_name;
                id   = e.tool_id;
            }
            if (e.type == stream_event_type::TOOL_CALL_ARGS_DELTA) args += e.text;
        }
        if (name == "read_file" && id == "aBcDeF123" && args == "{\"path\": \"README.md\"}") {
            report_pass("stream/explicit_call_id_and_args");
        } else {
            report_fail("stream/explicit_call_id_and_args", "name=" + name + " id=" + id + " args=" + args);
        }
    }

    // 13. Stream parser: OPEN_BRACE fallback without [ARGS]
    {
        std::vector<int32_t> seq;
        seq.push_back(sp.tool_calls);
        tok.encode_append("search{\"q\": \"tekken\"}", seq);
        seq.push_back(sp.eos);

        auto        evs = run_stream(seq);
        std::string name, id, args;
        bool        ended = false;
        for (const auto & e : evs) {
            if (e.type == stream_event_type::TOOL_CALL_START) {
                name = e.tool_name;
                id   = e.tool_id;
            }
            if (e.type == stream_event_type::TOOL_CALL_ARGS_DELTA) args += e.text;
            if (e.type == stream_event_type::TOOL_CALL_END) ended = true;
        }
        if (name == "search" && tool_call_id_map::is_valid_mistral_id(id) && args == "{\"q\": \"tekken\"}" && ended) {
            report_pass("stream/open_brace_fallback");
        } else {
            report_fail("stream/open_brace_fallback", "name=" + name + " args=" + args);
        }
    }

    // 14. Stream parser: 3 parallel tool calls
    {
        std::vector<int32_t> seq;
        seq.push_back(sp.begin_think);
        tok.encode_append("Call 3 tools.", seq);
        seq.push_back(sp.end_think);
        for (int k = 0; k < 3; ++k) {
            seq.push_back(sp.tool_calls);
            tok.encode_append("tool_" + std::to_string(k), seq);
            seq.push_back(sp.args);
            tok.encode_append("{\"k\": " + std::to_string(k) + "}", seq);
        }
        seq.push_back(sp.eos);

        auto                            evs = run_stream(seq);
        std::vector<std::string>        names;
        std::vector<std::string>        args(3);
        std::unordered_set<std::string> unique_ids;
        int                             ends = 0;
        for (const auto & e : evs) {
            if (e.type == stream_event_type::TOOL_CALL_START) {
                names.push_back(e.tool_name);
                unique_ids.insert(e.tool_id);
            } else if (e.type == stream_event_type::TOOL_CALL_ARGS_DELTA && e.tool_index >= 0 && e.tool_index < 3) {
                args[static_cast<size_t>(e.tool_index)] += e.text;
            } else if (e.type == stream_event_type::TOOL_CALL_END) {
                ++ends;
            }
        }
        if (names.size() == 3 && unique_ids.size() == 3 && ends == 3 && names[0] == "tool_0" &&
            names[1] == "tool_1" && names[2] == "tool_2" && args[0] == "{\"k\": 0}" && args[1] == "{\"k\": 1}" &&
            args[2] == "{\"k\": 2}") {
            report_pass("stream/three_parallel_tool_calls");
        } else {
            report_fail("stream/three_parallel_tool_calls", "parallel parse mismatch");
        }
    }

    // 15. Stream parser: whitespace-only content before [TOOL_CALLS] dropped
    {
        std::vector<int32_t> seq;
        seq.push_back(sp.begin_think);
        tok.encode_append("Thinking.", seq);
        seq.push_back(sp.end_think);
        tok.encode_append(" \n\t ", seq);
        seq.push_back(sp.tool_calls);
        tok.encode_append("ping", seq);
        seq.push_back(sp.args);
        tok.encode_append("{}", seq);
        seq.push_back(sp.eos);

        auto evs = run_stream(seq);
        if (collect_text(evs, stream_event_type::TEXT_DELTA).empty()) {
            report_pass("stream/drop_whitespace_only_before_tools");
        } else {
            report_fail("stream/drop_whitespace_only_before_tools", "unexpected TEXT_DELTA emitted");
        }
    }

    // 16. Stream parser: whitespace-only content WITHOUT tool calls flushed on finish
    {
        auto seq = tok.encode("   \n", false, true);
        auto evs = run_stream(seq);
        if (collect_text(evs, stream_event_type::TEXT_DELTA) == "   \n") {
            report_pass("stream/keep_whitespace_only_without_tools");
        } else {
            report_fail("stream/keep_whitespace_only_without_tools", "whitespace content lost");
        }
    }

    // 17. Stream parser: EOS mid-reasoning closes cleanly and ignores trailing tokens
    {
        std::vector<int32_t> seq;
        seq.push_back(sp.begin_think);
        tok.encode_append("Truncated thought", seq);
        seq.push_back(sp.eos);
        tok.encode_append("MUST_NOT_APPEAR", seq);

        auto evs       = run_stream(seq);
        bool saw_r_end = false;
        for (const auto & e : evs) {
            if (e.type == stream_event_type::REASONING_END) saw_r_end = true;
        }
        if (saw_r_end && collect_text(evs, stream_event_type::REASONING_DELTA) == "Truncated thought" &&
            collect_text(evs, stream_event_type::TEXT_DELTA).empty()) {
            report_pass("stream/eos_mid_reasoning_and_ignore_trailing");
        } else {
            report_fail("stream/eos_mid_reasoning_and_ignore_trailing", "EOS handling failed");
        }
    }

    // 18. Stream parser: empty reasoning block [THINK][/THINK]
    {
        std::vector<int32_t> seq = {sp.begin_think, sp.end_think};
        tok.encode_append("Direct answer.", seq);
        seq.push_back(sp.eos);

        auto evs       = run_stream(seq);
        bool saw_r_end = false;
        for (const auto & e : evs) {
            if (e.type == stream_event_type::REASONING_END) saw_r_end = true;
        }
        if (saw_r_end && collect_text(evs, stream_event_type::REASONING_DELTA).empty() &&
            collect_text(evs, stream_event_type::TEXT_DELTA) == "Direct answer.") {
            report_pass("stream/empty_reasoning_block");
        } else {
            report_fail("stream/empty_reasoning_block", "empty think block mishandled");
        }
    }
}

}  // namespace

int main(int argc, char ** argv) {
    const std::string tekken_path =
        (argc > 1) ? argv[1] : "/path/to/models/NemoChonk-Nano-95B-A7B-Preview/tekken.json";
    const std::string golden_path = (argc > 2) ? argv[2] : "tekken_golden.json";

    std::printf("=== Loading Tekken v15 (%s) ===\n", tekken_path.c_str());
    const auto       t0 = std::chrono::steady_clock::now();
    tekken_tokenizer tok;
    std::string      err;
    if (!tok.load_file(tekken_path, &err)) {
        std::fprintf(stderr, "FATAL: load_file failed: %s\n", err.c_str());
        return 1;
    }
    const auto   t1      = std::chrono::steady_clock::now();
    const double load_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    std::printf("Loaded version=%s vocab_size=%d num_special=%d in %.1f ms\n",
                tok.version().c_str(),
                tok.vocab_size(),
                tok.num_special_tokens(),
                load_ms);

    if (tok.version() == "v15" && tok.vocab_size() == 262144 && tok.num_special_tokens() == 1000 &&
        load_ms < 150.0) {
        report_pass("load/tekken_v15_metadata_and_speed (<150ms)");
    } else {
        report_fail("load/tekken_v15_metadata_and_speed",
                    "version=" + tok.version() + " vocab=" + std::to_string(tok.vocab_size()) +
                        " load_ms=" + std::to_string(load_ms));
    }

    run_golden_suite(tok, golden_path);
    run_unit_tests(tok);

    std::printf("\n========================================\n");
    std::printf("MNFL VOCAB TEST SUMMARY: %d passed, %d failed\n", g_pass, g_fail);
    std::printf("========================================\n");
    return (g_fail == 0) ? 0 : 1;
}
