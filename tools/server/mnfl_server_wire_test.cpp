// CPU-only wire-protocol test suite for :
// Direct Tekken v15 loading from safetensors model directory (zero GGUF)
// /tokenize, /detokenize, tokenize_mixed, eval_llama_cmpl_schema with vocab == nullptr
// Multi-turn Anthropic /v1/messages (thinking + tool_use + tool_result + toolu_... LRU map)
// OpenAI /v1/chat/completions (streaming SSE + non-streaming, parallel tool calls,
// implicit [THINK]->[TOOL_CALLS] close, reasoning_effort, json_schema, split UTF-8)

#include "server-chat.h"
#include "server-common.h"
#include "server-mnfl-vocab.h"
#include "server-schema.h"
#include "server-task.h"
#include "server-tu.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

int g_passed = 0;
int g_failed = 0;

void check(bool cond, const std::string & msg) {
    if (cond) {
        ++g_passed;
    } else {
        ++g_failed;
        std::cerr << "[FAIL] " << msg << "\n";
    }
}

bool is_alnum9(const std::string & s) {
    if (s.size() != 9) {
        return false;
    }
    for (unsigned char c : s) {
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z'))) {
            return false;
        }
    }
    return true;
}

// Simulate token-by-token streaming through server_task_result_cmpl_partial + final.
struct stream_run_result {
    std::vector<json> sse_events;
    common_chat_msg   final_msg;
    json              final_json;
};

stream_run_result run_stream_simulation(const std::shared_ptr<server_mnfl_vocab> & vocab,
                                        task_response_type                         res_type,
                                        const std::vector<int32_t> &               gen_tokens,
                                        int32_t                                    n_prompt_tokens) {
    server_task task(SERVER_TASK_TYPE_COMPLETION);
    task.id                       = 42;
    task.params.stream            = true;
    task.params.res_type          = res_type;
    task.params.mnfl_vocab        = vocab;
    task.params.oaicompat_cmpl_id = "msg_mnfl_test_01";
    task.params.oaicompat_model   = "NemoChonk-Nano-95B-A7B-Preview";

    task_result_state state = task.create_state();
    stream_run_result out;

    int32_t n_dec = 0;
    for (size_t i = 0; i < gen_tokens.size(); ++i) {
        const int32_t tok = gen_tokens[i];
        ++n_dec;
        server_task_result_cmpl_partial partial;
        partial.id                    = task.id;
        partial.index                 = 0;
        partial.tokens                = { tok };
        partial.content               = vocab->token_piece(tok, false);
        partial.n_decoded             = n_dec;
        partial.n_prompt_tokens       = n_prompt_tokens;
        partial.n_prompt_tokens_cache = 0;
        partial.res_type              = res_type;
        partial.oaicompat_cmpl_id     = task.params.oaicompat_cmpl_id;
        partial.oaicompat_model       = task.params.oaicompat_model;
        partial.update(state);
        json ev = partial.to_json();
        if (ev.is_array()) {
            for (const auto & item : ev) {
                out.sse_events.push_back(item);
            }
        } else if (!ev.is_null()) {
            out.sse_events.push_back(ev);
        }
    }

    server_task_result_cmpl_final fin;
    fin.id                    = task.id;
    fin.index                 = 0;
    fin.stream                = true;
    fin.include_usage         = true;
    fin.stop                  = STOP_TYPE_EOS;
    fin.n_decoded             = n_dec;
    fin.n_prompt_tokens       = n_prompt_tokens;
    fin.n_prompt_tokens_cache = 0;
    fin.res_type              = res_type;
    fin.oaicompat_cmpl_id     = task.params.oaicompat_cmpl_id;
    fin.oaicompat_model       = task.params.oaicompat_model;
    fin.update(state);
    out.final_msg  = fin.oaicompat_msg;
    out.final_json = fin.to_json();
    if (out.final_json.is_array()) {
        for (const auto & item : out.final_json) {
            out.sse_events.push_back(item);
        }
    } else if (!out.final_json.is_null()) {
        out.sse_events.push_back(out.final_json);
    }
    return out;
}

json run_non_stream_simulation(const std::shared_ptr<server_mnfl_vocab> & vocab,
                               task_response_type                         res_type,
                               const std::vector<int32_t> &               gen_tokens,
                               int32_t                                    n_prompt_tokens) {
    server_task task(SERVER_TASK_TYPE_COMPLETION);
    task.id                       = 43;
    task.params.stream            = false;
    task.params.res_type          = res_type;
    task.params.mnfl_vocab        = vocab;
    task.params.oaicompat_cmpl_id = "msg_mnfl_test_02";
    task.params.oaicompat_model   = "NemoChonk-Nano-95B-A7B-Preview";

    task_result_state state = task.create_state();
    server_task_result_cmpl_final fin;
    fin.id                    = task.id;
    fin.index                 = 0;
    fin.stream                = false;
    fin.tokens                = gen_tokens;
    fin.content               = vocab->detokenize(gen_tokens, false);
    fin.stop                  = STOP_TYPE_EOS;
    fin.n_decoded             = static_cast<int32_t>(gen_tokens.size());
    fin.n_prompt_tokens       = n_prompt_tokens;
    fin.n_prompt_tokens_cache = 0;
    fin.res_type              = res_type;
    fin.oaicompat_cmpl_id     = task.params.oaicompat_cmpl_id;
    fin.oaicompat_model       = task.params.oaicompat_model;
    fin.update(state);
    return fin.to_json();
}

}  // namespace

int main(int argc, char ** argv) {
    const std::string model_dir =
        (argc > 1) ? std::string(argv[1])
                   : std::string("/path/to/models/NemoChonk-Nano-95B-A7B-Preview");

    std::cout << "MNFL wire-protocol test using model dir: " << model_dir << "\n";

    // 1. Direct path detection & Tekken v15 load (no GGUF)
    std::string det_dir, det_tk;
    check(server_mnfl_vocab::is_mnfl_model_path(model_dir, det_dir, det_tk),
          "is_mnfl_model_path detects model directory");
    check(det_dir == model_dir && det_tk == model_dir + "/tekken.json",
          "detected tekken.json inside model directory");

    std::string det_dir2, det_tk2;
    check(server_mnfl_vocab::is_mnfl_model_path(model_dir + "/params.json", det_dir2, det_tk2),
          "is_mnfl_model_path detects params.json path");
    check(det_dir2 == model_dir && det_tk2 == model_dir + "/tekken.json",
          "params.json resolves parent model dir and tekken.json");

    std::string det_dir3, det_tk3;
    check(!server_mnfl_vocab::is_mnfl_model_path("/tmp/not_a_real_model.gguf", det_dir3, det_tk3),
          "non-existent .gguf path is not detected as MNFL");

    auto vocab = std::make_shared<server_mnfl_vocab>();
    std::string err;
    const auto t0 = std::chrono::steady_clock::now();
    check(vocab->load(det_tk, err), "tekken.json loads cleanly: " + err);
    const double load_ms = std::chrono::duration<double, std::milli>(
                               std::chrono::steady_clock::now() - t0)
                               .count();
    std::cout << "  Tekken v15 loaded in " << load_ms << " ms (vocab=" << vocab->vocab_size() << ")\n";
    check(vocab->loaded(), "vocab->loaded() is true");
    check(vocab->vocab_size() == 262144, "vocab_size == 262144");
    check(vocab->bos_token() == 1 && vocab->eos_token() == 2, "BOS=1, EOS=2");
    check(vocab->think_open_token() == 34 && vocab->think_close_token() == 35 && vocab->tool_calls_token() == 9,
          "special tokens [THINK]=34, [/THINK]=35, [TOOL_CALLS]=9");
    check(vocab->is_eog(2) && !vocab->is_eog(1) && !vocab->is_eog(34), "EOG matches </s> (2) only");

    // 2. /tokenize & /detokenize round-trips + tokenize_mixed + schema eval with vocab == nullptr
    {
        const std::string sample = "Hello world! UTF-8: café 🌍 2+2=4";
        auto ids = vocab->tokenize(sample, false, false, false);
        check(!ids.empty(), "ordinary tokenize produces tokens");
        check(vocab->detokenize(ids, false) == sample, "detokenize round-trips UTF-8 & emoji exactly");

        auto sp_ids = vocab->tokenize("[THINK]plan[/THINK][TOOL_CALLS]bash", false, false, true);
        check(!sp_ids.empty() && sp_ids.front() == 34, "parse_special recognizes [THINK]=34");
        bool saw_close_think = false, saw_tool_calls = false;
        for (int32_t id : sp_ids) {
            if (id == 35) saw_close_think = true;
            if (id == 9) saw_tool_calls = true;
        }
        check(saw_close_think && saw_tool_calls, "parse_special recognizes [/THINK]=35 and [TOOL_CALLS]=9");

        json mixed = json::array({1, "[INST]", "hi", 4});
        auto mixed_ids = tokenize_mixed(nullptr, mixed, false, true, vocab.get());
        check(mixed_ids.size() >= 4 && mixed_ids.front() == 1 && mixed_ids[1] == 3 && mixed_ids.back() == 4,
              "tokenize_mixed works with llama_vocab == nullptr");

        server_tokens st(mixed_ids);
        check(st.validate_n_vocab(vocab->vocab_size()), "server_tokens::validate_n_vocab passes");

        common_params base_params;
        std::vector<llama_logit_bias> eog_bias = {{2, -INFINITY}};
        json req_data = {
            {"temperature", 0.7},
            {"max_tokens", 128},
            {"reasoning_budget_tokens", 2048},
            {"logit_bias", json::array({json::array({2, false}), json::array({"hello", -1.0})})},
            {"preserved_tokens", json::array({"[THINK]", "[/THINK]"})},
        };
        task_params tp = server_schema::eval_llama_cmpl_schema(nullptr, base_params, eog_bias, req_data, vocab.get());
        check(tp.n_predict == 128 && tp.sampling.reasoning_budget_tokens == 2048,
              "eval_llama_cmpl_schema works with llama_vocab == nullptr");
        check(tp.sampling.preserved_tokens.count(34) == 1 && tp.sampling.preserved_tokens.count(35) == 1,
              "eval_llama_cmpl_schema resolves preserved_tokens via Tekken");
    }

    // 3. Multi-turn Anthropic /v1/messages (Claude Code wire shape + toolu_... round-trip + SSE)
    {
        server_chat_params copt;
        copt.use_jinja       = true;
        copt.enable_thinking = true;
        copt.mnfl_vocab      = vocab;

        const std::string ext_tool_id = "toolu_01AbCdEfGhIjKlMnOpQrStUv";
        json anthropic_req = {
            {"model", "NemoChonk-Nano-95B-A7B-Preview"},
            {"max_tokens", 512},
            {"stream", true},
            {"thinking", {{"type", "enabled"}, {"budget_tokens", 10000}}},
            {"system", json::array({
                {{"type", "text"}, {"text", "x-anthropic-billing-header: cc_version=2.1; cc_entrypoint=cli;"}},
                {{"type", "text"}, {"text", "You are a concise coding assistant."}}
            })},
            {"tools", json::array({
                {
                    {"name", "bash"},
                    {"description", "Run a shell command"},
                    {"input_schema", {
                        {"type", "object"},
                        {"properties", {{"cmd", {{"type", "string"}}}}},
                        {"required", json::array({"cmd"})}
                    }}
                },
                {
                    {"name", "read_file"},
                    {"description", "Read a file"},
                    {"input_schema", {
                        {"type", "object"},
                        {"properties", {{"path", {{"type", "string"}}}}},
                        {"required", json::array({"path"})}
                    }}
                }
            })},
            {"messages", json::array({
                {{"role", "user"}, {"content", "Check the repo files."}},
                {
                    {"role", "assistant"},
                    {"content", json::array({
                        {{"type", "thinking"}, {"thinking", "Let's list the directory first."}},
                        {
                            {"type", "tool_use"},
                            {"id", ext_tool_id},
                            {"name", "bash"},
                            {"input", {{"cmd", "ls -la"}}}
                        }
                    })}
                },
                {
                    {"role", "user"},
                    {"content", json::array({
                        {
                            {"type", "tool_result"},
                            {"tool_use_id", ext_tool_id},
                            {"content", "README.md\nCMakeLists.txt"}
                        },
                        {{"type", "text"}, {"text", "Now inspect README.md."}}
                    })}
                }
            })}
        };

        json oai_body = server_chat_convert_anthropic_to_oai(anthropic_req);
        json parsed   = oaicompat_chat_params_parse(oai_body, copt);
        check(parsed.contains("prompt") && parsed.at("prompt").is_array(),
              "Anthropic -> Tekken v15 produces integer prompt token array");

        const auto prompt_ids = parsed.at("prompt").get<std::vector<int32_t>>();
        check(!prompt_ids.empty() && prompt_ids.front() == 1 && prompt_ids.back() == 4,
              "Anthropic v15 prompt starts with <s>(1) and ends with [/INST](4)");
        auto has_tok = [&](int32_t t) {
            for (int32_t x : prompt_ids) if (x == t) return true;
            return false;
        };
        check(has_tok(17) && has_tok(18), "Anthropic prompt contains [SYSTEM_PROMPT]..[/SYSTEM_PROMPT]");
        check(has_tok(36) && has_tok(37), "Anthropic prompt contains [MODEL_SETTINGS]..[/MODEL_SETTINGS]");
        check(has_tok(5) && has_tok(6), "Anthropic prompt contains [AVAILABLE_TOOLS]..[/AVAILABLE_TOOLS]");
        check(has_tok(34) && has_tok(35), "Anthropic prompt preserves turn-1 [THINK]..[/THINK]");
        check(has_tok(9) && has_tok(32) && has_tok(7) && has_tok(8),
              "Anthropic prompt encodes [TOOL_CALLS]/[ARGS]/[TOOL_RESULTS]/[/TOOL_RESULTS]");

        // Verify deterministic bidirectional tool_call_id LRU mapping
        const std::string mid9 = vocab->map_tool_id_to_mistral(ext_tool_id);
        check(is_alnum9(mid9), "mapped Mistral tool_call_id is valid 9-char alphanumeric: " + mid9);
        check(vocab->map_tool_id_to_external(mid9) == ext_tool_id,
              "bidirectional LRU map restores exact Anthropic toolu_... ID");

        // Build simulated generated token sequence with [THINK]...[/THINK][TOOL_CALLS]read_file[CALL_ID]<mid9>[ARGS]{...}</s>
        std::vector<int32_t> gen;
        auto push_str = [&](const std::string & s) {
            auto t = vocab->tokenize(s, false, false, false);
            gen.insert(gen.end(), t.begin(), t.end());
        };
        gen.push_back(34); // [THINK]
        push_str("I should read README.md next.");
        gen.push_back(35); // [/THINK]
        gen.push_back(9);  // [TOOL_CALLS]
        push_str("read_file");
        gen.push_back(33); // [CALL_ID]
        push_str(mid9);
        gen.push_back(32); // [ARGS]
        push_str("{\"path\":\"README.md\"}");
        gen.push_back(2);  // </s>

        // 3a. Streaming Anthropic SSE
        auto sr = run_stream_simulation(vocab, TASK_RESPONSE_TYPE_ANTHROPIC, gen, static_cast<int32_t>(prompt_ids.size()));
        int msg_starts = 0, msg_stops = 0;
        int think_starts = 0, think_stops = 0, sig_deltas = 0;
        int tool_starts = 0, tool_stops = 0;
        int think_stop_pos = -1, tool_start_pos = -1;
        std::string sse_think, sse_tool_name, sse_tool_id, sse_tool_args, sse_stop_reason;
        for (size_t i = 0; i < sr.sse_events.size(); ++i) {
            const auto & ev = sr.sse_events[i];
            const std::string et = ev.at("event").get<std::string>();
            const auto & d = ev.at("data");
            if (et == "message_start") {
                ++msg_starts;
            } else if (et == "message_stop") {
                ++msg_stops;
            } else if (et == "content_block_start") {
                const auto & cb = d.at("content_block");
                const std::string cbt = cb.at("type").get<std::string>();
                if (cbt == "thinking") {
                    ++think_starts;
                    check(d.at("index").get<int>() == 0, "Anthropic thinking block is index 0");
                } else if (cbt == "tool_use") {
                    ++tool_starts;
                    tool_start_pos = static_cast<int>(i);
                    check(d.at("index").get<int>() == 1, "Anthropic tool_use block is index 1 (no empty text block)");
                    sse_tool_name = cb.at("name").get<std::string>();
                    sse_tool_id   = cb.at("id").get<std::string>();
                    check(cb.contains("input") && cb.at("input").is_object(), "tool_use start includes input: {}");
                }
            } else if (et == "content_block_delta") {
                const auto & delta = d.at("delta");
                const std::string dt = delta.at("type").get<std::string>();
                if (dt == "thinking_delta") {
                    sse_think += delta.at("thinking").get<std::string>();
                } else if (dt == "signature_delta") {
                    ++sig_deltas;
                } else if (dt == "input_json_delta") {
                    sse_tool_args += delta.at("partial_json").get<std::string>();
                }
            } else if (et == "content_block_stop") {
                const int idx = d.at("index").get<int>();
                if (idx == 0) {
                    ++think_stops;
                    think_stop_pos = static_cast<int>(i);
                } else if (idx == 1) {
                    ++tool_stops;
                }
            } else if (et == "message_delta") {
                sse_stop_reason = d.at("delta").at("stop_reason").get<std::string>();
            }
        }
        check(msg_starts == 1 && msg_stops == 1, "Anthropic SSE emits exactly 1 message_start & 1 message_stop");
        check(think_starts == 1 && sig_deltas == 1 && think_stops == 1,
              "Anthropic SSE starts, signs, and stops thinking block exactly once");
        check(tool_starts == 1 && tool_stops == 1,
              "Anthropic SSE starts and stops tool_use block exactly once");
        check(think_stop_pos >= 0 && tool_start_pos > think_stop_pos,
              "Anthropic SSE closes thinking block BEFORE opening tool_use block");
        check(sse_think == "I should read README.md next.", "Anthropic SSE thinking text exact");
        check(sse_tool_name == "read_file", "Anthropic SSE tool_use name exact");
        check(sse_tool_id == ext_tool_id, "Anthropic SSE tool_use id round-trips external toolu_... ID");
        check(sse_tool_args == "{\"path\":\"README.md\"}", "Anthropic SSE tool_use JSON args exact");
        check(sse_stop_reason == "tool_use", "Anthropic SSE stop_reason is tool_use");

        // 3b. Non-streaming Anthropic JSON
        json anth_nonstream = run_non_stream_simulation(
            vocab, TASK_RESPONSE_TYPE_ANTHROPIC, gen, static_cast<int32_t>(prompt_ids.size()));
        check(anth_nonstream.at("stop_reason") == "tool_use", "Anthropic non-stream stop_reason == tool_use");
        check(anth_nonstream.at("content").size() == 2, "Anthropic non-stream has 2 blocks (thinking + tool_use)");
        check(anth_nonstream.at("content")[0].at("type") == "thinking" &&
                  anth_nonstream.at("content")[0].at("thinking") == "I should read README.md next.",
              "Anthropic non-stream thinking block exact");
        check(anth_nonstream.at("content")[1].at("type") == "tool_use" &&
                  anth_nonstream.at("content")[1].at("id") == ext_tool_id &&
                  anth_nonstream.at("content")[1].at("name") == "read_file" &&
                  anth_nonstream.at("content")[1].at("input").at("path") == "README.md",
              "Anthropic non-stream tool_use block exact");
    }

    // 4. OpenAI /v1/chat/completions: parallel tool calls + implicit [THINK]->[TOOL_CALLS] close + json_schema + reasoning_effort
    {
        server_chat_params copt;
        copt.use_jinja       = true;
        copt.enable_thinking = true;
        copt.mnfl_vocab      = vocab;

        json oai_req = {
            {"model", "NemoChonk-Nano-95B-A7B-Preview"},
            {"reasoning_effort", "max"},
            {"response_format", {
                {"type", "json_schema"},
                {"json_schema", {
                    {"name", "weather_report"},
                    {"schema", {
                        {"type", "object"},
                        {"properties", {
                            {"city", {{"type", "string"}}},
                            {"temp_c", {{"type", "number"}}}
                        }},
                        {"required", json::array({"city", "temp_c"})}
                    }}
                }}
            }},
            {"tools", json::array({
                {
                    {"type", "function"},
                    {"function", {
                        {"name", "get_weather"},
                        {"description", "Weather lookup"},
                        {"parameters", {{"type", "object"}, {"properties", {{"city", {{"type", "string"}}}}}}}
                    }}
                },
                {
                    {"type", "function"},
                    {"function", {
                        {"name", "get_time"},
                        {"description", "Current time"},
                        {"parameters", {{"type", "object"}, {"properties", {{"tz", {{"type", "string"}}}}}}}
                    }}
                }
            })},
            {"messages", json::array({
                {{"role", "system"}, {"content", "Return structured weather."}},
                {{"role", "user"}, {"content", "Paris weather and time?"}}
            })}
        };

        json parsed = oaicompat_chat_params_parse(oai_req, copt);
        const auto prompt_ids = parsed.at("prompt").get<std::vector<int32_t>>();
        const std::string prompt_txt = vocab->detokenize(prompt_ids, true);
        check(prompt_txt.find("\"reasoning_effort\": \"max\"") != std::string::npos,
              "OpenAI reasoning_effort=max encoded into [MODEL_SETTINGS]");
        check(prompt_txt.find("\"json_schema\"") != std::string::npos,
              "OpenAI response_format json_schema encoded into [MODEL_SETTINGS]");

        // Verify eval_llama_cmpl_schema accepts parsed params cleanly (no GBNF rejection!)
        common_params base_params;
        std::vector<llama_logit_bias> eog_bias = {{2, -INFINITY}};
        task_params tp = server_schema::eval_llama_cmpl_schema(nullptr, base_params, eog_bias, parsed, vocab.get());
        check(tp.chat_parser_params.parse_tool_calls, "OpenAI request enables parse_tool_calls");

        // Verify medium/none reasoning_effort normalization (does not throw on tekken.json values [low,high,max])
        json oai_med = {
            {"reasoning_effort", "medium"},
            {"messages", json::array({{{"role", "user"}, {"content", "Hi"}}})}
        };
        json parsed_med = oaicompat_chat_params_parse(oai_med, copt);
        check(vocab->detokenize(parsed_med.at("prompt").get<std::vector<int32_t>>(), true)
                  .find("\"reasoning_effort\": \"high\"") != std::string::npos,
              "reasoning_effort=medium normalizes to high");

        json oai_none = {
            {"reasoning_effort", "none"},
            {"messages", json::array({{{"role", "user"}, {"content", "Hi"}}})}
        };
        json parsed_none = oaicompat_chat_params_parse(oai_none, copt);
        check(vocab->detokenize(parsed_none.at("prompt").get<std::vector<int32_t>>(), true)
                  .find("reasoning_effort") == std::string::npos &&
                  parsed_none.at("reasoning_budget_tokens").get<int32_t>() == 0,
              "reasoning_effort=none omits reasoning_effort and sets budget=0 when accepts_none=true");

        // Simulated model output: IMPLICIT [THINK] -> [TOOL_CALLS] close + 2 parallel tool calls (no [CALL_ID] -> fresh 9-char IDs)
        std::vector<int32_t> gen;
        auto push_str = [&](const std::string & s) {
            auto t = vocab->tokenize(s, false, false, false);
            gen.insert(gen.end(), t.begin(), t.end());
        };
        gen.push_back(34); // [THINK]
        push_str("Need both weather and time.");
        // NO [/THINK] -> implicit close when [TOOL_CALLS] arrives!
        gen.push_back(9);  // [TOOL_CALLS]
        push_str("get_weather");
        gen.push_back(32); // [ARGS]
        push_str("{\"city\":\"Paris\"}");
        gen.push_back(9);  // [TOOL_CALLS]
        push_str("get_time");
        gen.push_back(32); // [ARGS]
        push_str("{\"tz\":\"CET\"}");
        gen.push_back(2);  // </s>

        // 4a. OpenAI streaming SSE
        auto sr = run_stream_simulation(vocab, TASK_RESPONSE_TYPE_OAI_CHAT, gen, static_cast<int32_t>(prompt_ids.size()));
        std::string agg_reasoning, agg_content, agg_finish;
        std::vector<common_chat_tool_call> agg_tools(2);
        for (const auto & chunk : sr.sse_events) {
            if (!chunk.contains("choices") || chunk.at("choices").empty()) continue;
            const auto & ch = chunk.at("choices")[0];
            if (ch.contains("finish_reason") && ch.at("finish_reason").is_string()) {
                agg_finish = ch.at("finish_reason").get<std::string>();
            }
            if (!ch.contains("delta") || !ch.at("delta").is_object()) continue;
            const auto & delta = ch.at("delta");
            if (delta.contains("reasoning_content") && delta.at("reasoning_content").is_string()) {
                agg_reasoning += delta.at("reasoning_content").get<std::string>();
            }
            if (delta.contains("content") && delta.at("content").is_string()) {
                agg_content += delta.at("content").get<std::string>();
            }
            if (delta.contains("tool_calls") && delta.at("tool_calls").is_array()) {
                for (const auto & tc : delta.at("tool_calls")) {
                    const size_t idx = tc.at("index").get<size_t>();
                    if (idx < agg_tools.size()) {
                        if (tc.contains("id") && tc.at("id").is_string()) {
                            agg_tools[idx].id = tc.at("id").get<std::string>();
                        }
                        if (tc.contains("function") && tc.at("function").is_object()) {
                            const auto & fn = tc.at("function");
                            if (fn.contains("name") && fn.at("name").is_string()) {
                                agg_tools[idx].name += fn.at("name").get<std::string>();
                            }
                            if (fn.contains("arguments") && fn.at("arguments").is_string()) {
                                agg_tools[idx].arguments += fn.at("arguments").get<std::string>();
                            }
                        }
                    }
                }
            }
        }
        check(agg_reasoning == "Need both weather and time.",
              "OpenAI SSE implicit [THINK]->[TOOL_CALLS] preserves reasoning_content");
        check(agg_content.empty(), "OpenAI SSE has no spurious content before tool_calls");
        check(agg_tools[0].name == "get_weather" && agg_tools[0].arguments == "{\"city\":\"Paris\"}",
              "OpenAI SSE parallel tool 0 exact");
        check(agg_tools[1].name == "get_time" && agg_tools[1].arguments == "{\"tz\":\"CET\"}",
              "OpenAI SSE parallel tool 1 exact");
        check(is_alnum9(agg_tools[0].id) && is_alnum9(agg_tools[1].id) && agg_tools[0].id != agg_tools[1].id,
              "OpenAI SSE generates distinct 9-char alphanumeric tool_call IDs");
        check(agg_finish == "tool_calls", "OpenAI SSE finish_reason == tool_calls");

        // 4b. OpenAI non-streaming JSON
        json oai_nonstream = run_non_stream_simulation(
            vocab, TASK_RESPONSE_TYPE_OAI_CHAT, gen, static_cast<int32_t>(prompt_ids.size()));
        const auto & ch0 = oai_nonstream.at("choices")[0];
        check(ch0.at("finish_reason") == "tool_calls", "OpenAI non-stream finish_reason == tool_calls");
        const auto & msg0 = ch0.at("message");
        check(msg0.at("reasoning_content") == "Need both weather and time.",
              "OpenAI non-stream reasoning_content exact");
        check(msg0.at("tool_calls").size() == 2, "OpenAI non-stream emits 2 parallel tool_calls");
        check(msg0.at("tool_calls")[0].at("function").at("name") == "get_weather" &&
                  msg0.at("tool_calls")[1].at("function").at("name") == "get_time",
              "OpenAI non-stream parallel tool_calls names exact");

        // 4c. Anthropic streaming on implicit [THINK] -> 2 parallel tool calls (strict block ordering!)
        auto sr_anth = run_stream_simulation(vocab, TASK_RESPONSE_TYPE_ANTHROPIC, gen, static_cast<int32_t>(prompt_ids.size()));
        std::vector<std::string> block_trace;
        for (const auto & ev : sr_anth.sse_events) {
            const std::string et = ev.at("event").get<std::string>();
            const auto & d = ev.at("data");
            if (et == "content_block_start") {
                block_trace.push_back("start:" + std::to_string(d.at("index").get<int>()) + ":" +
                                      d.at("content_block").at("type").get<std::string>());
            } else if (et == "content_block_stop") {
                block_trace.push_back("stop:" + std::to_string(d.at("index").get<int>()));
            }
        }
        const std::vector<std::string> expected_trace = {
            "start:0:thinking", "stop:0",
            "start:1:tool_use", "stop:1",
            "start:2:tool_use", "stop:2",
        };
        check(block_trace == expected_trace,
              "Anthropic SSE strictly closes each block before starting next across implicit think + 2 parallel tools");
    }

    // 5. Multi-byte UTF-8 split across tokens in streaming text response
    {
        // Find single-byte raw tokens in Tekken (ranks 0..255 -> IDs 1000..1255) for UTF-8 emoji 🌍 (F0 9F 8C 8D)
        std::vector<int32_t> split_utf8_gen = {
            34, // [THINK]
            1000 + 0xF0, 1000 + 0x9F, 1000 + 0x8C, 1000 + 0x8D,
            35, // [/THINK]
            1000 + 'O', 1000 + 'K', 1000 + ' ',
            1000 + 0xF0, 1000 + 0x9F, 1000 + 0x8C, 1000 + 0x8D,
            2   // </s>
        };
        auto sr = run_stream_simulation(vocab, TASK_RESPONSE_TYPE_OAI_CHAT, split_utf8_gen, 16);
        check(sr.final_msg.reasoning_content == "\xF0\x9F\x8C\x8D",
              "split-byte UTF-8 emoji in [THINK] streams without corruption");
        check(sr.final_msg.content == "OK \xF0\x9F\x8C\x8D",
              "split-byte UTF-8 emoji in content streams without corruption");
    }

    // 6. Part 4: Thinking levels, server default effort, explicit disable, Anthropic adaptive/output_config,
    // all 4 OAI budget aliases, min_p pass-through on /v1/messages, and tool_choice: "none".
    {
        server_chat_params copt;
        copt.use_jinja       = true;
        copt.enable_thinking = true;
        copt.mnfl_vocab      = vocab;

        auto decode_prompt = [&](const json & parsed) {
            return vocab->detokenize(parsed.at("prompt").get<std::vector<int32_t>>(), /*keep_special=*/true);
        };

        // 6a. Native levels low / high / max + medium -> high
        for (const auto & tc : std::vector<std::pair<std::string, std::string>>{
                 {"low", "low"}, {"high", "high"}, {"max", "max"}, {"medium", "high"}}) {
            json body = {
                {"model", "NemoChonk-Nano-95B-A7B-Preview"},
                {"reasoning_effort", tc.first},
                {"messages", json::array({{{"role", "user"}, {"content", "hi"}}})}
            };
            json parsed = oaicompat_chat_params_parse(body, copt);
            const std::string wire = decode_prompt(parsed);
            check(wire.find("\"reasoning_effort\": \"" + tc.second + "\"") != std::string::npos,
                  "OAI reasoning_effort=" + tc.first + " encodes as " + tc.second);
            check(parsed.at("reasoning_budget_tokens").get<int32_t>() == -1,
                  "OAI reasoning_effort=" + tc.first + " preserves unlimited budget");
        }

        // 6b. Server-wide default effort override ("max") when request omits effort
        {
            server_chat_params copt_max;
            copt_max.use_jinja       = true;
            copt_max.enable_thinking = true;
            copt_max.mnfl_vocab      = vocab;
            copt_max.chat_template_kwargs["reasoning_effort"] = "\"max\"";
            json body = {
                {"model", "NemoChonk-Nano-95B-A7B-Preview"},
                {"messages", json::array({{{"role", "user"}, {"content", "hi"}}})}
            };
            json parsed = oaicompat_chat_params_parse(body, copt_max);
            const std::string wire = decode_prompt(parsed);
            check(wire.find("\"reasoning_effort\": \"max\"") != std::string::npos,
                  "server default --reasoning-effort max applies when request omits effort");
        }

        // 6c. Explicit disable: reasoning_effort="none", enable_thinking=false, Anthropic thinking.type="disabled"
        {
            json b1 = {
                {"model", "NemoChonk-Nano-95B-A7B-Preview"},
                {"reasoning_effort", "none"},
                {"messages", json::array({{{"role", "user"}, {"content", "hi"}}})}
            };
            json p1 = oaicompat_chat_params_parse(b1, copt);
            const std::string w1 = decode_prompt(p1);
            check(w1.find("reasoning_effort") == std::string::npos &&
                  p1.at("reasoning_budget_tokens").get<int32_t>() == 0,
                  "OAI reasoning_effort='none' omits reasoning_effort and sets budget=0");

            json b2 = {
                {"model", "NemoChonk-Nano-95B-A7B-Preview"},
                {"chat_template_kwargs", {{"enable_thinking", false}}},
                {"messages", json::array({{{"role", "user"}, {"content", "hi"}}})}
            };
            json p2 = oaicompat_chat_params_parse(b2, copt);
            const std::string w2 = decode_prompt(p2);
            check(w2.find("reasoning_effort") == std::string::npos &&
                  p2.at("reasoning_budget_tokens").get<int32_t>() == 0,
                  "OAI enable_thinking=false omits reasoning_effort and sets budget=0");

            json anth_dis = {
                {"model", "NemoChonk-Nano-95B-A7B-Preview"},
                {"max_tokens", 128},
                {"min_p", 0.005},
                {"thinking", {{"type", "disabled"}}},
                {"messages", json::array({{{"role", "user"}, {"content", "hi"}}})}
            };
            json oai_dis = server_chat_convert_anthropic_to_oai(anth_dis);
            check(oai_dis.contains("min_p") && std::abs(oai_dis.at("min_p").get<double>() - 0.005) < 1e-6,
                  "Anthropic /v1/messages forwards min_p=0.005");
            json p3 = oaicompat_chat_params_parse(oai_dis, copt);
            const std::string w3 = decode_prompt(p3);
            check(w3.find("reasoning_effort") == std::string::npos &&
                  p3.at("reasoning_budget_tokens").get<int32_t>() == 0,
                  "Anthropic thinking.type='disabled' omits reasoning_effort and sets budget=0");
        }

        // 6d. Anthropic thinking.type="adaptive" + output_config.effort ("low", "medium"->"high", "max")
        {
            json anth_adp = {
                {"model", "NemoChonk-Nano-95B-A7B-Preview"},
                {"max_tokens", 128},
                {"thinking", {{"type", "adaptive"}}},
                {"output_config", {{"effort", "max"}}},
                {"messages", json::array({{{"role", "user"}, {"content", "hi"}}})}
            };
            json oai_adp = server_chat_convert_anthropic_to_oai(anth_adp);
            json p_adp   = oaicompat_chat_params_parse(oai_adp, copt);
            check(decode_prompt(p_adp).find("\"reasoning_effort\": \"max\"") != std::string::npos &&
                  p_adp.at("reasoning_budget_tokens").get<int32_t>() == -1,
                  "Anthropic adaptive + output_config.effort='max' sets max & unlimited budget");

            json anth_med = {
                {"model", "NemoChonk-Nano-95B-A7B-Preview"},
                {"max_tokens", 128},
                {"thinking", {{"type", "adaptive"}}},
                {"output_config", {{"effort", "medium"}}},
                {"messages", json::array({{{"role", "user"}, {"content", "hi"}}})}
            };
            json oai_med = server_chat_convert_anthropic_to_oai(anth_med);
            json p_med   = oaicompat_chat_params_parse(oai_med, copt);
            check(decode_prompt(p_med).find("\"reasoning_effort\": \"high\"") != std::string::npos,
                  "Anthropic output_config.effort='medium' maps to 'high'");
        }

        // 6e. All 4 OAI budget aliases infer default reasoning_effort consistently
        for (const std::string & key : std::vector<std::string>{
                 "reasoning_budget_tokens", "thinking_budget_tokens", "reasoning_budget", "thinking_budget"}) {
            json b_lo = {
                {"model", "NemoChonk-Nano-95B-A7B-Preview"},
                {key, 2048},
                {"messages", json::array({{{"role", "user"}, {"content", "hi"}}})}
            };
            json p_lo = oaicompat_chat_params_parse(b_lo, copt);
            check(decode_prompt(p_lo).find("\"reasoning_effort\": \"low\"") != std::string::npos,
                  "OAI alias " + key + "=2048 infers low effort");

            json b_mx = {
                {"model", "NemoChonk-Nano-95B-A7B-Preview"},
                {key, 32768},
                {"messages", json::array({{{"role", "user"}, {"content", "hi"}}})}
            };
            json p_mx = oaicompat_chat_params_parse(b_mx, copt);
            check(decode_prompt(p_mx).find("\"reasoning_effort\": \"max\"") != std::string::npos,
                  "OAI alias " + key + "=32768 infers max effort");
        }

        // 6f. tool_choice: "none" (OAI & Anthropic) omits [AVAILABLE_TOOLS] and disables parse_tool_calls
        {
            json oai_tc_none = {
                {"model", "NemoChonk-Nano-95B-A7B-Preview"},
                {"tool_choice", "none"},
                {"tools", json::array({
                    {{"type", "function"}, {"function", {{"name", "bash"}, {"description", "cmd"}, {"parameters", {{"type", "object"}}}}}}
                })},
                {"messages", json::array({{{"role", "user"}, {"content", "hi"}}})}
            };
            json p_oai = oaicompat_chat_params_parse(oai_tc_none, copt);
            const std::string w_oai = decode_prompt(p_oai);
            check(w_oai.find("[AVAILABLE_TOOLS]") == std::string::npos &&
                  !json_value(p_oai, "parse_tool_calls", false),
                  "OAI tool_choice='none' omits [AVAILABLE_TOOLS] and disables parse_tool_calls");

            json anth_tc_none = {
                {"model", "NemoChonk-Nano-95B-A7B-Preview"},
                {"max_tokens", 128},
                {"tool_choice", {{"type", "none"}}},
                {"tools", json::array({
                    {{"name", "bash"}, {"description", "cmd"}, {"input_schema", {{"type", "object"}}}}
                })},
                {"messages", json::array({{{"role", "user"}, {"content", "hi"}}})}
            };
            json oai_from_anth = server_chat_convert_anthropic_to_oai(anth_tc_none);
            json p_anth        = oaicompat_chat_params_parse(oai_from_anth, copt);
            const std::string w_anth = decode_prompt(p_anth);
            check(w_anth.find("[AVAILABLE_TOOLS]") == std::string::npos &&
                  !json_value(p_anth, "parse_tool_calls", false),
                  "Anthropic tool_choice.type='none' omits [AVAILABLE_TOOLS] and disables parse_tool_calls");
        }
    }

    // 7. F3 (SRPT Reader Graduation) & F4 (Empty-Slot Protection + LRU/Lowest-Waste LCP Slot Pick)
    {
        // 7a. Regression case from live front.log: slot 5 (remaining 1125, initial uncached 22000) MUST beat slot 0 (remaining 34948)!
        tu_reader s0{};
        s0.slot = 0; s0.priority = 0; s0.remaining = 34948; s0.uncached = 34948; s0.last_seq = 1; s0.id_task = 10;
        tu_reader s5{};
        s5.slot = 5; s5.priority = 0; s5.remaining = 1125;  s5.uncached = 22000; s5.last_seq = 9; s5.id_task = 15;
        check(tu_before(s5, s0, 4096), "SRPT: slot 5 (rem=1125, uncached=22000) beats slot 0 (rem=34948)");
        check(!tu_before(s0, s5, 4096), "SRPT: strict weak ordering for slot 0 vs slot 5");

        // 7b. 7-reader SRPT graduation order (mixed long & short remaining lengths, with priority and live pin respected)
        std::vector<tu_reader> r7 = {
            {0, 0, 34948, 34948, 1, 100, false, true, false},
            {1, 0, 18500, 18500, 2, 101, false, true, false},
            {2, 0, 54000, 54000, 3, 102, false, true, false},
            {3, 0,  3500, 14000, 4, 103, false, true, false},
            {4, 0, 14200, 24000, 5, 104, false, true, false},
            {5, 0,  1125, 22000, 6, 105, false, true, false},
            {6, 0, 24000, 24000, 7, 106, false, true, false},
        };
        tu_sort(r7, 4096);
        const std::vector<int> exp_order = {5, 3, 4, 1, 6, 0, 2};
        bool order_ok = (r7.size() == exp_order.size());
        for (size_t i = 0; i < exp_order.size() && order_ok; ++i) {
            if (r7[i].slot != exp_order[i]) order_ok = false;
        }
        check(order_ok, "SRPT: 7 readers graduate in strict remaining-ascending order [5,3,4,1,6,0,2]");

        // live=true pins active mid-chunk reader until chunk boundary; higher priority always wins
        r7[6].live = true; // slot 2 mid-chunk
        tu_sort(r7, 4096);
        check(r7[0].slot == 2, "SRPT: live mid-chunk reader stays pinned until chunk boundary");
        r7[4].priority = 5; // higher priority overrides live
        const int prio_slot = r7[4].slot;
        tu_sort(r7, 4096);
        check(r7[0].slot == prio_slot, "SRPT: higher explicit priority always wins");

        // 7c. tu_pick_slot empty-slot protection against 9.3K-on-50K clobber
        std::vector<tu_slot_cand> cands_empty = {
            {true, 50000, 9318, 100}, // wasted = 40682 > 9318 -> MUST NOT clobber when empty slot exists!
            {true, 42000, 9318, 101},
            {true,     0,    0,  -1}, // empty idle slot 2
        };
        check(tu_pick_slot(cands_empty, 12000, 0.1f) == 2,
              "tu_pick_slot: empty slot 2 picked instead of clobbering 50K cached slot for 9.3K shared prefix");

        // When wasted <= lcp_len (e.g. 12K cached sharing 9.3K -> wasted=2.7K <= 9.3K), LCP reuse is still allowed!
        std::vector<tu_slot_cand> cands_reuse = {
            {true, 12000, 9318, 100},
            {true,     0,    0,  -1},
        };
        check(tu_pick_slot(cands_reuse, 12000, 0.1f) == 0,
              "tu_pick_slot: low-waste LCP slot (wasted=2682 <= lcp=9318) still reused");

        // 7d. Equal-lcp_len tie-break when all 8 slots are occupied: LRU (oldest t_last_used) wins, then smallest n_cached!
        std::vector<tu_slot_cand> cands_full = {
            {true, 55000, 9318, 500}, // slot 0: recently used, huge cache
            {true, 45000, 9318, 200}, // slot 1: older LRU
            {true, 22000, 9318, 200}, // slot 2: same oldest LRU as slot 1, smaller wasted suffix -> WINNER!
            {true, 30000, 9318, 400},
        };
        check(tu_pick_slot(cands_full, 12000, 0.1f) == 2,
              "tu_pick_slot: full-pool equal-LCP tie-break picks oldest LRU + smallest n_cached (slot 2, not slot 0)");

        // Strictly longer LCP still beats older LRU
        cands_full[3].lcp_len = 11500;
        check(tu_pick_slot(cands_full, 12000, 0.1f) == 3,
              "tu_pick_slot: strictly longer LCP (11500) beats shorter LCP (9318)");
    }

    std::cout << "MNFL wire-protocol tests: " << g_passed << " passed, " << g_failed << " failed\n";
    return g_failed == 0 ? 0 : 1;
}
