#include "server-mnfl-vocab.h"

#include "mistral_chat.h"
#include "mistral_stream_parser.h"
#include "tekken.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cctype>
#include <filesystem>
#include <list>
#include <mutex>
#include <random>
#include <stdexcept>
#include <unordered_map>
#include <utility>

namespace {

constexpr char kBase62[] = "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ";
constexpr size_t kToolIdLruCap = 4096;

uint64_t fnv1a_64(const std::string & s, uint64_t salt = 0) noexcept {
    uint64_t h = 14695981039346656037ULL ^ salt;
    for (unsigned char c : s) {
        h ^= static_cast<uint64_t>(c);
        h *= 1099511628211ULL;
    }
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdULL;
    h ^= h >> 33;
    h *= 0xc4ceb9fe1a85ec53ULL;
    h ^= h >> 33;
    return h;
}

std::string encode_base62_9(uint64_t v) {
    std::string out(9, '0');
    for (int i = 8; i >= 0; --i) {
        out[static_cast<size_t>(i)] = kBase62[v % 62ULL];
        v /= 62ULL;
    }
    return out;
}

std::string extract_text_content(const common_json & val,
                                 std::string *       out_thinking     = nullptr,
                                 bool *              out_has_thinking = nullptr) {
    if (val.is_null()) {
        return {};
    }
    if (val.is_string()) {
        return val.get<std::string>();
    }
    if (val.is_array()) {
        std::string text;
        for (const auto & part : val) {
            if (part.is_string()) {
                text += part.get<std::string>();
                continue;
            }
            if (!part.is_object()) {
                continue;
            }
            const std::string type =
                (part.contains("type") && part.at("type").is_string()) ? part.at("type").get<std::string>() : "";
            if (type == "text" || type == "input_text" || type == "output_text") {
                if (part.contains("text") && part.at("text").is_string()) {
                    text += part.at("text").get<std::string>();
                }
            } else if (type == "thinking") {
                if (out_thinking != nullptr && part.contains("thinking") && part.at("thinking").is_string()) {
                    *out_thinking += part.at("thinking").get<std::string>();
                    if (out_has_thinking != nullptr) {
                        *out_has_thinking = true;
                    }
                }
            }
        }
        return text;
    }
    return val.dump();
}

struct effort_resolution {
    bool        disabled = false;
    std::string value;
};

effort_resolution normalize_reasoning_effort(const mnfl::vocab::model_settings_spec & spec,
                                             const std::string &                      raw) {
    effort_resolution res{};
    if (!spec.has_reasoning_effort || raw.empty()) {
        return res;
    }
    std::string lower = raw;
    for (char & c : lower) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    auto allowed = [&](const std::string & candidate) {
        return std::find(spec.reasoning_effort_values.begin(), spec.reasoning_effort_values.end(), candidate) !=
               spec.reasoning_effort_values.end();
    };
    if (lower == "none" || lower == "minimal" || lower == "off") {
        if (spec.reasoning_effort_accepts_none) {
            res.disabled = true;
            return res;
        }
        if (allowed("none")) {
            res.disabled = true;
            res.value    = "none";
            return res;
        }
        if (allowed("low")) {
            res.value = "low";
            return res;
        }
        res.value = spec.reasoning_effort_default;
        return res;
    }
    if (allowed(lower)) {
        res.value = lower;
        return res;
    }
    if (lower == "medium") {
        res.value = allowed("high") ? "high" : spec.reasoning_effort_default;
        return res;
    }
    // Preserve unknown strings so encode_chat_completion_v15 raises a clear error if invalid.
    res.value = raw;
    return res;
}

bool is_tool_choice_none(const common_json & oai_body) {
    if (!oai_body.contains("tool_choice")) return false;
    const auto & tc = oai_body.at("tool_choice");
    if (tc.is_string()) {
        return tc.get<std::string>() == "none";
    }
    if (tc.is_object() && tc.contains("type") && tc.at("type").is_string()) {
        return tc.at("type").get<std::string>() == "none";
    }
    return false;
}

}  // namespace

struct server_mnfl_vocab::impl {
    mnfl::vocab::tekken_tokenizer tok;

    // Precomputed special token lookup sorted by descending text length for parse_special tokenization.
    std::vector<std::pair<std::string, int32_t>> specials_by_len;
    std::array<bool, 256>                        special_first_char{};

    // Thread-safe bounded LRU bidirectional tool_call_id map.
    mutable std::mutex                                                  id_mu;
    std::list<std::pair<std::string, std::string>>                      id_lru;  // (ext, mistral9)
    std::unordered_map<std::string, decltype(id_lru)::iterator>         ext_to_it;
    std::unordered_map<std::string, decltype(id_lru)::iterator>         mid_to_it;
    uint64_t                                                            gen_seq = 1;
    uint64_t                                                            gen_seed = 0;

    impl() {
        std::random_device rd;
        const uint64_t now = static_cast<uint64_t>(
            std::chrono::steady_clock::now().time_since_epoch().count());
        gen_seed = (static_cast<uint64_t>(rd()) << 32) ^ static_cast<uint64_t>(rd()) ^ now;
    }

    void touch_lru_locked(decltype(id_lru)::iterator it) {
        id_lru.splice(id_lru.begin(), id_lru, it);
    }

    void insert_lru_locked(const std::string & ext, const std::string & mid) {
        auto it_e = ext_to_it.find(ext);
        if (it_e != ext_to_it.end()) {
            mid_to_it.erase(it_e->second->second);
            id_lru.erase(it_e->second);
            ext_to_it.erase(it_e);
        }
        auto it_m = mid_to_it.find(mid);
        if (it_m != mid_to_it.end()) {
            ext_to_it.erase(it_m->second->first);
            id_lru.erase(it_m->second);
            mid_to_it.erase(it_m);
        }
        id_lru.emplace_front(ext, mid);
        auto it = id_lru.begin();
        ext_to_it[ext] = it;
        mid_to_it[mid] = it;

        while (id_lru.size() > kToolIdLruCap) {
            auto back = std::prev(id_lru.end());
            ext_to_it.erase(back->first);
            mid_to_it.erase(back->second);
            id_lru.pop_back();
        }
    }

    std::string map_to_mistral(const std::string & ext_id) {
        std::lock_guard<std::mutex> lock(id_mu);
        if (ext_id.empty()) {
            return generate_fresh_locked();
        }
        auto it = ext_to_it.find(ext_id);
        if (it != ext_to_it.end()) {
            touch_lru_locked(it->second);
            return it->second->second;
        }
        if (mnfl::vocab::tool_call_id_map::is_valid_mistral_id(ext_id)) {
            auto it_m = mid_to_it.find(ext_id);
            if (it_m == mid_to_it.end() || it_m->second->first == ext_id) {
                insert_lru_locked(ext_id, ext_id);
                return ext_id;
            }
        }
        for (uint64_t attempt = 0; attempt < 100000ULL; ++attempt) {
            const std::string cand = encode_base62_9(fnv1a_64(ext_id, attempt * 0x9e3779b97f4a7c15ULL));
            auto it_m = mid_to_it.find(cand);
            if (it_m == mid_to_it.end() || it_m->second->first == ext_id) {
                insert_lru_locked(ext_id, cand);
                return cand;
            }
        }
        throw std::runtime_error("server_mnfl_vocab: unable to allocate unique 9-char tool_call_id");
    }

    std::string map_to_external(const std::string & mid) const {
        std::lock_guard<std::mutex> lock(id_mu);
        auto it = mid_to_it.find(mid);
        if (it != mid_to_it.end()) {
            return it->second->first;
        }
        return mid;
    }

    std::string generate_fresh_locked() {
        for (uint64_t attempt = 0; attempt < 100000ULL; ++attempt) {
            const uint64_t seq = gen_seq++;
            uint64_t h = gen_seed ^ (seq * 0x9e3779b97f4a7c15ULL);
            h ^= h >> 30;
            h *= 0xbf58476d1ce4e5b9ULL;
            h ^= h >> 27;
            h *= 0x94d049bb133111ebULL;
            h ^= h >> 31;
            const std::string cand = encode_base62_9(h);
            if (mid_to_it.find(cand) == mid_to_it.end() && ext_to_it.find(cand) == ext_to_it.end()) {
                insert_lru_locked(cand, cand);
                return cand;
            }
        }
        throw std::runtime_error("server_mnfl_vocab: unable to generate fresh 9-char tool_call_id");
    }

    std::string generate_fresh() {
        std::lock_guard<std::mutex> lock(id_mu);
        return generate_fresh_locked();
    }
};

server_mnfl_vocab::server_mnfl_vocab() : impl_(std::make_unique<impl>()) {}
server_mnfl_vocab::~server_mnfl_vocab() = default;

bool server_mnfl_vocab::is_mnfl_model_path(const std::string & path,
                                           std::string &       model_dir,
                                           std::string &       tekken_path) {
    if (path.empty()) {
        return false;
    }
    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::path p(path);
    if (fs::is_directory(p, ec)) {
        const fs::path tk = p / "tekken.json";
        if (fs::is_regular_file(tk, ec)) {
            model_dir   = p.string();
            tekken_path = tk.string();
            return true;
        }
        return false;
    }
    if (fs::is_regular_file(p, ec)) {
        const std::string fname = p.filename().string();
        const std::string ext   = p.extension().string();
        if (fname == "params.json" || fname == "tekken.json" || ext == ".safetensors") {
            const fs::path dir = p.parent_path();
            const fs::path tk  = dir / "tekken.json";
            if (fs::is_regular_file(tk, ec)) {
                model_dir   = dir.string();
                tekken_path = tk.string();
                return true;
            }
        }
    }
    return false;
}

bool server_mnfl_vocab::load(const std::string & tekken_path, std::string & err) {
    if (!impl_->tok.load_file(tekken_path, &err)) {
        return false;
    }
    impl_->specials_by_len.clear();
    impl_->special_first_char.fill(false);
    const int32_t n_spec = impl_->tok.num_special_tokens();
    for (int32_t id = 0; id < n_spec; ++id) {
        const std::string_view sv = impl_->tok.special_token_text(id);
        if (sv.empty()) {
            continue;
        }
        // Skip generic reserved <SPECIAL_N> placeholders unless explicitly referenced,
        // still register all real control tokens (<s>, </s>, [INST], [THINK], etc.).
        if (sv.size() > 9 && sv.substr(0, 9) == "<SPECIAL_") {
            continue;
        }
        impl_->specials_by_len.emplace_back(std::string(sv), id);
        impl_->special_first_char[static_cast<unsigned char>(sv[0])] = true;
    }
    std::sort(impl_->specials_by_len.begin(), impl_->specials_by_len.end(),
              [](const auto & a, const auto & b) {
                  if (a.first.size() != b.first.size()) {
                      return a.first.size() > b.first.size();
                  }
                  return a.second < b.second;
              });
    return true;
}

bool server_mnfl_vocab::loaded() const {
    return impl_ && impl_->tok.loaded();
}

int32_t server_mnfl_vocab::vocab_size() const {
    return impl_->tok.vocab_size();
}

int32_t server_mnfl_vocab::bos_token() const {
    return impl_->tok.special_ids().bos;
}

int32_t server_mnfl_vocab::eos_token() const {
    return impl_->tok.special_ids().eos;
}

int32_t server_mnfl_vocab::think_open_token() const {
    return impl_->tok.special_ids().begin_think;
}

int32_t server_mnfl_vocab::think_close_token() const {
    return impl_->tok.special_ids().end_think;
}

int32_t server_mnfl_vocab::tool_calls_token() const {
    return impl_->tok.special_ids().tool_calls;
}

bool server_mnfl_vocab::is_eog(int32_t tok) const {
    return tok == impl_->tok.special_ids().eos;
}

bool server_mnfl_vocab::is_special(int32_t tok) const {
    return impl_->tok.is_special(tok);
}

std::vector<int32_t> server_mnfl_vocab::eog_tokens() const {
    return { impl_->tok.special_ids().eos };
}

int32_t server_mnfl_vocab::find_special_token(const std::string & text) const {
    return impl_->tok.find_special_token(text);
}

std::vector<int32_t> server_mnfl_vocab::tokenize(const std::string & text,
                                                 bool                add_bos,
                                                 bool                add_eos,
                                                 bool                parse_special) const {
    if (!parse_special) {
        return impl_->tok.encode(text, add_bos, add_eos);
    }

    std::vector<int32_t> out;
    size_t pos = 0;
    size_t chunk_start = 0;
    const size_t n = text.size();

    while (pos < n) {
        const unsigned char ch = static_cast<unsigned char>(text[pos]);
        int32_t matched_id = -1;
        size_t  matched_len = 0;
        if (impl_->special_first_char[ch]) {
            for (const auto & kv : impl_->specials_by_len) {
                const size_t len = kv.first.size();
                if (pos + len <= n && text.compare(pos, len, kv.first) == 0) {
                    matched_id  = kv.second;
                    matched_len = len;
                    break;
                }
            }
        }
        if (matched_id >= 0) {
            if (pos > chunk_start) {
                impl_->tok.encode_append(std::string_view(text.data() + chunk_start, pos - chunk_start), out);
            }
            out.push_back(matched_id);
            pos += matched_len;
            chunk_start = pos;
        } else {
            ++pos;
        }
    }
    if (chunk_start < n) {
        impl_->tok.encode_append(std::string_view(text.data() + chunk_start, n - chunk_start), out);
    }

    const int32_t bos = impl_->tok.special_ids().bos;
    if (add_bos && (out.empty() || out.front() != bos)) {
        out.insert(out.begin(), bos);
    }
    if (add_eos) {
        out.push_back(impl_->tok.special_ids().eos);
    }
    return out;
}

std::string server_mnfl_vocab::detokenize(const std::vector<int32_t> & tokens,
                                          bool                         keep_special) const {
    return impl_->tok.decode(
        tokens,
        keep_special ? mnfl::vocab::special_token_policy::KEEP : mnfl::vocab::special_token_policy::IGNORE);
}

std::string server_mnfl_vocab::token_piece(int32_t token, bool keep_special) const {
    if (impl_->tok.is_special(token)) {
        if (!keep_special) {
            return {};
        }
        return std::string(impl_->tok.special_token_text(token));
    }
    return std::string(impl_->tok.token_bytes(token));
}

std::shared_ptr<const std::vector<uint32_t>> server_mnfl_vocab::build_think_utf8_table(
    bool       special,
    uint32_t (*entry_fn)(int32_t, const char *, size_t)) const {
    auto out = std::make_shared<std::vector<uint32_t>>();
    const int32_t nv = impl_->tok.vocab_size();
    for (int32_t id = 0; id < nv; ++id) {
        const std::string p = token_piece(id, special);
        const uint32_t e = entry_fn(id, p.data(), p.size());
        if (e != 0) {
            out->push_back(e);
        }
    }
    return out;
}

std::string server_mnfl_vocab::map_tool_id_to_mistral(const std::string & ext_id) {
    return impl_->map_to_mistral(ext_id);
}

std::string server_mnfl_vocab::map_tool_id_to_external(const std::string & mistral_id) const {
    return impl_->map_to_external(mistral_id);
}

std::string server_mnfl_vocab::generate_tool_call_id() {
    return impl_->generate_fresh();
}

std::vector<int32_t> server_mnfl_vocab::encode_oai_chat_v15(const common_json & oai_body,
                                                            bool                default_enable_thinking,
                                                            const std::string & default_reasoning_effort,
                                                            bool *              thinking_disabled_out) {
    if (thinking_disabled_out) *thinking_disabled_out = false;
    if (!loaded()) {
        throw std::runtime_error("server_mnfl_vocab: Tekken tokenizer is not loaded");
    }
    if (!oai_body.contains("messages") || !oai_body.at("messages").is_array()) {
        throw std::invalid_argument("'messages' is required and must be an array");
    }

    mnfl::vocab::chat_request req;

    // 1. Parse tools ( Part 4: omit [AVAILABLE_TOOLS] when tool_choice == "none"!)
    const bool suppress_tools = is_tool_choice_none(oai_body);
    if (!suppress_tools && oai_body.contains("tools") && oai_body.at("tools").is_array()) {
        for (const auto & tool : oai_body.at("tools")) {
            if (!tool.is_object()) {
                continue;
            }
            const common_json & fn = (tool.contains("function") && tool.at("function").is_object())
                                         ? tool.at("function")
                                         : tool;
            mnfl::vocab::tool_definition td;
            if (fn.contains("name") && fn.at("name").is_string()) {
                td.name = fn.at("name").get<std::string>();
            }
            if (fn.contains("description") && fn.at("description").is_string()) {
                td.description = fn.at("description").get<std::string>();
            }
            if (fn.contains("parameters") && !fn.at("parameters").is_null()) {
                td.parameters_json = fn.at("parameters").is_string()
                                         ? fn.at("parameters").get<std::string>()
                                         : fn.at("parameters").dump();
            } else if (fn.contains("input_schema") && !fn.at("input_schema").is_null()) {
                td.parameters_json = fn.at("input_schema").is_string()
                                         ? fn.at("input_schema").get<std::string>()
                                         : fn.at("input_schema").dump();
            } else {
                td.parameters_json = "{}";
            }
            if (!td.name.empty()) {
                req.tools.push_back(std::move(td));
            }
        }
    }

    // 2. Parse messages
    const auto & msgs = oai_body.at("messages");
    const bool continue_final =
        (oai_body.contains("continue_final_message") && oai_body.at("continue_final_message").is_boolean() &&
         oai_body.at("continue_final_message").get<bool>()) ||
        (oai_body.contains("add_generation_prompt") && oai_body.at("add_generation_prompt").is_boolean() &&
         !oai_body.at("add_generation_prompt").get<bool>());

    for (size_t i = 0; i < msgs.size(); ++i) {
        const auto & jmsg = msgs[i];
        if (!jmsg.is_object()) {
            throw std::invalid_argument("each message must be an object");
        }
        const std::string role = (jmsg.contains("role") && jmsg.at("role").is_string())
                                     ? jmsg.at("role").get<std::string>()
                                     : "";
        mnfl::vocab::chat_message cm;
        if (role == "system" || role == "developer") {
            cm.role = mnfl::vocab::chat_role::SYSTEM;
            if (jmsg.contains("content")) {
                cm.content = extract_text_content(jmsg.at("content"));
            }
        } else if (role == "user") {
            cm.role = mnfl::vocab::chat_role::USER;
            if (jmsg.contains("content")) {
                cm.content = extract_text_content(jmsg.at("content"));
            }
        } else if (role == "assistant") {
            cm.role = mnfl::vocab::chat_role::ASSISTANT;
            if (jmsg.contains("content")) {
                cm.content = extract_text_content(jmsg.at("content"), &cm.thinking, &cm.has_thinking);
            }
            if (jmsg.contains("reasoning_content") && jmsg.at("reasoning_content").is_string()) {
                const std::string r = jmsg.at("reasoning_content").get<std::string>();
                if (!r.empty()) {
                    cm.has_thinking    = true;
                    cm.thinking        = r;
                    cm.thinking_closed = true;
                }
            }
            if (jmsg.contains("tool_calls") && jmsg.at("tool_calls").is_array()) {
                for (const auto & jtc : jmsg.at("tool_calls")) {
                    if (!jtc.is_object()) {
                        continue;
                    }
                    mnfl::vocab::tool_call_spec tc;
                    if (jtc.contains("id") && jtc.at("id").is_string()) {
                        tc.id = impl_->map_to_mistral(jtc.at("id").get<std::string>());
                    } else {
                        tc.id = impl_->generate_fresh();
                    }
                    const common_json & fn = (jtc.contains("function") && jtc.at("function").is_object())
                                                 ? jtc.at("function")
                                                 : jtc;
                    if (fn.contains("name") && fn.at("name").is_string()) {
                        tc.name = fn.at("name").get<std::string>();
                    }
                    if (fn.contains("arguments") && !fn.at("arguments").is_null()) {
                        tc.arguments = fn.at("arguments").is_string()
                                           ? fn.at("arguments").get<std::string>()
                                           : fn.at("arguments").dump();
                    } else {
                        tc.arguments = "{}";
                    }
                    cm.tool_calls.push_back(std::move(tc));
                }
            }
            if (jmsg.contains("prefix") && jmsg.at("prefix").is_boolean() && jmsg.at("prefix").get<bool>()) {
                cm.prefix = true;
            }
            if (i + 1 == msgs.size() && continue_final && cm.tool_calls.empty()) {
                cm.prefix = true;
            }
        } else if (role == "tool") {
            cm.role = mnfl::vocab::chat_role::TOOL;
            if (jmsg.contains("tool_call_id") && jmsg.at("tool_call_id").is_string()) {
                cm.tool_call_id = impl_->map_to_mistral(jmsg.at("tool_call_id").get<std::string>());
            }
            if (jmsg.contains("name") && jmsg.at("name").is_string()) {
                cm.tool_name = jmsg.at("name").get<std::string>();
            }
            if (jmsg.contains("content")) {
                cm.content = extract_text_content(jmsg.at("content"));
            }
        } else {
            throw std::invalid_argument("unsupported message role: " + role);
        }
        req.messages.push_back(std::move(cm));
    }

    // 3. Parse reasoning_effort / enable_thinking / all 4 OAI reasoning budget aliases ( Part 4)
    const auto & ms = impl_->tok.model_settings();
    if (ms.has_reasoning_effort) {
        std::string raw_effort;
        bool explicit_enable_thinking_set = false;
        bool explicit_enable_thinking     = default_enable_thinking;

        if (oai_body.contains("chat_template_kwargs") && oai_body.at("chat_template_kwargs").is_object()) {
            const auto & kw = oai_body.at("chat_template_kwargs");
            if (kw.contains("enable_thinking") && kw.at("enable_thinking").is_boolean()) {
                explicit_enable_thinking_set = true;
                explicit_enable_thinking     = kw.at("enable_thinking").get<bool>();
            }
            if (kw.contains("reasoning_effort") && kw.at("reasoning_effort").is_string()) {
                raw_effort = kw.at("reasoning_effort").get<std::string>();
            }
        }
        if (oai_body.contains("enable_thinking") && oai_body.at("enable_thinking").is_boolean()) {
            explicit_enable_thinking_set = true;
            explicit_enable_thinking     = oai_body.at("enable_thinking").get<bool>();
        }
        if (oai_body.contains("reasoning_effort") && oai_body.at("reasoning_effort").is_string()) {
            raw_effort = oai_body.at("reasoning_effort").get<std::string>();
        }

        // Check all 4 accepted OAI budget aliases in priority order.
        bool    has_budget = false;
        int64_t budget_val = -1;
        static const char * const kBudgetKeys[4] = {
            "reasoning_budget_tokens", "thinking_budget_tokens", "reasoning_budget", "thinking_budget"
        };
        for (const char * k : kBudgetKeys) {
            if (oai_body.contains(k) && oai_body.at(k).is_number_integer()) {
                has_budget = true;
                budget_val = oai_body.at(k).get<int64_t>();
                break;
            }
        }

        std::string srv_default = default_reasoning_effort;
        if (srv_default.empty()) {
            if (const char * env_eff = std::getenv("MNFL_REASONING_EFFORT"); env_eff != nullptr && env_eff[0] != '\0') {
                srv_default = env_eff;
            }
        }

        auto apply_effort = [&](const effort_resolution & er) {
            req.disable_reasoning_effort = er.disabled;
            req.reasoning_effort         = er.value;
            if (thinking_disabled_out && er.disabled) {
                *thinking_disabled_out = true;
            }
        };

        if (!raw_effort.empty()) {
            apply_effort(normalize_reasoning_effort(ms, raw_effort));
        } else if (explicit_enable_thinking_set && !explicit_enable_thinking) {
            apply_effort(normalize_reasoning_effort(ms, "none"));
        } else if (has_budget && budget_val >= 0) {
            if (budget_val == 0) {
                apply_effort(normalize_reasoning_effort(ms, "none"));
            } else if (budget_val <= 4096) {
                apply_effort(normalize_reasoning_effort(ms, "low"));
            } else if (budget_val > 24576) {
                apply_effort(normalize_reasoning_effort(ms, "max"));
            } else {
                apply_effort(normalize_reasoning_effort(ms, "high"));
            }
        } else if (!default_enable_thinking) {
            apply_effort(normalize_reasoning_effort(ms, "none"));
        } else if (!srv_default.empty()) {
            apply_effort(normalize_reasoning_effort(ms, srv_default));
        }
    }

    // 4. Parse response_format / json_schema (native Mistral v15 [MODEL_SETTINGS])
    if (oai_body.contains("response_format") && oai_body.at("response_format").is_object()) {
        const auto & rf = oai_body.at("response_format");
        const std::string rtype =
            (rf.contains("type") && rf.at("type").is_string()) ? rf.at("type").get<std::string>() : "text";
        if (rtype == "json_object") {
            req.response_format.type = mnfl::vocab::response_format_type::JSON_OBJECT;
        } else if (rtype == "json_schema") {
            req.response_format.type = mnfl::vocab::response_format_type::JSON_SCHEMA;
            if (rf.contains("json_schema") && rf.at("json_schema").is_object() &&
                rf.at("json_schema").contains("schema")) {
                const auto & sc = rf.at("json_schema").at("schema");
                req.response_format.schema_json = sc.is_string() ? sc.get<std::string>() : sc.dump();
            } else if (rf.contains("schema")) {
                const auto & sc = rf.at("schema");
                req.response_format.schema_json = sc.is_string() ? sc.get<std::string>() : sc.dump();
            } else {
                req.response_format.schema_json = "{\"type\":\"object\"}";
            }
        } else if (!rtype.empty() && rtype != "text") {
            throw std::invalid_argument(
                "response_format type must be \"text\", \"json_object\", or \"json_schema\", got: " + rtype);
        }
    } else if (oai_body.contains("json_schema") && oai_body.at("json_schema").is_object()) {
        req.response_format.type        = mnfl::vocab::response_format_type::JSON_SCHEMA;
        req.response_format.schema_json = oai_body.at("json_schema").dump();
    }

    // Tool call IDs are already normalized to 9-char alphanumeric Mistral IDs via our shared LRU cache.
    return mnfl::vocab::encode_chat_completion_v15(impl_->tok, req, nullptr);
}

//
// server_mnfl_stream_state
//

struct server_mnfl_stream_state::impl {
    std::shared_ptr<server_mnfl_vocab> vocab;
    mnfl::vocab::mistral_stream_parser parser;
    std::vector<mnfl::vocab::stream_event> scratch;

    explicit impl(std::shared_ptr<server_mnfl_vocab> v)
        : vocab(std::move(v)),
          parser(vocab->raw()->tok) {}

    void apply_events(common_chat_msg &                   msg,
                      std::vector<common_chat_msg_diff> & diffs) {
        if (msg.role.empty()) {
            msg.role = "assistant";
        }
        for (const auto & ev : scratch) {
            switch (ev.type) {
                case mnfl::vocab::stream_event_type::TEXT_DELTA: {
                    if (!ev.text.empty()) {
                        msg.content += ev.text;
                        common_chat_msg_diff d;
                        d.content_delta = ev.text;
                        diffs.push_back(std::move(d));
                    }
                    break;
                }
                case mnfl::vocab::stream_event_type::REASONING_DELTA: {
                    if (!ev.text.empty()) {
                        msg.reasoning_content += ev.text;
                        common_chat_msg_diff d;
                        d.reasoning_content_delta = ev.text;
                        diffs.push_back(std::move(d));
                    }
                    break;
                }
                case mnfl::vocab::stream_event_type::REASONING_END: {
                    break;
                }
                case mnfl::vocab::stream_event_type::TOOL_CALL_START: {
                    const size_t idx = static_cast<size_t>(ev.tool_index);
                    const std::string ext_id = ev.tool_id_explicit
                                                   ? vocab->map_tool_id_to_external(ev.tool_id)
                                                   : vocab->generate_tool_call_id();
                    if (msg.tool_calls.size() <= idx) {
                        msg.tool_calls.resize(idx + 1);
                    }
                    msg.tool_calls[idx].name = ev.tool_name;
                    msg.tool_calls[idx].id   = ext_id;
                    msg.tool_calls[idx].arguments.clear();

                    common_chat_msg_diff d;
                    d.tool_call_index      = idx;
                    d.tool_call_delta.name = ev.tool_name;
                    d.tool_call_delta.id   = ext_id;
                    diffs.push_back(std::move(d));
                    break;
                }
                case mnfl::vocab::stream_event_type::TOOL_CALL_ARGS_DELTA: {
                    if (!ev.text.empty() && ev.tool_index >= 0) {
                        const size_t idx = static_cast<size_t>(ev.tool_index);
                        if (idx < msg.tool_calls.size()) {
                            msg.tool_calls[idx].arguments += ev.text;
                            common_chat_msg_diff d;
                            d.tool_call_index           = idx;
                            d.tool_call_delta.arguments = ev.text;
                            diffs.push_back(std::move(d));
                        }
                    }
                    break;
                }
                case mnfl::vocab::stream_event_type::TOOL_CALL_END: {
                    if (ev.tool_index >= 0) {
                        const size_t idx = static_cast<size_t>(ev.tool_index);
                        if (idx < msg.tool_calls.size() && msg.tool_calls[idx].arguments.empty()) {
                            msg.tool_calls[idx].arguments = "{}";
                            common_chat_msg_diff d;
                            d.tool_call_index           = idx;
                            d.tool_call_delta.arguments = "{}";
                            diffs.push_back(std::move(d));
                        }
                    }
                    break;
                }
            }
        }
        scratch.clear();
    }
};

server_mnfl_stream_state::server_mnfl_stream_state(std::shared_ptr<server_mnfl_vocab> vocab)
    : impl_(std::make_unique<impl>(std::move(vocab))) {}

server_mnfl_stream_state::~server_mnfl_stream_state() = default;

void server_mnfl_stream_state::push_tokens(const std::vector<int32_t> &      tokens,
                                           common_chat_msg &                 msg,
                                           std::vector<common_chat_msg_diff> & diffs) {
    impl_->scratch.clear();
    for (int32_t tok : tokens) {
        impl_->parser.push_token(tok, impl_->scratch);
    }
    impl_->apply_events(msg, diffs);
}

void server_mnfl_stream_state::finish(common_chat_msg &                   msg,
                                      std::vector<common_chat_msg_diff> & diffs) {
    impl_->scratch.clear();
    impl_->parser.finish(impl_->scratch);
    impl_->apply_events(msg, diffs);
}
