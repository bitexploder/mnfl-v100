#include "tekken.h"

#include "tekken_unicode.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstring>
#include <fstream>
#include <limits>
#include <nlohmann/json.hpp>
#include <stdexcept>

namespace mnfl::vocab {

namespace {

using detail::UCAT_LL;
using detail::UCAT_LM_LO;
using detail::UCAT_LU_LT;
using detail::UCAT_M;
using detail::UCAT_N;
using detail::UCAT_SPACE;
using detail::ucat_of;

constexpr uint32_t k_not_found = 0xFFFFFFFFu;

inline uint64_t hash_bytes(const uint8_t * data, size_t len) noexcept {
    // 64-bit FNV-1a with finalizer avalanche (fast and low collision rate for short byte pieces).
    uint64_t h = 14695981039346656037ull;
    for (size_t i = 0; i < len; ++i) {
        h ^= static_cast<uint64_t>(data[i]);
        h *= 1099511628211ull;
    }
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdull;
    h ^= h >> 33;
    h *= 0xc4ceb9fe1a85ec53ull;
    h ^= h >> 33;
    return h;
}

// Decode base64 string directly into dst, returning decoded byte count (or SIZE_MAX on error).
size_t decode_base64_append(const char * src, size_t len, std::vector<uint8_t> & dst) {
    static constexpr std::array<int8_t, 256> k_b64 = []() {
        std::array<int8_t, 256> t{};
        for (size_t i = 0; i < 256; ++i) t[i] = -1;
        for (int c = 'A'; c <= 'Z'; ++c) t[static_cast<size_t>(c)] = static_cast<int8_t>(c - 'A');
        for (int c = 'a'; c <= 'z'; ++c) t[static_cast<size_t>(c)] = static_cast<int8_t>(c - 'a' + 26);
        for (int c = '0'; c <= '9'; ++c) t[static_cast<size_t>(c)] = static_cast<int8_t>(c - '0' + 52);
        t[static_cast<size_t>('+')] = 62;
        t[static_cast<size_t>('/')] = 63;
        t[static_cast<size_t>('=')] = -2;
        return t;
    }();

    const size_t start_size = dst.size();
    uint32_t     val        = 0;
    int          bits       = -8;
    for (size_t i = 0; i < len; ++i) {
        const unsigned char ch = static_cast<unsigned char>(src[i]);
        const int8_t        d  = k_b64[ch];
        if (d == -2) {
            break;
        }
        if (d < 0) {
            if (ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n') {
                continue;
            }
            dst.resize(start_size);
            return std::numeric_limits<size_t>::max();
        }
        val = (val << 6) | static_cast<uint32_t>(d);
        bits += 6;
        if (bits >= 0) {
            dst.push_back(static_cast<uint8_t>((val >> bits) & 0xFFu));
            bits -= 8;
        }
    }
    return dst.size() - start_size;
}

inline void skip_ws(const char * s, size_t n, size_t & pos) noexcept {
    while (pos < n) {
        const char c = s[pos];
        if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
            ++pos;
        } else {
            break;
        }
    }
}

// Advance past a JSON string starting at opening '"'. Returns false on malformed input.
bool skip_json_string(const char * s, size_t n, size_t & pos) noexcept {
    if (pos >= n || s[pos] != '"') {
        return false;
    }
    ++pos;
    while (pos < n) {
        const char c = s[pos++];
        if (c == '"') {
            return true;
        }
        if (c == '\\') {
            if (pos >= n) {
                return false;
            }
            ++pos;
        }
    }
    return false;
}

// Parse a simple unescaped ASCII JSON string (used for keys and base64 token_bytes).
bool read_simple_json_string(const char * s, size_t n, size_t & pos, const char *& out_ptr, size_t & out_len) noexcept {
    if (pos >= n || s[pos] != '"') {
        return false;
    }
    ++pos;
    out_ptr = s + pos;
    while (pos < n) {
        const char c = s[pos];
        if (c == '"') {
            out_len = static_cast<size_t>((s + pos) - out_ptr);
            ++pos;
            return true;
        }
        if (c == '\\') {
            return false;
        }
        ++pos;
    }
    return false;
}

// Advance past any JSON value starting at pos.
bool skip_json_value(const char * s, size_t n, size_t & pos) noexcept {
    skip_ws(s, n, pos);
    if (pos >= n) {
        return false;
    }
    const char c = s[pos];
    if (c == '"') {
        return skip_json_string(s, n, pos);
    }
    if (c == '{' || c == '[') {
        int depth = 0;
        while (pos < n) {
            const char ch = s[pos];
            if (ch == '"') {
                if (!skip_json_string(s, n, pos)) {
                    return false;
                }
                continue;
            }
            if (ch == '{' || ch == '[') {
                ++depth;
            } else if (ch == '}' || ch == ']') {
                --depth;
                if (depth == 0) {
                    ++pos;
                    return true;
                }
            }
            ++pos;
        }
        return false;
    }
    // Primitive: number, true, false, null.
    while (pos < n) {
        const char ch = s[pos];
        if (ch == ',' || ch == '}' || ch == ']' || ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n') {
            break;
        }
        ++pos;
    }
    return true;
}

bool read_uint32(const char * s, size_t n, size_t & pos, uint32_t & out) noexcept {
    skip_ws(s, n, pos);
    if (pos >= n || s[pos] < '0' || s[pos] > '9') {
        return false;
    }
    uint64_t v = 0;
    while (pos < n && s[pos] >= '0' && s[pos] <= '9') {
        v = v * 10u + static_cast<uint64_t>(s[pos] - '0');
        if (v > std::numeric_limits<uint32_t>::max()) {
            return false;
        }
        ++pos;
    }
    out = static_cast<uint32_t>(v);
    return true;
}

struct top_level_slices {
    std::string_view config;
    std::string_view vocab;
    std::string_view special_tokens;
    std::string_view model_settings_builder;
};

bool scan_top_level_object(const std::string & raw, top_level_slices & out, std::string * err) {
    const char * s   = raw.data();
    const size_t n   = raw.size();
    size_t       pos = 0;
    skip_ws(s, n, pos);
    if (pos >= n || s[pos] != '{') {
        if (err) *err = "tekken.json: expected top-level '{'";
        return false;
    }
    ++pos;
    while (pos < n) {
        skip_ws(s, n, pos);
        if (pos >= n) {
            if (err) *err = "tekken.json: unexpected EOF in top-level object";
            return false;
        }
        if (s[pos] == '}') {
            return true;
        }
        const char * kptr = nullptr;
        size_t       klen = 0;
        if (!read_simple_json_string(s, n, pos, kptr, klen)) {
            if (err) *err = "tekken.json: malformed top-level key";
            return false;
        }
        const std::string_view key(kptr, klen);
        skip_ws(s, n, pos);
        if (pos >= n || s[pos] != ':') {
            if (err) *err = "tekken.json: expected ':' after key";
            return false;
        }
        ++pos;
        skip_ws(s, n, pos);
        const size_t val_start = pos;
        if (!skip_json_value(s, n, pos)) {
            if (err) *err = "tekken.json: malformed value for key " + std::string(key);
            return false;
        }
        const std::string_view val(s + val_start, pos - val_start);
        if (key == "config") {
            out.config = val;
        } else if (key == "vocab") {
            out.vocab = val;
        } else if (key == "special_tokens") {
            out.special_tokens = val;
        } else if (key == "model_settings_builder") {
            out.model_settings_builder = val;
        }
        skip_ws(s, n, pos);
        if (pos < n && s[pos] == ',') {
            ++pos;
        } else if (pos < n && s[pos] == '}') {
            return true;
        } else {
            if (err) *err = "tekken.json: expected ',' or '}' at top level";
            return false;
        }
    }
    return false;
}

// UTF-8 helpers (strict RFC 3629 validation).
// Returns byte length (1..4) if valid complete codepoint at s[0..n),
// 0 if incomplete valid prefix (needs more bytes),
// 1 if invalid leading/continuation sequence (consume 1 byte as replacement).
int check_utf8_char(const uint8_t * s, size_t n, uint32_t & cp) noexcept {
    if (n == 0) {
        return 0;
    }
    const uint8_t b0 = s[0];
    if (b0 < 0x80u) {
        cp = b0;
        return 1;
    }
    if (b0 < 0xC2u) {
        return -1;
    }
    if (b0 < 0xE0u) {
        if (n < 2) return 0;
        const uint8_t b1 = s[1];
        if ((b1 & 0xC0u) != 0x80u) return -1;
        cp = ((static_cast<uint32_t>(b0 & 0x1Fu)) << 6) | (b1 & 0x3Fu);
        return 2;
    }
    if (b0 < 0xF0u) {
        if (n < 2) return 0;
        const uint8_t b1 = s[1];
        if ((b1 & 0xC0u) != 0x80u) return -1;
        if (b0 == 0xE0u && b1 < 0xA0u) return -1;
        if (b0 == 0xEDu && b1 >= 0xA0u) return -1;  // UTF-16 surrogates
        if (n < 3) return 0;
        const uint8_t b2 = s[2];
        if ((b2 & 0xC0u) != 0x80u) return -1;
        cp = ((static_cast<uint32_t>(b0 & 0x0Fu)) << 12) | ((static_cast<uint32_t>(b1 & 0x3Fu)) << 6) | (b2 & 0x3Fu);
        return 3;
    }
    if (b0 <= 0xF4u) {
        if (n < 2) return 0;
        const uint8_t b1 = s[1];
        if ((b1 & 0xC0u) != 0x80u) return -1;
        if (b0 == 0xF0u && b1 < 0x90u) return -1;
        if (b0 == 0xF4u && b1 >= 0x90u) return -1;  // > U+10FFFF
        if (n < 3) return 0;
        const uint8_t b2 = s[2];
        if ((b2 & 0xC0u) != 0x80u) return -1;
        if (n < 4) return 0;
        const uint8_t b3 = s[3];
        if ((b3 & 0xC0u) != 0x80u) return -1;
        cp = ((static_cast<uint32_t>(b0 & 0x07u)) << 18) | ((static_cast<uint32_t>(b1 & 0x3Fu)) << 12) |
             ((static_cast<uint32_t>(b2 & 0x3Fu)) << 6) | (b3 & 0x3Fu);
        return 4;
    }
    return -1;
}

void append_utf8_replace(std::string_view bytes, std::string & out) {
    const auto * p = reinterpret_cast<const uint8_t *>(bytes.data());
    size_t       i = 0;
    const size_t n = bytes.size();
    while (i < n) {
        uint32_t  cp = 0;
        const int r  = check_utf8_char(p + i, n - i, cp);
        if (r > 0) {
            out.append(bytes.data() + i, static_cast<size_t>(r));
            i += static_cast<size_t>(r);
        } else {
            // Invalid byte or truncated sequence at end of batch -> U+FFFD (EF BF BD).
            out.append("\xEF\xBF\xBD", 3);
            ++i;
        }
    }
}

struct decoded_cp {
    uint32_t cp;
    uint32_t byte_off;
    uint8_t  flags;
};

inline bool is_letter(uint8_t f) noexcept {
    return (f & (UCAT_LL | UCAT_LU_LT | UCAT_LM_LO)) != 0;
}
inline bool is_number(uint8_t f) noexcept {
    return (f & UCAT_N) != 0;
}
inline bool is_space(uint8_t f) noexcept {
    return (f & UCAT_SPACE) != 0;
}
inline bool is_rn(uint32_t cp) noexcept {
    return cp == '\r' || cp == '\n';
}
inline bool is_word_prefix(uint32_t cp, uint8_t f) noexcept {
    return !is_rn(cp) && !is_letter(f) && !is_number(f);
}
inline bool is_upper_set(uint8_t f) noexcept {
    return (f & (UCAT_LU_LT | UCAT_LM_LO | UCAT_M)) != 0;
}
inline bool is_lower_set(uint8_t f) noexcept {
    return (f & (UCAT_LL | UCAT_LM_LO | UCAT_M)) != 0;
}
inline bool is_punct_sym(uint8_t f) noexcept {
    return !is_space(f) && !is_letter(f) && !is_number(f);
}

// Match U* D+ starting at index j; returns end index (> j) on success, or 0 on failure.
size_t match_u_star_d_plus(const std::vector<decoded_cp> & cps, size_t j) noexcept {
    const size_t n     = cps.size();
    size_t       u_end = j;
    while (u_end < n && is_upper_set(cps[u_end].flags)) {
        ++u_end;
    }
    if (u_end < n && is_lower_set(cps[u_end].flags)) {
        size_t d_end = u_end;
        while (d_end < n && is_lower_set(cps[d_end].flags)) {
            ++d_end;
        }
        return d_end;
    }
    // Backtrack U* to find largest k in (j, u_end] whose char cps[k - 1] is in D.
    for (size_t k = u_end; k > j; --k) {
        if (is_lower_set(cps[k - 1].flags)) {
            return k;
        }
    }
    return 0;
}

// Match U+ D* starting at index j; returns end index (> j) on success, or 0 on failure.
size_t match_u_plus_d_star(const std::vector<decoded_cp> & cps, size_t j) noexcept {
    const size_t n = cps.size();
    if (j >= n || !is_upper_set(cps[j].flags)) {
        return 0;
    }
    size_t k = j + 1;
    while (k < n && is_upper_set(cps[k].flags)) {
        ++k;
    }
    while (k < n && is_lower_set(cps[k].flags)) {
        ++k;
    }
    return k;
}

}  // namespace

// utf8_stream_decoder ---

std::string utf8_stream_decoder::push_bytes(std::string_view bytes) {
    if (bytes.empty()) {
        return {};
    }
    pending_.append(bytes.data(), bytes.size());

    std::string  out;
    const auto * p = reinterpret_cast<const uint8_t *>(pending_.data());
    const size_t n = pending_.size();
    size_t       i = 0;

    while (i < n) {
        uint32_t  cp = 0;
        const int r  = check_utf8_char(p + i, n - i, cp);
        if (r > 0) {
            out.append(pending_.data() + i, static_cast<size_t>(r));
            i += static_cast<size_t>(r);
        } else if (r == 0) {
            // Valid incomplete prefix at tail: keep buffered for next token.
            break;
        } else {
            out.append("\xEF\xBF\xBD", 3);
            ++i;
        }
    }

    if (i > 0) {
        pending_.erase(0, i);
    }
    return out;
}

std::string utf8_stream_decoder::flush() {
    if (pending_.empty()) {
        return {};
    }
    std::string out;
    append_utf8_replace(pending_, out);
    pending_.clear();
    return out;
}

// tekken_tokenizer ---

bool tekken_tokenizer::load_file(const std::string & path, std::string * err) {
    loaded_ = false;
    version_.clear();
    pattern_.clear();
    vocab_size_         = 0;
    num_special_tokens_ = 0;
    special_ids_        = tekken_special_ids{};
    model_settings_     = model_settings_spec{};
    specials_.clear();
    special_by_str_.clear();
    bytes_arena_.clear();
    vocab_spans_.clear();
    rank_table_.clear();
    rank_mask_ = 0;

    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        if (err) *err = "failed to open tekken.json: " + path;
        return false;
    }
    const std::streamsize fsize = ifs.tellg();
    if (fsize <= 0) {
        if (err) *err = "empty or unreadable tekken.json: " + path;
        return false;
    }
    std::string raw(static_cast<size_t>(fsize), '\0');
    ifs.seekg(0, std::ios::beg);
    if (!ifs.read(raw.data(), fsize)) {
        if (err) *err = "failed to read tekken.json: " + path;
        return false;
    }

    top_level_slices slices;
    if (!scan_top_level_object(raw, slices, err)) {
        return false;
    }
    if (slices.config.empty() || slices.vocab.empty() || slices.special_tokens.empty()) {
        if (err) *err = "tekken.json missing required config/vocab/special_tokens sections";
        return false;
    }

    // Parse config + special_tokens + model_settings_builder with nlohmann::json (all small).
    try {
        const auto cfg = nlohmann::json::parse(slices.config.begin(), slices.config.end());
        pattern_       = cfg.at("pattern").get<std::string>();
        version_       = cfg.value("version", std::string("v15"));
        const int32_t default_vocab   = cfg.at("default_vocab_size").get<int32_t>();
        const int32_t default_special = cfg.at("default_num_special_tokens").get<int32_t>();
        vocab_size_         = default_vocab;
        num_special_tokens_ = default_special;

        const auto sp_arr = nlohmann::json::parse(slices.special_tokens.begin(), slices.special_tokens.end());
        if (!sp_arr.is_array()) {
            if (err) *err = "tekken.json: special_tokens is not an array";
            return false;
        }
        specials_.resize(static_cast<size_t>(num_special_tokens_));
        for (int32_t i = 0; i < num_special_tokens_; ++i) {
            specials_[static_cast<size_t>(i)].id         = i;
            specials_[static_cast<size_t>(i)].text       = "<SPECIAL_" + std::to_string(i) + ">";
            specials_[static_cast<size_t>(i)].is_control = true;
        }
        for (const auto & item : sp_arr) {
            const int32_t id = item.at("rank").get<int32_t>();
            if (id < 0 || id >= num_special_tokens_) {
                continue;
            }
            special_token_info info;
            info.id         = id;
            info.text       = item.at("token_str").get<std::string>();
            info.is_control = item.value("is_control", true);
            specials_[static_cast<size_t>(id)] = info;
            special_by_str_[info.text]         = id;
        }

        auto resolve_sp = [&](const char * name, int32_t & target) {
            auto it = special_by_str_.find(name);
            if (it != special_by_str_.end()) {
                target = it->second;
            }
        };
        resolve_sp("<unk>", special_ids_.unk);
        resolve_sp("<s>", special_ids_.bos);
        resolve_sp("</s>", special_ids_.eos);
        resolve_sp("[INST]", special_ids_.begin_inst);
        resolve_sp("[/INST]", special_ids_.end_inst);
        resolve_sp("[AVAILABLE_TOOLS]", special_ids_.begin_tools);
        resolve_sp("[/AVAILABLE_TOOLS]", special_ids_.end_tools);
        resolve_sp("[TOOL_RESULTS]", special_ids_.begin_tool_results);
        resolve_sp("[/TOOL_RESULTS]", special_ids_.end_tool_results);
        resolve_sp("[TOOL_CALLS]", special_ids_.tool_calls);
        resolve_sp("[IMG]", special_ids_.img);
        resolve_sp("<pad>", special_ids_.pad);
        resolve_sp("[IMG_BREAK]", special_ids_.img_break);
        resolve_sp("[IMG_END]", special_ids_.img_end);
        resolve_sp("[PREFIX]", special_ids_.prefix);
        resolve_sp("[MIDDLE]", special_ids_.middle);
        resolve_sp("[SUFFIX]", special_ids_.suffix);
        resolve_sp("[SYSTEM_PROMPT]", special_ids_.begin_system);
        resolve_sp("[/SYSTEM_PROMPT]", special_ids_.end_system);
        resolve_sp("[TOOL_CONTENT]", special_ids_.tool_content);
        resolve_sp("[ARGS]", special_ids_.args);
        resolve_sp("[CALL_ID]", special_ids_.call_id);
        resolve_sp("[THINK]", special_ids_.begin_think);
        resolve_sp("[/THINK]", special_ids_.end_think);
        resolve_sp("[MODEL_SETTINGS]", special_ids_.begin_settings);
        resolve_sp("[/MODEL_SETTINGS]", special_ids_.end_settings);

        if (!slices.model_settings_builder.empty() && slices.model_settings_builder != "null") {
            const auto msb =
                nlohmann::json::parse(slices.model_settings_builder.begin(), slices.model_settings_builder.end());
            if (msb.is_object()) {
                if (msb.contains("reasoning_effort") && msb["reasoning_effort"].is_object()) {
                    const auto & re                          = msb["reasoning_effort"];
                    model_settings_.has_reasoning_effort     = true;
                    model_settings_.reasoning_effort_accepts_none = re.value("accepts_none", false);
                    if (re.contains("default") && re["default"].is_string()) {
                        model_settings_.reasoning_effort_default = re["default"].get<std::string>();
                    }
                    if (re.contains("values") && re["values"].is_array()) {
                        for (const auto & v : re["values"]) {
                            if (v.is_string()) {
                                model_settings_.reasoning_effort_values.push_back(v.get<std::string>());
                            }
                        }
                    }
                }
                if (msb.contains("json_schema") && msb["json_schema"].is_object()) {
                    const auto & js                    = msb["json_schema"];
                    model_settings_.has_json_schema    = true;
                    model_settings_.json_schema_accepts_none = js.value("accepts_none", false);
                }
            }
        }
    } catch (const std::exception & e) {
        if (err) *err = std::string("tekken.json metadata parse error: ") + e.what();
        return false;
    }

    const int32_t max_bpe_ranks = vocab_size_ - num_special_tokens_;
    if (max_bpe_ranks <= 0) {
        if (err) *err = "tekken.json: invalid vocab_size <= num_special_tokens";
        return false;
    }

    vocab_spans_.assign(static_cast<size_t>(max_bpe_ranks), byte_span{0u, 0u});
    bytes_arena_.reserve(static_cast<size_t>(max_bpe_ranks) * 8u);

    // Fast-stream the vocab JSON array into bytes_arena_ + vocab_spans_.
    const char * s   = slices.vocab.data();
    const size_t n   = slices.vocab.size();
    size_t       pos = 0;
    skip_ws(s, n, pos);
    if (pos >= n || s[pos] != '[') {
        if (err) *err = "tekken.json: vocab is not a JSON array";
        return false;
    }
    ++pos;

    size_t loaded_ranks = 0;
    while (pos < n) {
        skip_ws(s, n, pos);
        if (pos >= n) {
            if (err) *err = "tekken.json: unexpected EOF in vocab array";
            return false;
        }
        if (s[pos] == ']') {
            break;
        }
        if (s[pos] != '{') {
            if (err) *err = "tekken.json: expected '{' for vocab entry";
            return false;
        }
        ++pos;

        uint32_t     rank    = k_not_found;
        const char * b64_ptr = nullptr;
        size_t       b64_len = 0;

        while (pos < n) {
            skip_ws(s, n, pos);
            if (pos >= n) {
                if (err) *err = "tekken.json: unexpected EOF in vocab entry";
                return false;
            }
            if (s[pos] == '}') {
                ++pos;
                break;
            }
            const char * kptr = nullptr;
            size_t       klen = 0;
            if (!read_simple_json_string(s, n, pos, kptr, klen)) {
                if (err) *err = "tekken.json: malformed key in vocab entry";
                return false;
            }
            skip_ws(s, n, pos);
            if (pos >= n || s[pos] != ':') {
                if (err) *err = "tekken.json: expected ':' in vocab entry";
                return false;
            }
            ++pos;
            skip_ws(s, n, pos);

            const std::string_view key(kptr, klen);
            if (key == "rank") {
                if (!read_uint32(s, n, pos, rank)) {
                    if (err) *err = "tekken.json: malformed rank integer";
                    return false;
                }
            } else if (key == "token_bytes") {
                if (!read_simple_json_string(s, n, pos, b64_ptr, b64_len)) {
                    if (err) *err = "tekken.json: malformed token_bytes base64 string";
                    return false;
                }
            } else {
                if (!skip_json_value(s, n, pos)) {
                    if (err) *err = "tekken.json: malformed vocab field value";
                    return false;
                }
            }

            skip_ws(s, n, pos);
            if (pos < n && s[pos] == ',') {
                ++pos;
            }
        }

        if (rank < static_cast<uint32_t>(max_bpe_ranks) && b64_ptr != nullptr) {
            const uint32_t off = static_cast<uint32_t>(bytes_arena_.size());
            const size_t   dec = decode_base64_append(b64_ptr, b64_len, bytes_arena_);
            if (dec == std::numeric_limits<size_t>::max()) {
                if (err) *err = "tekken.json: invalid base64 in vocab entry";
                return false;
            }
            vocab_spans_[rank] = byte_span{off, static_cast<uint32_t>(dec)};
            ++loaded_ranks;
        }

        skip_ws(s, n, pos);
        if (pos < n && s[pos] == ',') {
            ++pos;
        }
    }

    if (loaded_ranks != static_cast<size_t>(max_bpe_ranks)) {
        if (err) {
            *err = "tekken.json: loaded " + std::to_string(loaded_ranks) + " BPE ranks, expected " +
                   std::to_string(max_bpe_ranks);
        }
        return false;
    }

    // Build flat open-addressed hash table (load factor <= 0.5).
    size_t cap = 1024;
    while (cap < static_cast<size_t>(max_bpe_ranks) * 2u) {
        cap <<= 1;
    }
    rank_table_.assign(cap, hash_slot{0ull, k_not_found});
    rank_mask_ = cap - 1u;

    const uint8_t * arena = bytes_arena_.data();
    for (uint32_t r = 0; r < static_cast<uint32_t>(max_bpe_ranks); ++r) {
        const byte_span sp   = vocab_spans_[r];
        const uint64_t  h    = hash_bytes(arena + sp.offset, sp.length);
        size_t          slot = static_cast<size_t>(h) & rank_mask_;
        while (rank_table_[slot].rank != k_not_found) {
            slot = (slot + 1u) & rank_mask_;
        }
        rank_table_[slot] = hash_slot{h, r};
    }

    loaded_ = true;
    return true;
}

int32_t tekken_tokenizer::find_special_token(std::string_view text) const {
    auto it = special_by_str_.find(std::string(text));
    return (it == special_by_str_.end()) ? -1 : it->second;
}

std::string_view tekken_tokenizer::token_bytes(int32_t token_id) const noexcept {
    if (token_id < num_special_tokens_ || token_id >= vocab_size_) {
        return {};
    }
    const byte_span sp = vocab_spans_[static_cast<size_t>(token_id - num_special_tokens_)];
    return std::string_view(reinterpret_cast<const char *>(bytes_arena_.data() + sp.offset), sp.length);
}

std::string_view tekken_tokenizer::special_token_text(int32_t token_id) const noexcept {
    if (token_id < 0 || static_cast<size_t>(token_id) >= specials_.size()) {
        return {};
    }
    return specials_[static_cast<size_t>(token_id)].text;
}

uint32_t tekken_tokenizer::lookup_rank(const uint8_t * data, size_t len) const noexcept {
    const uint64_t  h     = hash_bytes(data, len);
    const uint8_t * arena = bytes_arena_.data();
    size_t          slot  = static_cast<size_t>(h) & rank_mask_;
    for (;;) {
        const hash_slot & entry = rank_table_[slot];
        if (entry.rank == k_not_found) {
            return k_not_found;
        }
        if (entry.hash == h) {
            const byte_span sp = vocab_spans_[entry.rank];
            if (sp.length == len && (len == 0 || std::memcmp(arena + sp.offset, data, len) == 0)) {
                return entry.rank;
            }
        }
        slot = (slot + 1u) & rank_mask_;
    }
}

void tekken_tokenizer::pretokenize(std::string_view text, std::vector<std::string_view> & out) const {
    out.clear();
    if (text.empty()) {
        return;
    }

    // Decode UTF-8 stream to codepoints + byte offsets + category flags.
    std::vector<decoded_cp> cps;
    cps.reserve(text.size());

    const auto * p   = reinterpret_cast<const uint8_t *>(text.data());
    const size_t len = text.size();
    size_t       off = 0;
    while (off < len) {
        uint32_t  cp = 0;
        const int r  = check_utf8_char(p + off, len - off, cp);
        if (r > 0) {
            cps.push_back(decoded_cp{cp, static_cast<uint32_t>(off), ucat_of(cp)});
            off += static_cast<size_t>(r);
        } else {
            // Raw invalid byte: treat as unclassified non-letter/non-number/non-space byte.
            cps.push_back(decoded_cp{0x110000u + p[off], static_cast<uint32_t>(off), 0u});
            ++off;
        }
    }

    const size_t n = cps.size();
    size_t       i = 0;
    while (i < n) {
        size_t end = 0;

        // Branch 1: [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+
        if (is_word_prefix(cps[i].cp, cps[i].flags)) {
            end = match_u_star_d_plus(cps, i + 1);
        }
        if (end == 0) {
            end = match_u_star_d_plus(cps, i);
        }

        // Branch 2: [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*
        if (end == 0) {
            if (is_word_prefix(cps[i].cp, cps[i].flags)) {
                end = match_u_plus_d_star(cps, i + 1);
            }
            if (end == 0) {
                end = match_u_plus_d_star(cps, i);
            }
        }

        // Branch 3 & 4: \p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N})) | \p{N}{1,2}
        if (end == 0 && is_number(cps[i].flags)) {
            size_t run = 1;
            while (i + run < n && is_number(cps[i + run].flags)) {
                ++run;
            }
            const size_t rem = run % 3u;
            const size_t k   = (rem == 0u) ? 3u : rem;
            end              = i + k;
        }

        // Branch 5: ?[^\s\p{L}\p{N}]+[\r\n/]*
        if (end == 0) {
            if (cps[i].cp == ' ' && i + 1 < n && is_punct_sym(cps[i + 1].flags)) {
                size_t k = i + 2;
                while (k < n && is_punct_sym(cps[k].flags)) {
                    ++k;
                }
                while (k < n && (cps[k].cp == '\r' || cps[k].cp == '\n' || cps[k].cp == '/')) {
                    ++k;
                }
                end = k;
            } else if (is_punct_sym(cps[i].flags)) {
                size_t k = i + 1;
                while (k < n && is_punct_sym(cps[k].flags)) {
                    ++k;
                }
                while (k < n && (cps[k].cp == '\r' || cps[k].cp == '\n' || cps[k].cp == '/')) {
                    ++k;
                }
                end = k;
            }
        }

        // Branch 6: \s*[\r\n]+
        if (end == 0 && is_space(cps[i].flags)) {
            size_t k        = i;
            size_t last_rn  = n;
            while (k < n && is_space(cps[k].flags)) {
                if (is_rn(cps[k].cp)) {
                    last_rn = k;
                }
                ++k;
            }
            if (last_rn < n) {
                end = last_rn + 1;
            } else {
                // Branch 7: \s+(?!\S)
                if (k == n) {
                    end = k;
                } else if (k - 1 > i) {
                    end = k - 1;
                } else {
                    // Branch 8: \s+
                    end = k;
                }
            }
        }

        // Safety net (unreachable for valid categories).
        if (end <= i) {
            end = i + 1;
        }

        const size_t b_start = cps[i].byte_off;
        const size_t b_end   = (end < n) ? cps[end].byte_off : len;
        out.emplace_back(text.data() + b_start, b_end - b_start);
        i = end;
    }
}

void tekken_tokenizer::bpe_encode_chunk(const uint8_t * data, size_t len, std::vector<int32_t> & out) const {
    if (len == 0) {
        return;
    }

    // Fast path: whole chunk is already in vocab.
    const uint32_t whole = lookup_rank(data, len);
    if (whole != k_not_found) {
        out.push_back(static_cast<int32_t>(whole) + num_special_tokens_);
        return;
    }

    if (len == 1) {
        // Tekken reserves ranks 0..255 for raw single bytes.
        out.push_back(static_cast<int32_t>(data[0]) + num_special_tokens_);
        return;
    }

    // Exact tiktoken byte_pair_merge: parts[i] = (start byte offset, merged rank of parts[i] + parts[i+1]).
    struct bpe_part {
        uint32_t start;
        uint32_t rank;
    };
    std::vector<bpe_part> parts(len + 1u);
    for (size_t i = 0; i <= len; ++i) {
        parts[i].start = static_cast<uint32_t>(i);
        parts[i].rank  = k_not_found;
    }
    for (size_t i = 0; i + 2u <= len; ++i) {
        parts[i].rank = lookup_rank(data + i, 2u);
    }

    while (parts.size() > 2u) {
        uint32_t min_rank = k_not_found;
        size_t   min_idx  = 0;
        const size_t limit = parts.size() - 2u;
        for (size_t i = 0; i < limit; ++i) {
            if (parts[i].rank < min_rank) {
                min_rank = parts[i].rank;
                min_idx  = i;
            }
        }
        if (min_rank == k_not_found) {
            break;
        }

        parts.erase(parts.begin() + static_cast<std::ptrdiff_t>(min_idx + 1u));

        if (min_idx + 2u < parts.size()) {
            const uint32_t s0 = parts[min_idx].start;
            const uint32_t s2 = parts[min_idx + 2u].start;
            parts[min_idx].rank = lookup_rank(data + s0, static_cast<size_t>(s2 - s0));
        } else {
            parts[min_idx].rank = k_not_found;
        }

        if (min_idx > 0u) {
            const uint32_t sp = parts[min_idx - 1u].start;
            const uint32_t s1 = parts[min_idx + 1u].start;
            parts[min_idx - 1u].rank = lookup_rank(data + sp, static_cast<size_t>(s1 - sp));
        }
    }

    for (size_t i = 0; i + 1u < parts.size(); ++i) {
        const uint32_t s0 = parts[i].start;
        const uint32_t s1 = parts[i + 1u].start;
        const uint32_t r  = lookup_rank(data + s0, static_cast<size_t>(s1 - s0));
        if (r != k_not_found) {
            out.push_back(static_cast<int32_t>(r) + num_special_tokens_);
        } else {
            for (uint32_t b = s0; b < s1; ++b) {
                out.push_back(static_cast<int32_t>(data[b]) + num_special_tokens_);
            }
        }
    }
}

void tekken_tokenizer::encode_append(std::string_view text, std::vector<int32_t> & out) const {
    if (!loaded_ || text.empty()) {
        return;
    }
    std::vector<std::string_view> pieces;
    pretokenize(text, pieces);
    out.reserve(out.size() + pieces.size());
    for (const std::string_view piece : pieces) {
        bpe_encode_chunk(reinterpret_cast<const uint8_t *>(piece.data()), piece.size(), out);
    }
}

std::vector<int32_t> tekken_tokenizer::encode(std::string_view text, bool add_bos, bool add_eos) const {
    std::vector<int32_t> out;
    if (add_bos) {
        out.push_back(special_ids_.bos);
    }
    encode_append(text, out);
    if (add_eos) {
        out.push_back(special_ids_.eos);
    }
    return out;
}

std::string tekken_tokenizer::decode(const std::vector<int32_t> & tokens, special_token_policy policy) const {
    return decode(tokens.data(), tokens.size(), policy);
}

std::string tekken_tokenizer::decode(const int32_t * tokens, size_t count, special_token_policy policy) const {
    std::string out;
    if (!loaded_ || count == 0) {
        return out;
    }

    std::string byte_run;
    auto        flush_bytes = [&]() {
        if (!byte_run.empty()) {
            append_utf8_replace(byte_run, out);
            byte_run.clear();
        }
    };

    for (size_t i = 0; i < count; ++i) {
        const int32_t t = tokens[i];
        if (is_special(t)) {
            if (policy == special_token_policy::RAISE) {
                throw std::invalid_argument("Special token encountered during decode with RAISE policy: id=" +
                                            std::to_string(t));
            }
            flush_bytes();
            if (policy == special_token_policy::KEEP) {
                const std::string_view sp = special_token_text(t);
                out.append(sp.data(), sp.size());
            }
        } else {
            const std::string_view b = token_bytes(t);
            byte_run.append(b.data(), b.size());
        }
    }
    flush_bytes();
    return out;
}

std::string tekken_tokenizer::decode_token_incremental(int32_t               token_id,
                                                       utf8_stream_decoder & utf8_state,
                                                       special_token_policy  policy) const {
    if (!loaded_) {
        return {};
    }
    if (is_special(token_id)) {
        if (policy == special_token_policy::RAISE) {
            throw std::invalid_argument("Special token encountered during incremental decode with RAISE policy: id=" +
                                        std::to_string(token_id));
        }
        std::string out = utf8_state.flush();
        if (policy == special_token_policy::KEEP) {
            const std::string_view sp = special_token_text(token_id);
            out.append(sp.data(), sp.size());
        }
        return out;
    }
    return utf8_state.push_bytes(token_bytes(token_id));
}

}  // namespace mnfl::vocab
