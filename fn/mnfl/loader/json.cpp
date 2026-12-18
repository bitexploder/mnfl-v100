#include "fn/mnfl/loader/json.h"

#include <cerrno>
#include <cstdlib>

namespace fn::mnfl {

namespace {

struct parser {
    const char * p;
    const char * end;
    const char * begin;
    std::string  err;
    int32_t      depth = 0;

    bool fail(const char * what) {
        err = std::string(what) + " at byte " + std::to_string(p - begin);
        return false;
    }

    void ws() {
        while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) {
            ++p;
        }
    }

    bool lit(const char * w) {
        const char * q = p;
        for (; *w != 0; ++w, ++q) {
            if (q >= end || *q != *w) {
                return false;
            }
        }
        p = q;
        return true;
    }

    static void utf8(uint32_t c, std::string & s) {
        if (c < 0x80) {
            s += static_cast<char>(c);
        } else if (c < 0x800) {
            s += static_cast<char>(0xc0 | (c >> 6));
            s += static_cast<char>(0x80 | (c & 0x3f));
        } else if (c < 0x10000) {
            s += static_cast<char>(0xe0 | (c >> 12));
            s += static_cast<char>(0x80 | ((c >> 6) & 0x3f));
            s += static_cast<char>(0x80 | (c & 0x3f));
        } else {
            s += static_cast<char>(0xf0 | (c >> 18));
            s += static_cast<char>(0x80 | ((c >> 12) & 0x3f));
            s += static_cast<char>(0x80 | ((c >> 6) & 0x3f));
            s += static_cast<char>(0x80 | (c & 0x3f));
        }
    }

    bool hex4(uint32_t & v) {
        if (end - p < 4) {
            return fail("short \\u escape");
        }
        v = 0;
        for (int32_t i = 0; i < 4; ++i, ++p) {
            const char c = *p;
            v <<= 4;
            if (c >= '0' && c <= '9') {
                v |= static_cast<uint32_t>(c - '0');
            } else if (c >= 'a' && c <= 'f') {
                v |= static_cast<uint32_t>(c - 'a' + 10);
            } else if (c >= 'A' && c <= 'F') {
                v |= static_cast<uint32_t>(c - 'A' + 10);
            } else {
                return fail("bad \\u escape");
            }
        }
        return true;
    }

    bool str(std::string & s) {
        ++p;
        while (true) {
            if (p >= end) {
                return fail("unterminated string");
            }
            const unsigned char c = static_cast<unsigned char>(*p);
            if (c == '"') {
                ++p;
                return true;
            }
            if (c < 0x20) {
                return fail("control character in string");
            }
            if (c != '\\') {
                s += static_cast<char>(c);
                ++p;
                continue;
            }
            ++p;
            if (p >= end) {
                return fail("unterminated escape");
            }
            const char e = *p++;
            switch (e) {
                case '"': s += '"'; break;
                case '\\': s += '\\'; break;
                case '/': s += '/'; break;
                case 'b': s += '\b'; break;
                case 'f': s += '\f'; break;
                case 'n': s += '\n'; break;
                case 'r': s += '\r'; break;
                case 't': s += '\t'; break;
                case 'u': {
                    uint32_t v = 0;
                    if (!hex4(v)) {
                        return false;
                    }
                    if (v >= 0xd800 && v < 0xdc00) {
                        uint32_t lo = 0;
                        if (!lit("\\u") || !hex4(lo) || lo < 0xdc00 || lo >= 0xe000) {
                            return fail("bad surrogate pair");
                        }
                        v = 0x10000 + ((v - 0xd800) << 10) + (lo - 0xdc00);
                    } else if (v >= 0xdc00 && v < 0xe000) {
                        return fail("lone low surrogate");
                    }
                    utf8(v, s);
                    break;
                }
                default:
                    return fail("bad escape");
            }
        }
    }

    bool num(json & v) {
        const char * s = p;
        if (p < end && *p == '-') {
            ++p;
        }
        if (p >= end || !(*p >= '0' && *p <= '9')) {
            return fail("bad number");
        }
        if (*p == '0') {
            ++p;
        } else {
            while (p < end && *p >= '0' && *p <= '9') {
                ++p;
            }
        }
        bool integral = true;
        if (p < end && *p == '.') {
            integral = false;
            ++p;
            if (p >= end || !(*p >= '0' && *p <= '9')) {
                return fail("bad fraction");
            }
            while (p < end && *p >= '0' && *p <= '9') {
                ++p;
            }
        }
        if (p < end && (*p == 'e' || *p == 'E')) {
            integral = false;
            ++p;
            if (p < end && (*p == '+' || *p == '-')) {
                ++p;
            }
            if (p >= end || !(*p >= '0' && *p <= '9')) {
                return fail("bad exponent");
            }
            while (p < end && *p >= '0' && *p <= '9') {
                ++p;
            }
        }
        v.k = json::kind::number;
        v.text.assign(s, static_cast<size_t>(p - s));
        char * dq = nullptr;
        v.d = std::strtod(v.text.c_str(), &dq);
        if (integral) {
            errno = 0;
            char * q = nullptr;
            const long long x = std::strtoll(v.text.c_str(), &q, 10);
            v.is_int = errno == 0 && q != nullptr && *q == 0;
            v.i = static_cast<int64_t>(x);
        }
        return true;
    }

    bool value(json & v) {
        if (++depth > 64) {
            return fail("nesting deeper than 64");
        }
        ws();
        if (p >= end) {
            return fail("unexpected end");
        }
        bool ok = true;
        const char c = *p;
        if (c == '{') {
            v.k = json::kind::object;
            ++p;
            ws();
            if (p < end && *p == '}') {
                ++p;
            } else {
                while (ok) {
                    ws();
                    if (p >= end || *p != '"') {
                        ok = fail("expected a member name");
                        break;
                    }
                    std::string key;
                    json m;
                    ok = str(key);
                    ws();
                    if (ok && (p >= end || *p != ':')) {
                        ok = fail("expected ':'");
                    }
                    if (ok) {
                        ++p;
                        ok = value(m);
                    }
                    if (ok) {
                        v.members.emplace_back(std::move(key), std::move(m));
                        ws();
                        if (p < end && *p == ',') {
                            ++p;
                        } else if (p < end && *p == '}') {
                            ++p;
                            break;
                        } else {
                            ok = fail("expected ',' or '}'");
                        }
                    }
                }
            }
        } else if (c == '[') {
            v.k = json::kind::array;
            ++p;
            ws();
            if (p < end && *p == ']') {
                ++p;
            } else {
                while (ok) {
                    json m;
                    ok = value(m);
                    if (ok) {
                        v.items.push_back(std::move(m));
                        ws();
                        if (p < end && *p == ',') {
                            ++p;
                        } else if (p < end && *p == ']') {
                            ++p;
                            break;
                        } else {
                            ok = fail("expected ',' or ']'");
                        }
                    }
                }
            }
        } else if (c == '"') {
            v.k = json::kind::string;
            ok = str(v.text);
        } else if (lit("true")) {
            v.k = json::kind::boolean;
            v.b = true;
        } else if (lit("false")) {
            v.k = json::kind::boolean;
        } else if (lit("null")) {
            v.k = json::kind::null;
        } else {
            ok = num(v);
        }
        --depth;
        return ok;
    }
};

} // namespace

const json * json::get(const std::string & key) const {
    for (const auto & m : members) {
        if (m.first == key) {
            return &m.second;
        }
    }
    return nullptr;
}

bool json_parse(const char * text, size_t n, json & out, std::string & err) {
    parser ps{text, text + n, text, {}, 0};
    out = json{};
    if (!ps.value(out)) {
        err = ps.err;
        return false;
    }
    ps.ws();
    if (ps.p != ps.end) {
        err = "trailing text at byte " + std::to_string(ps.p - text);
        return false;
    }
    return true;
}

} // namespace fn::mnfl
