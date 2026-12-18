#pragma once

// Strict RFC 8259 JSON parser for params.json, safetensors headers, and index files (CPU-only).

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace fn::mnfl {

struct json {
    enum class kind : uint8_t { null, boolean, number, string, array, object };

    kind k = kind::null;
    bool b = false;
    std::string text;
    bool is_int = false;
    int64_t i = 0;
    double d = 0.0;
    std::vector<json> items;
    std::vector<std::pair<std::string, json>> members;

    const json * get(const std::string & key) const;
};

bool json_parse(const char * text, size_t n, json & out, std::string & err);

} // namespace fn::mnfl
