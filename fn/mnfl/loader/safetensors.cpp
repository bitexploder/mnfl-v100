#include "fn/mnfl/loader/safetensors.h"

#include "fn/mnfl/loader/json.h"

#include <algorithm>

namespace fn::mnfl {

bool st_read(const mapped_file & m, int32_t shard_idx, st_file & out, std::string & err) {
    out = st_file{};
    out.path = m.path();
    if (m.data() == nullptr || m.size() < 8) {
        err = m.path() + ": shorter than a safetensors header";
        return false;
    }
    uint64_t n = 0;
    for (int32_t i = 7; i >= 0; --i) {
        n = (n << 8) | m.data()[i];
    }
    if (n == 0 || n > 100000000ull || !m.covers(8, n)) {
        err = m.path() + ": bad header length " + std::to_string(n);
        return false;
    }
    out.header_bytes = n;
    out.data_start   = 8 + n;
    json h;
    std::string jerr;
    if (!json_parse(reinterpret_cast<const char *>(m.data() + 8), static_cast<size_t>(n), h, jerr)) {
        err = m.path() + ": header JSON: " + jerr;
        return false;
    }
    if (h.k != json::kind::object) {
        err = m.path() + ": header is not a JSON object";
        return false;
    }
    const uint64_t data_bytes = m.size() - out.data_start;
    out.tensors.reserve(h.members.size());
    for (const auto & mem : h.members) {
        if (mem.first == "__metadata__") {
            continue;
        }
        const json & t   = mem.second;
        const json * dt  = t.get("dtype");
        const json * sh  = t.get("shape");
        const json * off = t.get("data_offsets");
        if (!dt || dt->k != json::kind::string || !sh || sh->k != json::kind::array || !off ||
            off->k != json::kind::array || off->items.size() != 2) {
            err = m.path() + ": tensor " + mem.first + ": missing dtype/shape/data_offsets";
            return false;
        }
        st_tensor st;
        st.name  = mem.first;
        st.dtype = dt->text;
        st.shard = shard_idx;
        for (const json & d : sh->items) {
            if (d.k != json::kind::number || !d.is_int || d.i < 0) {
                err = m.path() + ": tensor " + mem.first + ": bad shape";
                return false;
            }
            st.shape.push_back(d.i);
        }
        const json & b = off->items[0];
        const json & e = off->items[1];
        if (!b.is_int || !e.is_int || b.i < 0 || e.i < b.i || static_cast<uint64_t>(e.i) > data_bytes) {
            err = m.path() + ": tensor " + mem.first + ": data_offsets out of bounds";
            return false;
        }
        st.begin = out.data_start + static_cast<uint64_t>(b.i);
        st.end   = out.data_start + static_cast<uint64_t>(e.i);
        out.tensors.push_back(std::move(st));
    }
    std::vector<const st_tensor *> by_off;
    by_off.reserve(out.tensors.size());
    for (const auto & t : out.tensors) {
        by_off.push_back(&t);
    }
    std::sort(by_off.begin(), by_off.end(),
              [](const st_tensor * a, const st_tensor * b) { return a->begin < b->begin; });
    for (size_t i = 1; i < by_off.size(); ++i) {
        if (by_off[i]->begin < by_off[i - 1]->end) {
            err = m.path() + ": tensors " + by_off[i - 1]->name + " and " + by_off[i]->name + " overlap";
            return false;
        }
    }
    return true;
}

} // namespace fn::mnfl
