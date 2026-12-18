#pragma once

// Safetensors header parser (CPU-only).

#include "fn/mnfl/loader/map.h"

#include <cstdint>
#include <string>
#include <vector>

namespace fn::mnfl {

struct st_tensor {
    std::string          name;
    std::string          dtype; // "BF16", "F32", "U8", ...
    std::vector<int64_t> shape;
    uint64_t             begin = 0; // absolute byte offset in shard file
    uint64_t             end   = 0;
    int32_t              shard = -1;

    uint64_t bytes() const { return end - begin; }
};

struct st_file {
    std::string            path;
    uint64_t               header_bytes = 0;
    uint64_t               data_start   = 0;
    std::vector<st_tensor> tensors;
};

bool st_read(const mapped_file & m, int32_t shard_idx, st_file & out, std::string & err);

} // namespace fn::mnfl
