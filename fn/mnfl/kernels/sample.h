#pragma once

// MNFL Exact TP2 GPU Sampler (chunked top-64 over vocab_half=131,072) + Philox 4x32-10 host pick.
// Pure C++17 header (ZERO <cuda_*.h> includes).

#include "fn/mnfl/config.h"

#include <cstddef>
#include <cstdint>
#include <string>

namespace fn::mnfl {

inline constexpr int32_t sample_max_k     = 64;
inline constexpr int32_t sample_chunk     = 2048;
inline constexpr int32_t sample_max_parts = 64; // vocab_half (131,072) / 2048 = 64

enum class philox_purpose : uint32_t {
    pick        = 1,
    accept      = 3,
    resid_pick  = 4,
    draft_pick  = 6,
};

struct sample_cands {
    float   val[sample_max_k] = {};
    int32_t id[sample_max_k]  = {};
    int32_t n                 = 0;
    int32_t nonfinite         = 0;
};

struct sample_params {
    float    temperature = 0.0f;
    int32_t  top_k       = 64;
    float    top_p       = 1.0f;
    float    min_p       = 0.005f;
    uint64_t seed        = 0;
    uint64_t request     = 0;
    int32_t  force       = -1; // >= 0: forced token (e.g. think_budget close), skips sampling
};

struct sample_dist {
    int32_t n                 = 0;
    int32_t id[sample_max_k]  = {};
    double  p[sample_max_k]   = {};
    double  prob(int32_t token) const;
};

struct sample_workspace {
    int32_t        dev      = -1;
    int32_t        max_rows = 0;
    sample_cands * d_part   = nullptr; // [max_rows, sample_max_parts]
    sample_cands * d_out    = nullptr; // [max_rows]
    sample_cands * h_out    = nullptr; // pinned host [max_rows]

    sample_workspace() = default;
    ~sample_workspace() { release(); }
    sample_workspace(const sample_workspace &) = delete;
    sample_workspace & operator=(const sample_workspace &) = delete;

    bool init(int32_t device, int32_t n_rows, std::string & err);
    void release();
};

// Deterministic Philox 4x32-10 uniforms keyed by (seed, request, position, purpose).
void   philox_uniforms(uint64_t seed, uint64_t request, uint32_t position, uint32_t purpose, uint64_t & u0, uint64_t & u1);
double philox_unit_double(uint64_t u);

// Device top-k candidate reduction (vocab_n <= 131,072) + async D2H to ws.h_out.
bool launch_sample_candidates(int32_t dev, const float * d_logits, int32_t vocab0, int32_t vocab_n,
                              int32_t rows, int32_t k, sample_workspace & ws, void * stream, std::string & err);

// Host TP2 merge + sampling transforms (greedy / temp + top_k + min_p + top_p + Philox draw + force).
int32_t sample_greedy_merge(const sample_cands & a, const sample_cands & b);
void    sample_distribution(const sample_cands & a, const sample_cands & b, const sample_params & p, sample_dist & out);
int32_t sample_draw(const sample_dist & d, const sample_params & p, int64_t pos, philox_purpose purpose);
int32_t sample_pick(const sample_cands & a, const sample_cands & b, const sample_params & p, int64_t pos);

// Standard speculative acceptance over n_prop proposals (host, deterministic Philox).
int32_t sample_accept(const sample_cands * target_a, const sample_cands * target_b,
                      const int32_t * proposals, const sample_dist * q, int32_t n_prop,
                      const sample_params & p, int64_t first_pos, int32_t & next_token);

// Thin pure-C++ CUDA event / D2D / CUDA Graph helpers so fn/mnfl/runtime/*.cpp never includes <cuda_*.h>.
bool gpu_d2d_async(int32_t dev, void * dst, const void * src, size_t bytes, void * stream, std::string & err);
bool gpu_event_create(int32_t dev, void ** ev_out, std::string & err);
void gpu_event_destroy(int32_t dev, void * ev);
bool gpu_event_record(int32_t dev, void * ev, void * stream, std::string & err);
bool gpu_stream_wait_event(int32_t dev, void * stream, void * ev, std::string & err);
bool gpu_graph_begin_capture(int32_t dev, void * stream, std::string & err);
bool gpu_graph_end_capture_pair(int32_t dev0, void * s0, int32_t dev1, void * s1,
                                void ** exec0_out, void ** exec1_out, std::string & err,
                                size_t * nodes0_out = nullptr, size_t * nodes1_out = nullptr);
bool gpu_graph_launch(int32_t dev, void * exec, void * stream, std::string & err);
void gpu_graph_destroy(int32_t dev, void * exec);

} // namespace fn::mnfl
