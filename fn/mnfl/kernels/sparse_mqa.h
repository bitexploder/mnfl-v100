#pragma once

// MNFL M1B: Sparse MQA NoPE attention (fp8_ds_mla 528B & FP16 1024B) + DSA TopK=2048 Lightning Indexer (132B).
// Pure C++17 header (ZERO <cuda_*.h> includes).

#include "fn/mnfl/config.h"
#include "fn/mnfl/kernels/dense_gemm.h"
#include "fn/mnfl/loader/weights.h"
#include "fn/xchg/tp_p2p.h"

#include <cstdint>
#include <string>

namespace fn::mnfl::kernels {

// Pure C++17 host/device-identical 8-way set-associative hot-row KV cache hashing & tag packing.
// Tag layout (uint64_t): [63]=valid | [62:59]=seq(4b) | [58:24]=epoch(35b) | [23:0]=pos(24b, up to 16M tokens).
inline constexpr int32_t kv_cache_ways = 8;

inline uint32_t kv_cache_set_hash_host(int32_t seq, int32_t pos, int32_t num_sets) {
    uint32_t x = static_cast<uint32_t>(pos) ^ (static_cast<uint32_t>(seq) * 0x9E3779B1u);
    x ^= x >> 16;
    x *= 0x7FEB352Du;
    x ^= x >> 15;
    x *= 0x846CA68Bu;
    x ^= x >> 16;
    return x % static_cast<uint32_t>(num_sets);
}

inline uint64_t kv_cache_make_tag_host(int32_t seq, uint32_t epoch, int32_t pos) {
    return (1ULL << 63) |
           (static_cast<uint64_t>(seq & 0xF) << 59) |
           (static_cast<uint64_t>(epoch) << 24) |
           static_cast<uint64_t>(pos & 0xFFFFFF);
}

struct kv_cache_stats {
    uint64_t lookups   = 0;
    uint64_t hits      = 0;
    uint64_t misses    = 0;
    uint64_t overflows = 0;
};

// Shared pinned host KV allocation helpers (1 single copy in host RAM via cudaHostAllocPortable|Mapped).
bool host_kv_alloc_pinned(size_t bytes, void ** out_host_ptr, std::string & err);
void host_kv_free_pinned(void * host_ptr);
bool host_kv_device_ptr(int32_t dev, void * host_ptr, uint8_t ** out_dev_ptr, std::string & err);

// Per-card KV + Indexer cache for one Sparse MQA layer.
// When kv_host == false (default): kv_buf holds resident [max_seqs, max_seq_len, kv_row_bytes] in VRAM.
// When kv_host == true: kv_buf holds the 8-way set-associative VRAM hot-row cache [cache_rows, 528]
// backed by shared mapped pinned host memory (host_kv_host / host_kv_dev); idx_buf stays 100% in VRAM.
struct sparse_mqa_cache {
    int32_t    dev            = -1;
    int32_t    max_seqs       = 0;
    int32_t    max_seq_len    = 0;
    bool       fp8_kv         = true;
    bool       kv_host        = false;
    bool       is_host_writer = false;             // ONLY card 0 writes to shared host_kv
    int32_t    kv_row_bytes   = fp8_kv_row_bytes;  // 528 (fp8_ds_mla) or 1024 (fp16)
    uint8_t *  kv_buf         = nullptr;           // resident KV or VRAM hot-row cache [cache_rows, 528]
    uint8_t *  idx_buf        = nullptr;           // [max_seqs, max_seq_len, 132] (always VRAM)

    // host-KV backing store (non-owning; freed by state_pool) & GPU-resident 8-way cache metadata:
    uint8_t *  host_kv_host   = nullptr;           // pinned host ptr for contiguous D2H/H2D on prefill
    uint8_t *  host_kv_dev    = nullptr;           // device UVA ptr for zero-sync GPU miss gather & T<=8 write
    int32_t    cache_num_sets = 0;                 // arbitrary >= 64 (hash % num_sets)
    int32_t    cache_rows     = 0;                 // cache_num_sets * 8
    uint64_t * cache_tags     = nullptr;           // [cache_rows]
    uint32_t * cache_pin_gen  = nullptr;           // [cache_rows]
    uint32_t * cache_meta     = nullptr;           // [16]: [0]=gen, [1..8]=d_slot_epoch[0..7]
    uint64_t * cache_stats    = nullptr;           // [4]: lookups, hits, misses, overflows

    sparse_mqa_cache() = default;
    ~sparse_mqa_cache() { release(); }
    sparse_mqa_cache(const sparse_mqa_cache &) = delete;
    sparse_mqa_cache & operator=(const sparse_mqa_cache &) = delete;

    static size_t hot_cache_vram_bytes(int32_t num_sets) {
        const size_t rows = static_cast<size_t>(num_sets) * static_cast<size_t>(kv_cache_ways);
        return rows * (static_cast<size_t>(fp8_kv_row_bytes) + sizeof(uint64_t) + sizeof(uint32_t)) + 1024ULL;
    }

    bool init(int32_t device, int32_t n_seqs, int32_t max_len, bool use_fp8_kv, std::string & err);
    bool init_host_kv(int32_t device, int32_t n_seqs, int32_t max_len, int32_t num_sets,
                      void * shared_host_kv, bool writer, std::string & err);
    void release();

    // Coherence: O(1) slot epoch bump on reset_slot; tag scan invalidation for pos >= min_pos on checkpoint restore.
    bool reset_slot_cache(int32_t slot, void * stream, std::string & err);
    bool invalidate_slot_from(int32_t slot, int32_t min_pos, void * stream, std::string & err);
    bool read_stats(kv_cache_stats & out, std::string & err) const;
    bool reset_stats(std::string & err);

    uint8_t * kv_seq(int32_t seq) const {
        return kv_buf + static_cast<int64_t>(seq) * max_seq_len * kv_row_bytes;
    }
    uint8_t * idx_seq(int32_t seq) const {
        return idx_buf + static_cast<int64_t>(seq) * max_seq_len * fp8_idx_row_bytes;
    }
};

// Per-card scratch buffers for Sparse MQA + DSA Indexer.
struct sparse_mqa_workspace {
    static constexpr int32_t max_splits       = index_topk / 32; // 64 splits of 32 keys
    static constexpr int32_t score_strip      = 32;              // strip-tile idx_scores & split-K in <=32-token strips (64 MiB @ 512K!)
    static constexpr int32_t topk_hist_bins   = 4096;            // 12-bit coarse radix bins for parallel TopK-2048
    static constexpr int32_t topk_max_cands   = 32768;           // threshold-bucket candidate cap per token
    static constexpr int32_t topk_par_ctas    = 64;              // Stage 1 / Stage 3 CTAs per token
    static constexpr int32_t union_max_users  = 4;               // max users with W >= 2 (U=1..2 W=4, U=3..4 W=2)
    static constexpr int32_t union_max_keys   = 4 * index_topk;
    static constexpr int32_t kv_overflow_cap  = score_strip * index_topk;
    static constexpr int32_t kv_dedup_cap     = 131072;  // 8,192 worst-case disjoint keys/user (!)

    int32_t   dev         = -1;
    int32_t   max_tokens  = 0;
    int32_t   max_seq_len = 0;
    int32_t   strip_cap   = 0;
    bool      owns_bulk   = true;

    // Indexer intermediates
    float *   idx_q_in    = nullptr; // [max_tokens, 3072]
    float *   idx_q_f32   = nullptr; // [max_tokens, 512]
    uint8_t * idx_q_fp8   = nullptr; // [max_tokens, 512]
    float *   idx_kw_raw  = nullptr; // [max_tokens, 132] ([128 idx_k | 4 idx_w] merged projection!)
    float *   idx_w_eff   = nullptr; // [max_tokens, 4]
    float *   idx_scores  = nullptr; // [min(max_tokens, 32), max_seq_len]
    int32_t * topk_idx    = nullptr; // [max_tokens, 2048]

    // Sparse MQA intermediates (stacked qkv_f32 [max_tokens, 2560] = [q(2048) | k(256) | v(256)])
    float *    qkv_f32         = nullptr; // [max_tokens, 2560]
    float *    part_m          = nullptr; // [min(max_tokens, 32), 64, 8]
    float *    part_l          = nullptr; // [min(max_tokens, 32), 64, 8]
    float *    part_o          = nullptr; // [min(max_tokens, 32), 64, 8, 256]
    float *    attn_ctx        = nullptr; // [max_tokens, 2048]

    // Persistent source-fused QPN buffers for T <= 8 (zero standalone qpn_prep launches!)
    uint16_t * qpn_idx_q_fp16  = nullptr; // [96 * 8 * 32] uint16_t (~49 KiB)
    float *    qpn_idx_q_scale = nullptr; // [96 * 8] float (~3 KiB)
    uint16_t * qpn_attn_fp16   = nullptr; // [64 * 8 * 32] uint16_t (~33 KiB)
    float *    qpn_attn_scale  = nullptr; // [64 * 8] float (~2 KiB)

    // Part 5: CUDA-Graph-safe 2-stage parallel TopK-2048 scratch (for L > 4096, up to strip_cap tokens)
    uint32_t * topk_hist12     = nullptr; // [strip_cap, 4096] zero-initialized, self-resetting
    uint32_t * topk_meta       = nullptr; // [strip_cap, 8]: {thr12, gt12, eq12, emit_cnt, tie_cnt, ...}
    uint32_t * topk_cand_key   = nullptr; // [strip_cap, 32768]
    int32_t *  topk_cand_idx   = nullptr; // [strip_cap, 32768]

    // Part 4 : CUDA-Graph-safe BlockUnion multi-query sparse KV scratch (8,192 entries/user)
    int32_t *  union_idx       = nullptr; // [4, 8192] unique KV indices per user (128 KiB)
    uint8_t *  union_mask      = nullptr; // [4, 8192] W-bit query membership mask per unique KV row (32 KiB)
    int32_t *  union_cnt       = nullptr; // [4] number of unique KV rows per user (16 B)

    // Host-KV shared per-card overflow + wait-free dedup/remap/miss scratch (allocated ONLY if host_kv)
    bool       has_host_kv_scratch = false;
    uint8_t *  kv_overflow_buf     = nullptr; // [65536, 528] = 33.0 MiB shared across all 9 * layers
    uint8_t *  kv_prefill_stage    = nullptr; // [max_tokens, 528] = 1.03 MiB local prefill KV write stage
    int32_t *  kv_remap_idx        = nullptr; // [65536] remapped physical row IDs (256 KiB)
    uint64_t * kv_dedup_key        = nullptr; // [131072] wait-free generation-tagged dedup keys (1.0 MiB)
    int32_t *  kv_dedup_uid        = nullptr; // [131072] unique ID per dedup slot (512 KiB)
    uint32_t * kv_uniq_seq_pos     = nullptr; // [65536] packed (seq << 24) | pos (256 KiB)
    int32_t *  kv_uniq_phys        = nullptr; // [65536] resolved physical row ID (256 KiB)
    uint32_t * kv_miss_seq_pos     = nullptr; // [65536] compacted miss (seq << 24) | pos (256 KiB)
    int32_t *  kv_miss_phys        = nullptr; // [65536] target physical row ID for UVA gather (256 KiB)
    uint32_t * kv_step_ctrl        = nullptr; // [8]: [0]=uniq, [1]=miss, [2]=ovf, [3]=gen, [4]=dedup_gen

    sparse_mqa_workspace() = default;
    ~sparse_mqa_workspace() { release(); }
    sparse_mqa_workspace(const sparse_mqa_workspace &) = delete;
    sparse_mqa_workspace & operator=(const sparse_mqa_workspace &) = delete;

    static size_t arena_head_bytes(int32_t max_toks);
    static size_t arena_total_bytes(int32_t max_toks, int32_t max_len, size_t tail_off);
    static size_t host_kv_scratch_bytes(int32_t max_toks);
    bool init(int32_t device, int32_t max_toks, int32_t max_len, std::string & err,
              bool enable_host_kv_scratch = false);
    bool init_aliased(int32_t device, int32_t max_toks, int32_t max_len,
                      uint8_t * arena, size_t arena_cap, size_t tail_off, std::string & err,
                      bool enable_host_kv_scratch = false);
    void release();
};

// Single-card Sparse MQA + DSA Indexer forward pass (writes KV & indexer cache at pos_start..pos_start+T-1,
// produces TP2 partial out_partial [T, 3072] FP32 before all-reduce; leaves ws.idx_scores & ws.topk_idx inspectable).
// Optional d_graph_ctrl (unified 32-int control block, 8 ints per user u in {0, 1}:
// [u*8+0]=pos_start, [u*8+1]=slot_id) enables zero-recapture CUDA Graph replay across all 8 slots and U=2 pairs!
// When U == 2, W0 is user 0's row count (1..4) and user 1 owns rows [W0..T-1] (1..4); d_graph_ctrl must be non-null.
// When kv_only == true , writes only idx_cache + kv_cache and skips idx_q/score/topk/attn/wo!
bool sparse_mqa_forward_card(int32_t dev, const sparse_mqa_weights_dev & w,
                             const sparse_mqa_cache & cache, const sparse_mqa_workspace & ws,
                             const float * d_x_norm, float * d_out_partial,
                             int32_t T, int32_t seq, int32_t pos_start,
                             void * stream, std::string & err,
                             const int32_t * d_graph_ctrl = nullptr,
                             const qpn_prepped * x_prepped = nullptr,
                             int32_t U = 1, int32_t W0 = 0, bool kv_only = false);

// Dual-card TP2 Sparse MQA + DSA Indexer forward pass (all-reduces d_out0 == d_out1 == full [T, 3072]).
bool sparse_mqa_forward_tp2(const sparse_mqa_weights_dev & w0, const sparse_mqa_weights_dev & w1,
                            const sparse_mqa_cache & cache0, const sparse_mqa_cache & cache1,
                            const sparse_mqa_workspace & ws0, const sparse_mqa_workspace & ws1,
                            fn::xchg::mnfl::tp_p2p & tp, int32_t tp_ch,
                            const float * d_x0, const float * d_x1,
                            float * d_out0, float * d_out1,
                            int32_t T, int32_t seq, int32_t pos_start,
                            void * s0, void * s1, std::string & err,
                            const int32_t * d_graph_ctrl0 = nullptr, const int32_t * d_graph_ctrl1 = nullptr,
                            const qpn_prepped * x_prepped0 = nullptr, const qpn_prepped * x_prepped1 = nullptr,
                            int32_t U = 1, int32_t W0 = 0, bool kv_only = false);

// Multi-slot batched TP2 Sparse MQA decode (M distinct slots, 1 token/slot): reads qkv_proj/wo/idx ONCE across M slots!
bool sparse_mqa_forward_batch_tp2(const sparse_mqa_weights_dev & w0, const sparse_mqa_weights_dev & w1,
                                  const sparse_mqa_cache & cache0, const sparse_mqa_cache & cache1,
                                  const sparse_mqa_workspace & ws0, const sparse_mqa_workspace & ws1,
                                  fn::xchg::mnfl::tp_p2p & tp, int32_t tp_ch,
                                  const float * d_x0, const float * d_x1,
                                  float * d_out0, float * d_out1,
                                  int32_t M, const int32_t * seqs, const int32_t * pos_starts,
                                  void * s0, void * s1, std::string & err,
                                  const qpn_prepped * x_prepped0 = nullptr, const qpn_prepped * x_prepped1 = nullptr);

// Standalone helper for unit-testing Radix/Parallel TopK=2048 + Volta M=8 Split-K Attention on synthetic L >= 4096 caches.
bool sparse_mqa_topk_and_attn_test_launch(int32_t dev, const sparse_mqa_cache & cache,
                                          const sparse_mqa_workspace & ws,
                                          const float * d_q, const float * d_scores,
                                          int32_t T, int32_t seq, int32_t pos_start,
                                          float * d_attn_ctx, void * stream, std::string & err);

// Standalone helper ( Part 5): run either legacy (use_fast=false) or multi-Q + parallel TopK (use_fast=true)
// indexer scoring + TopK-2048 on pre-populated ws.idx_q_fp8, ws.idx_w_eff, and cache.idx_seq(seq) for parity & timing.
bool sparse_mqa_indexer_score_topk_test_launch(int32_t dev, const sparse_mqa_cache & cache,
                                               const sparse_mqa_workspace & ws,
                                               int32_t T, int32_t seq, int32_t pos_start,
                                               bool use_fast, void * stream, std::string & err);

// Standalone helper (F1b): compare 32-query Volta TC indexer (use_tc32=true) against 8-query scalar
// idx_score_fp8_multiq_kernel (use_tc32=false) across 1 <= T <= 32 on pre-populated ws.idx_q_fp8/idx_w_eff/cache.
bool sparse_mqa_indexer_tc32_parity_test_launch(int32_t dev, const sparse_mqa_cache & cache,
                                                const sparse_mqa_workspace & ws,
                                                int32_t T, int32_t seq, int32_t pos_start,
                                                bool use_tc32, void * stream, std::string & err);

// Standalone parity helper : tests Q-tiled dense causal (use_sparse_online=false) and
// single-grid online-softmax sparse TopK (use_sparse_online=true) prefill kernels against reference Split-K+Merge.
bool sparse_mqa_prefill_parity_test_launch(int32_t dev, const sparse_mqa_cache & cache,
                                           const sparse_mqa_workspace & ws,
                                           const float * d_q, const int32_t * d_topk_idx,
                                           int32_t T, int32_t seq, int32_t pos_start,
                                           bool use_prefill_fast, bool use_sparse_online,
                                           float * d_attn_ctx, void * stream, std::string & err);

// Standalone parity + timing helper ( Part 4): tests BlockUnion FP8 Sparse MQA decode attention
// (use_union=true) against single-query mqa_split_tc_kernel (use_union=false) for W in {2, 4} (U = T / W).
bool sparse_mqa_block_union_test_launch(int32_t dev, const sparse_mqa_cache & cache,
                                        const sparse_mqa_workspace & ws,
                                        const float * d_q, const int32_t * d_topk_idx,
                                        int32_t T, int32_t U, int32_t seq,
                                        bool use_union, float * d_attn_ctx,
                                        void * stream, std::string & err);

// Standalone GPU parity & eviction-stress helper: runs host-KV write/lookup/gather/attention directly
// for synthetic or high-offset (up to 524,288) sequences and compares bitwise against resident VRAM cache.
bool sparse_mqa_host_kv_parity_suite(int32_t dev0, int32_t dev1, std::string & err);

} // namespace fn::mnfl::kernels
