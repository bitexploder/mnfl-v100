#pragma once

// MNFL multi-slot (1..8) KV/Indexer + 4-slot GDP ring state pool + slot token/prefix book.
// Pure C++17 (ZERO <cuda_*.h> includes).

#include "fn/mnfl/config.h"
#include "fn/mnfl/kernels/gdp.h"
#include "fn/mnfl/kernels/sparse_mqa.h"
#include "fn/mnfl/loader/weights.h"

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace fn::mnfl::runtime {

inline constexpr int32_t max_slots           = 8;
inline constexpr int32_t max_gdp_checkpoints = 6;
inline constexpr int32_t kAnchorPos0         = 4096;
inline constexpr int32_t kAnchorPos1         = 7680;

inline bool is_checkpoint_anchor_pos(int32_t pos) {
    return pos == kAnchorPos0 || pos == kAnchorPos1;
}

struct gdp_checkpoint {
    bool                                valid           = false;
    bool                                is_anchor       = false;
    int32_t                             pos             = 0;
    int32_t                             active_gdp_slot = 0;
    uint64_t                            seq             = 0;
    std::vector<int32_t>                tokens;      // exact prefix [0..pos) on front box
    std::array<std::vector<float>, 2>   ssm_host;    // per card: [n_gdp * ssm_slot_elems]
    std::array<std::vector<float>, 2>   conv_host;   // per card: [n_gdp * conv_slot_elems]
    bool                                has_mtp_h       = false; // 12 KiB target_h[pos-1] on Back/Standalone
    std::array<float, dim>              mtp_h_last{};
};

// Part 5: Explicit anchor-protected ring eviction for the 6-entry per-slot GDP checkpoint ring.
// Never evicts entries with is_anchor == true (4,096 & 7,680) while any non-anchor entry exists.
int32_t pick_checkpoint_eviction_slot(const std::array<gdp_checkpoint, max_gdp_checkpoints> & ring,
                                      int32_t new_pos, bool new_is_anchor = false);

struct slot_meta {
    std::vector<int32_t> tokens;                // committed prompt + generated tokens held in KV/GDP
    int32_t              pending_token   = -1;  // prefill-sampled first token awaiting Step-1 emit (-1: none)
    int32_t              unfed_token     = -1;  // last emitted token awaiting next step feed into GPU (-1: none)
    int32_t              active_gdp_slot = 0;   // active slot in [0..3] verify ring
    int32_t              pos_offset      = 0;
    bool                 busy            = false;
    // Native Depth-3 MTP per-slot tracking (standalone TP2 & split PP2 x TP2):
    bool                 mtp_has_h           = false; // d_mtp_h[slot] holds saved target h for next MTP step
    bool                 mtp_cache_valid     = true;  // false after batched joint decode skips mtp_cache until slot reset
    bool                 mtp_rewrite_prev_kv = false; // true after checkpoint restore: rewrite mtp_cache[pos-1] on next chunk
    int32_t              mtp_n_catchup       = 0;     // 0..3 accepted drafts from prev round awaiting mtp_cache catchup
    int32_t              mtp_catchup_toks[4] = {};    // accepted draft tokens paired with d_mtp_h[0..mtp_n_catchup-1]
    int32_t              n_draft             = 0;     // 0..3 eager-on-Back drafts held on Front for next verify round
    int32_t              draft_toks[3]       = {-1, -1, -1};
};

struct pool_vram_estimate {
    uint64_t kv_bytes_per_card  = 0;
    uint64_t idx_bytes_per_card = 0;
    uint64_t gdp_bytes_per_card = 0;
    uint64_t host_kv_bytes      = 0; // single-copy pinned host RAM across all * layers (0 when resident)
    uint64_t total_bytes_per_card() const { return kv_bytes_per_card + idx_bytes_per_card + gdp_bytes_per_card; }
};

pool_vram_estimate estimate_pool_vram(bool is_back, int32_t pp_split, int32_t n_slots, int32_t ctx_per_slot, bool fp8_kv);
pool_vram_estimate estimate_pool_vram(stage_role role, int32_t pp_split, int32_t n_slots, int32_t ctx_per_slot, bool fp8_kv,
                                      bool kv_host = false, int32_t kv_cache_num_sets = 0);

// Pure host slot prefix/truncate state book (unit-testable without GPUs).
struct slot_book {
    int32_t                n_slots      = 0;
    int32_t                ctx_per_slot = 0;
    std::vector<slot_meta> slots;

    void    init(int32_t num_slots, int32_t ctx);
    int32_t held(int32_t slot) const;
    int32_t common_prefix(int32_t slot, const int32_t * toks, int32_t n) const;
    // Note: because GDP recurrent states cannot roll back arbitrarily without checkpoints,
    // truncate(slot, n_keep) preserves state when n_keep == held(slot), and resets to 0 when n_keep < held(slot).
    // Returns true if GPU state reset is required.
    bool    truncate(int32_t slot, int32_t n_keep);
    void    reset(int32_t slot);
    void    append(int32_t slot, const int32_t * toks, int32_t n);
};

// GPU state pool for one 2-GPU box (Front or Back stage).
struct state_pool {
    stage_role role         = stage_role::back;
    int32_t    pp_split     = default_pp_split;
    int32_t    block_begin  = 0;
    int32_t    block_end    = 0;
    int32_t    n_slots           = 1;
    int32_t    ctx_per_slot      = 8192;
    bool       fp8_kv            = true;
    bool       kv_host           = false;
    int32_t    kv_cache_num_sets = 0;
    int32_t    devs[2]           = {0, 1};

    // Map local block index (b - block_begin) -> dense index in gdp_pools or mqa_caches (-1 if unused).
    std::vector<int32_t> block_to_gdp;
    std::vector<int32_t> block_to_mqa;

    // Single-copy pinned host KV backing buffers owned by state_pool (1 per * layer).
    std::vector<void *> host_kv_trunk;
    void *              host_kv_mtp = nullptr;

    // Per-card pools (unique_ptr because pools are non-copyable/non-movable).
    std::array<std::vector<std::unique_ptr<kernels::gdp_state_pool>>, 2>   gdp_pools;
    std::array<std::vector<std::unique_ptr<kernels::sparse_mqa_cache>>, 2> mqa_caches;
    std::array<std::unique_ptr<kernels::sparse_mqa_cache>, 2>              mtp_cache; // back box only

    slot_book          book;
    pool_vram_estimate vram{};

    // Per-slot 4-entry host-RAM GDP checkpoint ring (Trap B: survives Mistral v15 [THINK] stripping).
    std::vector<std::array<gdp_checkpoint, max_gdp_checkpoints>> checkpoints;
    uint64_t ckpt_seq    = 1;
    uint64_t ckpt_saves  = 0;
    uint64_t ckpt_hits   = 0;
    uint64_t ckpt_misses = 0;

    state_pool() = default;
    ~state_pool() { release(); }
    state_pool(const state_pool &) = delete;
    state_pool & operator=(const state_pool &) = delete;

    bool init(stage_role stage, int32_t split, int32_t dev0, int32_t dev1,
              int32_t num_slots, int32_t ctx, bool use_fp8_kv, std::string & err,
              bool use_kv_host = false, int32_t kv_cache_sets = 0);
    void release();

    // Aggregate host-KV hot-row cache stats across all * layers on card 0.
    bool read_kv_cache_stats(kernels::kv_cache_stats & out, std::string & err) const;

    // Reset all GPU GDP states for a sequence slot (zeroes all 4 verify ring slots + resets host book + checkpoints).
    bool reset_slot_gpu(int32_t slot, void * s0, void * s1, std::string & err);

    // Snapshot active GDP (ssm_state, conv_state) and optional 12 KiB d_mtp_h[slot, 0] for `slot` at exact pos.
    bool save_checkpoint_gpu(int32_t slot, int32_t pos, void * s0, void * s1, std::string & err,
                             const float * d_mtp_h_c0 = nullptr, bool is_anchor = false,
                             const std::vector<int32_t> * exact_tokens = nullptr);

    // Return highest valid checkpoint pos <= target_pos (0 if none matches).
    int32_t best_checkpoint_pos(int32_t slot, int32_t target_pos) const;

    // Restore GDP (ssm_state, conv_state) and optional 12 KiB d_mtp_h[slot, 0] from checkpoint at `exact_pos`.
    bool restore_checkpoint_gpu(int32_t slot, int32_t exact_pos, void * s0, void * s1, std::string & err,
                                float * d_mtp_h_c0 = nullptr, float * d_mtp_h_c1 = nullptr);
};

} // namespace fn::mnfl::runtime
