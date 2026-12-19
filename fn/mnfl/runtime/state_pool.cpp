#include "fn/mnfl/runtime/state_pool.h"

#include "fn/mnfl/loader/quant_gpu.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fstream>

namespace fn::mnfl::runtime {

namespace {

bool read_proc_mem_available_bytes(uint64_t & out_bytes) {
    std::ifstream f("/proc/meminfo");
    if (!f) return false;
    std::string line;
    while (std::getline(f, line)) {
        if (line.rfind("MemAvailable:", 0) == 0) {
            unsigned long long kb = 0;
            if (std::sscanf(line.c_str() + 13, "%llu", &kb) == 1) {
                out_bytes = static_cast<uint64_t>(kb) * 1024ULL;
                return true;
            }
        }
    }
    return false;
}

} // namespace

pool_vram_estimate estimate_pool_vram(stage_role role, int32_t pp_split, int32_t n_slots, int32_t ctx_per_slot,
                                      bool fp8_kv, bool kv_host, int32_t kv_cache_num_sets) {
    pool_vram_estimate e{};
    const int32_t lo = (role == stage_role::back) ? pp_split : 0;
    const int32_t hi = (role == stage_role::front) ? pp_split : n_blocks;
    int32_t n_gdp = 0, n_mqa = 0;
    for (int32_t i = lo; i < hi; ++i) {
        if (nano_layout.blocks[static_cast<size_t>(i)].mixer == mixer_kind::gdp) ++n_gdp;
        else ++n_mqa;
    }
    const uint64_t total_cells = static_cast<uint64_t>(n_slots) * static_cast<uint64_t>(ctx_per_slot);
    const int32_t  n_mtp       = (role == stage_role::back || role == stage_role::standalone) ? 1 : 0;

    if (kv_host) {
        // All (n_mqa + n_mtp) * layers share uniform 528 B/row fp8_ds_mla in single-copy pinned host RAM,
        // while VRAM holds idx_buf (132 B/row) + 8-way set-associative hot-row cache per * layer.
        const uint64_t n_kv_layers = static_cast<uint64_t>(n_mqa + n_mtp);
        e.kv_bytes_per_card        = n_kv_layers * kernels::sparse_mqa_cache::hot_cache_vram_bytes(kv_cache_num_sets);
        e.idx_bytes_per_card       = n_kv_layers * total_cells * static_cast<uint64_t>(fp8_idx_row_bytes);
        e.host_kv_bytes            = n_kv_layers * total_cells * static_cast<uint64_t>(fp8_kv_row_bytes);
    } else {
        const uint64_t kv_row = fp8_kv ? static_cast<uint64_t>(fp8_kv_row_bytes) : 1024ULL;
        e.kv_bytes_per_card   = static_cast<uint64_t>(n_mqa) * total_cells * kv_row;
        e.idx_bytes_per_card  = static_cast<uint64_t>(n_mqa) * total_cells * static_cast<uint64_t>(fp8_idx_row_bytes);
        if (n_mtp > 0) {
            // Back / Standalone resident mode: MTP Sparse MQA layer stays FP16 1024B KV + 132B fp8_indexer.
            e.kv_bytes_per_card  += total_cells * 1024ULL;
            e.idx_bytes_per_card += total_cells * static_cast<uint64_t>(fp8_idx_row_bytes);
        }
    }
    const uint64_t gdp_per_seq_layer =
        static_cast<uint64_t>(kernels::gdp_verify_slots) *
        static_cast<uint64_t>(kernels::gdp_state_pool::ssm_slot_elems + kernels::gdp_state_pool::conv_slot_elems) * 4ULL;
    e.gdp_bytes_per_card = static_cast<uint64_t>(n_gdp) * static_cast<uint64_t>(n_slots) * gdp_per_seq_layer;
    return e;
}

pool_vram_estimate estimate_pool_vram(bool is_back, int32_t pp_split, int32_t n_slots, int32_t ctx_per_slot, bool fp8_kv) {
    return estimate_pool_vram(is_back ? stage_role::back : stage_role::front, pp_split, n_slots, ctx_per_slot, fp8_kv);
}

void slot_book::init(int32_t num_slots, int32_t ctx) {
    n_slots      = num_slots;
    ctx_per_slot = ctx;
    slots.assign(static_cast<size_t>(num_slots), slot_meta{});
}

int32_t slot_book::held(int32_t slot) const {
    if (slot < 0 || slot >= n_slots) return 0;
    return static_cast<int32_t>(slots[static_cast<size_t>(slot)].tokens.size());
}

int32_t slot_book::common_prefix(int32_t slot, const int32_t * toks, int32_t n) const {
    if (slot < 0 || slot >= n_slots || !toks || n <= 0) return 0;
    const auto & cur = slots[static_cast<size_t>(slot)].tokens;
    const int32_t lim = std::min(static_cast<int32_t>(cur.size()), n);
    int32_t k = 0;
    while (k < lim && cur[static_cast<size_t>(k)] == toks[k]) ++k;
    return k;
}

bool slot_book::truncate(int32_t slot, int32_t n_keep) {
    if (slot < 0 || slot >= n_slots) return false;
    auto & s = slots[static_cast<size_t>(slot)];
    if (n_keep >= static_cast<int32_t>(s.tokens.size())) {
        return false; // pure keep — state intact
    }
    // GDP linear-attention state has no arbitrary mid-sequence rewind without checkpoints -> clean reset.
    reset(slot);
    return true;
}

void slot_book::reset(int32_t slot) {
    if (slot < 0 || slot >= n_slots) return;
    auto & s = slots[static_cast<size_t>(slot)];
    s.tokens.clear();
    s.pending_token       = -1;
    s.unfed_token         = -1;
    s.active_gdp_slot     = 0;
    s.pos_offset          = 0;
    s.mtp_has_h           = false;
    s.mtp_cache_valid     = true;
    s.mtp_rewrite_prev_kv = false;
    s.mtp_n_catchup       = 0;
    s.n_draft             = 0;
    s.draft_toks[0]       = -1;
    s.draft_toks[1]       = -1;
    s.draft_toks[2]       = -1;
}

void slot_book::append(int32_t slot, const int32_t * toks, int32_t n) {
    if (slot < 0 || slot >= n_slots || !toks || n <= 0) return;
    auto & v = slots[static_cast<size_t>(slot)].tokens;
    v.insert(v.end(), toks, toks + n);
}

bool state_pool::init(stage_role stage, int32_t split, int32_t dev0, int32_t dev1,
                      int32_t num_slots, int32_t ctx, bool use_fp8_kv, std::string & err,
                      bool use_kv_host, int32_t kv_cache_sets) {
    release();
    if (num_slots <= 0 || num_slots > max_slots || ctx <= 0 || split <= 0 || split >= n_blocks) {
        err = "state_pool::init: invalid slots/ctx/split";
        return false;
    }
    if (use_kv_host) {
        if (stage != stage_role::standalone) {
            err = "state_pool::init: --mnfl-kv-host is only supported in standalone TP2 mode";
            return false;
        }
        if (!use_fp8_kv) {
            err = "state_pool::init: --mnfl-kv-host requires fp8_ds_mla KV format";
            return false;
        }
        if (kv_cache_sets < 64) {
            err = "state_pool::init: kv_cache_sets must be >= 64";
            return false;
        }
    }
    role              = stage;
    pp_split          = split;
    block_begin       = (stage == stage_role::back) ? split : 0;
    block_end         = (stage == stage_role::front) ? split : n_blocks;
    n_slots           = num_slots;
    ctx_per_slot      = ctx;
    fp8_kv            = use_fp8_kv;
    kv_host           = use_kv_host;
    kv_cache_num_sets = use_kv_host ? kv_cache_sets : 0;
    devs[0]           = dev0;
    devs[1]           = dev1;

    const int32_t n_local = block_end - block_begin;
    block_to_gdp.assign(static_cast<size_t>(n_local), -1);
    block_to_mqa.assign(static_cast<size_t>(n_local), -1);

    int32_t n_gdp = 0, n_mqa = 0;
    for (int32_t i = 0; i < n_local; ++i) {
        if (nano_layout.blocks[static_cast<size_t>(block_begin + i)].mixer == mixer_kind::gdp) {
            block_to_gdp[static_cast<size_t>(i)] = n_gdp++;
        } else {
            block_to_mqa[static_cast<size_t>(i)] = n_mqa++;
        }
    }

    if (use_kv_host) {
        // Single-copy pinned host KV allocation (1 buffer per * layer), guarded by /proc/meminfo MemAvailable.
        const size_t layer_host_bytes =
            static_cast<size_t>(n_slots) * static_cast<size_t>(ctx_per_slot) * static_cast<size_t>(fp8_kv_row_bytes);
        const uint64_t total_host_bytes = static_cast<uint64_t>(n_mqa + 1) * static_cast<uint64_t>(layer_host_bytes);
        if (total_host_bytes >= (256ULL << 20)) {
            uint64_t mem_avail = 0;
            constexpr uint64_t kHostMargin = 4ULL << 30;
            if (read_proc_mem_available_bytes(mem_avail) && mem_avail < total_host_bytes + kHostMargin) {
                char buf[256];
                std::snprintf(buf, sizeof(buf),
                              "MNFL host RAM guard: need %.2f GiB pinned host KV + 4.00 GiB safety margin, "
                              "but /proc/meminfo MemAvailable is %.2f GiB",
                              static_cast<double>(total_host_bytes) / (1024.0 * 1024.0 * 1024.0),
                              static_cast<double>(mem_avail) / (1024.0 * 1024.0 * 1024.0));
                err = buf;
                release();
                return false;
            }
        }
        host_kv_trunk.assign(static_cast<size_t>(n_mqa), nullptr);
        for (int32_t m = 0; m < n_mqa; ++m) {
            if (!kernels::host_kv_alloc_pinned(layer_host_bytes, &host_kv_trunk[static_cast<size_t>(m)], err)) {
                release();
                return false;
            }
        }
        if (!kernels::host_kv_alloc_pinned(layer_host_bytes, &host_kv_mtp, err)) {
            release();
            return false;
        }
    }

    for (int32_t c = 0; c < 2; ++c) {
        gdp_pools[static_cast<size_t>(c)].reserve(static_cast<size_t>(n_gdp));
        for (int32_t g = 0; g < n_gdp; ++g) {
            auto p = std::make_unique<kernels::gdp_state_pool>();
            if (!p->init(devs[c], n_slots, err)) { release(); return false; }
            gdp_pools[static_cast<size_t>(c)].push_back(std::move(p));
        }
        mqa_caches[static_cast<size_t>(c)].reserve(static_cast<size_t>(n_mqa));
        for (int32_t m = 0; m < n_mqa; ++m) {
            auto p = std::make_unique<kernels::sparse_mqa_cache>();
            if (use_kv_host) {
                if (!p->init_host_kv(devs[c], n_slots, ctx_per_slot, kv_cache_sets,
                                     host_kv_trunk[static_cast<size_t>(m)], /*writer=*/(c == 0), err)) {
                    release();
                    return false;
                }
            } else {
                if (!p->init(devs[c], n_slots, ctx_per_slot, fp8_kv, err)) { release(); return false; }
            }
            mqa_caches[static_cast<size_t>(c)].push_back(std::move(p));
        }
        if (stage == stage_role::back || stage == stage_role::standalone) {
            auto mp = std::make_unique<kernels::sparse_mqa_cache>();
            if (use_kv_host) {
                // Uniform 528 B/row fp8_ds_mla for MTP cache under --mnfl-kv-host.
                if (!mp->init_host_kv(devs[c], n_slots, ctx_per_slot, kv_cache_sets,
                                      host_kv_mtp, /*writer=*/(c == 0), err)) {
                    release();
                    return false;
                }
            } else {
                if (!mp->init(devs[c], n_slots, ctx_per_slot, /*use_fp8_kv=*/false, err)) { release(); return false; }
            }
            mtp_cache[static_cast<size_t>(c)] = std::move(mp);
        }
    }

    book.init(n_slots, ctx_per_slot);
    checkpoints.assign(static_cast<size_t>(n_slots), {});
    ckpt_seq    = 1;
    ckpt_saves  = 0;
    ckpt_hits   = 0;
    ckpt_misses = 0;
    vram = estimate_pool_vram(stage, pp_split, n_slots, ctx_per_slot, fp8_kv, use_kv_host, kv_cache_sets);
    return true;
}

void state_pool::release() {
    for (int32_t c = 0; c < 2; ++c) {
        gdp_pools[static_cast<size_t>(c)].clear();
        mqa_caches[static_cast<size_t>(c)].clear();
        mtp_cache[static_cast<size_t>(c)].reset();
    }
    for (void * p : host_kv_trunk) {
        kernels::host_kv_free_pinned(p);
    }
    host_kv_trunk.clear();
    kernels::host_kv_free_pinned(host_kv_mtp);
    host_kv_mtp       = nullptr;
    kv_host           = false;
    kv_cache_num_sets = 0;
    block_to_gdp.clear();
    block_to_mqa.clear();
    checkpoints.clear();
}

bool state_pool::read_kv_cache_stats(kernels::kv_cache_stats & out, std::string & err) const {
    out = kernels::kv_cache_stats{};
    if (!kv_host) return true;
    for (const auto & mc : mqa_caches[0]) {
        kernels::kv_cache_stats s{};
        if (!mc->read_stats(s, err)) return false;
        out.lookups   += s.lookups;
        out.hits      += s.hits;
        out.misses    += s.misses;
        out.overflows += s.overflows;
    }
    if (mtp_cache[0]) {
        kernels::kv_cache_stats s{};
        if (!mtp_cache[0]->read_stats(s, err)) return false;
        out.lookups   += s.lookups;
        out.hits      += s.hits;
        out.misses    += s.misses;
        out.overflows += s.overflows;
    }
    return true;
}

bool state_pool::reset_slot_gpu(int32_t slot, void * s0, void * s1, std::string & err) {
    if (slot < 0 || slot >= n_slots) {
        err = "state_pool::reset_slot_gpu: slot out of range";
        return false;
    }
    void * ss[2] = {s0, s1};
    for (int32_t c = 0; c < 2; ++c) {
        for (auto & gp : gdp_pools[static_cast<size_t>(c)]) {
            if (!gp->reset_seq(slot, ss[c], err)) return false;
        }
        if (kv_host) {
            for (auto & mc : mqa_caches[static_cast<size_t>(c)]) {
                if (!mc->reset_slot_cache(slot, ss[c], err)) return false;
            }
            if (mtp_cache[static_cast<size_t>(c)]) {
                if (!mtp_cache[static_cast<size_t>(c)]->reset_slot_cache(slot, ss[c], err)) return false;
            }
        }
    }
    if (static_cast<size_t>(slot) < checkpoints.size()) {
        for (auto & cp : checkpoints[static_cast<size_t>(slot)]) {
            cp.valid     = false;
            cp.is_anchor = false;
            cp.pos       = 0;
            cp.has_mtp_h = false;
            cp.tokens.clear();
        }
    }
    book.reset(slot);
    return true;
}

int32_t pick_checkpoint_eviction_slot(const std::array<gdp_checkpoint, max_gdp_checkpoints> & ring,
                                      int32_t new_pos, bool new_is_anchor) {
    (void) new_is_anchor;
    // 1. Reuse existing entry with identical pos.
    for (int32_t i = 0; i < max_gdp_checkpoints; ++i) {
        if (ring[static_cast<size_t>(i)].valid && ring[static_cast<size_t>(i)].pos == new_pos) {
            return i;
        }
    }
    // 2. Use first free entry.
    for (int32_t i = 0; i < max_gdp_checkpoints; ++i) {
        if (!ring[static_cast<size_t>(i)].valid) {
            return i;
        }
    }
    // 3. Full 6-entry ring: never evict an explicit anchor (is_anchor == true, e.g. 4,096 / 7,680)
    // while any non-anchor entry exists! Evict oldest (smallest seq) non-anchor entry.
    int32_t pick_non_anchor = -1;
    int32_t pick_any        = -1;
    for (int32_t i = 0; i < max_gdp_checkpoints; ++i) {
        const auto & cp = ring[static_cast<size_t>(i)];
        if (pick_any < 0 || cp.seq < ring[static_cast<size_t>(pick_any)].seq) {
            pick_any = i;
        }
        if (!cp.is_anchor) {
            if (pick_non_anchor < 0 || cp.seq < ring[static_cast<size_t>(pick_non_anchor)].seq) {
                pick_non_anchor = i;
            }
        }
    }
    if (pick_non_anchor >= 0) return pick_non_anchor;
    return (pick_any >= 0) ? pick_any : 0;
}

bool state_pool::save_checkpoint_gpu(int32_t slot, int32_t pos, void * s0, void * s1, std::string & err,
                                     const float * d_mtp_h_c0, bool is_anchor,
                                     const std::vector<int32_t> * exact_tokens) {
    if (slot < 0 || slot >= n_slots || pos <= 0) {
        err = "state_pool::save_checkpoint_gpu: invalid slot or pos";
        return false;
    }
    const bool eff_anchor = is_anchor || is_checkpoint_anchor_pos(pos);
    auto &     ring       = checkpoints[static_cast<size_t>(slot)];
    const int32_t pick    = pick_checkpoint_eviction_slot(ring, pos, eff_anchor);

    auto & cp           = ring[static_cast<size_t>(pick)];
    const bool same_pos = (cp.valid && cp.pos == pos);
    const int32_t gslot = book.slots[static_cast<size_t>(slot)].active_gdp_slot;
    const size_t  n_gdp = gdp_pools[0].size();
    const size_t  ssm_n = static_cast<size_t>(kernels::gdp_state_pool::ssm_slot_elems);
    const size_t  cnv_n = static_cast<size_t>(kernels::gdp_state_pool::conv_slot_elems);

    void * ss[2] = {s0, s1};
    for (int32_t c = 0; c < 2; ++c) {
        cp.ssm_host[static_cast<size_t>(c)].resize(n_gdp * ssm_n);
        cp.conv_host[static_cast<size_t>(c)].resize(n_gdp * cnv_n);
        for (size_t g = 0; g < n_gdp; ++g) {
            const auto & gp = *gdp_pools[static_cast<size_t>(c)][g];
            if (!gpu_d2h_async(devs[c], cp.ssm_host[static_cast<size_t>(c)].data() + g * ssm_n,
                               gp.ssm_ptr(slot, gslot), ssm_n * sizeof(float), ss[c], err) ||
                !gpu_d2h_async(devs[c], cp.conv_host[static_cast<size_t>(c)].data() + g * cnv_n,
                               gp.conv_ptr(slot, gslot), cnv_n * sizeof(float), ss[c], err)) {
                return false;
            }
        }
    }
    if (d_mtp_h_c0 != nullptr) {
        if (!gpu_d2h_async(devs[0], cp.mtp_h_last.data(), d_mtp_h_c0,
                           static_cast<size_t>(dim) * sizeof(float), ss[0], err)) {
            return false;
        }
    }
    for (int32_t c = 0; c < 2; ++c) {
        if (!gpu_stream_sync(devs[c], ss[c], err)) return false;
    }

    cp.valid           = true;
    cp.is_anchor       = same_pos ? (cp.is_anchor || eff_anchor) : eff_anchor;
    cp.pos             = pos;
    cp.active_gdp_slot = gslot;
    cp.seq             = ckpt_seq++;
    cp.has_mtp_h       = (d_mtp_h_c0 != nullptr);
    if (exact_tokens != nullptr && static_cast<int32_t>(exact_tokens->size()) == pos) {
        cp.tokens = *exact_tokens;
    } else if (static_cast<int32_t>(book.slots[static_cast<size_t>(slot)].tokens.size()) == pos) {
        cp.tokens = book.slots[static_cast<size_t>(slot)].tokens;
    } else {
        cp.tokens.clear();
    }
    ++ckpt_saves;
    return true;
}

int32_t state_pool::best_checkpoint_pos(int32_t slot, int32_t target_pos) const {
    if (slot < 0 || slot >= n_slots || target_pos <= 0 || static_cast<size_t>(slot) >= checkpoints.size()) {
        return 0;
    }
    const auto & cur  = book.slots[static_cast<size_t>(slot)].tokens;
    const auto & ring = checkpoints[static_cast<size_t>(slot)];
    int32_t best = 0;
    for (const auto & cp : ring) {
        if (!cp.valid || cp.pos <= 0 || cp.pos > target_pos || cp.pos <= best) {
            continue;
        }
        if (!cp.tokens.empty()) {
            if (static_cast<int32_t>(cur.size()) < cp.pos ||
                !std::equal(cp.tokens.begin(), cp.tokens.end(), cur.begin())) {
                continue;
            }
        }
        best = cp.pos;
    }
    return best;
}

bool state_pool::restore_checkpoint_gpu(int32_t slot, int32_t exact_pos, void * s0, void * s1, std::string & err,
                                        float * d_mtp_h_c0, float * d_mtp_h_c1) {
    if (slot < 0 || slot >= n_slots || exact_pos <= 0 || static_cast<size_t>(slot) >= checkpoints.size()) {
        err = "state_pool::restore_checkpoint_gpu: invalid slot or pos";
        return false;
    }
    auto & ring = checkpoints[static_cast<size_t>(slot)];
    int32_t pick = -1;
    for (int32_t i = 0; i < max_gdp_checkpoints; ++i) {
        if (ring[static_cast<size_t>(i)].valid && ring[static_cast<size_t>(i)].pos == exact_pos) {
            pick = i;
            break;
        }
    }
    if (pick < 0) {
        ++ckpt_misses;
        err = "state_pool::restore_checkpoint_gpu: no checkpoint at pos " + std::to_string(exact_pos);
        return false;
    }

    auto & cp = ring[static_cast<size_t>(pick)];
    const int32_t gslot = cp.active_gdp_slot;
    const size_t  n_gdp = gdp_pools[0].size();
    const size_t  ssm_n = static_cast<size_t>(kernels::gdp_state_pool::ssm_slot_elems);
    const size_t  cnv_n = static_cast<size_t>(kernels::gdp_state_pool::conv_slot_elems);

    void *  ss[2]       = {s0, s1};
    float * d_mtp_hs[2] = {d_mtp_h_c0, d_mtp_h_c1};
    for (int32_t c = 0; c < 2; ++c) {
        for (size_t g = 0; g < n_gdp; ++g) {
            const auto & gp = *gdp_pools[static_cast<size_t>(c)][g];
            if (!gpu_h2d_async(devs[c], gp.ssm_ptr(slot, gslot),
                               cp.ssm_host[static_cast<size_t>(c)].data() + g * ssm_n,
                               ssm_n * sizeof(float), ss[c], err) ||
                !gpu_h2d_async(devs[c], gp.conv_ptr(slot, gslot),
                               cp.conv_host[static_cast<size_t>(c)].data() + g * cnv_n,
                               cnv_n * sizeof(float), ss[c], err)) {
                return false;
            }
        }
        if (cp.has_mtp_h && d_mtp_hs[c] != nullptr) {
            if (!gpu_h2d_async(devs[c], d_mtp_hs[c], cp.mtp_h_last.data(),
                               static_cast<size_t>(dim) * sizeof(float), ss[c], err)) {
                return false;
            }
        }
        if (kv_host) {
            // R4a: Invalidate hot-row cache tags for (slot, pos >= exact_pos) while keeping [0..exact_pos) warm!
            for (auto & mc : mqa_caches[static_cast<size_t>(c)]) {
                if (!mc->invalidate_slot_from(slot, exact_pos, ss[c], err)) return false;
            }
            if (mtp_cache[static_cast<size_t>(c)]) {
                if (!mtp_cache[static_cast<size_t>(c)]->invalidate_slot_from(slot, exact_pos, ss[c], err)) return false;
            }
        }
    }
    for (int32_t c = 0; c < 2; ++c) {
        if (!gpu_stream_sync(devs[c], ss[c], err)) return false;
    }

    // Invalidate any checkpoint strictly deeper than exact_pos because MQA KV pages >= exact_pos will be overwritten.
    for (int32_t i = 0; i < max_gdp_checkpoints; ++i) {
        if (ring[static_cast<size_t>(i)].valid && ring[static_cast<size_t>(i)].pos > exact_pos) {
            ring[static_cast<size_t>(i)].valid     = false;
            ring[static_cast<size_t>(i)].is_anchor = false;
            ring[static_cast<size_t>(i)].pos       = 0;
            ring[static_cast<size_t>(i)].has_mtp_h = false;
            ring[static_cast<size_t>(i)].tokens.clear();
        }
    }
    cp.seq = ckpt_seq++;

    auto & sm = book.slots[static_cast<size_t>(slot)];
    if (static_cast<int32_t>(sm.tokens.size()) > exact_pos) {
        sm.tokens.resize(static_cast<size_t>(exact_pos));
    }
    sm.pending_token       = -1;
    sm.unfed_token         = -1;
    sm.active_gdp_slot     = gslot;
    sm.mtp_has_h           = cp.has_mtp_h;
    sm.mtp_cache_valid     = true;
    sm.mtp_rewrite_prev_kv = (exact_pos > 0 && cp.has_mtp_h);
    sm.mtp_n_catchup       = 0;
    sm.n_draft             = 0;
    sm.draft_toks[0]       = -1;
    sm.draft_toks[1]       = -1;
    sm.draft_toks[2]       = -1;
    ++ckpt_hits;
    return true;
}

} // namespace fn::mnfl::runtime
