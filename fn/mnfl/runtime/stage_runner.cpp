#include "fn/mnfl/runtime/stage_runner.h"

#include "fn/mnfl/loader/quant_gpu.h"

#include <algorithm>
#include <cstdio>
#include <cstring>

namespace fn::mnfl::runtime {

void stage_runner::card_scratch::release() {
    gdp_ws.release();
    mqa_ws.release();
    moe_ws.release();
    samp_ws.release();
    if (dev >= 0) {
        clear_prefill_scratch(dev);
        auto freep = [&](auto *& p) { if (p) { gpu_free(dev, p); p = nullptr; } };
        freep(d_tok_ids);
        freep(d_streams);
        freep(d_dec_streams);
        freep(d_streams_bnd);
        freep(d_prefill_arena);
        prefill_arena_b = 0;
        freep(d_norm1);
        freep(d_norm2);
        freep(d_mixer_out);
        d_dense_mid = nullptr; // aliased inside d_prefill_arena
        freep(d_routed_out);
        d_shared_out = nullptr; // aliased to d_mixer_out
        freep(d_logits);
        freep(d_mtp_h);
        freep(d_mtp_x0);
        freep(d_mtp_res_mid);
        freep(d_mtp_out);
        freep(d_graph_ctrl);
        d_w16_scratch = nullptr; // aliased inside d_prefill_arena
        freep(d_w_row_scale);
        d_x16_scratch = nullptr; // aliased inside d_prefill_arena
        freep(d_x_row_scale);
        freep(d_moe_w16_scratch);
        freep(d_moe_w_row_scale);
        freep(d_moe_x16_scratch);
        freep(d_moe_x_row_scale);
        freep(d_qpn_norm1_fp16);
        freep(d_qpn_norm1_scale);
        freep(d_qpn_norm2_fp16);
        freep(d_qpn_norm2_scale);
        freep(d_qpn_dense_mid_fp16);
        freep(d_qpn_dense_mid_scale);
        if (ev_moe_fork) { gpu_event_destroy(dev, ev_moe_fork); ev_moe_fork = nullptr; }
        if (ev_moe_join) { gpu_event_destroy(dev, ev_moe_join); ev_moe_join = nullptr; }
        if (main_s) { gpu_stream_destroy(dev, main_s); main_s = nullptr; }
        if (moe_s)  { gpu_stream_destroy(dev, moe_s);  moe_s  = nullptr; }
    }
    dev = -1;
}

bool stage_runner::init(const checkpoint_manifest & m, const stage_config & cfg, std::string & err) {
    release();
    cfg_ = cfg;

    // 0. Fail-fast startup VRAM budget validation (before loading ~26-59 GiB of weights).
    const int32_t devs[2]   = {cfg.dev0, cfg.dev1};
    const size_t  mc        = static_cast<size_t>(cfg.max_chunk);
    const size_t  bnd_bytes = (cfg.role == stage_role::standalone) ? 0ULL : boundary_buffer_capacity(cfg.max_chunk);
    auto up256 = [](size_t n) -> size_t { return (n + 255ULL) & ~255ULL; };
    constexpr int64_t kW16Elems    = static_cast<int64_t>(gdp_local_qkv_gate) * dim; // 9216 * 3072 = 54 MiB
    constexpr int32_t kWRowsCap    = gdp_local_qkv_gate;
    const int64_t     kX16Elems    = static_cast<int64_t>(mc) * dense_local_inter;   // 2048 * 6144 = 24 MiB
    constexpr int64_t kMoeW16Elems = static_cast<int64_t>(dim) * moe_latent;         // 3072 * 768 = 4.5 MiB
    constexpr int32_t kMoeWRowsCap = dim;                                            // 3072
    const int64_t     kMoeX16Elems = static_cast<int64_t>(mc) * dim;                 // 2048 * 3072 = 12 MiB

    const size_t w16_bytes      = up256(static_cast<size_t>(kW16Elems) * sizeof(uint16_t));
    const size_t x16_bytes      = up256(static_cast<size_t>(kX16Elems) * sizeof(uint16_t));
    const size_t dense_mid_b    = up256(mc * dense_local_inter * sizeof(float));
    const size_t shared_mid_b   = up256(mc * moe_local_inter * sizeof(float));
    const size_t gdp_head_b     = kernels::gdp_workspace::arena_head_bytes(cfg.max_chunk);
    const size_t mqa_head_b     = kernels::sparse_mqa_workspace::arena_head_bytes(cfg.max_chunk);
    const size_t scratch_off    = std::max({gdp_head_b, mqa_head_b, dense_mid_b, shared_mid_b});
    const size_t tail_off       = scratch_off + w16_bytes + x16_bytes;
    const size_t gdp_arena_b    = kernels::gdp_workspace::arena_total_bytes(cfg.max_chunk, scratch_off);
    const size_t mqa_arena_b    = kernels::sparse_mqa_workspace::arena_total_bytes(cfg.max_chunk, cfg.ctx_slot, tail_off);
    const size_t arena_bytes    = std::max({tail_off, gdp_arena_b, mqa_arena_b});

    int32_t kv_cache_sets = 0;
    {
        if (cfg.kv_host) {
            if (cfg.role != stage_role::standalone) {
                err = "--mnfl-kv-host is only supported in standalone TP2 mode (cannot combine with --fnfl-split-layer)";
                release();
                return false;
            }
            if (!cfg.fp8_kv) {
                err = "--mnfl-kv-host requires fp8_ds_mla KV format";
                release();
                return false;
            }
            if (cfg.kv_cache_mb >= 0 && cfg.kv_cache_mb < 16) {
                err = "--mnfl-kv-cache-mb must be >= 16 MiB (or -1 for auto-size)";
                release();
                return false;
            }
        }
        const auto wb = (cfg.role == stage_role::standalone)
                                         ? compute_standalone_vram_budget(cfg.q6k_head, cfg.fp16_gdp)
                                         : compute_stage_vram_budget(cfg.role == stage_role::back, cfg.pp_split,
                                                                     cfg.q6k_head, cfg.fp16_gdp);
        const uint64_t p2p_est      = 2ULL * 2ULL * static_cast<uint64_t>(mc) * dim * sizeof(float); // 2 ch x 2 ping-pong
        const uint64_t moe_est      = static_cast<uint64_t>(mc) * moe_top_k * moe_local_inter * 2ULL + (40ULL << 20);
        const uint64_t act_est      = static_cast<uint64_t>(mc) * (wide_dim + 4ULL * dim) * sizeof(float) + bnd_bytes;
        const uint64_t hkv_ws_est   = cfg.kv_host ? kernels::sparse_mqa_workspace::host_kv_scratch_bytes(cfg.max_chunk) : 0ULL;
        const uint64_t scratch_est  = static_cast<uint64_t>(arena_bytes) + p2p_est + moe_est + act_est + hkv_ws_est;
        const uint64_t reserve_b    = 256ULL << 20; // CUDA driver/graph reserve
        auto mib = [](uint64_t b) -> double { return static_cast<double>(b) / (1024.0 * 1024.0); };

        uint64_t min_free  = UINT64_MAX;
        uint64_t tot_bytes = 0;
        for (int32_t c = 0; c < 2; ++c) {
            gpu_mem_stats ms{};
            if (!gpu_mem_info(devs[c], ms, err)) {
                release();
                return false;
            }
            min_free  = std::min(min_free, ms.free_bytes);
            tot_bytes = ms.total_bytes;
        }

        if (cfg.kv_host) {
            // Count local * layers (8 trunk + 1 MTP = 9 on standalone) and size VRAM hot-row cache.
            int32_t n_kv_layers = 1; // MTP
            for (int32_t i = 0; i < n_blocks; ++i) {
                if (nano_layout.blocks[static_cast<size_t>(i)].mixer != mixer_kind::gdp) ++n_kv_layers;
            }
            const pool_vram_estimate pb0 =
                estimate_pool_vram(cfg.role, cfg.pp_split, cfg.n_slots, cfg.ctx_slot, cfg.fp8_kv, true, 0);
            const uint64_t base_bytes = wb.total_bytes() + pb0.idx_bytes_per_card + pb0.gdp_bytes_per_card + scratch_est;
            constexpr uint64_t kBytesPerSet =
                static_cast<uint64_t>(kernels::kv_cache_ways) *
                (static_cast<uint64_t>(fp8_kv_row_bytes) + sizeof(uint64_t) + sizeof(uint32_t));
            uint64_t target_cache_b = 0;
            if (cfg.kv_cache_mb < 0) {
                // Auto-size: min_free already excludes ~280 MiB primary CUDA context; reserving 1,220 MiB
                // leaves >= 1,024 MiB/card net free post-graph (~140 MiB captured graphs + >= 1,080 MiB free).
                constexpr uint64_t kPostGraphReserve = 1220ULL << 20;
                if (min_free <= base_bytes + kPostGraphReserve ||
                    (min_free - base_bytes - kPostGraphReserve) < (64ULL << 20)) {
                    char buf[512];
                    std::snprintf(
                        buf, sizeof(buf),
                        "VRAM budget exceeded (--mnfl-kv-host auto, n_slots=%d, ctx=%d): "
                        "base %.0f MiB (weights %.0f + Idx %.0f + GDP %.0f + scratch %.0f) + 1220 MiB post-graph reserve "
                        "leaves < 64 MiB hot-KV cache (free %.0f / %.0f MiB); pass explicit --mnfl-kv-cache-mb >= 16 if testing",
                        cfg.n_slots, cfg.ctx_slot, mib(base_bytes), mib(wb.total_bytes()),
                        mib(pb0.idx_bytes_per_card), mib(pb0.gdp_bytes_per_card), mib(scratch_est),
                        mib(min_free), mib(tot_bytes));
                    err = buf;
                    release();
                    return false;
                }
                target_cache_b = min_free - base_bytes - kPostGraphReserve;
            } else {
                target_cache_b = static_cast<uint64_t>(cfg.kv_cache_mb) << 20;
            }
            const uint64_t per_layer_b = target_cache_b / static_cast<uint64_t>(n_kv_layers);
            kv_cache_sets = std::max<int32_t>(64, static_cast<int32_t>(per_layer_b / kBytesPerSet));
        }

        const pool_vram_estimate pb =
            estimate_pool_vram(cfg.role, cfg.pp_split, cfg.n_slots, cfg.ctx_slot, cfg.fp8_kv, cfg.kv_host, kv_cache_sets);
        const uint64_t need_bytes = wb.total_bytes() + pb.total_bytes_per_card() + scratch_est + reserve_b;
        for (int32_t c = 0; c < 2; ++c) {
            gpu_mem_stats ms{};
            if (!gpu_mem_info(devs[c], ms, err)) {
                release();
                return false;
            }
            if (need_bytes > ms.free_bytes) {
                char buf[512];
                std::snprintf(
                    buf, sizeof(buf),
                    "MNFL VRAM budget exceeded on GPU %d (n_slots=%d, ctx_per_slot=%d, fp8_kv=%d, kv_host=%d): "
                    "need %.0f MiB (weights %.0f + pool %.0f [KV %.0f, Idx %.0f, GDP %.0f] + arena/scratch %.0f + reserve 256) "
                    "> free %.0f MiB / %.0f MiB total",
                    devs[c], cfg.n_slots, cfg.ctx_slot, cfg.fp8_kv ? 1 : 0, cfg.kv_host ? 1 : 0,
                    mib(need_bytes), mib(wb.total_bytes()), mib(pb.total_bytes_per_card()),
                    mib(pb.kv_bytes_per_card), mib(pb.idx_bytes_per_card), mib(pb.gdp_bytes_per_card),
                    mib(scratch_est), mib(ms.free_bytes), mib(ms.total_bytes));
                err = buf;
                release();
                return false;
            }
        }
        if (cfg.kv_host) {
            std::fprintf(stderr,
                         "mnfl vram plan (n_slots=%d ctx=%d kv_host=1): weights=%.0f MiB pool=%.0f MiB "
                         "(HotKV=%.0f [%d sets/layer, %d rows/layer] Idx=%.0f GDP=%.0f) host_kv=%.2f GiB "
                         "shared_arena=%.0f MiB est_total=%.0f MiB/card\n",
                         cfg.n_slots, cfg.ctx_slot, mib(wb.total_bytes()), mib(pb.total_bytes_per_card()),
                         mib(pb.kv_bytes_per_card), kv_cache_sets, kv_cache_sets * kernels::kv_cache_ways,
                         mib(pb.idx_bytes_per_card), mib(pb.gdp_bytes_per_card),
                         static_cast<double>(pb.host_kv_bytes) / (1024.0 * 1024.0 * 1024.0),
                         mib(arena_bytes), mib(need_bytes - reserve_b));
        } else {
            std::fprintf(stderr,
                         "mnfl vram plan (n_slots=%d ctx=%d): weights=%.0f MiB pool=%.0f MiB "
                         "(KV=%.0f Idx=%.0f GDP=%.0f) shared_arena=%.0f MiB est_total=%.0f MiB/card\n",
                         cfg.n_slots, cfg.ctx_slot, mib(wb.total_bytes()), mib(pb.total_bytes_per_card()),
                         mib(pb.kv_bytes_per_card), mib(pb.idx_bytes_per_card), mib(pb.gdp_bytes_per_card),
                         mib(arena_bytes), mib(need_bytes - reserve_b));
        }
    }

    // 1. Load TP2 stage weights onto (dev0, dev1).
    load_options lopt{};
    lopt.role     = cfg.role;
    lopt.pp_split = cfg.pp_split;
    lopt.dev0     = cfg.dev0;
    lopt.dev1     = cfg.dev1;
    lopt.q6k_head = cfg.q6k_head;
    lopt.fp16_gdp = cfg.fp16_gdp;
    if (!load_box_weights(m, lopt, weights_, err)) {
        release();
        return false;
    }

    // 2. Allocate KV/Indexer + 4-slot GDP state pool.
    if (!pool_.init(cfg.role, cfg.pp_split, cfg.dev0, cfg.dev1, cfg.n_slots, cfg.ctx_slot, cfg.fp8_kv, err,
                    cfg.kv_host, kv_cache_sets)) {
        release();
        return false;
    }

    // 3. Allocate per-card streams, shared prefill arena, workspaces, and activation scratch.
    for (int32_t c = 0; c < 2; ++c) {
        auto & cs = sc_[static_cast<size_t>(c)];
        cs.dev = devs[c];
        if (!gpu_stream_create_priority(cs.dev, /*high_priority=*/true, &cs.main_s, err) ||
            !gpu_stream_create_priority(cs.dev, /*high_priority=*/false, &cs.moe_s, err) ||
            !gpu_event_create(cs.dev, &cs.ev_moe_fork, err) ||
            !gpu_event_create(cs.dev, &cs.ev_moe_join, err)) {
            release();
            return false;
        }
        auto alloc_t = [&](auto ** p, size_t elems) -> bool {
            void * vp = nullptr;
            if (!gpu_malloc(cs.dev, elems * sizeof(**p), &vp, err)) return false;
            *p = static_cast<std::remove_reference_t<decltype(*p)>>(vp);
            return true;
        };
        if (!alloc_t(&cs.d_tok_ids, mc) ||
            !alloc_t(&cs.d_streams, mc * wide_dim) ||
            !alloc_t(&cs.d_dec_streams, static_cast<size_t>(max_slots) * wide_dim) ||
            (bnd_bytes > 0 && !alloc_t(&cs.d_streams_bnd, bnd_bytes)) ||
            !alloc_t(&cs.d_prefill_arena, arena_bytes) ||
            !alloc_t(&cs.d_norm1, mc * dim) ||
            !alloc_t(&cs.d_norm2, mc * dim) ||
            !alloc_t(&cs.d_mixer_out, mc * dim) ||
            !alloc_t(&cs.d_routed_out, mc * dim) ||
            !alloc_t(&cs.d_graph_ctrl, 96) ||
            !alloc_t(&cs.d_w_row_scale, static_cast<size_t>(kWRowsCap)) ||
            !alloc_t(&cs.d_x_row_scale, mc) ||
            !alloc_t(&cs.d_moe_w16_scratch, static_cast<size_t>(kMoeW16Elems)) ||
            !alloc_t(&cs.d_moe_w_row_scale, static_cast<size_t>(kMoeWRowsCap)) ||
            !alloc_t(&cs.d_moe_x16_scratch, static_cast<size_t>(kMoeX16Elems)) ||
            !alloc_t(&cs.d_moe_x_row_scale, mc) ||
            !alloc_t(&cs.d_qpn_norm1_fp16, static_cast<size_t>(dim / 32) * 8 * 32) ||
            !alloc_t(&cs.d_qpn_norm1_scale, static_cast<size_t>(dim / 32) * 8) ||
            !alloc_t(&cs.d_qpn_norm2_fp16, static_cast<size_t>(dim / 32) * 8 * 32) ||
            !alloc_t(&cs.d_qpn_norm2_scale, static_cast<size_t>(dim / 32) * 8) ||
            !alloc_t(&cs.d_qpn_dense_mid_fp16, static_cast<size_t>(dense_local_inter / 32) * 8 * 32) ||
            !alloc_t(&cs.d_qpn_dense_mid_scale, static_cast<size_t>(dense_local_inter / 32) * 8) ||
            !gpu_memset_async(cs.dev, cs.d_qpn_norm1_fp16, 0, static_cast<size_t>(dim / 32) * 8 * 32 * sizeof(uint16_t), cs.main_s, err) ||
            !gpu_memset_async(cs.dev, cs.d_qpn_norm1_scale, 0, static_cast<size_t>(dim / 32) * 8 * sizeof(float), cs.main_s, err) ||
            !gpu_memset_async(cs.dev, cs.d_qpn_norm2_fp16, 0, static_cast<size_t>(dim / 32) * 8 * 32 * sizeof(uint16_t), cs.main_s, err) ||
            !gpu_memset_async(cs.dev, cs.d_qpn_norm2_scale, 0, static_cast<size_t>(dim / 32) * 8 * sizeof(float), cs.main_s, err) ||
            !gpu_memset_async(cs.dev, cs.d_qpn_dense_mid_fp16, 0, static_cast<size_t>(dense_local_inter / 32) * 8 * 32 * sizeof(uint16_t), cs.main_s, err) ||
            !gpu_memset_async(cs.dev, cs.d_qpn_dense_mid_scale, 0, static_cast<size_t>(dense_local_inter / 32) * 8 * sizeof(float), cs.main_s, err)) {
            release();
            return false;
        }
        cs.prefill_arena_b = arena_bytes;
        cs.d_dense_mid     = reinterpret_cast<float *>(cs.d_prefill_arena);
        cs.d_w16_scratch   = reinterpret_cast<uint16_t *>(cs.d_prefill_arena + scratch_off);
        cs.d_x16_scratch   = reinterpret_cast<uint16_t *>(cs.d_prefill_arena + scratch_off + w16_bytes);
        cs.d_shared_out    = cs.d_mixer_out;
        if (!cs.gdp_ws.init_aliased(cs.dev, cfg.max_chunk, cs.d_prefill_arena, arena_bytes, scratch_off, err) ||
            !cs.mqa_ws.init_aliased(cs.dev, cfg.max_chunk, cfg.ctx_slot, cs.d_prefill_arena, arena_bytes, tail_off, err,
                                    cfg.kv_host) ||
            !cs.moe_ws.init(cs.dev, cfg.max_chunk, err, reinterpret_cast<float *>(cs.d_prefill_arena))) {
            release();
            return false;
        }
        prefill_scratch_view sv{};
        sv.d_w16         = cs.d_w16_scratch;
        sv.w16_elems     = kW16Elems;
        sv.d_w_row_scale = cs.d_w_row_scale;
        sv.w_rows_cap    = kWRowsCap;
        sv.d_x16         = cs.d_x16_scratch;
        sv.x16_elems     = kX16Elems;
        sv.d_x_row_scale = cs.d_x_row_scale;
        sv.x_rows_cap    = cfg.max_chunk;
        set_prefill_scratch(cs.dev, sv);
        set_prefill_scratch(cs.dev, cs.main_s, sv);

        prefill_scratch_view moe_sv{};
        moe_sv.d_w16         = cs.d_moe_w16_scratch;
        moe_sv.w16_elems     = kMoeW16Elems;
        moe_sv.d_w_row_scale = cs.d_moe_w_row_scale;
        moe_sv.w_rows_cap    = kMoeWRowsCap;
        moe_sv.d_x16         = cs.d_moe_x16_scratch;
        moe_sv.x16_elems     = kMoeX16Elems;
        moe_sv.d_x_row_scale = cs.d_moe_x_row_scale;
        moe_sv.x_rows_cap    = cfg.max_chunk;
        set_prefill_scratch(cs.dev, cs.moe_s, moe_sv);
        if (cfg.role == stage_role::back || cfg.role == stage_role::standalone) {
            if (!alloc_t(&cs.d_logits, static_cast<size_t>(max_slots) * vocab_half) ||
                !alloc_t(&cs.d_mtp_h, static_cast<size_t>(cfg.n_slots) * 4 * dim) ||
                !alloc_t(&cs.d_mtp_x0, static_cast<size_t>(8) * dim) ||
                !alloc_t(&cs.d_mtp_res_mid, static_cast<size_t>(4) * dim) ||
                !alloc_t(&cs.d_mtp_out, static_cast<size_t>(4) * dim) ||
                !cs.samp_ws.init(cs.dev, max_slots, err)) {
                release();
                return false;
            }
        }
    }

    // 4. Initialize 2-channel isolated TP2 P2P (ch 0: main compute stream; ch 1: MoE side stream).
    void *        s0[2]     = {sc_[0].main_s, sc_[0].moe_s};
    void *        s1[2]     = {sc_[1].main_s, sc_[1].moe_s};
    const int64_t p2p_bytes = static_cast<int64_t>(mc) * dim * sizeof(float);
    if (!tp_.init(cfg.dev0, cfg.dev1, 2, s0, s1, p2p_bytes, err)) {
        release();
        return false;
    }

    {
        void * p_tok  = nullptr;
        void * p_ctrl = nullptr;
        if (!gpu_malloc_host(8 * sizeof(int32_t), &p_tok, err) ||
            !gpu_malloc_host(96 * sizeof(int32_t), &p_ctrl, err)) {
            if (p_tok) gpu_free_host(p_tok);
            if (p_ctrl) gpu_free_host(p_ctrl);
            release();
            return false;
        }
        h_graph_toks_ = static_cast<int32_t *>(p_tok);
        h_graph_ctrl_ = static_cast<int32_t *>(p_ctrl);
    }

    ready_ = true;
    return true;
}

stage_runner::captured_graph & stage_runner::get_graph_entry(int32_t kind, int32_t slot, int32_t T, int32_t k_cand) {
    for (auto & g : graphs_) {
        if (g.kind == kind && g.slot == slot && g.T == T && g.k_cand == k_cand) {
            return g;
        }
    }
    graphs_.push_back(captured_graph{kind, slot, T, k_cand, 0, {nullptr, nullptr}});
    return graphs_.back();
}

void stage_runner::release_graphs() {
    for (auto & g : graphs_) {
        for (int32_t c = 0; c < 2; ++c) {
            if (g.exec[c] != nullptr) {
                gpu_graph_destroy(c == 0 ? cfg_.dev0 : cfg_.dev1, g.exec[c]);
                g.exec[c] = nullptr;
            }
        }
    }
    graphs_.clear();
    total_graph_captures_ = 0;
}

void stage_runner::release() {
    ready_ = false;
    release_graphs();
    if (h_graph_toks_) { gpu_free_host(h_graph_toks_); h_graph_toks_ = nullptr; }
    if (h_graph_ctrl_) { gpu_free_host(h_graph_ctrl_); h_graph_ctrl_ = nullptr; }
    tp_.release();
    sc_[0].release();
    sc_[1].release();
    pool_.release();
    weights_.release();
}

bool stage_runner::reset_slot(int32_t slot, std::string & err) {
    if (!ready_) { err = "stage_runner::reset_slot: not initialized"; return false; }
    if (!pool_.reset_slot_gpu(slot, sc_[0].main_s, sc_[1].main_s, err)) return false;
    return gpu_stream_sync(cfg_.dev0, sc_[0].main_s, err) &&
           gpu_stream_sync(cfg_.dev1, sc_[1].main_s, err);
}

bool stage_runner::save_checkpoint_local(int32_t slot, int32_t pos, bool is_anchor, std::string & err,
                                         const std::vector<int32_t> * exact_tokens) {
    if (!ready_) { err = "stage_runner::save_checkpoint_local: not initialized"; return false; }
    const float * d_mtp_h_c0 = (cfg_.role == stage_role::back || cfg_.role == stage_role::standalone)
                                   ? (sc_[0].d_mtp_h + static_cast<size_t>(slot) * 4 * dim)
                                   : nullptr;
    return pool_.save_checkpoint_gpu(slot, pos, sc_[0].main_s, sc_[1].main_s, err, d_mtp_h_c0, is_anchor, exact_tokens);
}

bool stage_runner::save_checkpoint(int32_t slot, int32_t pos, std::string & err) {
    return save_checkpoint_local(slot, pos, is_checkpoint_anchor_pos(pos), err, nullptr);
}

bool stage_runner::restore_checkpoint(int32_t slot, int32_t pos, std::string & err) {
    if (!ready_) { err = "stage_runner::restore_checkpoint: not initialized"; return false; }
    const bool has_mtp = (cfg_.role == stage_role::back || cfg_.role == stage_role::standalone);
    float * d_mtp_h_c0 = has_mtp ? (sc_[0].d_mtp_h + static_cast<size_t>(slot) * 4 * dim) : nullptr;
    float * d_mtp_h_c1 = has_mtp ? (sc_[1].d_mtp_h + static_cast<size_t>(slot) * 4 * dim) : nullptr;
    return pool_.restore_checkpoint_gpu(slot, pos, sc_[0].main_s, sc_[1].main_s, err, d_mtp_h_c0, d_mtp_h_c1);
}

bool stage_runner::run_blocks_impl(bool is_batch, int32_t slot, int32_t pos_start,
                                   const int32_t * slots, const int32_t * pos_starts,
                                   int32_t T, bool fuse_final_readout, const int32_t * gdp_write_slots,
                                   bool use_graph_ctrl, std::string & err,
                                   int32_t blk_begin, int32_t blk_end, bool use_dec_streams,
                                   int32_t U, int32_t W0) {
    const int32_t devs[2]     = {cfg_.dev0, cfg_.dev1};
    void * const  main_s[2]   = {sc_[0].main_s, sc_[1].main_s};
    void * const  moe_s[2]    = {sc_[0].moe_s, sc_[1].moe_s};
    const size_t  n_local_blk = weights_.cards[0].blocks.size();
    if (n_local_blk == 0) return true;
    const size_t i_begin = static_cast<size_t>(std::max<int32_t>(0, blk_begin));
    const size_t i_end   = (blk_end < 0 || static_cast<size_t>(blk_end) > n_local_blk)
                             ? n_local_blk
                             : static_cast<size_t>(blk_end);
    if (i_begin >= i_end) return true;
    const bool dec_streams = use_dec_streams && (T <= 8);
    auto streams_for = [&](const card_scratch & cs) -> float * {
        return dec_streams ? cs.d_dec_streams : cs.d_streams;
    };

    int32_t batch_gdp_slots[max_slots] = {};
    int32_t single_gdp_slot = 0;
    if (is_batch) {
        for (int32_t m = 0; m < T; ++m) {
            batch_gdp_slots[m] = pool_.book.slots[static_cast<size_t>(slots[m])].active_gdp_slot;
        }
    } else if (!use_graph_ctrl && slot >= 0) {
        single_gdp_slot = pool_.book.slots[static_cast<size_t>(slot)].active_gdp_slot;
    }

    const bool use_qpn_fused = (T <= 8);
    const bool fuse_p2p_wr   = (!is_batch && T <= 8 && tp_.peer_access());

    // Helper: attach next block's pre-mixer READ1 (+ shortcut READ2 if MoE), or final trunk readout at end of back!
    // when stopping at a mid-stage slice boundary (i_end < n_local_blk), do NOT fuse next block's READ
    // because interleaved writer decode rounds overwrite d_norm1/d_norm2; resume runs READ1(+READ2) at i_begin.
    auto attach_next_read = [&](wide_step_params & wp, int32_t c, size_t cur_i) {
        const auto & cw = weights_.cards[static_cast<size_t>(c)];
        auto &       cs = sc_[static_cast<size_t>(c)];
        if (cur_i + 1 < i_end) {
            const auto & next = cw.blocks[cur_i + 1];
            wp.read1_logit  = next.attention_conn.read_logit;
            wp.norm1_weight = next.attention_norm;
            wp.out1         = cs.d_norm1;
            if (use_qpn_fused) {
                wp.qpn1_fp16  = cs.d_qpn_norm1_fp16;
                wp.qpn1_scale = cs.d_qpn_norm1_scale;
            }
            if (next.spec.ffn == ffn_kind::moe) {
                wp.read2_logit  = next.moe.shortcut_reader;
                wp.norm2_weight = next.moe.shortcut_norm;
                wp.out2         = cs.d_norm2;
                if (use_qpn_fused) {
                    wp.qpn2_fp16  = cs.d_qpn_norm2_fp16;
                    wp.qpn2_scale = cs.d_qpn_norm2_scale;
                }
            }
        } else if (cur_i + 1 == n_local_blk && fuse_final_readout &&
                   (cfg_.role == stage_role::back || cfg_.role == stage_role::standalone)) {
            wp.read1_logit  = cw.wide_residual_readout;
            wp.norm1_weight = cw.final_norm;
            wp.out1         = cs.d_norm1;
            if (use_qpn_fused) {
                wp.qpn1_fp16  = cs.d_qpn_norm1_fp16;
                wp.qpn1_scale = cs.d_qpn_norm1_scale;
            }
        }
    };

    // Initial pre-mixer READ1 (+ READ2 if block i_begin is MoE).
    // Every subsequent block in [i_begin, i_end) fuses its pre-mixer READ into the previous block's final WRITE!
    {
        const block_spec & spec0 = weights_.cards[0].blocks[i_begin].spec;
        for (int32_t c = 0; c < 2; ++c) {
            const auto & blk = weights_.cards[static_cast<size_t>(c)].blocks[i_begin];
            auto &       cs  = sc_[static_cast<size_t>(c)];
            wide_step_params wp{};
            wp.n_tokens     = T;
            wp.s_dtype      = stream_dtype::f32;
            wp.streams_in   = streams_for(cs);
            wp.streams_out  = streams_for(cs);
            wp.read1_logit  = blk.attention_conn.read_logit;
            wp.norm1_weight = blk.attention_norm;
            wp.out1         = cs.d_norm1;
            if (use_qpn_fused) {
                wp.qpn1_fp16  = cs.d_qpn_norm1_fp16;
                wp.qpn1_scale = cs.d_qpn_norm1_scale;
            }
            if (spec0.ffn == ffn_kind::moe) {
                wp.read2_logit  = blk.moe.shortcut_reader;
                wp.norm2_weight = blk.moe.shortcut_norm;
                wp.out2         = cs.d_norm2;
                if (use_qpn_fused) {
                    wp.qpn2_fp16  = cs.d_qpn_norm2_fp16;
                    wp.qpn2_scale = cs.d_qpn_norm2_scale;
                }
            }
            if (!launch_wide_residual_step(devs[c], wp, main_s[c], err)) return false;
        }
    }

    qpn_prepped qpn1_buf[2] = {
        {sc_[0].d_qpn_norm1_fp16, sc_[0].d_qpn_norm1_scale, T, dim},
        {sc_[1].d_qpn_norm1_fp16, sc_[1].d_qpn_norm1_scale, T, dim},
    };
    qpn_prepped qpn2_buf[2] = {
        {sc_[0].d_qpn_norm2_fp16, sc_[0].d_qpn_norm2_scale, T, dim},
        {sc_[1].d_qpn_norm2_fp16, sc_[1].d_qpn_norm2_scale, T, dim},
    };
    const qpn_prepped * const qp1[2] = {use_qpn_fused ? &qpn1_buf[0] : nullptr, use_qpn_fused ? &qpn1_buf[1] : nullptr};
    const qpn_prepped * const qp2[2] = {use_qpn_fused ? &qpn2_buf[0] : nullptr, use_qpn_fused ? &qpn2_buf[1] : nullptr};

    for (size_t i = i_begin; i < i_end; ++i) {
        const auto &       b0   = weights_.cards[0].blocks[i];
        const auto &       b1   = weights_.cards[1].blocks[i];
        const block_spec & spec = b0.spec;

        // Part C + Part 2 : On MoE blocks, d_norm2 (shortcut_in) is ALREADY ready on main_s!
        // Record ev_moe_fork BEFORE mixer, enqueue high-priority mixer FIRST on main_s (ch 0), then enqueue
        // low-priority routed MoE on moe_s (ch 1) so routed MoE compute overlaps mixer & shared_ffn P2P windows!
        const bool decode_moe_overlap = []() {
            const char * env = std::getenv("MNFL_DECODE_MOE_OVERLAP");
            return !(env != nullptr && env[0] == '0' && env[1] == '\0');
        }();
        const bool overlap_moe = (spec.ffn == ffn_kind::moe) &&
                                 ((!is_batch && T >= 32) || (T <= 8 && fuse_p2p_wr && decode_moe_overlap));
        if (overlap_moe) {
            for (int32_t c = 0; c < 2; ++c) {
                auto & cs = sc_[static_cast<size_t>(c)];
                if (!gpu_event_record(devs[c], cs.ev_moe_fork, main_s[c], err) ||
                    !gpu_stream_wait_event(devs[c], moe_s[c], cs.ev_moe_fork, err)) {
                    return false;
                }
            }
        }

        // 1. Mixer (GDP or Sparse MQA + Indexer) -> d_mixer_out[0..1].
        // When fuse_p2p_wr is true (T <= 8), skip standalone AR here and fuse P2P into Step 2 wide_residual!
        if (spec.mixer == mixer_kind::gdp) {
            const int32_t gidx = pool_.block_to_gdp[i];
            if (is_batch) {
                if (!kernels::gdp_forward_batch_tp2(
                        b0.gdp, b1.gdp,
                        *pool_.gdp_pools[0][static_cast<size_t>(gidx)],
                        *pool_.gdp_pools[1][static_cast<size_t>(gidx)],
                        sc_[0].gdp_ws, sc_[1].gdp_ws, tp_, 0,
                        sc_[0].d_norm1, sc_[1].d_norm1, sc_[0].d_mixer_out, sc_[1].d_mixer_out,
                        T, slots, batch_gdp_slots, main_s[0], main_s[1], err, qp1[0], qp1[1])) {
                    return false;
                }
            } else if (fuse_p2p_wr) {
                if (!kernels::gdp_forward_card(
                        devs[0], b0.gdp, *pool_.gdp_pools[0][static_cast<size_t>(gidx)], sc_[0].gdp_ws,
                        sc_[0].d_norm1, sc_[0].d_mixer_out, T, slot, single_gdp_slot, single_gdp_slot,
                        gdp_write_slots, main_s[0], err, use_graph_ctrl ? sc_[0].d_graph_ctrl : nullptr, qp1[0], U) ||
                    !kernels::gdp_forward_card(
                        devs[1], b1.gdp, *pool_.gdp_pools[1][static_cast<size_t>(gidx)], sc_[1].gdp_ws,
                        sc_[1].d_norm1, sc_[1].d_mixer_out, T, slot, single_gdp_slot, single_gdp_slot,
                        gdp_write_slots, main_s[1], err, use_graph_ctrl ? sc_[1].d_graph_ctrl : nullptr, qp1[1], U)) {
                    return false;
                }
            } else {
                if (!kernels::gdp_forward_tp2(
                        b0.gdp, b1.gdp,
                        *pool_.gdp_pools[0][static_cast<size_t>(gidx)],
                        *pool_.gdp_pools[1][static_cast<size_t>(gidx)],
                        sc_[0].gdp_ws, sc_[1].gdp_ws, tp_, 0,
                        sc_[0].d_norm1, sc_[1].d_norm1, sc_[0].d_mixer_out, sc_[1].d_mixer_out,
                        T, slot, single_gdp_slot, single_gdp_slot, gdp_write_slots, main_s[0], main_s[1], err,
                        use_graph_ctrl ? sc_[0].d_graph_ctrl : nullptr,
                        use_graph_ctrl ? sc_[1].d_graph_ctrl : nullptr, qp1[0], qp1[1], U)) {
                    return false;
                }
            }
        } else {
            const int32_t midx = pool_.block_to_mqa[i];
            if (is_batch) {
                if (!kernels::sparse_mqa_forward_batch_tp2(
                        b0.mqa, b1.mqa,
                        *pool_.mqa_caches[0][static_cast<size_t>(midx)],
                        *pool_.mqa_caches[1][static_cast<size_t>(midx)],
                        sc_[0].mqa_ws, sc_[1].mqa_ws, tp_, 0,
                        sc_[0].d_norm1, sc_[1].d_norm1, sc_[0].d_mixer_out, sc_[1].d_mixer_out,
                        T, slots, pos_starts, main_s[0], main_s[1], err, qp1[0], qp1[1])) {
                    return false;
                }
            } else if (fuse_p2p_wr) {
                if (!kernels::sparse_mqa_forward_card(
                        devs[0], b0.mqa, *pool_.mqa_caches[0][static_cast<size_t>(midx)], sc_[0].mqa_ws,
                        sc_[0].d_norm1, sc_[0].d_mixer_out, T, slot, pos_start, main_s[0], err,
                        use_graph_ctrl ? sc_[0].d_graph_ctrl : nullptr, qp1[0], U, W0) ||
                    !kernels::sparse_mqa_forward_card(
                        devs[1], b1.mqa, *pool_.mqa_caches[1][static_cast<size_t>(midx)], sc_[1].mqa_ws,
                        sc_[1].d_norm1, sc_[1].d_mixer_out, T, slot, pos_start, main_s[1], err,
                        use_graph_ctrl ? sc_[1].d_graph_ctrl : nullptr, qp1[1], U, W0)) {
                    return false;
                }
            } else {
                if (!kernels::sparse_mqa_forward_tp2(
                        b0.mqa, b1.mqa,
                        *pool_.mqa_caches[0][static_cast<size_t>(midx)],
                        *pool_.mqa_caches[1][static_cast<size_t>(midx)],
                        sc_[0].mqa_ws, sc_[1].mqa_ws, tp_, 0,
                        sc_[0].d_norm1, sc_[1].d_norm1, sc_[0].d_mixer_out, sc_[1].d_mixer_out,
                        T, slot, pos_start, main_s[0], main_s[1], err,
                        use_graph_ctrl ? sc_[0].d_graph_ctrl : nullptr,
                        use_graph_ctrl ? sc_[1].d_graph_ctrl : nullptr, qp1[0], qp1[1], U, W0)) {
                    return false;
                }
            }
        }

        // 1b. Launch low-priority routed MoE local partial on moe_s (ch 1; NO [T,3072] AR on moe_s!).
        if (overlap_moe) {
            const float * const           dsh[2]   = {sc_[0].d_norm2, sc_[1].d_norm2};
            const moe_weights_dev * const mw[2]    = {&b0.moe, &b1.moe};
            moe_workspace * const         mws[2]   = {&sc_[0].moe_ws, &sc_[1].moe_ws};
            float * const                 drout[2] = {sc_[0].d_routed_out, sc_[1].d_routed_out};
            if (!run_tp2_routed_moe_local(devs, dsh, mw, T, mws, drout, moe_s, tp_, /*p2p_channel=*/1, err,
                                          gemm_mode::auto_select, /*accum_out=*/false, use_qpn_fused ? qp2 : nullptr)) {
                return false;
            }
        }

        // 2. Post-mixer Wide Residual WRITE (+ fused Sentinel P2P AR when T <= 8!):
        // If block has FFN: fuse with this block's FFN READ1 (+ QPN norm1).
        // If block has NO FFN (ffn_kind::none): fuse DIRECTLY with next block's pre-mixer READ1 (+ READ2)!
        {
            wide_step_params wp[2]{};
            for (int32_t c = 0; c < 2; ++c) {
                const auto & blk = weights_.cards[static_cast<size_t>(c)].blocks[i];
                auto &       cs  = sc_[static_cast<size_t>(c)];
                wp[c].n_tokens        = T;
                wp[c].s_dtype         = stream_dtype::f32;
                wp[c].streams_in      = streams_for(cs);
                wp[c].streams_out     = streams_for(cs);
                wp[c].update          = cs.d_mixer_out;
                wp[c].write_logit     = blk.attention_conn.write_logit;
                wp[c].retention_logit = blk.attention_conn.retention_logit;
                if (spec.ffn != ffn_kind::none) {
                    wp[c].read1_logit  = blk.ffn_conn.read_logit;
                    wp[c].norm1_weight = blk.ffn_norm;
                    wp[c].out1         = cs.d_norm1;
                    if (use_qpn_fused) {
                        wp[c].qpn1_fp16  = cs.d_qpn_norm1_fp16;
                        wp[c].qpn1_scale = cs.d_qpn_norm1_scale;
                    }
                } else {
                    attach_next_read(wp[c], c, i);
                }
            }
            if (fuse_p2p_wr) {
                if (!run_tp2_wide_residual_p2p_step(devs, wp, main_s, tp_, 0, err)) return false;
            } else {
                for (int32_t c = 0; c < 2; ++c) {
                    if (!launch_wide_residual_step(devs[c], wp[c], main_s[c], err)) return false;
                }
            }
        }

        // 3. FFN (Dense or Latent Shortcut MoE) + Wide Residual WRITE FUSED with next block's pre-mixer READ1 (+ READ2)!
        if (spec.ffn == ffn_kind::dense) {
            const float * const     dx[2]   = {sc_[0].d_norm1, sc_[1].d_norm1};
            const mxfp8_mat * const w1[2]   = {&b0.dense.w1, &b1.dense.w1};
            const mxfp8_mat * const w2[2]   = {&b0.dense.w2, &b1.dense.w2};
            float * const           dmid[2] = {sc_[0].d_dense_mid, sc_[1].d_dense_mid};
            float * const           dout[2] = {sc_[0].d_routed_out, sc_[1].d_routed_out};
            qpn_out_view            qm0{sc_[0].d_qpn_dense_mid_fp16, sc_[0].d_qpn_dense_mid_scale, false};
            qpn_out_view            qm1{sc_[1].d_qpn_dense_mid_fp16, sc_[1].d_qpn_dense_mid_scale, false};
            const qpn_out_view *    qm[2]   = {use_qpn_fused ? &qm0 : nullptr, use_qpn_fused ? &qm1 : nullptr};

            if (fuse_p2p_wr) {
                if (!run_tp2_dense_ffn_local(devs, dx, w1, w2, T, dmid, dout, main_s, err,
                                             gemm_mode::auto_select, qp1, qm)) {
                    return false;
                }
            } else {
                if (!run_tp2_dense_ffn(devs, dx, w1, w2, T, dmid, dout, main_s, tp_, 0, err,
                                       gemm_mode::auto_select, qp1, qm)) {
                    return false;
                }
            }

            wide_step_params wp[2]{};
            for (int32_t c = 0; c < 2; ++c) {
                const auto & blk = weights_.cards[static_cast<size_t>(c)].blocks[i];
                auto &       cs  = sc_[static_cast<size_t>(c)];
                wp[c].n_tokens        = T;
                wp[c].s_dtype         = stream_dtype::f32;
                wp[c].streams_in      = streams_for(cs);
                wp[c].streams_out     = streams_for(cs);
                wp[c].update          = cs.d_routed_out;
                wp[c].write_logit     = blk.ffn_conn.write_logit;
                wp[c].retention_logit = blk.ffn_conn.retention_logit;
                attach_next_read(wp[c], c, i);
            }
            if (fuse_p2p_wr) {
                if (!run_tp2_wide_residual_p2p_step(devs, wp, main_s, tp_, 0, err)) return false;
            } else {
                for (int32_t c = 0; c < 2; ++c) {
                    if (!launch_wide_residual_step(devs[c], wp[c], main_s[c], err)) return false;
                }
            }
        } else if (spec.ffn == ffn_kind::moe) {
            const float * const           dffn[2]    = {sc_[0].d_norm1, sc_[1].d_norm1};
            const float * const           dsh[2]     = {sc_[0].d_norm2, sc_[1].d_norm2};
            const moe_weights_dev * const mw[2]      = {&b0.moe, &b1.moe};
            moe_workspace * const         mws[2]     = {&sc_[0].moe_ws, &sc_[1].moe_ws};
            float * const                 dsh_out[2] = {sc_[0].d_shared_out, sc_[1].d_shared_out};
            if (overlap_moe) {
                // Routed MoE local partial (sharded up_proj) is running concurrently on moe_s (ch 1);
                // run shared expert local partial on main_s (NO AR yet), join moe_s, add partials, and execute ONE [T,3072] AR!
                const mxfp8_mat * const sh_w1[2]  = {&b0.moe.shared_w1, &b1.moe.shared_w1};
                const mxfp8_mat * const sh_w2[2]  = {&b0.moe.shared_w2, &b1.moe.shared_w2};
                float * const           sh_mid[2] = {sc_[0].moe_ws.d_shared_mid, sc_[1].moe_ws.d_shared_mid};
                qpn_out_view            qm0{sc_[0].moe_ws.d_qpn_sh_mid_fp16, sc_[0].moe_ws.d_qpn_sh_mid_scale, false};
                qpn_out_view            qm1{sc_[1].moe_ws.d_qpn_sh_mid_fp16, sc_[1].moe_ws.d_qpn_sh_mid_scale, false};
                const qpn_out_view *    qm[2]     = {use_qpn_fused ? &qm0 : nullptr, use_qpn_fused ? &qm1 : nullptr};
                if (!run_tp2_dense_ffn_local(devs, dffn, sh_w1, sh_w2, T, sh_mid, dsh_out, main_s, err,
                                             gemm_mode::auto_select, qp1, qm)) {
                    return false;
                }
                for (int32_t c = 0; c < 2; ++c) {
                    auto & cs = sc_[static_cast<size_t>(c)];
                    if (!gpu_event_record(devs[c], cs.ev_moe_join, moe_s[c], err) ||
                        !gpu_stream_wait_event(devs[c], main_s[c], cs.ev_moe_join, err) ||
                        !launch_vec_add_f32(devs[c], cs.d_shared_out, cs.d_routed_out,
                                            static_cast<int64_t>(T) * dim, main_s[c], err)) {
                        return false;
                    }
                }
                if (!fuse_p2p_wr) {
                    if (!tp_.all_reduce_f32(0, dsh_out[0], dsh_out[1], static_cast<int64_t>(T) * dim, err)) {
                        return false;
                    }
                }
            } else {
                // Single-stream: shared_w2 partial + sharded up_proj (beta=1) -> combined partial in d_shared_out[c]!
                if (!run_tp2_latent_moe_fused_local(devs, dffn, dsh, mw, T, mws, dsh_out, main_s, tp_, 0, err,
                                                    gemm_mode::auto_select, qp1, qp2)) {
                    return false;
                }
                if (!fuse_p2p_wr) {
                    if (!tp_.all_reduce_f32(0, dsh_out[0], dsh_out[1], static_cast<int64_t>(T) * dim, err)) {
                        return false;
                    }
                }
            }
            wide_step_params wp[2]{};
            for (int32_t c = 0; c < 2; ++c) {
                const auto & blk = weights_.cards[static_cast<size_t>(c)].blocks[i];
                auto &       cs  = sc_[static_cast<size_t>(c)];
                wp[c].n_tokens        = T;
                wp[c].s_dtype         = stream_dtype::f32;
                wp[c].streams_in      = streams_for(cs);
                wp[c].streams_out     = streams_for(cs);
                wp[c].update          = cs.d_shared_out; // combined routed + shared (no extra_update!)
                wp[c].write_logit     = blk.ffn_conn.write_logit;
                wp[c].retention_logit = blk.ffn_conn.retention_logit;
                attach_next_read(wp[c], c, i);
            }
            if (fuse_p2p_wr) {
                if (!run_tp2_wide_residual_p2p_step(devs, wp, main_s, tp_, 0, err)) return false;
            } else {
                for (int32_t c = 0; c < 2; ++c) {
                    if (!launch_wide_residual_step(devs[c], wp[c], main_s[c], err)) return false;
                }
            }
        }
    }
    return true;
}

bool stage_runner::run_blocks(int32_t slot, int32_t pos_start, int32_t T, bool fuse_final_readout, std::string & err,
                              const int32_t * gdp_write_slots) {
    return run_blocks_impl(/*is_batch=*/false, slot, pos_start, nullptr, nullptr, T, fuse_final_readout,
                           gdp_write_slots, false, err, 0, -1, /*use_dec_streams=*/(T <= 8));
}

bool stage_runner::run_blocks_batch(const int32_t * slots, const int32_t * pos_starts, int32_t M,
                                    bool fuse_final_readout, std::string & err) {
    return run_blocks_impl(/*is_batch=*/true, -1, -1, slots, pos_starts, M, fuse_final_readout,
                           nullptr, false, err, 0, -1, /*use_dec_streams=*/true);
}

bool stage_runner::run_front_verify(int32_t U, int32_t W, const int32_t * slots, const int32_t * pos_starts,
                                    const int32_t * tokens_flat, const int32_t * read_gdp_slots,
                                    const int32_t (*write_gdp_slots)[4], void * host_bnd, std::string & err) {
    if (!ready_ || cfg_.role != stage_role::front) {
        err = "stage_runner::run_front_verify: not initialized as front stage";
        return false;
    }
    const bool valid_shape = ((U >= 1 && U <= 4 && W >= 1 && W <= 4 && U * W <= 8) ||
                              (U >= 5 && U <= max_slots && W == 1));
    if (!valid_shape || !slots || !pos_starts || !tokens_flat || !host_bnd) {
        err = "stage_runner::run_front_verify: invalid U/W/args";
        return false;
    }
    const int32_t devs[2]   = {cfg_.dev0, cfg_.dev1};
    void * const  main_s[2] = {sc_[0].main_s, sc_[1].main_s};
    const int32_t T_tot     = U * W;

    std::memset(h_graph_ctrl_, 0, 96 * sizeof(int32_t));
    for (int32_t u = 0; u < U; ++u) {
        const int32_t su = (read_gdp_slots != nullptr)
                               ? read_gdp_slots[u]
                               : pool_.book.slots[static_cast<size_t>(slots[u])].active_gdp_slot;
        h_graph_ctrl_[u * 8 + 0] = pos_starts[u];
        h_graph_ctrl_[u * 8 + 1] = slots[u];
        h_graph_ctrl_[u * 8 + 2] = su;
        h_graph_ctrl_[u * 8 + 3] = (write_gdp_slots != nullptr) ? write_gdp_slots[u][0] : su;
        if (write_gdp_slots != nullptr) {
            for (int32_t t = 0; t < 4; ++t) {
                h_graph_ctrl_[u * 8 + 4 + t] = write_gdp_slots[u][t];
            }
        }
        h_graph_ctrl_[80 + u] = u * W;
        h_graph_ctrl_[88 + u] = W;
        for (int32_t t = 0; t < W; ++t) {
            const int32_t flat       = u * W + t;
            h_graph_toks_[flat]      = tokens_flat[flat];
            h_graph_ctrl_[64 + flat] = u;
            h_graph_ctrl_[72 + flat] = t;
        }
    }

    for (int32_t c = 0; c < 2; ++c) {
        auto & cs = sc_[static_cast<size_t>(c)];
        if (!gpu_h2d_async(devs[c], cs.d_tok_ids, h_graph_toks_, static_cast<size_t>(T_tot) * sizeof(int32_t), main_s[c], err) ||
            !gpu_h2d_async(devs[c], cs.d_graph_ctrl, h_graph_ctrl_, 96 * sizeof(int32_t), main_s[c], err)) {
            return false;
        }
    }

    const int32_t   dummy_ws[4] = {0, 1, 2, 3};
    const int32_t * gdp_ws      = (W > 1 && write_gdp_slots != nullptr) ? dummy_ws : nullptr;
    auto emit_front_body = [&]() -> bool {
        const uint16_t * const emb[2]  = {weights_.cards[0].tok_embeddings, weights_.cards[1].tok_embeddings};
        const int32_t * const  tids[2] = {sc_[0].d_tok_ids, sc_[1].d_tok_ids};
        float * const          eout[2] = {sc_[0].d_norm1, sc_[1].d_norm1};
        if (!run_tp2_embed_f32(devs, emb, tids, T_tot, eout, main_s, tp_, 0, err)) return false;
        for (int32_t c = 0; c < 2; ++c) {
            if (!launch_streams_init_from_embed(devs[c], eout[c], T_tot, stream_dtype::f32,
                                                sc_[static_cast<size_t>(c)].d_dec_streams, main_s[c], err)) {
                return false;
            }
        }
        return run_blocks_impl(/*is_batch=*/false, -1, 0, nullptr, nullptr, T_tot, /*fuse_final_readout=*/false,
                               gdp_ws, /*use_graph_ctrl=*/true, err, 0, -1, /*use_dec_streams=*/true, U, W);
    };

    if (cfg_.use_graphs) {
        const int32_t keyT = U * 16 + W;
        auto &        g    = get_graph_entry(/*kind=*/8, /*slot=*/-1, keyT, /*k_cand=*/0);
        if (g.exec[0] != nullptr && g.exec[1] != nullptr) {
            if (!gpu_graph_launch(devs[0], g.exec[0], main_s[0], err) ||
                !gpu_graph_launch(devs[1], g.exec[1], main_s[1], err)) {
                return false;
            }
        } else if (g.calls == 0) {
            ++g.calls;
            if (!emit_front_body()) return false;
        } else {
            if (!gpu_stream_sync(devs[0], main_s[0], err) || !gpu_stream_sync(devs[1], main_s[1], err)) return false;
            if (!gpu_graph_begin_capture(devs[0], main_s[0], err) ||
                !gpu_graph_begin_capture(devs[1], main_s[1], err)) {
                return false;
            }
            const bool body_ok = emit_front_body();
            std::string ecap;
            size_t n0 = 0, n1 = 0;
            const bool end_ok = gpu_graph_end_capture_pair(devs[0], main_s[0], devs[1], main_s[1],
                                                           &g.exec[0], &g.exec[1], ecap, &n0, &n1);
            if (!body_ok || !end_ok) {
                if (g.exec[0]) { gpu_graph_destroy(devs[0], g.exec[0]); g.exec[0] = nullptr; }
                if (g.exec[1]) { gpu_graph_destroy(devs[1], g.exec[1]); g.exec[1] = nullptr; }
                if (err.empty()) err = ecap;
                return false;
            }
            ++total_graph_captures_;
            std::fprintf(stderr, "[mnfl] captured CUDA Graph kind=front_verify U=%d W=%d T=%d nodes=(%zu, %zu)\n",
                         U, W, T_tot, n0, n1);
            ++g.calls;
            if (!gpu_graph_launch(devs[0], g.exec[0], main_s[0], err) ||
                !gpu_graph_launch(devs[1], g.exec[1], main_s[1], err)) {
                return false;
            }
        }
    } else {
        if (!emit_front_body()) return false;
    }

    const size_t bbytes = boundary_payload_bytes(T_tot, boundary_fmt::f32);
    if (!gpu_d2h_async(devs[0], host_bnd, sc_[0].d_dec_streams, bbytes, main_s[0], err)) return false;
    return gpu_stream_sync(devs[0], main_s[0], err) && gpu_stream_sync(devs[1], main_s[1], err);
}

bool stage_runner::run_front(int32_t slot, int32_t pos_start, const int32_t * tokens, int32_t T,
                             void * host_bnd, boundary_fmt & fmt_out, std::string & err) {
    if (!ready_ || cfg_.role != stage_role::front) {
        err = "stage_runner::run_front: not initialized as front stage";
        return false;
    }
    if (T <= 0 || T > cfg_.max_chunk) {
        err = "stage_runner::run_front: T out of bounds";
        return false;
    }
    if (T == 1) {
        fmt_out = boundary_fmt::f32;
        return run_front_verify(1, 1, &slot, &pos_start, tokens, nullptr, nullptr, host_bnd, err);
    }
    const int32_t devs[2]   = {cfg_.dev0, cfg_.dev1};
    void * const  main_s[2] = {sc_[0].main_s, sc_[1].main_s};
    const bool    use_dec   = (T <= 8);

    for (int32_t c = 0; c < 2; ++c) {
        if (!gpu_h2d_async(devs[c], sc_[static_cast<size_t>(c)].d_tok_ids, tokens,
                           static_cast<size_t>(T) * sizeof(int32_t), main_s[c], err)) {
            return false;
        }
    }
    const uint16_t * const emb[2]  = {weights_.cards[0].tok_embeddings, weights_.cards[1].tok_embeddings};
    const int32_t * const  tids[2] = {sc_[0].d_tok_ids, sc_[1].d_tok_ids};
    float * const          eout[2] = {sc_[0].d_norm1, sc_[1].d_norm1};
    if (!run_tp2_embed_f32(devs, emb, tids, T, eout, main_s, tp_, 0, err)) return false;

    for (int32_t c = 0; c < 2; ++c) {
        auto & cs = sc_[static_cast<size_t>(c)];
        if (!launch_streams_init_from_embed(devs[c], eout[c], T, stream_dtype::f32,
                                            use_dec ? cs.d_dec_streams : cs.d_streams, main_s[c], err)) {
            return false;
        }
    }

    if (!run_blocks_impl(false, slot, pos_start, nullptr, nullptr, T, /*fuse_final_readout=*/false,
                         nullptr, false, err, 0, -1, use_dec)) {
        return false;
    }

    fmt_out = choose_boundary_fmt(T);
    const size_t bbytes = boundary_payload_bytes(T, fmt_out);
    float * const s0    = use_dec ? sc_[0].d_dec_streams : sc_[0].d_streams;
    if (fmt_out == boundary_fmt::f32) {
        // T <= 8: raw FP32 boundary transfer (zero conversion kernels!).
        if (!gpu_d2h_async(devs[0], host_bnd, s0, bbytes, main_s[0], err)) return false;
    } else {
        // T > 8: hardware FP16 + per-token E8M0 (18,436 B/tok).
        if (!launch_streams_pack_f16_e8m0(devs[0], s0, T, sc_[0].d_streams_bnd, main_s[0], err) ||
            !gpu_d2h_async(devs[0], host_bnd, sc_[0].d_streams_bnd, bbytes, main_s[0], err)) {
            return false;
        }
    }
    return gpu_stream_sync(devs[0], main_s[0], err) && gpu_stream_sync(devs[1], main_s[1], err);
}

bool stage_runner::run_front_slice_begin(int32_t slot, int32_t pos_start, const int32_t * tokens, int32_t T,
                                         std::string & err) {
    (void) slot;
    (void) pos_start;
    if (!ready_ || cfg_.role != stage_role::front) {
        err = "stage_runner::run_front_slice_begin: not initialized as front stage";
        return false;
    }
    if (T <= 0 || T > cfg_.max_chunk || !tokens) {
        err = "stage_runner::run_front_slice_begin: invalid T/tokens";
        return false;
    }
    const int32_t devs[2]   = {cfg_.dev0, cfg_.dev1};
    void * const  main_s[2] = {sc_[0].main_s, sc_[1].main_s};
    for (int32_t c = 0; c < 2; ++c) {
        if (!gpu_h2d_async(devs[c], sc_[static_cast<size_t>(c)].d_tok_ids, tokens,
                           static_cast<size_t>(T) * sizeof(int32_t), main_s[c], err)) {
            return false;
        }
    }
    const uint16_t * const emb[2]  = {weights_.cards[0].tok_embeddings, weights_.cards[1].tok_embeddings};
    const int32_t * const  tids[2] = {sc_[0].d_tok_ids, sc_[1].d_tok_ids};
    float * const          eout[2] = {sc_[0].d_norm1, sc_[1].d_norm1};
    if (!run_tp2_embed_f32(devs, emb, tids, T, eout, main_s, tp_, 0, err)) return false;
    for (int32_t c = 0; c < 2; ++c) {
        if (!launch_streams_init_from_embed(devs[c], eout[c], T, stream_dtype::f32,
                                            sc_[static_cast<size_t>(c)].d_streams, main_s[c], err)) {
            return false;
        }
    }
    return true;
}

bool stage_runner::run_front_slice_blocks(int32_t slot, int32_t pos_start, int32_t T,
                                          int32_t blk_begin, int32_t blk_end, std::string & err) {
    if (!ready_ || cfg_.role != stage_role::front) {
        err = "stage_runner::run_front_slice_blocks: not initialized as front stage";
        return false;
    }
    if (!run_blocks_impl(false, slot, pos_start, nullptr, nullptr, T, /*fuse_final_readout=*/false,
                         nullptr, false, err, blk_begin, blk_end, /*use_dec_streams=*/false)) {
        return false;
    }
    return gpu_stream_sync(cfg_.dev0, sc_[0].main_s, err) && gpu_stream_sync(cfg_.dev1, sc_[1].main_s, err);
}

bool stage_runner::run_front_slice_finish(int32_t T, void * host_bnd, boundary_fmt & fmt_out, std::string & err) {
    if (!ready_ || cfg_.role != stage_role::front) {
        err = "stage_runner::run_front_slice_finish: not initialized as front stage";
        return false;
    }
    const int32_t devs[2]   = {cfg_.dev0, cfg_.dev1};
    void * const  main_s[2] = {sc_[0].main_s, sc_[1].main_s};
    fmt_out = choose_boundary_fmt(T);
    const size_t bbytes = boundary_payload_bytes(T, fmt_out);
    if (fmt_out == boundary_fmt::f32) {
        if (!gpu_d2h_async(devs[0], host_bnd, sc_[0].d_streams, bbytes, main_s[0], err)) return false;
    } else {
        if (!launch_streams_pack_f16_e8m0(devs[0], sc_[0].d_streams, T, sc_[0].d_streams_bnd, main_s[0], err) ||
            !gpu_d2h_async(devs[0], host_bnd, sc_[0].d_streams_bnd, bbytes, main_s[0], err)) {
            return false;
        }
    }
    return gpu_stream_sync(devs[0], main_s[0], err) && gpu_stream_sync(devs[1], main_s[1], err);
}

bool stage_runner::run_front_batch(const int32_t * slots, const int32_t * pos_starts, const int32_t * tokens, int32_t M,
                                   void * host_bnd, boundary_fmt & fmt_out, std::string & err) {
    if (!ready_ || cfg_.role != stage_role::front) {
        err = "stage_runner::run_front_batch: not initialized as front stage";
        return false;
    }
    if (M <= 0 || M > max_slots || !slots || !pos_starts || !tokens) {
        err = "stage_runner::run_front_batch: invalid M/args";
        return false;
    }
    fmt_out = boundary_fmt::f32;
    return run_front_verify(M, 1, slots, pos_starts, tokens, nullptr, nullptr, host_bnd, err);
}

bool stage_runner::run_back_verify(int32_t U, int32_t W, const int32_t * slots, const int32_t * pos_starts,
                                   const int32_t * read_gdp_slots, const int32_t (*write_gdp_slots)[4],
                                   const void * host_bnd, const sample_params * samps, bool save_mtp_h,
                                   back_step_out * outs_flat, std::string & err) {
    if (!ready_ || cfg_.role != stage_role::back) {
        err = "stage_runner::run_back_verify: not initialized as back stage";
        return false;
    }
    const bool valid_shape = ((U >= 1 && U <= 4 && W >= 1 && W <= 4 && U * W <= 8) ||
                              (U >= 5 && U <= max_slots && W == 1));
    if (!valid_shape || !slots || !pos_starts || !host_bnd || !samps || !outs_flat) {
        err = "stage_runner::run_back_verify: invalid U/W/args";
        return false;
    }
    const int32_t devs[2]   = {cfg_.dev0, cfg_.dev1};
    void * const  main_s[2] = {sc_[0].main_s, sc_[1].main_s};
    const int32_t T_tot     = U * W;
    int32_t k_cand = 1;
    for (int32_t u = 0; u < U; ++u) {
        const int32_t ku = (samps[u].top_k > 0 && samps[u].top_k <= sample_max_k) ? samps[u].top_k : sample_max_k;
        k_cand = std::max(k_cand, ku);
    }

    std::memset(h_graph_ctrl_, 0, 96 * sizeof(int32_t));
    for (int32_t u = 0; u < U; ++u) {
        const int32_t su = (read_gdp_slots != nullptr)
                               ? read_gdp_slots[u]
                               : pool_.book.slots[static_cast<size_t>(slots[u])].active_gdp_slot;
        h_graph_ctrl_[u * 8 + 0] = pos_starts[u];
        h_graph_ctrl_[u * 8 + 1] = slots[u];
        h_graph_ctrl_[u * 8 + 2] = su;
        h_graph_ctrl_[u * 8 + 3] = (write_gdp_slots != nullptr) ? write_gdp_slots[u][0] : su;
        if (write_gdp_slots != nullptr) {
            for (int32_t t = 0; t < 4; ++t) {
                h_graph_ctrl_[u * 8 + 4 + t] = write_gdp_slots[u][t];
            }
        }
        h_graph_ctrl_[80 + u] = u * W;
        h_graph_ctrl_[88 + u] = W;
        for (int32_t t = 0; t < W; ++t) {
            const int32_t flat       = u * W + t;
            h_graph_ctrl_[64 + flat] = u;
            h_graph_ctrl_[72 + flat] = t;
        }
    }

    const size_t bbytes = boundary_payload_bytes(T_tot, boundary_fmt::f32);
    for (int32_t c = 0; c < 2; ++c) {
        auto & cs = sc_[static_cast<size_t>(c)];
        if (!gpu_h2d_async(devs[c], cs.d_dec_streams, host_bnd, bbytes, main_s[c], err) ||
            !gpu_h2d_async(devs[c], cs.d_graph_ctrl, h_graph_ctrl_, 96 * sizeof(int32_t), main_s[c], err)) {
            return false;
        }
    }

    const int32_t   dummy_ws[4] = {0, 1, 2, 3};
    const int32_t * gdp_ws      = (W > 1 && write_gdp_slots != nullptr) ? dummy_ws : nullptr;
    auto emit_back_body = [&]() -> bool {
        if (!run_blocks_impl(/*is_batch=*/false, -1, 0, nullptr, nullptr, T_tot, /*fuse_final_readout=*/true,
                             gdp_ws, /*use_graph_ctrl=*/true, err, 0, -1, /*use_dec_streams=*/true, U, W)) {
            return false;
        }
        for (int32_t c = 0; c < 2; ++c) {
            auto &       cs = sc_[static_cast<size_t>(c)];
            const auto & cw = weights_.cards[static_cast<size_t>(c)];
            qpn_prepped  hp{cs.d_qpn_norm1_fp16, cs.d_qpn_norm1_scale, T_tot, dim};
            if (save_mtp_h) {
                if (!launch_mtp_h_copy_ctrl(devs[c], cs.d_mtp_h, cs.d_norm1, cs.d_graph_ctrl, W, T_tot,
                                            /*to_pool=*/true, main_s[c], err)) {
                    return false;
                }
            }
            if (!launch_linear_quant(devs[c], cs.d_norm1, cw.output_head, T_tot, cs.d_logits, main_s[c], err,
                                     gemm_mode::auto_select, false, &hp) ||
                !launch_sample_candidates(devs[c], cs.d_logits, c * vocab_half, vocab_half, T_tot,
                                          k_cand, cs.samp_ws, main_s[c], err)) {
                return false;
            }
        }
        return true;
    };

    if (cfg_.use_graphs) {
        const int32_t keyT = (save_mtp_h ? 256 : 0) + U * 16 + W;
        auto &        g    = get_graph_entry(/*kind=*/9, /*slot=*/-1, keyT, k_cand);
        if (g.exec[0] != nullptr && g.exec[1] != nullptr) {
            if (!gpu_graph_launch(devs[0], g.exec[0], main_s[0], err) ||
                !gpu_graph_launch(devs[1], g.exec[1], main_s[1], err)) {
                return false;
            }
        } else if (g.calls == 0) {
            ++g.calls;
            if (!emit_back_body()) return false;
        } else {
            if (!gpu_stream_sync(devs[0], main_s[0], err) || !gpu_stream_sync(devs[1], main_s[1], err)) return false;
            if (!gpu_graph_begin_capture(devs[0], main_s[0], err) ||
                !gpu_graph_begin_capture(devs[1], main_s[1], err)) {
                return false;
            }
            const bool body_ok = emit_back_body();
            std::string ecap;
            size_t n0 = 0, n1 = 0;
            const bool end_ok = gpu_graph_end_capture_pair(devs[0], main_s[0], devs[1], main_s[1],
                                                           &g.exec[0], &g.exec[1], ecap, &n0, &n1);
            if (!body_ok || !end_ok) {
                if (g.exec[0]) { gpu_graph_destroy(devs[0], g.exec[0]); g.exec[0] = nullptr; }
                if (g.exec[1]) { gpu_graph_destroy(devs[1], g.exec[1]); g.exec[1] = nullptr; }
                if (err.empty()) err = ecap;
                return false;
            }
            ++total_graph_captures_;
            std::fprintf(stderr, "[mnfl] captured CUDA Graph kind=back_verify U=%d W=%d T=%d mtp=%d nodes=(%zu, %zu)\n",
                         U, W, T_tot, save_mtp_h ? 1 : 0, n0, n1);
            ++g.calls;
            if (!gpu_graph_launch(devs[0], g.exec[0], main_s[0], err) ||
                !gpu_graph_launch(devs[1], g.exec[1], main_s[1], err)) {
                return false;
            }
        }
    } else {
        if (!emit_back_body()) return false;
    }

    if (!gpu_stream_sync(devs[0], main_s[0], err) || !gpu_stream_sync(devs[1], main_s[1], err)) {
        return false;
    }

    for (int32_t row = 0; row < T_tot; ++row) {
        auto & dst     = outs_flat[row];
        dst            = back_step_out{};
        dst.cands0     = sc_[0].samp_ws.h_out[row];
        dst.cands1     = sc_[1].samp_ws.h_out[row];
        dst.nonfinite  = dst.cands0.nonfinite + dst.cands1.nonfinite;
        const float b0 = (dst.cands0.n > 0) ? dst.cands0.val[0] : -1e30f;
        const float b1 = (dst.cands1.n > 0) ? dst.cands1.val[0] : -1e30f;
        dst.best_logit = std::max(b0, b1);
    }
    return true;
}

bool stage_runner::run_back(int32_t slot, int32_t pos_start, int32_t T, const void * host_bnd, boundary_fmt fmt,
                            bool want_logits, const sample_params & samp, int64_t samp_pos,
                            back_step_out & out, std::string & err,
                            const int32_t * prefill_tokens, bool mtp_prefill_cache,
                            int32_t next_chunk_first_tok, bool rewrite_prev_mtp_kv) {
    out = back_step_out{};
    if (!ready_ || cfg_.role != stage_role::back) {
        err = "stage_runner::run_back: not initialized as back stage";
        return false;
    }
    if (T <= 0 || T > cfg_.max_chunk) {
        err = "stage_runner::run_back: T out of bounds";
        return false;
    }
    if (T == 1 && want_logits && !mtp_prefill_cache && fmt == boundary_fmt::f32) {
        if (!run_back_verify(1, 1, &slot, &pos_start, nullptr, nullptr, host_bnd, &samp,
                             /*save_mtp_h=*/true, &out, err)) {
            return false;
        }
        out.token = sample_pick(out.cands0, out.cands1, samp, samp_pos);
        return true;
    }

    const int32_t devs[2]   = {cfg_.dev0, cfg_.dev1};
    void * const  main_s[2] = {sc_[0].main_s, sc_[1].main_s};
    const size_t  bbytes    = boundary_payload_bytes(T, fmt);
    const bool    use_dec   = (T <= 8);

    for (int32_t c = 0; c < 2; ++c) {
        auto &        cs  = sc_[static_cast<size_t>(c)];
        float * const dst = use_dec ? cs.d_dec_streams : cs.d_streams;
        if (fmt == boundary_fmt::f32) {
            if (!gpu_h2d_async(devs[c], dst, host_bnd, bbytes, main_s[c], err)) return false;
        } else {
            if (!gpu_h2d_async(devs[c], cs.d_streams_bnd, host_bnd, bbytes, main_s[c], err) ||
                !launch_streams_unpack_f16_e8m0(devs[c], cs.d_streams_bnd, T, dst, main_s[c], err)) {
                return false;
            }
        }
    }

    // Fuse block 39's final WRITE with wide_residual_readout + final_norm when T == 1, want_logits, and !mtp_prefill_cache.
    const bool fuse_readout = (want_logits && T == 1 && !mtp_prefill_cache);
    if (!run_blocks_impl(false, slot, pos_start, nullptr, nullptr, T, fuse_readout,
                         nullptr, false, err, 0, -1, use_dec)) {
        return false;
    }

    return finish_standalone_chunk(slot, pos_start, prefill_tokens, T, want_logits, samp, samp_pos,
                                   fuse_readout, use_dec, mtp_prefill_cache && (prefill_tokens != nullptr),
                                   next_chunk_first_tok, rewrite_prev_mtp_kv, out, err);
}

bool stage_runner::run_back_slice_begin(int32_t T, const void * host_bnd, boundary_fmt fmt, std::string & err) {
    if (!ready_ || cfg_.role != stage_role::back) {
        err = "stage_runner::run_back_slice_begin: not initialized as back stage";
        return false;
    }
    if (T <= 0 || T > cfg_.max_chunk || !host_bnd) {
        err = "stage_runner::run_back_slice_begin: invalid T/host_bnd";
        return false;
    }
    const int32_t devs[2]   = {cfg_.dev0, cfg_.dev1};
    void * const  main_s[2] = {sc_[0].main_s, sc_[1].main_s};
    const size_t  bbytes    = boundary_payload_bytes(T, fmt);
    for (int32_t c = 0; c < 2; ++c) {
        auto & cs = sc_[static_cast<size_t>(c)];
        // Strictly unpack into bulk d_streams (never d_dec_streams) so interleaved writer decode rounds never clobber it!
        if (fmt == boundary_fmt::f32) {
            if (!gpu_h2d_async(devs[c], cs.d_streams, host_bnd, bbytes, main_s[c], err)) return false;
        } else {
            if (!gpu_h2d_async(devs[c], cs.d_streams_bnd, host_bnd, bbytes, main_s[c], err) ||
                !launch_streams_unpack_f16_e8m0(devs[c], cs.d_streams_bnd, T, cs.d_streams, main_s[c], err)) {
                return false;
            }
        }
    }
    return true;
}

bool stage_runner::run_back_slice_blocks(int32_t slot, int32_t pos_start, int32_t T,
                                         int32_t blk_begin, int32_t blk_end, std::string & err) {
    if (!ready_ || cfg_.role != stage_role::back) {
        err = "stage_runner::run_back_slice_blocks: not initialized as back stage";
        return false;
    }
    if (!run_blocks_impl(false, slot, pos_start, nullptr, nullptr, T, /*fuse_final_readout=*/false,
                         nullptr, false, err, blk_begin, blk_end, /*use_dec_streams=*/false)) {
        return false;
    }
    return gpu_stream_sync(cfg_.dev0, sc_[0].main_s, err) && gpu_stream_sync(cfg_.dev1, sc_[1].main_s, err);
}

bool stage_runner::run_back_slice_finish(int32_t slot, int32_t pos_start, const int32_t * prefill_tokens, int32_t T,
                                         bool want_logits, const sample_params & samp, int64_t samp_pos,
                                         bool mtp_prefill_cache, int32_t next_chunk_first_tok,
                                         bool rewrite_prev_mtp_kv, back_step_out & out, std::string & err) {
    out = back_step_out{};
    if (!ready_ || cfg_.role != stage_role::back) {
        err = "stage_runner::run_back_slice_finish: not initialized as back stage";
        return false;
    }
    if (T <= 0 || T > cfg_.max_chunk) {
        err = "stage_runner::run_back_slice_finish: T out of bounds";
        return false;
    }
    return finish_standalone_chunk(slot, pos_start, prefill_tokens, T, want_logits, samp, samp_pos,
                                   /*fuse_readout=*/false, /*use_dec_streams=*/false,
                                   mtp_prefill_cache && (prefill_tokens != nullptr),
                                   next_chunk_first_tok, rewrite_prev_mtp_kv, out, err);
}

bool stage_runner::run_back_batch(const int32_t * slots, const int32_t * pos_starts, int32_t M,
                                  const void * host_bnd, boundary_fmt fmt,
                                  const sample_params * samps, const int64_t * samp_pos,
                                  back_step_out * outs, std::string & err) {
    if (!ready_ || cfg_.role != stage_role::back) {
        err = "stage_runner::run_back_batch: not initialized as back stage";
        return false;
    }
    if (M <= 0 || M > max_slots || !slots || !pos_starts || !samps || !samp_pos || !outs) {
        err = "stage_runner::run_back_batch: invalid M/args";
        return false;
    }
    if (fmt == boundary_fmt::f32) {
        if (!run_back_verify(M, 1, slots, pos_starts, nullptr, nullptr, host_bnd, samps,
                             /*save_mtp_h=*/true, outs, err)) {
            return false;
        }
        for (int32_t m = 0; m < M; ++m) {
            outs[m].token = sample_pick(outs[m].cands0, outs[m].cands1, samps[m], samp_pos[m]);
        }
        return true;
    }
    err = "stage_runner::run_back_batch: expected f32 boundary for M <= 8";
    return false;
}

bool stage_runner::run_standalone(int32_t slot, int32_t pos_start, const int32_t * tokens, int32_t T,
                                  bool want_logits, const sample_params & samp, int64_t samp_pos,
                                  back_step_out & out, std::string & err,
                                  bool mtp_prefill_cache, int32_t next_chunk_first_tok) {
    out = back_step_out{};
    if (!ready_ || cfg_.role != stage_role::standalone) {
        err = "stage_runner::run_standalone: not initialized as standalone TP2 stage";
        return false;
    }
    if (T <= 0 || T > cfg_.max_chunk || !tokens) {
        err = "stage_runner::run_standalone: invalid T/tokens";
        return false;
    }
    const int32_t devs[2]   = {cfg_.dev0, cfg_.dev1};
    void * const  main_s[2] = {sc_[0].main_s, sc_[1].main_s};
    const int32_t k_cand    = (samp.top_k > 0 && samp.top_k <= sample_max_k) ? samp.top_k : sample_max_k;

    // Fast full-stage CUDA Graph path for standalone T == 1 decode (slot-independent, 1 graph for all 8 slots!).
    if (cfg_.use_graphs && T == 1 && want_logits && !mtp_prefill_cache) {
        const int32_t s0 = pool_.book.slots[static_cast<size_t>(slot)].active_gdp_slot;
        h_graph_toks_[0] = tokens[0];
        std::memset(h_graph_ctrl_, 0, 96 * sizeof(int32_t));
        h_graph_ctrl_[0]  = pos_start;
        h_graph_ctrl_[1]  = slot;
        h_graph_ctrl_[2]  = s0;
        h_graph_ctrl_[3]  = s0;
        h_graph_ctrl_[64] = 0; // row_user[0]
        h_graph_ctrl_[72] = 0; // row_local[0]
        h_graph_ctrl_[80] = 0; // user_row_off[0]
        h_graph_ctrl_[88] = 1; // user_row_cnt[0]

        auto upload_inputs = [&]() -> bool {
            for (int32_t c = 0; c < 2; ++c) {
                auto & cs = sc_[static_cast<size_t>(c)];
                if (!gpu_h2d_async(devs[c], cs.d_tok_ids, h_graph_toks_, sizeof(int32_t), main_s[c], err) ||
                    !gpu_h2d_async(devs[c], cs.d_graph_ctrl, h_graph_ctrl_, 96 * sizeof(int32_t), main_s[c], err)) {
                    return false;
                }
            }
            return true;
        };
        auto emit_body = [&]() -> bool {
            const uint16_t * const emb[2]  = {weights_.cards[0].tok_embeddings, weights_.cards[1].tok_embeddings};
            const int32_t * const  tids[2] = {sc_[0].d_tok_ids, sc_[1].d_tok_ids};
            float * const          eout[2] = {sc_[0].d_norm1, sc_[1].d_norm1};
            if (!run_tp2_embed_f32(devs, emb, tids, 1, eout, main_s, tp_, 0, err)) return false;
            for (int32_t c = 0; c < 2; ++c) {
                if (!launch_streams_init_from_embed(devs[c], eout[c], 1, stream_dtype::f32,
                                                    sc_[static_cast<size_t>(c)].d_dec_streams, main_s[c], err)) {
                    return false;
                }
            }
            if (!run_blocks_impl(false, -1, 0, nullptr, nullptr, 1, /*fuse_final_readout=*/true,
                                 nullptr, /*use_graph_ctrl=*/true, err, 0, -1, /*use_dec_streams=*/true, 1, 1)) {
                return false;
            }
            for (int32_t c = 0; c < 2; ++c) {
                auto &       cs = sc_[static_cast<size_t>(c)];
                const auto & cw = weights_.cards[static_cast<size_t>(c)];
                qpn_prepped  hp{cs.d_qpn_norm1_fp16, cs.d_qpn_norm1_scale, 1, dim};
                if (!launch_mtp_h_copy_ctrl(devs[c], cs.d_mtp_h, cs.d_norm1, cs.d_graph_ctrl, 1, 1,
                                            /*to_pool=*/true, main_s[c], err) ||
                    !launch_linear_quant(devs[c], cs.d_norm1, cw.output_head, 1, cs.d_logits, main_s[c], err,
                                         gemm_mode::auto_select, false, &hp) ||
                    !launch_sample_candidates(devs[c], cs.d_logits, c * vocab_half, vocab_half, 1,
                                              k_cand, cs.samp_ws, main_s[c], err)) {
                    return false;
                }
            }
            return true;
        };

        auto & g = get_graph_entry(/*kind=*/0, /*slot=*/-1, 1, k_cand);
        if (!upload_inputs()) return false;
        if (g.exec[0] != nullptr && g.exec[1] != nullptr) {
            if (!gpu_graph_launch(devs[0], g.exec[0], main_s[0], err) ||
                !gpu_graph_launch(devs[1], g.exec[1], main_s[1], err)) {
                return false;
            }
        } else if (g.calls == 0) {
            ++g.calls;
            if (!emit_body()) return false;
        } else {
            if (!gpu_stream_sync(devs[0], main_s[0], err) || !gpu_stream_sync(devs[1], main_s[1], err)) return false;
            if (!gpu_graph_begin_capture(devs[0], main_s[0], err) ||
                !gpu_graph_begin_capture(devs[1], main_s[1], err)) {
                return false;
            }
            const bool body_ok = emit_body();
            std::string ecap;
            size_t n0 = 0, n1 = 0;
            const bool end_ok = gpu_graph_end_capture_pair(devs[0], main_s[0], devs[1], main_s[1],
                                                           &g.exec[0], &g.exec[1], ecap, &n0, &n1);
            if (!body_ok || !end_ok) {
                if (g.exec[0]) { gpu_graph_destroy(devs[0], g.exec[0]); g.exec[0] = nullptr; }
                if (g.exec[1]) { gpu_graph_destroy(devs[1], g.exec[1]); g.exec[1] = nullptr; }
                if (err.empty()) err = ecap;
                return false;
            }
            ++total_graph_captures_;
            std::fprintf(stderr, "[mnfl] captured CUDA Graph kind=target_m1 T=1 nodes=(%zu, %zu)\n", n0, n1);
            ++g.calls;
            if (!gpu_graph_launch(devs[0], g.exec[0], main_s[0], err) ||
                !gpu_graph_launch(devs[1], g.exec[1], main_s[1], err)) {
                return false;
            }
        }
        if (!gpu_stream_sync(devs[0], main_s[0], err) || !gpu_stream_sync(devs[1], main_s[1], err)) {
            return false;
        }
        out.cands0     = sc_[0].samp_ws.h_out[0];
        out.cands1     = sc_[1].samp_ws.h_out[0];
        out.nonfinite  = out.cands0.nonfinite + out.cands1.nonfinite;
        out.token      = sample_pick(out.cands0, out.cands1, samp, samp_pos);
        const float b0 = (out.cands0.n > 0) ? out.cands0.val[0] : -1e30f;
        const float b1 = (out.cands1.n > 0) ? out.cands1.val[0] : -1e30f;
        out.best_logit = std::max(b0, b1);
        return true;
    }

    const bool use_dec = (T <= 8);
    for (int32_t c = 0; c < 2; ++c) {
        if (!gpu_h2d_async(devs[c], sc_[static_cast<size_t>(c)].d_tok_ids, tokens,
                           static_cast<size_t>(T) * sizeof(int32_t), main_s[c], err)) {
            return false;
        }
    }
    const uint16_t * const emb[2]  = {weights_.cards[0].tok_embeddings, weights_.cards[1].tok_embeddings};
    const int32_t * const  tids[2] = {sc_[0].d_tok_ids, sc_[1].d_tok_ids};
    float * const          eout[2] = {sc_[0].d_norm1, sc_[1].d_norm1};
    if (!run_tp2_embed_f32(devs, emb, tids, T, eout, main_s, tp_, 0, err)) return false;

    for (int32_t c = 0; c < 2; ++c) {
        auto & cs = sc_[static_cast<size_t>(c)];
        if (!launch_streams_init_from_embed(devs[c], eout[c], T, stream_dtype::f32,
                                            use_dec ? cs.d_dec_streams : cs.d_streams, main_s[c], err)) {
            return false;
        }
    }

    const bool fuse_readout = (want_logits && T == 1 && !mtp_prefill_cache);
    if (!run_blocks_impl(false, slot, pos_start, nullptr, nullptr, T, fuse_readout,
                         nullptr, false, err, 0, -1, use_dec)) {
        return false;
    }

    return finish_standalone_chunk(slot, pos_start, tokens, T, want_logits, samp, samp_pos,
                                   fuse_readout, use_dec, mtp_prefill_cache, next_chunk_first_tok,
                                   /*rewrite_prev_mtp_kv=*/false, out, err);
}

bool stage_runner::finish_standalone_chunk(int32_t slot, int32_t pos_start, const int32_t * tokens, int32_t T,
                                           bool want_logits, const sample_params & samp, int64_t samp_pos,
                                           bool fuse_readout, bool use_dec_streams,
                                           bool mtp_prefill_cache, int32_t next_chunk_first_tok,
                                           bool rewrite_prev_mtp_kv,
                                           back_step_out & out, std::string & err) {
    const int32_t          devs[2]   = {cfg_.dev0, cfg_.dev1};
    void * const           main_s[2] = {sc_[0].main_s, sc_[1].main_s};
    const uint16_t * const emb[2]    = {weights_.cards[0].tok_embeddings, weights_.cards[1].tok_embeddings};
    const int32_t * const  tids[2]   = {sc_[0].d_tok_ids, sc_[1].d_tok_ids};
    float * const          eout[2]   = {sc_[0].d_norm1, sc_[1].d_norm1};
    auto streams_for = [&](const card_scratch & cs) -> float * {
        return use_dec_streams ? cs.d_dec_streams : cs.d_streams;
    };

    // Optional MTP cache prefill + saving last token's post-final_norm hidden state into d_mtp_h[slot, 0].
    if (mtp_prefill_cache && tokens != nullptr) {
        auto & sm = pool_.book.slots[static_cast<size_t>(slot)];
        const bool do_rewrite = (rewrite_prev_mtp_kv || sm.mtp_rewrite_prev_kv) && (pos_start > 0);
        if (do_rewrite) {
            // Refresh mtp_cache[pos_start - 1] with (embed(tokens[0]), restored d_mtp_h[slot, 0]) BEFORE overwriting d_mtp_h!
            if (!run_standalone_mtp_kv_catchup(slot, pos_start - 1, &tokens[0], 1, err, /*shift_anchor_to_0=*/false)) {
                return false;
            }
            sm.mtp_rewrite_prev_kv = false;
        }
        for (int32_t c = 0; c < 2; ++c) {
            auto &       cs = sc_[static_cast<size_t>(c)];
            const auto & cw = weights_.cards[static_cast<size_t>(c)];
            wide_step_params wp{};
            wp.n_tokens     = T;
            wp.s_dtype      = stream_dtype::f32;
            wp.streams_in   = streams_for(cs);
            wp.read1_logit  = cw.wide_residual_readout;
            wp.norm1_weight = cw.final_norm;
            wp.out1         = cs.d_routed_out; // [T, dim] target_post_norm_h
            if (!launch_wide_residual_step(devs[c], wp, main_s[c], err)) return false;
            float * slot_h = cs.d_mtp_h + static_cast<size_t>(slot) * 4 * dim;
            if (!gpu_d2d_async(devs[c], slot_h, cs.d_routed_out + static_cast<size_t>(T - 1) * dim,
                               static_cast<size_t>(dim) * sizeof(float), main_s[c], err)) {
                return false;
            }
        }
        const int32_t t_mtp = (next_chunk_first_tok >= 0) ? T : (T - 1);
        if (t_mtp > 0) {
            std::vector<int32_t> next_toks(static_cast<size_t>(t_mtp));
            for (int32_t i = 0; i < T - 1 && i < t_mtp; ++i) {
                next_toks[static_cast<size_t>(i)] = tokens[i + 1];
            }
            if (next_chunk_first_tok >= 0) {
                next_toks[static_cast<size_t>(T - 1)] = next_chunk_first_tok;
            }
            for (int32_t c = 0; c < 2; ++c) {
                if (!gpu_h2d_async(devs[c], sc_[static_cast<size_t>(c)].d_tok_ids, next_toks.data(),
                                   static_cast<size_t>(t_mtp) * sizeof(int32_t), main_s[c], err)) {
                    return false;
                }
            }
            if (!run_tp2_embed_f32(devs, emb, tids, t_mtp, eout, main_s, tp_, 0, err)) return false;
            const mtp_weights_dev * mtps[2]  = {&weights_.cards[0].mtp, &weights_.cards[1].mtp};
            float *                 nscr[2]  = {sc_[0].d_norm2, sc_[1].d_norm2};
            // d_dense_mid is at offset 0 of d_prefill_arena (consumed by rms_norm before mqa_ws uses the arena).
            float *                 x0out[2] = {sc_[0].d_dense_mid, sc_[1].d_dense_mid};
            if (!run_tp2_mtp_entry(devs, mtps, sc_[0].d_norm1, sc_[1].d_routed_out, t_mtp,
                                   nscr, x0out, main_s, tp_, 0, err)) {
                return false;
            }
            for (int32_t c = 0; c < 2; ++c) {
                if (!launch_rms_norm_f32(devs[c], sc_[static_cast<size_t>(c)].d_dense_mid,
                                         weights_.cards[static_cast<size_t>(c)].mtp.attention_norm,
                                         t_mtp, dim, norm_eps, sc_[static_cast<size_t>(c)].d_norm1, main_s[c], err)) {
                    return false;
                }
            }
            if (!kernels::sparse_mqa_forward_tp2(
                    weights_.cards[0].mtp.mqa, weights_.cards[1].mtp.mqa,
                    *pool_.mtp_cache[0], *pool_.mtp_cache[1],
                    sc_[0].mqa_ws, sc_[1].mqa_ws, tp_, 0,
                    sc_[0].d_norm1, sc_[1].d_norm1, sc_[0].d_mixer_out, sc_[1].d_mixer_out,
                    t_mtp, slot, pos_start, main_s[0], main_s[1], err,
                    nullptr, nullptr, nullptr, nullptr, 1, t_mtp, /*kv_only=*/true)) {
                return false;
            }
        }
    }

    if (want_logits) {
        const int32_t k_cand   = (samp.top_k > 0 && samp.top_k <= sample_max_k) ? samp.top_k : sample_max_k;
        const int64_t last_off = static_cast<int64_t>(T - 1) * wide_dim;
        for (int32_t c = 0; c < 2; ++c) {
            auto &       cs = sc_[static_cast<size_t>(c)];
            const auto & cw = weights_.cards[static_cast<size_t>(c)];
            const float * h_last = nullptr;
            if (mtp_prefill_cache) {
                h_last = cs.d_mtp_h + static_cast<size_t>(slot) * 4 * dim;
            } else if (fuse_readout) {
                h_last = cs.d_norm1;
                float * slot_h = cs.d_mtp_h + static_cast<size_t>(slot) * 4 * dim;
                if (!gpu_d2d_async(devs[c], slot_h, cs.d_norm1, static_cast<size_t>(dim) * sizeof(float), main_s[c], err)) {
                    return false;
                }
            } else {
                wide_step_params wp{};
                wp.n_tokens     = 1;
                wp.s_dtype      = stream_dtype::f32;
                wp.streams_in   = streams_for(cs) + last_off;
                wp.read1_logit  = cw.wide_residual_readout;
                wp.norm1_weight = cw.final_norm;
                wp.out1         = cs.d_norm1;
                if (!launch_wide_residual_step(devs[c], wp, main_s[c], err)) return false;
                h_last = cs.d_norm1;
                float * slot_h = cs.d_mtp_h + static_cast<size_t>(slot) * 4 * dim;
                if (!gpu_d2d_async(devs[c], slot_h, cs.d_norm1, static_cast<size_t>(dim) * sizeof(float), main_s[c], err)) {
                    return false;
                }
            }
            if (!launch_linear_quant(devs[c], h_last, cw.output_head, 1, cs.d_logits, main_s[c], err) ||
                !launch_sample_candidates(devs[c], cs.d_logits, c * vocab_half, vocab_half, 1,
                                          k_cand, cs.samp_ws, main_s[c], err)) {
                return false;
            }
        }
    }

    if (!gpu_stream_sync(devs[0], main_s[0], err) || !gpu_stream_sync(devs[1], main_s[1], err)) {
        return false;
    }

    if (want_logits) {
        out.cands0     = sc_[0].samp_ws.h_out[0];
        out.cands1     = sc_[1].samp_ws.h_out[0];
        out.nonfinite  = out.cands0.nonfinite + out.cands1.nonfinite;
        out.token      = sample_pick(out.cands0, out.cands1, samp, samp_pos);
        const float b0 = (out.cands0.n > 0) ? out.cands0.val[0] : -1e30f;
        const float b1 = (out.cands1.n > 0) ? out.cands1.val[0] : -1e30f;
        out.best_logit = std::max(b0, b1);
    }
    return true;
}

bool stage_runner::run_standalone_slice_begin(int32_t slot, int32_t pos_start, const int32_t * tokens, int32_t T,
                                              std::string & err) {
    (void) slot;
    (void) pos_start;
    if (!ready_ || cfg_.role != stage_role::standalone) {
        err = "stage_runner::run_standalone_slice_begin: not initialized as standalone TP2";
        return false;
    }
    if (T <= 0 || T > cfg_.max_chunk || !tokens) {
        err = "stage_runner::run_standalone_slice_begin: invalid T/tokens";
        return false;
    }
    const int32_t devs[2]   = {cfg_.dev0, cfg_.dev1};
    void * const  main_s[2] = {sc_[0].main_s, sc_[1].main_s};
    for (int32_t c = 0; c < 2; ++c) {
        if (!gpu_h2d_async(devs[c], sc_[static_cast<size_t>(c)].d_tok_ids, tokens,
                           static_cast<size_t>(T) * sizeof(int32_t), main_s[c], err)) {
            return false;
        }
    }
    const uint16_t * const emb[2]  = {weights_.cards[0].tok_embeddings, weights_.cards[1].tok_embeddings};
    const int32_t * const  tids[2] = {sc_[0].d_tok_ids, sc_[1].d_tok_ids};
    float * const          eout[2] = {sc_[0].d_norm1, sc_[1].d_norm1};
    if (!run_tp2_embed_f32(devs, emb, tids, T, eout, main_s, tp_, 0, err)) return false;
    for (int32_t c = 0; c < 2; ++c) {
        if (!launch_streams_init_from_embed(devs[c], eout[c], T, stream_dtype::f32,
                                            sc_[static_cast<size_t>(c)].d_streams, main_s[c], err)) {
            return false;
        }
    }
    return true;
}

bool stage_runner::run_standalone_slice_blocks(int32_t slot, int32_t pos_start, int32_t T,
                                               int32_t blk_begin, int32_t blk_end, std::string & err) {
    if (!ready_ || cfg_.role != stage_role::standalone) {
        err = "stage_runner::run_standalone_slice_blocks: not initialized as standalone TP2";
        return false;
    }
    if (!run_blocks_impl(false, slot, pos_start, nullptr, nullptr, T, /*fuse_final_readout=*/false,
                         nullptr, false, err, blk_begin, blk_end, /*use_dec_streams=*/false)) {
        return false;
    }
    return gpu_stream_sync(cfg_.dev0, sc_[0].main_s, err) && gpu_stream_sync(cfg_.dev1, sc_[1].main_s, err);
}

bool stage_runner::run_standalone_slice_finish(int32_t slot, int32_t pos_start, const int32_t * tokens, int32_t T,
                                               bool want_logits, const sample_params & samp, int64_t samp_pos,
                                               back_step_out & out, std::string & err,
                                               bool mtp_prefill_cache, int32_t next_chunk_first_tok) {
    out = back_step_out{};
    if (!ready_ || cfg_.role != stage_role::standalone) {
        err = "stage_runner::run_standalone_slice_finish: not initialized as standalone TP2";
        return false;
    }
    return finish_standalone_chunk(slot, pos_start, tokens, T, want_logits, samp, samp_pos,
                                   /*fuse_readout=*/false, /*use_dec_streams=*/false,
                                   mtp_prefill_cache, next_chunk_first_tok,
                                   /*rewrite_prev_mtp_kv=*/false, out, err);
}

bool stage_runner::run_standalone_mtp_draft(int32_t slot, int32_t mtp_pos_start, const int32_t * feed_tokens,
                                            int32_t W_mtp, int32_t depth, const sample_params & samp,
                                            int64_t first_draft_samp_pos,
                                            int32_t * draft_tokens_out, sample_dist * draft_dists_out,
                                            std::string & err) {
    if (!ready_ || (cfg_.role != stage_role::standalone && cfg_.role != stage_role::back)) {
        err = "stage_runner::run_standalone_mtp_draft: requires back or standalone TP2";
        return false;
    }
    if (W_mtp < 1 || W_mtp > 4 || depth < 1 || depth > 3 || !feed_tokens || !draft_tokens_out || !draft_dists_out) {
        err = "stage_runner::run_standalone_mtp_draft: invalid args";
        return false;
    }
    const int32_t           devs[2]   = {cfg_.dev0, cfg_.dev1};
    void * const            main_s[2] = {sc_[0].main_s, sc_[1].main_s};
    const uint16_t * const  emb[2]    = {weights_.cards[0].tok_embeddings, weights_.cards[1].tok_embeddings};
    const int32_t * const   tids[2]   = {sc_[0].d_tok_ids, sc_[1].d_tok_ids};
    float * const           eout[2]   = {sc_[0].d_norm1, sc_[1].d_norm1};
    const mtp_weights_dev * mtps[2]   = {&weights_.cards[0].mtp, &weights_.cards[1].mtp};
    float * const           nscr[2]   = {sc_[0].d_norm2, sc_[1].d_norm2};
    float * const           x0out[2]  = {sc_[0].d_mtp_x0, sc_[1].d_mtp_x0};
    const moe_weights_dev * m_moe[2]  = {&weights_.cards[0].mtp.moe, &weights_.cards[1].mtp.moe};
    moe_workspace * const   m_ws[2]   = {&sc_[0].moe_ws, &sc_[1].moe_ws};
    float * const           dshout[2] = {sc_[0].d_shared_out, sc_[1].d_shared_out};
    const int32_t           k_cand    = (samp.top_k > 0 && samp.top_k <= sample_max_k) ? samp.top_k : sample_max_k;
    const int32_t           anchor_p  = mtp_pos_start + (W_mtp - 1);

    for (int32_t j = 0; j < depth; ++j) {
        const int32_t   cur_T   = (j == 0) ? W_mtp : 1;
        const int32_t   cur_pos = (j == 0) ? mtp_pos_start : (anchor_p + j);
        const int32_t * tok_src = (j == 0) ? feed_tokens : &draft_tokens_out[j - 1];
        const float *   h_rank1 = (j == 0)
            ? (sc_[1].d_mtp_h + static_cast<size_t>(slot) * 4 * dim)
            : sc_[1].d_mtp_out;
        const bool      use_g   = cfg_.use_graphs;

        auto emit_mtp_body = [&](bool use_ctrl) -> bool {
            const float * h_r1 = h_rank1;
            if (use_ctrl && j == 0) {
                if (!launch_mtp_h_copy_ctrl(devs[1], sc_[1].d_mtp_h, sc_[1].d_routed_out,
                                            sc_[1].d_graph_ctrl, cur_T, cur_T, /*to_pool=*/false, main_s[1], err)) {
                    return false;
                }
                h_r1 = sc_[1].d_routed_out;
            }
            if (!run_tp2_embed_f32(devs, emb, tids, cur_T, eout, main_s, tp_, 0, err)) return false;
            qpn_out_view         qn_ent0{sc_[0].d_qpn_norm2_fp16, sc_[0].d_qpn_norm2_scale, false};
            qpn_out_view         qn_ent1{sc_[1].d_qpn_norm2_fp16, sc_[1].d_qpn_norm2_scale, false};
            const qpn_out_view * qn_ent[2] = {&qn_ent0, &qn_ent1};
            if (!run_tp2_mtp_entry(devs, mtps, sc_[0].d_norm1, h_r1, cur_T, nscr, x0out, main_s, tp_, 0, err,
                                   gemm_mode::auto_select, qn_ent)) {
                return false;
            }
            for (int32_t c = 0; c < 2; ++c) {
                auto & cs = sc_[static_cast<size_t>(c)];
                if (!launch_rms_norm_f32(devs[c], cs.d_mtp_x0,
                                         weights_.cards[static_cast<size_t>(c)].mtp.attention_norm,
                                         cur_T, dim, norm_eps, cs.d_norm1, main_s[c], err,
                                         0, 0, cs.d_qpn_norm1_fp16, cs.d_qpn_norm1_scale)) {
                    return false;
                }
            }
            qpn_prepped mq_p0{sc_[0].d_qpn_norm1_fp16, sc_[0].d_qpn_norm1_scale, cur_T, dim};
            qpn_prepped mq_p1{sc_[1].d_qpn_norm1_fp16, sc_[1].d_qpn_norm1_scale, cur_T, dim};
            if (!kernels::sparse_mqa_forward_tp2(
                    weights_.cards[0].mtp.mqa, weights_.cards[1].mtp.mqa,
                    *pool_.mtp_cache[0], *pool_.mtp_cache[1],
                    sc_[0].mqa_ws, sc_[1].mqa_ws, tp_, 0,
                    sc_[0].d_norm1, sc_[1].d_norm1, sc_[0].d_mixer_out, sc_[1].d_mixer_out,
                    cur_T, slot, cur_pos, main_s[0], main_s[1], err,
                    use_ctrl ? sc_[0].d_graph_ctrl : nullptr,
                    use_ctrl ? sc_[1].d_graph_ctrl : nullptr,
                    &mq_p0, &mq_p1, 1, cur_T)) {
                return false;
            }
            const size_t last_off = static_cast<size_t>(cur_T - 1) * dim;
            for (int32_t c = 0; c < 2; ++c) {
                auto &       cs = sc_[static_cast<size_t>(c)];
                const auto & mw = weights_.cards[static_cast<size_t>(c)].mtp;
                const float * x0_last   = cs.d_mtp_x0 + last_off;
                const float * attn_last = cs.d_mixer_out + last_off;
                if (!launch_rms_norm_f32(devs[c], x0_last, mw.moe.shortcut_norm, 1, dim, norm_eps,
                                         cs.d_norm2, main_s[c], err,
                                         0, 0, cs.d_qpn_norm2_fp16, cs.d_qpn_norm2_scale) ||
                    !launch_residual_add_rms_norm_f32(devs[c], x0_last, attn_last, nullptr, mw.ffn_norm,
                                                      1, dim, norm_eps, cs.d_mtp_res_mid, cs.d_norm1, main_s[c], err,
                                                      cs.d_qpn_norm1_fp16, cs.d_qpn_norm1_scale)) {
                    return false;
                }
            }
            const float * const m_ffn[2] = {sc_[0].d_norm1, sc_[1].d_norm1};
            const float * const m_sh[2]  = {sc_[0].d_norm2, sc_[1].d_norm2};
            qpn_prepped         mp1[2]   = {{sc_[0].d_qpn_norm1_fp16, sc_[0].d_qpn_norm1_scale, 1, dim},
                                            {sc_[1].d_qpn_norm1_fp16, sc_[1].d_qpn_norm1_scale, 1, dim}};
            qpn_prepped         mp2[2]   = {{sc_[0].d_qpn_norm2_fp16, sc_[0].d_qpn_norm2_scale, 1, dim},
                                            {sc_[1].d_qpn_norm2_fp16, sc_[1].d_qpn_norm2_scale, 1, dim}};
            const qpn_prepped * mp1p[2]  = {&mp1[0], &mp1[1]};
            const qpn_prepped * mp2p[2]  = {&mp2[0], &mp2[1]};
            if (!run_tp2_latent_moe_fused_local(devs, m_ffn, m_sh, m_moe, 1, m_ws, dshout, main_s, tp_, 0, err,
                                                gemm_mode::auto_select, mp1p, mp2p) ||
                !tp_.all_reduce_f32(0, dshout[0], dshout[1], dim, err)) {
                return false;
            }
            for (int32_t c = 0; c < 2; ++c) {
                auto &       cs = sc_[static_cast<size_t>(c)];
                const auto & cw = weights_.cards[static_cast<size_t>(c)];
                qpn_prepped  hp{cs.d_qpn_norm1_fp16, cs.d_qpn_norm1_scale, 1, dim};
                if (!launch_residual_add_rms_norm_f32(devs[c], cs.d_mtp_res_mid, cs.d_shared_out, nullptr,
                                                      cw.mtp.mtp_norm, 1, dim, norm_eps,
                                                      nullptr, cs.d_mtp_out, main_s[c], err,
                                                      cs.d_qpn_norm1_fp16, cs.d_qpn_norm1_scale) ||
                    !launch_linear_quant(devs[c], cs.d_mtp_out, cw.output_head, 1, cs.d_logits, main_s[c], err,
                                         gemm_mode::auto_select, false, &hp) ||
                    !launch_sample_candidates(devs[c], cs.d_logits, c * vocab_half, vocab_half, 1,
                                              k_cand, cs.samp_ws, main_s[c], err)) {
                    return false;
                }
            }
            return true;
        };

        if (use_g) {
            for (int32_t i = 0; i < cur_T; ++i) h_graph_toks_[i] = tok_src[i];
            std::memset(h_graph_ctrl_, 0, 96 * sizeof(int32_t));
            h_graph_ctrl_[0]  = cur_pos;
            h_graph_ctrl_[1]  = slot;
            h_graph_ctrl_[80] = 0;
            h_graph_ctrl_[88] = cur_T;
            for (int32_t i = 0; i < cur_T; ++i) {
                h_graph_ctrl_[64 + i] = 0;
                h_graph_ctrl_[72 + i] = i;
            }
            for (int32_t c = 0; c < 2; ++c) {
                auto & cs = sc_[static_cast<size_t>(c)];
                if (!gpu_h2d_async(devs[c], cs.d_tok_ids, h_graph_toks_, static_cast<size_t>(cur_T) * sizeof(int32_t), main_s[c], err) ||
                    !gpu_h2d_async(devs[c], cs.d_graph_ctrl, h_graph_ctrl_, 96 * sizeof(int32_t), main_s[c], err)) {
                    return false;
                }
            }
            const int32_t kind = (j == 0) ? 2 : 3;
            auto &        g    = get_graph_entry(kind, /*slot=*/-1, cur_T, k_cand);
            if (g.exec[0] != nullptr && g.exec[1] != nullptr) {
                if (!gpu_graph_launch(devs[0], g.exec[0], main_s[0], err) ||
                    !gpu_graph_launch(devs[1], g.exec[1], main_s[1], err)) {
                    return false;
                }
            } else if (g.calls == 0) {
                ++g.calls;
                if (!emit_mtp_body(true)) return false;
            } else {
                if (!gpu_stream_sync(devs[0], main_s[0], err) || !gpu_stream_sync(devs[1], main_s[1], err)) return false;
                if (!gpu_graph_begin_capture(devs[0], main_s[0], err) ||
                    !gpu_graph_begin_capture(devs[1], main_s[1], err)) {
                    return false;
                }
                const bool body_ok = emit_mtp_body(true);
                std::string ecap;
                size_t n0 = 0, n1 = 0;
                const bool end_ok = gpu_graph_end_capture_pair(devs[0], main_s[0], devs[1], main_s[1],
                                                               &g.exec[0], &g.exec[1], ecap, &n0, &n1);
                if (!body_ok || !end_ok) {
                    if (g.exec[0]) { gpu_graph_destroy(devs[0], g.exec[0]); g.exec[0] = nullptr; }
                    if (g.exec[1]) { gpu_graph_destroy(devs[1], g.exec[1]); g.exec[1] = nullptr; }
                    if (err.empty()) err = ecap;
                    return false;
                }
                ++total_graph_captures_;
                std::fprintf(stderr, "[mnfl] captured CUDA Graph kind=%s T=%d nodes=(%zu, %zu)\n",
                             (kind == 2) ? "mtp_step0" : "mtp_chain", cur_T, n0, n1);
                ++g.calls;
                if (!gpu_graph_launch(devs[0], g.exec[0], main_s[0], err) ||
                    !gpu_graph_launch(devs[1], g.exec[1], main_s[1], err)) {
                    return false;
                }
            }
        } else {
            for (int32_t c = 0; c < 2; ++c) {
                if (!gpu_h2d_async(devs[c], sc_[static_cast<size_t>(c)].d_tok_ids, tok_src,
                                   static_cast<size_t>(cur_T) * sizeof(int32_t), main_s[c], err)) {
                    return false;
                }
            }
            if (!emit_mtp_body(false)) return false;
        }
        if (!gpu_stream_sync(devs[0], main_s[0], err) || !gpu_stream_sync(devs[1], main_s[1], err)) {
            return false;
        }
        sample_distribution(sc_[0].samp_ws.h_out[0], sc_[1].samp_ws.h_out[0], samp, draft_dists_out[j]);
        draft_tokens_out[j] = sample_draw(draft_dists_out[j], samp, first_draft_samp_pos + j,
                                          philox_purpose::draft_pick);
    }
    return true;
}

bool stage_runner::run_standalone_verify(int32_t slot, int32_t pos_start, const int32_t * tokens, int32_t W,
                                         const sample_params & samp, back_step_out * outs, int32_t write_slots_out[4],
                                         std::string & err) {
    if (!ready_ || cfg_.role != stage_role::standalone) {
        err = "stage_runner::run_standalone_verify: not standalone TP2";
        return false;
    }
    if (W < 1 || W > 4 || !tokens || !outs) {
        err = "stage_runner::run_standalone_verify: invalid W/args";
        return false;
    }
    const int32_t devs[2]   = {cfg_.dev0, cfg_.dev1};
    void * const  main_s[2] = {sc_[0].main_s, sc_[1].main_s};
    const int32_t s0        = pool_.book.slots[static_cast<size_t>(slot)].active_gdp_slot;
    const int32_t k_cand    = (samp.top_k > 0 && samp.top_k <= sample_max_k) ? samp.top_k : sample_max_k;
    for (int32_t t = 0; t < 4; ++t) {
        write_slots_out[t] = (s0 + 1 + t) & 3;
    }

    auto emit_verify_body = [&](bool use_ctrl) -> bool {
        const uint16_t * const emb[2]  = {weights_.cards[0].tok_embeddings, weights_.cards[1].tok_embeddings};
        const int32_t * const  tids[2] = {sc_[0].d_tok_ids, sc_[1].d_tok_ids};
        float * const          eout[2] = {sc_[0].d_norm1, sc_[1].d_norm1};
        if (!run_tp2_embed_f32(devs, emb, tids, W, eout, main_s, tp_, 0, err)) return false;
        for (int32_t c = 0; c < 2; ++c) {
            if (!launch_streams_init_from_embed(devs[c], eout[c], W, stream_dtype::f32,
                                                sc_[static_cast<size_t>(c)].d_dec_streams, main_s[c], err)) {
                return false;
            }
        }
        if (!run_blocks_impl(false, use_ctrl ? -1 : slot, pos_start, nullptr, nullptr, W, /*fuse_final_readout=*/true,
                             write_slots_out, use_ctrl, err, 0, -1, /*use_dec_streams=*/true, 1, W)) {
            return false;
        }
        for (int32_t c = 0; c < 2; ++c) {
            auto &       cs = sc_[static_cast<size_t>(c)];
            const auto & cw = weights_.cards[static_cast<size_t>(c)];
            qpn_prepped  hp{cs.d_qpn_norm1_fp16, cs.d_qpn_norm1_scale, W, dim};
            if (use_ctrl) {
                if (!launch_mtp_h_copy_ctrl(devs[c], cs.d_mtp_h, cs.d_norm1, cs.d_graph_ctrl, W, W,
                                            /*to_pool=*/true, main_s[c], err)) {
                    return false;
                }
            } else {
                float * slot_h = cs.d_mtp_h + static_cast<size_t>(slot) * 4 * dim;
                if (!gpu_d2d_async(devs[c], slot_h, cs.d_norm1, static_cast<size_t>(W) * dim * sizeof(float), main_s[c], err)) {
                    return false;
                }
            }
            if (!launch_linear_quant(devs[c], cs.d_norm1, cw.output_head, W, cs.d_logits, main_s[c], err,
                                     gemm_mode::auto_select, false, &hp) ||
                !launch_sample_candidates(devs[c], cs.d_logits, c * vocab_half, vocab_half, W,
                                          k_cand, cs.samp_ws, main_s[c], err)) {
                return false;
            }
        }
        return true;
    };

    if (cfg_.use_graphs) {
        for (int32_t i = 0; i < W; ++i) h_graph_toks_[i] = tokens[i];
        std::memset(h_graph_ctrl_, 0, 96 * sizeof(int32_t));
        h_graph_ctrl_[0]  = pos_start;
        h_graph_ctrl_[1]  = slot;
        h_graph_ctrl_[2]  = s0;
        h_graph_ctrl_[3]  = s0;
        for (int32_t t = 0; t < 4; ++t) h_graph_ctrl_[4 + t] = write_slots_out[t];
        h_graph_ctrl_[80] = 0;
        h_graph_ctrl_[88] = W;
        for (int32_t t = 0; t < W; ++t) {
            h_graph_ctrl_[64 + t] = 0;
            h_graph_ctrl_[72 + t] = t;
        }
        for (int32_t c = 0; c < 2; ++c) {
            auto & cs = sc_[static_cast<size_t>(c)];
            if (!gpu_h2d_async(devs[c], cs.d_tok_ids, h_graph_toks_, static_cast<size_t>(W) * sizeof(int32_t), main_s[c], err) ||
                !gpu_h2d_async(devs[c], cs.d_graph_ctrl, h_graph_ctrl_, 96 * sizeof(int32_t), main_s[c], err)) {
                return false;
            }
        }
        auto & g = get_graph_entry(/*kind=*/1, /*slot=*/-1, W, k_cand);
        if (g.exec[0] != nullptr && g.exec[1] != nullptr) {
            if (!gpu_graph_launch(devs[0], g.exec[0], main_s[0], err) ||
                !gpu_graph_launch(devs[1], g.exec[1], main_s[1], err)) {
                return false;
            }
        } else if (g.calls == 0) {
            ++g.calls;
            if (!emit_verify_body(true)) return false;
        } else {
            if (!gpu_stream_sync(devs[0], main_s[0], err) || !gpu_stream_sync(devs[1], main_s[1], err)) return false;
            if (!gpu_graph_begin_capture(devs[0], main_s[0], err) ||
                !gpu_graph_begin_capture(devs[1], main_s[1], err)) {
                return false;
            }
            const bool body_ok = emit_verify_body(true);
            std::string ecap;
            size_t n0 = 0, n1 = 0;
            const bool end_ok = gpu_graph_end_capture_pair(devs[0], main_s[0], devs[1], main_s[1],
                                                           &g.exec[0], &g.exec[1], ecap, &n0, &n1);
            if (!body_ok || !end_ok) {
                if (g.exec[0]) { gpu_graph_destroy(devs[0], g.exec[0]); g.exec[0] = nullptr; }
                if (g.exec[1]) { gpu_graph_destroy(devs[1], g.exec[1]); g.exec[1] = nullptr; }
                if (err.empty()) err = ecap;
                return false;
            }
            ++total_graph_captures_;
            std::fprintf(stderr, "[mnfl] captured CUDA Graph kind=target_verify T=%d nodes=(%zu, %zu)\n", W, n0, n1);
            ++g.calls;
            if (!gpu_graph_launch(devs[0], g.exec[0], main_s[0], err) ||
                !gpu_graph_launch(devs[1], g.exec[1], main_s[1], err)) {
                return false;
            }
        }
    } else {
        for (int32_t c = 0; c < 2; ++c) {
            if (!gpu_h2d_async(devs[c], sc_[static_cast<size_t>(c)].d_tok_ids, tokens,
                               static_cast<size_t>(W) * sizeof(int32_t), main_s[c], err)) {
                return false;
            }
        }
        if (!emit_verify_body(false)) return false;
    }

    if (!gpu_stream_sync(devs[0], main_s[0], err) || !gpu_stream_sync(devs[1], main_s[1], err)) {
        return false;
    }

    for (int32_t t = 0; t < W; ++t) {
        outs[t]           = back_step_out{};
        outs[t].cands0    = sc_[0].samp_ws.h_out[t];
        outs[t].cands1    = sc_[1].samp_ws.h_out[t];
        outs[t].nonfinite = outs[t].cands0.nonfinite + outs[t].cands1.nonfinite;
        const float b0    = (outs[t].cands0.n > 0) ? outs[t].cands0.val[0] : -1e30f;
        const float b1    = (outs[t].cands1.n > 0) ? outs[t].cands1.val[0] : -1e30f;
        outs[t].best_logit = std::max(b0, b1);
    }
    return true;
}

bool stage_runner::run_standalone_mtp_draft_jointN(int32_t U, const int32_t slots[4], const int32_t mtp_pos_starts[4],
                                                   const int32_t feed_tokens[4][4], const int32_t W_mtp[4],
                                                   int32_t depth, const sample_params samps[4],
                                                   const int64_t first_draft_samp_pos[4],
                                                   int32_t draft_tokens_out[4][3], sample_dist draft_dists_out[4][3],
                                                   std::string & err) {
    if (!ready_ || (cfg_.role != stage_role::standalone && cfg_.role != stage_role::back)) {
        err = "stage_runner::run_standalone_mtp_draft_jointN: requires back or standalone TP2";
        return false;
    }
    if (U < 2 || U > 4 || depth < 1 || depth > 3) {
        err = "stage_runner::run_standalone_mtp_draft_jointN: invalid U/depth";
        return false;
    }
    int32_t sum_W0 = 0;
    for (int32_t u = 0; u < U; ++u) {
        if (W_mtp[u] < 1 || W_mtp[u] > 4) {
            err = "stage_runner::run_standalone_mtp_draft_jointN: invalid W_mtp";
            return false;
        }
        sum_W0 += W_mtp[u];
    }
    if (sum_W0 > 8) {
        err = "stage_runner::run_standalone_mtp_draft_jointN: sum(W_mtp) exceeds 8";
        return false;
    }
    const int32_t           devs[2]   = {cfg_.dev0, cfg_.dev1};
    void * const            main_s[2] = {sc_[0].main_s, sc_[1].main_s};
    const uint16_t * const  emb[2]    = {weights_.cards[0].tok_embeddings, weights_.cards[1].tok_embeddings};
    const int32_t * const   tids[2]   = {sc_[0].d_tok_ids, sc_[1].d_tok_ids};
    float * const           eout[2]   = {sc_[0].d_norm1, sc_[1].d_norm1};
    const mtp_weights_dev * mtps[2]   = {&weights_.cards[0].mtp, &weights_.cards[1].mtp};
    float * const           nscr[2]   = {sc_[0].d_norm2, sc_[1].d_norm2};
    float * const           x0out[2]  = {sc_[0].d_mtp_x0, sc_[1].d_mtp_x0};
    const moe_weights_dev * m_moe[2]  = {&weights_.cards[0].mtp.moe, &weights_.cards[1].mtp.moe};
    moe_workspace * const   m_ws[2]   = {&sc_[0].moe_ws, &sc_[1].moe_ws};
    float * const           dshout[2] = {sc_[0].d_shared_out, sc_[1].d_shared_out};
    int32_t k_cand = 1;
    int32_t anchors[4] = {};
    for (int32_t u = 0; u < U; ++u) {
        const int32_t ku = (samps[u].top_k > 0 && samps[u].top_k <= sample_max_k) ? samps[u].top_k : sample_max_k;
        k_cand     = std::max(k_cand, ku);
        anchors[u] = mtp_pos_starts[u] + (W_mtp[u] - 1);
    }

    for (int32_t j = 0; j < depth; ++j) {
        const int32_t cur_T = (j == 0) ? sum_W0 : U; // U..8 for j==0, U for j>=1
        std::memset(h_graph_ctrl_, 0, 96 * sizeof(int32_t));
        int32_t flat = 0;
        for (int32_t u = 0; u < U; ++u) {
            const int32_t wu = (j == 0) ? W_mtp[u] : 1;
            h_graph_ctrl_[u * 8 + 0] = (j == 0) ? mtp_pos_starts[u] : (anchors[u] + j);
            h_graph_ctrl_[u * 8 + 1] = slots[u];
            h_graph_ctrl_[80 + u]    = flat;
            h_graph_ctrl_[88 + u]    = wu;
            for (int32_t t = 0; t < wu; ++t) {
                h_graph_toks_[flat]      = (j == 0) ? feed_tokens[u][t] : draft_tokens_out[u][j - 1];
                h_graph_ctrl_[64 + flat] = u;
                h_graph_ctrl_[72 + flat] = t;
                ++flat;
            }
        }
        for (int32_t c = 0; c < 2; ++c) {
            auto & cs = sc_[static_cast<size_t>(c)];
            if (!gpu_h2d_async(devs[c], cs.d_tok_ids, h_graph_toks_, static_cast<size_t>(cur_T) * sizeof(int32_t), main_s[c], err) ||
                !gpu_h2d_async(devs[c], cs.d_graph_ctrl, h_graph_ctrl_, 96 * sizeof(int32_t), main_s[c], err)) {
                return false;
            }
        }

        auto emit_joint_mtp_body = [&]() -> bool {
            const float * h_r1 = sc_[1].d_mtp_out;
            if (j == 0) {
                if (!launch_mtp_h_copy_ctrl(devs[1], sc_[1].d_mtp_h, sc_[1].d_routed_out,
                                            sc_[1].d_graph_ctrl, 0, cur_T, /*to_pool=*/false, main_s[1], err)) {
                    return false;
                }
                h_r1 = sc_[1].d_routed_out;
            }
            if (!run_tp2_embed_f32(devs, emb, tids, cur_T, eout, main_s, tp_, 0, err)) return false;
            qpn_out_view         qn_ent0{sc_[0].d_qpn_norm2_fp16, sc_[0].d_qpn_norm2_scale, false};
            qpn_out_view         qn_ent1{sc_[1].d_qpn_norm2_fp16, sc_[1].d_qpn_norm2_scale, false};
            const qpn_out_view * qn_ent[2] = {&qn_ent0, &qn_ent1};
            if (!run_tp2_mtp_entry(devs, mtps, sc_[0].d_norm1, h_r1, cur_T, nscr, x0out, main_s, tp_, 0, err,
                                   gemm_mode::auto_select, qn_ent)) {
                return false;
            }
            for (int32_t c = 0; c < 2; ++c) {
                auto & cs = sc_[static_cast<size_t>(c)];
                if (!launch_rms_norm_f32(devs[c], cs.d_mtp_x0,
                                         weights_.cards[static_cast<size_t>(c)].mtp.attention_norm,
                                         cur_T, dim, norm_eps, cs.d_norm1, main_s[c], err,
                                         0, 0, cs.d_qpn_norm1_fp16, cs.d_qpn_norm1_scale)) {
                    return false;
                }
            }
            qpn_prepped mq_p0{sc_[0].d_qpn_norm1_fp16, sc_[0].d_qpn_norm1_scale, cur_T, dim};
            qpn_prepped mq_p1{sc_[1].d_qpn_norm1_fp16, sc_[1].d_qpn_norm1_scale, cur_T, dim};
            if (!kernels::sparse_mqa_forward_tp2(
                    weights_.cards[0].mtp.mqa, weights_.cards[1].mtp.mqa,
                    *pool_.mtp_cache[0], *pool_.mtp_cache[1],
                    sc_[0].mqa_ws, sc_[1].mqa_ws, tp_, 0,
                    sc_[0].d_norm1, sc_[1].d_norm1, sc_[0].d_mixer_out, sc_[1].d_mixer_out,
                    cur_T, 0, 0, main_s[0], main_s[1], err,
                    sc_[0].d_graph_ctrl, sc_[1].d_graph_ctrl,
                    &mq_p0, &mq_p1, U, 0)) {
                return false;
            }
            // Extract the U anchor rows (device-driven via d_graph_ctrl[80..95]) when cur_T > U.
            for (int32_t c = 0; c < 2; ++c) {
                auto &       cs = sc_[static_cast<size_t>(c)];
                const auto & mw = weights_.cards[static_cast<size_t>(c)].mtp;
                const float * x0_rows   = cs.d_mtp_x0;
                const float * attn_rows = cs.d_mixer_out;
                if (cur_T > U) {
                    if (!launch_gather_anchor_rows_ctrl(devs[c], cs.d_mtp_x0, cs.d_graph_ctrl, U,
                                                        cs.d_routed_out, main_s[c], err) ||
                        !launch_gather_anchor_rows_ctrl(devs[c], cs.d_mixer_out, cs.d_graph_ctrl, U,
                                                        cs.d_dense_mid, main_s[c], err)) {
                        return false;
                    }
                    x0_rows   = cs.d_routed_out;
                    attn_rows = cs.d_dense_mid;
                }
                if (!launch_rms_norm_f32(devs[c], x0_rows, mw.moe.shortcut_norm, U, dim, norm_eps,
                                         cs.d_norm2, main_s[c], err,
                                         0, 0, cs.d_qpn_norm2_fp16, cs.d_qpn_norm2_scale) ||
                    !launch_residual_add_rms_norm_f32(devs[c], x0_rows, attn_rows, nullptr, mw.ffn_norm,
                                                      U, dim, norm_eps, cs.d_mtp_res_mid, cs.d_norm1, main_s[c], err,
                                                      cs.d_qpn_norm1_fp16, cs.d_qpn_norm1_scale)) {
                    return false;
                }
            }
            const float * const m_ffn[2] = {sc_[0].d_norm1, sc_[1].d_norm1};
            const float * const m_sh[2]  = {sc_[0].d_norm2, sc_[1].d_norm2};
            qpn_prepped         mp1[2]   = {{sc_[0].d_qpn_norm1_fp16, sc_[0].d_qpn_norm1_scale, U, dim},
                                            {sc_[1].d_qpn_norm1_fp16, sc_[1].d_qpn_norm1_scale, U, dim}};
            qpn_prepped         mp2[2]   = {{sc_[0].d_qpn_norm2_fp16, sc_[0].d_qpn_norm2_scale, U, dim},
                                            {sc_[1].d_qpn_norm2_fp16, sc_[1].d_qpn_norm2_scale, U, dim}};
            const qpn_prepped * mp1p[2]  = {&mp1[0], &mp1[1]};
            const qpn_prepped * mp2p[2]  = {&mp2[0], &mp2[1]};
            if (!run_tp2_latent_moe_fused_local(devs, m_ffn, m_sh, m_moe, U, m_ws, dshout, main_s, tp_, 0, err,
                                                gemm_mode::auto_select, mp1p, mp2p) ||
                !tp_.all_reduce_f32(0, dshout[0], dshout[1], static_cast<int64_t>(U) * dim, err)) {
                return false;
            }
            for (int32_t c = 0; c < 2; ++c) {
                auto &       cs = sc_[static_cast<size_t>(c)];
                const auto & cw = weights_.cards[static_cast<size_t>(c)];
                qpn_prepped  hp{cs.d_qpn_norm1_fp16, cs.d_qpn_norm1_scale, U, dim};
                if (!launch_residual_add_rms_norm_f32(devs[c], cs.d_mtp_res_mid, cs.d_shared_out, nullptr,
                                                      cw.mtp.mtp_norm, U, dim, norm_eps,
                                                      nullptr, cs.d_mtp_out, main_s[c], err,
                                                      cs.d_qpn_norm1_fp16, cs.d_qpn_norm1_scale) ||
                    !launch_linear_quant(devs[c], cs.d_mtp_out, cw.output_head, U, cs.d_logits, main_s[c], err,
                                         gemm_mode::auto_select, false, &hp) ||
                    !launch_sample_candidates(devs[c], cs.d_logits, c * vocab_half, vocab_half, U,
                                              k_cand, cs.samp_ws, main_s[c], err)) {
                    return false;
                }
            }
            return true;
        };

        if (cfg_.use_graphs) {
            // Key strictly on (kind, U * 16 + cur_T, k_cand) -> ONE graph per (U, cur_T) across ALL W_mtp combinations!
            const int32_t kind = (j == 0) ? 5 : 6;
            const int32_t keyT = U * 16 + cur_T;
            auto &        g    = get_graph_entry(kind, /*slot=*/-1, keyT, k_cand);
            if (g.exec[0] != nullptr && g.exec[1] != nullptr) {
                if (!gpu_graph_launch(devs[0], g.exec[0], main_s[0], err) ||
                    !gpu_graph_launch(devs[1], g.exec[1], main_s[1], err)) {
                    return false;
                }
            } else if (g.calls == 0) {
                ++g.calls;
                if (!emit_joint_mtp_body()) return false;
            } else {
                if (!gpu_stream_sync(devs[0], main_s[0], err) || !gpu_stream_sync(devs[1], main_s[1], err)) return false;
                if (!gpu_graph_begin_capture(devs[0], main_s[0], err) ||
                    !gpu_graph_begin_capture(devs[1], main_s[1], err)) {
                    return false;
                }
                const bool body_ok = emit_joint_mtp_body();
                std::string ecap;
                size_t n0 = 0, n1 = 0;
                const bool end_ok = gpu_graph_end_capture_pair(devs[0], main_s[0], devs[1], main_s[1],
                                                               &g.exec[0], &g.exec[1], ecap, &n0, &n1);
                if (!body_ok || !end_ok) {
                    if (g.exec[0]) { gpu_graph_destroy(devs[0], g.exec[0]); g.exec[0] = nullptr; }
                    if (g.exec[1]) { gpu_graph_destroy(devs[1], g.exec[1]); g.exec[1] = nullptr; }
                    if (err.empty()) err = ecap;
                    return false;
                }
                ++total_graph_captures_;
                std::fprintf(stderr, "[mnfl] captured CUDA Graph kind=%s U=%d T=%d nodes=(%zu, %zu)\n",
                             (kind == 5) ? "joint_mtp_step0" : "joint_mtp_chain", U, cur_T, n0, n1);
                ++g.calls;
                if (!gpu_graph_launch(devs[0], g.exec[0], main_s[0], err) ||
                    !gpu_graph_launch(devs[1], g.exec[1], main_s[1], err)) {
                    return false;
                }
            }
        } else {
            if (!emit_joint_mtp_body()) return false;
        }
        if (!gpu_stream_sync(devs[0], main_s[0], err) || !gpu_stream_sync(devs[1], main_s[1], err)) {
            return false;
        }
        for (int32_t u = 0; u < U; ++u) {
            sample_distribution(sc_[0].samp_ws.h_out[u], sc_[1].samp_ws.h_out[u], samps[u], draft_dists_out[u][j]);
            draft_tokens_out[u][j] = sample_draw(draft_dists_out[u][j], samps[u], first_draft_samp_pos[u] + j,
                                                 philox_purpose::draft_pick);
        }
    }
    return true;
}

bool stage_runner::run_standalone_verify_jointN(int32_t U, const int32_t slots[4], const int32_t pos_starts[4],
                                                const int32_t tokens[4][4], int32_t W,
                                                const sample_params samps[4], back_step_out outs[4][4],
                                                int32_t write_slots_out[4][4], std::string & err) {
    if (!ready_ || cfg_.role != stage_role::standalone) {
        err = "stage_runner::run_standalone_verify_jointN: not standalone TP2";
        return false;
    }
    if (U < 2 || U > 4 || W < 1 || W > 4 || U * W > 8) {
        err = "stage_runner::run_standalone_verify_jointN: invalid U/W";
        return false;
    }
    const int32_t devs[2]   = {cfg_.dev0, cfg_.dev1};
    void * const  main_s[2] = {sc_[0].main_s, sc_[1].main_s};
    const int32_t T_tot     = U * W;
    int32_t k_cand = 1;
    for (int32_t u = 0; u < U; ++u) {
        const int32_t ku = (samps[u].top_k > 0 && samps[u].top_k <= sample_max_k) ? samps[u].top_k : sample_max_k;
        k_cand = std::max(k_cand, ku);
    }

    std::memset(h_graph_ctrl_, 0, 96 * sizeof(int32_t));
    for (int32_t u = 0; u < U; ++u) {
        const int32_t su = pool_.book.slots[static_cast<size_t>(slots[u])].active_gdp_slot;
        h_graph_ctrl_[u * 8 + 0] = pos_starts[u];
        h_graph_ctrl_[u * 8 + 1] = slots[u];
        h_graph_ctrl_[u * 8 + 2] = su;
        h_graph_ctrl_[u * 8 + 3] = su;
        h_graph_ctrl_[80 + u]    = u * W;
        h_graph_ctrl_[88 + u]    = W;
        for (int32_t t = 0; t < 4; ++t) {
            write_slots_out[u][t]        = (su + 1 + t) & 3;
            h_graph_ctrl_[u * 8 + 4 + t] = write_slots_out[u][t];
        }
        for (int32_t t = 0; t < W; ++t) {
            const int32_t flat       = u * W + t;
            h_graph_toks_[flat]      = tokens[u][t];
            h_graph_ctrl_[64 + flat] = u;
            h_graph_ctrl_[72 + flat] = t;
        }
    }

    for (int32_t c = 0; c < 2; ++c) {
        auto & cs = sc_[static_cast<size_t>(c)];
        if (!gpu_h2d_async(devs[c], cs.d_tok_ids, h_graph_toks_, static_cast<size_t>(T_tot) * sizeof(int32_t), main_s[c], err) ||
            !gpu_h2d_async(devs[c], cs.d_graph_ctrl, h_graph_ctrl_, 96 * sizeof(int32_t), main_s[c], err)) {
            return false;
        }
    }

    const int32_t dummy_ws[4] = {0, 1, 2, 3};
    auto emit_joint_verify_body = [&]() -> bool {
        const uint16_t * const emb[2]  = {weights_.cards[0].tok_embeddings, weights_.cards[1].tok_embeddings};
        const int32_t * const  tids[2] = {sc_[0].d_tok_ids, sc_[1].d_tok_ids};
        float * const          eout[2] = {sc_[0].d_norm1, sc_[1].d_norm1};
        if (!run_tp2_embed_f32(devs, emb, tids, T_tot, eout, main_s, tp_, 0, err)) return false;
        for (int32_t c = 0; c < 2; ++c) {
            if (!launch_streams_init_from_embed(devs[c], eout[c], T_tot, stream_dtype::f32,
                                                sc_[static_cast<size_t>(c)].d_dec_streams, main_s[c], err)) {
                return false;
            }
        }
        if (!run_blocks_impl(false, -1, 0, nullptr, nullptr, T_tot, /*fuse_final_readout=*/true,
                             dummy_ws, /*use_graph_ctrl=*/true, err, 0, -1, /*use_dec_streams=*/true, U, W)) {
            return false;
        }
        for (int32_t c = 0; c < 2; ++c) {
            auto &       cs = sc_[static_cast<size_t>(c)];
            const auto & cw = weights_.cards[static_cast<size_t>(c)];
            qpn_prepped  hp{cs.d_qpn_norm1_fp16, cs.d_qpn_norm1_scale, T_tot, dim};
            if (!launch_mtp_h_copy_ctrl(devs[c], cs.d_mtp_h, cs.d_norm1, cs.d_graph_ctrl, W, T_tot,
                                        /*to_pool=*/true, main_s[c], err) ||
                !launch_linear_quant(devs[c], cs.d_norm1, cw.output_head, T_tot, cs.d_logits, main_s[c], err,
                                     gemm_mode::auto_select, false, &hp) ||
                !launch_sample_candidates(devs[c], cs.d_logits, c * vocab_half, vocab_half, T_tot,
                                          k_cand, cs.samp_ws, main_s[c], err)) {
                return false;
            }
        }
        return true;
    };

    if (cfg_.use_graphs) {
        const int32_t keyT = U * 16 + W;
        auto &        g    = get_graph_entry(/*kind=*/4, /*slot=*/-1, keyT, k_cand);
        if (g.exec[0] != nullptr && g.exec[1] != nullptr) {
            if (!gpu_graph_launch(devs[0], g.exec[0], main_s[0], err) ||
                !gpu_graph_launch(devs[1], g.exec[1], main_s[1], err)) {
                return false;
            }
        } else if (g.calls == 0) {
            ++g.calls;
            if (!emit_joint_verify_body()) return false;
        } else {
            if (!gpu_stream_sync(devs[0], main_s[0], err) || !gpu_stream_sync(devs[1], main_s[1], err)) return false;
            if (!gpu_graph_begin_capture(devs[0], main_s[0], err) ||
                !gpu_graph_begin_capture(devs[1], main_s[1], err)) {
                return false;
            }
            const bool body_ok = emit_joint_verify_body();
            std::string ecap;
            size_t n0 = 0, n1 = 0;
            const bool end_ok = gpu_graph_end_capture_pair(devs[0], main_s[0], devs[1], main_s[1],
                                                           &g.exec[0], &g.exec[1], ecap, &n0, &n1);
            if (!body_ok || !end_ok) {
                if (g.exec[0]) { gpu_graph_destroy(devs[0], g.exec[0]); g.exec[0] = nullptr; }
                if (g.exec[1]) { gpu_graph_destroy(devs[1], g.exec[1]); g.exec[1] = nullptr; }
                if (err.empty()) err = ecap;
                return false;
            }
            ++total_graph_captures_;
            std::fprintf(stderr, "[mnfl] captured CUDA Graph kind=joint_verify U=%d W=%d T=%d nodes=(%zu, %zu)\n",
                         U, W, T_tot, n0, n1);
            ++g.calls;
            if (!gpu_graph_launch(devs[0], g.exec[0], main_s[0], err) ||
                !gpu_graph_launch(devs[1], g.exec[1], main_s[1], err)) {
                return false;
            }
        }
    } else {
        if (!emit_joint_verify_body()) return false;
    }

    if (!gpu_stream_sync(devs[0], main_s[0], err) || !gpu_stream_sync(devs[1], main_s[1], err)) {
        return false;
    }

    for (int32_t u = 0; u < U; ++u) {
        for (int32_t t = 0; t < W; ++t) {
            const int32_t row = u * W + t;
            auto &        dst = outs[u][t];
            dst               = back_step_out{};
            dst.cands0        = sc_[0].samp_ws.h_out[row];
            dst.cands1        = sc_[1].samp_ws.h_out[row];
            dst.nonfinite     = dst.cands0.nonfinite + dst.cands1.nonfinite;
            const float b0    = (dst.cands0.n > 0) ? dst.cands0.val[0] : -1e30f;
            const float b1    = (dst.cands1.n > 0) ? dst.cands1.val[0] : -1e30f;
            dst.best_logit    = std::max(b0, b1);
        }
    }
    return true;
}

bool stage_runner::run_standalone_mtp_kv_catchup(int32_t slot, int32_t mtp_pos_start, const int32_t * feed_tokens,
                                                 int32_t W_mtp, std::string & err, bool shift_anchor_to_0) {
    if (!ready_ || (cfg_.role != stage_role::standalone && cfg_.role != stage_role::back)) {
        err = "stage_runner::run_standalone_mtp_kv_catchup: requires back or standalone TP2";
        return false;
    }
    if (W_mtp < 1 || W_mtp > 4 || !feed_tokens || mtp_pos_start < 0) {
        err = "stage_runner::run_standalone_mtp_kv_catchup: invalid args";
        return false;
    }
    const int32_t           devs[2]   = {cfg_.dev0, cfg_.dev1};
    void * const            main_s[2] = {sc_[0].main_s, sc_[1].main_s};
    const uint16_t * const  emb[2]    = {weights_.cards[0].tok_embeddings, weights_.cards[1].tok_embeddings};
    const int32_t * const   tids[2]   = {sc_[0].d_tok_ids, sc_[1].d_tok_ids};
    float * const           eout[2]   = {sc_[0].d_norm1, sc_[1].d_norm1};
    const mtp_weights_dev * mtps[2]   = {&weights_.cards[0].mtp, &weights_.cards[1].mtp};
    float * const           nscr[2]   = {sc_[0].d_norm2, sc_[1].d_norm2};
    float * const           x0out[2]  = {sc_[0].d_mtp_x0, sc_[1].d_mtp_x0};
    const float *           h_rank1   = sc_[1].d_mtp_h + static_cast<size_t>(slot) * 4 * dim;

    for (int32_t c = 0; c < 2; ++c) {
        if (!gpu_h2d_async(devs[c], sc_[static_cast<size_t>(c)].d_tok_ids, feed_tokens,
                           static_cast<size_t>(W_mtp) * sizeof(int32_t), main_s[c], err)) {
            return false;
        }
    }
    if (!run_tp2_embed_f32(devs, emb, tids, W_mtp, eout, main_s, tp_, 0, err)) return false;
    qpn_out_view         qn_ent0{sc_[0].d_qpn_norm2_fp16, sc_[0].d_qpn_norm2_scale, false};
    qpn_out_view         qn_ent1{sc_[1].d_qpn_norm2_fp16, sc_[1].d_qpn_norm2_scale, false};
    const qpn_out_view * qn_ent[2] = {&qn_ent0, &qn_ent1};
    if (!run_tp2_mtp_entry(devs, mtps, sc_[0].d_norm1, h_rank1, W_mtp, nscr, x0out, main_s, tp_, 0, err,
                           gemm_mode::auto_select, qn_ent)) {
        return false;
    }
    for (int32_t c = 0; c < 2; ++c) {
        auto & cs = sc_[static_cast<size_t>(c)];
        if (!launch_rms_norm_f32(devs[c], cs.d_mtp_x0,
                                 weights_.cards[static_cast<size_t>(c)].mtp.attention_norm,
                                 W_mtp, dim, norm_eps, cs.d_norm1, main_s[c], err,
                                 0, 0, cs.d_qpn_norm1_fp16, cs.d_qpn_norm1_scale)) {
            return false;
        }
    }
    qpn_prepped mq_p0{sc_[0].d_qpn_norm1_fp16, sc_[0].d_qpn_norm1_scale, W_mtp, dim};
    qpn_prepped mq_p1{sc_[1].d_qpn_norm1_fp16, sc_[1].d_qpn_norm1_scale, W_mtp, dim};
    if (!kernels::sparse_mqa_forward_tp2(
            weights_.cards[0].mtp.mqa, weights_.cards[1].mtp.mqa,
            *pool_.mtp_cache[0], *pool_.mtp_cache[1],
            sc_[0].mqa_ws, sc_[1].mqa_ws, tp_, 0,
            sc_[0].d_norm1, sc_[1].d_norm1, sc_[0].d_mixer_out, sc_[1].d_mixer_out,
            W_mtp, slot, mtp_pos_start, main_s[0], main_s[1], err,
            nullptr, nullptr, &mq_p0, &mq_p1, 1, W_mtp, /*kv_only=*/true)) {
        return false;
    }
    if (shift_anchor_to_0 && W_mtp < 4) {
        for (int32_t c = 0; c < 2; ++c) {
            float * base = sc_[static_cast<size_t>(c)].d_mtp_h + static_cast<size_t>(slot) * 4 * dim;
            if (!gpu_d2d_async(devs[c], base, base + static_cast<size_t>(W_mtp) * dim,
                               static_cast<size_t>(dim) * sizeof(float), main_s[c], err)) {
                return false;
            }
        }
    }
    return true;
}

bool stage_runner::run_standalone_batch(const int32_t * slots, const int32_t * pos_starts, const int32_t * tokens,
                                        int32_t M, const sample_params * samps, const int64_t * samp_pos,
                                        back_step_out * outs, std::string & err) {
    if (!ready_ || cfg_.role != stage_role::standalone) {
        err = "stage_runner::run_standalone_batch: not initialized as standalone TP2 stage";
        return false;
    }
    if (M <= 0 || M > max_slots || !slots || !pos_starts || !tokens || !samps || !samp_pos || !outs) {
        err = "stage_runner::run_standalone_batch: invalid M/args";
        return false;
    }
    if (M == 1) {
        return run_standalone(slots[0], pos_starts[0], tokens, 1, /*want_logits=*/true,
                              samps[0], samp_pos[0], outs[0], err);
    }

    const int32_t devs[2]   = {cfg_.dev0, cfg_.dev1};
    void * const  main_s[2] = {sc_[0].main_s, sc_[1].main_s};
    int32_t k_cand = 1;
    for (int32_t m = 0; m < M; ++m) {
        const int32_t km = (samps[m].top_k > 0 && samps[m].top_k <= sample_max_k) ? samps[m].top_k : sample_max_k;
        k_cand = std::max(k_cand, km);
    }

    // Part 3 : Unified device-driven U = M (W = 1) zero-recapture CUDA Graph with fuse_p2p_wr = true!
    std::memset(h_graph_ctrl_, 0, 96 * sizeof(int32_t));
    for (int32_t u = 0; u < M; ++u) {
        const int32_t su = pool_.book.slots[static_cast<size_t>(slots[u])].active_gdp_slot;
        h_graph_toks_[u]         = tokens[u];
        h_graph_ctrl_[u * 8 + 0] = pos_starts[u];
        h_graph_ctrl_[u * 8 + 1] = slots[u];
        h_graph_ctrl_[u * 8 + 2] = su;
        h_graph_ctrl_[u * 8 + 3] = su;
        h_graph_ctrl_[64 + u]    = u;
        h_graph_ctrl_[72 + u]    = 0;
        h_graph_ctrl_[80 + u]    = u;
        h_graph_ctrl_[88 + u]    = 1;
    }
    for (int32_t c = 0; c < 2; ++c) {
        auto & cs = sc_[static_cast<size_t>(c)];
        if (!gpu_h2d_async(devs[c], cs.d_tok_ids, h_graph_toks_, static_cast<size_t>(M) * sizeof(int32_t), main_s[c], err) ||
            !gpu_h2d_async(devs[c], cs.d_graph_ctrl, h_graph_ctrl_, 96 * sizeof(int32_t), main_s[c], err)) {
            return false;
        }
    }

    auto emit_batch_body = [&]() -> bool {
        const uint16_t * const emb[2]  = {weights_.cards[0].tok_embeddings, weights_.cards[1].tok_embeddings};
        const int32_t * const  tids[2] = {sc_[0].d_tok_ids, sc_[1].d_tok_ids};
        float * const          eout[2] = {sc_[0].d_norm1, sc_[1].d_norm1};
        if (!run_tp2_embed_f32(devs, emb, tids, M, eout, main_s, tp_, 0, err)) return false;
        for (int32_t c = 0; c < 2; ++c) {
            if (!launch_streams_init_from_embed(devs[c], eout[c], M, stream_dtype::f32,
                                                sc_[static_cast<size_t>(c)].d_dec_streams, main_s[c], err)) {
                return false;
            }
        }
        // is_batch=false with use_graph_ctrl=true & U=M -> fuse_p2p_wr=true, overlap_moe=true, zero double-AR!
        if (!run_blocks_impl(/*is_batch=*/false, -1, 0, nullptr, nullptr, M, /*fuse_final_readout=*/true,
                             /*gdp_write_slots=*/nullptr, /*use_graph_ctrl=*/true, err, 0, -1,
                             /*use_dec_streams=*/true, /*U=*/M, /*W0=*/1)) {
            return false;
        }
        for (int32_t c = 0; c < 2; ++c) {
            auto &       cs = sc_[static_cast<size_t>(c)];
            const auto & cw = weights_.cards[static_cast<size_t>(c)];
            qpn_prepped  hp{cs.d_qpn_norm1_fp16, cs.d_qpn_norm1_scale, M, dim};
            if (!launch_mtp_h_copy_ctrl(devs[c], cs.d_mtp_h, cs.d_norm1, cs.d_graph_ctrl, 1, M,
                                        /*to_pool=*/true, main_s[c], err) ||
                !launch_linear_quant(devs[c], cs.d_norm1, cw.output_head, M, cs.d_logits, main_s[c], err,
                                     gemm_mode::auto_select, false, &hp) ||
                !launch_sample_candidates(devs[c], cs.d_logits, c * vocab_half, vocab_half, M,
                                          k_cand, cs.samp_ws, main_s[c], err)) {
                return false;
            }
        }
        return true;
    };

    if (cfg_.use_graphs) {
        auto & g = get_graph_entry(/*kind=*/7, /*slot=*/-1, M, k_cand);
        if (g.exec[0] != nullptr && g.exec[1] != nullptr) {
            if (!gpu_graph_launch(devs[0], g.exec[0], main_s[0], err) ||
                !gpu_graph_launch(devs[1], g.exec[1], main_s[1], err)) {
                return false;
            }
        } else if (g.calls == 0) {
            ++g.calls;
            if (!emit_batch_body()) return false;
        } else {
            if (!gpu_stream_sync(devs[0], main_s[0], err) || !gpu_stream_sync(devs[1], main_s[1], err)) return false;
            if (!gpu_graph_begin_capture(devs[0], main_s[0], err) ||
                !gpu_graph_begin_capture(devs[1], main_s[1], err)) {
                return false;
            }
            const bool body_ok = emit_batch_body();
            std::string ecap;
            size_t n0 = 0, n1 = 0;
            const bool end_ok = gpu_graph_end_capture_pair(devs[0], main_s[0], devs[1], main_s[1],
                                                           &g.exec[0], &g.exec[1], ecap, &n0, &n1);
            if (!body_ok || !end_ok) {
                if (g.exec[0]) { gpu_graph_destroy(devs[0], g.exec[0]); g.exec[0] = nullptr; }
                if (g.exec[1]) { gpu_graph_destroy(devs[1], g.exec[1]); g.exec[1] = nullptr; }
                if (err.empty()) err = ecap;
                return false;
            }
            ++total_graph_captures_;
            std::fprintf(stderr, "[mnfl] captured CUDA Graph kind=target_batch M=%d nodes=(%zu, %zu)\n", M, n0, n1);
            ++g.calls;
            if (!gpu_graph_launch(devs[0], g.exec[0], main_s[0], err) ||
                !gpu_graph_launch(devs[1], g.exec[1], main_s[1], err)) {
                return false;
            }
        }
    } else {
        if (!emit_batch_body()) return false;
    }

    if (!gpu_stream_sync(devs[0], main_s[0], err) || !gpu_stream_sync(devs[1], main_s[1], err)) {
        return false;
    }

    for (int32_t m = 0; m < M; ++m) {
        outs[m]            = back_step_out{};
        outs[m].cands0     = sc_[0].samp_ws.h_out[m];
        outs[m].cands1     = sc_[1].samp_ws.h_out[m];
        outs[m].nonfinite  = outs[m].cands0.nonfinite + outs[m].cands1.nonfinite;
        outs[m].token      = sample_pick(outs[m].cands0, outs[m].cands1, samps[m], samp_pos[m]);
        const float b0     = (outs[m].cands0.n > 0) ? outs[m].cands0.val[0] : -1e30f;
        const float b1     = (outs[m].cands1.n > 0) ? outs[m].cands1.val[0] : -1e30f;
        outs[m].best_logit = std::max(b0, b1);
    }
    return true;
}

bool stage_runner::copy_last_hidden_f32(float * host_out_3072, std::string & err) {
    if (!ready_ || (cfg_.role != stage_role::back && cfg_.role != stage_role::standalone)) {
        err = "stage_runner::copy_last_hidden_f32: back/standalone stage only";
        return false;
    }
    return gpu_d2h_async(cfg_.dev0, host_out_3072, sc_[0].d_norm1, dim * sizeof(float), sc_[0].main_s, err) &&
           gpu_stream_sync(cfg_.dev0, sc_[0].main_s, err);
}

} // namespace fn::mnfl::runtime
