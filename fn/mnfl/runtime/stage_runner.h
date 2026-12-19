#pragma once

// MNFL 40-block / PP2-stage TP2 execution runner (Front 0..pp_split-1 or Back pp_split..39 + output_head + sampler).
// Pure C++17 (ZERO <cuda_*.h> includes).

#include "fn/mnfl/config.h"
#include "fn/mnfl/kernels/dense_gemm.h"
#include "fn/mnfl/kernels/gdp.h"
#include "fn/mnfl/kernels/latent_moe.h"
#include "fn/mnfl/kernels/sample.h"
#include "fn/mnfl/kernels/sparse_mqa.h"
#include "fn/mnfl/kernels/wide_residual.h"
#include "fn/mnfl/loader/manifest.h"
#include "fn/mnfl/loader/weights.h"
#include "fn/mnfl/runtime/state_pool.h"
#include "fn/xchg/tp_p2p.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace fn::mnfl::runtime {

// PP2 RoCE boundary wire format:
// T <= 8: raw FP32 (36,864 B/tok, max 288 KiB at T=8, ZERO conversion kernel launches, bit-exact FP32!)
// T > 8: hardware FP16 + per-token E8M0 (18,436 B/tok: [T * wide_dim x uint16_t] + [T x uint32_t])
enum class boundary_fmt : uint8_t {
    f32      = 0,
    f16_e8m0 = 1,
};

inline boundary_fmt choose_boundary_fmt(int32_t T) {
    return (T <= 8) ? boundary_fmt::f32 : boundary_fmt::f16_e8m0;
}

inline size_t boundary_payload_bytes(int32_t T, boundary_fmt fmt) {
    if (T <= 0) return 0;
    if (fmt == boundary_fmt::f32) {
        return static_cast<size_t>(T) * static_cast<size_t>(wide_dim) * sizeof(float);
    }
    return static_cast<size_t>(T) * (static_cast<size_t>(wide_dim) * sizeof(uint16_t) + sizeof(uint32_t));
}

inline size_t boundary_buffer_capacity(int32_t max_chunk) {
    const int32_t mc = std::max<int32_t>(1, max_chunk);
    return std::max(boundary_payload_bytes(8, boundary_fmt::f32),
                    boundary_payload_bytes(mc, boundary_fmt::f16_e8m0)) +
           static_cast<size_t>(std::max<int32_t>(8, mc)) * sizeof(int32_t);
}

struct stage_config {
    stage_role role       = stage_role::back;
    int32_t    pp_split   = default_pp_split;
    int32_t    dev0       = 0;
    int32_t    dev1       = 1;
    int32_t    n_slots    = 1;
    int32_t    ctx_slot   = 8192;
    int32_t    max_chunk  = 2048;
    bool       q6k_head    = false;
    bool       fp16_gdp    = false;
    bool       fp8_kv      = true;
    bool       kv_host     = false; // (--mnfl-kv-host): pinned host FP8 KV + VRAM hot-row cache (standalone TP2)
    int32_t    kv_cache_mb = -1;    // (--mnfl-kv-cache-mb): -1 = auto-size leaving >= 1024 MiB/card post-graph
    bool       use_graphs  = true;
};

struct back_step_out {
    int32_t      token      = -1;
    float        best_logit = 0.0f;
    int32_t      nonfinite  = 0;
    sample_cands cands0{};
    sample_cands cands1{};
};

class stage_runner {
  public:
    stage_runner() = default;
    ~stage_runner() { release(); }
    stage_runner(const stage_runner &) = delete;
    stage_runner & operator=(const stage_runner &) = delete;

    bool init(const checkpoint_manifest & m, const stage_config & cfg, std::string & err);
    void release();

    // Reset a sequence slot's GPU GDP state and host book.
    bool reset_slot(int32_t slot, std::string & err);

    // Save / restore GDP checkpoint in the 6-entry host-RAM ring for `slot` at token position `pos` (Trap B + ).
    bool save_checkpoint(int32_t slot, int32_t pos, std::string & err);
    bool save_checkpoint_local(int32_t slot, int32_t pos, bool is_anchor, std::string & err,
                               const std::vector<int32_t> * exact_tokens = nullptr);
    bool restore_checkpoint(int32_t slot, int32_t pos, std::string & err);

    // Front box (single slot, T >= 1): embed tokens[0..T-1] -> blocks [0..pp_split-1] -> host_bnd (f32 if T<=8, f16_e8m0 if T>8).
    bool run_front(int32_t slot, int32_t pos_start, const int32_t * tokens, int32_t T,
                   void * host_bnd, boundary_fmt & fmt_out, std::string & err);
    // Zero-recapture graphed Front decode/verify: U in 1..4 (W in 1..4, U*W <= 8) or U in 5..8 (W == 1).
    // Always writes raw FP32 ([U*W, 3, 3072]) to host_bnd with fuse_p2p_wr=true & overlap_moe=true.
    bool run_front_verify(int32_t U, int32_t W, const int32_t * slots, const int32_t * pos_starts,
                          const int32_t * tokens_flat, const int32_t * read_gdp_slots,
                          const int32_t (*write_gdp_slots)[4], void * host_bnd, std::string & err);
    // Resumable Front prefill slice API (only bulk d_streams persists across slices; interleaved decode uses d_dec_streams).
    bool run_front_slice_begin(int32_t slot, int32_t pos_start, const int32_t * tokens, int32_t T, std::string & err);
    bool run_front_slice_blocks(int32_t slot, int32_t pos_start, int32_t T, int32_t blk_begin, int32_t blk_end,
                                std::string & err);
    bool run_front_slice_finish(int32_t T, void * host_bnd, boundary_fmt & fmt_out, std::string & err);

    // Front box (multi-slot batch, M = 1..8 distinct slots, 1 token/slot): reads all weights ONCE across M slots!
    bool run_front_batch(const int32_t * slots, const int32_t * pos_starts, const int32_t * tokens, int32_t M,
                         void * host_bnd, boundary_fmt & fmt_out, std::string & err);

    // Back box (single slot, T >= 1): host_bnd -> blocks [pp_split..39] -> optional mtp_cache prefill + readout + lm_head + sample.
    bool run_back(int32_t slot, int32_t pos_start, int32_t T, const void * host_bnd, boundary_fmt fmt,
                  bool want_logits, const sample_params & samp, int64_t samp_pos,
                  back_step_out & out, std::string & err,
                  const int32_t * prefill_tokens = nullptr, bool mtp_prefill_cache = false,
                  int32_t next_chunk_first_tok = -1, bool rewrite_prev_mtp_kv = false);

    // Resumable Back prefill slice API (F2: always uses bulk d_streams, never d_dec_streams!).
    bool run_back_slice_begin(int32_t T, const void * host_bnd, boundary_fmt fmt, std::string & err);
    bool run_back_slice_blocks(int32_t slot, int32_t pos_start, int32_t T, int32_t blk_begin, int32_t blk_end,
                               std::string & err);
    bool run_back_slice_finish(int32_t slot, int32_t pos_start, const int32_t * prefill_tokens, int32_t T,
                               bool want_logits, const sample_params & samp, int64_t samp_pos,
                               bool mtp_prefill_cache, int32_t next_chunk_first_tok, bool rewrite_prev_mtp_kv,
                               back_step_out & out, std::string & err);

    // Zero-recapture graphed Back decode/verify: U in 1..4 (W in 1..4, U*W <= 8) or U in 5..8 (W == 1).
    // Reads raw FP32 host_bnd ([U*W, 3, 3072]), runs blocks [pp_split..39] + fused readout + optional d_mtp_h save
    // + output_head + sample_candidates. outs_flat has U * W entries ordered [u * W + t].
    bool run_back_verify(int32_t U, int32_t W, const int32_t * slots, const int32_t * pos_starts,
                         const int32_t * read_gdp_slots, const int32_t (*write_gdp_slots)[4],
                         const void * host_bnd, const sample_params * samps, bool save_mtp_h,
                         back_step_out * outs_flat, std::string & err);

    // Back box (multi-slot batch, M = 1..8 distinct slots, 1 token/slot): reads trunk + lm_head ONCE across M slots!
    bool run_back_batch(const int32_t * slots, const int32_t * pos_starts, int32_t M,
                        const void * host_bnd, boundary_fmt fmt,
                        const sample_params * samps, const int64_t * samp_pos,
                        back_step_out * outs, std::string & err);

    // Standalone single-box TP2 (all 40 blocks [0..39] + readout + lm_head + sample in VRAM, zero boundary bounce!):
    // When mtp_prefill_cache is true, also populates pool_.mtp_cache for prompt positions and saves d_mtp_h[slot, 0].
    bool run_standalone(int32_t slot, int32_t pos_start, const int32_t * tokens, int32_t T,
                        bool want_logits, const sample_params & samp, int64_t samp_pos,
                        back_step_out & out, std::string & err,
                        bool mtp_prefill_cache = false, int32_t next_chunk_first_tok = -1);
    // Resumable Standalone prefill slice API (bulk d_streams persists across slices; bitwise identical to unsliced 40-block run).
    bool run_standalone_slice_begin(int32_t slot, int32_t pos_start, const int32_t * tokens, int32_t T, std::string & err);
    bool run_standalone_slice_blocks(int32_t slot, int32_t pos_start, int32_t T, int32_t blk_begin, int32_t blk_end,
                                     std::string & err);
    bool run_standalone_slice_finish(int32_t slot, int32_t pos_start, const int32_t * tokens, int32_t T,
                                     bool want_logits, const sample_params & samp, int64_t samp_pos,
                                     back_step_out & out, std::string & err,
                                     bool mtp_prefill_cache = false, int32_t next_chunk_first_tok = -1);
    bool run_standalone_batch(const int32_t * slots, const int32_t * pos_starts, const int32_t * tokens, int32_t M,
                              const sample_params * samps, const int64_t * samp_pos,
                              back_step_out * outs, std::string & err);

    int32_t local_block_count() const {
        return ready_ ? static_cast<int32_t>(weights_.cards[0].blocks.size()) : 0;
    }

    // Native Depth-3 MTP on standalone TP2:
    // 1. Batched catch-up (W_mtp = 1..4 rows using saved d_mtp_h[slot]) + autoregressive draft chain (depth = 1..3).
    bool run_standalone_mtp_draft(int32_t slot, int32_t mtp_pos_start, const int32_t * feed_tokens, int32_t W_mtp,
                                  int32_t depth, const sample_params & samp, int64_t first_draft_samp_pos,
                                  int32_t * draft_tokens_out, sample_dist * draft_dists_out, std::string & err);
    // 2. Single W = 1..4 target QPN verify pass using 4-slot GDP ring; saves target h[0..W-1] to d_mtp_h[slot].
    bool run_standalone_verify(int32_t slot, int32_t pos_start, const int32_t * tokens, int32_t W,
                               const sample_params & samp, back_step_out * outs, int32_t write_slots_out[4],
                               std::string & err);
    // 3. /7: Joint U-User MTP (U=2 Depth-3 B_total=8, U=3..4 Depth-1 B_total=6..8, zero-recapture graphs!).
    bool run_standalone_mtp_draft_jointN(int32_t U, const int32_t slots[4], const int32_t mtp_pos_starts[4],
                                         const int32_t feed_tokens[4][4], const int32_t W_mtp[4],
                                         int32_t depth, const sample_params samps[4],
                                         const int64_t first_draft_samp_pos[4],
                                         int32_t draft_tokens_out[4][3], sample_dist draft_dists_out[4][3],
                                         std::string & err);
    bool run_standalone_verify_jointN(int32_t U, const int32_t slots[4], const int32_t pos_starts[4],
                                      const int32_t tokens[4][4], int32_t W,
                                      const sample_params samps[4], back_step_out outs[4][4],
                                      int32_t write_slots_out[4][4], std::string & err);
    // 4. /7 : Lightweight KV-only 1-layer MTP catch-up (skips attn/MoE/lm_head).
    // When shift_anchor_to_0 is true, copies d_mtp_h[slot, W_mtp] -> d_mtp_h[slot, 0] after KV catch-up.
    bool run_standalone_mtp_kv_catchup(int32_t slot, int32_t mtp_pos_start, const int32_t * feed_tokens,
                                       int32_t W_mtp, std::string & err, bool shift_anchor_to_0 = false);

    // Run blocks [block_begin, block_end) on device streams d_streams[0..1] ([T, 3, 3072] F32) in-place.
    // Fuses inter-block wide_residual_step WRITE+READ1(+READ2), and optionally fuses final readout_all on back!
    bool run_blocks(int32_t slot, int32_t pos_start, int32_t T, bool fuse_final_readout, std::string & err,
                    const int32_t * gdp_write_slots = nullptr);
    bool run_blocks_batch(const int32_t * slots, const int32_t * pos_starts, int32_t M,
                          bool fuse_final_readout, std::string & err);

    // Back-only diagnostic: copy last token's post-final_norm hidden state [3072] F32 to host.
    bool copy_last_hidden_f32(float * host_out_3072, std::string & err);

    const stage_config & config() const { return cfg_; }
    const box_weights &  weights() const { return weights_; }
    const state_pool &   pool() const { return pool_; }
    state_pool &         pool_mut() { return pool_; }
    bool                 read_kv_cache_stats(kernels::kv_cache_stats & out, std::string & err) const {
        return pool_.read_kv_cache_stats(out, err);
    }
    int32_t              graph_capture_count() const { return total_graph_captures_; }

  private:
    struct card_scratch {
        int32_t   dev           = -1;
        void *    main_s        = nullptr;
        void *    moe_s         = nullptr;
        void *    ev_moe_fork   = nullptr; // cudaEventDisableTiming: main_s -> moe_s fork for T >= 32 MoE overlap
        void *    ev_moe_join   = nullptr; // cudaEventDisableTiming: moe_s -> main_s join before post-FFN write
        int32_t * d_tok_ids         = nullptr; // [max_chunk]
        float *   d_streams         = nullptr; // [max_chunk, 3, 3072] F32 (bulk prefill; preserved across paused slices!)
        float *   d_dec_streams     = nullptr; // [8, 3, 3072] F32 (295 KiB dedicated decode/verify streams, !)
        uint8_t * d_streams_bnd     = nullptr; // [boundary_buffer_capacity(max_chunk)] FP16+E8M0 scratch (split only)
        uint8_t * d_prefill_arena   = nullptr; // Shared transient prefill arena (aliases GDP/MQA/dense_mid/shared_mid/w16/x16)
        size_t    prefill_arena_b   = 0;
        float *   d_norm1           = nullptr; // [max_chunk, 3072]
        float *   d_norm2           = nullptr; // [max_chunk, 3072] (shortcut_in)
        float *   d_mixer_out       = nullptr; // [max_chunk, 3072]
        float *   d_dense_mid       = nullptr; // aliased into d_prefill_arena [max_chunk, 6144]
        float *   d_routed_out      = nullptr; // [max_chunk, 3072]
        float *   d_shared_out      = nullptr; // aliased to d_mixer_out (never live concurrently!)
        float *   d_logits          = nullptr; // [max_slots, 131072] (back/standalone only)
        float *   d_mtp_h           = nullptr; // [n_slots * 4, 3072] saved target hidden states per slot
        float *   d_mtp_x0          = nullptr; // [8, 3072] (up to 8 catch-up rows across U=1..4)
        float *   d_mtp_res_mid     = nullptr; // [4, 3072] (B_draft <= 4)
        float *   d_mtp_out         = nullptr; // [4, 3072] (B_draft <= 4)
        int32_t * d_graph_ctrl      = nullptr; // [96] unified device-driven U=1..8 control block 
        uint16_t * d_w16_scratch     = nullptr; // aliased into d_prefill_arena [9216 * 3072] FP16
        float *    d_w_row_scale     = nullptr; // [9216] F32 pow2 weight row scales (main_s)
        uint16_t * d_x16_scratch     = nullptr; // aliased into d_prefill_arena [max_chunk * 6144] FP16
        float *    d_x_row_scale     = nullptr; // [max_chunk] F32 pow2 activation row scales (main_s)
        uint16_t * d_moe_w16_scratch = nullptr; // [3072 * 768] FP16 (4.5 MiB, isolated moe_s down/up unpack)
        float *    d_moe_w_row_scale = nullptr; // [3072] F32 pow2 weight row scales (moe_s)
        uint16_t * d_moe_x16_scratch     = nullptr; // [max_chunk * 3072] FP16 (12 MiB @ 2048, isolated moe_s X prep)
        float *    d_moe_x_row_scale     = nullptr; // [max_chunk] F32 pow2 activation row scales (moe_s)
        uint16_t * d_qpn_norm1_fp16      = nullptr; // [96 * 8 * 32] QPN prepped norm1 (~49 KiB)
        float *    d_qpn_norm1_scale     = nullptr; // [96 * 8] (~3 KiB)
        uint16_t * d_qpn_norm2_fp16      = nullptr; // [96 * 8 * 32] QPN prepped norm2 / shortcut (~49 KiB)
        float *    d_qpn_norm2_scale     = nullptr; // [96 * 8] (~3 KiB)
        uint16_t * d_qpn_dense_mid_fp16  = nullptr; // [192 * 8 * 32] QPN prepped dense.w1 mid (~98 KiB)
        float *    d_qpn_dense_mid_scale = nullptr; // [192 * 8] (~6 KiB)

        kernels::gdp_workspace        gdp_ws;
        kernels::sparse_mqa_workspace mqa_ws;
        moe_workspace                 moe_ws;
        sample_workspace              samp_ws;

        void release();
    };

    struct captured_graph {
        int32_t kind    = -1; // 0=target_m1, 1=target_verify, 2=mtp_step0, 3=mtp_chain
        int32_t slot    = -1;
        int32_t T       = 0;
        int32_t k_cand  = 0;
        int32_t calls   = 0;
        void *  exec[2] = {nullptr, nullptr};
    };

    captured_graph & get_graph_entry(int32_t kind, int32_t slot, int32_t T, int32_t k_cand);
    void             release_graphs();

    bool run_blocks_impl(bool is_batch, int32_t slot, int32_t pos_start,
                         const int32_t * slots, const int32_t * pos_starts,
                         int32_t T, bool fuse_final_readout, const int32_t * gdp_write_slots,
                         bool use_graph_ctrl, std::string & err,
                         int32_t blk_begin = 0, int32_t blk_end = -1, bool use_dec_streams = false,
                         int32_t U = 1, int32_t W0 = 0);

    bool finish_standalone_chunk(int32_t slot, int32_t pos_start, const int32_t * tokens, int32_t T,
                                 bool want_logits, const sample_params & samp, int64_t samp_pos,
                                 bool fuse_readout, bool use_dec_streams,
                                 bool mtp_prefill_cache, int32_t next_chunk_first_tok,
                                 bool rewrite_prev_mtp_kv,
                                 back_step_out & out, std::string & err);

    stage_config                cfg_{};
    box_weights                 weights_;
    state_pool                  pool_;
    fn::xchg::mnfl::tp_p2p      tp_;
    std::array<card_scratch, 2> sc_;
    int32_t *                   h_graph_toks_         = nullptr; // pinned [8]
    int32_t *                   h_graph_ctrl_         = nullptr; // pinned [96]
    std::vector<captured_graph> graphs_;
    int32_t                     total_graph_captures_ = 0;
    bool                        ready_                = false;
};

} // namespace fn::mnfl::runtime
