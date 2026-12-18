#pragma once

// MNFL M1B: Householder-3 Gated DeltaProduct (GDP) linear attention + 4-slot MTP verify state ring.
// Pure C++17 header (ZERO <cuda_*.h> includes).

#include "fn/mnfl/config.h"
#include "fn/mnfl/kernels/dense_gemm.h"
#include "fn/mnfl/loader/weights.h"
#include "fn/xchg/tp_p2p.h"

#include <cstdint>
#include <string>

namespace fn::mnfl::kernels {

inline constexpr int32_t gdp_verify_slots = 4; // [seq, 0..3] for MTP depth=3 (1..4 verify tokens)

// Per-card (12 local heads) GDP state pool holding 4 verify slots per sequence.
struct gdp_state_pool {
    int32_t dev        = -1;
    int32_t max_seqs   = 0;
    float * ssm_state  = nullptr; // [max_seqs, 4, 12, 64, 128] FP32
    float * conv_state = nullptr; // [max_seqs, 4, 8448, 3] FP32

    gdp_state_pool() = default;
    ~gdp_state_pool() { release(); }
    gdp_state_pool(const gdp_state_pool &) = delete;
    gdp_state_pool & operator=(const gdp_state_pool &) = delete;

    bool init(int32_t device, int32_t n_seqs, std::string & err);
    void release();
    bool reset_seq(int32_t seq, void * stream, std::string & err);

    static constexpr int64_t ssm_slot_elems  = int64_t{gdp_local_v_heads} * gdp_v_dim * gdp_qk_dim; // 98,304
    static constexpr int64_t conv_slot_elems = int64_t{gdp_local_conv_dim} * (gdp_conv_kernel - 1); // 25,344

    float * ssm_ptr(int32_t seq, int32_t slot) const {
        return ssm_state + (int64_t{seq} * gdp_verify_slots + slot) * ssm_slot_elems;
    }
    float * conv_ptr(int32_t seq, int32_t slot) const {
        return conv_state + (int64_t{seq} * gdp_verify_slots + slot) * conv_slot_elems;
    }
};

// Per-card workspace for GDP projections & intermediates.
struct gdp_workspace {
    int32_t dev          = -1;
    int32_t max_tokens   = 0;
    int32_t wy_max_chunks = 0;
    float * qkv_gate     = nullptr; // [max_tokens, 9216]
    float * conv_silu    = nullptr; // [max_tokens, 8448]
    float * decay_beta   = nullptr; // [max_tokens, 48]
    float * core_out     = nullptr; // [max_tokens, 768]
    float *    o_normed      = nullptr; // [max_tokens, 768]
    float *    wy_buf        = nullptr; // [wy_max_chunks * 12 * wy_item_floats] (allocated when max_tokens >= 32)
    uint16_t * qpn_o_fp16    = nullptr; // [24 * 8 * 32] uint16_t source-fused wo QPN prep (~12 KiB)
    float *    qpn_o_scale   = nullptr; // [24 * 8] float (~0.8 KiB)
    bool       owns_bulk     = true;

    gdp_workspace() = default;
    ~gdp_workspace() { release(); }
    gdp_workspace(const gdp_workspace &) = delete;
    gdp_workspace & operator=(const gdp_workspace &) = delete;

    static size_t arena_head_bytes(int32_t max_toks);
    static size_t arena_total_bytes(int32_t max_toks, size_t scratch_off);
    bool init(int32_t device, int32_t max_toks, std::string & err);
    bool init_aliased(int32_t device, int32_t max_toks, uint8_t * arena, size_t arena_cap,
                      size_t scratch_off, std::string & err);
    void release();
};

// Single-card local GDP forward pass (produces TP2 partial out_partial [T, 3072] FP32 before all-reduce).
// Modes:
// Prefill / single-step decode (write_slots == nullptr): reads state from `read_slot`, writes final state to `out_slot`.
// MTP Verify (write_slots != nullptr, 1 <= T <= 4): reads state from `read_slot`, writes token t's post-u=2
// (ssm_state, conv_state) into `write_slots[t]` so accepting a in {1..T} commits in O(1) via active_slot = write_slots[a-1].
// Optional d_graph_ctrl (unified 32-int control block, 8 ints per user u in {0, 1}:
// [u*8+0]=pos_start, [u*8+1]=slot_id, [u*8+2]=read_slot, [u*8+3]=out_slot, [u*8+4..7]=write_slots[0..3])
// enables zero-recapture CUDA Graph replay across all 8 slots and all 28 U=2 slot pairs .
// When U == 2, T = 2 * W (W in 1..4, T <= 8) and d_graph_ctrl must be non-null.
bool gdp_forward_card(int32_t dev, const gdp_weights_dev & w, const gdp_state_pool & pool,
                      const gdp_workspace & ws, const float * d_x_norm, float * d_out_partial,
                      int32_t T, int32_t seq, int32_t read_slot, int32_t out_slot,
                      const int32_t * write_slots, void * stream, std::string & err,
                      const int32_t * d_graph_ctrl = nullptr,
                      const qpn_prepped * x_prepped = nullptr,
                      int32_t U = 1);

// Dual-card TP2 GDP forward pass (runs both cards + tp_p2p channel-0 all-reduce so d_out0 == d_out1 == full [T, 3072]).
bool gdp_forward_tp2(const gdp_weights_dev & w0, const gdp_weights_dev & w1,
                     const gdp_state_pool & pool0, const gdp_state_pool & pool1,
                     const gdp_workspace & ws0, const gdp_workspace & ws1,
                     fn::xchg::mnfl::tp_p2p & tp, int32_t tp_ch,
                     const float * d_x0, const float * d_x1,
                     float * d_out0, float * d_out1,
                     int32_t T, int32_t seq, int32_t read_slot, int32_t out_slot,
                     const int32_t * write_slots, void * s0, void * s1, std::string & err,
                     const int32_t * d_graph_ctrl0 = nullptr, const int32_t * d_graph_ctrl1 = nullptr,
                     const qpn_prepped * x_prepped0 = nullptr, const qpn_prepped * x_prepped1 = nullptr,
                     int32_t U = 1);

// Multi-slot batched TP2 GDP decode (M distinct slots, 1 token/slot): reads wqkv_gate, w_decay_beta, wo ONCE across all M slots!
bool gdp_forward_batch_tp2(const gdp_weights_dev & w0, const gdp_weights_dev & w1,
                           const gdp_state_pool & pool0, const gdp_state_pool & pool1,
                           const gdp_workspace & ws0, const gdp_workspace & ws1,
                           fn::xchg::mnfl::tp_p2p & tp, int32_t tp_ch,
                           const float * d_x0, const float * d_x1,
                           float * d_out0, float * d_out1,
                           int32_t M, const int32_t * seqs, const int32_t * gdp_slots,
                           void * s0, void * s1, std::string & err,
                           const qpn_prepped * x_prepped0 = nullptr, const qpn_prepped * x_prepped1 = nullptr);

// Standalone parity helper : runs 2D conv1d + chunkwise WY HMMA.884 vs reference gdp_recur_kernel
// directly on pre-populated ws.qkv_gate + ws.decay_beta for arbitrary T >= 32 (incl. Trap A high-magnitude state).
bool gdp_prefill_parity_test_launch(int32_t dev, const gdp_weights_dev & w, const gdp_state_pool & pool,
                                    const gdp_workspace & ws, int32_t T, int32_t seq,
                                    int32_t read_slot, int32_t out_slot, bool use_wy_prefill,
                                    void * stream, std::string & err);

} // namespace fn::mnfl::kernels
