#pragma once

// MNFL SM70 Volta Linear Primitives (MXFP8, Q8_0, Q6_K, BF16):
// Decode / Verify (T <= 8): multi-row warp-cooperative GEMV reading weights once across all T tokens.
// Prefill (T > 8): Volta mma.sync.aligned.m8n8k4 FP16 Tensor Core GEMM with FP32 accumulation.
// Dense / Shared FFN clamped_relu2 + TP2 FFN & MTP Megatron entry helpers.
// Pure C++17 header (zero <cuda_*.h> includes).

#include "fn/mnfl/config.h"
#include "fn/mnfl/loader/weights.h"
#include "fn/xchg/tp_p2p.h"

#include <cstdint>
#include <string>

namespace fn::mnfl {

enum class gemm_mode : uint8_t {
    auto_select = 0, // T <= 8 -> GEMV; T > 8 -> Volta m8n8k4 Tensor Core GEMM
    force_gemv  = 1, // Always use FP32 GEMV (exact FP32 compute, e.g. router gate or parity tests)
    force_tc    = 2, // Always use Volta m8n8k4 Tensor Core GEMM (for GEMV vs TC consistency tests)
};

// Part 1: 6-rung Volta SM70 TC GEMM ladder plan (pure C++, CPU unit-testable).
struct tc_ladder_plan {
    int32_t rung   = 0;   // 0:(8,128), 1:(16,128), 2:(32,128), 3:(64,128), 4:(128,128), 5:(128,256)
    int32_t bm     = 8;
    int32_t bn     = 128;
    int32_t tiles  = 1;
    int32_t splits = 1;   // ordered deterministic split-K in 1..16
};

// Choose tile rung and split-K count for (M, N, K) with K % 32 == 0.
// Optional max_ws_floats caps tiles * splits * bm * bn <= max_ws_floats (0 = uncapped).
tc_ladder_plan choose_tc_ladder_plan(int32_t M, int32_t N, int32_t K, int64_t max_ws_floats = 0);

// Reusable per-card prefill scratch registered by stage_runner (avoids per-call allocations; CUDA-graph safe).
struct prefill_scratch_view {
    uint16_t * d_w16         = nullptr; // [w16_elems] FP16 (e.g. 9216 * 3072 = 54 MiB)
    int64_t    w16_elems     = 0;
    float *    d_w_row_scale = nullptr; // [w_rows_cap] F32 (e.g. 9216)
    int32_t    w_rows_cap    = 0;
    uint16_t * d_x16         = nullptr; // [x16_elems] FP16 (e.g. 2048 * 6144 = 24 MiB)
    int64_t    x16_elems     = 0;
    float *    d_x_row_scale = nullptr; // [x_rows_cap] F32 (e.g. 2048)
    int32_t    x_rows_cap    = 0;
};

void set_prefill_scratch(int32_t dev, const prefill_scratch_view & view);
void clear_prefill_scratch(int32_t dev);
void set_prefill_scratch(int32_t dev, void * stream, const prefill_scratch_view & view);
void clear_prefill_scratch(int32_t dev, void * stream);

// Pre-prepared QPN activation descriptor (1 <= T <= 8, linear K order, produced in-register by upstream norms/epilogues).
struct qpn_prepped {
    const uint16_t * x_fp16  = nullptr; // [K/32, 8, 32] uint16_t
    const float *    x_scale = nullptr; // [K/32, 8] float
    int32_t          T       = 0;
    int32_t          K       = 0;

    bool valid(int32_t want_T, int32_t want_K) const {
        return x_fp16 != nullptr && x_scale != nullptr && T == want_T && K == want_K && want_T > 0 && want_T <= 8;
    }
};

// Optional fused QPN epilogue output for QPN GEMV (eliminates standalone qpn_prep before downstream linear/MoE W1).
struct qpn_out_view {
    uint16_t * x_fp16    = nullptr; // [N/32, 8, 32] uint16_t
    float *    x_scale   = nullptr; // [N/32, 8] float
    bool       perm_e2m1 = false;   // true -> {0,4,1,5,2,6,3,7} order for bundled MXFP4 W1
};

// E13 once-per-input FP32 -> FP16 + exact power-of-two per-row scale prep (K % 32 == 0).
bool launch_prequant_x_fp16(int32_t dev, const float * d_x, int32_t rows, int32_t cols,
                            uint16_t * d_x16, float * d_x_scale, void * stream, std::string & err);

// In-place F32 vector add: dst[i] += src[i].
bool launch_vec_add_f32(int32_t dev, float * d_dst, const float * d_src, int64_t n_elems,
                        void * stream, std::string & err);

// Y [T, N] = X [T, K] @ W^T [N, K] (output in FP32; optional accum_out adds into d_out, optional prepped skips qpn_prep).
// Optional fuse_clamped_relu2 applies Dense/Shared FFN clamped_relu2 epilogue in-register before store.
bool launch_linear_mxfp8(int32_t dev, const float * d_x, const mxfp8_mat & w, int32_t n_tokens,
                         float * d_out, void * stream, std::string & err,
                         gemm_mode mode = gemm_mode::auto_select, bool fuse_clamped_relu2 = false,
                         bool accum_out = false, const qpn_prepped * prepped = nullptr,
                         const qpn_out_view * qpn_out = nullptr);

bool launch_linear_quant(int32_t dev, const float * d_x, const quant_mat & w, int32_t n_tokens,
                         float * d_out, void * stream, std::string & err,
                         gemm_mode mode = gemm_mode::auto_select, bool accum_out = false,
                         const qpn_prepped * prepped = nullptr, const qpn_out_view * qpn_out = nullptr);

bool launch_linear_f16(int32_t dev, const float * d_x, const uint16_t * d_w_f16,
                       int32_t rows, int32_t cols, int32_t n_tokens,
                       float * d_out, void * stream, std::string & err,
                       gemm_mode mode = gemm_mode::auto_select, bool accum_out = false,
                       const qpn_prepped * prepped = nullptr);

// Dense / Shared FFN activation (mlp.py:33-35):
// clamped = clamp_scale * tanh(x / clamp_scale)
// r = max(0, clamped)
// out = round_bf16(r * r) (squared in FP32 BEFORE BF16 cast, stored as F32 for linear input)
bool launch_dense_clamped_relu2(int32_t dev, const float * d_in, float * d_out, int64_t n_elems,
                                float scale, void * stream, std::string & err);

// Local TP2 Dense / Shared FFN on two cards WITHOUT final all-reduce (writes TP2 partial d_out[c] [T, 3072]).
// Optional x_prepped[2] & qpn_mid[2] eliminate all qpn_prep launches and d_mid HBM traffic on T <= 8!
bool run_tp2_dense_ffn_local(const int32_t devs[2], const float * const d_x[2],
                             const mxfp8_mat * const w1[2], const mxfp8_mat * const w2[2],
                             int32_t n_tokens, float * const d_mid[2], float * const d_out[2],
                             void * const streams[2], std::string & err,
                             gemm_mode mode = gemm_mode::auto_select,
                             const qpn_prepped * const x_prepped[2] = nullptr,
                             const qpn_out_view * const qpn_mid[2] = nullptr);

// Full TP2 Dense / Shared FFN on two cards:
// mid = dense_clamped_relu2(x @ w1^T) -> out = mid @ w2^T -> tp_p2p::all_reduce_f32(p2p_channel)
// d_mid[2] scratch must hold [T * w1.rows] floats per card.
bool run_tp2_dense_ffn(const int32_t devs[2], const float * const d_x[2],
                       const mxfp8_mat * const w1[2], const mxfp8_mat * const w2[2],
                       int32_t n_tokens, float * const d_mid[2], float * const d_out[2],
                       void * const streams[2], fn::xchg::mnfl::tp_p2p & p2p, int32_t p2p_channel,
                       std::string & err, gemm_mode mode = gemm_mode::auto_select,
                       const qpn_prepped * const x_prepped[2] = nullptr,
                       const qpn_out_view * const qpn_mid[2] = nullptr);

// Full TP2 MTP Megatron entry (mtp.py:283-288):
// rank 0: e_norm = RMSNorm(next_emb, mtp_norm_e) -> mtp_linear @ e_norm
// rank 1: h_norm = RMSNorm(hidden_h, mtp_norm_h) -> mtp_linear @ h_norm
// tp_p2p::all_reduce_f32 -> identical x0 [T, 3072] on both cards.
// d_norm_scratch[2] must hold [T * 3072] floats per card.
bool run_tp2_mtp_entry(const int32_t devs[2], const mtp_weights_dev * const mtp[2],
                       const float * d_next_emb_rank0, const float * d_hidden_h_rank1,
                       int32_t n_tokens, float * const d_norm_scratch[2], float * const d_x0_out[2],
                       void * const streams[2], fn::xchg::mnfl::tp_p2p & p2p, int32_t p2p_channel,
                       std::string & err, gemm_mode mode = gemm_mode::auto_select,
                       const qpn_out_view * const qpn_norm[2] = nullptr);

} // namespace fn::mnfl
