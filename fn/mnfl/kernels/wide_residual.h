#pragma once

// MNFL Wide Residual (3-stream), RMSNorm, TP2 Embedding Init, and MTP Megatron Glue.
// Pure C++17 header (zero <cuda_*.h> includes).

#include "fn/mnfl/config.h"
#include "fn/mnfl/loader/weights.h"
#include "fn/xchg/tp_p2p.h"

#include <cstdint>
#include <string>

namespace fn::mnfl {

enum class stream_dtype : uint8_t {
    f32  = 0,
    bf16 = 1,
};

// Optional parameters for fused wide-residual write + up to two read+RMSNorms.
struct wide_step_params {
    int32_t      n_tokens              = 0;
    stream_dtype s_dtype               = stream_dtype::f32;
    const void * streams_in            = nullptr; // [T, 3, 3072] (float or uint16_t BF16)
    void *       streams_out           = nullptr; // [T, 3, 3072] (may alias streams_in when writing)

    // Optional WRITE (enabled when update != nullptr)
    const float * update               = nullptr; // [T, 3072] F32
    const float * extra_update         = nullptr; // optional [T, 3072] F32 (e.g. shared_out)
    const float * write_logit          = nullptr; // [3] F32
    const float * retention_logit      = nullptr; // [3] F32

    // Optional READ1 (enabled when read1_logit != nullptr && norm1_weight != nullptr && (out1 != nullptr || qpn1_fp16 != nullptr))
    const float *    read1_logit       = nullptr; // [3] F32
    const float *    norm1_weight      = nullptr; // [3072] F32
    float *          out1              = nullptr; // [T, 3072] F32
    uint16_t *       qpn1_fp16         = nullptr; // optional [96, 8, 32] QPN FP16 (T <= 8)
    float *          qpn1_scale        = nullptr; // optional [96, 8] QPN scale (T <= 8)

    // Optional READ2 (shortcut_moe_pos1 dual readout over the same post-write streams)
    const float *    read2_logit       = nullptr; // [3] F32
    const float *    norm2_weight      = nullptr; // [3072] F32
    float *          out2              = nullptr; // [T, 3072] F32
    uint16_t *       qpn2_fp16         = nullptr; // optional [96, 8, 32] QPN FP16 (T <= 8)
    float *          qpn2_scale        = nullptr; // optional [96, 8] QPN scale (T <= 8)

    // Optional max-abs stream magnitude tracker (device uint32_t storing ordered float bits; caller zeros)
    uint32_t * max_abs_bits            = nullptr;
    float      eps                     = norm_eps;
    float      max_forget              = wide_residual_max_forget;
    bool       cast_read_factor_bf16   = true; // matches wide_residual.py:196 & gen_m1_ref.py:127
};

// Local card embedding lookup into F32 [T, 3072]: tok_embeddings is native FP16 (__half bits).
bool launch_embed_local_f32(int32_t dev, int32_t tp_rank, const uint16_t * tok_embeddings_f16,
                            const int32_t * d_token_ids, int32_t n_tokens, float * d_out_f32,
                            void * stream, std::string & err);

// Repeat F32 [T, 3072] embeddings 3x into initial wide residual streams [T, 3, 3072] (F32 or BF16).
bool launch_streams_init_from_embed(int32_t dev, const float * d_embed_f32, int32_t n_tokens,
                                    stream_dtype s_dtype, void * d_streams_out,
                                    void * stream, std::string & err);

// Full TP2 embedding lookup + P2P all-reduce (writes identical [T, 3072] F32 on both cards).
bool run_tp2_embed_f32(const int32_t devs[2], const uint16_t * const tok_emb_f16[2],
                       const int32_t * const d_token_ids[2], int32_t n_tokens,
                       float * const d_out_f32[2], void * const streams[2],
                       fn::xchg::mnfl::tp_p2p & p2p, int32_t p2p_channel, std::string & err);

// Fused Wide Residual write + single/dual read + RMSNorm (+ optional QPN prep) on one card.
bool launch_wide_residual_step(int32_t dev, const wide_step_params & p, void * stream, std::string & err);

// Fused TP2 Sentinel P2P All-Reduce(update) + Wide Residual write + single/dual read + RMSNorm + QPN prep (1 <= T <= 8).
// Replaces sentinel_ar_f32 + wide_residual_step + 1..2 qpn_prep with ONE 12*T-CTA kernel per card!
// Falls back cleanly to tp.all_reduce_f32 + launch_wide_residual_step when T > 8 or !tp.peer_access.
bool run_tp2_wide_residual_p2p_step(const int32_t devs[2], const wide_step_params p[2],
                                    void * const streams[2], fn::xchg::mnfl::tp_p2p & tp, int32_t tp_ch,
                                    std::string & err);

// Standalone RMSNorm(x [T, D], weight_f32 [D], eps) -> out [T, out_cols] F32 (+ optional QPN prep for T <= 8).
// When out_col_count > 0, writes only columns [out_col_offset .. out_col_offset + out_col_count) (e.g. TP2 sharded up_proj!).
bool launch_rms_norm_f32(int32_t dev, const float * d_in, const float * d_weight_f32,
                         int32_t n_tokens, int32_t hidden_dim, float eps, float * d_out,
                         void * stream, std::string & err,
                         int32_t out_col_offset = 0, int32_t out_col_count = 0,
                         uint16_t * qpn_fp16 = nullptr, float * qpn_scale = nullptr);

// Fused residual add + RMSNorm (+ optional QPN prep for T <= 8) for single-stream MTP:
// res_out = residual + delta (+ extra_delta if non-null)
// norm_out = RMSNorm(res_out, weight_f32, eps)
// res_out may alias residual (in-place) or be null if only norm_out is needed.
bool launch_residual_add_rms_norm_f32(int32_t dev, const float * d_residual, const float * d_delta,
                                      const float * d_extra_delta, const float * d_weight_f32,
                                      int32_t n_tokens, int32_t hidden_dim, float eps,
                                      float * d_res_out, float * d_norm_out,
                                      void * stream, std::string & err,
                                      uint16_t * qpn_fp16 = nullptr, float * qpn_scale = nullptr);

// Hardware FP16 + per-token E8M0 PP2 boundary pack/unpack for T > 4:
// Layout in d_packed: [T * wide_dim x uint16_t (FP16)] followed by [T x uint32_t (E8M0 exponent 1..253)].
// Total bytes = T * (wide_dim * 2 + 4) = 18,436 B/tok (16B-aligned FP16 payload).
bool launch_streams_pack_f16_e8m0(int32_t dev, const float * d_streams_f32, int32_t n_tokens,
                                  uint8_t * d_packed, void * stream, std::string & err);
bool launch_streams_unpack_f16_e8m0(int32_t dev, const uint8_t * d_packed, int32_t n_tokens,
                                    float * d_streams_f32, void * stream, std::string & err);

// /7: Device-driven slot scatter/gather for d_mtp_h ([n_slots * 4, 3072]) using d_graph_ctrl[64..79] & [u*8+1].
// to_pool=true: d_flat[t] -> d_mtp_h[slot_u * 4 + t_local]; to_pool=false: d_mtp_h[slot_u * 4 + t_local] -> d_flat[t].
bool launch_mtp_h_copy_ctrl(int32_t dev, float * d_mtp_h_base, float * d_flat_buf,
                            const int32_t * d_graph_ctrl, int32_t W0, int32_t T_total,
                            bool to_pool, void * stream, std::string & err);

// Gather U anchor rows (last row of each user u in 0..U-1 from d_graph_ctrl[80+u]+d_graph_ctrl[88+u]-1)
// from d_src into contiguous d_dst[0..U-1] in 1 launch (zero-recapture Graph-safe for U=2..4!).
bool launch_gather_anchor_rows_ctrl(int32_t dev, const float * d_src, const int32_t * d_graph_ctrl,
                                    int32_t U, float * d_dst, void * stream, std::string & err);

} // namespace fn::mnfl
