#pragma once

// MNFL: hard-specialized compile-time geometry for mistralai/NemoChonk-Nano-95B-A7B-Preview.
// Pure C++17 header — zero CUDA headers, zero template combinatorics across architectures.

#include <array>
#include <cstddef>
#include <cstdint>

namespace fn::mnfl {

// Canonical checkpoint location (identical symlink on Node B and Node A)
inline constexpr const char * default_model_dir = "/path/to/models/NemoChonk-Nano-95B-A7B-Preview";
inline constexpr const char * model_name        = "NemoChonk-Nano-95B-A7B-Preview";

// Global trunk dimensions
inline constexpr int32_t dim                = 3072;
inline constexpr int32_t vocab_size         = 262144;
inline constexpr int32_t max_position_embd  = 1048576;
inline constexpr int32_t n_sublayers        = 72;
inline constexpr int32_t n_blocks           = 40;
inline constexpr int32_t default_pp_split   = 22; // Node A front: 0..21 (22 blocks); Node B back: 22..39 (18 blocks) + MTP
inline constexpr int32_t tp_size            = 2;
inline constexpr int32_t vocab_half         = vocab_size / tp_size; // 131,072

// Exact hybrid pattern (72 sublayers -> 40 fused blocks)
inline constexpr char hybrid_layer_pattern[n_sublayers + 1] =
    "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";

// Norms and Wide Residual (3 streams)
inline constexpr float   norm_eps                 = 1e-5f;
inline constexpr float   indexer_norm_eps         = 1e-6f;
inline constexpr int32_t num_residual_streams     = 3;
inline constexpr int32_t wide_dim                 = num_residual_streams * dim; // 9,216
inline constexpr float   wide_residual_max_forget = 0.1f;

// Gated DeltaProduct (GDP) linear-attention mixers ('M', 32 blocks)
inline constexpr int32_t gdp_n_qk_heads      = 24;
inline constexpr int32_t gdp_n_v_heads       = 24;
inline constexpr int32_t gdp_local_qk_heads  = gdp_n_qk_heads / tp_size; // 12/card
inline constexpr int32_t gdp_local_v_heads   = gdp_n_v_heads / tp_size;  // 12/card
inline constexpr int32_t gdp_qk_dim          = 128;
inline constexpr int32_t gdp_v_dim           = 64;
inline constexpr int32_t gdp_conv_kernel     = 4;
inline constexpr int32_t gdp_num_householder = 3;
inline constexpr int32_t gdp_q_dim           = gdp_n_qk_heads * gdp_qk_dim;                         // 3,072
inline constexpr int32_t gdp_k_dim           = gdp_n_qk_heads * gdp_num_householder * gdp_qk_dim;   // 9,216
inline constexpr int32_t gdp_v_dim_tot       = gdp_n_v_heads * gdp_num_householder * gdp_v_dim;     // 4,608
inline constexpr int32_t gdp_o_dim           = gdp_n_v_heads * gdp_v_dim;                           // 1,536
inline constexpr int32_t gdp_conv_dim        = gdp_q_dim + gdp_k_dim + gdp_v_dim_tot;               // 16,896
inline constexpr int32_t gdp_qkv_gate_dim    = gdp_conv_dim + gdp_o_dim;                            // 18,432
inline constexpr int32_t gdp_decay_beta_dim  = gdp_n_v_heads * (1 + gdp_num_householder);           // 96
inline constexpr int32_t gdp_local_q_dim     = gdp_q_dim / tp_size;                                 // 1,536
inline constexpr int32_t gdp_local_k_dim     = gdp_k_dim / tp_size;                                 // 4,608
inline constexpr int32_t gdp_local_v_dim_tot = gdp_v_dim_tot / tp_size;                             // 2,304
inline constexpr int32_t gdp_local_o_dim     = gdp_o_dim / tp_size;                                 // 768
inline constexpr int32_t gdp_local_conv_dim  = gdp_conv_dim / tp_size;                              // 8,448
inline constexpr int32_t gdp_local_qkv_gate  = gdp_qkv_gate_dim / tp_size;                          // 9,216
inline constexpr int32_t gdp_local_db_dim    = gdp_decay_beta_dim / tp_size;                        // 48

// Sparse MQA NoPE attention + DSA Indexer ('*', 8 trunk blocks + 1 MTP block)
inline constexpr int32_t attn_n_q_heads     = 16;
inline constexpr int32_t attn_local_q_heads = attn_n_q_heads / tp_size; // 8/card
inline constexpr int32_t attn_n_kv_heads    = 1;                        // TP2-replicated
inline constexpr int32_t attn_head_dim      = 256;
inline constexpr int32_t attn_q_dim         = attn_n_q_heads * attn_head_dim;       // 4,096
inline constexpr int32_t attn_local_q_dim   = attn_local_q_heads * attn_head_dim;   // 2,048
inline constexpr int32_t attn_kv_dim        = attn_n_kv_heads * attn_head_dim;      // 256
inline constexpr int32_t attn_local_qkv_dim = attn_local_q_dim + 2 * attn_kv_dim;   // 2,560 ([wq; wk; wv])
inline constexpr int32_t index_topk         = 2048;
inline constexpr int32_t index_n_heads      = 4;
inline constexpr int32_t index_head_dim     = 128;
inline constexpr int32_t index_q_dim        = index_n_heads * index_head_dim; // 512
inline constexpr int32_t index_kw_dim       = index_head_dim + index_n_heads; // 132 (merged idx_wk + idx_weights_proj)
inline constexpr int32_t fp8_kv_row_bytes   = 528;                            // 256B K + 256B V + 4x F32 pow2 scales
inline constexpr int32_t fp8_idx_row_bytes  = 132;                            // 128B K e4m3 + 4B UE8M0/F32 scale

// Dense FFN ('-', 4 blocks) & Latent Shortcut MoE ('E', 28 trunk blocks + 1 MTP block)
inline constexpr int32_t dense_inter       = 12288;
inline constexpr int32_t dense_local_inter = dense_inter / tp_size; // 6,144/card
inline constexpr int32_t moe_latent        = 768;
inline constexpr int32_t moe_local_latent  = moe_latent / tp_size; // 384/card (TP2 column-sharded up_proj)
inline constexpr int32_t moe_n_experts     = 512;
inline constexpr int32_t moe_top_k         = 10;
inline constexpr int32_t moe_inter         = 4096;
inline constexpr int32_t moe_local_inter   = moe_inter / tp_size; // 2,048/card
inline constexpr int32_t moe_n_shared      = 1;
inline constexpr float   moe_routed_scale  = 3.16f;
inline constexpr float   clamp_scale       = 16.0f;

// MXFP4 / MXFP8 / Q8_0 / Q6_K block sizing
inline constexpr int32_t mx_group          = 32;
inline constexpr int32_t mxfp4_w1_cols_u8  = moe_latent / 2;              // 384 bytes/row
inline constexpr int32_t mxfp4_w1_sc_cols  = moe_latent / mx_group;       // 24 bytes/row
inline constexpr int32_t mxfp4_w2_cols_u8  = moe_inter / 2;               // 2,048 bytes/row
inline constexpr int32_t mxfp4_w2_sc_cols  = moe_inter / mx_group;        // 128 bytes/row
inline constexpr int32_t mxfp4_w2_local_u8 = moe_local_inter / 2;         // 1,024 bytes/row (TP2 shard)
inline constexpr int32_t mxfp4_w2_local_sc = moe_local_inter / mx_group;  // 64 bytes/row (TP2 shard)
// Bundled 32x32 MXFP4 tile: 32*16 = 512B E2M1 codes + 32B E8M0 scales = 544B (32B-aligned, 0 extra VRAM)
inline constexpr int32_t mxfp4_tile_dim         = 32;
inline constexpr int32_t mxfp4_tile_data_bytes  = mxfp4_tile_dim * (mxfp4_tile_dim / 2); // 512
inline constexpr int32_t mxfp4_tile_scale_bytes = mxfp4_tile_dim;                        // 32
inline constexpr int32_t mxfp4_tile_bytes       = mxfp4_tile_data_bytes + mxfp4_tile_scale_bytes; // 544
inline constexpr int32_t mxfp4_w1_rt            = moe_local_inter / mxfp4_tile_dim;      // 64
inline constexpr int32_t mxfp4_w1_kt            = moe_latent / mxfp4_tile_dim;           // 24
inline constexpr int32_t mxfp4_w2_rt            = moe_latent / mxfp4_tile_dim;           // 24
inline constexpr int32_t mxfp4_w2_kt            = moe_local_inter / mxfp4_tile_dim;      // 64
inline constexpr int64_t mxfp4_w1_expert_bytes  = int64_t{mxfp4_w1_rt} * mxfp4_w1_kt * mxfp4_tile_bytes; // 835,584
inline constexpr int64_t mxfp4_w2_expert_bytes  = int64_t{mxfp4_w2_rt} * mxfp4_w2_kt * mxfp4_tile_bytes; // 835,584
static_assert(mxfp4_w1_expert_bytes == int64_t{moe_local_inter} * (mxfp4_w1_cols_u8 + mxfp4_w1_sc_cols), "w1 zero VRAM overhead");
static_assert(mxfp4_w2_expert_bytes == int64_t{moe_latent} * (mxfp4_w2_local_u8 + mxfp4_w2_local_sc), "w2 zero VRAM overhead");
inline constexpr int32_t q8_0_group        = 32;
inline constexpr int32_t q8_0_block_bytes  = 34; // 2B FP16 scale + 32B int8
inline constexpr int32_t q6_k_group        = 256;
inline constexpr int32_t q6_k_block_bytes  = 210; // 128B ql + 64B qh + 16B scales + 2B FP16 d

// Native MTP (depth=3, 1 single-stream block: Sparse MQA + Latent Shortcut MoE)
inline constexpr int32_t mtp_n_layers     = 1;
inline constexpr int32_t mtp_depth        = 3;
inline constexpr int32_t mtp_linear_in    = 2 * dim; // 6,144
inline constexpr int32_t mtp_linear_out   = dim;     // 3,072
inline constexpr bool    mtp_shortcut_moe = true;
inline constexpr bool    mtp_fp8_indexer  = true;
inline constexpr bool    mtp_fp8_kv_cache = false; // FP16 KV on the 1 MTP layer

// Counts verified directly against params.json & consolidated safetensors
inline constexpr int32_t n_gdp_blocks     = 32;
inline constexpr int32_t n_attn_blocks    = 8;
inline constexpr int32_t n_moe_blocks     = 28;
inline constexpr int32_t n_dense_blocks   = 4;
inline constexpr int32_t n_none_blocks    = 8;
inline constexpr int32_t n_mxfp8_linears  = 112; // 9*5 SparseMQA + 4*2 Dense + 29*2 Shared + 1 mtp_linear
inline constexpr int32_t ckpt_total_tensors   = 60861;
inline constexpr int32_t ckpt_vision_tensors  = 276;
inline constexpr int32_t ckpt_text_tensors    = 60585;

enum class mixer_kind : uint8_t { gdp = 0, sparse_mqa = 1 };
enum class ffn_kind : uint8_t { none = 0, dense = 1, moe = 2 };

struct block_spec {
    int32_t    block_idx      = -1;
    int32_t    mixer_sublayer = -1; // sublayer index in 0..71 ('M' or '*')
    int32_t    ffn_sublayer   = -1; // sublayer index in 0..71 ('-' or 'E'), or -1 if none
    mixer_kind mixer          = mixer_kind::gdp;
    ffn_kind   ffn            = ffn_kind::none;
    int32_t    gdp_idx        = -1; // 0..31 if gdp
    int32_t    attn_idx       = -1; // 0..7 if sparse_mqa
    int32_t    moe_idx        = -1; // 0..27 if moe
    int32_t    dense_idx      = -1; // 0..3 if dense
};

struct pattern_layout {
    std::array<block_spec, n_blocks>    blocks{};
    std::array<int32_t, n_sublayers>    sublayer_to_block{};
    std::array<bool, n_sublayers>       sublayer_is_mixer{};
    int32_t                             num_blocks = 0;
    int32_t                             num_gdp    = 0;
    int32_t                             num_attn   = 0;
    int32_t                             num_moe    = 0;
    int32_t                             num_dense  = 0;
    int32_t                             num_none   = 0;
};

constexpr pattern_layout make_pattern_layout() {
    pattern_layout out{};
    int32_t b = -1;
    for (int32_t s = 0; s < n_sublayers; ++s) {
        const char ch = hybrid_layer_pattern[s];
        if (ch == 'M' || ch == '*') {
            ++b;
            block_spec & bs = out.blocks[static_cast<size_t>(b)];
            bs.block_idx = b;
            bs.mixer_sublayer = s;
            bs.ffn_sublayer = -1;
            bs.mixer = (ch == 'M') ? mixer_kind::gdp : mixer_kind::sparse_mqa;
            bs.ffn = ffn_kind::none;
            if (ch == 'M') {
                bs.gdp_idx = out.num_gdp++;
            } else {
                bs.attn_idx = out.num_attn++;
            }
            out.sublayer_to_block[static_cast<size_t>(s)] = b;
            out.sublayer_is_mixer[static_cast<size_t>(s)] = true;
        } else {
            block_spec & bs = out.blocks[static_cast<size_t>(b)];
            bs.ffn_sublayer = s;
            bs.ffn = (ch == 'E') ? ffn_kind::moe : ffn_kind::dense;
            if (ch == 'E') {
                bs.moe_idx = out.num_moe++;
            } else {
                bs.dense_idx = out.num_dense++;
            }
            out.sublayer_to_block[static_cast<size_t>(s)] = b;
            out.sublayer_is_mixer[static_cast<size_t>(s)] = false;
        }
    }
    out.num_blocks = b + 1;
    for (int32_t i = 0; i < out.num_blocks; ++i) {
        if (out.blocks[static_cast<size_t>(i)].ffn == ffn_kind::none) {
            ++out.num_none;
        }
    }
    return out;
}

inline constexpr pattern_layout nano_layout = make_pattern_layout();

static_assert(nano_layout.num_blocks == n_blocks, "72 sublayers must fold into 40 blocks");
static_assert(nano_layout.num_gdp == n_gdp_blocks, "32 GDP blocks");
static_assert(nano_layout.num_attn == n_attn_blocks, "8 Sparse MQA blocks");
static_assert(nano_layout.num_moe == n_moe_blocks, "28 Latent Shortcut MoE blocks");
static_assert(nano_layout.num_dense == n_dense_blocks, "4 Dense FFN blocks");
static_assert(nano_layout.num_none == n_none_blocks, "8 mixer-only blocks");
static_assert(dim % mx_group == 0 && moe_latent % mx_group == 0 && moe_local_inter % mx_group == 0,
              "MX group divisibility");
static_assert(dim % q6_k_group == 0 && gdp_local_o_dim % q8_0_group == 0,
              "Q8_0 and Q6_K group divisibility");
static_assert(nano_layout.blocks[0].mixer == mixer_kind::gdp && nano_layout.blocks[0].ffn == ffn_kind::dense,
              "block 0 is GDP + Dense FFN");
static_assert(nano_layout.blocks[2].mixer == mixer_kind::gdp && nano_layout.blocks[2].ffn == ffn_kind::none,
              "block 2 is GDP-only");
static_assert(nano_layout.blocks[3].mixer == mixer_kind::sparse_mqa && nano_layout.blocks[3].ffn == ffn_kind::moe,
              "block 3 is Sparse MQA + Latent Shortcut MoE");

} // namespace fn::mnfl
