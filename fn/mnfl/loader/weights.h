#pragma once

// MNFL TP2 weight structures & direct safetensors -> GPU arena loader.
// Pure C++17 header (zero <cuda_*.h> includes).

#include "fn/mnfl/config.h"
#include "fn/mnfl/loader/manifest.h"

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace fn::mnfl {

enum class stage_role : uint8_t { front = 0, back = 1, standalone = 2 };

enum class mat_dtype : uint8_t { f16 = 0, q8_0 = 1, q6_k = 2 };

struct mxfp8_mat {
    uint8_t * data     = nullptr; // [rows, cols] E4M3FN
    uint8_t * scale    = nullptr; // [rows, cols/32] E8M0
    uint8_t * row_emax = nullptr; // [rows] peak UE8M0 exponent per output row 
    int32_t   rows     = 0;
    int32_t   cols     = 0;
};

struct quant_mat {
    uint8_t *  data     = nullptr; // planar Q8_0 int8 [rows, cols], Q6_K (210B/256), or native Volta FP16 (2B/elem)
    uint16_t * scale    = nullptr; // planar Q8_0 FP16 scales [rows, cols/32] (nullptr for Q6_K/FP16)
    float *    row_dmax = nullptr; // [rows] max FP16 block scale per output row (Q8_0 only)
    mat_dtype  dtype    = mat_dtype::q8_0;
    int32_t    rows     = 0;
    int32_t    cols     = 0;
};

struct wide_conn_dev {
    float * read_logit      = nullptr; // F32 [3]
    float * write_logit     = nullptr; // F32 [3]
    float * retention_logit = nullptr; // F32 [3]
};

struct gdp_weights_dev {
    quant_mat  wqkv_gate;             // [9216, 3072] TP2-sharded (Q8_0 default, FP16 if --fp16-gdp)
    quant_mat  wo;                    // [3072, 768] TP2-sharded (Q8_0 default, FP16 if --fp16-gdp)
    uint16_t * w_decay_beta = nullptr;// FP16 [48, 3072] ([12 decay | 36 beta], TP2-sharded)
    uint16_t * conv1d       = nullptr;// FP16 [8448, 4] ([1536 q | 4608 k | 2304 v], TP2-sharded)
    float *    a_log        = nullptr;// F32 [12] TP2-sharded
    float *    dt_bias      = nullptr;// F32 [12] TP2-sharded
    float *    o_norm       = nullptr;// F32 [768] TP2-sharded
};

struct sparse_mqa_weights_dev {
    mxfp8_mat  qkv_proj;                    // [2560, 3072] stacked [wq(2048 TP2); wk(256); wv(256)] (0 extra VRAM)
    mxfp8_mat  wo;                          // [3072, 2048] TP2-sharded
    mxfp8_mat  idx_wq_b;                    // [512, 3072] replicated
    uint16_t * idx_wk_weights     = nullptr;// FP16 [132, 3072] replicated ([128 idx_wk | 4 idx_weights_proj])
    float *    idx_q_input_weight = nullptr;// F32 [3072] replicated
    float *    idx_q_input_bias   = nullptr;// F32 [3072] replicated
    float *    idx_k_norm_weight  = nullptr;// F32 [128] replicated
    float *    idx_k_norm_bias    = nullptr;// F32 [128] replicated
};

struct dense_ffn_weights_dev {
    mxfp8_mat w1; // [6144, 3072] TP2-sharded
    mxfp8_mat w2; // [3072, 6144] TP2-sharded
};

struct moe_weights_dev {
    uint8_t *  w1_bundled       = nullptr; // U8 [512, 64, 24, 544] TP2-sharded bundled 32x32 MXFP4 (512B E2M1 + 32B E8M0)
    uint8_t *  w2_bundled       = nullptr; // U8 [512, 24, 64, 544] TP2-sharded bundled 32x32 MXFP4 (512B E2M1 + 32B E8M0)
    uint8_t *  w1_row_emax      = nullptr; // U8 [512, 2048] peak UE8M0 exponent per output row 
    uint8_t *  w2_row_emax      = nullptr; // U8 [512, 768] peak UE8M0 exponent per output row 
    mxfp8_mat  shared_w1;                  // [2048, 3072] TP2-sharded
    mxfp8_mat  shared_w2;                  // [3072, 2048] TP2-sharded
    quant_mat  down_proj;                  // Q8_0 [768, 3072] replicated
    quant_mat  up_proj;                    // Q8_0 [3072, 384] TP2 column-of-input sharded (-36 MB/card)
    uint16_t * gate             = nullptr; // FP16 [512, 3072] replicated
    float *    router_biases    = nullptr; // F32 [512] replicated
    float *    routed_norm      = nullptr; // F32 [768] replicated
    float *    shortcut_norm    = nullptr; // F32 [3072] replicated
    float *    shortcut_reader  = nullptr; // F32 [3] (trunk only; null on MTP)
};

struct block_weights_dev {
    block_spec             spec{};
    float *                attention_norm = nullptr; // F32 [3072]
    wide_conn_dev          attention_conn;
    gdp_weights_dev        gdp;
    sparse_mqa_weights_dev mqa;
    float *                ffn_norm       = nullptr; // F32 [3072]
    wide_conn_dev          ffn_conn;
    dense_ffn_weights_dev  dense;
    moe_weights_dev        moe;
};

struct mtp_weights_dev {
    float *                mtp_norm_e     = nullptr; // F32 [3072]
    float *                mtp_norm_h     = nullptr; // F32 [3072]
    float *                mtp_norm       = nullptr; // F32 [3072]
    mxfp8_mat              mtp_linear;               // [3072, 3072] TP2 col-sharded (rank 0=e, rank 1=h)
    float *                attention_norm = nullptr; // F32 [3072]
    sparse_mqa_weights_dev mqa;
    float *                ffn_norm       = nullptr; // F32 [3072]
    moe_weights_dev        moe;
};

struct card_weights {
    int32_t                        dev         = -1;
    int32_t                        tp_rank     = -1; // 0 or 1
    void *                         arena       = nullptr;
    uint64_t                       arena_bytes = 0;
    uint64_t                       used_bytes  = 0;

    std::vector<block_weights_dev> blocks; // length = block_end - block_begin
    mtp_weights_dev                mtp{};  // populated on back box only

    uint16_t *                     tok_embeddings        = nullptr; // FP16 [131072, 3072] TP2-sharded (both boxes)
    float *                        wide_residual_readout = nullptr; // F32 [3] (back only)
    float *                        final_norm            = nullptr; // F32 [3072] (back only)
    quant_mat                      output_head;                     // Q8_0/Q6_K [131072, 3072] (back only)
};

struct load_options {
    stage_role role     = stage_role::back;
    int32_t    pp_split = default_pp_split;
    int32_t    dev0     = 0;
    int32_t    dev1     = 1;
    bool       q6k_head = false; // q6k-head: Q6_K lm_head instead of Q8_0
    bool       fp16_gdp = false; // fp16-gdp: keep GDP wqkv_gate & wo in native FP16 instead of Q8_0
};

struct box_weights {
    load_options                opts{};
    int32_t                     block_begin = 0;
    int32_t                     block_end   = 0;
    std::array<card_weights, 2> cards{};
    double                      load_ms     = 0.0;

    box_weights() = default;
    ~box_weights() { release(); }
    box_weights(const box_weights &) = delete;
    box_weights & operator=(const box_weights &) = delete;

    void release();
};

// Load and TP2-shard a Front or Back stage from a validated checkpoint_manifest onto GPUs (dev0, dev1).
bool load_box_weights(const checkpoint_manifest & m, const load_options & opts, box_weights & out, std::string & err);

} // namespace fn::mnfl
