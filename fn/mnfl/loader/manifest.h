#pragma once

// MNFL checkpoint manifest: validates params.json against fn/mnfl/config.h,
// mmaps consolidated-00001..00004.safetensors via consolidated.safetensors.index.json,
// skips vision tensors cleanly with a count report, and maps all 60,585 text tensors
// with strict dtype/shape/completeness checks. Pure C++17 (zero CUDA headers).

#include "fn/mnfl/config.h"
#include "fn/mnfl/loader/map.h"
#include "fn/mnfl/loader/safetensors.h"

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace fn::mnfl {

struct tensor_ref {
    int32_t  shard = -1;
    uint64_t begin = 0;
    uint64_t end   = 0;
    uint64_t bytes() const { return end - begin; }
    bool     present() const { return shard >= 0 && end > begin; }
};

struct mxfp8_pair_ref {
    tensor_ref weight;        // BF16 [rows, cols]
    tensor_ref qscale_weight; // F32 [rows, cols/32]
    bool       present() const { return weight.present() && qscale_weight.present(); }
};

struct wide_conn_ref {
    tensor_ref read_logit;      // BF16 [3]
    tensor_ref write_logit;     // BF16 [3]
    tensor_ref retention_logit; // BF16 [3]
    bool       present() const { return read_logit.present() && write_logit.present() && retention_logit.present(); }
};

struct gdp_manifest {
    tensor_ref wq;        // BF16 [3072, 3072]
    tensor_ref wk;        // BF16 [9216, 3072]
    tensor_ref wv;        // BF16 [4608, 3072]
    tensor_ref wo_gate;   // BF16 [1536, 3072]
    tensor_ref wo;        // BF16 [3072, 1536]
    tensor_ref w_decay;   // BF16 [24, 3072]
    tensor_ref w_beta;    // BF16 [72, 3072]
    tensor_ref q_conv1d;  // BF16 [3072, 4]
    tensor_ref k_conv1d;  // BF16 [9216, 4]
    tensor_ref v_conv1d;  // BF16 [4608, 4]
    tensor_ref a_log;     // BF16 [24]
    tensor_ref dt_bias;   // BF16 [24]
    tensor_ref o_norm;    // BF16 [1536]
};

struct sparse_mqa_manifest {
    mxfp8_pair_ref wq;                 // [4096, 3072] + [4096, 96]
    mxfp8_pair_ref wk;                 // [256, 3072] + [256, 96]
    mxfp8_pair_ref wv;                 // [256, 3072] + [256, 96]
    mxfp8_pair_ref wo;                 // [3072, 4096] + [3072, 128]
    mxfp8_pair_ref idx_wq_b;           // [512, 3072] + [512, 96]
    tensor_ref     idx_wk;             // BF16 [128, 3072]
    tensor_ref     idx_weights_proj;   // BF16 [4, 3072]
    tensor_ref     idx_q_input_weight; // BF16 [3072]
    tensor_ref     idx_q_input_bias;   // BF16 [3072]
    tensor_ref     idx_k_norm_weight;  // BF16 [128]
    tensor_ref     idx_k_norm_bias;    // BF16 [128]
};

struct dense_ffn_manifest {
    mxfp8_pair_ref w1; // [12288, 3072] + [12288, 96]
    mxfp8_pair_ref w2; // [3072, 12288] + [3072, 384]
};

struct expert_mxfp4_ref {
    tensor_ref w1_weight; // U8 [4096, 384]
    tensor_ref w1_scale;  // U8 [4096, 24]
    tensor_ref w2_weight; // U8 [768, 2048]
    tensor_ref w2_scale;  // U8 [768, 128]
    bool       present() const {
        return w1_weight.present() && w1_scale.present() && w2_weight.present() && w2_scale.present();
    }
};

struct moe_manifest {
    tensor_ref                                     gate;             // BF16 [512, 3072]
    tensor_ref                                     router_biases;    // F32 [512]
    tensor_ref                                     down_proj;        // BF16 [768, 3072]
    tensor_ref                                     routed_norm;      // BF16 [768]
    tensor_ref                                     up_proj;          // BF16 [3072, 768]
    tensor_ref                                     shortcut_norm;    // BF16 [3072]
    tensor_ref                                     shortcut_reader;  // BF16 [3] (trunk only; absent in MTP)
    mxfp8_pair_ref                                 shared_w1;        // [4096, 3072] + [4096, 96]
    mxfp8_pair_ref                                 shared_w2;        // [3072, 4096] + [3072, 128]
    std::array<expert_mxfp4_ref, moe_n_experts>    experts{};
};

struct block_manifest {
    block_spec          spec{};
    tensor_ref          attention_norm; // BF16 [3072]
    wide_conn_ref       attention_conn;
    gdp_manifest        gdp;
    sparse_mqa_manifest mqa;

    tensor_ref          ffn_norm; // BF16 [3072] (absent when spec.ffn == none)
    wide_conn_ref       ffn_conn; // absent when spec.ffn == none
    dense_ffn_manifest  dense;
    moe_manifest        moe;
};

struct mtp_manifest {
    tensor_ref          mtp_norm_e;     // BF16 [3072]
    tensor_ref          mtp_norm_h;     // BF16 [3072]
    tensor_ref          mtp_norm;       // BF16 [3072]
    mxfp8_pair_ref      mtp_linear;     // [3072, 6144] + [3072, 192]
    tensor_ref          attention_norm; // BF16 [3072]
    sparse_mqa_manifest mqa;
    tensor_ref          ffn_norm;       // BF16 [3072]
    moe_manifest        moe;
};

struct manifest_stats {
    int32_t  total_tensors   = 0;
    int32_t  vision_skipped  = 0;
    int32_t  text_mapped     = 0;
    int32_t  mxfp4_tensors   = 0;
    int32_t  mxfp8_pairs     = 0;
    int32_t  bf16_tensors    = 0;
    int32_t  f32_tensors     = 0;
    uint64_t total_file_bytes = 0;
    uint64_t text_raw_bytes   = 0;
};

struct vram_stage_budget {
    uint64_t mxfp4_bytes   = 0;
    uint64_t mxfp8_bytes   = 0;
    uint64_t q8_or_q6_bytes = 0;
    uint64_t bf16_f32_bytes = 0;
    uint64_t embed_bytes   = 0;
    uint64_t head_bytes    = 0;
    uint64_t total_bytes() const {
        return mxfp4_bytes + mxfp8_bytes + q8_or_q6_bytes + bf16_f32_bytes + embed_bytes + head_bytes;
    }
};

struct checkpoint_manifest {
    std::string                          model_dir;
    std::vector<mapped_file>             shards;
    std::vector<std::string>             shard_names;
    std::array<block_manifest, n_blocks> blocks{};
    mtp_manifest                         mtp{};

    tensor_ref tok_embeddings;        // BF16 [262144, 3072]
    tensor_ref wide_residual_readout; // BF16 [3]
    tensor_ref final_norm;            // BF16 [3072]
    tensor_ref output_head;           // BF16 [262144, 3072]

    manifest_stats stats{};

    const uint8_t * ptr(const tensor_ref & ref) const {
        return shards[static_cast<size_t>(ref.shard)].data() + ref.begin;
    }

    void advise_dontneed_all() const {
        for (const auto & s : shards) {
            s.advise_dontneed();
        }
    }
};

bool is_vision_tensor_name(const std::string & name);

// Open model_dir, validate params.json against fn/mnfl/config.h, mmap all safetensors shards,
// verify index & shard headers, skip vision tensors, and map all 60,585 non-vision tensors.
bool load_manifest(const std::string & model_dir, checkpoint_manifest & out, std::string & err);

// Compute exact per-card (TP2) weight bytes for front (blocks 0..pp_split-1) or back (blocks pp_split..39 + MTP).
vram_stage_budget compute_stage_vram_budget(bool is_back, int32_t pp_split, bool q6k_head, bool fp16_gdp);
vram_stage_budget compute_standalone_vram_budget(bool q6k_head, bool fp16_gdp);

} // namespace fn::mnfl
