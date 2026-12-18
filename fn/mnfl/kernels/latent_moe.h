#pragma once

// MNFL SM70 Latent Shortcut MoE:
// Score-Space Bias Top-10-of-512 Router (FP32 logits -> sigmoid -> +bias -> top-10 -> unbiased norm * 3.16).
// Latent down_proj (Q8_0 [768, 3072], no norm) -> Non-gated MXFP4 routed experts (decode GEMV & prefill TC).
// TP2 Latent All-Reduce (p2p_channel=1 supported for side-stream overlap) -> RMSNorm(768) -> up_proj (Q8_0).
// Shared Expert (MXFP8 + Dense clamped_relu2 + TP2 AR ch=0).
// Pure C++17 header (zero <cuda_*.h> includes).

#include "fn/mnfl/config.h"
#include "fn/mnfl/kernels/dense_gemm.h"
#include "fn/mnfl/loader/weights.h"
#include "fn/xchg/tp_p2p.h"

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace fn::mnfl {

// Part 2: 5-tier grouped MXFP4 routed MoE ladder (BM = 8, 16, 32, 64, 128; BN = 128).
inline constexpr int32_t kMoeNumTiers = 5;

struct moe_tier_task {
    int32_t expert = 0;
    int32_t offset = 0;
    int32_t count  = 0;
};

struct moe_5tier_partition {
    std::array<std::vector<moe_tier_task>, kMoeNumTiers> tiers;
    std::array<int32_t, kMoeNumTiers>                    host_grid_y{};
    int32_t                                              total_pairs = 0;
};

// Pure C++ host 5-tier partition reference matching build_moe_groups_5tier_kernel bit-for-bit (CPU unit-testable).
moe_5tier_partition partition_moe_expert_counts_5tier(const int32_t * counts_512);

// Reusable per-card GPU scratch buffers for Latent Shortcut MoE (allocated once; CUDA-graph safe).
struct moe_workspace {
    int32_t    dev             = -1;
    int32_t    max_tokens      = 0;
    float *    d_router_logits = nullptr; // [max_tokens, 512]
    int32_t *  d_topk_ids      = nullptr; // [max_tokens, 10]
    float *    d_topk_weights  = nullptr; // [max_tokens, 10]
    float *    d_latent_in     = nullptr; // [max_tokens, 768]
    uint16_t * d_mid_act       = nullptr; // [max_tokens * 10, 2048] native FP16 (BF16-rounded values in [0, 256])
    float *    d_routed_latent = nullptr; // [max_tokens, 768]
    float *    d_routed_normed = nullptr; // [max_tokens, 768]
    float *    d_shared_mid    = nullptr; // [max_tokens, 2048]

    // Active-expert deduplication table for 2 <= T <= 8 (M=4 MTP verify & 2..4-user decode; < 4 KiB)
    int32_t *  d_uniq_eids     = nullptr; // [80]
    uint8_t *  d_uniq_mask     = nullptr; // [80] bit t set if token t routes to unique expert u
    float *    d_uniq_wgt      = nullptr; // [80 * 8]
    int32_t *  d_uniq_mid_off  = nullptr; // [80] prefix sum of popcount(mask)
    int32_t *  d_num_uniq      = nullptr; // [1]

    // Dedicated QPN activation prep buffers (stream-isolated, Graph-safe, zero standalone qpn_prep!)
    uint16_t * d_qpn_x_fp16      = nullptr; // [24 * 8 * 32] perm_e2m1 for routed MXFP4 W1
    float *    d_qpn_x_scale     = nullptr; // [24 * 8]
    uint16_t * d_qpn_up_fp16     = nullptr; // [12 * 8 * 32] linear K=384 for sharded up_proj
    float *    d_qpn_up_scale    = nullptr; // [12 * 8]
    uint16_t * d_qpn_sh_mid_fp16 = nullptr; // [64 * 8 * 32] linear K=2048 for shared_w2
    float *    d_qpn_sh_mid_scale = nullptr; // [64 * 8]

    // Grouping & E13 prep scratch for T > 8 Volta Tensor Core 5-tier prefill ladder
    uint16_t * d_latent_in_fp16  = nullptr; // [max_tokens, 768] FP16
    float *    d_latent_in_scale = nullptr; // [max_tokens] F32 pow2 scale
    int32_t *  d_sorted_pairs    = nullptr; // [max_tokens * 10]
    int32_t *  d_tier_expert[kMoeNumTiers] = {};
    int32_t *  d_tier_offset[kMoeNumTiers] = {};
    int32_t *  d_tier_count[kMoeNumTiers]  = {};
    int32_t *  d_tier_num                  = nullptr; // [kMoeNumTiers]
    int32_t    tier_cap[kMoeNumTiers]      = {};
    bool       owns_shared_mid   = true;

    moe_workspace() = default;
    ~moe_workspace() { release(); }
    moe_workspace(const moe_workspace &) = delete;
    moe_workspace & operator=(const moe_workspace &) = delete;

    bool init(int32_t device, int32_t max_toks, std::string & err, float * ext_shared_mid = nullptr);
    void release();
};

// Score-space bias top-10-of-512 router:
// logits [T, 512] = shortcut_in [T, 3072] @ gate_bf16^T (strict FP32 compute)
// scores = sigmoid(logits), keys = scores + router_biases, top-10 (lowest-index tie-break)
// weights = (unbiased_scores[topk] / sum) * 3.16f
bool launch_moe_route_topk10(int32_t dev, const float * d_shortcut_in, const moe_weights_dev & moe,
                             int32_t n_tokens, moe_workspace & ws, void * stream, std::string & err,
                             const qpn_prepped * shortcut_prepped = nullptr);

// Local TP2 shard of routed MXFP4 experts:
// latent_in [T, 768] + topk_ids/weights -> partial routed_latent [T, 768] F32 (requires TP2 AR across cards).
bool launch_mxfp4_routed_experts_local(int32_t dev, const moe_weights_dev & moe, int32_t n_tokens,
                                       moe_workspace & ws, void * stream, std::string & err,
                                       gemm_mode mode = gemm_mode::auto_select, bool qpn_x_ready = false);

// Local TP2 Routed MoE path WITHOUT final [T, 3072] all-reduce:
// router + down_proj + MXFP4 routed + TP2 AR(768) + routed_norm(local 384 cols) + sharded up_proj [3072, 384] -> d_out[2]
// (when accum_out == true, adds up_proj partial directly into d_out[2]!).
bool run_tp2_routed_moe_local(const int32_t devs[2], const float * const d_shortcut_in[2],
                              const moe_weights_dev * const moe[2], int32_t n_tokens,
                              moe_workspace * const ws[2], float * const d_out[2],
                              void * const streams[2], fn::xchg::mnfl::tp_p2p & p2p, int32_t p2p_channel,
                              std::string & err, gemm_mode mode = gemm_mode::auto_select,
                              bool accum_out = false, const qpn_prepped * const shortcut_prepped[2] = nullptr);

// Full TP2 Routed MoE path (calls run_tp2_routed_moe_local + [T, 3072] all-reduce -> full d_routed_out[2]).
bool run_tp2_routed_moe(const int32_t devs[2], const float * const d_shortcut_in[2],
                        const moe_weights_dev * const moe[2], int32_t n_tokens,
                        moe_workspace * const ws[2], float * const d_routed_out[2],
                        void * const streams[2], fn::xchg::mnfl::tp_p2p & p2p, int32_t p2p_channel,
                        std::string & err, gemm_mode mode = gemm_mode::auto_select,
                        const qpn_prepped * const shortcut_prepped[2] = nullptr);

// Single-stream fused TP2 Latent Shortcut MoE partial (shared_w1/w2 partial + up_proj beta=1 partial -> d_out[2] [T, 3072]).
// Caller executes ONE [T, 3072] all-reduce (or fused run_tp2_wide_residual_p2p_step for T <= 8)!
bool run_tp2_latent_moe_fused_local(const int32_t devs[2], const float * const d_ffn_in[2],
                                    const float * const d_shortcut_in[2], const moe_weights_dev * const moe[2],
                                    int32_t n_tokens, moe_workspace * const ws[2],
                                    float * const d_out[2], void * const streams[2],
                                    fn::xchg::mnfl::tp_p2p & p2p, int32_t latent_p2p_channel,
                                    std::string & err, gemm_mode mode = gemm_mode::auto_select,
                                    const qpn_prepped * const ffn_prepped[2] = nullptr,
                                    const qpn_prepped * const shortcut_prepped[2] = nullptr);

// Full TP2 Latent Shortcut MoE (routed path + shared expert path, separate full outputs for M1A unit tests).
// Writes d_routed_out[2] ([T, 3072]) and d_shared_out[2] ([T, 3072]) on both cards.
bool run_tp2_latent_moe(const int32_t devs[2], const float * const d_ffn_in[2],
                        const float * const d_shortcut_in[2], const moe_weights_dev * const moe[2],
                        int32_t n_tokens, moe_workspace * const ws[2],
                        float * const d_routed_out[2], float * const d_shared_out[2],
                        void * const routed_streams[2], int32_t routed_p2p_channel,
                        void * const shared_streams[2], int32_t shared_p2p_channel,
                        fn::xchg::mnfl::tp_p2p & p2p, std::string & err,
                        gemm_mode mode = gemm_mode::auto_select);

} // namespace fn::mnfl
