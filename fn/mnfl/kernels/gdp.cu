#include "fn/mnfl/kernels/gdp.h"

#include "fn/mnfl/kernels/dense_gemm.h"
#include "fn/mnfl/kernels/qpn_mma.cuh"
#include "fn/mnfl/kernels/tc_prefill.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <string>

namespace fn::mnfl::kernels {

namespace {

bool check_cu(cudaError_t rc, const char * op, std::string & err) {
    if (rc == cudaSuccess) return true;
    err = std::string("gdp ") + op + ": " + cudaGetErrorString(rc);
    return false;
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int32_t off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float softplus_f32(float x) {
    return (x > 20.0f) ? x : log1pf(expf(x));
}

// ============================================================================
// Causal depthwise conv1d(k=4) + SiLU over [q(1536) | k(4608) | v(2304)] = 8448 channels.
// conv_w is native Volta FP16 [8448, 4] -> single uint2 (4 x FP16) + hardware __half22float2!
// ============================================================================

struct verify_slot_pack {
    int32_t n = 0; // 0 = prefill/single mode (write final to out_slot); 1..4 = verify mode
    int32_t s[4] = {0, 0, 0, 0};
};

__global__ void __launch_bounds__(256)
gdp_conv1d_silu_kernel(const float * __restrict__ qkv_gate,
                       const uint16_t * __restrict__ conv_w_f16,
                       float * __restrict__ conv_silu,
                       float * __restrict__ conv_pool_seq,
                       int32_t T, int32_t read_slot_arg, int32_t out_slot_arg,
                       verify_slot_pack vslots, const int32_t * __restrict__ d_gdp_ctrl) {
    const int32_t c = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
    if (c >= gdp_local_conv_dim) return;

    const int32_t read_slot = (d_gdp_ctrl != nullptr) ? d_gdp_ctrl[2] : read_slot_arg;
    const int32_t out_slot  = (d_gdp_ctrl != nullptr) ? d_gdp_ctrl[3] : out_slot_arg;

    const uint2  uw  = __ldg(reinterpret_cast<const uint2 *>(conv_w_f16 + c * 4));
    const float2 w01 = __half22float2(*reinterpret_cast<const __half2 *>(&uw.x));
    const float2 w23 = __half22float2(*reinterpret_cast<const __half2 *>(&uw.y));
    const float  w0  = w01.x;
    const float  w1  = w01.y;
    const float  w2  = w23.x;
    const float  w3  = w23.y;

    const float * rbase = conv_pool_seq + static_cast<int64_t>(read_slot) * gdp_state_pool::conv_slot_elems + c * 3;
    float h0 = rbase[0];
    float h1 = rbase[1];
    float h2 = rbase[2];

    for (int32_t t = 0; t < T; ++t) {
        const float x_t = qkv_gate[static_cast<int64_t>(t) * gdp_local_qkv_gate + c];
        const float y   = fmaf(h0, w0, fmaf(h1, w1, fmaf(h2, w2, x_t * w3)));
        conv_silu[static_cast<int64_t>(t) * gdp_local_conv_dim + c] = silu_f32(y);

        h0 = h1;
        h1 = h2;
        h2 = x_t;

        if (vslots.n > 0) {
            const int32_t ws = (d_gdp_ctrl != nullptr) ? d_gdp_ctrl[4 + t] : vslots.s[t];
            float * wbase    = conv_pool_seq + static_cast<int64_t>(ws) * gdp_state_pool::conv_slot_elems + c * 3;
            wbase[0] = h0;
            wbase[1] = h1;
            wbase[2] = h2;
        }
    }

    if (vslots.n == 0) {
        float * wbase = conv_pool_seq + static_cast<int64_t>(out_slot) * gdp_state_pool::conv_slot_elems + c * 3;
        wbase[0] = h0;
        wbase[1] = h1;
        wbase[2] = h2;
    }
}

// ============================================================================
// V-Tiled Register-Resident Householder-3 GDP Recurrence .
// Grid: 12 local heads x 8 V-splits = 96 CTAs across 72 V100 SMs!
// Block: 128 threads (4 warps); each warp owns 2 V-rows -> 8 FP32 state regs/lane (float4 x2)!
// State stays 100% in registers across all 3 Householder steps AND all T tokens -> STACK:0 LOCAL:0.
// ============================================================================

__global__ void __launch_bounds__(128, 2)
gdp_recur_kernel(const float * __restrict__ conv_silu,
                 const float * __restrict__ decay_beta,
                 const float * __restrict__ a_log,
                 const float * __restrict__ dt_bias,
                 float * __restrict__ ssm_pool_seq,
                 float * __restrict__ core_out,
                 int32_t T, int32_t read_slot_arg, int32_t out_slot_arg,
                 verify_slot_pack vslots, const int32_t * __restrict__ d_gdp_ctrl) {
    constexpr int32_t BV = 8; // 8 V-rows per CTA (64 / 8 = 8 splits -> 12 * 8 = 96 CTAs)
    __shared__ __align__(16) float s_q[gdp_qk_dim];                    // 128
    __shared__ __align__(16) float s_k[gdp_num_householder][gdp_qk_dim]; // 3 x 128
    __shared__ float s_v[gdp_num_householder][BV];                     // 3 x 8
    __shared__ float s_alpha0;
    __shared__ float s_beta[gdp_num_householder];

    const int32_t read_slot = (d_gdp_ctrl != nullptr) ? d_gdp_ctrl[2] : read_slot_arg;
    const int32_t out_slot  = (d_gdp_ctrl != nullptr) ? d_gdp_ctrl[3] : out_slot_arg;

    const int32_t h      = static_cast<int32_t>(blockIdx.x) / 8; // 0..11
    const int32_t vsplit = static_cast<int32_t>(blockIdx.x) % 8; // 0..7
    const int32_t vbase  = vsplit * BV;
    const int32_t tid    = static_cast<int32_t>(threadIdx.x);
    const int32_t warp   = tid >> 5;  // 0..3
    const int32_t lane   = tid & 31;  // 0..31 -> K cols [4*lane .. 4*lane+3]
    const int32_t vr0    = vbase + warp * 2;
    const int32_t vr1    = vr0 + 1;

    const float neg_exp_a = -expf(__ldg(a_log + h));
    const float dtb       = __ldg(dt_bias + h);

    // Load 2 V-rows of S[h][64, 128] into 8 FP32 registers (float4 per row, coalesced!).
    const int64_t r_off0 = static_cast<int64_t>(read_slot) * gdp_state_pool::ssm_slot_elems +
                           (static_cast<int64_t>(h) * gdp_v_dim + vr0) * gdp_qk_dim;
    const int64_t r_off1 = r_off0 + gdp_qk_dim;

    float4 s0 = reinterpret_cast<const float4 *>(ssm_pool_seq + r_off0)[lane];
    float4 s1 = reinterpret_cast<const float4 *>(ssm_pool_seq + r_off1)[lane];

    constexpr float kQScale = 0.08838834764831845f; // 128^-0.5

    for (int32_t t = 0; t < T; ++t) {
        const float * row_cs = conv_silu + static_cast<int64_t>(t) * gdp_local_conv_dim;
        const float * row_db = decay_beta + static_cast<int64_t>(t) * gdp_local_db_dim;

        // 1. Load q (warp 0) and k[0..2] (warps 1,2,3) and L2-normalize in parallel!
        float4 qk_v;
        if (warp == 0) {
            const float * q_ptr = row_cs + h * gdp_qk_dim;
            qk_v = reinterpret_cast<const float4 *>(q_ptr)[lane];
            const float ss = warp_sum(qk_v.x * qk_v.x + qk_v.y * qk_v.y + qk_v.z * qk_v.z + qk_v.w * qk_v.w);
            const float inv = rsqrtf(ss + 1e-6f) * kQScale;
            qk_v.x *= inv; qk_v.y *= inv; qk_v.z *= inv; qk_v.w *= inv;
            reinterpret_cast<float4 *>(s_q)[lane] = qk_v;
        } else {
            const int32_t u = warp - 1; // 0, 1, 2
            const float * k_ptr = row_cs + gdp_local_q_dim + (h * gdp_num_householder + u) * gdp_qk_dim;
            qk_v = reinterpret_cast<const float4 *>(k_ptr)[lane];
            const float ss = warp_sum(qk_v.x * qk_v.x + qk_v.y * qk_v.y + qk_v.z * qk_v.z + qk_v.w * qk_v.w);
            const float inv = rsqrtf(ss + 1e-6f);
            qk_v.x *= inv; qk_v.y *= inv; qk_v.z *= inv; qk_v.w *= inv;
            reinterpret_cast<float4 *>(s_k[u])[lane] = qk_v;
        }

        // Load v[u, vbase..vbase+7] (24 values) and gates (alpha0, beta[0..2]).
        if (tid < gdp_num_householder * BV) {
            const int32_t u  = tid / BV;
            const int32_t rv = tid % BV;
            const float * v_ptr = row_cs + gdp_local_q_dim + gdp_local_k_dim +
                                  (h * gdp_num_householder + u) * gdp_v_dim + vbase + rv;
            s_v[u][rv] = *v_ptr;
        }
        if (tid == 0) {
            const float g = neg_exp_a * softplus_f32(row_db[h] + dtb);
            s_alpha0 = expf(g);
        }
        if (tid < gdp_num_householder) {
            const float bl = row_db[gdp_local_v_heads + h * gdp_num_householder + tid];
            s_beta[tid] = 1.0f / (1.0f + expf(-bl));
        }

        __syncthreads();

        // 2. Apply u = 0 decay ONLY before Householder step u = 0!
        const float a0 = s_alpha0;
        s0.x *= a0; s0.y *= a0; s0.z *= a0; s0.w *= a0;
        s1.x *= a0; s1.y *= a0; s1.z *= a0; s1.w *= a0;

        // 3. Three Householder delta-rule updates u = 0, 1, 2 (u=1,2 have g=0 -> alpha=1).
#pragma unroll
        for (int32_t u = 0; u < gdp_num_householder; ++u) {
            const float4 ku = reinterpret_cast<const float4 *>(s_k[u])[lane];
            const float p0  = warp_sum(fmaf(s0.x, ku.x, fmaf(s0.y, ku.y, fmaf(s0.z, ku.z, s0.w * ku.w))));
            const float p1  = warp_sum(fmaf(s1.x, ku.x, fmaf(s1.y, ku.y, fmaf(s1.z, ku.z, s1.w * ku.w))));
            const float bu  = s_beta[u];
            const float d0  = bu * (s_v[u][warp * 2 + 0] - p0);
            const float d1  = bu * (s_v[u][warp * 2 + 1] - p1);
            s0.x = fmaf(d0, ku.x, s0.x); s0.y = fmaf(d0, ku.y, s0.y);
            s0.z = fmaf(d0, ku.z, s0.z); s0.w = fmaf(d0, ku.w, s0.w);
            s1.x = fmaf(d1, ku.x, s1.x); s1.y = fmaf(d1, ku.y, s1.y);
            s1.z = fmaf(d1, ku.z, s1.z); s1.w = fmaf(d1, ku.w, s1.w);
        }

        // 4. Readout ONLY after u = 2: out = S @ (q_hat * 128^-0.5).
        const float4 qv = reinterpret_cast<const float4 *>(s_q)[lane];
        const float o0  = warp_sum(fmaf(s0.x, qv.x, fmaf(s0.y, qv.y, fmaf(s0.z, qv.z, s0.w * qv.w))));
        const float o1  = warp_sum(fmaf(s1.x, qv.x, fmaf(s1.y, qv.y, fmaf(s1.z, qv.z, s1.w * qv.w))));
        if (lane == 0) {
            core_out[static_cast<int64_t>(t) * gdp_local_o_dim + h * gdp_v_dim + vr0] = o0;
            core_out[static_cast<int64_t>(t) * gdp_local_o_dim + h * gdp_v_dim + vr1] = o1;
        }

        // In verify mode (T <= 4), write post-u=2 state into write_slots[t] for O(1) partial-accept commit.
        if (vslots.n > 0) {
            const int32_t ws     = (d_gdp_ctrl != nullptr) ? d_gdp_ctrl[4 + t] : vslots.s[t];
            const int64_t w_off0 = static_cast<int64_t>(ws) * gdp_state_pool::ssm_slot_elems +
                                   (static_cast<int64_t>(h) * gdp_v_dim + vr0) * gdp_qk_dim;
            reinterpret_cast<float4 *>(ssm_pool_seq + w_off0)[lane]              = s0;
            reinterpret_cast<float4 *>(ssm_pool_seq + w_off0 + gdp_qk_dim)[lane] = s1;
        }

        __syncthreads();
    }

    // In prefill / single-decode mode, write final state once after all T tokens!
    if (vslots.n == 0) {
        const int64_t w_off0 = static_cast<int64_t>(out_slot) * gdp_state_pool::ssm_slot_elems +
                               (static_cast<int64_t>(h) * gdp_v_dim + vr0) * gdp_qk_dim;
        reinterpret_cast<float4 *>(ssm_pool_seq + w_off0)[lane]              = s0;
        reinterpret_cast<float4 *>(ssm_pool_seq + w_off0 + gdp_qk_dim)[lane] = s1;
    }
}

// ============================================================================
// Mamba2 Gated RMSNorm (norm_before_gate = false, group_size = 64, eps = 1e-5f).
// Grid: (12 heads, T tokens), Block: 32 threads (1 warp -> 2 dims per lane).
// ============================================================================

__global__ void __launch_bounds__(32)
gdp_o_norm_kernel(const float * __restrict__ core_out,
                  const float * __restrict__ qkv_gate,
                  const float * __restrict__ o_norm_w,
                  float * __restrict__ o_normed) {
    const int32_t h    = static_cast<int32_t>(blockIdx.x); // 0..11
    const int32_t t    = static_cast<int32_t>(blockIdx.y);
    const int32_t lane = static_cast<int32_t>(threadIdx.x); // 0..31

    const int32_t d0 = h * gdp_v_dim + lane;
    const int32_t d1 = d0 + 32;

    const float c0 = core_out[static_cast<int64_t>(t) * gdp_local_o_dim + d0];
    const float c1 = core_out[static_cast<int64_t>(t) * gdp_local_o_dim + d1];
    const float g0 = qkv_gate[static_cast<int64_t>(t) * gdp_local_qkv_gate + gdp_local_conv_dim + d0];
    const float g1 = qkv_gate[static_cast<int64_t>(t) * gdp_local_qkv_gate + gdp_local_conv_dim + d1];

    // Gate BEFORE RMSNorm!
    const float z0 = c0 * silu_f32(g0);
    const float z1 = c1 * silu_f32(g1);

    const float ss  = warp_sum(z0 * z0 + z1 * z1);
    const float inv = rsqrtf(ss * (1.0f / static_cast<float>(gdp_v_dim)) + norm_eps);

    const float w0 = __ldg(o_norm_w + d0);
    const float w1 = __ldg(o_norm_w + d1);

    o_normed[static_cast<int64_t>(t) * gdp_local_o_dim + d0] = z0 * inv * w0;
    o_normed[static_cast<int64_t>(t) * gdp_local_o_dim + d1] = z1 * inv * w1;
}

// ============================================================================
// Part 3: Fused 1-Kernel GDP Decode / Verify Chain (1 <= T <= 8):
// conv1d(k=4)+SiLU -> L2-norm(q, k0..k2) -> Householder-3 recurrence ->
// Mamba2 gated RMSNorm(64) -> source-fused wo QPN prep (0 intermediate HBM traffic!).
// Grid: 12 CTAs (1 CTA/head), Block: 256 threads (8 warps x 8 V-rows = all 64 V-rows/head),
// __launch_bounds__(256, 4) -> REG <= 64, STACK:0 LOCAL:0, ~11.3 KiB smem.
// ============================================================================

__device__ __forceinline__ int32_t gdp_head_conv_chan(int32_t h, int32_t lc) {
    if (lc < gdp_qk_dim) {
        return h * gdp_qk_dim + lc;
    }
    if (lc < gdp_qk_dim + gdp_num_householder * gdp_qk_dim) {
        return gdp_local_q_dim + h * (gdp_num_householder * gdp_qk_dim) + (lc - gdp_qk_dim);
    }
    return gdp_local_q_dim + gdp_local_k_dim + h * (gdp_num_householder * gdp_v_dim) +
           (lc - (gdp_qk_dim + gdp_num_householder * gdp_qk_dim));
}

__global__ void __launch_bounds__(256, 2)
gdp_fused_decode_kernel(const float * __restrict__ qkv_gate,
                        const float * __restrict__ decay_beta,
                        const uint16_t * __restrict__ conv_w_f16,
                        const float * __restrict__ a_log,
                        const float * __restrict__ dt_bias,
                        const float * __restrict__ o_norm_w,
                        float * __restrict__ conv_pool_base,
                        float * __restrict__ ssm_pool_base,
                        float * __restrict__ o_normed,
                        int32_t W, int32_t U, int32_t seq_arg, int32_t read_slot_arg, int32_t out_slot_arg,
                        verify_slot_pack vslots, const int32_t * __restrict__ d_graph_ctrl) {
    constexpr int32_t kHeadConvCh = gdp_qk_dim + gdp_num_householder * (gdp_qk_dim + gdp_v_dim); // 704
    constexpr float   kQScale     = 0.08838834764831845f; // 128^-0.5

    __shared__ __align__(16) float s_q[gdp_qk_dim];                       // 512 B
    __shared__ __align__(16) float s_k[gdp_num_householder][gdp_qk_dim];  // 1,536 B
    __shared__ float               s_v[gdp_num_householder][gdp_v_dim];   // 768 B
    __shared__ float               s_o[gdp_v_dim];                        // 256 B
    __shared__ float               s_ch[kHeadConvCh][3];                  // 8,448 B
    __shared__ float               s_alpha0;
    __shared__ float               s_beta[gdp_num_householder];

    const int32_t usr  = static_cast<int32_t>(blockIdx.y); // 0 .. U-1 (U in 1..8)
    const int32_t * uc = (d_graph_ctrl != nullptr) ? (d_graph_ctrl + usr * 8) : nullptr;
    const int32_t seq_id    = (uc != nullptr) ? uc[1] : seq_arg;
    const int32_t read_slot = (uc != nullptr) ? uc[2] : read_slot_arg;
    const int32_t out_slot  = (uc != nullptr) ? uc[3] : out_slot_arg;

    float * const conv_pool_seq = conv_pool_base + static_cast<int64_t>(seq_id) * gdp_verify_slots * gdp_state_pool::conv_slot_elems;
    float * const ssm_pool_seq  = ssm_pool_base  + static_cast<int64_t>(seq_id) * gdp_verify_slots * gdp_state_pool::ssm_slot_elems;

    const int32_t h    = static_cast<int32_t>(blockIdx.x); // 0..11
    const int32_t tid  = static_cast<int32_t>(threadIdx.x);
    const int32_t warp = tid >> 5; // 0..7 -> 8 V-rows [warp*8 .. warp*8+7]
    const int32_t lane = tid & 31; // 0..31 -> K cols [4*lane .. 4*lane+3]
    (void) U;

    const float neg_exp_a = -expf(__ldg(a_log + h));
    const float dtb       = __ldg(dt_bias + h);

    // 1. Load conv1d history (704 x 3) into smem & all 8 V-rows of SSM state into 32 FP32 regs/lane!
    const float * conv_r = conv_pool_seq + static_cast<int64_t>(read_slot) * gdp_state_pool::conv_slot_elems;
    for (int32_t lc = tid; lc < kHeadConvCh; lc += 256) {
        const int32_t cc = gdp_head_conv_chan(h, lc);
        s_ch[lc][0]      = conv_r[cc * 3 + 0];
        s_ch[lc][1]      = conv_r[cc * 3 + 1];
        s_ch[lc][2]      = conv_r[cc * 3 + 2];
    }

    const int64_t ssm_r_head = static_cast<int64_t>(read_slot) * gdp_state_pool::ssm_slot_elems +
                               static_cast<int64_t>(h * gdp_v_dim + warp * 8) * gdp_qk_dim;
    float4 s[8];
#pragma unroll
    for (int32_t j = 0; j < 8; ++j) {
        s[j] = reinterpret_cast<const float4 *>(ssm_pool_seq + ssm_r_head + static_cast<int64_t>(j) * gdp_qk_dim)[lane];
    }

    for (int32_t tl = 0; tl < W; ++tl) {
        const int32_t tg      = usr * W + tl;
        const float * row_qkv = qkv_gate + static_cast<int64_t>(tg) * gdp_local_qkv_gate;
        const float * row_db  = decay_beta + static_cast<int64_t>(tg) * gdp_local_db_dim;
        const int32_t ws_slot = (vslots.n > 0) ? ((uc != nullptr) ? uc[4 + tl] : vslots.s[tl]) : 0;

        // 2. Conv1d(k=4) + SiLU for head h's 704 channels directly into s_q, s_k, s_v!
        for (int32_t lc = tid; lc < kHeadConvCh; lc += 256) {
            const int32_t cc  = gdp_head_conv_chan(h, lc);
            const uint2   uw  = __ldg(reinterpret_cast<const uint2 *>(conv_w_f16 + cc * 4));
            const float2  w01 = __half22float2(*reinterpret_cast<const __half2 *>(&uw.x));
            const float2  w23 = __half22float2(*reinterpret_cast<const __half2 *>(&uw.y));
            const float   h0  = s_ch[lc][0];
            const float   h1  = s_ch[lc][1];
            const float   h2  = s_ch[lc][2];
            const float   x_t = row_qkv[cc];
            const float   yv  = silu_f32(fmaf(h0, w01.x, fmaf(h1, w01.y, fmaf(h2, w23.x, x_t * w23.y))));

            if (lc < gdp_qk_dim) {
                s_q[lc] = yv;
            } else if (lc < gdp_qk_dim + gdp_num_householder * gdp_qk_dim) {
                const int32_t kl = lc - gdp_qk_dim;
                s_k[kl >> 7][kl & 127] = yv;
            } else {
                const int32_t vl = lc - (gdp_qk_dim + gdp_num_householder * gdp_qk_dim);
                s_v[vl >> 6][vl & 63] = yv;
            }
            s_ch[lc][0] = h1;
            s_ch[lc][1] = h2;
            s_ch[lc][2] = x_t;
            if (vslots.n > 0) {
                float * wb = conv_pool_seq + static_cast<int64_t>(ws_slot) * gdp_state_pool::conv_slot_elems + cc * 3;
                wb[0] = h1;
                wb[1] = h2;
                wb[2] = x_t;
            }
        }
        if (tid == 0) {
            const float g = neg_exp_a * softplus_f32(row_db[h] + dtb);
            s_alpha0      = expf(g);
        }
        if (tid < gdp_num_householder) {
            const float bl = row_db[gdp_local_v_heads + h * gdp_num_householder + tid];
            s_beta[tid]    = 1.0f / (1.0f + expf(-bl));
        }
        __syncthreads();

        // 3. L2-normalize s_q (warp 0) and s_k[0..2] (warps 1..3) in-place in smem!
        if (warp == 0) {
            float4 qv = reinterpret_cast<float4 *>(s_q)[lane];
            const float ss  = warp_sum(qv.x * qv.x + qv.y * qv.y + qv.z * qv.z + qv.w * qv.w);
            const float inv = rsqrtf(ss + 1e-6f) * kQScale;
            qv.x *= inv; qv.y *= inv; qv.z *= inv; qv.w *= inv;
            reinterpret_cast<float4 *>(s_q)[lane] = qv;
        } else if (warp < 4) {
            const int32_t u  = warp - 1;
            float4        kv = reinterpret_cast<float4 *>(s_k[u])[lane];
            const float   ss = warp_sum(kv.x * kv.x + kv.y * kv.y + kv.z * kv.z + kv.w * kv.w);
            const float   inv = rsqrtf(ss + 1e-6f);
            kv.x *= inv; kv.y *= inv; kv.z *= inv; kv.w *= inv;
            reinterpret_cast<float4 *>(s_k[u])[lane] = kv;
        }
        __syncthreads();

        // 4. u=0 decay + 3 Householder delta-rule updates + readout across all 8 warps (64 V-rows).
        const float a0 = s_alpha0;
#pragma unroll
        for (int32_t j = 0; j < 8; ++j) {
            s[j].x *= a0; s[j].y *= a0; s[j].z *= a0; s[j].w *= a0;
        }
#pragma unroll
        for (int32_t u = 0; u < gdp_num_householder; ++u) {
            const float4 ku = reinterpret_cast<const float4 *>(s_k[u])[lane];
            const float  bu = s_beta[u];
#pragma unroll
            for (int32_t j = 0; j < 8; ++j) {
                const float p = warp_sum(fmaf(s[j].x, ku.x, fmaf(s[j].y, ku.y, fmaf(s[j].z, ku.z, s[j].w * ku.w))));
                const float d = bu * (s_v[u][warp * 8 + j] - p);
                s[j].x = fmaf(d, ku.x, s[j].x);
                s[j].y = fmaf(d, ku.y, s[j].y);
                s[j].z = fmaf(d, ku.z, s[j].z);
                s[j].w = fmaf(d, ku.w, s[j].w);
            }
        }
        const float4 qv = reinterpret_cast<const float4 *>(s_q)[lane];
#pragma unroll
        for (int32_t j = 0; j < 8; ++j) {
            const float ov = warp_sum(fmaf(s[j].x, qv.x, fmaf(s[j].y, qv.y, fmaf(s[j].z, qv.z, s[j].w * qv.w))));
            if (lane == 0) {
                s_o[warp * 8 + j] = ov;
            }
        }
        if (vslots.n > 0) {
            const int64_t w_head = static_cast<int64_t>(ws_slot) * gdp_state_pool::ssm_slot_elems +
                                   static_cast<int64_t>(h * gdp_v_dim + warp * 8) * gdp_qk_dim;
#pragma unroll
            for (int32_t j = 0; j < 8; ++j) {
                reinterpret_cast<float4 *>(ssm_pool_seq + w_head + static_cast<int64_t>(j) * gdp_qk_dim)[lane] = s[j];
            }
        }
        __syncthreads();

        // 5. Fused Mamba2 gated RMSNorm(64) -> L2-resident o_normed [T, 768] (wo runs per-row qpn_prep_row).
        if (warp == 0) {
            const int32_t d0 = h * gdp_v_dim + lane;
            const int32_t d1 = d0 + 32;
            const float   z0 = s_o[lane]      * silu_f32(row_qkv[gdp_local_conv_dim + d0]);
            const float   z1 = s_o[lane + 32] * silu_f32(row_qkv[gdp_local_conv_dim + d1]);
            const float   ss = warp_sum(z0 * z0 + z1 * z1);
            const float   iv = rsqrtf(ss * (1.0f / static_cast<float>(gdp_v_dim)) + norm_eps);
            const float   o0 = z0 * iv * __ldg(o_norm_w + d0);
            const float   o1 = z1 * iv * __ldg(o_norm_w + d1);
            float * dst_o    = o_normed + static_cast<int64_t>(tg) * gdp_local_o_dim;
            dst_o[d0]        = o0;
            dst_o[d1]        = o1;
        }
        __syncthreads();
    }

    if (vslots.n == 0) {
        float * conv_w = conv_pool_seq + static_cast<int64_t>(out_slot) * gdp_state_pool::conv_slot_elems;
        for (int32_t lc = tid; lc < kHeadConvCh; lc += 256) {
            const int32_t cc = gdp_head_conv_chan(h, lc);
            conv_w[cc * 3 + 0] = s_ch[lc][0];
            conv_w[cc * 3 + 1] = s_ch[lc][1];
            conv_w[cc * 3 + 2] = s_ch[lc][2];
        }
        const int64_t w_head = static_cast<int64_t>(out_slot) * gdp_state_pool::ssm_slot_elems +
                               static_cast<int64_t>(h * gdp_v_dim + warp * 8) * gdp_qk_dim;
#pragma unroll
        for (int32_t j = 0; j < 8; ++j) {
            reinterpret_cast<float4 *>(ssm_pool_seq + w_head + static_cast<int64_t>(j) * gdp_qk_dim)[lane] = s[j];
        }
    }
}

// ============================================================================
// Part A: 2D Coalesced conv1d+SiLU + Chunkwise WY HMMA.884 GDP Prefill (T >= 32).
// All T < 32 decode / verify / batch paths above remain 100% untouched.
// ============================================================================

constexpr int32_t kConvTokTile = 64;

__global__ void __launch_bounds__(256, 4)
gdp_conv1d_silu_prefill_kernel(const float * __restrict__ qkv_gate,
                               const uint16_t * __restrict__ conv_w_f16,
                               float * __restrict__ conv_silu,
                               const float * __restrict__ conv_pool_seq,
                               int32_t T, int32_t read_slot) {
    const int32_t c = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
    if (c >= gdp_local_conv_dim) return;

    const int32_t t0 = static_cast<int32_t>(blockIdx.y) * kConvTokTile;
    const int32_t t1 = min(T, t0 + kConvTokTile);

    const uint2  uw  = __ldg(reinterpret_cast<const uint2 *>(conv_w_f16 + c * 4));
    const float2 w01 = __half22float2(*reinterpret_cast<const __half2 *>(&uw.x));
    const float2 w23 = __half22float2(*reinterpret_cast<const __half2 *>(&uw.y));
    const float  w0  = w01.x;
    const float  w1  = w01.y;
    const float  w2  = w23.x;
    const float  w3  = w23.y;

    const float * rbase = conv_pool_seq + static_cast<int64_t>(read_slot) * gdp_state_pool::conv_slot_elems + c * 3;
    float h0 = (t0 >= 3) ? __ldg(qkv_gate + static_cast<int64_t>(t0 - 3) * gdp_local_qkv_gate + c) : rbase[t0];
    float h1 = (t0 >= 2) ? __ldg(qkv_gate + static_cast<int64_t>(t0 - 2) * gdp_local_qkv_gate + c) : rbase[t0 + 1];
    float h2 = (t0 >= 1) ? __ldg(qkv_gate + static_cast<int64_t>(t0 - 1) * gdp_local_qkv_gate + c) : rbase[2];

    for (int32_t t = t0; t < t1; ++t) {
        const float x_t = __ldg(qkv_gate + static_cast<int64_t>(t) * gdp_local_qkv_gate + c);
        const float y   = fmaf(h0, w0, fmaf(h1, w1, fmaf(h2, w2, x_t * w3)));
        conv_silu[static_cast<int64_t>(t) * gdp_local_conv_dim + c] = silu_f32(y);
        h0 = h1;
        h1 = h2;
        h2 = x_t;
    }
}

__global__ void __launch_bounds__(256, 4)
gdp_conv_state_update_kernel(const float * __restrict__ qkv_gate,
                             float * __restrict__ conv_pool_seq,
                             int32_t T, int32_t out_slot) {
    const int32_t c = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
    if (c >= gdp_local_conv_dim) return;
    float * wbase = conv_pool_seq + static_cast<int64_t>(out_slot) * gdp_state_pool::conv_slot_elems + c * 3;
    wbase[0] = qkv_gate[static_cast<int64_t>(T - 3) * gdp_local_qkv_gate + c];
    wbase[1] = qkv_gate[static_cast<int64_t>(T - 2) * gdp_local_qkv_gate + c];
    wbase[2] = qkv_gate[static_cast<int64_t>(T - 1) * gdp_local_qkv_gate + c];
}

// WY chunk item layout (in FP32 floats, all sections 16-byte aligned).
constexpr int32_t kWyC   = 64;  // expanded Householder-3 steps per chunk
constexpr int32_t kWyRQ  = 32;  // active u==2 readout slots per chunk (<= 22, padded to 32 for HMMA)
constexpr int32_t kWyK   = gdp_qk_dim; // 128
constexpr int32_t kWyV   = gdp_v_dim;  // 64
constexpr int32_t kWyDb  = 16;
constexpr int32_t kWyNbd = kWyC / kWyDb; // 4
constexpr int32_t kWyBs  = kWyDb * (kWyDb + 1); // 272 floats (16 x 17 padded)

constexpr int32_t kWyOffW   = 0;                                        // FP16 [64, 128] (4096 floats)
constexpr int32_t kWyOffQ   = kWyOffW + kWyC * kWyK / 2;                // FP16 [32, 128] (2048 floats)
constexpr int32_t kWyOffKT  = kWyOffQ + kWyRQ * kWyK / 2;               // FP16 [128, 64] (4096 floats)
constexpr int32_t kWyOffU   = kWyOffKT + kWyK * kWyC / 2;               // FP32 [64, 64] (4096 floats)
constexpr int32_t kWyOffP   = kWyOffU + kWyC * kWyV;                    // FP16 [32, 64] (1024 floats)
constexpr int32_t kWyOffWsc = kWyOffP + kWyRQ * kWyC / 2;               // FP32 [64]
constexpr int32_t kWyOffQsc = kWyOffWsc + kWyC;                         // FP32 [32]
constexpr int32_t kWyOffPsc = kWyOffQsc + kWyRQ;                        // FP32 [32]
constexpr int32_t kWyOffEg  = kWyOffPsc + kWyRQ;                        // FP32 [64]
constexpr int32_t kWyOffWd  = kWyOffEg + kWyC;                          // FP32 [64]
constexpr int32_t kWyOffEgQ = kWyOffWd + kWyC;                          // FP32 [32]
constexpr int32_t kWyItemFloats = kWyOffEgQ + kWyRQ;                    // 15,648 floats (62,592 B)

static_assert((kWyItemFloats % 4) == 0, "WY item size must be 16-byte aligned");

__device__ __forceinline__ float * wy_blk(float * base, int32_t i, int32_t j) {
    return base + (i * (i + 1) / 2 + j) * kWyBs;
}

__device__ __forceinline__ uint2 wy_lds64(const uint16_t * p) {
    return *reinterpret_cast<const uint2 *>(p);
}

// Kernel 1: Parallel WY Chunk Prep across all (n_chunks, 12 heads).
// 256 threads (8 warps), ~42.8 KiB static smem -> 2 CTAs/SM on SM70, STACK:0 LOCAL:0.
__global__ void __launch_bounds__(256, 2)
gdp_wy_prep_kernel(const float * __restrict__ conv_silu,
                   const float * __restrict__ decay_beta,
                   const float * __restrict__ a_log,
                   const float * __restrict__ dt_bias,
                   float * __restrict__ wy_buf,
                   int32_t T) {
    constexpr int32_t kKsLd  = 132; // FP16 stride (264 B, 8B-aligned, 2-bank skew)
    constexpr int32_t kT16Ld = 68;  // FP16 stride (136 B, 8B-aligned, 2-bank skew)
    constexpr int32_t kVLd   = 68;  // FP32 stride (272 B, 16B-aligned, 4-bank skew)

    constexpr int32_t kOffR0  = 0;                          // 17,408 B: Ks16[64][132] / K16T[128][68] / VsF[64][68]
    constexpr int32_t kOffR1  = kOffR0 + kWyK * kT16Ld * 2; // 10,880 B: As[10*272] / T16[64][68]
    constexpr int32_t kOffR2  = kOffR1 + 10 * kWyBs * 4;    // 10,880 B: Qs16[32][132] / Ts[10*272] / V16T[64][68]
    constexpr int32_t kOffR3  = kOffR2 + 10 * kWyBs * 4;    // 3,264 B: Xs[3*272] / Rmax[64][4]
    constexpr int32_t kOffSc  = kOffR3 + 3 * kWyBs * 4;     // 1,408 B: Gs[64],Bs[64],SBs[64],qsc[32],tsc[64],vsc[64]
    constexpr int32_t kSmemBytes = kOffSc + (kWyC * 5 + kWyRQ) * 4;
    static_assert(kSmemBytes <= 48 * 1024, "gdp_wy_prep_kernel smem must fit <= 48 KiB for 2 CTAs/SM");

    __shared__ __align__(16) uint8_t smem[kSmemBytes];

    uint16_t * Ks16  = reinterpret_cast<uint16_t *>(smem + kOffR0);
    uint16_t * K16T  = reinterpret_cast<uint16_t *>(smem + kOffR0);
    float *    VsF   = reinterpret_cast<float *>(smem + kOffR0);
    float *    As    = reinterpret_cast<float *>(smem + kOffR1);
    uint16_t * T16   = reinterpret_cast<uint16_t *>(smem + kOffR1);
    uint16_t * Qs16  = reinterpret_cast<uint16_t *>(smem + kOffR2);
    float *    Ts    = reinterpret_cast<float *>(smem + kOffR2);
    uint16_t * V16T  = reinterpret_cast<uint16_t *>(smem + kOffR2);
    float *    Xs    = reinterpret_cast<float *>(smem + kOffR3);
    float *    Rmax  = reinterpret_cast<float *>(smem + kOffR3);
    float *    Gs    = reinterpret_cast<float *>(smem + kOffSc);
    float *    Bs    = Gs + kWyC;
    float *    SBs   = Bs + kWyC;
    float *    qsc   = SBs + kWyC;
    float *    tsc   = qsc + kWyRQ;
    float *    vsc   = tsc + kWyC;

    const int32_t bi   = static_cast<int32_t>(blockIdx.x);
    const int32_t h    = static_cast<int32_t>(blockIdx.y);
    const int32_t tid  = static_cast<int32_t>(threadIdx.x);
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t qp   = (lane >> 2) & 3;
    const int32_t ra   = (lane & 3) | ((lane >> 2) & 4);
    const int32_t lr   = ((lane & 16) ? 4 : 0) | (lane & 1);
    const int32_t cc   = 2 * ((lane >> 1) & 1);

    const int32_t S       = T * gdp_num_householder;
    const int32_t s0      = bi * kWyC;
    const int32_t L       = min(kWyC, S - s0);
    const int32_t rem0    = s0 % 3;
    const int32_t i_first = (2 - rem0 + 3) % 3;
    const int32_t n_out   = (i_first < L) ? ((L - 1 - i_first) / 3 + 1) : 0;

    float * item = wy_buf + (static_cast<int64_t>(bi) * gdp_local_v_heads + h) * kWyItemFloats;

    constexpr float kQScale = 0.08838834764831845f; // 128^-0.5

    // 1A. Stage L2-normalized K [64, 128] -> Ks16 (8 warps x 8 rows).
#pragma unroll 1
    for (int32_t r = 0; r < 8; ++r) {
        const int32_t i = warp * 8 + r;
        uint2 k2 = make_uint2(0u, 0u);
        if (i < L) {
            const int32_t s = s0 + i;
            const int32_t t = s / 3;
            const int32_t u = s - t * 3;
            const float * kp = conv_silu + static_cast<int64_t>(t) * gdp_local_conv_dim +
                               gdp_local_q_dim + (h * gdp_num_householder + u) * gdp_qk_dim;
            const float4 kv = __ldg(reinterpret_cast<const float4 *>(kp) + lane);
            const float  ss = warp_sum(kv.x * kv.x + kv.y * kv.y + kv.z * kv.z + kv.w * kv.w);
            const float  iv = rsqrtf(ss + 1e-6f);
            k2 = make_uint2(tc::pack2_rn(kv.x * iv, kv.y * iv), tc::pack2_rn(kv.z * iv, kv.w * iv));
        }
        *reinterpret_cast<uint2 *>(Ks16 + i * kKsLd + lane * 4) = k2;
    }

    // 1B. Stage L2-normalized Q [32, 128] (u==2 rows only) -> Qs16 + global wy_q + qsc.
    uint16_t * g_q16 = reinterpret_cast<uint16_t *>(item + kWyOffQ);
#pragma unroll 1
    for (int32_t r = 0; r < 4; ++r) {
        const int32_t rq = warp * 4 + r;
        uint2 q2 = make_uint2(0u, 0u);
        float qs = 0.0f;
        if (rq < n_out) {
            const int32_t ir = i_first + 3 * rq;
            const int32_t tr = (s0 + ir) / 3;
            const float * qp_ptr = conv_silu + static_cast<int64_t>(tr) * gdp_local_conv_dim + h * gdp_qk_dim;
            float4 qv = __ldg(reinterpret_cast<const float4 *>(qp_ptr) + lane);
            const float ss = warp_sum(qv.x * qv.x + qv.y * qv.y + qv.z * qv.z + qv.w * qv.w);
            const float iv = rsqrtf(ss + 1e-6f) * kQScale;
            qv.x *= iv; qv.y *= iv; qv.z *= iv; qv.w *= iv;
            const float mx = tc::warp_max_f32(fmaxf(fmaxf(fabsf(qv.x), fabsf(qv.y)),
                                                    fmaxf(fabsf(qv.z), fabsf(qv.w))));
            const int32_t e  = tc::range_exp14(mx);
            const float   sc = (mx > 0.0f && isfinite(mx)) ? tc::pow2_f32(e) : 0.0f;
            qs = (mx > 0.0f && isfinite(mx)) ? tc::pow2_f32(-e) : 0.0f;
            q2 = make_uint2(tc::pack2_rn(qv.x * sc, qv.y * sc), tc::pack2_rn(qv.z * sc, qv.w * sc));
        }
        *reinterpret_cast<uint2 *>(Qs16 + rq * kKsLd + lane * 4) = q2;
        *reinterpret_cast<uint2 *>(g_q16 + rq * kWyK + lane * 4) = q2;
        if (lane == 0) {
            qsc[rq]             = qs;
            item[kWyOffQsc + rq] = qs;
        }
    }

    // 1C. Cumulative log-decay Gs[64], beta Bs[64], SBs[64] = beta * exp(G), wy_eg.
    if (tid < 32) {
        const float neg_exp_a = -expf(__ldg(a_log + h));
        const float dtb       = __ldg(dt_bias + h);
        auto load_g = [&](int32_t i) -> float {
            if (i >= L) return 0.0f;
            const int32_t s = s0 + i;
            const int32_t t = s / 3;
            const int32_t u = s - t * 3;
            if (u != 0) return 0.0f;
            return neg_exp_a * softplus_f32(__ldg(decay_beta + static_cast<int64_t>(t) * gdp_local_db_dim + h) + dtb);
        };
        auto load_b = [&](int32_t i) -> float {
            if (i >= L) return 0.0f;
            const int32_t s  = s0 + i;
            const int32_t t  = s / 3;
            const int32_t u  = s - t * 3;
            const float   bl = __ldg(decay_beta + static_cast<int64_t>(t) * gdp_local_db_dim +
                                     gdp_local_v_heads + h * gdp_num_householder + u);
            return 1.0f / (1.0f + expf(-bl));
        };
        float g0 = load_g(lane);
        float g1 = load_g(lane + 32);
#pragma unroll
        for (int32_t o = 1; o < 32; o <<= 1) {
            const float u0 = __shfl_up_sync(0xffffffffu, g0, o);
            const float u1 = __shfl_up_sync(0xffffffffu, g1, o);
            if (lane >= o) { g0 += u0; g1 += u1; }
        }
        g1 += __shfl_sync(0xffffffffu, g0, 31);
        const float b0 = load_b(lane);
        const float b1 = load_b(lane + 32);
        const float e0 = expf(g0);
        const float e1 = expf(g1);
        Gs[lane]              = g0;
        Gs[lane + 32]         = g1;
        Bs[lane]              = b0;
        Bs[lane + 32]         = b1;
        SBs[lane]             = b0 * e0;
        SBs[lane + 32]        = b1 * e1;
        item[kWyOffEg + lane]      = e0;
        item[kWyOffEg + lane + 32] = e1;
    }
    __syncthreads();

    if (tid < kWyC) {
        item[kWyOffWd + tid] = (tid < L) ? expf(Gs[kWyC - 1] - Gs[tid]) : 0.0f;
    }
    if (tid < kWyRQ) {
        item[kWyOffEgQ + tid] = (tid < n_out) ? expf(Gs[i_first + 3 * tid]) : 0.0f;
    }

    // Write K^T [128, 64] FP16 to global wy_kt for Phase 3A & scan.
    {
        uint32_t * g_kt = reinterpret_cast<uint32_t *>(item + kWyOffKT);
        for (int32_t e = tid; e < kWyK * (kWyC / 2); e += 256) {
            const int32_t c  = e / (kWyC / 2);
            const int32_t sp = e % (kWyC / 2);
            const uint32_t lo = Ks16[(2 * sp) * kKsLd + c];
            const uint32_t hi = Ks16[(2 * sp + 1) * kKsLd + c];
            g_kt[e] = lo | (hi << 16);
        }
    }

    // 2A. HMMA.884 KKT -> strict lower triangular blocks of As (8 warps: 4 M-blocks x 2 N-halves).
    {
        const int32_t mi = warp >> 1; // 0..3
        const int32_t nh = warp & 1;  // 0..1
#pragma unroll
        for (int32_t nj = 0; nj < 2; ++nj) {
            const int32_t nb = nh * 2 + nj;
            if (nb <= mi) {
                float acc[8] = {};
                const uint16_t * ar = Ks16 + (mi * 16 + 8 * (qp & 1) + ra) * kKsLd;
                const uint16_t * br = Ks16 + (nb * 16 + 8 * (qp >> 1) + ra) * kKsLd;
#pragma unroll 8
                for (int32_t ks = 0; ks < kWyK / 4; ++ks) {
                    const uint2 a2 = wy_lds64(ar + 4 * ks);
                    const uint2 b2 = wy_lds64(br + 4 * ks);
                    tc::detail::mma884(acc, a2.x, a2.y, b2.x, b2.y);
                }
                float * ab = wy_blk(As, mi, nb);
#pragma unroll
                for (int32_t i = 0; i < 8; ++i) {
                    const int32_t r_in = 8 * (qp & 1) + lr + (i & 2);
                    const int32_t c_in = 8 * (qp >> 1) + cc + (i & 5);
                    const int32_t tr   = mi * 16 + r_in;
                    const int32_t sc_c = nb * 16 + c_in;
                    ab[r_in * (kWyDb + 1) + c_in] =
                        (tr < L && sc_c < tr) ? (Bs[tr] * expf(Gs[tr] - Gs[sc_c]) * acc[i]) : 0.0f;
                }
            }
        }
    }

    // 2B. HMMA.884 QKT [32, 64] -> causal decay-masked P16 + psc written directly to wy_p / wy_psc.
    {
        const int32_t mi = warp >> 2; // 0..1 (16 Q-rows)
        const int32_t nb = warp & 3;  // 0..3 (16 K-cols)
        float acc[8] = {};
        const uint16_t * qr = Qs16 + (mi * 16 + 8 * (qp & 1) + ra) * kKsLd;
        const uint16_t * kr = Ks16 + (nb * 16 + 8 * (qp >> 1) + ra) * kKsLd;
#pragma unroll 8
        for (int32_t ks = 0; ks < kWyK / 4; ++ks) {
            const uint2 a2 = wy_lds64(qr + 4 * ks);
            const uint2 b2 = wy_lds64(kr + 4 * ks);
            tc::detail::mma884(acc, a2.x, a2.y, b2.x, b2.y);
        }
        float mx[2] = {0.0f, 0.0f};
#pragma unroll
        for (int32_t i = 0; i < 8; ++i) {
            const int32_t rq   = mi * 16 + 8 * (qp & 1) + lr + (i & 2);
            const int32_t sc_c = nb * 16 + 8 * (qp >> 1) + cc + (i & 5);
            float pv = 0.0f;
            if (rq < n_out) {
                const int32_t ir = i_first + 3 * rq;
                if (sc_c <= ir) {
                    pv = expf(Gs[ir] - Gs[sc_c]) * (acc[i] * qsc[rq]);
                }
            }
            acc[i] = pv;
            mx[(i >> 1) & 1] = fmaxf(mx[(i >> 1) & 1], fabsf(pv));
        }
#pragma unroll
        for (int32_t rh = 0; rh < 2; ++rh) {
            mx[rh] = fmaxf(mx[rh], __shfl_xor_sync(0xffffffffu, mx[rh], 2));
            mx[rh] = fmaxf(mx[rh], __shfl_xor_sync(0xffffffffu, mx[rh], 8));
            if ((lane & 10) == 0) {
                const int32_t rq = mi * 16 + 8 * (qp & 1) + lr + 2 * rh;
                Rmax[rq * 4 + nb] = mx[rh];
            }
        }
        __syncthreads();
        uint16_t * g_p16 = reinterpret_cast<uint16_t *>(item + kWyOffP);
#pragma unroll
        for (int32_t rh = 0; rh < 2; ++rh) {
            const int32_t rq = mi * 16 + 8 * (qp & 1) + lr + 2 * rh;
            const float   rm = fmaxf(fmaxf(Rmax[rq * 4 + 0], Rmax[rq * 4 + 1]),
                                     fmaxf(Rmax[rq * 4 + 2], Rmax[rq * 4 + 3]));
            const int32_t e  = tc::range_exp14(rm);
            const float   sc = (rm > 0.0f && isfinite(rm)) ? tc::pow2_f32(e) : 0.0f;
            const int32_t c0 = nb * 16 + 8 * (qp >> 1) + cc;
            *reinterpret_cast<uint32_t *>(g_p16 + rq * kWyC + c0) =
                tc::pack2_rn(acc[2 * rh] * sc, acc[2 * rh + 1] * sc);
            *reinterpret_cast<uint32_t *>(g_p16 + rq * kWyC + c0 + 4) =
                tc::pack2_rn(acc[2 * rh + 4] * sc, acc[2 * rh + 5] * sc);
            if (nb == 0 && (lane & 10) == 0) {
                item[kWyOffPsc + rq] = (rm > 0.0f && isfinite(rm)) ? tc::pow2_f32(-e) : 0.0f;
            }
        }
    }
    __syncthreads(); // Qs16 in Region 2 & Rmax in Region 3 are now free!

    // 3. Block-triangular inversion (I + A)^{-1} -> Ts (4 diagonal 16x16 blocks + off-diagonal dist 1..3).
    {
        if (warp < kWyNbd && lane < kWyDb) {
            const float * ab = wy_blk(As, warp, warp);
            float x[kWyDb];
#pragma unroll
            for (int32_t r = 0; r < kWyDb; ++r) {
                float v = (r == lane) ? 1.0f : 0.0f;
#pragma unroll
                for (int32_t q = 0; q < r; ++q) {
                    v = fmaf(-ab[r * (kWyDb + 1) + q], x[q], v);
                }
                x[r] = v;
            }
            float * tb = wy_blk(Ts, warp, warp);
#pragma unroll
            for (int32_t r = 0; r < kWyDb; ++r) {
                tb[r * (kWyDb + 1) + lane] = x[r];
            }
        }
    }
    __syncthreads();

#pragma unroll 1
    for (int32_t dist = 1; dist < kWyNbd; ++dist) {
        const int32_t pairs = kWyNbd - dist;
        for (int32_t e = tid; e < pairs * kWyDb * kWyDb; e += 256) {
            const int32_t pr = e / (kWyDb * kWyDb);
            const int32_t r  = (e / kWyDb) % kWyDb;
            const int32_t c  = e % kWyDb;
            const int32_t j  = pr;
            const int32_t i  = pr + dist;
            float v = 0.0f;
            for (int32_t k = j; k < i; ++k) {
                const float * ab = wy_blk(As, i, k);
                const float * tb = wy_blk(Ts, k, j);
#pragma unroll
                for (int32_t q = 0; q < kWyDb; ++q) {
                    v = fmaf(ab[r * (kWyDb + 1) + q], tb[q * (kWyDb + 1) + c], v);
                }
            }
            Xs[pr * kWyBs + r * (kWyDb + 1) + c] = v;
        }
        __syncthreads();
        for (int32_t e = tid; e < pairs * kWyDb * kWyDb; e += 256) {
            const int32_t pr = e / (kWyDb * kWyDb);
            const int32_t r  = (e / kWyDb) % kWyDb;
            const int32_t c  = e % kWyDb;
            const int32_t j  = pr;
            const int32_t i  = pr + dist;
            const float * tb = wy_blk(Ts, i, i);
            float v = 0.0f;
            for (int32_t q = 0; q <= r; ++q) {
                v = fmaf(tb[r * (kWyDb + 1) + q], Xs[pr * kWyBs + q * (kWyDb + 1) + c], v);
            }
            wy_blk(Ts, i, j)[r * (kWyDb + 1) + c] = -v;
        }
        __syncthreads();
    }
    // As (Region 1), Ks16 (Region 0), Xs (Region 3) are now free!

    // 4A. W = T_inv @ diag(beta * exp(G)) @ K [64, 128] via HMMA.884 -> wy_w + wy_wsc.
    {
        // Load K16T [128, 64] -> Region 0 K16T [128][68].
        const uint32_t * g_kt = reinterpret_cast<const uint32_t *>(item + kWyOffKT);
        for (int32_t e = tid; e < kWyK * (kWyC / 2); e += 256) {
            const int32_t c  = e / (kWyC / 2);
            const int32_t sp = e % (kWyC / 2);
            reinterpret_cast<uint32_t *>(K16T + c * kT16Ld)[sp] = g_kt[e];
        }
        // Build T16_w [64][68] + tsc[64] in Region 1 from Ts and SBs.
#pragma unroll 1
        for (int32_t r = 0; r < 8; ++r) {
            const int32_t i  = warp * 8 + r;
            const int32_t ib = i >> 4;
            const int32_t ir = i & 15;
            const int32_t j0 = lane * 2;
            const int32_t jb = j0 >> 4;
            const int32_t jc = j0 & 15;
            float v0 = 0.0f, v1 = 0.0f;
            if (jb <= ib) {
                const float * tb = wy_blk(Ts, ib, jb);
                v0 = tb[ir * (kWyDb + 1) + jc]     * SBs[j0];
                v1 = tb[ir * (kWyDb + 1) + jc + 1] * SBs[j0 + 1];
            }
            const float   mx = tc::warp_max_f32(fmaxf(fabsf(v0), fabsf(v1)));
            const int32_t e  = tc::range_exp14(mx);
            const float   sc = (mx > 0.0f && isfinite(mx)) ? tc::pow2_f32(e) : 0.0f;
            *reinterpret_cast<uint32_t *>(T16 + i * kT16Ld + j0) = tc::pack2_rn(v0 * sc, v1 * sc);
            if (lane == 0) {
                tsc[i] = (mx > 0.0f && isfinite(mx)) ? tc::pow2_f32(-e) : 0.0f;
            }
        }
    }
    __syncthreads();

    {
        const int32_t mi = warp >> 1; // 0..3 (16 rows)
        const int32_t nw = warp & 1;  // 0..1 (64 cols = 4 tiles of 16)
        float aw[4][8] = {};
        const uint16_t * tr = T16 + (mi * 16 + 8 * (qp & 1) + ra) * kT16Ld;
#pragma unroll
        for (int32_t ks = 0; ks < kWyC / 4; ++ks) {
            const uint2 a2 = wy_lds64(tr + 4 * ks);
#pragma unroll
            for (int32_t ni = 0; ni < 4; ++ni) {
                const uint2 b2 = wy_lds64(K16T + (nw * 64 + ni * 16 + 8 * (qp >> 1) + ra) * kT16Ld + 4 * ks);
                tc::detail::mma884(aw[ni], a2.x, a2.y, b2.x, b2.y);
            }
        }
        float mx[2] = {0.0f, 0.0f};
#pragma unroll
        for (int32_t ni = 0; ni < 4; ++ni) {
#pragma unroll
            for (int32_t i = 0; i < 8; ++i) {
                mx[(i >> 1) & 1] = fmaxf(mx[(i >> 1) & 1], fabsf(aw[ni][i]));
            }
        }
#pragma unroll
        for (int32_t rh = 0; rh < 2; ++rh) {
            mx[rh] = fmaxf(mx[rh], __shfl_xor_sync(0xffffffffu, mx[rh], 2));
            mx[rh] = fmaxf(mx[rh], __shfl_xor_sync(0xffffffffu, mx[rh], 8));
            if ((lane & 10) == 0) {
                const int32_t row = mi * 16 + 8 * (qp & 1) + lr + 2 * rh;
                Rmax[row * 2 + nw] = mx[rh];
            }
        }
        __syncthreads();
        uint16_t * g_w16 = reinterpret_cast<uint16_t *>(item + kWyOffW);
#pragma unroll
        for (int32_t rh = 0; rh < 2; ++rh) {
            const int32_t row = mi * 16 + 8 * (qp & 1) + lr + 2 * rh;
            const float   rm  = fmaxf(Rmax[row * 2 + 0], Rmax[row * 2 + 1]);
            const int32_t e   = tc::range_exp14(rm);
            const float   sc  = (rm > 0.0f && isfinite(rm)) ? tc::pow2_f32(e) : 0.0f;
#pragma unroll
            for (int32_t ni = 0; ni < 4; ++ni) {
                const int32_t c0 = nw * 64 + ni * 16 + 8 * (qp >> 1) + cc;
                *reinterpret_cast<uint32_t *>(g_w16 + row * kWyK + c0) =
                    tc::pack2_rn(aw[ni][2 * rh] * sc, aw[ni][2 * rh + 1] * sc);
                *reinterpret_cast<uint32_t *>(g_w16 + row * kWyK + c0 + 4) =
                    tc::pack2_rn(aw[ni][2 * rh + 4] * sc, aw[ni][2 * rh + 5] * sc);
            }
            if (nw == 0 && (lane & 10) == 0) {
                item[kWyOffWsc + row] = (rm > 0.0f && isfinite(rm)) ? (tsc[row] * tc::pow2_f32(-e)) : 0.0f;
            }
        }
    }
    __syncthreads();

    // 4B. U = T_inv @ diag(beta) @ V [64, 64] via HMMA.884 -> global wy_u (FP32).
    {
        // Build T16_u [64][68] + tsc[64] in Region 1 from Ts and Bs.
#pragma unroll 1
        for (int32_t r = 0; r < 8; ++r) {
            const int32_t i  = warp * 8 + r;
            const int32_t ib = i >> 4;
            const int32_t ir = i & 15;
            const int32_t j0 = lane * 2;
            const int32_t jb = j0 >> 4;
            const int32_t jc = j0 & 15;
            float v0 = 0.0f, v1 = 0.0f;
            if (jb <= ib) {
                const float * tb = wy_blk(Ts, ib, jb);
                v0 = tb[ir * (kWyDb + 1) + jc]     * Bs[j0];
                v1 = tb[ir * (kWyDb + 1) + jc + 1] * Bs[j0 + 1];
            }
            const float   mx = tc::warp_max_f32(fmaxf(fabsf(v0), fabsf(v1)));
            const int32_t e  = tc::range_exp14(mx);
            const float   sc = (mx > 0.0f && isfinite(mx)) ? tc::pow2_f32(e) : 0.0f;
            *reinterpret_cast<uint32_t *>(T16 + i * kT16Ld + j0) = tc::pack2_rn(v0 * sc, v1 * sc);
            if (lane == 0) {
                tsc[i] = (mx > 0.0f && isfinite(mx)) ? tc::pow2_f32(-e) : 0.0f;
            }
        }
        // Load V [64, 64] FP32 into Region 0 VsF[64][68] (4 float4s per thread across 64*16 = 1024 float4s).
#pragma unroll
        for (int32_t q = 0; q < 4; ++q) {
            const int32_t e  = tid + q * 256;
            const int32_t i  = e >> 4; // 0..63
            const int32_t c4 = e & 15; // 0..15 (cols 4*c4..+3)
            float4 vv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (i < L) {
                const int32_t s = s0 + i;
                const int32_t t = s / 3;
                const int32_t u = s - t * 3;
                const float * vp = conv_silu + static_cast<int64_t>(t) * gdp_local_conv_dim +
                                   gdp_local_q_dim + gdp_local_k_dim + (h * gdp_num_householder + u) * gdp_v_dim;
                vv = __ldg(reinterpret_cast<const float4 *>(vp) + c4);
            }
            reinterpret_cast<float4 *>(VsF + i * kVLd)[c4] = vv;
        }
    }
    __syncthreads(); // Ts in Region 2 is now free!

    // Transpose & column-scale VsF[64][68] -> Region 2 V16T[64][68] + vsc[64] (Trap A safe!).
    {
#pragma unroll 1
        for (int32_t r = 0; r < 8; ++r) {
            const int32_t col = warp * 8 + r;
            const float   v0  = VsF[(lane * 2)     * kVLd + col];
            const float   v1  = VsF[(lane * 2 + 1) * kVLd + col];
            const float   mx  = tc::warp_max_f32(fmaxf(fabsf(v0), fabsf(v1)));
            const int32_t e   = tc::range_exp14(mx);
            const float   sc  = (mx > 0.0f && isfinite(mx)) ? tc::pow2_f32(e) : 0.0f;
            *reinterpret_cast<uint32_t *>(V16T + col * kT16Ld + lane * 2) = tc::pack2_rn(v0 * sc, v1 * sc);
            if (lane == 0) {
                vsc[col] = (mx > 0.0f && isfinite(mx)) ? tc::pow2_f32(-e) : 0.0f;
            }
        }
    }
    __syncthreads();

    {
        const int32_t mi = warp >> 1; // 0..3 (16 rows)
        const int32_t nw = warp & 1;  // 0..1 (32 cols = 2 tiles of 16)
        float au[2][8] = {};
        const uint16_t * tr = T16 + (mi * 16 + 8 * (qp & 1) + ra) * kT16Ld;
#pragma unroll
        for (int32_t ks = 0; ks < kWyC / 4; ++ks) {
            const uint2 a2 = wy_lds64(tr + 4 * ks);
#pragma unroll
            for (int32_t ni = 0; ni < 2; ++ni) {
                const uint2 b2 = wy_lds64(V16T + (nw * 32 + ni * 16 + 8 * (qp >> 1) + ra) * kT16Ld + 4 * ks);
                tc::detail::mma884(au[ni], a2.x, a2.y, b2.x, b2.y);
            }
        }
        float * g_u = item + kWyOffU;
#pragma unroll
        for (int32_t ni = 0; ni < 2; ++ni) {
#pragma unroll
            for (int32_t i = 0; i < 8; ++i) {
                const int32_t row = mi * 16 + 8 * (qp & 1) + lr + (i & 2);
                const int32_t col = nw * 32 + ni * 16 + 8 * (qp >> 1) + cc + (i & 5);
                g_u[row * kWyV + col] = (au[ni][i] * tsc[row]) * vsc[col];
            }
        }
    }
}

// Kernel 2: Sequential Chunkwise WY State Scan across 48 CTAs (12 local heads x 4 slices of 16 V-rows).
// 128 threads (4 warps), 31.3 KiB static smem -> 3 CTAs/SM on SM70, state stays FP32 in registers (m[2][8]), STACK:0 LOCAL:0.
__global__ void __launch_bounds__(128, 3)
gdp_wy_scan_kernel(const float * __restrict__ wy_buf,
                   float * __restrict__ ssm_pool_seq,
                   float * __restrict__ core_out,
                   int32_t T, int32_t n_chunks, int32_t read_slot, int32_t out_slot) {
    constexpr int32_t kSlices = 4;
    constexpr int32_t kSrow   = kWyV / kSlices; // 16 V-rows/CTA
    constexpr int32_t kSaLd   = 132;
    constexpr int32_t kSbLd   = 68;
    constexpr int32_t kVpLd   = 17;

    constexpr int32_t kScW   = 0;
    constexpr int32_t kScQ   = kScW + kWyC * kSaLd * 2;          // 16,896
    constexpr int32_t kScM   = kScQ + kWyRQ * kSaLd * 2;         // 25,344 -> end 29,568
    constexpr int32_t kScP   = 0;
    constexpr int32_t kScKT  = kScP + kWyRQ * kSbLd * 2;         // 4,352
    constexpr int32_t kScVF  = kScKT + kWyK * kSbLd * 2;         // 21,760
    constexpr int32_t kScVT  = kScVF + kWyC * kVpLd * 4;         // 26,112
    constexpr int32_t kScVW  = kScVT + kSrow * kSbLd * 2;        // 28,288 -> end 30,464
    constexpr int32_t kScBase = (kScM + kSrow * kSaLd * 2 > kScVW + kSrow * kSbLd * 2)
                                    ? (kScM + kSrow * kSaLd * 2)
                                    : (kScVW + kSrow * kSbLd * 2);
    constexpr int32_t kScFloats = kWyC * 3 + kWyRQ * 3 + kSrow * 7; // 192 + 96 + 112 = 400 floats (1,600 B)
    constexpr int32_t kScanSmem = kScBase + kScFloats * 4;          // 32,064 B (31.31 KiB)
    static_assert(kScanSmem <= 32 * 1024, "gdp_wy_scan_kernel fits <= 32 KiB for 3 CTAs/SM");

    __shared__ __align__(16) uint8_t smem[kScanSmem];

    uint16_t * W16   = reinterpret_cast<uint16_t *>(smem + kScW);
    uint16_t * Q16   = reinterpret_cast<uint16_t *>(smem + kScQ);
    uint16_t * Ms16  = reinterpret_cast<uint16_t *>(smem + kScM);
    uint16_t * P16   = reinterpret_cast<uint16_t *>(smem + kScP);
    uint16_t * K16T  = reinterpret_cast<uint16_t *>(smem + kScKT);
    float *    VpF   = reinterpret_cast<float *>(smem + kScVF);
    uint16_t * Vp16T = reinterpret_cast<uint16_t *>(smem + kScVT);
    uint16_t * VW16  = reinterpret_cast<uint16_t *>(smem + kScVW);

    float * wsc  = reinterpret_cast<float *>(smem + kScBase);
    float * qsc  = wsc + kWyC;
    float * psc  = qsc + kWyRQ;
    float * egs  = psc + kWyRQ;
    float * wds  = egs + kWyC;
    float * egq  = wds + kWyC;
    float * msc  = egq + kWyRQ;
    float * vsc  = msc + kSrow;
    float * vmul = vsc + kSrow;
    float * rmax = vmul + kSrow; // [4][16]

    const int32_t h    = static_cast<int32_t>(blockIdx.x) / kSlices; // 0..11
    const int32_t p    = static_cast<int32_t>(blockIdx.x) % kSlices; // 0..3
    const int32_t tid  = static_cast<int32_t>(threadIdx.x);
    const int32_t warp = tid >> 5; // 0..3
    const int32_t lane = tid & 31;
    const int32_t qp   = (lane >> 2) & 3;
    const int32_t ra   = (lane & 3) | ((lane >> 2) & 4);
    const int32_t lr   = ((lane & 16) ? 4 : 0) | (lane & 1);
    const int32_t cc   = 2 * ((lane >> 1) & 1);

    const float * st_in  = ssm_pool_seq + static_cast<int64_t>(read_slot) * gdp_state_pool::ssm_slot_elems +
                           (static_cast<int64_t>(h) * gdp_v_dim + p * kSrow) * gdp_qk_dim;
    float *       st_out = ssm_pool_seq + static_cast<int64_t>(out_slot) * gdp_state_pool::ssm_slot_elems +
                           (static_cast<int64_t>(h) * gdp_v_dim + p * kSrow) * gdp_qk_dim;

    // Load initial state M[16, 128] into FP32 registers: warp wk owns K cols [32*wk .. 32*wk+31].
    float m[2][8];
#pragma unroll
    for (int32_t ni = 0; ni < 2; ++ni) {
#pragma unroll
        for (int32_t i = 0; i < 8; ++i) {
            const int32_t j = 8 * (qp & 1) + lr + (i & 2);
            const int32_t k = 32 * warp + 16 * ni + 8 * (qp >> 1) + cc + (i & 5);
            m[ni][i] = st_in[j * kWyK + k];
        }
    }

    auto rebuild_m16 = [&]() {
        float mx[2] = {0.0f, 0.0f};
#pragma unroll
        for (int32_t ni = 0; ni < 2; ++ni) {
#pragma unroll
            for (int32_t i = 0; i < 8; ++i) {
                mx[(i >> 1) & 1] = fmaxf(mx[(i >> 1) & 1], fabsf(m[ni][i]));
            }
        }
#pragma unroll
        for (int32_t rh = 0; rh < 2; ++rh) {
            mx[rh] = fmaxf(mx[rh], __shfl_xor_sync(0xffffffffu, mx[rh], 2));
            mx[rh] = fmaxf(mx[rh], __shfl_xor_sync(0xffffffffu, mx[rh], 8));
            if ((lane & 10) == 0) {
                rmax[warp * kSrow + 8 * (qp & 1) + lr + 2 * rh] = mx[rh];
            }
        }
        __syncthreads();
#pragma unroll
        for (int32_t rh = 0; rh < 2; ++rh) {
            const int32_t j  = 8 * (qp & 1) + lr + 2 * rh;
            const float   rm = fmaxf(fmaxf(rmax[j], rmax[kSrow + j]),
                                     fmaxf(rmax[2 * kSrow + j], rmax[3 * kSrow + j]));
            const int32_t e  = tc::range_exp14(rm);
            const float   sc = (rm > 0.0f && isfinite(rm)) ? tc::pow2_f32(e) : 0.0f;
#pragma unroll
            for (int32_t ni = 0; ni < 2; ++ni) {
                const int32_t k = 32 * warp + 16 * ni + 8 * (qp >> 1) + cc;
                *reinterpret_cast<uint32_t *>(Ms16 + j * kSaLd + k) =
                    tc::pack2_rn(m[ni][2 * rh] * sc, m[ni][2 * rh + 1] * sc);
                *reinterpret_cast<uint32_t *>(Ms16 + j * kSaLd + k + 4) =
                    tc::pack2_rn(m[ni][2 * rh + 4] * sc, m[ni][2 * rh + 5] * sc);
            }
            if (warp == 0 && (lane & 10) == 0) {
                msc[j] = (rm > 0.0f && isfinite(rm)) ? tc::pow2_f32(-e) : 0.0f;
            }
        }
        __syncthreads();
    };

    rebuild_m16();

    const int32_t S = T * gdp_num_householder;
#pragma unroll 1
    for (int32_t bi = 0; bi < n_chunks; ++bi) {
        const int32_t s0      = bi * kWyC;
        const int32_t L       = min(kWyC, S - s0);
        const int32_t rem0    = s0 % 3;
        const int32_t i_first = (2 - rem0 + 3) % 3;
        const int32_t n_out   = (i_first < L) ? ((L - 1 - i_first) / 3 + 1) : 0;
        const float * item    = wy_buf + (static_cast<int64_t>(bi) * gdp_local_v_heads + h) * kWyItemFloats;

        // Phase A: Load W16 [64, 128], Q16 [32, 128], scalars, and U slice [64, 16].
        const uint2 * g_w16 = reinterpret_cast<const uint2 *>(item + kWyOffW);
        const uint2 * g_q16 = reinterpret_cast<const uint2 *>(item + kWyOffQ);
        for (int32_t r = 0; r < 16; ++r) {
            const int32_t row = warp * 16 + r;
            *reinterpret_cast<uint2 *>(W16 + row * kSaLd + 4 * lane) = __ldg(g_w16 + row * (kWyK / 4) + lane);
        }
        for (int32_t r = 0; r < 8; ++r) {
            const int32_t row = warp * 8 + r;
            *reinterpret_cast<uint2 *>(Q16 + row * kSaLd + 4 * lane) = __ldg(g_q16 + row * (kWyK / 4) + lane);
        }
        if (tid < kWyC) {
            wsc[tid] = __ldg(item + kWyOffWsc + tid);
            egs[tid] = __ldg(item + kWyOffEg + tid);
            wds[tid] = __ldg(item + kWyOffWd + tid);
        }
        if (tid < kWyRQ) {
            qsc[tid] = __ldg(item + kWyOffQsc + tid);
            egq[tid] = __ldg(item + kWyOffEgQ + tid);
        }
        float uv[8];
#pragma unroll
        for (int32_t i = 0; i < 8; ++i) {
            const int32_t row = 16 * warp + 8 * (qp & 1) + lr + (i & 2);
            const int32_t j   = 8 * (qp >> 1) + cc + (i & 5);
            uv[i] = __ldg(item + kWyOffU + row * kWyV + p * kSrow + j);
        }
        __syncthreads();

        // HMMA.884: aw = W @ M^T [64, 16] (all 4 warps), aq = Q @ M^T [32, 16] (warps 0, 1).
        float aw[8] = {};
        float aq[8] = {};
        {
            const uint16_t * wr = W16 + (16 * warp + 8 * (qp & 1) + ra) * kSaLd;
            const uint16_t * mr = Ms16 + (8 * (qp >> 1) + ra) * kSaLd;
            const uint16_t * qr = Q16 + (16 * (warp & 1) + 8 * (qp & 1) + ra) * kSaLd;
#pragma unroll 8
            for (int32_t ks = 0; ks < kWyK / 4; ++ks) {
                const uint2 bm = wy_lds64(mr + 4 * ks);
                const uint2 w2 = wy_lds64(wr + 4 * ks);
                tc::detail::mma884(aw, w2.x, w2.y, bm.x, bm.y);
                if (warp < 2) {
                    const uint2 q2 = wy_lds64(qr + 4 * ks);
                    tc::detail::mma884(aq, q2.x, q2.y, bm.x, bm.y);
                }
            }
        }
        float vp[8], yq[8];
#pragma unroll
        for (int32_t i = 0; i < 8; ++i) {
            const int32_t row = 16 * warp + 8 * (qp & 1) + lr + (i & 2);
            const int32_t j   = 8 * (qp >> 1) + cc + (i & 5);
            vp[i] = uv[i] - (aw[i] * wsc[row]) * msc[j];
            if (warp < 2) {
                yq[i] = egq[row] * ((aq[i] * qsc[row]) * msc[j]);
            }
        }

        // Phase B: Stage P16 [32, 68], K16T [128, 68], VpF [64, 17].
        const uint32_t * g_p16 = reinterpret_cast<const uint32_t *>(item + kWyOffP);
        const uint32_t * g_kt  = reinterpret_cast<const uint32_t *>(item + kWyOffKT);
        uint32_t pw[8];
#pragma unroll
        for (int32_t r = 0; r < 8; ++r) {
            pw[r] = __ldg(g_p16 + (warp * 8 + r) * (kWyC / 2) + lane);
        }
        const float ps_val = (tid < kWyRQ) ? __ldg(item + kWyOffPsc + tid) : 0.0f;
        __syncthreads(); // W16, Q16, Ms16 are now free!

#pragma unroll
        for (int32_t i = 0; i < 8; ++i) {
            const int32_t row = 16 * warp + 8 * (qp & 1) + lr + (i & 2);
            const int32_t j   = 8 * (qp >> 1) + cc + (i & 5);
            VpF[row * kVpLd + j] = (row < L) ? vp[i] : 0.0f;
        }
#pragma unroll
        for (int32_t r = 0; r < 8; ++r) {
            *reinterpret_cast<uint32_t *>(P16 + (warp * 8 + r) * kSbLd + 2 * lane) = pw[r];
        }
        if (tid < kWyRQ) {
            psc[tid] = ps_val;
        }
        for (int32_t e = tid; e < kWyK * (kWyC / 2); e += 128) {
            const int32_t c  = e / (kWyC / 2);
            const int32_t sp = e % (kWyC / 2);
            reinterpret_cast<uint32_t *>(K16T + c * kSbLd)[sp] = __ldg(g_kt + e);
        }
        __syncthreads();

        if (tid < kSrow) {
            float mx = 0.0f;
            for (int32_t s = 0; s < kWyC; ++s) {
                mx = fmaxf(mx, fabsf(VpF[s * kVpLd + tid]));
            }
            const int32_t e = tc::range_exp14(mx);
            vmul[tid] = (mx > 0.0f && isfinite(mx)) ? tc::pow2_f32(e) : 0.0f;
            vsc[tid]  = (mx > 0.0f && isfinite(mx)) ? tc::pow2_f32(-e) : 0.0f;
        }
        __syncthreads();

        for (int32_t idx = tid; idx < kSrow * kWyC; idx += 128) {
            const int32_t s = idx & (kWyC - 1);
            const int32_t j = idx / kWyC;
            const float   v = VpF[s * kVpLd + j] * vmul[j];
            Vp16T[j * kSbLd + s] = __half_as_ushort(__float2half_rn(v));
            VW16[j * kSbLd + s]  = __half_as_ushort(__float2half_rn(wds[s] * v));
        }
        __syncthreads();

        // Phase : Readout O = Y + P @ Vp^T (warps 0, 1) -> core_out[t_r, h, p*16+j].
        if (warp < 2) {
            float ao[8] = {};
            const uint16_t * pr = P16 + (16 * warp + 8 * (qp & 1) + ra) * kSbLd;
            const uint16_t * vr = Vp16T + (8 * (qp >> 1) + ra) * kSbLd;
#pragma unroll
            for (int32_t ks = 0; ks < kWyC / 4; ++ks) {
                const uint2 a2 = wy_lds64(pr + 4 * ks);
                const uint2 b2 = wy_lds64(vr + 4 * ks);
                tc::detail::mma884(ao, a2.x, a2.y, b2.x, b2.y);
            }
#pragma unroll
            for (int32_t i = 0; i < 8; ++i) {
                const int32_t rq = 16 * warp + 8 * (qp & 1) + lr + (i & 2);
                const int32_t j  = 8 * (qp >> 1) + cc + (i & 5);
                if (rq < n_out) {
                    const int32_t tr = (s0 + i_first + 3 * rq) / 3;
                    core_out[static_cast<int64_t>(tr) * gdp_local_o_dim + h * gdp_v_dim + p * kSrow + j] =
                        yq[i] + (ao[i] * psc[rq]) * vsc[j];
                }
            }
        }

        // Phase C2: State advance M <- exp(G_end) * M + VW16 @ K16T^T (all 4 warps).
        {
            float am[2][8] = {};
            const uint16_t * vr = VW16 + (8 * (qp & 1) + ra) * kSbLd;
#pragma unroll
            for (int32_t ks = 0; ks < kWyC / 4; ++ks) {
                const uint2 a2 = wy_lds64(vr + 4 * ks);
#pragma unroll
                for (int32_t ni = 0; ni < 2; ++ni) {
                    const uint2 b2 = wy_lds64(K16T + (32 * warp + 16 * ni + 8 * (qp >> 1) + ra) * kSbLd + 4 * ks);
                    tc::detail::mma884(am[ni], a2.x, a2.y, b2.x, b2.y);
                }
            }
            const float dc = egs[kWyC - 1];
#pragma unroll
            for (int32_t ni = 0; ni < 2; ++ni) {
#pragma unroll
                for (int32_t i = 0; i < 8; ++i) {
                    const int32_t j = 8 * (qp & 1) + lr + (i & 2);
                    m[ni][i] = fmaf(dc, m[ni][i], am[ni][i] * vsc[j]);
                }
            }
        }

        if (bi + 1 < n_chunks) {
            rebuild_m16();
        }
    }

    // Store final FP32 state M[16, 128] -> ssm_pool_seq[out_slot].
#pragma unroll
    for (int32_t ni = 0; ni < 2; ++ni) {
#pragma unroll
        for (int32_t i = 0; i < 8; ++i) {
            const int32_t j = 8 * (qp & 1) + lr + (i & 2);
            const int32_t k = 32 * warp + 16 * ni + 8 * (qp >> 1) + cc + (i & 5);
            st_out[j * kWyK + k] = m[ni][i];
        }
    }
}

} // namespace

bool gdp_state_pool::init(int32_t device, int32_t n_seqs, std::string & err) {
    release();
    if (n_seqs <= 0) {
        err = "gdp_state_pool: invalid n_seqs";
        return false;
    }
    if (!check_cu(cudaSetDevice(device), "cudaSetDevice", err)) return false;
    const size_t ssm_b  = static_cast<size_t>(n_seqs) * gdp_verify_slots * ssm_slot_elems * sizeof(float);
    const size_t conv_b = static_cast<size_t>(n_seqs) * gdp_verify_slots * conv_slot_elems * sizeof(float);
    if (!check_cu(cudaMalloc(&ssm_state, ssm_b), "cudaMalloc(ssm)", err)) return false;
    if (!check_cu(cudaMalloc(&conv_state, conv_b), "cudaMalloc(conv)", err)) {
        (void) cudaFree(ssm_state);
        ssm_state = nullptr;
        return false;
    }
    dev      = device;
    max_seqs = n_seqs;
    if (!check_cu(cudaMemset(ssm_state, 0, ssm_b), "cudaMemset(ssm)", err) ||
        !check_cu(cudaMemset(conv_state, 0, conv_b), "cudaMemset(conv)", err)) {
        release();
        return false;
    }
    return true;
}

void gdp_state_pool::release() {
    if (dev >= 0) {
        (void) cudaSetDevice(dev);
        if (ssm_state)  (void) cudaFree(ssm_state);
        if (conv_state) (void) cudaFree(conv_state);
    }
    ssm_state  = nullptr;
    conv_state = nullptr;
    dev        = -1;
    max_seqs   = 0;
}

bool gdp_state_pool::reset_seq(int32_t seq, void * stream, std::string & err) {
    if (seq < 0 || seq >= max_seqs) {
        err = "gdp_state_pool::reset_seq: seq out of range";
        return false;
    }
    if (!check_cu(cudaSetDevice(dev), "cudaSetDevice", err)) return false;
    auto cs = static_cast<cudaStream_t>(stream);
    const size_t ssm_b  = static_cast<size_t>(gdp_verify_slots) * ssm_slot_elems * sizeof(float);
    const size_t conv_b = static_cast<size_t>(gdp_verify_slots) * conv_slot_elems * sizeof(float);
    return check_cu(cudaMemsetAsync(ssm_ptr(seq, 0), 0, ssm_b, cs), "memset(ssm_seq)", err) &&
           check_cu(cudaMemsetAsync(conv_ptr(seq, 0), 0, conv_b, cs), "memset(conv_seq)", err);
}

size_t gdp_workspace::arena_head_bytes(int32_t max_toks) {
    auto up256 = [](size_t n) -> size_t { return (n + 255ULL) & ~255ULL; };
    const size_t mt = static_cast<size_t>(max_toks);
    size_t off = 0;
    off += up256(mt * gdp_local_qkv_gate * sizeof(float));
    off += up256(mt * gdp_local_o_dim * sizeof(float));
    off += up256(mt * gdp_local_o_dim * sizeof(float));
    off += up256(mt * gdp_local_db_dim * sizeof(float));
    return off;
}

size_t gdp_workspace::arena_total_bytes(int32_t max_toks, size_t scratch_off) {
    auto up256 = [](size_t n) -> size_t { return (n + 255ULL) & ~255ULL; };
    const size_t mt = static_cast<size_t>(max_toks);
    size_t off = scratch_off;
    off += up256(mt * gdp_local_conv_dim * sizeof(float));
    const int32_t wy_c = (max_toks >= 32) ? ((max_toks * gdp_num_householder + kWyC - 1) / kWyC) : 0;
    if (wy_c > 0) {
        off += up256(static_cast<size_t>(wy_c) * static_cast<size_t>(gdp_local_v_heads) *
                     static_cast<size_t>(kWyItemFloats) * sizeof(float));
    }
    return off;
}

bool gdp_workspace::init_aliased(int32_t device, int32_t max_toks, uint8_t * arena, size_t arena_cap,
                                 size_t scratch_off, std::string & err) {
    release();
    if (max_toks <= 0 || !arena) {
        err = "gdp_workspace::init_aliased: invalid args";
        return false;
    }
    const size_t head_b = arena_head_bytes(max_toks);
    const size_t tot_b  = arena_total_bytes(max_toks, scratch_off);
    if (scratch_off < head_b || arena_cap < tot_b) {
        err = "gdp_workspace::init_aliased: arena too small";
        return false;
    }
    if (!check_cu(cudaSetDevice(device), "cudaSetDevice", err)) return false;
    dev           = device;
    max_tokens    = max_toks;
    wy_max_chunks = (max_toks >= 32) ? ((max_toks * gdp_num_householder + kWyC - 1) / kWyC) : 0;
    owns_bulk     = false;

    auto up256 = [](size_t n) -> size_t { return (n + 255ULL) & ~255ULL; };
    const size_t mt = static_cast<size_t>(max_toks);
    size_t off = 0;
    auto take = [&](float ** p, size_t elems) {
        *p = reinterpret_cast<float *>(arena + off);
        off += up256(elems * sizeof(float));
    };
    take(&qkv_gate,   mt * gdp_local_qkv_gate);
    take(&o_normed,   mt * gdp_local_o_dim);
    take(&core_out,   mt * gdp_local_o_dim);
    take(&decay_beta, mt * gdp_local_db_dim);
    off = scratch_off;
    take(&conv_silu,  mt * gdp_local_conv_dim);
    if (wy_max_chunks > 0) {
        take(&wy_buf, static_cast<size_t>(wy_max_chunks) * static_cast<size_t>(gdp_local_v_heads) *
                      static_cast<size_t>(kWyItemFloats));
    }

    if (!check_cu(cudaMalloc(&qpn_o_fp16, static_cast<size_t>(gdp_local_o_dim / 32) * qpn::kMaxTokens * 32 * sizeof(uint16_t)), "cudaMalloc(qpn_o_fp16)", err) ||
        !check_cu(cudaMalloc(&qpn_o_scale, static_cast<size_t>(gdp_local_o_dim / 32) * qpn::kMaxTokens * sizeof(float)), "cudaMalloc(qpn_o_scale)", err) ||
        !check_cu(cudaMemset(qpn_o_fp16, 0, static_cast<size_t>(gdp_local_o_dim / 32) * qpn::kMaxTokens * 32 * sizeof(uint16_t)), "memset(qpn_o_fp16)", err) ||
        !check_cu(cudaMemset(qpn_o_scale, 0, static_cast<size_t>(gdp_local_o_dim / 32) * qpn::kMaxTokens * sizeof(float)), "memset(qpn_o_scale)", err)) {
        release();
        return false;
    }
    return true;
}

bool gdp_workspace::init(int32_t device, int32_t max_toks, std::string & err) {
    release();
    if (max_toks <= 0) {
        err = "gdp_workspace: invalid max_toks";
        return false;
    }
    if (!check_cu(cudaSetDevice(device), "cudaSetDevice", err)) return false;
    auto alloc_f = [&](float ** p, int64_t cols) -> bool {
        return check_cu(cudaMalloc(p, static_cast<size_t>(max_toks) * static_cast<size_t>(cols) * sizeof(float)),
                        "cudaMalloc(ws)", err);
    };
    dev           = device;
    max_tokens    = max_toks;
    wy_max_chunks = (max_toks >= 32) ? ((max_toks * gdp_num_householder + kWyC - 1) / kWyC) : 0;
    owns_bulk     = true;
    if (!alloc_f(&qkv_gate, gdp_local_qkv_gate) ||
        !alloc_f(&conv_silu, gdp_local_conv_dim) ||
        !alloc_f(&decay_beta, gdp_local_db_dim) ||
        !alloc_f(&core_out, gdp_local_o_dim) ||
        !alloc_f(&o_normed, gdp_local_o_dim) ||
        !check_cu(cudaMalloc(&qpn_o_fp16, static_cast<size_t>(gdp_local_o_dim / 32) * qpn::kMaxTokens * 32 * sizeof(uint16_t)), "cudaMalloc(qpn_o_fp16)", err) ||
        !check_cu(cudaMalloc(&qpn_o_scale, static_cast<size_t>(gdp_local_o_dim / 32) * qpn::kMaxTokens * sizeof(float)), "cudaMalloc(qpn_o_scale)", err) ||
        !check_cu(cudaMemset(qpn_o_fp16, 0, static_cast<size_t>(gdp_local_o_dim / 32) * qpn::kMaxTokens * 32 * sizeof(uint16_t)), "memset(qpn_o_fp16)", err) ||
        !check_cu(cudaMemset(qpn_o_scale, 0, static_cast<size_t>(gdp_local_o_dim / 32) * qpn::kMaxTokens * sizeof(float)), "memset(qpn_o_scale)", err)) {
        release();
        return false;
    }
    if (wy_max_chunks > 0) {
        const size_t wy_bytes = static_cast<size_t>(wy_max_chunks) * static_cast<size_t>(gdp_local_v_heads) *
                                static_cast<size_t>(kWyItemFloats) * sizeof(float);
        if (!check_cu(cudaMalloc(&wy_buf, wy_bytes), "cudaMalloc(wy_buf)", err)) {
            release();
            return false;
        }
    }
    return true;
}

void gdp_workspace::release() {
    if (dev >= 0) {
        (void) cudaSetDevice(dev);
        if (owns_bulk) {
            if (qkv_gate)    (void) cudaFree(qkv_gate);
            if (conv_silu)   (void) cudaFree(conv_silu);
            if (decay_beta)  (void) cudaFree(decay_beta);
            if (core_out)    (void) cudaFree(core_out);
            if (o_normed)    (void) cudaFree(o_normed);
            if (wy_buf)      (void) cudaFree(wy_buf);
        }
        if (qpn_o_fp16)  (void) cudaFree(qpn_o_fp16);
        if (qpn_o_scale) (void) cudaFree(qpn_o_scale);
    }
    qkv_gate = conv_silu = decay_beta = core_out = o_normed = wy_buf = nullptr;
    qpn_o_fp16  = nullptr;
    qpn_o_scale = nullptr;
    dev           = -1;
    max_tokens    = 0;
    wy_max_chunks = 0;
    owns_bulk     = true;
}

bool gdp_forward_card(int32_t dev, const gdp_weights_dev & w, const gdp_state_pool & pool,
                      const gdp_workspace & ws, const float * d_x_norm, float * d_out_partial,
                      int32_t T, int32_t seq, int32_t read_slot, int32_t out_slot,
                      const int32_t * write_slots, void * stream, std::string & err,
                      const int32_t * d_graph_ctrl, const qpn_prepped * x_prepped, int32_t U) {
    if (T <= 0 || T > ws.max_tokens || U < 1 || U > 8 || (T % U) != 0) {
        err = "gdp_forward_card: invalid T/U arguments";
        return false;
    }
    const int32_t W = T / U;
    if (d_graph_ctrl == nullptr) {
        if (U != 1 || seq < 0 || seq >= pool.max_seqs ||
            read_slot < 0 || read_slot >= gdp_verify_slots || out_slot < 0 || out_slot >= gdp_verify_slots) {
            err = "gdp_forward_card: invalid seq/slot arguments";
            return false;
        }
    } else if (T > qpn::kMaxTokens) {
        err = "gdp_forward_card: d_graph_ctrl only supported for T <= 8";
        return false;
    }
    verify_slot_pack vslots{};
    if (write_slots != nullptr) {
        if (W > gdp_verify_slots) {
            err = "gdp_forward_card: verify mode requires W <= 4";
            return false;
        }
        vslots.n = W;
        if (d_graph_ctrl == nullptr) {
            for (int32_t i = 0; i < W; ++i) {
                if (write_slots[i] < 0 || write_slots[i] >= gdp_verify_slots) {
                    err = "gdp_forward_card: write_slot out of range";
                    return false;
                }
                vslots.s[i] = write_slots[i];
            }
        }
    }

    if (!check_cu(cudaSetDevice(dev), "cudaSetDevice", err)) return false;
    auto cs = static_cast<cudaStream_t>(stream);

    // 1. Projections: wqkv_gate [9216, 3072] + w_decay_beta [48, 3072] (share prepped QPN input when T <= 8!).
    if (!launch_linear_quant(dev, d_x_norm, w.wqkv_gate, T, ws.qkv_gate, stream, err,
                             gemm_mode::auto_select, false, x_prepped) ||
        !launch_linear_f16(dev, d_x_norm, w.w_decay_beta, gdp_local_db_dim, dim, T, ws.decay_beta, stream, err,
                           gemm_mode::auto_select, false, x_prepped)) {
        return false;
    }

    // 2 + 3 + 4. Decode/Verify (T <= 8): ONE fused (12, U)-CTA kernel -> L2-resident o_normed [T, 768] -> wo QPN!
    if (T <= qpn::kMaxTokens) {
        gdp_fused_decode_kernel<<<dim3(gdp_local_v_heads, U), 256, 0, cs>>>(
            ws.qkv_gate, ws.decay_beta, w.conv1d, w.a_log, w.dt_bias, w.o_norm,
            pool.conv_state, pool.ssm_state, ws.o_normed,
            W, U, seq, read_slot, out_slot, vslots, d_graph_ctrl);
        if (!check_cu(cudaGetLastError(), "gdp_fused_decode_kernel", err)) return false;

        return launch_linear_quant(dev, ws.o_normed, w.wo, T, d_out_partial, stream, err,
                                   gemm_mode::auto_select, false, nullptr);
    }

    // Prefill (T > 8): WY HMMA.884 for T >= 32, or separate reference kernels for 9..31.
    const int32_t conv_grid = (gdp_local_conv_dim + 255) / 256;
    if (T >= 32 && write_slots == nullptr && d_graph_ctrl == nullptr && ws.wy_buf != nullptr) {
        const int32_t t_tiles  = (T + kConvTokTile - 1) / kConvTokTile;
        const int32_t n_chunks = (T * gdp_num_householder + kWyC - 1) / kWyC;
        gdp_conv1d_silu_prefill_kernel<<<dim3(conv_grid, t_tiles), 256, 0, cs>>>(
            ws.qkv_gate, w.conv1d, ws.conv_silu, pool.conv_ptr(seq, 0), T, read_slot);
        if (!check_cu(cudaGetLastError(), "gdp_conv1d_silu_prefill_kernel", err)) return false;

        gdp_conv_state_update_kernel<<<conv_grid, 256, 0, cs>>>(
            ws.qkv_gate, pool.conv_ptr(seq, 0), T, out_slot);
        if (!check_cu(cudaGetLastError(), "gdp_conv_state_update_kernel", err)) return false;

        gdp_wy_prep_kernel<<<dim3(n_chunks, gdp_local_v_heads), 256, 0, cs>>>(
            ws.conv_silu, ws.decay_beta, w.a_log, w.dt_bias, ws.wy_buf, T);
        if (!check_cu(cudaGetLastError(), "gdp_wy_prep_kernel", err)) return false;

        gdp_wy_scan_kernel<<<gdp_local_v_heads * 4, 128, 0, cs>>>(
            ws.wy_buf, pool.ssm_ptr(seq, 0), ws.core_out, T, n_chunks, read_slot, out_slot);
        if (!check_cu(cudaGetLastError(), "gdp_wy_scan_kernel", err)) return false;
    } else {
        gdp_conv1d_silu_kernel<<<conv_grid, 256, 0, cs>>>(
            ws.qkv_gate, w.conv1d, ws.conv_silu, pool.conv_ptr(seq, 0), T, read_slot, out_slot, vslots, d_graph_ctrl);
        if (!check_cu(cudaGetLastError(), "gdp_conv1d_silu_kernel", err)) return false;

        // 3. V-tiled register-resident Householder-3 GDP recurrence (96 CTAs x 128 threads)
        gdp_recur_kernel<<<gdp_local_v_heads * 8, 128, 0, cs>>>(
            ws.conv_silu, ws.decay_beta, w.a_log, w.dt_bias, pool.ssm_ptr(seq, 0), ws.core_out,
            T, read_slot, out_slot, vslots, d_graph_ctrl);
        if (!check_cu(cudaGetLastError(), "gdp_recur_kernel", err)) return false;
    }

    // 4. Mamba2 gated RMSNorm (gate BEFORE RMSNorm, group_size=64)
    gdp_o_norm_kernel<<<dim3(gdp_local_v_heads, T), 32, 0, cs>>>(ws.core_out, ws.qkv_gate, w.o_norm, ws.o_normed);
    if (!check_cu(cudaGetLastError(), "gdp_o_norm_kernel", err)) return false;

    // 5. Output projection wo [3072, 768] -> TP2 partial [T, 3072]
    return launch_linear_quant(dev, ws.o_normed, w.wo, T, d_out_partial, stream, err);
}

bool gdp_forward_tp2(const gdp_weights_dev & w0, const gdp_weights_dev & w1,
                     const gdp_state_pool & pool0, const gdp_state_pool & pool1,
                     const gdp_workspace & ws0, const gdp_workspace & ws1,
                     fn::xchg::mnfl::tp_p2p & tp, int32_t tp_ch,
                     const float * d_x0, const float * d_x1,
                     float * d_out0, float * d_out1,
                     int32_t T, int32_t seq, int32_t read_slot, int32_t out_slot,
                     const int32_t * write_slots, void * s0, void * s1, std::string & err,
                     const int32_t * d_graph_ctrl0, const int32_t * d_graph_ctrl1,
                     const qpn_prepped * x_prepped0, const qpn_prepped * x_prepped1,
                     int32_t U) {
    if (!gdp_forward_card(pool0.dev, w0, pool0, ws0, d_x0, d_out0, T, seq, read_slot, out_slot, write_slots, s0, err, d_graph_ctrl0, x_prepped0, U)) {
        return false;
    }
    if (!gdp_forward_card(pool1.dev, w1, pool1, ws1, d_x1, d_out1, T, seq, read_slot, out_slot, write_slots, s1, err, d_graph_ctrl1, x_prepped1, U)) {
        return false;
    }
    return tp.all_reduce_f32(tp_ch, d_out0, d_out1, static_cast<int64_t>(T) * dim, err);
}

namespace {

bool gdp_forward_batch_card(int32_t dev, const gdp_weights_dev & w, const gdp_state_pool & pool,
                            const gdp_workspace & ws, const float * d_x_norm, float * d_out_partial,
                            int32_t M, const int32_t * seqs, const int32_t * gdp_slots,
                            void * stream, std::string & err, const qpn_prepped * x_prepped) {
    if (M <= 0 || M > ws.max_tokens || !seqs || !gdp_slots) {
        err = "gdp_forward_batch_card: invalid M/seqs/slots";
        return false;
    }
    if (!check_cu(cudaSetDevice(dev), "cudaSetDevice", err)) return false;
    auto cs = static_cast<cudaStream_t>(stream);

    // 1. Batched projections across all M active slots (reads wqkv_gate & w_decay_beta ONCE!).
    if (!launch_linear_quant(dev, d_x_norm, w.wqkv_gate, M, ws.qkv_gate, stream, err,
                             gemm_mode::auto_select, false, x_prepped) ||
        !launch_linear_f16(dev, d_x_norm, w.w_decay_beta, gdp_local_db_dim, dim, M, ws.decay_beta, stream, err,
                           gemm_mode::auto_select, false, x_prepped)) {
        return false;
    }

    // 2. Per-slot causal conv1d + Householder-3 recurrence (T=1 per slot).
    const int32_t conv_grid = (gdp_local_conv_dim + 255) / 256;
    verify_slot_pack vslots{};
    for (int32_t m = 0; m < M; ++m) {
        const int32_t seq = seqs[m];
        const int32_t gs  = gdp_slots[m];
        if (seq < 0 || seq >= pool.max_seqs || gs < 0 || gs >= gdp_verify_slots) {
            err = "gdp_forward_batch_card: seq/slot out of range";
            return false;
        }
        gdp_conv1d_silu_kernel<<<conv_grid, 256, 0, cs>>>(
            ws.qkv_gate + static_cast<int64_t>(m) * gdp_local_qkv_gate,
            w.conv1d,
            ws.conv_silu + static_cast<int64_t>(m) * gdp_local_conv_dim,
            pool.conv_ptr(seq, 0), 1, gs, gs, vslots, nullptr);
        gdp_recur_kernel<<<gdp_local_v_heads * 8, 128, 0, cs>>>(
            ws.conv_silu + static_cast<int64_t>(m) * gdp_local_conv_dim,
            ws.decay_beta + static_cast<int64_t>(m) * gdp_local_db_dim,
            w.a_log, w.dt_bias, pool.ssm_ptr(seq, 0),
            ws.core_out + static_cast<int64_t>(m) * gdp_local_o_dim,
            1, gs, gs, vslots, nullptr);
    }
    if (!check_cu(cudaGetLastError(), "gdp_batch_recur", err)) return false;

    // 3. Batched o_norm + wo projection across all M slots (reads wo ONCE!).
    gdp_o_norm_kernel<<<dim3(gdp_local_v_heads, M), 32, 0, cs>>>(ws.core_out, ws.qkv_gate, w.o_norm, ws.o_normed);
    if (!check_cu(cudaGetLastError(), "gdp_o_norm_kernel", err)) return false;
    return launch_linear_quant(dev, ws.o_normed, w.wo, M, d_out_partial, stream, err);
}

} // namespace

bool gdp_forward_batch_tp2(const gdp_weights_dev & w0, const gdp_weights_dev & w1,
                           const gdp_state_pool & pool0, const gdp_state_pool & pool1,
                           const gdp_workspace & ws0, const gdp_workspace & ws1,
                           fn::xchg::mnfl::tp_p2p & tp, int32_t tp_ch,
                           const float * d_x0, const float * d_x1,
                           float * d_out0, float * d_out1,
                           int32_t M, const int32_t * seqs, const int32_t * gdp_slots,
                           void * s0, void * s1, std::string & err,
                           const qpn_prepped * x_prepped0, const qpn_prepped * x_prepped1) {
    if (!gdp_forward_batch_card(pool0.dev, w0, pool0, ws0, d_x0, d_out0, M, seqs, gdp_slots, s0, err, x_prepped0)) return false;
    if (!gdp_forward_batch_card(pool1.dev, w1, pool1, ws1, d_x1, d_out1, M, seqs, gdp_slots, s1, err, x_prepped1)) return false;
    return tp.all_reduce_f32(tp_ch, d_out0, d_out1, static_cast<int64_t>(M) * dim, err);
}

bool gdp_prefill_parity_test_launch(int32_t dev, const gdp_weights_dev & w, const gdp_state_pool & pool,
                                    const gdp_workspace & ws, int32_t T, int32_t seq,
                                    int32_t read_slot, int32_t out_slot, bool use_wy_prefill,
                                    void * stream, std::string & err) {
    if (T <= 0 || T > ws.max_tokens) {
        err = "gdp_prefill_parity_test_launch: invalid T";
        return false;
    }
    if (!check_cu(cudaSetDevice(dev), "cudaSetDevice", err)) return false;
    auto cs = static_cast<cudaStream_t>(stream);
    const int32_t conv_grid = (gdp_local_conv_dim + 255) / 256;
    verify_slot_pack vslots{};
    if (use_wy_prefill) {
        if (T < 32 || ws.wy_buf == nullptr) {
            err = "gdp_prefill_parity_test_launch: WY path requires T >= 32 and wy_buf";
            return false;
        }
        const int32_t t_tiles  = (T + kConvTokTile - 1) / kConvTokTile;
        const int32_t n_chunks = (T * gdp_num_householder + kWyC - 1) / kWyC;
        gdp_conv1d_silu_prefill_kernel<<<dim3(conv_grid, t_tiles), 256, 0, cs>>>(
            ws.qkv_gate, w.conv1d, ws.conv_silu, pool.conv_ptr(seq, 0), T, read_slot);
        if (!check_cu(cudaGetLastError(), "gdp_conv1d_silu_prefill_kernel", err)) return false;
        gdp_conv_state_update_kernel<<<conv_grid, 256, 0, cs>>>(
            ws.qkv_gate, pool.conv_ptr(seq, 0), T, out_slot);
        if (!check_cu(cudaGetLastError(), "gdp_conv_state_update_kernel", err)) return false;
        gdp_wy_prep_kernel<<<dim3(n_chunks, gdp_local_v_heads), 256, 0, cs>>>(
            ws.conv_silu, ws.decay_beta, w.a_log, w.dt_bias, ws.wy_buf, T);
        if (!check_cu(cudaGetLastError(), "gdp_wy_prep_kernel", err)) return false;
        gdp_wy_scan_kernel<<<gdp_local_v_heads * 4, 128, 0, cs>>>(
            ws.wy_buf, pool.ssm_ptr(seq, 0), ws.core_out, T, n_chunks, read_slot, out_slot);
        return check_cu(cudaGetLastError(), "gdp_wy_scan_kernel", err);
    }
    gdp_conv1d_silu_kernel<<<conv_grid, 256, 0, cs>>>(
        ws.qkv_gate, w.conv1d, ws.conv_silu, pool.conv_ptr(seq, 0), T, read_slot, out_slot, vslots, nullptr);
    if (!check_cu(cudaGetLastError(), "gdp_conv1d_silu_kernel", err)) return false;
    gdp_recur_kernel<<<gdp_local_v_heads * 8, 128, 0, cs>>>(
        ws.conv_silu, ws.decay_beta, w.a_log, w.dt_bias, pool.ssm_ptr(seq, 0), ws.core_out,
        T, read_slot, out_slot, vslots, nullptr);
    return check_cu(cudaGetLastError(), "gdp_recur_kernel", err);
}

} // namespace fn::mnfl::kernels
