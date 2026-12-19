#include "fn/mnfl/kernels/sparse_mqa.h"

#include "fn/mnfl/kernels/dense_gemm.h"
#include "fn/mnfl/kernels/qpn_mma.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>

namespace fn::mnfl::kernels {

namespace {

bool check_cu(cudaError_t rc, const char * op, std::string & err) {
    if (rc == cudaSuccess) return true;
    err = std::string("sparse_mqa ") + op + ": " + cudaGetErrorString(rc);
    return false;
}

// Upward power-of-two FP32 scale matching sparse_mqa_fp8_cache.py:57
__device__ __forceinline__ float pow2_ceil_f32_dev(float x) {
    const uint32_t u = __float_as_uint(x);
    const uint32_t r = (u + 0x007fffffu) & 0x7f800000u;
    return __uint_as_float(r);
}

// Exact IEEE-754 RNE f32 -> fp8_e4m3fn
__device__ __forceinline__ uint8_t f32_to_e4m3_rne_dev(float x) {
    if (isnan(x)) return 0x7fu;
    const uint32_t raw  = __float_as_uint(x);
    const uint8_t  sign = static_cast<uint8_t>((raw >> 24) & 0x80u);
    const float    a    = fabsf(x);
    if (a >= 448.0f) return static_cast<uint8_t>(sign | 0x7eu);
    if (a < 0.015625f) {
        return static_cast<uint8_t>(sign | static_cast<uint8_t>(__float2int_rn(a * 512.0f)));
    }
    const uint32_t ua   = __float_as_uint(a);
    int32_t        e    = static_cast<int32_t>((ua >> 23) & 0xffu) - 127;
    const uint32_t frac = ua & 0x7fffffu;
    uint32_t       q    = frac >> 20;
    const uint32_t rem  = frac & 0xfffffu;
    if (rem > 0x80000u || (rem == 0x80000u && (q & 1u) != 0u)) ++q;
    if (q == 8u) { q = 0u; ++e; }
    const int32_t code = ((e + 7) << 3) | static_cast<int32_t>(q);
    return static_cast<uint8_t>(sign | static_cast<uint8_t>(code > 0x7e ? 0x7e : code));
}

// Donor primitive (dsk_mma_dev.cuh): branchless E4M3FN pair -> half2 scaled by exact 2^-8 (fold = 256.0f).
__device__ __forceinline__ uint32_t e4m3_h2(uint32_t w0, uint32_t w1, uint32_t sel) {
    const uint32_t t = __byte_perm(w0, w1, sel);
    return ((t >> 1) & 0x3f803f80u) | (t & 0x80008000u);
}

// Donor primitive (dsk_mma_dev.cuh): SM70 Volta mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32
__device__ __forceinline__ void mma884(float (&d)[8], uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 {%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9}, "
                 "{%10, %11}, {%0, %1, %2, %3, %4, %5, %6, %7};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
                 : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

__device__ __forceinline__ int32_t c_row(int32_t lane, int32_t i) {
    return (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
}

__device__ __forceinline__ int32_t c_col(int32_t lane, int32_t i) {
    return (i & 1) | (lane & 2) | (i & 4);
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int32_t off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int32_t off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    }
    return v;
}

// ============================================================================
// DSA Lightning Indexer Kernels (full LayerNorm+bias F32, 132B fp8_indexer,
// merged [128 idx_k | 4 idx_w] projection, ReLU BEFORE signed w_eff, Radix TopK=2048).
// ============================================================================

// Full LayerNorm with mean subtraction + bias (eps = 1e-6f) over dim=3072 (F32 weight/bias).
// Optionally emits source-fused QPN (qpn_fp16, qpn_scale) for T <= 8 so idx_wq_b needs ZERO qpn_prep launch!
__global__ void __launch_bounds__(256)
idx_q_layernorm_kernel(const float * __restrict__ x,
                       const float * __restrict__ weight,
                       const float * __restrict__ bias,
                       float * __restrict__ out,
                       uint16_t * __restrict__ qpn_fp16,
                       float * __restrict__ qpn_scale,
                       int32_t T_qpn) {
    __shared__ float s_w[8];
    const int32_t t    = static_cast<int32_t>(blockIdx.x);
    const int32_t tid  = static_cast<int32_t>(threadIdx.x);
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;
    const float * xr   = x + static_cast<int64_t>(t) * dim;
    float *       orow = (out != nullptr) ? (out + static_cast<int64_t>(t) * dim) : nullptr;

    float sum = 0.0f;
    for (int32_t i = tid; i < dim; i += 256) sum += xr[i];
    sum = warp_sum(sum);
    if (lane == 0) s_w[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 8) ? s_w[lane] : 0.0f;
        tot = warp_sum(tot);
        if (lane == 0) s_w[0] = tot / static_cast<float>(dim);
    }
    __syncthreads();
    const float mean = s_w[0];

    float vsq = 0.0f;
    for (int32_t i = tid; i < dim; i += 256) {
        const float d = xr[i] - mean;
        vsq += d * d;
    }
    vsq = warp_sum(vsq);
    if (lane == 0) s_w[warp] = vsq;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 8) ? s_w[lane] : 0.0f;
        tot = warp_sum(tot);
        if (lane == 0) s_w[0] = rsqrtf(tot / static_cast<float>(dim) + indexer_norm_eps);
    }
    __syncthreads();
    const float inv = s_w[0];

    float x_enc = 1.0f;
    if (qpn_fp16 != nullptr) {
        uint32_t rmax = 0u;
        for (int32_t d = tid; d < dim; d += 256) {
            const float    v = fmaf((xr[d] - mean) * inv, __ldg(weight + d), __ldg(bias + d));
            const uint32_t u = __float_as_uint(v) & 0x7fffffffu;
            if (u > rmax) rmax = u;
        }
#pragma unroll
        for (int32_t off = 16; off > 0; off >>= 1) {
            const uint32_t o = __shfl_xor_sync(0xffffffffu, rmax, off);
            if (o > rmax) rmax = o;
        }
        if (lane == 0) reinterpret_cast<uint32_t *>(s_w)[warp] = rmax;
        __syncthreads();
        if (warp == 0) {
            uint32_t bm = (lane < 8) ? reinterpret_cast<uint32_t *>(s_w)[lane] : 0u;
#pragma unroll
            for (int32_t off = 4; off > 0; off >>= 1) {
                const uint32_t o = __shfl_xor_sync(0xffffffffu, bm, off);
                if (o > bm) bm = o;
            }
            if (lane == 0) {
                float x_sc = 1.0f;
                qpn::qpn_row_scale_from_max(bm, x_enc, x_sc);
                reinterpret_cast<uint32_t *>(s_w)[0] = __float_as_uint(x_enc);
                qpn_scale[t]                         = x_sc;
                if (t == 0) {
                    for (int32_t u = T_qpn; u < qpn::kMaxTokens; ++u) qpn_scale[u] = 0.0f;
                }
            }
        }
        __syncthreads();
        x_enc = __uint_as_float(reinterpret_cast<uint32_t *>(s_w)[0]);
    }

    constexpr int32_t kGroups = dim / 32; // 96
    for (int32_t g = warp; g < kGroups; g += 8) {
        const int32_t d = (g << 5) + lane;
        const float   v = fmaf((xr[d] - mean) * inv, __ldg(weight + d), __ldg(bias + d));
        if (orow != nullptr) {
            orow[d] = v;
        }
        if (qpn_fp16 != nullptr) {
            qpn::qpn_write_row_elem(v, x_enc, g, t, lane, false, qpn_fp16);
        }
    }
}

// Fused LayerNorm_128 (+bias, eps=1e-6f, F32 weight/bias) + 132B fp8_indexer cache write.
// Reads k_raw from merged idx_kw_raw[t, 0..127] (stride = index_kw_dim = 132).
__global__ void __launch_bounds__(128)
idx_k_norm_write_kernel(const float * __restrict__ kw_raw,
                        const float * __restrict__ weight,
                        const float * __restrict__ bias,
                        uint8_t * __restrict__ idx_cache_base,
                        int64_t idx_seq_stride,
                        int32_t seq_arg, int32_t pos_start_arg, int32_t W0,
                        const int32_t * __restrict__ d_graph_ctrl) {
    __shared__ float s_w[4];
    const int32_t t         = static_cast<int32_t>(blockIdx.x);
    const int32_t u         = (d_graph_ctrl != nullptr) ? d_graph_ctrl[64 + t] : ((W0 > 0 && t >= W0) ? 1 : 0);
    const int32_t t_local   = (d_graph_ctrl != nullptr) ? d_graph_ctrl[72 + t] : ((u == 0) ? t : (t - W0));
    const int32_t pos_start = (d_graph_ctrl != nullptr) ? d_graph_ctrl[u * 8 + 0] : pos_start_arg;
    const int32_t seq_id    = (d_graph_ctrl != nullptr) ? d_graph_ctrl[u * 8 + 1] : seq_arg;
    const int32_t tid  = static_cast<int32_t>(threadIdx.x); // 0..127
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;

    const float v = kw_raw[static_cast<int64_t>(t) * index_kw_dim + tid];
    float s = warp_sum(v);
    if (lane == 0) s_w[warp] = s;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 4) ? s_w[lane] : 0.0f;
        tot = warp_sum(tot);
        if (lane == 0) s_w[0] = tot * (1.0f / static_cast<float>(index_head_dim));
    }
    __syncthreads();
    const float mean = s_w[0];

    const float diff = v - mean;
    float vs = warp_sum(diff * diff);
    if (lane == 0) s_w[warp] = vs;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 4) ? s_w[lane] : 0.0f;
        tot = warp_sum(tot);
        if (lane == 0) s_w[0] = rsqrtf(tot * (1.0f / static_cast<float>(index_head_dim)) + indexer_norm_eps);
    }
    __syncthreads();
    const float inv = s_w[0];

    const float kn = fmaf(diff * inv, __ldg(weight + tid), __ldg(bias + tid));

    float am = warp_max(fabsf(kn));
    if (lane == 0) s_w[warp] = am;
    __syncthreads();
    if (warp == 0) {
        float m = (lane < 4) ? s_w[lane] : 0.0f;
        m = warp_max(m);
        if (lane == 0) {
            const float floored = fmaxf(m, 448.0f * 1e-10f);
            s_w[0] = pow2_ceil_f32_dev(floored / 448.0f);
        }
    }
    __syncthreads();
    const float scale = s_w[0];
    const float inv_s = (scale > 0.0f) ? (1.0f / scale) : 0.0f;

    uint8_t * dst = idx_cache_base + static_cast<int64_t>(seq_id) * idx_seq_stride +
                    static_cast<int64_t>(pos_start + t_local) * fp8_idx_row_bytes;
    dst[tid] = f32_to_e4m3_rne_dev(fminf(448.0f, fmaxf(-448.0f, kn * inv_s)));
    if (tid == 0) {
        *reinterpret_cast<float *>(dst + index_head_dim) = scale;
    }
}

// Quantize idx_q [T, 4, 128] -> fp8_e4m3fn + pre-scale w_eff[t, h] from merged kw_raw[t, 128 + h].
__global__ void __launch_bounds__(128)
idx_q_quant_scale_kernel(const float * __restrict__ idx_q,
                         const float * __restrict__ idx_kw_raw,
                         uint8_t * __restrict__ idx_q_fp8,
                         float * __restrict__ idx_w_eff) {
    const int32_t t    = static_cast<int32_t>(blockIdx.x);
    const int32_t h    = threadIdx.x >> 5; // 0..3
    const int32_t lane = threadIdx.x & 31; // 4 dims per lane

    const float * qh = idx_q + (static_cast<int64_t>(t) * index_n_heads + h) * index_head_dim;
    const float4 qv  = reinterpret_cast<const float4 *>(qh)[lane];
    float am = fmaxf(fmaxf(fabsf(qv.x), fabsf(qv.y)), fmaxf(fabsf(qv.z), fabsf(qv.w)));
    am = warp_max(am);
    const float floored = fmaxf(am, 448.0f * 1e-10f);
    const float q_scale = pow2_ceil_f32_dev(floored / 448.0f);
    const float inv_s   = (q_scale > 0.0f) ? (1.0f / q_scale) : 0.0f;

    uint8_t * dst = idx_q_fp8 + (static_cast<int64_t>(t) * index_n_heads + h) * index_head_dim + lane * 4;
    dst[0] = f32_to_e4m3_rne_dev(fminf(448.0f, fmaxf(-448.0f, qv.x * inv_s)));
    dst[1] = f32_to_e4m3_rne_dev(fminf(448.0f, fmaxf(-448.0f, qv.y * inv_s)));
    dst[2] = f32_to_e4m3_rne_dev(fminf(448.0f, fmaxf(-448.0f, qv.z * inv_s)));
    dst[3] = f32_to_e4m3_rne_dev(fminf(448.0f, fmaxf(-448.0f, qv.w * inv_s)));

    if (lane == 0) {
        constexpr float kWeightsScale = 0.04419417382415922f; // 1 / sqrt(128 * 4)
        idx_w_eff[static_cast<int64_t>(t) * index_n_heads + h] =
            idx_kw_raw[static_cast<int64_t>(t) * index_kw_dim + index_head_dim + h] * q_scale * kWeightsScale;
    }
}

// FP8 Indexer scoring: 1 warp per key position s (8 warps = 256 threads -> 8 keys/CTA), grid-stride for Graph safety.
// CRITICAL : ReLU(dot) runs BEFORE multiplying by signed w_eff[t, h]!
__global__ void __launch_bounds__(256)
idx_score_fp8_kernel(const uint8_t * __restrict__ idx_q_fp8,
                     const float * __restrict__ idx_w_eff,
                     const uint8_t * __restrict__ idx_cache_seq,
                     float * __restrict__ scores,
                     int32_t pos_start_arg, int32_t total_len_arg, int32_t score_stride,
                     const int32_t * __restrict__ d_pos_start, int32_t T_nt) {
    __shared__ uint32_t s_q[index_n_heads][32]; // 4 x 128 bytes = 512 B
    __shared__ float    s_w[index_n_heads];     // 16 B

    const int32_t pos_start = (d_pos_start != nullptr) ? *d_pos_start : pos_start_arg;
    const int32_t total_len = (d_pos_start != nullptr) ? (pos_start + T_nt) : total_len_arg;
    // In CUDA-Graph mode (d_pos_start != nullptr), TopK=2048 passes through all keys directly when total_len <= 2048.
    if (d_pos_start != nullptr && total_len <= index_topk) return;

    const int32_t t    = static_cast<int32_t>(blockIdx.y);
    const int32_t tid  = static_cast<int32_t>(threadIdx.x);
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;

    if (tid < index_n_heads * 32) {
        const uint32_t * qp = reinterpret_cast<const uint32_t *>(idx_q_fp8 + static_cast<int64_t>(t) * index_q_dim);
        s_q[tid >> 5][tid & 31] = qp[tid];
    }
    if (tid < index_n_heads) {
        s_w[tid] = idx_w_eff[static_cast<int64_t>(t) * index_n_heads + tid];
    }
    __syncthreads();

    float *       out_row = scores + static_cast<int64_t>(t) * score_stride;
    const int32_t q_pos   = pos_start + t;
    const int32_t stride  = static_cast<int32_t>(gridDim.x) * 8;

    for (int32_t s = static_cast<int32_t>(blockIdx.x) * 8 + warp; s < total_len; s += stride) {
        if (s > q_pos) {
            if (lane == 0) out_row[s] = -INFINITY;
            continue;
        }

        const uint8_t * krow = idx_cache_seq + static_cast<int64_t>(s) * fp8_idx_row_bytes;
        const uint32_t  kw   = reinterpret_cast<const uint32_t *>(krow)[lane];
        const uint32_t  kh01 = e4m3_h2(kw, 0u, 0x1404u);
        const uint32_t  kh23 = e4m3_h2(kw, 0u, 0x3424u);
        const __half2   k01  = *reinterpret_cast<const __half2 *>(&kh01);
        const __half2   k23  = *reinterpret_cast<const __half2 *>(&kh23);
        const float     k0   = __low2float(k01);
        const float     k1   = __high2float(k01);
        const float     k2   = __low2float(k23);
        const float     k3   = __high2float(k23);
        const float     ksc  = *reinterpret_cast<const float *>(krow + index_head_dim);

        float total = 0.0f;
#pragma unroll
        for (int32_t h = 0; h < index_n_heads; ++h) {
            const uint32_t qw   = s_q[h][lane];
            const uint32_t qh01 = e4m3_h2(qw, 0u, 0x1404u);
            const uint32_t qh23 = e4m3_h2(qw, 0u, 0x3424u);
            const __half2  q01  = *reinterpret_cast<const __half2 *>(&qh01);
            const __half2  q23  = *reinterpret_cast<const __half2 *>(&qh23);
            float dot = fmaf(__low2float(q01), k0, fmaf(__high2float(q01), k1,
                        fmaf(__low2float(q23), k2, __high2float(q23) * k3)));
            dot = warp_sum(dot);
            total = fmaf(fmaxf(dot, 0.0f), s_w[h], total);
        }

        if (lane == 0) {
            out_row[s] = total * (ksc * 65536.0f);
        }
    }
}

// Part 5 + : Multi-Query FP8 Indexer (1 <= nt_u <= 8 per user, U in {1, 2}).
// Unpacks all nt_u * 4 * 128 query FP8 values ONCE per CTA into 16 KiB FP32 s_q[8][4][128] (scaled by 2^-8),
// streams each 132B idx_cache key row ONCE via __ldcs (4 F2F/lane = 8 XU cycles < 18.8 HBM2 cycles -> 100% HBM2-bound),
// and computes 0-ULP exact FP32 ReLU(dot) before multiplying by signed s_w[tl][h] (zero FP16 overflow risk!).
__global__ void __launch_bounds__(256, 2)
idx_score_fp8_multiq_kernel(const uint8_t * __restrict__ idx_q_fp8,
                            const float * __restrict__ idx_w_eff,
                            const uint8_t * __restrict__ idx_cache_base,
                            int64_t idx_seq_stride,
                            float * __restrict__ scores,
                            int32_t seq_arg, int32_t pos_start_arg, int32_t T_tot, int32_t W0,
                            int32_t score_stride, const int32_t * __restrict__ d_graph_ctrl) {
    __shared__ __align__(16) float s_q[8][index_n_heads][index_head_dim]; // 16,384 B
    __shared__ float               s_w[8][index_n_heads];                 // 128 B

    const int32_t u    = static_cast<int32_t>(blockIdx.y); // 0 .. U-1
    const int32_t row0 = (d_graph_ctrl != nullptr) ? d_graph_ctrl[80 + u] : ((u == 0) ? 0 : W0);
    const int32_t nt_u = (d_graph_ctrl != nullptr) ? d_graph_ctrl[88 + u] : ((u == 0) ? ((W0 > 0) ? W0 : T_tot) : (T_tot - W0));
    if (nt_u <= 0) return;

    const int32_t pos0      = (d_graph_ctrl != nullptr) ? d_graph_ctrl[u * 8 + 0] : pos_start_arg;
    const int32_t seq_id    = (d_graph_ctrl != nullptr) ? d_graph_ctrl[u * 8 + 1] : seq_arg;
    const int32_t total_len = pos0 + nt_u;
    if (d_graph_ctrl != nullptr && total_len <= index_topk) return;

    const int32_t tid  = static_cast<int32_t>(threadIdx.x);
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;

    // Cooperatively unpack all nt_u * 4 * 128 query FP8 elements into FP32 s_q ONCE per CTA.
    const int32_t q_words = nt_u * index_n_heads * 32;
    for (int32_t idx = tid; idx < q_words; idx += 256) {
        const int32_t  tl   = idx >> 7;
        const int32_t  h    = (idx >> 5) & 3;
        const int32_t  l    = idx & 31;
        const uint32_t qw   = reinterpret_cast<const uint32_t *>(idx_q_fp8 + static_cast<int64_t>(row0 + tl) * index_q_dim)[h * 32 + l];
        const uint32_t qh01 = e4m3_h2(qw, 0u, 0x1404u);
        const uint32_t qh23 = e4m3_h2(qw, 0u, 0x3424u);
        const __half2  q01  = *reinterpret_cast<const __half2 *>(&qh01);
        const __half2  q23  = *reinterpret_cast<const __half2 *>(&qh23);
        s_q[tl][h][l * 4 + 0] = __low2float(q01);
        s_q[tl][h][l * 4 + 1] = __high2float(q01);
        s_q[tl][h][l * 4 + 2] = __low2float(q23);
        s_q[tl][h][l * 4 + 3] = __high2float(q23);
    }
    if (tid < nt_u * index_n_heads) {
        s_w[tid >> 2][tid & 3] = idx_w_eff[static_cast<int64_t>(row0 + (tid >> 2)) * index_n_heads + (tid & 3)];
    }
    __syncthreads();

    const uint8_t * const idx_cache_seq = idx_cache_base + static_cast<int64_t>(seq_id) * idx_seq_stride;
    const int32_t         stride        = static_cast<int32_t>(gridDim.x) * 8;

    for (int32_t s = static_cast<int32_t>(blockIdx.x) * 8 + warp; s < total_len; s += stride) {
        const uint8_t * krow = idx_cache_seq + static_cast<int64_t>(s) * fp8_idx_row_bytes;
        const uint32_t  kw   = __ldcs(reinterpret_cast<const uint32_t *>(krow) + lane);
        const uint32_t  kh01 = e4m3_h2(kw, 0u, 0x1404u);
        const uint32_t  kh23 = e4m3_h2(kw, 0u, 0x3424u);
        const __half2   k01  = *reinterpret_cast<const __half2 *>(&kh01);
        const __half2   k23  = *reinterpret_cast<const __half2 *>(&kh23);
        const float     k0   = __low2float(k01);
        const float     k1   = __high2float(k01);
        const float     k2   = __low2float(k23);
        const float     k3   = __high2float(k23);
        const float     ksc  = (lane == 0) ? (__ldcs(reinterpret_cast<const float *>(krow + index_head_dim)) * 65536.0f) : 0.0f;

        for (int32_t tl = 0; tl < nt_u; ++tl) {
            float * out_row = scores + static_cast<int64_t>(row0 + tl) * score_stride;
            if (s > pos0 + tl) {
                if (lane == 0) out_row[s] = -INFINITY;
                continue;
            }
            float total = 0.0f;
#pragma unroll
            for (int32_t h = 0; h < index_n_heads; ++h) {
                const float4 q4 = reinterpret_cast<const float4 *>(s_q[tl][h])[lane];
                float dot = fmaf(q4.x, k0, fmaf(q4.y, k1, fmaf(q4.z, k2, q4.w * k3)));
                dot = warp_sum(dot);
                total = fmaf(fmaxf(dot, 0.0f), s_w[tl][h], total);
            }
            if (lane == 0) {
                out_row[s] = total * ksc;
            }
        }
    }
}

// Part 1 (F1b): 32-Query Volta Tensor-Core Prefill Indexer (9 <= nt <= 32, d_graph_ctrl == nullptr).
// Replaces 4 launches of scalar 8-query idx_score_fp8_multiq_kernel with 1 launch per 32-token strip:
// Unpacks all nt * 4 * 128 query FP8 values ONCE per CTA via e4m3_h2 (*2^-8) into s_Q[128][136] (zero bank conflicts).
// Streams 16 key rows/step via __ldcs into s_K[16][136] + s_ksc[16] (4x less HBM2 traffic vs 8-query sub-strips).
// 4 warps (128 threads): each quadpair owns 1 8-row M-tile (2 queries x 4 heads) across full K=128 against
// 2 8-col N-tiles (16 keys) via mma.sync.m8n8k4 FP32 accumulators ( overflow-immune).
// Exactly 1 __shfl_xor_sync(..., 1) per (q, k) pairs the 4 heads in registers -> scores[q, k].
// Static smem = 34,816 + 4,352 + 512 + 64 = 39,744 B (<= 48 KiB default SM70, 2 CTAs/SM with 100% smem carveout).
__global__ void __launch_bounds__(128, 2)
idx_score_fp8_tc32_kernel(const uint8_t * __restrict__ idx_q_fp8,
                          const float * __restrict__ idx_w_eff,
                          const uint8_t * __restrict__ idx_cache_base,
                          int64_t idx_seq_stride,
                          float * __restrict__ scores,
                          int32_t seq_id, int32_t pos0, int32_t nt, int32_t score_stride) {
    __shared__ __align__(16) __half s_Q[128][136]; // 34,816 B (32 queries x 4 heads x 128 + 8 half pad)
    __shared__ __align__(16) __half s_K[16][136];  // 4,352 B (16 keys x 128 + 8 half pad)
    __shared__ float                s_w[32][4];    // 512 B
    __shared__ float                s_ksc[16];     // 64 B

    const int32_t tid   = static_cast<int32_t>(threadIdx.x); // 0..127
    const int32_t warp  = tid >> 5;                          // 0..3
    const int32_t lane  = tid & 31;                          // 0..31
    const int32_t qp    = (lane >> 2) & 3;                   // 0..3
    const int32_t r     = (lane & 3) | ((lane & 16) ? 4 : 0);// 0..7
    const int32_t total_len = pos0 + nt;

    // 1. Cooperatively unpack all nt * 4 * 128 query FP8 elements -> FP16 (*2^-8) ONCE per CTA.
    for (int32_t idx = tid; idx < 128 * 32; idx += 128) {
        const int32_t row = idx >> 5;  // 0..127
        const int32_t q   = row >> 2;  // 0..31
        const int32_t h   = row & 3;   // 0..3
        const int32_t l   = idx & 31;  // 0..31 (4 elems)
        uint2 dst_v{0u, 0u};
        if (q < nt) {
            const uint32_t qw =
                reinterpret_cast<const uint32_t *>(idx_q_fp8 + static_cast<int64_t>(q) * index_q_dim)[h * 32 + l];
            dst_v.x = e4m3_h2(qw, 0u, 0x1404u);
            dst_v.y = e4m3_h2(qw, 0u, 0x3424u);
        }
        reinterpret_cast<uint2 *>(&s_Q[row][l * 4])[0] = dst_v;
    }
    {
        const int32_t q = tid >> 2;
        const int32_t h = tid & 3;
        s_w[q][h]       = (q < nt) ? idx_w_eff[static_cast<int64_t>(q) * index_n_heads + h] : 0.0f;
    }
    __syncthreads();

    const uint8_t * const idx_cache_seq = idx_cache_base + static_cast<int64_t>(seq_id) * idx_seq_stride;
    const int32_t         stride        = static_cast<int32_t>(gridDim.x) * 16;

    const int32_t q_row_self = warp * 32 + qp * 8 + r;
    const int32_t q_id       = warp * 8 + qp * 2 + ((lane & 16) ? 1 : 0);
    const float   w_lo       = s_w[q_id][lane & 1];
    const float   w_hi       = s_w[q_id][2 | (lane & 1)];
    const int32_t col_base   = lane & 2; // 0 or 2

    const uint2 * const q_ptr  = reinterpret_cast<const uint2 *>(&s_Q[q_row_self][0]);
    const uint2 * const k0_ptr = reinterpret_cast<const uint2 *>(&s_K[0 + r][0]);
    const uint2 * const k1_ptr = reinterpret_cast<const uint2 *>(&s_K[8 + r][0]);

    const int32_t k_loc = tid >> 3; // 0..15
    const int32_t seg   = tid & 7;  // 0..7 (each seg loads 16 FP8 bytes = 4 uint32_t)

    for (int32_t s_base = static_cast<int32_t>(blockIdx.x) * 16; s_base < total_len; s_base += stride) {
        // 2. Cooperatively stream 16 key rows via __ldcs -> s_K[16][136] + s_ksc[16].
        const int32_t s_key = s_base + k_loc;
        uint2 *       kdst  = reinterpret_cast<uint2 *>(&s_K[k_loc][seg * 16]);
        if (s_key < total_len) {
            const uint8_t *  krow = idx_cache_seq + static_cast<int64_t>(s_key) * fp8_idx_row_bytes;
            const uint32_t * ksrc = reinterpret_cast<const uint32_t *>(krow) + seg * 4;
#pragma unroll
            for (int32_t j = 0; j < 4; ++j) {
                const uint32_t kw = __ldcs(ksrc + j);
                kdst[j] = make_uint2(e4m3_h2(kw, 0u, 0x1404u), e4m3_h2(kw, 0u, 0x3424u));
            }
            if (seg == 0) {
                s_ksc[k_loc] = __ldcs(reinterpret_cast<const float *>(krow + index_head_dim)) * 65536.0f;
            }
        } else {
#pragma unroll
            for (int32_t j = 0; j < 4; ++j) {
                kdst[j] = make_uint2(0u, 0u);
            }
            if (seg == 0) {
                s_ksc[k_loc] = 0.0f;
            }
        }
        __syncthreads();

        // 3. Volta mma884: Q[8, 128] @ K[0..7, 128]^T and K[8..15, 128]^T -> FP32 acc0[8], acc1[8].
        float acc0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        float acc1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int32_t m = 0; m < 32; ++m) {
            const uint2 a  = q_ptr[m];
            const uint2 b0 = k0_ptr[m];
            const uint2 b1 = k1_ptr[m];
            mma884(acc0, a.x, a.y, b0.x, b0.y);
            mma884(acc1, a.x, a.y, b1.x, b1.y);
        }

        // 4. Register ReLU(dot) * w_eff + single xor-1 head pair reduction -> scores[q_id, s_base + k].
        auto emit_tile = [&](const float (&acc)[8], int32_t k_off) {
            const float p0 = fmaf(fmaxf(acc[0], 0.0f), w_lo, fmaxf(acc[2], 0.0f) * w_hi);
            const float p1 = fmaf(fmaxf(acc[1], 0.0f), w_lo, fmaxf(acc[3], 0.0f) * w_hi);
            const float p4 = fmaf(fmaxf(acc[4], 0.0f), w_lo, fmaxf(acc[6], 0.0f) * w_hi);
            const float p5 = fmaf(fmaxf(acc[5], 0.0f), w_lo, fmaxf(acc[7], 0.0f) * w_hi);

            const float t0 = p0 + __shfl_xor_sync(0xffffffffu, p0, 1);
            const float t1 = p1 + __shfl_xor_sync(0xffffffffu, p1, 1);
            const float t4 = p4 + __shfl_xor_sync(0xffffffffu, p4, 1);
            const float t5 = p5 + __shfl_xor_sync(0xffffffffu, p5, 1);

            if ((lane & 1) == 0 && q_id < nt) {
                float * const out_row = scores + static_cast<int64_t>(q_id) * score_stride;
                const int32_t q_pos   = pos0 + q_id;
                const int32_t c0      = k_off + col_base;
                const int32_t c1      = c0 + 1;
                const int32_t c4      = c0 + 4;
                const int32_t c5      = c0 + 5;
                if (s_base + c0 < total_len) out_row[s_base + c0] = (s_base + c0 <= q_pos) ? (t0 * s_ksc[c0]) : -INFINITY;
                if (s_base + c1 < total_len) out_row[s_base + c1] = (s_base + c1 <= q_pos) ? (t1 * s_ksc[c1]) : -INFINITY;
                if (s_base + c4 < total_len) out_row[s_base + c4] = (s_base + c4 <= q_pos) ? (t4 * s_ksc[c4]) : -INFINITY;
                if (s_base + c5 < total_len) out_row[s_base + c5] = (s_base + c5 <= q_pos) ? (t5 * s_ksc[c5]) : -INFINITY;
            }
        };
        emit_tile(acc0, 0);
        emit_tile(acc1, 8);
        __syncthreads();
    }
}

void ensure_tc32_smem_attr(int32_t dev) {
    static bool done[16] = {};
    if (dev >= 0 && dev < 16 && !done[dev]) {
        (void) cudaFuncSetAttribute(idx_score_fp8_tc32_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        done[dev] = true;
    }
}

// ============================================================================
// Exact Radix TopK = 2048 Selection (donor: indexer.cu, STACK:0 LOCAL:0)
// + Part 5 CUDA-Graph-Safe 2-Stage Multi-CTA Parallel TopK-2048 (L > 4096).
// ============================================================================

constexpr int32_t kSelThreads    = 1024;
constexpr int32_t kTopkParThresh = 4096;

__device__ __forceinline__ uint32_t sel_key(float v) {
    if (!(v > -INFINITY)) return 0u;
    const uint32_t u = __float_as_uint(v == 0.0f ? 0.0f : v);
    return (u & 0x80000000u) != 0u ? ~u : (u | 0x80000000u);
}

__global__ void __launch_bounds__(kSelThreads)
idx_topk2048_kernel(const float * __restrict__ scores,
                    int32_t * __restrict__ topk_idx,
                    int32_t pos_start_arg, int32_t score_stride, int32_t W0,
                    const int32_t * __restrict__ d_graph_ctrl, int32_t par_threshold) {
    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_remaining;
    __shared__ uint32_t s_eq_take;
    __shared__ uint32_t s_out_cnt;
    __shared__ uint32_t s_eq_cnt;

    const int32_t t         = static_cast<int32_t>(blockIdx.x);
    const int32_t u         = (d_graph_ctrl != nullptr) ? d_graph_ctrl[64 + t] : ((W0 > 0 && t >= W0) ? 1 : 0);
    const int32_t t_local   = (d_graph_ctrl != nullptr) ? d_graph_ctrl[72 + t] : ((u == 0) ? t : (t - W0));
    const int32_t pos_start = (d_graph_ctrl != nullptr) ? d_graph_ctrl[u * 8 + 0] : pos_start_arg;
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t n   = pos_start + t_local + 1; // causal key count [0 .. pos_start + t_local]
    int32_t * out     = topk_idx + static_cast<int64_t>(t) * index_topk;

    // Fast path: all causal positions fit inside TopK = 2048.
    if (n <= index_topk) {
        for (int32_t i = tid; i < index_topk; i += kSelThreads) {
            out[i] = (i < n) ? i : -1;
        }
        return;
    }
    // Hand off L > par_threshold to the 4-stage multi-CTA parallel TopK kernels!
    if (par_threshold > 0 && n > par_threshold) return;

    const float * srow = scores + static_cast<int64_t>(t) * score_stride;

    if (tid == 0) {
        s_prefix    = 0u;
        s_remaining = static_cast<uint32_t>(index_topk);
    }
    __syncthreads();

    // 4-pass 8-bit MSB radix select to find exact K-th key threshold.
    uint32_t mask = 0u;
    for (int32_t shift = 24; shift >= 0; shift -= 8) {
        if (tid < 256) s_hist[tid] = 0u;
        __syncthreads();

        const uint32_t pfx = s_prefix;
        for (int32_t i = tid; i < n; i += kSelThreads) {
            const uint32_t k = sel_key(srow[i]);
            if (k != 0u && (k & mask) == pfx) {
                atomicAdd(&s_hist[(k >> shift) & 0xffu], 1u);
            }
        }
        __syncthreads();

        if (tid == 0) {
            uint32_t rem = s_remaining;
            uint32_t chosen = 0u;
            for (int32_t b = 255; b >= 0; --b) {
                const uint32_t c = s_hist[b];
                if (c >= rem) {
                    chosen = static_cast<uint32_t>(b);
                    break;
                }
                rem -= c;
            }
            s_prefix    = pfx | (chosen << shift);
            s_remaining = rem;
        }
        mask |= (0xffu << shift);
        __syncthreads();
    }

    const uint32_t thr = s_prefix;
    if (tid == 0) {
        s_eq_take = s_remaining;
        s_out_cnt = 0u;
        s_eq_cnt  = 0u;
    }
    __syncthreads();

    // Emit all keys > thr first, then the first s_eq_take keys == thr.
    for (int32_t i = tid; i < n; i += kSelThreads) {
        const uint32_t k = sel_key(srow[i]);
        if (k > thr) {
            const uint32_t pos = atomicAdd(&s_out_cnt, 1u);
            if (pos < static_cast<uint32_t>(index_topk)) out[pos] = i;
        }
    }
    __syncthreads();

    for (int32_t i = tid; i < n; i += kSelThreads) {
        const uint32_t k = sel_key(srow[i]);
        if (k == thr && k != 0u) {
            const uint32_t eq_i = atomicAdd(&s_eq_cnt, 1u);
            if (eq_i < s_eq_take) {
                const uint32_t pos = atomicAdd(&s_out_cnt, 1u);
                if (pos < static_cast<uint32_t>(index_topk)) out[pos] = i;
            }
        }
    }
    __syncthreads();

    for (int32_t i = static_cast<int32_t>(s_out_cnt) + tid; i < index_topk; i += kSelThreads) {
        out[i] = -1;
    }
}

// Parallel TopK Stage 1: 64 CTAs/token build 12-bit MSB coarse histogram in 16 KiB smem and merge into topk_hist12.
__global__ void __launch_bounds__(256, 2)
idx_topk_par_hist_kernel(const float * __restrict__ scores,
                         uint32_t * __restrict__ topk_hist12,
                         int32_t pos_start_arg, int32_t score_stride, int32_t W0,
                         const int32_t * __restrict__ d_graph_ctrl) {
    __shared__ uint32_t s_hist[sparse_mqa_workspace::topk_hist_bins]; // 16 KiB
    const int32_t t         = static_cast<int32_t>(blockIdx.y);
    const int32_t u         = (d_graph_ctrl != nullptr) ? d_graph_ctrl[64 + t] : ((W0 > 0 && t >= W0) ? 1 : 0);
    const int32_t t_local   = (d_graph_ctrl != nullptr) ? d_graph_ctrl[72 + t] : ((u == 0) ? t : (t - W0));
    const int32_t pos_start = (d_graph_ctrl != nullptr) ? d_graph_ctrl[u * 8 + 0] : pos_start_arg;
    const int32_t n         = pos_start + t_local + 1;
    if (n <= kTopkParThresh) return;

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    for (int32_t b = tid; b < sparse_mqa_workspace::topk_hist_bins; b += 256) {
        s_hist[b] = 0u;
    }
    __syncthreads();

    const float * srow   = scores + static_cast<int64_t>(t) * score_stride;
    const int32_t stride = static_cast<int32_t>(gridDim.x) * 256;
    for (int32_t i = static_cast<int32_t>(blockIdx.x) * 256 + tid; i < n; i += stride) {
        const uint32_t k = sel_key(__ldcs(srow + i));
        if (k != 0u) {
            atomicAdd(&s_hist[k >> 20], 1u);
        }
    }
    __syncthreads();

    uint32_t * ghist = topk_hist12 + static_cast<int64_t>(t) * sparse_mqa_workspace::topk_hist_bins;
    for (int32_t b = tid; b < sparse_mqa_workspace::topk_hist_bins; b += 256) {
        const uint32_t c = s_hist[b];
        if (c != 0u) {
            atomicAdd(&ghist[b], c);
        }
    }
}

// Parallel TopK Stage 2: 1 CTA/token finds exact 12-bit threshold (thr12, gt12, eq12) and self-resets topk_hist12 to 0!
__global__ void __launch_bounds__(256)
idx_topk_par_find_thr_kernel(uint32_t * __restrict__ topk_hist12,
                             uint32_t * __restrict__ topk_meta,
                             int32_t pos_start_arg, int32_t W0,
                             const int32_t * __restrict__ d_graph_ctrl) {
    __shared__ uint32_t s_h[sparse_mqa_workspace::topk_hist_bins]; // 16 KiB
    __shared__ uint32_t s_chunk[256];
    const int32_t t         = static_cast<int32_t>(blockIdx.x);
    const int32_t u         = (d_graph_ctrl != nullptr) ? d_graph_ctrl[64 + t] : ((W0 > 0 && t >= W0) ? 1 : 0);
    const int32_t t_local   = (d_graph_ctrl != nullptr) ? d_graph_ctrl[72 + t] : ((u == 0) ? t : (t - W0));
    const int32_t pos_start = (d_graph_ctrl != nullptr) ? d_graph_ctrl[u * 8 + 0] : pos_start_arg;
    const int32_t n         = pos_start + t_local + 1;
    if (n <= kTopkParThresh) return;

    const int32_t tid   = static_cast<int32_t>(threadIdx.x);
    uint32_t *    ghist = topk_hist12 + static_cast<int64_t>(t) * sparse_mqa_workspace::topk_hist_bins;
    uint32_t      csum  = 0u;
    const int32_t b0    = tid * 16;
#pragma unroll
    for (int32_t j = 0; j < 16; ++j) {
        const uint32_t v = ghist[b0 + j];
        s_h[b0 + j]      = v;
        if (v != 0u) ghist[b0 + j] = 0u; // self-reset for zero-memset CUDA Graph replay!
        csum += v;
    }
    s_chunk[tid] = csum;
    __syncthreads();

    if (tid == 0) {
        uint32_t gt    = 0u;
        uint32_t thr12 = 0u;
        uint32_t eq12  = 0u;
        for (int32_t ch = 255; ch >= 0; --ch) {
            const uint32_t cc = s_chunk[ch];
            if (gt + cc >= static_cast<uint32_t>(index_topk)) {
                for (int32_t j = 15; j >= 0; --j) {
                    const int32_t  b = ch * 16 + j;
                    const uint32_t v = s_h[b];
                    if (gt + v >= static_cast<uint32_t>(index_topk)) {
                        thr12 = static_cast<uint32_t>(b);
                        eq12  = v;
                        goto done_thr;
                    }
                    gt += v;
                }
            }
            gt += cc;
        }
    done_thr:
        uint32_t * meta = topk_meta + static_cast<int64_t>(t) * 8;
        meta[0] = thr12;
        meta[1] = gt;
        meta[2] = eq12;
        meta[3] = 0u; // emit_cnt
        meta[4] = 0u; // cand_cnt
    }
}

// Parallel TopK Stage 3: 64 CTAs/token stream scores via __ldcs, emit bin > thr12 directly into topk_idx,
// and compact bin == thr12 survivors into L2-resident (cand_key, cand_idx) when eq12 <= topk_max_cands.
__global__ void __launch_bounds__(256, 4)
idx_topk_par_emit_kernel(const float * __restrict__ scores,
                         uint32_t * __restrict__ topk_meta,
                         int32_t * __restrict__ topk_idx,
                         uint32_t * __restrict__ topk_cand_key,
                         int32_t * __restrict__ topk_cand_idx,
                         int32_t pos_start_arg, int32_t score_stride, int32_t W0,
                         const int32_t * __restrict__ d_graph_ctrl) {
    const int32_t t         = static_cast<int32_t>(blockIdx.y);
    const int32_t u         = (d_graph_ctrl != nullptr) ? d_graph_ctrl[64 + t] : ((W0 > 0 && t >= W0) ? 1 : 0);
    const int32_t t_local   = (d_graph_ctrl != nullptr) ? d_graph_ctrl[72 + t] : ((u == 0) ? t : (t - W0));
    const int32_t pos_start = (d_graph_ctrl != nullptr) ? d_graph_ctrl[u * 8 + 0] : pos_start_arg;
    const int32_t n         = pos_start + t_local + 1;
    if (n <= kTopkParThresh) return;

    uint32_t *    meta   = topk_meta + static_cast<int64_t>(t) * 8;
    const uint32_t thr12 = meta[0];
    const uint32_t eq12  = meta[2];
    const bool    collect_cands = (eq12 <= static_cast<uint32_t>(sparse_mqa_workspace::topk_max_cands));

    const float * srow   = scores + static_cast<int64_t>(t) * score_stride;
    int32_t *     out    = topk_idx + static_cast<int64_t>(t) * index_topk;
    uint32_t *    ckey   = topk_cand_key + static_cast<int64_t>(t) * sparse_mqa_workspace::topk_max_cands;
    int32_t *     cidx   = topk_cand_idx + static_cast<int64_t>(t) * sparse_mqa_workspace::topk_max_cands;
    const int32_t tid    = static_cast<int32_t>(threadIdx.x);
    const int32_t stride = static_cast<int32_t>(gridDim.x) * 256;

    for (int32_t i = static_cast<int32_t>(blockIdx.x) * 256 + tid; i < n; i += stride) {
        const uint32_t k = sel_key(__ldcs(srow + i));
        if (k == 0u) continue;
        const uint32_t b = k >> 20;
        if (b > thr12) {
            const uint32_t pos = atomicAdd(&meta[3], 1u);
            if (pos < static_cast<uint32_t>(index_topk)) out[pos] = i;
        } else if (b == thr12 && collect_cands) {
            const uint32_t pos = atomicAdd(&meta[4], 1u);
            if (pos < static_cast<uint32_t>(sparse_mqa_workspace::topk_max_cands)) {
                ckey[pos] = k;
                cidx[pos] = i;
            }
        }
    }
}

// Parallel TopK Stage 4: 1 CTA/token refines the low 20 bits over the compact candidate bucket (<=32K in L2),
// with exact fallback over srow if eq12 > 32K (adversarial massive-tie distributions).
__global__ void __launch_bounds__(kSelThreads)
idx_topk_par_refine_kernel(const float * __restrict__ scores,
                           const uint32_t * __restrict__ topk_meta,
                           const uint32_t * __restrict__ topk_cand_key,
                           const int32_t * __restrict__ topk_cand_idx,
                           int32_t * __restrict__ topk_idx,
                           int32_t pos_start_arg, int32_t score_stride, int32_t W0,
                           const int32_t * __restrict__ d_graph_ctrl) {
    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_remaining;
    __shared__ uint32_t s_eq_take;
    __shared__ uint32_t s_out_cnt;
    __shared__ uint32_t s_eq_cnt;

    const int32_t t         = static_cast<int32_t>(blockIdx.x);
    const int32_t u         = (d_graph_ctrl != nullptr) ? d_graph_ctrl[64 + t] : ((W0 > 0 && t >= W0) ? 1 : 0);
    const int32_t t_local   = (d_graph_ctrl != nullptr) ? d_graph_ctrl[72 + t] : ((u == 0) ? t : (t - W0));
    const int32_t pos_start = (d_graph_ctrl != nullptr) ? d_graph_ctrl[u * 8 + 0] : pos_start_arg;
    const int32_t n         = pos_start + t_local + 1;
    if (n <= kTopkParThresh) return;

    const int32_t    tid   = static_cast<int32_t>(threadIdx.x);
    const uint32_t * meta  = topk_meta + static_cast<int64_t>(t) * 8;
    const uint32_t   thr12 = meta[0];
    const uint32_t   eq12  = meta[2];
    const uint32_t   emitted = meta[3];
    const uint32_t   ncand = meta[4];
    int32_t *        out   = topk_idx + static_cast<int64_t>(t) * index_topk;

    if (emitted >= static_cast<uint32_t>(index_topk)) return;

    const bool use_cands = (eq12 <= static_cast<uint32_t>(sparse_mqa_workspace::topk_max_cands));
    const float *    srow = scores + static_cast<int64_t>(t) * score_stride;
    const uint32_t * ckey = topk_cand_key + static_cast<int64_t>(t) * sparse_mqa_workspace::topk_max_cands;
    const int32_t *  cidx = topk_cand_idx + static_cast<int64_t>(t) * sparse_mqa_workspace::topk_max_cands;

    if (tid == 0) {
        s_prefix    = thr12 << 20;
        s_remaining = static_cast<uint32_t>(index_topk) - emitted;
    }
    __syncthreads();

    uint32_t mask = 0xfff00000u;
    const int32_t shifts[3] = {16, 8, 0};
    const int32_t bins[3]   = {16, 256, 256};
    const uint32_t bmasks[3] = {0x0fu, 0xffu, 0xffu};

    for (int32_t pass = 0; pass < 3; ++pass) {
        const int32_t  sh = shifts[pass];
        const int32_t  nb = bins[pass];
        const uint32_t bm = bmasks[pass];
        if (tid < nb) s_hist[tid] = 0u;
        __syncthreads();

        const uint32_t pfx = s_prefix;
        if (use_cands) {
            for (uint32_t i = static_cast<uint32_t>(tid); i < ncand; i += kSelThreads) {
                const uint32_t k = ckey[i];
                if ((k & mask) == pfx) {
                    atomicAdd(&s_hist[(k >> sh) & bm], 1u);
                }
            }
        } else {
            for (int32_t i = tid; i < n; i += kSelThreads) {
                const uint32_t k = sel_key(__ldcs(srow + i));
                if (k != 0u && (k & mask) == pfx) {
                    atomicAdd(&s_hist[(k >> sh) & bm], 1u);
                }
            }
        }
        __syncthreads();

        if (tid == 0) {
            uint32_t rem    = s_remaining;
            uint32_t chosen = 0u;
            for (int32_t b = nb - 1; b >= 0; --b) {
                const uint32_t c = s_hist[b];
                if (c >= rem) {
                    chosen = static_cast<uint32_t>(b);
                    break;
                }
                rem -= c;
            }
            s_prefix    = pfx | (chosen << sh);
            s_remaining = rem;
        }
        mask |= (bm << sh);
        __syncthreads();
    }

    const uint32_t thr = s_prefix;
    if (tid == 0) {
        s_eq_take = s_remaining;
        s_out_cnt = emitted;
        s_eq_cnt  = 0u;
    }
    __syncthreads();

    if (use_cands) {
        for (uint32_t i = static_cast<uint32_t>(tid); i < ncand; i += kSelThreads) {
            if (ckey[i] > thr) {
                const uint32_t pos = atomicAdd(&s_out_cnt, 1u);
                if (pos < static_cast<uint32_t>(index_topk)) out[pos] = cidx[i];
            }
        }
        __syncthreads();
        for (uint32_t i = static_cast<uint32_t>(tid); i < ncand; i += kSelThreads) {
            if (ckey[i] == thr) {
                const uint32_t eq_i = atomicAdd(&s_eq_cnt, 1u);
                if (eq_i < s_eq_take) {
                    const uint32_t pos = atomicAdd(&s_out_cnt, 1u);
                    if (pos < static_cast<uint32_t>(index_topk)) out[pos] = cidx[i];
                }
            }
        }
    } else {
        for (int32_t i = tid; i < n; i += kSelThreads) {
            const uint32_t k = sel_key(__ldcs(srow + i));
            if ((k >> 20) == thr12 && k > thr) {
                const uint32_t pos = atomicAdd(&s_out_cnt, 1u);
                if (pos < static_cast<uint32_t>(index_topk)) out[pos] = i;
            }
        }
        __syncthreads();
        for (int32_t i = tid; i < n; i += kSelThreads) {
            const uint32_t k = sel_key(__ldcs(srow + i));
            if ((k >> 20) == thr12 && k == thr && k != 0u) {
                const uint32_t eq_i = atomicAdd(&s_eq_cnt, 1u);
                if (eq_i < s_eq_take) {
                    const uint32_t pos = atomicAdd(&s_out_cnt, 1u);
                    if (pos < static_cast<uint32_t>(index_topk)) out[pos] = i;
                }
            }
        }
    }
    __syncthreads();

    for (int32_t i = static_cast<int32_t>(s_out_cnt) + tid; i < index_topk; i += kSelThreads) {
        out[i] = -1;
    }
}

// ============================================================================
// KV Cache Writers: fp8_ds_mla (528 B/tok) & FP16 (1024 B/tok, MTP / --fp16-kv).
// ============================================================================

// Grid: T blocks, Block: 256 threads (2 warps per 128-dim half? 128 threads = 1 group of 128).
// Here 256 threads handle K[0..255] then V[0..255] with 2 groups of 128 each -> zero extra syncs!
__global__ void __launch_bounds__(256)
kv_write_fp8_ds_mla_kernel(const float * __restrict__ qkv_f32,
                           uint8_t * __restrict__ kv_cache_base,
                           int64_t kv_seq_stride,
                           int32_t seq_arg, int32_t pos_start_arg, int32_t W0,
                           const int32_t * __restrict__ d_graph_ctrl) {
    __shared__ float s_w[8]; // 4 warps per half
    const int32_t t         = static_cast<int32_t>(blockIdx.x);
    const int32_t u         = (d_graph_ctrl != nullptr) ? d_graph_ctrl[64 + t] : ((W0 > 0 && t >= W0) ? 1 : 0);
    const int32_t t_local   = (d_graph_ctrl != nullptr) ? d_graph_ctrl[72 + t] : ((u == 0) ? t : (t - W0));
    const int32_t pos_start = (d_graph_ctrl != nullptr) ? d_graph_ctrl[u * 8 + 0] : pos_start_arg;
    const int32_t seq_id    = (d_graph_ctrl != nullptr) ? d_graph_ctrl[u * 8 + 1] : seq_arg;
    const int32_t tid  = static_cast<int32_t>(threadIdx.x); // 0..255
    const int32_t half = tid >> 7;        // 0 (cols 0..127) or 1 (cols 128..255)
    const int32_t warp = (tid >> 5) & 3;  // 0..3 within half
    const int32_t lane = tid & 31;

    uint8_t * dst = kv_cache_base + static_cast<int64_t>(seq_id) * kv_seq_stride +
                    static_cast<int64_t>(pos_start + t_local) * fp8_kv_row_bytes;
    float *   scs = reinterpret_cast<float *>(dst + 512);
    const float * kv_base = qkv_f32 + static_cast<int64_t>(t) * attn_local_qkv_dim + attn_local_q_dim;

    for (int32_t part = 0; part < 2; ++part) {
        const float * src = kv_base + part * attn_kv_dim;
        const float val   = src[tid];
        const float wm    = warp_max(fabsf(val));
        if (lane == 0) s_w[half * 4 + warp] = wm;
        __syncthreads();

        float am = 0.0f;
#pragma unroll
        for (int32_t w = 0; w < 4; ++w) am = fmaxf(am, s_w[half * 4 + w]);
        const float scale = pow2_ceil_f32_dev(am / 448.0f);
        const float inv_s = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
        dst[part * attn_head_dim + tid] = f32_to_e4m3_rne_dev(fminf(448.0f, fmaxf(-448.0f, val * inv_s)));
        if ((tid & 127) == 0) {
            scs[part * 2 + half] = scale;
        }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(256)
kv_write_fp16_kernel(const float * __restrict__ qkv_f32,
                     uint8_t * __restrict__ kv_cache_base,
                     int64_t kv_seq_stride,
                     int32_t seq_arg, int32_t pos_start_arg, int32_t W0,
                     const int32_t * __restrict__ d_graph_ctrl) {
    const int32_t t         = static_cast<int32_t>(blockIdx.x);
    const int32_t u         = (d_graph_ctrl != nullptr) ? d_graph_ctrl[64 + t] : ((W0 > 0 && t >= W0) ? 1 : 0);
    const int32_t t_local   = (d_graph_ctrl != nullptr) ? d_graph_ctrl[72 + t] : ((u == 0) ? t : (t - W0));
    const int32_t pos_start = (d_graph_ctrl != nullptr) ? d_graph_ctrl[u * 8 + 0] : pos_start_arg;
    const int32_t seq_id    = (d_graph_ctrl != nullptr) ? d_graph_ctrl[u * 8 + 1] : seq_arg;
    const int32_t tid = static_cast<int32_t>(threadIdx.x); // 0..255
    auto * dst = reinterpret_cast<__half *>(
        kv_cache_base + static_cast<int64_t>(seq_id) * kv_seq_stride +
        static_cast<int64_t>(pos_start + t_local) * 1024);
    const float * kv_base = qkv_f32 + static_cast<int64_t>(t) * attn_local_qkv_dim + attn_local_q_dim;
    dst[tid]                 = __float2half_rn(kv_base[tid]);
    dst[attn_head_dim + tid] = __float2half_rn(kv_base[attn_kv_dim + tid]);
}

// ============================================================================
// Host-RAM FP8 Sparse KV Pool + 8-Way Set-Associative VRAM Hot-Row Cache
// Zero Volta spinlocks, zero CUDA Graph splits, zero CPU syncs, exact 528 B (33 x uint4) rows.
// ============================================================================

__device__ __forceinline__ uint32_t kv_cache_set_hash_dev(int32_t seq, int32_t pos, int32_t num_sets) {
    uint32_t x = static_cast<uint32_t>(pos) ^ (static_cast<uint32_t>(seq) * 0x9E3779B1u);
    x ^= x >> 16;
    x *= 0x7FEB352Du;
    x ^= x >> 15;
    x *= 0x846CA68Bu;
    x ^= x >> 16;
    return x % static_cast<uint32_t>(num_sets);
}

__device__ __forceinline__ uint64_t kv_cache_make_tag_dev(int32_t seq, uint32_t epoch, int32_t pos) {
    return (1ULL << 63) |
           (static_cast<uint64_t>(seq & 0xF) << 59) |
           (static_cast<uint64_t>(epoch) << 24) |
           static_cast<uint64_t>(pos & 0xFFFFFF);
}

__global__ void __launch_bounds__(32)
kv_cache_bump_gen_kernel(uint32_t * __restrict__ cache_meta) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        uint32_t g = cache_meta[0] + 1u;
        if (g == 0u) g = 1u;
        cache_meta[0] = g;
    }
}

__global__ void __launch_bounds__(32)
kv_cache_reset_slot_kernel(uint32_t * __restrict__ cache_meta, int32_t slot) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        uint32_t ep = cache_meta[1 + slot] + 1u;
        if (ep == 0u) ep = 1u;
        cache_meta[1 + slot] = ep;
    }
}

__global__ void __launch_bounds__(256)
kv_cache_invalidate_from_kernel(uint64_t * __restrict__ cache_tags,
                                uint32_t * __restrict__ cache_pin_gen,
                                const uint32_t * __restrict__ cache_meta,
                                int32_t cache_rows, int32_t slot, int32_t min_pos) {
    const uint32_t epoch = cache_meta[1 + slot];
    const uint64_t prefix_mask = (1ULL << 63) | (0xFULL << 59) | (0x7FFFFFFFFULL << 24);
    const uint64_t want_prefix = (1ULL << 63) |
                                 (static_cast<uint64_t>(slot & 0xF) << 59) |
                                 (static_cast<uint64_t>(epoch) << 24);
    const int32_t idx0   = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
    const int32_t stride = static_cast<int32_t>(gridDim.x) * 256;
    for (int32_t i = idx0; i < cache_rows; i += stride) {
        const uint64_t t = cache_tags[i];
        if ((t & prefix_mask) == want_prefix) {
            const int32_t pos = static_cast<int32_t>(t & 0xFFFFFFULL);
            if (pos >= min_pos) {
                cache_tags[i]    = 0ULL;
                cache_pin_gen[i] = 0u;
            }
        }
    }
}

// Decode/Verify/Batch KV writer for --mnfl-kv-host (T <= 8):
// - Computes 528 B fp8_ds_mla row in shared memory.
// - Card 0 (is_host_writer) writes 33 x uint4 to host_kv_dev + __threadfence_system().
// - Both cards write-through to their local 8-way VRAM hot-row cache (guaranteed 100% hit for all <= 8 rows!).
__global__ void __launch_bounds__(256)
kv_write_fp8_ds_mla_host_kernel(const float * __restrict__ qkv_f32,
                                uint8_t * __restrict__ host_kv_dev,
                                int64_t host_seq_stride,
                                bool is_host_writer,
                                uint8_t * __restrict__ vram_kv_buf,
                                uint64_t * __restrict__ cache_tags,
                                uint32_t * __restrict__ cache_pin_gen,
                                const uint32_t * __restrict__ cache_meta,
                                int32_t cache_num_sets,
                                int32_t seq_arg, int32_t pos_start_arg, int32_t W0,
                                const int32_t * __restrict__ d_graph_ctrl) {
    __shared__ float s_w[8];
    __shared__ __align__(16) uint8_t s_row[fp8_kv_row_bytes];
    __shared__ int32_t s_way;

    const int32_t t         = static_cast<int32_t>(blockIdx.x);
    const int32_t u         = (d_graph_ctrl != nullptr) ? d_graph_ctrl[64 + t] : ((W0 > 0 && t >= W0) ? 1 : 0);
    const int32_t t_local   = (d_graph_ctrl != nullptr) ? d_graph_ctrl[72 + t] : ((u == 0) ? t : (t - W0));
    const int32_t pos_start = (d_graph_ctrl != nullptr) ? d_graph_ctrl[u * 8 + 0] : pos_start_arg;
    const int32_t seq_id    = (d_graph_ctrl != nullptr) ? d_graph_ctrl[u * 8 + 1] : seq_arg;
    const int32_t pos       = pos_start + t_local;

    const int32_t tid  = static_cast<int32_t>(threadIdx.x); // 0..255
    const int32_t half = tid >> 7;
    const int32_t warp = (tid >> 5) & 3;
    const int32_t lane = tid & 31;

    float *       scs     = reinterpret_cast<float *>(s_row + 512);
    const float * kv_base = qkv_f32 + static_cast<int64_t>(t) * attn_local_qkv_dim + attn_local_q_dim;

    for (int32_t part = 0; part < 2; ++part) {
        const float * src = kv_base + part * attn_kv_dim;
        const float   val = src[tid];
        const float   wm  = warp_max(fabsf(val));
        if (lane == 0) s_w[half * 4 + warp] = wm;
        __syncthreads();

        float am = 0.0f;
#pragma unroll
        for (int32_t w = 0; w < 4; ++w) am = fmaxf(am, s_w[half * 4 + w]);
        const float scale = pow2_ceil_f32_dev(am / 448.0f);
        const float inv_s = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
        s_row[part * attn_head_dim + tid] = f32_to_e4m3_rne_dev(fminf(448.0f, fmaxf(-448.0f, val * inv_s)));
        if ((tid & 127) == 0) {
            scs[part * 2 + half] = scale;
        }
        __syncthreads();
    }

    // 1. Card 0 writes 33 x uint4 to mapped pinned host KV and flushes northbound over PCIe/PLX.
    if (is_host_writer && tid < 33) {
        uint4 *       h_dst = reinterpret_cast<uint4 *>(host_kv_dev + static_cast<int64_t>(seq_id) * host_seq_stride +
                                                        static_cast<int64_t>(pos) * fp8_kv_row_bytes);
        const uint4 * s_src = reinterpret_cast<const uint4 *>(s_row);
        h_dst[tid]          = s_src[tid];
        __threadfence_system();
    }

    // 2. Both cards write-through to their local 8-way VRAM hot cache (bounded wait-free claim; <= 8 writes always fit!).
    if (tid == 0) {
        const uint32_t write_gen = cache_meta[0];
        const uint32_t epoch     = cache_meta[1 + seq_id];
        const uint64_t tag       = kv_cache_make_tag_dev(seq_id, epoch, pos);
        const uint32_t set_idx   = kv_cache_set_hash_dev(seq_id, pos, cache_num_sets);
        const int32_t  base      = static_cast<int32_t>(set_idx) * kv_cache_ways;
        int32_t        chosen    = -1;

        // First try to update existing matching tag in place (e.g. mtp_rewrite_prev_kv).
        for (int32_t w = 0; w < kv_cache_ways; ++w) {
            const int32_t way = base + w;
            if (cache_tags[way] == tag) {
                const uint32_t old_g = cache_pin_gen[way];
                if (old_g != write_gen && atomicCAS(&cache_pin_gen[way], old_g, write_gen) == old_g) {
                    cache_tags[way] = tag;
                    chosen          = way;
                    break;
                }
            }
        }
        // Exact 8-way LRU wait-free claim (prefers empty/stale-epoch ways, else oldest pin_gen).
        if (chosen < 0) {
            for (int32_t attempt = 0; attempt < 8; ++attempt) {
                int32_t  best_way   = -1;
                uint32_t best_old_g = 0u;
                uint32_t best_age   = 0u;
#pragma unroll
                for (int32_t w = 0; w < 8; ++w) {
                    const int32_t  way   = base + w;
                    const uint32_t old_g = cache_pin_gen[way];
                    if (old_g == write_gen) continue;
                    const uint64_t ct = cache_tags[way];
                    uint32_t age;
                    if (ct == 0ULL) {
                        age = 0xFFFFFFFFu;
                    } else {
                        const int32_t  c_seq = static_cast<int32_t>((ct >> 59) & 0xFULL);
                        const uint64_t c_ep  = (ct >> 24) & 0x7FFFFFFFFULL;
                        if (c_ep != static_cast<uint64_t>(cache_meta[1 + c_seq])) {
                            age = 0xFFFFFFFFu;
                        } else {
                            age = write_gen - old_g;
                            if (age == 0u) age = 1u;
                        }
                    }
                    if (best_way < 0 || age > best_age) {
                        best_way   = way;
                        best_old_g = old_g;
                        best_age   = age;
                    }
                }
                if (best_way < 0) break;
                if (atomicCAS(&cache_pin_gen[best_way], best_old_g, write_gen) == best_old_g) {
                    cache_tags[best_way] = tag;
                    chosen               = best_way;
                    break;
                }
            }
        }
        s_way = chosen;
    }
    __syncthreads();

    if (s_way >= 0 && tid < 33) {
        uint4 *       v_dst = reinterpret_cast<uint4 *>(vram_kv_buf + static_cast<int64_t>(s_way) * fp8_kv_row_bytes);
        const uint4 * s_src = reinterpret_cast<const uint4 *>(s_row);
        v_dst[tid]          = s_src[tid];
    }
}

// Prefill coherence Pass A: clear any pre-existing tags in [pos_start .. pos_start + T) so zero stale tags survive.
__global__ void __launch_bounds__(256)
kv_cache_prefill_invalidate_kernel(uint64_t * __restrict__ cache_tags,
                                   uint32_t * __restrict__ cache_pin_gen,
                                   const uint32_t * __restrict__ cache_meta,
                                   int32_t cache_num_sets,
                                   int32_t seq, int32_t pos_start, int32_t T) {
    const int32_t t = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
    if (t >= T) return;
    const uint32_t epoch   = cache_meta[1 + seq];
    const int32_t  pos     = pos_start + t;
    const uint64_t tag     = kv_cache_make_tag_dev(seq, epoch, pos);
    const uint32_t set_idx = kv_cache_set_hash_dev(seq, pos, cache_num_sets);
    const int32_t  base    = static_cast<int32_t>(set_idx) * kv_cache_ways;
    for (int32_t w = 0; w < kv_cache_ways; ++w) {
        if (cache_tags[base + w] == tag) {
            cache_tags[base + w]    = 0ULL;
            cache_pin_gen[base + w] = 0u;
        }
    }
}

// Prefill write-through Pass B: insert [pos_start .. pos_start + T) from stage_buf into local 8-way hot cache.
// 4 warps/CTA (128 threads); 9th+ write to the same set skips VRAM insert cleanly (already in stage_buf + host_kv).
__global__ void __launch_bounds__(128, 4)
kv_cache_prefill_insert_kernel(const uint8_t * __restrict__ stage_buf,
                               uint8_t * __restrict__ vram_kv_buf,
                               uint64_t * __restrict__ cache_tags,
                               uint32_t * __restrict__ cache_pin_gen,
                               const uint32_t * __restrict__ cache_meta,
                               int32_t cache_num_sets,
                               int32_t seq, int32_t pos_start, int32_t T) {
    const int32_t tid  = static_cast<int32_t>(threadIdx.x);
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t t    = static_cast<int32_t>(blockIdx.x) * 4 + warp;
    if (t >= T) return;

    int32_t chosen = -1;
    if (lane == 0) {
        const uint32_t gen     = cache_meta[0];
        const uint32_t epoch   = cache_meta[1 + seq];
        const int32_t  pos     = pos_start + t;
        const uint64_t tag     = kv_cache_make_tag_dev(seq, epoch, pos);
        const uint32_t set_idx = kv_cache_set_hash_dev(seq, pos, cache_num_sets);
        const int32_t  base    = static_cast<int32_t>(set_idx) * kv_cache_ways;
        // Exact 8-way LRU wait-free claim (empty/stale-epoch first, else oldest pin_gen).
        for (int32_t attempt = 0; attempt < 8; ++attempt) {
            int32_t  best_way   = -1;
            uint32_t best_old_g = 0u;
            uint32_t best_age   = 0u;
#pragma unroll
            for (int32_t w = 0; w < 8; ++w) {
                const int32_t  way   = base + w;
                const uint32_t old_g = cache_pin_gen[way];
                if (old_g == gen) continue;
                const uint64_t ct = cache_tags[way];
                uint32_t age;
                if (ct == 0ULL) {
                    age = 0xFFFFFFFFu;
                } else {
                    const int32_t  c_seq = static_cast<int32_t>((ct >> 59) & 0xFULL);
                    const uint64_t c_ep  = (ct >> 24) & 0x7FFFFFFFFULL;
                    if (c_ep != static_cast<uint64_t>(cache_meta[1 + c_seq])) {
                        age = 0xFFFFFFFFu;
                    } else {
                        age = gen - old_g;
                        if (age == 0u) age = 1u;
                    }
                }
                if (best_way < 0 || age > best_age) {
                    best_way   = way;
                    best_old_g = old_g;
                    best_age   = age;
                }
            }
            if (best_way < 0) break;
            if (atomicCAS(&cache_pin_gen[best_way], best_old_g, gen) == best_old_g) {
                cache_tags[best_way] = tag;
                chosen               = best_way;
                break;
            }
        }
    }
    chosen = __shfl_sync(0xffffffffu, chosen, 0);
    if (chosen >= 0) {
        const uint4 * src = reinterpret_cast<const uint4 *>(stage_buf + static_cast<int64_t>(t) * fp8_kv_row_bytes);
        uint4 *       dst = reinterpret_cast<uint4 *>(vram_kv_buf + static_cast<int64_t>(chosen) * fp8_kv_row_bytes);
        dst[lane]         = src[lane];
        if (lane == 0) {
            dst[32] = src[32];
        }
    }
}

// Lookup Step 0: bump layer gen + workspace dedup_gen and reset per-step counters (zero memset of 128K table!).
__global__ void __launch_bounds__(32)
kv_cache_begin_step_kernel(uint32_t * __restrict__ cache_meta, uint32_t * __restrict__ step_ctrl) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        uint32_t g = cache_meta[0] + 1u;
        if (g == 0u) g = 1u;
        cache_meta[0] = g;
        uint32_t dg   = step_ctrl[4] + 1u;
        if (dg == 0u) dg = 1u;
        step_ctrl[0] = 0u; // uniq_cnt
        step_ctrl[1] = 0u; // miss_cnt
        step_ctrl[2] = 0u; // overflow_cnt
        step_ctrl[3] = g;  // cur_gen
        step_ctrl[4] = dg; // dedup_gen (36-bit safe, 0 memset across calls)
    }
}

// Lookup Step 1a: Wait-free open-addressing dedup over topk_idx[nt, 2048] -> kv_uniq_seq_pos[0..uniq_cnt-1].
// Stores dedup table slot `h` in kv_remap_idx[i] (-1 for invalid keys); zero spinlocks!
__global__ void __launch_bounds__(256)
kv_cache_dedup_topk_kernel(const int32_t * __restrict__ topk_idx,
                           int32_t nt, int32_t seq_arg, int32_t W0,
                           const int32_t * __restrict__ d_graph_ctrl,
                           uint64_t * __restrict__ dedup_key,
                           int32_t * __restrict__ dedup_uid,
                           uint32_t * __restrict__ uniq_seq_pos,
                           int32_t * __restrict__ remap_idx,
                           uint32_t * __restrict__ step_ctrl) {
    constexpr uint32_t kMask = static_cast<uint32_t>(sparse_mqa_workspace::kv_dedup_cap - 1);
    const int32_t  n_raw     = nt * index_topk;
    const uint64_t dedup_gen = static_cast<uint64_t>(step_ctrl[4]);
    const int32_t  idx0      = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
    const int32_t  stride    = static_cast<int32_t>(gridDim.x) * 256;

    for (int32_t i = idx0; i < n_raw; i += stride) {
        const int32_t pos = topk_idx[i];
        if (pos < 0) {
            remap_idx[i] = -1;
            continue;
        }
        const int32_t t      = i / index_topk;
        const int32_t u      = (d_graph_ctrl != nullptr) ? d_graph_ctrl[64 + t] : ((W0 > 0 && t >= W0) ? 1 : 0);
        const int32_t seq_id = (d_graph_ctrl != nullptr) ? d_graph_ctrl[u * 8 + 1] : seq_arg;
        const uint32_t sp    = (static_cast<uint32_t>(seq_id & 0xF) << 24) | static_cast<uint32_t>(pos & 0xFFFFFF);
        const uint64_t want  = (dedup_gen << 28) | static_cast<uint64_t>(sp);

        uint32_t h = (static_cast<uint32_t>(pos) ^ (static_cast<uint32_t>(seq_id) * 0x9E3779B1u));
        h ^= h >> 16;
        h *= 0x7FEB352Du;
        h ^= h >> 15;
        h &= kMask;

        int32_t slot_h = -1;
        for (int32_t probe = 0; probe < sparse_mqa_workspace::kv_dedup_cap; ++probe) {
            const uint64_t cur = dedup_key[h];
            if (cur == want) {
                slot_h = static_cast<int32_t>(h);
                break;
            }
            if ((cur >> 28) != dedup_gen) {
                const uint64_t prev = static_cast<uint64_t>(atomicCAS(
                    reinterpret_cast<unsigned long long *>(&dedup_key[h]),
                    static_cast<unsigned long long>(cur),
                    static_cast<unsigned long long>(want)));
                if (prev == cur) {
                    const int32_t uid = static_cast<int32_t>(atomicAdd(&step_ctrl[0], 1u));
                    dedup_uid[h]      = uid;
                    uniq_seq_pos[uid] = sp;
                    slot_h            = static_cast<int32_t>(h);
                    break;
                }
                if (prev == want) {
                    slot_h = static_cast<int32_t>(h);
                    break;
                }
            }
            h = (h + 1u) & kMask;
        }
        remap_idx[i] = slot_h;
    }
}

// Lookup Step 1b: Wait-free open-addressing dedup over BlockUnion union_idx[U, 8192] (bounded by union_cnt[u]).
__global__ void __launch_bounds__(256)
kv_cache_dedup_union_kernel(const int32_t * __restrict__ union_idx,
                            const int32_t * __restrict__ union_cnt,
                            int32_t U, int32_t seq_arg,
                            const int32_t * __restrict__ d_graph_ctrl,
                            uint64_t * __restrict__ dedup_key,
                            int32_t * __restrict__ dedup_uid,
                            uint32_t * __restrict__ uniq_seq_pos,
                            int32_t * __restrict__ remap_idx,
                            uint32_t * __restrict__ step_ctrl) {
    constexpr uint32_t kMask = static_cast<uint32_t>(sparse_mqa_workspace::kv_dedup_cap - 1);
    const int32_t  u         = static_cast<int32_t>(blockIdx.y);
    if (u >= U) return;
    const int32_t  n_u       = union_cnt[u];
    const int32_t  seq_id    = (d_graph_ctrl != nullptr) ? d_graph_ctrl[u * 8 + 1] : seq_arg;
    const uint64_t dedup_gen = static_cast<uint64_t>(step_ctrl[4]);
    const int32_t  base_off  = u * sparse_mqa_workspace::union_max_keys;
    const int32_t  idx0      = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
    const int32_t  stride    = static_cast<int32_t>(gridDim.x) * 256;

    for (int32_t k = idx0; k < n_u; k += stride) {
        const int32_t pos = union_idx[base_off + k];
        if (pos < 0) {
            remap_idx[base_off + k] = -1;
            continue;
        }
        const uint32_t sp   = (static_cast<uint32_t>(seq_id & 0xF) << 24) | static_cast<uint32_t>(pos & 0xFFFFFF);
        const uint64_t want = (dedup_gen << 28) | static_cast<uint64_t>(sp);

        uint32_t h = (static_cast<uint32_t>(pos) ^ (static_cast<uint32_t>(seq_id) * 0x9E3779B1u));
        h ^= h >> 16;
        h *= 0x7FEB352Du;
        h ^= h >> 15;
        h &= kMask;

        int32_t slot_h = -1;
        for (int32_t probe = 0; probe < sparse_mqa_workspace::kv_dedup_cap; ++probe) {
            const uint64_t cur = dedup_key[h];
            if (cur == want) {
                slot_h = static_cast<int32_t>(h);
                break;
            }
            if ((cur >> 28) != dedup_gen) {
                const uint64_t prev = static_cast<uint64_t>(atomicCAS(
                    reinterpret_cast<unsigned long long *>(&dedup_key[h]),
                    static_cast<unsigned long long>(cur),
                    static_cast<unsigned long long>(want)));
                if (prev == cur) {
                    const int32_t uid = static_cast<int32_t>(atomicAdd(&step_ctrl[0], 1u));
                    dedup_uid[h]      = uid;
                    uniq_seq_pos[uid] = sp;
                    slot_h            = static_cast<int32_t>(h);
                    break;
                }
                if (prev == want) {
                    slot_h = static_cast<int32_t>(h);
                    break;
                }
            }
            h = (h + 1u) & kMask;
        }
        remap_idx[base_off + k] = slot_h;
    }
}

// Lookup Step 2 (Pass 1): Probe deduplicated unique keys for existing matching tags & pin hits to cur_gen.
__global__ void __launch_bounds__(256)
kv_cache_pass1_probe_kernel(const uint32_t * __restrict__ uniq_seq_pos,
                            int32_t * __restrict__ uniq_phys,
                            const uint64_t * __restrict__ cache_tags,
                            uint32_t * __restrict__ cache_pin_gen,
                            const uint32_t * __restrict__ cache_meta,
                            const uint32_t * __restrict__ step_ctrl,
                            int32_t cache_num_sets) {
    const int32_t  n_uniq = static_cast<int32_t>(step_ctrl[0]);
    const uint32_t gen    = step_ctrl[3];
    const int32_t  idx0   = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
    const int32_t  stride = static_cast<int32_t>(gridDim.x) * 256;

    for (int32_t uid = idx0; uid < n_uniq; uid += stride) {
        const uint32_t sp    = uniq_seq_pos[uid];
        const int32_t  seq   = static_cast<int32_t>((sp >> 24) & 0xFu);
        const int32_t  pos   = static_cast<int32_t>(sp & 0xFFFFFFu);
        const uint32_t epoch = cache_meta[1 + seq];
        const uint64_t tag   = kv_cache_make_tag_dev(seq, epoch, pos);
        const uint32_t set_i = kv_cache_set_hash_dev(seq, pos, cache_num_sets);
        const int32_t  base  = static_cast<int32_t>(set_i) * kv_cache_ways;

        int32_t hit_way = -1;
#pragma unroll
        for (int32_t w = 0; w < kv_cache_ways; ++w) {
            if (cache_tags[base + w] == tag) {
                hit_way = base + w;
                break;
            }
        }
        if (hit_way >= 0) {
            cache_pin_gen[hit_way] = gen; // unique uids -> zero write conflicts!
        }
        uniq_phys[uid] = hit_way;
    }
}

// Lookup Step 3 (Pass 2): Bounded 8-step wait-free atomicCAS claim for misses; 9th+ same-step collisions spill
// cleanly into ws.kv_overflow_buf (phys = cache_rows + ov). Zero Volta spinlocks!
__global__ void __launch_bounds__(256)
kv_cache_pass2_claim_kernel(const uint32_t * __restrict__ uniq_seq_pos,
                            int32_t * __restrict__ uniq_phys,
                            uint64_t * __restrict__ cache_tags,
                            uint32_t * __restrict__ cache_pin_gen,
                            const uint32_t * __restrict__ cache_meta,
                            uint32_t * __restrict__ miss_seq_pos,
                            int32_t * __restrict__ miss_phys,
                            uint32_t * __restrict__ step_ctrl,
                            int32_t cache_num_sets, int32_t cache_rows) {
    const int32_t  n_uniq = static_cast<int32_t>(step_ctrl[0]);
    const uint32_t gen    = step_ctrl[3];
    const int32_t  idx0   = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
    const int32_t  stride = static_cast<int32_t>(gridDim.x) * 256;

    for (int32_t uid = idx0; uid < n_uniq; uid += stride) {
        if (uniq_phys[uid] >= 0) continue; // hit in Pass 1!

        const uint32_t sp      = uniq_seq_pos[uid];
        const int32_t  seq     = static_cast<int32_t>((sp >> 24) & 0xFu);
        const int32_t  pos     = static_cast<int32_t>(sp & 0xFFFFFFu);
        const uint32_t epoch   = cache_meta[1 + seq];
        const uint64_t tag     = kv_cache_make_tag_dev(seq, epoch, pos);
        const uint32_t set_i   = kv_cache_set_hash_dev(seq, pos, cache_num_sets);
        const int32_t  base    = static_cast<int32_t>(set_i) * kv_cache_ways;
        int32_t phys = -1;
        // Exact 8-way LRU wait-free claim (bounded 8 CAS retries; prefers empty/stale-epoch, else oldest pin_gen).
        for (int32_t attempt = 0; attempt < 8; ++attempt) {
            int32_t  best_way   = -1;
            uint32_t best_old_g = 0u;
            uint32_t best_age   = 0u;
#pragma unroll
            for (int32_t w = 0; w < 8; ++w) {
                const int32_t  way   = base + w;
                const uint32_t old_g = cache_pin_gen[way];
                if (old_g == gen) continue;
                const uint64_t ct = cache_tags[way];
                uint32_t age;
                if (ct == 0ULL) {
                    age = 0xFFFFFFFFu;
                } else {
                    const int32_t  c_seq = static_cast<int32_t>((ct >> 59) & 0xFULL);
                    const uint64_t c_ep  = (ct >> 24) & 0x7FFFFFFFFULL;
                    if (c_ep != static_cast<uint64_t>(cache_meta[1 + c_seq])) {
                        age = 0xFFFFFFFFu;
                    } else {
                        age = gen - old_g;
                        if (age == 0u) age = 1u;
                    }
                }
                if (best_way < 0 || age > best_age) {
                    best_way   = way;
                    best_old_g = old_g;
                    best_age   = age;
                }
            }
            if (best_way < 0) break;
            if (atomicCAS(&cache_pin_gen[best_way], best_old_g, gen) == best_old_g) {
                cache_tags[best_way] = tag;
                phys                 = best_way;
                break;
            }
        }
        // 9th+ same-step collision in this set -> spill cleanly to ws.kv_overflow_buf!
        if (phys < 0) {
            const int32_t ov = static_cast<int32_t>(atomicAdd(&step_ctrl[2], 1u));
            phys             = cache_rows + ov;
        }
        uniq_phys[uid] = phys;
        const int32_t mi = static_cast<int32_t>(atomicAdd(&step_ctrl[1], 1u));
        miss_seq_pos[mi] = sp;
        miss_phys[mi]    = phys;
    }
}

// Lookup Step 4: Replace dedup slot `h` in remap_idx with final phys row ID, and accumulate cache_stats[0..3].
__global__ void __launch_bounds__(256)
kv_cache_remap_and_stats_kernel(int32_t * __restrict__ remap_idx,
                                int32_t n_raw,
                                const int32_t * __restrict__ dedup_uid,
                                const int32_t * __restrict__ uniq_phys,
                                const uint32_t * __restrict__ step_ctrl,
                                uint64_t * __restrict__ cache_stats) {
    const int32_t idx0   = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
    const int32_t stride = static_cast<int32_t>(gridDim.x) * 256;
    for (int32_t i = idx0; i < n_raw; i += stride) {
        const int32_t h = remap_idx[i];
        if (h >= 0) {
            remap_idx[i] = uniq_phys[dedup_uid[h]];
        }
    }
    if (blockIdx.x == 0 && threadIdx.x == 0 && cache_stats != nullptr) {
        const uint64_t u = static_cast<uint64_t>(step_ctrl[0]);
        const uint64_t m = static_cast<uint64_t>(step_ctrl[1]);
        const uint64_t o = static_cast<uint64_t>(step_ctrl[2]);
        cache_stats[0] += u;
        cache_stats[1] += (u >= m) ? (u - m) : 0ULL;
        cache_stats[2] += m;
        cache_stats[3] += o;
    }
}

// Lookup Step 4b (BlockUnion): Remap union_idx[U, 8192] bounded by union_cnt[u] and accumulate cache_stats[0..3].
__global__ void __launch_bounds__(256)
kv_cache_remap_union_and_stats_kernel(int32_t * __restrict__ remap_idx,
                                      const int32_t * __restrict__ union_cnt,
                                      int32_t U,
                                      const int32_t * __restrict__ dedup_uid,
                                      const int32_t * __restrict__ uniq_phys,
                                      const uint32_t * __restrict__ step_ctrl,
                                      uint64_t * __restrict__ cache_stats) {
    const int32_t u = static_cast<int32_t>(blockIdx.y);
    if (u < U) {
        const int32_t n_u      = union_cnt[u];
        const int32_t base_off = u * sparse_mqa_workspace::union_max_keys;
        const int32_t idx0     = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
        const int32_t stride   = static_cast<int32_t>(gridDim.x) * 256;
        for (int32_t k = idx0; k < n_u; k += stride) {
            const int32_t h = remap_idx[base_off + k];
            if (h >= 0) {
                remap_idx[base_off + k] = uniq_phys[dedup_uid[h]];
            }
        }
    }
    if (blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0 && cache_stats != nullptr) {
        const uint64_t ucnt = static_cast<uint64_t>(step_ctrl[0]);
        const uint64_t m    = static_cast<uint64_t>(step_ctrl[1]);
        const uint64_t o    = static_cast<uint64_t>(step_ctrl[2]);
        cache_stats[0] += ucnt;
        cache_stats[1] += (ucnt >= m) ? (ucnt - m) : 0ULL;
        cache_stats[2] += m;
        cache_stats[3] += o;
    }
}

// Lookup Step 5: Multi-warp coalesced uint4 UVA miss gather (160 CTAs x 4 warps = 640 warps in flight!).
// Early-exits in ~1.5 us when miss_cnt == 0. Copies exact 528 B = 33 x uint4 per missed row!
// During prefill (prefill_stage != nullptr), reads self-chunk rows [prefill_pos0..prefill_pos0+prefill_T) directly
// from local VRAM prefill_stage (zero PCIe read & zero race with card 0's async D2H!).
__global__ void __launch_bounds__(128, 4)
kv_cache_gather_misses_kernel(const uint32_t * __restrict__ miss_seq_pos,
                              const int32_t * __restrict__ miss_phys,
                              const uint32_t * __restrict__ step_ctrl,
                              const uint8_t * __restrict__ host_kv_dev,
                              int64_t host_seq_stride,
                              uint8_t * __restrict__ vram_kv_buf,
                              uint8_t * __restrict__ kv_overflow_buf,
                              int32_t cache_rows,
                              const uint8_t * __restrict__ prefill_stage,
                              int32_t prefill_seq, int32_t prefill_pos0, int32_t prefill_T) {
    const int32_t n_miss = static_cast<int32_t>(step_ctrl[1]);
    if (n_miss <= 0) return;

    const int32_t tid         = static_cast<int32_t>(threadIdx.x);
    const int32_t warp_in_cta = tid >> 5;
    const int32_t lane        = tid & 31;
    const int32_t warp_id     = static_cast<int32_t>(blockIdx.x) * 4 + warp_in_cta;
    const int32_t total_warps = static_cast<int32_t>(gridDim.x) * 4;

    for (int32_t m = warp_id; m < n_miss; m += total_warps) {
        const uint32_t sp   = miss_seq_pos[m];
        const int32_t  seq  = static_cast<int32_t>((sp >> 24) & 0xFu);
        const int32_t  pos  = static_cast<int32_t>(sp & 0xFFFFFFu);
        const int32_t  phys = miss_phys[m];

        const uint8_t * src_base =
            (prefill_stage != nullptr && seq == prefill_seq && pos >= prefill_pos0 && pos < prefill_pos0 + prefill_T)
                ? (prefill_stage + static_cast<int64_t>(pos - prefill_pos0) * fp8_kv_row_bytes)
                : (host_kv_dev + static_cast<int64_t>(seq) * host_seq_stride +
                   static_cast<int64_t>(pos) * fp8_kv_row_bytes);
        uint8_t * dst_base =
            (phys < cache_rows)
                ? (vram_kv_buf + static_cast<int64_t>(phys) * fp8_kv_row_bytes)
                : (kv_overflow_buf + static_cast<int64_t>(phys - cache_rows) * fp8_kv_row_bytes);

        const uint4 * src = reinterpret_cast<const uint4 *>(src_base);
        uint4 *       dst = reinterpret_cast<uint4 *>(dst_base);
        dst[lane]         = src[lane];
        if (lane == 0) {
            dst[32] = src[32];
        }
    }
}

void launch_kv_host_lookup_gather_topk(const sparse_mqa_cache & cache, const sparse_mqa_workspace & ws,
                                       const int32_t * topk_idx, int32_t nt, int32_t seq, int32_t W0,
                                       const int32_t * d_graph_ctrl,
                                       const uint8_t * prefill_stage, int32_t prefill_seq,
                                       int32_t prefill_pos0, int32_t prefill_T, cudaStream_t cs) {
    const int32_t n_raw = nt * index_topk;
    const int32_t raw_ctas = (n_raw + 255) / 256;
    const int32_t grid_raw = (raw_ctas < 256) ? raw_ctas : 256;
    const int64_t host_seq_stride = static_cast<int64_t>(cache.max_seq_len) * fp8_kv_row_bytes;

    kv_cache_begin_step_kernel<<<1, 32, 0, cs>>>(cache.cache_meta, ws.kv_step_ctrl);
    kv_cache_dedup_topk_kernel<<<static_cast<unsigned int>(grid_raw), 256, 0, cs>>>(
        topk_idx, nt, seq, W0, d_graph_ctrl,
        ws.kv_dedup_key, ws.kv_dedup_uid, ws.kv_uniq_seq_pos, ws.kv_remap_idx, ws.kv_step_ctrl);
    kv_cache_pass1_probe_kernel<<<static_cast<unsigned int>(grid_raw), 256, 0, cs>>>(
        ws.kv_uniq_seq_pos, ws.kv_uniq_phys, cache.cache_tags, cache.cache_pin_gen,
        cache.cache_meta, ws.kv_step_ctrl, cache.cache_num_sets);
    kv_cache_pass2_claim_kernel<<<static_cast<unsigned int>(grid_raw), 256, 0, cs>>>(
        ws.kv_uniq_seq_pos, ws.kv_uniq_phys, cache.cache_tags, cache.cache_pin_gen,
        cache.cache_meta, ws.kv_miss_seq_pos, ws.kv_miss_phys, ws.kv_step_ctrl,
        cache.cache_num_sets, cache.cache_rows);
    kv_cache_remap_and_stats_kernel<<<static_cast<unsigned int>(grid_raw), 256, 0, cs>>>(
        ws.kv_remap_idx, n_raw, ws.kv_dedup_uid, ws.kv_uniq_phys, ws.kv_step_ctrl, cache.cache_stats);
    kv_cache_gather_misses_kernel<<<160, 128, 0, cs>>>(
        ws.kv_miss_seq_pos, ws.kv_miss_phys, ws.kv_step_ctrl,
        cache.host_kv_dev, host_seq_stride, cache.kv_buf, ws.kv_overflow_buf, cache.cache_rows,
        prefill_stage, prefill_seq, prefill_pos0, prefill_T);
}

void launch_kv_host_lookup_gather_union(const sparse_mqa_cache & cache, const sparse_mqa_workspace & ws,
                                        int32_t U, int32_t seq, const int32_t * d_graph_ctrl, cudaStream_t cs) {
    const int64_t host_seq_stride = static_cast<int64_t>(cache.max_seq_len) * fp8_kv_row_bytes;
    const int32_t grid_u          = 32; // 32 * 256 = 8192 keys/user
    const int32_t grid_probe      = 128;

    kv_cache_begin_step_kernel<<<1, 32, 0, cs>>>(cache.cache_meta, ws.kv_step_ctrl);
    kv_cache_dedup_union_kernel<<<dim3(static_cast<unsigned int>(grid_u), static_cast<unsigned int>(U)), 256, 0, cs>>>(
        ws.union_idx, ws.union_cnt, U, seq, d_graph_ctrl,
        ws.kv_dedup_key, ws.kv_dedup_uid, ws.kv_uniq_seq_pos, ws.kv_remap_idx, ws.kv_step_ctrl);
    kv_cache_pass1_probe_kernel<<<static_cast<unsigned int>(grid_probe), 256, 0, cs>>>(
        ws.kv_uniq_seq_pos, ws.kv_uniq_phys, cache.cache_tags, cache.cache_pin_gen,
        cache.cache_meta, ws.kv_step_ctrl, cache.cache_num_sets);
    kv_cache_pass2_claim_kernel<<<static_cast<unsigned int>(grid_probe), 256, 0, cs>>>(
        ws.kv_uniq_seq_pos, ws.kv_uniq_phys, cache.cache_tags, cache.cache_pin_gen,
        cache.cache_meta, ws.kv_miss_seq_pos, ws.kv_miss_phys, ws.kv_step_ctrl,
        cache.cache_num_sets, cache.cache_rows);
    kv_cache_remap_union_and_stats_kernel<<<dim3(static_cast<unsigned int>(grid_u), static_cast<unsigned int>(U)), 256, 0, cs>>>(
        ws.kv_remap_idx, ws.union_cnt, U, ws.kv_dedup_uid, ws.kv_uniq_phys, ws.kv_step_ctrl, cache.cache_stats);
    kv_cache_gather_misses_kernel<<<160, 128, 0, cs>>>(
        ws.kv_miss_seq_pos, ws.kv_miss_phys, ws.kv_step_ctrl,
        cache.host_kv_dev, host_seq_stride, cache.kv_buf, ws.kv_overflow_buf, cache.cache_rows,
        nullptr, 0, 0, 0);
}

// ============================================================================
// SM70 Volta M=8 Q-Head-Grouped Tensor Core Split-K Sparse MQA Attention.
// Uses mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 for BOTH Q@K^T and P@V!
// Grid: (n_splits, T), Block: 128 threads (4 warps), ~22 KiB smem -> >=2 CTAs/SM, STACK:0 LOCAL:0.
// ============================================================================

template <bool FP8_KV, bool HOST_KV = false>
__global__ void __launch_bounds__(128, 2)
mqa_split_tc_kernel(const float * __restrict__ q_f32,
                    int32_t q_stride,
                    const uint8_t * __restrict__ kv_cache_base,
                    int64_t kv_seq_stride,
                    int32_t seq_arg, int32_t W0,
                    const int32_t * __restrict__ d_graph_ctrl,
                    const int32_t * __restrict__ topk_idx,
                    float * __restrict__ part_m,
                    float * __restrict__ part_l,
                    float * __restrict__ part_o,
                    int32_t n_splits,
                    const uint8_t * __restrict__ kv_overflow_buf = nullptr,
                    int32_t kv_cache_rows = 0) {
    constexpr int32_t BK        = 32;
    constexpr int32_t H         = attn_local_q_heads; // 8
    constexpr int32_t D         = attn_head_dim;      // 256
    constexpr int32_t kKvStride = D + 8;              // 264 (+8 halfs = 16B skew: 0 bank conflicts on P@V!)
    constexpr float   kSoftmaxScale = 0.0625f;        // 256^-0.5

    __shared__ __align__(16) __half  s_Q[H][kKvStride];  // 4.125 KiB
    __shared__ __align__(16) __half  s_KV[BK][kKvStride];// 16.5 KiB (K first, then reused for V)
    __shared__ __align__(16) float   s_ksc[BK][2];       // 256 B
    __shared__ __align__(16) int32_t s_kidx[BK];         // 128 B
    __shared__ __align__(16) float   s_S[H][BK];         // 1 KiB
    __shared__ __align__(16) __half  s_P[H][BK];         // 512 B

    const int32_t sp     = static_cast<int32_t>(blockIdx.x);
    const int32_t t      = static_cast<int32_t>(blockIdx.y);
    const int32_t u      = (d_graph_ctrl != nullptr) ? d_graph_ctrl[64 + t] : ((W0 > 0 && t >= W0) ? 1 : 0);
    const int32_t seq_id = (d_graph_ctrl != nullptr) ? d_graph_ctrl[u * 8 + 1] : seq_arg;
    const uint8_t * const kv_cache_seq = HOST_KV ? kv_cache_base : (kv_cache_base + static_cast<int64_t>(seq_id) * kv_seq_stride);
    const int32_t tid  = static_cast<int32_t>(threadIdx.x); // 0..127
    const int32_t warp = tid >> 5;                          // 0..3
    const int32_t lane = tid & 31;                          // 0..31
    const int32_t qp   = (lane >> 2) & 3;                   // 0..3
    const int32_t r    = (lane & 3) | ((lane & 16) ? 4 : 0);// 0..7

    // 1. Load 32 selected key indices for this split; early-exit empty splits in <1 us (fixed ns=64 Graph safety!).
    if (tid < BK) {
        s_kidx[tid] = topk_idx[static_cast<int64_t>(t) * index_topk + sp * BK + tid];
    }
    __syncthreads();
    if (s_kidx[0] < 0) {
        if (tid < H) {
            const int64_t ml_idx = (static_cast<int64_t>(t) * n_splits + sp) * H + tid;
            part_m[ml_idx]       = -INFINITY;
            part_l[ml_idx]       = 0.0f;
        }
        return;
    }

    // 2. Cooperatively load all 8 local Q heads [8, 256] -> s_Q FP16.
    const float * qt = q_f32 + static_cast<int64_t>(t) * q_stride;
    for (int32_t i = tid; i < H * D; i += 128) {
        s_Q[i >> 8][i & 255] = __float2half_rn(qt[i]);
    }
    __syncthreads();

    // 3. Cooperatively load 32 K rows -> s_KV[32][256] (+ s_ksc[32][2] for fp8_ds_mla).
    // 128 threads -> 4 threads per key row (each thread handles 64 dims = 16 uint32_t / 32 half2).
    {
        const int32_t k_row = tid >> 2;          // 0..31
        const int32_t seg   = tid & 3;           // 0..3 (each seg = 64 dims)
        const int32_t d0    = seg * 64;
        const int32_t idx   = s_kidx[k_row];
        if constexpr (FP8_KV) {
            if (idx >= 0) {
                const uint8_t * row =
                    HOST_KV
                        ? ((idx < kv_cache_rows)
                               ? (kv_cache_base + static_cast<int64_t>(idx) * fp8_kv_row_bytes)
                               : (kv_overflow_buf + static_cast<int64_t>(idx - kv_cache_rows) * fp8_kv_row_bytes))
                        : (kv_cache_seq + static_cast<int64_t>(idx) * fp8_kv_row_bytes);
                if (seg < 2) {
                    s_ksc[k_row][seg] = reinterpret_cast<const float *>(row + 512)[seg] * 256.0f;
                }
                const uint32_t * src32 = reinterpret_cast<const uint32_t *>(row + d0);
                uint32_t *       dst32 = reinterpret_cast<uint32_t *>(&s_KV[k_row][d0]);
#pragma unroll
                for (int32_t j = 0; j < 16; ++j) {
                    const uint32_t w = src32[j];
                    dst32[j * 2 + 0] = e4m3_h2(w, 0u, 0x1404u);
                    dst32[j * 2 + 1] = e4m3_h2(w, 0u, 0x3424u);
                }
            } else {
                if (seg < 2) s_ksc[k_row][seg] = 0.0f;
                uint32_t * dst32 = reinterpret_cast<uint32_t *>(&s_KV[k_row][d0]);
#pragma unroll
                for (int32_t j = 0; j < 32; ++j) dst32[j] = 0u;
            }
        } else {
            if (seg < 2) s_ksc[k_row][seg] = 1.0f;
            uint32_t * dst32 = reinterpret_cast<uint32_t *>(&s_KV[k_row][d0]);
            if (idx >= 0) {
                const uint32_t * src32 = reinterpret_cast<const uint32_t *>(
                    kv_cache_seq + static_cast<int64_t>(idx) * 1024 + d0 * 2);
#pragma unroll
                for (int32_t j = 0; j < 32; ++j) dst32[j] = src32[j];
            } else {
#pragma unroll
                for (int32_t j = 0; j < 32; ++j) dst32[j] = 0u;
            }
        }
    }
    __syncthreads();

    // 4. Phase 1: Volta mma884 Q[8, 256] @ K[32, 256]^T -> s_S[8][32].
    // Warp w owns keys [k0 .. k0+7]; quadpair qp owns dims [qp*64 .. qp*64+63].
    {
        const int32_t k0   = warp * 8;
        const int32_t d0   = qp * 64;
        const int32_t half = qp >> 1; // 0 for d=0..127, 1 for d=128..255
        float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

        const uint2 * q_ptr = reinterpret_cast<const uint2 *>(&s_Q[r][d0]);
        const uint2 * k_ptr = reinterpret_cast<const uint2 *>(&s_KV[k0 + r][d0]);
#pragma unroll
        for (int32_t m = 0; m < 16; ++m) {
            const uint2 a = q_ptr[m];
            const uint2 b = k_ptr[m];
            mma884(acc, a.x, a.y, b.x, b.y);
        }

        // Apply per-half fp8_ds_mla key scale in FP32 BEFORE quadpair reduction (exact!).
#pragma unroll
        for (int32_t i = 0; i < 8; ++i) {
            const int32_t col = c_col(lane, i);
            acc[i] *= s_ksc[k0 + col][half];
        }
        // Reduce across the 4 quadpairs in the warp (lanes differ in bits 2 and 3 -> xor 4, xor 8).
#pragma unroll
        for (int32_t i = 0; i < 8; ++i) {
            acc[i] += __shfl_xor_sync(0xffffffffu, acc[i], 4);
            acc[i] += __shfl_xor_sync(0xffffffffu, acc[i], 8);
        }
        if (qp == 0) {
#pragma unroll
            for (int32_t i = 0; i < 8; ++i) {
                const int32_t h   = c_row(lane, i);
                const int32_t col = c_col(lane, i);
                const int32_t k   = k0 + col;
                s_S[h][k] = (s_kidx[k] >= 0) ? (acc[i] * kSoftmaxScale) : -INFINITY;
            }
        }
    }
    __syncthreads();

    // 5. Phase 2: Local softmax across the 32 keys of this split (2 heads/warp).
    {
        for (int32_t it = 0; it < 2; ++it) {
            const int32_t h   = warp * 2 + it;
            const float   val = s_S[h][lane];
            const float   m   = warp_max(val);
            const float   p   = (m > -1e29f && val > -1e29f) ? expf(val - m) : 0.0f;
            const float   l   = warp_sum(p);
            s_P[h][lane]      = __float2half_rn(p);
            if (lane == 0) {
                const int64_t ml_idx = (static_cast<int64_t>(t) * n_splits + sp) * H + h;
                part_m[ml_idx] = m;
                part_l[ml_idx] = l;
            }
        }
    }
    __syncthreads();

    // 6. Phase 3: Reuse s_KV[32][256] to load V[32][256] in FP16 (applying v_scale for fp8_ds_mla).
    {
        const int32_t k_row = tid >> 2; // 0..31
        const int32_t seg   = tid & 3;  // 0..3 (64 dims each)
        const int32_t d0    = seg * 64;
        const int32_t idx   = s_kidx[k_row];
        if constexpr (FP8_KV) {
            if (idx >= 0) {
                const uint8_t * row =
                    HOST_KV
                        ? ((idx < kv_cache_rows)
                               ? (kv_cache_base + static_cast<int64_t>(idx) * fp8_kv_row_bytes)
                               : (kv_overflow_buf + static_cast<int64_t>(idx - kv_cache_rows) * fp8_kv_row_bytes))
                        : (kv_cache_seq + static_cast<int64_t>(idx) * fp8_kv_row_bytes);
                const float vsc = reinterpret_cast<const float *>(row + 512)[2 + (seg >> 1)] * 256.0f;
                const uint32_t * src32 = reinterpret_cast<const uint32_t *>(row + attn_head_dim + d0);
                __half2 *        dst2  = reinterpret_cast<__half2 *>(&s_KV[k_row][d0]);
#pragma unroll
                for (int32_t j = 0; j < 16; ++j) {
                    const uint32_t w   = src32[j];
                    const uint32_t h01 = e4m3_h2(w, 0u, 0x1404u);
                    const uint32_t h23 = e4m3_h2(w, 0u, 0x3424u);
                    const __half2  v01 = *reinterpret_cast<const __half2 *>(&h01);
                    const __half2  v23 = *reinterpret_cast<const __half2 *>(&h23);
                    dst2[j * 2 + 0] = __floats2half2_rn(__low2float(v01) * vsc, __high2float(v01) * vsc);
                    dst2[j * 2 + 1] = __floats2half2_rn(__low2float(v23) * vsc, __high2float(v23) * vsc);
                }
            } else {
                uint32_t * dst32 = reinterpret_cast<uint32_t *>(&s_KV[k_row][d0]);
#pragma unroll
                for (int32_t j = 0; j < 32; ++j) dst32[j] = 0u;
            }
        } else {
            uint32_t * dst32 = reinterpret_cast<uint32_t *>(&s_KV[k_row][d0]);
            if (idx >= 0) {
                const uint32_t * src32 = reinterpret_cast<const uint32_t *>(
                    kv_cache_seq + static_cast<int64_t>(idx) * 1024 + attn_head_dim * 2 + d0 * 2);
#pragma unroll
                for (int32_t j = 0; j < 32; ++j) dst32[j] = src32[j];
            } else {
#pragma unroll
                for (int32_t j = 0; j < 32; ++j) dst32[j] = 0u;
            }
        }
    }
    __syncthreads();

    // 7. Phase 4: Volta mma884 O[8, 256] = P[8, 32] @ V[32, 256].
    // 16 quadpairs x 2 column-tiles of 8 cols = 256 cols!
    {
        const int32_t qp_global = warp * 4 + qp; // 0..15
        float * out_base = part_o + (static_cast<int64_t>(t) * n_splits + sp) * H * D;

        for (int32_t ct = 0; ct < 2; ++ct) {
            const int32_t col0 = (qp_global * 2 + ct) * 8;
            float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

            const uint2 * p_ptr = reinterpret_cast<const uint2 *>(&s_P[r][0]);
#pragma unroll
            for (int32_t k4 = 0; k4 < 8; ++k4) {
                const uint2 a = p_ptr[k4]; // P[r, 4*k4 .. 4*k4+3]
                const uint16_t v0 = __half_as_ushort(s_KV[k4 * 4 + 0][col0 + r]);
                const uint16_t v1 = __half_as_ushort(s_KV[k4 * 4 + 1][col0 + r]);
                const uint16_t v2 = __half_as_ushort(s_KV[k4 * 4 + 2][col0 + r]);
                const uint16_t v3 = __half_as_ushort(s_KV[k4 * 4 + 3][col0 + r]);
                const uint32_t b0 = static_cast<uint32_t>(v0) | (static_cast<uint32_t>(v1) << 16);
                const uint32_t b1 = static_cast<uint32_t>(v2) | (static_cast<uint32_t>(v3) << 16);
                mma884(acc, a.x, a.y, b0, b1);
            }

#pragma unroll
            for (int32_t i = 0; i < 8; ++i) {
                const int32_t h   = c_row(lane, i);
                const int32_t col = col0 + c_col(lane, i);
                out_base[h * D + col] = acc[i];
            }
        }
    }
}

// Online log-sum-exp reduction across n_splits (<= 64).
// Grid: (8 heads, T tokens), Block: 256 threads (1 thread per d in 0..255).
__global__ void __launch_bounds__(256)
mqa_merge_kernel(const float * __restrict__ part_m,
                 const float * __restrict__ part_l,
                 const float * __restrict__ part_o,
                 float * __restrict__ attn_ctx,
                 int32_t n_splits,
                 uint16_t * __restrict__ qpn_fp16,
                 float * __restrict__ qpn_scale,
                 int32_t T_qpn) {
    __shared__ float s_w[sparse_mqa_workspace::max_splits];
    __shared__ float s_inv_l;

    const int32_t h    = static_cast<int32_t>(blockIdx.x); // 0..7
    const int32_t t    = static_cast<int32_t>(blockIdx.y);
    const int32_t d    = static_cast<int32_t>(threadIdx.x); // 0..255
    const int32_t warp = d >> 5;
    const int32_t lane = d & 31;

    if (d == 0) {
        float m_max = -INFINITY;
        for (int32_t sp = 0; sp < n_splits; ++sp) {
            const int64_t idx = (static_cast<int64_t>(t) * n_splits + sp) * attn_local_q_heads + h;
            const float   ls  = part_l[idx];
            if (ls > 0.0f) {
                m_max = fmaxf(m_max, part_m[idx]);
            }
        }
        float l_tot = 0.0f;
        for (int32_t sp = 0; sp < n_splits; ++sp) {
            const int64_t idx = (static_cast<int64_t>(t) * n_splits + sp) * attn_local_q_heads + h;
            const float   ls  = part_l[idx];
            if (ls > 0.0f && m_max > -1e29f) {
                const float w = expf(part_m[idx] - m_max);
                s_w[sp] = w;
                l_tot = fmaf(w, ls, l_tot);
            } else {
                s_w[sp] = 0.0f;
            }
        }
        s_inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    }
    __syncthreads();

    float acc = 0.0f;
    for (int32_t sp = 0; sp < n_splits; ++sp) {
        const float w = s_w[sp];
        if (w > 0.0f) {
            const int64_t o_idx =
                ((static_cast<int64_t>(t) * n_splits + sp) * attn_local_q_heads + h) * attn_head_dim + d;
            acc = fmaf(w, part_o[o_idx], acc);
        }
    }
    const float val = acc * s_inv_l;
    if (attn_ctx != nullptr) {
        attn_ctx[static_cast<int64_t>(t) * attn_local_q_dim + h * attn_head_dim + d] = val;
    }
    (void) warp;
    (void) lane;
    (void) qpn_fp16;
    (void) qpn_scale;
    (void) T_qpn;
}

// ============================================================================
// : BlockUnion Multi-Query FP8 Sparse MQA Decode Attention.
// Unions TopK-2048 indices across the W verify queries of the SAME user u (W=4 for U=1..2,
// W=2 for U=3..4), with fixed 8,192-entry/user scratch, streaming each
// unique 528B FP8 KV row ONCE via __ldcs across all W queries (0 CUDA-Graph recapture!).
// ============================================================================

constexpr int32_t kUnionHtSize = 16384; // 64 KiB opt-in dynamic smem (power-of-2: zero div, <=50% load even at 8,192!)
constexpr size_t  kUnionHtBytes = static_cast<size_t>(kUnionHtSize) * sizeof(uint32_t);

__global__ void __launch_bounds__(1024, 1)
mqa_union_build_kernel(const int32_t * __restrict__ topk_idx,
                       int32_t W_arg,
                       int32_t pos_start_arg,
                       const int32_t * __restrict__ d_graph_ctrl,
                       int32_t * __restrict__ union_idx,
                       uint8_t * __restrict__ union_mask,
                       int32_t * __restrict__ union_cnt) {
    extern __shared__ uint32_t s_ht[]; // 64 KiB (16,384 uint32_t)
    __shared__ uint32_t        s_cnt;

    const int32_t u         = static_cast<int32_t>(blockIdx.x);
    const int32_t row0      = (d_graph_ctrl != nullptr) ? d_graph_ctrl[80 + u] : (u * W_arg);
    const int32_t W_u       = (d_graph_ctrl != nullptr) ? d_graph_ctrl[88 + u] : W_arg;
    const int32_t pos_start = (d_graph_ctrl != nullptr) ? d_graph_ctrl[u * 8 + 0] : pos_start_arg;
    const int32_t tid       = static_cast<int32_t>(threadIdx.x); // 0..1023
    const int32_t lane      = tid & 31;

    int32_t * u_idx  = union_idx + static_cast<int64_t>(u) * sparse_mqa_workspace::union_max_keys;
    uint8_t * u_mask = union_mask + static_cast<int64_t>(u) * sparse_mqa_workspace::union_max_keys;

    // Fast dense path (L <= 2048): no hash table needed — keys are [0 .. pos_start + W_u - 1] with causal bitmask!
    if (pos_start >= 0 && pos_start + W_u <= index_topk) {
        const int32_t  n_tot    = pos_start + W_u;
        const uint32_t all_bits = (1u << W_u) - 1u;
        for (int32_t i = tid; i < n_tot; i += 1024) {
            u_idx[i] = i;
            const int32_t first_q = (i > pos_start) ? (i - pos_start) : 0;
            u_mask[i]             = static_cast<uint8_t>(all_bits & ~((1u << first_q) - 1u));
        }
        if (tid == 0) union_cnt[u] = n_tot;
        return;
    }

    for (int32_t i = tid; i < kUnionHtSize; i += 1024) {
        s_ht[i] = 0u;
    }
    if (tid == 0) s_cnt = 0u;
    __syncthreads();

    volatile uint32_t * vht = s_ht;
    constexpr uint32_t  kMask = static_cast<uint32_t>(kUnionHtSize - 1);
    for (int32_t q = 0; q < W_u; ++q) {
        const uint32_t  bit = 1u << q;
        const int32_t * tk  = topk_idx + static_cast<int64_t>(row0 + q) * index_topk;
        for (int32_t i = tid; i < index_topk; i += 1024) {
            const int32_t key = __ldg(tk + i);
            if (key < 0) continue;
            const uint32_t tag = (static_cast<uint32_t>(key) + 1u) << 4;
            uint32_t       h   = ((static_cast<uint32_t>(key) * 2654435761u) >> 18) & kMask;
            while (true) {
                const uint32_t cur = vht[h];
                if ((cur & 0xfffffff0u) == tag) {
                    if ((cur & bit) == 0u) atomicOr(&s_ht[h], bit);
                    break;
                }
                if (cur == 0u) {
                    const uint32_t old = atomicCAS(&s_ht[h], 0u, tag | bit);
                    if (old == 0u) break;
                    if ((old & 0xfffffff0u) == tag) {
                        if ((old & bit) == 0u) atomicOr(&s_ht[h], bit);
                        break;
                    }
                }
                h = (h + 1u) & kMask;
            }
        }
    }
    __syncthreads();

    for (int32_t base = 0; base < kUnionHtSize; base += 1024) {
        const int32_t  idx  = base + tid;
        const uint32_t v    = s_ht[idx];
        const bool     keep = (v != 0u);
        const uint32_t msk  = __ballot_sync(0xffffffffu, keep);
        const int32_t  wcnt = __popc(msk);
        int32_t        woff = 0;
        if (lane == 0 && wcnt > 0) {
            woff = static_cast<int32_t>(atomicAdd(&s_cnt, static_cast<uint32_t>(wcnt)));
        }
        woff = __shfl_sync(0xffffffffu, woff, 0);
        if (keep) {
            const int32_t pos = woff + __popc(msk & ((1u << lane) - 1u));
            if (pos < sparse_mqa_workspace::union_max_keys) {
                u_idx[pos]  = static_cast<int32_t>((v >> 4) - 1u);
                u_mask[pos] = static_cast<uint8_t>(v & 0x0fu);
            }
        }
    }
    __syncthreads();
    if (tid == 0) {
        const uint32_t c = (s_cnt <= static_cast<uint32_t>(sparse_mqa_workspace::union_max_keys))
                               ? s_cnt
                               : static_cast<uint32_t>(sparse_mqa_workspace::union_max_keys);
        union_cnt[u] = static_cast<int32_t>(c);
    }
}

template <int32_t W_MAX, bool HOST_KV = false>
__global__ void __launch_bounds__(128, 2)
mqa_attend_union_fp8_kernel(const float * __restrict__ q_f32,
                            int32_t q_stride,
                            const uint8_t * __restrict__ kv_cache_base,
                            int64_t kv_seq_stride,
                            int32_t seq_arg,
                            const int32_t * __restrict__ d_graph_ctrl,
                            const int32_t * __restrict__ union_idx,
                            const uint8_t * __restrict__ union_mask,
                            const int32_t * __restrict__ union_cnt,
                            float * __restrict__ part_m,
                            float * __restrict__ part_l,
                            float * __restrict__ part_o,
                            int32_t n_splits,
                            const uint8_t * __restrict__ kv_overflow_buf = nullptr,
                            int32_t kv_cache_rows = 0) {
    constexpr int32_t BK            = 32;
    constexpr int32_t H             = attn_local_q_heads; // 8
    constexpr int32_t D             = attn_head_dim;      // 256
    constexpr int32_t kKvStride     = D + 8;              // 264 (0 bank conflicts!)
    constexpr float   kSoftmaxScale = 0.0625f;            // 256^-0.5

    __shared__ __align__(16) __half  s_Q[W_MAX][H][kKvStride]; // 8.25 KiB (W=2) / 16.5 KiB (W=4)
    __shared__ __align__(16) __half  s_KV[BK][kKvStride];      // 16.5 KiB (K then reused for V)
    __shared__ __align__(16) float   s_ksc[BK][2];             // 256 B
    __shared__ __align__(16) int32_t s_kidx[BK];               // 128 B
    __shared__ uint8_t               s_kmask[BK];              //  32 B
    __shared__ __align__(16) float   s_S[W_MAX][H][BK];        // 2..4 KiB
    __shared__ __align__(16) __half  s_P[W_MAX][H][BK];        // 1..2 KiB
    __shared__ float                 s_aold[W_MAX][H];         // 64..128 B
    __shared__ float                 s_anew[W_MAX][H];         // 64..128 B

    const int32_t sp      = static_cast<int32_t>(blockIdx.x); // 0..n_splits-1
    const int32_t u       = static_cast<int32_t>(blockIdx.y); // 0..U-1
    const int32_t row0    = (d_graph_ctrl != nullptr) ? d_graph_ctrl[80 + u] : (u * W_MAX);
    const int32_t seq_id  = (d_graph_ctrl != nullptr) ? d_graph_ctrl[u * 8 + 1] : seq_arg;
    const int32_t tid     = static_cast<int32_t>(threadIdx.x); // 0..127
    const int32_t warp    = tid >> 5;
    const int32_t lane    = tid & 31;
    const int32_t qp      = (lane >> 2) & 3;
    const int32_t r       = (lane & 3) | ((lane & 16) ? 4 : 0);

    const int32_t N_u     = union_cnt[u];
    const int32_t n_tiles = (N_u + BK - 1) / BK;
    if (sp >= n_tiles) {
        if (tid < H) {
#pragma unroll
            for (int32_t q = 0; q < W_MAX; ++q) {
                const int64_t ml_idx = (static_cast<int64_t>(row0 + q) * n_splits + sp) * H + tid;
                part_m[ml_idx]       = -INFINITY;
                part_l[ml_idx]       = 0.0f;
            }
        }
        return;
    }

    // 1. Load all W_MAX queries x 8 heads x 256 dims into s_Q ONCE!
#pragma unroll
    for (int32_t q = 0; q < W_MAX; ++q) {
        const float * qt = q_f32 + static_cast<int64_t>(row0 + q) * q_stride;
        for (int32_t i = tid; i < H * D; i += 128) {
            s_Q[q][i >> 8][i & 255] = __float2half_rn(qt[i]);
        }
    }
    __syncthreads();

    const uint8_t * const kv_cache_seq = HOST_KV ? kv_cache_base : (kv_cache_base + static_cast<int64_t>(seq_id) * kv_seq_stride);
    const int32_t * const u_idx        = union_idx + static_cast<int64_t>(u) * sparse_mqa_workspace::union_max_keys;
    const uint8_t * const u_mask       = union_mask + static_cast<int64_t>(u) * sparse_mqa_workspace::union_max_keys;

    for (int32_t tile = sp; tile < n_tiles; tile += n_splits) {
        const bool first_tile = (tile == sp);
        if (tid < BK) {
            const int32_t pos = tile * BK + tid;
            s_kidx[tid]       = (pos < N_u) ? __ldg(u_idx + pos) : -1;
            s_kmask[tid]      = (pos < N_u) ? __ldg(u_mask + pos) : 0u;
        }
        __syncthreads();

        // 2. Load 32 FP8 K rows ONCE via __ldcs -> s_KV[32][256] + s_ksc[32][2].
        {
            const int32_t k_row = tid >> 2;
            const int32_t seg   = tid & 3;
            const int32_t d0    = seg * 64;
            const int32_t idx   = s_kidx[k_row];
            if (idx >= 0) {
                const uint8_t * row =
                    HOST_KV
                        ? ((idx < kv_cache_rows)
                               ? (kv_cache_base + static_cast<int64_t>(idx) * fp8_kv_row_bytes)
                               : (kv_overflow_buf + static_cast<int64_t>(idx - kv_cache_rows) * fp8_kv_row_bytes))
                        : (kv_cache_seq + static_cast<int64_t>(idx) * fp8_kv_row_bytes);
                if (seg < 2) {
                    s_ksc[k_row][seg] = reinterpret_cast<const float *>(row + 512)[seg] * 256.0f;
                }
                const uint32_t * src32 = reinterpret_cast<const uint32_t *>(row + d0);
                uint32_t *       dst32 = reinterpret_cast<uint32_t *>(&s_KV[k_row][d0]);
#pragma unroll
                for (int32_t j = 0; j < 16; ++j) {
                    const uint32_t w = src32[j];
                    dst32[j * 2 + 0] = e4m3_h2(w, 0u, 0x1404u);
                    dst32[j * 2 + 1] = e4m3_h2(w, 0u, 0x3424u);
                }
            } else {
                if (seg < 2) s_ksc[k_row][seg] = 0.0f;
                uint32_t * dst32 = reinterpret_cast<uint32_t *>(&s_KV[k_row][d0]);
#pragma unroll
                for (int32_t j = 0; j < 32; ++j) dst32[j] = 0u;
            }
        }
        __syncthreads();

        // 3. Phase 1: Q[q] @ K^T for all W_MAX queries reusing s_KV in shared memory!
        {
            const int32_t k0    = warp * 8;
            const int32_t d0    = qp * 64;
            const int32_t half  = qp >> 1;
            const uint2 * k_ptr = reinterpret_cast<const uint2 *>(&s_KV[k0 + r][d0]);
#pragma unroll 1
            for (int32_t q = 0; q < W_MAX; ++q) {
                const uint32_t qbit  = 1u << q;
                const uint2 *  q_ptr = reinterpret_cast<const uint2 *>(&s_Q[q][r][d0]);
                float          acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
                for (int32_t m = 0; m < 16; ++m) {
                    const uint2 a = q_ptr[m];
                    const uint2 b = k_ptr[m];
                    mma884(acc, a.x, a.y, b.x, b.y);
                }
#pragma unroll
                for (int32_t i = 0; i < 8; ++i) {
                    acc[i] *= s_ksc[k0 + c_col(lane, i)][half];
                }
#pragma unroll
                for (int32_t i = 0; i < 8; ++i) {
                    acc[i] += __shfl_xor_sync(0xffffffffu, acc[i], 4);
                    acc[i] += __shfl_xor_sync(0xffffffffu, acc[i], 8);
                }
                if (qp == 0) {
#pragma unroll
                    for (int32_t i = 0; i < 8; ++i) {
                        const int32_t h      = c_row(lane, i);
                        const int32_t k      = k0 + c_col(lane, i);
                        const bool    active = (s_kidx[k] >= 0) && ((s_kmask[k] & qbit) != 0u);
                        s_S[q][h][k]         = active ? (acc[i] * kSoftmaxScale) : -INFINITY;
                    }
                }
            }
        }
        __syncthreads();

        // 4. Phase 2: Local softmax + online LSE merge into part_m/part_l across all W_MAX queries.
        {
#pragma unroll 1
            for (int32_t q = 0; q < W_MAX; ++q) {
                for (int32_t it = 0; it < 2; ++it) {
                    const int32_t h   = warp * 2 + it;
                    const float   val = s_S[q][h][lane];
                    const float   m   = warp_max(val);
                    const float   p   = (m > -1e29f && val > -1e29f) ? expf(val - m) : 0.0f;
                    const float   l   = warp_sum(p);
                    s_P[q][h][lane]   = __float2half_rn(p);
                    if (lane == 0) {
                        const int64_t ml_idx = (static_cast<int64_t>(row0 + q) * n_splits + sp) * H + h;
                        if (first_tile) {
                            part_m[ml_idx] = m;
                            part_l[ml_idx] = l;
                            s_aold[q][h]   = 0.0f;
                            s_anew[q][h]   = 1.0f;
                        } else {
                            const float m_old = part_m[ml_idx];
                            const float l_old = part_l[ml_idx];
                            if (l <= 0.0f) {
                                s_aold[q][h] = 1.0f;
                                s_anew[q][h] = 0.0f;
                            } else if (l_old <= 0.0f) {
                                part_m[ml_idx] = m;
                                part_l[ml_idx] = l;
                                s_aold[q][h]   = 0.0f;
                                s_anew[q][h]   = 1.0f;
                            } else {
                                const float m_comb = fmaxf(m_old, m);
                                const float a_old  = expf(m_old - m_comb);
                                const float a_new  = expf(m - m_comb);
                                part_m[ml_idx]     = m_comb;
                                part_l[ml_idx]     = fmaf(a_old, l_old, a_new * l);
                                s_aold[q][h]       = a_old;
                                s_anew[q][h]       = a_new;
                            }
                        }
                    }
                }
            }
        }
        __syncthreads();

        // 5. Phase 3: Reuse s_KV[32][256] to load 32 FP8 V rows ONCE via __ldcs!
        {
            const int32_t k_row = tid >> 2;
            const int32_t seg   = tid & 3;
            const int32_t d0    = seg * 64;
            const int32_t idx   = s_kidx[k_row];
            if (idx >= 0) {
                const uint8_t * row =
                    HOST_KV
                        ? ((idx < kv_cache_rows)
                               ? (kv_cache_base + static_cast<int64_t>(idx) * fp8_kv_row_bytes)
                               : (kv_overflow_buf + static_cast<int64_t>(idx - kv_cache_rows) * fp8_kv_row_bytes))
                        : (kv_cache_seq + static_cast<int64_t>(idx) * fp8_kv_row_bytes);
                const float      vsc   = reinterpret_cast<const float *>(row + 512)[2 + (seg >> 1)] * 256.0f;
                const uint32_t * src32 = reinterpret_cast<const uint32_t *>(row + attn_head_dim + d0);
                __half2 *        dst2  = reinterpret_cast<__half2 *>(&s_KV[k_row][d0]);
#pragma unroll
                for (int32_t j = 0; j < 16; ++j) {
                    const uint32_t w   = src32[j];
                    const uint32_t h01 = e4m3_h2(w, 0u, 0x1404u);
                    const uint32_t h23 = e4m3_h2(w, 0u, 0x3424u);
                    const __half2  v01 = *reinterpret_cast<const __half2 *>(&h01);
                    const __half2  v23 = *reinterpret_cast<const __half2 *>(&h23);
                    dst2[j * 2 + 0]    = __floats2half2_rn(__low2float(v01) * vsc, __high2float(v01) * vsc);
                    dst2[j * 2 + 1]    = __floats2half2_rn(__low2float(v23) * vsc, __high2float(v23) * vsc);
                }
            } else {
                uint32_t * dst32 = reinterpret_cast<uint32_t *>(&s_KV[k_row][d0]);
#pragma unroll
                for (int32_t j = 0; j < 32; ++j) dst32[j] = 0u;
            }
        }
        __syncthreads();

        // 6. Phase 4: P[q] @ V -> part_o for all W_MAX queries reusing s_KV in shared memory!
        {
            const int32_t qp_global = warp * 4 + qp;
#pragma unroll 1
            for (int32_t q = 0; q < W_MAX; ++q) {
                float * out_base = part_o + (static_cast<int64_t>(row0 + q) * n_splits + sp) * H * D;
                for (int32_t ct = 0; ct < 2; ++ct) {
                    const int32_t col0   = (qp_global * 2 + ct) * 8;
                    float         acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                    const uint2 * p_ptr  = reinterpret_cast<const uint2 *>(&s_P[q][r][0]);
#pragma unroll
                    for (int32_t k4 = 0; k4 < 8; ++k4) {
                        const uint2    a  = p_ptr[k4];
                        const uint16_t v0 = __half_as_ushort(s_KV[k4 * 4 + 0][col0 + r]);
                        const uint16_t v1 = __half_as_ushort(s_KV[k4 * 4 + 1][col0 + r]);
                        const uint16_t v2 = __half_as_ushort(s_KV[k4 * 4 + 2][col0 + r]);
                        const uint16_t v3 = __half_as_ushort(s_KV[k4 * 4 + 3][col0 + r]);
                        const uint32_t b0 = static_cast<uint32_t>(v0) | (static_cast<uint32_t>(v1) << 16);
                        const uint32_t b1 = static_cast<uint32_t>(v2) | (static_cast<uint32_t>(v3) << 16);
                        mma884(acc, a.x, a.y, b0, b1);
                    }
#pragma unroll
                    for (int32_t i = 0; i < 8; ++i) {
                        const int32_t h   = c_row(lane, i);
                        const int32_t col = col0 + c_col(lane, i);
                        if (first_tile) {
                            out_base[h * D + col] = acc[i];
                        } else {
                            out_base[h * D + col] = fmaf(s_aold[q][h], out_base[h * D + col], s_anew[q][h] * acc[i]);
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
}

void ensure_union_smem_attrs(int32_t dev) {
    static uint32_t configured_mask = 0u;
    const uint32_t  bit             = (dev >= 0 && dev < 31) ? (1u << dev) : 0u;
    if (bit != 0u && (configured_mask & bit) != 0u) return;
    cudaFuncSetAttribute(mqa_union_build_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                         static_cast<int>(kUnionHtBytes));
    cudaFuncSetAttribute(mqa_union_build_kernel, cudaFuncAttributePreferredSharedMemoryCarveout,
                         cudaSharedmemCarveoutMaxShared);
    cudaFuncSetAttribute(mqa_attend_union_fp8_kernel<4, false>, cudaFuncAttributePreferredSharedMemoryCarveout,
                         cudaSharedmemCarveoutMaxShared);
    cudaFuncSetAttribute(mqa_attend_union_fp8_kernel<2, false>, cudaFuncAttributePreferredSharedMemoryCarveout,
                         cudaSharedmemCarveoutMaxShared);
    cudaFuncSetAttribute(mqa_attend_union_fp8_kernel<4, true>, cudaFuncAttributePreferredSharedMemoryCarveout,
                         cudaSharedmemCarveoutMaxShared);
    cudaFuncSetAttribute(mqa_attend_union_fp8_kernel<2, true>, cudaFuncAttributePreferredSharedMemoryCarveout,
                         cudaSharedmemCarveoutMaxShared);
    configured_mask |= bit;
}

// ============================================================================
// Q-Tiled Dense Causal Flash-MQA Prefill (T >= 16, pos_start + T <= 2048).
// Bq = 4 query tokens (32 Q-rows) per CTA, 1 warp/token, Bc = 32 KV tile loaded ONCE into
// s_KV[32][264] (0 bank conflicts), online softmax + O[8, 256] in registers, 1 single launch!
// Smem: 36.3 KiB -> 2 CTAs/SM on SM70, STACK:0 LOCAL:0.
// ============================================================================

template <bool FP8_KV>
__global__ void __launch_bounds__(128, 2)
mqa_prefill_dense_qtiled_kernel(const float * __restrict__ q_f32,
                                int32_t q_stride,
                                const uint8_t * __restrict__ kv_cache_seq,
                                float * __restrict__ attn_ctx,
                                int32_t T, int32_t pos_start) {
    constexpr int32_t BQ        = 4;
    constexpr int32_t BK        = 32;
    constexpr int32_t H         = attn_local_q_heads; // 8
    constexpr int32_t D         = attn_head_dim;      // 256
    constexpr int32_t kStride   = D + 8;              // 264 (16B aligned, 0 bank conflicts)
    constexpr int32_t kPStride  = BK + 8;             // 40  (16B aligned)
    constexpr float   kSoftmaxScale = 0.0625f;        // 256^-0.5

    __shared__ __align__(16) __half s_Q[BQ][H][kStride];  // 16,896 B
    __shared__ __align__(16) __half s_KV[BK][kStride];    // 16,896 B
    __shared__ __align__(16) float  s_ksc[BK][2];         //    256 B
    __shared__ __align__(16) __half s_P[BQ][H][kPStride]; //  2,560 B

    const int32_t t_base = static_cast<int32_t>(blockIdx.x) * BQ;
    const int32_t tid    = static_cast<int32_t>(threadIdx.x); // 0..127
    const int32_t warp   = tid >> 5;                          // 0..3 (1 warp per query token)
    const int32_t lane   = tid & 31;
    const int32_t qp     = (lane >> 2) & 3;
    const int32_t r      = (lane & 3) | ((lane & 16) ? 4 : 0);

    const int32_t tq    = t_base + warp;
    const int32_t q_pos = pos_start + tq;
    const int32_t t_end = min(T - 1, t_base + BQ - 1);
    const int32_t k_max = pos_start + t_end;

    // 1. Load 4 query tokens x 8 heads x 256 dims -> s_Q[4][8][264] FP16 (each warp loads its own token).
    if (tq < T) {
        const float * qt = q_f32 + static_cast<int64_t>(tq) * q_stride;
#pragma unroll
        for (int32_t h = 0; h < H; ++h) {
            const float * qh = qt + h * D;
            __half2 *     dh = reinterpret_cast<__half2 *>(&s_Q[warp][h][0]);
#pragma unroll
            for (int32_t j = 0; j < 4; ++j) {
                const int32_t idx2 = lane + j * 32; // 0..127 -> dims 2*idx2, 2*idx2+1
                dh[idx2] = __floats2half2_rn(qh[idx2 * 2], qh[idx2 * 2 + 1]);
            }
        }
    } else {
#pragma unroll
        for (int32_t h = 0; h < H; ++h) {
            uint32_t * dh = reinterpret_cast<uint32_t *>(&s_Q[warp][h][0]);
#pragma unroll
            for (int32_t j = 0; j < 4; ++j) {
                dh[lane + j * 32] = 0u;
            }
        }
    }

    // Online softmax accumulators in registers (2 Q-heads per lane: h0 for i=0,1,4,5; h1 for i=2,3,6,7).
    float o_acc[8][8];
#pragma unroll
    for (int32_t ct = 0; ct < 8; ++ct) {
#pragma unroll
        for (int32_t i = 0; i < 8; ++i) o_acc[ct][i] = 0.0f;
    }
    float m_run0 = -INFINITY, m_run1 = -INFINITY;
    float l_run0 = 0.0f, l_run1 = 0.0f;

    const int32_t k_row = tid >> 2; // 0..31
    const int32_t seg   = tid & 3;  // 0..3
    const int32_t d0    = seg * 64;

#pragma unroll 1
    for (int32_t k0 = 0; k0 <= k_max; k0 += BK) {
        // 2. Cooperatively stage K[k0..k0+31] -> s_KV[32][264] + s_ksc[32][2] ONCE for all 4 query tokens!
        const int32_t kpos = k0 + k_row;
        if constexpr (FP8_KV) {
            if (kpos <= k_max) {
                const uint8_t * row = kv_cache_seq + static_cast<int64_t>(kpos) * fp8_kv_row_bytes;
                if (seg < 2) {
                    s_ksc[k_row][seg] = reinterpret_cast<const float *>(row + 512)[seg] * 256.0f;
                }
                const uint32_t * src32 = reinterpret_cast<const uint32_t *>(row + d0);
                uint32_t *       dst32 = reinterpret_cast<uint32_t *>(&s_KV[k_row][d0]);
#pragma unroll
                for (int32_t j = 0; j < 16; ++j) {
                    const uint32_t w = src32[j];
                    dst32[j * 2 + 0] = e4m3_h2(w, 0u, 0x1404u);
                    dst32[j * 2 + 1] = e4m3_h2(w, 0u, 0x3424u);
                }
            } else {
                if (seg < 2) s_ksc[k_row][seg] = 0.0f;
                uint32_t * dst32 = reinterpret_cast<uint32_t *>(&s_KV[k_row][d0]);
#pragma unroll
                for (int32_t j = 0; j < 32; ++j) dst32[j] = 0u;
            }
        } else {
            if (seg < 2) s_ksc[k_row][seg] = 1.0f;
            uint32_t * dst32 = reinterpret_cast<uint32_t *>(&s_KV[k_row][d0]);
            if (kpos <= k_max) {
                const uint32_t * src32 = reinterpret_cast<const uint32_t *>(
                    kv_cache_seq + static_cast<int64_t>(kpos) * 1024 + d0 * 2);
#pragma unroll
                for (int32_t j = 0; j < 32; ++j) dst32[j] = src32[j];
            } else {
#pragma unroll
                for (int32_t j = 0; j < 32; ++j) dst32[j] = 0u;
            }
        }
        __syncthreads();

        // 3. Phase 1: Q_warp[8, 256] @ K[32, 256]^T via HMMA.884 (qp owns 8 keys [qp*8..qp*8+7], zero shfl-reduce!).
        float sv[8];
        {
            float acc0[8] = {}, acc1[8] = {};
            const uint2 * q_lo = reinterpret_cast<const uint2 *>(&s_Q[warp][r][0]);
            const uint2 * k_lo = reinterpret_cast<const uint2 *>(&s_KV[qp * 8 + r][0]);
#pragma unroll 8
            for (int32_t m = 0; m < 32; ++m) {
                const uint2 a = q_lo[m];
                const uint2 b = k_lo[m];
                mma884(acc0, a.x, a.y, b.x, b.y);
            }
            const uint2 * q_hi = reinterpret_cast<const uint2 *>(&s_Q[warp][r][128]);
            const uint2 * k_hi = reinterpret_cast<const uint2 *>(&s_KV[qp * 8 + r][128]);
#pragma unroll 8
            for (int32_t m = 0; m < 32; ++m) {
                const uint2 a = q_hi[m];
                const uint2 b = k_hi[m];
                mma884(acc1, a.x, a.y, b.x, b.y);
            }
#pragma unroll
            for (int32_t i = 0; i < 8; ++i) {
                const int32_t col = qp * 8 + c_col(lane, i);
                const int32_t kp  = k0 + col;
                sv[i] = (tq < T && kp <= q_pos)
                            ? ((acc0[i] * s_ksc[col][0] + acc1[i] * s_ksc[col][1]) * kSoftmaxScale)
                            : -INFINITY;
            }
        }

        // 4. Online softmax directly in registers across the 8 lanes sharing rows (h0, h1).
        float m0 = fmaxf(fmaxf(sv[0], sv[1]), fmaxf(sv[4], sv[5]));
        float m1 = fmaxf(fmaxf(sv[2], sv[3]), fmaxf(sv[6], sv[7]));
        m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 2));
        m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 4));
        m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 8));
        m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 2));
        m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 4));
        m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 8));

        const float m_new0 = fmaxf(m_run0, m0);
        const float m_new1 = fmaxf(m_run1, m1);
        const float alpha0 = (m_run0 > -1e29f && m_new0 > -1e29f) ? expf(m_run0 - m_new0) : 0.0f;
        const float alpha1 = (m_run1 > -1e29f && m_new1 > -1e29f) ? expf(m_run1 - m_new1) : 0.0f;

        float l0 = 0.0f, l1 = 0.0f;
#pragma unroll
        for (int32_t i = 0; i < 8; ++i) {
            const bool  is_h1 = ((i & 2) != 0);
            const float mn    = is_h1 ? m_new1 : m_new0;
            const float pv    = (mn > -1e29f && sv[i] > -1e29f) ? expf(sv[i] - mn) : 0.0f;
            if (is_h1) l1 += pv; else l0 += pv;
            const int32_t h   = c_row(lane, i);
            const int32_t col = qp * 8 + c_col(lane, i);
            s_P[warp][h][col] = __float2half_rn(pv);
        }
        l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
        l0 += __shfl_xor_sync(0xffffffffu, l0, 4);
        l0 += __shfl_xor_sync(0xffffffffu, l0, 8);
        l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
        l1 += __shfl_xor_sync(0xffffffffu, l1, 4);
        l1 += __shfl_xor_sync(0xffffffffu, l1, 8);

        l_run0 = fmaf(alpha0, l_run0, l0);
        l_run1 = fmaf(alpha1, l_run1, l1);
        m_run0 = m_new0;
        m_run1 = m_new1;

#pragma unroll
        for (int32_t ct = 0; ct < 8; ++ct) {
            o_acc[ct][0] *= alpha0; o_acc[ct][1] *= alpha0;
            o_acc[ct][4] *= alpha0; o_acc[ct][5] *= alpha0;
            o_acc[ct][2] *= alpha1; o_acc[ct][3] *= alpha1;
            o_acc[ct][6] *= alpha1; o_acc[ct][7] *= alpha1;
        }
        __syncthreads();

        // 5. Cooperatively stage V[k0..k0+31] -> s_KV[32][264] ONCE for all 4 query tokens!
        if constexpr (FP8_KV) {
            if (kpos <= k_max) {
                const uint8_t *  row   = kv_cache_seq + static_cast<int64_t>(kpos) * fp8_kv_row_bytes;
                const float      vsc   = reinterpret_cast<const float *>(row + 512)[2 + (seg >> 1)] * 256.0f;
                const uint32_t * src32 = reinterpret_cast<const uint32_t *>(row + D + d0);
                __half2 *        dst2  = reinterpret_cast<__half2 *>(&s_KV[k_row][d0]);
#pragma unroll
                for (int32_t j = 0; j < 16; ++j) {
                    const uint32_t w   = src32[j];
                    const uint32_t h01 = e4m3_h2(w, 0u, 0x1404u);
                    const uint32_t h23 = e4m3_h2(w, 0u, 0x3424u);
                    const __half2  v01 = *reinterpret_cast<const __half2 *>(&h01);
                    const __half2  v23 = *reinterpret_cast<const __half2 *>(&h23);
                    dst2[j * 2 + 0] = __floats2half2_rn(__low2float(v01) * vsc, __high2float(v01) * vsc);
                    dst2[j * 2 + 1] = __floats2half2_rn(__low2float(v23) * vsc, __high2float(v23) * vsc);
                }
            } else {
                uint32_t * dst32 = reinterpret_cast<uint32_t *>(&s_KV[k_row][d0]);
#pragma unroll
                for (int32_t j = 0; j < 32; ++j) dst32[j] = 0u;
            }
        } else {
            uint32_t * dst32 = reinterpret_cast<uint32_t *>(&s_KV[k_row][d0]);
            if (kpos <= k_max) {
                const uint32_t * src32 = reinterpret_cast<const uint32_t *>(
                    kv_cache_seq + static_cast<int64_t>(kpos) * 1024 + D * 2 + d0 * 2);
#pragma unroll
                for (int32_t j = 0; j < 32; ++j) dst32[j] = src32[j];
            } else {
#pragma unroll
                for (int32_t j = 0; j < 32; ++j) dst32[j] = 0u;
            }
        }
        __syncthreads();

        // 6. Phase 2: O_acc += P[8, 32] @ V[32, 256] (qp owns 64 cols = 8 column-tiles of 8).
        {
            const uint2 * p_ptr = reinterpret_cast<const uint2 *>(&s_P[warp][r][0]);
#pragma unroll
            for (int32_t k4 = 0; k4 < 8; ++k4) {
                const uint2 a = p_ptr[k4];
#pragma unroll
                for (int32_t ct = 0; ct < 8; ++ct) {
                    const int32_t  col0 = (qp * 8 + ct) * 8;
                    const uint16_t v0   = __half_as_ushort(s_KV[k4 * 4 + 0][col0 + r]);
                    const uint16_t v1   = __half_as_ushort(s_KV[k4 * 4 + 1][col0 + r]);
                    const uint16_t v2   = __half_as_ushort(s_KV[k4 * 4 + 2][col0 + r]);
                    const uint16_t v3   = __half_as_ushort(s_KV[k4 * 4 + 3][col0 + r]);
                    const uint32_t b0   = static_cast<uint32_t>(v0) | (static_cast<uint32_t>(v1) << 16);
                    const uint32_t b1   = static_cast<uint32_t>(v2) | (static_cast<uint32_t>(v3) << 16);
                    mma884(o_acc[ct], a.x, a.y, b0, b1);
                }
            }
        }
        __syncthreads();
    }

    // 7. Epilogue: normalize by l_run and write attn_ctx[tq, 8, 256] directly!
    if (tq < T) {
        const float inv0 = (l_run0 > 0.0f) ? (1.0f / l_run0) : 0.0f;
        const float inv1 = (l_run1 > 0.0f) ? (1.0f / l_run1) : 0.0f;
        float * out_base = attn_ctx + static_cast<int64_t>(tq) * attn_local_q_dim;
#pragma unroll
        for (int32_t ct = 0; ct < 8; ++ct) {
            const int32_t col0 = (qp * 8 + ct) * 8;
#pragma unroll
            for (int32_t i = 0; i < 8; ++i) {
                const int32_t h   = c_row(lane, i);
                const int32_t col = col0 + c_col(lane, i);
                const float   inv = ((i & 2) != 0) ? inv1 : inv0;
                out_base[h * D + col] = o_acc[ct][i] * inv;
            }
        }
    }
}

// ============================================================================
// Single-Grid Online-Softmax Sparse TopK=2048 Flash-MQA Prefill (T >= 16).
// 1 CTA per query token t (grid = T), 4 warps (128 threads), 23 KiB smem -> 4 CTAs/SM.
// Streams <= 64 TopK tiles of 32 keys into s_KV[32][264] with ZERO part_o / ZERO mqa_merge!
// ============================================================================

template <bool FP8_KV, bool HOST_KV = false>
__global__ void __launch_bounds__(128, 3)
mqa_prefill_sparse_online_kernel(const float * __restrict__ q_f32,
                                 int32_t q_stride,
                                 const uint8_t * __restrict__ kv_cache_seq,
                                 const int32_t * __restrict__ topk_idx,
                                 float * __restrict__ attn_ctx,
                                 int32_t pos_start,
                                 const uint8_t * __restrict__ kv_overflow_buf = nullptr,
                                 int32_t kv_cache_rows = 0) {
    constexpr int32_t BK        = 32;
    constexpr int32_t H         = attn_local_q_heads; // 8
    constexpr int32_t D         = attn_head_dim;      // 256
    constexpr int32_t kKvStride = D + 8;              // 264 (0 bank conflicts)
    constexpr float   kSoftmaxScale = 0.0625f;        // 256^-0.5

    __shared__ __align__(16) __half  s_Q[H][kKvStride];  //  4,224 B
    __shared__ __align__(16) __half  s_KV[BK][kKvStride];// 16,896 B
    __shared__ __align__(16) float   s_ksc[BK][2];       //    256 B
    __shared__ __align__(16) int32_t s_kidx[BK];         //    128 B
    __shared__ __align__(16) float   s_S[H][BK];         //  1,024 B
    __shared__ __align__(16) __half  s_P[H][BK];         //    512 B
    __shared__ float s_m[H];
    __shared__ float s_l[H];
    __shared__ float s_alpha[H];

    const int32_t t    = static_cast<int32_t>(blockIdx.x);
    const int32_t tid  = static_cast<int32_t>(threadIdx.x); // 0..127
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t qp   = (lane >> 2) & 3;
    const int32_t r    = (lane & 3) | ((lane & 16) ? 4 : 0);

    // 1. Load Q[8, 256] -> s_Q[8][264] FP16 and init online softmax state.
    const float * qt = q_f32 + static_cast<int64_t>(t) * q_stride;
    for (int32_t i = tid; i < H * D; i += 128) {
        s_Q[i >> 8][i & 255] = __float2half_rn(qt[i]);
    }
    if (tid < H) {
        s_m[tid] = -INFINITY;
        s_l[tid] = 0.0f;
    }
    __syncthreads();

    float o_acc[2][8] = {};
    const int32_t causal_len = pos_start + t + 1;
    const int32_t max_k      = (causal_len < index_topk) ? causal_len : index_topk;
    const int32_t n_splits   = (max_k + BK - 1) / BK;
    const int32_t * tk_row   = topk_idx + static_cast<int64_t>(t) * index_topk;

    const int32_t k_row     = tid >> 2;
    const int32_t seg       = tid & 3;
    const int32_t d0_load   = seg * 64;
    const int32_t qp_global = warp * 4 + qp; // 0..15

#pragma unroll 1
    for (int32_t sp = 0; sp < n_splits; ++sp) {
        if (tid < BK) {
            s_kidx[tid] = tk_row[sp * BK + tid];
        }
        __syncthreads();

        // 2. Stage K[32, 256] -> s_KV[32][264].
        {
            const int32_t idx = s_kidx[k_row];
            if constexpr (FP8_KV) {
                if (idx >= 0) {
                    const uint8_t * row = (HOST_KV && idx >= kv_cache_rows)
                                              ? (kv_overflow_buf +
                                                 static_cast<int64_t>(idx - kv_cache_rows) * fp8_kv_row_bytes)
                                              : (kv_cache_seq + static_cast<int64_t>(idx) * fp8_kv_row_bytes);
                    if (seg < 2) {
                        s_ksc[k_row][seg] = reinterpret_cast<const float *>(row + 512)[seg] * 256.0f;
                    }
                    const uint32_t * src32 = reinterpret_cast<const uint32_t *>(row + d0_load);
                    uint32_t *       dst32 = reinterpret_cast<uint32_t *>(&s_KV[k_row][d0_load]);
#pragma unroll
                    for (int32_t j = 0; j < 16; ++j) {
                        const uint32_t w = src32[j];
                        dst32[j * 2 + 0] = e4m3_h2(w, 0u, 0x1404u);
                        dst32[j * 2 + 1] = e4m3_h2(w, 0u, 0x3424u);
                    }
                } else {
                    if (seg < 2) s_ksc[k_row][seg] = 0.0f;
                    uint32_t * dst32 = reinterpret_cast<uint32_t *>(&s_KV[k_row][d0_load]);
#pragma unroll
                    for (int32_t j = 0; j < 32; ++j) dst32[j] = 0u;
                }
            } else {
                if (seg < 2) s_ksc[k_row][seg] = 1.0f;
                uint32_t * dst32 = reinterpret_cast<uint32_t *>(&s_KV[k_row][d0_load]);
                if (idx >= 0) {
                    const uint32_t * src32 = reinterpret_cast<const uint32_t *>(
                        kv_cache_seq + static_cast<int64_t>(idx) * 1024 + d0_load * 2);
#pragma unroll
                    for (int32_t j = 0; j < 32; ++j) dst32[j] = src32[j];
                } else {
#pragma unroll
                    for (int32_t j = 0; j < 32; ++j) dst32[j] = 0u;
                }
            }
        }
        __syncthreads();

        // 3. Phase 1: Q[8, 256] @ K[32, 256]^T -> s_S[8][32].
        {
            const int32_t k0   = warp * 8;
            const int32_t d0   = qp * 64;
            const int32_t half = qp >> 1;
            float acc[8] = {};
            const uint2 * q_ptr = reinterpret_cast<const uint2 *>(&s_Q[r][d0]);
            const uint2 * k_ptr = reinterpret_cast<const uint2 *>(&s_KV[k0 + r][d0]);
#pragma unroll
            for (int32_t m = 0; m < 16; ++m) {
                const uint2 a = q_ptr[m];
                const uint2 b = k_ptr[m];
                mma884(acc, a.x, a.y, b.x, b.y);
            }
#pragma unroll
            for (int32_t i = 0; i < 8; ++i) {
                acc[i] *= s_ksc[k0 + c_col(lane, i)][half];
            }
#pragma unroll
            for (int32_t i = 0; i < 8; ++i) {
                acc[i] += __shfl_xor_sync(0xffffffffu, acc[i], 4);
                acc[i] += __shfl_xor_sync(0xffffffffu, acc[i], 8);
            }
            if (qp == 0) {
#pragma unroll
                for (int32_t i = 0; i < 8; ++i) {
                    const int32_t h = c_row(lane, i);
                    const int32_t k = k0 + c_col(lane, i);
                    s_S[h][k] = (s_kidx[k] >= 0) ? (acc[i] * kSoftmaxScale) : -INFINITY;
                }
            }
        }
        __syncthreads();

        // 4. Online softmax update (2 heads/warp) -> s_P[8][32], s_alpha[8], s_m[8], s_l[8].
        for (int32_t it = 0; it < 2; ++it) {
            const int32_t h      = warp * 2 + it;
            const float   val    = s_S[h][lane];
            const float   m_tile = warp_max(val);
            const float   m_old  = s_m[h];
            const float   m_new  = fmaxf(m_old, m_tile);
            const float   alpha  = (m_old > -1e29f && m_new > -1e29f) ? expf(m_old - m_new) : 0.0f;
            const float   p      = (m_new > -1e29f && val > -1e29f) ? expf(val - m_new) : 0.0f;
            const float   l_tile = warp_sum(p);
            s_P[h][lane] = __float2half_rn(p);
            if (lane == 0) {
                s_alpha[h] = alpha;
                s_m[h]     = m_new;
                s_l[h]     = fmaf(alpha, s_l[h], l_tile);
            }
        }
        __syncthreads();

        // 5. Stage V[32, 256] -> s_KV[32][264].
        {
            const int32_t idx = s_kidx[k_row];
            if constexpr (FP8_KV) {
                if (idx >= 0) {
                    const uint8_t *  row   = (HOST_KV && idx >= kv_cache_rows)
                                                 ? (kv_overflow_buf +
                                                    static_cast<int64_t>(idx - kv_cache_rows) * fp8_kv_row_bytes)
                                                 : (kv_cache_seq + static_cast<int64_t>(idx) * fp8_kv_row_bytes);
                    const float      vsc   = reinterpret_cast<const float *>(row + 512)[2 + (seg >> 1)] * 256.0f;
                    const uint32_t * src32 = reinterpret_cast<const uint32_t *>(row + D + d0_load);
                    __half2 *        dst2  = reinterpret_cast<__half2 *>(&s_KV[k_row][d0_load]);
#pragma unroll
                    for (int32_t j = 0; j < 16; ++j) {
                        const uint32_t w   = src32[j];
                        const uint32_t h01 = e4m3_h2(w, 0u, 0x1404u);
                        const uint32_t h23 = e4m3_h2(w, 0u, 0x3424u);
                        const __half2  v01 = *reinterpret_cast<const __half2 *>(&h01);
                        const __half2  v23 = *reinterpret_cast<const __half2 *>(&h23);
                        dst2[j * 2 + 0] = __floats2half2_rn(__low2float(v01) * vsc, __high2float(v01) * vsc);
                        dst2[j * 2 + 1] = __floats2half2_rn(__low2float(v23) * vsc, __high2float(v23) * vsc);
                    }
                } else {
                    uint32_t * dst32 = reinterpret_cast<uint32_t *>(&s_KV[k_row][d0_load]);
#pragma unroll
                    for (int32_t j = 0; j < 32; ++j) dst32[j] = 0u;
                }
            } else {
                uint32_t * dst32 = reinterpret_cast<uint32_t *>(&s_KV[k_row][d0_load]);
                if (idx >= 0) {
                    const uint32_t * src32 = reinterpret_cast<const uint32_t *>(
                        kv_cache_seq + static_cast<int64_t>(idx) * 1024 + D * 2 + d0_load * 2);
#pragma unroll
                    for (int32_t j = 0; j < 32; ++j) dst32[j] = src32[j];
                } else {
#pragma unroll
                    for (int32_t j = 0; j < 32; ++j) dst32[j] = 0u;
                }
            }
        }
        __syncthreads();

        // 6. Phase 4: Rescale O by s_alpha + accumulate P[8, 32] @ V[32, 256].
        const int32_t h0     = ((lane & 16) ? 4 : 0) | (lane & 1);
        const float   alpha0 = s_alpha[h0];
        const float   alpha1 = s_alpha[h0 | 2];
        const uint2 * p_ptr  = reinterpret_cast<const uint2 *>(&s_P[r][0]);
#pragma unroll
        for (int32_t ct = 0; ct < 2; ++ct) {
            o_acc[ct][0] *= alpha0; o_acc[ct][1] *= alpha0;
            o_acc[ct][4] *= alpha0; o_acc[ct][5] *= alpha0;
            o_acc[ct][2] *= alpha1; o_acc[ct][3] *= alpha1;
            o_acc[ct][6] *= alpha1; o_acc[ct][7] *= alpha1;
            const int32_t col0 = (qp_global * 2 + ct) * 8;
#pragma unroll
            for (int32_t k4 = 0; k4 < 8; ++k4) {
                const uint2    a  = p_ptr[k4];
                const uint16_t v0 = __half_as_ushort(s_KV[k4 * 4 + 0][col0 + r]);
                const uint16_t v1 = __half_as_ushort(s_KV[k4 * 4 + 1][col0 + r]);
                const uint16_t v2 = __half_as_ushort(s_KV[k4 * 4 + 2][col0 + r]);
                const uint16_t v3 = __half_as_ushort(s_KV[k4 * 4 + 3][col0 + r]);
                const uint32_t b0 = static_cast<uint32_t>(v0) | (static_cast<uint32_t>(v1) << 16);
                const uint32_t b1 = static_cast<uint32_t>(v2) | (static_cast<uint32_t>(v3) << 16);
                mma884(o_acc[ct], a.x, a.y, b0, b1);
            }
        }
        __syncthreads();
    }

    // 7. Epilogue: write normalized O directly to attn_ctx[t, 8, 256].
    const int32_t h0   = ((lane & 16) ? 4 : 0) | (lane & 1);
    const float   inv0 = (s_l[h0] > 0.0f) ? (1.0f / s_l[h0]) : 0.0f;
    const float   inv1 = (s_l[h0 | 2] > 0.0f) ? (1.0f / s_l[h0 | 2]) : 0.0f;
    float * out_base   = attn_ctx + static_cast<int64_t>(t) * attn_local_q_dim;
#pragma unroll
    for (int32_t ct = 0; ct < 2; ++ct) {
        const int32_t col0 = (qp_global * 2 + ct) * 8;
#pragma unroll
        for (int32_t i = 0; i < 8; ++i) {
            const int32_t h   = c_row(lane, i);
            const int32_t col = col0 + c_col(lane, i);
            const float   inv = ((i & 2) != 0) ? inv1 : inv0;
            out_base[h * D + col] = o_acc[ct][i] * inv;
        }
    }
}

} // namespace

bool host_kv_alloc_pinned(size_t bytes, void ** out_host_ptr, std::string & err) {
    if (!out_host_ptr || bytes == 0) {
        err = "host_kv_alloc_pinned: invalid args";
        return false;
    }
    *out_host_ptr = nullptr;
    if (!check_cu(cudaHostAlloc(out_host_ptr, bytes, cudaHostAllocPortable | cudaHostAllocMapped),
                  "cudaHostAlloc(host_kv)", err)) {
        return false;
    }
    return true;
}

void host_kv_free_pinned(void * host_ptr) {
    if (host_ptr != nullptr) {
        (void) cudaFreeHost(host_ptr);
    }
}

bool host_kv_device_ptr(int32_t dev, void * host_ptr, uint8_t ** out_dev_ptr, std::string & err) {
    if (dev < 0 || !host_ptr || !out_dev_ptr) {
        err = "host_kv_device_ptr: invalid args";
        return false;
    }
    if (!check_cu(cudaSetDevice(dev), "cudaSetDevice", err)) return false;
    void * dp = nullptr;
    if (!check_cu(cudaHostGetDevicePointer(&dp, host_ptr, 0), "cudaHostGetDevicePointer(host_kv)", err)) {
        return false;
    }
    *out_dev_ptr = static_cast<uint8_t *>(dp);
    return true;
}

bool sparse_mqa_cache::init(int32_t device, int32_t n_seqs, int32_t max_len, bool use_fp8_kv, std::string & err) {
    release();
    if (n_seqs <= 0 || max_len <= 0) {
        err = "sparse_mqa_cache: invalid dims";
        return false;
    }
    if (!check_cu(cudaSetDevice(device), "cudaSetDevice", err)) return false;
    fp8_kv         = use_fp8_kv;
    kv_host        = false;
    is_host_writer = false;
    kv_row_bytes   = use_fp8_kv ? fp8_kv_row_bytes : 1024;
    const size_t kv_b  = static_cast<size_t>(n_seqs) * static_cast<size_t>(max_len) * static_cast<size_t>(kv_row_bytes);
    const size_t idx_b = static_cast<size_t>(n_seqs) * static_cast<size_t>(max_len) * fp8_idx_row_bytes;
    if (!check_cu(cudaMalloc(&kv_buf, kv_b), "cudaMalloc(kv)", err)) return false;
    if (!check_cu(cudaMalloc(&idx_buf, idx_b), "cudaMalloc(idx)", err)) {
        (void) cudaFree(kv_buf);
        kv_buf = nullptr;
        return false;
    }
    dev         = device;
    max_seqs    = n_seqs;
    max_seq_len = max_len;
    if (!check_cu(cudaMemset(kv_buf, 0, kv_b), "cudaMemset(kv)", err) ||
        !check_cu(cudaMemset(idx_buf, 0, idx_b), "cudaMemset(idx)", err)) {
        release();
        return false;
    }
    return true;
}

bool sparse_mqa_cache::init_host_kv(int32_t device, int32_t n_seqs, int32_t max_len, int32_t num_sets,
                                    void * shared_host_kv, bool writer, std::string & err) {
    release();
    if (n_seqs <= 0 || n_seqs > 15 || max_len <= 0 || num_sets < 64 || !shared_host_kv) {
        err = "sparse_mqa_cache::init_host_kv: invalid args (require n_seqs in 1..15, num_sets >= 64)";
        return false;
    }
    if (!check_cu(cudaSetDevice(device), "cudaSetDevice", err)) return false;
    uint8_t * h_dev = nullptr;
    if (!host_kv_device_ptr(device, shared_host_kv, &h_dev, err)) return false;

    dev            = device;
    max_seqs       = n_seqs;
    max_seq_len    = max_len;
    fp8_kv         = true;
    kv_host        = true;
    is_host_writer = writer;
    kv_row_bytes   = fp8_kv_row_bytes;
    host_kv_host   = static_cast<uint8_t *>(shared_host_kv);
    host_kv_dev    = h_dev;
    cache_num_sets = num_sets;
    cache_rows     = num_sets * kv_cache_ways;

    const size_t hot_kv_b = static_cast<size_t>(cache_rows) * static_cast<size_t>(fp8_kv_row_bytes);
    const size_t idx_b    = static_cast<size_t>(n_seqs) * static_cast<size_t>(max_len) * fp8_idx_row_bytes;
    const size_t tags_b   = static_cast<size_t>(cache_rows) * sizeof(uint64_t);
    const size_t pin_b    = static_cast<size_t>(cache_rows) * sizeof(uint32_t);
    const size_t meta_b   = 16ULL * sizeof(uint32_t);
    const size_t stats_b  = 4ULL * sizeof(uint64_t);

    uint32_t init_meta[16];
    init_meta[0] = 1u; // gen starts at 1
    for (int32_t i = 1; i < 16; ++i) init_meta[i] = 1u; // slot epochs start at 1

    if (!check_cu(cudaMalloc(&kv_buf, hot_kv_b), "cudaMalloc(hot_kv)", err) ||
        !check_cu(cudaMalloc(&idx_buf, idx_b), "cudaMalloc(idx)", err) ||
        !check_cu(cudaMalloc(&cache_tags, tags_b), "cudaMalloc(cache_tags)", err) ||
        !check_cu(cudaMalloc(&cache_pin_gen, pin_b), "cudaMalloc(cache_pin_gen)", err) ||
        !check_cu(cudaMalloc(&cache_meta, meta_b), "cudaMalloc(cache_meta)", err) ||
        !check_cu(cudaMalloc(&cache_stats, stats_b), "cudaMalloc(cache_stats)", err) ||
        !check_cu(cudaMemset(idx_buf, 0, idx_b), "cudaMemset(idx)", err) ||
        !check_cu(cudaMemset(cache_tags, 0, tags_b), "cudaMemset(cache_tags)", err) ||
        !check_cu(cudaMemset(cache_pin_gen, 0, pin_b), "cudaMemset(cache_pin_gen)", err) ||
        !check_cu(cudaMemcpy(cache_meta, init_meta, meta_b, cudaMemcpyHostToDevice), "cudaMemcpy(cache_meta)", err) ||
        !check_cu(cudaMemset(cache_stats, 0, stats_b), "cudaMemset(cache_stats)", err)) {
        release();
        return false;
    }
    return true;
}

void sparse_mqa_cache::release() {
    if (dev >= 0) {
        (void) cudaSetDevice(dev);
        if (kv_buf)        (void) cudaFree(kv_buf);
        if (idx_buf)       (void) cudaFree(idx_buf);
        if (cache_tags)    (void) cudaFree(cache_tags);
        if (cache_pin_gen) (void) cudaFree(cache_pin_gen);
        if (cache_meta)    (void) cudaFree(cache_meta);
        if (cache_stats)   (void) cudaFree(cache_stats);
    }
    kv_buf = idx_buf = host_kv_host = host_kv_dev = nullptr;
    cache_tags = nullptr;
    cache_pin_gen = cache_meta = nullptr;
    cache_stats = nullptr;
    dev = -1;
    max_seqs = max_seq_len = cache_num_sets = cache_rows = 0;
    kv_host = is_host_writer = false;
}

bool sparse_mqa_cache::reset_slot_cache(int32_t slot, void * stream, std::string & err) {
    if (!kv_host) return true;
    if (slot < 0 || slot >= max_seqs || dev < 0 || !cache_meta) {
        err = "sparse_mqa_cache::reset_slot_cache: invalid args";
        return false;
    }
    if (!check_cu(cudaSetDevice(dev), "cudaSetDevice", err)) return false;
    kv_cache_reset_slot_kernel<<<1, 32, 0, static_cast<cudaStream_t>(stream)>>>(cache_meta, slot);
    return check_cu(cudaGetLastError(), "kv_cache_reset_slot_kernel", err);
}

bool sparse_mqa_cache::invalidate_slot_from(int32_t slot, int32_t min_pos, void * stream, std::string & err) {
    if (!kv_host) return true;
    if (slot < 0 || slot >= max_seqs || dev < 0 || !cache_tags || !cache_pin_gen || !cache_meta) {
        err = "sparse_mqa_cache::invalidate_slot_from: invalid args";
        return false;
    }
    if (!check_cu(cudaSetDevice(dev), "cudaSetDevice", err)) return false;
    const int32_t ctas = std::min<int32_t>(256, (cache_rows + 255) / 256);
    kv_cache_invalidate_from_kernel<<<static_cast<unsigned int>(ctas), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        cache_tags, cache_pin_gen, cache_meta, cache_rows, slot, min_pos);
    return check_cu(cudaGetLastError(), "kv_cache_invalidate_from_kernel", err);
}

bool sparse_mqa_cache::read_stats(kv_cache_stats & out, std::string & err) const {
    out = kv_cache_stats{};
    if (!kv_host || !cache_stats || dev < 0) return true;
    if (!check_cu(cudaSetDevice(dev), "cudaSetDevice", err)) return false;
    uint64_t raw[4] = {};
    if (!check_cu(cudaMemcpy(raw, cache_stats, sizeof(raw), cudaMemcpyDeviceToHost), "cudaMemcpy(cache_stats)", err)) {
        return false;
    }
    out.lookups   = raw[0];
    out.hits      = raw[1];
    out.misses    = raw[2];
    out.overflows = raw[3];
    return true;
}

bool sparse_mqa_cache::reset_stats(std::string & err) {
    if (!kv_host || !cache_stats || dev < 0) return true;
    if (!check_cu(cudaSetDevice(dev), "cudaSetDevice", err)) return false;
    return check_cu(cudaMemset(cache_stats, 0, 4ULL * sizeof(uint64_t)), "cudaMemset(cache_stats)", err);
}

size_t sparse_mqa_workspace::arena_head_bytes(int32_t max_toks) {
    auto up256 = [](size_t n) -> size_t { return (n + 255ULL) & ~255ULL; };
    const size_t mt = static_cast<size_t>(max_toks);
    size_t off = 0;
    off += up256(mt * attn_local_qkv_dim * sizeof(float));
    off += up256(mt * dim * sizeof(float));
    off += up256(mt * attn_local_q_dim * sizeof(float));
    off += up256(mt * index_q_dim * sizeof(float));
    off += up256(mt * index_q_dim * sizeof(uint8_t));
    off += up256(mt * index_kw_dim * sizeof(float));
    off += up256(mt * index_n_heads * sizeof(float));
    return off;
}

size_t sparse_mqa_workspace::arena_total_bytes(int32_t max_toks, int32_t max_len, size_t tail_off) {
    auto up256 = [](size_t n) -> size_t { return (n + 255ULL) & ~255ULL; };
    const size_t mt = static_cast<size_t>(max_toks);
    const size_t st = static_cast<size_t>((max_toks < score_strip) ? max_toks : score_strip);
    size_t off = tail_off;
    off += up256(st * static_cast<size_t>(max_len) * sizeof(float));
    off += up256(mt * index_topk * sizeof(int32_t));
    off += up256(st * max_splits * attn_local_q_heads * sizeof(float));
    off += up256(st * max_splits * attn_local_q_heads * sizeof(float));
    off += up256(st * max_splits * attn_local_q_heads * attn_head_dim * sizeof(float));
    off += up256(st * topk_max_cands * sizeof(uint32_t));
    off += up256(st * topk_max_cands * sizeof(int32_t));
    return off;
}

size_t sparse_mqa_workspace::host_kv_scratch_bytes(int32_t max_toks) {
    const size_t mt = static_cast<size_t>(std::max<int32_t>(1, max_toks));
    return static_cast<size_t>(kv_overflow_cap) * static_cast<size_t>(fp8_kv_row_bytes) +
           mt * static_cast<size_t>(fp8_kv_row_bytes) +
           static_cast<size_t>(kv_overflow_cap) * sizeof(int32_t) +
           static_cast<size_t>(kv_dedup_cap) * (sizeof(uint64_t) + sizeof(int32_t)) +
           static_cast<size_t>(kv_overflow_cap) * (2ULL * sizeof(uint32_t) + 2ULL * sizeof(int32_t)) +
           8ULL * sizeof(uint32_t);
}

bool sparse_mqa_workspace::init_aliased(int32_t device, int32_t max_toks, int32_t max_len,
                                        uint8_t * arena, size_t arena_cap, size_t tail_off, std::string & err,
                                        bool enable_host_kv_scratch) {
    release();
    if (max_toks <= 0 || max_len <= 0 || !arena) {
        err = "sparse_mqa_workspace::init_aliased: invalid args";
        return false;
    }
    const size_t head_b = arena_head_bytes(max_toks);
    const size_t tot_b  = arena_total_bytes(max_toks, max_len, tail_off);
    if (tail_off < head_b || arena_cap < tot_b) {
        err = "sparse_mqa_workspace::init_aliased: arena too small";
        return false;
    }
    if (!check_cu(cudaSetDevice(device), "cudaSetDevice", err)) return false;
    dev         = device;
    max_tokens  = max_toks;
    max_seq_len = max_len;
    strip_cap   = (max_toks < score_strip) ? max_toks : score_strip;
    owns_bulk   = false;

    auto up256 = [](size_t n) -> size_t { return (n + 255ULL) & ~255ULL; };
    const size_t mt = static_cast<size_t>(max_toks);
    const size_t st = static_cast<size_t>(strip_cap);
    size_t off = 0;
    auto take = [&](auto ** p, size_t elems) {
        using ElemT = std::remove_pointer_t<std::remove_reference_t<decltype(*p)>>;
        *p = reinterpret_cast<ElemT *>(arena + off);
        off += up256(elems * sizeof(ElemT));
    };
    take(&qkv_f32,    mt * attn_local_qkv_dim);
    take(&idx_q_in,   mt * dim);
    take(&attn_ctx,   mt * attn_local_q_dim);
    take(&idx_q_f32,  mt * index_q_dim);
    take(&idx_q_fp8,  mt * index_q_dim);
    take(&idx_kw_raw, mt * index_kw_dim);
    take(&idx_w_eff,  mt * index_n_heads);

    off = tail_off;
    take(&idx_scores,    st * static_cast<size_t>(max_len));
    take(&topk_idx,      mt * index_topk);
    take(&part_m,        st * max_splits * attn_local_q_heads);
    take(&part_l,        st * max_splits * attn_local_q_heads);
    take(&part_o,        st * max_splits * attn_local_q_heads * attn_head_dim);
    take(&topk_cand_key, st * topk_max_cands);
    take(&topk_cand_idx, st * topk_max_cands);

    auto alloc = [&](auto ** p, size_t count) -> bool {
        return check_cu(cudaMalloc(p, count * sizeof(**p)), "cudaMalloc(mqa_ws_small)", err);
    };
    if (!alloc(&qpn_idx_q_fp16, static_cast<size_t>(dim / 32) * qpn::kMaxTokens * 32) ||
        !alloc(&qpn_idx_q_scale, static_cast<size_t>(dim / 32) * qpn::kMaxTokens) ||
        !alloc(&qpn_attn_fp16, static_cast<size_t>(attn_local_q_dim / 32) * qpn::kMaxTokens * 32) ||
        !alloc(&qpn_attn_scale, static_cast<size_t>(attn_local_q_dim / 32) * qpn::kMaxTokens) ||
        !alloc(&topk_hist12, st * topk_hist_bins) ||
        !alloc(&topk_meta, st * 8) ||
        !alloc(&union_idx, static_cast<size_t>(union_max_users) * union_max_keys) ||
        !alloc(&union_mask, static_cast<size_t>(union_max_users) * union_max_keys) ||
        !alloc(&union_cnt, static_cast<size_t>(union_max_users)) ||
        !check_cu(cudaMemset(qpn_idx_q_fp16, 0, static_cast<size_t>(dim / 32) * qpn::kMaxTokens * 32 * sizeof(uint16_t)), "memset", err) ||
        !check_cu(cudaMemset(qpn_idx_q_scale, 0, static_cast<size_t>(dim / 32) * qpn::kMaxTokens * sizeof(float)), "memset", err) ||
        !check_cu(cudaMemset(qpn_attn_fp16, 0, static_cast<size_t>(attn_local_q_dim / 32) * qpn::kMaxTokens * 32 * sizeof(uint16_t)), "memset", err) ||
        !check_cu(cudaMemset(qpn_attn_scale, 0, static_cast<size_t>(attn_local_q_dim / 32) * qpn::kMaxTokens * sizeof(float)), "memset", err) ||
        !check_cu(cudaMemset(topk_hist12, 0, st * topk_hist_bins * sizeof(uint32_t)), "memset(hist12)", err) ||
        !check_cu(cudaMemset(topk_meta, 0, st * 8 * sizeof(uint32_t)), "memset(meta)", err)) {
        release();
        return false;
    }
    if (enable_host_kv_scratch) {
        if (!alloc(&kv_overflow_buf, static_cast<size_t>(kv_overflow_cap) * static_cast<size_t>(fp8_kv_row_bytes)) ||
            !alloc(&kv_prefill_stage, mt * static_cast<size_t>(fp8_kv_row_bytes)) ||
            !alloc(&kv_remap_idx, static_cast<size_t>(kv_overflow_cap)) ||
            !alloc(&kv_dedup_key, static_cast<size_t>(kv_dedup_cap)) ||
            !alloc(&kv_dedup_uid, static_cast<size_t>(kv_dedup_cap)) ||
            !alloc(&kv_uniq_seq_pos, static_cast<size_t>(kv_overflow_cap)) ||
            !alloc(&kv_uniq_phys, static_cast<size_t>(kv_overflow_cap)) ||
            !alloc(&kv_miss_seq_pos, static_cast<size_t>(kv_overflow_cap)) ||
            !alloc(&kv_miss_phys, static_cast<size_t>(kv_overflow_cap)) ||
            !alloc(&kv_step_ctrl, 8ULL) ||
            !check_cu(cudaMemset(kv_dedup_key, 0, static_cast<size_t>(kv_dedup_cap) * sizeof(uint64_t)), "memset(dedup_key)", err) ||
            !check_cu(cudaMemset(kv_step_ctrl, 0, 8ULL * sizeof(uint32_t)), "memset(step_ctrl)", err)) {
            release();
            return false;
        }
        has_host_kv_scratch = true;
    }
    ensure_union_smem_attrs(device);
    return true;
}

bool sparse_mqa_workspace::init(int32_t device, int32_t max_toks, int32_t max_len, std::string & err,
                                bool enable_host_kv_scratch) {
    release();
    if (max_toks <= 0 || max_len <= 0) {
        err = "sparse_mqa_workspace: invalid dims";
        return false;
    }
    if (!check_cu(cudaSetDevice(device), "cudaSetDevice", err)) return false;
    dev         = device;
    max_tokens  = max_toks;
    max_seq_len = max_len;
    strip_cap   = (max_toks < score_strip) ? max_toks : score_strip;
    owns_bulk   = true;

    auto alloc = [&](auto ** p, size_t count) -> bool {
        return check_cu(cudaMalloc(p, count * sizeof(**p)), "cudaMalloc(mqa_ws)", err);
    };
    const size_t mt = static_cast<size_t>(max_toks);
    const size_t st = static_cast<size_t>(strip_cap);
    if (!alloc(&idx_q_in, mt * dim) ||
        !alloc(&idx_q_f32, mt * index_q_dim) ||
        !alloc(&idx_q_fp8, mt * index_q_dim) ||
        !alloc(&idx_kw_raw, mt * index_kw_dim) ||
        !alloc(&idx_w_eff, mt * index_n_heads) ||
        !alloc(&idx_scores, st * static_cast<size_t>(max_len)) ||
        !alloc(&topk_idx, mt * index_topk) ||
        !alloc(&qkv_f32, mt * attn_local_qkv_dim) ||
        !alloc(&part_m, st * max_splits * attn_local_q_heads) ||
        !alloc(&part_l, st * max_splits * attn_local_q_heads) ||
        !alloc(&part_o, st * max_splits * attn_local_q_heads * attn_head_dim) ||
        !alloc(&attn_ctx, mt * attn_local_q_dim) ||
        !alloc(&qpn_idx_q_fp16, static_cast<size_t>(dim / 32) * qpn::kMaxTokens * 32) ||
        !alloc(&qpn_idx_q_scale, static_cast<size_t>(dim / 32) * qpn::kMaxTokens) ||
        !alloc(&qpn_attn_fp16, static_cast<size_t>(attn_local_q_dim / 32) * qpn::kMaxTokens * 32) ||
        !alloc(&qpn_attn_scale, static_cast<size_t>(attn_local_q_dim / 32) * qpn::kMaxTokens) ||
        !alloc(&topk_hist12, st * topk_hist_bins) ||
        !alloc(&topk_meta, st * 8) ||
        !alloc(&topk_cand_key, st * topk_max_cands) ||
        !alloc(&topk_cand_idx, st * topk_max_cands) ||
        !alloc(&union_idx, static_cast<size_t>(union_max_users) * union_max_keys) ||
        !alloc(&union_mask, static_cast<size_t>(union_max_users) * union_max_keys) ||
        !alloc(&union_cnt, static_cast<size_t>(union_max_users)) ||
        !check_cu(cudaMemset(qpn_idx_q_fp16, 0, static_cast<size_t>(dim / 32) * qpn::kMaxTokens * 32 * sizeof(uint16_t)), "memset", err) ||
        !check_cu(cudaMemset(qpn_idx_q_scale, 0, static_cast<size_t>(dim / 32) * qpn::kMaxTokens * sizeof(float)), "memset", err) ||
        !check_cu(cudaMemset(qpn_attn_fp16, 0, static_cast<size_t>(attn_local_q_dim / 32) * qpn::kMaxTokens * 32 * sizeof(uint16_t)), "memset", err) ||
        !check_cu(cudaMemset(qpn_attn_scale, 0, static_cast<size_t>(attn_local_q_dim / 32) * qpn::kMaxTokens * sizeof(float)), "memset", err) ||
        !check_cu(cudaMemset(topk_hist12, 0, st * topk_hist_bins * sizeof(uint32_t)), "memset(hist12)", err) ||
        !check_cu(cudaMemset(topk_meta, 0, st * 8 * sizeof(uint32_t)), "memset(meta)", err)) {
        release();
        return false;
    }
    if (enable_host_kv_scratch) {
        if (!alloc(&kv_overflow_buf, static_cast<size_t>(kv_overflow_cap) * static_cast<size_t>(fp8_kv_row_bytes)) ||
            !alloc(&kv_prefill_stage, mt * static_cast<size_t>(fp8_kv_row_bytes)) ||
            !alloc(&kv_remap_idx, static_cast<size_t>(kv_overflow_cap)) ||
            !alloc(&kv_dedup_key, static_cast<size_t>(kv_dedup_cap)) ||
            !alloc(&kv_dedup_uid, static_cast<size_t>(kv_dedup_cap)) ||
            !alloc(&kv_uniq_seq_pos, static_cast<size_t>(kv_overflow_cap)) ||
            !alloc(&kv_uniq_phys, static_cast<size_t>(kv_overflow_cap)) ||
            !alloc(&kv_miss_seq_pos, static_cast<size_t>(kv_overflow_cap)) ||
            !alloc(&kv_miss_phys, static_cast<size_t>(kv_overflow_cap)) ||
            !alloc(&kv_step_ctrl, 8ULL) ||
            !check_cu(cudaMemset(kv_dedup_key, 0, static_cast<size_t>(kv_dedup_cap) * sizeof(uint64_t)), "memset(dedup_key)", err) ||
            !check_cu(cudaMemset(kv_step_ctrl, 0, 8ULL * sizeof(uint32_t)), "memset(step_ctrl)", err)) {
            release();
            return false;
        }
        has_host_kv_scratch = true;
    }
    ensure_union_smem_attrs(device);
    return true;
}

void sparse_mqa_workspace::release() {
    if (dev >= 0) {
        (void) cudaSetDevice(dev);
        auto freep = [](auto *& p) { if (p) { (void) cudaFree(p); p = nullptr; } };
        if (owns_bulk) {
            freep(idx_q_in); freep(idx_q_f32); freep(idx_q_fp8); freep(idx_kw_raw);
            freep(idx_w_eff); freep(idx_scores); freep(topk_idx);
            freep(qkv_f32);
            freep(part_m); freep(part_l); freep(part_o); freep(attn_ctx);
            freep(topk_cand_key); freep(topk_cand_idx);
        }
        freep(qpn_idx_q_fp16); freep(qpn_idx_q_scale);
        freep(qpn_attn_fp16); freep(qpn_attn_scale);
        freep(topk_hist12); freep(topk_meta);
        freep(union_idx); freep(union_mask); freep(union_cnt);
        freep(kv_overflow_buf); freep(kv_prefill_stage); freep(kv_remap_idx);
        freep(kv_dedup_key); freep(kv_dedup_uid);
        freep(kv_uniq_seq_pos); freep(kv_uniq_phys);
        freep(kv_miss_seq_pos); freep(kv_miss_phys);
        freep(kv_step_ctrl);
    }
    idx_q_in = idx_q_f32 = idx_kw_raw = idx_w_eff = idx_scores = nullptr;
    idx_q_fp8 = nullptr; topk_idx = nullptr;
    qkv_f32 = part_m = part_l = part_o = attn_ctx = nullptr;
    topk_cand_key = nullptr; topk_cand_idx = nullptr;
    union_idx = nullptr; union_mask = nullptr; union_cnt = nullptr;
    kv_overflow_buf = kv_prefill_stage = nullptr;
    kv_remap_idx = kv_dedup_uid = kv_uniq_phys = kv_miss_phys = nullptr;
    kv_dedup_key = nullptr;
    kv_uniq_seq_pos = kv_miss_seq_pos = kv_step_ctrl = nullptr;
    has_host_kv_scratch = false;
    dev = -1;
    max_tokens = max_seq_len = strip_cap = 0;
    owns_bulk = true;
}

namespace {

void launch_topk2048_dispatch(const sparse_mqa_workspace & ws, const float * scores, int32_t * topk_out,
                              int32_t nt, int32_t p0, int32_t sl, int32_t W0_eff,
                              const int32_t * d_graph_ctrl, cudaStream_t cs) {
    if (d_graph_ctrl != nullptr) {
        idx_topk2048_kernel<<<nt, kSelThreads, 0, cs>>>(
            scores, topk_out, p0, ws.max_seq_len, W0_eff, d_graph_ctrl, kTopkParThresh);
        idx_topk_par_hist_kernel<<<dim3(sparse_mqa_workspace::topk_par_ctas, nt), 256, 0, cs>>>(
            scores, ws.topk_hist12, p0, ws.max_seq_len, W0_eff, d_graph_ctrl);
        idx_topk_par_find_thr_kernel<<<nt, 256, 0, cs>>>(
            ws.topk_hist12, ws.topk_meta, p0, W0_eff, d_graph_ctrl);
        idx_topk_par_emit_kernel<<<dim3(sparse_mqa_workspace::topk_par_ctas, nt), 256, 0, cs>>>(
            scores, ws.topk_meta, topk_out, ws.topk_cand_key, ws.topk_cand_idx,
            p0, ws.max_seq_len, W0_eff, d_graph_ctrl);
        idx_topk_par_refine_kernel<<<nt, kSelThreads, 0, cs>>>(
            scores, ws.topk_meta, ws.topk_cand_key, ws.topk_cand_idx, topk_out,
            p0, ws.max_seq_len, W0_eff, d_graph_ctrl);
        return;
    }
    if (sl > kTopkParThresh) {
        if (p0 + 1 <= kTopkParThresh) {
            idx_topk2048_kernel<<<nt, kSelThreads, 0, cs>>>(
                scores, topk_out, p0, ws.max_seq_len, W0_eff, nullptr, kTopkParThresh);
        }
        idx_topk_par_hist_kernel<<<dim3(sparse_mqa_workspace::topk_par_ctas, nt), 256, 0, cs>>>(
            scores, ws.topk_hist12, p0, ws.max_seq_len, W0_eff, nullptr);
        idx_topk_par_find_thr_kernel<<<nt, 256, 0, cs>>>(
            ws.topk_hist12, ws.topk_meta, p0, W0_eff, nullptr);
        idx_topk_par_emit_kernel<<<dim3(sparse_mqa_workspace::topk_par_ctas, nt), 256, 0, cs>>>(
            scores, ws.topk_meta, topk_out, ws.topk_cand_key, ws.topk_cand_idx,
            p0, ws.max_seq_len, W0_eff, nullptr);
        idx_topk_par_refine_kernel<<<nt, kSelThreads, 0, cs>>>(
            scores, ws.topk_meta, ws.topk_cand_key, ws.topk_cand_idx, topk_out,
            p0, ws.max_seq_len, W0_eff, nullptr);
    } else {
        idx_topk2048_kernel<<<nt, kSelThreads, 0, cs>>>(
            scores, topk_out, p0, ws.max_seq_len, W0_eff, nullptr, 0);
    }
}

} // namespace

bool sparse_mqa_forward_card(int32_t dev, const sparse_mqa_weights_dev & w,
                             const sparse_mqa_cache & cache, const sparse_mqa_workspace & ws,
                             const float * d_x_norm, float * d_out_partial,
                             int32_t T, int32_t seq, int32_t pos_start,
                             void * stream, std::string & err,
                             const int32_t * d_graph_ctrl,
                             const qpn_prepped * x_prepped,
                             int32_t U, int32_t W0, bool kv_only) {
    if (T <= 0 || T > ws.max_tokens || U < 1 || U > 8) {
        err = "sparse_mqa_forward_card: invalid T/U";
        return false;
    }
    const int32_t W0_eff = (U == 1) ? T : ((W0 > 0) ? W0 : (T / U));
    if (U > 1) {
        if (d_graph_ctrl == nullptr || T > qpn::kMaxTokens) {
            err = "sparse_mqa_forward_card: U > 1 requires d_graph_ctrl and T <= 8";
            return false;
        }
    } else if (d_graph_ctrl == nullptr) {
        const int32_t total_len = pos_start + T;
        if (seq < 0 || seq >= cache.max_seqs || pos_start < 0 ||
            total_len > cache.max_seq_len || total_len > ws.max_seq_len) {
            err = "sparse_mqa_forward_card: invalid seq/pos_start";
            return false;
        }
    }
    if (!check_cu(cudaSetDevice(dev), "cudaSetDevice", err)) return false;
    auto cs = static_cast<cudaStream_t>(stream);

    const int64_t idx_seq_stride = static_cast<int64_t>(cache.max_seq_len) * fp8_idx_row_bytes;
    const int64_t kv_seq_stride  = static_cast<int64_t>(cache.max_seq_len) * cache.kv_row_bytes;
    const int32_t total_len      = pos_start + T;
    const bool dense_prefill_window = (d_graph_ctrl == nullptr && U == 1 && T >= 16 && total_len <= index_topk);
    const bool use_qpn              = (T <= qpn::kMaxTokens);

    // 1. DSA Lightning Indexer :
    // Always compute merged idx_wk_weights + write persistent Indexer K cache for future >2K chunks/decode.
    if (!launch_linear_f16(dev, d_x_norm, w.idx_wk_weights, index_kw_dim, dim, T, ws.idx_kw_raw, stream, err,
                           gemm_mode::auto_select, /*accum_out=*/false, x_prepped)) {
        return false;
    }
    idx_k_norm_write_kernel<<<T, 128, 0, cs>>>(
        ws.idx_kw_raw, w.idx_k_norm_weight, w.idx_k_norm_bias,
        cache.idx_buf, idx_seq_stride, seq, pos_start, (U == 2) ? W0_eff : 0, d_graph_ctrl);
    if (!check_cu(cudaGetLastError(), "idx_k_norm_write_kernel", err)) return false;

    const int32_t strip = ws.strip_cap;
    if (!kv_only && !dense_prefill_window) {
        idx_q_layernorm_kernel<<<T, 256, 0, cs>>>(
            d_x_norm, w.idx_q_input_weight, w.idx_q_input_bias, use_qpn ? nullptr : ws.idx_q_in,
            use_qpn ? ws.qpn_idx_q_fp16 : nullptr, use_qpn ? ws.qpn_idx_q_scale : nullptr, T);
        if (!check_cu(cudaGetLastError(), "idx_q_layernorm_kernel", err)) return false;
        qpn_prepped idx_q_prep{ws.qpn_idx_q_fp16, ws.qpn_idx_q_scale, T, dim};
        if (!launch_linear_mxfp8(dev, ws.idx_q_in, w.idx_wq_b, T, ws.idx_q_f32, stream, err,
                                 gemm_mode::auto_select, false, false, use_qpn ? &idx_q_prep : nullptr)) {
            return false;
        }
        idx_q_quant_scale_kernel<<<T, 128, 0, cs>>>(ws.idx_q_f32, ws.idx_kw_raw, ws.idx_q_fp8, ws.idx_w_eff);

        // Strip-tile idx_scores + TopK=2048 in <=32-token strips (64 MiB @ 512K instead of 1 GiB!).
        for (int32_t t0 = 0; t0 < T; t0 += strip) {
            const int32_t nt = (T - t0 < strip) ? (T - t0) : strip;
            const int32_t p0 = pos_start + t0;
            const int32_t sl = p0 + nt;
            if (d_graph_ctrl != nullptr || sl > index_topk || T < 16) {
                if (d_graph_ctrl != nullptr) {
                    const int32_t score_grid_x = 288;
                    idx_score_fp8_multiq_kernel<<<dim3(score_grid_x, U), 256, 0, cs>>>(
                        ws.idx_q_fp8 + static_cast<int64_t>(t0) * index_q_dim,
                        ws.idx_w_eff + static_cast<int64_t>(t0) * index_n_heads,
                        cache.idx_buf, idx_seq_stride, ws.idx_scores,
                        seq, p0, nt, (U == 2) ? W0_eff : nt, ws.max_seq_len, d_graph_ctrl);
                } else if (nt > 8) {
                    // F1b: 1 launch per <=32-token strip via Volta Tensor Core mma884 (4x less HBM2 traffic!).
                    ensure_tc32_smem_attr(dev);
                    const int32_t g_raw        = (sl + 15) / 16;
                    const int32_t score_grid_x = (g_raw < 320) ? g_raw : 320;
                    idx_score_fp8_tc32_kernel<<<static_cast<unsigned int>(score_grid_x), 128, 0, cs>>>(
                        ws.idx_q_fp8 + static_cast<int64_t>(t0) * index_q_dim,
                        ws.idx_w_eff + static_cast<int64_t>(t0) * index_n_heads,
                        cache.idx_buf, idx_seq_stride, ws.idx_scores,
                        seq, p0, nt, ws.max_seq_len);
                } else {
                    const int32_t g_raw        = (sl + 7) / 8;
                    const int32_t score_grid_x = (g_raw < 576) ? g_raw : 576;
                    idx_score_fp8_multiq_kernel<<<dim3(score_grid_x, 1), 256, 0, cs>>>(
                        ws.idx_q_fp8 + static_cast<int64_t>(t0) * index_q_dim,
                        ws.idx_w_eff + static_cast<int64_t>(t0) * index_n_heads,
                        cache.idx_buf, idx_seq_stride, ws.idx_scores,
                        seq, p0, nt, nt, ws.max_seq_len, nullptr);
                }
            }
            launch_topk2048_dispatch(ws, ws.idx_scores, ws.topk_idx + static_cast<int64_t>(t0) * index_topk,
                                     nt, p0, sl, (U == 2) ? W0_eff : 0, d_graph_ctrl, cs);
        }
        if (!check_cu(cudaGetLastError(), "indexer kernels", err)) return false;
    }

    // 2. Stacked Sparse MQA QKV projection (MXFP8 [2560, 3072] -> 1 launch!) + KV cache write.
    if (!launch_linear_mxfp8(dev, d_x_norm, w.qkv_proj, T, ws.qkv_f32, stream, err,
                             gemm_mode::auto_select, false, false, x_prepped)) {
        return false;
    }
    if (cache.kv_host) {
        if (!cache.fp8_kv || !ws.has_host_kv_scratch || !cache.host_kv_dev || !cache.host_kv_host) {
            err = "sparse_mqa_forward_card: kv_host requires fp8_kv + workspace host_kv_scratch";
            return false;
        }
        if (dense_prefill_window) {
            // R3b: stage [0..pos_start) from host_kv into ws.kv_overflow_buf, write [pos_start..pos_start+T) there,
            // issue 1 contiguous D2H on card 0, and write-through/invalidate into both cards' local VRAM hot caches.
            if (pos_start > 0) {
                if (!check_cu(cudaMemcpyAsync(
                                  ws.kv_overflow_buf,
                                  cache.host_kv_host + static_cast<int64_t>(seq) * kv_seq_stride,
                                  static_cast<size_t>(pos_start) * fp8_kv_row_bytes,
                                  cudaMemcpyHostToDevice, cs),
                              "cudaMemcpyAsync(host_kv dense stage H2D)", err)) {
                    return false;
                }
            }
            kv_write_fp8_ds_mla_kernel<<<T, 256, 0, cs>>>(
                ws.qkv_f32, ws.kv_overflow_buf, 0, 0, pos_start, 0, nullptr);
            if (cache.is_host_writer) {
                if (!check_cu(cudaMemcpyAsync(
                                  cache.host_kv_host + static_cast<int64_t>(seq) * kv_seq_stride +
                                      static_cast<int64_t>(pos_start) * fp8_kv_row_bytes,
                                  ws.kv_overflow_buf + static_cast<int64_t>(pos_start) * fp8_kv_row_bytes,
                                  static_cast<size_t>(T) * fp8_kv_row_bytes,
                                  cudaMemcpyDeviceToHost, cs),
                              "cudaMemcpyAsync(host_kv dense D2H)", err)) {
                    return false;
                }
            }
            const int32_t inv_ctas = (T + 255) / 256;
            const int32_t ins_ctas = (T + 3) / 4;
            kv_cache_prefill_invalidate_kernel<<<static_cast<unsigned int>(inv_ctas), 256, 0, cs>>>(
                cache.cache_tags, cache.cache_pin_gen, cache.cache_meta, cache.cache_num_sets, seq, pos_start, T);
            kv_cache_bump_gen_kernel<<<1, 32, 0, cs>>>(cache.cache_meta);
            kv_cache_prefill_insert_kernel<<<static_cast<unsigned int>(ins_ctas), 128, 0, cs>>>(
                ws.kv_overflow_buf + static_cast<int64_t>(pos_start) * fp8_kv_row_bytes,
                cache.kv_buf, cache.cache_tags, cache.cache_pin_gen, cache.cache_meta,
                cache.cache_num_sets, seq, pos_start, T);
        } else if (T > qpn::kMaxTokens) {
            // Prefill / short-append T >= 9: stage T rows into ws.kv_prefill_stage, 1 contiguous D2H on card 0,
            // and invalidate/insert into both cards' local VRAM hot caches.
            kv_write_fp8_ds_mla_kernel<<<T, 256, 0, cs>>>(
                ws.qkv_f32, ws.kv_prefill_stage, 0, 0, 0, 0, nullptr);
            if (cache.is_host_writer) {
                if (!check_cu(cudaMemcpyAsync(
                                  cache.host_kv_host + static_cast<int64_t>(seq) * kv_seq_stride +
                                      static_cast<int64_t>(pos_start) * fp8_kv_row_bytes,
                                  ws.kv_prefill_stage,
                                  static_cast<size_t>(T) * fp8_kv_row_bytes,
                                  cudaMemcpyDeviceToHost, cs),
                              "cudaMemcpyAsync(host_kv prefill D2H)", err)) {
                    return false;
                }
            }
            const int32_t inv_ctas = (T + 255) / 256;
            const int32_t ins_ctas = (T + 3) / 4;
            kv_cache_prefill_invalidate_kernel<<<static_cast<unsigned int>(inv_ctas), 256, 0, cs>>>(
                cache.cache_tags, cache.cache_pin_gen, cache.cache_meta, cache.cache_num_sets, seq, pos_start, T);
            kv_cache_bump_gen_kernel<<<1, 32, 0, cs>>>(cache.cache_meta);
            kv_cache_prefill_insert_kernel<<<static_cast<unsigned int>(ins_ctas), 128, 0, cs>>>(
                ws.kv_prefill_stage, cache.kv_buf, cache.cache_tags, cache.cache_pin_gen, cache.cache_meta,
                cache.cache_num_sets, seq, pos_start, T);
        } else {
            // Decode / Verify (T <= 8, 100% single CUDA Graph!): card 0 writes host_kv_dev + __threadfence_system();
            // both cards write-through to their local 8-way VRAM hot caches.
            kv_cache_bump_gen_kernel<<<1, 32, 0, cs>>>(cache.cache_meta);
            kv_write_fp8_ds_mla_host_kernel<<<T, 256, 0, cs>>>(
                ws.qkv_f32, cache.host_kv_dev, kv_seq_stride, cache.is_host_writer,
                cache.kv_buf, cache.cache_tags, cache.cache_pin_gen, cache.cache_meta,
                cache.cache_num_sets, seq, pos_start, (U == 2) ? W0_eff : 0, d_graph_ctrl);
        }
    } else if (cache.fp8_kv) {
        kv_write_fp8_ds_mla_kernel<<<T, 256, 0, cs>>>(
            ws.qkv_f32, cache.kv_buf, kv_seq_stride, seq, pos_start, (U == 2) ? W0_eff : 0, d_graph_ctrl);
    } else {
        kv_write_fp16_kernel<<<T, 256, 0, cs>>>(
            ws.qkv_f32, cache.kv_buf, kv_seq_stride, seq, pos_start, (U == 2) ? W0_eff : 0, d_graph_ctrl);
    }
    if (!check_cu(cudaGetLastError(), "kv_write_kernel", err)) return false;

    if (kv_only) {
        return true;
    }

    // 3. Sparse MQA Attention:
    if (dense_prefill_window) {
        const unsigned int q_blocks = static_cast<unsigned int>((T + 3) / 4);
        const uint8_t *    kv_src   = cache.kv_host ? ws.kv_overflow_buf : cache.kv_seq(seq);
        if (cache.fp8_kv) {
            mqa_prefill_dense_qtiled_kernel<true><<<q_blocks, 128, 0, cs>>>(
                ws.qkv_f32, attn_local_qkv_dim, kv_src, ws.attn_ctx, T, pos_start);
        } else {
            mqa_prefill_dense_qtiled_kernel<false><<<q_blocks, 128, 0, cs>>>(
                ws.qkv_f32, attn_local_qkv_dim, kv_src, ws.attn_ctx, T, pos_start);
        }
        if (!check_cu(cudaGetLastError(), "mqa_prefill_dense_qtiled_kernel", err)) return false;
    } else if (T >= 16 && !cache.kv_host) {
        if (cache.fp8_kv) {
            mqa_prefill_sparse_online_kernel<true><<<static_cast<unsigned int>(T), 128, 0, cs>>>(
                ws.qkv_f32, attn_local_qkv_dim, cache.kv_seq(seq), ws.topk_idx, ws.attn_ctx, pos_start);
        } else {
            mqa_prefill_sparse_online_kernel<false><<<static_cast<unsigned int>(T), 128, 0, cs>>>(
                ws.qkv_f32, attn_local_qkv_dim, cache.kv_seq(seq), ws.topk_idx, ws.attn_ctx, pos_start);
        }
        if (!check_cu(cudaGetLastError(), "mqa_prefill_sparse_online_kernel", err)) return false;
    } else if (cache.fp8_kv && T <= qpn::kMaxTokens &&
               U >= 1 && U <= sparse_mqa_workspace::union_max_users &&
               (T % U) == 0 && ((T / U) == 2 || (T / U) == 4) &&
               (d_graph_ctrl != nullptr || total_len > index_topk) &&
               ws.union_idx != nullptr &&
               []() {
                   const char * e = std::getenv("MNFL_MQA_BLOCK_UNION");
                   return (e != nullptr && e[0] == '1' && e[1] == '\0');
               }()) {
        // Part 4 : BlockUnion multi-query FP8 Sparse MQA decode attention (W=4 for U=1..2, W=2 for U=3..4).
        const int32_t W_u = T / U;
        const int32_t ns  = sparse_mqa_workspace::max_splits;
        ensure_union_smem_attrs(dev);
        mqa_union_build_kernel<<<static_cast<unsigned int>(U), 1024, kUnionHtBytes, cs>>>(
            ws.topk_idx, W_u, pos_start, d_graph_ctrl, ws.union_idx, ws.union_mask, ws.union_cnt);
        if (cache.kv_host) {
            launch_kv_host_lookup_gather_union(cache, ws, U, seq, d_graph_ctrl, cs);
            if (W_u == 4) {
                mqa_attend_union_fp8_kernel<4, true><<<dim3(ns, U), 128, 0, cs>>>(
                    ws.qkv_f32, attn_local_qkv_dim, cache.kv_buf, 0, seq, d_graph_ctrl,
                    ws.kv_remap_idx, ws.union_mask, ws.union_cnt, ws.part_m, ws.part_l, ws.part_o, ns,
                    ws.kv_overflow_buf, cache.cache_rows);
            } else {
                mqa_attend_union_fp8_kernel<2, true><<<dim3(ns, U), 128, 0, cs>>>(
                    ws.qkv_f32, attn_local_qkv_dim, cache.kv_buf, 0, seq, d_graph_ctrl,
                    ws.kv_remap_idx, ws.union_mask, ws.union_cnt, ws.part_m, ws.part_l, ws.part_o, ns,
                    ws.kv_overflow_buf, cache.cache_rows);
            }
        } else {
            if (W_u == 4) {
                mqa_attend_union_fp8_kernel<4, false><<<dim3(ns, U), 128, 0, cs>>>(
                    ws.qkv_f32, attn_local_qkv_dim, cache.kv_buf, kv_seq_stride, seq, d_graph_ctrl,
                    ws.union_idx, ws.union_mask, ws.union_cnt, ws.part_m, ws.part_l, ws.part_o, ns);
            } else {
                mqa_attend_union_fp8_kernel<2, false><<<dim3(ns, U), 128, 0, cs>>>(
                    ws.qkv_f32, attn_local_qkv_dim, cache.kv_buf, kv_seq_stride, seq, d_graph_ctrl,
                    ws.union_idx, ws.union_mask, ws.union_cnt, ws.part_m, ws.part_l, ws.part_o, ns);
            }
        }
        mqa_merge_kernel<<<dim3(attn_local_q_heads, T), 256, 0, cs>>>(
            ws.part_m, ws.part_l, ws.part_o, ws.attn_ctx, ns, nullptr, nullptr, 0);
        if (!check_cu(cudaGetLastError(), "mqa_block_union/merge", err)) return false;
    } else {
        for (int32_t t0 = 0; t0 < T; t0 += strip) {
            const int32_t nt       = (T - t0 < strip) ? (T - t0) : strip;
            const int32_t sl       = pos_start + t0 + nt;
            const int32_t max_k    = (sl < index_topk) ? sl : index_topk;
            const int32_t ns       = (d_graph_ctrl != nullptr) ? sparse_mqa_workspace::max_splits : ((max_k + 31) / 32);
            const float * q_sub    = ws.qkv_f32 + static_cast<int64_t>(t0) * attn_local_qkv_dim;
            const int32_t * tk_sub = ws.topk_idx + static_cast<int64_t>(t0) * index_topk;
            float * ctx_sub        = ws.attn_ctx + static_cast<int64_t>(t0) * attn_local_q_dim;
            if (cache.kv_host) {
                const uint8_t * pf_stage = (T > qpn::kMaxTokens) ? ws.kv_prefill_stage : nullptr;
                launch_kv_host_lookup_gather_topk(cache, ws, tk_sub, nt, seq, (U == 2) ? W0_eff : 0, d_graph_ctrl,
                                                  pf_stage, seq, pos_start, T, cs);
                mqa_split_tc_kernel<true, true><<<dim3(ns, nt), 128, 0, cs>>>(
                    q_sub, attn_local_qkv_dim, cache.kv_buf, 0, seq,
                    (U == 2) ? W0_eff : 0, d_graph_ctrl, ws.kv_remap_idx, ws.part_m, ws.part_l, ws.part_o, ns,
                    ws.kv_overflow_buf, cache.cache_rows);
            } else if (cache.fp8_kv) {
                mqa_split_tc_kernel<true, false><<<dim3(ns, nt), 128, 0, cs>>>(
                    q_sub, attn_local_qkv_dim, cache.kv_buf, kv_seq_stride, seq,
                    (U == 2) ? W0_eff : 0, d_graph_ctrl, tk_sub, ws.part_m, ws.part_l, ws.part_o, ns);
            } else {
                mqa_split_tc_kernel<false, false><<<dim3(ns, nt), 128, 0, cs>>>(
                    q_sub, attn_local_qkv_dim, cache.kv_buf, kv_seq_stride, seq,
                    (U == 2) ? W0_eff : 0, d_graph_ctrl, tk_sub, ws.part_m, ws.part_l, ws.part_o, ns);
            }
            mqa_merge_kernel<<<dim3(attn_local_q_heads, nt), 256, 0, cs>>>(
                ws.part_m, ws.part_l, ws.part_o, ctx_sub, ns, nullptr, nullptr, 0);
        }
        if (!check_cu(cudaGetLastError(), "mqa_split/merge", err)) return false;
    }

    // 4. Output projection wo (MXFP8 [3072, 2048]) -> TP2 partial [T, 3072] (L2-resident attn_ctx -> qpn_prep_row).
    return launch_linear_mxfp8(dev, ws.attn_ctx, w.wo, T, d_out_partial, stream, err,
                               gemm_mode::auto_select, false, false, nullptr);
}

bool sparse_mqa_forward_tp2(const sparse_mqa_weights_dev & w0, const sparse_mqa_weights_dev & w1,
                            const sparse_mqa_cache & cache0, const sparse_mqa_cache & cache1,
                            const sparse_mqa_workspace & ws0, const sparse_mqa_workspace & ws1,
                            fn::xchg::mnfl::tp_p2p & tp, int32_t tp_ch,
                            const float * d_x0, const float * d_x1,
                            float * d_out0, float * d_out1,
                            int32_t T, int32_t seq, int32_t pos_start,
                            void * s0, void * s1, std::string & err,
                            const int32_t * d_graph_ctrl0, const int32_t * d_graph_ctrl1,
                            const qpn_prepped * x_prepped0, const qpn_prepped * x_prepped1,
                            int32_t U, int32_t W0, bool kv_only) {
    if (!sparse_mqa_forward_card(cache0.dev, w0, cache0, ws0, d_x0, d_out0, T, seq, pos_start, s0, err,
                                 d_graph_ctrl0, x_prepped0, U, W0, kv_only)) return false;
    if (!sparse_mqa_forward_card(cache1.dev, w1, cache1, ws1, d_x1, d_out1, T, seq, pos_start, s1, err,
                                 d_graph_ctrl1, x_prepped1, U, W0, kv_only)) return false;
    if (kv_only) return true;
    return tp.all_reduce_f32(tp_ch, d_out0, d_out1, static_cast<int64_t>(T) * dim, err);
}

namespace {

bool sparse_mqa_forward_batch_card(int32_t dev, const sparse_mqa_weights_dev & w,
                                   const sparse_mqa_cache & cache, const sparse_mqa_workspace & ws,
                                   const float * d_x_norm, float * d_out_partial,
                                   int32_t M, const int32_t * seqs, const int32_t * pos_starts,
                                   void * stream, std::string & err,
                                   const qpn_prepped * x_prepped) {
    if (M <= 0 || M > ws.max_tokens || !seqs || !pos_starts) {
        err = "sparse_mqa_forward_batch_card: invalid M/seqs/pos";
        return false;
    }
    if (!check_cu(cudaSetDevice(dev), "cudaSetDevice", err)) return false;
    auto cs = static_cast<cudaStream_t>(stream);
    const bool use_qpn = (M <= qpn::kMaxTokens);
    const int64_t idx_seq_stride = static_cast<int64_t>(cache.max_seq_len) * fp8_idx_row_bytes;
    const int64_t kv_seq_stride  = static_cast<int64_t>(cache.max_seq_len) * cache.kv_row_bytes;

    // 1. Batched Indexer + stacked QKV projection across all M active slots (reads all weights ONCE!).
    idx_q_layernorm_kernel<<<M, 256, 0, cs>>>(
        d_x_norm, w.idx_q_input_weight, w.idx_q_input_bias, use_qpn ? nullptr : ws.idx_q_in,
        use_qpn ? ws.qpn_idx_q_fp16 : nullptr, use_qpn ? ws.qpn_idx_q_scale : nullptr, M);
    if (!check_cu(cudaGetLastError(), "idx_q_layernorm_kernel", err)) return false;
    qpn_prepped idx_q_prep{ws.qpn_idx_q_fp16, ws.qpn_idx_q_scale, M, dim};
    if (!launch_linear_mxfp8(dev, ws.idx_q_in, w.idx_wq_b, M, ws.idx_q_f32, stream, err,
                             gemm_mode::auto_select, false, false, use_qpn ? &idx_q_prep : nullptr) ||
        !launch_linear_f16(dev, d_x_norm, w.idx_wk_weights, index_kw_dim, dim, M, ws.idx_kw_raw, stream, err,
                           gemm_mode::auto_select, false, x_prepped) ||
        !launch_linear_mxfp8(dev, d_x_norm, w.qkv_proj, M, ws.qkv_f32, stream, err,
                             gemm_mode::auto_select, false, false, x_prepped)) {
        return false;
    }
    idx_q_quant_scale_kernel<<<M, 128, 0, cs>>>(ws.idx_q_f32, ws.idx_kw_raw, ws.idx_q_fp8, ws.idx_w_eff);

    // 2. Per-slot cache writes, indexer scoring/TopK, and Split-K attention (T=1 per slot).
    for (int32_t m = 0; m < M; ++m) {
        const int32_t seq = seqs[m];
        const int32_t p0  = pos_starts[m];
        const int32_t sl  = p0 + 1;
        if (seq < 0 || seq >= cache.max_seqs || p0 < 0 || sl > cache.max_seq_len || sl > ws.max_seq_len) {
            err = "sparse_mqa_forward_batch_card: seq/pos out of range";
            return false;
        }
        idx_k_norm_write_kernel<<<1, 128, 0, cs>>>(
            ws.idx_kw_raw + static_cast<int64_t>(m) * index_kw_dim,
            w.idx_k_norm_weight, w.idx_k_norm_bias,
            cache.idx_buf, idx_seq_stride, seq, p0, 0, nullptr);
        if (sl > index_topk) {
            const int32_t g_raw        = (sl + 7) / 8;
            const int32_t score_grid_x = (g_raw < 576) ? g_raw : 576;
            idx_score_fp8_multiq_kernel<<<dim3(score_grid_x, 1), 256, 0, cs>>>(
                ws.idx_q_fp8 + static_cast<int64_t>(m) * index_q_dim,
                ws.idx_w_eff + static_cast<int64_t>(m) * index_n_heads,
                cache.idx_buf, idx_seq_stride, ws.idx_scores, seq, p0, 1, 1, ws.max_seq_len, nullptr);
        }
        launch_topk2048_dispatch(ws, ws.idx_scores, ws.topk_idx + static_cast<int64_t>(m) * index_topk,
                                 1, p0, sl, 0, nullptr, cs);

        const float * qkvm = ws.qkv_f32 + static_cast<int64_t>(m) * attn_local_qkv_dim;
        if (cache.kv_host) {
            if (!cache.fp8_kv || !ws.has_host_kv_scratch || !cache.host_kv_dev) {
                err = "sparse_mqa_forward_batch_card: kv_host requires fp8_kv + workspace host_kv_scratch";
                return false;
            }
            kv_cache_bump_gen_kernel<<<1, 32, 0, cs>>>(cache.cache_meta);
            kv_write_fp8_ds_mla_host_kernel<<<1, 256, 0, cs>>>(
                qkvm, cache.host_kv_dev, kv_seq_stride, cache.is_host_writer,
                cache.kv_buf, cache.cache_tags, cache.cache_pin_gen, cache.cache_meta,
                cache.cache_num_sets, seq, p0, 0, nullptr);
        } else if (cache.fp8_kv) {
            kv_write_fp8_ds_mla_kernel<<<1, 256, 0, cs>>>(
                qkvm, cache.kv_buf, kv_seq_stride, seq, p0, 0, nullptr);
        } else {
            kv_write_fp16_kernel<<<1, 256, 0, cs>>>(
                qkvm, cache.kv_buf, kv_seq_stride, seq, p0, 0, nullptr);
        }

        const int32_t max_k = (sl < index_topk) ? sl : index_topk;
        const int32_t ns    = (max_k + 31) / 32;
        const int32_t * tkm = ws.topk_idx + static_cast<int64_t>(m) * index_topk;
        float * ctxm        = ws.attn_ctx + static_cast<int64_t>(m) * attn_local_q_dim;
        if (cache.kv_host) {
            launch_kv_host_lookup_gather_topk(cache, ws, tkm, 1, seq, 0, nullptr, nullptr, 0, 0, 0, cs);
            mqa_split_tc_kernel<true, true><<<dim3(ns, 1), 128, 0, cs>>>(
                qkvm, attn_local_qkv_dim, cache.kv_buf, 0, seq, 0, nullptr,
                ws.kv_remap_idx, ws.part_m, ws.part_l, ws.part_o, ns,
                ws.kv_overflow_buf, cache.cache_rows);
        } else if (cache.fp8_kv) {
            mqa_split_tc_kernel<true, false><<<dim3(ns, 1), 128, 0, cs>>>(
                qkvm, attn_local_qkv_dim, cache.kv_buf, kv_seq_stride, seq, 0, nullptr,
                tkm, ws.part_m, ws.part_l, ws.part_o, ns);
        } else {
            mqa_split_tc_kernel<false, false><<<dim3(ns, 1), 128, 0, cs>>>(
                qkvm, attn_local_qkv_dim, cache.kv_buf, kv_seq_stride, seq, 0, nullptr,
                tkm, ws.part_m, ws.part_l, ws.part_o, ns);
        }
        mqa_merge_kernel<<<dim3(attn_local_q_heads, 1), 256, 0, cs>>>(
            ws.part_m, ws.part_l, ws.part_o, ctxm, ns, nullptr, nullptr, 0);
    }
    if (!check_cu(cudaGetLastError(), "mqa_batch_attn", err)) return false;

    // 3. Batched output projection wo across all M slots (reads wo ONCE!).
    return launch_linear_mxfp8(dev, ws.attn_ctx, w.wo, M, d_out_partial, stream, err);
}

} // namespace

bool sparse_mqa_forward_batch_tp2(const sparse_mqa_weights_dev & w0, const sparse_mqa_weights_dev & w1,
                                  const sparse_mqa_cache & cache0, const sparse_mqa_cache & cache1,
                                  const sparse_mqa_workspace & ws0, const sparse_mqa_workspace & ws1,
                                  fn::xchg::mnfl::tp_p2p & tp, int32_t tp_ch,
                                  const float * d_x0, const float * d_x1,
                                  float * d_out0, float * d_out1,
                                  int32_t M, const int32_t * seqs, const int32_t * pos_starts,
                                  void * s0, void * s1, std::string & err,
                                  const qpn_prepped * x_prepped0, const qpn_prepped * x_prepped1) {
    if (!sparse_mqa_forward_batch_card(cache0.dev, w0, cache0, ws0, d_x0, d_out0, M, seqs, pos_starts, s0, err, x_prepped0)) return false;
    if (!sparse_mqa_forward_batch_card(cache1.dev, w1, cache1, ws1, d_x1, d_out1, M, seqs, pos_starts, s1, err, x_prepped1)) return false;
    return tp.all_reduce_f32(tp_ch, d_out0, d_out1, static_cast<int64_t>(M) * dim, err);
}

bool sparse_mqa_topk_and_attn_test_launch(int32_t dev, const sparse_mqa_cache & cache,
                                          const sparse_mqa_workspace & ws,
                                          const float * d_q, const float * d_scores,
                                          int32_t T, int32_t seq, int32_t pos_start,
                                          float * d_attn_ctx, void * stream, std::string & err) {
    if (!check_cu(cudaSetDevice(dev), "cudaSetDevice", err)) return false;
    auto cs = static_cast<cudaStream_t>(stream);
    const int64_t kv_seq_stride = static_cast<int64_t>(cache.max_seq_len) * cache.kv_row_bytes;
    const int32_t total_len     = pos_start + T;
    const int32_t max_k         = (total_len < index_topk) ? total_len : index_topk;
    const int32_t n_splits      = (max_k + 31) / 32;

    launch_topk2048_dispatch(ws, d_scores, ws.topk_idx, T, pos_start, total_len, 0, nullptr, cs);
    if (cache.fp8_kv) {
        mqa_split_tc_kernel<true><<<dim3(n_splits, T), 128, 0, cs>>>(
            d_q, attn_local_q_dim, cache.kv_buf, kv_seq_stride, seq, 0, nullptr,
            ws.topk_idx, ws.part_m, ws.part_l, ws.part_o, n_splits);
    } else {
        mqa_split_tc_kernel<false><<<dim3(n_splits, T), 128, 0, cs>>>(
            d_q, attn_local_q_dim, cache.kv_buf, kv_seq_stride, seq, 0, nullptr,
            ws.topk_idx, ws.part_m, ws.part_l, ws.part_o, n_splits);
    }
    mqa_merge_kernel<<<dim3(attn_local_q_heads, T), 256, 0, cs>>>(
        ws.part_m, ws.part_l, ws.part_o, d_attn_ctx, n_splits, nullptr, nullptr, 0);
    return check_cu(cudaGetLastError(), "sparse_mqa_topk_and_attn_test_launch", err);
}

bool sparse_mqa_indexer_score_topk_test_launch(int32_t dev, const sparse_mqa_cache & cache,
                                               const sparse_mqa_workspace & ws,
                                               int32_t T, int32_t seq, int32_t pos_start,
                                               bool use_fast, void * stream, std::string & err) {
    if (T <= 0 || T > 8 || pos_start < 0 || pos_start + T > cache.max_seq_len) {
        err = "sparse_mqa_indexer_score_topk_test_launch: invalid T/pos";
        return false;
    }
    if (!check_cu(cudaSetDevice(dev), "cudaSetDevice", err)) return false;
    auto cs = static_cast<cudaStream_t>(stream);
    const int64_t idx_seq_stride = static_cast<int64_t>(cache.max_seq_len) * fp8_idx_row_bytes;
    const int32_t sl             = pos_start + T;
    if (use_fast) {
        const int32_t g_raw        = (sl + 7) / 8;
        const int32_t score_grid_x = (g_raw < 576) ? g_raw : 576;
        idx_score_fp8_multiq_kernel<<<dim3(score_grid_x, 1), 256, 0, cs>>>(
            ws.idx_q_fp8, ws.idx_w_eff, cache.idx_buf, idx_seq_stride, ws.idx_scores,
            seq, pos_start, T, T, ws.max_seq_len, nullptr);
        launch_topk2048_dispatch(ws, ws.idx_scores, ws.topk_idx, T, pos_start, sl, 0, nullptr, cs);
    } else {
        const int32_t score_grid_x = (sl + 7) / 8;
        idx_score_fp8_kernel<<<dim3(score_grid_x, T), 256, 0, cs>>>(
            ws.idx_q_fp8, ws.idx_w_eff, cache.idx_seq(seq), ws.idx_scores,
            pos_start, sl, ws.max_seq_len, nullptr, T);
        idx_topk2048_kernel<<<T, kSelThreads, 0, cs>>>(
            ws.idx_scores, ws.topk_idx, pos_start, ws.max_seq_len, 0, nullptr, 0);
    }
    return check_cu(cudaGetLastError(), "sparse_mqa_indexer_score_topk_test_launch", err);
}

bool sparse_mqa_indexer_tc32_parity_test_launch(int32_t dev, const sparse_mqa_cache & cache,
                                                const sparse_mqa_workspace & ws,
                                                int32_t T, int32_t seq, int32_t pos_start,
                                                bool use_tc32, void * stream, std::string & err) {
    if (T <= 0 || T > sparse_mqa_workspace::score_strip || pos_start < 0 || pos_start + T > cache.max_seq_len) {
        err = "sparse_mqa_indexer_tc32_parity_test_launch: invalid T/pos";
        return false;
    }
    if (!check_cu(cudaSetDevice(dev), "cudaSetDevice", err)) return false;
    auto          cs             = static_cast<cudaStream_t>(stream);
    const int64_t idx_seq_stride = static_cast<int64_t>(cache.max_seq_len) * fp8_idx_row_bytes;
    const int32_t sl             = pos_start + T;
    if (use_tc32) {
        ensure_tc32_smem_attr(dev);
        const int32_t g_raw        = (sl + 15) / 16;
        const int32_t score_grid_x = (g_raw < 320) ? g_raw : 320;
        idx_score_fp8_tc32_kernel<<<static_cast<unsigned int>(score_grid_x), 128, 0, cs>>>(
            ws.idx_q_fp8, ws.idx_w_eff, cache.idx_buf, idx_seq_stride, ws.idx_scores,
            seq, pos_start, T, ws.max_seq_len);
    } else {
        for (int32_t s0 = 0; s0 < T; s0 += 8) {
            const int32_t sub_nt       = (T - s0 < 8) ? (T - s0) : 8;
            const int32_t sub_p0       = pos_start + s0;
            const int32_t sub_sl       = sub_p0 + sub_nt;
            const int32_t g_raw        = (sub_sl + 7) / 8;
            const int32_t score_grid_x = (g_raw < 576) ? g_raw : 576;
            idx_score_fp8_multiq_kernel<<<dim3(score_grid_x, 1), 256, 0, cs>>>(
                ws.idx_q_fp8 + static_cast<int64_t>(s0) * index_q_dim,
                ws.idx_w_eff + static_cast<int64_t>(s0) * index_n_heads,
                cache.idx_buf, idx_seq_stride,
                ws.idx_scores + static_cast<int64_t>(s0) * ws.max_seq_len,
                seq, sub_p0, sub_nt, sub_nt, ws.max_seq_len, nullptr);
        }
    }
    launch_topk2048_dispatch(ws, ws.idx_scores, ws.topk_idx, T, pos_start, sl, 0, nullptr, cs);
    return check_cu(cudaGetLastError(), "sparse_mqa_indexer_tc32_parity_test_launch", err);
}

bool sparse_mqa_prefill_parity_test_launch(int32_t dev, const sparse_mqa_cache & cache,
                                           const sparse_mqa_workspace & ws,
                                           const float * d_q, const int32_t * d_topk_idx,
                                           int32_t T, int32_t seq, int32_t pos_start,
                                           bool use_prefill_fast, bool use_sparse_online,
                                           float * d_attn_ctx, void * stream, std::string & err) {
    if (!check_cu(cudaSetDevice(dev), "cudaSetDevice", err)) return false;
    auto cs = static_cast<cudaStream_t>(stream);
    const int64_t kv_seq_stride = static_cast<int64_t>(cache.max_seq_len) * cache.kv_row_bytes;
    if (use_prefill_fast) {
        if (!use_sparse_online) {
            const unsigned int q_blocks = static_cast<unsigned int>((T + 3) / 4);
            if (cache.fp8_kv) {
                mqa_prefill_dense_qtiled_kernel<true><<<q_blocks, 128, 0, cs>>>(
                    d_q, attn_local_q_dim, cache.kv_seq(seq), d_attn_ctx, T, pos_start);
            } else {
                mqa_prefill_dense_qtiled_kernel<false><<<q_blocks, 128, 0, cs>>>(
                    d_q, attn_local_q_dim, cache.kv_seq(seq), d_attn_ctx, T, pos_start);
            }
            return check_cu(cudaGetLastError(), "mqa_prefill_dense_qtiled_kernel", err);
        }
        if (cache.fp8_kv) {
            mqa_prefill_sparse_online_kernel<true><<<static_cast<unsigned int>(T), 128, 0, cs>>>(
                d_q, attn_local_q_dim, cache.kv_seq(seq), d_topk_idx, d_attn_ctx, pos_start);
        } else {
            mqa_prefill_sparse_online_kernel<false><<<static_cast<unsigned int>(T), 128, 0, cs>>>(
                d_q, attn_local_q_dim, cache.kv_seq(seq), d_topk_idx, d_attn_ctx, pos_start);
        }
        return check_cu(cudaGetLastError(), "mqa_prefill_sparse_online_kernel", err);
    }

    const int32_t strip = ws.strip_cap;
    for (int32_t t0 = 0; t0 < T; t0 += strip) {
        const int32_t nt       = (T - t0 < strip) ? (T - t0) : strip;
        const int32_t sl       = pos_start + t0 + nt;
        const int32_t max_k    = (sl < index_topk) ? sl : index_topk;
        const int32_t ns       = (max_k + 31) / 32;
        const float * q_sub    = d_q + static_cast<int64_t>(t0) * attn_local_q_dim;
        const int32_t * tk_sub = d_topk_idx + static_cast<int64_t>(t0) * index_topk;
        float * ctx_sub        = d_attn_ctx + static_cast<int64_t>(t0) * attn_local_q_dim;
        if (cache.fp8_kv) {
            mqa_split_tc_kernel<true><<<dim3(ns, nt), 128, 0, cs>>>(
                q_sub, attn_local_q_dim, cache.kv_buf, kv_seq_stride, seq, 0, nullptr,
                tk_sub, ws.part_m, ws.part_l, ws.part_o, ns);
        } else {
            mqa_split_tc_kernel<false><<<dim3(ns, nt), 128, 0, cs>>>(
                q_sub, attn_local_q_dim, cache.kv_buf, kv_seq_stride, seq, 0, nullptr,
                tk_sub, ws.part_m, ws.part_l, ws.part_o, ns);
        }
        mqa_merge_kernel<<<dim3(attn_local_q_heads, nt), 256, 0, cs>>>(
            ws.part_m, ws.part_l, ws.part_o, ctx_sub, ns, nullptr, nullptr, 0);
    }
    return check_cu(cudaGetLastError(), "sparse_mqa_prefill_parity_test_launch(ref)", err);
}

bool sparse_mqa_block_union_test_launch(int32_t dev, const sparse_mqa_cache & cache,
                                        const sparse_mqa_workspace & ws,
                                        const float * d_q, const int32_t * d_topk_idx,
                                        int32_t T, int32_t U, int32_t seq,
                                        bool use_union, float * d_attn_ctx,
                                        void * stream, std::string & err) {
    if (!cache.fp8_kv || T <= 0 || T > 8 || U < 1 || U > sparse_mqa_workspace::union_max_users ||
        (T % U) != 0 || ((T / U) != 2 && (T / U) != 4)) {
        err = "sparse_mqa_block_union_test_launch: invalid args";
        return false;
    }
    if (!check_cu(cudaSetDevice(dev), "cudaSetDevice", err)) return false;
    auto          cs            = static_cast<cudaStream_t>(stream);
    const int64_t kv_seq_stride = static_cast<int64_t>(cache.max_seq_len) * cache.kv_row_bytes;
    const int32_t ns            = sparse_mqa_workspace::max_splits;
    if (use_union) {
        const int32_t W_u = T / U;
        ensure_union_smem_attrs(dev);
        mqa_union_build_kernel<<<static_cast<unsigned int>(U), 1024, kUnionHtBytes, cs>>>(
            d_topk_idx, W_u, -1, nullptr, ws.union_idx, ws.union_mask, ws.union_cnt);
        if (W_u == 4) {
            mqa_attend_union_fp8_kernel<4><<<dim3(ns, U), 128, 0, cs>>>(
                d_q, attn_local_q_dim, cache.kv_buf, kv_seq_stride, seq, nullptr,
                ws.union_idx, ws.union_mask, ws.union_cnt, ws.part_m, ws.part_l, ws.part_o, ns);
        } else {
            mqa_attend_union_fp8_kernel<2><<<dim3(ns, U), 128, 0, cs>>>(
                d_q, attn_local_q_dim, cache.kv_buf, kv_seq_stride, seq, nullptr,
                ws.union_idx, ws.union_mask, ws.union_cnt, ws.part_m, ws.part_l, ws.part_o, ns);
        }
        mqa_merge_kernel<<<dim3(attn_local_q_heads, T), 256, 0, cs>>>(
            ws.part_m, ws.part_l, ws.part_o, d_attn_ctx, ns, nullptr, nullptr, 0);
        return check_cu(cudaGetLastError(), "sparse_mqa_block_union_test_launch(union)", err);
    }
    mqa_split_tc_kernel<true><<<dim3(ns, T), 128, 0, cs>>>(
        d_q, attn_local_q_dim, cache.kv_buf, kv_seq_stride, seq, 0, nullptr,
        d_topk_idx, ws.part_m, ws.part_l, ws.part_o, ns);
    mqa_merge_kernel<<<dim3(attn_local_q_heads, T), 256, 0, cs>>>(
        ws.part_m, ws.part_l, ws.part_o, d_attn_ctx, ns, nullptr, nullptr, 0);
    return check_cu(cudaGetLastError(), "sparse_mqa_block_union_test_launch(ref)", err);
}

bool sparse_mqa_host_kv_parity_suite(int32_t dev0, int32_t dev1, std::string & err) {
    // Self-contained GPU bitwise-exact parity suite:
    //  1. Tiny-cache (64 sets = 512 rows) eviction & overflow spill stress at L=8192 (T=1, 4, 8, U=1,2,4, BlockUnion W=2,4)
    //  2. Prefill dense (T=2048 pos=0) & sparse strip (T=64 pos=4096) vs resident VRAM (bitwise-exact!)
    //  3. Coherence: invalidate_slot_from(seq, 7680) mid-sequence rewind + reset_slot_cache(seq) epoch bump
    //  4. High-offset 512K (4 x 512K pinned host buffer, seq=3 pos=524,280..524,287) dual-GPU dev0->dev1 UVA coherence!
    auto make_fp8_row = [](uint8_t * dst, int32_t seq, int32_t pos, uint32_t salt) {
        uint32_t h = static_cast<uint32_t>(pos) * 2654435761u ^ static_cast<uint32_t>(seq) * 0x9E3779B1u ^ salt;
        for (int32_t i = 0; i < 512; ++i) {
            h ^= h << 13; h ^= h >> 17; h ^= h << 5;
            uint8_t b = static_cast<uint8_t>(h & 0xFFu);
            if ((b & 0x7Fu) == 0x7Fu) b &= 0xFEu; // avoid E4M3FN NaN
            dst[i] = b;
        }
        float * sc = reinterpret_cast<float *>(dst + 512);
        sc[0] = 0.03125f; sc[1] = 0.0625f; sc[2] = 0.03125f; sc[3] = 0.0625f;
    };

    // --- Test 1, 2, 3: L = 8192 resident vs tiny-cache host-KV (64 sets = 512 rows, 4x oversubscribed!) ---
    {
        constexpr int32_t kSeqs = 4;
        constexpr int32_t kLen  = 8192;
        constexpr int32_t kTMax = 2048;
        const size_t      host_bytes = static_cast<size_t>(kSeqs) * kLen * fp8_kv_row_bytes;

        void * shared_host = nullptr;
        if (!host_kv_alloc_pinned(host_bytes, &shared_host, err)) return false;

        sparse_mqa_cache res_cache, host_cache0, host_cache1;
        sparse_mqa_workspace ws0, ws1;
        cudaStream_t s0 = nullptr, s1 = nullptr;
        float * d_q0 = nullptr; float * d_q1 = nullptr;
        float * d_ref_out = nullptr; float * d_got_out0 = nullptr; float * d_got_out1 = nullptr;
        int32_t * d_topk0 = nullptr; int32_t * d_topk1 = nullptr;
        int32_t * d_ctrl0 = nullptr; int32_t * d_ctrl1 = nullptr;

        auto cleanup = [&]() {
            if (dev0 >= 0) {
                (void) cudaSetDevice(dev0);
                if (d_q0) (void) cudaFree(d_q0);
                if (d_ref_out) (void) cudaFree(d_ref_out);
                if (d_got_out0) (void) cudaFree(d_got_out0);
                if (d_topk0) (void) cudaFree(d_topk0);
                if (d_ctrl0) (void) cudaFree(d_ctrl0);
                if (s0) (void) cudaStreamDestroy(s0);
            }
            if (dev1 >= 0) {
                (void) cudaSetDevice(dev1);
                if (d_q1) (void) cudaFree(d_q1);
                if (d_got_out1) (void) cudaFree(d_got_out1);
                if (d_topk1) (void) cudaFree(d_topk1);
                if (d_ctrl1) (void) cudaFree(d_ctrl1);
                if (s1) (void) cudaStreamDestroy(s1);
            }
            res_cache.release(); host_cache0.release(); host_cache1.release();
            ws0.release(); ws1.release();
            host_kv_free_pinned(shared_host);
        };

        if (!res_cache.init(dev0, kSeqs, kLen, true, err) ||
            !host_cache0.init_host_kv(dev0, kSeqs, kLen, /*num_sets=*/64, shared_host, /*writer=*/true, err) ||
            !host_cache1.init_host_kv(dev1, kSeqs, kLen, /*num_sets=*/64, shared_host, /*writer=*/false, err) ||
            !ws0.init(dev0, kTMax, kLen, err, /*enable_host_kv_scratch=*/true) ||
            !ws1.init(dev1, kTMax, kLen, err, /*enable_host_kv_scratch=*/true)) {
            cleanup(); return false;
        }
        if (!check_cu(cudaSetDevice(dev0), "setdev0", err) ||
            !check_cu(cudaStreamCreateWithFlags(&s0, cudaStreamNonBlocking), "stream0", err) ||
            !check_cu(cudaMalloc(&d_q0, static_cast<size_t>(kTMax) * attn_local_qkv_dim * sizeof(float)), "q0", err) ||
            !check_cu(cudaMalloc(&d_ref_out, static_cast<size_t>(kTMax) * attn_local_q_dim * sizeof(float)), "ref", err) ||
            !check_cu(cudaMalloc(&d_got_out0, static_cast<size_t>(kTMax) * attn_local_q_dim * sizeof(float)), "got0", err) ||
            !check_cu(cudaMalloc(&d_topk0, static_cast<size_t>(kTMax) * index_topk * sizeof(int32_t)), "tk0", err) ||
            !check_cu(cudaMalloc(&d_ctrl0, 96 * sizeof(int32_t)), "ctrl0", err) ||
            !check_cu(cudaSetDevice(dev1), "setdev1", err) ||
            !check_cu(cudaStreamCreateWithFlags(&s1, cudaStreamNonBlocking), "stream1", err) ||
            !check_cu(cudaMalloc(&d_q1, static_cast<size_t>(kTMax) * attn_local_qkv_dim * sizeof(float)), "q1", err) ||
            !check_cu(cudaMalloc(&d_got_out1, static_cast<size_t>(kTMax) * attn_local_q_dim * sizeof(float)), "got1", err) ||
            !check_cu(cudaMalloc(&d_topk1, static_cast<size_t>(kTMax) * index_topk * sizeof(int32_t)), "tk1", err) ||
            !check_cu(cudaMalloc(&d_ctrl1, 96 * sizeof(int32_t)), "ctrl1", err)) {
            cleanup(); return false;
        }

        // Fill shared_host AND resident res_cache identically across all 4 seqs x 8192 rows.
        auto * h_ptr = static_cast<uint8_t *>(shared_host);
        for (int32_t sq = 0; sq < kSeqs; ++sq) {
            for (int32_t p = 0; p < kLen; ++p) {
                make_fp8_row(h_ptr + (static_cast<int64_t>(sq) * kLen + p) * fp8_kv_row_bytes, sq, p, 0x12345678u);
            }
        }
        if (!check_cu(cudaSetDevice(dev0), "setdev0", err) ||
            !check_cu(cudaMemcpy(res_cache.kv_buf, shared_host, host_bytes, cudaMemcpyHostToDevice), "cp_res", err)) {
            cleanup(); return false;
        }

        // Prepare deterministic QKV inputs.
        std::vector<float> h_q(static_cast<size_t>(kTMax) * attn_local_qkv_dim);
        uint32_t rng = 0xCAFEBABEu;
        for (size_t i = 0; i < h_q.size(); ++i) {
            rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
            h_q[i] = (static_cast<float>(rng & 1023u) / 512.0f - 1.0f) * 0.5f;
        }
        if (!check_cu(cudaSetDevice(dev0), "setdev0", err) ||
            !check_cu(cudaMemcpy(d_q0, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice), "q0", err) ||
            !check_cu(cudaSetDevice(dev1), "setdev1", err) ||
            !check_cu(cudaMemcpy(d_q1, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice), "q1", err)) {
            cleanup(); return false;
        }

        auto check_bitwise = [&](int32_t T, const char * label) -> bool {
            std::vector<uint32_t> ref_v(static_cast<size_t>(T) * attn_local_q_dim);
            std::vector<uint32_t> g0_v(static_cast<size_t>(T) * attn_local_q_dim);
            std::vector<uint32_t> g1_v(static_cast<size_t>(T) * attn_local_q_dim);
            if (!check_cu(cudaSetDevice(dev0), "setdev0", err) ||
                !check_cu(cudaStreamSynchronize(s0), "sync0", err) ||
                !check_cu(cudaMemcpy(ref_v.data(), d_ref_out, ref_v.size() * 4, cudaMemcpyDeviceToHost), "d2h_ref", err) ||
                !check_cu(cudaMemcpy(g0_v.data(), d_got_out0, g0_v.size() * 4, cudaMemcpyDeviceToHost), "d2h_g0", err) ||
                !check_cu(cudaSetDevice(dev1), "setdev1", err) ||
                !check_cu(cudaStreamSynchronize(s1), "sync1", err) ||
                !check_cu(cudaMemcpy(g1_v.data(), d_got_out1, g1_v.size() * 4, cudaMemcpyDeviceToHost), "d2h_g1", err)) {
                return false;
            }
            if (std::memcmp(ref_v.data(), g0_v.data(), ref_v.size() * 4) != 0) {
                err = std::string("host-KV parity FAIL (card0 bitwise mismatch): ") + label;
                return false;
            }
            if (std::memcmp(ref_v.data(), g1_v.data(), ref_v.size() * 4) != 0) {
                err = std::string("host-KV parity FAIL (card1 bitwise mismatch): ") + label;
                return false;
            }
            return true;
        };

        // 1a. Multi-user U=4 (T=8, W=2, 4 distinct seqs) with tiny 64-set cache -> guaranteed evictions & overflows!
        // Run both Split-K AND BlockUnion (W=2) and check bitwise-exact parity vs resident VRAM!
        {
            constexpr int32_t U = 4, W = 2, T = 8;
            int32_t h_ctrl[96] = {};
            for (int32_t u = 0; u < U; ++u) {
                h_ctrl[u * 8 + 0] = 7900 + u * 30;
                h_ctrl[u * 8 + 1] = u; // seq_id = u
                h_ctrl[80 + u]    = u * W;
            }
            for (int32_t t = 0; t < T; ++t) {
                h_ctrl[64 + t] = t / W;
                h_ctrl[72 + t] = t % W;
            }
            std::vector<int32_t> h_tk(static_cast<size_t>(T) * index_topk);
            for (int32_t t = 0; t < T; ++t) {
                for (int32_t k = 0; k < index_topk; ++k) {
                    // Mix shared + disjoint positions across queries to stress dedup, hits, misses, and overflow!
                    h_tk[static_cast<size_t>(t) * index_topk + k] = (k * 3 + (t % 2) * 5 + (t / 2) * 17) % 7800;
                }
            }
            if (!check_cu(cudaSetDevice(dev0), "setdev0", err) ||
                !check_cu(cudaMemcpy(d_ctrl0, h_ctrl, sizeof(h_ctrl), cudaMemcpyHostToDevice), "ctrl0", err) ||
                !check_cu(cudaMemcpy(d_topk0, h_tk.data(), h_tk.size() * 4, cudaMemcpyHostToDevice), "tk0", err) ||
                !check_cu(cudaSetDevice(dev1), "setdev1", err) ||
                !check_cu(cudaMemcpy(d_ctrl1, h_ctrl, sizeof(h_ctrl), cudaMemcpyHostToDevice), "ctrl1", err) ||
                !check_cu(cudaMemcpy(d_topk1, h_tk.data(), h_tk.size() * 4, cudaMemcpyHostToDevice), "tk1", err)) {
                cleanup(); return false;
            }
            const int64_t kv_stride = static_cast<int64_t>(kLen) * fp8_kv_row_bytes;
            const int32_t ns        = sparse_mqa_workspace::max_splits;

            // Run 3 consecutive rounds (cold -> warm -> evicted) on Split-K!
            for (int32_t rd = 0; rd < 3; ++rd) {
                if (!check_cu(cudaSetDevice(dev0), "setdev0", err)) { cleanup(); return false; }
                mqa_split_tc_kernel<true, false><<<dim3(ns, T), 128, 0, s0>>>(
                    d_q0, attn_local_qkv_dim, res_cache.kv_buf, kv_stride, 0, 0, d_ctrl0, d_topk0,
                    ws0.part_m, ws0.part_l, ws0.part_o, ns);
                mqa_merge_kernel<<<dim3(attn_local_q_heads, T), 256, 0, s0>>>(
                    ws0.part_m, ws0.part_l, ws0.part_o, d_ref_out, ns, nullptr, nullptr, 0);

                launch_kv_host_lookup_gather_topk(host_cache0, ws0, d_topk0, T, 0, 0, d_ctrl0, nullptr, 0, 0, 0, s0);
                mqa_split_tc_kernel<true, true><<<dim3(ns, T), 128, 0, s0>>>(
                    d_q0, attn_local_qkv_dim, host_cache0.kv_buf, 0, 0, 0, d_ctrl0, ws0.kv_remap_idx,
                    ws0.part_m, ws0.part_l, ws0.part_o, ns, ws0.kv_overflow_buf, host_cache0.cache_rows);
                mqa_merge_kernel<<<dim3(attn_local_q_heads, T), 256, 0, s0>>>(
                    ws0.part_m, ws0.part_l, ws0.part_o, d_got_out0, ns, nullptr, nullptr, 0);

                if (!check_cu(cudaSetDevice(dev1), "setdev1", err)) { cleanup(); return false; }
                launch_kv_host_lookup_gather_topk(host_cache1, ws1, d_topk1, T, 0, 0, d_ctrl1, nullptr, 0, 0, 0, s1);
                mqa_split_tc_kernel<true, true><<<dim3(ns, T), 128, 0, s1>>>(
                    d_q1, attn_local_qkv_dim, host_cache1.kv_buf, 0, 0, 0, d_ctrl1, ws1.kv_remap_idx,
                    ws1.part_m, ws1.part_l, ws1.part_o, ns, ws1.kv_overflow_buf, host_cache1.cache_rows);
                mqa_merge_kernel<<<dim3(attn_local_q_heads, T), 256, 0, s1>>>(
                    ws1.part_m, ws1.part_l, ws1.part_o, d_got_out1, ns, nullptr, nullptr, 0);

                if (!check_bitwise(T, "U=4 W=2 Split-K tiny-cache eviction+overflow")) { cleanup(); return false; }
            }

            // Verify overflows actually triggered (proving the tiny-cache stress exercised overflow!)
            kv_cache_stats st0{};
            if (!host_cache0.read_stats(st0, err)) { cleanup(); return false; }
            if (st0.overflows == 0 || st0.misses == 0) {
                err = "host-KV parity FAIL: tiny 64-set stress test did not exercise overflow spill";
                cleanup(); return false;
            }

            // 1b. BlockUnion W=2 over the same U=4 tiny-cache!
            if (!check_cu(cudaSetDevice(dev0), "setdev0", err)) { cleanup(); return false; }
            ensure_union_smem_attrs(dev0);
            mqa_union_build_kernel<<<U, 1024, kUnionHtBytes, s0>>>(
                d_topk0, W, -1, d_ctrl0, ws0.union_idx, ws0.union_mask, ws0.union_cnt);
            mqa_attend_union_fp8_kernel<2, false><<<dim3(ns, U), 128, 0, s0>>>(
                d_q0, attn_local_qkv_dim, res_cache.kv_buf, kv_stride, 0, d_ctrl0,
                ws0.union_idx, ws0.union_mask, ws0.union_cnt, ws0.part_m, ws0.part_l, ws0.part_o, ns);
            mqa_merge_kernel<<<dim3(attn_local_q_heads, T), 256, 0, s0>>>(
                ws0.part_m, ws0.part_l, ws0.part_o, d_ref_out, ns, nullptr, nullptr, 0);

            launch_kv_host_lookup_gather_union(host_cache0, ws0, U, 0, d_ctrl0, s0);
            mqa_attend_union_fp8_kernel<2, true><<<dim3(ns, U), 128, 0, s0>>>(
                d_q0, attn_local_qkv_dim, host_cache0.kv_buf, 0, 0, d_ctrl0,
                ws0.kv_remap_idx, ws0.union_mask, ws0.union_cnt, ws0.part_m, ws0.part_l, ws0.part_o, ns,
                ws0.kv_overflow_buf, host_cache0.cache_rows);
            mqa_merge_kernel<<<dim3(attn_local_q_heads, T), 256, 0, s0>>>(
                ws0.part_m, ws0.part_l, ws0.part_o, d_got_out0, ns, nullptr, nullptr, 0);

            if (!check_cu(cudaSetDevice(dev1), "setdev1", err)) { cleanup(); return false; }
            ensure_union_smem_attrs(dev1);
            mqa_union_build_kernel<<<U, 1024, kUnionHtBytes, s1>>>(
                d_topk1, W, -1, d_ctrl1, ws1.union_idx, ws1.union_mask, ws1.union_cnt);
            launch_kv_host_lookup_gather_union(host_cache1, ws1, U, 0, d_ctrl1, s1);
            mqa_attend_union_fp8_kernel<2, true><<<dim3(ns, U), 128, 0, s1>>>(
                d_q1, attn_local_qkv_dim, host_cache1.kv_buf, 0, 0, d_ctrl1,
                ws1.kv_remap_idx, ws1.union_mask, ws1.union_cnt, ws1.part_m, ws1.part_l, ws1.part_o, ns,
                ws1.kv_overflow_buf, host_cache1.cache_rows);
            mqa_merge_kernel<<<dim3(attn_local_q_heads, T), 256, 0, s1>>>(
                ws1.part_m, ws1.part_l, ws1.part_o, d_got_out1, ns, nullptr, nullptr, 0);

            if (!check_bitwise(T, "U=4 W=2 BlockUnion tiny-cache eviction+overflow")) { cleanup(); return false; }
        }

        // 2. Coherence: write-through T=4 via kv_write_fp8_ds_mla_host_kernel on seq=1 pos=7680..7683,
        //    then invalidate_slot_from(1, 7680), rewrite new values at 7680..7683, verify bitwise match on BOTH cards,
        //    then reset_slot_cache(1) and overwrite pos=0..3, verify epoch invalidation prevents stale hits!
        {
            const int64_t kv_stride = static_cast<int64_t>(kLen) * fp8_kv_row_bytes;
            const int32_t seq = 1, p0 = 7680, T = 4;
            if (!host_cache0.invalidate_slot_from(seq, p0, s0, err) ||
                !host_cache1.invalidate_slot_from(seq, p0, s1, err)) {
                cleanup(); return false;
            }
            if (!check_cu(cudaSetDevice(dev0), "setdev0", err)) { cleanup(); return false; }
            kv_write_fp8_ds_mla_kernel<<<T, 256, 0, s0>>>(d_q0, res_cache.kv_buf, kv_stride, seq, p0, 0, nullptr);
            kv_cache_bump_gen_kernel<<<1, 32, 0, s0>>>(host_cache0.cache_meta);
            kv_write_fp8_ds_mla_host_kernel<<<T, 256, 0, s0>>>(
                d_q0, host_cache0.host_kv_dev, kv_stride, true,
                host_cache0.kv_buf, host_cache0.cache_tags, host_cache0.cache_pin_gen, host_cache0.cache_meta,
                host_cache0.cache_num_sets, seq, p0, 0, nullptr);
            if (!check_cu(cudaStreamSynchronize(s0), "sync0_w", err)) { cleanup(); return false; }

            if (!check_cu(cudaSetDevice(dev1), "setdev1", err)) { cleanup(); return false; }
            kv_cache_bump_gen_kernel<<<1, 32, 0, s1>>>(host_cache1.cache_meta);
            kv_write_fp8_ds_mla_host_kernel<<<T, 256, 0, s1>>>(
                d_q1, host_cache1.host_kv_dev, kv_stride, false,
                host_cache1.kv_buf, host_cache1.cache_tags, host_cache1.cache_pin_gen, host_cache1.cache_meta,
                host_cache1.cache_num_sets, seq, p0, 0, nullptr);

            // Reset slot 1 -> bumps epoch -> forces cache miss and fresh UVA read from host_kv_dev!
            if (!host_cache0.reset_slot_cache(seq, s0, err) || !host_cache1.reset_slot_cache(seq, s1, err)) {
                cleanup(); return false;
            }
            std::vector<int32_t> h_tk(static_cast<size_t>(T) * index_topk, -1);
            for (int32_t t = 0; t < T; ++t) {
                for (int32_t k = 0; k < 64; ++k) h_tk[static_cast<size_t>(t) * index_topk + k] = p0 - 60 + k;
            }
            if (!check_cu(cudaSetDevice(dev0), "setdev0", err) ||
                !check_cu(cudaMemcpy(d_topk0, h_tk.data(), h_tk.size() * 4, cudaMemcpyHostToDevice), "tk0", err) ||
                !check_cu(cudaSetDevice(dev1), "setdev1", err) ||
                !check_cu(cudaMemcpy(d_topk1, h_tk.data(), h_tk.size() * 4, cudaMemcpyHostToDevice), "tk1", err)) {
                cleanup(); return false;
            }
            const int32_t ns = 2;
            if (!check_cu(cudaSetDevice(dev0), "setdev0", err)) { cleanup(); return false; }
            mqa_split_tc_kernel<true, false><<<dim3(ns, T), 128, 0, s0>>>(
                d_q0, attn_local_qkv_dim, res_cache.kv_buf, kv_stride, seq, 0, nullptr, d_topk0,
                ws0.part_m, ws0.part_l, ws0.part_o, ns);
            mqa_merge_kernel<<<dim3(attn_local_q_heads, T), 256, 0, s0>>>(
                ws0.part_m, ws0.part_l, ws0.part_o, d_ref_out, ns, nullptr, nullptr, 0);
            launch_kv_host_lookup_gather_topk(host_cache0, ws0, d_topk0, T, seq, 0, nullptr, nullptr, 0, 0, 0, s0);
            mqa_split_tc_kernel<true, true><<<dim3(ns, T), 128, 0, s0>>>(
                d_q0, attn_local_qkv_dim, host_cache0.kv_buf, 0, seq, 0, nullptr, ws0.kv_remap_idx,
                ws0.part_m, ws0.part_l, ws0.part_o, ns, ws0.kv_overflow_buf, host_cache0.cache_rows);
            mqa_merge_kernel<<<dim3(attn_local_q_heads, T), 256, 0, s0>>>(
                ws0.part_m, ws0.part_l, ws0.part_o, d_got_out0, ns, nullptr, nullptr, 0);

            if (!check_cu(cudaSetDevice(dev1), "setdev1", err)) { cleanup(); return false; }
            launch_kv_host_lookup_gather_topk(host_cache1, ws1, d_topk1, T, seq, 0, nullptr, nullptr, 0, 0, 0, s1);
            mqa_split_tc_kernel<true, true><<<dim3(ns, T), 128, 0, s1>>>(
                d_q1, attn_local_qkv_dim, host_cache1.kv_buf, 0, seq, 0, nullptr, ws1.kv_remap_idx,
                ws1.part_m, ws1.part_l, ws1.part_o, ns, ws1.kv_overflow_buf, host_cache1.cache_rows);
            mqa_merge_kernel<<<dim3(attn_local_q_heads, T), 256, 0, s1>>>(
                ws1.part_m, ws1.part_l, ws1.part_o, d_got_out1, ns, nullptr, nullptr, 0);

            if (!check_bitwise(T, "7680 rewind + write-through + reset_slot epoch coherence")) { cleanup(); return false; }
        }

        // 3. Sparse prefill strip (T=32 at pos=4096) with self-chunk keys in ws.kv_prefill_stage!
        {
            constexpr int32_t T = 32, seq = 2, p0 = 4096;
            const int64_t kv_stride = static_cast<int64_t>(kLen) * fp8_kv_row_bytes;
            std::vector<int32_t> h_tk(static_cast<size_t>(T) * index_topk);
            for (int32_t t = 0; t < T; ++t) {
                for (int32_t k = 0; k < index_topk; ++k) {
                    h_tk[static_cast<size_t>(t) * index_topk + k] = (k < 32) ? (p0 + (k % (t + 1))) : ((k * 2) % p0);
                }
            }
            if (!check_cu(cudaSetDevice(dev0), "setdev0", err) ||
                !check_cu(cudaMemcpy(d_topk0, h_tk.data(), h_tk.size() * 4, cudaMemcpyHostToDevice), "tk0", err) ||
                !check_cu(cudaSetDevice(dev1), "setdev1", err) ||
                !check_cu(cudaMemcpy(d_topk1, h_tk.data(), h_tk.size() * 4, cudaMemcpyHostToDevice), "tk1", err)) {
                cleanup(); return false;
            }
            const int32_t ns = sparse_mqa_workspace::max_splits;
            if (!check_cu(cudaSetDevice(dev0), "setdev0", err)) { cleanup(); return false; }
            kv_write_fp8_ds_mla_kernel<<<T, 256, 0, s0>>>(d_q0, res_cache.kv_buf, kv_stride, seq, p0, 0, nullptr);
            mqa_split_tc_kernel<true, false><<<dim3(ns, T), 128, 0, s0>>>(
                d_q0, attn_local_qkv_dim, res_cache.kv_buf, kv_stride, seq, 0, nullptr, d_topk0,
                ws0.part_m, ws0.part_l, ws0.part_o, ns);
            mqa_merge_kernel<<<dim3(attn_local_q_heads, T), 256, 0, s0>>>(
                ws0.part_m, ws0.part_l, ws0.part_o, d_ref_out, ns, nullptr, nullptr, 0);

            kv_write_fp8_ds_mla_kernel<<<T, 256, 0, s0>>>(d_q0, ws0.kv_prefill_stage, 0, 0, 0, 0, nullptr);
            if (!check_cu(cudaMemcpyAsync(host_cache0.host_kv_host + seq * kv_stride + p0 * fp8_kv_row_bytes,
                                          ws0.kv_prefill_stage, static_cast<size_t>(T) * fp8_kv_row_bytes,
                                          cudaMemcpyDeviceToHost, s0), "pf_d2h", err)) {
                cleanup(); return false;
            }
            kv_cache_prefill_invalidate_kernel<<<1, 256, 0, s0>>>(
                host_cache0.cache_tags, host_cache0.cache_pin_gen, host_cache0.cache_meta, host_cache0.cache_num_sets, seq, p0, T);
            kv_cache_bump_gen_kernel<<<1, 32, 0, s0>>>(host_cache0.cache_meta);
            kv_cache_prefill_insert_kernel<<<(T + 3) / 4, 128, 0, s0>>>(
                ws0.kv_prefill_stage, host_cache0.kv_buf, host_cache0.cache_tags, host_cache0.cache_pin_gen,
                host_cache0.cache_meta, host_cache0.cache_num_sets, seq, p0, T);
            launch_kv_host_lookup_gather_topk(host_cache0, ws0, d_topk0, T, seq, 0, nullptr,
                                              ws0.kv_prefill_stage, seq, p0, T, s0);
            mqa_split_tc_kernel<true, true><<<dim3(ns, T), 128, 0, s0>>>(
                d_q0, attn_local_qkv_dim, host_cache0.kv_buf, 0, seq, 0, nullptr, ws0.kv_remap_idx,
                ws0.part_m, ws0.part_l, ws0.part_o, ns, ws0.kv_overflow_buf, host_cache0.cache_rows);
            mqa_merge_kernel<<<dim3(attn_local_q_heads, T), 256, 0, s0>>>(
                ws0.part_m, ws0.part_l, ws0.part_o, d_got_out0, ns, nullptr, nullptr, 0);

            if (!check_cu(cudaSetDevice(dev1), "setdev1", err)) { cleanup(); return false; }
            kv_write_fp8_ds_mla_kernel<<<T, 256, 0, s1>>>(d_q1, ws1.kv_prefill_stage, 0, 0, 0, 0, nullptr);
            kv_cache_prefill_invalidate_kernel<<<1, 256, 0, s1>>>(
                host_cache1.cache_tags, host_cache1.cache_pin_gen, host_cache1.cache_meta, host_cache1.cache_num_sets, seq, p0, T);
            kv_cache_bump_gen_kernel<<<1, 32, 0, s1>>>(host_cache1.cache_meta);
            kv_cache_prefill_insert_kernel<<<(T + 3) / 4, 128, 0, s1>>>(
                ws1.kv_prefill_stage, host_cache1.kv_buf, host_cache1.cache_tags, host_cache1.cache_pin_gen,
                host_cache1.cache_meta, host_cache1.cache_num_sets, seq, p0, T);
            launch_kv_host_lookup_gather_topk(host_cache1, ws1, d_topk1, T, seq, 0, nullptr,
                                              ws1.kv_prefill_stage, seq, p0, T, s1);
            mqa_split_tc_kernel<true, true><<<dim3(ns, T), 128, 0, s1>>>(
                d_q1, attn_local_qkv_dim, host_cache1.kv_buf, 0, seq, 0, nullptr, ws1.kv_remap_idx,
                ws1.part_m, ws1.part_l, ws1.part_o, ns, ws1.kv_overflow_buf, host_cache1.cache_rows);
            mqa_merge_kernel<<<dim3(attn_local_q_heads, T), 256, 0, s1>>>(
                ws1.part_m, ws1.part_l, ws1.part_o, d_got_out1, ns, nullptr, nullptr, 0);

            if (!check_bitwise(T, "T=32 sparse prefill strip w/ self-chunk prefill_stage")) { cleanup(); return false; }
        }
        cleanup();
    }

    // --- Test 4: High-offset 512K (4 x 512K = 1,056 MiB host buffer, seq=3 pos=524,280..524,287, >1 GiB offset) ---
    {
        constexpr int32_t kSeqs  = 4;
        constexpr int32_t kLen   = 524288;
        constexpr int32_t kSeq   = 3;
        constexpr int32_t kPos0  = 524280;
        constexpr int32_t kT     = 8;
        const size_t host_bytes  = static_cast<size_t>(kSeqs) * kLen * fp8_kv_row_bytes; // 1,056 MiB!
        const int64_t kv_stride  = static_cast<int64_t>(kLen) * fp8_kv_row_bytes;

        void * shared_host = nullptr;
        if (!host_kv_alloc_pinned(host_bytes, &shared_host, err)) return false;

        sparse_mqa_cache hc0, hc1;
        sparse_mqa_workspace ws0, ws1;
        cudaStream_t s0 = nullptr, s1 = nullptr;
        float * d_q0 = nullptr; float * d_q1 = nullptr;
        float * d_o0 = nullptr; float * d_o1 = nullptr;
        int32_t * d_tk0 = nullptr; int32_t * d_tk1 = nullptr;

        auto cleanup512 = [&]() {
            if (dev0 >= 0) {
                (void) cudaSetDevice(dev0);
                if (d_q0) (void) cudaFree(d_q0);
                if (d_o0) (void) cudaFree(d_o0);
                if (d_tk0) (void) cudaFree(d_tk0);
                if (s0) (void) cudaStreamDestroy(s0);
            }
            if (dev1 >= 0) {
                (void) cudaSetDevice(dev1);
                if (d_q1) (void) cudaFree(d_q1);
                if (d_o1) (void) cudaFree(d_o1);
                if (d_tk1) (void) cudaFree(d_tk1);
                if (s1) (void) cudaStreamDestroy(s1);
            }
            hc0.release(); hc1.release(); ws0.release(); ws1.release();
            host_kv_free_pinned(shared_host);
        };

        if (!hc0.init_host_kv(dev0, kSeqs, kLen, /*num_sets=*/128, shared_host, /*writer=*/true, err) ||
            !hc1.init_host_kv(dev1, kSeqs, kLen, /*num_sets=*/128, shared_host, /*writer=*/false, err) ||
            !ws0.init(dev0, kT, kLen, err, /*enable_host_kv_scratch=*/true) ||
            !ws1.init(dev1, kT, kLen, err, /*enable_host_kv_scratch=*/true)) {
            cleanup512(); return false;
        }
        if (!check_cu(cudaSetDevice(dev0), "setdev0", err) ||
            !check_cu(cudaStreamCreateWithFlags(&s0, cudaStreamNonBlocking), "s0", err) ||
            !check_cu(cudaMalloc(&d_q0, static_cast<size_t>(kT) * attn_local_qkv_dim * 4), "q0", err) ||
            !check_cu(cudaMalloc(&d_o0, static_cast<size_t>(kT) * attn_local_q_dim * 4), "o0", err) ||
            !check_cu(cudaMalloc(&d_tk0, static_cast<size_t>(kT) * index_topk * 4), "tk0", err) ||
            !check_cu(cudaSetDevice(dev1), "setdev1", err) ||
            !check_cu(cudaStreamCreateWithFlags(&s1, cudaStreamNonBlocking), "s1", err) ||
            !check_cu(cudaMalloc(&d_q1, static_cast<size_t>(kT) * attn_local_qkv_dim * 4), "q1", err) ||
            !check_cu(cudaMalloc(&d_o1, static_cast<size_t>(kT) * attn_local_q_dim * 4), "o1", err) ||
            !check_cu(cudaMalloc(&d_tk1, static_cast<size_t>(kT) * index_topk * 4), "tk1", err)) {
            cleanup512(); return false;
        }

        // Write 8 rows at seq=3, pos=524,280..524,287 on Card 0 ONLY (with __threadfence_system),
        // sync Card 0, then reset Card 1's cache so Card 1 MUST UVA-gather from shared_host > 1 GiB offset!
        std::vector<float> h_q(static_cast<size_t>(kT) * attn_local_qkv_dim);
        uint32_t rng = 0xDEADBEEFu;
        for (size_t i = 0; i < h_q.size(); ++i) {
            rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
            h_q[i] = (static_cast<float>(rng & 1023u) / 512.0f - 1.0f) * 0.4f;
        }
        std::vector<int32_t> h_tk(static_cast<size_t>(kT) * index_topk, -1);
        for (int32_t t = 0; t < kT; ++t) {
            for (int32_t k = 0; k <= t; ++k) h_tk[static_cast<size_t>(t) * index_topk + k] = kPos0 + k;
        }
        if (!check_cu(cudaSetDevice(dev0), "setdev0", err) ||
            !check_cu(cudaMemcpy(d_q0, h_q.data(), h_q.size() * 4, cudaMemcpyHostToDevice), "q0", err) ||
            !check_cu(cudaMemcpy(d_tk0, h_tk.data(), h_tk.size() * 4, cudaMemcpyHostToDevice), "tk0", err) ||
            !check_cu(cudaSetDevice(dev1), "setdev1", err) ||
            !check_cu(cudaMemcpy(d_q1, h_q.data(), h_q.size() * 4, cudaMemcpyHostToDevice), "q1", err) ||
            !check_cu(cudaMemcpy(d_tk1, h_tk.data(), h_tk.size() * 4, cudaMemcpyHostToDevice), "tk1", err)) {
            cleanup512(); return false;
        }

        if (!check_cu(cudaSetDevice(dev0), "setdev0", err)) { cleanup512(); return false; }
        kv_cache_bump_gen_kernel<<<1, 32, 0, s0>>>(hc0.cache_meta);
        kv_write_fp8_ds_mla_host_kernel<<<kT, 256, 0, s0>>>(
            d_q0, hc0.host_kv_dev, kv_stride, true,
            hc0.kv_buf, hc0.cache_tags, hc0.cache_pin_gen, hc0.cache_meta,
            hc0.cache_num_sets, kSeq, kPos0, 0, nullptr);
        launch_kv_host_lookup_gather_topk(hc0, ws0, d_tk0, kT, kSeq, 0, nullptr, nullptr, 0, 0, 0, s0);
        mqa_split_tc_kernel<true, true><<<dim3(1, kT), 128, 0, s0>>>(
            d_q0, attn_local_qkv_dim, hc0.kv_buf, 0, kSeq, 0, nullptr, ws0.kv_remap_idx,
            ws0.part_m, ws0.part_l, ws0.part_o, 1, ws0.kv_overflow_buf, hc0.cache_rows);
        mqa_merge_kernel<<<dim3(attn_local_q_heads, kT), 256, 0, s0>>>(
            ws0.part_m, ws0.part_l, ws0.part_o, d_o0, 1, nullptr, nullptr, 0);
        if (!check_cu(cudaStreamSynchronize(s0), "sync0_512k", err)) { cleanup512(); return false; }

        // Card 1 does NOT write — it strictly UVA-gathers Card 0's 524,280..524,287 rows from host_kv_dev!
        if (!check_cu(cudaSetDevice(dev1), "setdev1", err)) { cleanup512(); return false; }
        launch_kv_host_lookup_gather_topk(hc1, ws1, d_tk1, kT, kSeq, 0, nullptr, nullptr, 0, 0, 0, s1);
        mqa_split_tc_kernel<true, true><<<dim3(1, kT), 128, 0, s1>>>(
            d_q1, attn_local_qkv_dim, hc1.kv_buf, 0, kSeq, 0, nullptr, ws1.kv_remap_idx,
            ws1.part_m, ws1.part_l, ws1.part_o, 1, ws1.kv_overflow_buf, hc1.cache_rows);
        mqa_merge_kernel<<<dim3(attn_local_q_heads, kT), 256, 0, s1>>>(
            ws1.part_m, ws1.part_l, ws1.part_o, d_o1, 1, nullptr, nullptr, 0);
        if (!check_cu(cudaStreamSynchronize(s1), "sync1_512k", err)) { cleanup512(); return false; }

        std::vector<uint32_t> o0(static_cast<size_t>(kT) * attn_local_q_dim);
        std::vector<uint32_t> o1(static_cast<size_t>(kT) * attn_local_q_dim);
        if (!check_cu(cudaSetDevice(dev0), "setdev0", err) ||
            !check_cu(cudaMemcpy(o0.data(), d_o0, o0.size() * 4, cudaMemcpyDeviceToHost), "d2h_o0", err) ||
            !check_cu(cudaSetDevice(dev1), "setdev1", err) ||
            !check_cu(cudaMemcpy(o1.data(), d_o1, o1.size() * 4, cudaMemcpyDeviceToHost), "d2h_o1", err)) {
            cleanup512(); return false;
        }
        if (std::memcmp(o0.data(), o1.data(), o0.size() * 4) != 0) {
            err = "host-KV parity FAIL: 512K high-offset dev0->dev1 UVA coherence mismatch";
            cleanup512(); return false;
        }
        cleanup512();
    }

    return true;
}

} // namespace fn::mnfl::kernels
