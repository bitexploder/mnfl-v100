#include "fn/mnfl/kernels/wide_residual.h"

#include "fn/mnfl/kernels/qpn_mma.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <string>

namespace fn::mnfl {

namespace {

bool ck(cudaError_t rc, const char * op, std::string & err) {
    if (rc == cudaSuccess) {
        return true;
    }
    err = std::string("wide_residual: ") + op + ": " + cudaGetErrorString(rc);
    return false;
}

__device__ __forceinline__ float bf16_to_f32_dev(uint16_t bits) {
    return __uint_as_float(static_cast<uint32_t>(bits) << 16);
}

__device__ __forceinline__ uint16_t f32_to_bf16_rne_dev(float x) {
    uint32_t u = __float_as_uint(x);
    if ((u & 0x7f800000u) == 0x7f800000u && (u & 0x007fffffu) != 0u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

__device__ __forceinline__ float round_bf16_dev(float x) {
    return bf16_to_f32_dev(f32_to_bf16_rne_dev(x));
}

__device__ __forceinline__ float sigmoid_f32(float x) {
    return __fdiv_rn(1.0f, 1.0f + expf(-x));
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int32_t off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ float block_sum_256(float v, float * smem_warps) {
    const int32_t lane = static_cast<int32_t>(threadIdx.x & 31);
    const int32_t warp = static_cast<int32_t>(threadIdx.x >> 5);
    v = warp_sum(v);
    if (lane == 0) {
        smem_warps[warp] = v;
    }
    __syncthreads();
    float tot = (threadIdx.x < 8) ? smem_warps[threadIdx.x] : 0.0f;
    if (warp == 0) {
        tot = warp_sum(tot);
        if (lane == 0) {
            smem_warps[0] = tot;
        }
    }
    __syncthreads();
    return smem_warps[0];
}

__device__ __forceinline__ uint32_t block_max_u32_256(uint32_t v, uint32_t * smem_warps) {
    const int32_t lane = static_cast<int32_t>(threadIdx.x & 31);
    const int32_t warp = static_cast<int32_t>(threadIdx.x >> 5);
#pragma unroll
    for (int32_t off = 16; off > 0; off >>= 1) {
        const uint32_t o = __shfl_xor_sync(0xffffffffu, v, off);
        if (o > v) v = o;
    }
    if (lane == 0) {
        smem_warps[warp] = v;
    }
    __syncthreads();
    uint32_t tot = (threadIdx.x < 8) ? smem_warps[threadIdx.x] : 0u;
    if (warp == 0) {
#pragma unroll
        for (int32_t off = 4; off > 0; off >>= 1) {
            const uint32_t o = __shfl_xor_sync(0xffffffffu, tot, off);
            if (o > tot) tot = o;
        }
        if (lane == 0) {
            smem_warps[0] = tot;
        }
    }
    __syncthreads();
    return smem_warps[0];
}

__global__ void embed_local_f32_kernel(int32_t tp_rank, const uint16_t * __restrict__ tok_emb_f16,
                                       const int32_t * __restrict__ token_ids, int32_t n_tokens,
                                       float * __restrict__ out) {
    const int32_t t = static_cast<int32_t>(blockIdx.x);
    if (t >= n_tokens) {
        return;
    }
    const int32_t id    = token_ids[t];
    const int32_t base  = tp_rank * vocab_half;
    const bool    owned = (id >= base && id < base + vocab_half);
    const uint4 * row4  = owned ? reinterpret_cast<const uint4 *>(tok_emb_f16 + static_cast<int64_t>(id - base) * dim)
                                : nullptr;
    float4 * dst4 = reinterpret_cast<float4 *>(out + static_cast<int64_t>(t) * dim);

    // dim = 3072 = 384 x 8 FP16s; 256 threads handle 1 or 2 uint4s each via hardware __half22float2!
    constexpr int32_t kVec8 = dim / 8;
    for (int32_t v = static_cast<int32_t>(threadIdx.x); v < kVec8; v += static_cast<int32_t>(blockDim.x)) {
        if (owned) {
            const uint4 u   = __ldg(row4 + v);
            const float2 f0 = __half22float2(*reinterpret_cast<const __half2 *>(&u.x));
            const float2 f1 = __half22float2(*reinterpret_cast<const __half2 *>(&u.y));
            const float2 f2 = __half22float2(*reinterpret_cast<const __half2 *>(&u.z));
            const float2 f3 = __half22float2(*reinterpret_cast<const __half2 *>(&u.w));
            dst4[2 * v + 0] = make_float4(f0.x, f0.y, f1.x, f1.y);
            dst4[2 * v + 1] = make_float4(f2.x, f2.y, f3.x, f3.y);
        } else {
            dst4[2 * v + 0] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            dst4[2 * v + 1] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }
}

template <bool BF16_STREAM>
__global__ void streams_init_from_embed_kernel(const float * __restrict__ embed, int32_t n_tokens,
                                               void * __restrict__ streams_out) {
    const int32_t t = static_cast<int32_t>(blockIdx.x);
    if (t >= n_tokens) {
        return;
    }
    const float * src = embed + static_cast<int64_t>(t) * dim;
    for (int32_t d = static_cast<int32_t>(threadIdx.x); d < dim; d += static_cast<int32_t>(blockDim.x)) {
        const float v = src[d];
        if constexpr (BF16_STREAM) {
            const uint16_t bv = f32_to_bf16_rne_dev(v);
            uint16_t * dst = static_cast<uint16_t *>(streams_out) + static_cast<int64_t>(t) * wide_dim;
            dst[d]           = bv;
            dst[dim + d]     = bv;
            dst[2 * dim + d] = bv;
        } else {
            float * dst = static_cast<float *>(streams_out) + static_cast<int64_t>(t) * wide_dim;
            dst[d]           = v;
            dst[dim + d]     = v;
            dst[2 * dim + d] = v;
        }
    }
}

// Fused 3-stream Wide Residual: optional WRITE (+ extra_update), READ1+RMSNorm, optional READ2+RMSNorm.
// 1 CTA (256 threads) per token; each thread handles 12 elements (3072 / 256 = 12), STACK:0 LOCAL:0.
template <bool BF16_STREAM, bool DO_WRITE, bool DO_EXTRA, bool DO_READ1, bool DO_READ2>
__global__ __launch_bounds__(256, 2) void wide_residual_step_kernel(
    const void * __restrict__ streams_in, void * __restrict__ streams_out,
    const float * __restrict__ update, const float * __restrict__ extra_update,
    const float * __restrict__ write_logit, const float * __restrict__ retention_logit,
    const float * __restrict__ read1_logit, const float * __restrict__ norm1_w, float * __restrict__ out1,
    const float * __restrict__ read2_logit, const float * __restrict__ norm2_w, float * __restrict__ out2,
    uint32_t * __restrict__ max_abs_bits, int32_t n_tokens, float eps, float max_forget,
    bool cast_read_factor_bf16) {
    __shared__ float s_warps[8];
    const int32_t t = static_cast<int32_t>(blockIdx.x);
    if (t >= n_tokens) {
        return;
    }

    constexpr int32_t kElems = dim / 256; // 12
    const int32_t     tid    = static_cast<int32_t>(threadIdx.x);

    float w_fac[3];
    float r_fac[3];
    float rd1[3];
    float rd2[3];
#pragma unroll
    for (int32_t s = 0; s < 3; ++s) {
        if constexpr (DO_WRITE) {
            w_fac[s] = 2.0f * sigmoid_f32(write_logit[s]);
            // CRITICAL : negated -retention_logit[s]!
            r_fac[s] = 1.0f - max_forget * sigmoid_f32(-retention_logit[s]);
        } else {
            w_fac[s] = 0.0f;
            r_fac[s] = 1.0f;
        }
        if constexpr (DO_READ1) {
            const float f = sigmoid_f32(read1_logit[s]);
            rd1[s] = cast_read_factor_bf16 ? round_bf16_dev(f) : f;
        } else {
            rd1[s] = 0.0f;
        }
        if constexpr (DO_READ2) {
            const float f = sigmoid_f32(read2_logit[s]);
            rd2[s] = cast_read_factor_bf16 ? round_bf16_dev(f) : f;
        } else {
            rd2[s] = 0.0f;
        }
    }

    float mix1[kElems];
    float mix2[kElems];
    float sq1 = 0.0f;
    float sq2 = 0.0f;
    float local_max_abs = 0.0f;

    const int64_t s_base = static_cast<int64_t>(t) * wide_dim;
    const int64_t u_base = static_cast<int64_t>(t) * dim;

#pragma unroll
    for (int32_t i = 0; i < kElems; ++i) {
        const int32_t d = tid + i * 256;
        float upd = 0.0f;
        if constexpr (DO_WRITE) {
            upd = update[u_base + d];
            if constexpr (DO_EXTRA) {
                upd += extra_update[u_base + d];
            }
        }
        float m1 = 0.0f;
        float m2 = 0.0f;
#pragma unroll
        for (int32_t s = 0; s < 3; ++s) {
            const int64_t idx = s_base + static_cast<int64_t>(s) * dim + d;
            float xs = 0.0f;
            if constexpr (BF16_STREAM) {
                xs = bf16_to_f32_dev(static_cast<const uint16_t *>(streams_in)[idx]);
            } else {
                xs = static_cast<const float *>(streams_in)[idx];
            }
            if constexpr (DO_WRITE) {
                xs = upd * w_fac[s] + xs * r_fac[s];
                if constexpr (BF16_STREAM) {
                    const uint16_t b = f32_to_bf16_rne_dev(xs);
                    static_cast<uint16_t *>(streams_out)[idx] = b;
                    xs = bf16_to_f32_dev(b);
                } else {
                    static_cast<float *>(streams_out)[idx] = xs;
                }
            }
            if (max_abs_bits != nullptr) {
                local_max_abs = fmaxf(local_max_abs, fabsf(xs));
            }
            if constexpr (DO_READ1) {
                m1 += rd1[s] * xs;
            }
            if constexpr (DO_READ2) {
                m2 += rd2[s] * xs;
            }
        }
        if constexpr (DO_READ1) {
            if constexpr (BF16_STREAM) {
                m1 = round_bf16_dev(m1);
            }
            mix1[i] = m1;
            sq1 += m1 * m1;
        }
        if constexpr (DO_READ2) {
            if constexpr (BF16_STREAM) {
                m2 = round_bf16_dev(m2);
            }
            mix2[i] = m2;
            sq2 += m2 * m2;
        }
    }

    if (max_abs_bits != nullptr) {
        float wmax = local_max_abs;
#pragma unroll
        for (int32_t off = 16; off > 0; off >>= 1) {
            wmax = fmaxf(wmax, __shfl_xor_sync(0xffffffffu, wmax, off));
        }
        if ((tid & 31) == 0) {
            atomicMax(max_abs_bits, __float_as_uint(wmax));
        }
    }

    if constexpr (DO_READ1) {
        const float sum_sq = block_sum_256(sq1, s_warps);
        const float rstd   = rsqrtf(sum_sq / static_cast<float>(dim) + eps);
        float * dst1       = out1 + u_base;
#pragma unroll
        for (int32_t i = 0; i < kElems; ++i) {
            const int32_t d = tid + i * 256;
            dst1[d]         = mix1[i] * rstd * __ldg(norm1_w + d);
        }
    }
    if constexpr (DO_READ2) {
        const float sum_sq = block_sum_256(sq2, s_warps);
        const float rstd   = rsqrtf(sum_sq / static_cast<float>(dim) + eps);
        float * dst2       = out2 + u_base;
#pragma unroll
        for (int32_t i = 0; i < kElems; ++i) {
            const int32_t d = tid + i * 256;
            dst2[d]         = mix2[i] * rstd * __ldg(norm2_w + d);
        }
    }
}

__global__ __launch_bounds__(256, 2) void rms_norm_f32_kernel(
    const float * __restrict__ x, const float * __restrict__ weight_f32,
    int32_t n_tokens, int32_t hidden_dim, float eps, float * __restrict__ out,
    int32_t out_col_offset, int32_t out_col_count,
    uint16_t * __restrict__ qpn_fp16, float * __restrict__ qpn_scale) {
    __shared__ float s_warps[8];
    const int32_t t = static_cast<int32_t>(blockIdx.x);
    if (t >= n_tokens) {
        return;
    }
    const int32_t tid  = static_cast<int32_t>(threadIdx.x);
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;
    const float * src  = x + static_cast<int64_t>(t) * hidden_dim;
    const int32_t ocol = (out_col_count > 0) ? out_col_count : hidden_dim;
    float *       dst  = (out != nullptr) ? (out + static_cast<int64_t>(t) * ocol) : nullptr;

    float    sq   = 0.0f;
    uint32_t rmax = 0u;
    for (int32_t d = tid; d < hidden_dim; d += 256) {
        const float v = src[d];
        sq += v * v;
        if (qpn_fp16 != nullptr && d >= out_col_offset && d < out_col_offset + ocol) {
            const uint32_t u = __float_as_uint(v * __ldg(weight_f32 + d)) & 0x7fffffffu;
            if (u > rmax) rmax = u;
        }
    }
    const float sum_sq = block_sum_256(sq, s_warps);
    const float rstd   = rsqrtf(sum_sq / static_cast<float>(hidden_dim) + eps);
    float       x_enc  = 1.0f;
    if (qpn_fp16 != nullptr) {
        const uint32_t bmax = block_max_u32_256(rmax, reinterpret_cast<uint32_t *>(s_warps));
        const uint32_t amax = __float_as_uint(__uint_as_float(bmax) * rstd) & 0x7fffffffu;
        float          x_sc = 1.0f;
        qpn::qpn_row_scale_from_max(amax, x_enc, x_sc);
        if (tid == 0) {
            qpn_scale[t] = x_sc;
            if (t == 0) {
                for (int32_t u = n_tokens; u < qpn::kMaxTokens; ++u) {
                    qpn_scale[u] = 0.0f;
                }
            }
        }
    }

    const int32_t n_g = ocol >> 5;
    for (int32_t g = warp; g < n_g; g += 8) {
        const int32_t loc = (g << 5) + lane;
        const int32_t d   = out_col_offset + loc;
        const float   v   = src[d] * rstd * __ldg(weight_f32 + d);
        if (dst != nullptr) {
            dst[loc] = v;
        }
        if (qpn_fp16 != nullptr) {
            qpn::qpn_write_row_elem(v, x_enc, g, t, lane, false, qpn_fp16);
        }
    }
}

template <bool HAS_EXTRA, bool STORE_RES>
__global__ __launch_bounds__(256, 2) void residual_add_rms_norm_f32_kernel(
    const float * __restrict__ residual, const float * __restrict__ delta, const float * __restrict__ extra_delta,
    const float * __restrict__ weight_f32, int32_t n_tokens, int32_t hidden_dim, float eps,
    float * __restrict__ res_out, float * __restrict__ norm_out,
    uint16_t * __restrict__ qpn_fp16, float * __restrict__ qpn_scale) {
    __shared__ float s_warps[8];
    const int32_t t = static_cast<int32_t>(blockIdx.x);
    if (t >= n_tokens) {
        return;
    }
    const int32_t tid  = static_cast<int32_t>(threadIdx.x);
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;
    const int64_t base = static_cast<int64_t>(t) * hidden_dim;
    float    sq   = 0.0f;
    uint32_t rmax = 0u;
    for (int32_t d = tid; d < hidden_dim; d += 256) {
        float v = residual[base + d] + delta[base + d];
        if constexpr (HAS_EXTRA) {
            v += extra_delta[base + d];
        }
        if constexpr (STORE_RES) {
            res_out[base + d] = v;
        }
        sq += v * v;
        if (qpn_fp16 != nullptr) {
            const uint32_t u = __float_as_uint(v * __ldg(weight_f32 + d)) & 0x7fffffffu;
            if (u > rmax) rmax = u;
        }
    }
    const float sum_sq = block_sum_256(sq, s_warps);
    const float rstd   = rsqrtf(sum_sq / static_cast<float>(hidden_dim) + eps);
    float       x_enc  = 1.0f;
    if (qpn_fp16 != nullptr) {
        const uint32_t bmax = block_max_u32_256(rmax, reinterpret_cast<uint32_t *>(s_warps));
        const uint32_t amax = __float_as_uint(__uint_as_float(bmax) * rstd) & 0x7fffffffu;
        float          x_sc = 1.0f;
        qpn::qpn_row_scale_from_max(amax, x_enc, x_sc);
        if (tid == 0) {
            qpn_scale[t] = x_sc;
            if (t == 0) {
                for (int32_t u = n_tokens; u < qpn::kMaxTokens; ++u) {
                    qpn_scale[u] = 0.0f;
                }
            }
        }
    }

    const int32_t n_g = hidden_dim >> 5;
    for (int32_t g = warp; g < n_g; g += 8) {
        const int32_t d = (g << 5) + lane;
        float         v = 0.0f;
        if constexpr (STORE_RES) {
            v = res_out[base + d];
        } else {
            v = residual[base + d] + delta[base + d];
            if constexpr (HAS_EXTRA) {
                v += extra_delta[base + d];
            }
        }
        const float nv = v * rstd * __ldg(weight_f32 + d);
        if (norm_out != nullptr) {
            norm_out[base + d] = nv;
        }
        if (qpn_fp16 != nullptr) {
            qpn::qpn_write_row_elem(nv, x_enc, g, t, lane, false, qpn_fp16);
        }
    }
}

// Hardware FP16 + per-token E8M0 PP2 boundary pack (1 CTA = 256 threads per token, 36 elems/thread).
__global__ __launch_bounds__(256, 2) void streams_pack_f16_e8m0_kernel(
    const float * __restrict__ src, uint16_t * __restrict__ dst_h, uint32_t * __restrict__ dst_eb, int32_t n_tokens) {
    __shared__ uint32_t s_wmax[8];
    const int32_t t = static_cast<int32_t>(blockIdx.x);
    if (t >= n_tokens) return;
    const int32_t tid  = static_cast<int32_t>(threadIdx.x);
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;

    const float4 * s4 = reinterpret_cast<const float4 *>(src + static_cast<int64_t>(t) * wide_dim);
    uint32_t m = 0u;
    constexpr int32_t kVec4 = wide_dim / 4; // 2304
    for (int32_t i = tid; i < kVec4; i += 256) {
        const float4 v = __ldg(s4 + i);
        m = max(m, __float_as_uint(v.x) & 0x7fffffffu);
        m = max(m, __float_as_uint(v.y) & 0x7fffffffu);
        m = max(m, __float_as_uint(v.z) & 0x7fffffffu);
        m = max(m, __float_as_uint(v.w) & 0x7fffffffu);
    }
#pragma unroll
    for (int32_t off = 16; off > 0; off >>= 1) {
        m = max(m, __shfl_xor_sync(0xffffffffu, m, off));
    }
    if (lane == 0) s_wmax[warp] = m;
    __syncthreads();
    if (warp == 0) {
        uint32_t bm = (lane < 8) ? s_wmax[lane] : 0u;
#pragma unroll
        for (int32_t off = 4; off > 0; off >>= 1) {
            bm = max(bm, __shfl_xor_sync(0xffffffffu, bm, off));
        }
        if (lane == 0) {
            int32_t eb = 127;
            const int32_t max_exp = static_cast<int32_t>(bm >> 23);
            if (bm != 0u && max_exp < 255) {
                const int32_t want = max_exp - 13;
                eb = want < 1 ? 1 : (want > 253 ? 253 : want);
            }
            s_wmax[0] = static_cast<uint32_t>(eb);
            dst_eb[t] = static_cast<uint32_t>(eb);
        }
    }
    __syncthreads();
    const int32_t eb  = static_cast<int32_t>(s_wmax[0]);
    const float   enc = __int_as_float((254 - eb) << 23);

    uint2 * d2 = reinterpret_cast<uint2 *>(dst_h + static_cast<int64_t>(t) * wide_dim);
    for (int32_t i = tid; i < kVec4; i += 256) {
        const float4  v   = __ldg(s4 + i);
        const __half2 h01 = __floats2half2_rn(v.x * enc, v.y * enc);
        const __half2 h23 = __floats2half2_rn(v.z * enc, v.w * enc);
        uint2 out2;
        out2.x = *reinterpret_cast<const uint32_t *>(&h01);
        out2.y = *reinterpret_cast<const uint32_t *>(&h23);
        d2[i]  = out2;
    }
}

__global__ __launch_bounds__(256, 2) void streams_unpack_f16_e8m0_kernel(
    const uint16_t * __restrict__ src_h, const uint32_t * __restrict__ src_eb, float * __restrict__ dst, int32_t n_tokens) {
    const int32_t t = static_cast<int32_t>(blockIdx.x);
    if (t >= n_tokens) return;
    const float sc = __int_as_float(static_cast<int32_t>(src_eb[t]) << 23);
    const uint2 * s2 = reinterpret_cast<const uint2 *>(src_h + static_cast<int64_t>(t) * wide_dim);
    float4 *      d4 = reinterpret_cast<float4 *>(dst + static_cast<int64_t>(t) * wide_dim);
    constexpr int32_t kVec4 = wide_dim / 4; // 2304
    for (int32_t i = static_cast<int32_t>(threadIdx.x); i < kVec4; i += 256) {
        const uint2  u   = __ldg(s2 + i);
        const float2 f01 = __half22float2(*reinterpret_cast<const __half2 *>(&u.x));
        const float2 f23 = __half22float2(*reinterpret_cast<const __half2 *>(&u.y));
        d4[i]            = make_float4(f01.x * sc, f01.y * sc, f23.x * sc, f23.y * sc);
    }
}

// Multi-CTA (12 CTAs/token x 256 threads = 1 elem/thread) F32 wide residual step for 1 <= T <= 8.
// With __launch_bounds__(256, 4), up to 288 CTAs fit simultaneously across 72 V100 SMs (max grid 96 <= 288) ->
// 100% co-resident, deadlock-free for BOTH L2 barrier AND fused Sentinel P2P BAR polling, 100% Graph-safe!
struct wide_barrier_state {
    uint32_t epoch[8];
    uint32_t arrived[2][8];
    float    sq1[2][8];
    float    sq2[2][8];
    uint32_t max1[2][8];
    uint32_t max2[2][8];
};

constexpr int32_t  kWideMaxDevices  = 8;
constexpr int32_t  kWideMultiCtas   = dim / 256; // 12
constexpr uint32_t kP2pSentinel     = 0xffffffffu;
constexpr uint32_t kP2pCanonicalNaN = 0x7fc00000u;
constexpr uint64_t kP2pSpinLimit    = uint64_t{1} << 32;

__device__ __forceinline__ uint32_t canonical_f32_p2p(float v) {
    return (v != v) ? kP2pCanonicalNaN : __float_as_uint(v);
}

__device__ __forceinline__ bool landed_v4_p2p(uint4 v) {
    return v.x != kP2pSentinel && v.y != kP2pSentinel && v.z != kP2pSentinel && v.w != kP2pSentinel;
}

__device__ __forceinline__ uint4 ld_volatile_v4_p2p(const uint4 * p) {
    uint4 v;
    asm volatile("ld.volatile.global.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p)
                 : "memory");
    return v;
}

bool ensure_wide_barrier(int32_t dev, wide_barrier_state *& out, std::string & err) {
    static wide_barrier_state * g_bar[kWideMaxDevices] = {};
    if (dev < 0 || dev >= kWideMaxDevices) {
        err = "wide_residual: invalid device";
        return false;
    }
    if (g_bar[dev] == nullptr) {
        wide_barrier_state * p = nullptr;
        if (!ck(cudaMalloc(&p, sizeof(wide_barrier_state)), "cudaMalloc(wide_barrier)", err) ||
            !ck(cudaMemset(p, 0, sizeof(wide_barrier_state)), "cudaMemset(wide_barrier)", err)) {
            if (p != nullptr) (void) cudaFree(p);
            return false;
        }
        g_bar[dev] = p;
    }
    out = g_bar[dev];
    return true;
}

__device__ __forceinline__ uint32_t ld_acq_u32(const uint32_t * ptr) {
    uint32_t v;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
    return v;
}

__device__ __forceinline__ float ld_cg_f32(const float * ptr) {
    float v;
    asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(ptr) : "memory");
    return v;
}

__device__ __forceinline__ uint32_t ld_cg_u32(const uint32_t * ptr) {
    uint32_t v;
    asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
    return v;
}

__device__ __forceinline__ void st_cg_u32(uint32_t * ptr, uint32_t v) {
    asm volatile("st.global.cg.u32 [%0], %1;" : : "l"(ptr), "r"(v) : "memory");
}

__device__ __forceinline__ void st_cg_f32(float * ptr, float v) {
    asm volatile("st.global.cg.f32 [%0], %1;" : : "l"(ptr), "f"(v) : "memory");
}

__device__ __forceinline__ void st_cg_v4_u32(uint4 * ptr, uint4 v) {
    asm volatile("st.global.cg.v4.u32 [%0], {%1, %2, %3, %4};"
                 : : "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}

template <bool DO_P2P_AR, bool DO_WRITE, bool DO_EXTRA, bool DO_READ1, bool DO_READ2>
__global__ __launch_bounds__(256, 4) void wide_residual_step_multi_cta_kernel(
    const float * __restrict__ streams_in, float * __restrict__ streams_out,
    const float * __restrict__ update, const float * __restrict__ extra_update,
    const float * __restrict__ write_logit, const float * __restrict__ retention_logit,
    const float * __restrict__ read1_logit, const float * __restrict__ norm1_w, float * __restrict__ out1,
    uint16_t * __restrict__ qpn1_fp16, float * __restrict__ qpn1_scale,
    const float * __restrict__ read2_logit, const float * __restrict__ norm2_w, float * __restrict__ out2,
    uint16_t * __restrict__ qpn2_fp16, float * __restrict__ qpn2_scale,
    wide_barrier_state * __restrict__ bar, fn::xchg::mnfl::tp_p2p::sentinel_channel_ptrs pl,
    int32_t n_tokens, float eps, float max_forget, bool cast_read_factor_bf16) {
    __shared__ float s_warps[8];
    __shared__ float s_rstd1;
    __shared__ float s_rstd2;
    __shared__ float s_xenc1;
    __shared__ float s_xenc2;
    __shared__ __align__(16) float s_upd[256];

    const int32_t cta  = static_cast<int32_t>(blockIdx.x); // 0..11
    const int32_t t    = static_cast<int32_t>(blockIdx.y); // 0..7
    const int32_t tid  = static_cast<int32_t>(threadIdx.x);
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t d    = cta * 256 + tid;
    const int32_t g    = cta * 8 + warp; // 0..95

    uint32_t p2p_e = 0u;
    if constexpr (DO_P2P_AR) {
        p2p_e = *reinterpret_cast<const volatile uint32_t *>(pl.epoch) + 1u;
        const uint32_t slot = p2p_e & 1u;
        void * const   own_buf  = (slot != 0u) ? pl.own_arecv1  : pl.own_arecv0;
        void * const   peer_buf = (slot != 0u) ? pl.peer_arecv1 : pl.peer_arecv0;
        if (tid < 64) {
            const int64_t  idx4 = static_cast<int64_t>(t) * (dim / 4) + cta * 64 + tid;
            const float4   own  = reinterpret_cast<const float4 *>(update)[idx4];
            reinterpret_cast<uint4 *>(peer_buf)[idx4] = make_uint4(
                canonical_f32_p2p(own.x), canonical_f32_p2p(own.y),
                canonical_f32_p2p(own.z), canonical_f32_p2p(own.w));

            auto * src4 = reinterpret_cast<uint4 *>(own_buf);
            uint4  v    = ld_volatile_v4_p2p(src4 + idx4);
            for (uint64_t k = 0; !landed_v4_p2p(v); ++k) {
                if (k >= kP2pSpinLimit) {
                    *pl.err_flag = 1u;
                    break;
                }
                __nanosleep(20);
                v = ld_volatile_v4_p2p(src4 + idx4);
            }
            st_cg_v4_u32(src4 + idx4, make_uint4(kP2pSentinel, kP2pSentinel, kP2pSentinel, kP2pSentinel));
            reinterpret_cast<float4 *>(s_upd)[tid] = make_float4(
                own.x + __uint_as_float(v.x), own.y + __uint_as_float(v.y),
                own.z + __uint_as_float(v.z), own.w + __uint_as_float(v.w));
        }
        __syncthreads();
    }

    float w_fac[3];
    float r_fac[3];
    float rd1[3];
    float rd2[3];
#pragma unroll
    for (int32_t s = 0; s < 3; ++s) {
        if constexpr (DO_WRITE) {
            w_fac[s] = 2.0f * sigmoid_f32(write_logit[s]);
            r_fac[s] = 1.0f - max_forget * sigmoid_f32(-retention_logit[s]);
        } else {
            w_fac[s] = 0.0f;
            r_fac[s] = 1.0f;
        }
        if constexpr (DO_READ1) {
            const float f = sigmoid_f32(read1_logit[s]);
            rd1[s]        = cast_read_factor_bf16 ? round_bf16_dev(f) : f;
        } else {
            rd1[s] = 0.0f;
        }
        if constexpr (DO_READ2) {
            const float f = sigmoid_f32(read2_logit[s]);
            rd2[s]        = cast_read_factor_bf16 ? round_bf16_dev(f) : f;
        } else {
            rd2[s] = 0.0f;
        }
    }

    const int64_t s_base = static_cast<int64_t>(t) * wide_dim;
    const int64_t u_base = static_cast<int64_t>(t) * dim;

    float upd = 0.0f;
    if constexpr (DO_WRITE) {
        if constexpr (DO_P2P_AR) {
            upd = s_upd[tid];
        } else {
            upd = update[u_base + d];
        }
        if constexpr (DO_EXTRA) {
            upd += extra_update[u_base + d];
        }
    }

    float m1 = 0.0f;
    float m2 = 0.0f;
#pragma unroll
    for (int32_t s = 0; s < 3; ++s) {
        const int64_t idx = s_base + static_cast<int64_t>(s) * dim + d;
        float         xs  = streams_in[idx];
        if constexpr (DO_WRITE) {
            xs               = upd * w_fac[s] + xs * r_fac[s];
            streams_out[idx] = xs;
        }
        if constexpr (DO_READ1) {
            m1 += rd1[s] * xs;
        }
        if constexpr (DO_READ2) {
            m2 += rd2[s] * xs;
        }
    }

    if constexpr (DO_READ1 || DO_READ2) {
        float    cta_sq1  = 0.0f;
        float    cta_sq2  = 0.0f;
        uint32_t cta_max1 = 0u;
        uint32_t cta_max2 = 0u;
        float    nw1      = 0.0f;
        float    nw2      = 0.0f;
        if constexpr (DO_READ1) {
            nw1     = __ldg(norm1_w + d);
            cta_sq1 = block_sum_256(m1 * m1, s_warps);
            if (qpn1_fp16 != nullptr) {
                cta_max1 = block_max_u32_256(__float_as_uint(m1 * nw1) & 0x7fffffffu,
                                             reinterpret_cast<uint32_t *>(s_warps));
            }
        }
        if constexpr (DO_READ2) {
            nw2     = __ldg(norm2_w + d);
            cta_sq2 = block_sum_256(m2 * m2, s_warps);
            if (qpn2_fp16 != nullptr) {
                cta_max2 = block_max_u32_256(__float_as_uint(m2 * nw2) & 0x7fffffffu,
                                             reinterpret_cast<uint32_t *>(s_warps));
            }
        }

        if (tid == 0) {
            const uint32_t ep   = ld_acq_u32(&bar->epoch[t]);
            const uint32_t slot = ep & 1u;
            const uint32_t next = slot ^ 1u;
            if constexpr (DO_READ1) {
                atomicAdd(&bar->sq1[slot][t], cta_sq1);
                if (qpn1_fp16 != nullptr) {
                    atomicMax(&bar->max1[slot][t], cta_max1);
                }
            }
            if constexpr (DO_READ2) {
                atomicAdd(&bar->sq2[slot][t], cta_sq2);
                if (qpn2_fp16 != nullptr) {
                    atomicMax(&bar->max2[slot][t], cta_max2);
                }
            }
            __threadfence();
            const uint32_t prev = atomicAdd(&bar->arrived[slot][t], 1u);
            if (prev == static_cast<uint32_t>(kWideMultiCtas - 1)) {
                st_cg_u32(&bar->arrived[next][t], 0u);
                st_cg_f32(&bar->sq1[next][t], 0.0f);
                st_cg_f32(&bar->sq2[next][t], 0.0f);
                st_cg_u32(&bar->max1[next][t], 0u);
                st_cg_u32(&bar->max2[next][t], 0u);
                __threadfence();
                atomicExch(&bar->epoch[t], ep + 1u);
            } else {
                while (ld_acq_u32(&bar->epoch[t]) == ep) {
                    __nanosleep(20);
                }
            }
            if constexpr (DO_READ1) {
                const float rstd1 = rsqrtf(ld_cg_f32(&bar->sq1[slot][t]) / static_cast<float>(dim) + eps);
                s_rstd1           = rstd1;
                if (qpn1_fp16 != nullptr) {
                    const uint32_t amax = __float_as_uint(__uint_as_float(ld_cg_u32(&bar->max1[slot][t])) * rstd1) & 0x7fffffffu;
                    float          xenc, xsc;
                    qpn::qpn_row_scale_from_max(amax, xenc, xsc);
                    s_xenc1 = xenc;
                    if (cta == 0) {
                        qpn1_scale[t] = xsc;
                        if (t == 0) {
                            for (int32_t u = n_tokens; u < qpn::kMaxTokens; ++u) qpn1_scale[u] = 0.0f;
                        }
                    }
                }
            }
            if constexpr (DO_READ2) {
                const float rstd2 = rsqrtf(ld_cg_f32(&bar->sq2[slot][t]) / static_cast<float>(dim) + eps);
                s_rstd2           = rstd2;
                if (qpn2_fp16 != nullptr) {
                    const uint32_t amax = __float_as_uint(__uint_as_float(ld_cg_u32(&bar->max2[slot][t])) * rstd2) & 0x7fffffffu;
                    float          xenc, xsc;
                    qpn::qpn_row_scale_from_max(amax, xenc, xsc);
                    s_xenc2 = xenc;
                    if (cta == 0) {
                        qpn2_scale[t] = xsc;
                        if (t == 0) {
                            for (int32_t u = n_tokens; u < qpn::kMaxTokens; ++u) qpn2_scale[u] = 0.0f;
                        }
                    }
                }
            }
        }
        __syncthreads();

        if constexpr (DO_READ1) {
            const float v1 = m1 * s_rstd1 * nw1;
            if (out1 != nullptr) {
                out1[u_base + d] = v1;
            }
            if (qpn1_fp16 != nullptr) {
                qpn::qpn_write_row_elem(v1, s_xenc1, g, t, lane, false, qpn1_fp16);
            }
        }
        if constexpr (DO_READ2) {
            const float v2 = m2 * s_rstd2 * nw2;
            if (out2 != nullptr) {
                out2[u_base + d] = v2;
            }
            if (qpn2_fp16 != nullptr) {
                qpn::qpn_write_row_elem(v2, s_xenc2, g, t, lane, false, qpn2_fp16);
            }
        }
    }

    if constexpr (DO_P2P_AR) {
        __syncthreads();
        __threadfence();
        if (tid == 0) {
            if (atomicAdd(pl.counter, 1u) + 1u == gridDim.x * gridDim.y) {
                st_cg_u32(pl.counter, 0u);
                st_cg_u32(pl.epoch, p2p_e);
                __threadfence();
            }
        }
    }
}

template <bool BF16_STREAM>
bool dispatch_wide_step(int32_t dev, const wide_step_params & p, cudaStream_t cs, std::string & err) {
    const bool do_write = (p.update != nullptr);
    const bool do_extra = do_write && (p.extra_update != nullptr);
    const bool do_read1 = (p.read1_logit != nullptr && p.norm1_weight != nullptr && (p.out1 != nullptr || p.qpn1_fp16 != nullptr));
    const bool do_read2 = (p.read2_logit != nullptr && p.norm2_weight != nullptr && (p.out2 != nullptr || p.qpn2_fp16 != nullptr));

    if (do_write && (p.streams_out == nullptr || p.write_logit == nullptr || p.retention_logit == nullptr)) {
        err = "wide_residual: write enabled without streams_out/write_logit/retention_logit";
        return false;
    }

    if constexpr (!BF16_STREAM) {
        if (p.n_tokens >= 1 && p.n_tokens <= 8 && p.max_abs_bits == nullptr) {
            wide_barrier_state * bar = nullptr;
            if (!ensure_wide_barrier(dev, bar, err)) return false;
            const dim3 grid(static_cast<unsigned int>(kWideMultiCtas), static_cast<unsigned int>(p.n_tokens));
            fn::xchg::mnfl::tp_p2p::sentinel_channel_ptrs dummy_pl{};
            auto launch_mc = [&](auto w_tag, auto e_tag, auto r1_tag, auto r2_tag) {
                wide_residual_step_multi_cta_kernel<false, w_tag.value, e_tag.value, r1_tag.value, r2_tag.value>
                    <<<grid, 256, 0, cs>>>(
                        static_cast<const float *>(p.streams_in), static_cast<float *>(p.streams_out),
                        p.update, p.extra_update, p.write_logit, p.retention_logit,
                        p.read1_logit, p.norm1_weight, p.out1, p.qpn1_fp16, p.qpn1_scale,
                        p.read2_logit, p.norm2_weight, p.out2, p.qpn2_fp16, p.qpn2_scale,
                        bar, dummy_pl, p.n_tokens, p.eps, p.max_forget, p.cast_read_factor_bf16);
            };
            if (!do_write && do_read1 && !do_read2) {
                launch_mc(std::false_type{}, std::false_type{}, std::true_type{}, std::false_type{});
            } else if (!do_write && do_read1 && do_read2) {
                launch_mc(std::false_type{}, std::false_type{}, std::true_type{}, std::true_type{});
            } else if (do_write && !do_extra && !do_read1 && !do_read2) {
                launch_mc(std::true_type{}, std::false_type{}, std::false_type{}, std::false_type{});
            } else if (do_write && do_extra && !do_read1 && !do_read2) {
                launch_mc(std::true_type{}, std::true_type{}, std::false_type{}, std::false_type{});
            } else if (do_write && !do_extra && do_read1 && !do_read2) {
                launch_mc(std::true_type{}, std::false_type{}, std::true_type{}, std::false_type{});
            } else if (do_write && !do_extra && do_read1 && do_read2) {
                launch_mc(std::true_type{}, std::false_type{}, std::true_type{}, std::true_type{});
            } else if (do_write && do_extra && do_read1 && !do_read2) {
                launch_mc(std::true_type{}, std::true_type{}, std::true_type{}, std::false_type{});
            } else if (do_write && do_extra && do_read1 && do_read2) {
                launch_mc(std::true_type{}, std::true_type{}, std::true_type{}, std::true_type{});
            } else {
                err = "wide_residual: unsupported (write, extra, read1, read2) flag combination";
                return false;
            }
            return ck(cudaGetLastError(), "wide_residual_step_multi_cta_kernel", err);
        }
    }

    const unsigned int grid = static_cast<unsigned int>(p.n_tokens);
    auto launch = [&](auto w_tag, auto e_tag, auto r1_tag, auto r2_tag) {
        wide_residual_step_kernel<BF16_STREAM, w_tag.value, e_tag.value, r1_tag.value, r2_tag.value>
            <<<grid, 256, 0, cs>>>(
                p.streams_in, p.streams_out, p.update, p.extra_update, p.write_logit, p.retention_logit,
                p.read1_logit, p.norm1_weight, p.out1, p.read2_logit, p.norm2_weight, p.out2,
                p.max_abs_bits, p.n_tokens, p.eps, p.max_forget, p.cast_read_factor_bf16);
    };

    // Instantiate the exact production combinations (keeps compile time <1s while zero runtime branches in hot loop).
    if (!do_write && do_read1 && !do_read2) {
        launch(std::false_type{}, std::false_type{}, std::true_type{}, std::false_type{});
    } else if (!do_write && do_read1 && do_read2) {
        launch(std::false_type{}, std::false_type{}, std::true_type{}, std::true_type{});
    } else if (do_write && !do_extra && !do_read1 && !do_read2) {
        launch(std::true_type{}, std::false_type{}, std::false_type{}, std::false_type{});
    } else if (do_write && do_extra && !do_read1 && !do_read2) {
        launch(std::true_type{}, std::true_type{}, std::false_type{}, std::false_type{});
    } else if (do_write && !do_extra && do_read1 && !do_read2) {
        launch(std::true_type{}, std::false_type{}, std::true_type{}, std::false_type{});
    } else if (do_write && !do_extra && do_read1 && do_read2) {
        launch(std::true_type{}, std::false_type{}, std::true_type{}, std::true_type{});
    } else if (do_write && do_extra && do_read1 && !do_read2) {
        launch(std::true_type{}, std::true_type{}, std::true_type{}, std::false_type{});
    } else if (do_write && do_extra && do_read1 && do_read2) {
        launch(std::true_type{}, std::true_type{}, std::true_type{}, std::true_type{});
    } else {
        err = "wide_residual: unsupported (write, extra, read1, read2) flag combination";
        return false;
    }
    return ck(cudaGetLastError(), "wide_residual_step_kernel", err);
}

} // namespace

bool launch_embed_local_f32(int32_t dev, int32_t tp_rank, const uint16_t * tok_embeddings,
                            const int32_t * d_token_ids, int32_t n_tokens, float * d_out_f32,
                            void * stream, std::string & err) {
    if (n_tokens <= 0) return true;
    if (!ck(cudaSetDevice(dev), "cudaSetDevice", err)) return false;
    embed_local_f32_kernel<<<static_cast<unsigned int>(n_tokens), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        tp_rank, tok_embeddings, d_token_ids, n_tokens, d_out_f32);
    return ck(cudaGetLastError(), "embed_local_f32_kernel", err);
}

bool launch_streams_init_from_embed(int32_t dev, const float * d_embed_f32, int32_t n_tokens,
                                    stream_dtype s_dtype, void * d_streams_out,
                                    void * stream, std::string & err) {
    if (n_tokens <= 0) return true;
    if (!ck(cudaSetDevice(dev), "cudaSetDevice", err)) return false;
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    if (s_dtype == stream_dtype::bf16) {
        streams_init_from_embed_kernel<true><<<static_cast<unsigned int>(n_tokens), 256, 0, cs>>>(
            d_embed_f32, n_tokens, d_streams_out);
    } else {
        streams_init_from_embed_kernel<false><<<static_cast<unsigned int>(n_tokens), 256, 0, cs>>>(
            d_embed_f32, n_tokens, d_streams_out);
    }
    return ck(cudaGetLastError(), "streams_init_from_embed_kernel", err);
}

bool run_tp2_embed_f32(const int32_t devs[2], const uint16_t * const tok_emb[2],
                       const int32_t * const d_token_ids[2], int32_t n_tokens,
                       float * const d_out_f32[2], void * const streams[2],
                       fn::xchg::mnfl::tp_p2p & p2p, int32_t p2p_channel, std::string & err) {
    if (n_tokens <= 0) return true;
    for (int32_t c = 0; c < 2; ++c) {
        if (!launch_embed_local_f32(devs[c], c, tok_emb[c], d_token_ids[c], n_tokens, d_out_f32[c], streams[c], err)) {
            return false;
        }
    }
    return p2p.all_reduce_f32(p2p_channel, d_out_f32[0], d_out_f32[1], static_cast<int64_t>(n_tokens) * dim, err);
}

bool launch_wide_residual_step(int32_t dev, const wide_step_params & p, void * stream, std::string & err) {
    if (p.n_tokens <= 0) return true;
    if (!ck(cudaSetDevice(dev), "cudaSetDevice", err)) return false;
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    if (p.s_dtype == stream_dtype::bf16) {
        return dispatch_wide_step<true>(dev, p, cs, err);
    }
    return dispatch_wide_step<false>(dev, p, cs, err);
}

bool run_tp2_wide_residual_p2p_step(const int32_t devs[2], const wide_step_params p[2],
                                    void * const streams[2], fn::xchg::mnfl::tp_p2p & tp, int32_t tp_ch,
                                    std::string & err) {
    const int32_t T = p[0].n_tokens;
    if (T <= 0) return true;
    const int64_t bytes = static_cast<int64_t>(T) * dim * static_cast<int64_t>(sizeof(float));
    const bool can_fuse = (T <= 8) && (p[0].s_dtype == stream_dtype::f32) && (p[1].s_dtype == stream_dtype::f32) &&
                          (p[0].update != nullptr) && (p[1].update != nullptr) &&
                          (p[0].extra_update == nullptr) && (p[1].extra_update == nullptr) &&
                          (p[0].max_abs_bits == nullptr) && (p[1].max_abs_bits == nullptr) &&
                          tp.peer_access() && (bytes <= tp.max_bytes());
    if (can_fuse) {
        const bool do_read1 = (p[0].read1_logit != nullptr && p[0].norm1_weight != nullptr && (p[0].out1 != nullptr || p[0].qpn1_fp16 != nullptr));
        const bool do_read2 = (p[0].read2_logit != nullptr && p[0].norm2_weight != nullptr && (p[0].out2 != nullptr || p[0].qpn2_fp16 != nullptr));
        const dim3 grid(static_cast<unsigned int>(kWideMultiCtas), static_cast<unsigned int>(T));
        for (int32_t c = 0; c < 2; ++c) {
            if (!ck(cudaSetDevice(devs[c]), "cudaSetDevice", err)) return false;
            wide_barrier_state * bar = nullptr;
            if (!ensure_wide_barrier(devs[c], bar, err)) return false;
            fn::xchg::mnfl::tp_p2p::sentinel_channel_ptrs pl{};
            if (!tp.get_sentinel_ptrs(tp_ch, c, pl)) {
                err = "wide_residual: get_sentinel_ptrs failed";
                return false;
            }
            cudaStream_t cs = static_cast<cudaStream_t>(streams[c]);
            auto launch_p2p = [&](auto r1_tag, auto r2_tag) {
                wide_residual_step_multi_cta_kernel<true, true, false, r1_tag.value, r2_tag.value>
                    <<<grid, 256, 0, cs>>>(
                        static_cast<const float *>(p[c].streams_in), static_cast<float *>(p[c].streams_out),
                        p[c].update, nullptr, p[c].write_logit, p[c].retention_logit,
                        p[c].read1_logit, p[c].norm1_weight, p[c].out1, p[c].qpn1_fp16, p[c].qpn1_scale,
                        p[c].read2_logit, p[c].norm2_weight, p[c].out2, p[c].qpn2_fp16, p[c].qpn2_scale,
                        bar, pl, T, p[c].eps, p[c].max_forget, p[c].cast_read_factor_bf16);
            };
            if (!do_read1 && !do_read2) {
                launch_p2p(std::false_type{}, std::false_type{});
            } else if (do_read1 && !do_read2) {
                launch_p2p(std::true_type{}, std::false_type{});
            } else if (do_read1 && do_read2) {
                launch_p2p(std::true_type{}, std::true_type{});
            } else {
                err = "wide_residual: unsupported fused P2P read flag combination";
                return false;
            }
            if (!ck(cudaGetLastError(), "wide_residual_p2p_ar_step_kernel", err)) return false;
        }
        return true;
    }

    // Fallback (T > 8 or non-P2P): standard all-reduce + wide_residual_step.
    if (!tp.all_reduce_f32(tp_ch, const_cast<float *>(p[0].update), const_cast<float *>(p[1].update),
                           static_cast<int64_t>(T) * dim, err)) {
        return false;
    }
    for (int32_t c = 0; c < 2; ++c) {
        if (!launch_wide_residual_step(devs[c], p[c], streams[c], err)) return false;
    }
    return true;
}

bool launch_rms_norm_f32(int32_t dev, const float * d_in, const float * d_weight_f32,
                         int32_t n_tokens, int32_t hidden_dim, float eps, float * d_out,
                         void * stream, std::string & err,
                         int32_t out_col_offset, int32_t out_col_count,
                         uint16_t * qpn_fp16, float * qpn_scale) {
    if (n_tokens <= 0) return true;
    if (!ck(cudaSetDevice(dev), "cudaSetDevice", err)) return false;
    const bool emit_qpn = (qpn_fp16 != nullptr && qpn_scale != nullptr && n_tokens <= qpn::kMaxTokens);
    rms_norm_f32_kernel<<<static_cast<unsigned int>(n_tokens), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        d_in, d_weight_f32, n_tokens, hidden_dim, eps, d_out,
        out_col_offset, out_col_count, emit_qpn ? qpn_fp16 : nullptr, emit_qpn ? qpn_scale : nullptr);
    return ck(cudaGetLastError(), "rms_norm_f32_kernel", err);
}

bool launch_residual_add_rms_norm_f32(int32_t dev, const float * d_residual, const float * d_delta,
                                      const float * d_extra_delta, const float * d_weight_f32,
                                      int32_t n_tokens, int32_t hidden_dim, float eps,
                                      float * d_res_out, float * d_norm_out,
                                      void * stream, std::string & err,
                                      uint16_t * qpn_fp16, float * qpn_scale) {
    if (n_tokens <= 0) return true;
    if (!ck(cudaSetDevice(dev), "cudaSetDevice", err)) return false;
    cudaStream_t       cs       = static_cast<cudaStream_t>(stream);
    const unsigned int grid     = static_cast<unsigned int>(n_tokens);
    const bool         has_extra = (d_extra_delta != nullptr);
    const bool         store_res = (d_res_out != nullptr);
    const bool         emit_qpn  = (qpn_fp16 != nullptr && qpn_scale != nullptr && n_tokens <= qpn::kMaxTokens);
    uint16_t * const   qf16      = emit_qpn ? qpn_fp16 : nullptr;
    float * const      qsc       = emit_qpn ? qpn_scale : nullptr;
    if (has_extra && store_res) {
        residual_add_rms_norm_f32_kernel<true, true><<<grid, 256, 0, cs>>>(
            d_residual, d_delta, d_extra_delta, d_weight_f32, n_tokens, hidden_dim, eps, d_res_out, d_norm_out, qf16, qsc);
    } else if (has_extra && !store_res) {
        residual_add_rms_norm_f32_kernel<true, false><<<grid, 256, 0, cs>>>(
            d_residual, d_delta, d_extra_delta, d_weight_f32, n_tokens, hidden_dim, eps, d_res_out, d_norm_out, qf16, qsc);
    } else if (!has_extra && store_res) {
        residual_add_rms_norm_f32_kernel<false, true><<<grid, 256, 0, cs>>>(
            d_residual, d_delta, d_extra_delta, d_weight_f32, n_tokens, hidden_dim, eps, d_res_out, d_norm_out, qf16, qsc);
    } else {
        residual_add_rms_norm_f32_kernel<false, false><<<grid, 256, 0, cs>>>(
            d_residual, d_delta, d_extra_delta, d_weight_f32, n_tokens, hidden_dim, eps, d_res_out, d_norm_out, qf16, qsc);
    }
    return ck(cudaGetLastError(), "residual_add_rms_norm_f32_kernel", err);
}

bool launch_streams_pack_f16_e8m0(int32_t dev, const float * d_streams_f32, int32_t n_tokens,
                                  uint8_t * d_packed, void * stream, std::string & err) {
    if (n_tokens <= 0) return true;
    if (!ck(cudaSetDevice(dev), "cudaSetDevice", err)) return false;
    auto * dst_h  = reinterpret_cast<uint16_t *>(d_packed);
    auto * dst_eb = reinterpret_cast<uint32_t *>(d_packed + static_cast<size_t>(n_tokens) * wide_dim * sizeof(uint16_t));
    streams_pack_f16_e8m0_kernel<<<static_cast<unsigned int>(n_tokens), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        d_streams_f32, dst_h, dst_eb, n_tokens);
    return ck(cudaGetLastError(), "streams_pack_f16_e8m0_kernel", err);
}

bool launch_streams_unpack_f16_e8m0(int32_t dev, const uint8_t * d_packed, int32_t n_tokens,
                                    float * d_streams_f32, void * stream, std::string & err) {
    if (n_tokens <= 0) return true;
    if (!ck(cudaSetDevice(dev), "cudaSetDevice", err)) return false;
    const auto * src_h  = reinterpret_cast<const uint16_t *>(d_packed);
    const auto * src_eb = reinterpret_cast<const uint32_t *>(d_packed + static_cast<size_t>(n_tokens) * wide_dim * sizeof(uint16_t));
    streams_unpack_f16_e8m0_kernel<<<static_cast<unsigned int>(n_tokens), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        src_h, src_eb, d_streams_f32, n_tokens);
    return ck(cudaGetLastError(), "streams_unpack_f16_e8m0_kernel", err);
}

namespace {

template <bool TO_POOL>
__global__ void __launch_bounds__(256)
mtp_h_copy_ctrl_kernel(float * __restrict__ d_mtp_h_base, float * __restrict__ d_flat_buf,
                       const int32_t * __restrict__ d_graph_ctrl) {
    const int32_t t       = static_cast<int32_t>(blockIdx.x);
    const int32_t u       = d_graph_ctrl[64 + t];
    const int32_t t_local = d_graph_ctrl[72 + t];
    const int32_t slot_id = d_graph_ctrl[u * 8 + 1];
    float4 *       pool4  = reinterpret_cast<float4 *>(
        d_mtp_h_base + static_cast<int64_t>(slot_id * 4 + t_local) * dim);
    float4 *       flat4  = reinterpret_cast<float4 *>(
        d_flat_buf + static_cast<int64_t>(t) * dim);
    constexpr int32_t kDim4 = dim / 4; // 768
    for (int32_t i = static_cast<int32_t>(threadIdx.x); i < kDim4; i += 256) {
        if constexpr (TO_POOL) {
            pool4[i] = flat4[i];
        } else {
            flat4[i] = pool4[i];
        }
    }
}

__global__ void __launch_bounds__(256)
gather_anchor_rows_ctrl_kernel(const float * __restrict__ d_src, const int32_t * __restrict__ d_graph_ctrl,
                               float * __restrict__ d_dst) {
    const int32_t u     = static_cast<int32_t>(blockIdx.x);
    const int32_t src_r = d_graph_ctrl[80 + u] + d_graph_ctrl[88 + u] - 1;
    const float4 * s4   = reinterpret_cast<const float4 *>(d_src + static_cast<int64_t>(src_r) * dim);
    float4 *       d4   = reinterpret_cast<float4 *>(d_dst + static_cast<int64_t>(u) * dim);
    constexpr int32_t kDim4 = dim / 4; // 768
    for (int32_t i = static_cast<int32_t>(threadIdx.x); i < kDim4; i += 256) {
        d4[i] = s4[i];
    }
}

} // namespace

bool launch_mtp_h_copy_ctrl(int32_t dev, float * d_mtp_h_base, float * d_flat_buf,
                            const int32_t * d_graph_ctrl, int32_t W0, int32_t T_total,
                            bool to_pool, void * stream, std::string & err) {
    (void) W0;
    if (T_total <= 0) return true;
    if (!ck(cudaSetDevice(dev), "cudaSetDevice", err)) return false;
    auto cs = static_cast<cudaStream_t>(stream);
    if (to_pool) {
        mtp_h_copy_ctrl_kernel<true><<<static_cast<unsigned int>(T_total), 256, 0, cs>>>(
            d_mtp_h_base, d_flat_buf, d_graph_ctrl);
    } else {
        mtp_h_copy_ctrl_kernel<false><<<static_cast<unsigned int>(T_total), 256, 0, cs>>>(
            d_mtp_h_base, d_flat_buf, d_graph_ctrl);
    }
    return ck(cudaGetLastError(), "mtp_h_copy_ctrl_kernel", err);
}

bool launch_gather_anchor_rows_ctrl(int32_t dev, const float * d_src, const int32_t * d_graph_ctrl,
                                    int32_t U, float * d_dst, void * stream, std::string & err) {
    if (U <= 0) return true;
    if (!ck(cudaSetDevice(dev), "cudaSetDevice", err)) return false;
    gather_anchor_rows_ctrl_kernel<<<static_cast<unsigned int>(U), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        d_src, d_graph_ctrl, d_dst);
    return ck(cudaGetLastError(), "gather_anchor_rows_ctrl_kernel", err);
}

} // namespace fn::mnfl
