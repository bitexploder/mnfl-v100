#include "fn/mnfl/kernels/dense_gemm.h"

#include "fn/mnfl/kernels/qpn_mma.cuh"
#include "fn/mnfl/kernels/tc_prefill.cuh"
#include "fn/mnfl/kernels/wide_residual.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <mutex>
#include <string>

namespace fn::mnfl {

namespace {

bool ck(cudaError_t rc, const char * op, std::string & err) {
    if (rc == cudaSuccess) {
        return true;
    }
    err = std::string("dense_gemm: ") + op + ": " + cudaGetErrorString(rc);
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

__device__ __forceinline__ float dense_clamped_relu2_val(float x, float scale, float inv_scale) {
    const float clamped = scale * tanhf(x * inv_scale);
    const float r       = fmaxf(0.0f, clamped);
    return bf16_to_f32_dev(f32_to_bf16_rne_dev(r * r));
}

__device__ __forceinline__ float f16_at_unaligned(const uint8_t * p) {
    const uint16_t bits = static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
    return __half2float(__ushort_as_half(bits));
}


__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int32_t off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

// =================================================================================================
// Regime A (1 <= T <= 8): Volta SM70 QPN (mma.sync.aligned.m8n8k4) Decode / MTP Verify Kernels.
// 4 warps/CTA (128 threads), 32 output rows/tile, deterministic split-K across CTAs to fill 72 SMs,
// 32B sector-aligned weight loads, ZERO shared-memory weight staging, STACK:0 LOCAL:0.
// =================================================================================================

enum class qpn_wfmt : int32_t {
    mxfp8 = 0,
    q8_0  = 1,
    f16   = 2,
};

constexpr int32_t kQpnWarps = 4;

template <qpn_wfmt FMT>
__global__ __launch_bounds__(128, 8) void gemv_qpn_m8n8k4_kernel(
    const uint16_t * __restrict__ x_fp16, const float * __restrict__ x_scale,
    const uint8_t * __restrict__ w_data, const void * __restrict__ w_scale,
    const void * __restrict__ row_meta,
    int32_t N, int32_t K, int32_t T, bool fuse_relu2, bool accum_out,
    float * __restrict__ partials, uint32_t * __restrict__ counters,
    float * __restrict__ out,
    uint16_t * __restrict__ qpn_out_fp16, float * __restrict__ qpn_out_scale, bool qpn_out_perm) {
    __shared__ float   s_red[kQpnWarps][8][32]; // 4 KiB
    __shared__ int32_t s_last;

    const int32_t tid     = static_cast<int32_t>(threadIdx.x);
    const int32_t warp    = tid >> 5;
    const int32_t lane    = tid & 31;
    const int32_t qp      = (lane >> 2) & 3;
    const int32_t r       = (lane & 3) + ((lane & 16) ? 4 : 0);
    const int32_t tile    = static_cast<int32_t>(blockIdx.x);
    const int32_t sk      = static_cast<int32_t>(blockIdx.y);
    const int32_t split_k = static_cast<int32_t>(gridDim.y);

    const int32_t row_in_tile = qp * 8 + r; // 0..31 bijection across warp!
    const int32_t row         = tile * 32 + row_in_tile;
    const bool    valid       = (row < N);
    const int32_t n_g         = K >> 5;
    const int32_t g_beg       = (n_g * sk) / split_k;
    const int32_t g_end       = (n_g * (sk + 1)) / split_k;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    const uint8_t *  w_row    = (FMT == qpn_wfmt::f16 && valid) ? (w_data + static_cast<int64_t>(row) * (K * 2)) : nullptr;
    const uint8_t *  s8_base  = (FMT == qpn_wfmt::mxfp8) ? static_cast<const uint8_t *>(w_scale) : nullptr;
    const uint16_t * s16_base = (FMT == qpn_wfmt::q8_0) ? static_cast<const uint16_t *>(w_scale) : nullptr;
    const int64_t    rt_off   = static_cast<int64_t>(tile) * n_g;

    const int32_t remax = (FMT == qpn_wfmt::mxfp8 && valid)
        ? static_cast<int32_t>(__ldg(static_cast<const uint8_t *>(row_meta) + row))
        : 127;
    float rinvd = 0.0f;
    if constexpr (FMT == qpn_wfmt::q8_0) {
        if (valid) {
            const float dm = __ldg(static_cast<const float *>(row_meta) + row);
            rinvd          = (dm > 0.0f) ? (256.0f / dm) : 0.0f;
        }
    }

    auto exec_mxfp8_g = [&](int32_t g, uint4 w0, uint4 w1, uint8_t eg) {
        const int32_t  diff = static_cast<int32_t>(eg) - remax + 29;
        const uint32_t e16  = (diff > 0) ? static_cast<uint32_t>(diff) : 0u;
        const uint32_t sc_u = (e16 << 10) | (e16 << 26);
        const __half2  sch  = qpn::u2h2(sc_u);
        const uint4 *  ap   = reinterpret_cast<const uint4 *>(x_fp16 + static_cast<int64_t>(g * 8 + r) * 32);
        const uint32_t wv[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
#pragma unroll
        for (int32_t m = 0; m < 4; ++m) {
            const uint4    a   = __ldg(ap + m);
            const uint32_t wva = wv[m * 2 + 0];
            const uint32_t wvb = wv[m * 2 + 1];
            const uint32_t b0  = qpn::h2u(__hmul2(qpn::u2h2(qpn::e4m3_h2(wva, 0u, 0x1000u)), sch));
            const uint32_t b1  = qpn::h2u(__hmul2(qpn::u2h2(qpn::e4m3_h2(wva, 0u, 0x3020u)), sch));
            qpn::mma884(acc, a.x, a.y, b0, b1);
            const uint32_t b2 = qpn::h2u(__hmul2(qpn::u2h2(qpn::e4m3_h2(wvb, 0u, 0x1000u)), sch));
            const uint32_t b3 = qpn::h2u(__hmul2(qpn::u2h2(qpn::e4m3_h2(wvb, 0u, 0x3020u)), sch));
            qpn::mma884(acc, a.z, a.w, b2, b3);
        }
    };

    auto exec_q8_g = [&](int32_t g, uint4 w0, uint4 w1, uint16_t d16) {
        const __half2  sch   = __float2half2_rn(__half2float(__ushort_as_half(d16)) * rinvd);
        const uint4 *  ap    = reinterpret_cast<const uint4 *>(x_fp16 + static_cast<int64_t>(g * 8 + r) * 32);
        const uint32_t wv[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
#pragma unroll
        for (int32_t m = 0; m < 4; ++m) {
            const uint4 a = __ldg(ap + m);
            uint32_t    b0, b1, b2, b3;
            qpn::q8_4_to_h2(wv[m * 2 + 0], b0, b1);
            b0 = qpn::h2u(__hmul2(qpn::u2h2(b0), sch));
            b1 = qpn::h2u(__hmul2(qpn::u2h2(b1), sch));
            qpn::mma884(acc, a.x, a.y, b0, b1);
            qpn::q8_4_to_h2(wv[m * 2 + 1], b2, b3);
            b2 = qpn::h2u(__hmul2(qpn::u2h2(b2), sch));
            b3 = qpn::h2u(__hmul2(qpn::u2h2(b3), sch));
            qpn::mma884(acc, a.z, a.w, b2, b3);
        }
    };

    if constexpr (FMT == qpn_wfmt::mxfp8) {
        int32_t g = g_beg + warp;
#pragma unroll 1
        for (; g + kQpnWarps < g_end; g += kQpnWarps * 2) {
            const int64_t   tidx0 = rt_off + g;
            const int64_t   tidx1 = tidx0 + kQpnWarps;
            const uint8_t * tp0   = w_data + (tidx0 << 10);
            const uint8_t * tp1   = w_data + (tidx1 << 10);
            // kBatch = 2 software-pipelined __ldcs weight + scale loads!
            const uint4   w0a = __ldcs(reinterpret_cast<const uint4 *>(tp0) + row_in_tile);
            const uint4   w1a = __ldcs(reinterpret_cast<const uint4 *>(tp0 + 512) + row_in_tile);
            const uint8_t ega = __ldcs(s8_base + (tidx0 << 5) + row_in_tile);
            const uint4   w0b = __ldcs(reinterpret_cast<const uint4 *>(tp1) + row_in_tile);
            const uint4   w1b = __ldcs(reinterpret_cast<const uint4 *>(tp1 + 512) + row_in_tile);
            const uint8_t egb = __ldcs(s8_base + (tidx1 << 5) + row_in_tile);
            exec_mxfp8_g(g, w0a, w1a, ega);
            exec_mxfp8_g(g + kQpnWarps, w0b, w1b, egb);
        }
        if (g < g_end) {
            const int64_t   tidx = rt_off + g;
            const uint8_t * tp   = w_data + (tidx << 10);
            const uint4     w0   = __ldcs(reinterpret_cast<const uint4 *>(tp) + row_in_tile);
            const uint4     w1   = __ldcs(reinterpret_cast<const uint4 *>(tp + 512) + row_in_tile);
            const uint8_t   eg   = __ldcs(s8_base + (tidx << 5) + row_in_tile);
            exec_mxfp8_g(g, w0, w1, eg);
        }
    } else if constexpr (FMT == qpn_wfmt::q8_0) {
        int32_t g = g_beg + warp;
#pragma unroll 1
        for (; g + kQpnWarps < g_end; g += kQpnWarps * 2) {
            const int64_t   tidx0 = rt_off + g;
            const int64_t   tidx1 = tidx0 + kQpnWarps;
            const uint8_t * tp0   = w_data + (tidx0 << 10);
            const uint8_t * tp1   = w_data + (tidx1 << 10);
            const uint4    w0a = __ldcs(reinterpret_cast<const uint4 *>(tp0) + row_in_tile);
            const uint4    w1a = __ldcs(reinterpret_cast<const uint4 *>(tp0 + 512) + row_in_tile);
            const uint16_t d0  = __ldcs(s16_base + (tidx0 << 5) + row_in_tile);
            const uint4    w0b = __ldcs(reinterpret_cast<const uint4 *>(tp1) + row_in_tile);
            const uint4    w1b = __ldcs(reinterpret_cast<const uint4 *>(tp1 + 512) + row_in_tile);
            const uint16_t d1  = __ldcs(s16_base + (tidx1 << 5) + row_in_tile);
            exec_q8_g(g, w0a, w1a, d0);
            exec_q8_g(g + kQpnWarps, w0b, w1b, d1);
        }
        if (g < g_end) {
            const int64_t   tidx = rt_off + g;
            const uint8_t * tp   = w_data + (tidx << 10);
            const uint4     w0   = __ldcs(reinterpret_cast<const uint4 *>(tp) + row_in_tile);
            const uint4     w1   = __ldcs(reinterpret_cast<const uint4 *>(tp + 512) + row_in_tile);
            const uint16_t  d16  = __ldcs(s16_base + (tidx << 5) + row_in_tile);
            exec_q8_g(g, w0, w1, d16);
        }
    } else {
#pragma unroll 1
        for (int32_t g = g_beg + warp; g < g_end; g += kQpnWarps) {
            uint4 b01 = make_uint4(0u, 0u, 0u, 0u);
            uint4 b23 = make_uint4(0u, 0u, 0u, 0u);
            uint4 b45 = make_uint4(0u, 0u, 0u, 0u);
            uint4 b67 = make_uint4(0u, 0u, 0u, 0u);
            if (valid) {
                const uint4 * wp = reinterpret_cast<const uint4 *>(w_row + (g << 6));
                b01              = __ldcs(wp + 0);
                b23              = __ldcs(wp + 1);
                b45              = __ldcs(wp + 2);
                b67              = __ldcs(wp + 3);
            }
            const uint4 * ap = reinterpret_cast<const uint4 *>(x_fp16 + static_cast<int64_t>(g * 8 + r) * 32);
            const uint4   a0 = __ldg(ap + 0);
            qpn::mma884(acc, a0.x, a0.y, b01.x, b01.y);
            qpn::mma884(acc, a0.z, a0.w, b01.z, b01.w);
            const uint4 a1 = __ldg(ap + 1);
            qpn::mma884(acc, a1.x, a1.y, b23.x, b23.y);
            qpn::mma884(acc, a1.z, a1.w, b23.z, b23.w);
            const uint4 a2 = __ldg(ap + 2);
            qpn::mma884(acc, a2.x, a2.y, b45.x, b45.y);
            qpn::mma884(acc, a2.z, a2.w, b45.z, b45.w);
            const uint4 a3 = __ldg(ap + 3);
            qpn::mma884(acc, a3.x, a3.y, b67.x, b67.y);
            qpn::mma884(acc, a3.z, a3.w, b67.z, b67.w);
        }
    }

#pragma unroll
    for (int32_t i = 0; i < 8; ++i) {
        s_red[warp][qpn::c_token(lane, i)][qp * 8 + qpn::c_row_in_qp(lane, i)] = acc[i];
    }
    __syncthreads();

    auto row_epilogue_scale = [&](int32_t gr) -> float {
        if constexpr (FMT == qpn_wfmt::mxfp8) {
            const uint32_t rm = static_cast<const uint8_t *>(row_meta)[gr];
            return (rm >= 7u) ? __uint_as_float((rm - 6u) << 23)
                              : exp2f(static_cast<float>(static_cast<int32_t>(rm) - 133));
        } else if constexpr (FMT == qpn_wfmt::q8_0) {
            return static_cast<const float *>(row_meta)[gr] * (1.0f / 256.0f);
        } else {
            return 1.0f;
        }
    };

    if (split_k == 1) {
#pragma unroll
        for (int32_t pass = 0; pass < 2; ++pass) {
            const int32_t idx = tid + pass * 128;
            const int32_t t   = idx >> 5;
            const int32_t rl  = idx & 31;
            const int32_t gr  = tile * 32 + rl;
            float         v   = 0.0f;
            if (t < T && gr < N) {
                v = ((s_red[0][t][rl] + s_red[1][t][rl]) + (s_red[2][t][rl] + s_red[3][t][rl])) *
                    (x_scale[t] * row_epilogue_scale(gr));
                if (fuse_relu2) {
                    v = dense_clamped_relu2_val(v, clamp_scale, 1.0f / clamp_scale);
                }
                if (out != nullptr) {
                    const int64_t oidx = static_cast<int64_t>(t) * N + gr;
                    if (accum_out) {
                        out[oidx] += v;
                    } else {
                        out[oidx] = v;
                    }
                }
            }
            if (qpn_out_fp16 != nullptr) {
                // fused QPN epilogue is used strictly on clamped_relu2 ([0, 16]) -> exact x_scale = 1.0f!
                const int32_t out_l = qpn_out_perm ? qpn::mma_e2m1_pos8(rl) : rl;
                qpn_out_fp16[static_cast<int64_t>(tile * qpn::kMaxTokens + t) * 32 + out_l] =
                    (t < T && gr < N) ? __half_as_ushort(__float2half_rn(v)) : 0u;
                if (tile == 0 && rl == 0) {
                    qpn_out_scale[t] = (t < T) ? 1.0f : 0.0f;
                }
            }
        }
        return;
    }

    // Deterministic split-K across CTAs: L2-coherent st.global.cg / ld.global.cg (Volta SM70 bypasses stale L1!).
    float * my_part = partials + static_cast<int64_t>(tile * split_k + sk) * 256;
#pragma unroll
    for (int32_t pass = 0; pass < 2; ++pass) {
        const int32_t idx = tid + pass * 128;
        const int32_t t   = idx >> 5;
        const int32_t rl  = idx & 31;
        const float   pv  = (s_red[0][t][rl] + s_red[1][t][rl]) + (s_red[2][t][rl] + s_red[3][t][rl]);
        asm volatile("st.global.cg.f32 [%0], %1;" : : "l"(my_part + idx), "f"(pv));
    }
    __syncthreads();
    __threadfence();

    if (tid == 0) {
        const uint32_t done = atomicAdd(&counters[tile], 1u) + 1u;
        s_last              = (done == static_cast<uint32_t>(split_k)) ? 1 : 0;
        if (s_last) {
            atomicExch(&counters[tile], 0u); // self-resetting in L2 for Graph replay!
        }
    }
    __syncthreads();

    if (s_last) {
        const float * tile_parts = partials + static_cast<int64_t>(tile * split_k) * 256;
#pragma unroll
        for (int32_t pass = 0; pass < 2; ++pass) {
            const int32_t idx = tid + pass * 128;
            const int32_t t   = idx >> 5;
            const int32_t rl  = idx & 31;
            const int32_t gr  = tile * 32 + rl;
            float         sum = 0.0f;
            if (t < T && gr < N) {
                for (int32_t p = 0; p < split_k; ++p) {
                    float pv;
                    asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(pv) : "l"(tile_parts + p * 256 + idx));
                    sum += pv;
                }
                sum *= (x_scale[t] * row_epilogue_scale(gr));
                if (fuse_relu2) {
                    sum = dense_clamped_relu2_val(sum, clamp_scale, 1.0f / clamp_scale);
                }
                if (out != nullptr) {
                    const int64_t oidx = static_cast<int64_t>(t) * N + gr;
                    if (accum_out) {
                        out[oidx] += sum;
                    } else {
                        out[oidx] = sum;
                    }
                }
            }
            if (qpn_out_fp16 != nullptr) {
                const int32_t out_l = qpn_out_perm ? qpn::mma_e2m1_pos8(rl) : rl;
                qpn_out_fp16[static_cast<int64_t>(tile * qpn::kMaxTokens + t) * 32 + out_l] =
                    (t < T && gr < N) ? __half_as_ushort(__float2half_rn(sum)) : 0u;
                if (tile == 0 && rl == 0) {
                    qpn_out_scale[t] = (t < T) ? 1.0f : 0.0f;
                }
            }
        }
    }
}

// Q6_K GEMV (retained for optional --q6k-head mode at T <= 8).
constexpr int32_t kGemvWarps = 4;
constexpr int32_t kGemvTileK = 256;

template <int32_t TN>
__global__ __launch_bounds__(128, 4) void gemv_q6_k_kernel(
    const float * __restrict__ x, const uint8_t * __restrict__ w_data,
    int32_t N, int32_t K, int32_t T, float * __restrict__ out) {
    __shared__ float s_x[TN][kGemvTileK];

    const int32_t tid  = static_cast<int32_t>(threadIdx.x);
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t row  = static_cast<int32_t>(blockIdx.x) * kGemvWarps + warp;

    float acc[TN];
#pragma unroll
    for (int32_t t = 0; t < TN; ++t) acc[t] = 0.0f;

    const int64_t   row_bytes = static_cast<int64_t>(K >> 8) * q6_k_block_bytes;
    const uint8_t * wrow      = (row < N) ? (w_data + static_cast<int64_t>(row) * row_bytes) : nullptr;
    const int32_t   l_hi      = lane >> 4;

#pragma unroll 1
    for (int32_t k0 = 0; k0 < K; k0 += kGemvTileK) {
        for (int32_t t = 0; t < TN; ++t) {
            if (t < T) {
                const float * xp = x + static_cast<int64_t>(t) * K + k0;
                for (int32_t c = tid; c < kGemvTileK; c += 128) s_x[t][c] = __ldg(xp + c);
            } else {
                for (int32_t c = tid; c < kGemvTileK; c += 128) s_x[t][c] = 0.0f;
            }
        }
        __syncthreads();

        if (row < N) {
            const uint8_t * sb = wrow + static_cast<int64_t>(k0 >> 8) * q6_k_block_bytes;
            const float     d  = f16_at_unaligned(sb + 208);
            const uint8_t * ql = sb;
            const uint8_t * qh = sb + 128;
            const int8_t *  sc = reinterpret_cast<const int8_t *>(sb + 192);

#pragma unroll
            for (int32_t half_idx = 0; half_idx < 2; ++half_idx) {
                const uint32_t ql0    = ql[half_idx * 64 + lane];
                const uint32_t ql1    = ql[half_idx * 64 + 32 + lane];
                const uint32_t qh0    = qh[half_idx * 32 + lane];
                const int32_t  is     = half_idx * 8 + l_hi;
                const float    w0     = d * static_cast<float>(sc[is + 0]) *
                                        static_cast<float>(static_cast<int32_t>((ql0 & 0x0fu) | ((qh0 & 3u) << 4)) - 32);
                const float    w1     = d * static_cast<float>(sc[is + 2]) *
                                        static_cast<float>(static_cast<int32_t>((ql1 & 0x0fu) | (((qh0 >> 2) & 3u) << 4)) - 32);
                const float    w2     = d * static_cast<float>(sc[is + 4]) *
                                        static_cast<float>(static_cast<int32_t>((ql0 >> 4) | (((qh0 >> 4) & 3u) << 4)) - 32);
                const float    w3     = d * static_cast<float>(sc[is + 6]) *
                                        static_cast<float>(static_cast<int32_t>((ql1 >> 4) | (((qh0 >> 6) & 3u) << 4)) - 32);
                const int32_t  c_base = half_idx * 128 + lane;
#pragma unroll
                for (int32_t t = 0; t < TN; ++t) {
                    const float * sx = s_x[t];
                    acc[t] += w0 * sx[c_base + 0] + w1 * sx[c_base + 32] + w2 * sx[c_base + 64] + w3 * sx[c_base + 96];
                }
            }
        }
        __syncthreads();
    }

    if (row < N) {
#pragma unroll
        for (int32_t t = 0; t < TN; ++t) {
            const float s = warp_sum(acc[t]);
            if (lane == 0 && t < T) {
                out[static_cast<int64_t>(t) * N + row] = s;
            }
        }
    }
}

// =================================================================================================
// Regime B: Volta SM70 Bulk Prefill Tensor Core Engine (T > 8).
// E13 once-per-input X prep (prequant_x_rows_fp16_kernel, exact pow2 per-row scale).
// DSFL P21.4 unpack_w16 (32x32 tiled MXFP8 / Q8_0 and Q6_K -> FP16 + pow2 w_row_scale, Trap A safe).
// Direct FP16 TC (zero unpack for moe.gate, w_decay_beta, idx_wk_weights, and --fp16-gdp).
// FNFL double-buffered XOR-swizzled 8-warp 128x256 / 128x128 / 64x128 / 64x64 HMMA.884 GEMM.
// =================================================================================================

constexpr int32_t kMaxDevices        = 8;
constexpr int32_t kMaxStreamScratch  = 4;
constexpr int32_t kMaxSplitKCounters = 1024;

struct stream_scratch_slot {
    void *               stream        = nullptr;
    prefill_scratch_view view{};
    uint32_t *           d_split_count = nullptr;
    bool                 active        = false;
};

struct dev_prefill_scratch {
    prefill_scratch_view ext{};
    prefill_scratch_view own{};
    uint32_t *           d_ext_split_count = nullptr;
    uint32_t *           d_own_split_count = nullptr;
    bool                 has_ext           = false;
    stream_scratch_slot  slots[kMaxStreamScratch]{};
};

std::mutex          g_scratch_mu;
dev_prefill_scratch g_scratch[kMaxDevices];

bool ensure_split_counter(uint32_t *& ptr, std::string & err) {
    if (ptr != nullptr) return true;
    if (!ck(cudaMalloc(reinterpret_cast<void **>(&ptr), static_cast<size_t>(kMaxSplitKCounters) * sizeof(uint32_t)),
            "cudaMalloc(split_count)", err)) {
        return false;
    }
    if (!ck(cudaMemset(ptr, 0, static_cast<size_t>(kMaxSplitKCounters) * sizeof(uint32_t)),
            "cudaMemset(split_count)", err)) {
        (void) cudaFree(ptr);
        ptr = nullptr;
        return false;
    }
    return true;
}

bool ensure_prefill_scratch(int32_t dev, void * stream, int64_t need_x_elems, int32_t need_x_rows,
                            int64_t need_w_elems, int32_t need_w_rows,
                            prefill_scratch_view & out, uint32_t *& out_split_count, std::string & err) {
    if (dev < 0 || dev >= kMaxDevices) {
        err = "dense_gemm: device index out of range";
        return false;
    }
    std::lock_guard<std::mutex> lk(g_scratch_mu);
    auto & ds = g_scratch[dev];
    if (stream != nullptr) {
        for (int32_t i = 0; i < kMaxStreamScratch; ++i) {
            auto & sl = ds.slots[i];
            if (sl.active && sl.stream == stream &&
                sl.view.d_w16 && sl.view.d_w_row_scale && sl.view.d_x16 && sl.view.d_x_row_scale &&
                sl.view.x16_elems >= need_x_elems && sl.view.x_rows_cap >= need_x_rows) {
                if (!ensure_split_counter(sl.d_split_count, err)) return false;
                out             = sl.view;
                out_split_count = sl.d_split_count;
                return true;
            }
        }
    }
    if (ds.has_ext && ds.ext.d_w16 && ds.ext.d_w_row_scale && ds.ext.d_x16 && ds.ext.d_x_row_scale &&
        ds.ext.x16_elems >= need_x_elems && ds.ext.x_rows_cap >= need_x_rows) {
        if (!ensure_split_counter(ds.d_ext_split_count, err)) return false;
        out             = ds.ext;
        out_split_count = ds.d_ext_split_count;
        return true;
    }
    constexpr int64_t kDefaultW16 = 9216LL * 3072LL; // 54 MiB
    constexpr int32_t kDefaultWR  = 9216;
    const int64_t want_w16 = std::min<int64_t>(std::max<int64_t>(need_w_elems, kDefaultW16), kDefaultW16);
    const int32_t want_wr  = std::max<int32_t>(std::min<int32_t>(need_w_rows, kDefaultWR), kDefaultWR);
    const int64_t want_x16 = std::max<int64_t>(need_x_elems, 64LL * 6144LL);
    const int32_t want_xr  = std::max<int32_t>(need_x_rows, 256);

    auto & own = ds.own;
    if (own.w16_elems < want_w16) {
        if (own.d_w16) { (void) cudaFree(own.d_w16); own.d_w16 = nullptr; own.w16_elems = 0; }
        if (!ck(cudaMalloc(reinterpret_cast<void **>(&own.d_w16), static_cast<size_t>(want_w16) * sizeof(uint16_t)),
                "cudaMalloc(own.d_w16)", err)) return false;
        own.w16_elems = want_w16;
    }
    if (own.w_rows_cap < want_wr) {
        if (own.d_w_row_scale) { (void) cudaFree(own.d_w_row_scale); own.d_w_row_scale = nullptr; own.w_rows_cap = 0; }
        if (!ck(cudaMalloc(reinterpret_cast<void **>(&own.d_w_row_scale), static_cast<size_t>(want_wr) * sizeof(float)),
                "cudaMalloc(own.d_w_row_scale)", err)) return false;
        own.w_rows_cap = want_wr;
    }
    if (own.x16_elems < want_x16) {
        if (own.d_x16) { (void) cudaFree(own.d_x16); own.d_x16 = nullptr; own.x16_elems = 0; }
        if (!ck(cudaMalloc(reinterpret_cast<void **>(&own.d_x16), static_cast<size_t>(want_x16) * sizeof(uint16_t)),
                "cudaMalloc(own.d_x16)", err)) return false;
        own.x16_elems = want_x16;
    }
    if (own.x_rows_cap < want_xr) {
        if (own.d_x_row_scale) { (void) cudaFree(own.d_x_row_scale); own.d_x_row_scale = nullptr; own.x_rows_cap = 0; }
        if (!ck(cudaMalloc(reinterpret_cast<void **>(&own.d_x_row_scale), static_cast<size_t>(want_xr) * sizeof(float)),
                "cudaMalloc(own.d_x_row_scale)", err)) return false;
        own.x_rows_cap = want_xr;
    }
    if (!ensure_split_counter(ds.d_own_split_count, err)) return false;
    out             = own;
    out_split_count = ds.d_own_split_count;
    return true;
}

// =================================================================================================
// Part 1: Fused 6-Rung Volta SM70 TC GEMM Ladder (in-loader MXFP8 / Q8_0 / FP16 decode,
// ZERO d_w16 DRAM unpack for MXFP8/Q8_0, ordered deterministic split-K with 0 float atomics).
// =================================================================================================

enum class lad_wfmt : int32_t {
    mxfp8 = 0,
    q8_0  = 1,
    f16   = 2,
};

struct lad_args {
    const uint16_t * a         = nullptr;
    const float *    x_scale   = nullptr;
    const void *     w_data    = nullptr;
    const void *     w_scale   = nullptr;
    const void *     row_meta  = nullptr; // MXFP8: uint8_t row_emax; Q8_0: float row_dmax; FP16: optional float w_scale
    float *          out       = nullptr;
    int64_t          ldo       = 0;
    int32_t          M         = 0;
    int32_t          N         = 0;
    int32_t          K         = 0;
    int32_t          splits    = 1;
    tc::lsplit       ws{};
    float            clamp_s   = clamp_scale;
    float            inv_cs    = 1.0f / clamp_scale;
    bool             accum_out = false;
};

struct a_fp16_loader {
    const uint16_t * a;
    int64_t          lda;
    int32_t          rows;

    __device__ __forceinline__ uint4 operator()(int32_t r, int32_t k) const {
        return (r < rows) ? __ldg(reinterpret_cast<const uint4 *>(a + static_cast<int64_t>(r) * lda + k))
                          : make_uint4(0u, 0u, 0u, 0u);
    }
};

struct b_mxfp8_tiled {
    const uint8_t * w_data;
    const uint8_t * w_scale;
    int32_t         n_groups;
    int32_t         col_local;
    int32_t         remax;
    bool            col_ok;

    struct raw {
        uint4   u0;
        uint4   u1;
        uint8_t eg;
    };

    __device__ __forceinline__ void fetch(raw & r, int32_t col0, int32_t s) const {
        if (col_ok) {
            const int32_t   col  = col0 + col_local;
            const int32_t   rt   = col >> 5;
            const int32_t   lane = col & 31;
            const int64_t   tidx = static_cast<int64_t>(rt) * n_groups + s;
            const uint8_t * tp   = w_data + (tidx << 10);
            r.u0 = __ldcs(reinterpret_cast<const uint4 *>(tp) + lane);
            r.u1 = __ldcs(reinterpret_cast<const uint4 *>(tp + 512) + lane);
            r.eg = __ldcs(w_scale + (tidx << 5) + lane);
        } else {
            r.u0 = make_uint4(0u, 0u, 0u, 0u);
            r.u1 = make_uint4(0u, 0u, 0u, 0u);
            r.eg = 0u;
        }
    }

    __device__ __forceinline__ void store(uint32_t sb, const raw & r) const {
        const int32_t  diff = static_cast<int32_t>(r.eg) - remax + 29;
        const uint32_t e16  = (col_ok && diff > 0) ? static_cast<uint32_t>(diff) : 0u;
        const __half2  sch  = qpn::u2h2((e16 << 10) | (e16 << 26));
        auto unpack8 = [&](uint32_t w0, uint32_t w1) -> uint4 {
            const uint32_t h0 = qpn::h2u(__hmul2(qpn::u2h2(qpn::e4m3_h2(w0, w1, 0x1000u)), sch));
            const uint32_t h1 = qpn::h2u(__hmul2(qpn::u2h2(qpn::e4m3_h2(w0, w1, 0x3020u)), sch));
            const uint32_t h2 = qpn::h2u(__hmul2(qpn::u2h2(qpn::e4m3_h2(w0, w1, 0x5040u)), sch));
            const uint32_t h3 = qpn::h2u(__hmul2(qpn::u2h2(qpn::e4m3_h2(w0, w1, 0x7060u)), sch));
            return make_uint4(h0, h1, h2, h3);
        };
        tc::detail::sts128(sb + tc::lsw(col_local, 0), unpack8(r.u0.x, r.u0.y));
        tc::detail::sts128(sb + tc::lsw(col_local, 1), unpack8(r.u0.z, r.u0.w));
        tc::detail::sts128(sb + tc::lsw(col_local, 2), unpack8(r.u1.x, r.u1.y));
        tc::detail::sts128(sb + tc::lsw(col_local, 3), unpack8(r.u1.z, r.u1.w));
    }
};

struct b_q8_tiled {
    const uint8_t *  w_data;
    const uint16_t * w_scale;
    int32_t          n_groups;
    int32_t          col_local;
    float            rinvd;
    bool             col_ok;

    struct raw {
        uint4    u0;
        uint4    u1;
        uint16_t d16;
    };

    __device__ __forceinline__ void fetch(raw & r, int32_t col0, int32_t s) const {
        if (col_ok) {
            const int32_t   col  = col0 + col_local;
            const int32_t   rt   = col >> 5;
            const int32_t   lane = col & 31;
            const int64_t   tidx = static_cast<int64_t>(rt) * n_groups + s;
            const uint8_t * tp   = w_data + (tidx << 10);
            r.u0  = __ldcs(reinterpret_cast<const uint4 *>(tp) + lane);
            r.u1  = __ldcs(reinterpret_cast<const uint4 *>(tp + 512) + lane);
            r.d16 = __ldcs(w_scale + (tidx << 5) + lane);
        } else {
            r.u0  = make_uint4(0u, 0u, 0u, 0u);
            r.u1  = make_uint4(0u, 0u, 0u, 0u);
            r.d16 = 0u;
        }
    }

    __device__ __forceinline__ void store(uint32_t sb, const raw & r) const {
        const __half2 sch = col_ok ? __float2half2_rn(__half2float(__ushort_as_half(r.d16)) * rinvd)
                                   : __float2half2_rn(0.0f);
        auto unpack8 = [&](uint32_t w0, uint32_t w1) -> uint4 {
            uint32_t b0, b1, b2, b3;
            qpn::q8_4_to_h2(w0, b0, b1);
            b0 = qpn::h2u(__hmul2(qpn::u2h2(b0), sch));
            b1 = qpn::h2u(__hmul2(qpn::u2h2(b1), sch));
            qpn::q8_4_to_h2(w1, b2, b3);
            b2 = qpn::h2u(__hmul2(qpn::u2h2(b2), sch));
            b3 = qpn::h2u(__hmul2(qpn::u2h2(b3), sch));
            return make_uint4(b0, b1, b2, b3);
        };
        tc::detail::sts128(sb + tc::lsw(col_local, 0), unpack8(r.u0.x, r.u0.y));
        tc::detail::sts128(sb + tc::lsw(col_local, 1), unpack8(r.u0.z, r.u0.w));
        tc::detail::sts128(sb + tc::lsw(col_local, 2), unpack8(r.u1.x, r.u1.y));
        tc::detail::sts128(sb + tc::lsw(col_local, 3), unpack8(r.u1.z, r.u1.w));
    }
};

template <int32_t BN> struct b_fp16_chunks {
    const uint16_t * b;
    int64_t          ldb;
    int32_t          N;

    struct raw {
        uint4 v[4];
    };

    __device__ __forceinline__ void fetch(raw & r, int32_t col0, int32_t s) const {
        const int32_t tid = static_cast<int32_t>(threadIdx.x);
        const int32_t k0  = s * tc::kBk;
#pragma unroll
        for (int32_t i = 0; i < 4; ++i) {
            const int32_t ci  = tid + i * BN;
            const int32_t col = col0 + (ci >> 2);
            const int32_t c   = ci & 3;
            r.v[i] = (col < N)
                         ? __ldcs(reinterpret_cast<const uint4 *>(b + static_cast<int64_t>(col) * ldb + k0 + 8 * c))
                         : make_uint4(0u, 0u, 0u, 0u);
        }
    }

    __device__ __forceinline__ void store(uint32_t sb, const raw & r) const {
        const int32_t tid = static_cast<int32_t>(threadIdx.x);
#pragma unroll
        for (int32_t i = 0; i < 4; ++i) {
            const int32_t ci = tid + i * BN;
            tc::detail::sts128(sb + tc::lsw(ci >> 2, ci & 3), r.v[i]);
        }
    }
};

template <lad_wfmt FMT, bool FUSE_RELU2>
struct lad_epilogue {
    const lad_args & p;

    __device__ __forceinline__ void operator()(int32_t row, int32_t c0, const float (&v)[4]) const {
        constexpr int32_t kOff[4] = {0, 1, 4, 5};
        const float       xs      = (p.x_scale != nullptr) ? __ldg(p.x_scale + row) : 1.0f;
        float *           dst     = p.out + static_cast<int64_t>(row) * p.ldo;
#pragma unroll
        for (int32_t j = 0; j < 4; ++j) {
            const int32_t c = c0 + kOff[j];
            if (c < p.N) {
                float ws = 1.0f;
                if constexpr (FMT == lad_wfmt::mxfp8) {
                    const uint32_t rm = static_cast<uint32_t>(__ldg(static_cast<const uint8_t *>(p.row_meta) + c));
                    ws = (rm >= 7u) ? __uint_as_float((rm - 6u) << 23)
                                    : exp2f(static_cast<float>(static_cast<int32_t>(rm) - 133));
                } else if constexpr (FMT == lad_wfmt::q8_0) {
                    ws = __ldg(static_cast<const float *>(p.row_meta) + c) * (1.0f / 256.0f);
                } else {
                    if (p.row_meta != nullptr) {
                        ws = __ldg(static_cast<const float *>(p.row_meta) + c);
                    }
                }
                float val = (v[j] * xs) * ws;
                if constexpr (FUSE_RELU2) {
                    const float clamped = p.clamp_s * tanhf(val * p.inv_cs);
                    const float r       = fmaxf(0.0f, clamped);
                    val                 = tc::detail::bf16_to_f32(tc::detail::f32_to_bf16_rne(r * r));
                }
                if (p.accum_out) {
                    dst[c] += val;
                } else {
                    dst[c] = val;
                }
            }
        }
    }
};

template <int32_t BM, int32_t BN, lad_wfmt FMT, bool FUSE_RELU2>
__device__ __forceinline__ void lad_cta_body(const lad_args & p) {
    extern __shared__ uint4 lad_sm[];
    const int32_t tm   = (p.M + BM - 1) / BM;
    const int32_t tn   = (p.N + BN - 1) / BN;
    const int32_t tile = tc::detail::cta_x();
    int32_t       mt   = 0;
    int32_t       nt   = 0;
    tc::grouped_tile(tile, tm, tn, tc::kL2Group, mt, nt);
    const int32_t row0 = mt * BM;
    const int32_t col0 = nt * BN;

    const a_fp16_loader al{p.a, p.K, p.M};
    const lad_epilogue<FMT, FUSE_RELU2> epi{p};

    constexpr bool kAllowSplit = (BM < 128);
    if constexpr (FMT == lad_wfmt::mxfp8) {
        const int32_t tid    = static_cast<int32_t>(threadIdx.x);
        const int32_t col    = col0 + tid;
        const bool    col_ok = (col < p.N);
        const int32_t remax  = col_ok ? static_cast<int32_t>(__ldg(static_cast<const uint8_t *>(p.row_meta) + col)) : 127;
        const b_mxfp8_tiled bl{static_cast<const uint8_t *>(p.w_data), static_cast<const uint8_t *>(p.w_scale),
                               p.K >> 5, tid, remax, col_ok};
        tc::lgemm_at<BM, BN, kAllowSplit>(row0, p.M, col0, tile, p.K, p.splits, p.ws,
                                          reinterpret_cast<uint8_t *>(lad_sm), al, bl, epi);
    } else if constexpr (FMT == lad_wfmt::q8_0) {
        const int32_t tid    = static_cast<int32_t>(threadIdx.x);
        const int32_t col    = col0 + tid;
        const bool    col_ok = (col < p.N);
        const float   dm     = col_ok ? __ldg(static_cast<const float *>(p.row_meta) + col) : 0.0f;
        const float   rinvd  = (dm > 0.0f) ? (256.0f / dm) : 0.0f;
        const b_q8_tiled bl{static_cast<const uint8_t *>(p.w_data), static_cast<const uint16_t *>(p.w_scale),
                            p.K >> 5, tid, rinvd, col_ok};
        tc::lgemm_at<BM, BN, kAllowSplit>(row0, p.M, col0, tile, p.K, p.splits, p.ws,
                                          reinterpret_cast<uint8_t *>(lad_sm), al, bl, epi);
    } else {
        const b_fp16_chunks<BN> bl{static_cast<const uint16_t *>(p.w_data), p.K, p.N};
        tc::lgemm_at<BM, BN, kAllowSplit>(row0, p.M, col0, tile, p.K, p.splits, p.ws,
                                          reinterpret_cast<uint8_t *>(lad_sm), al, bl, epi);
    }
}

template <int32_t BM, int32_t BN, lad_wfmt FMT, bool FUSE_RELU2, int32_t MIN_BLOCKS>
__global__ void __launch_bounds__(tc::ltile<BM, BN>::threads, MIN_BLOCKS)
tc_ladder_kernel(const __grid_constant__ lad_args p) {
    lad_cta_body<BM, BN, FMT, FUSE_RELU2>(p);
}

template <lad_wfmt FMT, bool FUSE_RELU2>
cudaError_t dispatch_fused_ladder(const lad_args & p, const tc_ladder_plan & plan, cudaStream_t cs) {
    if (p.M <= 0 || p.N <= 0 || p.K <= 0) return cudaSuccess;
    const dim3 grid(static_cast<unsigned int>(plan.tiles), 1u, static_cast<unsigned int>(plan.splits));
    switch (plan.rung) {
        case 0:
            tc_ladder_kernel<8, 128, FMT, FUSE_RELU2, 4><<<grid, tc::ltile<8, 128>::threads, tc::ltile<8, 128>::smem, cs>>>(p);
            return cudaGetLastError();
        case 1:
            tc_ladder_kernel<16, 128, FMT, FUSE_RELU2, 4><<<grid, tc::ltile<16, 128>::threads, tc::ltile<16, 128>::smem, cs>>>(p);
            return cudaGetLastError();
        case 2:
            tc_ladder_kernel<32, 128, FMT, FUSE_RELU2, 4><<<grid, tc::ltile<32, 128>::threads, tc::ltile<32, 128>::smem, cs>>>(p);
            return cudaGetLastError();
        case 3:
            tc_ladder_kernel<64, 128, FMT, FUSE_RELU2, 2><<<grid, tc::ltile<64, 128>::threads, tc::ltile<64, 128>::smem, cs>>>(p);
            return cudaGetLastError();
        case 4:
            tc_ladder_kernel<128, 128, FMT, FUSE_RELU2, 1><<<grid, tc::ltile<128, 128>::threads, tc::ltile<128, 128>::smem, cs>>>(p);
            return cudaGetLastError();
        case 5:
            tc_ladder_kernel<128, 256, FMT, FUSE_RELU2, 1><<<grid, tc::ltile<128, 256>::threads, tc::ltile<128, 256>::smem, cs>>>(p);
            return cudaGetLastError();
        default:
            return cudaErrorInvalidValue;
    }
}

// Retained strictly for optional --q6k-head force_tc path (zero live MXFP8/Q8_0 unpack!).
__global__ __launch_bounds__(128, 4) void unpack_w16_q6_k_kernel(
    const uint8_t * __restrict__ w_data, int32_t N, int32_t K,
    uint16_t * __restrict__ dst_w16, float * __restrict__ w_row_scale) {
    const int32_t warp = static_cast<int32_t>(threadIdx.x) >> 5;
    const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
    const int32_t row  = static_cast<int32_t>(blockIdx.x) * 4 + warp;
    if (row >= N) return;

    const int32_t   n_sb      = K >> 8;
    const int64_t   row_bytes = static_cast<int64_t>(n_sb) * q6_k_block_bytes;
    const uint8_t * wrow      = w_data + static_cast<int64_t>(row) * row_bytes;
    uint16_t *      out_row   = dst_w16 + static_cast<int64_t>(row) * K;

    float d_max = 0.0f;
    for (int32_t sb = lane; sb < n_sb; sb += 32) {
        d_max = fmaxf(d_max, fabsf(f16_at_unaligned(wrow + static_cast<int64_t>(sb) * q6_k_block_bytes + 208)));
    }
    d_max = tc::warp_max_f32(d_max);

    const int32_t e_row = tc::range_exp14(4096.0f * d_max);
    const float   inv_r = (d_max > 0.0f && isfinite(d_max)) ? tc::pow2_f32(e_row) : 0.0f;
    if (lane == 0) {
        w_row_scale[row] = (d_max > 0.0f && isfinite(d_max)) ? tc::pow2_f32(-e_row) : 0.0f;
    }

    const int32_t in_sb    = lane * 8;
    const int32_t half_idx = in_sb >> 7;
    const int32_t quad     = (in_sb & 127) >> 5;
    const int32_t l0       = in_sb & 31;
    const bool    hi_nib   = (quad >= 2);
    const int32_t qh_sh    = quad * 2;
    const int32_t sc_idx   = in_sb >> 4;

    for (int32_t sbi = 0; sbi < n_sb; ++sbi) {
        const uint8_t * sb    = wrow + static_cast<int64_t>(sbi) * q6_k_block_bytes;
        const float     d_eff = f16_at_unaligned(sb + 208) * inv_r;
        const int8_t *  sc    = reinterpret_cast<const int8_t *>(sb + 192);
        const float     ds    = d_eff * static_cast<float>(sc[sc_idx]);
        const uint8_t * qln   = sb + half_idx * 64 + ((quad & 1) ? 32 : 0);
        const uint8_t * qhn   = sb + 128 + half_idx * 32;

        float v[8];
#pragma unroll
        for (int32_t j = 0; j < 8; ++j) {
            const int32_t  l  = l0 + j;
            const uint32_t lo = hi_nib ? (qln[l] >> 4) : (qln[l] & 0x0fu);
            const uint32_t hi = (qhn[l] >> qh_sh) & 3u;
            v[j] = ds * static_cast<float>(static_cast<int32_t>(lo | (hi << 4)) - 32);
        }
        uint4 * dst4 = reinterpret_cast<uint4 *>(out_row + static_cast<int64_t>(sbi) * 256 + in_sb);
        dst4[0] = make_uint4(tc::pack2_rn(v[0], v[1]), tc::pack2_rn(v[2], v[3]),
                             tc::pack2_rn(v[4], v[5]), tc::pack2_rn(v[6], v[7]));
    }
}

template <lad_wfmt FMT, bool FUSE_RELU2>
bool run_prefill_tc_fused(int32_t dev, const float * d_x, const void * w_data, const void * w_scale,
                          const void * row_meta, int32_t M, int32_t N, int32_t K,
                          float * d_out, cudaStream_t cs, std::string & err, bool accum_out = false) {
    prefill_scratch_view sv{};
    uint32_t *           d_split_count = nullptr;
    if (!ensure_prefill_scratch(dev, static_cast<void *>(cs), static_cast<int64_t>(M) * K, M,
                                0, 0, sv, d_split_count, err)) {
        return false;
    }

    tc::prequant_x_rows_fp16_kernel<<<static_cast<unsigned int>(M), 256, 0, cs>>>(
        d_x, M, K, sv.d_x16, sv.d_x_row_scale);
    if (!ck(cudaGetLastError(), "prequant_x_rows_fp16_kernel", err)) return false;

    const int64_t        ws_floats = (sv.d_w16 != nullptr) ? (sv.w16_elems / 2) : 0;
    const tc_ladder_plan plan      = choose_tc_ladder_plan(M, N, K, ws_floats);

    lad_args la{};
    la.a         = sv.d_x16;
    la.x_scale   = sv.d_x_row_scale;
    la.w_data    = w_data;
    la.w_scale   = w_scale;
    la.row_meta  = row_meta;
    la.out       = d_out;
    la.ldo       = N;
    la.M         = M;
    la.N         = N;
    la.K         = K;
    la.splits    = (sv.d_w16 != nullptr && d_split_count != nullptr && plan.tiles <= kMaxSplitKCounters) ? plan.splits : 1;
    la.ws.part   = (la.splits > 1) ? reinterpret_cast<float *>(sv.d_w16) : nullptr;
    la.ws.count  = (la.splits > 1) ? d_split_count : nullptr;
    la.clamp_s   = clamp_scale;
    la.inv_cs    = 1.0f / clamp_scale;
    la.accum_out = accum_out;
    tc_ladder_plan lp = plan;
    lp.splits         = la.splits;
    return ck(dispatch_fused_ladder<FMT, FUSE_RELU2>(la, lp, cs), "dispatch_fused_ladder", err);
}

template <typename UnpackFn>
bool run_prefill_tc_q6k_unpacked(int32_t dev, const float * d_x, int32_t M, int32_t N, int32_t K,
                                 float * d_out, cudaStream_t cs, std::string & err, UnpackFn && unpack_strip,
                                 bool accum_out = false) {
    prefill_scratch_view sv{};
    uint32_t *           d_split_count = nullptr;
    if (!ensure_prefill_scratch(dev, static_cast<void *>(cs), static_cast<int64_t>(M) * K, M,
                                static_cast<int64_t>(N) * K, N, sv, d_split_count, err)) {
        return false;
    }

    tc::prequant_x_rows_fp16_kernel<<<static_cast<unsigned int>(M), 256, 0, cs>>>(
        d_x, M, K, sv.d_x16, sv.d_x_row_scale);
    if (!ck(cudaGetLastError(), "prequant_x_rows_fp16_kernel", err)) return false;

    int32_t max_strip_n = static_cast<int32_t>(std::min<int64_t>(sv.w_rows_cap, sv.w16_elems / K));
    if (max_strip_n >= 256) max_strip_n = (max_strip_n / 256) * 256;
    else max_strip_n = (max_strip_n / 32) * 32;
    if (max_strip_n <= 0) {
        err = "dense_gemm: prefill w16 scratch too small for K";
        return false;
    }

    for (int32_t n0 = 0; n0 < N; n0 += max_strip_n) {
        const int32_t cur_n = std::min<int32_t>(max_strip_n, N - n0);
        if (!unpack_strip(n0, cur_n, sv.d_w16, sv.d_w_row_scale)) {
            return false;
        }
        tc_ladder_plan plan = choose_tc_ladder_plan(M, cur_n, K, 0);
        plan.splits         = 1; // sv.d_w16 holds unpacked Q6_K weights, so never alias split-K partials into it
        lad_args la{};
        la.a         = sv.d_x16;
        la.x_scale   = sv.d_x_row_scale;
        la.w_data    = sv.d_w16;
        la.row_meta  = sv.d_w_row_scale;
        la.out       = d_out + n0;
        la.ldo       = N;
        la.M         = M;
        la.N         = cur_n;
        la.K         = K;
        la.splits    = 1;
        la.accum_out = accum_out;
        if (!ck(dispatch_fused_ladder<lad_wfmt::f16, false>(la, plan, cs), "dispatch_fused_ladder(q6_k)", err)) {
            return false;
        }
    }
    return true;
}

__global__ void dense_clamped_relu2_kernel(const float * __restrict__ in, float * __restrict__ out,
                                           int64_t n, float scale, float inv_scale) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) out[i] = dense_clamped_relu2_val(in[i], scale, inv_scale);
}

__global__ void vec_add_f32_kernel(float * __restrict__ dst, const float * __restrict__ src, int64_t n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += src[i];
}

bool use_tc_regime(int32_t n_tokens, gemm_mode mode) {
    if (mode == gemm_mode::force_tc) return true;
    if (mode == gemm_mode::force_gemv) return false;
    return n_tokens > 8;
}

int32_t choose_qpn_split_k(int32_t n_tiles, int32_t n_groups) {
    if (n_tiles >= 144 || n_tiles > 256) return 1;
    int32_t want = (144 + n_tiles - 1) / n_tiles;
    if (want > qpn::kMaxSplitK) want = qpn::kMaxSplitK;
    while (want > 1 && (n_groups / want) < kQpnWarps) --want;
    return want;
}

template <qpn_wfmt FMT>
bool launch_qpn_linear(int32_t dev, const float * d_x, const uint8_t * w_data, const void * w_scale,
                       const void * row_meta,
                       int32_t N, int32_t K, int32_t n_tokens, bool fuse_relu2, bool accum_out,
                       float * d_out, cudaStream_t cs, std::string & err,
                       const qpn_prepped * prepped = nullptr, const qpn_out_view * qpn_out = nullptr) {
    if (K > qpn::kMaxK || (K % 32) != 0) {
        err = "launch_qpn_linear: K out of QPN range";
        return false;
    }
    if constexpr (FMT == qpn_wfmt::mxfp8 || FMT == qpn_wfmt::q8_0) {
        if (row_meta == nullptr) {
            err = "launch_qpn_linear: missing per-row scale metadata (row_emax/row_dmax)";
            return false;
        }
    }
    qpn::qpn_dev_scratch * sc = nullptr;
    cudaError_t            rc = cudaSuccess;
    if (!qpn::ensure_qpn_scratch(dev, cs, sc, rc)) {
        return ck(rc, "ensure_qpn_scratch", err);
    }
    const int32_t n_tiles = (N + 31) / 32;
    const int32_t n_g     = K >> 5;
    const int32_t split_k = choose_qpn_split_k(n_tiles, n_g);

    const dim3 qpn_grid(static_cast<unsigned int>(n_tiles), static_cast<unsigned int>(split_k));

    uint16_t * const qo_f16  = (qpn_out && n_tokens <= qpn::kMaxTokens) ? qpn_out->x_fp16 : nullptr;
    float * const    qo_sc   = (qpn_out && n_tokens <= qpn::kMaxTokens) ? qpn_out->x_scale : nullptr;
    const bool       qo_perm = (qpn_out != nullptr) && qpn_out->perm_e2m1;

    if (prepped != nullptr && prepped->valid(n_tokens, K)) {
        gemv_qpn_m8n8k4_kernel<FMT><<<qpn_grid, 128, 0, cs>>>(
            prepped->x_fp16, prepped->x_scale, w_data, w_scale, row_meta, N, K, n_tokens, fuse_relu2, accum_out,
            sc->d_partials, sc->d_counters, d_out, qo_f16, qo_sc, qo_perm);
        return ck(cudaGetLastError(), "gemv_qpn_m8n8k4_kernel(prepped)", err);
    }

    // Process in strips of <= 8 tokens (handles 1..8 in 1 launch, and force_gemv unit tests at T=16,64).
    for (int32_t t0 = 0; t0 < n_tokens; t0 += qpn::kMaxTokens) {
        const int32_t cur = ((n_tokens - t0) < qpn::kMaxTokens) ? (n_tokens - t0) : qpn::kMaxTokens;
        qpn::qpn_prep_row_kernel<false><<<qpn::kMaxTokens, 256, 0, cs>>>(
            d_x + static_cast<int64_t>(t0) * K, cur, K, sc->d_x_fp16, sc->d_x_scale);
        gemv_qpn_m8n8k4_kernel<FMT><<<qpn_grid, 128, 0, cs>>>(
            sc->d_x_fp16, sc->d_x_scale, w_data, w_scale, row_meta, N, K, cur, fuse_relu2, accum_out,
            sc->d_partials, sc->d_counters, (d_out != nullptr) ? (d_out + static_cast<int64_t>(t0) * N) : nullptr,
            (t0 == 0) ? qo_f16 : nullptr, (t0 == 0) ? qo_sc : nullptr, qo_perm);
    }
    return ck(cudaGetLastError(), "gemv_qpn_m8n8k4_kernel", err);
}

template <typename Fn>
bool dispatch_gemv_tn(int32_t n_tokens, Fn && fn) {
    int32_t t0 = 0;
    while (t0 < n_tokens) {
        const int32_t rem = n_tokens - t0;
        const int32_t cur = (rem > 8) ? 8 : rem;
        if (cur == 1) fn(std::integral_constant<int32_t, 1>{}, t0, cur);
        else if (cur == 2) fn(std::integral_constant<int32_t, 2>{}, t0, cur);
        else if (cur <= 4) fn(std::integral_constant<int32_t, 4>{}, t0, cur);
        else fn(std::integral_constant<int32_t, 8>{}, t0, cur);
        t0 += cur;
    }
    return true;
}

} // namespace

tc_ladder_plan choose_tc_ladder_plan(int32_t M, int32_t N, int32_t K, int64_t max_ws_floats) {
    tc_ladder_plan p{};
    if (M <= 0 || N <= 0 || K <= 0) {
        p.rung = 0; p.bm = 8; p.bn = 128; p.tiles = 0; p.splits = 1;
        return p;
    }
    if (M <= 8) {
        p.rung = 0; p.bm = 8; p.bn = 128;
    } else if (M <= 16) {
        p.rung = 1; p.bm = 16; p.bn = 128;
    } else if (M <= 32) {
        p.rung = 2; p.bm = 32; p.bn = 128;
    } else if (M <= 64) {
        p.rung = 3; p.bm = 64; p.bn = 128;
    } else {
        const int32_t ctas_128x256 = ((M + 127) / 128) * ((N + 255) / 256);
        const int32_t ctas_128x128 = ((M + 127) / 128) * ((N + 127) / 128);
        if (N >= 512 && ctas_128x256 >= 54) {
            p.rung = 5; p.bm = 128; p.bn = 256;
        } else if (ctas_128x128 >= 54) {
            p.rung = 4; p.bm = 128; p.bn = 128;
        } else {
            // Fewer than 54 128x128 tiles would underfill V100's 72 SMs at 1 CTA/SM;
            // drop to 64x128 (2 CTAs/SM, 145 regs, full split-K) to saturate all 72 SMs!
            p.rung = 3; p.bm = 64; p.bn = 128;
        }
    }
    p.tiles = ((M + p.bm - 1) / p.bm) * ((N + p.bn - 1) / p.bn);
    const int32_t k_stages = K / 32;
    int32_t       splits   = 1;
    // Rungs 0..3 (BM <= 64, 2-4 CTAs/SM, <=147 regs) carry full ordered split-K;
    // Rungs 4..5 (BM = 128, 1 CTA/SM) run splits = 1 so every SM70 kernel stays STACK:0 LOCAL:0.
    if (p.bm < 128 && p.tiles < 108 && k_stages >= 4) {
        const int32_t max_s = std::min<int32_t>(16, k_stages / 2);
        // Pick smallest power-of-2 split in {1, 2, 4, 8} so tiles * splits >= 72 (and <= max_s).
        for (int32_t cand : {1, 2, 4, 8}) {
            if (cand > max_s) break;
            splits = cand;
            if (p.tiles * splits >= 72) break;
        }
        if (max_ws_floats > 0) {
            while (splits > 1 &&
                   static_cast<int64_t>(p.tiles) * splits * p.bm * p.bn > max_ws_floats) {
                splits >>= 1;
            }
        }
    }
    p.splits = splits;
    return p;
}

void set_prefill_scratch(int32_t dev, const prefill_scratch_view & view) {
    if (dev < 0 || dev >= kMaxDevices) return;
    std::lock_guard<std::mutex> lk(g_scratch_mu);
    g_scratch[dev].ext     = view;
    g_scratch[dev].has_ext = (view.d_w16 != nullptr && view.d_x16 != nullptr);
}

void clear_prefill_scratch(int32_t dev) {
    if (dev < 0 || dev >= kMaxDevices) return;
    std::lock_guard<std::mutex> lk(g_scratch_mu);
    g_scratch[dev].ext     = prefill_scratch_view{};
    g_scratch[dev].has_ext = false;
    for (int32_t i = 0; i < kMaxStreamScratch; ++i) {
        // Retain d_split_count (4 KiB zeroed buffer) across resets to avoid GPU free races.
        g_scratch[dev].slots[i].stream = nullptr;
        g_scratch[dev].slots[i].view   = prefill_scratch_view{};
        g_scratch[dev].slots[i].active = false;
    }
}

void set_prefill_scratch(int32_t dev, void * stream, const prefill_scratch_view & view) {
    if (dev < 0 || dev >= kMaxDevices) return;
    if (stream == nullptr) {
        set_prefill_scratch(dev, view);
        return;
    }
    std::lock_guard<std::mutex> lk(g_scratch_mu);
    auto & ds = g_scratch[dev];
    int32_t empty = -1;
    for (int32_t i = 0; i < kMaxStreamScratch; ++i) {
        if (ds.slots[i].active && ds.slots[i].stream == stream) {
            ds.slots[i].view   = view;
            ds.slots[i].active = (view.d_w16 != nullptr && view.d_x16 != nullptr);
            return;
        }
        if (!ds.slots[i].active && empty < 0) empty = i;
    }
    if (empty >= 0) {
        ds.slots[empty].stream = stream;
        ds.slots[empty].view   = view;
        ds.slots[empty].active = (view.d_w16 != nullptr && view.d_x16 != nullptr);
    }
}

void clear_prefill_scratch(int32_t dev, void * stream) {
    if (dev < 0 || dev >= kMaxDevices) return;
    if (stream == nullptr) {
        clear_prefill_scratch(dev);
        return;
    }
    std::lock_guard<std::mutex> lk(g_scratch_mu);
    auto & ds = g_scratch[dev];
    for (int32_t i = 0; i < kMaxStreamScratch; ++i) {
        if (ds.slots[i].active && ds.slots[i].stream == stream) {
            ds.slots[i].stream = nullptr;
            ds.slots[i].view   = prefill_scratch_view{};
            ds.slots[i].active = false;
        }
    }
}

bool launch_prequant_x_fp16(int32_t dev, const float * d_x, int32_t rows, int32_t cols,
                            uint16_t * d_x16, float * d_x_scale, void * stream, std::string & err) {
    if (rows <= 0) return true;
    if (cols <= 0 || (cols % 32) != 0) {
        err = "launch_prequant_x_fp16: cols must be positive multiple of 32";
        return false;
    }
    if (!ck(cudaSetDevice(dev), "cudaSetDevice", err)) return false;
    tc::prequant_x_rows_fp16_kernel<<<static_cast<unsigned int>(rows), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        d_x, rows, cols, d_x16, d_x_scale);
    return ck(cudaGetLastError(), "prequant_x_rows_fp16_kernel", err);
}

bool launch_vec_add_f32(int32_t dev, float * d_dst, const float * d_src, int64_t n_elems,
                        void * stream, std::string & err) {
    if (n_elems <= 0) return true;
    if (!ck(cudaSetDevice(dev), "cudaSetDevice", err)) return false;
    const unsigned int blocks = static_cast<unsigned int>((n_elems + 255) / 256);
    vec_add_f32_kernel<<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(d_dst, d_src, n_elems);
    return ck(cudaGetLastError(), "vec_add_f32_kernel", err);
}

bool launch_linear_mxfp8(int32_t dev, const float * d_x, const mxfp8_mat & w, int32_t n_tokens,
                         float * d_out, void * stream, std::string & err, gemm_mode mode,
                         bool fuse_clamped_relu2, bool accum_out, const qpn_prepped * prepped,
                         const qpn_out_view * qpn_out) {
    if (n_tokens <= 0) return true;
    if (w.rows <= 0 || w.cols <= 0 || (w.cols % mx_group) != 0) {
        err = "launch_linear_mxfp8: invalid weight shape";
        return false;
    }
    if (!ck(cudaSetDevice(dev), "cudaSetDevice", err)) return false;
    cudaStream_t cs = static_cast<cudaStream_t>(stream);

    if (use_tc_regime(n_tokens, mode)) {
        if (w.row_emax == nullptr) {
            err = "launch_linear_mxfp8: missing row_emax metadata";
            return false;
        }
        if (fuse_clamped_relu2) {
            return run_prefill_tc_fused<lad_wfmt::mxfp8, true>(
                dev, d_x, w.data, w.scale, w.row_emax, n_tokens, w.rows, w.cols, d_out, cs, err, accum_out);
        }
        return run_prefill_tc_fused<lad_wfmt::mxfp8, false>(
            dev, d_x, w.data, w.scale, w.row_emax, n_tokens, w.rows, w.cols, d_out, cs, err, accum_out);
    }

    return launch_qpn_linear<qpn_wfmt::mxfp8>(dev, d_x, w.data, w.scale, w.row_emax, w.rows, w.cols, n_tokens,
                                              fuse_clamped_relu2, accum_out, d_out, cs, err, prepped, qpn_out);
}

bool launch_linear_quant(int32_t dev, const float * d_x, const quant_mat & w, int32_t n_tokens,
                         float * d_out, void * stream, std::string & err, gemm_mode mode,
                         bool accum_out, const qpn_prepped * prepped, const qpn_out_view * qpn_out) {
    if (n_tokens <= 0) return true;
    if (w.dtype == mat_dtype::f16) {
        return launch_linear_f16(dev, d_x, reinterpret_cast<const uint16_t *>(w.data),
                                 w.rows, w.cols, n_tokens, d_out, stream, err, mode, accum_out, prepped);
    }
    if (!ck(cudaSetDevice(dev), "cudaSetDevice", err)) return false;
    cudaStream_t cs = static_cast<cudaStream_t>(stream);

    if (w.dtype == mat_dtype::q8_0) {
        if (w.rows <= 0 || w.cols <= 0 || (w.cols % q8_0_group) != 0 || !w.data || !w.scale) {
            err = "launch_linear_quant(q8_0): invalid shape or null planar scale";
            return false;
        }
        if (use_tc_regime(n_tokens, mode)) {
            if (w.row_dmax == nullptr) {
                err = "launch_linear_quant(q8_0): missing row_dmax metadata";
                return false;
            }
            return run_prefill_tc_fused<lad_wfmt::q8_0, false>(
                dev, d_x, w.data, w.scale, w.row_dmax, n_tokens, w.rows, w.cols, d_out, cs, err, accum_out);
        }
        return launch_qpn_linear<qpn_wfmt::q8_0>(dev, d_x, w.data, w.scale, w.row_dmax, w.rows, w.cols, n_tokens,
                                                 false, accum_out, d_out, cs, err, prepped, qpn_out);
    }

    if (w.dtype == mat_dtype::q6_k) {
        if (w.rows <= 0 || w.cols <= 0 || (w.cols % q6_k_group) != 0) {
            err = "launch_linear_quant(q6_k): invalid shape";
            return false;
        }
        if (use_tc_regime(n_tokens, mode)) {
            const int64_t row_bytes = static_cast<int64_t>(w.cols >> 8) * q6_k_block_bytes;
            return run_prefill_tc_q6k_unpacked(
                dev, d_x, n_tokens, w.rows, w.cols, d_out, cs, err,
                [&](int32_t n0, int32_t cur_n, uint16_t * d_w16, float * d_ws) -> bool {
                    const unsigned int blocks = static_cast<unsigned int>((cur_n + 3) / 4);
                    unpack_w16_q6_k_kernel<<<blocks, 128, 0, cs>>>(
                        w.data + static_cast<int64_t>(n0) * row_bytes, cur_n, w.cols, d_w16, d_ws);
                    return ck(cudaGetLastError(), "unpack_w16_q6_k_kernel", err);
                },
                accum_out);
        }
        const unsigned int blocks = static_cast<unsigned int>((w.rows + kGemvWarps - 1) / kGemvWarps);
        dispatch_gemv_tn(n_tokens, [&](auto tn_tag, int32_t t0, int32_t cur) {
            gemv_q6_k_kernel<tn_tag.value><<<blocks, 128, 0, cs>>>(
                d_x + static_cast<int64_t>(t0) * w.cols, w.data, w.rows, w.cols, cur,
                d_out + static_cast<int64_t>(t0) * w.rows);
        });
        return ck(cudaGetLastError(), "gemv_q6_k_kernel", err);
    }

    err = "launch_linear_quant: unsupported mat_dtype";
    return false;
}

bool launch_linear_f16(int32_t dev, const float * d_x, const uint16_t * d_w_f16,
                       int32_t rows, int32_t cols, int32_t n_tokens,
                       float * d_out, void * stream, std::string & err, gemm_mode mode,
                       bool accum_out, const qpn_prepped * prepped) {
    if (n_tokens <= 0) return true;
    if (rows <= 0 || cols <= 0 || (cols % 32) != 0) {
        err = "launch_linear_f16: invalid shape";
        return false;
    }
    if (!ck(cudaSetDevice(dev), "cudaSetDevice", err)) return false;
    cudaStream_t cs = static_cast<cudaStream_t>(stream);

    if (use_tc_regime(n_tokens, mode)) {
        return run_prefill_tc_fused<lad_wfmt::f16, false>(
            dev, d_x, d_w_f16, nullptr, nullptr, n_tokens, rows, cols, d_out, cs, err, accum_out);
    }

    return launch_qpn_linear<qpn_wfmt::f16>(dev, d_x, reinterpret_cast<const uint8_t *>(d_w_f16), nullptr, nullptr,
                                            rows, cols, n_tokens, false, accum_out, d_out, cs, err, prepped);
}

bool launch_dense_clamped_relu2(int32_t dev, const float * d_in, float * d_out, int64_t n_elems,
                                float scale, void * stream, std::string & err) {
    if (n_elems <= 0) return true;
    if (!ck(cudaSetDevice(dev), "cudaSetDevice", err)) return false;
    const unsigned int blocks = static_cast<unsigned int>((n_elems + 255) / 256);
    dense_clamped_relu2_kernel<<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        d_in, d_out, n_elems, scale, 1.0f / scale);
    return ck(cudaGetLastError(), "dense_clamped_relu2_kernel", err);
}

bool run_tp2_dense_ffn_local(const int32_t devs[2], const float * const d_x[2],
                             const mxfp8_mat * const w1[2], const mxfp8_mat * const w2[2],
                             int32_t n_tokens, float * const d_mid[2], float * const d_out[2],
                             void * const streams[2], std::string & err, gemm_mode mode,
                             const qpn_prepped * const x_prepped[2],
                             const qpn_out_view * const qpn_mid[2]) {
    if (n_tokens <= 0) return true;
    const bool use_fused_mid = !use_tc_regime(n_tokens, mode) && qpn_mid != nullptr &&
                               qpn_mid[0] != nullptr && qpn_mid[1] != nullptr;
    for (int32_t c = 0; c < 2; ++c) {
        const qpn_prepped *  xp = (x_prepped != nullptr) ? x_prepped[c] : nullptr;
        const qpn_out_view * mo = use_fused_mid ? qpn_mid[c] : nullptr;
        float *              w1_out = use_fused_mid ? nullptr : d_mid[c];
        if (!launch_linear_mxfp8(devs[c], d_x[c], *w1[c], n_tokens, w1_out, streams[c], err, mode,
                                 /*fuse_clamped_relu2=*/true, /*accum_out=*/false, xp, mo)) {
            return false;
        }
        qpn_prepped mid_prep{};
        const qpn_prepped * mp = nullptr;
        if (use_fused_mid) {
            mid_prep.x_fp16  = mo->x_fp16;
            mid_prep.x_scale = mo->x_scale;
            mid_prep.T       = n_tokens;
            mid_prep.K       = w1[c]->rows;
            mp               = &mid_prep;
        }
        if (!launch_linear_mxfp8(devs[c], d_mid[c], *w2[c], n_tokens, d_out[c], streams[c], err, mode,
                                 /*fuse_clamped_relu2=*/false, /*accum_out=*/false, mp, nullptr)) {
            return false;
        }
    }
    return true;
}

bool run_tp2_dense_ffn(const int32_t devs[2], const float * const d_x[2],
                       const mxfp8_mat * const w1[2], const mxfp8_mat * const w2[2],
                       int32_t n_tokens, float * const d_mid[2], float * const d_out[2],
                       void * const streams[2], fn::xchg::mnfl::tp_p2p & p2p, int32_t p2p_channel,
                       std::string & err, gemm_mode mode,
                       const qpn_prepped * const x_prepped[2],
                       const qpn_out_view * const qpn_mid[2]) {
    if (n_tokens <= 0) return true;
    if (!run_tp2_dense_ffn_local(devs, d_x, w1, w2, n_tokens, d_mid, d_out, streams, err, mode, x_prepped, qpn_mid)) {
        return false;
    }
    return p2p.all_reduce_f32(p2p_channel, d_out[0], d_out[1], static_cast<int64_t>(n_tokens) * w2[0]->rows, err);
}

bool run_tp2_mtp_entry(const int32_t devs[2], const mtp_weights_dev * const mtp[2],
                       const float * d_next_emb_rank0, const float * d_hidden_h_rank1,
                       int32_t n_tokens, float * const d_norm_scratch[2], float * const d_x0_out[2],
                       void * const streams[2], fn::xchg::mnfl::tp_p2p & p2p, int32_t p2p_channel,
                       std::string & err, gemm_mode mode, const qpn_out_view * const qpn_norm[2]) {
    if (n_tokens <= 0) return true;
    const bool use_qpn = !use_tc_regime(n_tokens, mode) && n_tokens <= qpn::kMaxTokens &&
                         qpn_norm != nullptr && qpn_norm[0] != nullptr && qpn_norm[1] != nullptr;
    qpn_prepped p0{use_qpn ? qpn_norm[0]->x_fp16 : nullptr, use_qpn ? qpn_norm[0]->x_scale : nullptr, n_tokens, dim};
    qpn_prepped p1{use_qpn ? qpn_norm[1]->x_fp16 : nullptr, use_qpn ? qpn_norm[1]->x_scale : nullptr, n_tokens, dim};
    if (!launch_rms_norm_f32(devs[0], d_next_emb_rank0, mtp[0]->mtp_norm_e, n_tokens, dim, norm_eps,
                             use_qpn ? nullptr : d_norm_scratch[0], streams[0], err, 0, 0,
                             use_qpn ? qpn_norm[0]->x_fp16 : nullptr, use_qpn ? qpn_norm[0]->x_scale : nullptr) ||
        !launch_linear_mxfp8(devs[0], d_norm_scratch[0], mtp[0]->mtp_linear, n_tokens, d_x0_out[0], streams[0], err,
                             mode, false, false, use_qpn ? &p0 : nullptr)) {
        return false;
    }
    if (!launch_rms_norm_f32(devs[1], d_hidden_h_rank1, mtp[1]->mtp_norm_h, n_tokens, dim, norm_eps,
                             use_qpn ? nullptr : d_norm_scratch[1], streams[1], err, 0, 0,
                             use_qpn ? qpn_norm[1]->x_fp16 : nullptr, use_qpn ? qpn_norm[1]->x_scale : nullptr) ||
        !launch_linear_mxfp8(devs[1], d_norm_scratch[1], mtp[1]->mtp_linear, n_tokens, d_x0_out[1], streams[1], err,
                             mode, false, false, use_qpn ? &p1 : nullptr)) {
        return false;
    }
    return p2p.all_reduce_f32(p2p_channel, d_x0_out[0], d_x0_out[1], static_cast<int64_t>(n_tokens) * dim, err);
}

} // namespace fn::mnfl
