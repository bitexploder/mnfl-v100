#include "fn/mnfl/kernels/latent_moe.h"

#include "fn/mnfl/kernels/qpn_mma.cuh"
#include "fn/mnfl/kernels/tc_prefill.cuh"
#include "fn/mnfl/kernels/wide_residual.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>

namespace fn::mnfl {

namespace {

bool ck(cudaError_t rc, const char * op, std::string & err) {
    if (rc == cudaSuccess) {
        return true;
    }
    err = std::string("latent_moe: ") + op + ": " + cudaGetErrorString(rc);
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

// MoE clamped_relu2 (moe.py:195-200): cast clamped value to BF16 BEFORE squaring, then store as native FP16.
// Because 0 <= r <= 16 -> 0 <= r^2 <= 256, BF16-rounded values are 100% lossless in FP16!
__device__ __forceinline__ uint16_t moe_clamped_relu2_f16(float x) {
    const uint16_t c16 = f32_to_bf16_rne_dev(clamp_scale * tanhf(x * (1.0f / clamp_scale)));
    const float    r   = fmaxf(0.0f, bf16_to_f32_dev(c16));
    const float    r2  = bf16_to_f32_dev(f32_to_bf16_rne_dev(r * r));
    return __half_as_ushort(__float2half_rn(r2));
}

__device__ __forceinline__ void mma884(float (&d)[8], uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 {%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9}, "
                 "{%10, %11}, {%0, %1, %2, %3, %4, %5, %6, %7};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
                 : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t float_to_ordered_u32(float x) {
    if (isnan(x)) {
        return 0xffffffffu;
    }
    const uint32_t u = __float_as_uint(x);
    return (u & 0x80000000u) ? (~u) : (u ^ 0x80000000u);
}

// =================================================================================================
// 1. Score-Space Bias Top-10-of-512 Router Kernel (1 CTA = 256 threads per token, STACK:0 LOCAL:0)
// =================================================================================================

__global__ __launch_bounds__(256, 2) void sigmoid_bias_topk10_kernel(
    const float * __restrict__ logits, const float * __restrict__ biases, int32_t n_tokens,
    int32_t * __restrict__ topk_ids, float * __restrict__ topk_weights) {
    __shared__ uint64_t s_packed[moe_n_experts];
    __shared__ float    s_scores[moe_n_experts];
    __shared__ uint64_t s_wmax[8];
    __shared__ int32_t  s_ids[moe_top_k];
    __shared__ float    s_sel_scores[moe_top_k];

    const int32_t t    = static_cast<int32_t>(blockIdx.x);
    const int32_t tid  = static_cast<int32_t>(threadIdx.x);
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;
    if (t >= n_tokens) {
        return;
    }

    const float * row = logits + static_cast<int64_t>(t) * moe_n_experts;

#pragma unroll
    for (int32_t j = 0; j < 2; ++j) {
        const int32_t  e     = tid + j * 256;
        const float    l     = row[e];
        const float    score = __fdiv_rn(1.0f, 1.0f + expf(-l));
        const float    key   = score + biases[e];
        const uint32_t ord   = float_to_ordered_u32(key);
        s_packed[e] = (static_cast<uint64_t>(ord) << 32) | static_cast<uint64_t>(moe_n_experts - 1 - e);
        s_scores[e] = score;
    }
    __syncthreads();

#pragma unroll 1
    for (int32_t k = 0; k < moe_top_k; ++k) {
        uint64_t       best = s_packed[tid];
        const uint64_t v2   = s_packed[tid + 256];
        if (v2 > best) best = v2;

#pragma unroll
        for (int32_t off = 16; off > 0; off >>= 1) {
            const uint64_t o = __shfl_xor_sync(0xffffffffu, best, off);
            if (o > best) best = o;
        }
        if (lane == 0) {
            s_wmax[warp] = best;
        }
        __syncthreads();

        if (warp == 0) {
            uint64_t b = (lane < 8) ? s_wmax[lane] : 0ull;
#pragma unroll
            for (int32_t off = 4; off > 0; off >>= 1) {
                const uint64_t o = __shfl_xor_sync(0xffffffffu, b, off);
                if (o > b) b = o;
            }
            if (lane == 0) {
                const int32_t eid = (moe_n_experts - 1) - static_cast<int32_t>(b & 0xffffffffull);
                s_ids[k]          = eid;
                s_sel_scores[k]   = s_scores[eid];
                s_packed[eid]     = 0ull;
            }
        }
        __syncthreads();
    }

    if (tid < moe_top_k) {
        float sum = 0.0f;
#pragma unroll
        for (int32_t k = 0; k < moe_top_k; ++k) {
            sum += s_sel_scores[k];
        }
        const int64_t dst = static_cast<int64_t>(t) * moe_top_k + tid;
        topk_ids[dst]     = s_ids[tid];
        topk_weights[dst] = (s_sel_scores[tid] / sum) * moe_routed_scale;
    }
}

// =================================================================================================
// 2. Decode / Verify (1 <= T <= 8): High-Occupancy Volta SM70 QPN m8n8k4 over Bundled 32x32 MXFP4.
// 100% 32B-aligned contiguous 512B warp loads (__ldcs uint4 + row_in_tile bijection).
// Zero shared-memory weight staging, zero float dequantization (e2m1_h2 -> HMMA.884).
// T=1: direct top-10 (0 dedup launch); 2<=T<=8: active-expert dedup (each unique expert read ONCE).
// W1 writes mid_act directly in mma_e2m1_pos8 order -> W2 needs ZERO prep kernel!
// =================================================================================================

__global__ __launch_bounds__(128, 1) void build_moe_active_table_kernel(
    const int32_t * __restrict__ topk_ids, const float * __restrict__ topk_weights, int32_t T,
    int32_t * __restrict__ uniq_eids, uint8_t * __restrict__ uniq_mask,
    float * __restrict__ uniq_wgt, int32_t * __restrict__ uniq_mid_off, int32_t * __restrict__ num_uniq) {
    __shared__ int32_t s_seen[moe_n_experts];
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    for (int32_t e = tid; e < moe_n_experts; e += 128) {
        s_seen[e] = -1;
    }
    __syncthreads();

    if (tid == 0) {
        int32_t n_u = 0;
        const int32_t total_pairs = T * moe_top_k;
        for (int32_t p = 0; p < total_pairs; ++p) {
            const int32_t eid = topk_ids[p];
            const int32_t tok = p / moe_top_k;
            const float   wgt = topk_weights[p];
            int32_t       u   = s_seen[eid];
            if (u < 0) {
                u            = n_u++;
                s_seen[eid]  = u;
                uniq_eids[u] = eid;
                uniq_mask[u] = 0u;
                for (int32_t t = 0; t < 8; ++t) {
                    uniq_wgt[u * 8 + t] = 0.0f;
                }
            }
            uniq_mask[u]          |= static_cast<uint8_t>(1u << tok);
            uniq_wgt[u * 8 + tok] += wgt;
        }
        int32_t off = 0;
        for (int32_t u = 0; u < n_u; ++u) {
            uniq_mid_off[u] = off;
            off += __popc(static_cast<uint32_t>(uniq_mask[u]));
        }
        *num_uniq = n_u;
    }
}

// W1 QPN: Grid = (64, max_uniq), Block = 128 threads (4 warps/CTA -> 6 K-tiles/warp = 2 x kBatch=3).
// e2m1_h2_unit + FP16 scale fold BEFORE mma884 -> single acc[8], REG <= 64 (8 CTAs/SM), STACK:0 LOCAL:0!
// Writes mid_act[mid_off + active_rank, rt*32 + mma_e2m1_pos8(row)] in native FP16 (ready for W2 HMMA!).
__global__ __launch_bounds__(128, 8) void mxfp4_w1_qpn_kernel(
    const uint16_t * __restrict__ x_fp16, const float * __restrict__ x_scale,
    const int32_t * __restrict__ eids, const uint8_t * __restrict__ uniq_mask,
    const int32_t * __restrict__ uniq_mid_off, const int32_t * __restrict__ num_uniq,
    const uint8_t * __restrict__ w1_bundled, const uint8_t * __restrict__ w1_row_emax,
    uint16_t * __restrict__ mid_act) {
    const int32_t u = static_cast<int32_t>(blockIdx.y);
    if (uniq_mask != nullptr && u >= *num_uniq) {
        return;
    }

    __shared__ float s_red[4][8][33];

    const int32_t tid         = static_cast<int32_t>(threadIdx.x);
    const int32_t warp        = tid >> 5;
    const int32_t lane        = tid & 31;
    const int32_t qp          = (lane >> 2) & 3;
    const int32_t r           = (lane & 3) + ((lane & 16) ? 4 : 0);
    const int32_t row_in_tile = qp * 8 + r; // 0..31 bijection across warp!
    const int32_t rt          = static_cast<int32_t>(blockIdx.x);
    const int32_t eid         = eids[u];

    const uint8_t * rt_base = w1_bundled + static_cast<int64_t>(eid) * mxfp4_w1_expert_bytes +
                              static_cast<int64_t>(rt) * mxfp4_w1_kt * mxfp4_tile_bytes;
    const uint8_t * emax_rt = w1_row_emax + static_cast<int64_t>(eid) * moe_local_inter + rt * 32;
    const int32_t   remax   = static_cast<int32_t>(__ldg(emax_rt + row_in_tile));

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    auto exec_w1_kt = [&](int32_t kt, uint4 w, uint8_t eg) {
        const int32_t  diff = static_cast<int32_t>(eg) - remax + 27;
        const uint32_t e16  = (diff > 0) ? static_cast<uint32_t>(diff) : 0u;
        const __half2  sch  = qpn::u2h2((e16 << 10) | (e16 << 26));
        const uint4 *  ax   = reinterpret_cast<const uint4 *>(x_fp16 + static_cast<int64_t>(kt * 8 + r) * 32);
        const uint32_t ww[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
        for (int32_t m = 0; m < 4; ++m) {
            const uint4    a  = __ldg(ax + m);
            const uint32_t wi = ww[m];
            const uint32_t b0 = qpn::h2u(__hmul2(qpn::u2h2(qpn::e2m1_h2_unit(wi)), sch));
            const uint32_t b1 = qpn::h2u(__hmul2(qpn::u2h2(qpn::e2m1_h2_unit(wi >> 4)), sch));
            qpn::mma884(acc, a.x, a.y, b0, b1);
            const uint32_t b2 = qpn::h2u(__hmul2(qpn::u2h2(qpn::e2m1_h2_unit(wi >> 8)), sch));
            const uint32_t b3 = qpn::h2u(__hmul2(qpn::u2h2(qpn::e2m1_h2_unit(wi >> 12)), sch));
            qpn::mma884(acc, a.z, a.w, b2, b3);
        }
    };

    // mxfp4_w1_kt = 24, 4 warps -> 6 tiles/warp = 2 x kBatch=3 pipelined __ldcs batches (zero tail!).
#pragma unroll 1
    for (int32_t b = 0; b < 2; ++b) {
        const int32_t   kt0 = warp + b * 12;
        const int32_t   kt1 = kt0 + 4;
        const int32_t   kt2 = kt0 + 8;
        const uint8_t * t0  = rt_base + static_cast<int64_t>(kt0) * mxfp4_tile_bytes;
        const uint8_t * t1  = rt_base + static_cast<int64_t>(kt1) * mxfp4_tile_bytes;
        const uint8_t * t2  = rt_base + static_cast<int64_t>(kt2) * mxfp4_tile_bytes;
        const uint4     w0  = __ldcs(reinterpret_cast<const uint4 *>(t0) + row_in_tile);
        const uint8_t   e0  = __ldcs(t0 + mxfp4_tile_data_bytes + row_in_tile);
        const uint4     w1  = __ldcs(reinterpret_cast<const uint4 *>(t1) + row_in_tile);
        const uint8_t   e1  = __ldcs(t1 + mxfp4_tile_data_bytes + row_in_tile);
        const uint4     w2  = __ldcs(reinterpret_cast<const uint4 *>(t2) + row_in_tile);
        const uint8_t   e2  = __ldcs(t2 + mxfp4_tile_data_bytes + row_in_tile);
        exec_w1_kt(kt0, w0, e0);
        exec_w1_kt(kt1, w1, e1);
        exec_w1_kt(kt2, w2, e2);
    }

#pragma unroll
    for (int32_t i = 0; i < 8; ++i) {
        s_red[warp][qpn::c_token(lane, i)][qp * 8 + qpn::c_row_in_qp(lane, i)] = acc[i];
    }
    __syncthreads();

    const uint32_t mask    = (uniq_mask != nullptr) ? static_cast<uint32_t>(uniq_mask[u]) : 1u;
    const int32_t  mid_off = (uniq_mid_off != nullptr) ? uniq_mid_off[u] : u;

#pragma unroll
    for (int32_t pass = 0; pass < 2; ++pass) {
        const int32_t idx = tid + pass * 128;
        const int32_t tok = idx >> 5;
        const int32_t row = idx & 31;
        if ((mask & (1u << tok)) != 0u) {
            const uint32_t rm  = emax_rt[row];
            const float    rsc = (rm >= 13u) ? __uint_as_float((rm - 12u) << 23)
                                             : exp2f(static_cast<float>(static_cast<int32_t>(rm) - 139));
            const float    sum = ((s_red[0][tok][row] + s_red[1][tok][row]) +
                                  (s_red[2][tok][row] + s_red[3][tok][row])) * (rsc * x_scale[tok]);
            const int32_t  a   = __popc(mask & ((1u << tok) - 1u));
            mid_act[static_cast<int64_t>(mid_off + a) * moe_local_inter + rt * 32 + qpn::mma_e2m1_pos8(row)] =
                moe_clamped_relu2_f16(sum);
        }
    }
}

// W2 QPN: Grid = (24, max_uniq), Block = 256 threads (8 warps/CTA -> 8 K-tiles/warp = 2 x kBatch=4).
// e2m1_h2_unit + FP16 scale fold BEFORE mma884 -> single acc[8], REG <= 64 (4 CTAs/SM = 32 warps/SM), STACK:0 LOCAL:0!
// Reads mid_act directly in mma_e2m1_pos8 order (x_scale = 1.0f, ZERO prep kernel!).
__global__ __launch_bounds__(256, 4) void mxfp4_w2_qpn_kernel(
    const uint16_t * __restrict__ mid_act, const int32_t * __restrict__ eids,
    const uint8_t * __restrict__ uniq_mask, const float * __restrict__ wgt_table,
    const int32_t * __restrict__ uniq_mid_off, const int32_t * __restrict__ num_uniq,
    const uint8_t * __restrict__ w2_bundled, const uint8_t * __restrict__ w2_row_emax,
    float * __restrict__ routed_latent) {
    const int32_t u = static_cast<int32_t>(blockIdx.y);
    if (uniq_mask != nullptr && u >= *num_uniq) {
        return;
    }

    __shared__ float s_red[8][8][33];

    const int32_t  tid         = static_cast<int32_t>(threadIdx.x);
    const int32_t  warp        = tid >> 5;
    const int32_t  lane        = tid & 31;
    const int32_t  qp          = (lane >> 2) & 3;
    const int32_t  r           = (lane & 3) + ((lane & 16) ? 4 : 0);
    const int32_t  row_in_tile = qp * 8 + r;
    const int32_t  rt          = static_cast<int32_t>(blockIdx.x);
    const int32_t  eid         = eids[u];
    const uint32_t mask        = (uniq_mask != nullptr) ? static_cast<uint32_t>(uniq_mask[u]) : 1u;
    const int32_t  mid_off     = (uniq_mid_off != nullptr) ? uniq_mid_off[u] : u;

    const bool       r_active  = ((mask & (1u << r)) != 0u);
    const uint16_t * my_mid_bp = r_active
        ? (mid_act + static_cast<int64_t>(mid_off + __popc(mask & ((1u << r) - 1u))) * moe_local_inter)
        : nullptr;

    const uint8_t * rt_base = w2_bundled + static_cast<int64_t>(eid) * mxfp4_w2_expert_bytes +
                              static_cast<int64_t>(rt) * mxfp4_w2_kt * mxfp4_tile_bytes;
    const uint8_t * emax_rt = w2_row_emax + static_cast<int64_t>(eid) * moe_latent + rt * 32;
    const int32_t   remax   = static_cast<int32_t>(__ldg(emax_rt + row_in_tile));

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    auto exec_w2_kt = [&](int32_t kt, uint4 w, uint8_t eg) {
        const int32_t  diff = static_cast<int32_t>(eg) - remax + 27;
        const uint32_t e16  = (diff > 0) ? static_cast<uint32_t>(diff) : 0u;
        const __half2  sch  = qpn::u2h2((e16 << 10) | (e16 << 26));
        const uint4 *  ax   = r_active ? reinterpret_cast<const uint4 *>(my_mid_bp + kt * 32) : nullptr;
        const uint32_t ww[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
        for (int32_t m = 0; m < 4; ++m) {
            const uint4    a  = r_active ? __ldg(ax + m) : make_uint4(0u, 0u, 0u, 0u);
            const uint32_t wi = ww[m];
            const uint32_t b0 = qpn::h2u(__hmul2(qpn::u2h2(qpn::e2m1_h2_unit(wi)), sch));
            const uint32_t b1 = qpn::h2u(__hmul2(qpn::u2h2(qpn::e2m1_h2_unit(wi >> 4)), sch));
            qpn::mma884(acc, a.x, a.y, b0, b1);
            const uint32_t b2 = qpn::h2u(__hmul2(qpn::u2h2(qpn::e2m1_h2_unit(wi >> 8)), sch));
            const uint32_t b3 = qpn::h2u(__hmul2(qpn::u2h2(qpn::e2m1_h2_unit(wi >> 12)), sch));
            qpn::mma884(acc, a.z, a.w, b2, b3);
        }
    };

    // mxfp4_w2_kt = 64, 8 warps -> 8 tiles/warp = 2 x kBatch=4 pipelined __ldcs batches (zero tail!).
#pragma unroll 1
    for (int32_t b = 0; b < 2; ++b) {
        const int32_t   kt0 = warp + b * 32;
        const int32_t   kt1 = kt0 + 8;
        const int32_t   kt2 = kt0 + 16;
        const int32_t   kt3 = kt0 + 24;
        const uint8_t * t0  = rt_base + static_cast<int64_t>(kt0) * mxfp4_tile_bytes;
        const uint8_t * t1  = rt_base + static_cast<int64_t>(kt1) * mxfp4_tile_bytes;
        const uint8_t * t2  = rt_base + static_cast<int64_t>(kt2) * mxfp4_tile_bytes;
        const uint8_t * t3  = rt_base + static_cast<int64_t>(kt3) * mxfp4_tile_bytes;
        const uint4     w0  = __ldcs(reinterpret_cast<const uint4 *>(t0) + row_in_tile);
        const uint8_t   e0  = __ldcs(t0 + mxfp4_tile_data_bytes + row_in_tile);
        const uint4     w1  = __ldcs(reinterpret_cast<const uint4 *>(t1) + row_in_tile);
        const uint8_t   e1  = __ldcs(t1 + mxfp4_tile_data_bytes + row_in_tile);
        const uint4     w2  = __ldcs(reinterpret_cast<const uint4 *>(t2) + row_in_tile);
        const uint8_t   e2  = __ldcs(t2 + mxfp4_tile_data_bytes + row_in_tile);
        const uint4     w3  = __ldcs(reinterpret_cast<const uint4 *>(t3) + row_in_tile);
        const uint8_t   e3  = __ldcs(t3 + mxfp4_tile_data_bytes + row_in_tile);
        exec_w2_kt(kt0, w0, e0);
        exec_w2_kt(kt1, w1, e1);
        exec_w2_kt(kt2, w2, e2);
        exec_w2_kt(kt3, w3, e3);
    }

#pragma unroll
    for (int32_t i = 0; i < 8; ++i) {
        s_red[warp][qpn::c_token(lane, i)][qp * 8 + qpn::c_row_in_qp(lane, i)] = acc[i];
    }
    __syncthreads();

    // 256 threads = 8 tokens x 32 rows (1 thread per output element!).
    const int32_t tok = tid >> 5;
    const int32_t row = tid & 31;
    if ((mask & (1u << tok)) != 0u) {
        float sum = 0.0f;
#pragma unroll
        for (int32_t w = 0; w < 8; ++w) {
            sum += s_red[w][tok][row];
        }
        const uint32_t rm  = emax_rt[row];
        const float    rsc = (rm >= 13u) ? __uint_as_float((rm - 12u) << 23)
                                         : exp2f(static_cast<float>(static_cast<int32_t>(rm) - 139));
        const float    wgt = (uniq_mask != nullptr) ? wgt_table[u * 8 + tok] : wgt_table[u];
        atomicAdd(routed_latent + static_cast<int64_t>(tok) * moe_latent + rt * 32 + row, sum * (rsc * wgt));
    }
}

// =================================================================================================
// 3. Prefill (T > 8): On-GPU 5-Tier Grouping (BM = 8, 16, 32, 64, 128 x BN = 128) + Volta SM70
// m8n8k4 Bundled 32x32 MXFP4 TC GEMMs with e2m1_h2_unit + row_emax FP16 scale fold!
// =================================================================================================

constexpr int32_t kMoETcN     = 128;
constexpr int32_t kMoESparseM = 8;
constexpr int32_t kMoESparseN = 128;

// Unpack 8 E2M1 nibbles (uint32_t w) into linear-K uint4 (8 x FP16) with folded relative E8M0 scale!
__device__ __forceinline__ uint4 e2m1_u32_to_fp16x8_scaled(uint32_t w, __half2 sch) {
    const uint32_t h04 = qpn::h2u(__hmul2(qpn::u2h2(qpn::e2m1_h2_unit(w)), sch));
    const uint32_t h15 = qpn::h2u(__hmul2(qpn::u2h2(qpn::e2m1_h2_unit(w >> 4)), sch));
    const uint32_t h26 = qpn::h2u(__hmul2(qpn::u2h2(qpn::e2m1_h2_unit(w >> 8)), sch));
    const uint32_t h37 = qpn::h2u(__hmul2(qpn::u2h2(qpn::e2m1_h2_unit(w >> 12)), sch));
    return make_uint4(__byte_perm(h04, h15, 0x5410u), __byte_perm(h26, h37, 0x5410u),
                      __byte_perm(h04, h15, 0x7632u), __byte_perm(h26, h37, 0x7632u));
}

__device__ __forceinline__ float mxfp4_row_scale_from_emax(uint32_t rm) {
    return (rm >= 13u) ? __uint_as_float((rm - 12u) << 23)
                       : exp2f(static_cast<float>(static_cast<int32_t>(rm) - 139));
}

// Single-CTA (512 threads) 5-tier GPU counting-sort + tile descriptor builder (0 host sync, 0 -rdc=true):
// Tier 4 (BM=128): all full 128-pair chunks + remainder in 65..127
// Tier 3 (BM=64): remainder in 33..64
// Tier 2 (BM=32): remainder in 17..32
// Tier 1 (BM=16): remainder in 9..16
// Tier 0 (BM=8): remainder in 1..8 (sparse QPN)
__global__ __launch_bounds__(512, 1) void build_moe_groups_5tier_kernel(
    const int32_t * __restrict__ topk_ids, int32_t total_pairs,
    int32_t * __restrict__ sorted_pairs,
    int32_t * __restrict__ t0_exp, int32_t * __restrict__ t0_off, int32_t * __restrict__ t0_cnt,
    int32_t * __restrict__ t1_exp, int32_t * __restrict__ t1_off, int32_t * __restrict__ t1_cnt,
    int32_t * __restrict__ t2_exp, int32_t * __restrict__ t2_off, int32_t * __restrict__ t2_cnt,
    int32_t * __restrict__ t3_exp, int32_t * __restrict__ t3_off, int32_t * __restrict__ t3_cnt,
    int32_t * __restrict__ t4_exp, int32_t * __restrict__ t4_off, int32_t * __restrict__ t4_cnt,
    int32_t * __restrict__ tier_num) {
    __shared__ int32_t s_count[moe_n_experts];
    __shared__ int32_t s_off[moe_n_experts];
    __shared__ int32_t s_toff[kMoeNumTiers][moe_n_experts]; // 10 KiB

    const int32_t e = static_cast<int32_t>(threadIdx.x); // 0..511
    s_count[e] = 0;
    __syncthreads();

    for (int32_t p = e; p < total_pairs; p += moe_n_experts) {
        const int32_t eid = topk_ids[p];
        if (eid >= 0 && eid < moe_n_experts) {
            atomicAdd(&s_count[eid], 1);
        }
    }
    __syncthreads();

    const int32_t cnt    = s_count[e];
    const int32_t n_full = cnt >> 7;  // cnt / 128
    const int32_t rem    = cnt & 127; // cnt % 128
    const int32_t nt[kMoeNumTiers] = {
        (rem >= 1  && rem <= 8)  ? 1 : 0,
        (rem >= 9  && rem <= 16) ? 1 : 0,
        (rem >= 17 && rem <= 32) ? 1 : 0,
        (rem >= 33 && rem <= 64) ? 1 : 0,
        n_full + ((rem >= 65) ? 1 : 0),
    };
    s_off[e] = cnt;
#pragma unroll
    for (int32_t t = 0; t < kMoeNumTiers; ++t) {
        s_toff[t][e] = nt[t];
    }
    __syncthreads();

    for (int32_t step = 1; step < moe_n_experts; step <<= 1) {
        const int32_t v_off = (e >= step) ? s_off[e - step] : 0;
        int32_t       vt[kMoeNumTiers];
#pragma unroll
        for (int32_t t = 0; t < kMoeNumTiers; ++t) {
            vt[t] = (e >= step) ? s_toff[t][e - step] : 0;
        }
        __syncthreads();
        s_off[e] += v_off;
#pragma unroll
        for (int32_t t = 0; t < kMoeNumTiers; ++t) {
            s_toff[t][e] += vt[t];
        }
        __syncthreads();
    }

    const int32_t ex_off = s_off[e] - cnt;
    int32_t       ex_to[kMoeNumTiers];
#pragma unroll
    for (int32_t t = 0; t < kMoeNumTiers; ++t) {
        ex_to[t] = s_toff[t][e] - nt[t];
    }
    if (e == 0) {
#pragma unroll
        for (int32_t t = 0; t < kMoeNumTiers; ++t) {
            tier_num[t] = s_toff[t][moe_n_experts - 1];
        }
    }
    __syncthreads();

    s_off[e] = ex_off;
    for (int32_t ti = 0; ti < nt[4]; ++ti) {
        const int32_t idx = ex_to[4] + ti;
        const int32_t off = ex_off + ti * 128;
        const int32_t r   = cnt - ti * 128;
        t4_exp[idx]       = e;
        t4_off[idx]       = off;
        t4_cnt[idx]       = (r < 128) ? r : 128;
    }
    const int32_t rem_off = ex_off + n_full * 128;
    if (nt[3] > 0) { t3_exp[ex_to[3]] = e; t3_off[ex_to[3]] = rem_off; t3_cnt[ex_to[3]] = rem; }
    if (nt[2] > 0) { t2_exp[ex_to[2]] = e; t2_off[ex_to[2]] = rem_off; t2_cnt[ex_to[2]] = rem; }
    if (nt[1] > 0) { t1_exp[ex_to[1]] = e; t1_off[ex_to[1]] = rem_off; t1_cnt[ex_to[1]] = rem; }
    if (nt[0] > 0) { t0_exp[ex_to[0]] = e; t0_off[ex_to[0]] = rem_off; t0_cnt[ex_to[0]] = rem; }
    __syncthreads();

    for (int32_t p = e; p < total_pairs; p += moe_n_experts) {
        const int32_t eid = topk_ids[p];
        if (eid >= 0 && eid < moe_n_experts) {
            const int32_t pos = atomicAdd(&s_off[eid], 1);
            sorted_pairs[pos] = p;
        }
    }
}

// =================================================================================================
// Tier 0 (Sparse, BM = 8): M = 8 QPN mma884 over 544B bundled 32x32 MXFP4 tiles (1..8 pairs/tile).
// 4 warps = 128 threads, BN = 128; e2m1_h2_unit + row_emax FP16 scale fold -> 0 tile[8], 0 sB_scale!
// =================================================================================================

__global__ __launch_bounds__(128, 4) void mxfp4_w1_sparse_qpn_kernel(
    const uint16_t * __restrict__ latent_fp16, const float * __restrict__ latent_scale,
    const int32_t * __restrict__ sorted_pairs,
    const int32_t * __restrict__ sp_expert, const int32_t * __restrict__ sp_offset,
    const int32_t * __restrict__ sp_count, const int32_t * __restrict__ num_sparse,
    const uint8_t * __restrict__ w1_bundled, const uint8_t * __restrict__ w1_row_emax,
    uint16_t * __restrict__ mid_act_sorted) {
    const int32_t tile_idx = static_cast<int32_t>(blockIdx.y);
    if (tile_idx >= *num_sparse) return;

    __shared__ __align__(16) uint16_t sA[kMoESparseM][40];
    __shared__ int32_t  s_tok[kMoESparseM];
    __shared__ float    s_xs[kMoESparseM];

    const int32_t tid   = static_cast<int32_t>(threadIdx.x);
    const int32_t warp  = tid >> 5;
    const int32_t lane  = tid & 31;
    const int32_t qp    = (lane >> 2) & 3;
    const int32_t r     = (lane & 3) | ((lane & 16) ? 4 : 0);

    const int32_t eid   = sp_expert[tile_idx];
    const int32_t p_off = sp_offset[tile_idx];
    const int32_t p_cnt = sp_count[tile_idx];
    const int32_t n0    = static_cast<int32_t>(blockIdx.x) * kMoESparseN;

    if (tid < kMoESparseM) {
        if (tid < p_cnt) {
            const int32_t tok = sorted_pairs[p_off + tid] / moe_top_k;
            s_tok[tid] = tok;
            s_xs[tid]  = __ldg(latent_scale + tok);
        } else {
            s_tok[tid] = -1;
            s_xs[tid]  = 0.0f;
        }
    }
    __syncthreads();

    const int32_t   r_loc      = qp * 8 + r;
    const int32_t   rt         = static_cast<int32_t>(blockIdx.x) * 4 + warp;
    const uint8_t * rt_ptr     = w1_bundled + static_cast<int64_t>(eid) * mxfp4_w1_expert_bytes +
                                 static_cast<int64_t>(rt) * mxfp4_w1_kt * mxfp4_tile_bytes;
    const uint8_t * e_row_emax = w1_row_emax + static_cast<int64_t>(eid) * moe_local_inter;
    const int32_t   remax      = static_cast<int32_t>(__ldg(e_row_emax + rt * 32 + r_loc));

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

#pragma unroll 1
    for (int32_t kt = 0; kt < mxfp4_w1_kt; ++kt) {
        const int32_t k0 = kt * 32;
        if (tid < 32) {
            const int32_t a_row = tid >> 2;
            const int32_t a_c0  = (tid & 3) * 8;
            const int32_t tok   = s_tok[a_row];
            const uint4   av    = (tok >= 0)
                                      ? __ldg(reinterpret_cast<const uint4 *>(
                                            latent_fp16 + static_cast<int64_t>(tok) * moe_latent + k0 + a_c0))
                                      : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4 *>(&sA[a_row][a_c0]) = av;
        }
        const uint8_t * tile_ptr = rt_ptr + static_cast<int64_t>(kt) * mxfp4_tile_bytes;
        const uint4     raw      = __ldcs(reinterpret_cast<const uint4 *>(tile_ptr + r_loc * 16));
        const uint8_t   eg       = __ldcs(tile_ptr + mxfp4_tile_data_bytes + r_loc);
        const int32_t   diff     = static_cast<int32_t>(eg) - remax + 27;
        const uint32_t  e16      = (diff > 0) ? static_cast<uint32_t>(diff) : 0u;
        const __half2   sch      = qpn::u2h2((e16 << 10) | (e16 << 26));
        __syncthreads();

        const uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
        for (int32_t c = 0; c < 4; ++c) {
            const uint4 af = *reinterpret_cast<const uint4 *>(&sA[r][c * 8]);
            const uint4 bf = e2m1_u32_to_fp16x8_scaled(words[c], sch);
            mma884(acc, af.x, af.y, bf.x, bf.y);
            mma884(acc, af.z, af.w, bf.z, bf.w);
        }
        __syncthreads();
    }

    const int32_t gn_base = n0 + warp * 32 + qp * 8 + (lane & 2);
    const float   rsc0    = mxfp4_row_scale_from_emax(__ldg(e_row_emax + gn_base + 0));
    const float   rsc1    = mxfp4_row_scale_from_emax(__ldg(e_row_emax + gn_base + 1));
    const float   rsc4    = mxfp4_row_scale_from_emax(__ldg(e_row_emax + gn_base + 4));
    const float   rsc5    = mxfp4_row_scale_from_emax(__ldg(e_row_emax + gn_base + 5));
    const float   rscs[4] = {rsc0, rsc1, rsc4, rsc5};

#pragma unroll
    for (int32_t i = 0; i < 8; ++i) {
        const int32_t lm     = ((i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1));
        const int32_t gn_out = gn_base + ((i & 1) | (i & 4));
        const float   rsc    = rscs[(i & 1) | ((i & 4) >> 1)];
        if (lm < p_cnt && gn_out < moe_local_inter) {
            const int64_t row_off = static_cast<int64_t>(p_off + lm) * moe_local_inter;
            mid_act_sorted[row_off + gn_out] = moe_clamped_relu2_f16(acc[i] * (s_xs[lm] * rsc));
        }
    }
}

__global__ __launch_bounds__(128, 4) void mxfp4_w2_sparse_qpn_kernel(
    const uint16_t * __restrict__ mid_act_fp16, const int32_t * __restrict__ sorted_pairs,
    const float * __restrict__ topk_weights,
    const int32_t * __restrict__ sp_expert, const int32_t * __restrict__ sp_offset,
    const int32_t * __restrict__ sp_count, const int32_t * __restrict__ num_sparse,
    const uint8_t * __restrict__ w2_bundled, const uint8_t * __restrict__ w2_row_emax,
    float * __restrict__ routed_latent) {
    const int32_t tile_idx = static_cast<int32_t>(blockIdx.y);
    if (tile_idx >= *num_sparse) return;

    __shared__ __align__(16) uint16_t sA[kMoESparseM][40];
    __shared__ int32_t  s_tok[kMoESparseM];
    __shared__ float    s_wgt[kMoESparseM];

    const int32_t tid   = static_cast<int32_t>(threadIdx.x);
    const int32_t warp  = tid >> 5;
    const int32_t lane  = tid & 31;
    const int32_t qp    = (lane >> 2) & 3;
    const int32_t r     = (lane & 3) | ((lane & 16) ? 4 : 0);

    const int32_t eid   = sp_expert[tile_idx];
    const int32_t p_off = sp_offset[tile_idx];
    const int32_t p_cnt = sp_count[tile_idx];
    const int32_t n0    = static_cast<int32_t>(blockIdx.x) * kMoESparseN;

    if (tid < kMoESparseM) {
        if (tid < p_cnt) {
            const int32_t pair = sorted_pairs[p_off + tid];
            s_tok[tid] = pair / moe_top_k;
            s_wgt[tid] = topk_weights[pair];
        } else {
            s_tok[tid] = -1;
            s_wgt[tid] = 0.0f;
        }
    }
    __syncthreads();

    const int32_t   r_loc      = qp * 8 + r;
    const int32_t   rt         = static_cast<int32_t>(blockIdx.x) * 4 + warp;
    const uint8_t * rt_ptr     = w2_bundled + static_cast<int64_t>(eid) * mxfp4_w2_expert_bytes +
                                 static_cast<int64_t>(rt) * mxfp4_w2_kt * mxfp4_tile_bytes;
    const uint8_t * e_row_emax = w2_row_emax + static_cast<int64_t>(eid) * moe_latent;
    const int32_t   remax      = static_cast<int32_t>(__ldg(e_row_emax + rt * 32 + r_loc));

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

#pragma unroll 1
    for (int32_t kt = 0; kt < mxfp4_w2_kt; ++kt) {
        const int32_t k0 = kt * 32;
        if (tid < 32) {
            const int32_t a_row = tid >> 2;
            const int32_t a_c0  = (tid & 3) * 8;
            const uint4   av    = (a_row < p_cnt)
                                      ? __ldg(reinterpret_cast<const uint4 *>(
                                            mid_act_fp16 + static_cast<int64_t>(p_off + a_row) * moe_local_inter + k0 + a_c0))
                                      : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4 *>(&sA[a_row][a_c0]) = av;
        }
        const uint8_t * tile_ptr = rt_ptr + static_cast<int64_t>(kt) * mxfp4_tile_bytes;
        const uint4     raw      = __ldcs(reinterpret_cast<const uint4 *>(tile_ptr + r_loc * 16));
        const uint8_t   eg       = __ldcs(tile_ptr + mxfp4_tile_data_bytes + r_loc);
        const int32_t   diff     = static_cast<int32_t>(eg) - remax + 27;
        const uint32_t  e16      = (diff > 0) ? static_cast<uint32_t>(diff) : 0u;
        const __half2   sch      = qpn::u2h2((e16 << 10) | (e16 << 26));
        __syncthreads();

        const uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
        for (int32_t c = 0; c < 4; ++c) {
            const uint4 af = *reinterpret_cast<const uint4 *>(&sA[r][c * 8]);
            const uint4 bf = e2m1_u32_to_fp16x8_scaled(words[c], sch);
            mma884(acc, af.x, af.y, bf.x, bf.y);
            mma884(acc, af.z, af.w, bf.z, bf.w);
        }
        __syncthreads();
    }

    const int32_t gn_base = n0 + warp * 32 + qp * 8 + (lane & 2);
    const float   rsc0    = mxfp4_row_scale_from_emax(__ldg(e_row_emax + gn_base + 0));
    const float   rsc1    = mxfp4_row_scale_from_emax(__ldg(e_row_emax + gn_base + 1));
    const float   rsc4    = mxfp4_row_scale_from_emax(__ldg(e_row_emax + gn_base + 4));
    const float   rsc5    = mxfp4_row_scale_from_emax(__ldg(e_row_emax + gn_base + 5));
    const float   rscs[4] = {rsc0, rsc1, rsc4, rsc5};

#pragma unroll
    for (int32_t i = 0; i < 8; ++i) {
        const int32_t lm     = ((i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1));
        const int32_t gn_out = gn_base + ((i & 1) | (i & 4));
        const float   rsc    = rscs[(i & 1) | ((i & 4) >> 1)];
        if (lm < p_cnt && gn_out < moe_latent) {
            const int32_t tok = s_tok[lm];
            atomicAdd(routed_latent + static_cast<int64_t>(tok) * moe_latent + gn_out, acc[i] * (s_wgt[lm] * rsc));
        }
    }
}

// =================================================================================================
// Tiers 1..4 (BM = 16, 32, 64, 128 x BN = 128, 128 threads): Shared tc::lgemm_at<BM, 128> with
// coalesced 544B bundled 32x32 MXFP4 B-loader + e2m1_h2_unit FP16 scale fold (0 sB_scale, 0 tile[])!
// =================================================================================================

struct b_mxfp4_bundled {
    const uint8_t * rt_ptr;
    int32_t         tid;
    int32_t         lane;
    int32_t         remax;

    struct raw {
        uint4   w;
        uint8_t eg;
    };

    __device__ __forceinline__ void fetch(raw & r, int32_t /*col0*/, int32_t kt) const {
        const uint8_t * tp = rt_ptr + static_cast<int64_t>(kt) * mxfp4_tile_bytes;
        r.w  = __ldcs(reinterpret_cast<const uint4 *>(tp + lane * 16));
        r.eg = __ldcs(tp + mxfp4_tile_data_bytes + lane);
    }

    __device__ __forceinline__ void store(uint32_t sb, const raw & r) const {
        const int32_t  diff  = static_cast<int32_t>(r.eg) - remax + 27;
        const uint32_t e16   = (diff > 0) ? static_cast<uint32_t>(diff) : 0u;
        const __half2  sch   = qpn::u2h2((e16 << 10) | (e16 << 26));
        const uint32_t ws[4] = {r.w.x, r.w.y, r.w.z, r.w.w};
#pragma unroll
        for (int32_t c = 0; c < 4; ++c) {
            const uint4 bh = e2m1_u32_to_fp16x8_scaled(ws[c], sch);
            tc::detail::sts128(sb + tc::lsw(tid, c), bh);
        }
    }
};

template <int32_t BM, int32_t MIN_BLOCKS>
__global__ __launch_bounds__(128, MIN_BLOCKS) void mxfp4_w1_tc_tier_kernel(
    const uint16_t * __restrict__ latent_fp16, const float * __restrict__ latent_scale,
    const int32_t * __restrict__ sorted_pairs,
    const int32_t * __restrict__ tile_expert, const int32_t * __restrict__ tile_offset,
    const int32_t * __restrict__ tile_count, const int32_t * __restrict__ num_tiles,
    const uint8_t * __restrict__ w1_bundled, const uint8_t * __restrict__ w1_row_emax,
    uint16_t * __restrict__ mid_act_sorted) {
    const int32_t tile_idx = static_cast<int32_t>(blockIdx.y);
    if (tile_idx >= *num_tiles) return;

    __shared__ __align__(16) uint8_t smem[tc::ltile<BM, kMoETcN>::smem];
    __shared__ int32_t               s_tok[BM];
    __shared__ float                 s_xs[BM];

    const int32_t tid   = static_cast<int32_t>(threadIdx.x);
    const int32_t warp  = tid >> 5;
    const int32_t lane  = tid & 31;
    const int32_t eid   = tile_expert[tile_idx];
    const int32_t p_off = tile_offset[tile_idx];
    const int32_t p_cnt = tile_count[tile_idx];
    const int32_t n0    = static_cast<int32_t>(blockIdx.x) * kMoETcN;

    if (tid < BM) {
        if (tid < p_cnt) {
            const int32_t tok = sorted_pairs[p_off + tid] / moe_top_k;
            s_tok[tid] = tok;
            s_xs[tid]  = __ldg(latent_scale + tok);
        } else {
            s_tok[tid] = -1;
            s_xs[tid]  = 0.0f;
        }
    }
    __syncthreads();

    const int32_t   rt         = static_cast<int32_t>(blockIdx.x) * 4 + warp;
    const uint8_t * rt_ptr     = w1_bundled + static_cast<int64_t>(eid) * mxfp4_w1_expert_bytes +
                                 static_cast<int64_t>(rt) * mxfp4_w1_kt * mxfp4_tile_bytes;
    const uint8_t * e_row_emax = w1_row_emax + static_cast<int64_t>(eid) * moe_local_inter;
    const int32_t   remax      = static_cast<int32_t>(__ldg(e_row_emax + n0 + tid));

    auto al = [&](int32_t r_loc, int32_t k0) -> uint4 {
        const int32_t tok = s_tok[r_loc];
        return (tok >= 0) ? __ldg(reinterpret_cast<const uint4 *>(
                                latent_fp16 + static_cast<int64_t>(tok) * moe_latent + k0))
                          : make_uint4(0u, 0u, 0u, 0u);
    };
    const b_mxfp4_bundled bl{rt_ptr, tid, lane, remax};
    auto epi = [&](int32_t lm, int32_t c0, const float (&v)[4]) {
        constexpr int32_t kOff[4] = {0, 1, 4, 5};
        const float       xs      = s_xs[lm];
        const int64_t     row_off = static_cast<int64_t>(p_off + lm) * moe_local_inter;
#pragma unroll
        for (int32_t j = 0; j < 4; ++j) {
            const int32_t gn = c0 + kOff[j];
            if (gn < moe_local_inter) {
                const float rsc = mxfp4_row_scale_from_emax(__ldg(e_row_emax + gn));
                mid_act_sorted[row_off + gn] = moe_clamped_relu2_f16(v[j] * (xs * rsc));
            }
        }
    };

    const tc::lsplit no_split{};
    tc::lgemm_at<BM, kMoETcN, false>(0, p_cnt, n0, 0, moe_latent, 1, no_split, smem, al, bl, epi);
}

template <int32_t BM, int32_t MIN_BLOCKS>
__global__ __launch_bounds__(128, MIN_BLOCKS) void mxfp4_w2_tc_tier_kernel(
    const uint16_t * __restrict__ mid_act_fp16, const int32_t * __restrict__ sorted_pairs,
    const float * __restrict__ topk_weights,
    const int32_t * __restrict__ tile_expert, const int32_t * __restrict__ tile_offset,
    const int32_t * __restrict__ tile_count, const int32_t * __restrict__ num_tiles,
    const uint8_t * __restrict__ w2_bundled, const uint8_t * __restrict__ w2_row_emax,
    float * __restrict__ routed_latent) {
    const int32_t tile_idx = static_cast<int32_t>(blockIdx.y);
    if (tile_idx >= *num_tiles) return;

    __shared__ __align__(16) uint8_t smem[tc::ltile<BM, kMoETcN>::smem];
    __shared__ int32_t               s_tok[BM];
    __shared__ float                 s_wgt[BM];

    const int32_t tid   = static_cast<int32_t>(threadIdx.x);
    const int32_t warp  = tid >> 5;
    const int32_t lane  = tid & 31;
    const int32_t eid   = tile_expert[tile_idx];
    const int32_t p_off = tile_offset[tile_idx];
    const int32_t p_cnt = tile_count[tile_idx];
    const int32_t n0    = static_cast<int32_t>(blockIdx.x) * kMoETcN;

    if (tid < BM) {
        if (tid < p_cnt) {
            const int32_t pair = sorted_pairs[p_off + tid];
            s_tok[tid] = pair / moe_top_k;
            s_wgt[tid] = topk_weights[pair];
        } else {
            s_tok[tid] = -1;
            s_wgt[tid] = 0.0f;
        }
    }
    __syncthreads();

    const int32_t   rt         = static_cast<int32_t>(blockIdx.x) * 4 + warp;
    const uint8_t * rt_ptr     = w2_bundled + static_cast<int64_t>(eid) * mxfp4_w2_expert_bytes +
                                 static_cast<int64_t>(rt) * mxfp4_w2_kt * mxfp4_tile_bytes;
    const uint8_t * e_row_emax = w2_row_emax + static_cast<int64_t>(eid) * moe_latent;
    const int32_t   remax      = static_cast<int32_t>(__ldg(e_row_emax + n0 + tid));

    auto al = [&](int32_t r_loc, int32_t k0) -> uint4 {
        return (r_loc < p_cnt)
                   ? __ldg(reinterpret_cast<const uint4 *>(
                         mid_act_fp16 + static_cast<int64_t>(p_off + r_loc) * moe_local_inter + k0))
                   : make_uint4(0u, 0u, 0u, 0u);
    };
    const b_mxfp4_bundled bl{rt_ptr, tid, lane, remax};
    auto epi = [&](int32_t lm, int32_t c0, const float (&v)[4]) {
        constexpr int32_t kOff[4] = {0, 1, 4, 5};
        const int32_t     tok     = s_tok[lm];
        const float       wgt     = s_wgt[lm];
        float *           dst     = routed_latent + static_cast<int64_t>(tok) * moe_latent;
#pragma unroll
        for (int32_t j = 0; j < 4; ++j) {
            const int32_t gn = c0 + kOff[j];
            if (gn < moe_latent) {
                const float rsc = mxfp4_row_scale_from_emax(__ldg(e_row_emax + gn));
                atomicAdd(dst + gn, v[j] * (wgt * rsc));
            }
        }
    };

    const tc::lsplit no_split{};
    tc::lgemm_at<BM, kMoETcN, false>(0, p_cnt, n0, 0, moe_local_inter, 1, no_split, smem, al, bl, epi);
}

bool use_tc_moe(int32_t n_tokens, gemm_mode mode) {
    if (mode == gemm_mode::force_tc) return true;
    if (mode == gemm_mode::force_gemv) return false;
    return n_tokens > 8;
}

std::array<int32_t, kMoeNumTiers> compute_moe_tier_grid_caps(int32_t total_pairs) {
    return {
        std::min<int32_t>(moe_n_experts, total_pairs),
        std::min<int32_t>(moe_n_experts, total_pairs / 9),
        std::min<int32_t>(moe_n_experts, total_pairs / 17),
        std::min<int32_t>(moe_n_experts, total_pairs / 33),
        total_pairs / 65,
    };
}

} // namespace

moe_5tier_partition partition_moe_expert_counts_5tier(const int32_t * counts_512) {
    moe_5tier_partition out{};
    if (counts_512 == nullptr) return out;
    int32_t running_off = 0;
    for (int32_t e = 0; e < moe_n_experts; ++e) {
        const int32_t cnt = std::max<int32_t>(0, counts_512[e]);
        if (cnt == 0) continue;
        const int32_t n_full = cnt >> 7;
        const int32_t rem    = cnt & 127;
        const int32_t nt4    = n_full + ((rem >= 65) ? 1 : 0);
        for (int32_t ti = 0; ti < nt4; ++ti) {
            const int32_t off = running_off + ti * 128;
            const int32_t r   = cnt - ti * 128;
            out.tiers[4].push_back(moe_tier_task{e, off, std::min<int32_t>(128, r)});
        }
        const int32_t rem_off = running_off + n_full * 128;
        if (rem >= 33 && rem <= 64) {
            out.tiers[3].push_back(moe_tier_task{e, rem_off, rem});
        } else if (rem >= 17 && rem <= 32) {
            out.tiers[2].push_back(moe_tier_task{e, rem_off, rem});
        } else if (rem >= 9 && rem <= 16) {
            out.tiers[1].push_back(moe_tier_task{e, rem_off, rem});
        } else if (rem >= 1 && rem <= 8) {
            out.tiers[0].push_back(moe_tier_task{e, rem_off, rem});
        }
        running_off += cnt;
    }
    out.total_pairs = running_off;
    out.host_grid_y = compute_moe_tier_grid_caps(running_off);
    return out;
}

bool moe_workspace::init(int32_t device, int32_t max_toks, std::string & err, float * ext_shared_mid) {
    release();
    if (max_toks <= 0) {
        err = "moe_workspace: invalid max_tokens";
        return false;
    }
    if (!ck(cudaSetDevice(device), "cudaSetDevice", err)) return false;

    dev             = device;
    max_tokens      = max_toks;
    owns_shared_mid = (ext_shared_mid == nullptr);
    d_shared_mid    = ext_shared_mid;
    const int32_t max_pairs = max_toks * moe_top_k;
    const auto    caps      = compute_moe_tier_grid_caps(max_pairs);
    for (int32_t t = 0; t < kMoeNumTiers; ++t) {
        tier_cap[t] = std::max<int32_t>(1, caps[static_cast<size_t>(t)]);
    }

    auto alloc = [&](auto ** ptr, size_t count) -> bool {
        return ck(cudaMalloc(reinterpret_cast<void **>(ptr), count * sizeof(**ptr)), "cudaMalloc", err);
    };

    if (!alloc(&d_router_logits, static_cast<size_t>(max_toks) * moe_n_experts) ||
        !alloc(&d_topk_ids, static_cast<size_t>(max_pairs)) ||
        !alloc(&d_topk_weights, static_cast<size_t>(max_pairs)) ||
        !alloc(&d_latent_in, static_cast<size_t>(max_toks) * moe_latent) ||
        !alloc(&d_latent_in_fp16, static_cast<size_t>(max_toks) * moe_latent) ||
        !alloc(&d_latent_in_scale, static_cast<size_t>(max_toks)) ||
        !alloc(&d_mid_act, static_cast<size_t>(max_pairs) * moe_local_inter) ||
        !alloc(&d_routed_latent, static_cast<size_t>(max_toks) * moe_latent) ||
        !alloc(&d_routed_normed, static_cast<size_t>(max_toks) * moe_latent) ||
        (owns_shared_mid && !alloc(&d_shared_mid, static_cast<size_t>(max_toks) * moe_local_inter)) ||
        !alloc(&d_uniq_eids, 80) ||
        !alloc(&d_uniq_mask, 80) ||
        !alloc(&d_uniq_wgt, 80 * 8) ||
        !alloc(&d_uniq_mid_off, 80) ||
        !alloc(&d_num_uniq, 1) ||
        !alloc(&d_qpn_x_fp16, static_cast<size_t>(mxfp4_w1_kt) * qpn::kMaxTokens * 32) ||
        !alloc(&d_qpn_x_scale, static_cast<size_t>(mxfp4_w1_kt) * qpn::kMaxTokens) ||
        !alloc(&d_qpn_up_fp16, static_cast<size_t>(moe_local_latent / 32) * qpn::kMaxTokens * 32) ||
        !alloc(&d_qpn_up_scale, static_cast<size_t>(moe_local_latent / 32) * qpn::kMaxTokens) ||
        !alloc(&d_qpn_sh_mid_fp16, static_cast<size_t>(moe_local_inter / 32) * qpn::kMaxTokens * 32) ||
        !alloc(&d_qpn_sh_mid_scale, static_cast<size_t>(moe_local_inter / 32) * qpn::kMaxTokens) ||
        !ck(cudaMemset(d_qpn_x_fp16, 0, static_cast<size_t>(mxfp4_w1_kt) * qpn::kMaxTokens * 32 * sizeof(uint16_t)), "memset", err) ||
        !ck(cudaMemset(d_qpn_x_scale, 0, static_cast<size_t>(mxfp4_w1_kt) * qpn::kMaxTokens * sizeof(float)), "memset", err) ||
        !ck(cudaMemset(d_qpn_up_fp16, 0, static_cast<size_t>(moe_local_latent / 32) * qpn::kMaxTokens * 32 * sizeof(uint16_t)), "memset", err) ||
        !ck(cudaMemset(d_qpn_up_scale, 0, static_cast<size_t>(moe_local_latent / 32) * qpn::kMaxTokens * sizeof(float)), "memset", err) ||
        !ck(cudaMemset(d_qpn_sh_mid_fp16, 0, static_cast<size_t>(moe_local_inter / 32) * qpn::kMaxTokens * 32 * sizeof(uint16_t)), "memset", err) ||
        !ck(cudaMemset(d_qpn_sh_mid_scale, 0, static_cast<size_t>(moe_local_inter / 32) * qpn::kMaxTokens * sizeof(float)), "memset", err) ||
        !alloc(&d_sorted_pairs, static_cast<size_t>(max_pairs)) ||
        !alloc(&d_tier_num, static_cast<size_t>(kMoeNumTiers))) {
        release();
        return false;
    }
    for (int32_t t = 0; t < kMoeNumTiers; ++t) {
        if (!alloc(&d_tier_expert[t], static_cast<size_t>(tier_cap[t])) ||
            !alloc(&d_tier_offset[t], static_cast<size_t>(tier_cap[t])) ||
            !alloc(&d_tier_count[t], static_cast<size_t>(tier_cap[t]))) {
            release();
            return false;
        }
    }
    return true;
}

void moe_workspace::release() {
    if (dev >= 0) {
        (void) cudaSetDevice(dev);
    }
    auto freep = [](auto *& ptr) {
        if (ptr != nullptr) {
            (void) cudaFree(ptr);
            ptr = nullptr;
        }
    };
    freep(d_router_logits);
    freep(d_topk_ids);
    freep(d_topk_weights);
    freep(d_latent_in);
    freep(d_latent_in_fp16);
    freep(d_latent_in_scale);
    freep(d_mid_act);
    freep(d_routed_latent);
    freep(d_routed_normed);
    if (owns_shared_mid) {
        freep(d_shared_mid);
    } else {
        d_shared_mid = nullptr;
    }
    owns_shared_mid = true;
    freep(d_uniq_eids);
    freep(d_uniq_mask);
    freep(d_uniq_wgt);
    freep(d_uniq_mid_off);
    freep(d_num_uniq);
    freep(d_qpn_x_fp16);
    freep(d_qpn_x_scale);
    freep(d_qpn_up_fp16);
    freep(d_qpn_up_scale);
    freep(d_qpn_sh_mid_fp16);
    freep(d_qpn_sh_mid_scale);
    freep(d_sorted_pairs);
    freep(d_tier_num);
    for (int32_t t = 0; t < kMoeNumTiers; ++t) {
        freep(d_tier_expert[t]);
        freep(d_tier_offset[t]);
        freep(d_tier_count[t]);
        tier_cap[t] = 0;
    }
    dev        = -1;
    max_tokens = 0;
}

bool launch_moe_route_topk10(int32_t dev, const float * d_shortcut_in, const moe_weights_dev & moe,
                             int32_t n_tokens, moe_workspace & ws, void * stream, std::string & err,
                             const qpn_prepped * shortcut_prepped) {
    if (n_tokens <= 0) return true;
    if (n_tokens > ws.max_tokens) {
        err = "launch_moe_route_topk10: n_tokens exceeds workspace";
        return false;
    }
    // Route moe.gate [512, 3072] FP16: GEMV (prepped QPN!) for T <= 8, Volta m8n8k4 TC GEMM for T > 8!
    if (!launch_linear_f16(dev, d_shortcut_in, moe.gate, moe_n_experts, dim, n_tokens,
                           ws.d_router_logits, stream, err, gemm_mode::auto_select, false, shortcut_prepped)) {
        return false;
    }
    if (!ck(cudaSetDevice(dev), "cudaSetDevice", err)) return false;
    sigmoid_bias_topk10_kernel<<<static_cast<unsigned int>(n_tokens), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        ws.d_router_logits, moe.router_biases, n_tokens, ws.d_topk_ids, ws.d_topk_weights);
    return ck(cudaGetLastError(), "sigmoid_bias_topk10_kernel", err);
}

bool launch_mxfp4_routed_experts_local(int32_t dev, const moe_weights_dev & moe, int32_t n_tokens,
                                       moe_workspace & ws, void * stream, std::string & err, gemm_mode mode,
                                       bool qpn_x_ready) {
    if (n_tokens <= 0) return true;
    if (n_tokens > ws.max_tokens) {
        err = "launch_mxfp4_routed_experts_local: n_tokens exceeds workspace";
        return false;
    }
    if (moe.w1_row_emax == nullptr || moe.w2_row_emax == nullptr) {
        err = "launch_mxfp4_routed_experts_local: missing w1_row_emax/w2_row_emax";
        return false;
    }
    if (!ck(cudaSetDevice(dev), "cudaSetDevice", err)) return false;
    cudaStream_t cs = static_cast<cudaStream_t>(stream);

    if (use_tc_moe(n_tokens, mode)) {
        const int32_t total_pairs = n_tokens * moe_top_k;
        const auto    grid_y      = compute_moe_tier_grid_caps(total_pairs);

        // 1. E13 once-per-input prep: d_latent_in [T, 768] -> FP16 + exact pow2 scale (fits L2!).
        tc::prequant_x_rows_fp16_kernel<<<static_cast<unsigned int>(n_tokens), 256, 0, cs>>>(
            ws.d_latent_in, n_tokens, moe_latent, ws.d_latent_in_fp16, ws.d_latent_in_scale);
        if (!ck(cudaGetLastError(), "prequant_x_rows_fp16_kernel(latent_in)", err)) return false;

        // 2. Single-CTA 5-tier worklist (BM = 8, 16, 32, 64, 128) with zero host sync.
        build_moe_groups_5tier_kernel<<<1, 512, 0, cs>>>(
            ws.d_topk_ids, total_pairs, ws.d_sorted_pairs,
            ws.d_tier_expert[0], ws.d_tier_offset[0], ws.d_tier_count[0],
            ws.d_tier_expert[1], ws.d_tier_offset[1], ws.d_tier_count[1],
            ws.d_tier_expert[2], ws.d_tier_offset[2], ws.d_tier_count[2],
            ws.d_tier_expert[3], ws.d_tier_offset[3], ws.d_tier_count[3],
            ws.d_tier_expert[4], ws.d_tier_offset[4], ws.d_tier_count[4],
            ws.d_tier_num);
        if (!ck(cudaGetLastError(), "build_moe_groups_5tier_kernel", err)) return false;

        if (!ck(cudaMemsetAsync(ws.d_routed_latent, 0,
                                static_cast<size_t>(n_tokens) * moe_latent * sizeof(float), cs),
                "cudaMemsetAsync(routed_latent)", err)) {
            return false;
        }

        const unsigned int w1_nx = static_cast<unsigned int>(moe_local_inter / kMoETcN);
        const unsigned int w2_nx = static_cast<unsigned int>(moe_latent / kMoETcN);

        // 3. W1 across active tiers (largest BM first for best wave balance, skipping empty host caps).
        if (grid_y[4] > 0) {
            mxfp4_w1_tc_tier_kernel<128, 1><<<dim3(w1_nx, static_cast<unsigned int>(grid_y[4])), 128, 0, cs>>>(
                ws.d_latent_in_fp16, ws.d_latent_in_scale, ws.d_sorted_pairs,
                ws.d_tier_expert[4], ws.d_tier_offset[4], ws.d_tier_count[4], ws.d_tier_num + 4,
                moe.w1_bundled, moe.w1_row_emax, ws.d_mid_act);
            if (!ck(cudaGetLastError(), "mxfp4_w1_tc_tier_kernel<128>", err)) return false;
        }
        if (grid_y[3] > 0) {
            mxfp4_w1_tc_tier_kernel<64, 2><<<dim3(w1_nx, static_cast<unsigned int>(grid_y[3])), 128, 0, cs>>>(
                ws.d_latent_in_fp16, ws.d_latent_in_scale, ws.d_sorted_pairs,
                ws.d_tier_expert[3], ws.d_tier_offset[3], ws.d_tier_count[3], ws.d_tier_num + 3,
                moe.w1_bundled, moe.w1_row_emax, ws.d_mid_act);
            if (!ck(cudaGetLastError(), "mxfp4_w1_tc_tier_kernel<64>", err)) return false;
        }
        if (grid_y[2] > 0) {
            mxfp4_w1_tc_tier_kernel<32, 4><<<dim3(w1_nx, static_cast<unsigned int>(grid_y[2])), 128, 0, cs>>>(
                ws.d_latent_in_fp16, ws.d_latent_in_scale, ws.d_sorted_pairs,
                ws.d_tier_expert[2], ws.d_tier_offset[2], ws.d_tier_count[2], ws.d_tier_num + 2,
                moe.w1_bundled, moe.w1_row_emax, ws.d_mid_act);
            if (!ck(cudaGetLastError(), "mxfp4_w1_tc_tier_kernel<32>", err)) return false;
        }
        if (grid_y[1] > 0) {
            mxfp4_w1_tc_tier_kernel<16, 4><<<dim3(w1_nx, static_cast<unsigned int>(grid_y[1])), 128, 0, cs>>>(
                ws.d_latent_in_fp16, ws.d_latent_in_scale, ws.d_sorted_pairs,
                ws.d_tier_expert[1], ws.d_tier_offset[1], ws.d_tier_count[1], ws.d_tier_num + 1,
                moe.w1_bundled, moe.w1_row_emax, ws.d_mid_act);
            if (!ck(cudaGetLastError(), "mxfp4_w1_tc_tier_kernel<16>", err)) return false;
        }
        if (grid_y[0] > 0) {
            mxfp4_w1_sparse_qpn_kernel<<<dim3(w1_nx, static_cast<unsigned int>(grid_y[0])), 128, 0, cs>>>(
                ws.d_latent_in_fp16, ws.d_latent_in_scale, ws.d_sorted_pairs,
                ws.d_tier_expert[0], ws.d_tier_offset[0], ws.d_tier_count[0], ws.d_tier_num + 0,
                moe.w1_bundled, moe.w1_row_emax, ws.d_mid_act);
            if (!ck(cudaGetLastError(), "mxfp4_w1_sparse_qpn_kernel", err)) return false;
        }

        // 4. W2 across active tiers.
        if (grid_y[4] > 0) {
            mxfp4_w2_tc_tier_kernel<128, 1><<<dim3(w2_nx, static_cast<unsigned int>(grid_y[4])), 128, 0, cs>>>(
                ws.d_mid_act, ws.d_sorted_pairs, ws.d_topk_weights,
                ws.d_tier_expert[4], ws.d_tier_offset[4], ws.d_tier_count[4], ws.d_tier_num + 4,
                moe.w2_bundled, moe.w2_row_emax, ws.d_routed_latent);
            if (!ck(cudaGetLastError(), "mxfp4_w2_tc_tier_kernel<128>", err)) return false;
        }
        if (grid_y[3] > 0) {
            mxfp4_w2_tc_tier_kernel<64, 2><<<dim3(w2_nx, static_cast<unsigned int>(grid_y[3])), 128, 0, cs>>>(
                ws.d_mid_act, ws.d_sorted_pairs, ws.d_topk_weights,
                ws.d_tier_expert[3], ws.d_tier_offset[3], ws.d_tier_count[3], ws.d_tier_num + 3,
                moe.w2_bundled, moe.w2_row_emax, ws.d_routed_latent);
            if (!ck(cudaGetLastError(), "mxfp4_w2_tc_tier_kernel<64>", err)) return false;
        }
        if (grid_y[2] > 0) {
            mxfp4_w2_tc_tier_kernel<32, 4><<<dim3(w2_nx, static_cast<unsigned int>(grid_y[2])), 128, 0, cs>>>(
                ws.d_mid_act, ws.d_sorted_pairs, ws.d_topk_weights,
                ws.d_tier_expert[2], ws.d_tier_offset[2], ws.d_tier_count[2], ws.d_tier_num + 2,
                moe.w2_bundled, moe.w2_row_emax, ws.d_routed_latent);
            if (!ck(cudaGetLastError(), "mxfp4_w2_tc_tier_kernel<32>", err)) return false;
        }
        if (grid_y[1] > 0) {
            mxfp4_w2_tc_tier_kernel<16, 4><<<dim3(w2_nx, static_cast<unsigned int>(grid_y[1])), 128, 0, cs>>>(
                ws.d_mid_act, ws.d_sorted_pairs, ws.d_topk_weights,
                ws.d_tier_expert[1], ws.d_tier_offset[1], ws.d_tier_count[1], ws.d_tier_num + 1,
                moe.w2_bundled, moe.w2_row_emax, ws.d_routed_latent);
            if (!ck(cudaGetLastError(), "mxfp4_w2_tc_tier_kernel<16>", err)) return false;
        }
        if (grid_y[0] > 0) {
            mxfp4_w2_sparse_qpn_kernel<<<dim3(w2_nx, static_cast<unsigned int>(grid_y[0])), 128, 0, cs>>>(
                ws.d_mid_act, ws.d_sorted_pairs, ws.d_topk_weights,
                ws.d_tier_expert[0], ws.d_tier_offset[0], ws.d_tier_count[0], ws.d_tier_num + 0,
                moe.w2_bundled, moe.w2_row_emax, ws.d_routed_latent);
            if (!ck(cudaGetLastError(), "mxfp4_w2_sparse_qpn_kernel", err)) return false;
        }
        return true;
    }

    // Decode / Verify regime (1 <= T <= 8, or chunked in slabs of <= 8 under force_gemv):
    // High-occupancy Volta SM70 QPN m8n8k4 over bundled 32x32 MXFP4 tiles.
    for (int32_t t0 = 0; t0 < n_tokens; t0 += 8) {
        const int32_t   cur     = std::min(8, n_tokens - t0);
        const float *   lat_in  = ws.d_latent_in + static_cast<int64_t>(t0) * moe_latent;
        const int32_t * ids_ptr = ws.d_topk_ids + static_cast<int64_t>(t0) * moe_top_k;
        const float *   wgt_ptr = ws.d_topk_weights + static_cast<int64_t>(t0) * moe_top_k;
        uint16_t *      mid_ptr = ws.d_mid_act + static_cast<int64_t>(t0) * moe_top_k * moe_local_inter;
        float *         lat_out = ws.d_routed_latent + static_cast<int64_t>(t0) * moe_latent;

        if (!qpn_x_ready || t0 != 0) {
            qpn::qpn_prep_row_kernel<true><<<qpn::kMaxTokens, 256, 0, cs>>>(
                lat_in, cur, moe_latent, ws.d_qpn_x_fp16, ws.d_qpn_x_scale);
            if (!ck(cudaGetLastError(), "qpn_prep_row_kernel(mxfp4_w1)", err)) return false;
        }

        if (!ck(cudaMemsetAsync(lat_out, 0, static_cast<size_t>(cur) * moe_latent * sizeof(float), cs),
                "cudaMemsetAsync(qpn routed_latent)", err)) {
            return false;
        }

        if (cur == 1) {
            mxfp4_w1_qpn_kernel<<<dim3(mxfp4_w1_rt, moe_top_k), 128, 0, cs>>>(
                ws.d_qpn_x_fp16, ws.d_qpn_x_scale, ids_ptr, nullptr, nullptr, nullptr,
                moe.w1_bundled, moe.w1_row_emax, mid_ptr);
            if (!ck(cudaGetLastError(), "mxfp4_w1_qpn_kernel(T=1)", err)) return false;
            mxfp4_w2_qpn_kernel<<<dim3(mxfp4_w2_rt, moe_top_k), 256, 0, cs>>>(
                mid_ptr, ids_ptr, nullptr, wgt_ptr, nullptr, nullptr,
                moe.w2_bundled, moe.w2_row_emax, lat_out);
            if (!ck(cudaGetLastError(), "mxfp4_w2_qpn_kernel(T=1)", err)) return false;
            continue;
        }

        // 2 <= cur <= 8: active-expert deduplication (each unique expert read ONCE across all cur tokens!).
        const int32_t max_uniq = cur * moe_top_k;
        build_moe_active_table_kernel<<<1, 128, 0, cs>>>(
            ids_ptr, wgt_ptr, cur, ws.d_uniq_eids, ws.d_uniq_mask, ws.d_uniq_wgt, ws.d_uniq_mid_off, ws.d_num_uniq);
        if (!ck(cudaGetLastError(), "build_moe_active_table_kernel", err)) return false;

        mxfp4_w1_qpn_kernel<<<dim3(mxfp4_w1_rt, static_cast<unsigned int>(max_uniq)), 128, 0, cs>>>(
            ws.d_qpn_x_fp16, ws.d_qpn_x_scale, ws.d_uniq_eids, ws.d_uniq_mask, ws.d_uniq_mid_off, ws.d_num_uniq,
            moe.w1_bundled, moe.w1_row_emax, mid_ptr);
        if (!ck(cudaGetLastError(), "mxfp4_w1_qpn_kernel(dedup)", err)) return false;

        mxfp4_w2_qpn_kernel<<<dim3(mxfp4_w2_rt, static_cast<unsigned int>(max_uniq)), 256, 0, cs>>>(
            mid_ptr, ws.d_uniq_eids, ws.d_uniq_mask, ws.d_uniq_wgt, ws.d_uniq_mid_off, ws.d_num_uniq,
            moe.w2_bundled, moe.w2_row_emax, lat_out);
        if (!ck(cudaGetLastError(), "mxfp4_w2_qpn_kernel(dedup)", err)) return false;
    }
    return true;
}

bool run_tp2_routed_moe_local(const int32_t devs[2], const float * const d_shortcut_in[2],
                              const moe_weights_dev * const moe[2], int32_t n_tokens,
                              moe_workspace * const ws[2], float * const d_out[2],
                              void * const streams[2], fn::xchg::mnfl::tp_p2p & p2p, int32_t p2p_channel,
                              std::string & err, gemm_mode mode, bool accum_out,
                              const qpn_prepped * const shortcut_prepped[2]) {
    if (n_tokens <= 0) return true;
    const bool use_qpn_fused = (!use_tc_moe(n_tokens, mode) && n_tokens <= qpn::kMaxTokens);

    for (int32_t c = 0; c < 2; ++c) {
        const qpn_prepped * sp = (shortcut_prepped != nullptr) ? shortcut_prepped[c] : nullptr;
        if (!launch_moe_route_topk10(devs[c], d_shortcut_in[c], *moe[c], n_tokens, *ws[c], streams[c], err, sp)) {
            return false;
        }
        // down_proj writes L2-resident d_latent_in [T, 768] (<=24 KiB), then qpn_prep_row_kernel computes exact per-row x_scale[t].
        if (!launch_linear_quant(devs[c], d_shortcut_in[c], moe[c]->down_proj, n_tokens,
                                 ws[c]->d_latent_in, streams[c], err, mode,
                                 /*accum_out=*/false, sp, nullptr)) {
            return false;
        }
        if (!launch_mxfp4_routed_experts_local(devs[c], *moe[c], n_tokens, *ws[c], streams[c], err, mode,
                                               /*qpn_x_ready=*/false)) {
            return false;
        }
    }

    if (!p2p.all_reduce_f32(p2p_channel, ws[0]->d_routed_latent, ws[1]->d_routed_latent,
                            static_cast<int64_t>(n_tokens) * moe_latent, err)) {
        return false;
    }

    for (int32_t c = 0; c < 2; ++c) {
        const int32_t col_off = c * moe_local_latent;
        if (!launch_rms_norm_f32(devs[c], ws[c]->d_routed_latent, moe[c]->routed_norm,
                                 n_tokens, moe_latent, norm_eps,
                                 use_qpn_fused ? nullptr : ws[c]->d_routed_normed, streams[c], err,
                                 col_off, moe_local_latent,
                                 use_qpn_fused ? ws[c]->d_qpn_up_fp16 : nullptr,
                                 use_qpn_fused ? ws[c]->d_qpn_up_scale : nullptr)) {
            return false;
        }
        qpn_prepped up_prep{ws[c]->d_qpn_up_fp16, ws[c]->d_qpn_up_scale, n_tokens, moe_local_latent};
        if (!launch_linear_quant(devs[c], ws[c]->d_routed_normed, moe[c]->up_proj, n_tokens,
                                 d_out[c], streams[c], err, mode, accum_out,
                                 use_qpn_fused ? &up_prep : nullptr)) {
            return false;
        }
    }
    return true;
}

bool run_tp2_routed_moe(const int32_t devs[2], const float * const d_shortcut_in[2],
                        const moe_weights_dev * const moe[2], int32_t n_tokens,
                        moe_workspace * const ws[2], float * const d_routed_out[2],
                        void * const streams[2], fn::xchg::mnfl::tp_p2p & p2p, int32_t p2p_channel,
                        std::string & err, gemm_mode mode, const qpn_prepped * const shortcut_prepped[2]) {
    if (n_tokens <= 0) return true;
    if (!run_tp2_routed_moe_local(devs, d_shortcut_in, moe, n_tokens, ws, d_routed_out, streams, p2p, p2p_channel,
                                  err, mode, /*accum_out=*/false, shortcut_prepped)) {
        return false;
    }
    return p2p.all_reduce_f32(p2p_channel, d_routed_out[0], d_routed_out[1], static_cast<int64_t>(n_tokens) * dim, err);
}

bool run_tp2_latent_moe_fused_local(const int32_t devs[2], const float * const d_ffn_in[2],
                                    const float * const d_shortcut_in[2], const moe_weights_dev * const moe[2],
                                    int32_t n_tokens, moe_workspace * const ws[2],
                                    float * const d_out[2], void * const streams[2],
                                    fn::xchg::mnfl::tp_p2p & p2p, int32_t latent_p2p_channel,
                                    std::string & err, gemm_mode mode,
                                    const qpn_prepped * const ffn_prepped[2],
                                    const qpn_prepped * const shortcut_prepped[2]) {
    if (n_tokens <= 0) return true;
    const mxfp8_mat * sh_w1[2]  = {&moe[0]->shared_w1, &moe[1]->shared_w1};
    const mxfp8_mat * sh_w2[2]  = {&moe[0]->shared_w2, &moe[1]->shared_w2};
    float *           sh_mid[2] = {ws[0]->d_shared_mid, ws[1]->d_shared_mid};
    qpn_out_view      qm0{ws[0]->d_qpn_sh_mid_fp16, ws[0]->d_qpn_sh_mid_scale, false};
    qpn_out_view      qm1{ws[1]->d_qpn_sh_mid_fp16, ws[1]->d_qpn_sh_mid_scale, false};
    const qpn_out_view * qm[2]  = {&qm0, &qm1};
    // 1. Shared expert partial -> d_out[c] (NO all-reduce yet!)
    if (!run_tp2_dense_ffn_local(devs, d_ffn_in, sh_w1, sh_w2, n_tokens, sh_mid, d_out, streams, err, mode,
                                 ffn_prepped, qm)) {
        return false;
    }
    // 2. Routed MoE partial (sharded up_proj [3072, 384]) accumulates directly (beta=1) into d_out[c]!
    return run_tp2_routed_moe_local(devs, d_shortcut_in, moe, n_tokens, ws, d_out, streams, p2p, latent_p2p_channel,
                                    err, mode, /*accum_out=*/true, shortcut_prepped);
}

bool run_tp2_latent_moe(const int32_t devs[2], const float * const d_ffn_in[2],
                        const float * const d_shortcut_in[2], const moe_weights_dev * const moe[2],
                        int32_t n_tokens, moe_workspace * const ws[2],
                        float * const d_routed_out[2], float * const d_shared_out[2],
                        void * const routed_streams[2], int32_t routed_p2p_channel,
                        void * const shared_streams[2], int32_t shared_p2p_channel,
                        fn::xchg::mnfl::tp_p2p & p2p, std::string & err, gemm_mode mode) {
    if (n_tokens <= 0) return true;

    if (!run_tp2_routed_moe(devs, d_shortcut_in, moe, n_tokens, ws, d_routed_out,
                            routed_streams, p2p, routed_p2p_channel, err, mode)) {
        return false;
    }

    const mxfp8_mat * sh_w1[2]  = {&moe[0]->shared_w1, &moe[1]->shared_w1};
    const mxfp8_mat * sh_w2[2]  = {&moe[0]->shared_w2, &moe[1]->shared_w2};
    float *           sh_mid[2] = {ws[0]->d_shared_mid, ws[1]->d_shared_mid};
    return run_tp2_dense_ffn(devs, d_ffn_in, sh_w1, sh_w2, n_tokens, sh_mid, d_shared_out,
                             shared_streams, p2p, shared_p2p_channel, err, mode);
}

} // namespace fn::mnfl
