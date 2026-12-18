#pragma once

// Volta SM70 Bulk Prefill Tensor Core Engine (device-only header; zero new .cu files).
// Double-buffered XOR-swizzled shared memory (bk = 32, swz(x) = ((x >> 1) & 1) | ((x >> 2) & 2)),
// 16-byte lds128 / sts128 PTX, HMMA.884 (mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32).
// 6-rung Volta SM70 tile ladder: (8,128), (16,128), (32,128), (64,128), (128,128), (128,256),
// with threads == BN across all 6 rungs and ordered deterministic integer-counter split-K.
// CUTLASS-style L2 CTA swizzle (grouped_tile, g = 8) for wave-level activation & weight reuse.
// E13 once-per-input X prep (prequant_x_rows_fp16_kernel): exact power-of-two per-row scaling into
// [2^13, 2^14) so extreme outliers (1e5) and tiny tails (1e-9) stay exact normal FP16 without INF*0=NaN.

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace fn::mnfl::tc {

constexpr int32_t kBk      = 32; // K per double-buffered stage
constexpr int32_t kL2Group = 8;

// Power-of-two exponent bringing magnitude m > 0 into [2^13, 2^14) (safely below FP16 max 65,504).
// Clamped to [-100, 100] so 2^e and 2^-e remain exact normal F32.
__device__ __forceinline__ int32_t range_exp14(float m) {
    if (!(m > 0.0f) || !isfinite(m)) return 0;
    int32_t x = 0;
    (void) frexpf(m, &x);
    return max(-100, min(100, 14 - x));
}

// Exact 2^e for e in [-126, 127].
__device__ __forceinline__ float pow2_f32(int32_t e) {
    return __int_as_float((e + 127) << 23);
}

// Pack two F32 values to FP16 pair (round-to-nearest-even), a in low half.
__device__ __forceinline__ uint32_t pack2_rn(float a, float b) {
    return static_cast<uint32_t>(__half_as_ushort(__float2half_rn(a))) |
           (static_cast<uint32_t>(__half_as_ushort(__float2half_rn(b))) << 16);
}

__device__ __forceinline__ float warp_max_f32(float v) {
#pragma unroll
    for (int32_t o = 16; o > 0; o >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    }
    return v;
}

__device__ __forceinline__ uint32_t warp_max_u32(uint32_t v) {
#pragma unroll
    for (int32_t o = 16; o > 0; o >>= 1) {
        v = max(v, __shfl_xor_sync(0xffffffffu, v, o));
    }
    return v;
}

// L2-friendly grouped CTA swizzle (CUTLASS threadblock swizzle).
__device__ __forceinline__ void grouped_tile(int32_t b, int32_t tm, int32_t tn, int32_t g, int32_t & mt, int32_t & nt) {
    const int32_t per   = g * tn;
    const int32_t first = (b / per) * g;
    const int32_t gs    = min(g, tm - first);
    const int32_t in    = b - (b / per) * per;
    mt                  = first + in % gs;
    nt                  = in / gs;
}

namespace detail {

__device__ __forceinline__ int32_t cta_x() {
    uint32_t v;
    asm volatile("mov.u32 %0, %%ctaid.x;" : "=r"(v));
    return static_cast<int32_t>(v);
}

__device__ __forceinline__ int32_t tid_x() {
    uint32_t v;
    asm volatile("mov.u32 %0, %%tid.x;" : "=r"(v));
    return static_cast<int32_t>(v);
}

__device__ __forceinline__ int32_t opaque(int32_t x) {
    int32_t v;
    asm volatile("mov.b32 %0, %1;" : "=r"(v) : "r"(x));
    return v;
}

__device__ __forceinline__ int32_t swz(int32_t x) {
    return ((x >> 1) & 1) | ((x >> 2) & 2);
}

__device__ __forceinline__ void mma884(float (&d)[8], uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 {%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9}, "
        "{%10, %11}, {%0, %1, %2, %3, %4, %5, %6, %7};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
        : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint4 lds128(uint32_t addr) {
    uint4 v;
    asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(addr));
    return v;
}

__device__ __forceinline__ void sts128(uint32_t addr, const uint4 & v) {
    asm volatile("st.shared.v4.u32 [%0], {%1, %2, %3, %4};" ::"r"(addr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
}

__device__ __forceinline__ uint16_t f32_to_bf16_rne(float v) {
    uint32_t u = __float_as_uint(v);
    if ((u & 0x7fffffffu) > 0x7f800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

__device__ __forceinline__ float bf16_to_f32(uint16_t h) {
    return __uint_as_float(static_cast<uint32_t>(h) << 16);
}

} // namespace detail

// Part 1: 6-rung Volta SM70 TC GEMM ladder (ltile<BM, BN> + ordered deterministic split-K).
// Rungs: (8,128), (16,128), (32,128), (64,128), (128,128), (128,256); threads == BN across all 6 rungs!
template <int32_t BM, int32_t BN> struct ltile {
    static_assert(BM == 8 || BM == 16 || BM == 32 || BM == 64 || BM == 128, "BM in {8,16,32,64,128}");
    static_assert(BN == 128 || (BN == 256 && BM == 128), "BN=128, or 256 at BM=128");
    static constexpr int32_t bm      = BM;
    static constexpr int32_t bn      = BN;
    static constexpr int32_t WM      = BM <= 64 ? BM : 64;
    static constexpr int32_t WN      = BM <= 64 ? 32 : 64;
    static constexpr int32_t WARPS_M = BM / WM;
    static constexpr int32_t WARPS_N = BN / WN;
    static constexpr int32_t threads = 32 * WARPS_M * WARPS_N;
    static constexpr int32_t QM      = WM == 8 ? 1 : 2;
    static constexpr int32_t QN      = 4 / QM;
    static constexpr int32_t MT      = WM / (8 * QM);
    static constexpr int32_t NT      = WN / (8 * QN);
    static constexpr int32_t NACC    = 8 * MT * NT;
    static constexpr int32_t stage   = (BM + BN) * kBk * 2;
    static constexpr int32_t smem    = 2 * stage;
    static constexpr int32_t A_CH    = BM * 4;
    static constexpr int32_t B_CH    = BN * 4;
    static constexpr int32_t A_IT    = (A_CH + threads - 1) / threads;
    static_assert(threads == BN, "1-to-1 thread-to-column mapping across all 6 rungs");
    static_assert(NACC * threads == BM * BN, "accumulators cover tile");
    static_assert(smem <= 48 * 1024, "double-buffered smem fits 48 KiB Volta limit");
};

__device__ __forceinline__ uint32_t lsw(int32_t x, int32_t c) {
    return static_cast<uint32_t>(x * 64 + 16 * (c ^ detail::swz(x)));
}

struct lsplit {
    float *    part  = nullptr;
    uint32_t * count = nullptr;
};

template <int32_t BM, int32_t BN, bool ALLOW_SPLIT = true, typename AL, typename BL, typename Epi>
__device__ __forceinline__ void lgemm_at(int32_t        row0,
                                         int32_t        rows,
                                         int32_t        col0,
                                         int32_t        tile,
                                         int32_t        k,
                                         int32_t        splits,
                                         const lsplit & ws,
                                         uint8_t *      smem,
                                         const AL &     al,
                                         const BL &     bl,
                                         const Epi &    epi) {
    using sh                = ltile<BM, BN>;
    constexpr int32_t T     = sh::threads;
    constexpr int32_t SB    = sh::stage;
    const int32_t  tid_0  = static_cast<int32_t>(threadIdx.x);
    const int32_t  warp_0 = tid_0 >> 5;
    const int32_t  lane_0 = tid_0 & 31;
    const int32_t  wm_0   = warp_0 % sh::WARPS_M;
    const int32_t  wn_0   = warp_0 / sh::WARPS_M;
    const int32_t  q_0    = (lane_0 >> 2) & 3;
    const int32_t  qm_0   = q_0 % sh::QM;
    const int32_t  qn_0   = q_0 / sh::QM;
    const int32_t  ra_0   = (lane_0 & 3) | ((lane_0 >> 2) & 4);
    const uint32_t s0    = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    const int32_t  split = ALLOW_SPLIT ? static_cast<int32_t>(blockIdx.z) : 0;

    // Note: adding 8*QM (=16) or 8*QN (=16/32) never changes bits 1..3, so swz is invariant across mi / ni!
    const int32_t  a_r0    = sh::WM * wm_0 + 8 * qm_0 + ra_0;
    const int32_t  b_c0    = sh::WN * wn_0 + 8 * qn_0 + ra_0;
    const uint32_t a_base0 = s0 + static_cast<uint32_t>(a_r0 * 64);
    const uint32_t b_base0 = s0 + static_cast<uint32_t>(BM * 64 + b_c0 * 64);
    const int32_t  a_sw    = detail::swz(a_r0);
    const int32_t  b_sw    = detail::swz(b_c0);

    float acc[sh::MT * sh::NT][8];
#pragma unroll
    for (int32_t t = 0; t < sh::MT * sh::NT; ++t) {
#pragma unroll
        for (int32_t i = 0; i < 8; ++i) {
            acc[t][i] = 0.0f;
        }
    }

    const int32_t steps = k / kBk;
    int32_t       st0   = 0;
    int32_t       nst   = steps;
    if constexpr (ALLOW_SPLIT) {
        const int32_t qs = steps / splits;
        const int32_t rs = steps % splits;
        st0              = split * qs + min(split, rs);
        nst              = qs + (split < rs ? 1 : 0);
    }

    uint4            sa[sh::A_IT];
    typename BL::raw sbr;
    const auto       fetch = [&](int32_t s) {
        const int32_t tid_f = static_cast<int32_t>(threadIdx.x);
        const int32_t k0    = s * kBk;
#pragma unroll
        for (int32_t i = 0; i < sh::A_IT; ++i) {
            const int32_t ci = tid_f + i * T;
            if (sh::A_CH % T == 0 || ci < sh::A_CH) {
                sa[i] = al(row0 + (ci >> 2), k0 + 8 * (ci & 3));
            }
        }
        bl.fetch(sbr, col0, s);
    };
    const auto store = [&](int32_t buf) {
        const int32_t  tid_s = static_cast<int32_t>(threadIdx.x);
        const uint32_t base  = s0 + static_cast<uint32_t>(buf * SB);
#pragma unroll
        for (int32_t i = 0; i < sh::A_IT; ++i) {
            const int32_t ci = tid_s + i * T;
            if (sh::A_CH % T == 0 || ci < sh::A_CH) {
                detail::sts128(base + lsw(ci >> 2, ci & 3), sa[i]);
            }
        }
        bl.store(base + static_cast<uint32_t>(BM * 64), sbr);
    };

    if (nst > 0) {
        fetch(st0);
        store(0);
    }
    __syncthreads();
#pragma unroll 1
    for (int32_t s = 0; s < nst; ++s) {
        const int32_t buf = s & 1;
        if (s + 1 < nst) {
            fetch(st0 + s + 1);
        }
        const uint32_t sb_off = static_cast<uint32_t>(buf * SB);
#pragma unroll
        for (int32_t c = 0; c < 4; ++c) {
            uint4          bf[sh::NT];
            const uint32_t b_base = b_base0 + sb_off + static_cast<uint32_t>(16 * (c ^ b_sw));
#pragma unroll
            for (int32_t ni = 0; ni < sh::NT; ++ni) {
                bf[ni] = detail::lds128(b_base + static_cast<uint32_t>(ni * (8 * sh::QN * 64)));
            }
            const uint32_t a_base = a_base0 + sb_off + static_cast<uint32_t>(16 * (c ^ a_sw));
#pragma unroll
            for (int32_t mi = 0; mi < sh::MT; ++mi) {
                const uint4 af = detail::lds128(a_base + static_cast<uint32_t>(mi * (8 * sh::QM * 64)));
#pragma unroll
                for (int32_t ni = 0; ni < sh::NT; ++ni) {
                    detail::mma884(acc[sh::NT * mi + ni], af.x, af.y, bf[ni].x, bf[ni].y);
                }
#pragma unroll
                for (int32_t ni = 0; ni < sh::NT; ++ni) {
                    detail::mma884(acc[sh::NT * mi + ni], af.z, af.w, bf[ni].z, bf[ni].w);
                }
            }
        }
        if (s + 1 < nst) {
            store(buf ^ 1);
        }
        __syncthreads();
    }

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    if constexpr (ALLOW_SPLIT) {
        if (splits > 1) {
            __shared__ int32_t s_last;
            float * const      part = ws.part + static_cast<int64_t>(tile) * splits * (BM * BN);
#pragma unroll
            for (int32_t t = 0; t < sh::MT * sh::NT; ++t) {
#pragma unroll
                for (int32_t i = 0; i < 8; ++i) {
                    __stcg(part + static_cast<int64_t>(split) * (BM * BN) + (8 * t + i) * T + tid, acc[t][i]);
                }
            }
            __threadfence();
            __syncthreads();
            if (tid == 0) {
                s_last = (atomicAdd(ws.count + tile, 1u) == static_cast<uint32_t>(splits - 1)) ? 1 : 0;
            }
            __syncthreads();
            if (s_last == 0) {
                return;
            }
            __threadfence();
#pragma unroll 1
            for (int32_t sp = 0; sp < splits; ++sp) {
                const float * ps = part + static_cast<int64_t>(sp) * (BM * BN) + tid;
#pragma unroll
                for (int32_t t = 0; t < sh::MT * sh::NT; ++t) {
#pragma unroll
                    for (int32_t i = 0; i < 8; ++i) {
                        const float x = __ldcg(ps + (8 * t + i) * T);
                        acc[t][i]     = (sp == 0) ? x : (acc[t][i] + x);
                    }
                }
            }
            if (tid == 0) {
                ws.count[tile] = 0u;
            }
        }
    } else {
        (void) tile;
        (void) splits;
        (void) ws;
        (void) split;
    }

    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t wm   = warp % sh::WARPS_M;
    const int32_t wn   = warp / sh::WARPS_M;
    const int32_t q    = (lane >> 2) & 3;
    const int32_t qm   = q % sh::QM;
    const int32_t qn   = q / sh::QM;
    const int32_t lr   = ((lane & 16) ? 4 : 0) | (lane & 1);
    const int32_t cc   = 2 * ((lane >> 1) & 1);
#pragma unroll
    for (int32_t mi = 0; mi < sh::MT; ++mi) {
#pragma unroll
        for (int32_t rh = 0; rh < 2; ++rh) {
            const int32_t row = row0 + sh::WM * wm + 8 * sh::QM * mi + 8 * qm + lr + 2 * rh;
            if (row < rows) {
#pragma unroll
                for (int32_t ni = 0; ni < sh::NT; ++ni) {
                    const float * t    = acc[sh::NT * mi + ni];
                    const float   v[4] = {t[2 * rh], t[2 * rh + 1], t[2 * rh + 4], t[2 * rh + 5]};
                    epi(row, col0 + sh::WN * wn + 8 * sh::QN * ni + 8 * qn + cc, v);
                }
            }
        }
    }
}

// E13 once-per-input X prep: convert X [M, K] FP32 -> x_fp16 [M, K] (16B aligned) + exact pow2 x_scale [M] F32.
// 1 CTA per row, 256 threads/CTA, K % 32 == 0.
__global__ __launch_bounds__(256, 4) inline void prequant_x_rows_fp16_kernel(
    const float * __restrict__ x, int32_t M, int32_t K,
    uint16_t * __restrict__ x_fp16, float * __restrict__ x_scale) {
    const int32_t row = static_cast<int32_t>(blockIdx.x);
    if (row >= M) return;

    __shared__ float s_wmax[8];
    const int32_t tid  = static_cast<int32_t>(threadIdx.x);
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;

    const float4 * xp = reinterpret_cast<const float4 *>(x + static_cast<int64_t>(row) * K);
    const int32_t  n4 = K >> 2;

    float amax = 0.0f;
    for (int32_t i = tid; i < n4; i += 256) {
        const float4 v = __ldg(xp + i);
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
    amax = warp_max_f32(amax);
    if (lane == 0) s_wmax[warp] = amax;
    __syncthreads();
    if (warp == 0) {
        float bm = (lane < 8) ? s_wmax[lane] : 0.0f;
        bm = warp_max_f32(bm);
        if (lane == 0) s_wmax[0] = bm;
    }
    __syncthreads();

    const float   rmax = s_wmax[0];
    const int32_t e    = range_exp14(rmax);
    const float   inv  = (rmax > 0.0f && isfinite(rmax)) ? pow2_f32(e) : 0.0f;
    if (tid == 0) {
        x_scale[row] = (rmax > 0.0f && isfinite(rmax)) ? pow2_f32(-e) : 0.0f;
    }

    uint2 * dst2 = reinterpret_cast<uint2 *>(x_fp16 + static_cast<int64_t>(row) * K);
    for (int32_t i = tid; i < n4; i += 256) {
        const float4   v  = __ldg(xp + i);
        const uint32_t lo = pack2_rn(v.x * inv, v.y * inv);
        const uint32_t hi = pack2_rn(v.z * inv, v.w * inv);
        dst2[i]           = make_uint2(lo, hi);
    }
}

} // namespace fn::mnfl::tc
