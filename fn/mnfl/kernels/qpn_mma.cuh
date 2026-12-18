#pragma once

// MNFL Volta SM70 QPN (mma.sync.aligned.m8n8k4) device primitives for 1 <= T <= 8 decode/verify.
// Included ONLY by .cu files under fn/mnfl/kernels/ (ZERO <cuda_*.h> in C++ headers, <= 8 .cu files).
//
// Mapping (v100-guide/ADVANCED.md & refs/donor_v100/dsk_mma_dev.cuh):
// A warp = 4 quadpairs (qp = (lane >> 2) & 3) -> 32 output rows per warp (8 rows per quadpair).
// Lane local index r = (lane & 3) + ((lane & 16) ? 4 : 0) in [0..7]:
// * A row = token r (mirrored across all 4 quadpairs, 0..7 padded with zeros for r >= T)
// * B col = output row (qp * 8 + r) within the 32-row tile
// C element i in [0..7] of lane holds:
// * token t = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1)
// * row_in_qp = (i & 1) | (lane & 2) | (i & 4)
// Weight formats (all 100% 32B sector-aligned, ZERO shared-memory weight staging):
// * Planar Q8_0 : 2 x uint4 (32B) signed int8/lane -> (u ^ 0x80808080) under 0x64 - 1152.0 (linear K order)
// * Planar MXFP8 : 2 x uint4 (32B) E4M3FN/lane -> e4m3_h2 * 256.0 (linear K order)
// * Native FP16 : 4 x uint4 (64B) FP16/lane -> direct pass-through (linear K order)
// * Bundled MXFP4: 1 x uint4 (16B) E2M1/lane (512B contiguous/warp!) -> e2m1_h2 * 16384.0 ({0,4,1,5,2,6,3,7} K order)

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace fn::mnfl::qpn {

constexpr int32_t kMaxTokens   = 8;
constexpr int32_t kMaxK        = 6144; // max K across MNFL (dense.w2 K=6144)
constexpr int32_t kMaxGroups   = kMaxK / 32;
constexpr int32_t kMaxSplitK   = 16;
constexpr int32_t kMaxTiles         = 4096; // max N/32 = 131072/32 = 4096 (output_head)
constexpr int32_t kMaxDevices       = 8;
constexpr int32_t kMaxStreamsPerDev = 8; // stream-isolated scratch (main_s, side_s, tests, etc.)

__device__ __forceinline__ void mma884(float (&d)[8], uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 {%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9}, "
                 "{%10, %11}, {%0, %1, %2, %3, %4, %5, %6, %7};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
                 : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

__device__ __forceinline__ int32_t qp_lane(int32_t lane, int32_t r) {
    return (lane & 12) | (r & 3) | ((r & 4) << 2);
}

__device__ __forceinline__ int32_t c_token(int32_t lane, int32_t i) {
    return (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
}

__device__ __forceinline__ int32_t c_row_in_qp(int32_t lane, int32_t i) {
    return (i & 1) | (lane & 2) | (i & 4);
}

__device__ __forceinline__ __half2 u2h2(uint32_t u) {
    return *reinterpret_cast<const __half2 *>(&u);
}

__device__ __forceinline__ uint32_t h2u(__half2 h) {
    return *reinterpret_cast<const uint32_t *>(&h);
}

__device__ __forceinline__ float e8m0_to_f32(uint32_t c) {
    return (c == 0u) ? __uint_as_float(0x00400000u) : __uint_as_float(c << 23);
}

// Two E4M3FN bytes from (w0, w1) -> half2 = exact E4M3FN * 2^-8 (fold 256.0f into scale).
__device__ __forceinline__ uint32_t e4m3_h2(uint32_t w0, uint32_t w1, uint32_t sel) {
    const uint32_t t = __byte_perm(w0, w1, sel);
    return ((t >> 1) & 0x3f803f80u) | (t & 0x80008000u);
}

// Nibbles 0 and 4 of w -> half2 = exact E2M1 * 2^-14 (fold 16384.0f into scale).
__device__ __forceinline__ uint32_t e2m1_h2(uint32_t w) {
    return ((w << 9) & 0x0e000e00u) | ((w << 12) & 0x80008000u);
}

// Nibbles 0 and 4 of w -> half2 = unit-scale normal FP16 {0, +-0.5 .. +-6.0} in 1 PRMT.B32.
// Gives full 2^27 exact dynamic range per row with exp16 = clamp_or_zero(eg - row_emax + 27) (0 underflow!).
__device__ __forceinline__ uint32_t e2m1_h2_unit(uint32_t w) {
    const uint32_t sel = ((w << 4) & 0x0070u) | ((w >> 4) & 0x7000u);
    return __byte_perm(0x3e3c3800u, 0x46444240u, sel) | ((w << 12) & 0x80008000u);
}

// Map linear col index [0..7] -> mma884 E2M1 nibble-pair order {0, 4, 1, 5, 2, 6, 3, 7}:
// 0->0, 4->1, 1->2, 5->3, 2->4, 6->5, 3->6, 7->7 ==> ((c & 3) << 1) | ((c >> 2) & 1)
__device__ __forceinline__ int32_t mma_e2m1_pos8(int32_t c) {
    return (c & ~7) | (((c & 3) << 1) | ((c >> 2) & 1));
}

// Decode 4 signed int8 bytes in u into two exact FP16 half2s (b0 = (k0,k1), b1 = (k2,k3)) via 0x6480 bit-placement.
__device__ __forceinline__ void q8_4_to_h2(uint32_t u, uint32_t & b0, uint32_t & b1) {
    const uint32_t ux    = u ^ 0x80808080u;
    const __half2  c1152 = __floats2half2_rn(1152.0f, 1152.0f);
    const uint32_t h0    = __byte_perm(ux, 0x64646464u, 0x4140u);
    const uint32_t h1    = __byte_perm(ux, 0x64646464u, 0x4342u);
    b0                   = h2u(__hsub2(u2h2(h0), c1152));
    b1                   = h2u(__hsub2(u2h2(h1), c1152));
}

// Compute exact power-of-2 per-row encode/decode pair from max |x| IEEE-754 magnitude bits.
// Guarantees |v * x_enc| <= 128.0f (safely inside normal FP16 for all downstream HMMA.884 products) and x_enc * x_scale == 1.0f.
__device__ __forceinline__ void qpn_row_scale_from_max(uint32_t max_bits, float & x_enc_out, float & x_scale_out) {
    int32_t       eb      = 127;
    const int32_t max_exp = static_cast<int32_t>(max_bits >> 23);
    if (max_bits != 0u && max_exp < 255) {
        const int32_t want = max_exp - 6; // max < 2^(max_exp+1-127) -> scaled < 2^7 = 128.0f
        eb                 = (want < 1) ? 1 : ((want > 253) ? 253 : want);
    }
    x_enc_out   = __int_as_float((254 - eb) << 23);
    x_scale_out = __int_as_float(eb << 23);
}

// Write one element into QPN x_fp16 [K/32, 8, 32] using an already-computed per-row x_enc (zero shuffles!).
__device__ __forceinline__ void qpn_write_row_elem(float v, float x_enc, int32_t g, int32_t t, int32_t lane,
                                                   bool perm_e2m1, uint16_t * __restrict__ x_fp16) {
    const int32_t  slot  = g * kMaxTokens + t;
    const int32_t  out_l = perm_e2m1 ? mma_e2m1_pos8(lane) : lane;
    x_fp16[static_cast<int64_t>(slot) * 32 + out_l] = __half_as_ushort(__float2half_rn(v * x_enc));
}

// Per-row QPN activation prep: 1 CTA (256 threads) per token slot t in [0..7] ->
// x_fp16 [K/32, 8, 32] uint16_t (row-major per group g, zero-padded for t >= T)
// x_scale [8] float (ONE exact pow2 scale per token row t, 0.0f for t >= T)
// PERM_E2M1 == false: linear K order (Q8_0, MXFP8, FP16)
// PERM_E2M1 == true : {0,4,1,5,2,6,3,7} order per 8 cols (bundled MXFP4 W1!)
template <bool PERM_E2M1>
__global__ __launch_bounds__(256, 4) void qpn_prep_row_kernel(
    const float * __restrict__ x, int32_t T, int32_t K,
    uint16_t * __restrict__ x_fp16, float * __restrict__ x_scale) {
    __shared__ uint32_t s_wmax[8];
    const int32_t t    = static_cast<int32_t>(blockIdx.x); // 0..7
    const int32_t tid  = static_cast<int32_t>(threadIdx.x);
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t n_g  = K >> 5;

    if (t >= T) {
        if (tid == 0) {
            x_scale[t] = 0.0f;
        }
        for (int32_t g = warp; g < n_g; g += 8) {
            x_fp16[static_cast<int64_t>(g * kMaxTokens + t) * 32 + lane] = 0u;
        }
        return;
    }

    const float * xr = x + static_cast<int64_t>(t) * K;
    uint32_t      m  = 0u;
    for (int32_t k = tid; k < K; k += 256) {
        const uint32_t u = __float_as_uint(__ldg(xr + k)) & 0x7fffffffu;
        if (u > m) m = u;
    }
#pragma unroll
    for (int32_t off = 16; off > 0; off >>= 1) {
        const uint32_t o = __shfl_xor_sync(0xffffffffu, m, off);
        if (o > m) m = o;
    }
    if (lane == 0) s_wmax[warp] = m;
    __syncthreads();
    if (warp == 0) {
        uint32_t bm = (lane < 8) ? s_wmax[lane] : 0u;
#pragma unroll
        for (int32_t off = 4; off > 0; off >>= 1) {
            const uint32_t o = __shfl_xor_sync(0xffffffffu, bm, off);
            if (o > bm) bm = o;
        }
        if (lane == 0) {
            float x_enc, x_sc;
            qpn_row_scale_from_max(bm, x_enc, x_sc);
            s_wmax[0]  = __float_as_uint(x_enc);
            x_scale[t] = x_sc;
        }
    }
    __syncthreads();
    const float x_enc = __uint_as_float(s_wmax[0]);

    for (int32_t g = warp; g < n_g; g += 8) {
        const float v = __ldg(xr + (g << 5) + lane);
        qpn_write_row_elem(v, x_enc, g, t, lane, PERM_E2M1, x_fp16);
    }
}

// Per-(device, stream) persistent scratch for QPN activation prep & deterministic split-K reduction
// (stream-isolated for concurrent main_s + side_s overlap, Graph-safe fixed addresses).
struct qpn_dev_scratch {
    cudaStream_t stream      = nullptr;
    uint16_t *   d_x_fp16    = nullptr; // [kMaxGroups * 8 * 32] uint16_t (~98 KiB)
    float *      d_x_scale   = nullptr; // [kMaxGroups * 8] float (~6 KiB)
    float *      d_partials  = nullptr; // [kMaxSplitK * 256 * 256] float (~4 MiB)
    uint32_t *   d_counters  = nullptr; // [kMaxTiles] uint32_t (16 KiB, zero-initialized, self-resetting!)
    bool         ready       = false;
};

inline bool ensure_qpn_scratch(int32_t dev, cudaStream_t cs, qpn_dev_scratch *& out, cudaError_t & rc) {
    static qpn_dev_scratch g_sc[kMaxDevices][kMaxStreamsPerDev];
    if (dev < 0 || dev >= kMaxDevices) {
        rc = cudaErrorInvalidDevice;
        return false;
    }
    int32_t slot = -1;
    for (int32_t i = 0; i < kMaxStreamsPerDev; ++i) {
        if (g_sc[dev][i].ready && g_sc[dev][i].stream == cs) {
            out = &g_sc[dev][i];
            rc  = cudaSuccess;
            return true;
        }
        if (!g_sc[dev][i].ready && slot < 0) {
            slot = i;
        }
    }
    if (slot < 0) {
        // Fallback: reuse slot 0 if a test creates >8 transient streams.
        slot = 0;
        g_sc[dev][0].stream = cs;
        out = &g_sc[dev][0];
        rc  = cudaSuccess;
        return true;
    }
    qpn_dev_scratch & s = g_sc[dev][slot];
    rc                  = cudaSetDevice(dev);
    if (rc != cudaSuccess) return false;
    const size_t x_f16_b = static_cast<size_t>(kMaxGroups) * kMaxTokens * 32 * sizeof(uint16_t);
    const size_t x_sc_b  = static_cast<size_t>(kMaxGroups) * kMaxTokens * sizeof(float);
    const size_t part_b  = static_cast<size_t>(kMaxSplitK) * 256 * 256 * sizeof(float);
    const size_t cnt_b   = static_cast<size_t>(kMaxTiles) * sizeof(uint32_t);
    if ((rc = cudaMalloc(&s.d_x_fp16, x_f16_b)) != cudaSuccess ||
        (rc = cudaMalloc(&s.d_x_scale, x_sc_b)) != cudaSuccess ||
        (rc = cudaMalloc(&s.d_partials, part_b)) != cudaSuccess ||
        (rc = cudaMalloc(&s.d_counters, cnt_b)) != cudaSuccess ||
        (rc = cudaMemset(s.d_counters, 0, cnt_b)) != cudaSuccess) {
        return false;
    }
    s.stream = cs;
    s.ready  = true;
    out      = &s;
    rc       = cudaSuccess;
    return true;
}

} // namespace fn::mnfl::qpn
