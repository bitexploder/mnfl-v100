#include "fn/mnfl/loader/quant_gpu.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <string>

namespace fn::mnfl {

namespace {

bool check_cu(cudaError_t rc, const char * op, std::string & err) {
    if (rc == cudaSuccess) {
        return true;
    }
    err = std::string(op) + ": " + cudaGetErrorString(rc);
    return false;
}

__device__ __forceinline__ float bf16_bits_to_f32(uint16_t bits) {
    return __uint_as_float(static_cast<uint32_t>(bits) << 16);
}

__device__ __forceinline__ uint8_t f32_to_e4m3_rne_dev(float x) {
    if (isnan(x)) {
        return 0x7fu;
    }
    const uint32_t raw  = __float_as_uint(x);
    const uint8_t  sign = static_cast<uint8_t>((raw >> 24) & 0x80u);
    const float    a    = fabsf(x);
    if (a >= 448.0f) {
        return static_cast<uint8_t>(sign | 0x7eu);
    }
    if (a < 0.015625f) {
        const int32_t q = __float2int_rn(a * 512.0f);
        return static_cast<uint8_t>(sign | static_cast<uint8_t>(q));
    }
    const uint32_t ua   = __float_as_uint(a);
    int32_t        e    = static_cast<int32_t>((ua >> 23) & 0xffu) - 127;
    const uint32_t frac = ua & 0x7fffffu;
    uint32_t       q    = frac >> 20;
    const uint32_t rem  = frac & 0xfffffu;
    if (rem > 0x80000u || (rem == 0x80000u && (q & 1u) != 0u)) {
        ++q;
    }
    if (q == 8u) {
        q = 0u;
        ++e;
    }
    const int32_t code = ((e + 7) << 3) | static_cast<int32_t>(q);
    return static_cast<uint8_t>(sign | static_cast<uint8_t>(code > 0x7e ? 0x7e : code));
}

// 1 warp (32 threads) per 32-element MX group; writes 32x32 half-split tiled layout:
// out_fp8 [N/32, K/32, 2, 32, 16] uint8_t (512B contiguous per uint4 warp load -> zero HBM2 partition conflicts!)
// out_e8m0 [N/32, K/32, 32] uint8_t (32B contiguous per warp!)
__global__ void quantize_mxfp8_kernel(const uint16_t * __restrict__ bf16_w,
                                      const float * __restrict__ qscale_f32,
                                      int64_t total_groups,
                                      int64_t n_g,
                                      uint8_t * __restrict__ out_fp8,
                                      uint8_t * __restrict__ out_e8m0,
                                      int32_t * __restrict__ bad_scale) {
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t b   = tid >> 5;
    if (b >= total_groups) {
        return;
    }
    const int32_t lane  = static_cast<int32_t>(tid & 31);
    const int64_t row   = b / n_g;
    const int64_t g     = b - row * n_g;
    const int64_t rt    = row >> 5;
    const int32_t r_loc = static_cast<int32_t>(row & 31);
    const int64_t tidx  = rt * n_g + g;

    float sf = 1.0f;
    if (lane == 0) {
        sf = qscale_f32[b];
        const uint32_t bits = __float_as_uint(sf);
        const uint32_t exp  = (bits >> 23) & 0xffu;
        if ((bits & 0x807fffffu) != 0u || exp < 1u || exp > 254u) {
            if (bad_scale != nullptr) {
                atomicAdd(bad_scale, 1);
            }
            out_e8m0[tidx * 32 + r_loc] = 127u;
            sf = 1.0f;
        } else {
            out_e8m0[tidx * 32 + r_loc] = static_cast<uint8_t>(exp);
        }
    }
    sf = __shfl_sync(0xffffffffu, sf, 0);
    const float   inv_s   = 1.0f / sf;
    const int64_t idx     = (b << 5) + lane;
    const float   v       = bf16_bits_to_f32(bf16_w[idx]) * inv_s;
    const float   clamped = fminf(448.0f, fmaxf(-448.0f, v));
    const int32_t half    = lane >> 4;
    const int32_t byte    = lane & 15;
    out_fp8[tidx * 1024 + half * 512 + r_loc * 16 + byte] = f32_to_e4m3_rne_dev(clamped);
}

// 1 warp (32 threads) per 32-element Q8_0 block; writes 32x32 half-split tiled layout:
// out_q8 [N/32, K/32, 2, 32, 16] int8_t (512B contiguous per uint4 warp load -> 0 extra VRAM!)
// out_scale [N/32, K/32, 32] uint16_t FP16 (64B contiguous per warp!)
__global__ void quantize_q8_0_kernel(const uint16_t * __restrict__ bf16_w,
                                     int64_t total_blocks,
                                     int64_t n_g,
                                     uint8_t * __restrict__ out_q8,
                                     uint16_t * __restrict__ out_scale) {
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t b   = tid >> 5;
    if (b >= total_blocks) {
        return;
    }
    const int32_t lane  = static_cast<int32_t>(tid & 31);
    const int64_t row   = b / n_g;
    const int64_t g     = b - row * n_g;
    const int64_t rt    = row >> 5;
    const int32_t r_loc = static_cast<int32_t>(row & 31);
    const int64_t tidx  = rt * n_g + g;

    const float v = bf16_bits_to_f32(bf16_w[(b << 5) + lane]);
    float amax = fabsf(v);
    for (int32_t off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    }
    const __half dh = __float2half_rn(amax / 127.0f);
    const float d_eff = __half2float(dh);
    const float id = (d_eff > 0.0f) ? (1.0f / d_eff) : 0.0f;

    if (lane == 0) {
        out_scale[tidx * 32 + r_loc] = __half_as_ushort(dh);
    }
    int32_t q = __float2int_rn(v * id);
    if (q < -127) q = -127;
    if (q > 127) q = 127;
    const int32_t half = lane >> 4;
    const int32_t byte = lane & 15;
    out_q8[tidx * 1024 + half * 512 + r_loc * 16 + byte] = static_cast<uint8_t>(static_cast<int8_t>(q));
}

// 1 warp (32 lanes) per 32-row tile: computes peak UE8M0 exponent per output row from tiled e8m0 [N/32, K/32, 32].
__global__ void compute_mxfp8_row_emax_kernel(const uint8_t * __restrict__ e8m0,
                                              int64_t rows, int64_t n_g,
                                              uint8_t * __restrict__ out_row_emax) {
    const int64_t rt    = static_cast<int64_t>(blockIdx.x);
    const int32_t r_loc = static_cast<int32_t>(threadIdx.x);
    const int64_t row   = rt * 32 + r_loc;
    if (row >= rows) return;
    const uint8_t * base = e8m0 + rt * n_g * 32 + r_loc;
    uint8_t         emax = 0u;
    for (int64_t g = 0; g < n_g; ++g) {
        const uint8_t e = base[g * 32];
        if (e > emax) emax = e;
    }
    out_row_emax[row] = emax;
}

// 1 warp (32 lanes) per 32-row tile: computes peak FP16 scale per output row from tiled Q8_0 scale [N/32, K/32, 32].
__global__ void compute_q8_row_dmax_kernel(const uint16_t * __restrict__ scale_f16,
                                           int64_t rows, int64_t n_g,
                                           float * __restrict__ out_row_dmax) {
    const int64_t rt    = static_cast<int64_t>(blockIdx.x);
    const int32_t r_loc = static_cast<int32_t>(threadIdx.x);
    const int64_t row   = rt * 32 + r_loc;
    if (row >= rows) return;
    const uint16_t * base = scale_f16 + rt * n_g * 32 + r_loc;
    float            dmax = 0.0f;
    for (int64_t g = 0; g < n_g; ++g) {
        const float d = fabsf(__half2float(__ushort_as_half(base[g * 32])));
        if (d > dmax) dmax = d;
    }
    out_row_dmax[row] = dmax;
}

// 1 warp (32 threads) per 256-element Q6_K superblock (210 bytes), 4 warps/CTA -> zero local stack.
__global__ void quantize_q6_k_kernel(const uint16_t * __restrict__ bf16_w,
                                     int64_t total_blocks,
                                     uint8_t * __restrict__ out_q6) {
    __shared__ float   s_x[4][256];
    __shared__ float   s_sub[4][16];
    __shared__ uint8_t s_L[4][256];

    const int32_t warp_in_cta = threadIdx.x >> 5;
    const int32_t lane        = threadIdx.x & 31;
    const int64_t b           = static_cast<int64_t>(blockIdx.x) * 4 + warp_in_cta;
    if (b >= total_blocks) {
        return;
    }

    float *   x   = s_x[warp_in_cta];
    float *   sub = s_sub[warp_in_cta];
    uint8_t * L   = s_L[warp_in_cta];

    // Load 256 BF16 elements -> F32 in shared memory (8 per lane).
    const int64_t base = b * 256;
    for (int32_t i = lane; i < 256; i += 32) {
        x[i] = bf16_bits_to_f32(bf16_w[base + i]);
    }
    __syncwarp();

    // Compute 16 sub-block scales (lanes 0..15 each handle 1 sub-block of 16 elements).
    float my_abs = 0.0f;
    if (lane < 16) {
        float amax = 0.0f;
        float smax = 0.0f;
        const int32_t off = lane * 16;
        for (int32_t j = 0; j < 16; ++j) {
            const float v = x[off + j];
            const float av = fabsf(v);
            if (av > amax) {
                amax = av;
                smax = v;
            }
        }
        const float sc_f = (amax > 0.0f) ? (-smax / 32.0f) : 0.0f;
        sub[lane] = sc_f;
        my_abs = fabsf(sc_f);
    }
    // Warp-wide max over lanes 0..15 (lanes 16..31 have 0).
    for (int32_t off = 16; off > 0; off >>= 1) {
        my_abs = fmaxf(my_abs, __shfl_xor_sync(0xffffffffu, my_abs, off));
    }

    const __half dh    = __float2half_rn(my_abs / 127.0f);
    const float  d_eff = __half2float(dh);
    const float  inv_d = (d_eff > 0.0f) ? (1.0f / d_eff) : 0.0f;

    uint8_t * dst = out_q6 + b * 210;
    if (lane == 0) {
        const uint16_t hbits = __half_as_ushort(dh);
        dst[208] = static_cast<uint8_t>(hbits & 0xffu);
        dst[209] = static_cast<uint8_t>((hbits >> 8) & 0xffu);
    }

    // Quantize 16 sub-block scales and 256 weights.
    if (lane < 16) {
        int32_t isc = __float2int_rn(sub[lane] * inv_d);
        if (isc < -128) isc = -128;
        if (isc > 127) isc = 127;
        dst[192 + lane] = static_cast<uint8_t>(static_cast<int8_t>(isc));
        const float eff = d_eff * static_cast<float>(isc);
        const float inv_eff = (eff != 0.0f) ? (1.0f / eff) : 0.0f;
        const int32_t off = lane * 16;
        for (int32_t j = 0; j < 16; ++j) {
            int32_t q = __float2int_rn(x[off + j] * inv_eff);
            if (q < -32) q = -32;
            if (q > 31) q = 31;
            L[off + j] = static_cast<uint8_t>(q + 32);
        }
    }
    __syncwarp();

    // Pack ql[128] and qh[64]: 32 lanes handle l = 0..31 for both halves n = 0, 128.
    uint8_t * ql = dst;
    uint8_t * qh = dst + 128;
    for (int32_t half_idx = 0; half_idx < 2; ++half_idx) {
        const uint8_t * Ln  = L + half_idx * 128;
        uint8_t *       qln = ql + half_idx * 64;
        uint8_t *       qhn = qh + half_idx * 32;
        const uint8_t l0 = Ln[lane];
        const uint8_t l1 = Ln[lane + 32];
        const uint8_t l2 = Ln[lane + 64];
        const uint8_t l3 = Ln[lane + 96];
        qln[lane]      = static_cast<uint8_t>((l0 & 0x0fu) | ((l2 & 0x0fu) << 4));
        qln[lane + 32] = static_cast<uint8_t>((l1 & 0x0fu) | ((l3 & 0x0fu) << 4));
        qhn[lane]      = static_cast<uint8_t>(((l0 >> 4) & 3u) | (((l1 >> 4) & 3u) << 2) |
                                              (((l2 >> 4) & 3u) << 4) | (((l3 >> 4) & 3u) << 6));
    }
}

__global__ void bf16_to_f32_kernel(const uint16_t * __restrict__ src, float * __restrict__ dst, int64_t n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        dst[i] = bf16_bits_to_f32(src[i]);
    }
}

__global__ void bf16_to_f16_kernel(const uint16_t * __restrict__ src, uint16_t * __restrict__ dst, int64_t n,
                                   int32_t * __restrict__ bad_overflow) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = bf16_bits_to_f32(src[i]);
        if (!isfinite(v) || fabsf(v) > 65504.0f) {
            if (bad_overflow != nullptr) {
                atomicAdd(bad_overflow, 1);
            }
            v = isfinite(v) ? fminf(65504.0f, fmaxf(-65504.0f, v)) : 0.0f;
        }
        dst[i] = __half_as_ushort(__float2half_rn(v));
    }
}

} // namespace

bool gpu_device_count(int32_t & count, std::string & err) {
    int n = 0;
    if (!check_cu(cudaGetDeviceCount(&n), "cudaGetDeviceCount", err)) {
        return false;
    }
    count = n;
    return true;
}

bool gpu_set_device(int32_t dev, std::string & err) {
    return check_cu(cudaSetDevice(dev), "cudaSetDevice", err);
}

bool gpu_device_sync(int32_t dev, std::string & err) {
    if (!check_cu(cudaSetDevice(dev), "cudaSetDevice", err)) return false;
    return check_cu(cudaDeviceSynchronize(), "cudaDeviceSynchronize", err);
}

bool gpu_mem_info(int32_t dev, gpu_mem_stats & out, std::string & err) {
    if (!check_cu(cudaSetDevice(dev), "cudaSetDevice", err)) return false;
    size_t f = 0, t = 0;
    if (!check_cu(cudaMemGetInfo(&f, &t), "cudaMemGetInfo", err)) return false;
    out.free_bytes  = f;
    out.total_bytes = t;
    return true;
}

bool gpu_stream_create(int32_t dev, void ** stream_out, std::string & err) {
    if (!check_cu(cudaSetDevice(dev), "cudaSetDevice", err)) return false;
    cudaStream_t s = nullptr;
    if (!check_cu(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking), "cudaStreamCreateWithFlags", err)) {
        return false;
    }
    *stream_out = s;
    return true;
}

bool gpu_stream_create_priority(int32_t dev, bool high_priority, void ** stream_out, std::string & err) {
    if (!check_cu(cudaSetDevice(dev), "cudaSetDevice", err)) return false;
    int32_t least = 0, greatest = 0;
    if (!check_cu(cudaDeviceGetStreamPriorityRange(&least, &greatest), "cudaDeviceGetStreamPriorityRange", err)) {
        return false;
    }
    cudaStream_t s = nullptr;
    if (!check_cu(cudaStreamCreateWithPriority(&s, cudaStreamNonBlocking, high_priority ? greatest : least),
                  "cudaStreamCreateWithPriority", err)) {
        return false;
    }
    *stream_out = s;
    return true;
}

void gpu_stream_destroy(int32_t dev, void * stream) {
    if (!stream) return;
    (void) cudaSetDevice(dev);
    (void) cudaStreamDestroy(static_cast<cudaStream_t>(stream));
}

bool gpu_stream_sync(int32_t dev, void * stream, std::string & err) {
    if (!check_cu(cudaSetDevice(dev), "cudaSetDevice", err)) return false;
    return check_cu(cudaStreamSynchronize(static_cast<cudaStream_t>(stream)), "cudaStreamSynchronize", err);
}

bool gpu_malloc(int32_t dev, size_t bytes, void ** ptr_out, std::string & err) {
    if (!check_cu(cudaSetDevice(dev), "cudaSetDevice", err)) return false;
    return check_cu(cudaMalloc(ptr_out, bytes), "cudaMalloc", err);
}

void gpu_free(int32_t dev, void * ptr) {
    if (!ptr) return;
    (void) cudaSetDevice(dev);
    (void) cudaFree(ptr);
}

bool gpu_malloc_host(size_t bytes, void ** ptr_out, std::string & err) {
    return check_cu(cudaMallocHost(ptr_out, bytes), "cudaMallocHost", err);
}

void gpu_free_host(void * ptr) {
    if (!ptr) return;
    (void) cudaFreeHost(ptr);
}

bool gpu_h2d_async(int32_t dev, void * dst_dev, const void * src_host, size_t bytes, void * stream, std::string & err) {
    if (!check_cu(cudaSetDevice(dev), "cudaSetDevice", err)) return false;
    return check_cu(cudaMemcpyAsync(dst_dev, src_host, bytes, cudaMemcpyHostToDevice, static_cast<cudaStream_t>(stream)),
                    "cudaMemcpyAsync(H2D)", err);
}

bool gpu_d2h_async(int32_t dev, void * dst_host, const void * src_dev, size_t bytes, void * stream, std::string & err) {
    if (!check_cu(cudaSetDevice(dev), "cudaSetDevice", err)) return false;
    return check_cu(cudaMemcpyAsync(dst_host, src_dev, bytes, cudaMemcpyDeviceToHost, static_cast<cudaStream_t>(stream)),
                    "cudaMemcpyAsync(D2H)", err);
}

bool gpu_memset_async(int32_t dev, void * dst_dev, int value, size_t bytes, void * stream, std::string & err) {
    if (!check_cu(cudaSetDevice(dev), "cudaSetDevice", err)) return false;
    return check_cu(cudaMemsetAsync(dst_dev, value, bytes, static_cast<cudaStream_t>(stream)),
                    "cudaMemsetAsync", err);
}

bool gpu_quantize_mxfp8(int32_t dev, const uint16_t * d_bf16, const float * d_qscale_f32,
                        int64_t rows, int64_t cols, uint8_t * d_out_fp8, uint8_t * d_out_e8m0,
                        int32_t * d_bad_scale, void * stream, std::string & err,
                        uint8_t * d_out_row_emax) {
    if (rows <= 0 || cols <= 0 || (rows % 32) != 0 || (cols % 32) != 0) {
        err = "gpu_quantize_mxfp8: invalid shape (rows and cols must be multiples of 32)";
        return false;
    }
    if (!check_cu(cudaSetDevice(dev), "cudaSetDevice", err)) return false;
    auto          cs           = static_cast<cudaStream_t>(stream);
    const int64_t n_g          = cols / 32;
    const int64_t total_groups = rows * n_g;
    const int32_t threads      = 256; // 8 warps/CTA
    const int64_t blocks       = (total_groups + 7) / 8;
    quantize_mxfp8_kernel<<<static_cast<unsigned int>(blocks), threads, 0, cs>>>(
        d_bf16, d_qscale_f32, total_groups, n_g, d_out_fp8, d_out_e8m0, d_bad_scale);
    if (!check_cu(cudaGetLastError(), "quantize_mxfp8_kernel", err)) return false;
    if (d_out_row_emax != nullptr) {
        compute_mxfp8_row_emax_kernel<<<static_cast<unsigned int>(rows / 32), 32, 0, cs>>>(
            d_out_e8m0, rows, n_g, d_out_row_emax);
        if (!check_cu(cudaGetLastError(), "compute_mxfp8_row_emax_kernel", err)) return false;
    }
    return true;
}

bool gpu_quantize_q8_0(int32_t dev, const uint16_t * d_bf16, int64_t rows, int64_t cols,
                       uint8_t * d_out_q8, uint16_t * d_out_scale, void * stream, std::string & err,
                       float * d_out_row_dmax) {
    if (rows <= 0 || cols <= 0 || (rows % 32) != 0 || (cols % 32) != 0 || !d_out_q8 || !d_out_scale) {
        err = "gpu_quantize_q8_0: invalid shape (rows and cols must be multiples of 32)";
        return false;
    }
    if (!check_cu(cudaSetDevice(dev), "cudaSetDevice", err)) return false;
    auto          cs           = static_cast<cudaStream_t>(stream);
    const int64_t n_g          = cols / 32;
    const int64_t total_blocks = rows * n_g;
    const int32_t threads      = 256; // 8 warps/CTA
    const int64_t blocks       = (total_blocks + 7) / 8;
    quantize_q8_0_kernel<<<static_cast<unsigned int>(blocks), threads, 0, cs>>>(
        d_bf16, total_blocks, n_g, d_out_q8, d_out_scale);
    if (!check_cu(cudaGetLastError(), "quantize_q8_0_kernel", err)) return false;
    if (d_out_row_dmax != nullptr) {
        compute_q8_row_dmax_kernel<<<static_cast<unsigned int>(rows / 32), 32, 0, cs>>>(
            d_out_scale, rows, n_g, d_out_row_dmax);
        if (!check_cu(cudaGetLastError(), "compute_q8_row_dmax_kernel", err)) return false;
    }
    return true;
}

bool gpu_quantize_q6_k(int32_t dev, const uint16_t * d_bf16, int64_t rows, int64_t cols,
                       uint8_t * d_out_q6, void * stream, std::string & err) {
    if (rows <= 0 || cols <= 0 || (cols % 256) != 0) {
        err = "gpu_quantize_q6_k: invalid shape";
        return false;
    }
    if (!check_cu(cudaSetDevice(dev), "cudaSetDevice", err)) return false;
    const int64_t total_blocks = rows * (cols / 256);
    const int32_t threads      = 128; // 4 warps/CTA
    const int64_t blocks       = (total_blocks + 3) / 4;
    quantize_q6_k_kernel<<<static_cast<unsigned int>(blocks), threads, 0, static_cast<cudaStream_t>(stream)>>>(
        d_bf16, total_blocks, d_out_q6);
    return check_cu(cudaGetLastError(), "quantize_q6_k_kernel", err);
}

bool gpu_bf16_to_f32(int32_t dev, const uint16_t * d_bf16, float * d_out_f32, int64_t n,
                     void * stream, std::string & err) {
    if (n <= 0) {
        err = "gpu_bf16_to_f32: invalid n";
        return false;
    }
    if (!check_cu(cudaSetDevice(dev), "cudaSetDevice", err)) return false;
    const int32_t threads = 256;
    const int64_t blocks  = (n + threads - 1) / threads;
    bf16_to_f32_kernel<<<static_cast<unsigned int>(blocks), threads, 0, static_cast<cudaStream_t>(stream)>>>(
        d_bf16, d_out_f32, n);
    return check_cu(cudaGetLastError(), "bf16_to_f32_kernel", err);
}

bool gpu_bf16_to_f16(int32_t dev, const uint16_t * d_bf16, uint16_t * d_out_f16, int64_t n,
                     int32_t * d_bad_overflow, void * stream, std::string & err) {
    if (n <= 0) {
        err = "gpu_bf16_to_f16: invalid n";
        return false;
    }
    if (!check_cu(cudaSetDevice(dev), "cudaSetDevice", err)) return false;
    const int32_t threads = 256;
    const int64_t blocks  = (n + threads - 1) / threads;
    bf16_to_f16_kernel<<<static_cast<unsigned int>(blocks), threads, 0, static_cast<cudaStream_t>(stream)>>>(
        d_bf16, d_out_f16, n, d_bad_overflow);
    return check_cu(cudaGetLastError(), "bf16_to_f16_kernel", err);
}

} // namespace fn::mnfl
