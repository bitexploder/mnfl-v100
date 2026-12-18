#pragma once

// Pure C++17 GPU memory + load-time quantization interface (ZERO <cuda_*.h> includes).
// All CUDA runtime calls and SM70 kernels live exclusively in quant_gpu.cu.

#include <cstddef>
#include <cstdint>
#include <string>

namespace fn::mnfl {

struct gpu_mem_stats {
    uint64_t free_bytes  = 0;
    uint64_t total_bytes = 0;
};

// Device and stream management behind opaque handles.
bool gpu_device_count(int32_t & count, std::string & err);
bool gpu_set_device(int32_t dev, std::string & err);
bool gpu_device_sync(int32_t dev, std::string & err);
bool gpu_mem_info(int32_t dev, gpu_mem_stats & out, std::string & err);

bool gpu_stream_create(int32_t dev, void ** stream_out, std::string & err);
bool gpu_stream_create_priority(int32_t dev, bool high_priority, void ** stream_out, std::string & err);
void gpu_stream_destroy(int32_t dev, void * stream);
bool gpu_stream_sync(int32_t dev, void * stream, std::string & err);

bool gpu_malloc(int32_t dev, size_t bytes, void ** ptr_out, std::string & err);
void gpu_free(int32_t dev, void * ptr);
bool gpu_malloc_host(size_t bytes, void ** ptr_out, std::string & err);
void gpu_free_host(void * ptr);

bool gpu_h2d_async(int32_t dev, void * dst_dev, const void * src_host, size_t bytes, void * stream, std::string & err);
bool gpu_d2h_async(int32_t dev, void * dst_host, const void * src_dev, size_t bytes, void * stream, std::string & err);
bool gpu_memset_async(int32_t dev, void * dst_dev, int value, size_t bytes, void * stream, std::string & err);

// Load-time quantization kernels (all SM70, STACK:0 LOCAL:0).
// quantize_mxfp8: BF16 [rows, cols] + F32 qscale [rows, cols/32] -> FP8 E4M3FN [rows, cols] + E8M0 [rows, cols/32].
// d_bad_scale (int32_t* on device, zeroed by caller or per call) is atomically incremented if any scale is non-pow2.
bool gpu_quantize_mxfp8(int32_t dev, const uint16_t * d_bf16, const float * d_qscale_f32,
                        int64_t rows, int64_t cols, uint8_t * d_out_fp8, uint8_t * d_out_e8m0,
                        int32_t * d_bad_scale, void * stream, std::string & err,
                        uint8_t * d_out_row_emax = nullptr);

// quantize_q8_0: BF16 [rows, cols] (cols % 32 == 0) -> planar Q8_0:
// d_out_q8 [rows, cols] signed int8 (32B row-aligned) + d_out_scale [rows, cols/32] FP16 (0 extra VRAM).
bool gpu_quantize_q8_0(int32_t dev, const uint16_t * d_bf16, int64_t rows, int64_t cols,
                       uint8_t * d_out_q8, uint16_t * d_out_scale, void * stream, std::string & err,
                       float * d_out_row_dmax = nullptr);

// quantize_q6_k: BF16 [rows, cols] (cols % 256 == 0) -> Q6_K [rows, cols/256 * 210] bytes.
bool gpu_quantize_q6_k(int32_t dev, const uint16_t * d_bf16, int64_t rows, int64_t cols,
                       uint8_t * d_out_q6, void * stream, std::string & err);

// bf16_to_f32: convert small 1D parameter/norm vectors to F32 on GPU.
bool gpu_bf16_to_f32(int32_t dev, const uint16_t * d_bf16, float * d_out_f32, int64_t n,
                     void * stream, std::string & err);

// bf16_to_f16: convert 2D BF16 weight matrices to native Volta FP16 (__half) once at load.
// Clamps safely to [-65504, 65504] and atomically increments d_bad_overflow if any |x| > 65504 or non-finite.
bool gpu_bf16_to_f16(int32_t dev, const uint16_t * d_bf16, uint16_t * d_out_f16, int64_t n,
                     int32_t * d_bad_overflow, void * stream, std::string & err);

} // namespace fn::mnfl
