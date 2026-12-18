#pragma once

// MNFL CPU reference quant/dequant helpers (pure C++17, zero CUDA headers):
// BF16 / FP16 <-> F32
// FP8 E4M3FN / FP4 E2M1 / E8M0 (OCP MX v1.0)
// Exact quantize_weight_to_mxfp8 matching refs/ml5/mistral_large5/nvidia/model.py:133-181
// Q8_0 (34 B / 32) and Q6_K (210 B / 256) encode + decode references

#include <cstdint>
#include <string>

namespace fn::mnfl {

float    bf16_to_f32(uint16_t bits);
uint16_t f32_to_bf16_rne(float x);
float    f16_to_f32(uint16_t bits);
uint16_t f32_to_f16_rne(float x);

float   e4m3_to_f32(uint8_t code);
float   e2m1_to_f32(uint8_t nibble);
float   e8m0_to_f32(uint8_t code);
uint8_t f32_to_e4m3_rne(float x);

// Validate power-of-two FP32 scale and extract uint8 E8M0 exponent [1..254].
bool mxfp8_scale_to_e8m0(float scale_f32, uint8_t & e8m0_out);

// Reference CPU BF16 [rows, cols] + F32 qscale [rows, cols/32] -> FP8 E4M3FN [rows, cols] + E8M0 [rows, cols/32].
bool quantize_mxfp8_cpu(const uint16_t * bf16_w, const float * qscale_f32, int64_t rows, int64_t cols,
                        uint8_t * out_fp8, uint8_t * out_e8m0, std::string & err);

void dequantize_mxfp8_cpu(const uint8_t * fp8_w, const uint8_t * e8m0, int64_t rows, int64_t cols, float * out_f32);

// Q8_0 (34 bytes per 32 values: uint16 fp16 d + int8 q[32])
void quantize_q8_0_row_cpu(const uint16_t * bf16_row, int64_t cols, uint8_t * out_blocks);
void dequantize_q8_0_row_cpu(const uint8_t * blocks, int64_t cols, float * out_f32);

// Q6_K (210 bytes per 256 values: ql[128] + qh[64] + int8 scales[16] + uint16 fp16 d)
void quantize_q6_k_row_cpu(const uint16_t * bf16_row, int64_t cols, uint8_t * out_blocks);
void dequantize_q6_k_row_cpu(const uint8_t * blocks, int64_t cols, float * out_f32);

// MXFP4 decode (packed 2 nibbles/byte, low nibble first, E8M0 per 32 cols)
void dequantize_mxfp4_row_cpu(const uint8_t * packed_row, const uint8_t * scale_row, int64_t cols, float * out_f32);

// Bundled 32x32 MXFP4 tile repack & decode (512B E2M1 codes + 32B E8M0 scales = 544B/tile, 0 extra VRAM).
// Optional dst_row_emax [rows] records peak UE8M0 exponent per output row (non-mutating FP16 scale fold).
void pack_mxfp4_bundled_cpu(const uint8_t * src_data, const uint8_t * src_scale,
                            int32_t rows, int32_t cols,
                            int32_t src_data_stride, int32_t src_scale_stride,
                            uint8_t * dst_bundled,
                            uint8_t * dst_row_emax = nullptr);
void dequantize_mxfp4_bundled_cpu(const uint8_t * bundled, int32_t rows, int32_t cols, float * out_f32);

} // namespace fn::mnfl
