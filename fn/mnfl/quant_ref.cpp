#include "fn/mnfl/quant_ref.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

namespace fn::mnfl {

namespace {

double round_even(double v) {
    return std::nearbyint(v);
}

int32_t nearest_int(float x) {
    return static_cast<int32_t>(std::lrintf(x));
}

} // namespace

float bf16_to_f32(uint16_t bits) {
    const uint32_t u = static_cast<uint32_t>(bits) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof f);
    return f;
}

uint16_t f32_to_bf16_rne(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof u);
    if ((u & 0x7f800000u) == 0x7f800000u && (u & 0x007fffffu) != 0u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

float f16_to_f32(uint16_t h) {
    const uint32_t s = (static_cast<uint32_t>(h) & 0x8000u) << 16;
    const uint32_t e = (static_cast<uint32_t>(h) >> 10) & 0x1fu;
    const uint32_t m = static_cast<uint32_t>(h) & 0x3ffu;
    uint32_t u = 0;
    if (e == 0) {
        if (m == 0) {
            u = s;
        } else {
            uint32_t mm = m;
            int32_t ee = -14;
            while ((mm & 0x400u) == 0u) {
                mm <<= 1;
                --ee;
            }
            u = s | (static_cast<uint32_t>(ee + 127) << 23) | ((mm & 0x3ffu) << 13);
        }
    } else if (e == 31) {
        u = s | 0x7f800000u | (m << 13);
    } else {
        u = s | ((e + 112u) << 23) | (m << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof f);
    return f;
}

uint16_t f32_to_f16_rne(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof u);
    const uint16_t sign = static_cast<uint16_t>((u >> 16) & 0x8000u);
    const uint32_t exp  = (u >> 23) & 0xffu;
    const uint32_t frac = u & 0x7fffffu;
    if (exp == 255u) {
        if (frac == 0u) {
            return static_cast<uint16_t>(sign | 0x7c00u);
        }
        return static_cast<uint16_t>(sign | 0x7e00u | static_cast<uint16_t>(frac >> 13));
    }
    const int32_t e = static_cast<int32_t>(exp) - 127;
    if (e > 15) {
        return static_cast<uint16_t>(sign | 0x7c00u);
    }
    if (e < -24) {
        return sign;
    }
    if (e < -14) {
        const uint32_t mant = 0x800000u | frac;
        const int32_t shift = -14 - e + 13;
        const uint32_t half = 1u << (shift - 1);
        const uint32_t rem  = mant & ((1u << shift) - 1u);
        uint32_t q = mant >> shift;
        if (rem > half || (rem == half && (q & 1u) != 0u)) {
            ++q;
        }
        return static_cast<uint16_t>(sign | q);
    }
    const uint32_t half = 0x1000u;
    const uint32_t rem  = frac & 0x1fffu;
    uint32_t q = frac >> 13;
    if (rem > half || (rem == half && (q & 1u) != 0u)) {
        ++q;
    }
    int32_t he = e + 15;
    if (q == 0x400u) {
        q = 0;
        ++he;
    }
    if (he >= 31) {
        return static_cast<uint16_t>(sign | 0x7c00u);
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(he) << 10) | q);
}

float e4m3_to_f32(uint8_t code) {
    const int32_t s = code >> 7;
    const int32_t e = (code >> 3) & 15;
    const int32_t m = code & 7;
    if (e == 15 && m == 7) {
        return std::numeric_limits<float>::quiet_NaN();
    }
    const float mag = e == 0 ? std::ldexp(static_cast<float>(m), -9) : std::ldexp(static_cast<float>(8 + m), e - 10);
    return s ? -mag : mag;
}

float e2m1_to_f32(uint8_t nibble) {
    const int32_t s = (nibble >> 3) & 1;
    const int32_t e = (nibble >> 1) & 3;
    const int32_t m = nibble & 1;
    const float mag = e == 0 ? 0.5f * static_cast<float>(m) : std::ldexp(static_cast<float>(2 + m), e - 2);
    return s ? -mag : mag;
}

float e8m0_to_f32(uint8_t code) {
    if (code == 255) {
        return std::numeric_limits<float>::quiet_NaN();
    }
    return std::ldexp(1.0f, static_cast<int32_t>(code) - 127);
}

uint8_t f32_to_e4m3_rne(float x) {
    if (std::isnan(x)) {
        return 0x7f;
    }
    const uint8_t sign = std::signbit(x) ? 0x80 : 0x00;
    const double a = std::fabs(static_cast<double>(x));
    if (a >= 448.0) {
        return static_cast<uint8_t>(sign | 0x7e);
    }
    if (a < 0.015625) {
        const int32_t q = static_cast<int32_t>(round_even(std::ldexp(a, 9)));
        return static_cast<uint8_t>(sign | q);
    }
    int32_t e2 = 0;
    (void) std::frexp(a, &e2);
    int32_t e = e2 - 1;
    int32_t q = static_cast<int32_t>(round_even((std::ldexp(a, -e) - 1.0) * 8.0));
    if (q == 8) {
        q = 0;
        ++e;
    }
    const int32_t code = ((e + 7) << 3) | q;
    return static_cast<uint8_t>(sign | (code > 0x7e ? 0x7e : code));
}

bool mxfp8_scale_to_e8m0(float scale_f32, uint8_t & e8m0_out) {
    uint32_t bits = 0;
    std::memcpy(&bits, &scale_f32, sizeof bits);
    if ((bits & 0x807fffffu) != 0u) {
        return false;
    }
    const uint32_t exp = (bits >> 23) & 0xffu;
    if (exp < 1u || exp > 254u) {
        return false;
    }
    e8m0_out = static_cast<uint8_t>(exp);
    return true;
}

bool quantize_mxfp8_cpu(const uint16_t * bf16_w, const float * qscale_f32, int64_t rows, int64_t cols,
                        uint8_t * out_fp8, uint8_t * out_e8m0, std::string & err) {
    if (!bf16_w || !qscale_f32 || !out_fp8 || !out_e8m0 || rows <= 0 || cols <= 0 || (cols % 32) != 0) {
        err = "quantize_mxfp8_cpu: invalid shape or null pointer";
        return false;
    }
    const int64_t sc_cols = cols / 32;
    for (int64_t r = 0; r < rows; ++r) {
        for (int64_t g = 0; g < sc_cols; ++g) {
            const float sf = qscale_f32[r * sc_cols + g];
            uint8_t e8 = 0;
            if (!mxfp8_scale_to_e8m0(sf, e8)) {
                err = "quantize_mxfp8_cpu: non-power-of-two or out-of-range scale at row " + std::to_string(r) +
                      " group " + std::to_string(g);
                return false;
            }
            out_e8m0[r * sc_cols + g] = e8;
            const float inv_s = 1.0f / sf;
            const int64_t base = r * cols + g * 32;
            for (int64_t j = 0; j < 32; ++j) {
                const float v = bf16_to_f32(bf16_w[base + j]) * inv_s;
                const float clamped = std::max(-448.0f, std::min(448.0f, v));
                out_fp8[base + j] = f32_to_e4m3_rne(clamped);
            }
        }
    }
    return true;
}

void dequantize_mxfp8_cpu(const uint8_t * fp8_w, const uint8_t * e8m0, int64_t rows, int64_t cols, float * out_f32) {
    const int64_t sc_cols = cols / 32;
    for (int64_t r = 0; r < rows; ++r) {
        for (int64_t g = 0; g < sc_cols; ++g) {
            const float sf = e8m0_to_f32(e8m0[r * sc_cols + g]);
            const int64_t base = r * cols + g * 32;
            for (int64_t j = 0; j < 32; ++j) {
                out_f32[base + j] = e4m3_to_f32(fp8_w[base + j]) * sf;
            }
        }
    }
}

void quantize_q8_0_row_cpu(const uint16_t * bf16_row, int64_t cols, uint8_t * out_blocks) {
    const int64_t nb = cols / 32;
    for (int64_t b = 0; b < nb; ++b) {
        float vals[32];
        float amax = 0.0f;
        for (int32_t j = 0; j < 32; ++j) {
            vals[j] = bf16_to_f32(bf16_row[b * 32 + j]);
            amax = std::max(amax, std::fabs(vals[j]));
        }
        const float d = amax / 127.0f;
        const uint16_t dh = f32_to_f16_rne(d);
        const float d_eff = f16_to_f32(dh);
        const float id = d_eff > 0.0f ? (1.0f / d_eff) : 0.0f;
        uint8_t * dst = out_blocks + b * 34;
        std::memcpy(dst, &dh, 2);
        for (int32_t j = 0; j < 32; ++j) {
            const int32_t q = std::max(-127, std::min(127, nearest_int(vals[j] * id)));
            dst[2 + j] = static_cast<uint8_t>(static_cast<int8_t>(q));
        }
    }
}

void dequantize_q8_0_row_cpu(const uint8_t * blocks, int64_t cols, float * out_f32) {
    const int64_t nb = cols / 32;
    for (int64_t b = 0; b < nb; ++b) {
        const uint8_t * src = blocks + b * 34;
        uint16_t dh = 0;
        std::memcpy(&dh, src, 2);
        const float d = f16_to_f32(dh);
        for (int32_t j = 0; j < 32; ++j) {
            out_f32[b * 32 + j] = static_cast<float>(static_cast<int8_t>(src[2 + j])) * d;
        }
    }
}

void quantize_q6_k_row_cpu(const uint16_t * bf16_row, int64_t cols, uint8_t * out_blocks) {
    // Standard ggml Q6_K superblock (256 values -> 210 bytes: ql[128], qh[64], scales[16], fp16 d)
    const int64_t nb = cols / 256;
    for (int64_t b = 0; b < nb; ++b) {
        float x[256];
        for (int32_t i = 0; i < 256; ++i) {
            x[i] = bf16_to_f32(bf16_row[b * 256 + i]);
        }
        float sub_scales[16];
        float max_abs_scale = 0.0f;
        for (int32_t sb = 0; sb < 16; ++sb) {
            float amax = 0.0f;
            float signed_max = 0.0f;
            for (int32_t j = 0; j < 16; ++j) {
                const float v = x[sb * 16 + j];
                if (std::fabs(v) > amax) {
                    amax = std::fabs(v);
                    signed_max = v;
                }
            }
            sub_scales[sb] = (amax > 0.0f) ? (-signed_max / 32.0f) : 0.0f;
            max_abs_scale = std::max(max_abs_scale, std::fabs(sub_scales[sb]));
        }
        const float d = max_abs_scale / 127.0f;
        const uint16_t dh = f32_to_f16_rne(d);
        const float d_eff = f16_to_f32(dh);
        const float inv_d = d_eff > 0.0f ? (1.0f / d_eff) : 0.0f;

        uint8_t * dst = out_blocks + b * 210;
        uint8_t * ql = dst;
        uint8_t * qh = dst + 128;
        auto *    sc = reinterpret_cast<int8_t *>(dst + 192);
        std::memset(dst, 0, 210);
        std::memcpy(dst + 208, &dh, 2);

        uint8_t L[256];
        for (int32_t sb = 0; sb < 16; ++sb) {
            const int32_t isc = std::max(-128, std::min(127, nearest_int(sub_scales[sb] * inv_d)));
            sc[sb] = static_cast<int8_t>(isc);
            const float eff = d_eff * static_cast<float>(isc);
            const float inv_eff = (eff != 0.0f) ? (1.0f / eff) : 0.0f;
            for (int32_t j = 0; j < 16; ++j) {
                const int32_t q = std::max(-32, std::min(31, nearest_int(x[sb * 16 + j] * inv_eff)));
                L[sb * 16 + j] = static_cast<uint8_t>(q + 32);
            }
        }
        for (int32_t n = 0; n < 256; n += 128) {
            const uint8_t * Ln = L + n;
            uint8_t * qln = ql + (n / 2);
            uint8_t * qhn = qh + (n / 4);
            for (int32_t l = 0; l < 32; ++l) {
                qln[l]      = static_cast<uint8_t>((Ln[l] & 0x0fu) | ((Ln[l + 64] & 0x0fu) << 4));
                qln[l + 32] = static_cast<uint8_t>((Ln[l + 32] & 0x0fu) | ((Ln[l + 96] & 0x0fu) << 4));
                qhn[l]      = static_cast<uint8_t>(((Ln[l] >> 4) & 3u) | (((Ln[l + 32] >> 4) & 3u) << 2) |
                                                   (((Ln[l + 64] >> 4) & 3u) << 4) | (((Ln[l + 96] >> 4) & 3u) << 6));
            }
        }
    }
}

void dequantize_q6_k_row_cpu(const uint8_t * blocks, int64_t cols, float * out_f32) {
    const int64_t nb = cols / 256;
    for (int64_t b = 0; b < nb; ++b) {
        const uint8_t * src = blocks + b * 210;
        const uint8_t * ql = src;
        const uint8_t * qh = src + 128;
        const auto *    sc = reinterpret_cast<const int8_t *>(src + 192);
        uint16_t dh = 0;
        std::memcpy(&dh, src + 208, 2);
        const float d = f16_to_f32(dh);
        float * y = out_f32 + b * 256;
        for (int32_t n = 0; n < 256; n += 128) {
            const uint8_t * qln = ql + (n / 2);
            const uint8_t * qhn = qh + (n / 4);
            const int8_t *  scn = sc + (n / 16);
            float * yn = y + n;
            for (int32_t l = 0; l < 32; ++l) {
                const int32_t is = l / 16;
                const int32_t q1 = static_cast<int32_t>((qln[l] & 0x0fu) | (((qhn[l] >> 0) & 3u) << 4)) - 32;
                const int32_t q2 = static_cast<int32_t>((qln[l + 32] & 0x0fu) | (((qhn[l] >> 2) & 3u) << 4)) - 32;
                const int32_t q3 = static_cast<int32_t>((qln[l] >> 4) | (((qhn[l] >> 4) & 3u) << 4)) - 32;
                const int32_t q4 = static_cast<int32_t>((qln[l + 32] >> 4) | (((qhn[l] >> 6) & 3u) << 4)) - 32;
                yn[l + 0]  = d * static_cast<float>(scn[is + 0]) * static_cast<float>(q1);
                yn[l + 32] = d * static_cast<float>(scn[is + 2]) * static_cast<float>(q2);
                yn[l + 64] = d * static_cast<float>(scn[is + 4]) * static_cast<float>(q3);
                yn[l + 96] = d * static_cast<float>(scn[is + 6]) * static_cast<float>(q4);
            }
        }
    }
}

void dequantize_mxfp4_row_cpu(const uint8_t * packed_row, const uint8_t * scale_row, int64_t cols, float * out_f32) {
    for (int64_t c = 0; c < cols; ++c) {
        const uint8_t byte = packed_row[c / 2];
        const uint8_t nib  = (c % 2 == 0) ? (byte & 0x0fu) : (byte >> 4);
        out_f32[c] = e2m1_to_f32(nib) * e8m0_to_f32(scale_row[c / 32]);
    }
}

void pack_mxfp4_bundled_cpu(const uint8_t * src_data, const uint8_t * src_scale,
                            int32_t rows, int32_t cols,
                            int32_t src_data_stride, int32_t src_scale_stride,
                            uint8_t * dst_bundled,
                            uint8_t * dst_row_emax) {
    const int32_t n_rt = rows / 32;
    const int32_t n_kt = cols / 32;
    if (dst_row_emax != nullptr) {
        std::memset(dst_row_emax, 0, static_cast<size_t>(rows));
    }
    for (int32_t rt = 0; rt < n_rt; ++rt) {
        for (int32_t kt = 0; kt < n_kt; ++kt) {
            uint8_t * tile = dst_bundled + (static_cast<size_t>(rt) * n_kt + kt) * 544ULL;
            uint8_t * td   = tile;
            uint8_t * ts   = tile + 512;
            for (int32_t r = 0; r < 32; ++r) {
                const int32_t gr = rt * 32 + r;
                std::memcpy(td + r * 16,
                            src_data + static_cast<size_t>(gr) * src_data_stride + static_cast<size_t>(kt) * 16,
                            16);
                const uint8_t eg = src_scale[static_cast<size_t>(gr) * src_scale_stride + kt];
                ts[r]            = eg;
                if (dst_row_emax != nullptr && eg > dst_row_emax[gr]) {
                    dst_row_emax[gr] = eg;
                }
            }
        }
    }
}

void dequantize_mxfp4_bundled_cpu(const uint8_t * bundled, int32_t rows, int32_t cols, float * out_f32) {
    const int32_t n_rt = rows / 32;
    const int32_t n_kt = cols / 32;
    for (int32_t rt = 0; rt < n_rt; ++rt) {
        for (int32_t kt = 0; kt < n_kt; ++kt) {
            const uint8_t * tile = bundled + (static_cast<size_t>(rt) * n_kt + kt) * 544ULL;
            const uint8_t * td   = tile;
            const uint8_t * ts   = tile + 512;
            for (int32_t r = 0; r < 32; ++r) {
                const float sf = e8m0_to_f32(ts[r]);
                float * dst = out_f32 + static_cast<size_t>(rt * 32 + r) * cols + static_cast<size_t>(kt) * 32;
                const uint8_t * pr = td + r * 16;
                for (int32_t c = 0; c < 32; ++c) {
                    const uint8_t byte = pr[c >> 1];
                    const uint8_t nib  = (c & 1) ? (byte >> 4) : (byte & 0x0fu);
                    dst[c] = e2m1_to_f32(nib) * sf;
                }
            }
        }
    }
}

} // namespace fn::mnfl
