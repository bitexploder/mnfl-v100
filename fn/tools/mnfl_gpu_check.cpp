// MNFL GPU kernel parity check (pure C++17, zero CUDA headers).
// Verifies:
// 1. tp_p2p dual-channel isolated all-reduce & swap on GPUs (dev0, dev1) per .
// 2. GPU vs CPU exact bitwise parity for MXFP8, Q8_0, Q6_K, and BF16->F32 kernels.

#include "fn/fnfl.h"
#include "fn/mnfl/config.h"
#include "fn/mnfl/kernels/sparse_mqa.h"
#include "fn/mnfl/kernels/wide_residual.h"
#include "fn/mnfl/loader/quant_gpu.h"
#include "fn/mnfl/quant_ref.h"
#include "fn/xchg/tp_p2p.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace fn::mnfl;

namespace {

bool fail(const std::string & msg) {
    std::fprintf(stderr, "FAIL: %s\n", msg.c_str());
    return false;
}

uint32_t lcg(uint32_t & s) {
    s = s * 1664525u + 1013904223u;
    return s;
}

float rand_f(uint32_t & s, float scale) {
    const float u = static_cast<float>(lcg(s) >> 8) * (1.0f / 16777216.0f);
    return (u * 2.0f - 1.0f) * scale;
}

bool check_tp_p2p(int32_t dev0, int32_t dev1) {
    std::string err;
    fn::xchg::mnfl::tp_p2p tp;
    constexpr int32_t kN = 3072 * 4; // 4 tokens x dim=3072
    const size_t bytes = static_cast<size_t>(kN) * sizeof(float);

    void * s0[2] = {nullptr, nullptr};
    void * s1[2] = {nullptr, nullptr};
    void * d0_ch0 = nullptr;
    void * d1_ch0 = nullptr;
    void * d0_ch1 = nullptr;
    void * d1_ch1 = nullptr;

    auto cleanup = [&]() {
        tp.release();
        gpu_free(dev0, d0_ch0);
        gpu_free(dev1, d1_ch0);
        gpu_free(dev0, d0_ch1);
        gpu_free(dev1, d1_ch1);
        gpu_stream_destroy(dev0, s0[0]);
        gpu_stream_destroy(dev1, s1[0]);
        gpu_stream_destroy(dev0, s0[1]);
        gpu_stream_destroy(dev1, s1[1]);
    };

    if (!gpu_stream_create(dev0, &s0[0], err) || !gpu_stream_create(dev1, &s1[0], err) ||
        !gpu_stream_create(dev0, &s0[1], err) || !gpu_stream_create(dev1, &s1[1], err) ||
        !tp.init(dev0, dev1, 2, s0, s1, static_cast<int64_t>(bytes), err) ||
        !gpu_malloc(dev0, bytes, &d0_ch0, err) || !gpu_malloc(dev1, bytes, &d1_ch0, err) ||
        !gpu_malloc(dev0, bytes, &d0_ch1, err) || !gpu_malloc(dev1, bytes, &d1_ch1, err)) {
        cleanup();
        return fail("tp_p2p init/alloc: " + err);
    }

    uint32_t rng = 0x12345678u;
    std::vector<float> a0(kN), b0(kN), a1(kN), b1(kN);
    for (int32_t i = 0; i < kN; ++i) {
        a0[static_cast<size_t>(i)] = rand_f(rng, 2.0f);
        b0[static_cast<size_t>(i)] = rand_f(rng, 2.0f);
        a1[static_cast<size_t>(i)] = rand_f(rng, 3.0f);
        b1[static_cast<size_t>(i)] = rand_f(rng, 3.0f);
    }

    if (!gpu_h2d_async(dev0, d0_ch0, a0.data(), bytes, s0[0], err) ||
        !gpu_h2d_async(dev1, d1_ch0, b0.data(), bytes, s1[0], err) ||
        !gpu_h2d_async(dev0, d0_ch1, a1.data(), bytes, s0[1], err) ||
        !gpu_h2d_async(dev1, d1_ch1, b1.data(), bytes, s1[1], err)) {
        cleanup();
        return fail("tp_p2p h2d: " + err);
    }

    // Launch both isolated channels concurrently (channel 0 = mixer, channel 1 = shortcut MoE).
    if (!tp.all_reduce_f32(0, static_cast<float *>(d0_ch0), static_cast<float *>(d1_ch0), kN, err) ||
        !tp.all_reduce_f32(1, static_cast<float *>(d0_ch1), static_cast<float *>(d1_ch1), kN, err)) {
        cleanup();
        return fail("tp_p2p all_reduce_f32: " + err);
    }

    std::vector<float> o0_c0(kN), o1_c0(kN), o0_c1(kN), o1_c1(kN);
    if (!gpu_d2h_async(dev0, o0_c0.data(), d0_ch0, bytes, s0[0], err) ||
        !gpu_d2h_async(dev1, o1_c0.data(), d1_ch0, bytes, s1[0], err) ||
        !gpu_d2h_async(dev0, o0_c1.data(), d0_ch1, bytes, s0[1], err) ||
        !gpu_d2h_async(dev1, o1_c1.data(), d1_ch1, bytes, s1[1], err) ||
        !gpu_stream_sync(dev0, s0[0], err) || !gpu_stream_sync(dev1, s1[0], err) ||
        !gpu_stream_sync(dev0, s0[1], err) || !gpu_stream_sync(dev1, s1[1], err)) {
        cleanup();
        return fail("tp_p2p d2h/sync: " + err);
    }

    for (int32_t i = 0; i < kN; ++i) {
        const float exp0 = a0[static_cast<size_t>(i)] + b0[static_cast<size_t>(i)];
        const float exp1 = a1[static_cast<size_t>(i)] + b1[static_cast<size_t>(i)];
        if (std::fabs(o0_c0[static_cast<size_t>(i)] - exp0) > 1e-6f ||
            std::fabs(o1_c0[static_cast<size_t>(i)] - exp0) > 1e-6f ||
            std::fabs(o0_c1[static_cast<size_t>(i)] - exp1) > 1e-6f ||
            std::fabs(o1_c1[static_cast<size_t>(i)] - exp1) > 1e-6f) {
            cleanup();
            return fail("tp_p2p dual-channel mismatch at idx " + std::to_string(i));
        }
    }

    const bool peer = tp.peer_access();
    cleanup();
    std::printf("PASS tp_p2p: 2-channel isolated all_reduce_f32 (dev%d <-> dev%d, %d floats x2, peer=%d, 0 aliasing)\n",
                dev0, dev1, kN, peer ? 1 : 0);
    return true;
}

bool check_quant_kernels(int32_t dev) {
    std::string err;
    constexpr int64_t rows = 64;
    constexpr int64_t cols = 1024; // multiple of 256 and 32
    constexpr int64_t sc_cols = cols / 32;

    uint32_t rng = 0x9e3779b9u;
    std::vector<uint16_t> h_bf16(static_cast<size_t>(rows * cols));
    std::vector<float>    h_qsc(static_cast<size_t>(rows * sc_cols));
    for (int64_t i = 0; i < rows * cols; ++i) {
        h_bf16[static_cast<size_t>(i)] = f32_to_bf16_rne(rand_f(rng, 4.0f));
    }
    for (int64_t i = 0; i < rows * sc_cols; ++i) {
        const int32_t exp = -8 + static_cast<int32_t>(lcg(rng) % 10);
        h_qsc[static_cast<size_t>(i)] = std::ldexp(1.0f, exp);
    }

    // CPU references
    std::vector<uint8_t> cpu_fp8(static_cast<size_t>(rows * cols));
    std::vector<uint8_t> cpu_e8(static_cast<size_t>(rows * sc_cols));
    if (!quantize_mxfp8_cpu(h_bf16.data(), h_qsc.data(), rows, cols, cpu_fp8.data(), cpu_e8.data(), err)) {
        return fail("quant_gpu cpu mxfp8: " + err);
    }
    std::vector<uint8_t> cpu_q8(static_cast<size_t>(rows * (cols / 32) * 34));
    std::vector<uint8_t> cpu_q6(static_cast<size_t>(rows * (cols / 256) * 210));
    for (int64_t r = 0; r < rows; ++r) {
        quantize_q8_0_row_cpu(h_bf16.data() + r * cols, cols, cpu_q8.data() + r * (cols / 32) * 34);
        quantize_q6_k_row_cpu(h_bf16.data() + r * cols, cols, cpu_q6.data() + r * (cols / 256) * 210);
    }

    void * d_bf16 = nullptr, * d_qsc = nullptr, * d_fp8 = nullptr, * d_e8 = nullptr;
    void * d_q8 = nullptr, * d_q8_sc = nullptr, * d_q6 = nullptr, * d_f32 = nullptr, * d_f16 = nullptr, * d_bad = nullptr;
    auto cleanup = [&]() {
        gpu_free(dev, d_bf16); gpu_free(dev, d_qsc); gpu_free(dev, d_fp8); gpu_free(dev, d_e8);
        gpu_free(dev, d_q8);   gpu_free(dev, d_q8_sc); gpu_free(dev, d_q6);  gpu_free(dev, d_f32); gpu_free(dev, d_f16);
        gpu_free(dev, d_bad);
    };

    const size_t q8_data_b  = static_cast<size_t>(rows * cols);
    const size_t q8_scale_n = static_cast<size_t>(rows * (cols / 32));

    if (!gpu_malloc(dev, h_bf16.size() * 2, &d_bf16, err) ||
        !gpu_malloc(dev, h_qsc.size() * 4, &d_qsc, err) ||
        !gpu_malloc(dev, cpu_fp8.size(), &d_fp8, err) ||
        !gpu_malloc(dev, cpu_e8.size(), &d_e8, err) ||
        !gpu_malloc(dev, q8_data_b, &d_q8, err) ||
        !gpu_malloc(dev, q8_scale_n * 2, &d_q8_sc, err) ||
        !gpu_malloc(dev, cpu_q6.size(), &d_q6, err) ||
        !gpu_malloc(dev, h_bf16.size() * 4, &d_f32, err) ||
        !gpu_malloc(dev, h_bf16.size() * 2, &d_f16, err) ||
        !gpu_malloc(dev, sizeof(int32_t), &d_bad, err)) {
        cleanup();
        return fail("quant_gpu alloc: " + err);
    }

    if (!gpu_h2d_async(dev, d_bf16, h_bf16.data(), h_bf16.size() * 2, nullptr, err) ||
        !gpu_h2d_async(dev, d_qsc, h_qsc.data(), h_qsc.size() * 4, nullptr, err) ||
        !gpu_memset_async(dev, d_bad, 0, sizeof(int32_t), nullptr, err) ||
        !gpu_quantize_mxfp8(dev, static_cast<uint16_t *>(d_bf16), static_cast<float *>(d_qsc),
                            rows, cols, static_cast<uint8_t *>(d_fp8), static_cast<uint8_t *>(d_e8),
                            static_cast<int32_t *>(d_bad), nullptr, err) ||
        !gpu_quantize_q8_0(dev, static_cast<uint16_t *>(d_bf16), rows, cols,
                           static_cast<uint8_t *>(d_q8), static_cast<uint16_t *>(d_q8_sc), nullptr, err) ||
        !gpu_quantize_q6_k(dev, static_cast<uint16_t *>(d_bf16), rows, cols, static_cast<uint8_t *>(d_q6), nullptr, err) ||
        !gpu_bf16_to_f32(dev, static_cast<uint16_t *>(d_bf16), static_cast<float *>(d_f32), rows * cols, nullptr, err) ||
        !gpu_bf16_to_f16(dev, static_cast<uint16_t *>(d_bf16), static_cast<uint16_t *>(d_f16), rows * cols,
                         static_cast<int32_t *>(d_bad), nullptr, err)) {
        cleanup();
        return fail("quant_gpu launch: " + err);
    }

    std::vector<uint8_t>  gpu_fp8(cpu_fp8.size()), gpu_e8(cpu_e8.size());
    std::vector<uint8_t>  gpu_q8_data(q8_data_b);
    std::vector<uint16_t> gpu_q8_sc(q8_scale_n);
    std::vector<uint8_t>  gpu_q6(cpu_q6.size());
    std::vector<float>    gpu_f32(static_cast<size_t>(rows * cols));
    std::vector<uint16_t> gpu_f16(static_cast<size_t>(rows * cols));
    int32_t bad = -1;

    if (!gpu_d2h_async(dev, gpu_fp8.data(), d_fp8, gpu_fp8.size(), nullptr, err) ||
        !gpu_d2h_async(dev, gpu_e8.data(), d_e8, gpu_e8.size(), nullptr, err) ||
        !gpu_d2h_async(dev, gpu_q8_data.data(), d_q8, gpu_q8_data.size(), nullptr, err) ||
        !gpu_d2h_async(dev, gpu_q8_sc.data(), d_q8_sc, gpu_q8_sc.size() * 2, nullptr, err) ||
        !gpu_d2h_async(dev, gpu_q6.data(), d_q6, gpu_q6.size(), nullptr, err) ||
        !gpu_d2h_async(dev, gpu_f32.data(), d_f32, gpu_f32.size() * 4, nullptr, err) ||
        !gpu_d2h_async(dev, gpu_f16.data(), d_f16, gpu_f16.size() * 2, nullptr, err) ||
        !gpu_d2h_async(dev, &bad, d_bad, sizeof(int32_t), nullptr, err) ||
        !gpu_device_sync(dev, err)) {
        cleanup();
        return fail("quant_gpu d2h: " + err);
    }

    cleanup();

    if (bad != 0) return fail("quant_gpu: bad_scale/overflow=" + std::to_string(bad));
    const int64_t n_g = cols / 32;
    for (int64_t r = 0; r < rows; ++r) {
        const int64_t rt    = r >> 5;
        const int64_t r_loc = r & 31;
        for (int64_t g = 0; g < n_g; ++g) {
            const int64_t tidx = rt * n_g + g;
            const int64_t b    = r * n_g + g;
            if (gpu_e8[static_cast<size_t>(tidx * 32 + r_loc)] != cpu_e8[static_cast<size_t>(b)]) {
                return fail("quant_gpu: tiled MXFP8 scale mismatch vs CPU");
            }
            const uint8_t * cblk = cpu_q8.data() + static_cast<size_t>(b) * 34;
            uint16_t csc = 0;
            std::memcpy(&csc, cblk, 2);
            if (gpu_q8_sc[static_cast<size_t>(tidx * 32 + r_loc)] != csc) {
                return fail("quant_gpu: tiled Q8_0 scale mismatch vs CPU at block " + std::to_string(b));
            }
            for (int64_t c = 0; c < 32; ++c) {
                const size_t off = static_cast<size_t>(tidx * 1024 + (c >> 4) * 512 + r_loc * 16 + (c & 15));
                if (gpu_fp8[off] != cpu_fp8[static_cast<size_t>(b * 32 + c)]) {
                    return fail("quant_gpu: tiled MXFP8 data mismatch vs CPU");
                }
                if (gpu_q8_data[off] != cblk[2 + c]) {
                    return fail("quant_gpu: tiled Q8_0 data mismatch vs CPU at block " + std::to_string(b));
                }
            }
        }
    }
    if (gpu_q6 != cpu_q6) return fail("quant_gpu: Q6_K bitwise mismatch vs CPU");
    for (int64_t i = 0; i < rows * cols; ++i) {
        const float f = bf16_to_f32(h_bf16[static_cast<size_t>(i)]);
        if (gpu_f32[static_cast<size_t>(i)] != f) {
            return fail("quant_gpu: BF16->F32 mismatch");
        }
        if (gpu_f16[static_cast<size_t>(i)] != f32_to_f16_rne(f)) {
            return fail("quant_gpu: BF16->F16 mismatch");
        }
    }

    std::printf("PASS quant_gpu (dev%d): bitwise GPU==CPU on MXFP8, Q8_0, Q6_K, BF16->F32, BF16->F16 (%lldx%lld)\n",
                dev, static_cast<long long>(rows), static_cast<long long>(cols));
    return true;
}

bool check_p2p_wide_residual(int32_t dev0, int32_t dev1) {
    std::string err;
    void * s[2] = {nullptr, nullptr};
    const int32_t devs[2] = {dev0, dev1};
    for (int c = 0; c < 2; ++c) {
        if (!gpu_stream_create(devs[c], &s[c], err)) return fail("p2p_wr stream: " + err);
    }
    fn::xchg::mnfl::tp_p2p tp;
    if (!tp.init(dev0, dev1, 1, &s[0], &s[1], 1 << 20, err)) {
        for (int c = 0; c < 2; ++c) gpu_stream_destroy(devs[c], s[c]);
        return fail("p2p_wr tp init: " + err);
    }

    constexpr int32_t T = 4;
    constexpr int32_t N = T * dim;
    constexpr int32_t W = T * wide_dim;
    void * d_st_a[2]{}, * d_st_b[2]{}, * d_upd_a[2]{}, * d_upd_b[2]{};
    void * d_out1_a[2]{}, * d_out1_b[2]{}, * d_out2_a[2]{}, * d_out2_b[2]{};
    void * d_lat[2]{}, * d_w[2]{}, * d_r[2]{}, * d_rd1[2]{}, * d_rd2[2]{}, * d_nw[2]{};

    auto cleanup = [&]() {
        for (int c = 0; c < 2; ++c) {
            gpu_free(devs[c], d_st_a[c]); gpu_free(devs[c], d_st_b[c]);
            gpu_free(devs[c], d_upd_a[c]); gpu_free(devs[c], d_upd_b[c]);
            gpu_free(devs[c], d_out1_a[c]); gpu_free(devs[c], d_out1_b[c]);
            gpu_free(devs[c], d_out2_a[c]); gpu_free(devs[c], d_out2_b[c]);
            gpu_free(devs[c], d_lat[c]); gpu_free(devs[c], d_w[c]);
            gpu_free(devs[c], d_r[c]); gpu_free(devs[c], d_rd1[c]);
            gpu_free(devs[c], d_rd2[c]); gpu_free(devs[c], d_nw[c]);
        }
        tp.release();
        for (int c = 0; c < 2; ++c) gpu_stream_destroy(devs[c], s[c]);
    };

    for (int c = 0; c < 2; ++c) {
        if (!gpu_malloc(devs[c], W * 4, &d_st_a[c], err) || !gpu_malloc(devs[c], W * 4, &d_st_b[c], err) ||
            !gpu_malloc(devs[c], N * 4, &d_upd_a[c], err) || !gpu_malloc(devs[c], N * 4, &d_upd_b[c], err) ||
            !gpu_malloc(devs[c], N * 4, &d_out1_a[c], err) || !gpu_malloc(devs[c], N * 4, &d_out1_b[c], err) ||
            !gpu_malloc(devs[c], N * 4, &d_out2_a[c], err) || !gpu_malloc(devs[c], N * 4, &d_out2_b[c], err) ||
            !gpu_malloc(devs[c], T * 768 * 4, &d_lat[c], err) ||
            !gpu_malloc(devs[c], 3 * 4, &d_w[c], err) || !gpu_malloc(devs[c], 3 * 4, &d_r[c], err) ||
            !gpu_malloc(devs[c], 3 * 4, &d_rd1[c], err) || !gpu_malloc(devs[c], 3 * 4, &d_rd2[c], err) ||
            !gpu_malloc(devs[c], dim * 4, &d_nw[c], err)) {
            cleanup();
            return fail("p2p_wr alloc: " + err);
        }
    }

    std::vector<float> h_st(W), h_u0(N), h_u1(N), h_nw(dim, 1.0f), h_lat(T * 768, 0.25f);
    float h_w[3] = {0.1f, -0.2f, 0.3f};
    float h_r[3] = {0.5f, 0.6f, 0.7f};
    float h_rd1[3] = {0.2f, 0.4f, -0.1f};
    float h_rd2[3] = {-0.3f, 0.1f, 0.5f};
    uint32_t seed = 0x12345678u;
    for (int i = 0; i < W; ++i) h_st[i] = rand_f(seed, 0.5f);
    for (int i = 0; i < N; ++i) { h_u0[i] = rand_f(seed, 0.5f); h_u1[i] = rand_f(seed, 0.5f); }
    for (int i = 0; i < dim; ++i) h_nw[i] = 0.8f + 0.2f * rand_f(seed, 1.0f);

    for (int c = 0; c < 2; ++c) {
        const auto & hu = (c == 0) ? h_u0 : h_u1;
        if (!gpu_h2d_async(devs[c], d_st_a[c], h_st.data(), W * 4, s[c], err) ||
            !gpu_h2d_async(devs[c], d_st_b[c], h_st.data(), W * 4, s[c], err) ||
            !gpu_h2d_async(devs[c], d_upd_a[c], hu.data(), N * 4, s[c], err) ||
            !gpu_h2d_async(devs[c], d_upd_b[c], hu.data(), N * 4, s[c], err) ||
            !gpu_h2d_async(devs[c], d_lat[c], h_lat.data(), T * 768 * 4, s[c], err) ||
            !gpu_h2d_async(devs[c], d_w[c], h_w, 12, s[c], err) ||
            !gpu_h2d_async(devs[c], d_r[c], h_r, 12, s[c], err) ||
            !gpu_h2d_async(devs[c], d_rd1[c], h_rd1, 12, s[c], err) ||
            !gpu_h2d_async(devs[c], d_rd2[c], h_rd2, 12, s[c], err) ||
            !gpu_h2d_async(devs[c], d_nw[c], h_nw.data(), dim * 4, s[c], err)) {
            cleanup();
            return fail("p2p_wr h2d: " + err);
        }
    }

    // Run 72 chained iterations (interleaved with 4*768 latent AR every other iter!) comparing fused vs separate.
    for (int iter = 0; iter < 72; ++iter) {
        // Path A: fused P2P + WR
        wide_step_params wpa[2]{};
        for (int c = 0; c < 2; ++c) {
            wpa[c].n_tokens        = T;
            wpa[c].s_dtype         = stream_dtype::f32;
            wpa[c].streams_in      = d_st_a[c];
            wpa[c].streams_out     = d_st_a[c];
            wpa[c].update          = static_cast<const float *>(d_upd_a[c]);
            wpa[c].write_logit     = static_cast<const float *>(d_w[c]);
            wpa[c].retention_logit = static_cast<const float *>(d_r[c]);
            wpa[c].read1_logit     = static_cast<const float *>(d_rd1[c]);
            wpa[c].norm1_weight    = static_cast<const float *>(d_nw[c]);
            wpa[c].out1            = static_cast<float *>(d_out1_a[c]);
            wpa[c].read2_logit     = static_cast<const float *>(d_rd2[c]);
            wpa[c].norm2_weight    = static_cast<const float *>(d_nw[c]);
            wpa[c].out2            = static_cast<float *>(d_out2_a[c]);
        }
        if (!run_tp2_wide_residual_p2p_step(devs, wpa, s, tp, 0, err)) {
            cleanup();
            return fail("p2p_wr fused iter=" + std::to_string(iter) + ": " + err);
        }
        if ((iter & 1) == 0) {
            if (!tp.all_reduce_f32(0, static_cast<float *>(d_lat[0]), static_cast<float *>(d_lat[1]), T * 768, err)) {
                cleanup();
                return fail("p2p_wr lat ar: " + err);
            }
        }
        // Path B: reference separate AR (on fresh copy of h_u0/h_u1!) + wide_residual_step
        for (int c = 0; c < 2; ++c) {
            const auto & hu = (c == 0) ? h_u0 : h_u1;
            if (!gpu_h2d_async(devs[c], d_upd_b[c], hu.data(), N * 4, s[c], err)) {
                cleanup();
                return fail("p2p_wr h2d b: " + err);
            }
        }
        if (!tp.all_reduce_f32(0, static_cast<float *>(d_upd_b[0]), static_cast<float *>(d_upd_b[1]), N, err)) {
            cleanup();
            return fail("p2p_wr ref ar: " + err);
        }
        for (int c = 0; c < 2; ++c) {
            wide_step_params wpb{};
            wpb.n_tokens        = T;
            wpb.s_dtype         = stream_dtype::f32;
            wpb.streams_in      = d_st_b[c];
            wpb.streams_out     = d_st_b[c];
            wpb.update          = static_cast<const float *>(d_upd_b[c]);
            wpb.write_logit     = static_cast<const float *>(d_w[c]);
            wpb.retention_logit = static_cast<const float *>(d_r[c]);
            wpb.read1_logit     = static_cast<const float *>(d_rd1[c]);
            wpb.norm1_weight    = static_cast<const float *>(d_nw[c]);
            wpb.out1            = static_cast<float *>(d_out1_b[c]);
            wpb.read2_logit     = static_cast<const float *>(d_rd2[c]);
            wpb.norm2_weight    = static_cast<const float *>(d_nw[c]);
            wpb.out2            = static_cast<float *>(d_out2_b[c]);
            if (!launch_wide_residual_step(devs[c], wpb, s[c], err)) {
                cleanup();
                return fail("p2p_wr ref wr: " + err);
            }
        }
    }

    std::vector<float> o1a(N), o1b(N), o1a1(N), sta(W), stb(W);
    for (int c = 0; c < 2; ++c) {
        if (!gpu_stream_sync(devs[c], s[c], err)) { cleanup(); return fail("sync: " + err); }
    }
    if (!gpu_d2h_async(dev0, o1a.data(), d_out1_a[0], N * 4, s[0], err) ||
        !gpu_d2h_async(dev0, o1b.data(), d_out1_b[0], N * 4, s[0], err) ||
        !gpu_d2h_async(dev1, o1a1.data(), d_out1_a[1], N * 4, s[1], err) ||
        !gpu_d2h_async(dev0, sta.data(), d_st_a[0], W * 4, s[0], err) ||
        !gpu_d2h_async(dev0, stb.data(), d_st_b[0], W * 4, s[0], err) ||
        !gpu_stream_sync(dev0, s[0], err) || !gpu_stream_sync(dev1, s[1], err)) {
        cleanup();
        return fail("d2h: " + err);
    }
    float max_diff = 0.0f, max_card = 0.0f;
    int bad_idx = -1;
    for (int i = 0; i < N; ++i) {
        const float d = std::fabs(o1a[i] - o1b[i]);
        if (d > max_diff) { max_diff = d; bad_idx = i; }
        const float dc = std::fabs(o1a[i] - o1a1[i]);
        if (dc > max_card) max_card = dc;
    }
    cleanup();
    if (max_diff > 1e-4f || max_card > 1e-4f) {
        return fail("p2p_wr T=4 72-iter mismatch! max_diff=" + std::to_string(max_diff) +
                    " max_card=" + std::to_string(max_card) + " at idx=" + std::to_string(bad_idx) +
                    " (got=" + std::to_string(o1a[bad_idx]) + " exp=" + std::to_string(o1b[bad_idx]) + ")");
    }
    std::printf("PASS p2p_wr (dev%d<->dev%d): 72-iter T=4 fused P2P+WR == separate AR+WR (max_diff=%.2e max_card=%.2e)\n",
                dev0, dev1, max_diff, max_card);
    return true;
}

bool check_tc32_indexer(int32_t dev) {
    std::string err;
    constexpr int32_t max_len = 26100;
    constexpr int32_t max_nt  = 32;
    kernels::sparse_mqa_cache     cache;
    kernels::sparse_mqa_workspace ws;
    void * stream = nullptr;
    auto cleanup = [&]() {
        ws.release();
        cache.release();
        gpu_stream_destroy(dev, stream);
    };
    if (!gpu_stream_create(dev, &stream, err) ||
        !cache.init(dev, 1, max_len, /*use_fp8_kv=*/true, err) ||
        !ws.init(dev, max_nt, max_len, err)) {
        cleanup();
        return fail("tc32 init: " + err);
    }

    // Populate deterministic FP8 idx_cache [max_len, 132] + idx_q_fp8 [32, 512] + signed idx_w_eff [32, 4]
    // with realistic DeepSeek/MNFL indexer scale magnitudes (ksc ~ 2^-10..2^-4, w_eff ~ [-0.15, 0.15]).
    uint32_t rng = 0x2468ace1u;
    auto rand_e4m3 = [&]() -> uint8_t {
        // Sample normal E4M3FN bytes with realistic exponent distribution (values ~ [-8, +8])
        const float v = rand_f(rng, 4.0f);
        return f32_to_e4m3_rne(v);
    };
    std::vector<uint8_t> h_kcache(static_cast<size_t>(max_len) * fp8_idx_row_bytes);
    for (int32_t s = 0; s < max_len; ++s) {
        uint8_t * row = h_kcache.data() + static_cast<size_t>(s) * fp8_idx_row_bytes;
        for (int32_t d = 0; d < index_head_dim; ++d) row[d] = rand_e4m3();
        const float ksc = std::ldexp(1.0f, -10 + static_cast<int32_t>(lcg(rng) % 6)) * (0.5f + 0.5f * std::fabs(rand_f(rng, 1.0f)));
        std::memcpy(row + index_head_dim, &ksc, sizeof(float));
    }
    std::vector<uint8_t> h_q(static_cast<size_t>(max_nt) * index_q_dim);
    std::vector<float>   h_w(static_cast<size_t>(max_nt) * index_n_heads);
    for (auto & b : h_q) b = rand_e4m3();
    for (auto & w : h_w) w = rand_f(rng, 0.15f);

    if (!gpu_h2d_async(dev, cache.idx_seq(0), h_kcache.data(), h_kcache.size(), stream, err) ||
        !gpu_h2d_async(dev, ws.idx_q_fp8, h_q.data(), h_q.size(), stream, err) ||
        !gpu_h2d_async(dev, ws.idx_w_eff, h_w.data(), h_w.size() * sizeof(float), stream, err) ||
        !gpu_stream_sync(dev, stream, err)) {
        cleanup();
        return fail("tc32 h2d: " + err);
    }

    const int32_t nts[]  = {9, 17, 32};
    const int32_t poss[] = {2048, 8192, 26000};
    std::vector<float>   sc_ref(static_cast<size_t>(max_nt) * max_len);
    std::vector<float>   sc_tc(static_cast<size_t>(max_nt) * max_len);
    std::vector<int32_t> tk_ref(static_cast<size_t>(max_nt) * index_topk);
    std::vector<int32_t> tk_tc(static_cast<size_t>(max_nt) * index_topk);

    for (int32_t pos : poss) {
        for (int32_t nt : nts) {
            // Warm + run reference (multiq 8-query scalar)
            if (!kernels::sparse_mqa_indexer_tc32_parity_test_launch(dev, cache, ws, nt, 0, pos, false, stream, err) ||
                !gpu_stream_sync(dev, stream, err)) {
                cleanup();
                return fail("tc32 ref launch: " + err);
            }
            const auto t_r0 = std::chrono::steady_clock::now();
            if (!kernels::sparse_mqa_indexer_tc32_parity_test_launch(dev, cache, ws, nt, 0, pos, false, stream, err) ||
                !gpu_stream_sync(dev, stream, err)) {
                cleanup();
                return fail("tc32 ref timing: " + err);
            }
            const double ref_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_r0).count();
            if (!gpu_d2h_async(dev, sc_ref.data(), ws.idx_scores, static_cast<size_t>(nt) * max_len * sizeof(float), stream, err) ||
                !gpu_d2h_async(dev, tk_ref.data(), ws.topk_idx, static_cast<size_t>(nt) * index_topk * sizeof(int32_t), stream, err) ||
                !gpu_stream_sync(dev, stream, err)) {
                cleanup();
                return fail("tc32 ref d2h: " + err);
            }

            // Warm + run 32-query TC indexer
            if (!kernels::sparse_mqa_indexer_tc32_parity_test_launch(dev, cache, ws, nt, 0, pos, true, stream, err) ||
                !gpu_stream_sync(dev, stream, err)) {
                cleanup();
                return fail("tc32 launch: " + err);
            }
            const auto t_c0 = std::chrono::steady_clock::now();
            if (!kernels::sparse_mqa_indexer_tc32_parity_test_launch(dev, cache, ws, nt, 0, pos, true, stream, err) ||
                !gpu_stream_sync(dev, stream, err)) {
                cleanup();
                return fail("tc32 timing: " + err);
            }
            const double tc_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_c0).count();
            if (!gpu_d2h_async(dev, sc_tc.data(), ws.idx_scores, static_cast<size_t>(nt) * max_len * sizeof(float), stream, err) ||
                !gpu_d2h_async(dev, tk_tc.data(), ws.topk_idx, static_cast<size_t>(nt) * index_topk * sizeof(int32_t), stream, err) ||
                !gpu_stream_sync(dev, stream, err)) {
                cleanup();
                return fail("tc32 d2h: " + err);
            }

            const int32_t sl = pos + nt;
            float max_abs = 0.0f;
            int32_t topk_mismatch = 0;
            for (int32_t q = 0; q < nt; ++q) {
                for (int32_t s = 0; s < sl; ++s) {
                    const float a = sc_ref[static_cast<size_t>(q) * max_len + s];
                    const float b = sc_tc[static_cast<size_t>(q) * max_len + s];
                    if (s > pos + q) {
                        if (!(b == -INFINITY)) {
                            cleanup();
                            return fail("tc32 causal mask mismatch at q=" + std::to_string(q) + " s=" + std::to_string(s) +
                                        " got=" + std::to_string(b));
                        }
                    } else {
                        if (!std::isfinite(b)) {
                            cleanup();
                            return fail("tc32 nonfinite score at q=" + std::to_string(q) + " s=" + std::to_string(s));
                        }
                        max_abs = std::max(max_abs, std::fabs(a - b));
                    }
                }
                // TopK-2048 set parity (exact or score-tie consistent within 1e-3f at threshold)
                std::vector<int32_t> a_set(tk_ref.begin() + q * index_topk, tk_ref.begin() + (q + 1) * index_topk);
                std::vector<int32_t> b_set(tk_tc.begin() + q * index_topk, tk_tc.begin() + (q + 1) * index_topk);
                std::sort(a_set.begin(), a_set.end());
                std::sort(b_set.begin(), b_set.end());
                if (a_set != b_set) {
                    float min_ref = 1e30f;
                    for (int32_t idx : a_set) min_ref = std::min(min_ref, sc_ref[static_cast<size_t>(q) * max_len + idx]);
                    for (int32_t idx : b_set) {
                        if (!std::binary_search(a_set.begin(), a_set.end(), idx)) {
                            const float sc = sc_ref[static_cast<size_t>(q) * max_len + idx];
                            if (std::fabs(sc - min_ref) > 1e-3f) ++topk_mismatch;
                        }
                    }
                }
            }
            if (max_abs > 1e-3f || topk_mismatch > 0) {
                cleanup();
                return fail("tc32 parity failed at pos=" + std::to_string(pos) + " nt=" + std::to_string(nt) +
                            " max_abs=" + std::to_string(max_abs) + " topk_mismatch=" + std::to_string(topk_mismatch));
            }
            std::printf("PASS tc32_indexer (dev%d): pos=%5d nt=%2d max_abs=%.2e topk_mismatch=0 | ref=%.3f ms tc32=%.3f ms (%.2fx)\n",
                        dev, pos, nt, max_abs, ref_ms, tc_ms, ref_ms / std::max(1e-6, tc_ms));
        }
    }
    cleanup();
    return true;
}

} // namespace

int main(int argc, char ** argv) {
    int32_t dev0 = 0;
    int32_t dev1 = 1;
    bool only_tc32 = false;
    if (argc >= 2 && std::string(argv[1]) == "--version") {
        std::printf("mnfl-gpu-check %s\n", fnfl_build_commit());
        return 0;
    }
    if (argc >= 2 && std::string(argv[1]) == "--tc32") {
        only_tc32 = true;
        if (argc >= 3) dev0 = std::atoi(argv[2]);
    } else if (argc >= 3) {
        dev0 = std::atoi(argv[1]);
        dev1 = std::atoi(argv[2]);
    }
    if (only_tc32) {
        return check_tc32_indexer(dev0) ? 0 : 1;
    }
    if (!check_tp_p2p(dev0, dev1)) return 1;
    if (!check_p2p_wide_residual(dev0, dev1)) return 1;
    if (!check_quant_kernels(dev0)) return 1;
    if (!check_quant_kernels(dev1)) return 1;
    if (!check_tc32_indexer(dev0)) return 1;
    return 0;
}
