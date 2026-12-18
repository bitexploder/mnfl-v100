// GPU Parity & Consistency Test Suite (pure C++17, zero <cuda_*.h> includes).
// Verifies wide_residual, dense_gemm (MXFP8/Q8_0/Q6_K/BF16 GEMV & Volta m8n8k4 TC GEMM),
// and latent_moe (score-bias top-10 router + MXFP4 routed + shared + MTP + lm_head)
// against real weights and /path/to/M1-ref/ on 2x V100 GPUs.

#include "fn/mnfl/config.h"
#include "fn/mnfl/kernels/dense_gemm.h"
#include "fn/mnfl/kernels/latent_moe.h"
#include "fn/mnfl/kernels/wide_residual.h"
#include "fn/mnfl/loader/manifest.h"
#include "fn/mnfl/loader/quant_gpu.h"
#include "fn/mnfl/loader/weights.h"
#include "fn/mnfl/quant_ref.h"
#include "fn/xchg/tp_p2p.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

using namespace fn::mnfl;

namespace {

int g_pass = 0;
int g_fail = 0;

struct metrics {
    double cos     = 0.0;
    double rel_l2  = 0.0;
    double max_abs = 0.0;
};

metrics compare_f32(const std::vector<float> & got, const std::vector<float> & ref) {
    metrics m{};
    double  dot = 0.0, ng = 0.0, nr = 0.0, diff = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double a = static_cast<double>(got[i]);
        const double b = static_cast<double>(ref[i]);
        dot += a * b;
        ng += a * a;
        nr += b * b;
        const double d = a - b;
        diff += d * d;
        const double ad = std::fabs(d);
        if (ad > m.max_abs) m.max_abs = ad;
    }
    const double den = std::sqrt(ng) * std::sqrt(nr);
    m.cos    = (den > 0.0) ? (dot / den) : 0.0;
    m.rel_l2 = std::sqrt(diff / std::max(nr, 1e-30));
    return m;
}

template <typename T>
bool load_bin(const std::string & dir, const std::string & name, std::vector<T> & out, size_t expected_elems) {
    const std::string path = dir + "/" + name + ".bin";
    std::ifstream     ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        std::fprintf(stderr, "FATAL: cannot open fixture %s\n", path.c_str());
        return false;
    }
    const std::streamsize sz = ifs.tellg();
    if (static_cast<size_t>(sz) != expected_elems * sizeof(T)) {
        std::fprintf(stderr, "FATAL: fixture %s size=%lld expected=%zu\n",
                     path.c_str(), static_cast<long long>(sz), expected_elems * sizeof(T));
        return false;
    }
    out.resize(expected_elems);
    ifs.seekg(0, std::ios::beg);
    return static_cast<bool>(ifs.read(reinterpret_cast<char *>(out.data()), sz));
}

void check_metric(const std::string & label, const metrics & m, double min_cos, double max_rel_l2 = 1.0) {
    const bool ok = std::isfinite(m.cos) && std::isfinite(m.rel_l2) && (m.cos >= min_cos) && (m.rel_l2 <= max_rel_l2);
    if (ok) {
        ++g_pass;
        std::printf("  [PASS] %-44s cos=%.6f  rel_l2=%.6f  max_abs=%.6f\n",
                    label.c_str(), m.cos, m.rel_l2, m.max_abs);
    } else {
        ++g_fail;
        std::fprintf(stderr, "  [FAIL] %-44s cos=%.6f (min %.4f)  rel_l2=%.6f (max %.4f)  max_abs=%.6f\n",
                     label.c_str(), m.cos, min_cos, m.rel_l2, max_rel_l2, m.max_abs);
    }
}

void check_bool(const std::string & label, bool ok, const std::string & detail) {
    if (ok) {
        ++g_pass;
        std::printf("  [PASS] %-44s %s\n", label.c_str(), detail.c_str());
    } else {
        ++g_fail;
        std::fprintf(stderr, "  [FAIL] %-44s %s\n", label.c_str(), detail.c_str());
    }
}

struct dev_buf {
    int32_t dev  = -1;
    void *  ptr  = nullptr;
    size_t  size = 0;

    dev_buf() = default;
    ~dev_buf() { reset(); }
    dev_buf(const dev_buf &) = delete;
    dev_buf & operator=(const dev_buf &) = delete;

    bool alloc(int32_t d, size_t bytes, std::string & err) {
        reset();
        dev  = d;
        size = bytes;
        return gpu_malloc(d, bytes, &ptr, err);
    }
    void reset() {
        if (ptr != nullptr) {
            gpu_free(dev, ptr);
            ptr = nullptr;
        }
        size = 0;
        dev  = -1;
    }
    template <typename T> T * as() const { return static_cast<T *>(ptr); }
};

bool upload_f32(int32_t dev, const dev_buf & dst, const std::vector<float> & src, void * stream, std::string & err) {
    return gpu_h2d_async(dev, dst.ptr, src.data(), src.size() * sizeof(float), stream, err) &&
           gpu_stream_sync(dev, stream, err);
}

bool download_f32(int32_t dev, const dev_buf & src, std::vector<float> & dst, size_t count, void * stream, std::string & err) {
    dst.resize(count);
    return gpu_d2h_async(dev, dst.data(), src.ptr, count * sizeof(float), stream, err) &&
           gpu_stream_sync(dev, stream, err);
}

bool download_i32(int32_t dev, const int32_t * src, std::vector<int32_t> & dst, size_t count, void * stream, std::string & err) {
    dst.resize(count);
    return gpu_d2h_async(dev, dst.data(), src, count * sizeof(int32_t), stream, err) &&
           gpu_stream_sync(dev, stream, err);
}

bool download_f32_ptr(int32_t dev, const float * src, std::vector<float> & dst, size_t count, void * stream, std::string & err) {
    dst.resize(count);
    return gpu_d2h_async(dev, dst.data(), src, count * sizeof(float), stream, err) &&
           gpu_stream_sync(dev, stream, err);
}

// Deterministic pseudo-random input generator for GEMV vs Tensor Core consistency checks.
std::vector<float> make_synth_input(int32_t rows, int32_t cols, uint32_t seed) {
    std::vector<float> out(static_cast<size_t>(rows) * cols);
    uint32_t           s = seed;
    for (size_t i = 0; i < out.size(); ++i) {
        s = s * 1664525u + 1013904223u;
        const float u = static_cast<float>(static_cast<int32_t>(s >> 8) - (1 << 23)) / static_cast<float>(1 << 23);
        out[i] = u * 0.5f;
    }
    return out;
}

bool test_gemv_vs_tc_all_formats(const box_weights & front, const checkpoint_manifest & manifest,
                                 void * stream0, std::string & err) {
    std::printf("\n=== 1. GEMV (T=1,4,6) vs Volta m8n8k4 TC GEMM (T=16,64) Consistency ===\n");
    const int32_t dev = front.cards[0].dev;
    const auto &  b0  = front.cards[0].blocks[0];
    const auto &  b3  = front.cards[0].blocks[3];

    // Check MXFP8 (dense.w1 [6144, 3072]), Q8_0 (moe.down_proj [768, 3072]), BF16 (moe.gate [512, 3072]),
    // and Q6_K (4096 real rows of output_head quantized to Q6_K on GPU).
    const int32_t q6_rows = 4096;
    dev_buf d_q6_bf16, d_q6_w;
    if (!d_q6_bf16.alloc(dev, static_cast<size_t>(q6_rows) * dim * sizeof(uint16_t), err) ||
        !d_q6_w.alloc(dev, static_cast<size_t>(q6_rows) * (dim / q6_k_group) * q6_k_block_bytes, err)) {
        return false;
    }
    if (!gpu_h2d_async(dev, d_q6_bf16.ptr, manifest.ptr(manifest.output_head),
                       static_cast<size_t>(q6_rows) * dim * sizeof(uint16_t), stream0, err) ||
        !gpu_quantize_q6_k(dev, d_q6_bf16.as<uint16_t>(), q6_rows, dim, d_q6_w.as<uint8_t>(), stream0, err) ||
        !gpu_stream_sync(dev, stream0, err)) {
        return false;
    }
    quant_mat q6_mat{d_q6_w.as<uint8_t>(), nullptr, nullptr, mat_dtype::q6_k, q6_rows, dim};

    // Phase 2 Gate: all 6 fused ltile rungs (8,16,32,64,128x128 & 128x256, splits 1,2,4,8)
    // across M = 1, 8, 9, 15, 16, 17, 31, 32, 37, 64, 127, 128, 256, 1024, 2048 (cos >= 0.99999)!
    const int32_t test_Ts[] = {1, 8, 9, 15, 16, 17, 31, 32, 37, 64, 127, 128, 256};
    for (int32_t T : test_Ts) {
        const auto h_x = make_synth_input(T, dim, 1000u + static_cast<uint32_t>(T));
        dev_buf d_x, d_y_gemv, d_y_tc;
        if (!d_x.alloc(dev, h_x.size() * sizeof(float), err) ||
            !upload_f32(dev, d_x, h_x, stream0, err)) {
            return false;
        }

        auto run_pair = [&](const std::string & tag, int32_t N, auto && launch_fn) -> bool {
            if (!d_y_gemv.alloc(dev, static_cast<size_t>(T) * N * sizeof(float), err) ||
                !d_y_tc.alloc(dev, static_cast<size_t>(T) * N * sizeof(float), err)) {
                return false;
            }
            if (!launch_fn(d_y_gemv.as<float>(), gemm_mode::force_gemv) ||
                !launch_fn(d_y_tc.as<float>(), gemm_mode::force_tc) ||
                !gpu_stream_sync(dev, stream0, err)) {
                return false;
            }
            std::vector<float> h_g, h_t;
            if (!download_f32(dev, d_y_gemv, h_g, static_cast<size_t>(T) * N, stream0, err) ||
                !download_f32(dev, d_y_tc, h_t, static_cast<size_t>(T) * N, stream0, err)) {
                return false;
            }
            const auto pl = choose_tc_ladder_plan(T, N, dim);
            check_metric(tag + " T=" + std::to_string(T) + " (r" + std::to_string(pl.rung) + " s" +
                             std::to_string(pl.splits) + ")",
                         compare_f32(h_t, h_g), 0.99999, 0.005);
            return true;
        };

        if (!run_pair("MXFP8 dense.w1", b0.dense.w1.rows, [&](float * y, gemm_mode m) {
                return launch_linear_mxfp8(dev, d_x.as<float>(), b0.dense.w1, T, y, stream0, err, m);
            }) ||
            !run_pair("Q8_0 moe.down_proj", b3.moe.down_proj.rows, [&](float * y, gemm_mode m) {
                return launch_linear_quant(dev, d_x.as<float>(), b3.moe.down_proj, T, y, stream0, err, m);
            }) ||
            !run_pair("FP16 moe.gate", moe_n_experts, [&](float * y, gemm_mode m) {
                return launch_linear_f16(dev, d_x.as<float>(), b3.moe.gate, moe_n_experts, dim, T, y, stream0, err, m);
            })) {
            return false;
        }
        if (T == 1 || T == 16 || T == 64) {
            if (!run_pair("Q6_K output_head_4k", q6_mat.rows, [&](float * y, gemm_mode m) {
                    return launch_linear_quant(dev, d_x.as<float>(), q6_mat, T, y, stream0, err, m);
                })) {
                return false;
            }
        }
    }

    // Verify large bulk prefill shapes (M = 512, 1024, 2048) hitting 128x128 and 128x256 rungs + print GB/s & TFLOP/s!
    for (int32_t T : {32, 128, 512, 1024, 2048}) {
        const auto h_x = make_synth_input(T, dim, 2000u + static_cast<uint32_t>(T));
        dev_buf d_x, d_y_gemv, d_y_tc;
        if (!d_x.alloc(dev, h_x.size() * sizeof(float), err) ||
            !upload_f32(dev, d_x, h_x, stream0, err)) {
            return false;
        }
        auto check_big = [&](const std::string & tag, int32_t N, double w_bytes_per_elem, auto && launch_fn) -> bool {
            if (!d_y_gemv.alloc(dev, static_cast<size_t>(T) * N * sizeof(float), err) ||
                !d_y_tc.alloc(dev, static_cast<size_t>(T) * N * sizeof(float), err)) {
                return false;
            }
            if (T >= 512) {
                if (!launch_fn(d_y_gemv.as<float>(), gemm_mode::force_gemv) ||
                    !launch_fn(d_y_tc.as<float>(), gemm_mode::force_tc) ||
                    !gpu_stream_sync(dev, stream0, err)) {
                    return false;
                }
                std::vector<float> h_g, h_t;
                if (!download_f32(dev, d_y_gemv, h_g, static_cast<size_t>(T) * N, stream0, err) ||
                    !download_f32(dev, d_y_tc, h_t, static_cast<size_t>(T) * N, stream0, err)) {
                    return false;
                }
                check_metric(tag + " T=" + std::to_string(T) + " (GEMV vs TC)", compare_f32(h_t, h_g), 0.99999, 0.005);
            }
            // Quick throughput measurement (3 warmup + 10 timed iters) printing GB/s & TFLOP/s.
            for (int w = 0; w < 3; ++w) {
                if (!launch_fn(d_y_tc.as<float>(), gemm_mode::force_tc)) return false;
            }
            if (!gpu_stream_sync(dev, stream0, err)) return false;
            const auto t0 = std::chrono::steady_clock::now();
            constexpr int kReps = 10;
            for (int r = 0; r < kReps; ++r) {
                if (!launch_fn(d_y_tc.as<float>(), gemm_mode::force_tc)) return false;
            }
            if (!gpu_stream_sync(dev, stream0, err)) return false;
            const double sec   = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / kReps;
            const double flops = 2.0 * static_cast<double>(T) * N * dim;
            const double bytes = static_cast<double>(N) * dim * w_bytes_per_elem +
                                 static_cast<double>(T) * dim * 4.0 + static_cast<double>(T) * N * 4.0;
            const auto   pl    = choose_tc_ladder_plan(T, N, dim);
            std::printf("  [BENCH] %-22s T=%-4d (r%d s%d): %.3f ms | %.1f GB/s | %.2f TFLOP/s\n",
                        tag.c_str(), T, pl.rung, pl.splits, sec * 1e3, (bytes / sec) / 1e9, (flops / sec) / 1e12);
            return true;
        };
        if (!check_big("MXFP8 dense.w1", b0.dense.w1.rows, 1.03125, [&](float * y, gemm_mode m) {
                return launch_linear_mxfp8(dev, d_x.as<float>(), b0.dense.w1, T, y, stream0, err, m);
            }) ||
            !check_big("Q8_0 moe.down_proj", b3.moe.down_proj.rows, 1.0625, [&](float * y, gemm_mode m) {
                return launch_linear_quant(dev, d_x.as<float>(), b3.moe.down_proj, T, y, stream0, err, m);
            }) ||
            !check_big("FP16 moe.gate", moe_n_experts, 2.0, [&](float * y, gemm_mode m) {
                return launch_linear_f16(dev, d_x.as<float>(), b3.moe.gate, moe_n_experts, dim, T, y, stream0, err, m);
            })) {
            return false;
        }
    }
    {
        // Narrow N = 4, M = 27 FP16 TC (sparse_mqa idx_weights_proj edge case).
        const int32_t T = 27, N = 4;
        const auto h_x = make_synth_input(T, dim, 9927u);
        dev_buf d_x, d_yg, d_yt;
        if (!d_x.alloc(dev, h_x.size() * sizeof(float), err) ||
            !upload_f32(dev, d_x, h_x, stream0, err) ||
            !d_yg.alloc(dev, static_cast<size_t>(T) * N * sizeof(float), err) ||
            !d_yt.alloc(dev, static_cast<size_t>(T) * N * sizeof(float), err) ||
            !launch_linear_f16(dev, d_x.as<float>(), b3.moe.gate, N, dim, T, d_yg.as<float>(), stream0, err, gemm_mode::force_gemv) ||
            !launch_linear_f16(dev, d_x.as<float>(), b3.moe.gate, N, dim, T, d_yt.as<float>(), stream0, err, gemm_mode::force_tc) ||
            !gpu_stream_sync(dev, stream0, err)) {
            return false;
        }
        std::vector<float> hg, ht;
        if (!download_f32(dev, d_yg, hg, static_cast<size_t>(T) * N, stream0, err) ||
            !download_f32(dev, d_yt, ht, static_cast<size_t>(T) * N, stream0, err)) {
            return false;
        }
        check_metric("FP16 narrow N=4 T=27 (GEMV vs TC)", compare_f32(ht, hg), 0.99999, 0.005);
    }

    // MXFP4 Routed MoE: 5-tier ladder (BM = 8, 16, 32, 64, 128) parity + throughput across T=16, 64, 512, 2048!
    moe_workspace ws;
    if (!ws.init(dev, 2048, err)) return false;
    for (int32_t T : {16, 64, 512, 2048}) {
        const auto h_x = make_synth_input(T, dim, 7777u + static_cast<uint32_t>(T));
        dev_buf d_x;
        if (!d_x.alloc(dev, h_x.size() * sizeof(float), err) ||
            !upload_f32(dev, d_x, h_x, stream0, err)) {
            return false;
        }
        if (!launch_moe_route_topk10(dev, d_x.as<float>(), b3.moe, T, ws, stream0, err) ||
            !launch_linear_quant(dev, d_x.as<float>(), b3.moe.down_proj, T, ws.d_latent_in, stream0, err, gemm_mode::force_gemv)) {
            return false;
        }
        if (!launch_mxfp4_routed_experts_local(dev, b3.moe, T, ws, stream0, err, gemm_mode::force_gemv) ||
            !gpu_stream_sync(dev, stream0, err)) {
            return false;
        }
        std::vector<float> h_gemv, h_tc;
        if (!download_f32_ptr(dev, ws.d_routed_latent, h_gemv, static_cast<size_t>(T) * moe_latent, stream0, err)) {
            return false;
        }
        if (!launch_mxfp4_routed_experts_local(dev, b3.moe, T, ws, stream0, err, gemm_mode::force_tc) ||
            !gpu_stream_sync(dev, stream0, err)) {
            return false;
        }
        if (!download_f32_ptr(dev, ws.d_routed_latent, h_tc, static_cast<size_t>(T) * moe_latent, stream0, err)) {
            return false;
        }
        check_metric("MXFP4 5-tier routed_moe T=" + std::to_string(T) + " (GEMV vs TC)",
                     compare_f32(h_tc, h_gemv), 0.99999, 0.005);

        if (T == 32 || T == 64 || T == 512 || T == 2048) {
            for (int w = 0; w < 2; ++w) {
                if (!launch_mxfp4_routed_experts_local(dev, b3.moe, T, ws, stream0, err, gemm_mode::force_tc)) return false;
            }
            if (!gpu_stream_sync(dev, stream0, err)) return false;
            const auto t0 = std::chrono::steady_clock::now();
            constexpr int kReps = 5;
            for (int r = 0; r < kReps; ++r) {
                if (!launch_mxfp4_routed_experts_local(dev, b3.moe, T, ws, stream0, err, gemm_mode::force_tc)) return false;
            }
            if (!gpu_stream_sync(dev, stream0, err)) return false;
            const double sec   = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / kReps;
            const double flops = 4.0 * static_cast<double>(T) * moe_top_k * moe_latent * moe_local_inter;
            std::printf("  [BENCH] MXFP4 5-tier MoE      T=%-4d: %.3f ms | %.2f TFLOP/s\n",
                        T, sec * 1e3, (flops / sec) / 1e12);
        }
    }

    // 1e. Trap A adversarial E8M0 underflow (E8M0=56 -> 2^-71) + FP16 activation outlier (x=1e5 & 1e-9 -> INF*0=NaN guard).
    {
        constexpr int32_t TM = 32, TN = 64, TK = 64;
        std::vector<float>   h_x(TM * TK);
        std::vector<uint8_t> h_w(TN * TK);
        std::vector<uint8_t> h_s(TN * (TK / mx_group));
        for (int32_t m = 0; m < TM; ++m) {
            for (int32_t k = 0; k < TK; ++k) {
                if (m == 0) {
                    // Outlier > 65504 mixed with zero weights (would trigger INF*0=NaN without per-tile x_scale!)
                    h_x[static_cast<size_t>(m * TK + k)] = (k % 2 == 0) ? 120000.0f : -85000.0f;
                } else if (m == 1) {
                    // Tiny values (clamped_relu2 tail) that would flush to FP16 zero without x_scale
                    h_x[static_cast<size_t>(m * TK + k)] = ((k % 3) - 1) * 1.5e-9f;
                } else {
                    h_x[static_cast<size_t>(m * TK + k)] = std::sin(0.13f * static_cast<float>(m * TK + k));
                }
            }
        }
        for (int32_t n = 0; n < TN; ++n) {
            const int32_t rt    = n >> 5;
            const int32_t r_loc = n & 31;
            const int32_t n_g   = TK / mx_group;
            for (int32_t g = 0; g < n_g; ++g) {
                const int32_t tidx = rt * n_g + g;
                // Row 0..31: E8M0=56 (2^-71, real Nano minimum!), row 32..63: E8M0=127 (1.0)
                h_s[static_cast<size_t>(tidx * 32 + r_loc)] = (n < 32) ? 56u : 127u;
                for (int32_t c = 0; c < 32; ++c) {
                    const uint8_t codes[4] = {0x00u, 0x38u, 0x40u, 0xb8u};
                    const int32_t k        = g * 32 + c;
                    h_w[static_cast<size_t>(tidx * 1024 + (c >> 4) * 512 + r_loc * 16 + (c & 15))] = codes[(n + k) & 3];
                }
            }
        }
        dev_buf dx, dw, ds, drm, do_g, do_t;
        std::vector<uint8_t> h_rm(TN);
        for (int32_t n = 0; n < TN; ++n) h_rm[static_cast<size_t>(n)] = (n < 32) ? 56u : 127u;
        if (!dx.alloc(dev, h_x.size() * sizeof(float), err) ||
            !dw.alloc(dev, h_w.size(), err) ||
            !ds.alloc(dev, h_s.size(), err) ||
            !drm.alloc(dev, h_rm.size(), err) ||
            !do_g.alloc(dev, static_cast<size_t>(TM) * TN * sizeof(float), err) ||
            !do_t.alloc(dev, static_cast<size_t>(TM) * TN * sizeof(float), err) ||
            !gpu_h2d_async(dev, dx.ptr, h_x.data(), h_x.size() * sizeof(float), stream0, err) ||
            !gpu_h2d_async(dev, dw.ptr, h_w.data(), h_w.size(), stream0, err) ||
            !gpu_h2d_async(dev, ds.ptr, h_s.data(), h_s.size(), stream0, err) ||
            !gpu_h2d_async(dev, drm.ptr, h_rm.data(), h_rm.size(), stream0, err)) {
            return false;
        }
        mxfp8_mat wm{};
        wm.data     = dw.as<uint8_t>();
        wm.scale    = ds.as<uint8_t>();
        wm.row_emax = drm.as<uint8_t>();
        wm.rows     = TN;
        wm.cols     = TK;
        if (!launch_linear_mxfp8(dev, dx.as<float>(), wm, TM, do_g.as<float>(), stream0, err, gemm_mode::force_gemv) ||
            !launch_linear_mxfp8(dev, dx.as<float>(), wm, TM, do_t.as<float>(), stream0, err, gemm_mode::force_tc) ||
            !gpu_stream_sync(dev, stream0, err)) {
            return false;
        }
        std::vector<float> hg, ht;
        if (!download_f32(dev, do_g, hg, TM * TN, stream0, err) ||
            !download_f32(dev, do_t, ht, TM * TN, stream0, err)) {
            return false;
        }
        bool all_fin = true;
        double tiny_norm = 0.0, low_e8m0_norm = 0.0;
        for (int32_t m = 0; m < TM; ++m) {
            for (int32_t n = 0; n < TN; ++n) {
                const float v = ht[static_cast<size_t>(m * TN + n)];
                if (!std::isfinite(v)) all_fin = false;
                if (m == 1 && n >= 32) tiny_norm += static_cast<double>(v) * v;
                if (m >= 2 && n < 32)  low_e8m0_norm += static_cast<double>(v) * v;
            }
        }
        check_bool("Trap A MXFP8 adversarial finite & nonzero", all_fin && tiny_norm > 0.0 && low_e8m0_norm > 0.0,
                   "finite=" + std::to_string(all_fin) + " tiny_norm=" + std::to_string(std::sqrt(tiny_norm)) +
                       " e8m0_56_norm=" + std::to_string(std::sqrt(low_e8m0_norm)));
        check_metric("Trap A MXFP8 E8M0=56 + 1e5/1e-9 outlier (GEMV vs TC)", compare_f32(ht, hg), 0.9999, 0.005);
    }

    // 1f. : MXFP4 e2m1_h2_unit subnormal (0.5) + extreme span > 29 (eg spanning row_emax .. row_emax-31)
    // + real block 3 MXFP4 QPN decode (T=1, 4, 8) vs exact FP32-accumulated TC reference (cos >= 0.99999)!
    {
        std::printf("\n=== 1f. MXFP4 e2m1_h2_unit Subnormal & Span>29 + Real QPN Parity ===\n");
        // Synthetic 1-expert adversarial W1 [2048, 768] + W2 [768, 2048] with E2M1=0.5 subnormals & span=31 (>29)!
        constexpr int32_t kW1R = moe_local_inter; // 2048
        constexpr int32_t kW1C = moe_latent;      // 768
        constexpr int32_t kW2R = moe_latent;      // 768
        constexpr int32_t kW2C = moe_local_inter; // 2048
        std::vector<uint8_t> w1_raw(static_cast<size_t>(kW1R) * (kW1C / 2), 0);
        std::vector<uint8_t> w1_sc(static_cast<size_t>(kW1R) * (kW1C / 32), 0);
        std::vector<uint8_t> w2_raw(static_cast<size_t>(kW2R) * (kW2C / 2), 0);
        std::vector<uint8_t> w2_sc(static_cast<size_t>(kW2R) * (kW2C / 32), 0);
        // Nibble codes: 0x1=+0.5, 0x9=-0.5, 0x2=+1.0, 0x3=+1.5, 0x7=+6.0, 0xf=-6.0
        const uint8_t nib_pool[8] = {0x1u, 0x9u, 0x1u, 0x2u, 0x3u, 0x7u, 0xfu, 0x9u};
        for (int32_t r = 0; r < kW1R; ++r) {
            const uint8_t base_e = static_cast<uint8_t>(118 + (r & 15));
            for (int32_t g = 0; g < kW1C / 32; ++g) {
                // Span from base_e down to base_e - 31 (covers exact 2^27 range AND >29 floor!)
                int32_t delta = (g == 0) ? 0 : ((g == 1) ? 26 : ((g == 2) ? 31 : (g % 25)));
                w1_sc[static_cast<size_t>(r) * (kW1C / 32) + g] = static_cast<uint8_t>(base_e - delta);
                for (int32_t j = 0; j < 16; ++j) {
                    const uint8_t n0 = (g == 1) ? 0x1u : nib_pool[(r + g + j * 2) & 7];
                    const uint8_t n1 = (g == 1) ? 0x9u : nib_pool[(r + g + j * 2 + 1) & 7];
                    w1_raw[static_cast<size_t>(r) * (kW1C / 2) + g * 16 + j] = static_cast<uint8_t>(n0 | (n1 << 4));
                }
            }
        }
        for (int32_t r = 0; r < kW2R; ++r) {
            const uint8_t base_e = static_cast<uint8_t>(120 + (r & 7));
            for (int32_t g = 0; g < kW2C / 32; ++g) {
                int32_t delta = (g == 0) ? 0 : ((g == 1) ? 26 : ((g == 2) ? 31 : (g % 24)));
                w2_sc[static_cast<size_t>(r) * (kW2C / 32) + g] = static_cast<uint8_t>(base_e - delta);
                for (int32_t j = 0; j < 16; ++j) {
                    const uint8_t n0 = (g == 1) ? 0x1u : nib_pool[(r * 3 + g + j * 2) & 7];
                    const uint8_t n1 = (g == 1) ? 0x9u : nib_pool[(r * 3 + g + j * 2 + 1) & 7];
                    w2_raw[static_cast<size_t>(r) * (kW2C / 2) + g * 16 + j] = static_cast<uint8_t>(n0 | (n1 << 4));
                }
            }
        }
        std::vector<uint8_t> w1_bun(mxfp4_w1_expert_bytes), w2_bun(mxfp4_w2_expert_bytes);
        std::vector<uint8_t> w1_rm(kW1R), w2_rm(kW2R);
        pack_mxfp4_bundled_cpu(w1_raw.data(), w1_sc.data(), kW1R, kW1C, kW1C / 2, kW1C / 32, w1_bun.data(), w1_rm.data());
        pack_mxfp4_bundled_cpu(w2_raw.data(), w2_sc.data(), kW2R, kW2C, kW2C / 2, kW2C / 32, w2_bun.data(), w2_rm.data());

        dev_buf d_w1b, d_w2b, d_w1rm, d_w2rm;
        if (!d_w1b.alloc(dev, w1_bun.size(), err) || !d_w2b.alloc(dev, w2_bun.size(), err) ||
            !d_w1rm.alloc(dev, w1_rm.size(), err) || !d_w2rm.alloc(dev, w2_rm.size(), err) ||
            !gpu_h2d_async(dev, d_w1b.ptr, w1_bun.data(), w1_bun.size(), stream0, err) ||
            !gpu_h2d_async(dev, d_w2b.ptr, w2_bun.data(), w2_bun.size(), stream0, err) ||
            !gpu_h2d_async(dev, d_w1rm.ptr, w1_rm.data(), w1_rm.size(), stream0, err) ||
            !gpu_h2d_async(dev, d_w2rm.ptr, w2_rm.data(), w2_rm.size(), stream0, err)) {
            return false;
        }
        moe_weights_dev synth_moe{};
        synth_moe.w1_bundled  = d_w1b.as<uint8_t>();
        synth_moe.w2_bundled  = d_w2b.as<uint8_t>();
        synth_moe.w1_row_emax = d_w1rm.as<uint8_t>();
        synth_moe.w2_row_emax = d_w2rm.as<uint8_t>();

        constexpr int32_t kT = 4;
        std::vector<float>   h_lat = make_synth_input(kT, kW1C, 0x4711u);
        std::vector<int32_t> h_ids(kT * moe_top_k, 0);
        std::vector<float>   h_wgt(kT * moe_top_k, 0.0f);
        for (int32_t t = 0; t < kT; ++t) h_wgt[static_cast<size_t>(t * moe_top_k)] = 1.0f;
        if (!gpu_h2d_async(dev, ws.d_latent_in, h_lat.data(), h_lat.size() * 4, stream0, err) ||
            !gpu_h2d_async(dev, ws.d_topk_ids, h_ids.data(), h_ids.size() * 4, stream0, err) ||
            !gpu_h2d_async(dev, ws.d_topk_weights, h_wgt.data(), h_wgt.size() * 4, stream0, err)) {
            return false;
        }
        // Force single-expert route (only slot 0 weight=1.0, others weight=0) -> compare QPN decode vs TC FP32!
        std::vector<float> h_qpn, h_tc;
        if (!launch_mxfp4_routed_experts_local(dev, synth_moe, kT, ws, stream0, err, gemm_mode::force_gemv) ||
            !download_f32_ptr(dev, ws.d_routed_latent, h_qpn, static_cast<size_t>(kT) * kW2R, stream0, err) ||
            !launch_mxfp4_routed_experts_local(dev, synth_moe, kT, ws, stream0, err, gemm_mode::force_tc) ||
            !download_f32_ptr(dev, ws.d_routed_latent, h_tc, static_cast<size_t>(kT) * kW2R, stream0, err)) {
            return false;
        }
        check_metric("MXFP4 E2M1=0.5 + span=31 (>29) QPN vs TC", compare_f32(h_qpn, h_tc), 0.99999, 0.005);

        // Real Block 3 MXFP4 experts at decode T=1, 4, 8 (QPN FP16-scale-fold vs FP32-accumulated TC reference)!
        for (int32_t T : {1, 4, 8}) {
            const auto h_x = make_synth_input(T, dim, 0x7700u + static_cast<uint32_t>(T));
            dev_buf d_x;
            if (!d_x.alloc(dev, h_x.size() * 4, err) || !upload_f32(dev, d_x, h_x, stream0, err)) return false;
            if (!launch_moe_route_topk10(dev, d_x.as<float>(), b3.moe, T, ws, stream0, err) ||
                !launch_linear_quant(dev, d_x.as<float>(), b3.moe.down_proj, T, ws.d_latent_in, stream0, err, gemm_mode::force_gemv)) {
                return false;
            }
            if (!launch_mxfp4_routed_experts_local(dev, b3.moe, T, ws, stream0, err, gemm_mode::force_gemv) ||
                !download_f32_ptr(dev, ws.d_routed_latent, h_qpn, static_cast<size_t>(T) * moe_latent, stream0, err) ||
                !launch_mxfp4_routed_experts_local(dev, b3.moe, T, ws, stream0, err, gemm_mode::force_tc) ||
                !download_f32_ptr(dev, ws.d_routed_latent, h_tc, static_cast<size_t>(T) * moe_latent, stream0, err)) {
                return false;
            }
            check_metric("Real Block3 MXFP4 T=" + std::to_string(T) + " (QPN vs TC)",
                         compare_f32(h_qpn, h_tc), 0.99999, 0.005);
        }
    }

    // 1g. HBM2 Effective Bandwidth Microbenchmark (MXFP8, Q8_0, MXFP4 W1+W2 at T=1, 4, 8)
    {
        std::printf("\n=== 1g. HBM2 Saturation Microbenchmark (T=1, 4, 8) ===\n");
        constexpr int32_t kWarm = 10, kReps = 50;
        for (int32_t T : {1, 4, 8}) {
            const auto h_x = make_synth_input(T, dim, 0x9100u + static_cast<uint32_t>(T));
            dev_buf d_x, d_y;
            if (!d_x.alloc(dev, h_x.size() * 4, err) || !upload_f32(dev, d_x, h_x, stream0, err) ||
                !d_y.alloc(dev, static_cast<size_t>(T) * b0.dense.w1.rows * 4, err)) {
                return false;
            }
            auto bench = [&](const char * name, double bytes, auto && fn) -> bool {
                for (int32_t i = 0; i < kWarm; ++i) {
                    if (!fn()) return false;
                }
                if (!gpu_stream_sync(dev, stream0, err)) return false;
                const auto t0 = std::chrono::steady_clock::now();
                for (int32_t i = 0; i < kReps; ++i) {
                    if (!fn()) return false;
                }
                if (!gpu_stream_sync(dev, stream0, err)) return false;
                const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / kReps;
                const double gbps = (bytes / (ms * 1e-3)) / 1e9;
                std::printf("  [BENCH] T=%d %-28s %.3f ms  (%.1f GB/s effective over %.2f MB weights)\n",
                            T, name, ms, gbps, bytes / (1024.0 * 1024.0));
                return true;
            };

            const double mxfp8_b = static_cast<double>(b0.dense.w1.rows) * b0.dense.w1.cols * (1.0 + 1.0 / 32.0);
            if (!bench("MXFP8 dense.w1 [6144x3072]", mxfp8_b, [&]() {
                    return launch_linear_mxfp8(dev, d_x.as<float>(), b0.dense.w1, T, d_y.as<float>(), stream0, err, gemm_mode::force_gemv);
                })) return false;

            const double q8_b = static_cast<double>(b0.gdp.wqkv_gate.rows) * b0.gdp.wqkv_gate.cols * (1.0 + 2.0 / 32.0);
            if (!d_y.alloc(dev, static_cast<size_t>(T) * b0.gdp.wqkv_gate.rows * 4, err)) return false;
            if (!bench("Q8_0 gdp.wqkv [9216x3072]", q8_b, [&]() {
                    return launch_linear_quant(dev, d_x.as<float>(), b0.gdp.wqkv_gate, T, d_y.as<float>(), stream0, err, gemm_mode::force_gemv);
                })) return false;

            // Route T tokens on real block 3 MoE and measure unique experts read by MXFP4 W1+W2!
            if (!launch_moe_route_topk10(dev, d_x.as<float>(), b3.moe, T, ws, stream0, err) ||
                !launch_linear_quant(dev, d_x.as<float>(), b3.moe.down_proj, T, ws.d_latent_in, stream0, err, gemm_mode::force_gemv) ||
                !launch_mxfp4_routed_experts_local(dev, b3.moe, T, ws, stream0, err, gemm_mode::force_gemv) ||
                !gpu_stream_sync(dev, stream0, err)) {
                return false;
            }
            int32_t n_uniq = 0;
            if (!gpu_d2h_async(dev, &n_uniq, ws.d_num_uniq, 4, stream0, err) ||
                !gpu_stream_sync(dev, stream0, err)) {
                return false;
            }
            const int32_t eff_ex = (T == 1) ? moe_top_k : n_uniq;
            const double mxfp4_b = static_cast<double>(eff_ex) * static_cast<double>(mxfp4_w1_expert_bytes + mxfp4_w2_expert_bytes);
            std::string mlabel = "MXFP4 W1+W2 (" + std::to_string(eff_ex) + " uniq exp)";
            if (!bench(mlabel.c_str(), mxfp4_b, [&]() {
                    return launch_mxfp4_routed_experts_local(dev, b3.moe, T, ws, stream0, err, gemm_mode::force_gemv);
                })) return false;
        }
    }

    return true;
}

bool test_front_stage_m1_ref(const box_weights & front, const std::string & ref_dir, std::string & err) {
    std::printf("\n=== 2. Real-Weight TP2 Front Stage Parity vs M1-ref (T=8) ===\n");
    constexpr int32_t T = 8;
    const int32_t devs[2] = {front.cards[0].dev, front.cards[1].dev};

    void * s_main[2] = {nullptr, nullptr};
    void * s_side[2] = {nullptr, nullptr};
    for (int32_t c = 0; c < 2; ++c) {
        if (!gpu_stream_create(devs[c], &s_main[c], err) || !gpu_stream_create(devs[c], &s_side[c], err)) {
            return false;
        }
    }
    void * ch_streams0[2] = {s_main[0], s_side[0]};
    void * ch_streams1[2] = {s_main[1], s_side[1]};

    fn::xchg::mnfl::tp_p2p p2p;
    if (!p2p.init(devs[0], devs[1], 2, ch_streams0, ch_streams1, static_cast<int64_t>(T) * dim * sizeof(float) * 4, err)) {
        return false;
    }

    // Load golden fixtures
    std::vector<float> ref_emb, ref_streams0, ref_b0_attn_in, ref_b0_attn_out, ref_b0_s_mid, ref_b0_ffn_in,
        ref_b0_ffn_out, ref_b0_s_out, ref_b2_s_out, ref_b3_sh_in, ref_b3_attn_in, ref_b3_attn_out_fp8,
        ref_b3_s_mid, ref_b3_ffn_in, ref_b3_topk_w, ref_b3_routed, ref_b3_shared, ref_b3_s_out;
    std::vector<int32_t> ref_b3_topk_ids;

    if (!load_bin(ref_dir, "inputs_tok_emb_all", ref_emb, T * dim) ||
        !load_bin(ref_dir, "inputs_streams0_all", ref_streams0, T * wide_dim) ||
        !load_bin(ref_dir, "block0_attn_in", ref_b0_attn_in, T * dim) ||
        !load_bin(ref_dir, "block0_attn_out", ref_b0_attn_out, T * dim) ||
        !load_bin(ref_dir, "block0_streams_after_attn", ref_b0_s_mid, T * wide_dim) ||
        !load_bin(ref_dir, "block0_ffn_in", ref_b0_ffn_in, T * dim) ||
        !load_bin(ref_dir, "block0_ffn_out", ref_b0_ffn_out, T * dim) ||
        !load_bin(ref_dir, "block0_streams_out", ref_b0_s_out, T * wide_dim) ||
        !load_bin(ref_dir, "block2_streams_out", ref_b2_s_out, T * wide_dim) ||
        !load_bin(ref_dir, "block3_shortcut_in", ref_b3_sh_in, T * dim) ||
        !load_bin(ref_dir, "block3_attn_in", ref_b3_attn_in, T * dim) ||
        !load_bin(ref_dir, "block3_attn_out_fp8_kv", ref_b3_attn_out_fp8, T * dim) ||
        !load_bin(ref_dir, "block3_streams_after_attn", ref_b3_s_mid, T * wide_dim) ||
        !load_bin(ref_dir, "block3_ffn_in", ref_b3_ffn_in, T * dim) ||
        !load_bin(ref_dir, "block3_topk_ids", ref_b3_topk_ids, T * moe_top_k) ||
        !load_bin(ref_dir, "block3_topk_weights", ref_b3_topk_w, T * moe_top_k) ||
        !load_bin(ref_dir, "block3_routed_out", ref_b3_routed, T * dim) ||
        !load_bin(ref_dir, "block3_shared_out", ref_b3_shared, T * dim) ||
        !load_bin(ref_dir, "block3_streams_out", ref_b3_s_out, T * wide_dim)) {
        return false;
    }

    const int32_t h_tokens[T] = {1, 1234, 5678, 9012, 3456, 7890, 4321, 8765};

    // Per-card device buffers
    dev_buf d_tok_ids[2], d_emb[2], d_streams[2], d_streams_bf16[2], d_upd[2], d_out1[2], d_out2[2],
        d_ffn_mid[2], d_ffn_out[2], d_routed[2], d_shared[2], d_max_abs[2];
    moe_workspace ws[2];

    for (int32_t c = 0; c < 2; ++c) {
        if (!d_tok_ids[c].alloc(devs[c], T * sizeof(int32_t), err) ||
            !d_emb[c].alloc(devs[c], T * dim * sizeof(float), err) ||
            !d_streams[c].alloc(devs[c], T * wide_dim * sizeof(float), err) ||
            !d_streams_bf16[c].alloc(devs[c], T * wide_dim * sizeof(uint16_t), err) ||
            !d_upd[c].alloc(devs[c], T * dim * sizeof(float), err) ||
            !d_out1[c].alloc(devs[c], T * dim * sizeof(float), err) ||
            !d_out2[c].alloc(devs[c], T * dim * sizeof(float), err) ||
            !d_ffn_mid[c].alloc(devs[c], T * dense_local_inter * sizeof(float), err) ||
            !d_ffn_out[c].alloc(devs[c], T * dim * sizeof(float), err) ||
            !d_routed[c].alloc(devs[c], T * dim * sizeof(float), err) ||
            !d_shared[c].alloc(devs[c], T * dim * sizeof(float), err) ||
            !d_max_abs[c].alloc(devs[c], sizeof(uint32_t), err) ||
            !ws[c].init(devs[c], T, err)) {
            return false;
        }
        if (!gpu_h2d_async(devs[c], d_tok_ids[c].ptr, h_tokens, sizeof(h_tokens), s_main[c], err) ||
            !gpu_memset_async(devs[c], d_max_abs[c].ptr, 0, sizeof(uint32_t), s_main[c], err)) {
            return false;
        }
    }

    // 2a. TP2 Embedding Init + 3-stream repeat (FP32 and BF16)
    const uint16_t * tok_emb_ptrs[2] = {front.cards[0].tok_embeddings, front.cards[1].tok_embeddings};
    const int32_t *  id_ptrs[2]      = {d_tok_ids[0].as<int32_t>(), d_tok_ids[1].as<int32_t>()};
    float *          emb_ptrs[2]     = {d_emb[0].as<float>(), d_emb[1].as<float>()};
    if (!run_tp2_embed_f32(devs, tok_emb_ptrs, id_ptrs, T, emb_ptrs, s_main, p2p, 0, err)) return false;
    for (int32_t c = 0; c < 2; ++c) {
        if (!launch_streams_init_from_embed(devs[c], d_emb[c].as<float>(), T, stream_dtype::f32,
                                            d_streams[c].ptr, s_main[c], err) ||
            !launch_streams_init_from_embed(devs[c], d_emb[c].as<float>(), T, stream_dtype::bf16,
                                            d_streams_bf16[c].ptr, s_main[c], err) ||
            !gpu_stream_sync(devs[c], s_main[c], err)) {
            return false;
        }
    }
    std::vector<float> h_tmp;
    if (!download_f32(devs[0], d_emb[0], h_tmp, T * dim, s_main[0], err)) return false;
    check_metric("tok_embeddings TP2 AR", compare_f32(h_tmp, ref_emb), 0.999999, 1e-6);
    if (!download_f32(devs[0], d_streams[0], h_tmp, T * wide_dim, s_main[0], err)) return false;
    check_metric("inputs_streams0 (F32)", compare_f32(h_tmp, ref_streams0), 0.999999, 1e-6);

    // 2b. Block 0: wide_residual read -> write(attn_out) + fused read(ffn_in) -> Dense FFN -> write(ffn_out)
    for (int32_t c = 0; c < 2; ++c) {
        const auto & b0 = front.cards[c].blocks[0];
        wide_step_params p_rd{};
        p_rd.n_tokens     = T;
        p_rd.s_dtype      = stream_dtype::f32;
        p_rd.streams_in   = d_streams[c].ptr;
        p_rd.read1_logit  = b0.attention_conn.read_logit;
        p_rd.norm1_weight = b0.attention_norm;
        p_rd.out1         = d_out1[c].as<float>();
        if (!launch_wide_residual_step(devs[c], p_rd, s_main[c], err) ||
            !gpu_stream_sync(devs[c], s_main[c], err)) {
            return false;
        }
    }
    if (!download_f32(devs[0], d_out1[0], h_tmp, T * dim, s_main[0], err)) return false;
    check_metric("block0_attn_in (wide read+RMSNorm)", compare_f32(h_tmp, ref_b0_attn_in), 0.99999, 1e-4);

    // Write block0_attn_out + fused read block0_ffn_in (with max_abs tracking)
    for (int32_t c = 0; c < 2; ++c) {
        const auto & b0 = front.cards[c].blocks[0];
        if (!upload_f32(devs[c], d_upd[c], ref_b0_attn_out, s_main[c], err)) return false;
        wide_step_params p_wr{};
        p_wr.n_tokens        = T;
        p_wr.s_dtype         = stream_dtype::f32;
        p_wr.streams_in      = d_streams[c].ptr;
        p_wr.streams_out     = d_streams[c].ptr;
        p_wr.update          = d_upd[c].as<float>();
        p_wr.write_logit     = b0.attention_conn.write_logit;
        p_wr.retention_logit = b0.attention_conn.retention_logit;
        p_wr.read1_logit     = b0.ffn_conn.read_logit;
        p_wr.norm1_weight    = b0.ffn_norm;
        p_wr.out1            = d_out1[c].as<float>();
        p_wr.max_abs_bits    = d_max_abs[c].as<uint32_t>();
        if (!launch_wide_residual_step(devs[c], p_wr, s_main[c], err) ||
            !gpu_stream_sync(devs[c], s_main[c], err)) {
            return false;
        }
    }
    if (!download_f32(devs[0], d_streams[0], h_tmp, T * wide_dim, s_main[0], err)) return false;
    check_metric("block0_streams_after_attn (-ret)", compare_f32(h_tmp, ref_b0_s_mid), 0.99999, 1e-4);
    if (!download_f32(devs[0], d_out1[0], h_tmp, T * dim, s_main[0], err)) return false;
    check_metric("block0_ffn_in (fused write+read)", compare_f32(h_tmp, ref_b0_ffn_in), 0.99999, 1e-4);

    // Block 0 Dense FFN (MXFP8 TP2 + Dense clamped_relu2)
    const float *    ffn_x[2]   = {d_out1[0].as<float>(), d_out1[1].as<float>()};
    const mxfp8_mat * dw1[2]    = {&front.cards[0].blocks[0].dense.w1, &front.cards[1].blocks[0].dense.w1};
    const mxfp8_mat * dw2[2]    = {&front.cards[0].blocks[0].dense.w2, &front.cards[1].blocks[0].dense.w2};
    float *          f_mid[2]   = {d_ffn_mid[0].as<float>(), d_ffn_mid[1].as<float>()};
    float *          f_out[2]   = {d_ffn_out[0].as<float>(), d_ffn_out[1].as<float>()};
    if (!run_tp2_dense_ffn(devs, ffn_x, dw1, dw2, T, f_mid, f_out, s_main, p2p, 0, err)) return false;
    for (int32_t c = 0; c < 2; ++c) {
        if (!gpu_stream_sync(devs[c], s_main[c], err)) return false;
    }
    if (!download_f32(devs[0], d_ffn_out[0], h_tmp, T * dim, s_main[0], err)) return false;
    check_metric("block0_ffn_out (MXFP8 Dense FFN TP2)", compare_f32(h_tmp, ref_b0_ffn_out), 0.9999, 0.01);

    // Write block0_ffn_out -> block0_streams_out
    for (int32_t c = 0; c < 2; ++c) {
        const auto & b0 = front.cards[c].blocks[0];
        wide_step_params p_w{};
        p_w.n_tokens        = T;
        p_w.s_dtype         = stream_dtype::f32;
        p_w.streams_in      = d_streams[c].ptr;
        p_w.streams_out     = d_streams[c].ptr;
        p_w.update          = d_ffn_out[c].as<float>();
        p_w.write_logit     = b0.ffn_conn.write_logit;
        p_w.retention_logit = b0.ffn_conn.retention_logit;
        p_w.max_abs_bits    = d_max_abs[c].as<uint32_t>();
        if (!launch_wide_residual_step(devs[c], p_w, s_main[c], err) ||
            !gpu_stream_sync(devs[c], s_main[c], err)) {
            return false;
        }
    }
    if (!download_f32(devs[0], d_streams[0], h_tmp, T * wide_dim, s_main[0], err)) return false;
    check_metric("block0_streams_out (F32)", compare_f32(h_tmp, ref_b0_s_out), 0.9999, 0.01);

    // Verify max_abs_bits tracker was populated sensibly (~8.10)
    uint32_t h_max_bits = 0;
    if (!gpu_d2h_async(devs[0], &h_max_bits, d_max_abs[0].ptr, sizeof(uint32_t), s_main[0], err) ||
        !gpu_stream_sync(devs[0], s_main[0], err)) {
        return false;
    }
    float h_max_abs = 0.0f;
    std::memcpy(&h_max_abs, &h_max_bits, sizeof(float));
    check_bool("wide stream max_abs_bits tracking", h_max_abs > 7.5f && h_max_abs < 8.5f,
               "tracked max_abs=" + std::to_string(h_max_abs) + " (ref=8.099)");

    // Also verify BF16 stream mode (wide_residual.py default) on block 0!
    {
        const auto & b0 = front.cards[0].blocks[0];
        if (!upload_f32(devs[0], d_upd[0], ref_b0_attn_out, s_main[0], err)) return false;
        wide_step_params p_bf{};
        p_bf.n_tokens        = T;
        p_bf.s_dtype         = stream_dtype::bf16;
        p_bf.streams_in      = d_streams_bf16[0].ptr;
        p_bf.streams_out     = d_streams_bf16[0].ptr;
        p_bf.update          = d_upd[0].as<float>();
        p_bf.write_logit     = b0.attention_conn.write_logit;
        p_bf.retention_logit = b0.attention_conn.retention_logit;
        p_bf.read1_logit     = b0.ffn_conn.read_logit;
        p_bf.norm1_weight    = b0.ffn_norm;
        p_bf.out1            = d_out1[0].as<float>();
        if (!launch_wide_residual_step(devs[0], p_bf, s_main[0], err) ||
            !gpu_stream_sync(devs[0], s_main[0], err)) {
            return false;
        }
        if (!download_f32(devs[0], d_out1[0], h_tmp, T * dim, s_main[0], err)) return false;
        check_metric("block0_ffn_in (BF16 stream mode)", compare_f32(h_tmp, ref_b0_ffn_in), 0.9999, 0.01);
    }

    // 2c. Block 3: dual-read wide_residual (attn_in + shortcut_in in ONE fused kernel) ->
    // write(attn_out) + read(ffn_in) -> Latent Shortcut MoE (routed ch=1, shared ch=0) -> write(routed+shared)
    for (int32_t c = 0; c < 2; ++c) {
        const auto & b3 = front.cards[c].blocks[3];
        if (!upload_f32(devs[c], d_streams[c], ref_b2_s_out, s_main[c], err)) return false;
        wide_step_params p_dual{};
        p_dual.n_tokens     = T;
        p_dual.s_dtype      = stream_dtype::f32;
        p_dual.streams_in   = d_streams[c].ptr;
        p_dual.read1_logit  = b3.attention_conn.read_logit;
        p_dual.norm1_weight = b3.attention_norm;
        p_dual.out1         = d_out1[c].as<float>(); // attn_in
        p_dual.read2_logit  = b3.moe.shortcut_reader;
        p_dual.norm2_weight = b3.moe.shortcut_norm;
        p_dual.out2         = d_out2[c].as<float>(); // shortcut_in
        if (!launch_wide_residual_step(devs[c], p_dual, s_main[c], err) ||
            !gpu_stream_sync(devs[c], s_main[c], err)) {
            return false;
        }
    }
    if (!download_f32(devs[0], d_out1[0], h_tmp, T * dim, s_main[0], err)) return false;
    check_metric("block3_attn_in (dual-read kernel)", compare_f32(h_tmp, ref_b3_attn_in), 0.99999, 1e-4);
    if (!download_f32(devs[0], d_out2[0], h_tmp, T * dim, s_main[0], err)) return false;
    check_metric("block3_shortcut_in (dual-read kernel)", compare_f32(h_tmp, ref_b3_sh_in), 0.99999, 1e-4);

    // Write block3_attn_out_fp8_kv -> streams_after_attn + ffn_in (d_out1 holds ffn_in; d_out2 keeps shortcut_in!)
    for (int32_t c = 0; c < 2; ++c) {
        const auto & b3 = front.cards[c].blocks[3];
        if (!upload_f32(devs[c], d_upd[c], ref_b3_attn_out_fp8, s_main[c], err)) return false;
        wide_step_params p_wr{};
        p_wr.n_tokens        = T;
        p_wr.s_dtype         = stream_dtype::f32;
        p_wr.streams_in      = d_streams[c].ptr;
        p_wr.streams_out     = d_streams[c].ptr;
        p_wr.update          = d_upd[c].as<float>();
        p_wr.write_logit     = b3.attention_conn.write_logit;
        p_wr.retention_logit = b3.attention_conn.retention_logit;
        p_wr.read1_logit     = b3.ffn_conn.read_logit;
        p_wr.norm1_weight    = b3.ffn_norm;
        p_wr.out1            = d_out1[c].as<float>(); // ffn_in
        if (!launch_wide_residual_step(devs[c], p_wr, s_main[c], err) ||
            !gpu_stream_sync(devs[c], s_main[c], err)) {
            return false;
        }
    }
    if (!download_f32(devs[0], d_streams[0], h_tmp, T * wide_dim, s_main[0], err)) return false;
    check_metric("block3_streams_after_attn", compare_f32(h_tmp, ref_b3_s_mid), 0.99999, 1e-4);
    if (!download_f32(devs[0], d_out1[0], h_tmp, T * dim, s_main[0], err)) return false;
    check_metric("block3_ffn_in", compare_f32(h_tmp, ref_b3_ffn_in), 0.99999, 1e-4);

    // Run Block 3 Latent Shortcut MoE: routed on s_side + p2p ch 1, shared on s_main + p2p ch 0!
    const float *           b3_ffn_in[2] = {d_out1[0].as<float>(), d_out1[1].as<float>()};
    const float *           b3_sh_in[2]  = {d_out2[0].as<float>(), d_out2[1].as<float>()};
    const moe_weights_dev * b3_moe[2]    = {&front.cards[0].blocks[3].moe, &front.cards[1].blocks[3].moe};
    moe_workspace *         ws_ptrs[2]   = {&ws[0], &ws[1]};
    float *                 routed_p[2]  = {d_routed[0].as<float>(), d_routed[1].as<float>()};
    float *                 shared_p[2]  = {d_shared[0].as<float>(), d_shared[1].as<float>()};
    if (!run_tp2_latent_moe(devs, b3_ffn_in, b3_sh_in, b3_moe, T, ws_ptrs, routed_p, shared_p,
                            s_side, 1, s_main, 0, p2p, err)) {
        return false;
    }
    for (int32_t c = 0; c < 2; ++c) {
        if (!gpu_stream_sync(devs[c], s_side[c], err) || !gpu_stream_sync(devs[c], s_main[c], err)) {
            return false;
        }
    }

    // Check top-10 expert IDs exact match (80/80), weights, routed_out, shared_out, streams_out
    std::vector<int32_t> got_ids;
    std::vector<float>   got_w;
    if (!download_i32(devs[0], ws[0].d_topk_ids, got_ids, T * moe_top_k, s_side[0], err) ||
        !download_f32_ptr(devs[0], ws[0].d_topk_weights, got_w, T * moe_top_k, s_side[0], err)) {
        return false;
    }
    int32_t id_matches = 0;
    for (size_t i = 0; i < ref_b3_topk_ids.size(); ++i) {
        if (got_ids[i] == ref_b3_topk_ids[i]) ++id_matches;
    }
    check_bool("block3_topk_ids exact match", id_matches == static_cast<int32_t>(ref_b3_topk_ids.size()),
               std::to_string(id_matches) + "/" + std::to_string(ref_b3_topk_ids.size()));
    check_metric("block3_topk_weights", compare_f32(got_w, ref_b3_topk_w), 0.999999, 1e-4);

    if (!download_f32(devs[0], d_routed[0], h_tmp, T * dim, s_side[0], err)) return false;
    check_metric("block3_routed_out (MXFP4 TP2 ch=1)", compare_f32(h_tmp, ref_b3_routed), 0.9995, 0.03);
    if (!download_f32(devs[0], d_shared[0], h_tmp, T * dim, s_main[0], err)) return false;
    check_metric("block3_shared_out (MXFP8 TP2 ch=0)", compare_f32(h_tmp, ref_b3_shared), 0.9995, 0.02);

    // Fused write(routed_out + extra_update=shared_out) -> block3_streams_out
    for (int32_t c = 0; c < 2; ++c) {
        const auto & b3 = front.cards[c].blocks[3];
        wide_step_params p_w{};
        p_w.n_tokens        = T;
        p_w.s_dtype         = stream_dtype::f32;
        p_w.streams_in      = d_streams[c].ptr;
        p_w.streams_out     = d_streams[c].ptr;
        p_w.update          = d_routed[c].as<float>();
        p_w.extra_update    = d_shared[c].as<float>();
        p_w.write_logit     = b3.ffn_conn.write_logit;
        p_w.retention_logit = b3.ffn_conn.retention_logit;
        if (!launch_wide_residual_step(devs[c], p_w, s_main[c], err) ||
            !gpu_stream_sync(devs[c], s_main[c], err)) {
            return false;
        }
    }
    if (!download_f32(devs[0], d_streams[0], h_tmp, T * wide_dim, s_main[0], err)) return false;
    check_metric("block3_streams_out (fused extra_upd)", compare_f32(h_tmp, ref_b3_s_out), 0.9995, 0.02);

    // Part 2 + Part 3 verification: fused sharded up_proj (accum_out=true) + single fused P2P wide_residual!
    {
        for (int32_t c = 0; c < 2; ++c) {
            if (!upload_f32(devs[c], d_streams[c], ref_b3_s_mid, s_main[c], err)) return false;
        }
        if (!run_tp2_latent_moe_fused_local(devs, b3_ffn_in, b3_sh_in, b3_moe, T, ws_ptrs, shared_p,
                                            s_main, p2p, 0, err)) {
            return false;
        }
        wide_step_params wp_p2p[2]{};
        for (int32_t c = 0; c < 2; ++c) {
            const auto & b3 = front.cards[c].blocks[3];
            wp_p2p[c].n_tokens        = T;
            wp_p2p[c].s_dtype         = stream_dtype::f32;
            wp_p2p[c].streams_in      = d_streams[c].ptr;
            wp_p2p[c].streams_out     = d_streams[c].ptr;
            wp_p2p[c].update          = d_shared[c].as<float>();
            wp_p2p[c].write_logit     = b3.ffn_conn.write_logit;
            wp_p2p[c].retention_logit = b3.ffn_conn.retention_logit;
        }
        if (!run_tp2_wide_residual_p2p_step(devs, wp_p2p, s_main, p2p, 0, err)) return false;
        for (int32_t c = 0; c < 2; ++c) {
            if (!gpu_stream_sync(devs[c], s_main[c], err)) return false;
        }
        if (!download_f32(devs[0], d_streams[0], h_tmp, T * wide_dim, s_main[0], err)) return false;
        check_metric("block3_streams_out (fused beta=1 + P2P WR)", compare_f32(h_tmp, ref_b3_s_out), 0.9995, 0.02);
    }

    p2p.release();
    for (int32_t c = 0; c < 2; ++c) {
        gpu_stream_destroy(devs[c], s_main[c]);
        gpu_stream_destroy(devs[c], s_side[c]);
    }
    return true;
}

bool test_back_stage_mtp_and_lmhead(const checkpoint_manifest & manifest, const box_weights & back,
                                    const std::string & ref_dir, std::string & err) {
    std::printf("\n=== 3. Real-Weight TP2 Back Stage: Trunk Exit, MTP & LM Head (Q8_0 + Q6_K) ===\n");
    constexpr int32_t T = 8;
    const int32_t devs[2] = {back.cards[0].dev, back.cards[1].dev};

    void * s_main[2] = {nullptr, nullptr};
    void * s_side[2] = {nullptr, nullptr};
    for (int32_t c = 0; c < 2; ++c) {
        if (!gpu_stream_create(devs[c], &s_main[c], err) || !gpu_stream_create(devs[c], &s_side[c], err)) {
            return false;
        }
    }
    void * ch_streams0[2] = {s_main[0], s_side[0]};
    void * ch_streams1[2] = {s_main[1], s_side[1]};

    fn::xchg::mnfl::tp_p2p p2p;
    if (!p2p.init(devs[0], devs[1], 2, ch_streams0, ch_streams1, static_cast<int64_t>(T) * dim * sizeof(float) * 4, err)) {
        return false;
    }

    std::vector<float> ref_b3_s_out, ref_target_h, ref_mtp_next_emb, ref_mtp_x0, ref_mtp_attn_out,
        ref_mtp_topk_w, ref_mtp_routed, ref_mtp_shared, ref_mtp_out;
    std::vector<int32_t> ref_mtp_topk_ids;

    if (!load_bin(ref_dir, "block3_streams_out", ref_b3_s_out, T * wide_dim) ||
        !load_bin(ref_dir, "target_post_norm_h", ref_target_h, T * dim) ||
        !load_bin(ref_dir, "inputs_mtp_next_emb_all", ref_mtp_next_emb, T * dim) ||
        !load_bin(ref_dir, "mtp_x0", ref_mtp_x0, T * dim) ||
        !load_bin(ref_dir, "mtp_attn_out_fp16_kv", ref_mtp_attn_out, T * dim) ||
        !load_bin(ref_dir, "mtp_topk_ids", ref_mtp_topk_ids, T * moe_top_k) ||
        !load_bin(ref_dir, "mtp_topk_weights", ref_mtp_topk_w, T * moe_top_k) ||
        !load_bin(ref_dir, "mtp_routed_out", ref_mtp_routed, T * dim) ||
        !load_bin(ref_dir, "mtp_shared_out", ref_mtp_shared, T * dim) ||
        !load_bin(ref_dir, "mtp_out", ref_mtp_out, T * dim)) {
        return false;
    }

    const int32_t h_mtp_next_ids[T] = {1234, 5678, 9012, 3456, 7890, 4321, 8765, 2468};

    dev_buf d_streams[2], d_target_h[2], d_next_ids[2], d_next_emb[2], d_norm_scr[2], d_x0[2],
        d_attn_out[2], d_res_mid[2], d_ffn_in[2], d_sh_in[2], d_routed[2], d_shared[2], d_mtp_out[2];
    moe_workspace ws[2];

    for (int32_t c = 0; c < 2; ++c) {
        if (!d_streams[c].alloc(devs[c], T * wide_dim * sizeof(float), err) ||
            !d_target_h[c].alloc(devs[c], T * dim * sizeof(float), err) ||
            !d_next_ids[c].alloc(devs[c], T * sizeof(int32_t), err) ||
            !d_next_emb[c].alloc(devs[c], T * dim * sizeof(float), err) ||
            !d_norm_scr[c].alloc(devs[c], T * dim * sizeof(float), err) ||
            !d_x0[c].alloc(devs[c], T * dim * sizeof(float), err) ||
            !d_attn_out[c].alloc(devs[c], T * dim * sizeof(float), err) ||
            !d_res_mid[c].alloc(devs[c], T * dim * sizeof(float), err) ||
            !d_ffn_in[c].alloc(devs[c], T * dim * sizeof(float), err) ||
            !d_sh_in[c].alloc(devs[c], T * dim * sizeof(float), err) ||
            !d_routed[c].alloc(devs[c], T * dim * sizeof(float), err) ||
            !d_shared[c].alloc(devs[c], T * dim * sizeof(float), err) ||
            !d_mtp_out[c].alloc(devs[c], T * dim * sizeof(float), err) ||
            !ws[c].init(devs[c], T, err)) {
            return false;
        }
        if (!upload_f32(devs[c], d_streams[c], ref_b3_s_out, s_main[c], err) ||
            !gpu_h2d_async(devs[c], d_next_ids[c].ptr, h_mtp_next_ids, sizeof(h_mtp_next_ids), s_main[c], err)) {
            return false;
        }
    }

    // 3a. Trunk exit: wide_residual_readout + final_norm -> target_post_norm_h
    for (int32_t c = 0; c < 2; ++c) {
        wide_step_params p_exit{};
        p_exit.n_tokens     = T;
        p_exit.s_dtype      = stream_dtype::f32;
        p_exit.streams_in   = d_streams[c].ptr;
        p_exit.read1_logit  = back.cards[c].wide_residual_readout;
        p_exit.norm1_weight = back.cards[c].final_norm;
        p_exit.out1         = d_target_h[c].as<float>();
        if (!launch_wide_residual_step(devs[c], p_exit, s_main[c], err) ||
            !gpu_stream_sync(devs[c], s_main[c], err)) {
            return false;
        }
    }
    std::vector<float> h_tmp;
    if (!download_f32(devs[0], d_target_h[0], h_tmp, T * dim, s_main[0], err)) return false;
    check_metric("target_post_norm_h (trunk readout+norm)", compare_f32(h_tmp, ref_target_h), 0.99999, 1e-4);

    // 3b. MTP Megatron entry: TP2 next-token embed + mtp_norm_e/h + TP2 mtp_linear + AR -> mtp_x0
    const uint16_t * emb_ptrs[2] = {back.cards[0].tok_embeddings, back.cards[1].tok_embeddings};
    const int32_t *  nid_ptrs[2] = {d_next_ids[0].as<int32_t>(), d_next_ids[1].as<int32_t>()};
    float *          ne_ptrs[2]  = {d_next_emb[0].as<float>(), d_next_emb[1].as<float>()};
    if (!run_tp2_embed_f32(devs, emb_ptrs, nid_ptrs, T, ne_ptrs, s_main, p2p, 0, err)) return false;
    for (int32_t c = 0; c < 2; ++c) {
        if (!gpu_stream_sync(devs[c], s_main[c], err)) return false;
    }
    if (!download_f32(devs[0], d_next_emb[0], h_tmp, T * dim, s_main[0], err)) return false;
    check_metric("inputs_mtp_next_emb (TP2 embed)", compare_f32(h_tmp, ref_mtp_next_emb), 0.999999, 1e-6);

    const mtp_weights_dev * mtp_ptrs[2] = {&back.cards[0].mtp, &back.cards[1].mtp};
    float *                 scr_ptrs[2] = {d_norm_scr[0].as<float>(), d_norm_scr[1].as<float>()};
    float *                 x0_ptrs[2]  = {d_x0[0].as<float>(), d_x0[1].as<float>()};
    if (!run_tp2_mtp_entry(devs, mtp_ptrs, d_next_emb[0].as<float>(), d_target_h[1].as<float>(),
                           T, scr_ptrs, x0_ptrs, s_main, p2p, 0, err)) {
        return false;
    }
    for (int32_t c = 0; c < 2; ++c) {
        if (!gpu_stream_sync(devs[c], s_main[c], err)) return false;
    }
    if (!download_f32(devs[0], d_x0[0], h_tmp, T * dim, s_main[0], err)) return false;
    check_metric("mtp_x0 (Megatron norms + TP2 linear)", compare_f32(h_tmp, ref_mtp_x0), 0.9999, 1e-3);

    // 3c. MTP Single-Stream Glue + Shortcut MoE + MTP Exit
    for (int32_t c = 0; c < 2; ++c) {
        if (!upload_f32(devs[c], d_attn_out[c], ref_mtp_attn_out, s_main[c], err)) return false;
        // shortcut_in = RMSNorm(x0, mtp.moe.shortcut_norm)
        // res_mid = x0 + attn_out; ffn_in = RMSNorm(res_mid, mtp.ffn_norm)
        if (!launch_rms_norm_f32(devs[c], d_x0[c].as<float>(), back.cards[c].mtp.moe.shortcut_norm,
                                 T, dim, norm_eps, d_sh_in[c].as<float>(), s_main[c], err) ||
            !launch_residual_add_rms_norm_f32(devs[c], d_x0[c].as<float>(), d_attn_out[c].as<float>(), nullptr,
                                              back.cards[c].mtp.ffn_norm, T, dim, norm_eps,
                                              d_res_mid[c].as<float>(), d_ffn_in[c].as<float>(), s_main[c], err) ||
            !gpu_stream_sync(devs[c], s_main[c], err)) {
            return false;
        }
    }

    const float *           m_ffn_in[2] = {d_ffn_in[0].as<float>(), d_ffn_in[1].as<float>()};
    const float *           m_sh_in[2]  = {d_sh_in[0].as<float>(), d_sh_in[1].as<float>()};
    const moe_weights_dev * m_moe[2]    = {&back.cards[0].mtp.moe, &back.cards[1].mtp.moe};
    moe_workspace *         ws_ptrs[2]  = {&ws[0], &ws[1]};
    float *                 routed_p[2] = {d_routed[0].as<float>(), d_routed[1].as<float>()};
    float *                 shared_p[2] = {d_shared[0].as<float>(), d_shared[1].as<float>()};
    if (!run_tp2_latent_moe(devs, m_ffn_in, m_sh_in, m_moe, T, ws_ptrs, routed_p, shared_p,
                            s_side, 1, s_main, 0, p2p, err)) {
        return false;
    }
    for (int32_t c = 0; c < 2; ++c) {
        if (!gpu_stream_sync(devs[c], s_side[c], err) || !gpu_stream_sync(devs[c], s_main[c], err)) {
            return false;
        }
    }

    std::vector<int32_t> got_ids;
    std::vector<float>   got_w;
    if (!download_i32(devs[0], ws[0].d_topk_ids, got_ids, T * moe_top_k, s_side[0], err) ||
        !download_f32_ptr(devs[0], ws[0].d_topk_weights, got_w, T * moe_top_k, s_side[0], err)) {
        return false;
    }
    int32_t id_matches = 0;
    for (size_t i = 0; i < ref_mtp_topk_ids.size(); ++i) {
        if (got_ids[i] == ref_mtp_topk_ids[i]) ++id_matches;
    }
    check_bool("mtp_topk_ids exact match", id_matches == static_cast<int32_t>(ref_mtp_topk_ids.size()),
               std::to_string(id_matches) + "/" + std::to_string(ref_mtp_topk_ids.size()));
    check_metric("mtp_topk_weights", compare_f32(got_w, ref_mtp_topk_w), 0.99999, 1e-3);

    if (!download_f32(devs[0], d_routed[0], h_tmp, T * dim, s_side[0], err)) return false;
    check_metric("mtp_routed_out (MXFP4 TP2 ch=1)", compare_f32(h_tmp, ref_mtp_routed), 0.9995, 0.03);
    if (!download_f32(devs[0], d_shared[0], h_tmp, T * dim, s_main[0], err)) return false;
    check_metric("mtp_shared_out (MXFP8 TP2 ch=0)", compare_f32(h_tmp, ref_mtp_shared), 0.9995, 0.02);

    // MTP Exit: mtp_out = RMSNorm(res_mid + routed_out + shared_out, mtp_norm)
    for (int32_t c = 0; c < 2; ++c) {
        if (!launch_residual_add_rms_norm_f32(devs[c], d_res_mid[c].as<float>(), d_routed[c].as<float>(),
                                              d_shared[c].as<float>(), back.cards[c].mtp.mtp_norm,
                                              T, dim, norm_eps, nullptr, d_mtp_out[c].as<float>(), s_main[c], err) ||
            !gpu_stream_sync(devs[c], s_main[c], err)) {
            return false;
        }
    }
    if (!download_f32(devs[0], d_mtp_out[0], h_tmp, T * dim, s_main[0], err)) return false;
    check_metric("mtp_out (single-stream exit norm)", compare_f32(h_tmp, ref_mtp_out), 0.9995, 0.02);

    // 3d. Output Head (lm_head [262144, 3072] TP2-sharded [131072, 3072]/card):
    // Compute exact BF16 reference logits on GPU for M=4 tokens (target_post_norm_h[0..3]),
    // then verify Q8_0 (M=1 and batched M=4) and Q6_K (M=1 and batched M=4) top-1 match & cos >= 0.9995!
    constexpr int32_t M4 = 4;
    dev_buf d_logits_bf16[2], d_logits_q8_m4[2], d_logits_q8_m1[2], d_logits_q6_m4[2], d_logits_q6_m1[2];
    dev_buf d_head_bf16[2], d_head_q6[2];

    for (int32_t c = 0; c < 2; ++c) {
        if (!d_logits_bf16[c].alloc(devs[c], static_cast<size_t>(M4) * vocab_half * sizeof(float), err) ||
            !d_logits_q8_m4[c].alloc(devs[c], static_cast<size_t>(M4) * vocab_half * sizeof(float), err) ||
            !d_logits_q8_m1[c].alloc(devs[c], static_cast<size_t>(1) * vocab_half * sizeof(float), err) ||
            !d_logits_q6_m4[c].alloc(devs[c], static_cast<size_t>(M4) * vocab_half * sizeof(float), err) ||
            !d_logits_q6_m1[c].alloc(devs[c], static_cast<size_t>(1) * vocab_half * sizeof(float), err) ||
            !d_head_bf16[c].alloc(devs[c], static_cast<size_t>(vocab_half) * dim * sizeof(uint16_t), err) ||
            !d_head_q6[c].alloc(devs[c], static_cast<size_t>(vocab_half) * (dim / q6_k_group) * q6_k_block_bytes, err)) {
            return false;
        }
        const uint8_t * src_head = manifest.ptr(manifest.output_head) +
                                   static_cast<size_t>(c) * vocab_half * dim * sizeof(uint16_t);
        if (!gpu_h2d_async(devs[c], d_head_bf16[c].ptr, src_head,
                           static_cast<size_t>(vocab_half) * dim * sizeof(uint16_t), s_main[c], err) ||
            !gpu_quantize_q6_k(devs[c], d_head_bf16[c].as<uint16_t>(), vocab_half, dim,
                               d_head_q6[c].as<uint8_t>(), s_main[c], err) ||
            !gpu_bf16_to_f16(devs[c], d_head_bf16[c].as<uint16_t>(), d_head_bf16[c].as<uint16_t>(),
                             static_cast<int64_t>(vocab_half) * dim, nullptr, s_main[c], err)) {
            return false;
        }

        // Reference FP16 logits (exact FP32 GEMV over native FP16 converted from BF16)
        if (!launch_linear_f16(devs[c], d_target_h[c].as<float>(), d_head_bf16[c].as<uint16_t>(),
                               vocab_half, dim, M4, d_logits_bf16[c].as<float>(), s_main[c], err, gemm_mode::force_gemv)) {
            return false;
        }
        // Q8_0 lm_head (loaded by box_weights): M=4 batched & M=1
        if (!launch_linear_quant(devs[c], d_target_h[c].as<float>(), back.cards[c].output_head, M4,
                                 d_logits_q8_m4[c].as<float>(), s_main[c], err) ||
            !launch_linear_quant(devs[c], d_target_h[c].as<float>(), back.cards[c].output_head, 1,
                                 d_logits_q8_m1[c].as<float>(), s_main[c], err)) {
            return false;
        }
        // Q6_K lm_head: M=4 batched & M=1
        quant_mat q6_head{d_head_q6[c].as<uint8_t>(), nullptr, nullptr, mat_dtype::q6_k, vocab_half, dim};
        if (!launch_linear_quant(devs[c], d_target_h[c].as<float>(), q6_head, M4,
                                 d_logits_q6_m4[c].as<float>(), s_main[c], err) ||
            !launch_linear_quant(devs[c], d_target_h[c].as<float>(), q6_head, 1,
                                 d_logits_q6_m1[c].as<float>(), s_main[c], err)) {
            return false;
        }
        if (!gpu_stream_sync(devs[c], s_main[c], err)) return false;
    }

    auto gather_full_logits = [&](const dev_buf bufs[2], int32_t M, std::vector<float> & full) -> bool {
        full.resize(static_cast<size_t>(M) * vocab_size);
        std::vector<float> part0, part1;
        if (!download_f32(devs[0], bufs[0], part0, static_cast<size_t>(M) * vocab_half, s_main[0], err) ||
            !download_f32(devs[1], bufs[1], part1, static_cast<size_t>(M) * vocab_half, s_main[1], err)) {
            return false;
        }
        for (int32_t m = 0; m < M; ++m) {
            std::memcpy(full.data() + static_cast<size_t>(m) * vocab_size,
                        part0.data() + static_cast<size_t>(m) * vocab_half, vocab_half * sizeof(float));
            std::memcpy(full.data() + static_cast<size_t>(m) * vocab_size + vocab_half,
                        part1.data() + static_cast<size_t>(m) * vocab_half, vocab_half * sizeof(float));
        }
        return true;
    };

    auto top2_tok = [](const std::vector<float> & logits, int32_t m, int32_t & id1, float & v1, int32_t & id2, float & v2) {
        const float * p = logits.data() + static_cast<size_t>(m) * vocab_size;
        id1 = 0; v1 = -std::numeric_limits<float>::infinity();
        id2 = 0; v2 = -std::numeric_limits<float>::infinity();
        for (int32_t v = 0; v < vocab_size; ++v) {
            const float x = p[v];
            if (x > v1) {
                v2 = v1; id2 = id1;
                v1 = x;  id1 = v;
            } else if (x > v2) {
                v2 = x;  id2 = v;
            }
        }
    };

    std::vector<float> l_bf16, l_q8_m4, l_q8_m1, l_q6_m4, l_q6_m1;
    if (!gather_full_logits(d_logits_bf16, M4, l_bf16) ||
        !gather_full_logits(d_logits_q8_m4, M4, l_q8_m4) ||
        !gather_full_logits(d_logits_q8_m1, 1, l_q8_m1) ||
        !gather_full_logits(d_logits_q6_m4, M4, l_q6_m4) ||
        !gather_full_logits(d_logits_q6_m1, 1, l_q6_m1)) {
        return false;
    }

    std::vector<float> l_bf16_m1(l_bf16.begin(), l_bf16.begin() + vocab_size);
    std::vector<float> l_q8_m4_row0(l_q8_m4.begin(), l_q8_m4.begin() + vocab_size);
    std::vector<float> l_q6_m4_row0(l_q6_m4.begin(), l_q6_m4.begin() + vocab_size);

    check_metric("lm_head Q8_0 M=4 vs BF16 ref", compare_f32(l_q8_m4, l_bf16), 0.9995, 0.02);
    check_metric("lm_head Q8_0 M=1 vs BF16 ref", compare_f32(l_q8_m1, l_bf16_m1), 0.9995, 0.02);
    check_metric("lm_head Q8_0 M=4[0] vs M=1 (batched)", compare_f32(l_q8_m4_row0, l_q8_m1), 0.999999, 1e-6);
    check_metric("lm_head Q6_K M=4 vs BF16 ref", compare_f32(l_q6_m4, l_bf16), 0.9995, 0.04);
    check_metric("lm_head Q6_K M=1 vs BF16 ref", compare_f32(l_q6_m1, l_bf16_m1), 0.9995, 0.04);
    check_metric("lm_head Q6_K M=4[0] vs M=1 (batched)", compare_f32(l_q6_m4_row0, l_q6_m1), 0.999999, 1e-6);

    // Inspect top-1/top-2 margins on 3-layer truncated M1-ref target_post_norm_h:
    for (int32_t m = 0; m < M4; ++m) {
        int32_t r1 = 0, r2 = 0, q8_1 = 0, q8_2 = 0, q6_1 = 0, q6_2 = 0;
        float   rv1 = 0, rv2 = 0, q8v1 = 0, q8v2 = 0, q6v1 = 0, q6v2 = 0;
        top2_tok(l_bf16, m, r1, rv1, r2, rv2);
        top2_tok(l_q8_m4, m, q8_1, q8v1, q8_2, q8v2);
        top2_tok(l_q6_m4, m, q6_1, q6v1, q6_2, q6v2);
        std::printf("    [info] target_h[%d] BF16 top1=%d (%.3f) top2=%d (%.3f) margin=%.4f | Q8 top1=%d | Q6 top1=%d\n",
                    m, r1, rv1, r2, rv2, rv1 - rv2, q8_1, q6_1);
    }

    // Verify exact top-1 match on realistic peaked hidden states (using real tok_embeddings rows of 4 vocab tokens
    // across both TP2 halves: 1234, 45678, 150000, 240000, scaled to match target_post_norm_h norm ~100).
    {
        const int32_t probe_ids[M4] = {1234, 45678, 150000, 240000};
        std::vector<float> h_probe(static_cast<size_t>(M4) * dim);
        const uint16_t * head_cpu = reinterpret_cast<const uint16_t *>(manifest.ptr(manifest.output_head));
        for (int32_t m = 0; m < M4; ++m) {
            const uint16_t * row = head_cpu + static_cast<int64_t>(probe_ids[m]) * dim;
            double sq = 0.0;
            for (int32_t d = 0; d < dim; ++d) {
                const float v = bf16_to_f32(row[d]);
                h_probe[static_cast<size_t>(m) * dim + d] = v;
                sq += static_cast<double>(v) * static_cast<double>(v);
            }
            const float inv = static_cast<float>(50.0 / std::sqrt(std::max(sq, 1e-12)));
            for (int32_t d = 0; d < dim; ++d) {
                h_probe[static_cast<size_t>(m) * dim + d] *= inv;
            }
        }
        for (int32_t c = 0; c < 2; ++c) {
            if (!upload_f32(devs[c], d_target_h[c], h_probe, s_main[c], err)) return false;
            quant_mat q6_head{d_head_q6[c].as<uint8_t>(), nullptr, nullptr, mat_dtype::q6_k, vocab_half, dim};
            if (!launch_linear_f16(devs[c], d_target_h[c].as<float>(), d_head_bf16[c].as<uint16_t>(),
                                   vocab_half, dim, M4, d_logits_bf16[c].as<float>(), s_main[c], err, gemm_mode::force_gemv) ||
                !launch_linear_quant(devs[c], d_target_h[c].as<float>(), back.cards[c].output_head, M4,
                                     d_logits_q8_m4[c].as<float>(), s_main[c], err) ||
                !launch_linear_quant(devs[c], d_target_h[c].as<float>(), back.cards[c].output_head, 1,
                                     d_logits_q8_m1[c].as<float>(), s_main[c], err) ||
                !launch_linear_quant(devs[c], d_target_h[c].as<float>(), q6_head, M4,
                                     d_logits_q6_m4[c].as<float>(), s_main[c], err) ||
                !launch_linear_quant(devs[c], d_target_h[c].as<float>(), q6_head, 1,
                                     d_logits_q6_m1[c].as<float>(), s_main[c], err) ||
                !gpu_stream_sync(devs[c], s_main[c], err)) {
                return false;
            }
        }
        if (!gather_full_logits(d_logits_bf16, M4, l_bf16) ||
            !gather_full_logits(d_logits_q8_m4, M4, l_q8_m4) ||
            !gather_full_logits(d_logits_q8_m1, 1, l_q8_m1) ||
            !gather_full_logits(d_logits_q6_m4, M4, l_q6_m4) ||
            !gather_full_logits(d_logits_q6_m1, 1, l_q6_m1)) {
            return false;
        }
        int32_t q8_top1 = 0, q6_top1 = 0;
        for (int32_t m = 0; m < M4; ++m) {
            int32_t r1 = 0, r2 = 0, q8_1 = 0, q8_2 = 0, q6_1 = 0, q6_2 = 0;
            float   rv1 = 0, rv2 = 0, q8v1 = 0, q8v2 = 0, q6v1 = 0, q6v2 = 0;
            top2_tok(l_bf16, m, r1, rv1, r2, rv2);
            top2_tok(l_q8_m4, m, q8_1, q8v1, q8_2, q8v2);
            top2_tok(l_q6_m4, m, q6_1, q6v1, q6_2, q6v2);
            if (q8_1 == r1) ++q8_top1;
            if (q6_1 == r1) ++q6_top1;
        }
        int32_t r1 = 0, r2 = 0, q8m1 = 0, q6m1 = 0;
        float   rv1 = 0, rv2 = 0, d1 = 0, d2 = 0;
        top2_tok(l_bf16, 0, r1, rv1, r2, rv2);
        top2_tok(l_q8_m1, 0, q8m1, d1, r2, d2);
        top2_tok(l_q6_m1, 0, q6m1, d1, r2, d2);
        check_metric("lm_head Q8_0 peaked M=4 vs BF16", compare_f32(l_q8_m4, l_bf16), 0.9999, 0.01);
        check_metric("lm_head Q6_K peaked M=4 vs BF16", compare_f32(l_q6_m4, l_bf16), 0.9995, 0.03);
        check_bool("lm_head Q8_0 top-1 parity (M=4 + M=1)", q8_top1 == M4 && q8m1 == r1,
                   "M=4: " + std::to_string(q8_top1) + "/4, M=1: " + ((q8m1 == r1) ? "MATCH" : "MISMATCH"));
        check_bool("lm_head Q6_K top-1 parity (M=4 + M=1)", q6_top1 == M4 && q6m1 == r1,
                   "M=4: " + std::to_string(q6_top1) + "/4, M=1: " + ((q6m1 == r1) ? "MATCH" : "MISMATCH"));
    }

    p2p.release();
    for (int32_t c = 0; c < 2; ++c) {
        gpu_stream_destroy(devs[c], s_main[c]);
        gpu_stream_destroy(devs[c], s_side[c]);
    }
    return true;
}

} // namespace

int main(int argc, char ** argv) {
    const std::string model_dir = (argc > 1) ? argv[1] : default_model_dir;
    const std::string ref_dir   = (argc > 2) ? argv[2] : "/path/to/M1-ref";

    std::string err;
    checkpoint_manifest manifest;
    std::printf("Loading manifest from %s...\n", model_dir.c_str());
    if (!load_manifest(model_dir, manifest, err)) {
        std::fprintf(stderr, "FATAL: load_manifest: %s\n", err.c_str());
        return 1;
    }

    // Load Front stage (blocks 0..21) onto Node A GPUs 0+1
    {
        box_weights front;
        load_options opts{};
        opts.role     = stage_role::front;
        opts.pp_split = default_pp_split;
        opts.dev0     = 0;
        opts.dev1     = 1;
        std::printf("Loading Front stage (blocks 0..21) onto GPUs 0+1...\n");
        if (!load_box_weights(manifest, opts, front, err)) {
            std::fprintf(stderr, "FATAL: load Front: %s\n", err.c_str());
            return 1;
        }
        std::printf("Front loaded in %.1f ms (%.2f GiB/card)\n",
                    front.load_ms, static_cast<double>(front.cards[0].used_bytes) / (1024.0 * 1024.0 * 1024.0));

        void * s0 = nullptr;
        if (!gpu_stream_create(0, &s0, err)) {
            std::fprintf(stderr, "FATAL: stream_create: %s\n", err.c_str());
            return 1;
        }
        if (!test_gemv_vs_tc_all_formats(front, manifest, s0, err)) {
            std::fprintf(stderr, "FATAL: test_gemv_vs_tc: %s\n", err.c_str());
            gpu_stream_destroy(0, s0);
            return 1;
        }
        gpu_stream_destroy(0, s0);

        if (!test_front_stage_m1_ref(front, ref_dir, err)) {
            std::fprintf(stderr, "FATAL: test_front_stage: %s\n", err.c_str());
            return 1;
        }
        front.release();
    }

    // Load Back stage (blocks 22..39 + MTP + output_head) onto Node A GPUs 0+1
    {
        box_weights back;
        load_options opts{};
        opts.role     = stage_role::back;
        opts.pp_split = default_pp_split;
        opts.dev0     = 0;
        opts.dev1     = 1;
        std::printf("\nLoading Back stage (blocks 22..39 + MTP + output_head) onto GPUs 0+1...\n");
        if (!load_box_weights(manifest, opts, back, err)) {
            std::fprintf(stderr, "FATAL: load Back: %s\n", err.c_str());
            return 1;
        }
        std::printf("Back loaded in %.1f ms (%.2f GiB/card)\n",
                    back.load_ms, static_cast<double>(back.cards[0].used_bytes) / (1024.0 * 1024.0 * 1024.0));

        if (!test_back_stage_mtp_and_lmhead(manifest, back, ref_dir, err)) {
            std::fprintf(stderr, "FATAL: test_back_stage: %s\n", err.c_str());
            return 1;
        }
        back.release();
    }

    manifest.advise_dontneed_all();

    std::printf("\n========================================\n");
    std::printf("MNFL KERNEL M1A TEST SUMMARY: %d passed, %d failed\n", g_pass, g_fail);
    std::printf("========================================\n");
    return (g_fail == 0) ? 0 : 1;
}
