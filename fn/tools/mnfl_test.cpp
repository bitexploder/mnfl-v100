// MNFL test suite (pure C++17, zero CUDA headers).
// Suites:
// cpu (default): config, manifest, mxfp8, q8, budget
// stage-load: real 2-GPU Node B back-stage weight load + GPU vs CPU parity
// all: cpu + stage-load

#include "fn/fnfl.h"
#include "fn/mnfl/config.h"
#include "fn/mnfl/kernels/dense_gemm.h"
#include "fn/mnfl/kernels/latent_moe.h"
#include "fn/mnfl/kernels/sample.h"
#include "fn/mnfl/loader/manifest.h"
#include "fn/mnfl/loader/quant_gpu.h"
#include "fn/mnfl/loader/weights.h"
#include "fn/mnfl/quant_ref.h"
#include "fn/mnfl/runtime/pace.h"
#include "fn/mnfl/runtime/pipe.h"
#include "fn/mnfl/runtime/pp_link.h"
#include "fn/mnfl/runtime/stage_runner.h"
#include "fn/mnfl/runtime/state_pool.h"
#include "fn/mnfl/runtime/think_budget.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <numeric>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

using namespace fn::mnfl;

namespace {

bool fail(const std::string & msg) {
    std::fprintf(stderr, "FAIL: %s\n", msg.c_str());
    return false;
}

bool test_config() {
    if (nano_layout.num_blocks != 40 || nano_layout.num_gdp != 32 || nano_layout.num_attn != 8 ||
        nano_layout.num_moe != 28 || nano_layout.num_dense != 4 || nano_layout.num_none != 8) {
        return fail("config: block counts mismatch");
    }
    // Check key sublayer->block foldings verified in checkpoint
    if (nano_layout.sublayer_to_block[0] != 0 || nano_layout.sublayer_to_block[1] != 0 ||
        nano_layout.sublayer_to_block[4] != 2 || nano_layout.sublayer_to_block[5] != 3 ||
        nano_layout.sublayer_to_block[6] != 3 || nano_layout.sublayer_to_block[71] != 39) {
        return fail("config: sublayer_to_block mapping mismatch");
    }
    // Verify pp_split=22 counts: front=22 blocks (18 GDP, 4 MQA, 15 MoE, 2 Dense, 5 none);
    // back=18 blocks (14 GDP, 4 MQA, 13 MoE, 2 Dense, 3 none) + MTP (1 MQA, 1 MoE).
    int32_t fg = 0, fa = 0, fm = 0, fd = 0;
    int32_t bg = 0, ba = 0, bm = 0, bd = 0;
    for (int32_t i = 0; i < n_blocks; ++i) {
        const auto & s = nano_layout.blocks[static_cast<size_t>(i)];
        const bool is_back = (i >= default_pp_split);
        (is_back ? (s.mixer == mixer_kind::gdp ? bg : ba) : (s.mixer == mixer_kind::gdp ? fg : fa))++;
        if (s.ffn == ffn_kind::moe) (is_back ? bm : fm)++;
        if (s.ffn == ffn_kind::dense) (is_back ? bd : fd)++;
    }
    if (fg != 18 || fa != 4 || fm != 15 || fd != 2 || bg != 14 || ba != 4 || bm != 13 || bd != 2) {
        return fail("config: pp_split=22 front/back block distribution mismatch");
    }
    std::printf("PASS config: 72 sublayers -> 40 blocks (front 0..21: %dG/%dA/%dE/%dD, back 22..39: %dG/%dA/%dE/%dD + MTP)\n",
                fg, fa, fm, fd, bg, ba, bm, bd);
    return true;
}

bool check_all_mxfp8_scales(const checkpoint_manifest & m, std::string & err) {
    int32_t pairs_checked = 0;
    int64_t scales_checked = 0;
    auto check_pair = [&](const mxfp8_pair_ref & p, const char * label) -> bool {
        const float * sp = reinterpret_cast<const float *>(m.ptr(p.qscale_weight));
        const int64_t n  = static_cast<int64_t>(p.qscale_weight.bytes() / 4);
        for (int64_t i = 0; i < n; ++i) {
            uint8_t e8 = 0;
            if (!mxfp8_scale_to_e8m0(sp[i], e8)) {
                err = std::string("non-pow2 qscale_weight in ") + label + " at idx " + std::to_string(i);
                return false;
            }
        }
        ++pairs_checked;
        scales_checked += n;
        return true;
    };

    for (int32_t b = 0; b < n_blocks; ++b) {
        const auto & blk = m.blocks[static_cast<size_t>(b)];
        if (blk.spec.mixer == mixer_kind::sparse_mqa) {
            if (!check_pair(blk.mqa.wq, "mqa.wq") ||
                !check_pair(blk.mqa.wk, "mqa.wk") ||
                !check_pair(blk.mqa.wv, "mqa.wv") ||
                !check_pair(blk.mqa.wo, "mqa.wo") ||
                !check_pair(blk.mqa.idx_wq_b, "mqa.idx_wq_b")) {
                return false;
            }
        }
        if (blk.spec.ffn == ffn_kind::dense) {
            if (!check_pair(blk.dense.w1, "dense.w1") || !check_pair(blk.dense.w2, "dense.w2")) {
                return false;
            }
        } else if (blk.spec.ffn == ffn_kind::moe) {
            if (!check_pair(blk.moe.shared_w1, "moe.shared_w1") ||
                !check_pair(blk.moe.shared_w2, "moe.shared_w2")) {
                return false;
            }
        }
    }
    if (!check_pair(m.mtp.mtp_linear, "mtp_linear") ||
        !check_pair(m.mtp.mqa.wq, "mtp.mqa.wq") ||
        !check_pair(m.mtp.mqa.wk, "mtp.mqa.wk") ||
        !check_pair(m.mtp.mqa.wv, "mtp.mqa.wv") ||
        !check_pair(m.mtp.mqa.wo, "mtp.mqa.wo") ||
        !check_pair(m.mtp.mqa.idx_wq_b, "mtp.mqa.idx_wq_b") ||
        !check_pair(m.mtp.moe.shared_w1, "mtp.moe.shared_w1") ||
        !check_pair(m.mtp.moe.shared_w2, "mtp.moe.shared_w2")) {
        return false;
    }

    if (pairs_checked != n_mxfp8_linears) {
        err = "checked " + std::to_string(pairs_checked) + " MXFP8 pairs, expected " + std::to_string(n_mxfp8_linears);
        return false;
    }
    std::printf("  verified all %d MXFP8 qscale_weight tensors (%lld power-of-two scales, 0 invalid)\n",
                pairs_checked, static_cast<long long>(scales_checked));
    return true;
}

bool test_manifest(const std::string & model_dir, checkpoint_manifest & m) {
    std::string err;
    if (!load_manifest(model_dir, m, err)) {
        return fail("manifest: " + err);
    }
    if (!check_all_mxfp8_scales(m, err)) {
        return fail("manifest scales: " + err);
    }
    m.advise_dontneed_all();
    std::printf("PASS manifest: %d total (%d vision skipped, %d text mapped, %d U8 MXFP4, %d BF16, %d F32, %d MXFP8 pairs, %.2f GiB shards)\n",
                m.stats.total_tensors, m.stats.vision_skipped, m.stats.text_mapped,
                m.stats.mxfp4_tensors, m.stats.bf16_tensors, m.stats.f32_tensors, m.stats.mxfp8_pairs,
                static_cast<double>(m.stats.total_file_bytes) / (1024.0 * 1024.0 * 1024.0));
    return true;
}

bool test_mxfp8(const checkpoint_manifest & m) {
    // 1. Edge cases: exact E4M3FN encoding + non-pow2 scale rejection.
    uint8_t e8 = 0;
    if (mxfp8_scale_to_e8m0(0.0f, e8) || mxfp8_scale_to_e8m0(-1.0f, e8) || mxfp8_scale_to_e8m0(1.5f, e8)) {
        return fail("mxfp8: failed to reject non-pow2/non-positive scale");
    }
    if (!mxfp8_scale_to_e8m0(1.0f, e8) || e8 != 127 || !mxfp8_scale_to_e8m0(0.0625f, e8) || e8 != 123) {
        return fail("mxfp8: bad E8M0 exponent extraction");
    }
    if (f32_to_e4m3_rne(448.0f) != 0x7e || f32_to_e4m3_rne(999.0f) != 0x7e ||
        f32_to_e4m3_rne(-999.0f) != 0xfe || f32_to_e4m3_rne(0.0f) != 0x00 ||
        std::fabs(e4m3_to_f32(f32_to_e4m3_rne(1.5f)) - 1.5f) > 0.0f) {
        return fail("mxfp8: E4M3FN edge case failure");
    }

    // 2. Real checkpoint round-trip on first 64 rows of mtp_linear [3072, 6144].
    const int64_t rows = 64;
    const int64_t cols = mtp_linear_in;
    const uint16_t * w_bf16 = reinterpret_cast<const uint16_t *>(m.ptr(m.mtp.mtp_linear.weight));
    const float *    sc_f32 = reinterpret_cast<const float *>(m.ptr(m.mtp.mtp_linear.qscale_weight));
    std::vector<uint8_t> fp8(static_cast<size_t>(rows * cols));
    std::vector<uint8_t> e8m0(static_cast<size_t>(rows * (cols / 32)));
    std::string err;
    if (!quantize_mxfp8_cpu(w_bf16, sc_f32, rows, cols, fp8.data(), e8m0.data(), err)) {
        return fail("mxfp8 real mtp_linear: " + err);
    }
    std::vector<float> dq(static_cast<size_t>(rows * cols));
    dequantize_mxfp8_cpu(fp8.data(), e8m0.data(), rows, cols, dq.data());

    // Because mtp_linear was pre-quantized to FP8_E4M3FN with qscale_weight before BF16 export,
    // round-trip error against the BF16 tensor should be near-zero (or tiny BF16-rounding noise).
    double err_sq = 0.0, ref_sq = 0.0;
    for (int64_t i = 0; i < rows * cols; ++i) {
        const double r = static_cast<double>(bf16_to_f32(w_bf16[i]));
        const double d = static_cast<double>(dq[static_cast<size_t>(i)]) - r;
        err_sq += d * d;
        ref_sq += r * r;
    }
    const double rel_l2 = std::sqrt(err_sq / std::max(ref_sq, 1e-30));
    if (rel_l2 > 0.05) {
        return fail("mxfp8 real mtp_linear rel_l2 too high: " + std::to_string(rel_l2));
    }
    m.advise_dontneed_all();
    std::printf("PASS mxfp8: edge cases + real mtp_linear[64x6144] round-trip rel_l2=%.6f\n", rel_l2);
    return true;
}

bool test_q8_q6_mxfp4(const checkpoint_manifest & m) {
    // 1. Q8_0 and Q6_K on 32 real rows of output.weight [262144, 3072].
    const int64_t rows = 32;
    const int64_t cols = dim;
    const uint16_t * src = reinterpret_cast<const uint16_t *>(m.ptr(m.output_head));
    std::vector<uint8_t> q8(static_cast<size_t>(rows * (cols / 32) * 34));
    std::vector<uint8_t> q6(static_cast<size_t>(rows * (cols / 256) * 210));
    std::vector<float> dq8(static_cast<size_t>(cols));
    std::vector<float> dq6(static_cast<size_t>(cols));

    double e8_sq = 0.0, e6_sq = 0.0, r_sq = 0.0;
    for (int64_t r = 0; r < rows; ++r) {
        const uint16_t * row = src + r * cols;
        uint8_t * q8_r = q8.data() + r * (cols / 32) * 34;
        uint8_t * q6_r = q6.data() + r * (cols / 256) * 210;
        quantize_q8_0_row_cpu(row, cols, q8_r);
        quantize_q6_k_row_cpu(row, cols, q6_r);
        dequantize_q8_0_row_cpu(q8_r, cols, dq8.data());
        dequantize_q6_k_row_cpu(q6_r, cols, dq6.data());
        for (int64_t c = 0; c < cols; ++c) {
            const double v = static_cast<double>(bf16_to_f32(row[c]));
            const double d8 = static_cast<double>(dq8[static_cast<size_t>(c)]) - v;
            const double d6 = static_cast<double>(dq6[static_cast<size_t>(c)]) - v;
            e8_sq += d8 * d8;
            e6_sq += d6 * d6;
            r_sq  += v * v;
        }
    }
    const double rel8 = std::sqrt(e8_sq / std::max(r_sq, 1e-30));
    const double rel6 = std::sqrt(e6_sq / std::max(r_sq, 1e-30));
    if (rel8 > 0.015 || rel6 > 0.05) {
        return fail("q8/q6 real output.weight rel_l2 out of bounds: q8=" + std::to_string(rel8) +
                    " q6=" + std::to_string(rel6));
    }

    // 2. MXFP4 decode sanity on real block 3 expert 0 w1 [4096, 768].
    const auto & ex0 = m.blocks[3].moe.experts[0];
    const uint8_t * w1_p = m.ptr(ex0.w1_weight);
    const uint8_t * w1_s = m.ptr(ex0.w1_scale);
    std::vector<float> f4(moe_latent);
    int64_t finite_nz = 0;
    for (int64_t r = 0; r < 16; ++r) {
        dequantize_mxfp4_row_cpu(w1_p + r * mxfp4_w1_cols_u8, w1_s + r * mxfp4_w1_sc_cols, moe_latent, f4.data());
        for (int64_t c = 0; c < moe_latent; ++c) {
            if (!std::isfinite(f4[static_cast<size_t>(c)])) {
                return fail("mxfp4: non-finite decoded weight");
            }
            if (f4[static_cast<size_t>(c)] != 0.0f) ++finite_nz;
        }
    }
    if (finite_nz == 0) {
        return fail("mxfp4: all-zero decoded expert weights");
    }
    m.advise_dontneed_all();
    std::printf("PASS q8: output.weight[32x3072] Q8_0 rel_l2=%.6f, Q6_K rel_l2=%.6f; MXFP4 expert0 finite_nz=%lld/%d\n",
                rel8, rel6, static_cast<long long>(finite_nz), 16 * moe_latent);
    return true;
}

bool test_bundled_mxfp4(const checkpoint_manifest & m) {
    // Repack real checkpoint block 3 expert 0 w1 [4096, 768] (both TP2 row halves [2048, 768])
    // and w2 [768, 4096] (both TP2 col halves [768, 2048]) into bundled 32x32 (544B) tiles,
    // then verify exact bitwise float equality against row-major dequantize_mxfp4_row_cpu!
    const auto & ex0 = m.blocks[3].moe.experts[0];
    const uint8_t * w1_p = m.ptr(ex0.w1_weight);
    const uint8_t * w1_s = m.ptr(ex0.w1_scale);
    const uint8_t * w2_p = m.ptr(ex0.w2_weight);
    const uint8_t * w2_s = m.ptr(ex0.w2_scale);

    std::vector<uint8_t> bundled_w1(mxfp4_w1_expert_bytes);
    std::vector<uint8_t> bundled_w2(mxfp4_w2_expert_bytes);
    std::vector<float>   dec_bun(static_cast<size_t>(moe_local_inter) * moe_latent);
    std::vector<float>   dec_row(static_cast<size_t>(moe_local_inter) * moe_latent);

    int64_t total_checked = 0;
    for (int32_t rank = 0; rank < 2; ++rank) {
        // w1 shard: rows [rank*2048 .. (rank+1)*2048), cols [0 .. 768)
        const int32_t r0 = rank * moe_local_inter;
        pack_mxfp4_bundled_cpu(w1_p + static_cast<size_t>(r0) * mxfp4_w1_cols_u8,
                               w1_s + static_cast<size_t>(r0) * mxfp4_w1_sc_cols,
                               moe_local_inter, moe_latent,
                               mxfp4_w1_cols_u8, mxfp4_w1_sc_cols,
                               bundled_w1.data());
        dequantize_mxfp4_bundled_cpu(bundled_w1.data(), moe_local_inter, moe_latent, dec_bun.data());
        for (int32_t r = 0; r < moe_local_inter; ++r) {
            dequantize_mxfp4_row_cpu(w1_p + static_cast<size_t>(r0 + r) * mxfp4_w1_cols_u8,
                                     w1_s + static_cast<size_t>(r0 + r) * mxfp4_w1_sc_cols,
                                     moe_latent,
                                     dec_row.data() + static_cast<size_t>(r) * moe_latent);
        }
        if (std::memcmp(dec_bun.data(), dec_row.data(), dec_bun.size() * sizeof(float)) != 0) {
            return fail("bundled-mxfp4: w1 rank " + std::to_string(rank) + " bitwise mismatch");
        }
        total_checked += static_cast<int64_t>(dec_bun.size());

        // w2 shard: rows [0 .. 768), cols [rank*2048 .. (rank+1)*2048)
        const int32_t c_u8 = rank * (moe_local_inter / 2);
        const int32_t c_sc = rank * (moe_local_inter / mx_group);
        pack_mxfp4_bundled_cpu(w2_p + c_u8, w2_s + c_sc,
                               moe_latent, moe_local_inter,
                               mxfp4_w2_cols_u8, mxfp4_w2_sc_cols,
                               bundled_w2.data());
        dequantize_mxfp4_bundled_cpu(bundled_w2.data(), moe_latent, moe_local_inter, dec_bun.data());
        for (int32_t r = 0; r < moe_latent; ++r) {
            dequantize_mxfp4_row_cpu(w2_p + static_cast<size_t>(r) * mxfp4_w2_cols_u8 + c_u8,
                                     w2_s + static_cast<size_t>(r) * mxfp4_w2_sc_cols + c_sc,
                                     moe_local_inter,
                                     dec_row.data() + static_cast<size_t>(r) * moe_local_inter);
        }
        if (std::memcmp(dec_bun.data(), dec_row.data(), dec_bun.size() * sizeof(float)) != 0) {
            return fail("bundled-mxfp4: w2 rank " + std::to_string(rank) + " bitwise mismatch");
        }
        total_checked += static_cast<int64_t>(dec_bun.size());
    }

    m.advise_dontneed_all();
    std::printf("PASS bundled-mxfp4: exact bitwise parity across %lld weights (block3 expert0 w1+w2 TP2, %lld B/expert, 0 extra VRAM)\n",
                static_cast<long long>(total_checked), static_cast<long long>(mxfp4_w1_expert_bytes));
    return true;
}

bool test_pipe_overlap() {
    // 1. 2-group PP2 decode pipeline overlap via pipe::core:
    // Slots {A=0, B=1} -> verify exact ordering F(A,0) -> F(B,0) -> E(A,0) -> F(A,1) -> E(B,0) -> F(B,1) -> E(A,1)
    // and assert buffer indices (buf = g & 1) never collide while in flight!
    {
        pipe::core p;
        p.set_writers({0, 1});
        bool buf_busy[2] = {false, false};
        int32_t round[2] = {0, 0};
        std::vector<std::string> trace;

        for (int32_t step = 0; step < 8; ++step) {
            const auto x = p.next();
            if (x.a == pipe::act::begin) {
                if (x.g < 0 || x.g >= 2) return fail("pipe-overlap: bad group id");
                if (buf_busy[x.g]) return fail("pipe-overlap: buffer collision on group " + std::to_string(x.g));
                buf_busy[x.g] = true;
                trace.push_back(std::string("F(") + (x.g == 0 ? "A," : "B,") + std::to_string(round[x.g]) + ")");
            } else if (x.a == pipe::act::end) {
                if (x.g < 0 || x.g >= 2 || !buf_busy[x.g]) {
                    return fail("pipe-overlap: end on idle group " + std::to_string(x.g));
                }
                buf_busy[x.g] = false;
                trace.push_back(std::string("E(") + (x.g == 0 ? "A," : "B,") + std::to_string(round[x.g]) + ")");
                ++round[x.g];
            } else {
                return fail("pipe-overlap: unexpected action in 2-slot decode");
            }
            p.done(x);
        }

        const std::vector<std::string> expected = {
            "F(A,0)", "F(B,0)", "E(A,0)", "F(A,1)", "E(B,0)", "F(B,1)", "E(A,1)", "F(A,2)"
        };
        if (trace != expected) {
            std::string got;
            for (const auto & s : trace) { if (!got.empty()) got += " -> "; got += s; }
            return fail("pipe-overlap: 2-slot ordering mismatch, got: " + got);
        }
    }

    // 2. 4-slot PP2 decode pipeline (2 groups of 2 slots each) verifies batched M=2 + concurrent overlap:
    {
        pipe::core p;
        p.set_writers({0, 1, 2, 3});
        bool buf_busy[2] = {false, false};
        int32_t both_inflight_hits = 0;
        for (int32_t step = 0; step < 12; ++step) {
            const auto x = p.next();
            if (x.a == pipe::act::begin) {
                if (x.members.size() != 2 || buf_busy[x.g]) {
                    return fail("pipe-overlap: 4-slot begin expected 2 members and free buf");
                }
                buf_busy[x.g] = true;
            } else if (x.a == pipe::act::end) {
                if (x.members.size() != 2 || !buf_busy[x.g]) {
                    return fail("pipe-overlap: 4-slot end expected 2 members and busy buf");
                }
                buf_busy[x.g] = false;
            } else {
                return fail("pipe-overlap: unexpected action in 4-slot decode");
            }
            p.done(x);
            if (p.in_flight(0) && p.in_flight(1)) ++both_inflight_hits;
        }
        if (both_inflight_hits < 4) {
            return fail("pipe-overlap: 4-slot pipeline failed to keep both groups concurrently in flight");
        }
    }

    // 3. Double-buffered chunked prefill via pipe::run_double_buffered_prefill (3 chunks: 512, 512, 176):
    {
        bool buf_inflight[2] = {false, false};
        std::vector<std::string> trace;
        const bool ok = pipe::run_double_buffered_prefill(
            1200, 512,
            [&](int32_t cid, int32_t buf, int32_t /*off*/, int32_t /*len*/, bool /*is_last*/) {
                if (buf_inflight[buf]) return false; // buffer collision!
                trace.push_back("F(" + std::to_string(cid) + ",b" + std::to_string(buf) + ")");
                return true;
            },
            [&](int32_t cid, int32_t buf, int32_t /*off*/, int32_t /*len*/, bool /*is_last*/) {
                if (buf_inflight[buf]) return false;
                buf_inflight[buf] = true;
                trace.push_back("S(" + std::to_string(cid) + ",b" + std::to_string(buf) + ")");
                return true;
            },
            [&](int32_t cid, int32_t buf, int32_t /*off*/, int32_t /*len*/, bool /*is_last*/) {
                if (!buf_inflight[buf]) return false;
                buf_inflight[buf] = false;
                trace.push_back("W(" + std::to_string(cid) + ",b" + std::to_string(buf) + ")");
                return true;
            });
        const std::vector<std::string> expected = {
            "F(0,b0)", "S(0,b0)", "F(1,b1)", "W(0,b0)", "S(1,b1)", "F(2,b0)", "W(1,b1)", "S(2,b0)", "W(2,b0)"
        };
        if (!ok || trace != expected || buf_inflight[0] || buf_inflight[1]) {
            std::string got;
            for (const auto & s : trace) { if (!got.empty()) got += " -> "; got += s; }
            return fail("pipe-overlap: double-buffered prefill trace mismatch, got: " + got);
        }

        // Cancellation on chunk 1 Front MUST cleanly drain chunk 0 WaitEnd before returning false!
        int32_t drained = 0;
        const bool cok = pipe::run_double_buffered_prefill(
            1200, 512,
            [&](int32_t cid, int32_t /*buf*/, int32_t, int32_t, bool) { return cid == 0; },
            [&](int32_t /*cid*/, int32_t buf, int32_t, int32_t, bool) { buf_inflight[buf] = true; return true; },
            [&](int32_t /*cid*/, int32_t buf, int32_t, int32_t, bool) {
                buf_inflight[buf] = false;
                ++drained;
                return true;
            });
        if (cok || drained != 1 || buf_inflight[0] || buf_inflight[1]) {
            return fail("pipe-overlap: cancellation failed to drain in-flight chunk 0");
        }
    }

    std::printf("PASS pipe-overlap: 2-slot & 4-slot PP2 pipeline overlap + 3-chunk double-buffered prefill & cancel drain (0 buf collisions)\n");
    return true;
}

bool test_pace_sched() {
    namespace pace = fn::mnfl::runtime::pace;
    // 1. Lone reader whole-chunk: 0% lone-user overhead (2048 rows, all 40 blocks uninterrupted).
    {
        pace::state st;
        st.reset(100, /*is_split=*/false);
        if (st.choose_chunk_rows(8192, 2048, /*writers_active=*/false) != 2048) {
            return fail("pace-sched: lone reader must choose full 2048-token chunk");
        }
        const auto p = st.plan_slice(1000.0, 40, 2048, /*writers_active=*/false, /*is_small_read=*/false);
        if (!p.run_whole || p.blocks != 40) {
            return fail("pace-sched: lone reader must run all 40 blocks uninterrupted");
        }
    }

    // 2. Lone writer zero-overhead + EWMA tracking + 0 overruns.
    {
        pace::state st;
        st.reset(100, /*is_split=*/false);
        st.on_writer_complete(0, 100.0, 18.0);
        st.on_writer_complete(0, 118.0, 18.0);
        st.on_writer_complete(0, 136.0, 18.0);
        if (st.live_units.over != 0 || st.live_units.gaps != 2 || std::abs(st.groups[0].f_hat_ms - 18.0) > 1e-6) {
            return fail("pace-sched: lone writer tracking mismatch");
        }
    }

    // 3. Standalone deadline pacing + small-read fast path + short-append fast path.
    {
        pace::state st;
        st.reset(100, /*is_split=*/false, /*is_back=*/false, /*small_rows=*/512);
        st.observe_slice(1024, 10, 50.0); // ~5.0 ms/block @ 1024 rows
        st.on_writer_complete(0, 1000.0, 20.0); // C=1000, Fhat=20 -> latest_start = 1080
        if (st.choose_chunk_rows(6, 2048, true) != 6) {
            return fail("pace-sched: short append <=8 should keep exact row count");
        }
        if (st.choose_chunk_rows(256, 2048, true) != 256) {
            return fail("pace-sched: small read <=512 should keep exact row count");
        }
        if (st.choose_chunk_rows(4096, 2048, true) != 1024) {
            return fail("pace-sched: bulk read at P=100 should cap chunk at 1024");
        }
        const auto p = st.plan_slice(1005.0, 40, 1024, true, false); // slack = 75 ms
        if (!p.known || p.zero_budget || p.blocks < 10 || p.blocks > 20 || p.reason != pace::slice_reason::budgeted) {
            return fail("pace-sched: standalone budgeted slice unexpected blocks=" + std::to_string(p.blocks));
        }
        // Small read (64 rows, ~0.88 ms/blk -> ~35 ms total <= 75 ms slack) runs whole!
        const auto ps = st.plan_slice(1005.0, 40, 64, true, /*is_small_read=*/true);
        if (!ps.run_whole || ps.blocks != 40 || ps.reason != pace::slice_reason::small) {
            return fail("pace-sched: small read that fits P must run whole");
        }
    }

    // 4. Unequal Front/Back costs on split PP2 x TP2 (host-local C and E phases).
    {
        pace::state st;
        st.reset(100, /*is_split=*/true, /*is_back=*/false);
        st.on_writer_complete(0, 500.0, 12.0, 28.0); // Fhat=12, Bhat=28 -> front_next latest = 500 + 100 - 40 = 560
        const auto p1 = st.plan_slice(510.0, 22, 1024, true, false); // slack = 50 ms
        if (!p1.known || std::abs(p1.slack_ms - 50.0) > 1e-6 || std::string(p1.phase) != "front_next") {
            return fail("pace-sched: split front_next slack/phase mismatch");
        }
        st.on_front_submit(0, 520.0, 12.0); // Back in flight from E=520: e_proj=548 -> min(500+100, 548+100-40) = 600
        const auto p2 = st.plan_slice(525.0, 22, 1024, true, false); // slack = 75 ms
        if (!p2.known || std::abs(p2.slack_ms - 75.0) > 1e-6 || std::string(p2.phase) != "front_after_back") {
            return fail("pace-sched: split front_after_back slack/phase mismatch");
        }
    }

    // 5. Zero / negative slack + 1-slice minimum progress guarantee (starvation-free!).
    {
        pace::state st;
        st.reset(100, /*is_split=*/false);
        st.on_writer_complete(0, 1000.0, 20.0);
        const auto p = st.plan_slice(1150.0, 30, 1024, true, false); // slack = -70 ms
        if (!p.known || !p.zero_budget || p.blocks != 1 || p.reason != pace::slice_reason::minimum) {
            return fail("pace-sched: negative slack must still guarantee 1-block progress");
        }
        fnfl_read_units u{};
        st.account_slice(u, p, 1024, 5.0, true);
        st.on_writer_complete(0, 1175.0, 20.0, -1.0, &u); // gap = 175 > 100 -> over_minimum++
        if (u.over != 1 || u.over_minimum != 1 || std::abs(u.over_ms - 75.0) > 1e-6) {
            return fail("pace-sched: overrun attribution mismatch");
        }
    }

    // 6. Dynamic P updates + join/leave/slot reuse + 8-slot pipe::core (2 groups x 4 slots).
    {
        pace::state st;
        st.reset(100, false);
        if (st.set_pause_ms(5) || st.set_pause_ms(1500) || !st.set_pause_ms(40) || st.pause_ms != 40) {
            return fail("pace-sched: dynamic P validation failed");
        }
        st.on_writer_complete(0, 200.0, 10.0);
        const auto p_tight = st.plan_slice(202.0, 40, 1024, true, false); // slack = 28 ms
        st.set_pause_ms(200);
        const auto p_loose = st.plan_slice(202.0, 40, 1024, true, false); // slack = 188 ms -> capped 170 ms
        if (p_loose.blocks <= p_tight.blocks) {
            return fail("pace-sched: larger P must permit larger slices");
        }
        // Writer leaves -> unknown until new writer joins & completes.
        st.set_group_active(0, false);
        const auto p_lone = st.plan_slice(210.0, 40, 1024, false, false);
        if (!p_lone.run_whole || p_lone.blocks != 40) {
            return fail("pace-sched: after writer leave, reader must resume whole-chunk");
        }
        // 8-slot pipe::core check (2 groups of 4 writers each!).
        pipe::core pc;
        pc.set_writers({0, 1, 2, 3, 4, 5, 6, 7});
        const auto a0 = pc.next();
        if (a0.a != pipe::act::begin || a0.members.size() != 4) {
            return fail("pace-sched: 8-slot pipe::core expected 4 members in group 0");
        }
        pc.done(a0);
        const auto a1 = pc.next();
        if (a1.a != pipe::act::begin || a1.members.size() != 4) {
            return fail("pace-sched: 8-slot pipe::core expected 4 members in group 1");
        }
        pc.done(a1);
        pc.leave(2);
        pc.leave(6);
        // Step pipeline until both groups have ended once so deferred leaves apply cleanly.
        int32_t ended_mask = 0;
        for (int32_t step = 0; step < 6 && ended_mask != 3; ++step) {
            const auto act = pc.next();
            if (act.a == pipe::act::end) ended_mask |= (1 << act.g);
            pc.done(act);
        }
        const auto & g0 = pc.group(0);
        const auto & g1 = pc.group(1);
        if (ended_mask != 3 ||
            std::find(g0.begin(), g0.end(), 2) != g0.end() ||
            std::find(g1.begin(), g1.end(), 6) != g1.end()) {
            return fail("pace-sched: pipe::core leave failed");
        }
    }

    std::printf("PASS pace-sched: lone whole-chunk, standalone & split F/B deadlines, zero-slack progress, dynamic P, small-read, 8-slot pipe\n");
    return true;
}

bool test_budget() {
    auto gib = [](uint64_t b) { return static_cast<double>(b) / (1024.0 * 1024.0 * 1024.0); };
    const auto f22 = compute_stage_vram_budget(/*is_back=*/false, 22, false, false);
    const auto b22 = compute_stage_vram_budget(/*is_back=*/true,  22, false, false);
    const auto b22_q6 = compute_stage_vram_budget(/*is_back=*/true, 22, true, false);
    const auto b22_bf = compute_stage_vram_budget(/*is_back=*/true, 22, false, true);
    const auto f20 = compute_stage_vram_budget(/*is_back=*/false, 20, false, false);
    const auto b20 = compute_stage_vram_budget(/*is_back=*/true,  20, false, false);

    // At pp_split=22 default Q8_0: front ~13.34 GiB/card, back ~13.16 GiB/card (well inside 13.0..13.6 GiB).
    if (gib(f22.total_bytes()) < 12.8 || gib(f22.total_bytes()) > 13.8 ||
        gib(b22.total_bytes()) < 12.8 || gib(b22.total_bytes()) > 13.8) {
        return fail("budget: pp_split=22 total outside expected ~13.1-13.4 GiB/card range");
    }
    std::printf("PASS budget (per-card TP2 weights):\n");
    std::printf("  pp_split=22 front (0..21):       %.3f GiB (MXFP4 %.3f, MXFP8 %.3f, Q8 %.3f, BF16/F32 %.3f, emb %.3f)\n",
                gib(f22.total_bytes()), gib(f22.mxfp4_bytes), gib(f22.mxfp8_bytes),
                gib(f22.q8_or_q6_bytes), gib(f22.bf16_f32_bytes), gib(f22.embed_bytes));
    std::printf("  pp_split=22 back  (22..39+MTP):  %.3f GiB (MXFP4 %.3f, MXFP8 %.3f, Q8 %.3f, BF16/F32 %.3f, emb %.3f, head %.3f)\n",
                gib(b22.total_bytes()), gib(b22.mxfp4_bytes), gib(b22.mxfp8_bytes),
                gib(b22.q8_or_q6_bytes), gib(b22.bf16_f32_bytes), gib(b22.embed_bytes), gib(b22.head_bytes));
    std::printf("  pp_split=22 back (--q6k-head):   %.3f GiB (head %.3f GiB)\n",
                gib(b22_q6.total_bytes()), gib(b22_q6.head_bytes));
    std::printf("  pp_split=22 back (--fp16-gdp):   %.3f GiB\n", gib(b22_bf.total_bytes()));
    std::printf("  pp_split=20 front/back:          %.3f / %.3f GiB\n",
                gib(f20.total_bytes()), gib(b20.total_bytes()));
    return true;
}

bool test_stage_load(const checkpoint_manifest & m, int32_t dev0, int32_t dev1) {
    std::string err;
    gpu_mem_stats pre0{}, pre1{}, post0{}, post1{}, freed0{}, freed1{};
    if (!gpu_mem_info(dev0, pre0, err) || !gpu_mem_info(dev1, pre1, err)) {
        return fail("stage-load pre mem_info: " + err);
    }

    load_options opts{};
    opts.role     = stage_role::back;
    opts.pp_split = default_pp_split;
    opts.dev0     = dev0;
    opts.dev1     = dev1;

    box_weights bw;
    if (!load_box_weights(m, opts, bw, err)) {
        return fail("stage-load load_box_weights: " + err);
    }

    if (!gpu_mem_info(dev0, post0, err) || !gpu_mem_info(dev1, post1, err)) {
        return fail("stage-load post mem_info: " + err);
    }

    // 1. Verify exact arena size matches budget (within 1 MiB alignment padding).
    const auto bud = compute_stage_vram_budget(/*is_back=*/true, opts.pp_split, opts.q6k_head, opts.fp16_gdp);
    for (int32_t r = 0; r < 2; ++r) {
        const uint64_t arena = bw.cards[static_cast<size_t>(r)].arena_bytes;
        if (arena < bud.total_bytes() || (arena - bud.total_bytes()) > 4ULL * 1024ULL * 1024ULL) {
            return fail("stage-load arena bytes mismatch vs budget on card " + std::to_string(r));
        }
    }

    // 2. Spot-check GPU-quantized MXFP8 mtp_linear on both TP2 cards against CPU reference (exact bitwise!).
    {
        const int64_t check_rows = 32;
        const int64_t half_cols  = mtp_linear_in / 2;
        const uint16_t * w_src   = reinterpret_cast<const uint16_t *>(m.ptr(m.mtp.mtp_linear.weight));
        const float *    s_src   = reinterpret_cast<const float *>(m.ptr(m.mtp.mtp_linear.qscale_weight));

        for (int32_t r = 0; r < 2; ++r) {
            std::vector<uint16_t> sub_w(static_cast<size_t>(check_rows * half_cols));
            std::vector<float>    sub_s(static_cast<size_t>(check_rows * (half_cols / 32)));
            for (int64_t i = 0; i < check_rows; ++i) {
                std::memcpy(sub_w.data() + i * half_cols,
                            w_src + i * mtp_linear_in + r * half_cols,
                            static_cast<size_t>(half_cols) * 2ULL);
                std::memcpy(sub_s.data() + i * (half_cols / 32),
                            s_src + i * (mtp_linear_in / 32) + r * (half_cols / 32),
                            static_cast<size_t>(half_cols / 32) * 4ULL);
            }
            std::vector<uint8_t> cpu_fp8(static_cast<size_t>(check_rows * half_cols));
            std::vector<uint8_t> cpu_sc(static_cast<size_t>(check_rows * (half_cols / 32)));
            if (!quantize_mxfp8_cpu(sub_w.data(), sub_s.data(), check_rows, half_cols,
                                    cpu_fp8.data(), cpu_sc.data(), err)) {
                return fail("stage-load cpu mxfp8: " + err);
            }
            std::vector<uint8_t> gpu_fp8(cpu_fp8.size());
            std::vector<uint8_t> gpu_sc(cpu_sc.size());
            const auto & ml = bw.cards[static_cast<size_t>(r)].mtp.mtp_linear;
            const int32_t dev = bw.cards[static_cast<size_t>(r)].dev;
            if (!gpu_d2h_async(dev, gpu_fp8.data(), ml.data, gpu_fp8.size(), nullptr, err) ||
                !gpu_d2h_async(dev, gpu_sc.data(), ml.scale, gpu_sc.size(), nullptr, err) ||
                !gpu_device_sync(dev, err)) {
                return fail("stage-load d2h mxfp8: " + err);
            }
            if (gpu_fp8 != cpu_fp8 || gpu_sc != cpu_sc) {
                return fail("stage-load GPU vs CPU MXFP8 mismatch on mtp_linear rank " + std::to_string(r));
            }
        }
    }

    // 3. Spot-check GPU-quantized planar Q8_0 output_head (16 rows per card) against CPU reference.
    {
        const int64_t check_rows = 16;
        const size_t  row_q8_b   = static_cast<size_t>(dim / 32) * 34;
        const uint16_t * h_src   = reinterpret_cast<const uint16_t *>(m.ptr(m.output_head));
        for (int32_t r = 0; r < 2; ++r) {
            std::vector<uint8_t>  gpu_q8_d(static_cast<size_t>(check_rows * dim));
            std::vector<uint16_t> gpu_q8_s(static_cast<size_t>(check_rows * (dim / 32)));
            std::vector<uint8_t>  cpu_q8(static_cast<size_t>(check_rows) * row_q8_b);
            const auto & cw = bw.cards[static_cast<size_t>(r)];
            if (!gpu_d2h_async(cw.dev, gpu_q8_d.data(), cw.output_head.data, gpu_q8_d.size(), nullptr, err) ||
                !gpu_d2h_async(cw.dev, gpu_q8_s.data(), cw.output_head.scale, gpu_q8_s.size() * 2, nullptr, err) ||
                !gpu_device_sync(cw.dev, err)) {
                return fail("stage-load d2h output_head: " + err);
            }
            for (int64_t i = 0; i < check_rows; ++i) {
                const int64_t glob_row = static_cast<int64_t>(r) * vocab_half + i;
                quantize_q8_0_row_cpu(h_src + glob_row * dim, dim, cpu_q8.data() + static_cast<size_t>(i) * row_q8_b);
                for (int64_t g = 0; g < dim / 32; ++g) {
                    const uint8_t * cblk = cpu_q8.data() + static_cast<size_t>(i) * row_q8_b + static_cast<size_t>(g) * 34;
                    uint16_t csc = 0;
                    std::memcpy(&csc, cblk, 2);
                    const size_t bidx = static_cast<size_t>(i * (dim / 32) + g);
                    if (gpu_q8_s[bidx] != csc || std::memcmp(gpu_q8_d.data() + bidx * 32, cblk + 2, 32) != 0) {
                        return fail("stage-load GPU vs CPU planar Q8_0 bitwise mismatch on output_head rank " + std::to_string(r));
                    }
                }
            }
        }
    }

    const double arena_gib0 = static_cast<double>(bw.cards[0].arena_bytes) / (1024.0 * 1024.0 * 1024.0);
    const double arena_gib1 = static_cast<double>(bw.cards[1].arena_bytes) / (1024.0 * 1024.0 * 1024.0);
    const double delta0     = static_cast<double>(pre0.free_bytes - post0.free_bytes) / (1024.0 * 1024.0 * 1024.0);
    const double delta1     = static_cast<double>(pre1.free_bytes - post1.free_bytes) / (1024.0 * 1024.0 * 1024.0);
    const double load_ms    = bw.load_ms;

    // 4. Clean teardown verification.
    bw.release();
    if (!gpu_device_sync(dev0, err) || !gpu_device_sync(dev1, err) ||
        !gpu_mem_info(dev0, freed0, err) || !gpu_mem_info(dev1, freed1, err)) {
        return fail("stage-load post-release mem_info: " + err);
    }
    const double leaked0 = static_cast<double>(pre0.free_bytes > freed0.free_bytes ? pre0.free_bytes - freed0.free_bytes : 0) /
                           (1024.0 * 1024.0);
    const double leaked1 = static_cast<double>(pre1.free_bytes > freed1.free_bytes ? pre1.free_bytes - freed1.free_bytes : 0) /
                           (1024.0 * 1024.0);

    std::printf("PASS stage-load: back pp_split=%d loaded in %.1f ms | card%d arena=%.3f GiB (VRAM delta=%.3f GiB) | card%d arena=%.3f GiB (VRAM delta=%.3f GiB) | bitwise GPU==CPU MXFP8+Q8_0 | post-release delta=(%.1f, %.1f) MiB\n",
                opts.pp_split, load_ms, dev0, arena_gib0, delta0, dev1, arena_gib1, delta1, leaked0, leaked1);
    return true;
}

bool test_m2a_cpu() {
    // 1. Sample Philox determinism + greedy tie-break + top-k/top-p/min-p + force.
    sample_cands a{}, b{};
    a.n = 4; b.n = 4;
    a.val[0] = 5.0f; a.id[0] = 100;
    a.val[1] = 4.0f; a.id[1] = 200;
    a.val[2] = 3.0f; a.id[2] = 300;
    a.val[3] = 1.0f; a.id[3] = 400;
    b.val[0] = 5.0f; b.id[0] = 131072; // tie with id=100 -> lower id (100) MUST win!
    b.val[1] = 4.5f; b.id[1] = 131073;
    b.val[2] = 2.0f; b.id[2] = 131074;
    b.val[3] = 0.5f; b.id[3] = 131075;

    sample_params gp{};
    gp.temperature = 0.0f;
    if (sample_pick(a, b, gp, 7) != 100) return fail("m2a-cpu: greedy tie-break failed");
    gp.force = 35;
    if (sample_pick(a, b, gp, 7) != 35) return fail("m2a-cpu: forced token failed");

    sample_params sp{};
    sp.temperature = 1.0f;
    sp.top_k       = 4;
    sp.top_p       = 0.9f;
    sp.min_p       = 0.05f;
    sp.seed        = 42;
    sp.request     = 99;
    const int32_t p1 = sample_pick(a, b, sp, 12);
    const int32_t p2 = sample_pick(a, b, sp, 12);
    if (p1 != p2 || p1 < 0) return fail("m2a-cpu: Philox determinism failed");

    // 2. Think budget (Tekken v15 [THINK]=34, [/THINK]=35, [TOOL_CALLS]=9).
    think::config tc{};
    tc.budget = 2;
    std::string err;
    if (!think::check(tc, err)) return fail("m2a-cpu think::check: " + err);
    think::tracker tr;
    tr.reset(tc);
    tr.accept(think::tekken_think_open); // opens reasoning
    if (!tr.reasoning() || tr.forced() != -1) return fail("m2a-cpu think open failed");
    tr.accept(1000);
    tr.accept(1001); // budget 2 spent -> forces [/THINK]=35
    if (tr.forced() != think::tekken_think_close) return fail("m2a-cpu think force [/THINK] failed");
    const auto fa = tr.accept(think::tekken_think_close);
    if (!fa.forced || tr.reasoning()) return fail("m2a-cpu think close transition failed");

    // 3. Pipe 2-group PP2 scheduler self-test.
    std::string prep;
    if (!pipe::self_test(prep)) return fail("m2a-cpu pipe: " + prep);

    // 4. State pool host book + 4x512K VRAM math.
    runtime::slot_book sb;
    sb.init(4, 8192);
    const int32_t ptoks[4] = {1, 2, 3, 4};
    sb.append(0, ptoks, 4);
    if (sb.held(0) != 4 || sb.common_prefix(0, ptoks, 4) != 4) return fail("m2a-cpu slot_book append/prefix failed");
    if (sb.truncate(0, 4)) return fail("m2a-cpu slot_book pure keep should not reset");
    if (!sb.truncate(0, 2) || sb.held(0) != 0) return fail("m2a-cpu slot_book truncate<held should reset");
    // Verify batched-decode MTP invalidation resets cleanly on slot_book::reset.
    sb.slots[0].mtp_has_h       = true;
    sb.slots[0].mtp_n_catchup   = 2;
    sb.slots[0].mtp_cache_valid = false;
    sb.reset(0);
    if (sb.slots[0].mtp_has_h || sb.slots[0].mtp_n_catchup != 0 || !sb.slots[0].mtp_cache_valid) {
        return fail("m2a-cpu slot_book reset failed to restore clean MTP state");
    }

    const auto est_back  = runtime::estimate_pool_vram(true, 22, 4, 524288, true);
    const auto est_front = runtime::estimate_pool_vram(false, 22, 4, 524288, true);
    const double gib_b = static_cast<double>(est_back.total_bytes_per_card()) / (1024.0 * 1024.0 * 1024.0);
    const double gib_f = static_cast<double>(est_front.total_bytes_per_card()) / (1024.0 * 1024.0 * 1024.0);
    if (gib_b > 7.70 || gib_f > 5.40) return fail("m2a-cpu: 4x512K pool VRAM exceeded expected budget");

    std::printf("PASS m2a-cpu: Philox/tie-break/min-p/force | Tekken think_budget | %s | 4x512K pool front=%.2f GiB/card back=%.2f GiB/card\n",
                prep.c_str(), gib_f, gib_b);
    return true;
}

bool test_mnfl8_cpu() {
    // 1. think::tracker::safe_spec_depth edge cases.
    {
        think::tracker tr;
        think::config  cfg{};
        cfg.budget        = -1; // unlimited
        cfg.open_at_start = true;
        tr.reset(cfg);
        if (tr.safe_spec_depth(3) != 3 || tr.safe_spec_depth(1) != 1 || tr.safe_spec_depth(0) != 0) {
            return fail("split-mtp-cpu: unlimited safe_spec_depth mismatch");
        }

        cfg.budget        = 12;
        cfg.open_at_start = true;
        tr.reset(cfg);
        // spent=0, in=true -> rem = 12 - 0 - 1 = 11 -> min(3, 11) = 3
        if (tr.safe_spec_depth(3) != 3) return fail("split-mtp-cpu: safe_spec_depth at spent=0");
        for (int i = 0; i < 9; ++i) tr.accept(100 + i); // spent=9, in=true -> rem=2
        if (tr.safe_spec_depth(3) != 2 || tr.safe_spec_depth(1) != 1) {
            return fail("split-mtp-cpu: safe_spec_depth at spent=9");
        }
        tr.accept(200); // spent=10, in=true -> rem=1
        if (tr.safe_spec_depth(3) != 1) return fail("split-mtp-cpu: safe_spec_depth at spent=10");
        tr.accept(201); // spent=11, in=true -> rem=0
        if (tr.safe_spec_depth(3) != 0) return fail("split-mtp-cpu: safe_spec_depth at spent=11");
        tr.accept(202); // spent=12 -> forced == 35
        if (tr.forced() != think::tekken_think_close || tr.safe_spec_depth(3) != 0) {
            return fail("split-mtp-cpu: safe_spec_depth when forced()");
        }
        tr.accept(think::tekken_think_close); // closes reasoning, spent==12==budget -> still 0!
        if (tr.reasoning() || tr.forced() != -1 || tr.safe_spec_depth(3) != 0) {
            return fail("split-mtp-cpu: safe_spec_depth after budget exhausted");
        }

        // Outside reasoning with remaining budget=2: safe_spec_depth(3) == 2 (worst case: open + 1 tok < budget).
        cfg.budget        = 2;
        cfg.open_at_start = false;
        tr.reset(cfg);
        if (tr.safe_spec_depth(3) != 2) return fail("split-mtp-cpu: safe_spec_depth outside reasoning (rem=2)");
        tr.accept(think::tekken_think_open); // in=true, spent=0 -> rem = 2 - 0 - 1 = 1
        if (tr.safe_spec_depth(3) != 1) return fail("split-mtp-cpu: safe_spec_depth right after [THINK]");
    }

    // 2. pp_link v6 protocol structs, X-HELLO ctx tag, and T <= 8 FP32 boundary sizing.
    {
        if (std::string(runtime::pp_protocol_digest()) != "mnfl-sm70-v6") {
            return fail("split-mtp-cpu: unexpected pp_protocol_digest");
        }
        const std::string tag1m  = runtime::make_pp_hello_model_tag(true, 1048576);
        const std::string tag512 = runtime::make_pp_hello_model_tag(false, 524288);
        if (tag1m.find(":fp8:ctx=1048576") == std::string::npos || tag1m.size() >= 72 ||
            tag512.find(":fp16:ctx=524288") == std::string::npos || tag512.size() >= 72) {
            return fail("split-mtp-cpu: invalid pp_hello model tag: " + tag1m);
        }
        for (int32_t t = 1; t <= 8; ++t) {
            if (runtime::choose_boundary_fmt(t) != runtime::boundary_fmt::f32) {
                return fail("split-mtp-cpu: expected f32 boundary for T <= 8");
            }
        }
        if (runtime::choose_boundary_fmt(9) != runtime::boundary_fmt::f16_e8m0) {
            return fail("split-mtp-cpu: expected f16_e8m0 boundary for T > 8");
        }
        const size_t cap2048  = runtime::boundary_buffer_capacity(2048);
        const size_t need2048 = runtime::boundary_payload_bytes(2048, runtime::boundary_fmt::f16_e8m0) +
                                2048ULL * sizeof(int32_t);
        if (cap2048 < need2048) {
            return fail("split-mtp-cpu: boundary_buffer_capacity(2048) missing prefill token tail");
        }
    }

    // 3. 1M context (4 x 1,048,576 & 8 x 524,288) VRAM plan & >2 GiB int64_t offset arithmetic.
    {
        const auto wb_b       = compute_stage_vram_budget(true, default_pp_split, false, false);
        const auto p4x1m      = runtime::estimate_pool_vram(stage_role::back, default_pp_split, 4, 1048576, true);
        const auto p8x512     = runtime::estimate_pool_vram(stage_role::back, default_pp_split, 8, 524288, true);
        const double gib_4x1m  = static_cast<double>(wb_b.total_bytes() + p4x1m.total_bytes_per_card()) / (1024.0 * 1024.0 * 1024.0);
        const double gib_8x512 = static_cast<double>(wb_b.total_bytes() + p8x512.total_bytes_per_card()) / (1024.0 * 1024.0 * 1024.0);
        if (gib_4x1m >= 31.5 || gib_8x512 >= 31.5) {
            return fail("split-mtp-cpu: 4x1M or 8x512K back VRAM exceeds V100-32GB");
        }
        kernels::sparse_mqa_cache dummy{};
        dummy.max_seqs     = 4;
        dummy.max_seq_len  = 1048576;
        dummy.kv_row_bytes = 1024; // FP16 mtp_cache
        dummy.kv_buf       = reinterpret_cast<uint8_t *>(0x100000ULL);
        dummy.idx_buf      = reinterpret_cast<uint8_t *>(0x100000ULL);
        const int64_t kv_off = static_cast<int64_t>(dummy.kv_seq(3) - dummy.kv_buf) + 1048570LL * 1024LL;
        if (kv_off != (3LL * 1048576LL + 1048570LL) * 1024LL || kv_off <= 0x7fffffffLL) {
            return fail("split-mtp-cpu: 64-bit kv_seq offset overflow");
        }
        std::printf("  1M VRAM check: back 4x1M=%.2f GiB, back 8x512K=%.2f GiB, seq3@1048570 off=%.3f GiB (>2 GiB)\n",
                    gib_4x1m, gib_8x512, static_cast<double>(kv_off) / (1024.0 * 1024.0 * 1024.0));
    }

    // 4. 2-group speculative pipeline state machine: U=8 -> 4 -> 2 -> 1 -> 4 transitions & M*W <= 8 invariant.
    {
        pipe::core pc;
        const std::vector<std::vector<int32_t>> phases = {
            {0, 1, 2, 3, 4, 5, 6, 7}, // 4 + 4 (Joint-4 MTP-1)
            {0, 1, 2, 3},             // 2 + 2 (Joint-2 MTP-3)
            {0, 1},                   // 1 + 1 (Solo MTP-3 overlapped)
            {0},                      // 1 (Solo MTP-3)
            {0, 1, 2, 3},             // 2 + 2 (Joint-2 MTP-3)
        };
        int32_t total_begins = 0, total_ends = 0;
        for (const auto & ph : phases) {
            pc.set_writers(ph);
            for (int step = 0; step < 6; ++step) {
                const pipe::action x = pc.next();
                if (x.a == pipe::act::begin) {
                    const int32_t M     = static_cast<int32_t>(x.members.size());
                    const int32_t max_d = (M <= 2) ? 3 : 1;
                    const int32_t W     = 1 + max_d;
                    if (M < 1 || M > 4 || M * W > 8) {
                        return fail("split-mtp-cpu: pipe group violated M*W <= 8");
                    }
                    ++total_begins;
                    pc.done(x);
                } else if (x.a == pipe::act::end) {
                    ++total_ends;
                    pc.done(x);
                } else {
                    break;
                }
            }
        }
        pc.set_writers({});
        for (int step = 0; step < 4; ++step) {
            const pipe::action x = pc.next();
            if (x.a == pipe::act::end) { ++total_ends; pc.done(x); }
        }
        if (total_begins != total_ends || total_begins < 15) {
            return fail("split-mtp-cpu: pipe begin/end imbalance");
        }
    }

    std::printf("PASS split-mtp-cpu: safe_spec_depth + pp_link v5 + 1M 64-bit offsets + 2-group speculative pipe\n");
    return true;
}

bool test_mnfl9_cpu() {
    using namespace runtime;

    // 1. pace.h fake-clock test for 41-unit split Front+Back slicing (separate Back cost model + 4 ms RPC margin <= P).
    {
        pace::state st;
        st.reset(/*p_ms=*/100, /*split=*/true, /*back=*/false, /*small_rows=*/512);
        double now = 1000.0;
        // Simulate active writer group 0 completing every ~20 ms (F=5 ms, B=8 ms).
        st.on_front_submit(0, now - 8.0, 5.0);
        st.on_writer_complete(0, now, 5.0, 8.0, nullptr);

        // Observe fast Front blocks (~5 ms/blk @ 1024 rows) and heavier deep-context Back blocks (~14 ms/blk @ 1024 rows).
        st.observe_slice(1024, 6, 30.0, /*for_back=*/false);
        st.observe_slice(1024, 3, 42.0, /*for_back=*/true);
        const double front_est = st.estimate_block_ms(1024, /*for_back=*/false);
        const double back_est  = st.estimate_block_ms(1024, /*for_back=*/true);
        if (!(back_est > front_est + 5.0)) {
            return fail("split-pace-cpu: pace.h Back block cost estimator did not stay separate from Front");
        }

        // Walk all 41 units (0..21 Front, 22..39 Back, 40 finish) under P = 100 ms with writers stepping between slices.
        constexpr int32_t n_front = 22, n_back = 18;
        int32_t blk_cursor = 0;
        int32_t front_slices = 0, back_slices = 0;
        double max_back_slice_ms = 0.0;
        while (blk_cursor < n_front + n_back) {
            // Writer completes just before this slice:
            now += 12.0;
            st.on_writer_complete(0, now, 5.0, 8.0, nullptr);
            if (blk_cursor < n_front) {
                const auto p = st.plan_slice(now, n_front - blk_cursor, 1024, /*writers_active=*/true,
                                             /*is_small_read=*/false, /*for_back=*/false, 0.0);
                const int32_t b1 = std::min(n_front, blk_cursor + std::max<int32_t>(1, p.blocks));
                const double  dt = static_cast<double>(b1 - blk_cursor) * 5.0;
                now += dt;
                st.observe_slice(1024, b1 - blk_cursor, dt, /*for_back=*/false);
                blk_cursor = b1;
                ++front_slices;
            } else {
                const int32_t b0 = blk_cursor - n_front;
                const auto    p  = st.plan_slice(now, n_back - b0, 1024, /*writers_active=*/true,
                                                 /*is_small_read=*/false, /*for_back=*/true, 4.0);
                const int32_t b1 = std::min(n_back, b0 + std::max<int32_t>(1, p.blocks));
                const double  dt = static_cast<double>(b1 - b0) * 14.0 + 3.0;
                max_back_slice_ms = std::max(max_back_slice_ms, dt);
                now += dt;
                st.observe_slice(1024, b1 - b0, dt, /*for_back=*/true);
                blk_cursor = n_front + b1;
                ++back_slices;
            }
        }
        if (front_slices < 2 || back_slices < 3 || max_back_slice_ms > 95.0) {
            return fail("split-pace-cpu: 41-unit split slicing failed P=100ms compliance (front=" +
                        std::to_string(front_slices) + " back=" + std::to_string(back_slices) +
                        " max_back_ms=" + std::to_string(max_back_slice_ms) + ")");
        }
    }

    // 2. Milestone anchor-preserving ring eviction test:
    // [4096, 8192, 22569, 25400] + pos=28900, 32000 -> 8192 preserved & best_checkpoint_pos(slot, 9318) == 8192!
    {
        state_pool sp{};
        sp.n_slots = 1;
        sp.book.init(1, 65536);
        sp.checkpoints.resize(1);
        std::vector<int32_t> prompt(32000);
        for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = static_cast<int32_t>((i * 31 + 7) % 50000);
        sp.book.append(0, prompt.data(), static_cast<int32_t>(prompt.size()));

        auto mock_save = [&](int32_t pos) {
            auto & ring = sp.checkpoints[0];
            const int32_t idx = pick_checkpoint_eviction_slot(ring, pos);
            auto & cp = ring[static_cast<size_t>(idx)];
            cp.valid  = true;
            cp.pos    = pos;
            cp.seq    = sp.ckpt_seq++;
            cp.tokens.assign(prompt.begin(), prompt.begin() + pos);
        };
        mock_save(4096);
        mock_save(8192);
        mock_save(22569);
        mock_save(25400);
        mock_save(28900);
        mock_save(32000);

        const int32_t best_9318 = sp.best_checkpoint_pos(0, 9318);
        if (best_9318 != 8192) {
            return fail("split-pace-cpu: expected anchor checkpoint 8192 preserved for target=9318, got " +
                        std::to_string(best_9318));
        }
        const int32_t best_30000 = sp.best_checkpoint_pos(0, 30000);
        if (best_30000 != 28900) {
            return fail("split-pace-cpu: expected recent checkpoint 28900 for target=30000, got " +
                        std::to_string(best_30000));
        }
    }

    std::printf("PASS split-pace-cpu: 41-unit split writer-pause pacing + milestone anchor (8192) checkpoint ring preservation\n");
    return true;
}

bool test_mnfl10_cpu() {
    using namespace runtime;

    // 1. choose_tc_ladder_plan + Host Bit-Exact Scale-Fold Reference (MXFP8, Q8_0, MXFP4).
    {
        // Verify rung progression across M = 1..2048 and N = 256..131072, K = 768..6144.
        const auto p8   = choose_tc_ladder_plan(8, 3072, 3072);
        const auto p16  = choose_tc_ladder_plan(16, 3072, 3072);
        const auto p32  = choose_tc_ladder_plan(32, 3072, 3072);
        const auto p64  = choose_tc_ladder_plan(64, 3072, 3072);
        const auto p128 = choose_tc_ladder_plan(128, 3072, 3072); // 24 tiles at 128x128 -> drops to 64x128 (48 tiles x 2 splits = 96 CTAs)
        const auto p512 = choose_tc_ladder_plan(512, 3072, 3072); // 96 tiles at 128x128 (<54 at 128x256) -> rung 4, splits=1
        const auto p2k  = choose_tc_ladder_plan(2048, 6144, 3072);
        const auto p131 = choose_tc_ladder_plan(32, 131072, 3072);
        const auto psm  = choose_tc_ladder_plan(16, 256, 768);
        if (p8.rung != 0 || p8.bm != 8 || p8.bn != 128 || p8.splits < 2 ||
            p16.rung != 1 || p16.bm != 16 || p16.splits != 4 ||
            p32.rung != 2 || p32.bm != 32 || p32.splits != 4 ||
            p64.rung != 3 || p64.bm != 64 || p64.splits != 4 ||
            p128.rung != 3 || p128.bm != 64 || p128.bn != 128 || p128.splits != 2 ||
            p512.rung != 4 || p512.bm != 128 || p512.bn != 128 || p512.splits != 1 ||
            p2k.rung != 5 || p2k.bm != 128 || p2k.bn != 256 || p2k.splits != 1 ||
            p131.rung != 2 || p131.splits != 1 ||
            psm.rung != 1 || psm.splits != 8) {
            return fail("ladder-cpu: choose_tc_ladder_plan rung/split mismatch");
        }
        // Workspace cap clamps splits cleanly without exceeding max_ws_floats.
        const auto pcap = choose_tc_ladder_plan(64, 3072, 3072, /*max_ws_floats=*/400000);
        if (pcap.splits != 2 || static_cast<int64_t>(pcap.tiles) * pcap.splits * pcap.bm * pcap.bn > 400000) {
            return fail("ladder-cpu: choose_tc_ladder_plan ignored max_ws_floats cap");
        }

        // Helper: exact IEEE-754 FP16 <-> F32 host reference for bit-level scale-fold checks.
        auto f16_to_f32 = [](uint16_t h) -> float {
            const uint32_t s = (static_cast<uint32_t>(h) & 0x8000u) << 16;
            const uint32_t e = (h >> 10) & 0x1fu;
            const uint32_t m = h & 0x03ffu;
            uint32_t       u = 0u;
            if (e == 0u) {
                if (m == 0u) {
                    u = s;
                } else {
                    float v = std::ldexp(static_cast<float>(m), -24);
                    return (s != 0u) ? -v : v;
                }
            } else if (e == 31u) {
                u = s | 0x7f800000u | (m << 13);
            } else {
                u = s | ((e + 112u) << 23) | (m << 13);
            }
            float out = 0.0f;
            std::memcpy(&out, &u, sizeof(out));
            return out;
        };
        auto f32_to_f16_rn = [](float x) -> uint16_t {
            uint32_t u = 0u;
            std::memcpy(&u, &x, sizeof(u));
            const uint16_t sign = static_cast<uint16_t>((u >> 16) & 0x8000u);
            const int32_t  exp  = static_cast<int32_t>((u >> 23) & 0xffu) - 127;
            uint32_t       man  = u & 0x007fffffu;
            if (exp > 15) return static_cast<uint16_t>(sign | 0x7c00u);
            if (exp < -14) {
                if (exp < -24) return sign;
                man |= 0x00800000u;
                const int32_t  sh  = -14 - exp;
                const uint32_t rem = man & ((1u << (sh + 13)) - 1u);
                uint32_t       hm  = man >> (sh + 13);
                const uint32_t half = 1u << (sh + 12);
                if (rem > half || (rem == half && (hm & 1u))) ++hm;
                return static_cast<uint16_t>(sign | hm);
            }
            uint32_t h_exp = static_cast<uint32_t>(exp + 15);
            uint32_t rem   = man & 0x1fffu;
            uint32_t hm    = man >> 13;
            if (rem > 0x1000u || (rem == 0x1000u && (hm & 1u))) {
                ++hm;
                if (hm == 0x0400u) { hm = 0u; ++h_exp; }
            }
            return static_cast<uint16_t>(sign | (h_exp << 10) | hm);
        };
        auto host_byte_perm = [](uint32_t a, uint32_t b, uint32_t sel) -> uint32_t {
            uint8_t src[8] = {
                static_cast<uint8_t>(a & 0xffu), static_cast<uint8_t>((a >> 8) & 0xffu),
                static_cast<uint8_t>((a >> 16) & 0xffu), static_cast<uint8_t>((a >> 24) & 0xffu),
                static_cast<uint8_t>(b & 0xffu), static_cast<uint8_t>((b >> 8) & 0xffu),
                static_cast<uint8_t>((b >> 16) & 0xffu), static_cast<uint8_t>((b >> 24) & 0xffu),
            };
            uint32_t out = 0u;
            for (int i = 0; i < 4; ++i) {
                const uint32_t idx = (sel >> (4 * i)) & 7u;
                out |= static_cast<uint32_t>(src[idx]) << (8 * i);
            }
            return out;
        };

        // 1a. MXFP8 bit-exact scale fold across normal spans (0..28) and extreme span > 29 flush-to-zero.
        const uint8_t remax8 = 135;
        for (int32_t span : {0, 1, 7, 15, 28, 29, 35}) {
            const uint8_t  eg   = static_cast<uint8_t>(remax8 - span);
            const int32_t  diff = static_cast<int32_t>(eg) - static_cast<int32_t>(remax8) + 29;
            const uint32_t e16  = (diff > 0) ? static_cast<uint32_t>(diff) : 0u;
            const float    sch  = f16_to_f32(static_cast<uint16_t>(e16 << 10));
            const float    ws   = std::ldexp(1.0f, static_cast<int32_t>(remax8) - 133);
            for (uint8_t byte : {uint8_t(0x00), uint8_t(0x01), uint8_t(0x38), uint8_t(0x7e), uint8_t(0xfe)}) {
                const uint32_t h2  = (((static_cast<uint32_t>(byte) << 8) >> 1) & 0x3f80u) |
                                     ((static_cast<uint32_t>(byte) << 8) & 0x8000u);
                const float    prod_f = f16_to_f32(static_cast<uint16_t>(h2)) * sch;
                const uint16_t prod16 = f32_to_f16_rn(prod_f);
                const float    got    = f16_to_f32(prod16) * ws;
                const float    ref    = e4m3_to_f32(byte) * std::ldexp(1.0f, static_cast<int32_t>(eg) - 127);
                if (diff <= 0) {
                    if (got != 0.0f) return fail("ladder-cpu: MXFP8 span>=29 should flush cleanly to 0");
                } else if (std::fabs(prod_f) >= std::ldexp(1.0f, -14)) {
                    // Normal FP16 range: power-of-two sch makes fold exact!
                    if (ref != 0.0f && std::fabs(got - ref) > 1e-6f * std::fabs(ref)) {
                        return fail("ladder-cpu: MXFP8 bit-exact scale-fold mismatch");
                    }
                } else {
                    // Subnormal FP16 tail (< 2^-28 of row max): bounded by 0.5 * 2^-24 * ws.
                    if (std::fabs(got - ref) > std::ldexp(1.0f, -24) * ws) {
                        return fail("ladder-cpu: MXFP8 subnormal scale-fold error exceeded 1 FP16 subnormal ULP");
                    }
                }
            }
        }

        // 1b. Q8_0 bit-exact scale fold across signed int8 [-128, 127] and dm.
        {
            const float    dm    = 0.25f;
            const float    rinvd = 256.0f / dm;
            const float    ws    = dm * (1.0f / 256.0f);
            for (float d : {0.25f, 0.03125f, 1e-4f}) {
                const float sch = f16_to_f32(f32_to_f16_rn(d * rinvd));
                for (int32_t q : {-128, -63, -1, 0, 1, 77, 127}) {
                    const float got = f16_to_f32(f32_to_f16_rn(static_cast<float>(q) * sch)) * ws;
                    const float ref = static_cast<float>(q) * d;
                    if (std::fabs(got - ref) > 1e-3f * std::fabs(ref) + 1e-7f) {
                        return fail("ladder-cpu: Q8_0 bit-exact scale-fold mismatch");
                    }
                }
            }
        }

        // 1c. MXFP4 e2m1_h2_unit + row_emax + 0x5410/0x7632 un-interleave incl. E2M1 = +-0.5 subnormal edge!
        {
            static constexpr float kE2M1[16] = {
                0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
                -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
            };
            auto host_e2m1_h2_unit = [&](uint32_t w) -> uint32_t {
                const uint32_t sel = ((w << 4) & 0x0070u) | ((w >> 4) & 0x7000u);
                return host_byte_perm(0x3e3c3800u, 0x46444240u, sel) | ((w << 12) & 0x80008000u);
            };
            // Pack 8 nibbles in {0,4,1,5,2,6,3,7} order -> test nibbles [0..7] = {1(+0.5), 9(-0.5), 7(+6.0), 15(-6.0), 0, 2, 5, 11}.
            const uint8_t nib[8] = {1, 9, 7, 15, 0, 2, 5, 11};
            uint32_t      w_pack = 0u;
            for (int i = 0; i < 8; ++i) {
                w_pack |= static_cast<uint32_t>(nib[i] & 0xfu) << (4 * i);
            }
            const uint8_t remax4 = 140;
            for (int32_t span : {0, 12, 25, 26, 27, 30}) {
                const uint8_t  eg   = static_cast<uint8_t>(remax4 - span);
                const int32_t  diff = static_cast<int32_t>(eg) - static_cast<int32_t>(remax4) + 27;
                const uint32_t e16  = (diff > 0) ? static_cast<uint32_t>(diff) : 0u;
                const float    sch  = f16_to_f32(static_cast<uint16_t>(e16 << 10));
                const float    rsc  = std::ldexp(1.0f, static_cast<int32_t>(remax4) - 139);
                auto scale_h2 = [&](uint32_t h2) -> uint32_t {
                    const uint16_t lo = f32_to_f16_rn(f16_to_f32(static_cast<uint16_t>(h2 & 0xffffu)) * sch);
                    const uint16_t hi = f32_to_f16_rn(f16_to_f32(static_cast<uint16_t>(h2 >> 16)) * sch);
                    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
                };
                const uint32_t h04 = scale_h2(host_e2m1_h2_unit(w_pack));
                const uint32_t h15 = scale_h2(host_e2m1_h2_unit(w_pack >> 4));
                const uint32_t h26 = scale_h2(host_e2m1_h2_unit(w_pack >> 8));
                const uint32_t h37 = scale_h2(host_e2m1_h2_unit(w_pack >> 12));
                const uint32_t out4[4] = {
                    host_byte_perm(h04, h15, 0x5410u),
                    host_byte_perm(h26, h37, 0x5410u),
                    host_byte_perm(h04, h15, 0x7632u),
                    host_byte_perm(h26, h37, 0x7632u),
                };
                for (int i = 0; i < 8; ++i) {
                    const uint16_t h16 = static_cast<uint16_t>((out4[i >> 1] >> (16 * (i & 1))) & 0xffffu);
                    const float    got = f16_to_f32(h16) * rsc;
                    const float    ref = kE2M1[nib[i]] * std::ldexp(1.0f, static_cast<int32_t>(eg) - 127);
                    if (diff <= 0) {
                        if (got != 0.0f) return fail("ladder-cpu: MXFP4 span>=27 should flush to 0");
                    } else if (std::fabs(got - ref) > 1e-6f * std::fabs(ref) + 1e-12f) {
                        return fail("ladder-cpu: MXFP4 e2m1_h2_unit un-interleave/scale-fold mismatch at span=" +
                                    std::to_string(span) + " i=" + std::to_string(i));
                    }
                }
            }
        }
    }

    // 2. partition_moe_expert_counts_5tier across uniform, Zipfian, single-hot-expert, and sparse distributions.
    {
        auto verify_dist = [&](const std::string & name, const std::array<int32_t, moe_n_experts> & counts) -> bool {
            const auto part = partition_moe_expert_counts_5tier(counts.data());
            int32_t    exp_total = 0;
            for (int32_t c : counts) exp_total += c;
            if (part.total_pairs != exp_total) {
                return fail("ladder-cpu 5tier(" + name + "): total_pairs mismatch");
            }
            std::vector<uint8_t> covered(static_cast<size_t>(exp_total), 0);
            std::array<int32_t, moe_n_experts> rem_tiles{};
            const int32_t lo[kMoeNumTiers] = {1, 9, 17, 33, 65};
            const int32_t hi[kMoeNumTiers] = {8, 16, 32, 64, 128};
            int32_t sum_covered = 0;
            for (int32_t t = 0; t < kMoeNumTiers; ++t) {
                const int32_t nt = static_cast<int32_t>(part.tiers[static_cast<size_t>(t)].size());
                if (nt > part.host_grid_y[static_cast<size_t>(t)]) {
                    return fail("ladder-cpu 5tier(" + name + "): tier " + std::to_string(t) + " exceeded host_grid_y");
                }
                for (const auto & task : part.tiers[static_cast<size_t>(t)]) {
                    if (task.count < lo[t] || task.count > hi[t]) {
                        return fail("ladder-cpu 5tier(" + name + "): count out of tier range");
                    }
                    if (t < 4) {
                        ++rem_tiles[static_cast<size_t>(task.expert)];
                        if (rem_tiles[static_cast<size_t>(task.expert)] > 1) {
                            return fail("ladder-cpu 5tier(" + name + "): >1 remainder tile for expert");
                        }
                    }
                    for (int32_t p = task.offset; p < task.offset + task.count; ++p) {
                        if (p < 0 || p >= exp_total || covered[static_cast<size_t>(p)] != 0) {
                            return fail("ladder-cpu 5tier(" + name + "): overlapping/oob pair offset");
                        }
                        covered[static_cast<size_t>(p)] = 1;
                        ++sum_covered;
                    }
                }
            }
            if (sum_covered != exp_total) {
                return fail("ladder-cpu 5tier(" + name + "): uncovered pairs");
            }
            return true;
        };

        // Sparse T=9 (90 pairs)
        std::array<int32_t, moe_n_experts> c_sparse{};
        for (int i = 0; i < 90; ++i) ++c_sparse[static_cast<size_t>((i * 17) % moe_n_experts)];
        if (!verify_dist("sparse_T9", c_sparse)) return false;

        // Single hot expert (2048 pairs on expert 0)
        std::array<int32_t, moe_n_experts> c_hot{};
        c_hot[0] = 2048;
        if (!verify_dist("single_hot_2048", c_hot)) return false;

        // Uniform + boundary remainders (every possible rem in 0..127 + full 128 chunks)
        std::array<int32_t, moe_n_experts> c_edge{};
        for (int e = 0; e < 256; ++e) c_edge[static_cast<size_t>(e)] = e;
        if (!verify_dist("all_remainders_0_255", c_edge)) return false;

        // Zipfian T = 16, 128, 1024, 2048
        for (int32_t T : {16, 128, 1024, 2048}) {
            std::array<int32_t, moe_n_experts> cz{};
            const int32_t pairs = T * moe_top_k;
            for (int32_t p = 0; p < pairs; ++p) {
                const int32_t bucket = (p % 10 < 5) ? (p % 16) : ((p % 10 < 8) ? (16 + (p % 64)) : (p % moe_n_experts));
                ++cz[static_cast<size_t>(bucket)];
            }
            if (!verify_dist("zipf_T" + std::to_string(T), cz)) return false;
        }
    }

    // 3. Fake-Clock writer-pause away-phase + Full 2-Group Writer Cycle + small_read_rows + true gpu_ms tests.
    {
        pace::state st;
        st.reset(/*p_ms=*/100, /*split=*/true, /*back=*/false);
        if (st.small_read_rows != 256) {
            return fail("ladder-cpu: default small_read_rows must be 256");
        }
        // 3a. Verify away-phase deadline min(C + P - Q, E_proj + P - F - B - Q) catches overdue last_c_ms!
        // Group 0 completed at t=100, re-submitted to Back at t=180 (f=10, b=14). Group 1 is ready (f=10 -> Q=10).
        // At now=185: last_c_ms + P - Q = 100 + 100 - 10 = 190 (slack = 5 ms!),
        // whereas old formula in_flight_e_ms + P - F - B = 180 + 100 - 10 - 14 = 256 (slack = 71 ms -> starved past C+P!).
        st.on_writer_complete(0, 100.0, 10.0, 14.0, nullptr);
        st.on_front_submit(0, 180.0, 10.0);
        st.on_writer_complete(1, 175.0, 10.0, 14.0, nullptr);
        const auto p_away = st.plan_slice(185.0, 22, 1024, /*writers_active=*/true, /*is_small_read=*/false);
        if (p_away.tight_group != 0 || std::string(p_away.phase) != "front_after_back" ||
            std::fabs(p_away.slack_ms - 5.0) > 1e-6) {
            return fail("ladder-cpu: writer-pause away-phase deadline mismatch (slack=" + std::to_string(p_away.slack_ms) +
                        " phase=" + std::string(p_away.phase) + ")");
        }

        // 3b. Verify true vrep.gpu_ms keeps b_hat_ms unpolluted (~14 ms) despite 60 ms Front slice wall time!
        pace::state st2;
        st2.reset(100, /*split=*/true, /*back=*/false);
        double t = 0.0;
        for (int r = 0; r < 10; ++r) {
            st2.on_front_submit(0, t, 12.0);
            t += 60.0; // Node A spent 60 ms on Front prefill before harvesting Back's reply
            st2.on_writer_complete(0, t, -1.0, /*true vrep.gpu_ms=*/14.5, nullptr);
        }
        if (std::fabs(st2.groups[0].b_hat_ms - 14.5) > 0.1) {
            return fail("ladder-cpu: b_hat_ms polluted despite true gpu_ms");
        }

        // 3c. Simulate 7 active writers (Group 0: 4 writers, Group 1: 3 writers) stepping BOTH groups every turn
        // beside a paced 1024-row reader with 2 pf_bufs (verifying longest_gap_ms <= P=100ms & non-blocking yield).
        pace::state front_p;
        front_p.reset(100, /*split=*/true, /*back=*/false);
        front_p.observe_slice(1024, 22, 55.0, /*for_back=*/false); // 2.5 ms/blk Front
        fnfl_read_units units{};
        double          now      = 1000.0;
        front_p.on_writer_complete(0, now, 12.0, 14.0, &units);
        front_p.on_writer_complete(1, now + 12.0, 12.0, 14.0, &units);
        now += 24.0;
        int32_t pf_busy = 2; // simulate both pf_buf[0..1] queued on Back -> reader yields non-blocking!
        int32_t yielded_on_full_pf = 0;
        for (int turn = 0; turn < 12; ++turn) {
            // Full 2-group writer turn: BOTH Group 0 and Group 1 complete in one turn!
            front_p.on_front_submit(0, now, 12.0);
            now += 12.0;
            front_p.on_writer_complete(0, now + 2.0, -1.0, 14.0, &units);
            front_p.on_front_submit(1, now + 2.0, 12.0);
            now += 14.0;
            front_p.on_writer_complete(1, now + 2.0, -1.0, 14.0, &units);
            now += 2.0;

            if (pf_busy >= 2) {
                ++yielded_on_full_pf; // non-blocking FNFL_READ_YIELDED while Back drains
                if (turn % 2 == 1) --pf_busy;
                continue;
            }
            const auto pl = front_p.plan_slice(now, 22, 1024, /*writers_active=*/true, /*is_small_read=*/false);
            const double dt = static_cast<double>(pl.blocks) * 2.5;
            now += dt;
            front_p.account_slice(units, pl, 1024, dt, /*writers_active=*/true);
        }
        if (yielded_on_full_pf < 2 || units.longest_gap_ms > 100.0 || units.over != 0) {
            return fail("ladder-cpu: 2-group writer cycle beside reader exceeded P=100ms (longest=" +
                        std::to_string(units.longest_gap_ms) + " over=" + std::to_string(units.over) + ")");
        }
    }

    // 4. Real fn::xchg::link TCP Loopback Decoupled pp_link Test (CUDA_VISIBLE_DEVICES="", 0 GPUs!).
    {
        // Force pure TCP loopback so live RoCE mlx5_0:1 traffic is NEVER touched!
        setenv("UCX_TLS", "tcp,self", 1);
        const uint16_t port = static_cast<uint16_t>(19600 + (static_cast<int32_t>(getpid()) % 2000));

        std::mutex              trace_mu;
        std::vector<char>       trace;
        std::atomic<int32_t>    buf_errors{0};
        std::atomic<int32_t>    ckpt_anchors{0};
        std::atomic<int32_t>    ckpt_turnends{0};
        std::atomic<int32_t>    verify_calls{0};

        auto expected_byte_for_pf = [](int32_t slot, int32_t pos_start) -> uint8_t {
            return static_cast<uint8_t>((pos_start == 0) ? 0xA5u : 0x5Au ^ static_cast<uint8_t>(slot));
        };
        auto expected_byte_for_dec = [](uint8_t gid) -> uint8_t {
            return (gid == 0u) ? 0xC3u : 0x3Cu;
        };

        pp_follower_hooks hooks{};
        hooks.pp_split   = default_pp_split;
        hooks.n_slots    = 4;
        hooks.ctx_slot   = 4096;
        hooks.max_chunk  = 64;
        hooks.fp8_kv     = true;
        hooks.use_graphs = false;
        hooks.n_back_blk = 6;
        hooks.host_only  = true;

        std::atomic<uint8_t> cur_pf_sig{0};
        hooks.reset_slot = [&](int32_t, std::string &) { return true; };
        hooks.truncate_slot = [&](int32_t, int32_t, bool & nr, std::string &) { nr = false; return true; };
        hooks.save_checkpoint_local = [&](int32_t, int32_t, bool is_anchor, std::string &) {
            if (is_anchor) ++ckpt_anchors;
            else ++ckpt_turnends;
            return true;
        };
        hooks.restore_checkpoint = [&](int32_t, int32_t, std::string &) { return true; };
        hooks.run_back_slice_begin = [&](int32_t T, const void * bnd, boundary_fmt fmt, std::string &) {
            const size_t nbytes = boundary_payload_bytes(T, fmt);
            const auto * p      = static_cast<const uint8_t *>(bnd);
            const uint8_t sig   = p[0];
            cur_pf_sig.store(sig);
            for (size_t i = 0; i < nbytes; i += 257) {
                if (p[i] != sig) { ++buf_errors; break; }
            }
            return true;
        };
        hooks.run_back_slice_blocks = [&](int32_t slot, int32_t pos_start, int32_t, int32_t b0, int32_t b1,
                                          std::string &) {
            if (cur_pf_sig.load() != expected_byte_for_pf(slot, pos_start)) {
                ++buf_errors;
            }
            {
                std::lock_guard<std::mutex> lk(trace_mu);
                trace.push_back('B');
            }
            // Brief deterministic sleep so leader's interleaved forward_verify arrives mid-chunk!
            std::this_thread::sleep_for(std::chrono::milliseconds(4 * (b1 - b0)));
            return true;
        };
        hooks.run_back_slice_finish = [&](int32_t, int32_t, const int32_t *, int32_t, bool,
                                          const sample_params &, int64_t, bool, int32_t, bool,
                                          back_step_out & bout, std::string &) {
            bout.token      = 4242;
            bout.best_logit = 9.5f;
            bout.nonfinite  = 0;
            {
                std::lock_guard<std::mutex> lk(trace_mu);
                trace.push_back('F');
            }
            return true;
        };
        hooks.run_verify_full = [&](const wire_ctrl & ctrl, const void * bnd, wire_verify_reply & vrep,
                                    std::string &) {
            const size_t  nbytes = boundary_payload_bytes(ctrl.n_tokens, boundary_fmt::f32);
            const auto *  p      = static_cast<const uint8_t *>(bnd);
            const uint8_t want   = expected_byte_for_dec(ctrl.group_id);
            for (size_t i = 0; i < nbytes; i += 193) {
                if (p[i] != want) { ++buf_errors; break; }
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
            {
                std::lock_guard<std::mutex> lk(trace_mu);
                trace.push_back('V');
            }
            ++verify_calls;
            for (int32_t u = 0; u < ctrl.slot; ++u) {
                vrep.r[u].status   = 0;
                vrep.r[u].next_tok = 100 + ctrl.group_id;
            }
            return true;
        };

        std::string ferr;
        bool        fok = false;
        std::thread fthr([&]() {
            fok = pp_follower_serve_with_hooks(hooks, "127.0.0.1", port, ferr);
        });

        pp_leader   leader;
        std::string lerr;
        if (!leader.connect("127.0.0.1", port, hooks.pp_split, hooks.n_slots, hooks.ctx_slot,
                            hooks.max_chunk, hooks.fp8_kv, lerr, /*host_only=*/true)) {
            if (fthr.joinable()) fthr.join();
            return fail("ladder-cpu tcp loopback connect: " + lerr);
        }

        // Queue 2 decoupled paced_back_chunk reads on pf_buf[0] (anchor save_ckpt=2) & pf_buf[1] (turn_end save_ckpt=1).
        const int32_t      T_pf  = 32;
        const boundary_fmt fmt   = choose_boundary_fmt(T_pf);
        const size_t       pf_nb = boundary_payload_bytes(T_pf, fmt);
        std::memset(leader.pf_buf(0), expected_byte_for_pf(0, 0), pf_nb);
        std::memset(leader.pf_buf(1), expected_byte_for_pf(0, 32), pf_nb);

        pp_inflight_op pf_ops[2];
        pp_paced_chunk_req req0{};
        req0.pbuf               = 0;
        req0.slot               = 0;
        req0.pos_start          = 0;
        req0.n_tokens           = T_pf;
        req0.fmt                = fmt;
        req0.want_logits        = false;
        req0.paced              = true;
        req0.run_whole          = false;
        req0.writer_pause_ms    = 40;
        req0.save_ckpt          = 2; // anchor!
        req0.active_writer_mask = 0x3u;
        if (!leader.paced_back_chunk_begin(req0, pf_ops[0], lerr)) {
            leader.send_shutdown(); fthr.join();
            return fail("ladder-cpu loopback paced_back_chunk_begin(0): " + lerr);
        }

        pp_paced_chunk_req req1 = req0;
        req1.pbuf        = 1;
        req1.pos_start   = 32;
        req1.want_logits = true;
        req1.save_ckpt   = 1; // turn_end!
        if (!leader.paced_back_chunk_begin(req1, pf_ops[1], lerr)) {
            leader.send_shutdown(); fthr.join();
            return fail("ladder-cpu loopback paced_back_chunk_begin(1): " + lerr);
        }

        // Concurrently interleave forward_verify on dec_buf[0] (group 0) & dec_buf[1] (group 1)!
        std::this_thread::sleep_for(std::chrono::milliseconds(3));
        const size_t dec_nb = boundary_payload_bytes(2, boundary_fmt::f32);
        std::memset(leader.dec_buf(0), expected_byte_for_dec(0), dec_nb);
        std::memset(leader.dec_buf(1), expected_byte_for_dec(1), dec_nb);

        pp_verify_req vreq0{};
        vreq0.M = 1; vreq0.W = 2; vreq0.group_id = 0; vreq0.slots[0] = 1; vreq0.rem_gen[0] = 8;
        pp_verify_req vreq1{};
        vreq1.M = 1; vreq1.W = 2; vreq1.group_id = 1; vreq1.slots[0] = 2; vreq1.rem_gen[0] = 8;

        pp_inflight_op vops[2];
        if (!leader.forward_verify_begin(0, vreq0, vops[0], lerr) ||
            !leader.forward_verify_begin(1, vreq1, vops[1], lerr) ||
            !leader.forward_end(vops[0], lerr) ||
            !leader.forward_end(vops[1], lerr)) {
            leader.send_shutdown(); fthr.join();
            return fail("ladder-cpu loopback forward_verify: " + lerr);
        }
        if (vops[0].vrep.gpu_ms <= 0.0f || vops[1].vrep.gpu_ms <= 0.0f ||
            vops[0].vrep.r[0].next_tok != 100 || vops[1].vrep.r[0].next_tok != 101) {
            leader.send_shutdown(); fthr.join();
            return fail("ladder-cpu loopback forward_verify reply/gpu_ms mismatch");
        }

        if (!leader.paced_back_chunk_end(pf_ops[0], lerr) ||
            !leader.paced_back_chunk_end(pf_ops[1], lerr)) {
            leader.send_shutdown(); fthr.join();
            return fail("ladder-cpu loopback paced_back_chunk_end: " + lerr);
        }
        leader.send_shutdown();
        fthr.join();

        if (!fok || buf_errors.load() != 0 || verify_calls.load() != 2 ||
            ckpt_anchors.load() != 1 || ckpt_turnends.load() != 1 ||
            pf_ops[0].rep.back_units.units <= 0 || pf_ops[1].rep.back_units.units <= 0 ||
            pf_ops[1].rep.token != 4242) {
            return fail("ladder-cpu loopback invariants failed (fok=" + std::to_string(fok) +
                        " buf_err=" + std::to_string(buf_errors.load()) +
                        " anchors=" + std::to_string(ckpt_anchors.load()) +
                        " turnends=" + std::to_string(ckpt_turnends.load()) +
                        " u0=" + std::to_string(pf_ops[0].rep.back_units.units) +
                        " u1=" + std::to_string(pf_ops[1].rep.back_units.units) + ")");
        }
        // Verify command-arrival priority: at least one 'V' ran BEFORE the final 'F' (preempted queued Back prefill!).
        int32_t first_v = -1, last_f = -1;
        for (int32_t i = 0; i < static_cast<int32_t>(trace.size()); ++i) {
            if (trace[static_cast<size_t>(i)] == 'V' && first_v < 0) first_v = i;
            if (trace[static_cast<size_t>(i)] == 'F') last_f = i;
        }
        if (first_v < 0 || last_f < 0 || first_v > last_f) {
            return fail("ladder-cpu loopback: forward_verify did not preempt queued Back prefill via back_choice");
        }
    }

    // 5. Claude Code 8,066-Token Mid-History Compaction Replay (state_pool 6-entry anchor-protected ring).
    {
        pace::state p;
        p.reset(100, /*split=*/true, /*back=*/false);

        // Verify BOTH lone and paced choose_chunk_rows hit EXACT 4,096 and 7,680 boundaries!
        for (bool writers : {false, true}) {
            bool    hit4096 = false, hit7680 = false;
            int32_t pos = 0;
            const int32_t target = 12000;
            while (pos < target) {
                const int32_t c = p.choose_chunk_rows(pos, target - pos, 2048, writers);
                if (c <= 0) return fail("ladder-cpu: choose_chunk_rows returned <= 0");
                pos += c;
                if (pos == kAnchorPos0) hit4096 = true;
                if (pos == kAnchorPos1) hit7680 = true;
            }
            if (!hit4096 || !hit7680) {
                return fail("ladder-cpu: choose_chunk_rows missed 4096 or 7680 anchor (writers=" +
                            std::to_string(writers) + ")");
            }
        }

        state_pool sp{};
        sp.n_slots = 1;
        sp.book.init(1, 262144);
        sp.checkpoints.resize(1);
        std::vector<int32_t> sess(252000);
        for (size_t i = 0; i < sess.size(); ++i) sess[i] = static_cast<int32_t>((i * 29 + 13) % 60000);
        sp.book.append(0, sess.data(), static_cast<int32_t>(sess.size()));

        auto mock_save = [&](int32_t pos, bool is_anchor) {
            auto &        ring = sp.checkpoints[0];
            const int32_t idx  = pick_checkpoint_eviction_slot(ring, pos, is_anchor);
            auto &        cp   = ring[static_cast<size_t>(idx)];
            const bool    same = (cp.valid && cp.pos == pos);
            cp.valid           = true;
            cp.is_anchor       = same ? (cp.is_anchor || is_anchor) : is_anchor;
            cp.pos             = pos;
            cp.seq             = sp.ckpt_seq++;
            cp.tokens.assign(sess.begin(), sess.begin() + pos);
        };

        // Simulate 0 -> 252,000 session: anchors at 4,096 & 7,680, followed by 6 deeper turn-ends!
        mock_save(4096, true);
        mock_save(7680, true);
        for (int32_t turn_end : {10420, 15851, 23908, 65000, 140000, 252000}) {
            mock_save(turn_end, false);
        }

        const int32_t hit_8066 = sp.best_checkpoint_pos(0, 8066);
        const int32_t hit_4500 = sp.best_checkpoint_pos(0, 4500);
        if (hit_8066 != 7680 || hit_4500 != 4096) {
            return fail("ladder-cpu: Claude Code compaction replay expected (7680, 4096), got (" +
                        std::to_string(hit_8066) + ", " + std::to_string(hit_4500) + ")");
        }
    }

    std::printf("PASS ladder-cpu: 6-rung ladder + bit-exact scale-fold | 5-tier MoE partition | away+2grp+gpu_ms | real TCP loopback decoupled pp_link | 4096+7680 anchor compaction replay\n");
    return true;
}

bool test_m2a_gpu(const checkpoint_manifest & m, int32_t dev0, int32_t dev1) {
    std::string err;

    // 1. GPU top-64 candidate reduction over full vocab_half=131,072 vs CPU sort (with ties & NaNs!).
    {
        std::vector<float> logits(vocab_half);
        uint32_t rng = 0xabcdef01u;
        auto lcg = [&]() { rng = rng * 1664525u + 1013904223u; return rng; };
        for (int32_t i = 0; i < vocab_half; ++i) {
            logits[static_cast<size_t>(i)] = (static_cast<float>(lcg() >> 8) * (1.0f / 16777216.0f) * 20.0f) - 10.0f;
        }
        logits[5]      = 12.5f;
        logits[99999]  = 12.5f; // tie
        logits[12345]  = std::numeric_limits<float>::quiet_NaN();
        logits[77777]  = std::numeric_limits<float>::infinity();

        void * d_lg = nullptr;
        sample_workspace sws;
        if (!gpu_malloc(dev0, logits.size() * 4ULL, &d_lg, err) ||
            !sws.init(dev0, 1, err) ||
            !gpu_h2d_async(dev0, d_lg, logits.data(), logits.size() * 4ULL, nullptr, err) ||
            !launch_sample_candidates(dev0, static_cast<float *>(d_lg), vocab_half, vocab_half, 1, 64, sws, nullptr, err) ||
            !gpu_device_sync(dev0, err)) {
            gpu_free(dev0, d_lg);
            return fail("m2a-gpu sample: " + err);
        }
        gpu_free(dev0, d_lg);

        std::vector<int32_t> ord;
        ord.reserve(vocab_half);
        int32_t nf = 0;
        for (int32_t i = 0; i < vocab_half; ++i) {
            if (!std::isfinite(logits[static_cast<size_t>(i)])) ++nf;
            if (!std::isnan(logits[static_cast<size_t>(i)])) ord.push_back(i);
        }
        std::partial_sort(ord.begin(), ord.begin() + 64, ord.end(), [&](int32_t i, int32_t j) {
            const float vi = logits[static_cast<size_t>(i)], vj = logits[static_cast<size_t>(j)];
            return vi > vj || (vi == vj && i < j);
        });
        const sample_cands & c = sws.h_out[0];
        if (c.n != 64 || c.nonfinite != nf) {
            return fail("m2a-gpu sample: count/nonfinite mismatch (" + std::to_string(c.n) + ", " + std::to_string(c.nonfinite) + ")");
        }
        for (int32_t j = 0; j < 64; ++j) {
            if (c.id[j] != vocab_half + ord[static_cast<size_t>(j)] || c.val[j] != logits[static_cast<size_t>(ord[static_cast<size_t>(j)])]) {
                return fail("m2a-gpu sample: top-64 mismatch at rank " + std::to_string(j));
            }
        }
        std::printf("PASS m2a-gpu sample: exact bitwise top-64 over vocab_half=%d (nonfinite=%d)\n", vocab_half, c.nonfinite);
    }

    // 2. Real Node B Back-stage 18-block forward (blocks 22..39 + readout + final_norm + Q8_0 lm_head + GPU sample)
    // AND Q8_0 vs Q6_K vs BF16 lm_head cosine/top-1 parity on the real 18-block hidden state!
    {
        gpu_mem_stats pre0{}, pre1{}, freed0{}, freed1{};
        if (!gpu_mem_info(dev0, pre0, err) || !gpu_mem_info(dev1, pre1, err)) return fail("m2a-gpu mem_info: " + err);

        runtime::stage_config scfg{};
        scfg.role      = stage_role::back;
        scfg.pp_split  = default_pp_split;
        scfg.dev0      = dev0;
        scfg.dev1      = dev1;
        scfg.n_slots   = 2;
        scfg.ctx_slot  = 1024;
        scfg.max_chunk = 64;
        scfg.q6k_head  = false; // Q8_0 default
        scfg.fp8_kv    = true;

        runtime::stage_runner back;
        if (!back.init(m, scfg, err)) return fail("m2a-gpu back.init: " + err);

        // Deterministic FP32 streams [T=4, 3, 3072] + 1 incremental decode step [T=1, 3, 3072]
        constexpr int32_t T_pre = 4;
        std::vector<float> h_st(static_cast<size_t>(T_pre + 1) * wide_dim);
        uint32_t rng = 0x55aa33ccu;
        for (size_t i = 0; i < h_st.size(); ++i) {
            rng = rng * 1664525u + 1013904223u;
            h_st[i] = (static_cast<float>(rng >> 8) * (1.0f / 16777216.0f) * 2.0f - 1.0f) * 0.25f;
        }

        sample_params sp{};
        sp.temperature = 0.0f;
        runtime::back_step_out bout1{}, bout2{};
        if (!back.run_back(0, 0, T_pre, h_st.data(), runtime::boundary_fmt::f32, /*want_logits=*/true, sp, T_pre, bout1, err)) {
            return fail("m2a-gpu back.run_back(pre): " + err);
        }
        std::vector<float> h_last(dim);
        if (!back.copy_last_hidden_f32(h_last.data(), err)) return fail("m2a-gpu copy_last_hidden: " + err);

        if (!back.run_back(0, T_pre, 1, h_st.data() + static_cast<size_t>(T_pre) * wide_dim,
                           runtime::boundary_fmt::f32, /*want_logits=*/true, sp, T_pre + 1, bout2, err)) {
            return fail("m2a-gpu back.run_back(step): " + err);
        }
        if (bout1.nonfinite != 0 || bout2.nonfinite != 0 ||
            bout1.token < 0 || bout1.token >= vocab_size ||
            bout2.token < 0 || bout2.token >= vocab_size) {
            return fail("m2a-gpu back forward produced invalid token or nonfinite logits");
        }

        // Compare Q8_0 vs Q6_K vs BF16 lm_head on real h_last across 2048 rows + the top-10 Q8_0 candidates!
        std::vector<int32_t> check_ids;
        for (int32_t i = 0; i < 10 && i < bout1.cands0.n; ++i) check_ids.push_back(bout1.cands0.id[i]);
        for (int32_t i = 0; i < 10 && i < bout1.cands1.n; ++i) check_ids.push_back(bout1.cands1.id[i]);
        for (int32_t i = 0; i < 2048; ++i) check_ids.push_back(i * 127);

        const auto * head_bf16 = reinterpret_cast<const uint16_t *>(m.ptr(m.output_head));
        std::vector<uint8_t> q8_buf((dim / 32) * 34), q6_buf((dim / 256) * 210);
        std::vector<float>   dq8(dim), dq6(dim);
        double dot_bf_q8 = 0, dot_bf_q6 = 0, dot_q8_q6 = 0, n_bf = 0, n_q8 = 0, n_q6 = 0;
        int32_t best_bf = -1, best_q8 = -1, best_q6 = -1;
        double v_bf = -1e30, v_q8 = -1e30, v_q6 = -1e30;

        for (int32_t tid : check_ids) {
            const uint16_t * row = head_bf16 + static_cast<int64_t>(tid) * dim;
            quantize_q8_0_row_cpu(row, dim, q8_buf.data());
            quantize_q6_k_row_cpu(row, dim, q6_buf.data());
            dequantize_q8_0_row_cpu(q8_buf.data(), dim, dq8.data());
            dequantize_q6_k_row_cpu(q6_buf.data(), dim, dq6.data());
            double lb = 0, l8 = 0, l6 = 0;
            for (int32_t d = 0; d < dim; ++d) {
                const double x = static_cast<double>(h_last[static_cast<size_t>(d)]);
                lb += x * static_cast<double>(bf16_to_f32(row[d]));
                l8 += x * static_cast<double>(dq8[static_cast<size_t>(d)]);
                l6 += x * static_cast<double>(dq6[static_cast<size_t>(d)]);
            }
            dot_bf_q8 += lb * l8; dot_bf_q6 += lb * l6; dot_q8_q6 += l8 * l6;
            n_bf += lb * lb; n_q8 += l8 * l8; n_q6 += l6 * l6;
            if (lb > v_bf) { v_bf = lb; best_bf = tid; }
            if (l8 > v_q8) { v_q8 = l8; best_q8 = tid; }
            if (l6 > v_q6) { v_q6 = l6; best_q6 = tid; }
        }
        const double cos_bf_q8 = dot_bf_q8 / (std::sqrt(n_bf) * std::sqrt(n_q8));
        const double cos_bf_q6 = dot_bf_q6 / (std::sqrt(n_bf) * std::sqrt(n_q6));
        const double cos_q8_q6 = dot_q8_q6 / (std::sqrt(n_q8) * std::sqrt(n_q6));

        back.release();
        if (!gpu_device_sync(dev0, err) || !gpu_device_sync(dev1, err) ||
            !gpu_mem_info(dev0, freed0, err) || !gpu_mem_info(dev1, freed1, err)) {
            return fail("m2a-gpu post-release mem_info: " + err);
        }
        if (cos_bf_q8 < 0.999 || cos_bf_q6 < 0.995 || best_q8 != bout1.token) {
            return fail("m2a-gpu lm_head parity failed: cos_q8=" + std::to_string(cos_bf_q8) +
                        " cos_q6=" + std::to_string(cos_bf_q6) + " best_q8=" + std::to_string(best_q8) +
                        " gpu_tok=" + std::to_string(bout1.token));
        }
        std::printf("PASS m2a-gpu back-18blk+head: tok_pre=%d (logit=%.3f) tok_step=%d (0 nonfinite) | lm_head cos BF16/Q8=%.6f BF16/Q6=%.6f Q8/Q6=%.6f | top1 BF16=%d Q8=%d Q6=%d\n",
                    bout1.token, bout1.best_logit, bout2.token,
                    cos_bf_q8, cos_bf_q6, cos_q8_q6, best_bf, best_q8, best_q6);
    }

    return true;
}

bool test_mnfl11_cpu() {
    using namespace runtime;

    // 1. Verify VRAM & Host-RAM budget arithmetic at 4 x 512K (standalone TP2, --mnfl-kv-host).
    {
        const int32_t num_sets = 20600; // ~164,800 rows/layer * 9 layers * 540 B ~= 764 MiB/card
        const auto est = estimate_pool_vram(stage_role::standalone, default_pp_split, 4, 524288,
                                            /*fp8_kv=*/true, /*kv_host=*/true, num_sets);
        const uint64_t exp_host_b = 9ULL * 4ULL * 524288ULL * 528ULL; // 9,965,666,304 B = 9.28125 GiB
        const uint64_t exp_idx_b  = 9ULL * 4ULL * 524288ULL * 132ULL; // 2,491,416,576 B = 2,376 MiB
        if (est.host_kv_bytes != exp_host_b || est.idx_bytes_per_card != exp_idx_b) {
            return fail("mnfl11-cpu: 4x512K host_kv / idx_buf budget mismatch");
        }
        const double hot_mib = static_cast<double>(est.kv_bytes_per_card) / (1024.0 * 1024.0);
        if (hot_mib < 700.0 || hot_mib > 820.0) {
            return fail("mnfl11-cpu: unexpected 4x512K hot-KV VRAM size: " + std::to_string(hot_mib));
        }
        // Resident mode (kv_host=false) must remain 100% unchanged (host_kv_bytes == 0).
        const auto res = estimate_pool_vram(stage_role::standalone, default_pp_split, 4, 131072, true, false, 0);
        if (res.host_kv_bytes != 0ULL) {
            return fail("mnfl11-cpu: resident estimate reported non-zero host_kv_bytes");
        }
    }

    // 2. Host reference simulation of the 8-way set-associative wait-free 2-pass cache:
    //    - Arbitrary non-power-of-2 num_sets = 73 (584 rows)
    //    - Verify 100% hit on repeat working set, 9th+ same-step set collision overflow spill,
    //      O(1) reset_slot epoch invalidation, and restore_checkpoint partial [>= exact_pos] invalidation!
    {
        constexpr int32_t kSets = 73; // non-power-of-2!
        constexpr int32_t kWays = kernels::kv_cache_ways;
        constexpr int32_t kRows = kSets * kWays;
        std::vector<uint64_t> tags(kRows, 0ULL);
        std::vector<uint32_t> pin_gen(kRows, 0u);
        std::array<uint32_t, 8> slot_epoch{};
        slot_epoch.fill(1u);
        uint32_t gen = 1u;

        auto lookup_step = [&](const std::vector<std::pair<int32_t, int32_t>> & keys,
                               int32_t & hits, int32_t & misses, int32_t & overflows) {
            ++gen;
            hits = misses = overflows = 0;
            std::vector<int32_t> phys(keys.size(), -1);
            // Pass 1: probe hits & pin
            for (size_t i = 0; i < keys.size(); ++i) {
                const int32_t  seq  = keys[i].first;
                const int32_t  pos  = keys[i].second;
                const uint64_t tag  = kernels::kv_cache_make_tag_host(seq, slot_epoch[static_cast<size_t>(seq)], pos);
                const int32_t  base = static_cast<int32_t>(kernels::kv_cache_set_hash_host(seq, pos, kSets)) * kWays;
                for (int32_t w = 0; w < kWays; ++w) {
                    if (tags[static_cast<size_t>(base + w)] == tag) {
                        pin_gen[static_cast<size_t>(base + w)] = gen;
                        phys[i] = base + w;
                        ++hits;
                        break;
                    }
                }
            }
            // Pass 2: claim unpinned ways or spill to overflow
            for (size_t i = 0; i < keys.size(); ++i) {
                if (phys[i] >= 0) continue;
                ++misses;
                const int32_t  seq  = keys[i].first;
                const int32_t  pos  = keys[i].second;
                const uint64_t tag  = kernels::kv_cache_make_tag_host(seq, slot_epoch[static_cast<size_t>(seq)], pos);
                const int32_t  base = static_cast<int32_t>(kernels::kv_cache_set_hash_host(seq, pos, kSets)) * kWays;
                int32_t chosen = -1;
                for (int32_t k = 0; k < kWays; ++k) {
                    const int32_t way = base + ((static_cast<int32_t>(gen) + static_cast<int32_t>(i) + k) & 7);
                    if (pin_gen[static_cast<size_t>(way)] != gen) {
                        pin_gen[static_cast<size_t>(way)] = gen;
                        tags[static_cast<size_t>(way)]    = tag;
                        chosen                            = way;
                        break;
                    }
                }
                if (chosen < 0) {
                    chosen = kRows + overflows++;
                }
                phys[i] = chosen;
            }
            // Assert all resolved physical IDs within this step are strictly distinct!
            std::vector<int32_t> sorted = phys;
            std::sort(sorted.begin(), sorted.end());
            for (size_t i = 1; i < sorted.size(); ++i) {
                if (sorted[i] == sorted[i - 1]) {
                    overflows = -999999; // signal fatal duplicate phys bug!
                }
            }
        };

        // 2a. Force 12 distinct keys hashing to the SAME set (verify 8 claim ways + 4 spill to overflow, 0 collisions).
        std::vector<std::pair<int32_t, int32_t>> same_set;
        for (int32_t p = 0; p < 50000 && static_cast<int32_t>(same_set.size()) < 12; ++p) {
            if (kernels::kv_cache_set_hash_host(0, p, kSets) == 17u) {
                same_set.push_back({0, p});
            }
        }
        int32_t h = 0, ms = 0, ov = 0;
        lookup_step(same_set, h, ms, ov);
        if (h != 0 || ms != 12 || ov != 4) {
            return fail("mnfl11-cpu: 12-way same-set spill mismatch (h=" + std::to_string(h) +
                        " m=" + std::to_string(ms) + " ov=" + std::to_string(ov) + ")");
        }
        // Repeat: the 8 cached ways MUST all hit in Pass 1 and stay pinned, while the 4 uncached spill to overflow!
        lookup_step(same_set, h, ms, ov);
        if (h != 8 || ms != 4 || ov != 4) {
            return fail("mnfl11-cpu: Pass-1 pin preservation failed on repeat step");
        }

        // 2b. Partial checkpoint rewind at pos=7680: keep < 7680 warm, invalidate >= 7680!
        std::vector<std::pair<int32_t, int32_t>> ckpt_keys = {
            {1, 100}, {1, 4096}, {1, 7679}, {1, 7680}, {1, 8066}, {1, 524280}
        };
        lookup_step(ckpt_keys, h, ms, ov);
        if (ms != 6 || ov != 0) return fail("mnfl11-cpu: ckpt_keys initial miss mismatch");
        lookup_step(ckpt_keys, h, ms, ov);
        if (h != 6 || ms != 0) return fail("mnfl11-cpu: ckpt_keys warm hit mismatch");
        // Invalidate slot=1, pos >= 7680
        const uint64_t prefix_mask = (1ULL << 63) | (0xFULL << 59) | (0x7FFFFFFFFULL << 24);
        const uint64_t want_prefix = (1ULL << 63) | (1ULL << 59) | (static_cast<uint64_t>(slot_epoch[1]) << 24);
        for (int32_t i = 0; i < kRows; ++i) {
            if ((tags[static_cast<size_t>(i)] & prefix_mask) == want_prefix &&
                static_cast<int32_t>(tags[static_cast<size_t>(i)] & 0xFFFFFFULL) >= 7680) {
                tags[static_cast<size_t>(i)]    = 0ULL;
                pin_gen[static_cast<size_t>(i)] = 0u;
            }
        }
        lookup_step(ckpt_keys, h, ms, ov);
        if (h != 3 || ms != 3) {
            return fail("mnfl11-cpu: restore_checkpoint partial invalidation mismatch (expected 3 hits <7680, 3 misses >=7680)");
        }

        // 2c. O(1) slot reset epoch bump invalidates ALL 6 keys for slot 1 while preserving slot 0!
        ++slot_epoch[1];
        lookup_step(ckpt_keys, h, ms, ov);
        if (h != 0 || ms != 6) {
            return fail("mnfl11-cpu: reset_slot O(1) epoch invalidation failed");
        }
        lookup_step(std::vector<std::pair<int32_t, int32_t>>(same_set.begin(), same_set.begin() + 8), h, ms, ov);
        if (h != 8 || ms != 0) {
            return fail("mnfl11-cpu: reset_slot on slot 1 disturbed slot 0 cached entries");
        }
    }

    std::printf("PASS mnfl11-cpu: 4x512K host-KV budget + 8-way non-pow2 cache + overflow spill + 7680 rewind + O(1) epoch reset\n");
    return true;
}

} // namespace

int main(int argc, char ** argv) {
    std::string mode      = "cpu";
    std::string model_dir = default_model_dir;
    int32_t     dev0      = 0;
    int32_t     dev1      = 1;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--version") {
            std::printf("mnfl-test %s\n", fnfl_build_commit());
            return 0;
        } else if (a == "--model" && i + 1 < argc) {
            model_dir = argv[++i];
        } else if (a == "--dev0" && i + 1 < argc) {
            dev0 = std::atoi(argv[++i]);
        } else if (a == "--dev1" && i + 1 < argc) {
            dev1 = std::atoi(argv[++i]);
        } else if (a == "cpu" || a == "config" || a == "manifest" || a == "mxfp8" ||
                   a == "q8" || a == "bundled-mxfp4" || a == "budget" || a == "m2a-cpu" ||
                   a == "pipe-overlap" || a == "pace-sched" || a == "split-mtp-cpu" || a == "split-pace-cpu" ||
                   a == "ladder-cpu" || a == "m2a-gpu" || a == "stage-load" || a == "all") {
            mode = a;
        } else {
            std::fprintf(stderr, "usage: mnfl-test [cpu|config|manifest|mxfp8|q8|bundled-mxfp4|budget|m2a-cpu|pipe-overlap|pace-sched|split-mtp-cpu|split-pace-cpu|ladder-cpu|m2a-gpu|stage-load|all] [--model DIR] [--dev0 N] [--dev1 N]\n");
            return 2;
        }
    }

    const bool run_config   = (mode == "cpu" || mode == "all" || mode == "config");
    const bool run_manifest = (mode == "cpu" || mode == "all" || mode == "manifest" ||
                               mode == "mxfp8" || mode == "q8" || mode == "bundled-mxfp4" ||
                               mode == "stage-load" || mode == "m2a-gpu");
    const bool run_mxfp8    = (mode == "cpu" || mode == "all" || mode == "mxfp8");
    const bool run_q8       = (mode == "cpu" || mode == "all" || mode == "q8");
    const bool run_bundled  = (mode == "cpu" || mode == "all" || mode == "bundled-mxfp4");
    const bool run_budget   = (mode == "cpu" || mode == "all" || mode == "budget");
    const bool run_m2a_cpu  = (mode == "cpu" || mode == "all" || mode == "m2a-cpu");
    const bool run_pipe_ov  = (mode == "cpu" || mode == "all" || mode == "pipe-overlap");
    const bool run_pace     = (mode == "cpu" || mode == "all" || mode == "pace-sched");
    const bool run_mnfl8    = (mode == "cpu" || mode == "all" || mode == "split-mtp-cpu");
    const bool run_mnfl9    = (mode == "cpu" || mode == "all" || mode == "split-pace-cpu");
    const bool run_mnfl10   = (mode == "cpu" || mode == "all" || mode == "ladder-cpu");
    const bool run_load     = (mode == "all" || mode == "stage-load");
    const bool run_m2a_gpu  = (mode == "all" || mode == "m2a-gpu");

    if (run_config && !test_config()) return 1;
    checkpoint_manifest m;
    if (run_manifest && !test_manifest(model_dir, m)) return 1;
    if (run_mxfp8 && !test_mxfp8(m)) return 1;
    if (run_q8 && !test_q8_q6_mxfp4(m)) return 1;
    if (run_bundled && !test_bundled_mxfp4(m)) return 1;
    if (run_budget && !test_budget()) return 1;
    if (run_m2a_cpu && !test_m2a_cpu()) return 1;
    if (run_pipe_ov && !test_pipe_overlap()) return 1;
    if (run_pace && !test_pace_sched()) return 1;
    if (run_mnfl8 && !test_mnfl8_cpu()) return 1;
    if (run_mnfl9 && !test_mnfl9_cpu()) return 1;
    if (run_mnfl10 && !test_mnfl10_cpu()) return 1;
    if (run_mnfl11 && !test_mnfl11_cpu()) return 1;
    if (run_load && !test_stage_load(m, dev0, dev1)) return 1;
    if (run_m2a_gpu && !test_m2a_gpu(m, dev0, dev1)) return 1;

    return 0;
}
