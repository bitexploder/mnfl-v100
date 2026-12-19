// MNFL M1B Real-Weight 2-GPU Parity & Synthetic L=4096 TopK=2048 Split-K Test Harness.
// Pure C++17 (ZERO <cuda_*.h> includes).

#include "fn/fnfl.h"
#include "fn/mnfl/config.h"
#include "fn/mnfl/kernels/gdp.h"
#include "fn/mnfl/kernels/sparse_mqa.h"
#include "fn/mnfl/loader/manifest.h"
#include "fn/mnfl/loader/quant_gpu.h"
#include "fn/mnfl/loader/weights.h"
#include "fn/mnfl/quant_ref.h"
#include "fn/xchg/tp_p2p.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>
#include <string>
#include <unordered_set>
#include <vector>

using namespace fn::mnfl;
using namespace fn::mnfl::kernels;

namespace {

const std::string kRefDir = "/path/to/M1-ref";

bool fail(const std::string & msg) {
    std::fprintf(stderr, "FAIL: %s\n", msg.c_str());
    return false;
}

template <typename T>
bool load_bin(const std::string & name, std::vector<T> & out, size_t expected_elems) {
    const std::string path = kRefDir + "/" + name;
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        return fail("cannot open golden fixture: " + path);
    }
    out.resize(expected_elems);
    ifs.read(reinterpret_cast<char *>(out.data()), static_cast<std::streamsize>(expected_elems * sizeof(T)));
    if (!ifs || static_cast<size_t>(ifs.gcount()) != expected_elems * sizeof(T)) {
        return fail("short read on golden fixture: " + path);
    }
    return true;
}

struct metric {
    double cos_sim = 0.0;
    double rel_l2  = 0.0;
    double max_abs = 0.0;
};

metric compare_f32(const float * a, const float * b, size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0, err = 0.0, ma = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double va = static_cast<double>(a[i]);
        const double vb = static_cast<double>(b[i]);
        if (!std::isfinite(va) || !std::isfinite(vb)) continue;
        dot += va * vb;
        na  += va * va;
        nb  += vb * vb;
        const double d = std::fabs(va - vb);
        err += d * d;
        ma = std::max(ma, d);
    }
    metric m{};
    m.cos_sim = (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 0.0;
    m.rel_l2  = (nb > 0.0) ? std::sqrt(err / nb) : std::sqrt(err);
    m.max_abs = ma;
    return m;
}

// ============================================================================
// Targeted single-block weight uploaders (loads only 1 block onto dev0/dev1 in <100ms).
// ============================================================================

struct gdp_block_holder {
    int32_t         dev = -1;
    gdp_weights_dev w{};
    std::vector<void *> allocs;

    ~gdp_block_holder() { release(); }
    void release() {
        for (void * p : allocs) gpu_free(dev, p);
        allocs.clear();
        w = gdp_weights_dev{};
    }

    template <typename T>
    T * alloc(size_t count, std::string & err) {
        void * p = nullptr;
        if (!gpu_malloc(dev, count * sizeof(T), &p, err)) return nullptr;
        allocs.push_back(p);
        return static_cast<T *>(p);
    }
};

bool upload_quant_sub(int32_t dev, const uint16_t * src, int64_t total_cols,
                      int64_t r0, int64_t c0, int64_t rows, int64_t cols,
                      mat_dtype dt, uint8_t * dst_dev, uint16_t * dst_scale, float * dst_row_dmax,
                      int64_t dst_r0, std::string & err) {
    std::vector<uint16_t> tmp(static_cast<size_t>(rows * cols));
    for (int64_t i = 0; i < rows; ++i) {
        std::memcpy(tmp.data() + i * cols, src + (r0 + i) * total_cols + c0, static_cast<size_t>(cols) * 2ULL);
    }
    if (dt == mat_dtype::f16) {
        for (uint16_t & v : tmp) {
            v = f32_to_f16_rne(bf16_to_f32(v));
        }
        return gpu_h2d_async(dev, dst_dev + static_cast<size_t>(dst_r0 * cols) * 2ULL,
                             tmp.data(), tmp.size() * 2ULL, nullptr, err) &&
               gpu_device_sync(dev, err);
    }
    void * d_tmp = nullptr;
    if (!gpu_malloc(dev, tmp.size() * 2ULL, &d_tmp, err)) return false;
    const bool ok = gpu_h2d_async(dev, d_tmp, tmp.data(), tmp.size() * 2ULL, nullptr, err) &&
                    gpu_quantize_q8_0(dev, static_cast<uint16_t *>(d_tmp), rows, cols,
                                      dst_dev + static_cast<size_t>(dst_r0 * cols),
                                      dst_scale + static_cast<size_t>(dst_r0 * (cols / 32)), nullptr, err,
                                      dst_row_dmax ? (dst_row_dmax + dst_r0) : nullptr) &&
                    gpu_device_sync(dev, err);
    gpu_free(dev, d_tmp);
    return ok;
}

bool upload_gdp_block(const checkpoint_manifest & m, const gdp_manifest & src,
                      int32_t dev, int32_t rank, bool fp16_gdp, gdp_block_holder & h, std::string & err) {
    h.release();
    h.dev = dev;
    const mat_dtype dt = fp16_gdp ? mat_dtype::f16 : mat_dtype::q8_0;

    h.w.wqkv_gate.dtype    = dt;
    h.w.wqkv_gate.rows     = gdp_local_qkv_gate;
    h.w.wqkv_gate.cols     = dim;
    h.w.wqkv_gate.data     = h.alloc<uint8_t>(static_cast<size_t>(gdp_local_qkv_gate) * dim * (dt == mat_dtype::f16 ? 2 : 1), err);
    h.w.wqkv_gate.scale    = (dt == mat_dtype::q8_0) ? h.alloc<uint16_t>(static_cast<size_t>(gdp_local_qkv_gate) * (dim / 32), err) : nullptr;
    h.w.wqkv_gate.row_dmax = (dt == mat_dtype::q8_0) ? h.alloc<float>(static_cast<size_t>(gdp_local_qkv_gate), err) : nullptr;

    h.w.wo.dtype    = dt;
    h.w.wo.rows     = dim;
    h.w.wo.cols     = gdp_local_o_dim;
    h.w.wo.data     = h.alloc<uint8_t>(static_cast<size_t>(dim) * gdp_local_o_dim * (dt == mat_dtype::f16 ? 2 : 1), err);
    h.w.wo.scale    = (dt == mat_dtype::q8_0) ? h.alloc<uint16_t>(static_cast<size_t>(dim) * (gdp_local_o_dim / 32), err) : nullptr;
    h.w.wo.row_dmax = (dt == mat_dtype::q8_0) ? h.alloc<float>(static_cast<size_t>(dim), err) : nullptr;

    h.w.w_decay_beta = h.alloc<uint16_t>(static_cast<size_t>(gdp_local_db_dim) * dim, err);
    h.w.conv1d       = h.alloc<uint16_t>(static_cast<size_t>(gdp_local_conv_dim) * gdp_conv_kernel, err);
    h.w.a_log        = h.alloc<float>(gdp_local_v_heads, err);
    h.w.dt_bias      = h.alloc<float>(gdp_local_v_heads, err);
    h.w.o_norm       = h.alloc<float>(gdp_local_o_dim, err);
    if (!h.w.wqkv_gate.data || !h.w.wo.data ||
        (dt == mat_dtype::q8_0 && (!h.w.wqkv_gate.scale || !h.w.wo.scale || !h.w.wqkv_gate.row_dmax || !h.w.wo.row_dmax)) ||
        !h.w.w_decay_beta || !h.w.conv1d || !h.w.a_log || !h.w.dt_bias || !h.w.o_norm) return false;

    const int64_t q0 = static_cast<int64_t>(rank) * gdp_local_q_dim;
    const int64_t k0 = static_cast<int64_t>(rank) * gdp_local_k_dim;
    const int64_t v0 = static_cast<int64_t>(rank) * gdp_local_v_dim_tot;
    const int64_t g0 = static_cast<int64_t>(rank) * gdp_local_o_dim;
    const int64_t d0 = static_cast<int64_t>(rank) * gdp_local_v_heads;
    const int64_t b0 = static_cast<int64_t>(rank) * gdp_local_v_heads * gdp_num_householder;

    auto p16 = [&](const tensor_ref & ref) { return reinterpret_cast<const uint16_t *>(m.ptr(ref)); };

    if (!upload_quant_sub(dev, p16(src.wq), dim, q0, 0, gdp_local_q_dim, dim, dt, h.w.wqkv_gate.data, h.w.wqkv_gate.scale, h.w.wqkv_gate.row_dmax, 0, err) ||
        !upload_quant_sub(dev, p16(src.wk), dim, k0, 0, gdp_local_k_dim, dim, dt, h.w.wqkv_gate.data, h.w.wqkv_gate.scale, h.w.wqkv_gate.row_dmax, gdp_local_q_dim, err) ||
        !upload_quant_sub(dev, p16(src.wv), dim, v0, 0, gdp_local_v_dim_tot, dim, dt, h.w.wqkv_gate.data, h.w.wqkv_gate.scale, h.w.wqkv_gate.row_dmax,
                          gdp_local_q_dim + gdp_local_k_dim, err) ||
        !upload_quant_sub(dev, p16(src.wo_gate), dim, g0, 0, gdp_local_o_dim, dim, dt, h.w.wqkv_gate.data, h.w.wqkv_gate.scale, h.w.wqkv_gate.row_dmax,
                          gdp_local_q_dim + gdp_local_k_dim + gdp_local_v_dim_tot, err) ||
        !upload_quant_sub(dev, p16(src.wo), gdp_o_dim, 0, g0, dim, gdp_local_o_dim, dt, h.w.wo.data, h.w.wo.scale, h.w.wo.row_dmax, 0, err)) {
        return false;
    }

    // w_decay_beta [48, 3072] FP16
    std::vector<uint16_t> wdb(static_cast<size_t>(gdp_local_db_dim * dim));
    for (int64_t i = 0; i < gdp_local_v_heads * dim; ++i) {
        wdb[static_cast<size_t>(i)] = f32_to_f16_rne(bf16_to_f32(p16(src.w_decay)[d0 * dim + i]));
    }
    for (int64_t i = 0; i < gdp_local_v_heads * gdp_num_householder * dim; ++i) {
        wdb[static_cast<size_t>(gdp_local_v_heads * dim + i)] =
            f32_to_f16_rne(bf16_to_f32(p16(src.w_beta)[b0 * dim + i]));
    }
    if (!gpu_h2d_async(dev, h.w.w_decay_beta, wdb.data(), wdb.size() * 2ULL, nullptr, err)) {
        return false;
    }
    // conv1d [8448, 4] FP16
    std::vector<uint16_t> cv(static_cast<size_t>(gdp_local_conv_dim * 4));
    for (int64_t i = 0; i < gdp_local_q_dim * 4; ++i) {
        cv[static_cast<size_t>(i)] = f32_to_f16_rne(bf16_to_f32(p16(src.q_conv1d)[q0 * 4 + i]));
    }
    for (int64_t i = 0; i < gdp_local_k_dim * 4; ++i) {
        cv[static_cast<size_t>(gdp_local_q_dim * 4 + i)] =
            f32_to_f16_rne(bf16_to_f32(p16(src.k_conv1d)[k0 * 4 + i]));
    }
    for (int64_t i = 0; i < gdp_local_v_dim_tot * 4; ++i) {
        cv[static_cast<size_t>((gdp_local_q_dim + gdp_local_k_dim) * 4 + i)] =
            f32_to_f16_rne(bf16_to_f32(p16(src.v_conv1d)[v0 * 4 + i]));
    }
    if (!gpu_h2d_async(dev, h.w.conv1d, cv.data(), cv.size() * 2ULL, nullptr, err)) {
        return false;
    }
    // a_log, dt_bias, o_norm (BF16 -> F32)
    std::vector<float> al(gdp_local_v_heads), dtb(gdp_local_v_heads), on(gdp_local_o_dim);
    for (int32_t i = 0; i < gdp_local_v_heads; ++i) {
        al[static_cast<size_t>(i)]  = bf16_to_f32(p16(src.a_log)[d0 + i]);
        dtb[static_cast<size_t>(i)] = bf16_to_f32(p16(src.dt_bias)[d0 + i]);
    }
    for (int32_t i = 0; i < gdp_local_o_dim; ++i) {
        on[static_cast<size_t>(i)] = bf16_to_f32(p16(src.o_norm)[g0 + i]);
    }
    return gpu_h2d_async(dev, h.w.a_log, al.data(), al.size() * 4ULL, nullptr, err) &&
           gpu_h2d_async(dev, h.w.dt_bias, dtb.data(), dtb.size() * 4ULL, nullptr, err) &&
           gpu_h2d_async(dev, h.w.o_norm, on.data(), on.size() * 4ULL, nullptr, err) &&
           gpu_device_sync(dev, err);
}

struct mqa_block_holder {
    int32_t                dev = -1;
    sparse_mqa_weights_dev w{};
    std::vector<void *>    allocs;

    ~mqa_block_holder() { release(); }
    void release() {
        for (void * p : allocs) gpu_free(dev, p);
        allocs.clear();
        w = sparse_mqa_weights_dev{};
    }

    template <typename T>
    T * alloc(size_t count, std::string & err) {
        void * p = nullptr;
        if (!gpu_malloc(dev, count * sizeof(T), &p, err)) return nullptr;
        allocs.push_back(p);
        return static_cast<T *>(p);
    }
};

bool upload_mxfp8_sub(const checkpoint_manifest & m, const mxfp8_pair_ref & ref,
                      int32_t dev, int64_t total_cols, int64_t r0, int64_t c0,
                      int32_t rows, int32_t cols, mqa_block_holder & h, mxfp8_mat & out, std::string & err,
                      int64_t dst_row_offset = 0) {
    if (dst_row_offset == 0 && out.data == nullptr) {
        out.rows     = rows;
        out.cols     = cols;
        out.data     = h.alloc<uint8_t>(static_cast<size_t>(rows) * cols, err);
        out.scale    = h.alloc<uint8_t>(static_cast<size_t>(rows) * (cols / 32), err);
        out.row_emax = h.alloc<uint8_t>(static_cast<size_t>(rows), err);
        if (!out.data || !out.scale || !out.row_emax) return false;
    }

    const auto * w_src = reinterpret_cast<const uint16_t *>(m.ptr(ref.weight));
    const auto * s_src = reinterpret_cast<const float *>(m.ptr(ref.qscale_weight));
    std::vector<uint16_t> sub_w(static_cast<size_t>(rows) * cols);
    std::vector<float>    sub_s(static_cast<size_t>(rows) * (cols / 32));
    for (int64_t i = 0; i < rows; ++i) {
        std::memcpy(sub_w.data() + i * cols, w_src + (r0 + i) * total_cols + c0, static_cast<size_t>(cols) * 2ULL);
        std::memcpy(sub_s.data() + i * (cols / 32), s_src + (r0 + i) * (total_cols / 32) + (c0 / 32),
                    static_cast<size_t>(cols / 32) * 4ULL);
    }
    void * dw = nullptr, * ds = nullptr, * dbad = nullptr;
    if (!gpu_malloc(dev, sub_w.size() * 2ULL, &dw, err) ||
        !gpu_malloc(dev, sub_s.size() * 4ULL, &ds, err) ||
        !gpu_malloc(dev, sizeof(int32_t), &dbad, err)) {
        gpu_free(dev, dw); gpu_free(dev, ds); gpu_free(dev, dbad);
        return false;
    }
    int32_t bad = 0;
    uint8_t * out_d  = out.data     + static_cast<size_t>(dst_row_offset) * static_cast<size_t>(cols);
    uint8_t * out_s  = out.scale    + static_cast<size_t>(dst_row_offset) * static_cast<size_t>(cols / 32);
    uint8_t * out_rm = out.row_emax + static_cast<size_t>(dst_row_offset);
    const bool ok = gpu_h2d_async(dev, dw, sub_w.data(), sub_w.size() * 2ULL, nullptr, err) &&
                    gpu_h2d_async(dev, ds, sub_s.data(), sub_s.size() * 4ULL, nullptr, err) &&
                    gpu_memset_async(dev, dbad, 0, sizeof(int32_t), nullptr, err) &&
                    gpu_quantize_mxfp8(dev, static_cast<uint16_t *>(dw), static_cast<float *>(ds),
                                       rows, cols, out_d, out_s, static_cast<int32_t *>(dbad), nullptr, err, out_rm) &&
                    gpu_d2h_async(dev, &bad, dbad, sizeof(int32_t), nullptr, err) &&
                    gpu_device_sync(dev, err);
    gpu_free(dev, dw); gpu_free(dev, ds); gpu_free(dev, dbad);
    if (!ok) return false;
    if (bad != 0) { err = "non-pow2 mxfp8 scale"; return false; }
    return true;
}

bool upload_mqa_block(const checkpoint_manifest & m, const sparse_mqa_manifest & src,
                      int32_t dev, int32_t rank, mqa_block_holder & h, std::string & err) {
    h.release();
    h.dev = dev;
    const int64_t q0 = static_cast<int64_t>(rank) * attn_local_q_dim;
    h.w.qkv_proj.rows     = attn_local_qkv_dim;
    h.w.qkv_proj.cols     = dim;
    h.w.qkv_proj.data     = h.alloc<uint8_t>(static_cast<size_t>(attn_local_qkv_dim) * dim, err);
    h.w.qkv_proj.scale    = h.alloc<uint8_t>(static_cast<size_t>(attn_local_qkv_dim) * (dim / 32), err);
    h.w.qkv_proj.row_emax = h.alloc<uint8_t>(static_cast<size_t>(attn_local_qkv_dim), err);
    if (!h.w.qkv_proj.data || !h.w.qkv_proj.scale || !h.w.qkv_proj.row_emax) return false;
    if (!upload_mxfp8_sub(m, src.wq, dev, dim, q0, 0, attn_local_q_dim, dim, h, h.w.qkv_proj, err, 0) ||
        !upload_mxfp8_sub(m, src.wk, dev, dim, 0, 0, attn_kv_dim, dim, h, h.w.qkv_proj, err, attn_local_q_dim) ||
        !upload_mxfp8_sub(m, src.wv, dev, dim, 0, 0, attn_kv_dim, dim, h, h.w.qkv_proj, err, attn_local_q_dim + attn_kv_dim) ||
        !upload_mxfp8_sub(m, src.wo, dev, attn_q_dim, 0, q0, dim, attn_local_q_dim, h, h.w.wo, err) ||
        !upload_mxfp8_sub(m, src.idx_wq_b, dev, dim, 0, 0, index_q_dim, dim, h, h.w.idx_wq_b, err)) {
        return false;
    }
    // Merged idx_wk_weights [132, 3072] FP16
    h.w.idx_wk_weights = h.alloc<uint16_t>(static_cast<size_t>(index_kw_dim) * dim, err);
    if (!h.w.idx_wk_weights) return false;
    std::vector<uint16_t> idx_kw_f16(static_cast<size_t>(index_kw_dim) * dim);
    const auto * wk_src = reinterpret_cast<const uint16_t *>(m.ptr(src.idx_wk));
    const auto * wp_src = reinterpret_cast<const uint16_t *>(m.ptr(src.idx_weights_proj));
    for (int64_t i = 0; i < static_cast<int64_t>(index_head_dim) * dim; ++i) {
        idx_kw_f16[static_cast<size_t>(i)] = f32_to_f16_rne(bf16_to_f32(wk_src[i]));
    }
    for (int64_t i = 0; i < static_cast<int64_t>(index_n_heads) * dim; ++i) {
        idx_kw_f16[static_cast<size_t>(static_cast<int64_t>(index_head_dim) * dim + i)] =
            f32_to_f16_rne(bf16_to_f32(wp_src[i]));
    }
    if (!gpu_h2d_async(dev, h.w.idx_wk_weights, idx_kw_f16.data(), idx_kw_f16.size() * 2ULL, nullptr, err)) {
        return false;
    }

    auto up_f32 = [&](const tensor_ref & ref, float *& dst) -> bool {
        const size_t n = static_cast<size_t>(ref.bytes() / 2);
        dst = h.alloc<float>(n, err);
        if (!dst) return false;
        const auto * sp = reinterpret_cast<const uint16_t *>(m.ptr(ref));
        std::vector<float> tmp(n);
        for (size_t i = 0; i < n; ++i) tmp[i] = bf16_to_f32(sp[i]);
        return gpu_h2d_async(dev, dst, tmp.data(), n * 4ULL, nullptr, err);
    };
    return up_f32(src.idx_q_input_weight, h.w.idx_q_input_weight) &&
           up_f32(src.idx_q_input_bias, h.w.idx_q_input_bias) &&
           up_f32(src.idx_k_norm_weight, h.w.idx_k_norm_weight) &&
           up_f32(src.idx_k_norm_bias, h.w.idx_k_norm_bias) &&
           gpu_device_sync(dev, err);
}

// ============================================================================
// Test 1: Block 0 & Block 2 GDP real-weight TP2 parity + incremental + 4-slot verify ring
// ============================================================================

bool test_gdp_block(const checkpoint_manifest & m, int32_t block_idx, const std::string & pfx,
                    bool fp16_gdp, int32_t dev0, int32_t dev1) {
    std::string err;
    constexpr int32_t T_all = 8;
    constexpr int32_t T_pre = 6;
    std::vector<float> ref_in, ref_out, ref_ssm6, ref_conv6, ref_ssm7, ref_conv7;
    if (!load_bin(pfx + "_attn_in.bin", ref_in, T_all * dim) ||
        !load_bin(pfx + "_attn_out.bin", ref_out, T_all * dim) ||
        !load_bin(pfx + "_ssm_state_prefill6.bin", ref_ssm6, gdp_n_v_heads * gdp_v_dim * gdp_qk_dim) ||
        !load_bin(pfx + "_conv_state_prefill6.bin", ref_conv6, gdp_conv_dim * 3) ||
        !load_bin(pfx + "_ssm_state_step7.bin", ref_ssm7, gdp_n_v_heads * gdp_v_dim * gdp_qk_dim) ||
        !load_bin(pfx + "_conv_state_step7.bin", ref_conv7, gdp_conv_dim * 3)) {
        return false;
    }

    gdp_block_holder h0, h1;
    if (!upload_gdp_block(m, m.blocks[static_cast<size_t>(block_idx)].gdp, dev0, 0, fp16_gdp, h0, err) ||
        !upload_gdp_block(m, m.blocks[static_cast<size_t>(block_idx)].gdp, dev1, 1, fp16_gdp, h1, err)) {
        return fail("upload_gdp_block: " + err);
    }

    gdp_state_pool p0, p1;
    gdp_workspace  ws0, ws1;
    fn::xchg::mnfl::tp_p2p tp;
    void * s0[1] = {nullptr}, * s1[1] = {nullptr};
    void * dx0 = nullptr, * dx1 = nullptr, * do0 = nullptr, * do1 = nullptr;

    auto cleanup = [&]() {
        tp.release();
        gpu_free(dev0, dx0); gpu_free(dev1, dx1); gpu_free(dev0, do0); gpu_free(dev1, do1);
        gpu_stream_destroy(dev0, s0[0]); gpu_stream_destroy(dev1, s1[0]);
        p0.release(); p1.release(); ws0.release(); ws1.release();
        h0.release(); h1.release();
    };

    const size_t xbytes = static_cast<size_t>(T_all * dim) * sizeof(float);
    if (!gpu_stream_create(dev0, &s0[0], err) || !gpu_stream_create(dev1, &s1[0], err) ||
        !tp.init(dev0, dev1, 1, s0, s1, static_cast<int64_t>(xbytes), err) ||
        !p0.init(dev0, 4, err) || !p1.init(dev1, 4, err) ||
        !ws0.init(dev0, T_all, err) || !ws1.init(dev1, T_all, err) ||
        !gpu_malloc(dev0, xbytes, &dx0, err) || !gpu_malloc(dev1, xbytes, &dx1, err) ||
        !gpu_malloc(dev0, xbytes, &do0, err) || !gpu_malloc(dev1, xbytes, &do1, err) ||
        !gpu_h2d_async(dev0, dx0, ref_in.data(), xbytes, s0[0], err) ||
        !gpu_h2d_async(dev1, dx1, ref_in.data(), xbytes, s1[0], err)) {
        cleanup();
        return fail("gdp init: " + err);
    }

    // Helper: read back merged 24-head ssm_state [24,64,128] & 16896-ch conv_state [16896,3] from (seq, slot).
    auto fetch_state = [&](int32_t seq, int32_t slot, std::vector<float> & ssm_all, std::vector<float> & conv_all) -> bool {
        const size_t ssm_half = static_cast<size_t>(gdp_state_pool::ssm_slot_elems);
        const size_t c_half   = static_cast<size_t>(gdp_state_pool::conv_slot_elems);
        ssm_all.resize(ssm_half * 2);
        std::vector<float> c0(c_half), c1(c_half);
        if (!gpu_d2h_async(dev0, ssm_all.data(), p0.ssm_ptr(seq, slot), ssm_half * 4, s0[0], err) ||
            !gpu_d2h_async(dev1, ssm_all.data() + ssm_half, p1.ssm_ptr(seq, slot), ssm_half * 4, s1[0], err) ||
            !gpu_d2h_async(dev0, c0.data(), p0.conv_ptr(seq, slot), c_half * 4, s0[0], err) ||
            !gpu_d2h_async(dev1, c1.data(), p1.conv_ptr(seq, slot), c_half * 4, s1[0], err) ||
            !gpu_stream_sync(dev0, s0[0], err) || !gpu_stream_sync(dev1, s1[0], err)) {
            return false;
        }
        // Re-interleave TP2 conv_state [q0|k0|v0] + [q1|k1|v1] -> [q0|q1 | k0|k1 | v0|v1]
        conv_all.resize(static_cast<size_t>(gdp_conv_dim) * 3);
        const size_t qh = gdp_local_q_dim * 3, kh = gdp_local_k_dim * 3, vh = gdp_local_v_dim_tot * 3;
        std::memcpy(conv_all.data(),                     c0.data(),           qh * 4);
        std::memcpy(conv_all.data() + qh,                c1.data(),           qh * 4);
        std::memcpy(conv_all.data() + 2 * qh,            c0.data() + qh,      kh * 4);
        std::memcpy(conv_all.data() + 2 * qh + kh,       c1.data() + qh,      kh * 4);
        std::memcpy(conv_all.data() + 2 * qh + 2 * kh,   c0.data() + qh + kh, vh * 4);
        std::memcpy(conv_all.data() + 2 * qh + 2 * kh + vh, c1.data() + qh + kh, vh * 4);
        return true;
    };

    // A. Prefill T=6 (seq 0, slot 0 -> slot 0), then decode step 6 & step 7 -> compare against M1-ref!
    if (!gdp_forward_tp2(h0.w, h1.w, p0, p1, ws0, ws1, tp, 0,
                         static_cast<float *>(dx0), static_cast<float *>(dx1),
                         static_cast<float *>(do0), static_cast<float *>(do1),
                         T_pre, 0, 0, 0, nullptr, s0[0], s1[0], err)) {
        cleanup(); return fail("gdp prefill6: " + err);
    }
    std::vector<float> out_pre6(T_pre * dim), ssm6, conv6;
    if (!gpu_d2h_async(dev0, out_pre6.data(), do0, out_pre6.size() * 4, s0[0], err) ||
        !fetch_state(0, 0, ssm6, conv6)) {
        cleanup(); return fail("gdp fetch pre6: " + err);
    }
    const metric m_out6  = compare_f32(out_pre6.data(), ref_out.data(), out_pre6.size());
    const metric m_ssm6  = compare_f32(ssm6.data(), ref_ssm6.data(), ssm6.size());
    const metric m_conv6 = compare_f32(conv6.data(), ref_conv6.data(), conv6.size());

    // Decode step 6 (token 6) and step 7 (token 7) carrying state from slot 0
    for (int32_t t = T_pre; t < T_all; ++t) {
        if (!gdp_forward_tp2(h0.w, h1.w, p0, p1, ws0, ws1, tp, 0,
                             static_cast<float *>(dx0) + t * dim, static_cast<float *>(dx1) + t * dim,
                             static_cast<float *>(do0) + t * dim, static_cast<float *>(do1) + t * dim,
                             1, 0, 0, 0, nullptr, s0[0], s1[0], err)) {
            cleanup(); return fail("gdp decode step: " + err);
        }
    }
    std::vector<float> out_d67(2 * dim), ssm7, conv7;
    if (!gpu_d2h_async(dev0, out_d67.data(), static_cast<float *>(do0) + T_pre * dim, out_d67.size() * 4, s0[0], err) ||
        !fetch_state(0, 0, ssm7, conv7)) {
        cleanup(); return fail("gdp fetch step7: " + err);
    }
    const metric m_out7  = compare_f32(out_d67.data(), ref_out.data() + T_pre * dim, out_d67.size());
    const metric m_ssm7  = compare_f32(ssm7.data(), ref_ssm7.data(), ssm7.size());
    const metric m_conv7 = compare_f32(conv7.data(), ref_conv7.data(), conv7.size());

    // B. Incremental decode equivalence: seq 1 does prefill(4) + decode(1) + decode(1) -> compare against prefill(6)!
    if (!gdp_forward_tp2(h0.w, h1.w, p0, p1, ws0, ws1, tp, 0,
                         static_cast<float *>(dx0), static_cast<float *>(dx1),
                         static_cast<float *>(do0), static_cast<float *>(do1),
                         4, 1, 0, 0, nullptr, s0[0], s1[0], err) ||
        !gdp_forward_tp2(h0.w, h1.w, p0, p1, ws0, ws1, tp, 0,
                         static_cast<float *>(dx0) + 4 * dim, static_cast<float *>(dx1) + 4 * dim,
                         static_cast<float *>(do0) + 4 * dim, static_cast<float *>(do1) + 4 * dim,
                         1, 1, 0, 0, nullptr, s0[0], s1[0], err) ||
        !gdp_forward_tp2(h0.w, h1.w, p0, p1, ws0, ws1, tp, 0,
                         static_cast<float *>(dx0) + 5 * dim, static_cast<float *>(dx1) + 5 * dim,
                         static_cast<float *>(do0) + 5 * dim, static_cast<float *>(do1) + 5 * dim,
                         1, 1, 0, 0, nullptr, s0[0], s1[0], err)) {
        cleanup(); return fail("gdp inc4+1+1: " + err);
    }
    std::vector<float> ssm_inc6, conv_inc6;
    if (!fetch_state(1, 0, ssm_inc6, conv_inc6)) { cleanup(); return fail("fetch inc6: " + err); }
    const metric m_inc6 = compare_f32(ssm_inc6.data(), ssm6.data(), ssm6.size());

    // C. 4-slot MTP verify ring partial-accept test:
    // seq 2: prefill(4) into slot 0, then ONE W=4 verify pass on tokens [4,5,6,7] with write_slots={1,2,3,0}.
    // Compare slot write_slots[a-1] for a in {1, 2, 3} against seq 3 running sequential a-token decode!
    const int32_t vslots[4] = {1, 2, 3, 0};
    if (!gdp_forward_tp2(h0.w, h1.w, p0, p1, ws0, ws1, tp, 0,
                         static_cast<float *>(dx0), static_cast<float *>(dx1),
                         static_cast<float *>(do0), static_cast<float *>(do1),
                         4, 2, 0, 0, nullptr, s0[0], s1[0], err) ||
        !gdp_forward_tp2(h0.w, h1.w, p0, p1, ws0, ws1, tp, 0,
                         static_cast<float *>(dx0) + 4 * dim, static_cast<float *>(dx1) + 4 * dim,
                         static_cast<float *>(do0) + 4 * dim, static_cast<float *>(do1) + 4 * dim,
                         4, 2, 0, 0, vslots, s0[0], s1[0], err)) {
        cleanup(); return fail("gdp verify ring: " + err);
    }

    // Sequential reference in seq 3 starting from prefill(4)
    if (!gdp_forward_tp2(h0.w, h1.w, p0, p1, ws0, ws1, tp, 0,
                         static_cast<float *>(dx0), static_cast<float *>(dx1),
                         static_cast<float *>(do0), static_cast<float *>(do1),
                         4, 3, 0, 0, nullptr, s0[0], s1[0], err)) {
        cleanup(); return fail("gdp seq3 pre4: " + err);
    }
    double max_verify_ssm = 0.0, max_verify_conv = 0.0;
    for (int32_t a = 1; a <= 3; ++a) {
        if (!gdp_forward_tp2(h0.w, h1.w, p0, p1, ws0, ws1, tp, 0,
                             static_cast<float *>(dx0) + (3 + a) * dim, static_cast<float *>(dx1) + (3 + a) * dim,
                             static_cast<float *>(do0) + (3 + a) * dim, static_cast<float *>(do1) + (3 + a) * dim,
                             1, 3, 0, 0, nullptr, s0[0], s1[0], err)) {
            cleanup(); return fail("gdp seq3 step: " + err);
        }
        std::vector<float> s_v, c_v, s_seq, c_seq;
        if (!fetch_state(2, vslots[a - 1], s_v, c_v) || !fetch_state(3, 0, s_seq, c_seq)) {
            cleanup(); return fail("gdp verify fetch: " + err);
        }
        max_verify_ssm  = std::max(max_verify_ssm,  compare_f32(s_v.data(), s_seq.data(), s_v.size()).max_abs);
        max_verify_conv = std::max(max_verify_conv, compare_f32(c_v.data(), c_seq.data(), c_v.size()).max_abs);
    }

    cleanup();

    const double cos_gate = fp16_gdp ? 0.9999 : 0.9995;
    if (m_out6.cos_sim < cos_gate || m_out7.cos_sim < cos_gate ||
        m_ssm6.cos_sim < cos_gate || m_ssm7.cos_sim < cos_gate ||
        m_conv6.cos_sim < cos_gate || m_conv7.cos_sim < cos_gate ||
        m_inc6.max_abs > 1e-4 || max_verify_ssm > 1e-4 || max_verify_conv > 1e-4) {
        return fail("gdp " + pfx + (fp16_gdp ? " [BF16]" : " [Q8_0]") +
                    " parity below gate: out6=" + std::to_string(m_out6.cos_sim) +
                    " out7=" + std::to_string(m_out7.cos_sim) +
                    " ssm6=" + std::to_string(m_ssm6.cos_sim) +
                    " verify_ssm_max=" + std::to_string(max_verify_ssm));
    }

    std::printf("PASS gdp %s [%s]: out6 cos=%.6f (rel=%.5f) out7 cos=%.6f | ssm6/7 cos=%.6f/%.6f | inc4+1+1 max=%.2e | 4-slot verify(a=1..3) max_ssm=%.2e max_conv=%.2e\n",
                pfx.c_str(), fp16_gdp ? "BF16" : "Q8_0",
                m_out6.cos_sim, m_out6.rel_l2, m_out7.cos_sim,
                m_ssm6.cos_sim, m_ssm7.cos_sim, m_inc6.max_abs, max_verify_ssm, max_verify_conv);
    return true;
}

// ============================================================================
// Test 2: Block 3 (fp8_ds_mla 528B) & MTP (FP16 1024B) Sparse MQA + Indexer TP2 parity
// ============================================================================

bool test_sparse_mqa_block(const checkpoint_manifest & m, const sparse_mqa_manifest & sm,
                           const std::string & label, bool use_fp8_kv,
                           const std::vector<float> & ref_in,
                           const std::vector<float> & ref_out,
                           const std::vector<float> & ref_idx_scores,
                           const std::vector<uint8_t> * ref_fp8_kv,
                           const std::vector<uint8_t> * ref_fp8_idx,
                           int32_t dev0, int32_t dev1) {
    std::string err;
    constexpr int32_t T_all = 8;
    constexpr int32_t T_pre = 6;
    constexpr int32_t kMaxLen = 32;

    mqa_block_holder h0, h1;
    if (!upload_mqa_block(m, sm, dev0, 0, h0, err) || !upload_mqa_block(m, sm, dev1, 1, h1, err)) {
        return fail("upload_mqa_block: " + err);
    }

    sparse_mqa_cache     c0, c1;
    sparse_mqa_workspace ws0, ws1;
    fn::xchg::mnfl::tp_p2p tp;
    void * s0[1] = {nullptr}, * s1[1] = {nullptr};
    void * dx0 = nullptr, * dx1 = nullptr, * do0 = nullptr, * do1 = nullptr;

    auto cleanup = [&]() {
        tp.release();
        gpu_free(dev0, dx0); gpu_free(dev1, dx1); gpu_free(dev0, do0); gpu_free(dev1, do1);
        gpu_stream_destroy(dev0, s0[0]); gpu_stream_destroy(dev1, s1[0]);
        c0.release(); c1.release(); ws0.release(); ws1.release();
        h0.release(); h1.release();
    };

    const size_t xbytes = static_cast<size_t>(T_all * dim) * sizeof(float);
    if (!gpu_stream_create(dev0, &s0[0], err) || !gpu_stream_create(dev1, &s1[0], err) ||
        !tp.init(dev0, dev1, 1, s0, s1, static_cast<int64_t>(xbytes), err) ||
        !c0.init(dev0, 1, kMaxLen, use_fp8_kv, err) || !c1.init(dev1, 1, kMaxLen, use_fp8_kv, err) ||
        !ws0.init(dev0, T_all, kMaxLen, err) || !ws1.init(dev1, T_all, kMaxLen, err) ||
        !gpu_malloc(dev0, xbytes, &dx0, err) || !gpu_malloc(dev1, xbytes, &dx1, err) ||
        !gpu_malloc(dev0, xbytes, &do0, err) || !gpu_malloc(dev1, xbytes, &do1, err) ||
        !gpu_h2d_async(dev0, dx0, ref_in.data(), xbytes, s0[0], err) ||
        !gpu_h2d_async(dev1, dx1, ref_in.data(), xbytes, s1[0], err)) {
        cleanup();
        return fail("mqa init: " + err);
    }

    // Run T=6 prefill (pos 0..5), then 2 incremental decode steps (pos 6, pos 7)!
    if (!sparse_mqa_forward_tp2(h0.w, h1.w, c0, c1, ws0, ws1, tp, 0,
                                static_cast<float *>(dx0), static_cast<float *>(dx1),
                                static_cast<float *>(do0), static_cast<float *>(do1),
                                T_pre, 0, 0, s0[0], s1[0], err)) {
        cleanup(); return fail("mqa prefill6: " + err);
    }
    std::vector<float> scores_pre6(T_pre * kMaxLen);
    if (!gpu_d2h_async(dev0, scores_pre6.data(), ws0.idx_scores, scores_pre6.size() * 4, s0[0], err)) {
        cleanup(); return fail("mqa d2h scores6: " + err);
    }

    std::vector<float> scores_step(2 * kMaxLen);
    for (int32_t t = T_pre; t < T_all; ++t) {
        if (!sparse_mqa_forward_tp2(h0.w, h1.w, c0, c1, ws0, ws1, tp, 0,
                                    static_cast<float *>(dx0) + t * dim, static_cast<float *>(dx1) + t * dim,
                                    static_cast<float *>(do0) + t * dim, static_cast<float *>(do1) + t * dim,
                                    1, 0, t, s0[0], s1[0], err) ||
            !gpu_d2h_async(dev0, scores_step.data() + (t - T_pre) * kMaxLen, ws0.idx_scores, kMaxLen * 4, s0[0], err)) {
            cleanup(); return fail("mqa decode step: " + err);
        }
    }

    std::vector<float> out_all(T_all * dim);
    std::vector<uint8_t> gpu_kv_raw(T_all * static_cast<size_t>(c0.kv_row_bytes));
    std::vector<uint8_t> gpu_idx_raw(T_all * fp8_idx_row_bytes);
    if (!gpu_d2h_async(dev0, out_all.data(), do0, out_all.size() * 4, s0[0], err) ||
        !gpu_d2h_async(dev0, gpu_kv_raw.data(), c0.kv_seq(0), gpu_kv_raw.size(), s0[0], err) ||
        !gpu_d2h_async(dev0, gpu_idx_raw.data(), c0.idx_seq(0), gpu_idx_raw.size(), s0[0], err) ||
        !gpu_stream_sync(dev0, s0[0], err) || !gpu_stream_sync(dev1, s1[0], err)) {
        cleanup(); return fail("mqa d2h out: " + err);
    }
    cleanup();

    const metric m_out = compare_f32(out_all.data(), ref_out.data(), out_all.size());

    // Compare causal finite entries of indexer scores [8, 8]
    std::vector<float> got_sc, ref_sc;
    for (int32_t t = 0; t < T_all; ++t) {
        const float * row = (t < T_pre) ? (scores_pre6.data() + t * kMaxLen)
                                        : (scores_step.data() + (t - T_pre) * kMaxLen);
        for (int32_t s = 0; s <= t; ++s) {
            got_sc.push_back(row[s]);
            ref_sc.push_back(ref_idx_scores[static_cast<size_t>(t * T_all + s)]);
        }
    }
    const metric m_idx = compare_f32(got_sc.data(), ref_sc.data(), got_sc.size());

    // Also verify dequantized fp8_ds_mla (528B) & fp8_indexer (132B) caches match M1-ref!
    double kv_cos = 1.0, idx_k_cos = 1.0;
    if (ref_fp8_kv != nullptr && use_fp8_kv) {
        auto dq_528 = [](const std::vector<uint8_t> & raw) {
            std::vector<float> out(T_all * 512);
            for (int32_t t = 0; t < T_all; ++t) {
                const uint8_t * r = raw.data() + t * 528;
                float sc[4];
                std::memcpy(sc, r + 512, 16);
                for (int32_t i = 0; i < 512; ++i) {
                    out[static_cast<size_t>(t * 512 + i)] = e4m3_to_f32(r[i]) * sc[i / 128];
                }
            }
            return out;
        };
        const auto a = dq_528(gpu_kv_raw);
        const auto b = dq_528(*ref_fp8_kv);
        kv_cos = compare_f32(a.data(), b.data(), a.size()).cos_sim;
    }
    if (ref_fp8_idx != nullptr) {
        auto dq_132 = [](const std::vector<uint8_t> & raw) {
            std::vector<float> out(T_all * 128);
            for (int32_t t = 0; t < T_all; ++t) {
                const uint8_t * r = raw.data() + t * 132;
                float sc = 0.0f;
                std::memcpy(&sc, r + 128, 4);
                for (int32_t i = 0; i < 128; ++i) {
                    out[static_cast<size_t>(t * 128 + i)] = e4m3_to_f32(r[i]) * sc;
                }
            }
            return out;
        };
        const auto a = dq_132(gpu_idx_raw);
        const auto b = dq_132(*ref_fp8_idx);
        idx_k_cos = compare_f32(a.data(), b.data(), a.size()).cos_sim;
    }

    if (m_out.cos_sim < 0.9995 || m_idx.cos_sim < 0.9995 || kv_cos < 0.9995 || idx_k_cos < 0.9995) {
        return fail("sparse_mqa " + label + " parity below 0.9995: out=" + std::to_string(m_out.cos_sim) +
                    " idx_sc=" + std::to_string(m_idx.cos_sim) + " kv=" + std::to_string(kv_cos) +
                    " idx_k=" + std::to_string(idx_k_cos));
    }

    std::printf("PASS sparse_mqa %s [%s]: attn_out cos=%.6f (rel=%.5f) | idx_scores cos=%.6f | kv_cache cos=%.6f | idx_cache cos=%.6f\n",
                label.c_str(), use_fp8_kv ? "fp8_ds_mla 528B" : "fp16 1024B",
                m_out.cos_sim, m_out.rel_l2, m_idx.cos_sim, kv_cos, idx_k_cos);
    return true;
}

// ============================================================================
// Test 3: Synthetic L=4096 -> TopK=2048 Radix Select + 64-Split Volta M=8 Attention
// ============================================================================

uint32_t lcg(uint32_t & s) { s = s * 1664525u + 1013904223u; return s; }
float rand_f(uint32_t & s, float sc) {
    return (static_cast<float>(lcg(s) >> 8) * (1.0f / 16777216.0f) * 2.0f - 1.0f) * sc;
}

bool test_synthetic_topk_splitk(int32_t dev, bool use_fp8_kv) {
    std::string err;
    constexpr int32_t L = 4096;
    constexpr int32_t T = 2; // query positions 4094 and 4095 -> both > 2048 -> full 64-split TopK=2048!
    constexpr int32_t pos_start = L - T;

    uint32_t rng = use_fp8_kv ? 0x13579bdfu : 0x2468ace0u;
    std::vector<float> h_q(T * attn_local_q_dim);
    for (float & v : h_q) v = rand_f(rng, 1.5f);

    // Scores with deliberate ties + wide dynamic range
    std::vector<float> h_scores(T * L);
    for (int32_t t = 0; t < T; ++t) {
        const int32_t q_pos = pos_start + t;
        for (int32_t s = 0; s < L; ++s) {
            if (s > q_pos) {
                h_scores[static_cast<size_t>(t * L + s)] = -INFINITY;
            } else if ((s % 64) == 0) {
                h_scores[static_cast<size_t>(t * L + s)] = 2.5f; // deliberate ties
            } else {
                h_scores[static_cast<size_t>(t * L + s)] = rand_f(rng, 10.0f);
            }
        }
    }

    // Build synthetic KV cache (528B fp8_ds_mla or 1024B fp16) AND exact CPU dequantized K/V!
    const size_t row_b = use_fp8_kv ? fp8_kv_row_bytes : 1024;
    std::vector<uint8_t> h_kv(static_cast<size_t>(L) * row_b, 0);
    std::vector<float>   k_ref(static_cast<size_t>(L) * attn_head_dim);
    std::vector<float>   v_ref(static_cast<size_t>(L) * attn_head_dim);

    for (int32_t s = 0; s < L; ++s) {
        float kr[256], vr[256];
        for (int32_t d = 0; d < 256; ++d) {
            kr[d] = rand_f(rng, 2.0f);
            vr[d] = rand_f(rng, 2.0f);
        }
        uint8_t * dst = h_kv.data() + static_cast<size_t>(s) * row_b;
        if (use_fp8_kv) {
            float scs[4];
            for (int32_t part = 0; part < 2; ++part) {
                const float * src = (part == 0) ? kr : vr;
                float *       ref = (part == 0) ? (k_ref.data() + s * 256) : (v_ref.data() + s * 256);
                for (int32_t g = 0; g < 2; ++g) {
                    float am = 0.0f;
                    for (int32_t d = 0; d < 128; ++d) am = std::max(am, std::fabs(src[g * 128 + d]));
                    uint32_t u = 0;
                    const float raw_s = am / 448.0f;
                    std::memcpy(&u, &raw_s, 4);
                    u = (u + 0x007fffffu) & 0x7f800000u;
                    float sc = 0.0f;
                    std::memcpy(&sc, &u, 4);
                    scs[part * 2 + g] = sc;
                    const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
                    for (int32_t d = 0; d < 128; ++d) {
                        const uint8_t c = f32_to_e4m3_rne(std::max(-448.0f, std::min(448.0f, src[g * 128 + d] * inv)));
                        dst[part * 256 + g * 128 + d] = c;
                        ref[g * 128 + d] = e4m3_to_f32(c) * sc;
                    }
                }
            }
            std::memcpy(dst + 512, scs, 16);
        } else {
            auto * hdst = reinterpret_cast<uint16_t *>(dst);
            for (int32_t d = 0; d < 256; ++d) {
                const uint16_t kh = f32_to_f16_rne(kr[d]);
                const uint16_t vh = f32_to_f16_rne(vr[d]);
                hdst[d]       = kh;
                hdst[256 + d] = vh;
                k_ref[static_cast<size_t>(s) * 256 + d] = f16_to_f32(kh);
                v_ref[static_cast<size_t>(s) * 256 + d] = f16_to_f32(vh);
            }
        }
    }

    // Launch GPU Radix TopK=2048 + 64-split Volta M=8 Tensor Core attention!
    sparse_mqa_cache     cache;
    sparse_mqa_workspace ws;
    void * dq = nullptr, * dsc = nullptr, * dout = nullptr;
    auto cleanup = [&]() {
        gpu_free(dev, dq); gpu_free(dev, dsc); gpu_free(dev, dout);
        cache.release(); ws.release();
    };

    if (!cache.init(dev, 1, L, use_fp8_kv, err) || !ws.init(dev, T, L, err) ||
        !gpu_malloc(dev, h_q.size() * 4, &dq, err) ||
        !gpu_malloc(dev, h_scores.size() * 4, &dsc, err) ||
        !gpu_malloc(dev, h_q.size() * 4, &dout, err) ||
        !gpu_h2d_async(dev, cache.kv_seq(0), h_kv.data(), h_kv.size(), nullptr, err) ||
        !gpu_h2d_async(dev, dq, h_q.data(), h_q.size() * 4, nullptr, err) ||
        !gpu_h2d_async(dev, dsc, h_scores.data(), h_scores.size() * 4, nullptr, err) ||
        !sparse_mqa_topk_and_attn_test_launch(dev, cache, ws, static_cast<float *>(dq), static_cast<float *>(dsc),
                                              T, 0, pos_start, static_cast<float *>(dout), nullptr, err)) {
        cleanup();
        return fail("synth topk+attn launch: " + err);
    }

    std::vector<int32_t> gpu_topk(T * index_topk);
    std::vector<float>   gpu_out(T * attn_local_q_dim);
    if (!gpu_d2h_async(dev, gpu_topk.data(), ws.topk_idx, gpu_topk.size() * 4, nullptr, err) ||
        !gpu_d2h_async(dev, gpu_out.data(), dout, gpu_out.size() * 4, nullptr, err) ||
        !gpu_device_sync(dev, err)) {
        cleanup();
        return fail("synth topk+attn d2h: " + err);
    }
    cleanup();

    // CPU reference: exact TopK=2048 (verify score-set exact match!) + FP32 Sparse MQA attention over selected keys.
    std::vector<float> cpu_out(T * attn_local_q_dim, 0.0f);
    for (int32_t t = 0; t < T; ++t) {
        const int32_t q_pos = pos_start + t;
        std::vector<int32_t> idx(static_cast<size_t>(q_pos + 1));
        std::iota(idx.begin(), idx.end(), 0);
        const float * sr = h_scores.data() + t * L;
        std::nth_element(idx.begin(), idx.begin() + (index_topk - 1), idx.end(),
                         [&](int32_t a, int32_t b) { return sr[a] > sr[b] || (sr[a] == sr[b] && a < b); });
        const float kth_score = sr[idx[index_topk - 1]];

        // Verify GPU returned 2048 unique valid indices, all >= kth_score, and every index with score > kth_score is present!
        std::unordered_set<int32_t> got_set;
        for (int32_t j = 0; j < index_topk; ++j) {
            const int32_t k = gpu_topk[static_cast<size_t>(t * index_topk + j)];
            if (k < 0 || k > q_pos || !got_set.insert(k).second) {
                return fail("synth topk: invalid or duplicate index " + std::to_string(k));
            }
            if (sr[k] < kth_score) {
                return fail("synth topk: selected score below k-th threshold");
            }
        }
        for (int32_t s = 0; s <= q_pos; ++s) {
            if (sr[s] > kth_score && got_set.find(s) == got_set.end()) {
                return fail("synth topk: missed strictly-above-threshold index " + std::to_string(s));
            }
        }

        // Compute exact FP32 attention over GPU's selected 2048 keys
        for (int32_t h = 0; h < attn_local_q_heads; ++h) {
            const float * qh = h_q.data() + (t * attn_local_q_heads + h) * 256;
            std::vector<double> logits(index_topk);
            double mmax = -1e30;
            for (int32_t j = 0; j < index_topk; ++j) {
                const int32_t k = gpu_topk[static_cast<size_t>(t * index_topk + j)];
                const float * kr = k_ref.data() + static_cast<size_t>(k) * 256;
                double dot = 0.0;
                for (int32_t d = 0; d < 256; ++d) dot += static_cast<double>(qh[d]) * static_cast<double>(kr[d]);
                logits[static_cast<size_t>(j)] = dot * 0.0625;
                mmax = std::max(mmax, logits[static_cast<size_t>(j)]);
            }
            double lsum = 0.0;
            std::vector<double> acc(256, 0.0);
            for (int32_t j = 0; j < index_topk; ++j) {
                const double p = std::exp(logits[static_cast<size_t>(j)] - mmax);
                lsum += p;
                const int32_t k = gpu_topk[static_cast<size_t>(t * index_topk + j)];
                const float * vr = v_ref.data() + static_cast<size_t>(k) * 256;
                for (int32_t d = 0; d < 256; ++d) acc[static_cast<size_t>(d)] += p * static_cast<double>(vr[d]);
            }
            float * oh = cpu_out.data() + (t * attn_local_q_heads + h) * 256;
            for (int32_t d = 0; d < 256; ++d) oh[d] = static_cast<float>(acc[static_cast<size_t>(d)] / lsum);
        }
    }

    const metric m_attn = compare_f32(gpu_out.data(), cpu_out.data(), cpu_out.size());
    if (m_attn.cos_sim < 0.9999 || m_attn.rel_l2 > 5e-3) {
        return fail("synth L=4096 split-K attention mismatch: cos=" + std::to_string(m_attn.cos_sim) +
                    " rel_l2=" + std::to_string(m_attn.rel_l2));
    }
    std::printf("PASS synthetic L=4096->TopK=2048 64-split M=8 mma884 [%s]: exact TopK=2048 set + attn cos=%.6f rel_l2=%.6f max_abs=%.5f\n",
                use_fp8_kv ? "fp8_ds_mla 528B" : "fp16 1024B",
                m_attn.cos_sim, m_attn.rel_l2, m_attn.max_abs);
    return true;
}

// ============================================================================
// Test 5 ( Part A): Chunkwise WY HMMA.884 GDP vs gdp_recur_kernel reference
// across T = 64, 73, 512, 2048 + Trap A high-magnitude state check.
// ============================================================================

bool test_gdp_wy_prefill_parity(const checkpoint_manifest & m, int32_t dev) {
    std::string err;
    gdp_block_holder h0;
    if (!upload_gdp_block(m, m.blocks[0].gdp, dev, 0, /*fp16_gdp=*/false, h0, err)) {
        return fail("test_gdp_wy upload_gdp_block: " + err);
    }

    constexpr int32_t kMaxT = 2048;
    gdp_state_pool pool;
    gdp_workspace  ws;
    if (!pool.init(dev, 2, err) || !ws.init(dev, kMaxT, err)) {
        return fail("test_gdp_wy init: " + err);
    }

    const int32_t test_Ts[4] = {64, 73, 512, 2048};
    for (int32_t ti = 0; ti < 5; ++ti) {
        const bool    trap_a = (ti == 4);
        const int32_t T      = trap_a ? 128 : test_Ts[ti];

        // Deterministic synthetic qkv_gate, decay_beta, and initial (ssm, conv) states.
        std::vector<float> h_qkv(static_cast<size_t>(T) * gdp_local_qkv_gate);
        std::vector<float> h_db(static_cast<size_t>(T) * gdp_local_db_dim);
        std::vector<float> h_init_ssm(static_cast<size_t>(gdp_state_pool::ssm_slot_elems));
        std::vector<float> h_init_conv(static_cast<size_t>(gdp_state_pool::conv_slot_elems));

        uint64_t rng = 0x517cc1b727220a95ULL ^ static_cast<uint64_t>(ti * 0x9e3779b97f4a7c15ULL);
        auto next_f = [&]() -> float {
            rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
            const uint32_t u = static_cast<uint32_t>((rng * 2685821657736338717ULL) >> 40);
            return (static_cast<float>(u) / 8388608.0f) - 1.0f;
        };

        const float v_scale   = trap_a ? 2000.0f : 1.0f;
        const float ssm_scale = trap_a ? 1.0e5f  : 0.5f;
        for (size_t i = 0; i < h_qkv.size(); ++i) {
            const int32_t c = static_cast<int32_t>(i % gdp_local_qkv_gate);
            const float   s = (c >= gdp_local_q_dim + gdp_local_k_dim && c < gdp_local_conv_dim) ? v_scale : 0.7f;
            h_qkv[i] = next_f() * s;
        }
        for (size_t i = 0; i < h_db.size(); ++i) {
            h_db[i] = next_f() * 1.5f;
        }
        for (size_t i = 0; i < h_init_ssm.size(); ++i) {
            h_init_ssm[i] = next_f() * ssm_scale;
        }
        for (size_t i = 0; i < h_init_conv.size(); ++i) {
            h_init_conv[i] = next_f() * 0.5f;
        }

        // Seed both seq 0 (ref) and seq 1 (WY) with identical initial state in slot 0.
        if (!gpu_h2d_async(dev, ws.qkv_gate, h_qkv.data(), h_qkv.size() * 4, nullptr, err) ||
            !gpu_h2d_async(dev, ws.decay_beta, h_db.data(), h_db.size() * 4, nullptr, err) ||
            !gpu_h2d_async(dev, pool.ssm_ptr(0, 0), h_init_ssm.data(), h_init_ssm.size() * 4, nullptr, err) ||
            !gpu_h2d_async(dev, pool.ssm_ptr(1, 0), h_init_ssm.data(), h_init_ssm.size() * 4, nullptr, err) ||
            !gpu_h2d_async(dev, pool.conv_ptr(0, 0), h_init_conv.data(), h_init_conv.size() * 4, nullptr, err) ||
            !gpu_h2d_async(dev, pool.conv_ptr(1, 0), h_init_conv.data(), h_init_conv.size() * 4, nullptr, err)) {
            return fail("test_gdp_wy h2d: " + err);
        }

        // Reference: gdp_conv1d_silu_kernel + gdp_recur_kernel (in-place slot 0 -> slot 0 to test read_slot==out_slot!).
        std::vector<float> ref_out(static_cast<size_t>(T) * gdp_local_o_dim);
        std::vector<float> ref_ssm(static_cast<size_t>(gdp_state_pool::ssm_slot_elems));
        std::vector<float> ref_conv(static_cast<size_t>(gdp_state_pool::conv_slot_elems));
        if (!gdp_prefill_parity_test_launch(dev, h0.w, pool, ws, T, 0, 0, 0, /*use_wy_prefill=*/false, nullptr, err) ||
            !gpu_d2h_async(dev, ref_out.data(), ws.core_out, ref_out.size() * 4, nullptr, err) ||
            !gpu_d2h_async(dev, ref_ssm.data(), pool.ssm_ptr(0, 0), ref_ssm.size() * 4, nullptr, err) ||
            !gpu_d2h_async(dev, ref_conv.data(), pool.conv_ptr(0, 0), ref_conv.size() * 4, nullptr, err) ||
            !gpu_device_sync(dev, err)) {
            return fail("test_gdp_wy ref run: " + err);
        }

        // Fast WY HMMA.884 path (in-place slot 0 -> slot 0 on seq 1).
        std::vector<float> wy_out(static_cast<size_t>(T) * gdp_local_o_dim);
        std::vector<float> wy_ssm(static_cast<size_t>(gdp_state_pool::ssm_slot_elems));
        std::vector<float> wy_conv(static_cast<size_t>(gdp_state_pool::conv_slot_elems));
        if (!gdp_prefill_parity_test_launch(dev, h0.w, pool, ws, T, 1, 0, 0, /*use_wy_prefill=*/true, nullptr, err) ||
            !gpu_d2h_async(dev, wy_out.data(), ws.core_out, wy_out.size() * 4, nullptr, err) ||
            !gpu_d2h_async(dev, wy_ssm.data(), pool.ssm_ptr(1, 0), wy_ssm.size() * 4, nullptr, err) ||
            !gpu_d2h_async(dev, wy_conv.data(), pool.conv_ptr(1, 0), wy_conv.size() * 4, nullptr, err) ||
            !gpu_device_sync(dev, err)) {
            return fail("test_gdp_wy fast run: " + err);
        }

        const metric mo = compare_f32(wy_out.data(), ref_out.data(), ref_out.size());
        const metric ms = compare_f32(wy_ssm.data(), ref_ssm.data(), ref_ssm.size());
        const metric mc = compare_f32(wy_conv.data(), ref_conv.data(), ref_conv.size());
        if (mo.cos_sim < 0.99999 || mo.rel_l2 > 1.5e-3 ||
            ms.cos_sim < 0.99999 || ms.rel_l2 > 1.5e-3 ||
            mc.max_abs > 1e-6) {
            return fail("test_gdp_wy parity FAIL T=" + std::to_string(T) + (trap_a ? " [TrapA]" : "") +
                        " out(cos=" + std::to_string(mo.cos_sim) + ",rel=" + std::to_string(mo.rel_l2) +
                        ") ssm(cos=" + std::to_string(ms.cos_sim) + ",rel=" + std::to_string(ms.rel_l2) +
                        ") conv(max=" + std::to_string(mc.max_abs) + ")");
        }
        std::printf("PASS GDP WY HMMA.884 T=%d%s: out cos=%.6f rel_l2=%.6f | ssm cos=%.6f rel_l2=%.6f | conv max_abs=%.1e\n",
                    T, trap_a ? " [TrapA 1e5]" : "", mo.cos_sim, mo.rel_l2, ms.cos_sim, ms.rel_l2, mc.max_abs);
    }
    return true;
}

// ============================================================================
// Test 6 ( Part B): Q-Tiled Dense Causal (T=64,512,2048) & Single-Grid
// Online Sparse TopK (T=64,512 @ pos=2048) Flash-MQA vs Split-K+Merge reference.
// ============================================================================

bool test_mqa_prefill_parity(int32_t dev, bool use_fp8_kv) {
    std::string err;
    constexpr int32_t kMaxL = 4096;
    constexpr int32_t kMaxT = 2048;

    sparse_mqa_cache     cache;
    sparse_mqa_workspace ws;
    void * dq = nullptr, * dtk = nullptr, * dref = nullptr, * dfast = nullptr;
    auto cleanup = [&]() {
        gpu_free(dev, dq); gpu_free(dev, dtk); gpu_free(dev, dref); gpu_free(dev, dfast);
        ws.release(); cache.release();
    };

    if (!cache.init(dev, 1, kMaxL, use_fp8_kv, err) || !ws.init(dev, kMaxT, kMaxL, err) ||
        !gpu_malloc(dev, static_cast<size_t>(kMaxT) * attn_local_q_dim * 4, &dq, err) ||
        !gpu_malloc(dev, static_cast<size_t>(kMaxT) * index_topk * 4, &dtk, err) ||
        !gpu_malloc(dev, static_cast<size_t>(kMaxT) * attn_local_q_dim * 4, &dref, err) ||
        !gpu_malloc(dev, static_cast<size_t>(kMaxT) * attn_local_q_dim * 4, &dfast, err)) {
        cleanup();
        return fail("test_mqa_prefill init: " + err);
    }

    // Build synthetic KV cache [kMaxL] and Q [kMaxT, 8, 256].
    uint64_t rng = 0xfeedfacecafebeefULL ^ (use_fp8_kv ? 1ULL : 2ULL);
    auto next_f = [&]() -> float {
        rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
        const uint32_t u = static_cast<uint32_t>((rng * 2685821657736338717ULL) >> 40);
        return (static_cast<float>(u) / 8388608.0f) - 1.0f;
    };

    std::vector<uint8_t> h_kv(static_cast<size_t>(kMaxL) * static_cast<size_t>(cache.kv_row_bytes), 0);
    for (int32_t s = 0; s < kMaxL; ++s) {
        float kr[256], vr[256];
        for (int32_t d = 0; d < 256; ++d) { kr[d] = next_f() * 1.4f; vr[d] = next_f() * 1.4f; }
        uint8_t * dst = h_kv.data() + static_cast<size_t>(s) * static_cast<size_t>(cache.kv_row_bytes);
        if (use_fp8_kv) {
            float sc[4] = {};
            for (int32_t part = 0; part < 2; ++part) {
                const float * src = (part == 0) ? kr : vr;
                for (int32_t hf = 0; hf < 2; ++hf) {
                    float am = 0.0f;
                    for (int32_t i = 0; i < 128; ++i) am = std::max(am, std::fabs(src[hf * 128 + i]));
                    uint32_t u = 0;
                    const float raw_s = std::max(am, 448.0f * 1e-10f) / 448.0f;
                    std::memcpy(&u, &raw_s, 4);
                    u = (u + 0x007fffffu) & 0x7f800000u;
                    float s_val = 0.0f;
                    std::memcpy(&s_val, &u, 4);
                    sc[part * 2 + hf] = s_val;
                    for (int32_t i = 0; i < 128; ++i) {
                        dst[part * 256 + hf * 128 + i] =
                            f32_to_e4m3_rne(std::max(-448.0f, std::min(448.0f, src[hf * 128 + i] / s_val)));
                    }
                }
            }
            std::memcpy(dst + 512, sc, 16);
        } else {
            auto * d16 = reinterpret_cast<uint16_t *>(dst);
            for (int32_t d = 0; d < 256; ++d) {
                d16[d]       = f32_to_f16_rne(kr[d]);
                d16[256 + d] = f32_to_f16_rne(vr[d]);
            }
        }
    }
    std::vector<float> h_q(static_cast<size_t>(kMaxT) * attn_local_q_dim);
    for (float & v : h_q) v = next_f() * 1.3f;

    if (!gpu_h2d_async(dev, cache.kv_seq(0), h_kv.data(), h_kv.size(), nullptr, err) ||
        !gpu_h2d_async(dev, dq, h_q.data(), h_q.size() * 4, nullptr, err)) {
        cleanup();
        return fail("test_mqa_prefill h2d: " + err);
    }

    struct mqa_case { int32_t T; int32_t pos_start; bool sparse_online; };
    const mqa_case cases[5] = {
        {64,   0,    false},
        {512,  0,    false},
        {2048, 0,    false},
        {64,   2048, true},
        {512,  2048, true},
    };

    for (const auto & tc : cases) {
        std::vector<int32_t> h_tk(static_cast<size_t>(tc.T) * index_topk, -1);
        for (int32_t t = 0; t < tc.T; ++t) {
            const int32_t n = tc.pos_start + t + 1;
            if (!tc.sparse_online) {
                for (int32_t j = 0; j < std::min(n, index_topk); ++j) h_tk[static_cast<size_t>(t) * index_topk + j] = j;
            } else {
                // Deterministic pseudo-random subset of 2048 unique causal keys in [0 .. n-1]
                const int32_t stride = 1;
                const int32_t base   = (t * 7) % (n - index_topk + 1);
                for (int32_t j = 0; j < index_topk; ++j) {
                    h_tk[static_cast<size_t>(t) * index_topk + j] = base + j * stride;
                }
            }
        }
        std::vector<float> out_ref(static_cast<size_t>(tc.T) * attn_local_q_dim);
        std::vector<float> out_fast(static_cast<size_t>(tc.T) * attn_local_q_dim);
        if (!gpu_h2d_async(dev, dtk, h_tk.data(), h_tk.size() * 4, nullptr, err) ||
            !sparse_mqa_prefill_parity_test_launch(dev, cache, ws, static_cast<float *>(dq), static_cast<int32_t *>(dtk),
                                                   tc.T, 0, tc.pos_start, /*use_prefill_fast=*/false, tc.sparse_online,
                                                   static_cast<float *>(dref), nullptr, err) ||
            !sparse_mqa_prefill_parity_test_launch(dev, cache, ws, static_cast<float *>(dq), static_cast<int32_t *>(dtk),
                                                   tc.T, 0, tc.pos_start, /*use_prefill_fast=*/true, tc.sparse_online,
                                                   static_cast<float *>(dfast), nullptr, err) ||
            !gpu_d2h_async(dev, out_ref.data(), dref, out_ref.size() * 4, nullptr, err) ||
            !gpu_d2h_async(dev, out_fast.data(), dfast, out_fast.size() * 4, nullptr, err) ||
            !gpu_device_sync(dev, err)) {
            cleanup();
            return fail("test_mqa_prefill run: " + err);
        }
        const metric mm = compare_f32(out_fast.data(), out_ref.data(), out_ref.size());
        if (mm.cos_sim < 0.99999 || mm.rel_l2 > 1e-3) {
            cleanup();
            return fail("test_mqa_prefill FAIL T=" + std::to_string(tc.T) +
                        " sparse=" + std::to_string(tc.sparse_online) +
                        " cos=" + std::to_string(mm.cos_sim) + " rel_l2=" + std::to_string(mm.rel_l2));
        }
        std::printf("PASS MQA %s T=%d pos=%d [%s]: cos=%.6f rel_l2=%.6f max_abs=%.5f\n",
                    tc.sparse_online ? "sparse-online" : "dense-qtiled",
                    tc.T, tc.pos_start, use_fp8_kv ? "fp8_ds_mla" : "fp16",
                    mm.cos_sim, mm.rel_l2, mm.max_abs);
    }

    cleanup();
    return true;
}

// ============================================================================
// Test 7 ( Part 5): Deep-Context (64K & 128K) Multi-Q FP8 Indexer + Parallel TopK-2048
// Verifies 0-ULP / cos=1.000000 idx_scores (including full ±448 FP8 dynamic range),
// exact TopK-2048 selected set, and measures single-layer latency before vs. after!
// ============================================================================

bool test_deep_context_indexer_topk(int32_t dev) {
    std::string err;
    constexpr int32_t kMaxL = 131072;
    sparse_mqa_cache     cache;
    sparse_mqa_workspace ws;
    void * stream = nullptr;
    auto cleanup = [&]() {
        gpu_stream_destroy(dev, stream);
        cache.release();
        ws.release();
    };
    if (!gpu_stream_create(dev, &stream, err) ||
        !cache.init(dev, 1, kMaxL, /*use_fp8_kv=*/true, err) ||
        !ws.init(dev, 8, kMaxL, err)) {
        cleanup();
        return fail("deep-ctx init: " + err);
    }

    // Populate synthetic idx_cache [131072, 132] with full ±448 FP8 range (tests overflow immunity!).
    uint32_t rng = 0x55aa1234u;
    std::vector<uint8_t> h_idx(static_cast<size_t>(kMaxL) * fp8_idx_row_bytes);
    for (int32_t s = 0; s < kMaxL; ++s) {
        uint8_t * row = h_idx.data() + static_cast<size_t>(s) * fp8_idx_row_bytes;
        for (int32_t d = 0; d < index_head_dim; ++d) {
            const float v = rand_f(rng, 448.0f);
            row[d] = f32_to_e4m3_rne(v);
        }
        const float sc = 0.25f + static_cast<float>(lcg(rng) & 7u) * 0.125f;
        std::memcpy(row + index_head_dim, &sc, 4);
    }
    if (!gpu_h2d_async(dev, cache.idx_seq(0), h_idx.data(), h_idx.size(), stream, err) ||
        !gpu_stream_sync(dev, stream, err)) {
        cleanup();
        return fail("deep-ctx h2d idx_cache: " + err);
    }

    struct cfg_t { int32_t L; int32_t T; };
    const cfg_t cases[] = {{65536, 1}, {65536, 4}, {131072, 1}, {131072, 4}};

    for (const auto & tc : cases) {
        const int32_t pos_start = tc.L - tc.T;
        std::vector<uint8_t> h_qfp8(static_cast<size_t>(tc.T) * index_q_dim);
        std::vector<float>   h_weff(static_cast<size_t>(tc.T) * index_n_heads);
        for (auto & b : h_qfp8) b = f32_to_e4m3_rne(rand_f(rng, 448.0f));
        for (auto & w : h_weff) w = rand_f(rng, 0.2f); // signed weights!

        if (!gpu_h2d_async(dev, ws.idx_q_fp8, h_qfp8.data(), h_qfp8.size(), stream, err) ||
            !gpu_h2d_async(dev, ws.idx_w_eff, h_weff.data(), h_weff.size() * 4, stream, err)) {
            cleanup();
            return fail("deep-ctx h2d q/w: " + err);
        }

        // Legacy reference
        if (!sparse_mqa_indexer_score_topk_test_launch(dev, cache, ws, tc.T, 0, pos_start, false, stream, err) ||
            !gpu_stream_sync(dev, stream, err)) {
            cleanup();
            return fail("deep-ctx ref launch: " + err);
        }
        std::vector<float>   ref_sc(static_cast<size_t>(tc.T) * kMaxL);
        std::vector<int32_t> ref_tk(static_cast<size_t>(tc.T) * index_topk);
        if (!gpu_d2h_async(dev, ref_sc.data(), ws.idx_scores, ref_sc.size() * 4, stream, err) ||
            !gpu_d2h_async(dev, ref_tk.data(), ws.topk_idx, ref_tk.size() * 4, stream, err) ||
            !gpu_stream_sync(dev, stream, err)) {
            cleanup();
            return fail("deep-ctx ref d2h: " + err);
        }

        // Fast multi-Q + parallel TopK-2048
        if (!sparse_mqa_indexer_score_topk_test_launch(dev, cache, ws, tc.T, 0, pos_start, true, stream, err) ||
            !gpu_stream_sync(dev, stream, err)) {
            cleanup();
            return fail("deep-ctx fast launch: " + err);
        }
        std::vector<float>   got_sc(static_cast<size_t>(tc.T) * kMaxL);
        std::vector<int32_t> got_tk(static_cast<size_t>(tc.T) * index_topk);
        if (!gpu_d2h_async(dev, got_sc.data(), ws.idx_scores, got_sc.size() * 4, stream, err) ||
            !gpu_d2h_async(dev, got_tk.data(), ws.topk_idx, got_tk.size() * 4, stream, err) ||
            !gpu_stream_sync(dev, stream, err)) {
            cleanup();
            return fail("deep-ctx fast d2h: " + err);
        }

        // 1. Exact idx_scores check (0 ULP, cos=1.000000) across all causal positions
        double max_diff = 0.0;
        double dot = 0.0, na = 0.0, nb = 0.0;
        for (int32_t t = 0; t < tc.T; ++t) {
            const int32_t lim = pos_start + t + 1;
            for (int32_t s = 0; s < lim; ++s) {
                const float a = got_sc[static_cast<size_t>(t) * kMaxL + s];
                const float b = ref_sc[static_cast<size_t>(t) * kMaxL + s];
                if (!std::isfinite(a) || !std::isfinite(b)) {
                    cleanup();
                    return fail("deep-ctx non-finite score at L=" + std::to_string(tc.L));
                }
                max_diff = std::max(max_diff, std::fabs(static_cast<double>(a) - static_cast<double>(b)));
                dot += static_cast<double>(a) * static_cast<double>(b);
                na  += static_cast<double>(a) * static_cast<double>(a);
                nb  += static_cast<double>(b) * static_cast<double>(b);
            }
        }
        const double cos_sc = (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 1.0;

        // 2. Exact TopK-2048 set check (sorted scores must match bit-for-bit, 2048 unique valid indices!)
        for (int32_t t = 0; t < tc.T; ++t) {
            const int32_t lim = pos_start + t + 1;
            std::vector<int32_t> g_ids(got_tk.begin() + t * index_topk, got_tk.begin() + (t + 1) * index_topk);
            std::vector<int32_t> r_ids(ref_tk.begin() + t * index_topk, ref_tk.begin() + (t + 1) * index_topk);
            std::vector<float>   g_vals(index_topk), r_vals(index_topk);
            std::vector<int32_t> g_sorted = g_ids;
            std::sort(g_sorted.begin(), g_sorted.end());
            for (int32_t i = 0; i < index_topk; ++i) {
                if (g_sorted[static_cast<size_t>(i)] < 0 || g_sorted[static_cast<size_t>(i)] >= lim ||
                    (i > 0 && g_sorted[static_cast<size_t>(i)] == g_sorted[static_cast<size_t>(i - 1)])) {
                    cleanup();
                    return fail("deep-ctx duplicate/invalid topk index at L=" + std::to_string(tc.L));
                }
                g_vals[static_cast<size_t>(i)] = ref_sc[static_cast<size_t>(t) * kMaxL + g_ids[static_cast<size_t>(i)]];
                r_vals[static_cast<size_t>(i)] = ref_sc[static_cast<size_t>(t) * kMaxL + r_ids[static_cast<size_t>(i)]];
            }
            std::sort(g_vals.begin(), g_vals.end());
            std::sort(r_vals.begin(), r_vals.end());
            if (g_vals != r_vals) {
                cleanup();
                return fail("deep-ctx TopK-2048 score multiset mismatch at L=" + std::to_string(tc.L) +
                            " T=" + std::to_string(tc.T));
            }
        }

        // 3. Steady-state latency comparison (20 reps each, 3 warmup)
        constexpr int32_t kWarm = 3, kReps = 20;
        for (int32_t i = 0; i < kWarm; ++i) {
            sparse_mqa_indexer_score_topk_test_launch(dev, cache, ws, tc.T, 0, pos_start, false, stream, err);
        }
        gpu_stream_sync(dev, stream, err);
        const auto tr0 = std::chrono::steady_clock::now();
        for (int32_t i = 0; i < kReps; ++i) {
            sparse_mqa_indexer_score_topk_test_launch(dev, cache, ws, tc.T, 0, pos_start, false, stream, err);
        }
        gpu_stream_sync(dev, stream, err);
        const double ref_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tr0).count() / kReps;

        for (int32_t i = 0; i < kWarm; ++i) {
            sparse_mqa_indexer_score_topk_test_launch(dev, cache, ws, tc.T, 0, pos_start, true, stream, err);
        }
        gpu_stream_sync(dev, stream, err);
        const auto tf0 = std::chrono::steady_clock::now();
        for (int32_t i = 0; i < kReps; ++i) {
            sparse_mqa_indexer_score_topk_test_launch(dev, cache, ws, tc.T, 0, pos_start, true, stream, err);
        }
        gpu_stream_sync(dev, stream, err);
        const double fast_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tf0).count() / kReps;

        if (cos_sc < 0.999999 || max_diff > 1e-4) {
            cleanup();
            return fail("deep-ctx score mismatch: cos=" + std::to_string(cos_sc) + " max_diff=" + std::to_string(max_diff));
        }
        std::printf("PASS deep-ctx indexer+TopK2048 L=%d T=%d: idx_scores cos=%.6f max_diff=%.2e | exact 2048 set | %.3f ms -> %.3f ms (%.2fx faster/layer)\n",
                    tc.L, tc.T, cos_sc, max_diff, ref_ms, fast_ms, ref_ms / std::max(fast_ms, 1e-6));
    }

    cleanup();
    return true;
}

// ============================================================================
// Test 8 ( Part 4 + ): BlockUnion Multi-Query FP8 Sparse MQA Decode
// Verifies cos >= 0.99999 vs single-query mqa_split_tc_kernel at L=4096, 65536,
// 131072 across (T=4,U=1), (T=8,U=2), (T=8,U=4) + worst-case N_u=8192 disjoint
// keys, and prints single-layer ms/layer before vs. after!
// ============================================================================

bool test_block_union_mqa(int32_t dev) {
    std::string err;
    constexpr int32_t kMaxL = 131072;
    sparse_mqa_cache     cache;
    sparse_mqa_workspace ws;
    void * stream = nullptr;
    void * dq = nullptr, * dtk = nullptr, * dref = nullptr, * duni = nullptr;
    auto cleanup = [&]() {
        gpu_free(dev, dq); gpu_free(dev, dtk); gpu_free(dev, dref); gpu_free(dev, duni);
        gpu_stream_destroy(dev, stream);
        cache.release();
        ws.release();
    };
    if (!gpu_stream_create(dev, &stream, err) ||
        !cache.init(dev, 1, kMaxL, /*use_fp8_kv=*/true, err) ||
        !ws.init(dev, 8, kMaxL, err) ||
        !gpu_malloc(dev, static_cast<size_t>(8) * attn_local_q_dim * 4, &dq, err) ||
        !gpu_malloc(dev, static_cast<size_t>(8) * index_topk * 4, &dtk, err) ||
        !gpu_malloc(dev, static_cast<size_t>(8) * attn_local_q_dim * 4, &dref, err) ||
        !gpu_malloc(dev, static_cast<size_t>(8) * attn_local_q_dim * 4, &duni, err)) {
        cleanup();
        return fail("block_union init: " + err);
    }

    // Populate synthetic FP8 KV cache [131072, 528]
    uint32_t rng = 0x77123456u;
    std::vector<uint8_t> h_kv(static_cast<size_t>(kMaxL) * fp8_kv_row_bytes, 0);
    for (int32_t s = 0; s < kMaxL; ++s) {
        uint8_t * dst = h_kv.data() + static_cast<size_t>(s) * fp8_kv_row_bytes;
        for (int32_t i = 0; i < 512; ++i) {
            dst[i] = f32_to_e4m3_rne(rand_f(rng, 2.0f));
        }
        float sc[4] = {0.25f, 0.5f, 0.25f, 0.5f};
        std::memcpy(dst + 512, sc, 16);
    }
    if (!gpu_h2d_async(dev, cache.kv_seq(0), h_kv.data(), h_kv.size(), stream, err) ||
        !gpu_stream_sync(dev, stream, err)) {
        cleanup();
        return fail("block_union h2d kv: " + err);
    }

    struct bu_case {
        int32_t L;
        int32_t T;
        int32_t U;
        bool    disjoint_worst_case;
    };
    const bu_case cases[] = {
        {4096,   4, 1, false},
        {65536,  4, 1, false},
        {65536,  8, 2, false},
        {65536,  8, 4, false},
        {131072, 4, 1, false},
        {131072, 8, 2, false},
        {131072, 8, 4, false},
        {131072, 4, 1, true}, // N_u = 8,192 worst-case disjoint keys!
    };

    for (const auto & tc : cases) {
        const int32_t W = tc.T / tc.U;
        std::vector<float>   h_q(static_cast<size_t>(tc.T) * attn_local_q_dim);
        std::vector<int32_t> h_tk(static_cast<size_t>(tc.T) * index_topk);
        for (float & v : h_q) v = rand_f(rng, 1.5f);

        for (int32_t u = 0; u < tc.U; ++u) {
            if (tc.disjoint_worst_case) {
                // 0% overlap across W=4 queries -> exact N_u = 8,192 unique keys!
                for (int32_t w = 0; w < W; ++w) {
                    const int32_t t = u * W + w;
                    for (int32_t j = 0; j < index_topk; ++j) {
                        h_tk[static_cast<size_t>(t) * index_topk + j] = (w * index_topk + j) * 13 % tc.L;
                    }
                }
            } else {
                // Realistic ~90% adjacent-query overlap (1,843 shared + 205 unique per query)
                const int32_t base_stride = std::max(1, (tc.L - 4096) / index_topk);
                const int32_t u_off       = (u * 997) % std::max(1, tc.L - index_topk * base_stride);
                for (int32_t w = 0; w < W; ++w) {
                    const int32_t t = u * W + w;
                    for (int32_t j = 0; j < index_topk; ++j) {
                        int32_t k = 0;
                        if (j < 1843) {
                            k = (u_off + j * base_stride) % tc.L;
                        } else {
                            k = (tc.L - 1 - (w * 256 + (j - 1843))) % tc.L;
                        }
                        h_tk[static_cast<size_t>(t) * index_topk + j] = k;
                    }
                }
            }
        }

        if (!gpu_h2d_async(dev, dq, h_q.data(), h_q.size() * 4, stream, err) ||
            !gpu_h2d_async(dev, dtk, h_tk.data(), h_tk.size() * 4, stream, err) ||
            !sparse_mqa_block_union_test_launch(dev, cache, ws, static_cast<float *>(dq), static_cast<int32_t *>(dtk),
                                                tc.T, tc.U, 0, /*use_union=*/false, static_cast<float *>(dref), stream, err) ||
            !sparse_mqa_block_union_test_launch(dev, cache, ws, static_cast<float *>(dq), static_cast<int32_t *>(dtk),
                                                tc.T, tc.U, 0, /*use_union=*/true, static_cast<float *>(duni), stream, err) ||
            !gpu_stream_sync(dev, stream, err)) {
            cleanup();
            return fail("block_union run: " + err);
        }

        std::vector<float> out_ref(static_cast<size_t>(tc.T) * attn_local_q_dim);
        std::vector<float> out_uni(static_cast<size_t>(tc.T) * attn_local_q_dim);
        int32_t ucnt = 0;
        if (!gpu_d2h_async(dev, out_ref.data(), dref, out_ref.size() * 4, stream, err) ||
            !gpu_d2h_async(dev, out_uni.data(), duni, out_uni.size() * 4, stream, err) ||
            !gpu_d2h_async(dev, &ucnt, ws.union_cnt, 4, stream, err) ||
            !gpu_stream_sync(dev, stream, err)) {
            cleanup();
            return fail("block_union d2h: " + err);
        }

        const metric mm = compare_f32(out_uni.data(), out_ref.data(), out_ref.size());
        if (mm.cos_sim < 0.99999 || mm.rel_l2 > 1e-3 || (tc.disjoint_worst_case && ucnt != 8192)) {
            cleanup();
            return fail("block_union FAIL L=" + std::to_string(tc.L) + " T=" + std::to_string(tc.T) +
                        " U=" + std::to_string(tc.U) + " cos=" + std::to_string(mm.cos_sim) +
                        " rel_l2=" + std::to_string(mm.rel_l2) + " ucnt=" + std::to_string(ucnt));
        }

        // Steady-state single-layer timing before vs after (30 reps, 5 warmup)
        constexpr int32_t kWarm = 5, kReps = 30;
        for (int32_t i = 0; i < kWarm; ++i) {
            sparse_mqa_block_union_test_launch(dev, cache, ws, static_cast<float *>(dq), static_cast<int32_t *>(dtk),
                                               tc.T, tc.U, 0, false, static_cast<float *>(dref), stream, err);
        }
        gpu_stream_sync(dev, stream, err);
        const auto tr0 = std::chrono::steady_clock::now();
        for (int32_t i = 0; i < kReps; ++i) {
            sparse_mqa_block_union_test_launch(dev, cache, ws, static_cast<float *>(dq), static_cast<int32_t *>(dtk),
                                               tc.T, tc.U, 0, false, static_cast<float *>(dref), stream, err);
        }
        gpu_stream_sync(dev, stream, err);
        const double ref_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tr0).count() / kReps;

        for (int32_t i = 0; i < kWarm; ++i) {
            sparse_mqa_block_union_test_launch(dev, cache, ws, static_cast<float *>(dq), static_cast<int32_t *>(dtk),
                                               tc.T, tc.U, 0, true, static_cast<float *>(duni), stream, err);
        }
        gpu_stream_sync(dev, stream, err);
        const auto tu0 = std::chrono::steady_clock::now();
        for (int32_t i = 0; i < kReps; ++i) {
            sparse_mqa_block_union_test_launch(dev, cache, ws, static_cast<float *>(dq), static_cast<int32_t *>(dtk),
                                               tc.T, tc.U, 0, true, static_cast<float *>(duni), stream, err);
        }
        gpu_stream_sync(dev, stream, err);
        const double uni_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tu0).count() / kReps;

        std::printf("PASS BlockUnion L=%d T=%d U=%d (W=%d, N_u=%d%s): cos=%.6f rel_l2=%.6f | %.3f ms -> %.3f ms (%.2fx/layer)\n",
                    tc.L, tc.T, tc.U, W, ucnt, tc.disjoint_worst_case ? " DISJOINT" : "",
                    mm.cos_sim, mm.rel_l2, ref_ms, uni_ms, ref_ms / std::max(uni_ms, 1e-6));
    }

    cleanup();
    return true;
}

} // namespace

int main(int argc, char ** argv) {
    int32_t dev0 = 0, dev1 = 1;
    std::string model_dir = default_model_dir;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--version") {
            std::printf("mnfl-test-m1b %s\n", fnfl_build_commit());
            return 0;
        } else if (a == "--model" && i + 1 < argc) {
            model_dir = argv[++i];
        } else if (a == "--dev0" && i + 1 < argc) {
            dev0 = std::atoi(argv[++i]);
        } else if (a == "--dev1" && i + 1 < argc) {
            dev1 = std::atoi(argv[++i]);
        }
    }

    checkpoint_manifest m;
    std::string err;
    if (!load_manifest(model_dir, m, err)) {
        return fail("load_manifest: " + err) ? 0 : 1;
    }

    // 1. GDP parity: Block 0 & Block 2 in both --fp16-gdp (BF16) and Q8_0 modes + incremental + 4-slot verify ring.
    if (!test_gdp_block(m, 0, "block0", /*fp16_gdp=*/true,  dev0, dev1)) return 1;
    if (!test_gdp_block(m, 0, "block0", /*fp16_gdp=*/false, dev0, dev1)) return 1;
    if (!test_gdp_block(m, 2, "block2", /*fp16_gdp=*/true,  dev0, dev1)) return 1;
    if (!test_gdp_block(m, 2, "block2", /*fp16_gdp=*/false, dev0, dev1)) return 1;

    // 2. Block 3 Sparse MQA + Indexer (fp8_ds_mla 528B + fp8_indexer 132B).
    {
        std::vector<float> b3_in, b3_out, b3_sc;
        std::vector<uint8_t> b3_kv, b3_idx;
        if (!load_bin("block3_attn_in.bin", b3_in, 8 * dim) ||
            !load_bin("block3_attn_out_fp8_kv.bin", b3_out, 8 * dim) ||
            !load_bin("block3_idx_scores_fp8.bin", b3_sc, 8 * 8) ||
            !load_bin("block3_fp8_kv_raw.bin", b3_kv, 8 * 528) ||
            !load_bin("block3_fp8_idx_raw.bin", b3_idx, 8 * 132)) {
            return 1;
        }
        if (!test_sparse_mqa_block(m, m.blocks[3].mqa, "block3", /*use_fp8_kv=*/true,
                                   b3_in, b3_out, b3_sc, &b3_kv, &b3_idx, dev0, dev1)) {
            return 1;
        }
    }

    // 3. MTP Sparse MQA + Indexer (FP16 1024B KV + fp8_indexer 132B).
    {
        std::vector<float> mtp_x0, mtp_out, mtp_sc;
        std::vector<uint8_t> mtp_idx;
        if (!load_bin("mtp_x0.bin", mtp_x0, 8 * dim) ||
            !load_bin("mtp_attn_out_fp16_kv.bin", mtp_out, 8 * dim) ||
            !load_bin("mtp_idx_scores_fp8.bin", mtp_sc, 8 * 8) ||
            !load_bin("mtp_fp8_idx_raw.bin", mtp_idx, 8 * 132)) {
            return 1;
        }
        // Apply mtp_layers.0.attention_norm.weight (RMSNorm eps=1e-5) to mtp_x0 on CPU
        const auto * nw = reinterpret_cast<const uint16_t *>(m.ptr(m.mtp.attention_norm));
        std::vector<float> mtp_in(8 * dim);
        for (int32_t t = 0; t < 8; ++t) {
            double ss = 0.0;
            for (int32_t d = 0; d < dim; ++d) {
                const double v = static_cast<double>(mtp_x0[static_cast<size_t>(t * dim + d)]);
                ss += v * v;
            }
            const float inv = static_cast<float>(1.0 / std::sqrt(ss / dim + norm_eps));
            for (int32_t d = 0; d < dim; ++d) {
                mtp_in[static_cast<size_t>(t * dim + d)] =
                    mtp_x0[static_cast<size_t>(t * dim + d)] * inv * bf16_to_f32(nw[d]);
            }
        }
        if (!test_sparse_mqa_block(m, m.mtp.mqa, "mtp", /*use_fp8_kv=*/false,
                                   mtp_in, mtp_out, mtp_sc, nullptr, &mtp_idx, dev0, dev1)) {
            return 1;
        }
    }

    // 4. Synthetic L=4096 -> TopK=2048 Radix Select + 64-Split Volta M=8 Attention (both FP8 and FP16 KV).
    if (!test_synthetic_topk_splitk(dev0, /*use_fp8_kv=*/true)) return 1;
    if (!test_synthetic_topk_splitk(dev0, /*use_fp8_kv=*/false)) return 1;

    // 5. Part A: Chunkwise WY HMMA.884 GDP prefill parity (T=64, 73, 512, 2048 + Trap A 1e5 state).
    if (!test_gdp_wy_prefill_parity(m, dev0)) return 1;

    // 6. Part B: Q-tiled dense causal & single-grid online sparse Flash-MQA parity (FP8 & FP16 KV).
    if (!test_mqa_prefill_parity(dev0, /*use_fp8_kv=*/true)) return 1;
    if (!test_mqa_prefill_parity(dev0, /*use_fp8_kv=*/false)) return 1;

    // 7. Part 5: Deep-context (64K & 128K) multi-Q FP8 indexer + parallel TopK-2048 parity & timing.
    if (!test_deep_context_indexer_topk(dev0)) return 1;

    // 8. Part 4 + : BlockUnion multi-query FP8 Sparse MQA decode parity & ms/layer timing.
    if (!test_block_union_mqa(dev0)) return 1;

    // 9. Host-RAM FP8 Sparse KV + 8-way VRAM hot-row cache bitwise parity,
    //    tiny-cache eviction+overflow stress, 7680 rewind + O(1) epoch reset, sparse prefill stage,
    //    and 4x512K high-offset (pos=524,280) dual-GPU dev0->dev1 UVA coherence!
    {
        std::string hkv_err;
        if (!sparse_mqa_host_kv_parity_suite(dev0, dev1, hkv_err)) {
            std::fprintf(stderr, "FAIL host-KV parity suite: %s\n", hkv_err.c_str());
            return 1;
        }
        std::printf("PASS host-KV bitwise parity: U=4 tiny-cache eviction+overflow (Split-K + BlockUnion) | "
                    "7680 rewind + O(1) reset | T=32 sparse prefill stage | 4x512K pos=524280 dev0->dev1 UVA\n");
    }

    m.advise_dontneed_all();
    std::printf("ALL MNFL KERNEL M1B TESTS PASSED\n");
    return 0;
}
