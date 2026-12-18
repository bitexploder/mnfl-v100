#include "fn/mnfl/loader/weights.h"

#include "fn/mnfl/loader/quant_gpu.h"
#include "fn/mnfl/quant_ref.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <thread>
#include <vector>

namespace fn::mnfl {

namespace {

constexpr uint64_t kAlign = 256;
constexpr size_t   kStageBytes = 64ULL * 1024ULL * 1024ULL; // 64 MiB pinned host + device scratch

uint64_t align_up(uint64_t v, uint64_t a = kAlign) {
    return (v + a - 1) & ~(a - 1);
}

uint64_t q6_bytes(int64_t rows, int64_t cols) {
    return static_cast<uint64_t>(rows) * static_cast<uint64_t>(cols / q6_k_group) * q6_k_block_bytes;
}

struct arena_bump {
    uint8_t * base   = nullptr;
    uint64_t  offset = 0;
    uint64_t  cap    = 0;
    bool      count_only = false;

    template <typename T>
    T * alloc(uint64_t count) {
        const uint64_t bytes = count * sizeof(T);
        const uint64_t off   = align_up(offset);
        offset = off + bytes;
        if (count_only) {
            return nullptr;
        }
        return reinterpret_cast<T *>(base + off);
    }
};

// Plan exact byte offsets for one TP2 card (or assign pointers when count_only == false).
void layout_card(arena_bump & a, const load_options & opts, int32_t block_begin, int32_t block_end, card_weights & cw) {
    const mat_dtype gdp_dt  = opts.fp16_gdp ? mat_dtype::f16 : mat_dtype::q8_0;
    const mat_dtype head_dt = opts.q6k_head ? mat_dtype::q6_k : mat_dtype::q8_0;

    auto alloc_mxfp8 = [&](mxfp8_mat & m, int32_t rows, int32_t cols) {
        m.rows     = rows;
        m.cols     = cols;
        m.data     = a.alloc<uint8_t>(static_cast<uint64_t>(rows) * cols);
        m.scale    = a.alloc<uint8_t>(static_cast<uint64_t>(rows) * (cols / mx_group));
        m.row_emax = a.alloc<uint8_t>(static_cast<uint64_t>(rows));
    };

    auto alloc_qmat = [&](quant_mat & m, mat_dtype dt, int32_t rows, int32_t cols) {
        m.dtype    = dt;
        m.rows     = rows;
        m.cols     = cols;
        m.scale    = nullptr;
        m.row_dmax = nullptr;
        if (dt == mat_dtype::f16) {
            m.data = a.alloc<uint8_t>(static_cast<uint64_t>(rows) * cols * 2ULL);
        } else if (dt == mat_dtype::q8_0) {
            m.data     = a.alloc<uint8_t>(static_cast<uint64_t>(rows) * cols);
            m.scale    = a.alloc<uint16_t>(static_cast<uint64_t>(rows) * (cols / q8_0_group));
            m.row_dmax = a.alloc<float>(static_cast<uint64_t>(rows));
        } else {
            m.data = a.alloc<uint8_t>(q6_bytes(rows, cols));
        }
    };

    auto alloc_wide = [&](wide_conn_dev & w) {
        w.read_logit      = a.alloc<float>(num_residual_streams);
        w.write_logit     = a.alloc<float>(num_residual_streams);
        w.retention_logit = a.alloc<float>(num_residual_streams);
    };

    auto alloc_mqa = [&](sparse_mqa_weights_dev & m) {
        alloc_mxfp8(m.qkv_proj, attn_local_qkv_dim, dim);
        alloc_mxfp8(m.wo, dim, attn_local_q_dim);
        alloc_mxfp8(m.idx_wq_b, index_q_dim, dim);
        m.idx_wk_weights     = a.alloc<uint16_t>(static_cast<uint64_t>(index_kw_dim) * dim);
        m.idx_q_input_weight = a.alloc<float>(dim);
        m.idx_q_input_bias   = a.alloc<float>(dim);
        m.idx_k_norm_weight  = a.alloc<float>(index_head_dim);
        m.idx_k_norm_bias    = a.alloc<float>(index_head_dim);
    };

    auto alloc_moe = [&](moe_weights_dev & m, bool has_wide_reader) {
        m.w1_bundled    = a.alloc<uint8_t>(static_cast<uint64_t>(moe_n_experts) * static_cast<uint64_t>(mxfp4_w1_expert_bytes));
        m.w2_bundled    = a.alloc<uint8_t>(static_cast<uint64_t>(moe_n_experts) * static_cast<uint64_t>(mxfp4_w2_expert_bytes));
        m.w1_row_emax   = a.alloc<uint8_t>(static_cast<uint64_t>(moe_n_experts) * static_cast<uint64_t>(moe_local_inter));
        m.w2_row_emax   = a.alloc<uint8_t>(static_cast<uint64_t>(moe_n_experts) * static_cast<uint64_t>(moe_latent));
        alloc_mxfp8(m.shared_w1, moe_local_inter, dim);
        alloc_mxfp8(m.shared_w2, dim, moe_local_inter);
        alloc_qmat(m.down_proj, mat_dtype::q8_0, moe_latent, dim);
        alloc_qmat(m.up_proj, mat_dtype::q8_0, dim, moe_local_latent);
        m.gate          = a.alloc<uint16_t>(static_cast<uint64_t>(moe_n_experts) * dim);
        m.router_biases = a.alloc<float>(moe_n_experts);
        m.routed_norm   = a.alloc<float>(moe_latent);
        m.shortcut_norm = a.alloc<float>(dim);
        if (has_wide_reader) {
            m.shortcut_reader = a.alloc<float>(num_residual_streams);
        }
    };

    cw.blocks.resize(static_cast<size_t>(block_end - block_begin));
    for (int32_t i = block_begin; i < block_end; ++i) {
        block_weights_dev & blk = cw.blocks[static_cast<size_t>(i - block_begin)];
        blk.spec = nano_layout.blocks[static_cast<size_t>(i)];
        blk.attention_norm = a.alloc<float>(dim);
        alloc_wide(blk.attention_conn);
        if (blk.spec.mixer == mixer_kind::gdp) {
            alloc_qmat(blk.gdp.wqkv_gate, gdp_dt, gdp_local_qkv_gate, dim);
            alloc_qmat(blk.gdp.wo, gdp_dt, dim, gdp_local_o_dim);
            blk.gdp.w_decay_beta = a.alloc<uint16_t>(static_cast<uint64_t>(gdp_local_db_dim) * dim);
            blk.gdp.conv1d       = a.alloc<uint16_t>(static_cast<uint64_t>(gdp_local_conv_dim) * gdp_conv_kernel);
            blk.gdp.a_log        = a.alloc<float>(gdp_local_v_heads);
            blk.gdp.dt_bias      = a.alloc<float>(gdp_local_v_heads);
            blk.gdp.o_norm       = a.alloc<float>(gdp_local_o_dim);
        } else {
            alloc_mqa(blk.mqa);
        }

        if (blk.spec.ffn == ffn_kind::dense) {
            blk.ffn_norm = a.alloc<float>(dim);
            alloc_wide(blk.ffn_conn);
            alloc_mxfp8(blk.dense.w1, dense_local_inter, dim);
            alloc_mxfp8(blk.dense.w2, dim, dense_local_inter);
        } else if (blk.spec.ffn == ffn_kind::moe) {
            blk.ffn_norm = a.alloc<float>(dim);
            alloc_wide(blk.ffn_conn);
            alloc_moe(blk.moe, /*has_wide_reader=*/true);
        }
    }

    // Both Front, Back, and Standalone carry TP2-sharded tok_embeddings (FP16; Back needs it for MTP).
    cw.tok_embeddings = a.alloc<uint16_t>(static_cast<uint64_t>(vocab_half) * dim);

    if (opts.role == stage_role::back || opts.role == stage_role::standalone) {
        cw.mtp.mtp_norm_e     = a.alloc<float>(dim);
        cw.mtp.mtp_norm_h     = a.alloc<float>(dim);
        cw.mtp.mtp_norm       = a.alloc<float>(dim);
        alloc_mxfp8(cw.mtp.mtp_linear, mtp_linear_out, mtp_linear_in / tp_size);
        cw.mtp.attention_norm = a.alloc<float>(dim);
        alloc_mqa(cw.mtp.mqa);
        cw.mtp.ffn_norm       = a.alloc<float>(dim);
        alloc_moe(cw.mtp.moe, /*has_wide_reader=*/false);

        cw.wide_residual_readout = a.alloc<float>(num_residual_streams);
        cw.final_norm            = a.alloc<float>(dim);
        alloc_qmat(cw.output_head, head_dt, vocab_half, dim);
    }
}

struct card_uploader {
    const checkpoint_manifest & m;
    int32_t   dev         = 0;
    int32_t   rank        = 0;
    void *    stream      = nullptr;
    uint8_t * h_stage     = nullptr;
    uint8_t * d_stage     = nullptr;
    int32_t * d_bad_scale = nullptr;

    bool init(std::string & err) {
        if (!gpu_stream_create(dev, &stream, err)) return false;
        void * hp = nullptr;
        void * dp = nullptr;
        void * bp = nullptr;
        if (!gpu_malloc_host(kStageBytes, &hp, err)) return false;
        if (!gpu_malloc(dev, kStageBytes, &dp, err)) {
            gpu_free_host(hp);
            return false;
        }
        if (!gpu_malloc(dev, sizeof(int32_t), &bp, err)) {
            gpu_free(dev, dp);
            gpu_free_host(hp);
            return false;
        }
        h_stage     = static_cast<uint8_t *>(hp);
        d_stage     = static_cast<uint8_t *>(dp);
        d_bad_scale = static_cast<int32_t *>(bp);
        return gpu_memset_async(dev, d_bad_scale, 0, sizeof(int32_t), stream, err);
    }

    void destroy() {
        if (d_bad_scale) { gpu_free(dev, d_bad_scale); d_bad_scale = nullptr; }
        if (d_stage)     { gpu_free(dev, d_stage);     d_stage     = nullptr; }
        if (h_stage)     { gpu_free_host(h_stage);     h_stage     = nullptr; }
        if (stream)      { gpu_stream_destroy(dev, stream); stream = nullptr; }
    }

    // Stream arbitrary host bytes to device in <= kStageBytes chunks via pinned host buffer.
    bool upload_raw(void * dst_dev, const uint8_t * src, size_t bytes, std::string & err) {
        size_t off = 0;
        while (off < bytes) {
            const size_t chunk = std::min(kStageBytes, bytes - off);
            std::memcpy(h_stage, src + off, chunk);
            if (!gpu_h2d_async(dev, static_cast<uint8_t *>(dst_dev) + off, h_stage, chunk, stream, err)) return false;
            if (!gpu_stream_sync(dev, stream, err)) return false;
            off += chunk;
        }
        return true;
    }

    bool upload_tensor(void * dst_dev, const tensor_ref & ref, std::string & err) {
        return upload_raw(dst_dev, m.ptr(ref), static_cast<size_t>(ref.bytes()), err);
    }

    bool upload_bf16_to_f16_slice_rows(uint16_t * dst_dev, const tensor_ref & ref,
                                       int64_t row_start, int64_t row_count, int64_t cols, std::string & err) {
        const size_t row_bytes = static_cast<size_t>(cols) * 2ULL;
        const uint8_t * src = m.ptr(ref) + static_cast<size_t>(row_start) * row_bytes;
        const size_t total_bytes = static_cast<size_t>(row_count) * row_bytes;
        size_t off = 0;
        while (off < total_bytes) {
            const size_t chunk = std::min(kStageBytes, total_bytes - off);
            std::memcpy(h_stage, src + off, chunk);
            if (!gpu_h2d_async(dev, d_stage, h_stage, chunk, stream, err)) return false;
            if (!gpu_bf16_to_f16(dev, reinterpret_cast<const uint16_t *>(d_stage),
                                 dst_dev + (off / 2ULL), static_cast<int64_t>(chunk / 2ULL),
                                 d_bad_scale, stream, err)) {
                return false;
            }
            if (!gpu_stream_sync(dev, stream, err)) return false;
            off += chunk;
        }
        return true;
    }

    bool upload_bf16_to_f16_tensor(uint16_t * dst_dev, const tensor_ref & ref, std::string & err) {
        return upload_bf16_to_f16_slice_rows(dst_dev, ref, 0, static_cast<int64_t>(ref.bytes() / 2ULL), 1, err);
    }

    bool upload_bf16_to_f32_slice(float * dst_dev, const tensor_ref & ref,
                                  int64_t elem_start, int64_t count, std::string & err) {
        const size_t bytes = static_cast<size_t>(count) * 2ULL;
        std::memcpy(h_stage, m.ptr(ref) + static_cast<size_t>(elem_start) * 2ULL, bytes);
        if (!gpu_h2d_async(dev, d_stage, h_stage, bytes, stream, err)) return false;
        if (!gpu_bf16_to_f32(dev, reinterpret_cast<const uint16_t *>(d_stage), dst_dev, count, stream, err)) return false;
        return gpu_stream_sync(dev, stream, err);
    }

    bool upload_bf16_to_f32_tensor(float * dst_dev, const tensor_ref & ref, std::string & err) {
        return upload_bf16_to_f32_slice(dst_dev, ref, 0, static_cast<int64_t>(ref.bytes() / 2ULL), err);
    }

    bool upload_wide_conn(const wide_conn_ref & src, const wide_conn_dev & dst, std::string & err) {
        return upload_bf16_to_f32_slice(dst.read_logit, src.read_logit, 0, num_residual_streams, err) &&
               upload_bf16_to_f32_slice(dst.write_logit, src.write_logit, 0, num_residual_streams, err) &&
               upload_bf16_to_f32_slice(dst.retention_logit, src.retention_logit, 0, num_residual_streams, err);
    }

    // Upload a BF16 [total_rows, total_cols] sub-slice [row_start..+rows, col_start..+cols] and quantize to Q8_0/Q6_K/BF16.
    bool upload_quant_slice(const quant_mat & dst, const tensor_ref & ref,
                            int64_t total_cols, int64_t row_start, int64_t col_start,
                            int64_t rows, int64_t cols, int64_t dst_row_offset, std::string & err) {
        const uint8_t * src_base = m.ptr(ref);
        const size_t src_row_b   = static_cast<size_t>(total_cols) * 2ULL;
        const size_t sub_row_b   = static_cast<size_t>(cols) * 2ULL;
        const int64_t raw_max    = std::max<int64_t>(1, static_cast<int64_t>(kStageBytes / sub_row_b));
        const int64_t max_rows   = (dst.dtype == mat_dtype::q8_0 && raw_max >= 32) ? ((raw_max / 32) * 32) : raw_max;

        for (int64_t r0 = 0; r0 < rows; r0 += max_rows) {
            const int64_t nr = std::min(max_rows, rows - r0);
            if (col_start == 0 && cols == total_cols) {
                std::memcpy(h_stage, src_base + static_cast<size_t>(row_start + r0) * src_row_b,
                            static_cast<size_t>(nr) * sub_row_b);
            } else {
                for (int64_t i = 0; i < nr; ++i) {
                    const uint8_t * srow = src_base + static_cast<size_t>(row_start + r0 + i) * src_row_b +
                                           static_cast<size_t>(col_start) * 2ULL;
                    std::memcpy(h_stage + static_cast<size_t>(i) * sub_row_b, srow, sub_row_b);
                }
            }

            const size_t chunk_b = static_cast<size_t>(nr) * sub_row_b;
            const int64_t out_r  = dst_row_offset + r0;

            if (dst.dtype == mat_dtype::f16) {
                if (!gpu_h2d_async(dev, d_stage, h_stage, chunk_b, stream, err)) return false;
                uint16_t * out_ptr = reinterpret_cast<uint16_t *>(dst.data + static_cast<size_t>(out_r) * sub_row_b);
                if (!gpu_bf16_to_f16(dev, reinterpret_cast<const uint16_t *>(d_stage), out_ptr,
                                     nr * cols, d_bad_scale, stream, err)) {
                    return false;
                }
            } else if (dst.dtype == mat_dtype::q8_0) {
                if (!gpu_h2d_async(dev, d_stage, h_stage, chunk_b, stream, err)) return false;
                uint8_t *  out_q  = dst.data + static_cast<size_t>(out_r) * static_cast<size_t>(cols);
                uint16_t * out_s  = dst.scale + static_cast<size_t>(out_r) * static_cast<size_t>(cols / q8_0_group);
                float *    out_dm = (dst.row_dmax != nullptr) ? (dst.row_dmax + out_r) : nullptr;
                if (!gpu_quantize_q8_0(dev, reinterpret_cast<const uint16_t *>(d_stage), nr, cols,
                                       out_q, out_s, stream, err, out_dm)) {
                    return false;
                }
            } else {
                if (!gpu_h2d_async(dev, d_stage, h_stage, chunk_b, stream, err)) return false;
                uint8_t * out_ptr = dst.data + q6_bytes(out_r, cols);
                if (!gpu_quantize_q6_k(dev, reinterpret_cast<const uint16_t *>(d_stage), nr, cols, out_ptr, stream, err)) {
                    return false;
                }
            }
            if (!gpu_stream_sync(dev, stream, err)) return false;
        }
        return true;
    }

    // Upload a BF16+F32 qscale_weight pair slice and convert to native MXFP8 (FP8 E4M3FN + E8M0) on GPU.
    bool upload_mxfp8_slice(const mxfp8_mat & dst, const mxfp8_pair_ref & ref,
                            int64_t total_cols, int64_t row_start, int64_t col_start,
                            int64_t rows, int64_t cols, std::string & err, int64_t dst_row_offset = 0) {
        const uint8_t * w_base  = m.ptr(ref.weight);
        const uint8_t * s_base  = m.ptr(ref.qscale_weight);
        const size_t w_tot_row  = static_cast<size_t>(total_cols) * 2ULL;
        const size_t w_sub_row  = static_cast<size_t>(cols) * 2ULL;
        const size_t s_tot_row  = static_cast<size_t>(total_cols / mx_group) * 4ULL;
        const size_t s_sub_row  = static_cast<size_t>(cols / mx_group) * 4ULL;
        const size_t row_pack   = align_up(w_sub_row, 16) + align_up(s_sub_row, 16);
        const int64_t raw_max   = std::max<int64_t>(1, static_cast<int64_t>(kStageBytes / row_pack));
        const int64_t max_rows  = (raw_max >= 32) ? ((raw_max / 32) * 32) : raw_max;

        for (int64_t r0 = 0; r0 < rows; r0 += max_rows) {
            const int64_t nr      = std::min(max_rows, rows - r0);
            const size_t w_bytes  = static_cast<size_t>(nr) * w_sub_row;
            const size_t s_off    = align_up(w_bytes, kAlign);
            const size_t s_bytes  = static_cast<size_t>(nr) * s_sub_row;

            if (col_start == 0 && cols == total_cols) {
                std::memcpy(h_stage, w_base + static_cast<size_t>(row_start + r0) * w_tot_row, w_bytes);
                std::memcpy(h_stage + s_off, s_base + static_cast<size_t>(row_start + r0) * s_tot_row, s_bytes);
            } else {
                const size_t sc_col_off = static_cast<size_t>(col_start / mx_group) * 4ULL;
                for (int64_t i = 0; i < nr; ++i) {
                    const size_t ridx = static_cast<size_t>(row_start + r0 + i);
                    std::memcpy(h_stage + static_cast<size_t>(i) * w_sub_row,
                                w_base + ridx * w_tot_row + static_cast<size_t>(col_start) * 2ULL, w_sub_row);
                    std::memcpy(h_stage + s_off + static_cast<size_t>(i) * s_sub_row,
                                s_base + ridx * s_tot_row + sc_col_off, s_sub_row);
                }
            }

            if (!gpu_h2d_async(dev, d_stage, h_stage, s_off + s_bytes, stream, err)) return false;
            const int64_t out_r = dst_row_offset + r0;
            uint8_t * out_fp8   = dst.data  + static_cast<size_t>(out_r) * static_cast<size_t>(cols);
            uint8_t * out_e8m0  = dst.scale + static_cast<size_t>(out_r) * static_cast<size_t>(cols / mx_group);
            uint8_t * out_rmax  = (dst.row_emax != nullptr) ? (dst.row_emax + out_r) : nullptr;
            if (!gpu_quantize_mxfp8(dev,
                                    reinterpret_cast<const uint16_t *>(d_stage),
                                    reinterpret_cast<const float *>(d_stage + s_off),
                                    nr, cols, out_fp8, out_e8m0, d_bad_scale, stream, err, out_rmax)) {
                return false;
            }
            if (!gpu_stream_sync(dev, stream, err)) return false;
        }
        return true;
    }

    bool upload_mqa(const sparse_mqa_manifest & src, const sparse_mqa_weights_dev & dst, std::string & err) {
        const int64_t q_row0 = static_cast<int64_t>(rank) * attn_local_q_dim;
        return upload_mxfp8_slice(dst.qkv_proj, src.wq, dim, q_row0, 0, attn_local_q_dim, dim, err, 0) &&
               upload_mxfp8_slice(dst.qkv_proj, src.wk, dim, 0, 0, attn_kv_dim, dim, err, attn_local_q_dim) &&
               upload_mxfp8_slice(dst.qkv_proj, src.wv, dim, 0, 0, attn_kv_dim, dim, err, attn_local_q_dim + attn_kv_dim) &&
               upload_mxfp8_slice(dst.wo, src.wo, attn_q_dim, 0, q_row0, dim, attn_local_q_dim, err) &&
               upload_mxfp8_slice(dst.idx_wq_b, src.idx_wq_b, dim, 0, 0, index_q_dim, dim, err) &&
               upload_bf16_to_f16_slice_rows(dst.idx_wk_weights, src.idx_wk, 0, index_head_dim, dim, err) &&
               upload_bf16_to_f16_slice_rows(dst.idx_wk_weights + static_cast<size_t>(index_head_dim) * dim,
                                             src.idx_weights_proj, 0, index_n_heads, dim, err) &&
               upload_bf16_to_f32_tensor(dst.idx_q_input_weight, src.idx_q_input_weight, err) &&
               upload_bf16_to_f32_tensor(dst.idx_q_input_bias, src.idx_q_input_bias, err) &&
               upload_bf16_to_f32_tensor(dst.idx_k_norm_weight, src.idx_k_norm_weight, err) &&
               upload_bf16_to_f32_tensor(dst.idx_k_norm_bias, src.idx_k_norm_bias, err);
    }

    bool upload_gdp(const gdp_manifest & src, const gdp_weights_dev & dst, std::string & err) {
        // Merge [wq_shard (1536), wk_shard (4608), wv_shard (2304), wo_gate_shard (768)] -> [9216, 3072]
        const int64_t q0 = static_cast<int64_t>(rank) * gdp_local_q_dim;
        const int64_t k0 = static_cast<int64_t>(rank) * gdp_local_k_dim;
        const int64_t v0 = static_cast<int64_t>(rank) * gdp_local_v_dim_tot;
        const int64_t g0 = static_cast<int64_t>(rank) * gdp_local_o_dim;

        if (!upload_quant_slice(dst.wqkv_gate, src.wq, dim, q0, 0, gdp_local_q_dim, dim, 0, err) ||
            !upload_quant_slice(dst.wqkv_gate, src.wk, dim, k0, 0, gdp_local_k_dim, dim, gdp_local_q_dim, err) ||
            !upload_quant_slice(dst.wqkv_gate, src.wv, dim, v0, 0, gdp_local_v_dim_tot, dim,
                                gdp_local_q_dim + gdp_local_k_dim, err) ||
            !upload_quant_slice(dst.wqkv_gate, src.wo_gate, dim, g0, 0, gdp_local_o_dim, dim,
                                gdp_local_q_dim + gdp_local_k_dim + gdp_local_v_dim_tot, err)) {
            return false;
        }
        // Column-sharded wo: [3072, 1536] -> [3072, 768]
        if (!upload_quant_slice(dst.wo, src.wo, gdp_o_dim, 0, g0, dim, gdp_local_o_dim, 0, err)) {
            return false;
        }
        // Merged w_decay_beta: [12 decay | 36 beta] x 3072 FP16
        const int64_t d0 = static_cast<int64_t>(rank) * gdp_local_v_heads;
        const int64_t b0 = static_cast<int64_t>(rank) * (gdp_local_v_heads * gdp_num_householder);
        if (!upload_bf16_to_f16_slice_rows(dst.w_decay_beta, src.w_decay, d0, gdp_local_v_heads, dim, err) ||
            !upload_bf16_to_f16_slice_rows(dst.w_decay_beta + static_cast<size_t>(gdp_local_v_heads) * dim,
                                           src.w_beta, b0, gdp_local_v_heads * gdp_num_householder, dim, err)) {
            return false;
        }
        // Merged conv1d: [1536 q | 4608 k | 2304 v] x 4 FP16
        if (!upload_bf16_to_f16_slice_rows(dst.conv1d, src.q_conv1d, q0, gdp_local_q_dim, gdp_conv_kernel, err) ||
            !upload_bf16_to_f16_slice_rows(dst.conv1d + static_cast<size_t>(gdp_local_q_dim) * gdp_conv_kernel,
                                           src.k_conv1d, k0, gdp_local_k_dim, gdp_conv_kernel, err) ||
            !upload_bf16_to_f16_slice_rows(dst.conv1d + static_cast<size_t>(gdp_local_q_dim + gdp_local_k_dim) * gdp_conv_kernel,
                                           src.v_conv1d, v0, gdp_local_v_dim_tot, gdp_conv_kernel, err)) {
            return false;
        }
        // Small 1D vectors: A_log, dt_bias, o_norm (BF16 -> F32)
        if (!upload_bf16_to_f32_slice(dst.a_log, src.a_log, d0, gdp_local_v_heads, err) ||
            !upload_bf16_to_f32_slice(dst.dt_bias, src.dt_bias, d0, gdp_local_v_heads, err) ||
            !upload_bf16_to_f32_slice(dst.o_norm, src.o_norm, g0, gdp_local_o_dim, err)) {
            return false;
        }
        return true;
    }

    bool upload_moe(const moe_manifest & src, const moe_weights_dev & dst, bool has_wide_reader, std::string & err) {
        // 1. Streaming bundled 32x32 (544B) MXFP4 upload of 512 TP2-sharded experts (64 experts = 51 MiB/batch <= 64 MiB).
        constexpr int32_t kBatchE = 64;
        const size_t w1_e_b  = static_cast<size_t>(mxfp4_w1_expert_bytes); // 835,584 B
        const size_t w2_e_b  = static_cast<size_t>(mxfp4_w2_expert_bytes); // 835,584 B
        const size_t w1_d_off = static_cast<size_t>(rank) * moe_local_inter * mxfp4_w1_cols_u8;
        const size_t w1_s_off = static_cast<size_t>(rank) * moe_local_inter * mxfp4_w1_sc_cols;
        const size_t w2_d_col_off = static_cast<size_t>(rank) * mxfp4_w2_local_u8;
        const size_t w2_s_col_off = static_cast<size_t>(rank) * mxfp4_w2_local_sc;

        // w1_bundled [512, 64, 24, 544] + w1_row_emax [512, 2048]
        std::vector<uint8_t> h_emax(static_cast<size_t>(kBatchE) * moe_local_inter);
        for (int32_t e0 = 0; e0 < moe_n_experts; e0 += kBatchE) {
            const int32_t ne = std::min(kBatchE, moe_n_experts - e0);
            for (int32_t i = 0; i < ne; ++i) {
                const auto & ex = src.experts[static_cast<size_t>(e0 + i)];
                pack_mxfp4_bundled_cpu(m.ptr(ex.w1_weight) + w1_d_off,
                                       m.ptr(ex.w1_scale) + w1_s_off,
                                       moe_local_inter, moe_latent,
                                       mxfp4_w1_cols_u8, mxfp4_w1_sc_cols,
                                       h_stage + static_cast<size_t>(i) * w1_e_b,
                                       h_emax.data() + static_cast<size_t>(i) * moe_local_inter);
            }
            if (!gpu_h2d_async(dev, dst.w1_bundled + static_cast<size_t>(e0) * w1_e_b, h_stage,
                               static_cast<size_t>(ne) * w1_e_b, stream, err)) return false;
            if (dst.w1_row_emax != nullptr) {
                if (!gpu_h2d_async(dev, dst.w1_row_emax + static_cast<size_t>(e0) * moe_local_inter, h_emax.data(),
                                   static_cast<size_t>(ne) * moe_local_inter, stream, err)) return false;
            }
            if (!gpu_stream_sync(dev, stream, err)) return false;
        }

        // w2_bundled [512, 24, 64, 544] + w2_row_emax [512, 768] (column-sharded per row directly from safetensors)
        for (int32_t e0 = 0; e0 < moe_n_experts; e0 += kBatchE) {
            const int32_t ne = std::min(kBatchE, moe_n_experts - e0);
            for (int32_t i = 0; i < ne; ++i) {
                const auto & ex = src.experts[static_cast<size_t>(e0 + i)];
                pack_mxfp4_bundled_cpu(m.ptr(ex.w2_weight) + w2_d_col_off,
                                       m.ptr(ex.w2_scale) + w2_s_col_off,
                                       moe_latent, moe_local_inter,
                                       mxfp4_w2_cols_u8, mxfp4_w2_sc_cols,
                                       h_stage + static_cast<size_t>(i) * w2_e_b,
                                       h_emax.data() + static_cast<size_t>(i) * moe_latent);
            }
            if (!gpu_h2d_async(dev, dst.w2_bundled + static_cast<size_t>(e0) * w2_e_b, h_stage,
                               static_cast<size_t>(ne) * w2_e_b, stream, err)) return false;
            if (dst.w2_row_emax != nullptr) {
                if (!gpu_h2d_async(dev, dst.w2_row_emax + static_cast<size_t>(e0) * moe_latent, h_emax.data(),
                                   static_cast<size_t>(ne) * moe_latent, stream, err)) return false;
            }
            if (!gpu_stream_sync(dev, stream, err)) return false;
        }

        // 2. Shared experts (MXFP8 TP2-sharded), down_proj (replicated), up_proj (TP2 col-sharded [3072,384]), router & norms.
        const int64_t sh0  = static_cast<int64_t>(rank) * moe_local_inter;
        const int64_t lat0 = static_cast<int64_t>(rank) * moe_local_latent;
        if (!upload_mxfp8_slice(dst.shared_w1, src.shared_w1, dim, sh0, 0, moe_local_inter, dim, err) ||
            !upload_mxfp8_slice(dst.shared_w2, src.shared_w2, moe_inter, 0, sh0, dim, moe_local_inter, err) ||
            !upload_quant_slice(dst.down_proj, src.down_proj, dim, 0, 0, moe_latent, dim, 0, err) ||
            !upload_quant_slice(dst.up_proj, src.up_proj, moe_latent, 0, lat0, dim, moe_local_latent, 0, err) ||
            !upload_bf16_to_f16_tensor(dst.gate, src.gate, err) ||
            !upload_tensor(dst.router_biases, src.router_biases, err) ||
            !upload_bf16_to_f32_tensor(dst.routed_norm, src.routed_norm, err) ||
            !upload_bf16_to_f32_tensor(dst.shortcut_norm, src.shortcut_norm, err)) {
            return false;
        }
        if (has_wide_reader) {
            if (!upload_bf16_to_f32_slice(dst.shortcut_reader, src.shortcut_reader, 0, num_residual_streams, err)) {
                return false;
            }
        }
        return true;
    }

    bool load_card(const load_options & opts, int32_t block_begin, int32_t block_end, card_weights & cw, std::string & err) {
        // 1. Compute exact arena size and allocate single contiguous buffer on GPU.
        arena_bump counter{};
        counter.count_only = true;
        layout_card(counter, opts, block_begin, block_end, cw);
        const uint64_t total_bytes = align_up(counter.offset);

        void * arena_ptr = nullptr;
        if (!gpu_malloc(dev, static_cast<size_t>(total_bytes), &arena_ptr, err)) {
            return false;
        }
        cw.dev         = dev;
        cw.tp_rank     = rank;
        cw.arena       = arena_ptr;
        cw.arena_bytes = total_bytes;

        arena_bump assign{};
        assign.base = static_cast<uint8_t *>(arena_ptr);
        assign.cap  = total_bytes;
        layout_card(assign, opts, block_begin, block_end, cw);
        cw.used_bytes = assign.offset;

        // 2. Upload all blocks in this stage.
        for (int32_t i = block_begin; i < block_end; ++i) {
            const block_manifest & bm = m.blocks[static_cast<size_t>(i)];
            const block_weights_dev & bd = cw.blocks[static_cast<size_t>(i - block_begin)];

            if (!upload_bf16_to_f32_tensor(bd.attention_norm, bm.attention_norm, err) ||
                !upload_wide_conn(bm.attention_conn, bd.attention_conn, err)) {
                return false;
            }
            if (bm.spec.mixer == mixer_kind::gdp) {
                if (!upload_gdp(bm.gdp, bd.gdp, err)) return false;
            } else {
                if (!upload_mqa(bm.mqa, bd.mqa, err)) return false;
            }

            if (bm.spec.ffn == ffn_kind::dense) {
                const int64_t d0 = static_cast<int64_t>(rank) * dense_local_inter;
                if (!upload_bf16_to_f32_tensor(bd.ffn_norm, bm.ffn_norm, err) ||
                    !upload_wide_conn(bm.ffn_conn, bd.ffn_conn, err) ||
                    !upload_mxfp8_slice(bd.dense.w1, bm.dense.w1, dim, d0, 0, dense_local_inter, dim, err) ||
                    !upload_mxfp8_slice(bd.dense.w2, bm.dense.w2, dense_inter, 0, d0, dim, dense_local_inter, err)) {
                    return false;
                }
            } else if (bm.spec.ffn == ffn_kind::moe) {
                if (!upload_bf16_to_f32_tensor(bd.ffn_norm, bm.ffn_norm, err) ||
                    !upload_wide_conn(bm.ffn_conn, bd.ffn_conn, err) ||
                    !upload_moe(bm.moe, bd.moe, /*has_wide_reader=*/true, err)) {
                    return false;
                }
            }
        }

        // 3. Upload TP2-sharded tok_embeddings (BF16 -> FP16 on GPU, both Front and Back boxes).
        const int64_t v0 = static_cast<int64_t>(rank) * vocab_half;
        if (!upload_bf16_to_f16_slice_rows(cw.tok_embeddings, m.tok_embeddings, v0, vocab_half, dim, err)) {
            return false;
        }

        // 4. Upload Back / Standalone MTP + final norms (F32) + wide readout + TP2-sharded output head.
        if (opts.role == stage_role::back || opts.role == stage_role::standalone) {
            const int64_t mtp_c0 = static_cast<int64_t>(rank) * (mtp_linear_in / tp_size);
            if (!upload_bf16_to_f32_tensor(cw.mtp.mtp_norm_e, m.mtp.mtp_norm_e, err) ||
                !upload_bf16_to_f32_tensor(cw.mtp.mtp_norm_h, m.mtp.mtp_norm_h, err) ||
                !upload_bf16_to_f32_tensor(cw.mtp.mtp_norm, m.mtp.mtp_norm, err) ||
                !upload_mxfp8_slice(cw.mtp.mtp_linear, m.mtp.mtp_linear, mtp_linear_in,
                                    0, mtp_c0, mtp_linear_out, mtp_linear_in / tp_size, err) ||
                !upload_bf16_to_f32_tensor(cw.mtp.attention_norm, m.mtp.attention_norm, err) ||
                !upload_mqa(m.mtp.mqa, cw.mtp.mqa, err) ||
                !upload_bf16_to_f32_tensor(cw.mtp.ffn_norm, m.mtp.ffn_norm, err) ||
                !upload_moe(m.mtp.moe, cw.mtp.moe, /*has_wide_reader=*/false, err) ||
                !upload_bf16_to_f32_slice(cw.wide_residual_readout, m.wide_residual_readout, 0, num_residual_streams, err) ||
                !upload_bf16_to_f32_tensor(cw.final_norm, m.final_norm, err) ||
                !upload_quant_slice(cw.output_head, m.output_head, dim, v0, 0, vocab_half, dim, 0, err)) {
                return false;
            }
        }

        // 5. Verify zero non-power-of-two MXFP8 scales or FP16 weight overflows encountered on GPU.
        int32_t bad_count = 0;
        if (!gpu_d2h_async(dev, &bad_count, d_bad_scale, sizeof(int32_t), stream, err) ||
            !gpu_stream_sync(dev, stream, err)) {
            return false;
        }
        if (bad_count != 0) {
            err = "GPU weight conversion detected " + std::to_string(bad_count) + " bad MXFP8 scales / FP16 overflows on dev " +
                  std::to_string(dev);
            return false;
        }
        return true;
    }
};

} // namespace

void box_weights::release() {
    for (auto & cw : cards) {
        if (cw.arena != nullptr) {
            gpu_free(cw.dev, cw.arena);
            cw.arena = nullptr;
        }
        cw.arena_bytes = 0;
        cw.used_bytes  = 0;
        cw.blocks.clear();
    }
}

bool load_box_weights(const checkpoint_manifest & m, const load_options & opts, box_weights & out, std::string & err) {
    out.release();
    if (opts.pp_split <= 0 || opts.pp_split >= n_blocks) {
        err = "invalid pp_split: " + std::to_string(opts.pp_split);
        return false;
    }
    int32_t ndev = 0;
    if (!gpu_device_count(ndev, err)) {
        return false;
    }
    if (opts.dev0 < 0 || opts.dev1 < 0 || opts.dev0 >= ndev || opts.dev1 >= ndev || opts.dev0 == opts.dev1) {
        err = "invalid GPU pair (" + std::to_string(opts.dev0) + ", " + std::to_string(opts.dev1) +
              ") for " + std::to_string(ndev) + " available devices";
        return false;
    }

    out.opts        = opts;
    out.block_begin = (opts.role == stage_role::back) ? opts.pp_split : 0;
    out.block_end   = (opts.role == stage_role::front) ? opts.pp_split : n_blocks;

    const auto t0 = std::chrono::steady_clock::now();

    // Load both TP2 cards in parallel (each card has its own stream + 64 MiB pinned host + device scratch).
    std::array<std::string, 2> errs;
    std::array<bool, 2> oks{false, false};
    const std::array<int32_t, 2> devs{opts.dev0, opts.dev1};

    std::array<std::thread, 2> threads;
    for (int32_t r = 0; r < 2; ++r) {
        threads[static_cast<size_t>(r)] = std::thread([&, r]() {
            card_uploader up{m, devs[static_cast<size_t>(r)], r};
            if (!up.init(errs[static_cast<size_t>(r)])) {
                return;
            }
            oks[static_cast<size_t>(r)] =
                up.load_card(opts, out.block_begin, out.block_end, out.cards[static_cast<size_t>(r)], errs[static_cast<size_t>(r)]);
            up.destroy();
        });
    }
    threads[0].join();
    threads[1].join();

    // Release page cache pages after GPU upload so host RAM stays clean.
    m.advise_dontneed_all();

    if (!oks[0] || !oks[1]) {
        out.release();
        err = !oks[0] ? errs[0] : errs[1];
        return false;
    }

    const auto t1 = std::chrono::steady_clock::now();
    out.load_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return true;
}

} // namespace fn::mnfl
