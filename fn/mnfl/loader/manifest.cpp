#include "fn/mnfl/loader/manifest.h"

#include "fn/mnfl/loader/json.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <unordered_map>
#include <unordered_set>

namespace fn::mnfl {

namespace {

bool read_text_file(const std::string & path, std::string & out, std::string & err) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        err = "cannot open file: " + path;
        return false;
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    out = oss.str();
    return true;
}

bool req_int(const json & obj, const char * key, int64_t expected, const char * ctx, std::string & err) {
    const json * v = obj.get(key);
    if (!v || v->k != json::kind::number || !v->is_int) {
        err = std::string(ctx) + ": missing integer field '" + key + "'";
        return false;
    }
    if (v->i != expected) {
        err = std::string(ctx) + ": field '" + key + "' = " + std::to_string(v->i) +
              ", expected " + std::to_string(expected);
        return false;
    }
    return true;
}

bool req_float(const json & obj, const char * key, double expected, double tol, const char * ctx, std::string & err) {
    const json * v = obj.get(key);
    if (!v || v->k != json::kind::number) {
        err = std::string(ctx) + ": missing numeric field '" + key + "'";
        return false;
    }
    if (std::fabs(v->d - expected) > tol) {
        err = std::string(ctx) + ": field '" + key + "' = " + std::to_string(v->d) +
              ", expected " + std::to_string(expected);
        return false;
    }
    return true;
}

bool req_bool(const json & obj, const char * key, bool expected, const char * ctx, std::string & err) {
    const json * v = obj.get(key);
    if (!v || v->k != json::kind::boolean) {
        err = std::string(ctx) + ": missing boolean field '" + key + "'";
        return false;
    }
    if (v->b != expected) {
        err = std::string(ctx) + ": field '" + key + "' = " + (v->b ? "true" : "false") +
              ", expected " + (expected ? "true" : "false");
        return false;
    }
    return true;
}

bool req_str(const json & obj, const char * key, const char * expected, const char * ctx, std::string & err) {
    const json * v = obj.get(key);
    if (!v || v->k != json::kind::string) {
        err = std::string(ctx) + ": missing string field '" + key + "'";
        return false;
    }
    if (v->text != expected) {
        err = std::string(ctx) + ": field '" + key + "' = '" + v->text + "', expected '" + expected + "'";
        return false;
    }
    return true;
}

const json * req_obj(const json & obj, const char * key, const char * ctx, std::string & err) {
    const json * v = obj.get(key);
    if (!v || v->k != json::kind::object) {
        err = std::string(ctx) + ": missing object field '" + key + "'";
        return nullptr;
    }
    return v;
}

bool validate_params_json(const std::string & path, std::string & err) {
    std::string raw;
    if (!read_text_file(path, raw, err)) {
        return false;
    }
    json root;
    if (!json_parse(raw.data(), raw.size(), root, err)) {
        err = "params.json parse error: " + err;
        return false;
    }
    if (root.k != json::kind::object) {
        err = "params.json root is not an object";
        return false;
    }

    const char * c = "params.json";
    if (!req_int(root, "dim", dim, c, err) ||
        !req_int(root, "n_layers", n_sublayers, c, err) ||
        !req_int(root, "head_dim", attn_head_dim, c, err) ||
        !req_int(root, "hidden_dim", dense_inter, c, err) ||
        !req_int(root, "n_heads", attn_n_q_heads, c, err) ||
        !req_int(root, "n_kv_heads", attn_n_kv_heads, c, err) ||
        !req_float(root, "norm_eps", norm_eps, 1e-9, c, err) ||
        !req_int(root, "vocab_size", vocab_size, c, err) ||
        !req_bool(root, "tied_embeddings", false, c, err) ||
        !req_int(root, "max_position_embeddings", max_position_embd, c, err) ||
        !req_str(root, "nope", "nope", c, err) ||
        !req_str(root, "hybrid_layer_pattern", hybrid_layer_pattern, c, err) ||
        !req_str(root, "ffn_type", "squared_relu", c, err) ||
        !req_float(root, "squared_relu_tanh_clamp_scale", clamp_scale, 1e-6, c, err) ||
        !req_bool(root, "unemb_logits_in_fp32", true, c, err)) {
        return false;
    }

    const json * dsa = req_obj(root, "dsa", c, err);
    if (!dsa) return false;
    if (!req_int(*dsa, "topk", index_topk, "params.dsa", err) ||
        !req_int(*dsa, "n_heads", index_n_heads, "params.dsa", err) ||
        !req_int(*dsa, "head_dim", index_head_dim, "params.dsa", err) ||
        !req_int(*dsa, "rope_head_dim", 0, "params.dsa", err) ||
        !req_bool(*dsa, "match_nope", true, "params.dsa", err) ||
        !req_float(*dsa, "norm_eps", indexer_norm_eps, 1e-10, "params.dsa", err) ||
        !req_bool(*dsa, "fp8_indexer", true, "params.dsa", err) ||
        !req_bool(*dsa, "fp8_kv_cache", true, "params.dsa", err)) {
        return false;
    }

    const json * moe = req_obj(root, "moe", c, err);
    if (!moe) return false;
    if (!req_int(*moe, "num_experts", moe_n_experts, "params.moe", err) ||
        !req_int(*moe, "num_experts_per_tok", moe_top_k, "params.moe", err) ||
        !req_float(*moe, "routed_scale", moe_routed_scale, 1e-5, "params.moe", err) ||
        !req_int(*moe, "expert_hidden_dim", moe_inter, "params.moe", err) ||
        !req_int(*moe, "num_shared_experts", moe_n_shared, "params.moe", err) ||
        !req_int(*moe, "expert_latent_dim", moe_latent, "params.moe", err) ||
        !req_bool(*moe, "expert_latent_rms_norm", true, "params.moe", err) ||
        !req_bool(*moe, "shortcut_moe_pos1", true, "params.moe", err) ||
        !req_str(*moe, "experts_fake_quant", "mxfp4", "params.moe", err) ||
        !req_str(*moe, "renorm_strategy", "NORMALIZED_SIGMOID", "params.moe", err) ||
        !req_bool(*moe, "use_load_balancing_bias", true, "params.moe", err) ||
        !req_str(*moe, "router_bias_space", "score", "params.moe", err)) {
        return false;
    }

    const json * gdp = req_obj(root, "gdp", c, err);
    if (!gdp) return false;
    if (!req_int(*gdp, "n_qk_heads", gdp_n_qk_heads, "params.gdp", err) ||
        !req_int(*gdp, "n_v_heads", gdp_n_v_heads, "params.gdp", err) ||
        !req_int(*gdp, "qk_head_dim", gdp_qk_dim, "params.gdp", err) ||
        !req_int(*gdp, "v_head_dim", gdp_v_dim, "params.gdp", err) ||
        !req_int(*gdp, "conv_kernel_size", gdp_conv_kernel, "params.gdp", err) ||
        !req_str(*gdp, "output_gate", "mamba2", "params.gdp", err) ||
        !req_int(*gdp, "num_householder", gdp_num_householder, "params.gdp", err)) {
        return false;
    }
    const json * decay = req_obj(*gdp, "decay", "params.gdp", err);
    if (!decay || !req_str(*decay, "activation", "softplus", "params.gdp.decay", err)) {
        return false;
    }

    const json * res = req_obj(root, "residual", c, err);
    if (!res) return false;
    const json * wr = req_obj(*res, "wide_residual", "params.residual", err);
    if (!wr || !req_int(*wr, "num_residuals", num_residual_streams, "params.wide_residual", err)) {
        return false;
    }
    const json * ret = req_obj(*wr, "retention", "params.wide_residual", err);
    if (!ret || !req_float(*ret, "max_forget", wide_residual_max_forget, 1e-6, "params.wide_residual.retention", err)) {
        return false;
    }

    const json * mtp = req_obj(root, "mtp", c, err);
    if (!mtp) return false;
    if (!req_int(*mtp, "n_layers", mtp_n_layers, "params.mtp", err) ||
        !req_int(*mtp, "depth", mtp_depth, "params.mtp", err) ||
        !req_str(*mtp, "norm_strategy", "megatron", "params.mtp", err) ||
        !req_bool(*mtp, "is_moe", true, "params.mtp", err) ||
        !req_str(*mtp, "nope", "nope", "params.mtp", err) ||
        !req_bool(*mtp, "shortcut_moe", mtp_shortcut_moe, "params.mtp", err)) {
        return false;
    }
    const json * mtp_dsa = req_obj(*mtp, "dsa", "params.mtp", err);
    if (!mtp_dsa) return false;
    if (!req_int(*mtp_dsa, "topk", index_topk, "params.mtp.dsa", err) ||
        !req_int(*mtp_dsa, "n_heads", index_n_heads, "params.mtp.dsa", err) ||
        !req_int(*mtp_dsa, "head_dim", index_head_dim, "params.mtp.dsa", err) ||
        !req_bool(*mtp_dsa, "fp8_indexer", mtp_fp8_indexer, "params.mtp.dsa", err) ||
        !req_bool(*mtp_dsa, "fp8_kv_cache", mtp_fp8_kv_cache, "params.mtp.dsa", err)) {
        return false;
    }

    const json * quant = req_obj(root, "quantization", c, err);
    if (!quant) return false;
    if (!req_str(*quant, "qformat_weight", "fp8_e4m3", "params.quantization", err) ||
        !req_str(*quant, "qscheme_weight", "BLOCK", "params.quantization", err) ||
        !req_bool(*quant, "use_ue8m0_for_qscales", true, "params.quantization", err) ||
        !req_int(*quant, "block_size_out", 1, "params.quantization", err) ||
        !req_int(*quant, "block_size_in", mx_group, "params.quantization", err) ||
        !req_bool(*quant, "quantize_attn_projections", true, "params.quantization", err) ||
        !req_bool(*quant, "quantize_indexer_q_projection", true, "params.quantization", err)) {
        return false;
    }

    const json * conv = req_obj(root, "converted", c, err);
    if (!conv || !req_bool(*conv, "PackMxfp4RoutedExperts", true, "params.converted", err)) {
        return false;
    }

    return true;
}

bool bind_tensor(const st_tensor & t, const char * expected_dtype,
                 std::initializer_list<int64_t> expected_shape,
                 tensor_ref & slot, std::string & err) {
    if (slot.present()) {
        err = "duplicate tensor mapping for '" + t.name + "'";
        return false;
    }
    if (t.dtype != expected_dtype) {
        err = "tensor '" + t.name + "' has dtype '" + t.dtype + "', expected '" + expected_dtype + "'";
        return false;
    }
    if (t.shape.size() != expected_shape.size()) {
        err = "tensor '" + t.name + "' has rank " + std::to_string(t.shape.size()) +
              ", expected " + std::to_string(expected_shape.size());
        return false;
    }
    size_t idx = 0;
    for (int64_t d : expected_shape) {
        if (t.shape[idx] != d) {
            err = "tensor '" + t.name + "' dim[" + std::to_string(idx) + "] = " +
                  std::to_string(t.shape[idx]) + ", expected " + std::to_string(d);
            return false;
        }
        ++idx;
    }
    slot.shard = t.shard;
    slot.begin = t.begin;
    slot.end   = t.end;
    return true;
}

bool parse_int_prefix(const std::string & s, size_t pos, int32_t & val, size_t & next_dot) {
    size_t dot = s.find('.', pos);
    if (dot == std::string::npos || dot == pos) {
        return false;
    }
    int64_t acc = 0;
    for (size_t i = pos; i < dot; ++i) {
        if (s[i] < '0' || s[i] > '9') {
            return false;
        }
        acc = acc * 10 + (s[i] - '0');
        if (acc > 1000000) return false;
    }
    val = static_cast<int32_t>(acc);
    next_dot = dot + 1;
    return true;
}

bool bind_sparse_mqa(const st_tensor & t, const std::string & sub, sparse_mqa_manifest & m, std::string & err) {
    if (sub == "attention.wq.weight")                 return bind_tensor(t, "BF16", {attn_q_dim, dim}, m.wq.weight, err);
    if (sub == "attention.wq.qscale_weight")          return bind_tensor(t, "F32",  {attn_q_dim, dim / mx_group}, m.wq.qscale_weight, err);
    if (sub == "attention.wk.weight")                 return bind_tensor(t, "BF16", {attn_kv_dim, dim}, m.wk.weight, err);
    if (sub == "attention.wk.qscale_weight")          return bind_tensor(t, "F32",  {attn_kv_dim, dim / mx_group}, m.wk.qscale_weight, err);
    if (sub == "attention.wv.weight")                 return bind_tensor(t, "BF16", {attn_kv_dim, dim}, m.wv.weight, err);
    if (sub == "attention.wv.qscale_weight")          return bind_tensor(t, "F32",  {attn_kv_dim, dim / mx_group}, m.wv.qscale_weight, err);
    if (sub == "attention.wo.weight")                 return bind_tensor(t, "BF16", {dim, attn_q_dim}, m.wo.weight, err);
    if (sub == "attention.wo.qscale_weight")          return bind_tensor(t, "F32",  {dim, attn_q_dim / mx_group}, m.wo.qscale_weight, err);
    if (sub == "attention.indexer.wq_b.weight")       return bind_tensor(t, "BF16", {index_q_dim, dim}, m.idx_wq_b.weight, err);
    if (sub == "attention.indexer.wq_b.qscale_weight")return bind_tensor(t, "F32",  {index_q_dim, dim / mx_group}, m.idx_wq_b.qscale_weight, err);
    if (sub == "attention.indexer.wk.weight")         return bind_tensor(t, "BF16", {index_head_dim, dim}, m.idx_wk, err);
    if (sub == "attention.indexer.weights_proj.weight")return bind_tensor(t, "BF16", {index_n_heads, dim}, m.idx_weights_proj, err);
    if (sub == "attention.indexer.q_input_norm.weight")return bind_tensor(t, "BF16", {dim}, m.idx_q_input_weight, err);
    if (sub == "attention.indexer.q_input_norm.bias") return bind_tensor(t, "BF16", {dim}, m.idx_q_input_bias, err);
    if (sub == "attention.indexer.k_norm.weight")     return bind_tensor(t, "BF16", {index_head_dim}, m.idx_k_norm_weight, err);
    if (sub == "attention.indexer.k_norm.bias")       return bind_tensor(t, "BF16", {index_head_dim}, m.idx_k_norm_bias, err);
    err = "unrecognized SparseMQA tensor '" + t.name + "'";
    return false;
}

bool bind_gdp(const st_tensor & t, const std::string & sub, gdp_manifest & g, std::string & err) {
    if (sub == "attention.wq.weight")          return bind_tensor(t, "BF16", {gdp_q_dim, dim}, g.wq, err);
    if (sub == "attention.wk.weight")          return bind_tensor(t, "BF16", {gdp_k_dim, dim}, g.wk, err);
    if (sub == "attention.wv.weight")          return bind_tensor(t, "BF16", {gdp_v_dim_tot, dim}, g.wv, err);
    if (sub == "attention.wo_gate.weight")     return bind_tensor(t, "BF16", {gdp_o_dim, dim}, g.wo_gate, err);
    if (sub == "attention.wo.weight")          return bind_tensor(t, "BF16", {dim, gdp_o_dim}, g.wo, err);
    if (sub == "attention.w_decay.weight")     return bind_tensor(t, "BF16", {gdp_n_v_heads, dim}, g.w_decay, err);
    if (sub == "attention.w_beta.weight")      return bind_tensor(t, "BF16", {gdp_n_v_heads * gdp_num_householder, dim}, g.w_beta, err);
    if (sub == "attention.q_conv1d.weight")    return bind_tensor(t, "BF16", {gdp_q_dim, gdp_conv_kernel}, g.q_conv1d, err);
    if (sub == "attention.k_conv1d.weight")    return bind_tensor(t, "BF16", {gdp_k_dim, gdp_conv_kernel}, g.k_conv1d, err);
    if (sub == "attention.v_conv1d.weight")    return bind_tensor(t, "BF16", {gdp_v_dim_tot, gdp_conv_kernel}, g.v_conv1d, err);
    if (sub == "attention.decay.A_log")        return bind_tensor(t, "BF16", {gdp_n_v_heads}, g.a_log, err);
    if (sub == "attention.decay.dt_bias")      return bind_tensor(t, "BF16", {gdp_n_v_heads}, g.dt_bias, err);
    if (sub == "attention.o_norm.weight")      return bind_tensor(t, "BF16", {gdp_o_dim}, g.o_norm, err);
    err = "unrecognized GDP tensor '" + t.name + "'";
    return false;
}

bool bind_moe(const st_tensor & t, const std::string & sub, bool has_wide_reader, moe_manifest & m, std::string & err) {
    if (sub.rfind("experts.", 0) == 0) {
        int32_t e = -1;
        size_t rest_pos = 0;
        if (!parse_int_prefix(sub, 8, e, rest_pos) || e < 0 || e >= moe_n_experts) {
            err = "bad expert index in '" + t.name + "'";
            return false;
        }
        const std::string erest = sub.substr(rest_pos);
        auto & ex = m.experts[static_cast<size_t>(e)];
        if (erest == "w1.weight")       return bind_tensor(t, "U8", {moe_inter, mxfp4_w1_cols_u8}, ex.w1_weight, err);
        if (erest == "w1.weight_scale") return bind_tensor(t, "U8", {moe_inter, mxfp4_w1_sc_cols}, ex.w1_scale, err);
        if (erest == "w2.weight")       return bind_tensor(t, "U8", {moe_latent, mxfp4_w2_cols_u8}, ex.w2_weight, err);
        if (erest == "w2.weight_scale") return bind_tensor(t, "U8", {moe_latent, mxfp4_w2_sc_cols}, ex.w2_scale, err);
        err = "unrecognized MoE expert tensor '" + t.name + "'";
        return false;
    }
    if (sub == "gate.weight")                      return bind_tensor(t, "BF16", {moe_n_experts, dim}, m.gate, err);
    if (sub == "router_biases")                    return bind_tensor(t, "F32",  {moe_n_experts}, m.router_biases, err);
    if (sub == "routed_expert_down_proj.weight")   return bind_tensor(t, "BF16", {moe_latent, dim}, m.down_proj, err);
    if (sub == "routed_expert_norm.weight")        return bind_tensor(t, "BF16", {moe_latent}, m.routed_norm, err);
    if (sub == "routed_expert_up_proj.weight")     return bind_tensor(t, "BF16", {dim, moe_latent}, m.up_proj, err);
    if (sub == "shortcut_moe_pre_norm.weight")     return bind_tensor(t, "BF16", {dim}, m.shortcut_norm, err);
    if (sub == "shortcut_moe_reader.read_logit") {
        if (!has_wide_reader) {
            err = "unexpected shortcut_moe_reader on single-stream block: '" + t.name + "'";
            return false;
        }
        return bind_tensor(t, "BF16", {num_residual_streams}, m.shortcut_reader, err);
    }
    if (sub == "shared_experts.w1.weight")         return bind_tensor(t, "BF16", {moe_inter, dim}, m.shared_w1.weight, err);
    if (sub == "shared_experts.w1.qscale_weight")  return bind_tensor(t, "F32",  {moe_inter, dim / mx_group}, m.shared_w1.qscale_weight, err);
    if (sub == "shared_experts.w2.weight")         return bind_tensor(t, "BF16", {dim, moe_inter}, m.shared_w2.weight, err);
    if (sub == "shared_experts.w2.qscale_weight")  return bind_tensor(t, "F32",  {dim, moe_inter / mx_group}, m.shared_w2.qscale_weight, err);
    err = "unrecognized MoE tensor '" + t.name + "'";
    return false;
}

bool bind_wide_conn(const st_tensor & t, const std::string & suffix, wide_conn_ref & c, std::string & err) {
    if (suffix == "reader.read_logit")                return bind_tensor(t, "BF16", {num_residual_streams}, c.read_logit, err);
    if (suffix == "writer.write_logit")               return bind_tensor(t, "BF16", {num_residual_streams}, c.write_logit, err);
    if (suffix == "writer.discount.retention_logit")  return bind_tensor(t, "BF16", {num_residual_streams}, c.retention_logit, err);
    err = "unrecognized wide_conn tensor '" + t.name + "'";
    return false;
}

bool verify_sparse_mqa_complete(const sparse_mqa_manifest & m, const std::string & ctx, std::string & err) {
    if (!m.wq.present() || !m.wk.present() || !m.wv.present() || !m.wo.present() ||
        !m.idx_wq_b.present() || !m.idx_wk.present() || !m.idx_weights_proj.present() ||
        !m.idx_q_input_weight.present() || !m.idx_q_input_bias.present() ||
        !m.idx_k_norm_weight.present() || !m.idx_k_norm_bias.present()) {
        err = ctx + ": incomplete SparseMQA tensors";
        return false;
    }
    return true;
}

bool verify_gdp_complete(const gdp_manifest & g, const std::string & ctx, std::string & err) {
    if (!g.wq.present() || !g.wk.present() || !g.wv.present() || !g.wo_gate.present() || !g.wo.present() ||
        !g.w_decay.present() || !g.w_beta.present() || !g.q_conv1d.present() || !g.k_conv1d.present() ||
        !g.v_conv1d.present() || !g.a_log.present() || !g.dt_bias.present() || !g.o_norm.present()) {
        err = ctx + ": incomplete GDP tensors";
        return false;
    }
    return true;
}

bool verify_moe_complete(const moe_manifest & m, bool has_wide_reader, const std::string & ctx, std::string & err) {
    if (!m.gate.present() || !m.router_biases.present() || !m.down_proj.present() ||
        !m.routed_norm.present() || !m.up_proj.present() || !m.shortcut_norm.present() ||
        !m.shared_w1.present() || !m.shared_w2.present()) {
        err = ctx + ": incomplete MoE header/shared tensors";
        return false;
    }
    if (has_wide_reader && !m.shortcut_reader.present()) {
        err = ctx + ": missing shortcut_moe_reader";
        return false;
    }
    for (int32_t e = 0; e < moe_n_experts; ++e) {
        if (!m.experts[static_cast<size_t>(e)].present()) {
            err = ctx + ": incomplete MXFP4 expert " + std::to_string(e);
            return false;
        }
    }
    return true;
}

} // namespace

bool is_vision_tensor_name(const std::string & name) {
    static constexpr const char * prefixes[] = {
        "vision_encoder.",
        "patch_merger.",
        "pre_mm_projector_norm.",
        "vision_language_adapter.",
        "mm_embeddings.",
    };
    for (const char * p : prefixes) {
        if (name.rfind(p, 0) == 0) {
            return true;
        }
    }
    return false;
}

bool load_manifest(const std::string & model_dir, checkpoint_manifest & out, std::string & err) {
    out = checkpoint_manifest{};
    out.model_dir = model_dir;

    // 1. Validate params.json strictly against fn/mnfl/config.h.
    if (!validate_params_json(model_dir + "/params.json", err)) {
        return false;
    }

    // 2. Parse consolidated.safetensors.index.json.
    std::string idx_raw;
    if (!read_text_file(model_dir + "/consolidated.safetensors.index.json", idx_raw, err)) {
        return false;
    }
    json idx_root;
    if (!json_parse(idx_raw.data(), idx_raw.size(), idx_root, err)) {
        err = "index.json parse error: " + err;
        return false;
    }
    const json * wm = req_obj(idx_root, "weight_map", "index.json", err);
    if (!wm) {
        return false;
    }

    // Collect unique shard names in deterministic sorted order.
    std::unordered_map<std::string, int32_t> shard_to_idx;
    std::unordered_map<std::string, int32_t> expected_shard_for_tensor;
    expected_shard_for_tensor.reserve(wm->members.size());

    std::vector<std::string> unique_shards;
    for (const auto & kv : wm->members) {
        if (kv.second.k != json::kind::string) {
            err = "index.json weight_map value for '" + kv.first + "' is not a string";
            return false;
        }
        if (shard_to_idx.find(kv.second.text) == shard_to_idx.end()) {
            shard_to_idx[kv.second.text] = 0;
            unique_shards.push_back(kv.second.text);
        }
    }
    // Sort shard filenames deterministically.
    for (size_t i = 0; i < unique_shards.size(); ++i) {
        for (size_t j = i + 1; j < unique_shards.size(); ++j) {
            if (unique_shards[j] < unique_shards[i]) {
                std::swap(unique_shards[i], unique_shards[j]);
            }
        }
    }
    out.shard_names = unique_shards;
    for (size_t i = 0; i < unique_shards.size(); ++i) {
        shard_to_idx[unique_shards[i]] = static_cast<int32_t>(i);
    }
    for (const auto & kv : wm->members) {
        expected_shard_for_tensor[kv.first] = shard_to_idx.at(kv.second.text);
    }

    // 3. Mmap every shard and parse headers.
    out.shards.resize(unique_shards.size());
    std::vector<st_file> parsed_shards(unique_shards.size());
    for (size_t i = 0; i < unique_shards.size(); ++i) {
        const std::string spath = model_dir + "/" + unique_shards[i];
        if (!out.shards[i].open(spath, err)) {
            return false;
        }
        out.stats.total_file_bytes += out.shards[i].size();
        if (!st_read(out.shards[i], static_cast<int32_t>(i), parsed_shards[i], err)) {
            return false;
        }
    }

    // Initialize block specs.
    for (int32_t b = 0; b < n_blocks; ++b) {
        out.blocks[static_cast<size_t>(b)].spec = nano_layout.blocks[static_cast<size_t>(b)];
    }

    // 4. Map every single tensor across all shards and verify index consistency.
    std::unordered_set<std::string> seen_names;
    seen_names.reserve(wm->members.size());

    for (size_t si = 0; si < parsed_shards.size(); ++si) {
        for (const st_tensor & t : parsed_shards[si].tensors) {
            if (!seen_names.insert(t.name).second) {
                err = "duplicate tensor '" + t.name + "' across shards";
                return false;
            }
            auto it_exp = expected_shard_for_tensor.find(t.name);
            if (it_exp == expected_shard_for_tensor.end()) {
                err = "tensor '" + t.name + "' present in shard " + unique_shards[si] + " but missing from index.json";
                return false;
            }
            if (it_exp->second != static_cast<int32_t>(si)) {
                err = "tensor '" + t.name + "' found in wrong shard " + unique_shards[si];
                return false;
            }

            ++out.stats.total_tensors;

            if (is_vision_tensor_name(t.name)) {
                ++out.stats.vision_skipped;
                continue;
            }

            out.stats.text_raw_bytes += t.bytes();
            if (t.dtype == "U8") {
                ++out.stats.mxfp4_tensors;
            } else if (t.dtype == "BF16") {
                ++out.stats.bf16_tensors;
            } else if (t.dtype == "F32") {
                ++out.stats.f32_tensors;
            } else {
                err = "unexpected dtype '" + t.dtype + "' for text tensor '" + t.name + "'";
                return false;
            }

            bool ok = false;
            if (t.name == "tok_embeddings.weight") {
                ok = bind_tensor(t, "BF16", {vocab_size, dim}, out.tok_embeddings, err);
            } else if (t.name == "wide_residual_readout.read_logit") {
                ok = bind_tensor(t, "BF16", {num_residual_streams}, out.wide_residual_readout, err);
            } else if (t.name == "norm.weight") {
                ok = bind_tensor(t, "BF16", {dim}, out.final_norm, err);
            } else if (t.name == "output.weight") {
                ok = bind_tensor(t, "BF16", {vocab_size, dim}, out.output_head, err);
            } else if (t.name == "mtp_norm_e.weight") {
                ok = bind_tensor(t, "BF16", {dim}, out.mtp.mtp_norm_e, err);
            } else if (t.name == "mtp_norm_h.weight") {
                ok = bind_tensor(t, "BF16", {dim}, out.mtp.mtp_norm_h, err);
            } else if (t.name == "mtp_norm.weight") {
                ok = bind_tensor(t, "BF16", {dim}, out.mtp.mtp_norm, err);
            } else if (t.name == "mtp_linear.weight") {
                ok = bind_tensor(t, "BF16", {mtp_linear_out, mtp_linear_in}, out.mtp.mtp_linear.weight, err);
            } else if (t.name == "mtp_linear.qscale_weight") {
                ok = bind_tensor(t, "F32", {mtp_linear_out, mtp_linear_in / mx_group}, out.mtp.mtp_linear.qscale_weight, err);
            } else if (t.name.rfind("mtp_layers.", 0) == 0) {
                int32_t ml = -1;
                size_t rest_pos = 0;
                if (!parse_int_prefix(t.name, 11, ml, rest_pos) || ml != 0) {
                    err = "unexpected mtp_layers index in '" + t.name + "'";
                    return false;
                }
                const std::string sub = t.name.substr(rest_pos);
                if (sub == "attention_norm.weight") {
                    ok = bind_tensor(t, "BF16", {dim}, out.mtp.attention_norm, err);
                } else if (sub == "ffn_norm.weight") {
                    ok = bind_tensor(t, "BF16", {dim}, out.mtp.ffn_norm, err);
                } else if (sub.rfind("attention.", 0) == 0) {
                    ok = bind_sparse_mqa(t, sub, out.mtp.mqa, err);
                } else {
                    ok = bind_moe(t, sub, /*has_wide_reader=*/false, out.mtp.moe, err);
                }
            } else if (t.name.rfind("layers.", 0) == 0) {
                int32_t sublayer = -1;
                size_t rest_pos = 0;
                if (!parse_int_prefix(t.name, 7, sublayer, rest_pos) || sublayer < 0 || sublayer >= n_sublayers) {
                    err = "bad layer sublayer index in '" + t.name + "'";
                    return false;
                }
                const int32_t bidx = nano_layout.sublayer_to_block[static_cast<size_t>(sublayer)];
                block_manifest & blk = out.blocks[static_cast<size_t>(bidx)];
                const std::string sub = t.name.substr(rest_pos);

                if (sub == "attention_norm.weight") {
                    ok = bind_tensor(t, "BF16", {dim}, blk.attention_norm, err);
                } else if (sub.rfind("attention_connection.", 0) == 0) {
                    ok = bind_wide_conn(t, sub.substr(21), blk.attention_conn, err);
                } else if (sub.rfind("attention.", 0) == 0) {
                    if (blk.spec.mixer == mixer_kind::gdp) {
                        ok = bind_gdp(t, sub, blk.gdp, err);
                    } else {
                        ok = bind_sparse_mqa(t, sub, blk.mqa, err);
                    }
                } else if (sub == "ffn_norm.weight") {
                    if (blk.spec.ffn == ffn_kind::none) {
                        err = "unexpected ffn_norm on mixer-only block " + std::to_string(bidx) + ": '" + t.name + "'";
                        return false;
                    }
                    ok = bind_tensor(t, "BF16", {dim}, blk.ffn_norm, err);
                } else if (sub.rfind("ffn_connection.", 0) == 0) {
                    if (blk.spec.ffn == ffn_kind::none) {
                        err = "unexpected ffn_connection on mixer-only block " + std::to_string(bidx) + ": '" + t.name + "'";
                        return false;
                    }
                    ok = bind_wide_conn(t, sub.substr(15), blk.ffn_conn, err);
                } else if (sub.rfind("ffn.ffn.", 0) == 0) {
                    if (blk.spec.ffn != ffn_kind::dense) {
                        err = "unexpected dense ffn tensor on non-dense block " + std::to_string(bidx) + ": '" + t.name + "'";
                        return false;
                    }
                    const std::string dsub = sub.substr(8);
                    if (dsub == "w1.weight")        ok = bind_tensor(t, "BF16", {dense_inter, dim}, blk.dense.w1.weight, err);
                    else if (dsub == "w1.qscale_weight") ok = bind_tensor(t, "F32", {dense_inter, dim / mx_group}, blk.dense.w1.qscale_weight, err);
                    else if (dsub == "w2.weight")   ok = bind_tensor(t, "BF16", {dim, dense_inter}, blk.dense.w2.weight, err);
                    else if (dsub == "w2.qscale_weight") ok = bind_tensor(t, "F32", {dim, dense_inter / mx_group}, blk.dense.w2.qscale_weight, err);
                    else { err = "unrecognized dense ffn tensor '" + t.name + "'"; ok = false; }
                } else {
                    if (blk.spec.ffn != ffn_kind::moe) {
                        err = "unmapped non-vision tensor '" + t.name + "' on non-MoE block " + std::to_string(bidx);
                        return false;
                    }
                    ok = bind_moe(t, sub, /*has_wide_reader=*/true, blk.moe, err);
                }
            } else {
                err = "unmapped non-vision tensor '" + t.name + "'";
                return false;
            }

            if (!ok) {
                return false;
            }
            ++out.stats.text_mapped;
        }
    }

    // Verify no index.json entries were missing from shard headers.
    if (seen_names.size() != expected_shard_for_tensor.size()) {
        err = "shard tensor count (" + std::to_string(seen_names.size()) +
              ") does not match index.json (" + std::to_string(expected_shard_for_tensor.size()) + ")";
        return false;
    }

    // 5. Verify 100% completeness of all expected slots across all 40 blocks + MTP + globals.
    if (!out.tok_embeddings.present() || !out.wide_residual_readout.present() ||
        !out.final_norm.present() || !out.output_head.present()) {
        err = "missing one or more top-level global tensors";
        return false;
    }

    int32_t mxfp8_count = 0;
    for (int32_t b = 0; b < n_blocks; ++b) {
        const block_manifest & blk = out.blocks[static_cast<size_t>(b)];
        const std::string ctx = "block " + std::to_string(b);
        if (!blk.attention_norm.present() || !blk.attention_conn.present()) {
            err = ctx + ": missing attention_norm or attention_conn";
            return false;
        }
        if (blk.spec.mixer == mixer_kind::gdp) {
            if (!verify_gdp_complete(blk.gdp, ctx, err)) return false;
        } else {
            if (!verify_sparse_mqa_complete(blk.mqa, ctx, err)) return false;
            mxfp8_count += 5;
        }
        if (blk.spec.ffn == ffn_kind::dense) {
            if (!blk.ffn_norm.present() || !blk.ffn_conn.present() ||
                !blk.dense.w1.present() || !blk.dense.w2.present()) {
                err = ctx + ": incomplete Dense FFN";
                return false;
            }
            mxfp8_count += 2;
        } else if (blk.spec.ffn == ffn_kind::moe) {
            if (!blk.ffn_norm.present() || !blk.ffn_conn.present()) {
                err = ctx + ": missing MoE ffn_norm or ffn_conn";
                return false;
            }
            if (!verify_moe_complete(blk.moe, /*has_wide_reader=*/true, ctx, err)) return false;
            mxfp8_count += 2;
        }
    }

    if (!out.mtp.mtp_norm_e.present() || !out.mtp.mtp_norm_h.present() ||
        !out.mtp.mtp_norm.present() || !out.mtp.mtp_linear.present() ||
        !out.mtp.attention_norm.present() || !out.mtp.ffn_norm.present()) {
        err = "MTP: missing top-level MTP norms or mtp_linear";
        return false;
    }
    if (!verify_sparse_mqa_complete(out.mtp.mqa, "MTP", err)) return false;
    if (!verify_moe_complete(out.mtp.moe, /*has_wide_reader=*/false, "MTP", err)) return false;
    mxfp8_count += 1 + 5 + 2; // mtp_linear + MQA(5) + shared(2)

    out.stats.mxfp8_pairs = mxfp8_count;

    // Cross-check counts against compile-time expectations from config.h.
    if (out.stats.total_tensors != ckpt_total_tensors ||
        out.stats.vision_skipped != ckpt_vision_tensors ||
        out.stats.text_mapped != ckpt_text_tensors ||
        out.stats.mxfp8_pairs != n_mxfp8_linears) {
        err = "manifest count mismatch: total=" + std::to_string(out.stats.total_tensors) +
              " vision=" + std::to_string(out.stats.vision_skipped) +
              " text=" + std::to_string(out.stats.text_mapped) +
              " mxfp8=" + std::to_string(out.stats.mxfp8_pairs);
        return false;
    }

    return true;
}

vram_stage_budget compute_stage_vram_budget(bool is_back, int32_t pp_split, bool q6k_head, bool fp16_gdp) {
    vram_stage_budget b{};
    auto mxfp8_sz = [](int64_t rows, int64_t cols) -> uint64_t {
        return static_cast<uint64_t>(rows) * static_cast<uint64_t>(cols) +
               static_cast<uint64_t>(rows) * static_cast<uint64_t>(cols / mx_group);
    };
    auto q8_sz = [](int64_t rows, int64_t cols) -> uint64_t {
        return static_cast<uint64_t>(rows) * static_cast<uint64_t>(cols / q8_0_group) * q8_0_block_bytes;
    };
    auto q6_sz = [](int64_t rows, int64_t cols) -> uint64_t {
        return static_cast<uint64_t>(rows) * static_cast<uint64_t>(cols / q6_k_group) * q6_k_block_bytes;
    };
    auto bf16_sz = [](int64_t elems) -> uint64_t { return static_cast<uint64_t>(elems) * 2ULL; };
    auto f32_sz  = [](int64_t elems) -> uint64_t { return static_cast<uint64_t>(elems) * 4ULL; };

    auto add_sparse_mqa = [&](bool has_wide) {
        b.mxfp8_bytes += mxfp8_sz(attn_local_q_dim, dim);     // wq sharded
        b.mxfp8_bytes += mxfp8_sz(attn_kv_dim, dim);          // wk replicated
        b.mxfp8_bytes += mxfp8_sz(attn_kv_dim, dim);          // wv replicated
        b.mxfp8_bytes += mxfp8_sz(dim, attn_local_q_dim);     // wo sharded
        b.mxfp8_bytes += mxfp8_sz(index_q_dim, dim);          // idx_wq_b replicated
        b.bf16_f32_bytes += bf16_sz(static_cast<int64_t>(index_kw_dim) * dim); // merged FP16 idx_wk_weights
        b.bf16_f32_bytes += f32_sz(dim * 2 + index_head_dim * 2);              // idx norms (F32)
        b.bf16_f32_bytes += f32_sz(dim);                                       // attention_norm (F32)
        if (has_wide) b.bf16_f32_bytes += f32_sz(num_residual_streams * 3);
    };

    auto add_gdp = [&]() {
        if (fp16_gdp) {
            b.bf16_f32_bytes += bf16_sz(static_cast<int64_t>(gdp_local_qkv_gate) * dim);
            b.bf16_f32_bytes += bf16_sz(static_cast<int64_t>(dim) * gdp_local_o_dim);
        } else {
            b.q8_or_q6_bytes += q8_sz(gdp_local_qkv_gate, dim);
            b.q8_or_q6_bytes += q8_sz(dim, gdp_local_o_dim);
        }
        b.bf16_f32_bytes += bf16_sz(static_cast<int64_t>(gdp_local_db_dim) * dim);        // w_decay_beta (FP16)
        b.bf16_f32_bytes += bf16_sz(static_cast<int64_t>(gdp_local_conv_dim) * gdp_conv_kernel); // conv1d (FP16)
        b.bf16_f32_bytes += f32_sz(gdp_local_v_heads * 2);                                // A_log + dt_bias F32
        b.bf16_f32_bytes += f32_sz(gdp_local_o_dim);                                      // o_norm (F32)
        b.bf16_f32_bytes += f32_sz(dim);                                                  // attention_norm (F32)
        b.bf16_f32_bytes += f32_sz(num_residual_streams * 3);                             // wide conn
    };

    auto add_moe = [&](bool has_wide) {
        // 512 bundled 32x32 MXFP4 experts TP2-sharded (0 extra VRAM)
        b.mxfp4_bytes += static_cast<uint64_t>(moe_n_experts) *
                         static_cast<uint64_t>(mxfp4_w1_expert_bytes + mxfp4_w2_expert_bytes);
        // Shared experts MXFP8 TP2-sharded
        b.mxfp8_bytes += mxfp8_sz(moe_local_inter, dim);
        b.mxfp8_bytes += mxfp8_sz(dim, moe_local_inter);
        // Down/up latent projections (Q8_0 replicated)
        b.q8_or_q6_bytes += q8_sz(moe_latent, dim);
        b.q8_or_q6_bytes += q8_sz(dim, moe_latent);
        // Router gate (FP16) + biases (F32) + norms (F32)
        b.bf16_f32_bytes += bf16_sz(static_cast<int64_t>(moe_n_experts) * dim);
        b.bf16_f32_bytes += f32_sz(moe_n_experts);
        b.bf16_f32_bytes += f32_sz(moe_latent + dim * 2); // routed_norm + shortcut_norm + ffn_norm (F32)
        if (has_wide) b.bf16_f32_bytes += f32_sz(num_residual_streams * 4); // ffn_conn (3) + shortcut_reader (1)
    };

    const int32_t lo = is_back ? pp_split : 0;
    const int32_t hi = is_back ? n_blocks : pp_split;
    for (int32_t i = lo; i < hi; ++i) {
        const block_spec & s = nano_layout.blocks[static_cast<size_t>(i)];
        if (s.mixer == mixer_kind::gdp) {
            add_gdp();
        } else {
            add_sparse_mqa(true);
        }
        if (s.ffn == ffn_kind::dense) {
            b.mxfp8_bytes += mxfp8_sz(dense_local_inter, dim);
            b.mxfp8_bytes += mxfp8_sz(dim, dense_local_inter);
            b.bf16_f32_bytes += f32_sz(dim) + f32_sz(num_residual_streams * 3);
        } else if (s.ffn == ffn_kind::moe) {
            add_moe(true);
        }
    }

    // Both Front and Back carry a TP2 shard of tok_embeddings (FP16; Back needs it for MTP token lookup).
    b.embed_bytes = bf16_sz(static_cast<int64_t>(vocab_half) * dim);

    if (is_back) {
        // MTP block + final norms (F32) + wide readout + lm_head (TP2 vocab-sharded).
        b.mxfp8_bytes += mxfp8_sz(mtp_linear_out, mtp_linear_in / tp_size);
        b.bf16_f32_bytes += f32_sz(dim * 4) + f32_sz(num_residual_streams); // mtp_norm_{e,h,}, final_norm, readout
        add_sparse_mqa(false);
        add_moe(false);
        b.head_bytes = q6k_head ? q6_sz(vocab_half, dim) : q8_sz(vocab_half, dim);
    }

    return b;
}

vram_stage_budget compute_standalone_vram_budget(bool q6k_head, bool fp16_gdp) {
    const auto f = compute_stage_vram_budget(false, default_pp_split, q6k_head, fp16_gdp);
    const auto k = compute_stage_vram_budget(true, default_pp_split, q6k_head, fp16_gdp);
    vram_stage_budget s{};
    s.mxfp4_bytes    = f.mxfp4_bytes + k.mxfp4_bytes;
    s.mxfp8_bytes    = f.mxfp8_bytes + k.mxfp8_bytes;
    s.q8_or_q6_bytes = f.q8_or_q6_bytes + k.q8_or_q6_bytes;
    s.bf16_f32_bytes = f.bf16_f32_bytes + k.bf16_f32_bytes;
    s.embed_bytes    = f.embed_bytes; // loaded ONCE on standalone box!
    s.head_bytes     = k.head_bytes;
    return s;
}

} // namespace fn::mnfl
