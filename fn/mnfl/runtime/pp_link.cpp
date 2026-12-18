#include "fn/mnfl/runtime/pp_link.h"

#include "fn/fnfl.h"
#include "fn/mnfl/loader/quant_gpu.h"
#include "fn/mnfl/runtime/pace.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <vector>

namespace fn::mnfl::runtime {

std::string make_pp_hello_model_tag(bool fp8_kv, int32_t ctx_slot) {
    return std::string(model_name) + (fp8_kv ? ":fp8" : ":fp16") + ":ctx=" + std::to_string(ctx_slot);
}

const char * pp_protocol_digest() {
    return "mnfl-sm70-v6";
}

namespace {

bool alloc_link_buf(size_t bytes, bool host_only, void ** out, std::string & err) {
    *out = nullptr;
    if (!host_only) {
        return gpu_malloc_host(bytes, out, err);
    }
    void * p = nullptr;
    if (posix_memalign(&p, 64, std::max<size_t>(64, bytes)) != 0 || p == nullptr) {
        err = "pp_link: posix_memalign failed";
        return false;
    }
    std::memset(p, 0, bytes);
    *out = p;
    return true;
}

void free_link_buf(void *& ptr, bool host_only) {
    if (!ptr) return;
    if (!host_only) {
        gpu_free_host(ptr);
    } else {
        std::free(ptr);
    }
    ptr = nullptr;
}

fn::xchg::link::hello make_hello(bool is_leader, int32_t pp_split, int32_t n_slots, int32_t ctx_slot, bool fp8_kv) {
    fn::xchg::link::hello h{};
    fn::xchg::link::set_text(h.commit, sizeof(h.commit), fnfl_build_commit());
    fn::xchg::link::set_text(h.digest, sizeof(h.digest), pp_protocol_digest());
    fn::xchg::link::set_text(h.model, sizeof(h.model), make_pp_hello_model_tag(fp8_kv, ctx_slot));
    h.split = pp_split;
    h.slots = n_slots;
    h.role  = is_leader ? 0 : 1;
    return h;
}

struct back_slot_mtp_state {
    sample_dist draft_dists[3]{};
    int32_t     n_draft            = 0;
    bool        pending_kv_catchup = false;
    int32_t     catchup_pos_start  = 0;
    int32_t     catchup_n          = 0;
    int32_t     catchup_toks[3]    = {};

    void clear() {
        n_draft            = 0;
        pending_kv_catchup = false;
        catchup_pos_start  = 0;
        catchup_n          = 0;
    }
};

void fill_ctrl_sample(wire_ctrl & ctrl, int32_t idx, const sample_params & sp, int64_t samp_pos) {
    ctrl.temperature[idx] = sp.temperature;
    ctrl.top_k[idx]       = sp.top_k;
    ctrl.top_p[idx]       = sp.top_p;
    ctrl.min_p[idx]       = sp.min_p;
    ctrl.seed[idx]        = sp.seed;
    ctrl.request[idx]     = sp.request;
    ctrl.force[idx]       = sp.force;
    ctrl.samp_pos[idx]    = samp_pos;
}

sample_params read_ctrl_sample(const wire_ctrl & ctrl, int32_t idx) {
    sample_params sp{};
    sp.temperature = ctrl.temperature[idx];
    sp.top_k       = ctrl.top_k[idx];
    sp.top_p       = ctrl.top_p[idx];
    sp.min_p       = ctrl.min_p[idx];
    sp.seed        = ctrl.seed[idx];
    sp.request     = ctrl.request[idx];
    sp.force       = ctrl.force[idx];
    return sp;
}

struct queued_back_read {
    uint32_t      seq_id              = 0;
    int32_t       pbuf                = 0;
    int32_t       slot                = 0;
    int32_t       pos_start           = 0;
    int32_t       n_tokens            = 0;
    boundary_fmt  fmt                 = boundary_fmt::f16_e8m0;
    bool          want_logits         = false;
    bool          paced               = false;
    bool          run_whole           = false;
    uint8_t       save_ckpt           = 0; // 0=none, 1=turn_end, 2=anchor
    bool          has_toks            = false;
    bool          rewrite_prev_mtp_kv = false;
    int32_t       next_chunk_first_tok = -1;
    uint8_t       next_draft_depth    = 0;
    sample_params samp{};
    int64_t       samp_pos            = 0;
    int32_t       b_cursor            = 0;
    int32_t       n_back              = 0;
    wire_ctrl     ctrl_copy{};
    fnfl_read_units back_units{};
};

} // namespace

bool pp_leader::connect(const std::string & addr, uint16_t port, int32_t pp_split, int32_t n_slots,
                        int32_t ctx_slot, int32_t max_chunk, bool fp8_kv, std::string & err, bool host_only) {
    close();
    host_only_ = host_only;
    dec_bytes_ = boundary_buffer_capacity(8);
    pf_bytes_  = boundary_buffer_capacity(max_chunk);
    for (int32_t b = 0; b < num_bufs; ++b) {
        if (!alloc_link_buf(dec_bytes_, host_only_, &dec_buf_[b], err) ||
            !alloc_link_buf(pf_bytes_, host_only_, &pf_buf_[b], err)) {
            close();
            return false;
        }
    }

    fn::xchg::link::options o{};
    o.leader    = true;
    o.addr      = addr;
    o.port      = port;
    o.timeout_s = 120.0;
    o.connect_s = 60.0;
    o.me        = make_hello(/*is_leader=*/true, pp_split, n_slots, ctx_slot, fp8_kv);

    if (!link_.start(o, err)) {
        close();
        return false;
    }
    for (int32_t b = 0; b < num_bufs; ++b) {
        if (!link_.map(dec_buf_[b], dec_bytes_, err) ||
            !link_.map(pf_buf_[b], pf_bytes_, err)) {
            close();
            return false;
        }
    }
    connected_ = true;
    seq_       = 1;
    return true;
}

void pp_leader::close() {
    if (connected_) {
        link_.stop();
        connected_ = false;
    }
    for (int32_t b = 0; b < num_bufs; ++b) {
        free_link_buf(dec_buf_[b], host_only_);
        free_link_buf(pf_buf_[b], host_only_);
    }
    dec_bytes_ = 0;
    pf_bytes_  = 0;
    host_only_ = false;
}

bool pp_leader::forward_begin(int32_t buf_id, int32_t slot, int32_t pos_start, int32_t T, boundary_fmt fmt,
                              bool want_logits, const sample_params & samp, int64_t samp_pos,
                              pp_inflight_op & op, std::string & err,
                              const pp_forward_mtp_opts * mtp_opts) {
    if (!connected_) { err = "pp_leader::forward_begin: not connected"; return false; }
    op = pp_inflight_op{};
    const uint32_t seq = seq_++;
    const int32_t  bid = buf_id & 1;

    const bool   has_mtp_toks = (mtp_opts != nullptr && mtp_opts->prefill_tokens != nullptr && T > 0);
    const size_t bbytes       = boundary_payload_bytes(T, fmt);
    const size_t tok_bytes    = has_mtp_toks ? (static_cast<size_t>(T) * sizeof(int32_t)) : 0;
    if (bbytes + tok_bytes > pf_bytes_) {
        err = "pp_leader::forward_begin: payload exceeds pf_buf capacity";
        return false;
    }
    if (has_mtp_toks) {
        std::memcpy(static_cast<uint8_t *>(pf_buf_[bid]) + bbytes, mtp_opts->prefill_tokens, tok_bytes);
    }

    op.ctrl.op                   = static_cast<uint32_t>(pp_op::forward);
    op.ctrl.seq_id               = seq;
    op.ctrl.slot                 = slot;
    op.ctrl.pos_start            = pos_start;
    op.ctrl.n_tokens             = T;
    op.ctrl.want_logits          = want_logits ? 1 : 0;
    op.ctrl.bnd_fmt              = static_cast<uint8_t>(fmt);
    op.ctrl.buf_id               = static_cast<uint8_t>(bid);
    op.ctrl.mtp_prefill_cache    = has_mtp_toks ? 1 : 0;
    op.ctrl.rewrite_prev_mtp_kv  = (has_mtp_toks && mtp_opts->rewrite_prev_mtp_kv) ? 1 : 0;
    op.ctrl.next_chunk_first_tok = has_mtp_toks ? mtp_opts->next_chunk_first_tok : -1;
    op.ctrl.next_draft_depth     = (has_mtp_toks && want_logits && mtp_opts->next_draft_depth > 0)
                                       ? static_cast<uint8_t>(std::min<int32_t>(3, mtp_opts->next_draft_depth))
                                       : 0;
    fill_ctrl_sample(op.ctrl, 0, samp, samp_pos);

    const uint64_t t_ctrl = fn::xchg::link::make_tag(fn::xchg::link::kind::ctrl, 0, seq, 0, 0);
    const uint64_t t_bnd  = fn::xchg::link::make_tag(fn::xchg::link::kind::prompt, 0, seq, 0, static_cast<uint8_t>(bid));
    const uint64_t t_step = fn::xchg::link::make_tag(fn::xchg::link::kind::step, 0, seq, 0, static_cast<uint8_t>(bid));

    op.rep_op   = link_.recv(t_step, &op.rep, sizeof(op.rep), err);
    if (op.rep_op < 0) return false;
    op.ctrl_op  = link_.send(t_ctrl, &op.ctrl, sizeof(op.ctrl), err);
    if (op.ctrl_op < 0) {
        link_.retire(&op.rep_op, 1);
        op.rep_op = -1;
        return false;
    }
    op.bnd_op   = link_.send(t_bnd, pf_buf_[bid], bbytes + tok_bytes, err);
    if (op.bnd_op < 0) {
        const int32_t ops[2] = {op.ctrl_op, op.rep_op};
        link_.retire(ops, 2);
        op.ctrl_op = op.rep_op = -1;
        return false;
    }

    op.buf_id    = bid;
    op.is_batch  = false;
    op.is_verify = false;
    op.is_paced  = false;
    op.live      = true;
    return true;
}

bool pp_leader::paced_back_chunk_begin(const pp_paced_chunk_req & req, pp_inflight_op & op, std::string & err) {
    if (!connected_) { err = "pp_leader::paced_back_chunk_begin: not connected"; return false; }
    op = pp_inflight_op{};
    const uint32_t seq  = seq_++;
    const int32_t  pbuf = req.pbuf & 1;

    const bool   has_mtp_toks = (req.has_mtp_opts && req.mtp_opts.prefill_tokens != nullptr && req.n_tokens > 0);
    const size_t bbytes       = boundary_payload_bytes(req.n_tokens, req.fmt);
    const size_t tok_bytes    = has_mtp_toks ? (static_cast<size_t>(req.n_tokens) * sizeof(int32_t)) : 0;
    if (bbytes + tok_bytes > pf_bytes_) {
        err = "pp_leader::paced_back_chunk_begin: payload exceeds pf_buf capacity";
        return false;
    }
    if (has_mtp_toks) {
        std::memcpy(static_cast<uint8_t *>(pf_buf_[pbuf]) + bbytes, req.mtp_opts.prefill_tokens, tok_bytes);
    }

    op.ctrl.op                   = static_cast<uint32_t>(pp_op::paced_back_chunk);
    op.ctrl.seq_id               = seq;
    op.ctrl.slot                 = req.slot;
    op.ctrl.pos_start            = req.pos_start;
    op.ctrl.n_tokens             = req.n_tokens;
    op.ctrl.want_logits          = req.want_logits ? 1 : 0;
    op.ctrl.bnd_fmt              = static_cast<uint8_t>(req.fmt);
    op.ctrl.buf_id               = static_cast<uint8_t>(pbuf);
    op.ctrl.paced                = req.paced ? 1 : 0;
    op.ctrl.run_whole            = req.run_whole ? 1 : 0;
    op.ctrl.save_ckpt            = req.save_ckpt;
    op.ctrl.active_writer_mask   = req.active_writer_mask;
    op.ctrl.writer_pause_ms      = req.writer_pause_ms;
    op.ctrl.mtp_prefill_cache    = has_mtp_toks ? 1 : 0;
    op.ctrl.rewrite_prev_mtp_kv  = (has_mtp_toks && req.mtp_opts.rewrite_prev_mtp_kv) ? 1 : 0;
    op.ctrl.next_chunk_first_tok = has_mtp_toks ? req.mtp_opts.next_chunk_first_tok : -1;
    op.ctrl.next_draft_depth     = (has_mtp_toks && req.want_logits && req.mtp_opts.next_draft_depth > 0)
                                       ? static_cast<uint8_t>(std::min<int32_t>(3, req.mtp_opts.next_draft_depth))
                                       : 0;
    fill_ctrl_sample(op.ctrl, 0, req.samp, req.samp_pos);

    const uint64_t t_ctrl = fn::xchg::link::make_tag(fn::xchg::link::kind::ctrl, 0, seq, 0, 0);
    const uint64_t t_prm  = fn::xchg::link::make_tag(fn::xchg::link::kind::prompt, 0, seq, 0, static_cast<uint8_t>(pbuf));
    const uint64_t t_step = fn::xchg::link::make_tag(fn::xchg::link::kind::step, 1, seq, 0, static_cast<uint8_t>(pbuf));

    op.rep_op  = link_.recv(t_step, &op.rep, sizeof(op.rep), err);
    if (op.rep_op < 0) return false;
    op.ctrl_op = link_.send(t_ctrl, &op.ctrl, sizeof(op.ctrl), err);
    if (op.ctrl_op < 0) {
        link_.retire(&op.rep_op, 1);
        op.rep_op = -1;
        return false;
    }
    op.bnd_op = link_.send(t_prm, pf_buf_[pbuf], bbytes + tok_bytes, err);
    if (op.bnd_op < 0) {
        const int32_t ops[2] = {op.ctrl_op, op.rep_op};
        link_.retire(ops, 2);
        op.ctrl_op = op.rep_op = -1;
        return false;
    }

    op.buf_id    = pbuf;
    op.is_batch  = false;
    op.is_verify = false;
    op.is_paced  = true;
    op.live      = true;
    return true;
}

bool pp_leader::forward_batch_begin(int32_t buf_id, uint8_t group_id, const int32_t * slots, const int32_t * pos_starts,
                                    int32_t M, boundary_fmt fmt, const sample_params * samps, const int64_t * samp_pos,
                                    pp_inflight_op & op, std::string & err) {
    if (!connected_) { err = "pp_leader::forward_batch_begin: not connected"; return false; }
    if (M <= 0 || M > max_slots) { err = "pp_leader::forward_batch_begin: invalid M"; return false; }
    const size_t bbytes = boundary_payload_bytes(M, fmt);
    if (bbytes > dec_bytes_) { err = "pp_leader::forward_batch_begin: payload exceeds dec_buf"; return false; }
    op = pp_inflight_op{};
    const uint32_t seq = seq_++;
    const int32_t  bid = buf_id & 1;

    op.ctrl.op          = static_cast<uint32_t>(pp_op::forward_batch);
    op.ctrl.seq_id      = seq;
    op.ctrl.slot        = M; // batch size
    op.ctrl.n_tokens    = M;
    op.ctrl.want_logits = 1;
    op.ctrl.bnd_fmt     = static_cast<uint8_t>(fmt);
    op.ctrl.buf_id      = static_cast<uint8_t>(bid);
    op.ctrl.group_id    = group_id & 1u;
    for (int32_t m = 0; m < M; ++m) {
        op.ctrl.slots[m]      = slots[m];
        op.ctrl.pos_starts[m] = pos_starts[m];
        fill_ctrl_sample(op.ctrl, m, samps[m], samp_pos[m]);
    }

    const uint64_t t_ctrl = fn::xchg::link::make_tag(fn::xchg::link::kind::ctrl, 0, seq, 0, 0);
    const uint64_t t_bnd  = fn::xchg::link::make_tag(fn::xchg::link::kind::boundary, 0, seq, 0, static_cast<uint8_t>(bid));
    const uint64_t t_step = fn::xchg::link::make_tag(fn::xchg::link::kind::step, 0, seq, 0, static_cast<uint8_t>(bid));

    op.rep_op   = link_.recv(t_step, &op.brep, sizeof(op.brep), err);
    if (op.rep_op < 0) return false;
    op.ctrl_op  = link_.send(t_ctrl, &op.ctrl, sizeof(op.ctrl), err);
    if (op.ctrl_op < 0) {
        link_.retire(&op.rep_op, 1);
        op.rep_op = -1;
        return false;
    }
    op.bnd_op   = link_.send(t_bnd, dec_buf_[bid], bbytes, err);
    if (op.bnd_op < 0) {
        const int32_t ops[2] = {op.ctrl_op, op.rep_op};
        link_.retire(ops, 2);
        op.ctrl_op = op.rep_op = -1;
        return false;
    }

    op.buf_id    = bid;
    op.is_batch  = true;
    op.is_verify = false;
    op.is_paced  = false;
    op.live      = true;
    return true;
}

bool pp_leader::forward_verify_begin(int32_t buf_id, const pp_verify_req & req,
                                     pp_inflight_op & op, std::string & err) {
    if (!connected_) { err = "pp_leader::forward_verify_begin: not connected"; return false; }
    if (req.M < 1 || req.M > 4 || req.W < 1 || req.W > 4 || req.M * req.W > 8) {
        err = "pp_leader::forward_verify_begin: invalid M/W";
        return false;
    }
    op = pp_inflight_op{};
    const uint32_t seq    = seq_++;
    const int32_t  bid    = buf_id & 1;
    const int32_t  T_tot  = req.M * req.W;
    const size_t   bbytes = boundary_payload_bytes(T_tot, boundary_fmt::f32);
    if (bbytes > dec_bytes_) {
        err = "pp_leader::forward_verify_begin: payload exceeds dec_buf";
        return false;
    }

    op.ctrl.op            = static_cast<uint32_t>(pp_op::forward_verify);
    op.ctrl.seq_id        = seq;
    op.ctrl.slot          = req.M;
    op.ctrl.n_tokens      = T_tot;
    op.ctrl.want_logits   = 1;
    op.ctrl.bnd_fmt       = static_cast<uint8_t>(boundary_fmt::f32);
    op.ctrl.buf_id        = static_cast<uint8_t>(bid);
    op.ctrl.group_id      = req.group_id & 1u;
    op.ctrl.verify_W      = static_cast<uint8_t>(req.W);
    op.ctrl.mtp_depth_cap = static_cast<uint8_t>(std::max<int32_t>(0, std::min<int32_t>(3, req.mtp_depth_cap)));
    op.ctrl.n_eog         = std::min<uint8_t>(8, req.n_eog);
    for (uint8_t i = 0; i < op.ctrl.n_eog; ++i) {
        op.ctrl.eog_ids[i] = req.eog_ids[i];
    }
    for (int32_t u = 0; u < req.M; ++u) {
        op.ctrl.slots[u]          = req.slots[u];
        op.ctrl.pos_starts[u]     = req.pos_starts[u];
        op.ctrl.read_gdp_slot[u]  = req.read_gdp_slot[u];
        op.ctrl.rem_gen[u]        = req.rem_gen[u];
        op.ctrl.stop_on_eos[u]    = req.stop_on_eos[u];
        op.ctrl.next_draft_max[u] = req.next_draft_max[u];
        for (int32_t t = 0; t < 4; ++t) {
            op.ctrl.verify_toks[u][t]     = req.verify_toks[u][t];
            op.ctrl.write_gdp_slots[u][t] = req.write_gdp_slots[u][t];
        }
        fill_ctrl_sample(op.ctrl, u, req.samps[u], req.samp_pos[u]);
    }

    const uint64_t t_ctrl = fn::xchg::link::make_tag(fn::xchg::link::kind::ctrl, 0, seq, 0, 0);
    const uint64_t t_bnd  = fn::xchg::link::make_tag(fn::xchg::link::kind::boundary, 0, seq, 0, static_cast<uint8_t>(bid));
    const uint64_t t_step = fn::xchg::link::make_tag(fn::xchg::link::kind::step, 0, seq, 0, static_cast<uint8_t>(bid));

    op.rep_op  = link_.recv(t_step, &op.vrep, sizeof(op.vrep), err);
    if (op.rep_op < 0) return false;
    op.ctrl_op = link_.send(t_ctrl, &op.ctrl, sizeof(op.ctrl), err);
    if (op.ctrl_op < 0) {
        link_.retire(&op.rep_op, 1);
        op.rep_op = -1;
        return false;
    }
    op.bnd_op = link_.send(t_bnd, dec_buf_[bid], bbytes, err);
    if (op.bnd_op < 0) {
        const int32_t ops[2] = {op.ctrl_op, op.rep_op};
        link_.retire(ops, 2);
        op.ctrl_op = op.rep_op = -1;
        return false;
    }

    op.buf_id    = bid;
    op.is_batch  = false;
    op.is_verify = true;
    op.is_paced  = false;
    op.live      = true;
    return true;
}

bool pp_leader::forward_end(pp_inflight_op & op, std::string & err) {
    if (!op.live) return true;
    op.live = false;
    if (op.ctrl_op >= 0 && !link_.wait(op.ctrl_op, err)) return false;
    if (op.bnd_op >= 0 && !link_.wait(op.bnd_op, err)) return false;
    if (op.rep_op >= 0 && !link_.wait(op.rep_op, err)) return false;
    op.ctrl_op = op.bnd_op = op.rep_op = -1;
    if (op.is_verify) {
        if (op.vrep.status != 0) {
            err = "pp_leader::forward_end(verify): follower returned status " + std::to_string(op.vrep.status);
            return false;
        }
    } else if (op.is_batch) {
        if (op.brep.status != 0) {
            err = "pp_leader::forward_end(batch): follower returned status " + std::to_string(op.brep.status);
            return false;
        }
    } else {
        if (op.rep.status != 0) {
            err = "pp_leader::forward_end: follower returned status " + std::to_string(op.rep.status);
            return false;
        }
    }
    return true;
}

bool pp_leader::inflight_ready(const pp_inflight_op & op) const {
    if (!op.live) return true;
    if (op.rep_op >= 0 && !link_.ready(op.rep_op)) return false;
    if (op.ctrl_op >= 0 && !link_.ready(op.ctrl_op)) return false;
    if (op.bnd_op >= 0 && !link_.ready(op.bnd_op)) return false;
    return true;
}

bool pp_leader::back_slice_begin_blocks(int32_t slot, int32_t pos_start, int32_t T, boundary_fmt fmt, int32_t blk_end,
                                        std::string & err) {
    if (!connected_) { err = "pp_leader::back_slice_begin_blocks: not connected"; return false; }
    const size_t bbytes = boundary_payload_bytes(T, fmt);
    if (bbytes > pf_bytes_) {
        err = "pp_leader::back_slice_begin_blocks: payload exceeds pf_buf capacity";
        return false;
    }
    const uint32_t seq = seq_++;
    wire_ctrl ctrl{};
    ctrl.op        = static_cast<uint32_t>(pp_op::back_slice_begin_blocks);
    ctrl.seq_id    = seq;
    ctrl.slot      = slot;
    ctrl.pos_start = pos_start;
    ctrl.n_tokens  = T;
    ctrl.bnd_fmt   = static_cast<uint8_t>(fmt);
    ctrl.buf_id    = 0;
    ctrl.blk_begin = 0;
    ctrl.blk_end   = blk_end;

    wire_reply rep{};
    const uint64_t t_ctrl = fn::xchg::link::make_tag(fn::xchg::link::kind::ctrl, 0, seq, 0, 0);
    const uint64_t t_bnd  = fn::xchg::link::make_tag(fn::xchg::link::kind::prompt, 0, seq, 0, 0);
    const uint64_t t_ack  = fn::xchg::link::make_tag(fn::xchg::link::kind::ack, 0, seq, 0, 0);
    const int32_t  r_op   = link_.recv(t_ack, &rep, sizeof(rep), err);
    if (r_op < 0) return false;
    const int32_t  c_op   = link_.send(t_ctrl, &ctrl, sizeof(ctrl), err);
    if (c_op < 0) { link_.retire(&r_op, 1); return false; }
    const int32_t  b_op   = link_.send(t_bnd, pf_buf_[0], bbytes, err);
    if (b_op < 0) { const int32_t ops[2] = {c_op, r_op}; link_.retire(ops, 2); return false; }
    if (!link_.wait(c_op, err) || !link_.wait(b_op, err) || !link_.wait(r_op, err)) return false;
    if (rep.status != 0) {
        err = "pp_leader::back_slice_begin_blocks: follower returned status " + std::to_string(rep.status);
        return false;
    }
    return true;
}

bool pp_leader::back_slice_blocks(int32_t slot, int32_t pos_start, int32_t T, int32_t blk_begin, int32_t blk_end,
                                  std::string & err) {
    if (!connected_) { err = "pp_leader::back_slice_blocks: not connected"; return false; }
    const uint32_t seq = seq_++;
    wire_ctrl ctrl{};
    ctrl.op        = static_cast<uint32_t>(pp_op::back_slice_blocks);
    ctrl.seq_id    = seq;
    ctrl.slot      = slot;
    ctrl.pos_start = pos_start;
    ctrl.n_tokens  = T;
    ctrl.blk_begin = blk_begin;
    ctrl.blk_end   = blk_end;

    wire_reply rep{};
    const uint64_t t_ctrl = fn::xchg::link::make_tag(fn::xchg::link::kind::ctrl, 0, seq, 0, 0);
    const uint64_t t_ack  = fn::xchg::link::make_tag(fn::xchg::link::kind::ack, 0, seq, 0, 0);
    const int32_t  r_op   = link_.recv(t_ack, &rep, sizeof(rep), err);
    if (r_op < 0) return false;
    const int32_t  c_op   = link_.send(t_ctrl, &ctrl, sizeof(ctrl), err);
    if (c_op < 0) { link_.retire(&r_op, 1); return false; }
    if (!link_.wait(c_op, err) || !link_.wait(r_op, err)) return false;
    if (rep.status != 0) {
        err = "pp_leader::back_slice_blocks: follower returned status " + std::to_string(rep.status);
        return false;
    }
    return true;
}

bool pp_leader::back_slice_finish(int32_t slot, int32_t pos_start, int32_t T, bool want_logits,
                                  const sample_params & samp, int64_t samp_pos, wire_reply & rep, std::string & err,
                                  const pp_forward_mtp_opts * mtp_opts) {
    if (!connected_) { err = "pp_leader::back_slice_finish: not connected"; return false; }
    const bool   has_mtp_toks = (mtp_opts != nullptr && mtp_opts->prefill_tokens != nullptr && T > 0);
    const size_t tok_bytes    = has_mtp_toks ? (static_cast<size_t>(T) * sizeof(int32_t)) : 0;
    if (tok_bytes > pf_bytes_) {
        err = "pp_leader::back_slice_finish: prefill_tokens exceeds pf_buf capacity";
        return false;
    }
    if (has_mtp_toks) {
        std::memcpy(pf_buf_[0], mtp_opts->prefill_tokens, tok_bytes);
    }

    const uint32_t seq = seq_++;
    wire_ctrl ctrl{};
    ctrl.op                   = static_cast<uint32_t>(pp_op::back_slice_finish);
    ctrl.seq_id               = seq;
    ctrl.slot                 = slot;
    ctrl.pos_start            = pos_start;
    ctrl.n_tokens             = T;
    ctrl.want_logits          = want_logits ? 1 : 0;
    ctrl.buf_id               = 0;
    ctrl.mtp_prefill_cache    = has_mtp_toks ? 1 : 0;
    ctrl.rewrite_prev_mtp_kv  = (has_mtp_toks && mtp_opts->rewrite_prev_mtp_kv) ? 1 : 0;
    ctrl.next_chunk_first_tok = has_mtp_toks ? mtp_opts->next_chunk_first_tok : -1;
    ctrl.next_draft_depth     = (has_mtp_toks && want_logits && mtp_opts->next_draft_depth > 0)
                                    ? static_cast<uint8_t>(std::min<int32_t>(3, mtp_opts->next_draft_depth))
                                    : 0;
    fill_ctrl_sample(ctrl, 0, samp, samp_pos);

    rep = wire_reply{};
    const uint64_t t_ctrl = fn::xchg::link::make_tag(fn::xchg::link::kind::ctrl, 0, seq, 0, 0);
    const uint64_t t_bnd  = fn::xchg::link::make_tag(fn::xchg::link::kind::prompt, 0, seq, 0, 0);
    const uint64_t t_step = fn::xchg::link::make_tag(fn::xchg::link::kind::step, 0, seq, 0, 0);
    const int32_t  r_op   = link_.recv(t_step, &rep, sizeof(rep), err);
    if (r_op < 0) return false;
    const int32_t  c_op   = link_.send(t_ctrl, &ctrl, sizeof(ctrl), err);
    if (c_op < 0) { link_.retire(&r_op, 1); return false; }
    int32_t b_op = -1;
    if (has_mtp_toks) {
        b_op = link_.send(t_bnd, pf_buf_[0], tok_bytes, err);
        if (b_op < 0) { const int32_t ops[2] = {c_op, r_op}; link_.retire(ops, 2); return false; }
    }
    if (!link_.wait(c_op, err) || (b_op >= 0 && !link_.wait(b_op, err)) || !link_.wait(r_op, err)) return false;
    if (rep.status != 0) {
        err = "pp_leader::back_slice_finish: follower returned status " + std::to_string(rep.status);
        return false;
    }
    return true;
}

bool pp_leader::forward(int32_t slot, int32_t pos_start, int32_t T, boundary_fmt fmt, bool want_logits,
                        const sample_params & samp, int64_t samp_pos, wire_reply & rep, std::string & err,
                        const pp_forward_mtp_opts * mtp_opts) {
    pp_inflight_op op{};
    if (!forward_begin(0, slot, pos_start, T, fmt, want_logits, samp, samp_pos, op, err, mtp_opts)) return false;
    if (!forward_end(op, err)) return false;
    rep = op.rep;
    return true;
}

bool pp_leader::reset_slot(int32_t slot, std::string & err) {
    if (!connected_) { err = "pp_leader::reset_slot: not connected"; return false; }
    const uint32_t seq = seq_++;
    wire_ctrl ctrl{};
    ctrl.op     = static_cast<uint32_t>(pp_op::reset_slot);
    ctrl.seq_id = seq;
    ctrl.slot   = slot;
    wire_reply rep{};
    const uint64_t t_ctrl = fn::xchg::link::make_tag(fn::xchg::link::kind::ctrl, 0, seq, 0, 0);
    const uint64_t t_ack  = fn::xchg::link::make_tag(fn::xchg::link::kind::ack, 0, seq, 0, 0);
    const int32_t  r_op   = link_.recv(t_ack, &rep, sizeof(rep), err);
    const int32_t  s_op   = link_.send(t_ctrl, &ctrl, sizeof(ctrl), err);
    if (r_op < 0 || s_op < 0 || !link_.wait(s_op, err) || !link_.wait(r_op, err)) return false;
    return rep.status == 0;
}

bool pp_leader::truncate_slot(int32_t slot, int32_t n_keep, std::string & err) {
    if (!connected_) { err = "pp_leader::truncate_slot: not connected"; return false; }
    const uint32_t seq = seq_++;
    wire_ctrl ctrl{};
    ctrl.op        = static_cast<uint32_t>(pp_op::truncate_slot);
    ctrl.seq_id    = seq;
    ctrl.slot      = slot;
    ctrl.pos_start = n_keep;
    wire_reply rep{};
    const uint64_t t_ctrl = fn::xchg::link::make_tag(fn::xchg::link::kind::ctrl, 0, seq, 0, 0);
    const uint64_t t_ack  = fn::xchg::link::make_tag(fn::xchg::link::kind::ack, 0, seq, 0, 0);
    const int32_t  r_op   = link_.recv(t_ack, &rep, sizeof(rep), err);
    const int32_t  s_op   = link_.send(t_ctrl, &ctrl, sizeof(ctrl), err);
    if (r_op < 0 || s_op < 0 || !link_.wait(s_op, err) || !link_.wait(r_op, err)) return false;
    return rep.status == 0;
}

bool pp_leader::save_checkpoint(int32_t slot, int32_t pos, std::string & err) {
    if (!connected_) { err = "pp_leader::save_checkpoint: not connected"; return false; }
    const uint32_t seq = seq_++;
    wire_ctrl ctrl{};
    ctrl.op        = static_cast<uint32_t>(pp_op::save_checkpoint);
    ctrl.seq_id    = seq;
    ctrl.slot      = slot;
    ctrl.pos_start = pos;
    ctrl.save_ckpt = is_checkpoint_anchor_pos(pos) ? 2 : 1;
    wire_reply rep{};
    const uint64_t t_ctrl = fn::xchg::link::make_tag(fn::xchg::link::kind::ctrl, 0, seq, 0, 0);
    const uint64_t t_ack  = fn::xchg::link::make_tag(fn::xchg::link::kind::ack, 0, seq, 0, 0);
    const int32_t r_op = link_.recv(t_ack, &rep, sizeof(rep), err);
    const int32_t s_op = link_.send(t_ctrl, &ctrl, sizeof(ctrl), err);
    if (r_op < 0 || s_op < 0 || !link_.wait(s_op, err) || !link_.wait(r_op, err)) return false;
    return rep.status == 0;
}

bool pp_leader::restore_checkpoint(int32_t slot, int32_t pos, std::string & err) {
    if (!connected_) { err = "pp_leader::restore_checkpoint: not connected"; return false; }
    const uint32_t seq = seq_++;
    wire_ctrl ctrl{};
    ctrl.op        = static_cast<uint32_t>(pp_op::restore_checkpoint);
    ctrl.seq_id    = seq;
    ctrl.slot      = slot;
    ctrl.pos_start = pos;
    wire_reply rep{};
    const uint64_t t_ctrl = fn::xchg::link::make_tag(fn::xchg::link::kind::ctrl, 0, seq, 0, 0);
    const uint64_t t_ack  = fn::xchg::link::make_tag(fn::xchg::link::kind::ack, 0, seq, 0, 0);
    const int32_t r_op = link_.recv(t_ack, &rep, sizeof(rep), err);
    const int32_t s_op = link_.send(t_ctrl, &ctrl, sizeof(ctrl), err);
    if (r_op < 0 || s_op < 0 || !link_.wait(s_op, err) || !link_.wait(r_op, err)) return false;
    return rep.status == 0;
}

bool pp_leader::set_writer_pause(int32_t pause_ms, std::string & err) {
    if (!connected_) return true;
    const uint32_t seq = seq_++;
    wire_ctrl ctrl{};
    ctrl.op              = static_cast<uint32_t>(pp_op::set_writer_pause);
    ctrl.seq_id          = seq;
    ctrl.writer_pause_ms = pause_ms;
    wire_reply rep{};
    const uint64_t t_ctrl = fn::xchg::link::make_tag(fn::xchg::link::kind::ctrl, 0, seq, 0, 0);
    const uint64_t t_ack  = fn::xchg::link::make_tag(fn::xchg::link::kind::ack, 0, seq, 0, 0);
    const int32_t  r_op   = link_.recv(t_ack, &rep, sizeof(rep), err);
    const int32_t  s_op   = link_.send(t_ctrl, &ctrl, sizeof(ctrl), err);
    if (r_op < 0 || s_op < 0 || !link_.wait(s_op, err) || !link_.wait(r_op, err)) return false;
    return rep.status == 0;
}

void pp_leader::send_shutdown() {
    if (!connected_) return;
    std::string ignore;
    const uint32_t seq = seq_++;
    wire_ctrl ctrl{};
    ctrl.op     = static_cast<uint32_t>(pp_op::shutdown);
    ctrl.seq_id = seq;
    const uint64_t t_ctrl = fn::xchg::link::make_tag(fn::xchg::link::kind::ctrl, 0, seq, 0, 0);
    const int32_t  s_op   = link_.send(t_ctrl, &ctrl, sizeof(ctrl), ignore);
    if (s_op >= 0) (void) link_.wait(s_op, ignore, 2.0);
    close();
}

bool pp_follower_serve_with_hooks(const pp_follower_hooks & hooks, const std::string & listen_addr, uint16_t port,
                                  std::string & err) {
    const size_t dec_cap  = boundary_buffer_capacity(8);
    const size_t pf_cap   = boundary_buffer_capacity(hooks.max_chunk);
    void *       dec_buf[2] = {nullptr, nullptr};
    void *       pf_buf[2]  = {nullptr, nullptr};
    for (int32_t b = 0; b < 2; ++b) {
        if (!alloc_link_buf(dec_cap, hooks.host_only, &dec_buf[b], err) ||
            !alloc_link_buf(pf_cap, hooks.host_only, &pf_buf[b], err)) {
            for (int32_t j = 0; j < 2; ++j) {
                free_link_buf(dec_buf[j], hooks.host_only);
                free_link_buf(pf_buf[j], hooks.host_only);
            }
            return false;
        }
    }

    fn::xchg::link::link link;
    auto cleanup = [&]() {
        link.stop();
        for (int32_t b = 0; b < 2; ++b) {
            free_link_buf(dec_buf[b], hooks.host_only);
            free_link_buf(pf_buf[b], hooks.host_only);
        }
    };

    fn::xchg::link::options o{};
    o.leader    = false;
    o.addr      = listen_addr;
    o.port      = port;
    o.timeout_s = 3600.0;
    o.connect_s = 3600.0;
    o.me        = make_hello(/*is_leader=*/false, hooks.pp_split, hooks.n_slots, hooks.ctx_slot, hooks.fp8_kv);

    if (!hooks.host_only) {
        std::fprintf(stderr, "mnfl follower: listening on %s:%u (pp_split=%d slots=%d ctx=%d fp8_kv=%d graphs=%d)\n",
                     listen_addr.c_str(), port, hooks.pp_split, hooks.n_slots, hooks.ctx_slot,
                     hooks.fp8_kv ? 1 : 0, hooks.use_graphs ? 1 : 0);
    }
    if (!link.start(o, err) ||
        !link.map(dec_buf[0], dec_cap, err) || !link.map(dec_buf[1], dec_cap, err) ||
        !link.map(pf_buf[0], pf_cap, err) || !link.map(pf_buf[1], pf_cap, err)) {
        cleanup();
        return false;
    }
    if (!hooks.host_only) {
        std::fprintf(stderr, "mnfl follower: connected via %s\n", link.transport().c_str());
    }

    const auto clock_origin = std::chrono::steady_clock::now();
    auto now_ms = [&]() -> double {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - clock_origin).count();
    };

    pace::state                  back_pacer;
    back_pacer.reset(100, /*is_split=*/true, /*is_back=*/true, /*small_rows=*/256);
    std::deque<queued_back_read> back_reads;
    std::vector<int32_t>         pf_toks[2];

    uint32_t  seq     = 1;
    int32_t   ctrl_op = -1;
    wire_ctrl ctrl{};

    auto send_back_read_reply = [&](queued_back_read & r, wire_reply & rep) -> bool {
        rep.back_units       = r.back_units;
        const uint64_t t_stp = fn::xchg::link::make_tag(fn::xchg::link::kind::step, 1, r.seq_id, 0,
                                                        static_cast<uint8_t>(r.pbuf));
        const int32_t  s_op  = link.send(t_stp, &rep, sizeof(rep), err);
        return s_op >= 0 && link.wait(s_op, err);
    };

    auto discard_slot_reads = [&](int32_t slot) {
        for (auto it = back_reads.begin(); it != back_reads.end(); ) {
            if (it->slot == slot) {
                wire_reply rep{};
                rep.status = -1;
                (void) send_back_read_reply(*it, rep);
                it = back_reads.erase(it);
            } else {
                ++it;
            }
        }
    };

    while (true) {
        if (ctrl_op < 0) {
            ctrl = wire_ctrl{};
            const uint64_t t_ctrl = fn::xchg::link::make_tag(fn::xchg::link::kind::ctrl, 0, seq, 0, 0);
            ctrl_op = link.recv(t_ctrl, &ctrl, sizeof(ctrl), err);
            if (ctrl_op < 0) {
                cleanup();
                return false;
            }
        }

        const bool has_reads = !back_reads.empty();
        const bool cmd_ready = has_reads ? link.ready(ctrl_op) : true;
        const auto nx        = pace::back_choice(cmd_ready, has_reads, false);

        if (nx == pace::back_next::idle_unit) {
            if (link.lost()) {
                if (!hooks.host_only) {
                    std::fprintf(stderr, "mnfl follower: peer closed (%s)\n", link.lost_why().c_str());
                }
                cleanup();
                return true;
            }

            auto &        r          = back_reads.front();
            const bool    writers_on = r.paced && (back_pacer.active_group_count() > 0);
            std::string   rerr;
            bool          ok         = true;
            const double  t_step0    = now_ms();

            if (r.b_cursor < r.n_back) {
                const int32_t    rem_blks = r.n_back - r.b_cursor;
                pace::slice_plan plan{};
                int32_t          b1 = r.n_back;
                if (r.run_whole) {
                    plan.blocks    = rem_blks;
                    plan.run_whole = true;
                    plan.reason    = pace::slice_reason::small;
                    b1             = r.n_back;
                } else if (!writers_on) {
                    // Unpaced / idle writers: advance up to 6 blocks per unit so a newly arriving writer
                    // preempts quickly via link.ready(ctrl_op) without stalling behind all 18 blocks.
                    plan.blocks = std::min<int32_t>(rem_blks, 6);
                    plan.reason = pace::slice_reason::idle;
                    b1          = r.b_cursor + plan.blocks;
                } else {
                    plan = back_pacer.plan_slice(t_step0, rem_blks, r.n_tokens, /*writers_active=*/true,
                                                 /*is_small_read=*/false, /*for_back=*/true, 0.0);
                    b1   = std::min<int32_t>(r.n_back, r.b_cursor + std::max<int32_t>(1, plan.blocks));
                    plan.blocks = b1 - r.b_cursor;
                }

                if (r.b_cursor == 0) {
                    ok = hooks.run_back_slice_begin(r.n_tokens, pf_buf[r.pbuf], r.fmt, rerr);
                }
                if (ok) {
                    ok = hooks.run_back_slice_blocks(r.slot, r.pos_start, r.n_tokens, r.b_cursor, b1, rerr);
                }
                const double ms  = now_ms() - t_step0;
                const int32_t ran = b1 - r.b_cursor;
                if (ok) {
                    back_pacer.observe_slice(r.n_tokens, ran, ms, /*for_back=*/true);
                    back_pacer.account_slice(r.back_units, plan, r.n_tokens, ms, writers_on);
                    r.b_cursor = b1;
                } else {
                    if (!hooks.host_only) {
                        std::fprintf(stderr, "mnfl follower: paced_back_chunk blocks failed: %s\n", rerr.c_str());
                    }
                    wire_reply rep{};
                    rep.status = -1;
                    if (!send_back_read_reply(r, rep)) { cleanup(); return false; }
                    back_reads.pop_front();
                    continue;
                }
                // For non-small reads, yield back to loop top so link.ready(ctrl_op) can preempt before finish unit!
                if (!r.run_whole) {
                    continue;
                }
            }

            // Finish unit (r.b_cursor == r.n_back, or small-read run_whole fallthrough).
            const double    t_fin0    = now_ms();
            const int32_t * pref_toks = (r.has_toks && !pf_toks[r.pbuf].empty()) ? pf_toks[r.pbuf].data() : nullptr;
            back_step_out   bout{};
            wire_reply      rep{};
            if (hooks.run_back_slice_finish(r.slot, r.pos_start, pref_toks, r.n_tokens,
                                            r.want_logits, r.samp, r.samp_pos, r.has_toks,
                                            r.next_chunk_first_tok, r.rewrite_prev_mtp_kv, bout, rerr)) {
                rep.status     = 0;
                rep.token      = (r.want_logits && r.samp.force >= 0) ? r.samp.force : bout.token;
                rep.best_logit = bout.best_logit;
                rep.nonfinite  = bout.nonfinite;
                if (hooks.run_post_prefill_mtp) {
                    hooks.run_post_prefill_mtp(r.ctrl_copy, r.samp, r.has_toks, rep, rerr);
                }
                if (rep.status == 0 && r.save_ckpt != 0 && hooks.save_checkpoint_local) {
                    const bool is_anchor = (r.save_ckpt == 2);
                    if (!hooks.save_checkpoint_local(r.slot, r.pos_start + r.n_tokens, is_anchor, rerr)) {
                        if (!hooks.host_only) {
                            std::fprintf(stderr, "mnfl follower: coupled save_checkpoint_local failed: %s\n", rerr.c_str());
                        }
                        rep.status = -1;
                    }
                }
            } else {
                if (!hooks.host_only) {
                    std::fprintf(stderr, "mnfl follower: paced_back_chunk finish failed: %s\n", rerr.c_str());
                }
                rep.status = -1;
            }
            const double fin_ms = now_ms() - t_fin0;
            pace::slice_plan fplan{};
            fplan.blocks = 1;
            fplan.reason = r.run_whole ? pace::slice_reason::small
                                       : (writers_on ? pace::slice_reason::minimum : pace::slice_reason::idle);
            back_pacer.account_slice(r.back_units, fplan, r.n_tokens, fin_ms, writers_on);

            if (!send_back_read_reply(r, rep)) { cleanup(); return false; }
            back_reads.pop_front();
            continue;
        }

        // Command arrival (either immediately ready or blocking wait when back_reads is empty).
        if (!link.wait(ctrl_op, err)) {
            ctrl_op = -1;
            if (link.lost()) {
                if (!hooks.host_only) {
                    std::fprintf(stderr, "mnfl follower: peer closed (%s)\n", link.lost_why().c_str());
                }
                cleanup();
                return true;
            }
            cleanup();
            return false;
        }
        ctrl_op = -1;
        const uint32_t cmd_seq = seq;
        ++seq;

        const auto op = static_cast<pp_op>(ctrl.op);
        if (op == pp_op::shutdown) {
            if (!hooks.host_only) {
                std::fprintf(stderr, "mnfl follower: shutdown received\n");
            }
            cleanup();
            return true;
        }

        if (op == pp_op::reset_slot) {
            discard_slot_reads(ctrl.slot);
            wire_reply  rep{};
            std::string rerr;
            rep.status = hooks.reset_slot(ctrl.slot, rerr) ? 0 : -1;
            const uint64_t t_ack = fn::xchg::link::make_tag(fn::xchg::link::kind::ack, 0, cmd_seq, 0, 0);
            const int32_t  s_op  = link.send(t_ack, &rep, sizeof(rep), err);
            if (s_op < 0 || !link.wait(s_op, err)) { cleanup(); return false; }
        } else if (op == pp_op::truncate_slot) {
            discard_slot_reads(ctrl.slot);
            wire_reply  rep{};
            std::string rerr;
            bool        need_reset = false;
            rep.status = hooks.truncate_slot(ctrl.slot, ctrl.pos_start, need_reset, rerr) ? 0 : -1;
            const uint64_t t_ack = fn::xchg::link::make_tag(fn::xchg::link::kind::ack, 0, cmd_seq, 0, 0);
            const int32_t  s_op  = link.send(t_ack, &rep, sizeof(rep), err);
            if (s_op < 0 || !link.wait(s_op, err)) { cleanup(); return false; }
        } else if (op == pp_op::save_checkpoint) {
            wire_reply  rep{};
            std::string rerr;
            const bool  is_anchor = (ctrl.save_ckpt == 2) || is_checkpoint_anchor_pos(ctrl.pos_start);
            rep.status = hooks.save_checkpoint_local(ctrl.slot, ctrl.pos_start, is_anchor, rerr) ? 0 : -1;
            if (rep.status != 0 && !hooks.host_only) {
                std::fprintf(stderr, "mnfl follower: save_checkpoint failed: %s\n", rerr.c_str());
            }
            const uint64_t t_ack = fn::xchg::link::make_tag(fn::xchg::link::kind::ack, 0, cmd_seq, 0, 0);
            const int32_t  s_op  = link.send(t_ack, &rep, sizeof(rep), err);
            if (s_op < 0 || !link.wait(s_op, err)) { cleanup(); return false; }
        } else if (op == pp_op::restore_checkpoint) {
            discard_slot_reads(ctrl.slot);
            wire_reply  rep{};
            std::string rerr;
            rep.status = hooks.restore_checkpoint(ctrl.slot, ctrl.pos_start, rerr) ? 0 : -1;
            if (rep.status != 0 && !hooks.host_only) {
                std::fprintf(stderr, "mnfl follower: restore_checkpoint failed: %s\n", rerr.c_str());
            }
            const uint64_t t_ack = fn::xchg::link::make_tag(fn::xchg::link::kind::ack, 0, cmd_seq, 0, 0);
            const int32_t  s_op  = link.send(t_ack, &rep, sizeof(rep), err);
            if (s_op < 0 || !link.wait(s_op, err)) { cleanup(); return false; }
        } else if (op == pp_op::set_writer_pause) {
            wire_reply rep{};
            rep.status = back_pacer.set_pause_ms(ctrl.writer_pause_ms) ? 0 : -1;
            const uint64_t t_ack = fn::xchg::link::make_tag(fn::xchg::link::kind::ack, 0, cmd_seq, 0, 0);
            const int32_t  s_op  = link.send(t_ack, &rep, sizeof(rep), err);
            if (s_op < 0 || !link.wait(s_op, err)) { cleanup(); return false; }
        } else if (op == pp_op::paced_back_chunk) {
            const int32_t      pbuf      = ctrl.buf_id & 1;
            const boundary_fmt fmt       = static_cast<boundary_fmt>(ctrl.bnd_fmt);
            const size_t       bbytes    = boundary_payload_bytes(ctrl.n_tokens, fmt);
            const bool         has_toks  = (ctrl.mtp_prefill_cache != 0 && ctrl.n_tokens > 0);
            const size_t       tok_bytes = has_toks ? (static_cast<size_t>(ctrl.n_tokens) * sizeof(int32_t)) : 0;
            const uint64_t     t_prm     = fn::xchg::link::make_tag(fn::xchg::link::kind::prompt, 0, cmd_seq, 0,
                                                                    static_cast<uint8_t>(pbuf));
            const int32_t      b_op      = link.recv(t_prm, pf_buf[pbuf], bbytes + tok_bytes, err);
            if (b_op < 0 || !link.wait(b_op, err)) { cleanup(); return false; }

            if (has_toks) {
                const int32_t * tp = reinterpret_cast<const int32_t *>(static_cast<const uint8_t *>(pf_buf[pbuf]) + bbytes);
                pf_toks[pbuf].assign(tp, tp + ctrl.n_tokens);
            } else {
                pf_toks[pbuf].clear();
            }

            if (ctrl.writer_pause_ms >= 10 && ctrl.writer_pause_ms <= 1000) {
                back_pacer.set_pause_ms(ctrl.writer_pause_ms);
            }
            for (int32_t g = 0; g < pace::max_groups; ++g) {
                const bool on = (ctrl.paced != 0) && ((ctrl.active_writer_mask & (1u << g)) != 0);
                back_pacer.set_group_active(g, on);
            }

            queued_back_read qr{};
            qr.seq_id               = cmd_seq;
            qr.pbuf                 = pbuf;
            qr.slot                 = ctrl.slot;
            qr.pos_start            = ctrl.pos_start;
            qr.n_tokens             = ctrl.n_tokens;
            qr.fmt                  = fmt;
            qr.want_logits          = (ctrl.want_logits != 0);
            qr.paced                = (ctrl.paced != 0);
            qr.run_whole            = (ctrl.run_whole != 0);
            qr.save_ckpt            = ctrl.save_ckpt;
            qr.has_toks             = has_toks;
            qr.rewrite_prev_mtp_kv  = (ctrl.rewrite_prev_mtp_kv != 0);
            qr.next_chunk_first_tok = ctrl.next_chunk_first_tok;
            qr.next_draft_depth     = ctrl.next_draft_depth;
            qr.samp                 = read_ctrl_sample(ctrl, 0);
            qr.samp_pos             = ctrl.samp_pos[0];
            qr.b_cursor             = 0;
            qr.n_back               = hooks.n_back_blk;
            qr.ctrl_copy            = ctrl;
            qr.back_units.pause_ms  = back_pacer.pause_ms;
            back_reads.push_back(std::move(qr));
        } else if (op == pp_op::forward) {
            const int32_t      bid       = ctrl.buf_id & 1;
            const boundary_fmt fmt       = static_cast<boundary_fmt>(ctrl.bnd_fmt);
            const size_t       bbytes    = boundary_payload_bytes(ctrl.n_tokens, fmt);
            const bool         has_toks  = (ctrl.mtp_prefill_cache != 0 && ctrl.n_tokens > 0);
            const size_t       tok_bytes = has_toks ? (static_cast<size_t>(ctrl.n_tokens) * sizeof(int32_t)) : 0;
            const uint64_t     t_bnd     = fn::xchg::link::make_tag(fn::xchg::link::kind::prompt, 0, cmd_seq, 0,
                                                                    static_cast<uint8_t>(bid));
            const uint64_t     t_step    = fn::xchg::link::make_tag(fn::xchg::link::kind::step, 0, cmd_seq, 0,
                                                                    static_cast<uint8_t>(bid));
            const int32_t      b_op      = link.recv(t_bnd, pf_buf[bid], bbytes + tok_bytes, err);
            if (b_op < 0 || !link.wait(b_op, err)) { cleanup(); return false; }

            const int32_t * pref_toks = has_toks
                                            ? reinterpret_cast<const int32_t *>(static_cast<const uint8_t *>(pf_buf[bid]) + bbytes)
                                            : nullptr;
            const sample_params sp = read_ctrl_sample(ctrl, 0);
            back_step_out       bout{};
            wire_reply          rep{};
            std::string         rerr;
            if (hooks.run_back(ctrl.slot, ctrl.pos_start, ctrl.n_tokens, pf_buf[bid], fmt,
                               ctrl.want_logits != 0, sp, ctrl.samp_pos[0], bout, rerr,
                               pref_toks, has_toks, ctrl.next_chunk_first_tok, ctrl.rewrite_prev_mtp_kv != 0)) {
                rep.status     = 0;
                rep.token      = (ctrl.want_logits != 0 && sp.force >= 0) ? sp.force : bout.token;
                rep.best_logit = bout.best_logit;
                rep.nonfinite  = bout.nonfinite;
                if (hooks.run_post_prefill_mtp) {
                    hooks.run_post_prefill_mtp(ctrl, sp, has_toks, rep, rerr);
                }
            } else {
                if (!hooks.host_only) {
                    std::fprintf(stderr, "mnfl follower: run_back failed: %s\n", rerr.c_str());
                }
                rep.status = -1;
            }
            const int32_t s_op = link.send(t_step, &rep, sizeof(rep), err);
            if (s_op < 0 || !link.wait(s_op, err)) { cleanup(); return false; }
        } else if (op == pp_op::back_slice_begin_blocks) {
            const boundary_fmt fmt    = static_cast<boundary_fmt>(ctrl.bnd_fmt);
            const size_t       bbytes = boundary_payload_bytes(ctrl.n_tokens, fmt);
            const uint64_t     t_bnd  = fn::xchg::link::make_tag(fn::xchg::link::kind::prompt, 0, cmd_seq, 0, 0);
            const uint64_t     t_ack  = fn::xchg::link::make_tag(fn::xchg::link::kind::ack, 0, cmd_seq, 0, 0);
            const int32_t      b_op   = link.recv(t_bnd, pf_buf[0], bbytes, err);
            if (b_op < 0 || !link.wait(b_op, err)) { cleanup(); return false; }
            wire_reply  rep{};
            std::string rerr;
            if (hooks.run_back_slice_begin(ctrl.n_tokens, pf_buf[0], fmt, rerr) &&
                hooks.run_back_slice_blocks(ctrl.slot, ctrl.pos_start, ctrl.n_tokens,
                                            ctrl.blk_begin, ctrl.blk_end, rerr)) {
                rep.status = 0;
            } else {
                if (!hooks.host_only) {
                    std::fprintf(stderr, "mnfl follower: back_slice_begin_blocks failed: %s\n", rerr.c_str());
                }
                rep.status = -1;
            }
            const int32_t s_op = link.send(t_ack, &rep, sizeof(rep), err);
            if (s_op < 0 || !link.wait(s_op, err)) { cleanup(); return false; }
        } else if (op == pp_op::back_slice_blocks) {
            const uint64_t t_ack = fn::xchg::link::make_tag(fn::xchg::link::kind::ack, 0, cmd_seq, 0, 0);
            wire_reply     rep{};
            std::string    rerr;
            if (hooks.run_back_slice_blocks(ctrl.slot, ctrl.pos_start, ctrl.n_tokens,
                                            ctrl.blk_begin, ctrl.blk_end, rerr)) {
                rep.status = 0;
            } else {
                if (!hooks.host_only) {
                    std::fprintf(stderr, "mnfl follower: back_slice_blocks failed: %s\n", rerr.c_str());
                }
                rep.status = -1;
            }
            const int32_t s_op = link.send(t_ack, &rep, sizeof(rep), err);
            if (s_op < 0 || !link.wait(s_op, err)) { cleanup(); return false; }
        } else if (op == pp_op::back_slice_finish) {
            const bool     has_toks  = (ctrl.mtp_prefill_cache != 0 && ctrl.n_tokens > 0);
            const size_t   tok_bytes = has_toks ? (static_cast<size_t>(ctrl.n_tokens) * sizeof(int32_t)) : 0;
            const uint64_t t_bnd     = fn::xchg::link::make_tag(fn::xchg::link::kind::prompt, 0, cmd_seq, 0, 0);
            const uint64_t t_step    = fn::xchg::link::make_tag(fn::xchg::link::kind::step, 0, cmd_seq, 0, 0);
            if (has_toks) {
                const int32_t b_op = link.recv(t_bnd, pf_buf[0], tok_bytes, err);
                if (b_op < 0 || !link.wait(b_op, err)) { cleanup(); return false; }
            }
            const int32_t * pref_toks = has_toks ? reinterpret_cast<const int32_t *>(pf_buf[0]) : nullptr;
            const sample_params sp    = read_ctrl_sample(ctrl, 0);
            back_step_out       bout{};
            wire_reply          rep{};
            std::string         rerr;
            if (hooks.run_back_slice_finish(ctrl.slot, ctrl.pos_start, pref_toks, ctrl.n_tokens,
                                            ctrl.want_logits != 0, sp, ctrl.samp_pos[0], has_toks,
                                            ctrl.next_chunk_first_tok, ctrl.rewrite_prev_mtp_kv != 0, bout, rerr)) {
                rep.status     = 0;
                rep.token      = (ctrl.want_logits != 0 && sp.force >= 0) ? sp.force : bout.token;
                rep.best_logit = bout.best_logit;
                rep.nonfinite  = bout.nonfinite;
                if (hooks.run_post_prefill_mtp) {
                    hooks.run_post_prefill_mtp(ctrl, sp, has_toks, rep, rerr);
                }
            } else {
                if (!hooks.host_only) {
                    std::fprintf(stderr, "mnfl follower: back_slice_finish failed: %s\n", rerr.c_str());
                }
                rep.status = -1;
            }
            const int32_t s_op = link.send(t_step, &rep, sizeof(rep), err);
            if (s_op < 0 || !link.wait(s_op, err)) { cleanup(); return false; }
        } else if (op == pp_op::forward_batch) {
            const int32_t      bid    = ctrl.buf_id & 1;
            const int32_t      M      = ctrl.n_tokens;
            const boundary_fmt fmt    = static_cast<boundary_fmt>(ctrl.bnd_fmt);
            const size_t       bbytes = boundary_payload_bytes(M, fmt);
            const uint64_t     t_bnd  = fn::xchg::link::make_tag(fn::xchg::link::kind::boundary, 0, cmd_seq, 0,
                                                                 static_cast<uint8_t>(bid));
            const uint64_t     t_step = fn::xchg::link::make_tag(fn::xchg::link::kind::step, 0, cmd_seq, 0,
                                                                 static_cast<uint8_t>(bid));
            const int32_t      b_op   = link.recv(t_bnd, dec_buf[bid], bbytes, err);
            if (b_op < 0 || !link.wait(b_op, err)) { cleanup(); return false; }

            sample_params samps[max_slots];
            for (int32_t m = 0; m < M && m < max_slots; ++m) {
                samps[m] = read_ctrl_sample(ctrl, m);
            }
            back_step_out    bouts[max_slots];
            wire_batch_reply brep{};
            brep.n = M;
            std::string rerr;
            const double t_gpu0 = now_ms();
            if (hooks.run_back_batch(ctrl.slots, ctrl.pos_starts, M, dec_buf[bid], fmt,
                                     samps, ctrl.samp_pos, bouts, rerr)) {
                brep.status = 0;
                for (int32_t m = 0; m < M; ++m) {
                    brep.r[m].status     = 0;
                    brep.r[m].token      = bouts[m].token;
                    brep.r[m].best_logit = bouts[m].best_logit;
                    brep.r[m].nonfinite  = bouts[m].nonfinite;
                }
            } else {
                if (!hooks.host_only) {
                    std::fprintf(stderr, "mnfl follower: run_back_batch failed: %s\n", rerr.c_str());
                }
                brep.status = -1;
            }
            const double t_gpu1 = now_ms();
            brep.gpu_ms = static_cast<float>(std::max(0.0, t_gpu1 - t_gpu0));
            fnfl_read_units * active_bu = back_reads.empty() ? nullptr : &back_reads.front().back_units;
            back_pacer.on_writer_complete(ctrl.group_id & 1, t_gpu1, -1.0, t_gpu1 - t_gpu0, active_bu);

            const int32_t s_op = link.send(t_step, &brep, sizeof(brep), err);
            if (s_op < 0 || !link.wait(s_op, err)) { cleanup(); return false; }
        } else if (op == pp_op::forward_verify) {
            const int32_t  bid    = ctrl.buf_id & 1;
            const int32_t  M      = ctrl.slot;
            const int32_t  W      = static_cast<int32_t>(ctrl.verify_W);
            const int32_t  T_tot  = M * W;
            const size_t   bbytes = boundary_payload_bytes(T_tot, boundary_fmt::f32);
            const uint64_t t_bnd  = fn::xchg::link::make_tag(fn::xchg::link::kind::boundary, 0, cmd_seq, 0,
                                                             static_cast<uint8_t>(bid));
            const uint64_t t_step = fn::xchg::link::make_tag(fn::xchg::link::kind::step, 0, cmd_seq, 0,
                                                             static_cast<uint8_t>(bid));
            const int32_t  b_op   = link.recv(t_bnd, dec_buf[bid], bbytes, err);
            if (b_op < 0 || !link.wait(b_op, err)) { cleanup(); return false; }

            wire_verify_reply vrep{};
            vrep.n      = M;
            vrep.status = 0;
            std::string  rerr;
            const double t_gpu0 = now_ms();
            if (!hooks.run_verify_full(ctrl, dec_buf[bid], vrep, rerr)) {
                if (!hooks.host_only) {
                    std::fprintf(stderr, "mnfl follower: forward_verify failed: %s\n", rerr.c_str());
                }
                vrep.status = -1;
            }
            const double t_gpu1 = now_ms();
            vrep.gpu_ms = static_cast<float>(std::max(0.0, t_gpu1 - t_gpu0));
            fnfl_read_units * active_bu = back_reads.empty() ? nullptr : &back_reads.front().back_units;
            back_pacer.on_writer_complete(ctrl.group_id & 1, t_gpu1, -1.0, t_gpu1 - t_gpu0, active_bu);

            const int32_t s_op = link.send(t_step, &vrep, sizeof(vrep), err);
            if (s_op < 0 || !link.wait(s_op, err)) { cleanup(); return false; }
        } else {
            if (!hooks.host_only) {
                std::fprintf(stderr, "mnfl follower: unknown pp_op=%u at seq=%u; aborting loop\n", ctrl.op, cmd_seq);
            }
            err = "pp_follower_serve: unknown pp_op " + std::to_string(ctrl.op);
            cleanup();
            return false;
        }
    }
}

bool pp_follower_serve(stage_runner & back, const std::string & listen_addr, uint16_t port, std::string & err) {
    const auto &        cfg = back.config();
    back_slot_mtp_state back_mtp[max_slots]{};

    pp_follower_hooks hooks{};
    hooks.pp_split   = cfg.pp_split;
    hooks.n_slots    = cfg.n_slots;
    hooks.ctx_slot   = cfg.ctx_slot;
    hooks.max_chunk  = cfg.max_chunk;
    hooks.fp8_kv     = cfg.fp8_kv;
    hooks.use_graphs = cfg.use_graphs;
    hooks.n_back_blk = back.local_block_count();
    hooks.host_only  = false;

    hooks.reset_slot = [&](int32_t slot, std::string & rerr) -> bool {
        if (slot >= 0 && slot < max_slots) back_mtp[slot].clear();
        return back.reset_slot(slot, rerr);
    };
    hooks.truncate_slot = [&](int32_t slot, int32_t n_keep, bool & need_reset, std::string & rerr) -> bool {
        need_reset = back.pool_mut().book.truncate(slot, n_keep);
        if (slot >= 0 && slot < max_slots) {
            if (need_reset) back_mtp[slot].clear();
            else back_mtp[slot].n_draft = 0;
        }
        return !need_reset || back.reset_slot(slot, rerr);
    };
    hooks.save_checkpoint_local = [&](int32_t slot, int32_t pos, bool is_anchor, std::string & rerr) -> bool {
        return back.save_checkpoint_local(slot, pos, is_anchor, rerr, nullptr);
    };
    hooks.restore_checkpoint = [&](int32_t slot, int32_t pos, std::string & rerr) -> bool {
        if (slot >= 0 && slot < max_slots) back_mtp[slot].clear();
        return back.restore_checkpoint(slot, pos, rerr);
    };
    hooks.run_back = [&](int32_t slot, int32_t pos_start, int32_t T, const void * bnd, boundary_fmt fmt,
                         bool want_logits, const sample_params & sp, int64_t samp_pos, back_step_out & bout,
                         std::string & rerr, const int32_t * pref_toks, bool has_toks,
                         int32_t next_chunk_first_tok, bool rewrite_prev_mtp_kv) -> bool {
        if (pos_start == 0 && slot >= 0 && slot < max_slots) back_mtp[slot].clear();
        return back.run_back(slot, pos_start, T, bnd, fmt, want_logits, sp, samp_pos, bout, rerr,
                             pref_toks, has_toks, next_chunk_first_tok, rewrite_prev_mtp_kv);
    };
    hooks.run_back_slice_begin = [&](int32_t T, const void * bnd, boundary_fmt fmt, std::string & rerr) -> bool {
        return back.run_back_slice_begin(T, bnd, fmt, rerr);
    };
    hooks.run_back_slice_blocks = [&](int32_t slot, int32_t pos_start, int32_t T,
                                      int32_t b0, int32_t b1, std::string & rerr) -> bool {
        if (b0 == 0 && pos_start == 0 && slot >= 0 && slot < max_slots) back_mtp[slot].clear();
        return back.run_back_slice_blocks(slot, pos_start, T, b0, b1, rerr);
    };
    hooks.run_back_slice_finish = [&](int32_t slot, int32_t pos_start, const int32_t * pref_toks, int32_t T,
                                      bool want_logits, const sample_params & sp, int64_t samp_pos, bool has_toks,
                                      int32_t next_chunk_first_tok, bool rewrite_prev_mtp_kv,
                                      back_step_out & bout, std::string & rerr) -> bool {
        return back.run_back_slice_finish(slot, pos_start, pref_toks, T, want_logits, sp, samp_pos, has_toks,
                                          next_chunk_first_tok, rewrite_prev_mtp_kv, bout, rerr);
    };
    hooks.run_back_batch = [&](const int32_t * slots, const int32_t * pos_starts, int32_t M, const void * bnd,
                               boundary_fmt fmt, const sample_params * samps, const int64_t * samp_pos,
                               back_step_out * bouts, std::string & rerr) -> bool {
        return back.run_back_batch(slots, pos_starts, M, bnd, fmt, samps, samp_pos, bouts, rerr);
    };
    hooks.run_post_prefill_mtp = [&](const wire_ctrl & ctrl, const sample_params & sp, bool has_toks,
                                     wire_reply & rep, std::string & rerr) -> bool {
        if (ctrl.want_logits != 0 && has_toks && ctrl.slot >= 0 && ctrl.slot < max_slots) {
            const int32_t pos_end = ctrl.pos_start + ctrl.n_tokens;
            auto &        bm      = back_mtp[ctrl.slot];
            if (ctrl.next_draft_depth > 0 && pos_end >= 1) {
                const int32_t d    = std::min<int32_t>(3, ctrl.next_draft_depth);
                const int32_t tok0 = rep.token;
                sample_params dsp  = sp;
                dsp.force          = -1;
                if (back.run_standalone_mtp_draft(ctrl.slot, pos_end - 1, &tok0, /*W_mtp=*/1, d,
                                                  dsp, static_cast<int64_t>(pos_end + 1),
                                                  rep.draft_toks, bm.draft_dists, rerr)) {
                    rep.n_draft           = d;
                    bm.n_draft            = d;
                    bm.pending_kv_catchup = false;
                    bm.catchup_n          = 0;
                } else {
                    std::fprintf(stderr, "mnfl follower: eager prefill mtp_draft failed: %s\n", rerr.c_str());
                    rep.status = -1;
                    return false;
                }
            } else if (pos_end >= 1) {
                rep.n_draft           = 0;
                bm.n_draft            = 0;
                bm.pending_kv_catchup = true;
                bm.catchup_pos_start  = pos_end - 1;
                bm.catchup_n          = 0;
            }
        }
        return true;
    };
    hooks.run_verify_full = [&](const wire_ctrl & ctrl, const void * bnd, wire_verify_reply & vrep,
                                std::string & rerr) -> bool {
        const int32_t M         = ctrl.slot;
        const int32_t W         = static_cast<int32_t>(ctrl.verify_W);
        const int32_t T_tot     = M * W;
        const int32_t cur_depth = W - 1;
        auto is_eog = [&](int32_t tok) -> bool {
            for (uint8_t i = 0; i < ctrl.n_eog && i < 8; ++i) {
                if (ctrl.eog_ids[i] == tok) return true;
            }
            return false;
        };

        sample_params samps[4];
        for (int32_t u = 0; u < M && u < 4; ++u) {
            samps[u] = read_ctrl_sample(ctrl, u);
        }

        if (M < 1 || M > 4 || W < 1 || W > 4 || T_tot > 8) {
            rerr = "forward_verify: invalid M/W";
            return false;
        }
        // 1. Flush any deferred MTP KV catch-up BEFORE run_back_verify overwrites d_mtp_h[s, 0].
        if (ctrl.mtp_depth_cap > 0) {
            for (int32_t u = 0; u < M; ++u) {
                const int32_t s  = ctrl.slots[u];
                auto &        bm = back_mtp[s];
                if (bm.pending_kv_catchup) {
                    int32_t feed[4] = {};
                    for (int32_t j = 0; j < bm.catchup_n && j < 3; ++j) {
                        feed[j] = bm.catchup_toks[j];
                    }
                    feed[bm.catchup_n] = ctrl.verify_toks[u][0];
                    const int32_t W_c  = bm.catchup_n + 1;
                    if (!back.run_standalone_mtp_kv_catchup(s, bm.catchup_pos_start, feed, W_c, rerr,
                                                            /*shift_anchor_to_0=*/false)) {
                        return false;
                    }
                    bm.pending_kv_catchup = false;
                    bm.catchup_n          = 0;
                }
            }
        }

        // 2. Graphed Back target verify.
        back_step_out bouts[8];
        if (!back.run_back_verify(M, W, ctrl.slots, ctrl.pos_starts,
                                  ctrl.read_gdp_slot, ctrl.write_gdp_slots,
                                  bnd, samps, /*save_mtp_h=*/(ctrl.mtp_depth_cap > 0),
                                  bouts, rerr)) {
            return false;
        }

        // 3. Rejection sampling / token pick + Back active_gdp_slot commit + gather eager draft cohort.
        int32_t draft_users[4] = {};
        int32_t U_d            = 0;
        for (int32_t u = 0; u < M; ++u) {
            const int32_t s     = ctrl.slots[u];
            auto &        bm    = back_mtp[s];
            auto &        out_u = vrep.r[u];
            out_u.status        = 0;
            out_u.best_logit    = bouts[u * W].best_logit;
            out_u.nonfinite     = 0;
            for (int32_t t = 0; t < W; ++t) {
                out_u.nonfinite += bouts[u * W + t].nonfinite;
            }

            int32_t n_acc          = 0;
            int32_t next_tok       = -1;
            bool    hit_end        = false;
            int32_t commit_gdp_idx = 0;

            if (cur_depth == 0) {
                next_tok = (samps[u].force >= 0)
                               ? samps[u].force
                               : sample_pick(bouts[u * W].cands0, bouts[u * W].cands1,
                                             samps[u], ctrl.samp_pos[u]);
                n_acc          = 0;
                commit_gdp_idx = 0;
                if ((ctrl.stop_on_eos[u] && is_eog(next_tok)) || (1 >= ctrl.rem_gen[u])) {
                    hit_end = true;
                }
            } else {
                sample_cands ta[4], tb[4];
                for (int32_t t = 0; t < W; ++t) {
                    ta[t] = bouts[u * W + t].cands0;
                    tb[t] = bouts[u * W + t].cands1;
                }
                n_acc = sample_accept(ta, tb, ctrl.verify_toks[u] + 1, bm.draft_dists, cur_depth,
                                      samps[u], ctrl.samp_pos[u], next_tok);
                for (int32_t j = 0; j < n_acc; ++j) {
                    const int32_t dtok = ctrl.verify_toks[u][1 + j];
                    if ((ctrl.stop_on_eos[u] && is_eog(dtok)) || (j + 1 >= ctrl.rem_gen[u])) {
                        n_acc          = j + 1;
                        hit_end        = true;
                        next_tok       = -1;
                        commit_gdp_idx = j;
                        break;
                    }
                }
                if (!hit_end) {
                    commit_gdp_idx = n_acc;
                    if ((ctrl.stop_on_eos[u] && is_eog(next_tok)) || (n_acc + 1 >= ctrl.rem_gen[u])) {
                        hit_end = true;
                    }
                }
            }

            back.pool_mut().book.slots[static_cast<size_t>(s)].active_gdp_slot =
                ctrl.write_gdp_slots[u][commit_gdp_idx];

            out_u.n_acc    = n_acc;
            out_u.hit_end  = hit_end ? 1 : 0;
            out_u.next_tok = next_tok;

            if (!hit_end && ctrl.mtp_depth_cap > 0) {
                if (ctrl.next_draft_max[u] > 0) {
                    draft_users[U_d++] = u;
                } else {
                    bm.n_draft            = 0;
                    bm.pending_kv_catchup = true;
                    bm.catchup_pos_start  = ctrl.pos_starts[u];
                    bm.catchup_n          = n_acc;
                    for (int32_t j = 0; j < n_acc && j < 3; ++j) {
                        bm.catchup_toks[j] = ctrl.verify_toks[u][1 + j];
                    }
                }
            } else {
                bm.clear();
            }
        }

        // 4. Immediate eager-on-Back graphed MTP draft for round k+1.
        if (U_d == 1) {
            const int32_t u      = draft_users[0];
            const int32_t s      = ctrl.slots[u];
            const int32_t n_acc  = vrep.r[u].n_acc;
            const int32_t d_next = std::min<int32_t>(ctrl.next_draft_max[u],
                                                     std::min<int32_t>(ctrl.mtp_depth_cap, 3));
            int32_t feed[4]      = {};
            for (int32_t j = 0; j < n_acc; ++j) feed[j] = ctrl.verify_toks[u][1 + j];
            feed[n_acc]               = vrep.r[u].next_tok;
            const int32_t W_mtp       = 1 + n_acc;
            const int64_t first_d_pos = static_cast<int64_t>(ctrl.pos_starts[u] + 2 + n_acc);
            sample_params dsp         = samps[u];
            dsp.force                 = -1;
            if (!back.run_standalone_mtp_draft(s, ctrl.pos_starts[u], feed, W_mtp, d_next,
                                               dsp, first_d_pos,
                                               vrep.r[u].next_draft_toks, back_mtp[s].draft_dists, rerr)) {
                return false;
            }
            vrep.r[u].next_n_draft         = d_next;
            back_mtp[s].n_draft            = d_next;
            back_mtp[s].pending_kv_catchup = false;
            back_mtp[s].catchup_n          = 0;
        } else if (U_d >= 2) {
            int32_t d_next = std::min<int32_t>(ctrl.mtp_depth_cap, (U_d <= 2) ? 3 : 1);
            int32_t d_slots[4]       = {};
            int32_t d_pos[4]         = {};
            int32_t d_feed[4][4]     = {};
            int32_t d_W_mtp[4]       = {};
            sample_params d_samps[4]{};
            int64_t d_spos[4]        = {};
            int32_t d_toks[4][3]     = {};
            sample_dist d_dists[4][3]{};
            for (int32_t i = 0; i < U_d; ++i) {
                const int32_t u     = draft_users[i];
                const int32_t n_acc = vrep.r[u].n_acc;
                d_next              = std::min<int32_t>(d_next, ctrl.next_draft_max[u]);
                d_slots[i]          = ctrl.slots[u];
                d_pos[i]            = ctrl.pos_starts[u];
                d_W_mtp[i]          = 1 + n_acc;
                for (int32_t j = 0; j < n_acc; ++j) d_feed[i][j] = ctrl.verify_toks[u][1 + j];
                d_feed[i][n_acc] = vrep.r[u].next_tok;
                d_samps[i]       = samps[u];
                d_samps[i].force = -1;
                d_spos[i]        = static_cast<int64_t>(ctrl.pos_starts[u] + 2 + n_acc);
            }
            if (d_next >= 1) {
                if (!back.run_standalone_mtp_draft_jointN(U_d, d_slots, d_pos, d_feed, d_W_mtp,
                                                          d_next, d_samps, d_spos, d_toks, d_dists, rerr)) {
                    return false;
                }
                for (int32_t i = 0; i < U_d; ++i) {
                    const int32_t u = draft_users[i];
                    const int32_t s = ctrl.slots[u];
                    vrep.r[u].next_n_draft         = d_next;
                    back_mtp[s].n_draft            = d_next;
                    back_mtp[s].pending_kv_catchup = false;
                    back_mtp[s].catchup_n          = 0;
                    for (int32_t j = 0; j < d_next; ++j) {
                        vrep.r[u].next_draft_toks[j] = d_toks[i][j];
                        back_mtp[s].draft_dists[j]   = d_dists[i][j];
                    }
                }
            }
        }
        return true;
    };

    return pp_follower_serve_with_hooks(hooks, listen_addr, port, err);
}

} // namespace fn::mnfl::runtime
