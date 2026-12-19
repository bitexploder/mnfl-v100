// MNFL M2D Engine Glue implementing fn/fnfl.h over 40-block PP2 x TP2 runtime.
// Supports real 2-group PP2 pipeline overlap (fnfl_step_pipe), multi-slot M=1..4 batched execution,
// and double-buffered chunked prefill (fnfl_prefill).
// Pure C++17 (ZERO <cuda_*.h> includes).

#include "fn/fnfl.h"
#include "fn/mnfl/config.h"
#include "fn/mnfl/kernels/sample.h"
#include "fn/mnfl/loader/manifest.h"
#include "fn/mnfl/runtime/pace.h"
#include "fn/mnfl/runtime/pipe.h"
#include "fn/mnfl/runtime/pp_link.h"
#include "fn/mnfl/runtime/stage_runner.h"
#include "fn/mnfl/runtime/state_pool.h"
#include "fn/mnfl/runtime/think_budget.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <string>
#include <unordered_set>
#include <vector>

using namespace fn::mnfl;
using namespace fn::mnfl::runtime;

namespace {

struct slot_read_job {
    bool                 live            = false;
    bool                 cancel          = false;
    bool                 failed          = false;
    bool                 in_chunk        = false;
    bool                 waiting_pbuf    = false; // Part 3: Front done for chunk, awaiting free pf_buf[pbuf]
    bool                 front_finished  = false; // Part 3: Front submitted last chunk, waiting Back poll
    bool                 chunk_run_whole = false; // Part 3: small-read whole-stage flag for Back
    std::vector<int32_t> tokens;
    int32_t              from            = 0;
    int32_t              cursor          = 0;     // Back-committed tokens (book.held == from + cursor)
    int32_t              front_cursor    = 0;     // Front-completed & submitted tokens
    int32_t              chunk_rows      = 0;
    int32_t              chunk_pos       = 0;
    bool                 chunk_is_last   = false;
    int32_t              chunk_next_tok  = -1;
    int32_t              blk_cursor      = 0;
    int32_t              blk_total       = 0;
    int32_t              chunks_done       = 0;
    int32_t              front_chunks_done = 0;
    int32_t              steps           = 0;
    int32_t              checkpoints     = 0;
    int64_t              groups_done     = 0;
    double               service_ms      = 0.0;
    double               longest_step_ms = 0.0;
    double               last_group_ms   = -1.0;
    fnfl_read_units      here_units{};
    fnfl_read_units      back_units{};
};

struct slot_runtime {
    sample_params    samp{};
    think::tracker   think;
    int32_t          max_tokens      = -1;
    int32_t          generated       = 0;
    int32_t          n_ctx_limit     = 0;
    bool             ignore_eos      = false;
    uint64_t         req_seq         = 0;
    bool             has_held_result = false;
    fnfl_step_result held_result{};
    slot_read_job    read{};
};

struct pipe_inflight {
    bool                 active    = false;
    double               submit_ms = 0.0;
    std::vector<int32_t> members;
    pp_verify_req        vreq{};
    pp_inflight_op       op{};
};

struct prefill_inflight {
    bool                 active            = false;
    uint64_t             submit_seq        = 0;
    int32_t              slot              = -1;
    int32_t              buf_id            = 0;
    int32_t              pos_start         = 0;
    int32_t              chunk_len         = 0;
    int32_t              total_target      = 0;
    bool                 is_last           = false;
    uint8_t              save_ckpt         = 0; // 0=none, 1=turn_end, 2=anchor (coupled Front+Back!)
    int32_t              force_tok         = -1;
    std::vector<int32_t> toks;
    pp_inflight_op       op{};
};

bool g_prompt_graphs = true;

} // namespace

struct fnfl_engine {
    checkpoint_manifest         manifest;
    stage_runner                          front;
    pp_leader                             leader;
    pipe::core                            pipe_sched;
    pace::state                           pacer;
    pipe_inflight                         inflight[2];
    prefill_inflight                      pf_inflight[2];
    uint64_t                              pf_submit_seq   = 1;
    int32_t                               next_pf_buf     = 0;
    std::vector<slot_runtime>             slots;
    std::unordered_set<int32_t>           eog_set;
    sample_params                         default_samp{};
    fnfl_dsfl_metrics                     metrics{};
    std::string                           last_error;
    std::chrono::steady_clock::time_point clock_origin    = std::chrono::steady_clock::now();
    bool                                  is_split        = true;
    int32_t                               mtp_depth       = 3; // Native Depth-3 MTP on standalone TP2 (MNFL_MTP=0..3)
    int32_t                               writer_pause_ms = 100;
    int32_t                               chunk_tokens    = 2048;
    int32_t                               paced_chunk     = 1024;
    int32_t                               lane0_owner     = -1;
    uint64_t                              next_req_id     = 1;

    double now_ms() const {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - clock_origin).count();
    }
    bool has_active_reader() const {
        for (int32_t b = 0; b < 2; ++b) {
            if (pf_inflight[b].active) return true;
        }
        for (const auto & sr : slots) {
            if (sr.read.live) return true;
        }
        return false;
    }
    uint8_t active_writer_mask() const {
        uint8_t mask = 0u;
        for (int32_t g = 0; g < 2; ++g) {
            if (pipe_sched.in_flight(g) || !pipe_sched.group(g).empty()) {
                mask |= static_cast<uint8_t>(1u << g);
            }
        }
        return mask;
    }
    fnfl_read_units * active_reader_units() {
        if (lane0_owner >= 0 && valid_slot(lane0_owner) && slots[static_cast<size_t>(lane0_owner)].read.live) {
            return &slots[static_cast<size_t>(lane0_owner)].read.here_units;
        }
        for (auto & sr : slots) {
            if (sr.read.live) return &sr.read.here_units;
        }
        return nullptr;
    }
    bool valid_slot(int32_t s) const { return s >= 0 && s < static_cast<int32_t>(slots.size()); }
    bool is_eog(int32_t tok) const { return eog_set.find(tok) != eog_set.end(); }
};

namespace {

fnfl_status set_err(fnfl_engine * e, const std::string & msg, fnfl_status st) {
    if (e) e->last_error = msg;
    return st;
}

std::string resolve_model_dir(const std::string & path) {
    if (path.empty()) return default_model_dir;
    std::error_code ec;
    if (std::filesystem::is_directory(path, ec)) return path;
    const auto parent = std::filesystem::path(path).parent_path();
    return parent.empty() ? std::string(default_model_dir) : parent.string();
}

// Compute safe eager-on-Back draft depth right after the final prefill chunk of `slot`.
int32_t compute_prefill_next_draft_depth(const fnfl_engine * e, int32_t slot, int32_t pos_end, int32_t force0) {
    const auto & book = e->front.pool().book;
    const auto & sm   = book.slots[static_cast<size_t>(slot)];
    const auto & sr   = e->slots[static_cast<size_t>(slot)];
    if (e->mtp_depth <= 0 || !sm.mtp_cache_valid || force0 >= 0 || pos_end < 1) {
        return 0;
    }
    const int32_t ctx_lim = (sr.n_ctx_limit > 0) ? std::min(sr.n_ctx_limit, book.ctx_per_slot) : book.ctx_per_slot;
    const int32_t rem_max = (sr.max_tokens >= 0) ? std::max<int32_t>(0, sr.max_tokens - 1) : 16;
    const int32_t rem_ctx = std::max<int32_t>(0, ctx_lim - (pos_end + 1));
    const int32_t rem_g   = std::min(rem_max, rem_ctx);
    if (rem_g <= 1) return 0;
    int32_t d = std::min({e->mtp_depth, rem_g - 1, 3});
    if (sr.think.active()) {
        if (sr.think.spent() + 1 >= sr.think.budget()) return 0;
        const int32_t rem_b = sr.think.budget() - (sr.think.spent() + 1) - 1;
        d = std::min(d, std::max<int32_t>(0, rem_b));
    }
    return d;
}

// Emit the prefill-sampled first token (Step 1) immediately (0 GPU work) to keep slot.prompt.tokens & unfed_token exact.
fnfl_step_result emit_initial_pending_token(fnfl_engine * e, int32_t slot) {
    auto & book = e->front.pool_mut().book;
    auto & sm   = book.slots[static_cast<size_t>(slot)];
    auto & sr   = e->slots[static_cast<size_t>(slot)];

    const int32_t    tok0 = sm.pending_token;
    const auto       acc0 = sr.think.accept(tok0);
    fnfl_step_result r{};
    r.tokens[0]      = tok0;
    r.n_tokens       = 1;
    r.think_add[0]   = acc0.add;
    r.think_extra[0] = acc0.extra;
    r.think_forced   = acc0.forced ? 1u : 0u;
    ++sr.generated;
    ++e->metrics.rounds;

    const int32_t ctx_lim = (sr.n_ctx_limit > 0) ? std::min(sr.n_ctx_limit, book.ctx_per_slot) : book.ctx_per_slot;
    const bool    hit_eog = (!sr.ignore_eos && e->is_eog(tok0));
    const bool    hit_max = (sr.max_tokens >= 0 && sr.generated >= sr.max_tokens);
    const bool    hit_ctx = (book.held(slot) + 1 >= ctx_lim);
    r.end                 = (hit_eog || hit_max || hit_ctx);
    sm.unfed_token        = tok0;
    sm.pending_token      = -1;
    return r;
}

// Build a pp_verify_req for M in 1..4 slots that all have sm.unfed_token >= 0 (atomic: does NOT mutate book or think!).
pp_verify_req build_split_verify_req(const fnfl_engine * e, const int32_t * live_slots, int32_t M,
                                     uint8_t group_id = 0) {
    pp_verify_req req{};
    req.M             = M;
    req.mtp_depth_cap = e->mtp_depth;
    req.group_id      = group_id & 1u;
    const auto & book = e->front.pool().book;
    const int32_t max_group_d = (M <= 2) ? 3 : 1;

    int32_t rem_gens[4] = {};
    int32_t forces[4]   = {-1, -1, -1, -1};
    int32_t cur_depth   = max_group_d;

    for (int32_t u = 0; u < M; ++u) {
        const int32_t s       = live_slots[u];
        const auto &  sm      = book.slots[static_cast<size_t>(s)];
        const auto &  sr      = e->slots[static_cast<size_t>(s)];
        const int32_t pos     = book.held(s);
        const int32_t ctx_lim = (sr.n_ctx_limit > 0) ? std::min(sr.n_ctx_limit, book.ctx_per_slot) : book.ctx_per_slot;
        const int32_t rem_max = (sr.max_tokens >= 0) ? std::max<int32_t>(1, sr.max_tokens - sr.generated) : 16;
        const int32_t rem_ctx = std::max<int32_t>(1, ctx_lim - (pos + 1));
        rem_gens[u]           = std::min(rem_max, rem_ctx);
        forces[u]             = sr.think.forced();
        const int32_t safe_d  = sr.think.safe_spec_depth(max_group_d);
        int32_t       du      = 0;
        if (forces[u] < 0 && sm.mtp_cache_valid && e->mtp_depth > 0 && rem_gens[u] > 1) {
            du = std::min({e->mtp_depth, sm.n_draft, rem_gens[u] - 1, safe_d, max_group_d});
        }
        cur_depth = std::min(cur_depth, du);
    }
    if (cur_depth == 2) {
        cur_depth = 1; // Keep W in {1, 2, 4} -> minimal zero-recapture CUDA Graph working set
    }
    const int32_t W = 1 + cur_depth;
    req.W           = W;

    uint8_t ne = 0;
    for (int32_t id : e->eog_set) {
        if (ne >= 8) break;
        req.eog_ids[ne++] = id;
    }
    req.n_eog = ne;

    for (int32_t u = 0; u < M; ++u) {
        const int32_t s   = live_slots[u];
        const auto &  sm  = book.slots[static_cast<size_t>(s)];
        const auto &  sr  = e->slots[static_cast<size_t>(s)];
        const int32_t pos = book.held(s);

        req.slots[u]            = s;
        req.pos_starts[u]       = pos;
        req.verify_toks[u][0]   = sm.unfed_token;
        for (int32_t j = 0; j < cur_depth; ++j) {
            req.verify_toks[u][1 + j] = sm.draft_toks[j];
        }
        req.read_gdp_slot[u] = sm.active_gdp_slot;
        for (int32_t t = 0; t < 4; ++t) {
            req.write_gdp_slots[u][t] = (req.read_gdp_slot[u] + 1 + t) & 3;
        }
        req.samps[u]        = sr.samp;
        req.samps[u].force  = forces[u];
        req.samp_pos[u]     = static_cast<int64_t>(pos + 1);
        req.rem_gen[u]      = rem_gens[u];
        req.stop_on_eos[u]  = sr.ignore_eos ? 0 : 1;

        int32_t nd = (e->mtp_depth > 0 && sm.mtp_cache_valid) ? std::min(e->mtp_depth, 3) : 0;
        if (rem_gens[u] - W <= 1) {
            nd = 0;
        } else {
            nd = std::min(nd, rem_gens[u] - W - 1);
        }
        if (sr.think.active()) {
            if (forces[u] >= 0 || sr.think.spent() + W >= sr.think.budget()) {
                nd = 0;
            } else {
                nd = std::min(nd, std::max<int32_t>(0, sr.think.budget() - (sr.think.spent() + W) - 1));
            }
        }
        req.next_draft_max[u] = static_cast<uint8_t>(nd);
    }
    return req;
}

// Atomically apply one user's wire_verify_slot_reply to Front book, think tracker, and metrics.
fnfl_step_result commit_split_verify_slot(fnfl_engine * e, const pp_verify_req & req, int32_t u,
                                          const wire_verify_slot_reply & rep) {
    const int32_t s         = req.slots[u];
    const int32_t cur_depth = req.W - 1;
    auto &        book      = e->front.pool_mut().book;
    auto &        sm        = book.slots[static_cast<size_t>(s)];
    auto &        sr        = e->slots[static_cast<size_t>(s)];

    fnfl_step_result r{};
    r.n_draft          = cur_depth;
    r.n_draft_accepted = rep.n_acc;
    ++e->metrics.rounds;
    if (cur_depth > 0) {
        e->metrics.drafted_tokens  += cur_depth;
        e->metrics.accepted_tokens += rep.n_acc;
        e->metrics.dspark_drafts   += cur_depth;
        e->metrics.dspark_accepts  += rep.n_acc;
    }

    auto push_emitted = [&](int32_t tok) {
        const auto    acc    = sr.think.accept(tok);
        const int32_t idx    = r.n_tokens++;
        r.tokens[idx]        = tok;
        r.think_add[idx]     = acc.add;
        r.think_extra[idx]   = acc.extra;
        if (acc.forced) r.think_forced |= (1u << idx);
        ++sr.generated;
    };

    if (rep.next_tok < 0 && rep.n_acc > 0) {
        // Ended on accepted draft d_{n_acc - 1}: commit [unfed, d0..d_{n_acc - 2}] (n_acc tokens), last draft stays unfed.
        for (int32_t j = 0; j < rep.n_acc; ++j) {
            push_emitted(req.verify_toks[u][1 + j]);
        }
        book.append(s, req.verify_toks[u], rep.n_acc);
        sm.active_gdp_slot = req.write_gdp_slots[u][rep.n_acc - 1];
        sm.unfed_token     = req.verify_toks[u][rep.n_acc];
        r.end              = true;
    } else {
        // Normal / end-on-next_tok: emit [d0..d_{n_acc-1}, next_tok], commit [unfed, d0..d_{n_acc-1}] (1 + n_acc tokens).
        for (int32_t j = 0; j < rep.n_acc; ++j) {
            push_emitted(req.verify_toks[u][1 + j]);
        }
        push_emitted(rep.next_tok);
        book.append(s, req.verify_toks[u], 1 + rep.n_acc);
        sm.active_gdp_slot = req.write_gdp_slots[u][rep.n_acc];
        sm.unfed_token     = rep.next_tok;
        r.end              = (rep.hit_end != 0);
    }

    if (r.end) {
        sm.n_draft       = 0;
        sm.draft_toks[0] = -1;
        sm.draft_toks[1] = -1;
        sm.draft_toks[2] = -1;
    } else {
        sm.n_draft = std::max<int32_t>(0, std::min<int32_t>(3, rep.next_n_draft));
        for (int32_t j = 0; j < 3; ++j) {
            sm.draft_toks[j] = (j < sm.n_draft) ? rep.next_draft_toks[j] : -1;
        }
    }
    return r;
}

void sync_pacer_groups(fnfl_engine * e) {
    if (!e || !e->is_split) return;
    for (int32_t g = 0; g < 2; ++g) {
        const bool alive = e->pipe_sched.in_flight(g) || !e->pipe_sched.group(g).empty();
        if (!alive && e->pacer.groups[g].active) {
            e->pacer.set_group_active(g, false);
        }
    }
}

// Complete an in-flight PP2 group `g` (atomically apply Back's verify+draft reply, optionally filling caller arrays).
bool finish_pipe_group(fnfl_engine * e, int32_t g,
                       const int32_t * req_slots, int32_t n_req,
                       fnfl_step_result * results, fnfl_status * status, bool * done,
                       std::string & err) {
    auto & inf = e->inflight[g];
    if (!inf.active) return true;

    const bool   ok           = e->leader.forward_end(inf.op, err);
    const double t_end        = e->now_ms();
    const double back_wall_ms = (inf.submit_ms > 0.0 && t_end >= inf.submit_ms) ? (t_end - inf.submit_ms) : -1.0;
    // Part 4: Prefer Node B's true Back GPU execution ms over Node A wall time (which includes Front slices!).
    const double back_gpu_ms  = (inf.op.is_verify && inf.op.vrep.gpu_ms > 0.0f)
                                    ? static_cast<double>(inf.op.vrep.gpu_ms)
                                    : ((inf.op.is_batch && inf.op.brep.gpu_ms > 0.0f)
                                           ? static_cast<double>(inf.op.brep.gpu_ms)
                                           : back_wall_ms);
    if (ok) {
        e->pacer.on_writer_complete(g, t_end, -1.0, back_gpu_ms, e->active_reader_units());
    }

    for (size_t i = 0; i < inf.members.size(); ++i) {
        const int32_t    s = inf.members[i];
        fnfl_step_result r{};
        if (ok && inf.op.is_verify) {
            r = commit_split_verify_slot(e, inf.vreq, static_cast<int32_t>(i), inf.op.vrep.r[i]);
            if (r.end) {
                e->pipe_sched.leave(s);
            }
        }
        bool delivered = false;
        if (req_slots != nullptr && results != nullptr && status != nullptr && done != nullptr) {
            for (int32_t k = 0; k < n_req; ++k) {
                if (req_slots[k] == s) {
                    results[k] = r;
                    status[k]  = ok ? FNFL_OK : FNFL_ERROR;
                    done[k]    = true;
                    delivered  = true;
                    break;
                }
            }
        }
        if (ok && !delivered) {
            auto & sr          = e->slots[static_cast<size_t>(s)];
            sr.has_held_result = true;
            sr.held_result     = r;
        }
    }

    pipe::action end_act{};
    end_act.a       = pipe::act::end;
    end_act.g       = g;
    end_act.members = inf.members;
    e->pipe_sched.done(end_act);
    inf.active = false;
    sync_pacer_groups(e);
    return ok;
}

bool save_checkpoint_both_boxes(fnfl_engine * e, int32_t slot, int32_t pos, std::string & err);

bool crosses_checkpoint_milestone(int32_t prev_held, int32_t new_held) {
    return (prev_held < kAnchorPos0 && new_held >= kAnchorPos0) ||
           (prev_held < kAnchorPos1 && new_held >= kAnchorPos1);
}

bool maybe_save_milestone_checkpoint(fnfl_engine * e, int32_t slot, int32_t prev_held, int32_t new_held,
                                     int32_t * ckpt_counter, std::string & err) {
    if (!crosses_checkpoint_milestone(prev_held, new_held)) {
        return true;
    }
    if (!save_checkpoint_both_boxes(e, slot, new_held, err)) {
        return false;
    }
    if (ckpt_counter != nullptr) {
        ++(*ckpt_counter);
    }
    return true;
}

void merge_read_units(fnfl_read_units & dst, const fnfl_read_units & src) {
    if (src.pause_ms > 0) dst.pause_ms = src.pause_ms;
    dst.units         += src.units;
    dst.steps         += src.steps;
    dst.most           = std::max(dst.most, src.most);
    dst.floor_units   += src.floor_units;
    if (src.piece_min > 0 && (dst.piece_min == 0 || src.piece_min < dst.piece_min)) {
        dst.piece_min = src.piece_min;
    }
    dst.piece_max      = std::max(dst.piece_max, src.piece_max);
    dst.budget_misses += src.budget_misses;
    dst.gpu_ms        += src.gpu_ms;
    dst.floor_ms      += src.floor_ms;
    dst.service_ms    += src.service_ms;
    if (src.below_floor) dst.below_floor = true;
    const int64_t dst_b = dst.pace_known - dst.pace_zero;
    const int64_t src_b = src.pace_known - src.pace_zero;
    if (src_b > 0 && src.budget_ms >= 0.0) {
        if (dst_b <= 0 || dst.budget_ms < 0.0) {
            dst.budget_ms = src.budget_ms;
        } else {
            dst.budget_ms = (dst.budget_ms * static_cast<double>(dst_b) + src.budget_ms * static_cast<double>(src_b)) /
                            static_cast<double>(dst_b + src_b);
        }
    }
    dst.budget_zero    += src.budget_zero;
    dst.budget_unknown += src.budget_unknown;
    dst.pace_steps     += src.pace_steps;
    dst.pace_known     += src.pace_known;
    dst.pace_zero      += src.pace_zero;
    dst.pace_unknown   += src.pace_unknown;
    dst.completions    += src.completions;
    dst.gaps           += src.gaps;
    dst.over           += src.over;
    dst.over_none      += src.over_none;
    dst.over_budgeted  += src.over_budgeted;
    dst.over_minimum   += src.over_minimum;
    dst.over_small     += src.over_small;
    dst.over_idle      += src.over_idle;
    dst.longest_gap_ms  = std::max(dst.longest_gap_ms, src.longest_gap_ms);
    dst.over_ms        += src.over_ms;
}

bool has_back_read_for(const fnfl_engine * e, int32_t slot) {
    if (!e) return false;
    for (int32_t b = 0; b < 2; ++b) {
        if (e->pf_inflight[b].active && (slot < 0 || e->pf_inflight[b].slot == slot)) {
            return true;
        }
    }
    return false;
}

// Retire one specific in-flight async Back prefill chunk pf_inflight[b] (blocking wait if not already ready).
// CRITICAL: Keep e->pf_inflight[b].op pinned at its fixed address until forward_end completes!
bool retire_pf_buf(fnfl_engine * e, int32_t b, std::string & err) {
    b &= 1;
    if (!e || !e->pf_inflight[b].active) return true;

    const int32_t slot = e->pf_inflight[b].slot;
    auto &        book = e->front.pool_mut().book;
    auto &        sm   = book.slots[static_cast<size_t>(slot)];
    auto &        sr   = e->slots[static_cast<size_t>(slot)];
    auto &        job  = sr.read;

    const double t0     = e->now_ms();
    const bool   end_ok = e->leader.paced_back_chunk_end(e->pf_inflight[b].op, err);
    const double wait_ms = e->now_ms() - t0;

    // Now UCX is 100% done with e->pf_inflight[b].op.{ctrl,rep}; move metadata out and clear active.
    prefill_inflight pf = std::move(e->pf_inflight[b]);
    e->pf_inflight[b]   = prefill_inflight{};

    if (!end_ok) {
        job.failed = true;
        job.live   = false;
        e->pipe_sched.front_done(slot);
        return false;
    }
    job.service_ms += wait_ms;
    merge_read_units(job.back_units, pf.op.rep.back_units);

    book.append(slot, pf.toks.data(), pf.chunk_len);
    job.cursor += pf.chunk_len;
    ++job.chunks_done;
    sm.mtp_rewrite_prev_kv = false;
    if (pf.save_ckpt != 0) {
        ++job.checkpoints;
    }

    if (!pf.is_last) {
        return true;
    }

    sm.pending_token = (pf.force_tok >= 0) ? pf.force_tok : pf.op.rep.token;
    sm.unfed_token   = -1;
    sm.n_draft       = std::max<int32_t>(0, std::min<int32_t>(3, pf.op.rep.n_draft));
    for (int32_t j = 0; j < 3; ++j) {
        sm.draft_toks[j] = (j < sm.n_draft) ? pf.op.rep.draft_toks[j] : -1;
    }
    job.live = false;
    e->pipe_sched.front_done(slot);
    return true;
}

// Non-blocking FIFO harvest of any completed pf_inflight[0..1] chunks (0 ms when none ready!).
bool poll_ready_back_reads(fnfl_engine * e, std::string & err) {
    if (!e) return true;
    for (int32_t pass = 0; pass < 2; ++pass) {
        int32_t oldest = -1;
        for (int32_t b = 0; b < 2; ++b) {
            if (!e->pf_inflight[b].active) continue;
            if (oldest < 0 || e->pf_inflight[b].submit_seq < e->pf_inflight[oldest].submit_seq) {
                oldest = b;
            }
        }
        if (oldest < 0 || !e->leader.back_chunk_ready(e->pf_inflight[oldest].op)) {
            break;
        }
        if (!retire_pf_buf(e, oldest, err)) return false;
    }
    return true;
}

// Drain in-flight Back prefill chunks in strict FIFO order (slot == -1 drains all; slot >= 0 drains up through slot's latest).
bool drain_back_reads_for(fnfl_engine * e, int32_t slot, std::string & err) {
    if (!e) return true;
    while (has_back_read_for(e, slot)) {
        int32_t oldest = -1;
        for (int32_t b = 0; b < 2; ++b) {
            if (!e->pf_inflight[b].active) continue;
            if (oldest < 0 || e->pf_inflight[b].submit_seq < e->pf_inflight[oldest].submit_seq) {
                oldest = b;
            }
        }
        if (oldest < 0) break;
        if (!retire_pf_buf(e, oldest, err)) return false;
    }
    return true;
}

// Drain in-flight PP2 writer groups containing `slot` (or all groups if slot < 0), without touching pf_inflight.
bool flush_writers_only(fnfl_engine * e, int32_t slot, std::string & err) {
    for (int32_t g = 0; g < 2; ++g) {
        auto & inf = e->inflight[g];
        if (!inf.active) continue;
        const bool hit = (slot < 0) ||
                         (std::find(inf.members.begin(), inf.members.end(), slot) != inf.members.end());
        if (!hit) continue;
        if (!finish_pipe_group(e, g, nullptr, 0, nullptr, nullptr, nullptr, err)) {
            return false;
        }
    }
    return true;
}

// Drain any in-flight PP2 prefill chunk AND any in-flight writer group containing `slot` (or all if slot < 0).
bool flush_pipe_for(fnfl_engine * e, int32_t slot, std::string & err) {
    if (!drain_back_reads_for(e, slot, err)) return false;
    return flush_writers_only(e, slot, err);
}

bool reset_both_boxes(fnfl_engine * e, int32_t slot, std::string & err) {
    if (!flush_pipe_for(e, slot, err)) return false;
    e->slots[static_cast<size_t>(slot)].has_held_result = false;
    if (!e->front.reset_slot(slot, err)) return false;
    return !e->is_split || e->leader.reset_slot(slot, err);
}

bool save_checkpoint_both_boxes(fnfl_engine * e, int32_t slot, int32_t pos, std::string & err) {
    if (pos <= 0) return true;
    if (!drain_back_reads_for(e, slot, err)) return false;
    const auto t0 = std::chrono::steady_clock::now();
    if (!e->front.save_checkpoint(slot, pos, err)) return false;
    if (e->is_split && !e->leader.save_checkpoint(slot, pos, err)) return false;
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr, "mnfl ckpt: saved slot=%d pos=%d in %.2f ms (saves=%llu)\n",
                 slot, pos, ms, static_cast<unsigned long long>(e->front.pool().ckpt_saves));
    return true;
}

bool restore_checkpoint_both_boxes(fnfl_engine * e, int32_t slot, int32_t target_pos, int32_t & restored_pos,
                                   std::string & err) {
    if (!drain_back_reads_for(e, slot, err)) return false;
    restored_pos = 0;
    const int32_t held_was = e->front.pool().book.held(slot);
    const int32_t ckpt_pos = e->front.pool().best_checkpoint_pos(slot, target_pos);
    if (ckpt_pos <= 0) {
        ++e->front.pool_mut().ckpt_misses;
        if (!reset_both_boxes(e, slot, err)) return false;
        std::fprintf(stderr, "mnfl ckpt: miss slot=%d target=%d (held_was=%d) -> reset to 0\n",
                     slot, target_pos, held_was);
        return true;
    }
    const auto t0 = std::chrono::steady_clock::now();
    e->slots[static_cast<size_t>(slot)].has_held_result = false;
    if (!e->front.restore_checkpoint(slot, ckpt_pos, err)) return false;
    if (e->is_split) {
        if (!e->leader.restore_checkpoint(slot, ckpt_pos, err)) return false;
        // Front does not own d_mtp_h, so explicitly flag Back's restored target_h[ckpt_pos - 1] rewrite on next chunk!
        e->front.pool_mut().book.slots[static_cast<size_t>(slot)].mtp_rewrite_prev_kv = (ckpt_pos > 0);
    }
    restored_pos = ckpt_pos;
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr, "mnfl ckpt: HIT slot=%d target=%d restored_pos=%d (held_was=%d) in %.2f ms (hits=%llu)\n",
                 slot, target_pos, restored_pos, held_was, ms,
                 static_cast<unsigned long long>(e->front.pool().ckpt_hits));
    return true;
}

// Run one prefill chunk synchronously (standalone TP2 or split PP2 x TP2) (used by fnfl_read_step).
bool run_prefill_chunk(fnfl_engine * e, int32_t slot, const int32_t * toks, int32_t n,
                       bool is_last, std::string & err, int32_t next_chunk_first_tok = -1) {
    if (!flush_pipe_for(e, -1, err)) return false;
    auto &        book      = e->front.pool_mut().book;
    auto &        sm        = book.slots[static_cast<size_t>(slot)];
    const int32_t pos_start = book.held(slot);
    auto &        sr        = e->slots[static_cast<size_t>(slot)];
    if (pos_start == 0) {
        sm.mtp_cache_valid = true;
    }
    sample_params sp = sr.samp;
    if (is_last) {
        sp.force = sr.think.forced();
    }
    int32_t    sampled_tok = -1;
    wire_reply rep{};
    if (!e->is_split) {
        const bool    do_mtp = (e->mtp_depth > 0 && sm.mtp_cache_valid);
        back_step_out bout{};
        if (!e->front.run_standalone(slot, pos_start, toks, n, is_last, sp,
                                     static_cast<int64_t>(pos_start + n), bout, err,
                                     do_mtp, next_chunk_first_tok)) {
            return false;
        }
        sampled_tok = bout.token;
    } else {
        boundary_fmt fmt = boundary_fmt::f32;
        if (!e->front.run_front(slot, pos_start, toks, n, e->leader.boundary_buf(0), fmt, err)) {
            return false;
        }
        pp_forward_mtp_opts mtp_opts{};
        const bool do_mtp = (e->mtp_depth > 0 && sm.mtp_cache_valid);
        if (do_mtp) {
            mtp_opts.prefill_tokens       = toks;
            mtp_opts.next_chunk_first_tok = next_chunk_first_tok;
            mtp_opts.rewrite_prev_mtp_kv  = sm.mtp_rewrite_prev_kv;
            if (is_last) {
                mtp_opts.next_draft_depth = compute_prefill_next_draft_depth(e, slot, pos_start + n, sp.force);
            }
        }
        if (!e->leader.forward(slot, pos_start, n, fmt, is_last, sp, static_cast<int64_t>(pos_start + n),
                               rep, err, do_mtp ? &mtp_opts : nullptr)) {
            return false;
        }
        sm.mtp_rewrite_prev_kv = false;
        sampled_tok            = rep.token;
    }
    book.append(slot, toks, n);
    if (is_last) {
        sm.pending_token = (sp.force >= 0) ? sp.force : sampled_tok;
        sm.unfed_token   = -1;
        if (!e->is_split) {
            if (e->mtp_depth > 0 && sm.mtp_cache_valid) {
                sm.mtp_has_h     = true;
                sm.mtp_n_catchup = 0;
            }
        } else {
            sm.n_draft = std::max<int32_t>(0, std::min<int32_t>(3, rep.n_draft));
            for (int32_t j = 0; j < 3; ++j) {
                sm.draft_toks[j] = (j < sm.n_draft) ? rep.draft_toks[j] : -1;
            }
        }
    }
    return true;
}

fnfl_status run_single_step(fnfl_engine * e, int32_t slot, fnfl_step_result & res) {
    res = fnfl_step_result{};
    if (!e || !e->valid_slot(slot)) return set_err(e, "mnfl_step: invalid slot", FNFL_BAD_REQUEST);
    std::string err;
    if (!flush_pipe_for(e, slot, err)) return set_err(e, err, FNFL_ERROR);

    auto & book = e->front.pool_mut().book;
    auto & sm   = book.slots[static_cast<size_t>(slot)];
    auto & sr   = e->slots[static_cast<size_t>(slot)];

    if (sr.has_held_result) {
        res                = sr.held_result;
        sr.has_held_result = false;
        return FNFL_OK;
    }
    if (sm.unfed_token < 0) {
        if (sm.pending_token < 0) {
            return set_err(e, "mnfl_step: slot has no pending token (call prefill first)", FNFL_BAD_REQUEST);
        }
        res = emit_initial_pending_token(e, slot);
        if (res.end) {
            e->pacer.set_group_active(0, false);
        }
        return FNFL_OK;
    }

    if (e->is_split) {
        const double  t_step0 = e->now_ms();
        pp_verify_req req     = build_split_verify_req(e, &slot, 1, 0);
        if (!e->front.run_front_verify(1, req.W, req.slots, req.pos_starts, &req.verify_toks[0][0],
                                       req.read_gdp_slot, req.write_gdp_slots,
                                       e->leader.dec_buf(0), err)) {
            return set_err(e, err, FNFL_ERROR);
        }
        pp_inflight_op op{};
        if (!e->leader.forward_verify_begin(0, req, op, err) ||
            !e->leader.forward_end(op, err)) {
            return set_err(e, err, FNFL_ERROR);
        }
        res = commit_split_verify_slot(e, req, 0, op.vrep.r[0]);
        const double t_step1 = e->now_ms();
        const double b_ms    = (op.vrep.gpu_ms > 0.0f) ? static_cast<double>(op.vrep.gpu_ms) : -1.0;
        e->pacer.on_writer_complete(0, t_step1, t_step1 - t_step0, b_ms, e->active_reader_units());
        if (res.end) {
            e->pacer.set_group_active(0, false);
        }
        return FNFL_OK;
    }

    // Standalone TP2 step feeding sm.unfed_token (+ optional MTP drafts).
    const int32_t feed_tok   = sm.unfed_token;
    const int32_t pos        = book.held(slot);
    const int32_t ctx_lim    = (sr.n_ctx_limit > 0) ? std::min(sr.n_ctx_limit, book.ctx_per_slot) : book.ctx_per_slot;
    const int32_t forced_nxt = sr.think.forced();
    const int32_t rem_max    = (sr.max_tokens >= 0) ? std::max<int32_t>(1, sr.max_tokens - sr.generated) : 16;
    const int32_t rem_ctx    = std::max<int32_t>(1, ctx_lim - (pos + 1));
    const int32_t rem_gen    = std::min(rem_max, rem_ctx);
    const int32_t safe_d     = sr.think.safe_spec_depth(3);
    const int32_t cur_depth  = (e->mtp_depth > 0 && sm.mtp_has_h && sm.mtp_cache_valid && forced_nxt < 0 &&
                                rem_gen > 1 && pos >= 1 + sm.mtp_n_catchup)
                                   ? std::min({e->mtp_depth, rem_gen - 1, safe_d, 3})
                                   : 0;

    ++e->metrics.rounds;
    const double t_step0 = e->now_ms();
    if (cur_depth >= 1) {
        int32_t feed_toks[4] = {};
        const int32_t W_mtp  = sm.mtp_n_catchup + 1;
        for (int32_t i = 0; i < sm.mtp_n_catchup; ++i) {
            feed_toks[i] = sm.mtp_catchup_toks[i];
        }
        feed_toks[sm.mtp_n_catchup] = feed_tok;
        const int32_t mtp_pos_start = pos - 1 - sm.mtp_n_catchup;

        int32_t     draft_toks[3]  = {};
        sample_dist draft_dists[3] = {};
        if (!e->front.run_standalone_mtp_draft(slot, mtp_pos_start, feed_toks, W_mtp, cur_depth,
                                               sr.samp, static_cast<int64_t>(pos + 1),
                                               draft_toks, draft_dists, err)) {
            return set_err(e, err, FNFL_ERROR);
        }

        int32_t verify_toks[4] = {};
        verify_toks[0]         = feed_tok;
        for (int32_t j = 0; j < cur_depth; ++j) {
            verify_toks[1 + j] = draft_toks[j];
        }
        const int32_t W = 1 + cur_depth;
        back_step_out vouts[4];
        int32_t       write_slots[4] = {};
        if (!e->front.run_standalone_verify(slot, pos, verify_toks, W, sr.samp, vouts, write_slots, err)) {
            return set_err(e, err, FNFL_ERROR);
        }

        sample_cands ta[4], tb[4];
        for (int32_t t = 0; t < W; ++t) {
            ta[t] = vouts[t].cands0;
            tb[t] = vouts[t].cands1;
        }
        int32_t next_tok = -1;
        int32_t n_acc    = sample_accept(ta, tb, draft_toks, draft_dists, cur_depth,
                                         sr.samp, static_cast<int64_t>(pos + 1), next_tok);

        bool ended_on_draft = false;
        for (int32_t j = 0; j < n_acc; ++j) {
            const int32_t dtok = draft_toks[j];
            const auto    acc  = sr.think.accept(dtok);
            const int32_t idx  = res.n_tokens++;
            res.tokens[idx]      = dtok;
            res.think_add[idx]   = acc.add;
            res.think_extra[idx] = acc.extra;
            if (acc.forced) res.think_forced |= (1u << idx);
            ++sr.generated;

            const bool d_eog = (!sr.ignore_eos && e->is_eog(dtok));
            const bool d_max = (sr.max_tokens >= 0 && sr.generated >= sr.max_tokens);
            const bool d_ctx = (pos + 1 + (j + 1) >= ctx_lim);
            if (d_eog || d_max || d_ctx) {
                n_acc          = j + 1;
                res.end        = true;
                ended_on_draft = true;
                break;
            }
        }
        if (!ended_on_draft) {
            const int32_t f_after = sr.think.forced();
            if (f_after >= 0) next_tok = f_after;
            const auto    acc = sr.think.accept(next_tok);
            const int32_t idx = res.n_tokens++;
            res.tokens[idx]      = next_tok;
            res.think_add[idx]   = acc.add;
            res.think_extra[idx] = acc.extra;
            if (acc.forced) res.think_forced |= (1u << idx);
            ++sr.generated;

            const bool n_eog = (!sr.ignore_eos && e->is_eog(next_tok));
            const bool n_max = (sr.max_tokens >= 0 && sr.generated >= sr.max_tokens);
            const bool n_ctx = (pos + 1 + n_acc + 1 >= ctx_lim);
            res.end          = (n_eog || n_max || n_ctx);

            book.append(slot, verify_toks, 1 + n_acc);
            sm.active_gdp_slot = write_slots[n_acc];
            sm.unfed_token     = next_tok;
            sm.mtp_has_h       = true;
            sm.mtp_n_catchup   = n_acc;
            for (int32_t j = 0; j < n_acc; ++j) {
                sm.mtp_catchup_toks[j] = draft_toks[j];
            }
        } else {
            book.append(slot, verify_toks, n_acc);
            sm.active_gdp_slot = write_slots[n_acc - 1];
            sm.unfed_token     = draft_toks[n_acc - 1];
            sm.mtp_has_h       = false;
            sm.mtp_n_catchup   = 0;
        }

        res.n_draft                  = cur_depth;
        res.n_draft_accepted         = n_acc;
        e->metrics.drafted_tokens   += cur_depth;
        e->metrics.accepted_tokens  += n_acc;
        e->metrics.dspark_drafts    += cur_depth;
        e->metrics.dspark_accepts   += n_acc;
        const double t_step1 = e->now_ms();
        e->pacer.on_writer_complete(0, t_step1, t_step1 - t_step0, -1.0, e->active_reader_units());
        if (res.end) {
            e->pacer.set_group_active(0, false);
        }
        return FNFL_OK;
    }

    sample_params sp = sr.samp;
    sp.force         = forced_nxt;
    // before non-MTP target decode overwrites d_mtp_h[slot, 0], flush pending MTP KV/idx entries!
    if (e->mtp_depth > 0 && sm.mtp_has_h && sm.mtp_cache_valid && pos >= 1 + sm.mtp_n_catchup) {
        int32_t feed_toks[4] = {};
        const int32_t W_mtp  = sm.mtp_n_catchup + 1;
        for (int32_t i = 0; i < sm.mtp_n_catchup; ++i) {
            feed_toks[i] = sm.mtp_catchup_toks[i];
        }
        feed_toks[sm.mtp_n_catchup] = feed_tok;
        const int32_t mtp_pos_start = pos - 1 - sm.mtp_n_catchup;
        if (!e->front.run_standalone_mtp_kv_catchup(slot, mtp_pos_start, feed_toks, W_mtp, err)) {
            return set_err(e, err, FNFL_ERROR);
        }
    }
    back_step_out bout{};
    if (!e->front.run_standalone(slot, pos, &feed_tok, 1, /*want_logits=*/true,
                                 sp, static_cast<int64_t>(pos + 1), bout, err)) {
        return set_err(e, err, FNFL_ERROR);
    }
    const int32_t next_tok = (sp.force >= 0) ? sp.force : bout.token;
    const auto    acc      = sr.think.accept(next_tok);
    res.tokens[0]          = next_tok;
    res.n_tokens           = 1;
    res.think_add[0]       = acc.add;
    res.think_extra[0]     = acc.extra;
    res.think_forced       = acc.forced ? 1u : 0u;
    ++sr.generated;
    const bool n_eog = (!sr.ignore_eos && e->is_eog(next_tok));
    const bool n_max = (sr.max_tokens >= 0 && sr.generated >= sr.max_tokens);
    const bool n_ctx = (pos + 2 >= ctx_lim);
    res.end          = (n_eog || n_max || n_ctx);

    book.append(slot, &feed_tok, 1);
    sm.unfed_token   = next_tok;
    sm.mtp_has_h     = (e->mtp_depth > 0 && sm.mtp_cache_valid);
    sm.mtp_n_catchup = 0;
    {
        const double t_step1 = e->now_ms();
        e->pacer.on_writer_complete(0, t_step1, t_step1 - t_step0, -1.0, e->active_reader_units());
        if (res.end) {
            e->pacer.set_group_active(0, false);
        }
    }
    return FNFL_OK;
}

} // namespace

const char * fnfl_engine_name() {
    return "mnfl";
}

const char * fnfl_status_str(fnfl_status status) {
    switch (status) {
        case FNFL_OK:          return "ok";
        case FNFL_NOT_BUILT:   return "not_built";
        case FNFL_BAD_REQUEST: return "bad_request";
        case FNFL_ERROR:       return "error";
        case FNFL_CANCELLED:   return "cancelled";
        case FNFL_NO_CONTEXT:  return "no_context";
    }
    return "unknown";
}

uint32_t fnfl_think_utf8_entry(int32_t token, const char * bytes, size_t n) {
    return think::utf8_entry(token, bytes, n);
}

bool fnfl_kv_format(const fnfl_config & c, fnfl_kv_choice & out, std::string & err) {
    out = fnfl_kv_choice{};
    if (!c.kv_format.empty() && c.kv_format != "fp8_ds_mla" && c.kv_format != "fp16") {
        err = "MNFL: unsupported --fnfl-kv-format '" + c.kv_format + "' (expected fp8_ds_mla or fp16)";
        return false;
    }
    out.q8   = (c.kv_format.empty() || c.kv_format == "fp8_ds_mla");
    out.line = c.kv_format.empty() ? "fp8_ds_mla (default)" : c.kv_format;
    return true;
}

bool fnfl_settings(const fnfl_config & c, fn::settings::values & v, std::string & text, std::string & err) {
    v = fn::settings::values{};
    text.clear();
    if (!c.settings.empty()) {
        err = "MNFL: legacy expert-cache settings are not used (MNFL is 100% VRAM-resident)";
        return false;
    }
    return true;
}

fnfl_engine * fnfl_load(const fnfl_load_params & params, fnfl_model_meta & meta, std::string & err) {
    auto eng = std::make_unique<fnfl_engine>();
    const std::string mdir = resolve_model_dir(params.model_path);

    if (!load_manifest(mdir, eng->manifest, err)) {
        return nullptr;
    }

    const int32_t n_slots  = std::max<int32_t>(1, std::min<int32_t>(max_slots, params.n_parallel));
    const int32_t ctx_slot = (params.n_ctx > 0) ? (params.n_ctx / n_slots) : 32768;
    const int32_t pp_split = (params.config.split_layer > 0 && params.config.split_layer < n_blocks)
                                 ? params.config.split_layer
                                 : default_pp_split;
    const bool    fp8_kv   = (params.config.kv_format.empty() || params.config.kv_format == "fp8_ds_mla");
    const char *  q6k_env  = std::getenv("MNFL_Q6K_HEAD");
    const bool    q6k_head = (q6k_env != nullptr && std::string(q6k_env) == "1");
    const char *  fp16_env = std::getenv("MNFL_FP16_GDP");
    const bool    fp16_gdp = (fp16_env != nullptr && std::string(fp16_env) == "1");

    const char * follower_env = std::getenv("MNFL_FOLLOWER");
    const char * tp2_env      = std::getenv("MNFL_TP2");
    std::string  addr         = params.config.split_addr;
    uint16_t     port         = static_cast<uint16_t>(params.config.split_port > 0 ? params.config.split_port : 13371);
    if (addr.empty() && follower_env != nullptr && follower_env[0] != '\0') {
        const std::string f(follower_env);
        const size_t colon = f.rfind(':');
        if (colon != std::string::npos) {
            addr = f.substr(0, colon);
            port = static_cast<uint16_t>(std::atoi(f.substr(colon + 1).c_str()));
        } else {
            addr = f;
        }
    }
    const bool force_tp2 = (tp2_env != nullptr && std::string(tp2_env) == "1") ||
                           addr == "tp2" || addr == "standalone" || addr == "none";
    eng->is_split = (!force_tp2 && !addr.empty());

    const char * mtp_env = std::getenv("MNFL_MTP");
    if (mtp_env != nullptr && mtp_env[0] != '\0') {
        eng->mtp_depth = std::max<int32_t>(0, std::min<int32_t>(3, std::atoi(mtp_env)));
    } else {
        eng->mtp_depth = 3; // Native Depth-3 MTP enabled by default on BOTH standalone and split PP2 x TP2!
    }

    const char * g_env = std::getenv("MNFL_GRAPHS");
    const bool   use_g = (g_env == nullptr || std::string(g_env) != "0");

    const char * kvh_env  = std::getenv("MNFL_KV_HOST");
    const bool   kv_host  = params.config.kv_host || (kvh_env != nullptr && std::string(kvh_env) == "1");
    int32_t      kv_c_mb  = params.config.kv_cache_mb;
    if (kv_c_mb < 0) {
        const char * kvc_env = std::getenv("MNFL_KV_CACHE_MB");
        if (kvc_env != nullptr && kvc_env[0] != '\0') {
            kv_c_mb = std::atoi(kvc_env);
        }
    }
    if (kv_host && eng->is_split) {
        err = "--mnfl-kv-host is only supported in standalone TP2 mode (cannot combine with --fnfl-split-layer)";
        return nullptr;
    }
    if (kv_host && !fp8_kv) {
        err = "--mnfl-kv-host requires fp8_ds_mla KV format";
        return nullptr;
    }

    stage_config scfg{};
    scfg.role        = eng->is_split ? stage_role::front : stage_role::standalone;
    scfg.pp_split    = pp_split;
    scfg.dev0        = 0;
    scfg.dev1        = 1;
    scfg.n_slots     = n_slots;
    scfg.ctx_slot    = std::max<int32_t>(256, ctx_slot);
    scfg.max_chunk   = eng->chunk_tokens;
    scfg.q6k_head    = q6k_head;
    scfg.fp16_gdp    = fp16_gdp;
    scfg.fp8_kv      = fp8_kv;
    scfg.kv_host     = kv_host;
    scfg.kv_cache_mb = kv_c_mb;
    scfg.use_graphs  = use_g;

    if (!eng->front.init(eng->manifest, scfg, err)) {
        return nullptr;
    }

    if (eng->is_split) {
        if (!eng->leader.connect(addr, port, pp_split, n_slots, scfg.ctx_slot, scfg.max_chunk, fp8_kv, err)) {
            return nullptr;
        }
    }
    eng->pacer.reset(eng->writer_pause_ms, eng->is_split, /*is_back=*/false, params.config.small_read_rows);

    eng->slots.resize(static_cast<size_t>(n_slots));
    eng->default_samp.temperature = params.temperature;
    eng->default_samp.top_k       = params.top_k;
    eng->default_samp.top_p       = params.top_p;
    eng->default_samp.min_p       = params.min_p;
    for (auto & sr : eng->slots) {
        sr.samp = eng->default_samp;
    }
    for (int32_t id : params.eog_ids) {
        eng->eog_set.insert(id);
    }
    if (eng->eog_set.empty()) {
        eng->eog_set.insert(2); // Tekken </s> default
    }

    meta = fnfl_model_meta{};
    meta.arch            = "mnfl";
    meta.name            = model_name;
    meta.format_name     = fp8_kv ? "MXFP4+MXFP8+Q8_0 (fp8_ds_mla)" : "MXFP4+MXFP8+Q8_0 (fp16)";
    meta.n_ctx_train     = max_position_embd;
    meta.n_embd          = dim;
    meta.n_params        = 95000000000ULL;
    meta.size            = eng->manifest.stats.total_file_bytes;
    meta.n_ctx_slot      = scfg.ctx_slot;
    meta.n_slots         = n_slots;
    meta.pool_cells      = static_cast<int64_t>(n_slots) * scfg.ctx_slot;
    meta.pool_page_cells = 1;

    return eng.release();
}

fnfl_status fnfl_set_sampling(fnfl_engine * engine, int32_t slot, const fnfl_sampling & params, std::string & err) {
    if (!engine || !engine->valid_slot(slot)) {
        err = "mnfl_set_sampling: invalid slot";
        return set_err(engine, err, FNFL_BAD_REQUEST);
    }
    think::config tc{};
    tc.budget        = params.reasoning_budget;
    tc.open          = params.think_open.empty() ? std::vector<int32_t>{think::tekken_think_open} : params.think_open;
    tc.close         = params.think_close.empty() ? std::vector<int32_t>{think::tekken_think_close} : params.think_close;
    tc.ends          = params.think_ends.empty() ? std::vector<std::vector<int32_t>>{{think::tekken_tool_calls}} : params.think_ends;
    tc.open_at_start = params.think_open_at_start;
    tc.utf8          = params.think_utf8;
    if (!think::check(tc, err)) {
        return set_err(engine, err, FNFL_BAD_REQUEST);
    }

    auto & sr = engine->slots[static_cast<size_t>(slot)];
    sr.samp.temperature = params.temperature;
    sr.samp.top_k       = params.top_k;
    sr.samp.top_p       = params.top_p;
    sr.samp.min_p       = params.min_p;
    sr.samp.seed        = params.seed;
    sr.samp.request     = engine->next_req_id++;
    sr.samp.force       = -1;
    sr.max_tokens       = params.max_tokens;
    sr.n_ctx_limit      = params.n_ctx;
    sr.ignore_eos       = params.ignore_eos;
    sr.generated        = 0;
    sr.has_held_result  = false;
    sr.think.reset(tc);
    return FNFL_OK;
}

fnfl_status fnfl_prefill(fnfl_engine * engine, int32_t slot, const int32_t * tokens, int32_t n_tokens, int32_t n_reuse,
                         int32_t * n_processed, fnfl_progress progress, void * user) {
    if (!engine || !engine->valid_slot(slot) || (!tokens && n_tokens > 0) || n_tokens < 0 || n_reuse < 0) {
        return set_err(engine, "mnfl_prefill: invalid args", FNFL_BAD_REQUEST);
    }
    std::string err;
    if (!flush_pipe_for(engine, -1, err)) return set_err(engine, err, FNFL_ERROR);

    auto &        book = engine->front.pool_mut().book;
    const int32_t held = book.held(slot);
    if (n_reuse != held) {
        if (!reset_both_boxes(engine, slot, err)) return set_err(engine, err, FNFL_ERROR);
        n_reuse = 0;
    }
    if (n_reuse + n_tokens > book.ctx_per_slot) {
        return set_err(engine, "mnfl_prefill: prompt exceeds slot context", FNFL_NO_CONTEXT);
    }
    if (n_tokens == 0) {
        if (n_processed) *n_processed = 0;
        return FNFL_OK;
    }

    book.slots[static_cast<size_t>(slot)].busy = true;
    auto & sr = engine->slots[static_cast<size_t>(slot)];

    if (!engine->is_split) {
        int32_t done = 0;
        while (done < n_tokens) {
            const int32_t prev_held = book.held(slot);
            const int32_t len       = std::min(engine->chunk_tokens, n_tokens - done);
            const bool    is_last   = (done + len == n_tokens);
            const int32_t next_t    = is_last ? -1 : tokens[done + len];
            if (!run_prefill_chunk(engine, slot, tokens + done, len, is_last, err, next_t)) {
                if (n_processed) *n_processed = done;
                return set_err(engine, err, FNFL_ERROR);
            }
            done += len;
            if (!is_last && !maybe_save_milestone_checkpoint(engine, slot, prev_held, book.held(slot), nullptr, err)) {
                if (n_processed) *n_processed = done;
                return set_err(engine, err, FNFL_ERROR);
            }
            if (!is_last && progress != nullptr && !progress(user, n_reuse, n_reuse + done, n_reuse + n_tokens)) {
                if (n_processed) *n_processed = done;
                return FNFL_CANCELLED;
            }
        }
        if (done > 0 && !save_checkpoint_both_boxes(engine, slot, book.held(slot), err)) {
            if (n_processed) *n_processed = done;
            return set_err(engine, err, FNFL_ERROR);
        }
        if (n_processed) *n_processed = done;
        return FNFL_OK;
    }

    auto &         sm           = book.slots[static_cast<size_t>(slot)];
    if (n_reuse == 0) {
        sm.mtp_cache_valid = true;
    }
    bool           need_rewrite = sm.mtp_rewrite_prev_kv;
    pp_inflight_op ops[2];
    boundary_fmt   fmts[2]      = {boundary_fmt::f32, boundary_fmt::f32};
    int32_t        forces[2]    = {-1, -1};
    bool           drained[2]   = {false, false};
    bool           prev_ms_pend = false;
    int32_t        prev_buf     = 0;
    int32_t        prev_off     = 0;
    int32_t        prev_len     = 0;
    int32_t        committed    = 0;
    bool           cancelled    = false;
    bool           front_ahead  = false;
    fnfl_status    fail_status  = FNFL_OK;

    const bool ok = pipe::run_double_buffered_prefill(
        n_tokens, engine->chunk_tokens,
        // OnFront(chunk_id, buf, off, len, is_last): overlaps with Back(chunk_id - 1) in buf ^ 1!
        [&](int32_t, int32_t buf, int32_t off, int32_t len, bool) -> bool {
            // If the previous chunk crossed a 4096/8192 milestone, drain & checkpoint BEFORE advancing Front GDP state!
            if (prev_ms_pend) {
                prev_ms_pend = false;
                if (!engine->leader.forward_end(ops[prev_buf], err)) {
                    fail_status = FNFL_ERROR;
                    return false;
                }
                const int32_t p_held = book.held(slot);
                book.append(slot, tokens + prev_off, prev_len);
                committed += prev_len;
                sm.mtp_rewrite_prev_kv = false;
                drained[prev_buf]      = true;
                if (!maybe_save_milestone_checkpoint(engine, slot, p_held, book.held(slot), nullptr, err)) {
                    fail_status = FNFL_ERROR;
                    return false;
                }
            }
            const int32_t pos_start = n_reuse + off;
            if (!engine->front.run_front(slot, pos_start, tokens + off, len,
                                         engine->leader.boundary_buf(buf), fmts[buf], err)) {
                fail_status = FNFL_ERROR;
                return false;
            }
            front_ahead = true;
            return true;
        },
        // OnSendBegin(chunk_id, buf, off, len, is_last): non-blocking submit to Back!
        [&](int32_t, int32_t buf, int32_t off, int32_t len, bool is_last) -> bool {
            const int32_t pos_start = n_reuse + off;
            sample_params sp        = sr.samp;
            if (is_last) {
                sp.force = sr.think.forced();
            }
            forces[buf]  = sp.force;
            drained[buf] = false;
            pp_forward_mtp_opts mtp_opts{};
            const bool do_mtp = (engine->mtp_depth > 0 && sm.mtp_cache_valid);
            if (do_mtp) {
                mtp_opts.prefill_tokens       = tokens + off;
                mtp_opts.next_chunk_first_tok = is_last ? -1 : tokens[off + len];
                mtp_opts.rewrite_prev_mtp_kv  = need_rewrite;
                need_rewrite                  = false;
                if (is_last) {
                    mtp_opts.next_draft_depth =
                        compute_prefill_next_draft_depth(engine, slot, pos_start + len, sp.force);
                }
            }
            if (!engine->leader.forward_begin(buf, slot, pos_start, len, fmts[buf], is_last,
                                              sp, static_cast<int64_t>(pos_start + len), ops[buf], err,
                                              do_mtp ? &mtp_opts : nullptr)) {
                fail_status = FNFL_ERROR;
                return false;
            }
            if (!is_last && crosses_checkpoint_milestone(pos_start, pos_start + len)) {
                prev_ms_pend = true;
                prev_buf     = buf;
                prev_off     = off;
                prev_len     = len;
            }
            return true;
        },
        // OnWaitEnd(chunk_id, buf, off, len, is_last): wait for Back(chunk_id) completion!
        [&](int32_t, int32_t buf, int32_t off, int32_t len, bool is_last) -> bool {
            if (!drained[buf]) {
                if (!engine->leader.forward_end(ops[buf], err)) {
                    fail_status = FNFL_ERROR;
                    return false;
                }
                book.append(slot, tokens + off, len);
                committed += len;
                sm.mtp_rewrite_prev_kv = false;
            }
            drained[buf] = false;
            if (is_last) {
                front_ahead      = false;
                sm.pending_token = (forces[buf] >= 0) ? forces[buf] : ops[buf].rep.token;
                sm.unfed_token   = -1;
                sm.n_draft       = std::max<int32_t>(0, std::min<int32_t>(3, ops[buf].rep.n_draft));
                for (int32_t j = 0; j < 3; ++j) {
                    sm.draft_toks[j] = (j < sm.n_draft) ? ops[buf].rep.draft_toks[j] : -1;
                }
            } else if (progress != nullptr) {
                if (!progress(user, n_reuse, n_reuse + committed, n_reuse + n_tokens)) {
                    cancelled   = true;
                    fail_status = FNFL_CANCELLED;
                    return false;
                }
            }
            return true;
        });

    if (!ok) {
        if (cancelled && front_ahead) {
            // Front ran one chunk ahead of Back before cancel; reset cleanly so next prefill is consistent.
            std::string ign;
            (void) reset_both_boxes(engine, slot, ign);
            committed = 0;
        }
        if (n_processed) *n_processed = committed;
        return cancelled ? FNFL_CANCELLED : set_err(engine, err, fail_status == FNFL_OK ? FNFL_ERROR : fail_status);
    }

    if (committed > 0 && !save_checkpoint_both_boxes(engine, slot, book.held(slot), err)) {
        if (n_processed) *n_processed = committed;
        return set_err(engine, err, FNFL_ERROR);
    }

    if (n_processed) *n_processed = committed;
    return FNFL_OK;
}

fnfl_status fnfl_step(fnfl_engine * engine, int32_t slot, fnfl_step_result & result) {
    return run_single_step(engine, slot, result);
}

fnfl_status fnfl_step_joint(fnfl_engine * engine, const int32_t * slots, int32_t n, fnfl_step_result * results,
                            fnfl_status * status, std::string * errors) {
    if (!engine || !slots || !results || !status || n <= 0) {
        return set_err(engine, "mnfl_step_joint: invalid args", FNFL_BAD_REQUEST);
    }
    if (!engine->is_split && n > 1) {
        // Standalone TP2 batched multi-slot decode: read all 40 blocks + lm_head ONCE across M slots!
        auto &  book = engine->front.pool_mut().book;
        int32_t live_req[max_slots]   = {};
        int32_t live_slots[max_slots] = {};
        int32_t live_pos[max_slots]   = {};
        int32_t live_toks[max_slots]  = {};
        sample_params live_samps[max_slots];
        int64_t live_spos[max_slots]  = {};
        int32_t M                     = 0;

        for (int32_t i = 0; i < n; ++i) {
            results[i] = fnfl_step_result{};
            status[i]  = FNFL_OK;
            const int32_t s = slots[i];
            if (!engine->valid_slot(s)) {
                status[i] = FNFL_BAD_REQUEST;
                if (errors) errors[i] = "mnfl_step_joint: invalid slot";
                continue;
            }
            auto & sm = book.slots[static_cast<size_t>(s)];
            auto & sr = engine->slots[static_cast<size_t>(s)];
            if (sr.has_held_result) {
                results[i]         = sr.held_result;
                sr.has_held_result = false;
                continue;
            }
            if (sm.unfed_token < 0) {
                if (sm.pending_token < 0) {
                    status[i] = FNFL_BAD_REQUEST;
                    if (errors) errors[i] = "mnfl_step_joint: slot has no pending token";
                    continue;
                }
                results[i] = emit_initial_pending_token(engine, s);
                continue;
            }

            const int32_t pos = book.held(s);
            live_req[M]         = i;
            live_slots[M]       = s;
            live_pos[M]         = pos;
            live_toks[M]        = sm.unfed_token;
            live_samps[M]       = sr.samp;
            live_samps[M].force = sr.think.forced();
            live_spos[M]        = static_cast<int64_t>(pos + 1);
            ++M;
        }
        if (M == 1) {
            status[live_req[0]] = run_single_step(engine, live_slots[0], results[live_req[0]]);
            if (errors && status[live_req[0]] != FNFL_OK) errors[live_req[0]] = engine->last_error;
            return FNFL_OK;
        }
        if (M >= 2 && M <= 4 && engine->mtp_depth > 0) {
            // /7 Part 3 + : Joint U-User MTP inside zero-recapture CUDA Graphs!
            // U = 2: Depth-3 MTP (B_total = 2 * 4 = 8 exact Volta QPN tile)
            // U = 3..4: Depth-1 MTP (B_total = 3*2 = 6 or 4*2 = 8 exact Volta QPN tile!)
            const int32_t max_d = (M == 2) ? 3 : 1;
            int32_t       cur_depth = max_d;
            for (int32_t u = 0; u < M; ++u) {
                const int32_t s       = live_slots[u];
                const auto &  sm      = book.slots[static_cast<size_t>(s)];
                const auto &  sr      = engine->slots[static_cast<size_t>(s)];
                const int32_t ctx_lim = (sr.n_ctx_limit > 0) ? std::min(sr.n_ctx_limit, book.ctx_per_slot) : book.ctx_per_slot;
                const int32_t rem_max = (sr.max_tokens >= 0) ? std::max<int32_t>(1, sr.max_tokens - sr.generated) : 16;
                const int32_t rem_ctx = std::max<int32_t>(1, ctx_lim - (live_pos[u] + 1));
                const int32_t rem_gen = std::min(rem_max, rem_ctx);
                const int32_t safe_d  = sr.think.safe_spec_depth(max_d);
                int32_t       du      = 0;
                if (sm.mtp_has_h && sm.mtp_cache_valid && live_samps[u].force < 0 &&
                    rem_gen > 1 && live_pos[u] >= 1 + sm.mtp_n_catchup) {
                    du = std::min({engine->mtp_depth, rem_gen - 1, safe_d, max_d});
                }
                cur_depth = std::min(cur_depth, du);
            }
            if (cur_depth == 2) cur_depth = 1;
            if (cur_depth >= 1) {
                const double t_joint0 = engine->now_ms();
                std::string  err;

                // On Depth-3 -> Depth-1 transition (U=1..2 -> U=3..4), sum(W_mtp) could exceed 8.
                // Flush any user with mtp_n_catchup > 1 via KV-only catchup + shift anchor h to index 0!
                int32_t sum_W = 0;
                for (int32_t u = 0; u < M; ++u) {
                    sum_W += book.slots[static_cast<size_t>(live_slots[u])].mtp_n_catchup + 1;
                }
                if (sum_W > 8) {
                    for (int32_t u = 0; u < M; ++u) {
                        const int32_t s  = live_slots[u];
                        auto &        sm = book.slots[static_cast<size_t>(s)];
                        if (sm.mtp_n_catchup > 1) {
                            const int32_t flush_n = sm.mtp_n_catchup;
                            const int32_t flush_p = live_pos[u] - 1 - flush_n;
                            if (!engine->front.run_standalone_mtp_kv_catchup(
                                    s, flush_p, sm.mtp_catchup_toks, flush_n, err, /*shift_anchor_to_0=*/true)) {
                                set_err(engine, err, FNFL_ERROR);
                                for (int32_t k = 0; k < M; ++k) {
                                    status[live_req[k]] = FNFL_ERROR;
                                    if (errors) errors[live_req[k]] = err;
                                }
                                return FNFL_OK;
                            }
                            sm.mtp_n_catchup = 0;
                        }
                    }
                }

                int32_t feed_toks[4][4]   = {};
                int32_t W_mtp[4]          = {};
                int32_t mtp_pos_starts[4] = {};
                for (int32_t u = 0; u < M; ++u) {
                    const auto & sm = book.slots[static_cast<size_t>(live_slots[u])];
                    W_mtp[u]        = sm.mtp_n_catchup + 1;
                    for (int32_t j = 0; j < sm.mtp_n_catchup; ++j) {
                        feed_toks[u][j] = sm.mtp_catchup_toks[j];
                    }
                    feed_toks[u][sm.mtp_n_catchup] = live_toks[u];
                    mtp_pos_starts[u]              = live_pos[u] - 1 - sm.mtp_n_catchup;
                }

                int32_t     draft_toks[4][3]  = {};
                sample_dist draft_dists[4][3] = {};
                if (!engine->front.run_standalone_mtp_draft_jointN(
                        M, live_slots, mtp_pos_starts, feed_toks, W_mtp,
                        cur_depth, live_samps, live_spos, draft_toks, draft_dists, err)) {
                    set_err(engine, err, FNFL_ERROR);
                    for (int32_t u = 0; u < M; ++u) {
                        status[live_req[u]] = FNFL_ERROR;
                        if (errors) errors[live_req[u]] = err;
                    }
                    return FNFL_OK;
                }

                int32_t verify_toks[4][4] = {};
                for (int32_t u = 0; u < M; ++u) {
                    verify_toks[u][0] = live_toks[u];
                    for (int32_t j = 0; j < cur_depth; ++j) {
                        verify_toks[u][1 + j] = draft_toks[u][j];
                    }
                }
                const int32_t W = 1 + cur_depth;
                back_step_out vouts[4][4];
                int32_t       write_slots[4][4] = {};
                if (!engine->front.run_standalone_verify_jointN(
                        M, live_slots, live_pos, verify_toks, W,
                        live_samps, vouts, write_slots, err)) {
                    set_err(engine, err, FNFL_ERROR);
                    for (int32_t u = 0; u < M; ++u) {
                        status[live_req[u]] = FNFL_ERROR;
                        if (errors) errors[live_req[u]] = err;
                    }
                    return FNFL_OK;
                }

                bool any_alive = false;
                for (int32_t u = 0; u < M; ++u) {
                    const int32_t s       = live_slots[u];
                    const int32_t req_i   = live_req[u];
                    auto &        sm      = book.slots[static_cast<size_t>(s)];
                    auto &        sr      = engine->slots[static_cast<size_t>(s)];
                    auto &        res     = results[req_i];
                    const int32_t ctx_lim = (sr.n_ctx_limit > 0) ? std::min(sr.n_ctx_limit, book.ctx_per_slot) : book.ctx_per_slot;
                    ++engine->metrics.rounds;

                    sample_cands ta[4], tb[4];
                    for (int32_t t = 0; t < W; ++t) {
                        ta[t] = vouts[u][t].cands0;
                        tb[t] = vouts[u][t].cands1;
                    }
                    int32_t next_tok = -1;
                    int32_t n_acc    = sample_accept(ta, tb, draft_toks[u], draft_dists[u], cur_depth,
                                                     live_samps[u], live_spos[u], next_tok);

                    bool ended_on_draft = false;
                    for (int32_t j = 0; j < n_acc; ++j) {
                        const int32_t dtok = draft_toks[u][j];
                        const auto    acc  = sr.think.accept(dtok);
                        const int32_t idx  = res.n_tokens++;
                        res.tokens[idx]      = dtok;
                        res.think_add[idx]   = acc.add;
                        res.think_extra[idx] = acc.extra;
                        if (acc.forced) res.think_forced |= (1u << idx);
                        ++sr.generated;

                        const bool d_eog = (!sr.ignore_eos && engine->is_eog(dtok));
                        const bool d_max = (sr.max_tokens >= 0 && sr.generated >= sr.max_tokens);
                        const bool d_ctx = (live_pos[u] + 1 + (j + 1) >= ctx_lim);
                        if (d_eog || d_max || d_ctx) {
                            n_acc          = j + 1;
                            res.end        = true;
                            ended_on_draft = true;
                            break;
                        }
                    }

                    if (!ended_on_draft) {
                        const int32_t f_after = sr.think.forced();
                        if (f_after >= 0) next_tok = f_after;
                        const auto    acc = sr.think.accept(next_tok);
                        const int32_t idx = res.n_tokens++;
                        res.tokens[idx]      = next_tok;
                        res.think_add[idx]   = acc.add;
                        res.think_extra[idx] = acc.extra;
                        if (acc.forced) res.think_forced |= (1u << idx);
                        ++sr.generated;

                        const bool n_eog = (!sr.ignore_eos && engine->is_eog(next_tok));
                        const bool n_max = (sr.max_tokens >= 0 && sr.generated >= sr.max_tokens);
                        const bool n_ctx = (live_pos[u] + 1 + n_acc + 1 >= ctx_lim);
                        res.end          = (n_eog || n_max || n_ctx);

                        book.append(s, verify_toks[u], 1 + n_acc);
                        sm.active_gdp_slot = write_slots[u][n_acc];
                        sm.unfed_token     = next_tok;
                        sm.mtp_has_h       = true;
                        sm.mtp_n_catchup   = n_acc;
                        for (int32_t j = 0; j < n_acc; ++j) {
                            sm.mtp_catchup_toks[j] = draft_toks[u][j];
                        }
                    } else {
                        book.append(s, verify_toks[u], n_acc);
                        sm.active_gdp_slot = write_slots[u][n_acc - 1];
                        sm.unfed_token     = draft_toks[u][n_acc - 1];
                        sm.mtp_has_h       = false;
                        sm.mtp_n_catchup   = 0;
                    }
                    if (!res.end) any_alive = true;

                    res.n_draft                  = cur_depth;
                    res.n_draft_accepted         = n_acc;
                    engine->metrics.drafted_tokens   += cur_depth;
                    engine->metrics.accepted_tokens  += n_acc;
                    engine->metrics.dspark_drafts    += cur_depth;
                    engine->metrics.dspark_accepts   += n_acc;
                }
                const double t_joint1 = engine->now_ms();
                engine->pacer.on_writer_complete(0, t_joint1, t_joint1 - t_joint0, -1.0, engine->active_reader_units());
                if (!any_alive) {
                    engine->pacer.set_group_active(0, false);
                }
                return FNFL_OK;
            }
        }
        if (M > 0) {
            const double  t_joint0 = engine->now_ms();
            std::string   err;
            // flush each MTP-valid slot's pending MTP KV/idx entries BEFORE run_standalone_batch overwrites d_mtp_h[s, 0]!
            if (engine->mtp_depth > 0) {
                for (int32_t m = 0; m < M; ++m) {
                    const int32_t s  = live_slots[m];
                    auto &        sm = book.slots[static_cast<size_t>(s)];
                    if (sm.mtp_has_h && sm.mtp_cache_valid && live_pos[m] >= 1 + sm.mtp_n_catchup) {
                        int32_t feed_toks[4] = {};
                        const int32_t W_mtp  = sm.mtp_n_catchup + 1;
                        for (int32_t j = 0; j < sm.mtp_n_catchup; ++j) {
                            feed_toks[j] = sm.mtp_catchup_toks[j];
                        }
                        feed_toks[sm.mtp_n_catchup] = live_toks[m];
                        const int32_t mtp_pos_start = live_pos[m] - 1 - sm.mtp_n_catchup;
                        if (!engine->front.run_standalone_mtp_kv_catchup(s, mtp_pos_start, feed_toks, W_mtp, err)) {
                            set_err(engine, err, FNFL_ERROR);
                            for (int32_t k = 0; k < M; ++k) {
                                status[live_req[k]] = FNFL_ERROR;
                                if (errors) errors[live_req[k]] = err;
                            }
                            return FNFL_OK;
                        }
                    }
                }
            }
            back_step_out bouts[max_slots];
            if (!engine->front.run_standalone_batch(live_slots, live_pos, live_toks, M, live_samps, live_spos, bouts, err)) {
                set_err(engine, err, FNFL_ERROR);
                for (int32_t m = 0; m < M; ++m) {
                    status[live_req[m]] = FNFL_ERROR;
                    if (errors) errors[live_req[m]] = err;
                }
                return FNFL_OK;
            }
            bool any_alive = false;
            for (int32_t m = 0; m < M; ++m) {
                const int32_t s       = live_slots[m];
                const int32_t req_i   = live_req[m];
                auto &        sm      = book.slots[static_cast<size_t>(s)];
                auto &        sr      = engine->slots[static_cast<size_t>(s)];
                auto &        res     = results[req_i];
                const int32_t ctx_lim = (sr.n_ctx_limit > 0) ? std::min(sr.n_ctx_limit, book.ctx_per_slot) : book.ctx_per_slot;
                ++engine->metrics.rounds;

                const int32_t next_tok = (live_samps[m].force >= 0) ? live_samps[m].force : bouts[m].token;
                const auto    acc      = sr.think.accept(next_tok);
                res.tokens[0]          = next_tok;
                res.n_tokens           = 1;
                res.think_add[0]       = acc.add;
                res.think_extra[0]     = acc.extra;
                res.think_forced       = acc.forced ? 1u : 0u;
                ++sr.generated;
                const bool n_eog = (!sr.ignore_eos && engine->is_eog(next_tok));
                const bool n_max = (sr.max_tokens >= 0 && sr.generated >= sr.max_tokens);
                const bool n_ctx = (live_pos[m] + 2 >= ctx_lim);
                res.end          = (n_eog || n_max || n_ctx);
                if (!res.end) any_alive = true;

                book.append(s, &live_toks[m], 1);
                sm.unfed_token   = next_tok;
                sm.mtp_has_h     = (engine->mtp_depth > 0 && sm.mtp_cache_valid);
                sm.mtp_n_catchup = 0;
            }
            const double t_joint1 = engine->now_ms();
            engine->pacer.on_writer_complete(0, t_joint1, t_joint1 - t_joint0, -1.0, engine->active_reader_units());
            if (!any_alive) {
                engine->pacer.set_group_active(0, false);
            }
        } else {
            engine->pacer.set_group_active(0, false);
        }
        return FNFL_OK;
    }
    for (int32_t i = 0; i < n; ++i) {
        status[i] = run_single_step(engine, slots[i], results[i]);
        if (errors && status[i] != FNFL_OK) errors[i] = engine->last_error;
    }
    return FNFL_OK;
}

bool fnfl_is_split(const fnfl_engine * engine) {
    return engine ? engine->is_split : false;
}

fnfl_status fnfl_step_pipe(fnfl_engine * engine, const int32_t * slots, int32_t n, fnfl_step_result * results,
                           fnfl_status * status, std::string * errors, bool * done) {
    if (!engine || !slots || !results || !status || !done || n <= 0) {
        return set_err(engine, "mnfl_step_pipe: invalid args", FNFL_BAD_REQUEST);
    }
    if (!engine->is_split) {
        const fnfl_status st = fnfl_step_joint(engine, slots, n, results, status, errors);
        for (int32_t i = 0; i < n; ++i) done[i] = true;
        return st;
    }
    for (int32_t i = 0; i < n; ++i) {
        if (!engine->valid_slot(slots[i])) {
            return set_err(engine, "mnfl_step_pipe: invalid slot", FNFL_BAD_REQUEST);
        }
        done[i]    = false;
        status[i]  = FNFL_OK;
        results[i] = fnfl_step_result{};
    }

    std::string err;
    if (!poll_ready_back_reads(engine, err)) {
        return set_err(engine, err, FNFL_ERROR);
    }
    for (int32_t i = 0; i < n; ++i) {
        if (!drain_back_reads_for(engine, slots[i], err)) {
            return set_err(engine, err, FNFL_ERROR);
        }
    }

    auto & book = engine->front.pool_mut().book;
    for (int32_t i = 0; i < n; ++i) {
        const int32_t s  = slots[i];
        auto &        sm = book.slots[static_cast<size_t>(s)];
        auto &        sr = engine->slots[static_cast<size_t>(s)];
        if (sr.has_held_result) {
            results[i]         = sr.held_result;
            sr.has_held_result = false;
            status[i]          = FNFL_OK;
            done[i]            = true;
            continue;
        }
        if (sm.unfed_token < 0) {
            if (sm.pending_token >= 0) {
                results[i] = emit_initial_pending_token(engine, s);
                status[i]  = FNFL_OK;
                done[i]    = true;
            } else {
                status[i] = FNFL_BAD_REQUEST;
                done[i]   = true;
                if (errors) errors[i] = "mnfl_step_pipe: slot has no pending token";
                engine->pipe_sched.leave(s);
            }
        }
    }

    // F2: Do NOT waste a writer turn after flush_pipe_for delivered held_result or Step-1 pending_token!
    // Always register still-alive writers and refill any idle Front->Back pipeline group immediately.
    std::vector<int32_t> active;
    active.reserve(static_cast<size_t>(n));
    for (int32_t i = 0; i < n; ++i) {
        if (done[i] && (results[i].end || status[i] != FNFL_OK)) {
            engine->pipe_sched.leave(slots[i]);
            continue;
        }
        active.push_back(slots[i]);
    }
    engine->pipe_sched.set_writers(active);
    sync_pacer_groups(engine);
    if (active.empty()) {
        return FNFL_OK;
    }

    auto find_req_idx = [&](int32_t s) -> int32_t {
        for (int32_t k = 0; k < n; ++k) {
            if (slots[k] == s) return k;
        }
        return -1;
    };

    bool any_done = false;
    for (int32_t i = 0; i < n; ++i) {
        if (done[i]) { any_done = true; break; }
    }

    // Real 2-group PP2 speculative pipeline turn:
    // 1. Begin every idle group with members (graphed Front verify into dec_buf[g] + non-blocking submit to Back(g)).
    // 2. End in-flight group(s):
    // When NO reader is active: break after 1 group completes (lowest per-turn streaming latency).
    // Part 4: When ANY reader is active AND both groups (0 and 1) are active, complete ONE end for EVERY
    // active group present at the start of fnfl_step_pipe AND re-launch one begin before returning so Node B Back
    // always executes a writer group ahead of its next Back prefill slice!
    const bool reader_active = engine->has_active_reader();
    uint32_t   want_end_mask = 0u;
    for (int32_t g = 0; g < 2; ++g) {
        if (engine->pipe_sched.in_flight(g) || !engine->pipe_sched.group(g).empty()) {
            want_end_mask |= (1u << g);
        }
    }
    const bool two_groups_with_reader = reader_active && (want_end_mask == 3u);
    uint32_t   ended_mask             = 0u;

    for (int32_t guard = 0; guard < 10; ++guard) {
        if (two_groups_with_reader && (ended_mask & want_end_mask) == want_end_mask &&
            (engine->inflight[0].active || engine->inflight[1].active)) {
            break;
        }
        const pipe::action x = engine->pipe_sched.next();
        if (x.a == pipe::act::none) {
            break;
        }
        if (x.a == pipe::act::front_read) {
            // Reads are stepped via fnfl_read_step; advance scheduler turn cleanly.
            engine->pipe_sched.done(x);
            continue;
        }
        if (x.a == pipe::act::begin) {
            const int32_t g   = x.g;
            auto &        inf = engine->inflight[g];
            inf               = pipe_inflight{};

            int32_t live_slots[4] = {};
            int32_t M             = 0;
            for (int32_t s : x.members) {
                if (M >= 4) break;
                const auto & sm = book.slots[static_cast<size_t>(s)];
                if (sm.unfed_token < 0) {
                    const int32_t k = find_req_idx(s);
                    if (k >= 0 && !done[k]) {
                        status[k] = FNFL_BAD_REQUEST;
                        done[k]   = true;
                        if (errors) errors[k] = "mnfl_step_pipe: slot has no unfed token";
                        any_done  = true;
                    }
                    engine->pipe_sched.leave(s);
                    continue;
                }
                live_slots[M++] = s;
                inf.members.push_back(s);
            }
            if (M == 0) {
                continue;
            }

            // Build atomic verify request (does NOT mutate book, think, or generated until finish_pipe_group!).
            inf.vreq = build_split_verify_req(engine, live_slots, M, static_cast<uint8_t>(g));
            int32_t flat_toks[8] = {};
            for (int32_t u = 0; u < M; ++u) {
                for (int32_t t = 0; t < inf.vreq.W; ++t) {
                    flat_toks[u * inf.vreq.W + t] = inf.vreq.verify_toks[u][t];
                }
            }

            const double t_front0 = engine->now_ms();
            const bool   front_ok = engine->front.run_front_verify(
                M, inf.vreq.W, inf.vreq.slots, inf.vreq.pos_starts, flat_toks,
                inf.vreq.read_gdp_slot, inf.vreq.write_gdp_slots,
                engine->leader.dec_buf(g), err);
            const double t_front1 = engine->now_ms();
            bool         send_ok  = false;
            if (front_ok) {
                send_ok = engine->leader.forward_verify_begin(g, inf.vreq, inf.op, err);
            }

            if (!front_ok || !send_ok) {
                set_err(engine, err, FNFL_ERROR);
                for (int32_t s : inf.members) {
                    const int32_t k = find_req_idx(s);
                    if (k >= 0 && !done[k]) {
                        status[k] = FNFL_ERROR;
                        done[k]   = true;
                        if (errors) errors[k] = err;
                        any_done  = true;
                    }
                    engine->pipe_sched.leave(s);
                }
                inf.active = false;
                return FNFL_OK;
            }

            inf.active    = true;
            inf.submit_ms = engine->now_ms();
            engine->pacer.on_front_submit(g, inf.submit_ms, t_front1 - t_front0);
            engine->pipe_sched.done(x);
            if (two_groups_with_reader && (ended_mask & want_end_mask) == want_end_mask) {
                break; // All active groups ended and one group is now re-launched on Back!
            }
            continue;
        }
        if (x.a == pipe::act::end) {
            bool any_conflict = false;
            for (int32_t s : engine->inflight[x.g].members) {
                const int32_t k = find_req_idx(s);
                if (k >= 0 && done[k]) {
                    any_conflict = true;
                    break;
                }
            }
            if (any_conflict) {
                // Keep this newly launched group running asynchronously on Back while the shell streams held results!
                break;
            }
            if (!finish_pipe_group(engine, x.g, slots, n, results, status, done, err)) {
                set_err(engine, err, FNFL_ERROR);
                for (int32_t s : x.members) {
                    const int32_t k = find_req_idx(s);
                    if (k >= 0 && errors) errors[k] = err;
                }
            }
            ended_mask |= (1u << x.g);
            any_done = true;
            if (!two_groups_with_reader) {
                break; // Single-group / no-reader mode: one group completed this turn!
            }
            continue;
        }
    }

    (void) any_done;
    return FNFL_OK;
}

void fnfl_range_push(const char *) {}
void fnfl_range_pop() {}

fnfl_status fnfl_truncate(fnfl_engine * engine, int32_t slot, int32_t n_keep) {
    if (!engine || !engine->valid_slot(slot) || n_keep < 0) {
        return set_err(engine, "mnfl_truncate: invalid args", FNFL_BAD_REQUEST);
    }
    std::string err;
    if (!flush_pipe_for(engine, slot, err)) return set_err(engine, err, FNFL_ERROR);

    const int32_t held = engine->front.pool().book.held(slot);
    engine->slots[static_cast<size_t>(slot)].has_held_result = false;
    if (n_keep >= held) {
        auto & sm        = engine->front.pool_mut().book.slots[static_cast<size_t>(slot)];
        sm.pending_token = -1;
        sm.unfed_token   = -1;
        sm.n_draft       = 0;
        if (engine->is_split && !engine->leader.truncate_slot(slot, n_keep, err)) {
            return set_err(engine, err, FNFL_ERROR);
        }
        return FNFL_OK;
    }
    if (n_keep == 0) {
        if (!reset_both_boxes(engine, slot, err)) {
            return set_err(engine, err, FNFL_ERROR);
        }
        return FNFL_OK;
    }
    int32_t restored_pos = 0;
    if (!restore_checkpoint_both_boxes(engine, slot, n_keep, restored_pos, err)) {
        return set_err(engine, err, FNFL_ERROR);
    }
    return FNFL_OK;
}

std::string fnfl_last_error(const fnfl_engine * engine) {
    return engine ? engine->last_error : std::string();
}

fnfl_status fnfl_slot_tokens(const fnfl_engine * engine, int32_t slot, std::vector<int32_t> & tokens,
                             int32_t & pending) {
    tokens.clear();
    pending = -1;
    if (!engine || !engine->valid_slot(slot)) return FNFL_BAD_REQUEST;
    const auto & sm = engine->front.pool().book.slots[static_cast<size_t>(slot)];
    tokens          = sm.tokens;
    pending         = (sm.unfed_token >= 0) ? sm.unfed_token : sm.pending_token;
    return FNFL_OK;
}

fnfl_status fnfl_test_phase(fnfl_engine * engine, int32_t, int32_t, int32_t, int32_t, std::string & err) {
    err = "mnfl_test_phase: no-op in MNFL";
    (void) engine;
    return FNFL_OK;
}

void fnfl_release(fnfl_engine * engine) {
    if (!engine) return;
    std::string ign;
    (void) flush_pipe_for(engine, -1, ign);
    if (engine->is_split) {
        engine->leader.send_shutdown();
    }
    engine->front.release();
    delete engine;
}

int32_t fnfl_read_begin(fnfl_engine * engine, int32_t slot, const int32_t * tokens, int32_t n_tokens, int32_t n_reuse,
                        int32_t * n_processed) {
    if (!engine || !engine->valid_slot(slot) || (!tokens && n_tokens > 0) || n_tokens < 0 || n_reuse < 0) {
        set_err(engine, "mnfl_read_begin: invalid args", FNFL_BAD_REQUEST);
        return -1;
    }
    std::string err;
    if (has_back_read_for(engine, slot)) {
        if (!drain_back_reads_for(engine, slot, err)) { set_err(engine, err, FNFL_ERROR); return -1; }
    }
    auto & book = engine->front.pool_mut().book;
    if (n_reuse != book.held(slot)) {
        if (!reset_both_boxes(engine, slot, err)) { set_err(engine, err, FNFL_ERROR); return -1; }
        n_reuse = 0;
    }
    if (n_reuse + n_tokens > book.ctx_per_slot) {
        return 1; // context full
    }
    auto & job = engine->slots[static_cast<size_t>(slot)].read;
    if (job.in_chunk && engine->lane0_owner == slot) {
        engine->lane0_owner = -1;
    }
    job        = slot_read_job{};
    job.live   = true;
    job.from   = n_reuse;
    job.tokens.assign(tokens, tokens + n_tokens);
    job.here_units.pause_ms = engine->writer_pause_ms;
    job.back_units.pause_ms = engine->writer_pause_ms;
    book.slots[static_cast<size_t>(slot)].busy = true;
    engine->pipe_sched.read_start(slot);
    if (n_processed) *n_processed = n_tokens;
    return 0;
}

static fnfl_read_status run_read_step_impl(fnfl_engine * engine, int32_t slot, bool paced) {
    if (!engine || !engine->valid_slot(slot)) return FNFL_READ_ERROR;
    auto & job = engine->slots[static_cast<size_t>(slot)].read;
    if (!job.live) return FNFL_READ_ERROR;

    auto release_lane0 = [&]() {
        if (engine->lane0_owner == slot) {
            engine->lane0_owner = -1;
        }
        job.in_chunk        = false;
        job.waiting_pbuf    = false;
        job.chunk_run_whole = false;
        job.blk_cursor      = 0;
        job.chunk_rows      = 0;
    };

    std::string err;
    // 1. Non-blocking FIFO harvest of any already-completed Back prefill chunks (0 ms!).
    if (engine->is_split && !poll_ready_back_reads(engine, err)) {
        set_err(engine, err, FNFL_ERROR);
        release_lane0();
        job.live = false;
        engine->pipe_sched.front_done(slot);
        return FNFL_READ_ERROR;
    }
    if (job.failed) {
        release_lane0();
        job.live = false;
        engine->pipe_sched.front_done(slot);
        return FNFL_READ_ERROR;
    }

    if (job.cancel && !job.in_chunk) {
        if (engine->is_split && has_back_read_for(engine, slot)) {
            if (!drain_back_reads_for(engine, slot, err)) {
                set_err(engine, err, FNFL_ERROR);
                release_lane0();
                job.live = false;
                engine->pipe_sched.front_done(slot);
                return FNFL_READ_ERROR;
            }
        }
        release_lane0();
        job.live = false;
        engine->pipe_sched.front_done(slot);
        return FNFL_READ_CANCELLED;
    }

    const int32_t total = static_cast<int32_t>(job.tokens.size());
    if ((job.front_finished || (engine->is_split ? job.front_cursor : job.cursor) >= total) && !job.in_chunk) {
        if (engine->is_split && has_back_read_for(engine, slot)) {
            return FNFL_READ_FRONT_DONE;
        }
        release_lane0();
        job.live = false;
        engine->pipe_sched.front_done(slot);
        return FNFL_READ_DONE;
    }

    auto & book = engine->front.pool_mut().book;

    // Part 3: Decoupled /Split Prefill Overlap (ZERO flush_pipe_for before/during Front slices!).
    // Node A Front slices blocks 0..21 independently on pf_buf[0..1], saves coupled Front local checkpoints before
    // submitting Chunk k asynchronously via paced_back_chunk_begin, and hands off FNFL_READ_FRONT_DONE on final chunk!
    if (engine->is_split) {
        const int32_t n_front   = engine->front.local_block_count();
        const int32_t rem_front = total - job.front_cursor;

        if (!job.in_chunk) {
            if (engine->lane0_owner >= 0 && engine->lane0_owner != slot) {
                return FNFL_READ_YIELDED;
            }
            const int32_t front_pos  = job.from + job.front_cursor;
            const int32_t chunk_rows = engine->pacer.choose_chunk_rows(front_pos, rem_front, engine->chunk_tokens, paced);
            const bool    is_small   = (engine->pacer.small_read_rows > 0 && rem_front <= engine->pacer.small_read_rows);
            const bool    whole_front = (!paced || is_small);
            const double  t_now      = engine->now_ms();

            pace::slice_plan plan0{};
            int32_t          blk_end = n_front;
            if (whole_front) {
                plan0.blocks    = n_front;
                plan0.run_whole = true;
                plan0.reason    = paced ? pace::slice_reason::small : pace::slice_reason::idle;
            } else {
                plan0   = engine->pacer.plan_slice(t_now, n_front, chunk_rows, /*writers_active=*/true,
                                                   /*is_small_read=*/false, /*for_back=*/false, 0.0);
                blk_end = std::min(n_front, std::max<int32_t>(1, plan0.blocks));
                plan0.blocks = blk_end;
            }

            job.in_chunk        = true;
            job.waiting_pbuf    = false;
            job.chunk_rows      = chunk_rows;
            job.chunk_pos       = front_pos;
            job.chunk_is_last   = (job.front_cursor + chunk_rows == total);
            job.chunk_next_tok  = job.chunk_is_last ? -1 : job.tokens[static_cast<size_t>(job.front_cursor + chunk_rows)];
            job.chunk_run_whole = is_small;
            job.blk_cursor      = 0;
            job.blk_total       = n_front;
            engine->lane0_owner = slot;

            if (!engine->front.run_front_slice_begin(slot, job.chunk_pos,
                                                     job.tokens.data() + job.front_cursor, chunk_rows, err) ||
                !engine->front.run_front_slice_blocks(slot, job.chunk_pos, chunk_rows, 0, blk_end, err)) {
                set_err(engine, err, FNFL_ERROR);
                release_lane0();
                job.live = false;
                engine->pipe_sched.front_done(slot);
                return FNFL_READ_ERROR;
            }
            const double  ms  = engine->now_ms() - t_now;
            const int32_t ran = blk_end;
            engine->pacer.observe_slice(chunk_rows, ran, ms, /*for_back=*/false);
            engine->pacer.account_slice(job.here_units, plan0, chunk_rows, ms, paced);
            job.blk_cursor = blk_end;
            ++job.steps;
            job.groups_done += ran;
            job.service_ms += ms;
            job.longest_step_ms = std::max(job.longest_step_ms, ms);
            job.last_group_ms   = (ran > 0) ? (ms / static_cast<double>(ran)) : -1.0;

            if (job.blk_cursor < n_front) {
                return FNFL_READ_YIELDED;
            }
        } else if (job.blk_cursor < n_front) {
            // Resume Front blocks [job.blk_cursor, n_front) — ZERO flush_pipe_for!
            const int32_t blk_rem = n_front - job.blk_cursor;
            const double  t_now   = engine->now_ms();
            pace::slice_plan plan{};
            int32_t          blk_end = n_front;
            if (!paced) {
                plan.blocks    = blk_rem;
                plan.run_whole = true;
                plan.reason    = pace::slice_reason::idle;
            } else {
                plan        = engine->pacer.plan_slice(t_now, blk_rem, job.chunk_rows, /*writers_active=*/true,
                                                       /*is_small_read=*/false, /*for_back=*/false, 0.0);
                blk_end     = std::min(n_front, job.blk_cursor + std::max<int32_t>(1, plan.blocks));
                plan.blocks = blk_end - job.blk_cursor;
            }
            if (!engine->front.run_front_slice_blocks(slot, job.chunk_pos, job.chunk_rows,
                                                      job.blk_cursor, blk_end, err)) {
                set_err(engine, err, FNFL_ERROR);
                release_lane0();
                job.live = false;
                engine->pipe_sched.front_done(slot);
                return FNFL_READ_ERROR;
            }
            const double  ms  = engine->now_ms() - t_now;
            const int32_t ran = blk_end - job.blk_cursor;
            engine->pacer.observe_slice(job.chunk_rows, ran, ms, /*for_back=*/false);
            engine->pacer.account_slice(job.here_units, plan, job.chunk_rows, ms, paced);
            job.blk_cursor = blk_end;
            ++job.steps;
            job.groups_done += ran;
            job.service_ms += ms;
            job.longest_step_ms = std::max(job.longest_step_ms, ms);
            job.last_group_ms   = (ran > 0) ? (ms / static_cast<double>(ran)) : -1.0;

            if (job.blk_cursor < n_front) {
                return FNFL_READ_YIELDED;
            }
        }

        // Front blocks 0..21 are complete for this chunk -> hand off asynchronously to Node B Back on pf_buf[pbuf]!
        const int32_t pbuf = engine->next_pf_buf & 1;
        if (engine->pf_inflight[pbuf].active) {
            if (!poll_ready_back_reads(engine, err)) {
                set_err(engine, err, FNFL_ERROR);
                release_lane0();
                job.live = false;
                engine->pipe_sched.front_done(slot);
                return FNFL_READ_ERROR;
            }
        }
        if (engine->pf_inflight[pbuf].active) {
            if (paced) {
                // Non-blocking yield while both pf_buf[0..1] are busy on Node B Back: Node A steps writers!
                job.waiting_pbuf = true;
                return FNFL_READ_YIELDED;
            }
            // Lone reader: wait for oldest chunk (and pbuf) in FIFO order to maintain full double-buffered overlap.
            while (engine->pf_inflight[pbuf].active) {
                int32_t oldest = -1;
                for (int32_t b = 0; b < 2; ++b) {
                    if (!engine->pf_inflight[b].active) continue;
                    if (oldest < 0 || engine->pf_inflight[b].submit_seq < engine->pf_inflight[oldest].submit_seq) {
                        oldest = b;
                    }
                }
                if (oldest < 0 || !retire_pf_buf(engine, oldest, err)) {
                    set_err(engine, err, FNFL_ERROR);
                    release_lane0();
                    job.live = false;
                    engine->pipe_sched.front_done(slot);
                    return FNFL_READ_ERROR;
                }
            }
        }

        const int32_t   chunk   = job.chunk_rows;
        const int32_t   pos0    = job.chunk_pos;
        const int32_t   pos_end = pos0 + chunk;
        const bool      is_last = job.chunk_is_last;
        const int32_t * toks    = job.tokens.data() + job.front_cursor;

        boundary_fmt fmt = boundary_fmt::f32;
        if (!engine->front.run_front_slice_finish(chunk, engine->leader.pf_buf(pbuf), fmt, err)) {
            set_err(engine, err, FNFL_ERROR);
            release_lane0();
            job.live = false;
            engine->pipe_sched.front_done(slot);
            return FNFL_READ_ERROR;
        }

        // Coupled Checkpoint Seam (Part 3 & Part 5):
        // Save Front's exact local GDP checkpoint BEFORE Chunk k+1 can mutate Front GDP!
        // Node B Back will save the matching Back GDP+MTP checkpoint when it finishes this chunk (save_ckpt = 1|2).
        const bool    is_anchor_end = is_checkpoint_anchor_pos(pos_end);
        const uint8_t save_ckpt     = is_anchor_end ? 2u : (is_last ? 1u : 0u);
        if (save_ckpt != 0u) {
            const auto & committed_toks = book.slots[static_cast<size_t>(slot)].tokens;
            std::vector<int32_t> exact_prefix;
            exact_prefix.reserve(static_cast<size_t>(pos_end));
            exact_prefix.insert(exact_prefix.end(), committed_toks.begin(), committed_toks.end());
            const int32_t pending_start = job.cursor;
            const int32_t pending_end   = job.front_cursor + chunk;
            if (pending_start <= pending_end && pending_end <= total) {
                exact_prefix.insert(exact_prefix.end(),
                                    job.tokens.begin() + pending_start,
                                    job.tokens.begin() + pending_end);
            }
            if (!engine->front.save_checkpoint_local(slot, pos_end, is_anchor_end, err, &exact_prefix)) {
                set_err(engine, err, FNFL_ERROR);
                release_lane0();
                job.live = false;
                engine->pipe_sched.front_done(slot);
                return FNFL_READ_ERROR;
            }
        }

        auto & sm = book.slots[static_cast<size_t>(slot)];
        auto & sr = engine->slots[static_cast<size_t>(slot)];
        if (pos0 == 0) {
            sm.mtp_cache_valid = true;
        }
        sample_params sp = sr.samp;
        if (is_last) {
            sp.force = sr.think.forced();
        }
        pp_paced_chunk_req preq{};
        preq.pbuf               = pbuf;
        preq.slot               = slot;
        preq.pos_start          = pos0;
        preq.n_tokens           = chunk;
        preq.fmt                = fmt;
        preq.want_logits        = is_last;
        preq.paced              = paced;
        preq.run_whole          = job.chunk_run_whole;
        preq.writer_pause_ms    = engine->writer_pause_ms;
        preq.save_ckpt          = save_ckpt;
        preq.active_writer_mask = engine->active_writer_mask();
        preq.samp               = sp;
        preq.samp_pos           = static_cast<int64_t>(pos_end);
        const bool do_mtp       = (engine->mtp_depth > 0 && sm.mtp_cache_valid);
        if (do_mtp) {
            preq.has_mtp_opts                  = true;
            preq.mtp_opts.prefill_tokens       = toks;
            preq.mtp_opts.next_chunk_first_tok = job.chunk_next_tok;
            preq.mtp_opts.rewrite_prev_mtp_kv  = sm.mtp_rewrite_prev_kv;
            sm.mtp_rewrite_prev_kv             = false;
            if (is_last) {
                preq.mtp_opts.next_draft_depth =
                    compute_prefill_next_draft_depth(engine, slot, pos_end, sp.force);
            }
        }

        auto & pf      = engine->pf_inflight[pbuf];
        pf             = prefill_inflight{};
        pf.submit_seq  = engine->pf_submit_seq++;
        pf.slot        = slot;
        pf.buf_id      = pbuf;
        pf.pos_start   = pos0;
        pf.chunk_len   = chunk;
        pf.total_target = job.from + total;
        pf.is_last     = is_last;
        pf.save_ckpt   = save_ckpt;
        pf.force_tok   = sp.force;
        pf.toks.assign(toks, toks + chunk);
        if (!engine->leader.paced_back_chunk_begin(preq, pf.op, err)) {
            pf = prefill_inflight{};
            set_err(engine, err, FNFL_ERROR);
            release_lane0();
            job.live = false;
            engine->pipe_sched.front_done(slot);
            return FNFL_READ_ERROR;
        }
        pf.active           = true;
        engine->next_pf_buf = pbuf ^ 1;

        job.front_cursor += chunk;
        ++job.front_chunks_done;
        job.last_group_ms = -1.0;
        release_lane0();

        if (is_last) {
            job.front_finished = true;
            engine->pipe_sched.front_done(slot);
            if (!poll_ready_back_reads(engine, err)) {
                set_err(engine, err, FNFL_ERROR);
                return FNFL_READ_ERROR;
            }
            if (!has_back_read_for(engine, slot)) {
                return job.cancel ? FNFL_READ_CANCELLED : FNFL_READ_DONE;
            }
            bool other_work = paced || !engine->pipe_sched.group(0).empty() || !engine->pipe_sched.group(1).empty() ||
                              engine->pipe_sched.in_flight(0) || engine->pipe_sched.in_flight(1);
            if (!other_work) {
                for (int32_t s2 = 0; s2 < static_cast<int32_t>(engine->slots.size()); ++s2) {
                    if (s2 != slot && engine->slots[static_cast<size_t>(s2)].read.live) {
                        other_work = true;
                        break;
                    }
                }
            }
            if (other_work) {
                return FNFL_READ_FRONT_DONE;
            }
            if (!drain_back_reads_for(engine, slot, err)) {
                set_err(engine, err, FNFL_ERROR);
                return FNFL_READ_ERROR;
            }
            return job.cancel ? FNFL_READ_CANCELLED : FNFL_READ_DONE;
        }

        if (job.cancel) {
            if (!drain_back_reads_for(engine, slot, err)) {
                set_err(engine, err, FNFL_ERROR);
                job.live = false;
                engine->pipe_sched.front_done(slot);
                return FNFL_READ_ERROR;
            }
            job.live = false;
            engine->pipe_sched.front_done(slot);
            return FNFL_READ_CANCELLED;
        }
        return FNFL_READ_CHUNK_DONE;
    }

    // Standalone TP2 lone / short-append fast path:
    const int32_t rem_toks = total - job.cursor;
    if (!job.in_chunk && (!paced || rem_toks <= 8)) {
        const double  t0      = engine->now_ms();
        const int32_t chunk   = engine->pacer.choose_chunk_rows(book.held(slot), rem_toks, engine->chunk_tokens, paced);
        const bool    is_last = (job.cursor + chunk == total);
        const int32_t next_t  = is_last ? -1 : job.tokens[static_cast<size_t>(job.cursor + chunk)];

        const int32_t    prev_held = book.held(slot);
        pace::slice_plan plan{};
        if (paced) {
            plan = engine->pacer.plan_slice(t0, engine->front.local_block_count(), chunk,
                                            /*writers_active=*/true, /*is_small_read=*/true);
            plan.blocks    = engine->front.local_block_count();
            plan.run_whole = true;
            plan.reason    = pace::slice_reason::small;
        }
        if (!run_prefill_chunk(engine, slot, job.tokens.data() + job.cursor, chunk, is_last, err, next_t)) {
            set_err(engine, err, FNFL_ERROR);
            release_lane0();
            job.live = false;
            engine->pipe_sched.front_done(slot);
            return FNFL_READ_ERROR;
        }
        const double ms = engine->now_ms() - t0;
        if (paced) {
            engine->pacer.account_slice(job.here_units, plan, chunk, ms, /*writers_active=*/true);
        }
        job.cursor += chunk;
        job.front_cursor = job.cursor;
        ++job.chunks_done;
        ++job.steps;
        ++job.groups_done;
        job.service_ms += ms;
        job.longest_step_ms = std::max(job.longest_step_ms, ms);
        job.last_group_ms   = -1.0;
        if (job.cancel) {
            job.live = false;
            engine->pipe_sched.front_done(slot);
            return FNFL_READ_CANCELLED;
        }
        if (is_last) {
            if (!save_checkpoint_both_boxes(engine, slot, book.held(slot), err)) {
                set_err(engine, err, FNFL_ERROR);
                job.live = false;
                engine->pipe_sched.front_done(slot);
                return FNFL_READ_ERROR;
            }
            ++job.checkpoints;
            job.live = false;
            engine->pipe_sched.front_done(slot);
            return FNFL_READ_DONE;
        }
        if (!maybe_save_milestone_checkpoint(engine, slot, prev_held, book.held(slot), &job.checkpoints, err)) {
            set_err(engine, err, FNFL_ERROR);
            job.live = false;
            engine->pipe_sched.front_done(slot);
            return FNFL_READ_ERROR;
        }
        return FNFL_READ_CHUNK_DONE;
    }

    // Standalone TP2 paced / resumable block-group slicing (/ / / ):
    if (!job.in_chunk) {
        if (engine->lane0_owner >= 0 && engine->lane0_owner != slot) {
            // Another slot currently owns bulk d_streams mid-chunk; yield cleanly until it finishes.
            return FNFL_READ_YIELDED;
        }
        const int32_t chunk_rows = engine->pacer.choose_chunk_rows(book.held(slot), rem_toks, engine->chunk_tokens, paced);
        const int32_t n_blk      = engine->front.local_block_count();
        const bool    is_small   = (engine->pacer.small_read_rows > 0 && rem_toks <= engine->pacer.small_read_rows);
        const double  t_now      = engine->now_ms();
        const auto    plan0      = engine->pacer.plan_slice(t_now, n_blk, chunk_rows, paced, is_small);

        if (plan0.run_whole) {
            const int32_t prev_held = book.held(slot);
            const bool    is_last   = (job.cursor + chunk_rows == total);
            const int32_t next_t    = is_last ? -1 : job.tokens[static_cast<size_t>(job.cursor + chunk_rows)];
            if (!run_prefill_chunk(engine, slot, job.tokens.data() + job.cursor, chunk_rows, is_last, err, next_t)) {
                set_err(engine, err, FNFL_ERROR);
                release_lane0();
                job.live = false;
                engine->pipe_sched.front_done(slot);
                return FNFL_READ_ERROR;
            }
            const double ms = engine->now_ms() - t_now;
            engine->pacer.observe_slice(chunk_rows, n_blk, ms);
            engine->pacer.account_slice(job.here_units, plan0, chunk_rows, ms, paced);
            job.cursor += chunk_rows;
            ++job.chunks_done;
            ++job.steps;
            ++job.groups_done;
            job.service_ms += ms;
            job.longest_step_ms = std::max(job.longest_step_ms, ms);
            job.last_group_ms   = -1.0;
            if (job.cancel) {
                job.live = false;
                engine->pipe_sched.front_done(slot);
                return FNFL_READ_CANCELLED;
            }
            if (is_last) {
                if (!save_checkpoint_both_boxes(engine, slot, book.held(slot), err)) {
                    set_err(engine, err, FNFL_ERROR);
                    job.live = false;
                    engine->pipe_sched.front_done(slot);
                    return FNFL_READ_ERROR;
                }
                ++job.checkpoints;
                job.live = false;
                engine->pipe_sched.front_done(slot);
                return FNFL_READ_DONE;
            }
            if (!maybe_save_milestone_checkpoint(engine, slot, prev_held, book.held(slot), &job.checkpoints, err)) {
                set_err(engine, err, FNFL_ERROR);
                job.live = false;
                engine->pipe_sched.front_done(slot);
                return FNFL_READ_ERROR;
            }
            return FNFL_READ_CHUNK_DONE;
        }

        // Start a sliced bulk chunk owning lane 0 (bulk d_streams preserved across interleaved decode rounds!).
        job.in_chunk       = true;
        job.chunk_rows     = chunk_rows;
        job.chunk_pos      = book.held(slot);
        job.chunk_is_last  = (job.cursor + chunk_rows == total);
        job.chunk_next_tok = job.chunk_is_last ? -1 : job.tokens[static_cast<size_t>(job.cursor + chunk_rows)];
        job.blk_cursor     = 0;
        job.blk_total      = n_blk;
        engine->lane0_owner = slot;

        if (!engine->front.run_standalone_slice_begin(slot, job.chunk_pos,
                                                      job.tokens.data() + job.cursor, chunk_rows, err)) {
            set_err(engine, err, FNFL_ERROR);
            release_lane0();
            job.live = false;
            engine->pipe_sched.front_done(slot);
            return FNFL_READ_ERROR;
        }

        const int32_t blk_end = std::min(job.blk_total, job.blk_cursor + std::max<int32_t>(1, plan0.blocks));
        if (!engine->front.run_standalone_slice_blocks(slot, job.chunk_pos, chunk_rows,
                                                       job.blk_cursor, blk_end, err)) {
            set_err(engine, err, FNFL_ERROR);
            release_lane0();
            job.live = false;
            engine->pipe_sched.front_done(slot);
            return FNFL_READ_ERROR;
        }
        const double  ms  = engine->now_ms() - t_now;
        const int32_t ran = blk_end - job.blk_cursor;
        engine->pacer.observe_slice(chunk_rows, ran, ms);
        engine->pacer.account_slice(job.here_units, plan0, chunk_rows, ms, paced);
        job.blk_cursor = blk_end;
        ++job.steps;
        job.groups_done += ran;
        job.service_ms += ms;
        job.longest_step_ms = std::max(job.longest_step_ms, ms);
        job.last_group_ms   = (ran > 0) ? (ms / static_cast<double>(ran)) : -1.0;

        if (job.blk_cursor < job.blk_total) {
            return FNFL_READ_YIELDED;
        }
    } else {
        // Resume an active sliced chunk from job.blk_cursor.
        const int32_t blk_rem = job.blk_total - job.blk_cursor;
        const double  t_now   = engine->now_ms();
        const auto    plan    = engine->pacer.plan_slice(t_now, blk_rem, job.chunk_rows, paced, /*is_small_read=*/false);
        const int32_t blk_end = std::min(job.blk_total, job.blk_cursor + std::max<int32_t>(1, plan.blocks));
        if (!engine->front.run_standalone_slice_blocks(slot, job.chunk_pos, job.chunk_rows,
                                                       job.blk_cursor, blk_end, err)) {
            set_err(engine, err, FNFL_ERROR);
            release_lane0();
            job.live = false;
            engine->pipe_sched.front_done(slot);
            return FNFL_READ_ERROR;
        }
        const double  ms  = engine->now_ms() - t_now;
        const int32_t ran = blk_end - job.blk_cursor;
        engine->pacer.observe_slice(job.chunk_rows, ran, ms);
        engine->pacer.account_slice(job.here_units, plan, job.chunk_rows, ms, paced);
        job.blk_cursor = blk_end;
        ++job.steps;
        job.groups_done += ran;
        job.service_ms += ms;
        job.longest_step_ms = std::max(job.longest_step_ms, ms);
        job.last_group_ms   = (ran > 0) ? (ms / static_cast<double>(ran)) : -1.0;

        if (job.blk_cursor < job.blk_total) {
            return FNFL_READ_YIELDED;
        }
    }

    // All local blocks of the standalone sliced chunk are complete -> finish chunk, commit, release lane 0!
    const double  t_fin0    = engine->now_ms();
    const int32_t chunk     = job.chunk_rows;
    const bool    is_last   = job.chunk_is_last;
    const int32_t prev_held = book.held(slot);
    auto &        sr        = engine->slots[static_cast<size_t>(slot)];
    sample_params sp        = sr.samp;
    if (is_last) {
        sp.force = sr.think.forced();
    }
    auto & sm = book.slots[static_cast<size_t>(slot)];
    if (job.chunk_pos == 0) {
        sm.mtp_cache_valid = true;
    }
    const bool    do_mtp = (engine->mtp_depth > 0 && sm.mtp_cache_valid);
    back_step_out bout{};
    if (!engine->front.run_standalone_slice_finish(
            slot, job.chunk_pos, job.tokens.data() + job.cursor, chunk, is_last, sp,
            static_cast<int64_t>(job.chunk_pos + chunk), bout, err, do_mtp, job.chunk_next_tok)) {
        set_err(engine, err, FNFL_ERROR);
        release_lane0();
        job.live = false;
        engine->pipe_sched.front_done(slot);
        return FNFL_READ_ERROR;
    }
    const int32_t sampled_tok = bout.token;

    const double fin_ms = engine->now_ms() - t_fin0;
    job.service_ms += fin_ms;
    job.here_units.service_ms += fin_ms;

    book.append(slot, job.tokens.data() + job.cursor, chunk);
    if (is_last) {
        sm.pending_token = (sp.force >= 0) ? sp.force : sampled_tok;
        sm.unfed_token   = -1;
        if (engine->mtp_depth > 0 && sm.mtp_cache_valid) {
            sm.mtp_has_h     = true;
            sm.mtp_n_catchup = 0;
        }
    }
    job.cursor += chunk;
    ++job.chunks_done;
    job.last_group_ms = -1.0;
    release_lane0();

    if (job.cancel) {
        job.live = false;
        engine->pipe_sched.front_done(slot);
        return FNFL_READ_CANCELLED;
    }
    if (is_last) {
        if (!save_checkpoint_both_boxes(engine, slot, book.held(slot), err)) {
            set_err(engine, err, FNFL_ERROR);
            job.live = false;
            engine->pipe_sched.front_done(slot);
            return FNFL_READ_ERROR;
        }
        ++job.checkpoints;
        job.live = false;
        engine->pipe_sched.front_done(slot);
        return FNFL_READ_DONE;
    }
    if (!maybe_save_milestone_checkpoint(engine, slot, prev_held, book.held(slot), &job.checkpoints, err)) {
        set_err(engine, err, FNFL_ERROR);
        job.live = false;
        engine->pipe_sched.front_done(slot);
        return FNFL_READ_ERROR;
    }
    return FNFL_READ_CHUNK_DONE;
}

fnfl_read_status fnfl_read_step(fnfl_engine * engine, int32_t slot, int32_t, fnfl_read_mode mode) {
    return run_read_step_impl(engine, slot, mode == FNFL_READ_WRITERS);
}

bool fnfl_writer_pause_valid(int64_t pause_ms) {
    return pause_ms >= 10 && pause_ms <= 1000;
}

bool fnfl_set_writer_pause(fnfl_engine * engine, int32_t pause_ms) {
    if (!engine || !fnfl_writer_pause_valid(pause_ms)) return false;
    engine->writer_pause_ms = pause_ms;
    engine->pacer.set_pause_ms(pause_ms);
    if (engine->is_split) {
        std::string err;
        if (!flush_pipe_for(engine, -1, err) || !engine->leader.set_writer_pause(pause_ms, err)) {
            set_err(engine, err, FNFL_ERROR);
            return false;
        }
    }
    return true;
}

int32_t fnfl_writer_pause(const fnfl_engine * engine) {
    return engine ? engine->writer_pause_ms : 0;
}

void fnfl_set_prompt_graphs(bool on) { g_prompt_graphs = on; }
bool fnfl_prompt_graphs() { return g_prompt_graphs; }

fnfl_read_status fnfl_read_step_paced(fnfl_engine * engine, int32_t slot) {
    return run_read_step_impl(engine, slot, /*paced=*/true);
}

bool fnfl_pace_last(const fnfl_engine * engine, fnfl_pace_report & out) {
    out = fnfl_pace_report{};
    if (!engine || !engine->pacer.has_last_report) return false;
    out = engine->pacer.last_report;
    return true;
}

bool fnfl_read_prefetch(fnfl_engine *, int32_t, int32_t) { return true; }
bool fnfl_resident_tp(const fnfl_engine *) { return true; }
bool fnfl_read_ready(fnfl_engine * engine, int32_t slot) {
    if (!engine || !engine->valid_slot(slot)) return true;
    for (int32_t b = 0; b < 2; ++b) {
        if (engine->pf_inflight[b].active && engine->pf_inflight[b].slot == slot) {
            if (!engine->leader.back_chunk_ready(engine->pf_inflight[b].op)) {
                return false;
            }
        }
    }
    return true;
}

fnfl_read_status fnfl_read_poll(fnfl_engine * engine, int32_t slot) {
    if (!engine || !engine->valid_slot(slot)) return FNFL_READ_ERROR;
    auto &      job = engine->slots[static_cast<size_t>(slot)].read;
    std::string err;
    if (engine->is_split && !poll_ready_back_reads(engine, err)) {
        set_err(engine, err, FNFL_ERROR);
        return FNFL_READ_ERROR;
    }
    if (job.failed) return FNFL_READ_ERROR;
    if (has_back_read_for(engine, slot) || job.live) return FNFL_READ_FRONT_DONE;
    return job.cancel ? FNFL_READ_CANCELLED : FNFL_READ_DONE;
}

void fnfl_read_cancel(fnfl_engine * engine, int32_t slot) {
    if (engine && engine->valid_slot(slot)) {
        auto & job = engine->slots[static_cast<size_t>(slot)].read;
        job.cancel = true;
        if (!job.in_chunk && engine->lane0_owner == slot) {
            engine->lane0_owner = -1;
        }
    }
}

bool fnfl_read_info(const fnfl_engine * engine, int32_t slot, fnfl_read_report & info) {
    info = fnfl_read_report{};
    if (!engine || !engine->valid_slot(slot)) return false;
    const auto &  job      = engine->slots[static_cast<size_t>(slot)].read;
    const int32_t n_tok    = static_cast<int32_t>(job.tokens.size());
    const int32_t cur_prog = engine->is_split ? job.front_cursor : job.cursor;
    const int32_t rem      = std::max<int32_t>(0, n_tok - cur_prog);
    info.live              = job.live;
    info.cancel            = job.cancel;
    info.total             = job.from + n_tok;
    info.from              = job.from;
    info.committed         = job.from + cur_prog;
    info.chunk             = engine->is_split ? job.front_chunks_done : job.chunks_done;
    info.chunks            = (n_tok + engine->chunk_tokens - 1) / engine->chunk_tokens;
    info.next_rows         = job.in_chunk ? job.chunk_rows : std::min(rem, engine->chunk_tokens);
    info.in_chunk        = job.in_chunk;
    info.lane            = job.in_chunk ? 0 : -1;
    info.group           = job.blk_cursor;
    info.groups          = job.blk_total;
    info.layers          = job.blk_total;
    info.groups_done     = job.groups_done;
    info.chunks_done     = job.chunks_done;
    info.steps           = job.steps;
    info.checkpoints     = job.checkpoints;
    info.service_ms      = job.service_ms;
    info.longest_step_ms = job.longest_step_ms;
    info.last_group_ms   = job.last_group_ms;
    info.here            = job.here_units;
    info.back            = job.back_units;
    return true;
}

bool    fnfl_set_read_group(fnfl_engine *, int32_t) { return true; }
int32_t fnfl_lane_rows(const fnfl_engine * e, int32_t lane) { return (e && lane == 0) ? e->chunk_tokens : 0; }
int32_t fnfl_lane_owner(const fnfl_engine * e, int32_t lane) { return (e && lane == 0) ? e->lane0_owner : -1; }

fnfl_status fnfl_release_slot(fnfl_engine * engine, int32_t slot) {
    if (!engine || !engine->valid_slot(slot)) return FNFL_BAD_REQUEST;
    std::string ign;
    (void) flush_pipe_for(engine, slot, ign);
    engine->pipe_sched.leave(slot);
    sync_pacer_groups(engine);
    engine->front.pool_mut().book.slots[static_cast<size_t>(slot)].busy = false;
    engine->slots[static_cast<size_t>(slot)].has_held_result            = false;
    auto & job = engine->slots[static_cast<size_t>(slot)].read;
    job.live     = false;
    job.in_chunk = false;
    if (engine->lane0_owner == slot) {
        engine->lane0_owner = -1;
    }
    return FNFL_OK;
}

fnfl_status fnfl_set_pos_offset(fnfl_engine * engine, int32_t slot, int32_t off) {
    if (!engine || !engine->valid_slot(slot)) return FNFL_BAD_REQUEST;
    engine->front.pool_mut().book.slots[static_cast<size_t>(slot)].pos_offset = off;
    return FNFL_OK;
}

int32_t fnfl_slot_held(const fnfl_engine * engine, int32_t slot) {
    if (!engine || !engine->valid_slot(slot)) return 0;
    return engine->front.pool().book.held(slot);
}

bool fnfl_pool(const fnfl_engine * engine, fnfl_pool_report & out) {
    out = fnfl_pool_report{};
    if (!engine) return false;
    const auto & p     = engine->front.pool();
    out.on             = true;
    out.pages          = p.n_slots * p.ctx_per_slot;
    out.page_cells     = 1;
    out.capacity_cells = static_cast<int64_t>(p.n_slots) * p.ctx_per_slot;
    int32_t used       = 0;
    for (int32_t i = 0; i < p.n_slots && i < 8; ++i) {
        out.mapped[i] = p.book.held(i);
        out.busy[i]   = p.book.slots[static_cast<size_t>(i)].busy;
        used += out.mapped[i];
    }
    out.free_pages = std::max<int32_t>(0, out.pages - used);
    return true;
}

bool fnfl_metrics(const fnfl_engine * engine, fnfl_dsfl_metrics & out) {
    out = fnfl_dsfl_metrics{};
    if (!engine) return false;
    out = engine->metrics;
    if (engine->front.pool().kv_host) {
        kernels::kv_cache_stats ks{};
        std::string ignore_err;
        if (engine->front.read_kv_cache_stats(ks, ignore_err)) {
            out.kv_cache_lookups   = static_cast<int64_t>(ks.lookups);
            out.kv_cache_hits      = static_cast<int64_t>(ks.hits);
            out.kv_cache_misses    = static_cast<int64_t>(ks.misses);
            out.kv_cache_overflows = static_cast<int64_t>(ks.overflows);
        }
    }
    return true;
}

void fnfl_trace_sink(void (*)(const char *)) {}
void fnfl_trace_writers(uint64_t) {}

int32_t fnfl_image_token() { return 10; }

fnfl_image * fnfl_image_prepare(const uint8_t *, size_t, const fnfl_image_limits &, fnfl_image_info &,
                                std::string & err) {
    err = "MNFL: vision not built yet (M4)";
    return nullptr;
}
void fnfl_image_free(fnfl_image *) {}
bool fnfl_vision(const fnfl_engine *) { return false; }

fnfl_status fnfl_prefill_images(fnfl_engine * engine, int32_t slot, const int32_t * tokens, int32_t n_tokens,
                                int32_t n_reuse, const fnfl_prompt_image *, int32_t n_images, int32_t * n_processed,
                                fnfl_progress progress, void * user) {
    if (n_images == 0) {
        return fnfl_prefill(engine, slot, tokens, n_tokens, n_reuse, n_processed, progress, user);
    }
    return set_err(engine, "MNFL: vision not built yet (M4)", FNFL_NOT_BUILT);
}

int32_t fnfl_read_begin_images(fnfl_engine * engine, int32_t slot, const int32_t * tokens, int32_t n_tokens,
                               int32_t n_reuse, const fnfl_prompt_image *, int32_t n_images, int32_t * n_processed) {
    if (n_images == 0) {
        return fnfl_read_begin(engine, slot, tokens, n_tokens, n_reuse, n_processed);
    }
    set_err(engine, "MNFL: vision not built yet (M4)", FNFL_NOT_BUILT);
    return -1;
}
