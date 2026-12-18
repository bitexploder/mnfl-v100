#pragma once

// MNFL PP2 Leader <-> Follower wire transport over fn/xchg/link (UCX RoCE / TCP).
// Part 3: Strictly isolated dec_buf_[2] (kind::boundary, ~300 KiB) vs pf_buf_[2] (kind::prompt)
// for true decoupled /split prefill overlap with zero decode/prefill buffer aliasing.
// Pure C++17 (ZERO <cuda_*.h> includes).

#include "fn/fnfl.h"
#include "fn/mnfl/config.h"
#include "fn/mnfl/kernels/sample.h"
#include "fn/mnfl/runtime/stage_runner.h"
#include "fn/xchg/link.h"

#include <cstdint>
#include <functional>
#include <string>
#include <type_traits>

namespace fn::mnfl::runtime {

enum class pp_op : uint32_t {
    forward                 = 1,
    reset_slot              = 2,
    truncate_slot           = 3,
    shutdown                = 4,
    forward_batch           = 5,  // Multi-slot M=1..8 batched decode (1 token/slot)
    save_checkpoint         = 6,  // Trap B: snapshot GDP state (+ 12 KiB d_mtp_h) at exact committed pos
    restore_checkpoint      = 7,  // Trap B: restore GDP state (+ 12 KiB d_mtp_h) at exact checkpoint pos
    set_writer_pause        = 8,  // forward --fnfl-writer-pause-ms / POST /props tu.writer_pause_ms to follower
    forward_verify          = 9,  // single-round-trip graphed verify + sample_accept + eager-on-Back MTP draft
    back_slice_begin_blocks = 10, // F2 legacy: send pf_buf(0) + unpack + run Back [0, blk_end)
    back_slice_blocks       = 11, // F2 legacy: control-only RPC running Back [blk_begin, blk_end)
    back_slice_finish       = 12, // F2 legacy: optional prefill_tokens + run_back_slice_finish + eager MTP
    paced_back_chunk        = 13, // Part 3: decoupled async Back prefill chunk on pf_buf[pbuf] (kind::prompt)
};

struct pp_forward_mtp_opts {
    const int32_t * prefill_tokens       = nullptr; // if non-null, T int32 token IDs packed after boundary payload
    int32_t         next_chunk_first_tok = -1;      // >= 0 for intermediate prefill chunk, -1 for last chunk
    int32_t         next_draft_depth     = 0;       // 0..3 eager-on-Back MTP draft depth after final prefill chunk
    bool            rewrite_prev_mtp_kv  = false;   // rewrite mtp_cache[pos_start - 1] after checkpoint restore
};

struct pp_paced_chunk_req {
    int32_t             pbuf               = 0;     // 0 or 1 (which pf_buf_ holds packed boundary)
    int32_t             slot               = 0;
    int32_t             pos_start          = 0;
    int32_t             n_tokens           = 0;
    boundary_fmt        fmt                = boundary_fmt::f16_e8m0;
    bool                want_logits        = false;
    bool                paced              = false;
    bool                run_whole          = false; // small-read whole-stage fast path
    int32_t             writer_pause_ms    = 100;
    uint8_t             save_ckpt          = 0;     // 0=none, 1=turn_end, 2=anchor
    uint8_t             active_writer_mask = 0;     // bit g set if writer group g is active
    sample_params       samp{};
    int64_t             samp_pos           = 0;
    pp_forward_mtp_opts mtp_opts{};
    bool                has_mtp_opts       = false;
};

struct pp_verify_req {
    int32_t       M                     = 0; // 1..4 users in group
    int32_t       W                     = 1; // 1, 2, or 4 (M * W <= 8; cur_depth = W - 1)
    int32_t       mtp_depth_cap         = 0; // engine->mtp_depth (0..3)
    uint8_t       group_id              = 0; // pipeline group 0 or 1 (Part 4)
    int32_t       slots[4]              = {};
    int32_t       pos_starts[4]         = {};
    int32_t       verify_toks[4][4]     = {}; // [u][0] = unfed_tok, [u][1..W-1] = draft_toks
    int32_t       read_gdp_slot[4]      = {};
    int32_t       write_gdp_slots[4][4] = {};
    sample_params samps[4]{};
    int64_t       samp_pos[4]           = {};
    int32_t       rem_gen[4]            = {}; // exact max tokens allowed to be emitted on this step (>= 1)
    uint8_t       stop_on_eos[4]        = {};
    uint8_t       next_draft_max[4]     = {}; // 0..3 max safe eager draft depth for round k+1
    uint8_t       n_eog                 = 0;
    int32_t       eog_ids[8]            = {};
};

struct wire_ctrl {
    uint32_t op           = 0;
    uint32_t seq_id       = 0;
    int32_t  slot         = 0; // single-slot op (or M for forward_batch / forward_verify)
    int32_t  pos_start    = 0;
    int32_t  n_tokens     = 0;
    int32_t  want_logits  = 0;
    uint8_t  bnd_fmt             = 0; // boundary_fmt (0=f32, 1=f16_e8m0)
    uint8_t  buf_id              = 0; // 0 or 1 (dec_buf id for verify/batch, pbuf id for paced_back_chunk)
    uint8_t  mtp_prefill_cache   = 0; // 1 => T int32 token IDs follow boundary payload
    uint8_t  rewrite_prev_mtp_kv = 0; // 1 => refresh mtp_cache[pos_start - 1] before overwriting d_mtp_h
    uint8_t  group_id            = 0; // Part 4: writer group 0|1
    uint8_t  paced               = 0; // Part 3: 1 if paced beside active writers
    uint8_t  run_whole           = 0; // Part 3: 1 if small-read whole-stage
    uint8_t  save_ckpt           = 0; // Part 3/5: 0=none, 1=turn_end, 2=anchor
    uint8_t  active_writer_mask  = 0; // Part 3: live writer group bitmask
    int32_t  writer_pause_ms     = 100; // P (ms) forwarded to Back
    int32_t  blk_begin           = 0;   // F2: Back slice block range [blk_begin, blk_end)
    int32_t  blk_end             = 0;
    int32_t  next_chunk_first_tok = -1;
    uint8_t  next_draft_depth    = 0; // 0..3 eager-on-Back draft depth at end of prefill
    uint8_t  n_eog               = 0; // 0..8 EOG token IDs in eog_ids
    uint8_t  verify_W            = 1; // 1, 2, or 4 for forward_verify
    uint8_t  mtp_depth_cap       = 0; // 0..3
    int32_t  eog_ids[8]          = {};
    // Per-slot arrays (entry [0] used for single-slot forward; [0..M-1] for forward_batch / forward_verify)
    int32_t  slots[max_slots]       = {};
    int32_t  pos_starts[max_slots]  = {};
    float    temperature[max_slots] = {};
    int32_t  top_k[max_slots]       = {};
    float    top_p[max_slots]       = {};
    float    min_p[max_slots]       = {};
    uint64_t seed[max_slots]        = {};
    uint64_t request[max_slots]     = {};
    int32_t  force[max_slots]       = {-1, -1, -1, -1, -1, -1, -1, -1};
    int64_t  samp_pos[max_slots]    = {};
    // forward_verify per-user metadata (up to 4 users per group)
    int32_t  verify_toks[4][4]      = {};
    int32_t  read_gdp_slot[4]       = {};
    int32_t  write_gdp_slots[4][4]  = {};
    int32_t  rem_gen[4]             = {};
    uint8_t  stop_on_eos[4]         = {};
    uint8_t  next_draft_max[4]      = {};
};

struct wire_reply {
    int32_t         status        = 0; // 0 = ok, <0 = error
    int32_t         token         = -1;
    float           best_logit    = 0.0f;
    int32_t         nonfinite     = 0;
    int32_t         n_draft       = 0; // 0..3 eager-on-Back drafts after final prefill chunk
    int32_t         draft_toks[3] = {-1, -1, -1};
    fnfl_read_units back_units{}; // Part 3: real Back pacing & GPU service telemetry
};

static_assert(std::is_trivially_copyable_v<wire_reply>, "wire_reply must be trivially copyable");

struct wire_batch_reply {
    int32_t    n      = 0;
    int32_t    status = 0;
    float      gpu_ms = 0.0f; // Part 4: true Node B Back GPU execution ms
    int32_t    pad_   = 0;
    wire_reply r[max_slots];
};

struct wire_verify_slot_reply {
    int32_t status             = 0;
    int32_t n_acc              = 0; // 0..cur_depth accepted draft tokens
    int32_t hit_end            = 0; // 1 if accepted draft or next_tok hit EOG / rem_gen
    int32_t next_tok           = -1; // bonus/resampled token (or -1 if ended on accepted draft)
    int32_t next_n_draft       = 0; // 0..3 eager-on-Back drafts for next round
    int32_t next_draft_toks[3] = {-1, -1, -1};
    float   best_logit         = 0.0f;
    int32_t nonfinite          = 0;
};

static_assert(sizeof(wire_verify_slot_reply) == 40, "wire_verify_slot_reply must be 40 bytes");

struct wire_verify_reply {
    int32_t                n      = 0;
    int32_t                status = 0;
    float                  gpu_ms = 0.0f; // Part 4: true Node B Back GPU verify+draft execution ms
    int32_t                pad_   = 0;
    wire_verify_slot_reply r[4];
};

static_assert(sizeof(wire_verify_reply) == 176, "wire_verify_reply must be 176 bytes");

// Helper exposed for unit testing X-HELLO model tag formatting & protocol digest.
std::string  make_pp_hello_model_tag(bool fp8_kv, int32_t ctx_slot);
const char * pp_protocol_digest();

// Caller-owned in-flight handle (must stay pinned at fixed address until forward_end / paced_back_chunk_end!).
struct pp_inflight_op {
    wire_ctrl         ctrl{};
    wire_reply        rep{};
    wire_batch_reply  brep{};
    wire_verify_reply vrep{};
    int32_t           ctrl_op   = -1;
    int32_t           bnd_op    = -1;
    int32_t           rep_op    = -1;
    int32_t           buf_id    = 0;
    bool              is_batch  = false;
    bool              is_verify = false;
    bool              is_paced  = false;
    bool              live      = false;
};

// Leader (Front box on Node A) client talking to Back box on Node B.
class pp_leader {
  public:
    static constexpr int32_t num_bufs = 2;

    pp_leader() = default;
    ~pp_leader() { close(); }
    pp_leader(const pp_leader &) = delete;
    pp_leader & operator=(const pp_leader &) = delete;

    // host_only=true allocates standard aligned host RAM (for CPU-only TCP loopback tests with CUDA_VISIBLE_DEVICES="").
    bool connect(const std::string & addr, uint16_t port, int32_t pp_split, int32_t n_slots,
                 int32_t ctx_slot, int32_t max_chunk, bool fp8_kv, std::string & err, bool host_only = false);
    void close();

    // Isolated decode boundary buffers (kind::boundary, ~300 KiB each, strictly for T <= 8 decode/verify).
    void * dec_buf(int32_t buf_id = 0) const { return dec_buf_[buf_id & 1]; }
    size_t dec_capacity() const { return dec_bytes_; }

    // Isolated prefill boundary buffers (kind::prompt, boundary_buffer_capacity(max_chunk) each).
    void * pf_buf(int32_t pbuf = 0) const { return pf_buf_[pbuf & 1]; }
    size_t pf_capacity() const { return pf_bytes_; }

    // Legacy alias (returns pf_buf for prefill callers; decode callers should use dec_buf!).
    void * boundary_buf(int32_t buf_id = 0) const { return pf_buf_[buf_id & 1]; }
    size_t boundary_capacity() const { return pf_bytes_; }

    // Synchronous single-slot forward of T boundary rows placed in pf_buf(0).
    bool forward(int32_t slot, int32_t pos_start, int32_t T, boundary_fmt fmt, bool want_logits,
                 const sample_params & samp, int64_t samp_pos, wire_reply & rep, std::string & err,
                 const pp_forward_mtp_opts * mtp_opts = nullptr);

    // Non-blocking async two-phase submit + wait on pf_buf(buf_id).
    bool forward_begin(int32_t buf_id, int32_t slot, int32_t pos_start, int32_t T, boundary_fmt fmt,
                       bool want_logits, const sample_params & samp, int64_t samp_pos,
                       pp_inflight_op & op, std::string & err,
                       const pp_forward_mtp_opts * mtp_opts = nullptr);

    // Part 3: Non-blocking decoupled paced Back prefill chunk on pf_buf(req.pbuf) (kind::prompt + step group=1).
    bool paced_back_chunk_begin(const pp_paced_chunk_req & req, pp_inflight_op & op, std::string & err);
    bool back_chunk_ready(const pp_inflight_op & op) const { return inflight_ready(op); }
    bool paced_back_chunk_end(pp_inflight_op & op, std::string & err) { return forward_end(op, err); }

    // Non-blocking async multi-slot batch submit on dec_buf(buf_id) (M = 1..8 distinct slots, 1 token/slot).
    bool forward_batch_begin(int32_t buf_id, uint8_t group_id, const int32_t * slots, const int32_t * pos_starts,
                             int32_t M, boundary_fmt fmt, const sample_params * samps, const int64_t * samp_pos,
                             pp_inflight_op & op, std::string & err);

    // /10: Non-blocking single-round-trip speculative verify on dec_buf(buf_id) (M=1..4, M*W<=8).
    bool forward_verify_begin(int32_t buf_id, const pp_verify_req & req, pp_inflight_op & op, std::string & err);

    bool forward_end(pp_inflight_op & op, std::string & err);
    bool inflight_ready(const pp_inflight_op & op) const;

    // Legacy F2 synchronous Back-slice RPCs (on pf_buf(0)).
    bool back_slice_begin_blocks(int32_t slot, int32_t pos_start, int32_t T, boundary_fmt fmt, int32_t blk_end,
                                 std::string & err);
    bool back_slice_blocks(int32_t slot, int32_t pos_start, int32_t T, int32_t blk_begin, int32_t blk_end,
                           std::string & err);
    bool back_slice_finish(int32_t slot, int32_t pos_start, int32_t T, bool want_logits,
                           const sample_params & samp, int64_t samp_pos, wire_reply & rep, std::string & err,
                           const pp_forward_mtp_opts * mtp_opts = nullptr);

    bool reset_slot(int32_t slot, std::string & err);
    bool truncate_slot(int32_t slot, int32_t n_keep, std::string & err);
    bool save_checkpoint(int32_t slot, int32_t pos, std::string & err);
    bool restore_checkpoint(int32_t slot, int32_t pos, std::string & err);
    bool set_writer_pause(int32_t pause_ms, std::string & err);
    void send_shutdown();

    const std::string & transport() const { return link_.transport(); }

  private:
    fn::xchg::link::link link_;
    void *               dec_buf_[num_bufs] = {nullptr, nullptr};
    void *               pf_buf_[num_bufs]  = {nullptr, nullptr};
    size_t               dec_bytes_         = 0;
    size_t               pf_bytes_          = 0;
    uint32_t             seq_               = 1;
    bool                 connected_         = false;
    bool                 host_only_         = false;
};

// Pure-C++ follower execution hooks (used by both production pp_follower_serve and CPU-only TCP loopback tests!).
struct pp_follower_hooks {
    int32_t pp_split   = default_pp_split;
    int32_t n_slots    = 1;
    int32_t ctx_slot   = 8192;
    int32_t max_chunk  = 2048;
    bool    fp8_kv     = true;
    bool    use_graphs = true;
    int32_t n_back_blk = n_blocks - default_pp_split;
    bool    host_only  = false;

    std::function<bool(int32_t, std::string &)> reset_slot;
    std::function<bool(int32_t, int32_t, bool &, std::string &)> truncate_slot;
    std::function<bool(int32_t, int32_t, bool, std::string &)> save_checkpoint_local;
    std::function<bool(int32_t, int32_t, std::string &)> restore_checkpoint;
    std::function<bool(int32_t, int32_t, int32_t, const void *, boundary_fmt, bool, const sample_params &, int64_t,
                       back_step_out &, std::string &, const int32_t *, bool, int32_t, bool)>
        run_back;
    std::function<bool(int32_t, const void *, boundary_fmt, std::string &)> run_back_slice_begin;
    std::function<bool(int32_t, int32_t, int32_t, int32_t, int32_t, std::string &)> run_back_slice_blocks;
    std::function<bool(int32_t, int32_t, const int32_t *, int32_t, bool, const sample_params &, int64_t, bool,
                       int32_t, bool, back_step_out &, std::string &)>
        run_back_slice_finish;
    std::function<bool(const int32_t *, const int32_t *, int32_t, const void *, boundary_fmt, const sample_params *,
                       const int64_t *, back_step_out *, std::string &)>
        run_back_batch;
    std::function<bool(const wire_ctrl &, const void *, wire_verify_reply &, std::string &)> run_verify_full;
    std::function<bool(const wire_ctrl &, const sample_params &, bool, wire_reply &, std::string &)>
        run_post_prefill_mtp;
};

// Generic decoupled follower serve loop (real fn::xchg::link + back_choice + dec_buf_[2]/pf_buf_[2] + back_pacer).
bool pp_follower_serve_with_hooks(const pp_follower_hooks & hooks, const std::string & listen_addr, uint16_t port,
                                  std::string & err);

// Production Follower (Back box on Node B) blocking serve loop until X-CTRL shutdown or peer close.
bool pp_follower_serve(stage_runner & back, const std::string & listen_addr, uint16_t port, std::string & err);

} // namespace fn::mnfl::runtime
