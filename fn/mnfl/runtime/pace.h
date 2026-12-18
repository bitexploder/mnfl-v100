#pragma once

// Part 2: Deadline-based sub-chunk reader/writer pacing scheduler (/ / ).
// Pure C++17 (ZERO <cuda_*.h> includes, host-local timestamps only, deterministic fake-clock testable).

#include "fn/fnfl.h"

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace fn::mnfl::runtime::pace {

static constexpr int32_t max_groups = 2;

// Part 3: Back-box command-arrival priority helper (mirrors FNFL pace::back_choice).
enum class back_next : int32_t {
    wait      = 0,
    command   = 1,
    idle_unit = 2,
};

inline back_next back_choice(bool cmd_ready, bool has_reads, bool hold_reads = false) {
    if (cmd_ready) return back_next::command;
    if (has_reads && !hold_reads) return back_next::idle_unit;
    return back_next::wait;
}

enum class slice_reason : int32_t {
    none     = 0,
    budgeted = 1,
    minimum  = 2,
    small    = 3,
    idle     = 4,
};

struct group_state {
    bool         active         = false;
    double       last_c_ms      = -1.0; // locally observed last writer completion timestamp C
    double       in_flight_e_ms = -1.0; // split Front: locally observed Back submit timestamp E
    bool         back_in_flight = false;
    double       f_hat_ms       = -1.0; // EWMA of local Front (or standalone) writer pass ms
    double       b_hat_ms       = -1.0; // EWMA of local Back writer pass ms (split only)
    slice_reason last_reason    = slice_reason::none;
};

struct slice_plan {
    int32_t          blocks        = 1;
    bool             known         = false;
    bool             zero_budget   = false;
    bool             budget_miss   = false;
    bool             run_whole     = false;
    double           budget_ms     = -1.0;
    double           slack_ms      = 0.0;
    double           pred_ms       = 0.0;
    double           pred_blk_ms   = 0.0;
    int32_t          tight_group   = -1;
    const char *     phase         = "none";
    double           since_c_ms    = -1.0;
    double           f_ms          = -1.0;
    double           b_ms          = -1.0;
    slice_reason     reason        = slice_reason::none;
    const char *     why           = "";
};

struct state {
    int32_t          pause_ms        = 100;  // P (ms), range 10..1000
    int32_t          small_read_rows = 256;
    bool             is_split        = false;
    bool             is_back         = false;
    group_state      groups[max_groups]{};
    // Learned prefill cost model: ms per block per 1024 rows (plus fixed per-block launch floor).
    // Separate Back estimator avoids lighter Front blocks underestimating deeper Back MQA + RoCE slices (F2).
    double           blk_ms_per_1024      = 4.5;  // conservative SM70 TP2 prior (~180 ms / 40 blocks @ 1024 rows)
    double           back_blk_ms_per_1024 = 9.0;  // conservative Back stage prior (includes deeper MQA + RPC)
    double           blk_ms_fixed         = 0.6;  // fixed weight-read floor per block at small T
    bool             blk_cost_known       = false;
    bool             back_blk_cost_known  = false;
    bool             has_last_report = false;
    fnfl_pace_report last_report{};
    fnfl_read_units  live_units{};

    void reset(int32_t p_ms, bool split, bool back = false, int32_t small_rows = 256) {
        *this = state{};
        pause_ms        = std::clamp(p_ms, 10, 1000);
        is_split        = split;
        is_back         = back;
        small_read_rows = std::max<int32_t>(0, small_rows);
    }

    bool set_pause_ms(int32_t p_ms) {
        if (p_ms < 10 || p_ms > 1000) return false;
        pause_ms = p_ms;
        return true;
    }

    int32_t active_group_count() const {
        int32_t n = 0;
        for (int32_t g = 0; g < max_groups; ++g) {
            if (groups[g].active) ++n;
        }
        return n;
    }

    void set_group_active(int32_t g, bool on) {
        if (g < 0 || g >= max_groups) return;
        if (!on) {
            groups[g].active         = false;
            groups[g].back_in_flight = false;
            groups[g].in_flight_e_ms = -1.0;
            groups[g].last_c_ms      = -1.0;
            groups[g].last_reason    = slice_reason::none;
        } else if (!groups[g].active) {
            groups[g].active         = true;
            groups[g].back_in_flight = false;
            groups[g].in_flight_e_ms = -1.0;
            groups[g].last_reason    = slice_reason::none;
        }
    }

    // Record split Front submitting group g to Back at local timestamp now_ms.
    void on_front_submit(int32_t g, double now_ms, double front_ms) {
        if (g < 0 || g >= max_groups) return;
        auto & gs = groups[g];
        gs.active = true;
        if (front_ms > 0.0) {
            gs.f_hat_ms = (gs.f_hat_ms < 0.0) ? front_ms : (0.7 * gs.f_hat_ms + 0.3 * front_ms);
        }
        gs.back_in_flight = true;
        gs.in_flight_e_ms = now_ms;
    }

    // Record writer completion for group g at host-local timestamp now_ms.
    // On standalone: front_ms is total round ms, back_ms <= 0.
    // On split Front: front_ms (if > 0) updates Fhat, back_ms (if > 0) updates Bhat.
    void on_writer_complete(int32_t g, double now_ms, double front_ms, double back_ms = -1.0,
                            fnfl_read_units * reader_units = nullptr) {
        if (g < 0 || g >= max_groups) return;
        auto & gs = groups[g];
        gs.active = true;
        if (front_ms > 0.0) {
            gs.f_hat_ms = (gs.f_hat_ms < 0.0) ? front_ms : (0.7 * gs.f_hat_ms + 0.3 * front_ms);
        }
        if (back_ms > 0.0) {
            gs.b_hat_ms = (gs.b_hat_ms < 0.0) ? back_ms : (0.7 * gs.b_hat_ms + 0.3 * back_ms);
        }
        auto account_gap = [&](fnfl_read_units & u) {
            ++u.completions;
            if (gs.last_c_ms >= 0.0 && now_ms >= gs.last_c_ms) {
                const double gap = now_ms - gs.last_c_ms;
                ++u.gaps;
                u.longest_gap_ms = std::max(u.longest_gap_ms, gap);
                if (gap > static_cast<double>(pause_ms)) {
                    ++u.over;
                    u.over_ms += (gap - static_cast<double>(pause_ms));
                    switch (gs.last_reason) {
                        case slice_reason::none:     ++u.over_none; break;
                        case slice_reason::budgeted: ++u.over_budgeted; break;
                        case slice_reason::minimum:  ++u.over_minimum; break;
                        case slice_reason::small:    ++u.over_small; break;
                        case slice_reason::idle:     ++u.over_idle; break;
                    }
                }
            }
        };
        account_gap(live_units);
        if (reader_units) account_gap(*reader_units);

        gs.last_c_ms      = now_ms;
        gs.back_in_flight = false;
        gs.in_flight_e_ms = -1.0;
        gs.last_reason    = slice_reason::none;
    }

    // Choose chunk row count for a new chunk starting at `chunk_pos`.
    // Lone reader (writers_active == false) uses full max_chunk (2048); paced uses 1024 (or small_read_rows).
    // Clamps strictly to pinned anchor boundaries 4,096 and 7,680 on BOTH lone and paced reads (Part 5).
    int32_t choose_chunk_rows(int32_t chunk_pos, int32_t remaining_tokens, int32_t max_chunk,
                              bool writers_active) const {
        if (remaining_tokens <= 0) return 0;
        int32_t base = 0;
        if (!writers_active) {
            base = std::min(remaining_tokens, max_chunk);
        } else if (remaining_tokens <= 8) {
            base = remaining_tokens; // short-append QPN T <= 8 fast path
        } else if (small_read_rows > 0 && remaining_tokens <= small_read_rows) {
            base = remaining_tokens; // / small-read fast path (default 256 rows -> ~4-12 ms whole)
        } else {
            const int32_t cap = (pause_ms >= 250) ? max_chunk : std::min<int32_t>(max_chunk, 1024);
            base = std::min(remaining_tokens, cap);
        }
        if (chunk_pos < 4096 && chunk_pos + base > 4096) {
            base = 4096 - chunk_pos;
        } else if (chunk_pos < 7680 && chunk_pos + base > 7680) {
            base = 7680 - chunk_pos;
        }
        return base;
    }

    // Backward-compatible 3-arg wrapper (assumes chunk_pos beyond anchors).
    int32_t choose_chunk_rows(int32_t remaining_tokens, int32_t max_chunk, bool writers_active) const {
        return choose_chunk_rows(8192, remaining_tokens, max_chunk, writers_active);
    }

    double estimate_block_ms(int32_t chunk_rows, bool for_back = false) const {
        const double r     = std::max(1.0, static_cast<double>(chunk_rows));
        const double slope = for_back ? back_blk_ms_per_1024 : blk_ms_per_1024;
        return blk_ms_fixed + slope * (r / 1024.0);
    }

    void observe_slice(int32_t chunk_rows, int32_t blocks_ran, double actual_ms, bool for_back = false) {
        if (chunk_rows <= 0 || blocks_ran <= 0 || actual_ms <= 0.0) return;
        const double per_blk = actual_ms / static_cast<double>(blocks_ran);
        if (chunk_rows <= 64) {
            blk_ms_fixed = blk_cost_known ? (0.7 * blk_ms_fixed + 0.3 * per_blk) : per_blk;
            blk_cost_known = true;
            return;
        }
        const double scale = static_cast<double>(chunk_rows) / 1024.0;
        const double slope = std::max(0.25, (per_blk - blk_ms_fixed) / scale);
        if (for_back) {
            // Bias slightly upward when Back cost rises (deep-context MQA) so Back slices never overshoot P.
            const double alpha = (back_blk_cost_known && slope > back_blk_ms_per_1024) ? 0.5 : 0.3;
            back_blk_ms_per_1024 = back_blk_cost_known ? ((1.0 - alpha) * back_blk_ms_per_1024 + alpha * slope) : slope;
            back_blk_cost_known  = true;
        } else {
            blk_ms_per_1024 = blk_cost_known ? (0.7 * blk_ms_per_1024 + 0.3 * slope) : slope;
            blk_cost_known  = true;
        }
    }

    // Plan the next resumable block-group slice under this box's writer-pause deadline P.
    slice_plan plan_slice(double now_ms, int32_t blk_remaining, int32_t chunk_rows,
                          bool writers_active, bool is_small_read,
                          bool for_back = false, double extra_margin_ms = 0.0) {
        slice_plan p{};
        p.pred_blk_ms = estimate_block_ms(chunk_rows, for_back);
        if (blk_remaining <= 0) {
            p.blocks = 0;
            return p;
        }
        // Lone reader (no active writers): run all remaining blocks uninterrupted in one shot!
        if (!writers_active) {
            p.blocks    = blk_remaining;
            p.run_whole = true;
            p.pred_ms   = p.pred_blk_ms * static_cast<double>(blk_remaining);
            p.reason    = slice_reason::idle;
            p.phase     = "lone";
            p.why       = "no_writers";
            record_decision(p);
            return p;
        }

        // On Split Front, compute Q = ready_f_sum: sum of f_est across ready active groups not in flight on Back.
        double ready_f_sum = 0.0;
        if (is_split && !is_back) {
            for (int32_t h = 0; h < max_groups; ++h) {
                const auto & hs = groups[h];
                if (hs.active && !hs.back_in_flight) {
                    ready_f_sum += (hs.f_hat_ms > 0.0) ? hs.f_hat_ms : 10.0;
                }
            }
        }

        // Find tightest deadline across all active writer groups (host-local clock only).
        bool         found_known  = false;
        double       tight_latest = 0.0;
        int32_t      tight_g      = -1;
        const char * tight_phase  = "unknown";
        double       tight_since  = -1.0;
        double       tight_f      = -1.0;
        double       tight_b      = -1.0;

        for (int32_t g = 0; g < max_groups; ++g) {
            const auto & gs = groups[g];
            if (!gs.active) continue;
            double latest = 0.0;
            const char * ph = "standalone";
            if (!is_split) {
                if (gs.last_c_ms < 0.0) continue;
                const double f_est = (gs.f_hat_ms > 0.0) ? gs.f_hat_ms : 15.0;
                latest = gs.last_c_ms + static_cast<double>(pause_ms) - f_est;
                ph     = "standalone";
            } else if (is_back) {
                if (gs.last_c_ms < 0.0) continue;
                const double b_est = (gs.b_hat_ms > 0.0) ? gs.b_hat_ms : 10.0;
                latest = gs.last_c_ms + static_cast<double>(pause_ms) - b_est;
                ph     = "back_next";
            } else {
                const double f_est = (gs.f_hat_ms > 0.0) ? gs.f_hat_ms : 10.0;
                const double b_est = (gs.b_hat_ms > 0.0) ? gs.b_hat_ms : 10.0;
                if (gs.back_in_flight && gs.in_flight_e_ms >= 0.0) {
                    // Part 4 (away formula): min(C + P - Q, E_proj + P - F - B - Q).
                    const double e_proj      = std::max(now_ms, gs.in_flight_e_ms + b_est);
                    const double latest_next = e_proj + static_cast<double>(pause_ms) - f_est - b_est - ready_f_sum;
                    if (gs.last_c_ms >= 0.0) {
                        const double latest_cur = gs.last_c_ms + static_cast<double>(pause_ms) - ready_f_sum;
                        latest                  = std::min(latest_cur, latest_next);
                    } else {
                        latest = latest_next;
                    }
                    ph = "front_after_back";
                } else if (gs.last_c_ms >= 0.0) {
                    latest = gs.last_c_ms + static_cast<double>(pause_ms) - f_est - b_est;
                    ph     = "front_next";
                } else {
                    continue;
                }
            }
            if (!found_known || latest < tight_latest) {
                found_known  = true;
                tight_latest = latest;
                tight_g      = g;
                tight_phase  = ph;
                tight_since  = (gs.last_c_ms >= 0.0) ? std::max(0.0, now_ms - gs.last_c_ms) : -1.0;
                tight_f      = gs.f_hat_ms;
                tight_b      = gs.b_hat_ms;
            }
        }

        p.known       = found_known;
        p.tight_group = tight_g;
        p.phase       = tight_phase;
        p.since_c_ms  = tight_since;
        p.f_ms        = tight_f;
        p.b_ms        = tight_b;

        const double rem_ms = p.pred_blk_ms * static_cast<double>(blk_remaining);

        if (!found_known) {
            // Unknown writer completion timestamp: run a conservative slice targeting ~40% of P (at least 1 block).
            const double conservative_ms = std::max(p.pred_blk_ms, 0.4 * static_cast<double>(pause_ms) - extra_margin_ms);
            p.blocks    = std::clamp(static_cast<int32_t>(std::floor(conservative_ms / p.pred_blk_ms)), 1, blk_remaining);
            p.budget_ms = -1.0;
            p.slack_ms  = 0.0;
            p.pred_ms   = p.pred_blk_ms * static_cast<double>(p.blocks);
            p.reason    = slice_reason::minimum;
            p.why       = "unknown_c";
        } else {
            p.slack_ms = tight_latest - now_ms - extra_margin_ms;
            if (p.slack_ms <= 0.0) {
                // Zero / negative slack: guarantee at-least-one-slice progress ( starvation-free rule).
                p.zero_budget = true;
                p.budget_ms   = 0.0;
                p.blocks      = 1;
                p.budget_miss = true;
                p.pred_ms     = p.pred_blk_ms;
                p.reason      = slice_reason::minimum;
                p.why         = "zero_slack_min_unit";
            } else {
                // Positive slack: cap per-slice budget so writers interleave smoothly (~35-50 ms or slack, capped at 0.85*P).
                const double cap_ms = std::min(p.slack_ms, std::max(0.0, 0.85 * static_cast<double>(pause_ms) - extra_margin_ms));
                p.budget_ms         = cap_ms;
                if (is_small_read && rem_ms <= cap_ms) {
                    p.blocks    = blk_remaining;
                    p.run_whole = true;
                    p.pred_ms   = rem_ms;
                    p.reason    = slice_reason::small;
                    p.why       = "small_read_whole";
                } else {
                    const int32_t fit = static_cast<int32_t>(std::floor(cap_ms / p.pred_blk_ms));
                    if (fit < 1) {
                        p.blocks      = 1;
                        p.budget_miss = true;
                        p.pred_ms     = p.pred_blk_ms;
                        p.reason      = slice_reason::minimum;
                        p.why         = "min_unit_above_budget";
                    } else {
                        p.blocks  = std::min(fit, blk_remaining);
                        p.pred_ms = p.pred_blk_ms * static_cast<double>(p.blocks);
                        p.reason  = slice_reason::budgeted;
                        p.why     = "budgeted";
                    }
                }
            }
        }

        // Tag active groups with the read reason so any subsequent writer gap overrun is attributed accurately.
        for (int32_t g = 0; g < max_groups; ++g) {
            if (groups[g].active) {
                groups[g].last_reason = p.reason;
            }
        }

        record_decision(p);
        return p;
    }

    void account_slice(fnfl_read_units & u, const slice_plan & p, int32_t chunk_rows, double actual_ms,
                       bool writers_active) {
        u.pause_ms = pause_ms;
        u.units += p.blocks;
        ++u.steps;
        u.most = std::max(u.most, p.blocks);
        if (u.piece_min == 0 || chunk_rows < u.piece_min) u.piece_min = chunk_rows;
        u.piece_max = std::max(u.piece_max, chunk_rows);
        u.gpu_ms += actual_ms;
        u.service_ms += actual_ms;
        if (!writers_active) {
            u.floor_units += p.blocks;
            u.floor_ms += actual_ms;
        }
        if (p.budget_miss) ++u.budget_misses;
        ++u.pace_steps;
        if (p.known) {
            ++u.pace_known;
            if (p.zero_budget) {
                ++u.pace_zero;
                ++u.budget_zero;
            } else if (p.budget_ms >= 0.0) {
                const double n = static_cast<double>(u.pace_known - u.pace_zero);
                u.budget_ms = (u.budget_ms < 0.0 || n <= 1.0)
                                  ? p.budget_ms
                                  : (u.budget_ms + (p.budget_ms - u.budget_ms) / n);
            }
        } else if (writers_active) {
            ++u.pace_unknown;
            ++u.budget_unknown;
        }
    }

  private:
    void record_decision(const slice_plan & p) {
        has_last_report         = true;
        last_report             = fnfl_pace_report{};
        last_report.known       = p.known;
        last_report.budget_ms   = p.budget_ms;
        last_report.slack_ms    = p.slack_ms;
        last_report.pause_ms    = pause_ms;
        last_report.group       = p.tight_group;
        last_report.phase       = p.phase;
        last_report.projected   = false;
        last_report.since_c_ms  = p.since_c_ms;
        last_report.f_ms        = p.f_ms;
        last_report.b_ms        = p.b_ms;
        last_report.why         = p.why;
    }
};

} // namespace fn::mnfl::runtime::pace
