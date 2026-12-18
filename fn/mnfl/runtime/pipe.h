#pragma once

// MNFL 2-group PP2 micro-batch scheduler (Front Node A <-> Back Node B overlap + chunked prefill turns).
// Pure C++17 (zero CUDA headers).

#include <cstdint>
#include <string>
#include <vector>

namespace fn::mnfl::pipe {

inline constexpr int32_t max_writers = 8;
inline constexpr int32_t max_group   = 4;

enum class act : int32_t {
    none       = 0,
    begin      = 1, // run group g front blocks + send streams to back
    end        = 2, // wait for group g back tokens + apply
    front_read = 3, // run reader slot's next prefill chunk
};

struct action {
    act                  a    = act::none;
    int32_t              g    = -1;
    int32_t              slot = -1;
    std::vector<int32_t> members;
};

class core {
  public:
    void   set_writers(const std::vector<int32_t> & slots);
    void   read_start(int32_t slot);
    void   front_done(int32_t slot);
    void   leave(int32_t slot);
    void   set_groups(int32_t n) { groups_ = (n == 1) ? 1 : 2; }

    action next();
    void   done(const action & x);

    const std::vector<int32_t> & group(int32_t g) const { return members_[g]; }
    bool                         in_flight(int32_t g) const { return sent_[g]; }
    int32_t                      readers() const { return static_cast<int32_t>(readers_.size()); }
    std::string                  describe() const;

  private:
    void rebalance();
    bool wanted(int32_t slot) const;

    std::vector<int32_t> members_[2];
    std::vector<int32_t> want_;
    bool                 sent_[2]  = {false, false};
    int64_t              order_[2] = {0, 0};
    int64_t              clock_    = 0;
    int32_t              last_     = 1;
    std::vector<int32_t> readers_;
    size_t               next_reader_ = 0;
    bool                 read_turn_   = false;
    int32_t              groups_      = 2;
};

// Shared pure-C++ double-buffered chunked prefill driver used by both mnfl_glue.cpp and CPU pipe-overlap unit tests!
// Sequence for C chunks (0..C-1) across 2 buffers (buf = k & 1):
// Front(0, buf0) -> SendBegin(0, buf0)
// Front(1, buf1) -> WaitEnd(0) -> SendBegin(1, buf1)
// ...
// WaitEnd(C - 1)
// Callbacks return true to continue, false to stop (error or cancellation).
template <typename OnFront, typename OnSendBegin, typename OnWaitEnd>
bool run_double_buffered_prefill(int32_t n_tokens, int32_t chunk_tokens,
                                 OnFront && on_front, OnSendBegin && on_send_begin, OnWaitEnd && on_wait_end) {
    if (n_tokens <= 0) return true;
    int32_t done     = 0;
    int32_t chunk_id = 0;
    bool    has_prev = false;
    int32_t prev_off = 0;
    int32_t prev_len = 0;
    int32_t prev_buf = 0;

    while (done < n_tokens) {
        const int32_t len     = (n_tokens - done < chunk_tokens) ? (n_tokens - done) : chunk_tokens;
        const bool    is_last = (done + len == n_tokens);
        const int32_t buf     = chunk_id & 1;

        // Run Front(chunk_id, buf) concurrently while Back finishes chunk_id - 1 in (buf ^ 1)!
        if (!on_front(chunk_id, buf, done, len, is_last)) {
            if (has_prev) {
                (void) on_wait_end(chunk_id - 1, prev_buf, prev_off, prev_len, false);
            }
            return false;
        }
        if (has_prev) {
            if (!on_wait_end(chunk_id - 1, prev_buf, prev_off, prev_len, false)) {
                return false;
            }
            has_prev = false;
        }
        if (!on_send_begin(chunk_id, buf, done, len, is_last)) {
            return false;
        }
        has_prev = true;
        prev_off = done;
        prev_len = len;
        prev_buf = buf;
        done += len;
        ++chunk_id;
    }

    if (has_prev) {
        if (!on_wait_end(chunk_id - 1, prev_buf, prev_off, prev_len, true)) {
            return false;
        }
    }
    return true;
}

bool self_test(std::string & report);

} // namespace fn::mnfl::pipe
