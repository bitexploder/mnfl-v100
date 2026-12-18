#pragma once

// MNFL reasoning budget tracker (Tekken v15 defaults: [THINK]=34, [/THINK]=35, [TOOL_CALLS]=9).
// Pure C++17 (zero CUDA headers).

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace fn::mnfl::think {

inline constexpr int32_t tekken_think_open  = 34; // [THINK]
inline constexpr int32_t tekken_think_close = 35; // [/THINK]
inline constexpr int32_t tekken_tool_calls  = 9;  // [TOOL_CALLS]
inline constexpr int32_t max_extra          = 3;

struct config {
    int32_t                                      budget        = -1; // 1: unlimited
    std::vector<int32_t>                         open          = {tekken_think_open};
    std::vector<int32_t>                         close         = {tekken_think_close};
    std::vector<std::vector<int32_t>>            ends          = {{tekken_tool_calls}};
    bool                                         open_at_start = false;
    std::shared_ptr<const std::vector<uint32_t>> utf8;
};

struct step_accounting {
    int32_t add    = 0;
    int32_t extra  = 0;
    bool    forced = false;
};

uint8_t  utf8_class(const char * bytes, size_t n);
uint32_t utf8_entry(int32_t token, const char * bytes, size_t n);
bool     check(const config & c, std::string & err);

class tracker {
  public:
    void    reset(const config & c);
    bool    active() const { return c_.budget >= 0; }
    bool    reasoning() const { return in_; }
    int32_t spent() const { return spent_; }

    // Next forced token (-1 if sampling is free).
    int32_t forced() const;

    // Maximum speculative draft depth (0..max_d) guaranteed never to trigger forced mid-verify.
    int32_t safe_spec_depth(int32_t max_d) const;

    // Remaining thinking budget (-1 if unlimited).
    int32_t budget() const { return c_.budget; }

    // Record one emitted token and return its budget accounting.
    step_accounting accept(int32_t token);

  private:
    uint8_t lookup_utf8(int32_t token) const;
    bool    match_end(const std::vector<int32_t> & seq) const;

    config               c_{};
    bool                 in_         = false;
    int32_t              spent_      = 0;
    int32_t              extra_used_ = 0;
    int32_t              utf8_need_  = 0;
    int32_t              force_idx_  = -1; // >= 0: currently emitting c_.close[force_idx_]
    std::vector<int32_t> tail_;
};

} // namespace fn::mnfl::think
