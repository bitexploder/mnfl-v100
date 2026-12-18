#include "fn/mnfl/runtime/think_budget.h"

#include <algorithm>

namespace fn::mnfl::think {

namespace {

constexpr size_t   kMaxSeq    = 16;
constexpr uint32_t kTokenMask = (1u << 24) - 1;

bool utf8_next(int32_t & need, uint8_t k) {
    const int32_t lead = k & 7;
    if ((k & 32) != 0) {
        if (lead <= need) {
            need -= lead;
            return true;
        }
        need = 0;
        return false;
    }
    const bool ok = (lead == need) && ((k & 64) == 0);
    need = (k >> 3) & 3;
    return ok;
}

} // namespace

uint8_t utf8_class(const char * bytes, size_t n) {
    const auto * b = reinterpret_cast<const unsigned char *>(bytes);
    size_t i = 0;
    int32_t lead = 0;
    while (i < n && (b[i] & 0xC0) == 0x80) {
        ++i;
        ++lead;
    }
    const uint32_t lead_bits = static_cast<uint32_t>(std::min(lead, 7));
    if (i == n) {
        return static_cast<uint8_t>(lead_bits | 32u);
    }
    int32_t need = 0;
    bool bad = false;
    for (; i < n; ++i) {
        const uint32_t c = b[i];
        if ((c & 0xC0) == 0x80) {
            bad = bad || need == 0;
            need = std::max(0, need - 1);
            continue;
        }
        bad = bad || need > 0;
        need = (c < 0x80) ? 0 : (c >= 0xC2 && c <= 0xDF) ? 1 : (c >= 0xE0 && c <= 0xEF) ? 2 : (c >= 0xF0 && c <= 0xF4) ? 3 : -1;
        bad = bad || need < 0;
        need = std::max(need, 0);
    }
    return static_cast<uint8_t>(lead_bits | (static_cast<uint32_t>(need) << 3) | (bad ? 64u : 0u));
}

uint32_t utf8_entry(int32_t token, const char * bytes, size_t n) {
    const uint8_t k = utf8_class(bytes, n);
    if (k == 0 || token < 0 || static_cast<uint32_t>(token) > kTokenMask) {
        return 0;
    }
    return static_cast<uint32_t>(token) | (static_cast<uint32_t>(k) << 24);
}

bool check(const config & c, std::string & err) {
    if (c.budget < -1) {
        err = "reasoning budget below -1";
        return false;
    }
    if (c.budget >= 0 && c.close.empty()) {
        err = "reasoning budget requires a closing sequence";
        return false;
    }
    if (c.open.size() > kMaxSeq || c.close.size() > kMaxSeq) {
        err = "reasoning sequence longer than 16 tokens";
        return false;
    }
    for (const auto & e : c.ends) {
        if (e.empty() || e.size() > kMaxSeq) {
            err = "reasoning ending sequence empty or longer than 16 tokens";
            return false;
        }
    }
    if (c.utf8) {
        for (size_t i = 0; i < c.utf8->size(); ++i) {
            const uint32_t e = (*c.utf8)[i];
            if ((e >> 24) == 0 || (i > 0 && (e & kTokenMask) <= ((*c.utf8)[i - 1] & kTokenMask))) {
                err = "reasoning utf8 table invalid or unsorted";
                return false;
            }
        }
    }
    return true;
}

void tracker::reset(const config & c) {
    c_          = c;
    in_         = c.open_at_start;
    spent_      = 0;
    extra_used_ = 0;
    utf8_need_  = 0;
    force_idx_  = -1;
    tail_.clear();
    if (active() && in_ && spent_ >= c_.budget) {
        force_idx_ = 0;
    }
}

uint8_t tracker::lookup_utf8(int32_t token) const {
    if (!c_.utf8 || token < 0) return 0;
    const auto & tab = *c_.utf8;
    const uint32_t target = static_cast<uint32_t>(token);
    size_t lo = 0, hi = tab.size();
    while (lo < hi) {
        const size_t mid = lo + (hi - lo) / 2;
        const uint32_t id = tab[mid] & kTokenMask;
        if (id < target) lo = mid + 1;
        else hi = mid;
    }
    if (lo < tab.size() && (tab[lo] & kTokenMask) == target) {
        return static_cast<uint8_t>(tab[lo] >> 24);
    }
    return 0;
}

bool tracker::match_end(const std::vector<int32_t> & seq) const {
    if (seq.empty() || tail_.size() < seq.size()) return false;
    return std::equal(seq.begin(), seq.end(), tail_.end() - static_cast<std::ptrdiff_t>(seq.size()));
}

int32_t tracker::forced() const {
    if (!active() || force_idx_ < 0 || static_cast<size_t>(force_idx_) >= c_.close.size()) {
        return -1;
    }
    return c_.close[static_cast<size_t>(force_idx_)];
}

int32_t tracker::safe_spec_depth(int32_t max_d) const {
    if (max_d <= 0) return 0;
    if (!active()) return max_d;
    if (forced() >= 0 || spent_ >= c_.budget) return 0;
    const int32_t rem = c_.budget - spent_ - (in_ ? 1 : 0);
    return std::min(max_d, std::max<int32_t>(0, rem));
}

step_accounting tracker::accept(int32_t token) {
    step_accounting out{};
    if (!active()) return out;

    tail_.push_back(token);
    if (tail_.size() > kMaxSeq) {
        tail_.erase(tail_.begin());
    }

    if (force_idx_ >= 0) {
        out.forced = true;
        ++force_idx_;
        if (static_cast<size_t>(force_idx_) >= c_.close.size()) {
            force_idx_  = -1;
            in_         = false;
            utf8_need_  = 0;
            extra_used_ = 0;
            tail_.clear();
        }
        return out;
    }

    if (!in_) {
        if (!c_.open.empty() && match_end(c_.open)) {
            in_         = true;
            utf8_need_  = 0;
            extra_used_ = 0;
            tail_.clear();
            if (spent_ >= c_.budget) {
                force_idx_ = 0;
            }
        }
        return out;
    }

    // Inside reasoning: check natural close or alternate endings first.
    if (match_end(c_.close)) {
        in_         = false;
        utf8_need_  = 0;
        extra_used_ = 0;
        tail_.clear();
        return out;
    }
    for (const auto & e : c_.ends) {
        if (match_end(e)) {
            in_         = false;
            utf8_need_  = 0;
            extra_used_ = 0;
            tail_.clear();
            return out;
        }
    }

    // Track UTF-8 character boundary if table supplied.
    const uint8_t cls = lookup_utf8(token);
    const bool utf8_ok = (cls == 0) ? (utf8_need_ == 0) : utf8_next(utf8_need_, cls);
    if (cls == 0) utf8_need_ = 0;

    if (spent_ < c_.budget) {
        ++spent_;
        out.add = 1;
    } else {
        ++extra_used_;
        out.extra = 1;
    }

    if (spent_ >= c_.budget) {
        if (utf8_need_ == 0 || !utf8_ok || extra_used_ >= max_extra) {
            force_idx_ = 0;
        }
    }
    return out;
}

} // namespace fn::mnfl::think
