#include "fn/mnfl/runtime/pipe.h"

#include <algorithm>
#include <sstream>

namespace fn::mnfl::pipe {

bool core::wanted(int32_t slot) const {
    return std::find(want_.begin(), want_.end(), slot) != want_.end();
}

void core::rebalance() {
    // Drop non-wanted members from idle groups.
    for (int32_t g = 0; g < 2; ++g) {
        if (sent_[g]) continue;
        auto & m = members_[g];
        m.erase(std::remove_if(m.begin(), m.end(), [&](int32_t s) { return !wanted(s); }), m.end());
    }
    // Assign unassigned wanted slots to the smallest idle group respecting max_group.
    for (int32_t s : want_) {
        bool placed = false;
        for (int32_t g = 0; g < 2; ++g) {
            if (std::find(members_[g].begin(), members_[g].end(), s) != members_[g].end()) {
                placed = true;
                break;
            }
        }
        if (placed) continue;
        int32_t best_g = -1;
        const int32_t cap = (groups_ == 1) ? max_writers : max_group;
        for (int32_t g = 0; g < groups_; ++g) {
            if (sent_[g]) continue;
            if (static_cast<int32_t>(members_[g].size()) >= cap) continue;
            if (best_g < 0 || members_[g].size() < members_[best_g].size()) {
                best_g = g;
            }
        }
        if (best_g >= 0) {
            members_[best_g].push_back(s);
        }
    }
}

void core::set_writers(const std::vector<int32_t> & slots) {
    want_.clear();
    for (int32_t s : slots) {
        if (s >= 0 && s < max_writers && !wanted(s)) {
            want_.push_back(s);
        }
    }
    rebalance();
}

void core::read_start(int32_t slot) {
    if (std::find(readers_.begin(), readers_.end(), slot) == readers_.end()) {
        readers_.push_back(slot);
    }
}

void core::front_done(int32_t slot) {
    readers_.erase(std::remove(readers_.begin(), readers_.end(), slot), readers_.end());
    if (next_reader_ >= readers_.size()) next_reader_ = 0;
}

void core::leave(int32_t slot) {
    want_.erase(std::remove(want_.begin(), want_.end(), slot), want_.end());
    front_done(slot);
    rebalance();
}

action core::next() {
    rebalance();
    // Interleave one front read chunk between group actions when readers are active.
    if (!readers_.empty() && (read_turn_ || (want_.empty() && !sent_[0] && !sent_[1]))) {
        action x{};
        x.a    = act::front_read;
        x.slot = readers_[next_reader_ % readers_.size()];
        next_reader_ = (next_reader_ + 1) % readers_.size();
        return x;
    }

    // Begin any idle group that has members (alternating group index).
    for (int32_t step = 0; step < groups_; ++step) {
        const int32_t g = (last_ + 1 + step) % groups_;
        if (!sent_[g] && !members_[g].empty()) {
            action x{};
            x.a       = act::begin;
            x.g       = g;
            x.members = members_[g];
            return x;
        }
    }

    // End the oldest in-flight group.
    int32_t oldest = -1;
    for (int32_t g = 0; g < 2; ++g) {
        if (sent_[g] && (oldest < 0 || order_[g] < order_[oldest])) {
            oldest = g;
        }
    }
    if (oldest >= 0) {
        action x{};
        x.a       = act::end;
        x.g       = oldest;
        x.members = members_[oldest];
        return x;
    }
    return action{};
}

void core::done(const action & x) {
    if (x.a == act::begin) {
        sent_[x.g]  = true;
        order_[x.g] = ++clock_;
        last_       = x.g;
        read_turn_  = !readers_.empty();
    } else if (x.a == act::end) {
        sent_[x.g] = false;
        rebalance();
        read_turn_ = !readers_.empty();
    } else if (x.a == act::front_read) {
        read_turn_ = false;
    }
}

std::string core::describe() const {
    std::ostringstream oss;
    oss << "groups=" << groups_ << " g0=" << members_[0].size() << (sent_[0] ? "*" : "")
        << " g1=" << members_[1].size() << (sent_[1] ? "*" : "")
        << " readers=" << readers_.size();
    return oss.str();
}

bool self_test(std::string & report) {
    core c;
    c.set_writers({0, 1, 2, 3});
    c.read_start(3);
    int32_t begins = 0, ends = 0, reads = 0;
    for (int32_t step = 0; step < 24; ++step) {
        const action x = c.next();
        if (x.a == act::none) {
            report = "pipe::self_test unexpected idle";
            return false;
        }
        if (x.a == act::begin) ++begins;
        if (x.a == act::end)   ++ends;
        if (x.a == act::front_read) {
            ++reads;
            if (reads == 2) c.front_done(3);
        }
        c.done(x);
    }
    if (begins < 4 || ends < 4 || reads != 2) {
        report = "pipe::self_test counts mismatch";
        return false;
    }
    report = "PASS pipe: 2-group PP2 micro-batch overlap + reader interleave (" + c.describe() + ")";
    return true;
}

} // namespace fn::mnfl::pipe
