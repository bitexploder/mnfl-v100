#pragma once

// MNFL in-box TP2 P2P all-reduce & swap with isolated dual-stream channels .
// Pure C++17 header — zero CUDA headers leaked into C++ translation units.

#include <cstdint>
#include <string>

namespace fn::xchg::mnfl {

class tp_p2p {
  public:
    static constexpr int32_t max_channels = 2; // ch 0: main compute stream; ch 1: overlapped routed-MoE side stream

    tp_p2p() = default;
    ~tp_p2p();
    tp_p2p(const tp_p2p &) = delete;
    tp_p2p & operator=(const tp_p2p &) = delete;

    // Initialize 1 or 2 isolated P2P channels between dev0 and dev1.
    // stream0[ch] / stream1[ch] are caller-owned cudaStream_t handles (passed as void *).
    bool init(int32_t dev0, int32_t dev1, int32_t n_channels, void * const * stream0, void * const * stream1,
              int64_t max_bytes, std::string & err);
    void release();

    // In-place F32 all-reduce on channel `ch`: b0[i] = b1[i] = b0[i] + b1[i] (bitwise identical across cards).
    // When peer_access is true, launches 1 graph-safe sentinel kernel per card (0 cross-device cudaEvents,
    // 0 cudaMemcpyPeerAsync): exact FP32 sentinel for n < 32*3072, E8M0-32 FP16 sentinel for large prefills.
    bool all_reduce_f32(int32_t ch, float * b0, float * b1, int64_t n, std::string & err);

    // Peer swap on channel `ch`: send0 -> recv1, send1 -> recv0.
    bool swap(int32_t ch, const void * send0, void * recv0, const void * send1, void * recv1, int64_t bytes,
              std::string & err);

    struct sentinel_channel_ptrs {
        void *     own_arecv0  = nullptr;
        void *     own_arecv1  = nullptr;
        void *     peer_arecv0 = nullptr;
        void *     peer_arecv1 = nullptr;
        uint32_t * epoch       = nullptr;
        uint32_t * counter     = nullptr;
        uint32_t * err_flag    = nullptr;
    };

    bool    get_sentinel_ptrs(int32_t ch, int32_t card, sentinel_channel_ptrs & out) const;
    void *  recv_buffer(int32_t ch, int32_t card) const { return ch_[ch].arecv[card][0]; }
    bool    peer_access() const { return peer_; }
    int32_t channels() const { return n_ch_; }
    int64_t max_bytes() const { return max_bytes_; }

  private:
    struct channel {
        void *     stream[2]      = {nullptr, nullptr};
        void *     ready[2]       = {nullptr, nullptr}; // cudaEvent_t (fallback / swap only)
        void *     copied[2]      = {nullptr, nullptr}; // cudaEvent_t (fallback / swap only)
        void *     arecv[2][2]    = {{nullptr, nullptr}, {nullptr, nullptr}}; // ping-pong [card][e & 1], init 0xff
        uint32_t * epoch[2]       = {nullptr, nullptr};
        uint32_t * counter[2]     = {nullptr, nullptr};
        uint32_t * err_flag[2]    = {nullptr, nullptr};
    };

    bool exchange(int32_t ch, const void * send0, void * recv0, const void * send1, void * recv1, int64_t bytes,
                  std::string & err);

    int32_t dev_[2]    = {-1, -1};
    int32_t n_ch_      = 0;
    int64_t max_bytes_ = 0;
    bool    peer_      = false;
    channel ch_[max_channels];
};

} // namespace fn::xchg::mnfl
