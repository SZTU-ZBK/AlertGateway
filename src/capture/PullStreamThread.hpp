#pragma once
#include <atomic>
#include "common/BlockingQueue.hpp"
#include "capture/PullStreamConfig.hpp"
#include "capture/StreamMessage.hpp"

// 独立拉流 worker，仅负责 AVFormatContext 和读包。
// ChannelPipeline 持有队列、控制信号，并在独立线程中调用 run()。
class PullStreamThread {
  public:
    PullStreamThread(const PullStreamConfig& cfg, BlockingQueue<StreamMessage>& packets,
                     std::atomic<bool>& running, std::atomic<uint64_t>& reconnect_generation);
    void run();

  private:
    static int interrupt_callback(void* opaque);
    std::string log_tag() const;

    PullStreamConfig cfg_;
    BlockingQueue<StreamMessage>& packet_queue_;
    std::atomic<bool>& running_;
    std::atomic<uint64_t>& reconnect_generation_;
    std::atomic<uint64_t> generation_{0};
};
