#pragma once
#include <atomic>
#include <functional>
#include "capture/PullStreamConfig.hpp"
#include "capture/StreamMessage.hpp"
#include "common/BlockingQueue.hpp"
#include "common/Frame.hpp"
#include "common/LatencyStats.hpp"

// 独立解码 worker；ChannelPipeline 在独立线程中调用 run()，统一管理停止和 join。
class DecodeThread {
  public:
    DecodeThread(const PullStreamConfig& cfg, BlockingQueue<StreamMessage>& packets,
                 BlockingQueue<Frame>& enc_queue, std::function<bool(Frame)> submit_inference,
                 std::atomic<bool>& running, std::atomic<uint64_t>& reconnect_generation);
    ~DecodeThread();
    void run();

  private:
    std::string log_tag() const;
    bool open(const StreamMessage& start);
    void reset();
    bool decode(const AVPacket* packet, latency::TimePoint input_ready);
    int receive(bool idle_poll = false);
    void dispatch(latency::TimePoint received_at);
    void report_latency();

    PullStreamConfig cfg_;
    BlockingQueue<StreamMessage>& packets_;
    BlockingQueue<Frame>& enc_queue_;
    std::function<bool(Frame)> submit_inference_;
    std::atomic<bool>& running_;
    std::atomic<uint64_t>& reconnect_generation_;
    AVCodecContext* codec_ctx_ = nullptr;
    AVFrame* frame_ = nullptr;
    MppBufferGroup output_buffer_group_ = nullptr;
    AVRational time_base_{0, 1};
    int output_width_ = 0, output_height_ = 0;
    int frame_step_ = 1;
    int64_t source_frame_duration_ms_ = 33;
    int64_t source_pts_origin_ms_ = AV_NOPTS_VALUE;
    int64_t last_media_pts_ms_ = AV_NOPTS_VALUE;
    uint64_t next_frame_id_ = 0, frame_index_ = 0;
    int mismatch_count_ = 0, warn_count_ = 0;
    struct PendingDecode {
        latency::TimePoint input_ready;
        latency::TimePoint submit_started;
    };
    latency::PendingFrames<PendingDecode> decode_pending_;
    latency::Stats total_time_, queue_time_, decode_time_, resize_time_, dispatch_time_;
    uint64_t idle_frames_ = 0; // 本窗口内，等包超时后未送新包而取出的图像数。
    latency::TimePoint stats_t_ = latency::Clock::now();
};
