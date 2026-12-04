#include "capture/PullStreamThread.hpp"
#include "common/LatencyStats.hpp"
#include <chrono>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <thread>
extern "C" {
#include <libavformat/avformat.h>
}

namespace {
struct InputDeleter {
    void operator()(AVFormatContext* context) const { avformat_close_input(&context); }
};
} // namespace

PullStreamThread::PullStreamThread(const PullStreamConfig& cfg, BlockingQueue<StreamMessage>& packets,
                                   std::atomic<bool>& running,
                                   std::atomic<uint64_t>& reconnect_generation)
    : cfg_(cfg), packet_queue_(packets), running_(running), reconnect_generation_(reconnect_generation) {}

std::string PullStreamThread::log_tag() const { return "[channel=" + cfg_.channel_id + "] "; }

void PullStreamThread::run() {
    latency::Stats read_time, enqueue_time, total_time;
    auto stats_t = latency::Clock::now();
    while (running_) {
        const uint64_t generation = ++generation_;
        AVFormatContext* context = avformat_alloc_context();
        if (!context)
            throw std::bad_alloc();
        context->interrupt_callback = {interrupt_callback, this};
        AVDictionary* options = nullptr;
        av_dict_set(&options, "rtsp_transport", "tcp", 0);
        av_dict_set(&options, "stimeout", "5000000", 0);
        av_dict_set(&options, "rw_timeout", "5000000", 0);
        std::cout << log_tag() << "[PullStream] Connecting to " << cfg_.url << "...\n";
        const int opened = avformat_open_input(&context, cfg_.url.c_str(), nullptr, &options);
        av_dict_free(&options);
        std::unique_ptr<AVFormatContext, InputDeleter> input(context);
        if (opened < 0) {
            char error[256];
            av_strerror(opened, error, sizeof(error));
            std::cerr << log_tag() << "[PullStream] open failed: " << error << '\n';
            for (int i = 0; i < cfg_.reconnect_sec && running_; ++i)
                std::this_thread::sleep_for(std::chrono::seconds(1));
            continue;
        }
        if (avformat_find_stream_info(context, nullptr) < 0) {
            std::cerr << log_tag() << "[PullStream] find stream info failed\n";
            input.reset();
            if (running_)
                std::this_thread::sleep_for(std::chrono::seconds(1));
            continue;
        }
        const int video_index = av_find_best_stream(context, AVMEDIA_TYPE_VIDEO, -1, -1, nullptr, 0);
        if (video_index < 0) {
            std::cerr << log_tag() << "[PullStream] no video stream\n";
            input.reset();
            if (running_)
                std::this_thread::sleep_for(std::chrono::seconds(1));
            continue;
        }
        const AVStream* video = context->streams[video_index];
        StreamMessage start;
        start.kind = StreamMessage::Kind::Start;
        start.generation = generation;
        start.parameters.reset(avcodec_parameters_alloc());
        if (!start.parameters)
            throw std::bad_alloc();
        if (avcodec_parameters_copy(start.parameters.get(), video->codecpar) < 0)
            throw std::runtime_error("copy codec parameters failed");
        start.time_base = video->time_base;
        if (video->avg_frame_rate.den > 0)
            start.source_fps = av_q2d(video->avg_frame_rate);
        else if (video->r_frame_rate.den > 0)
            start.source_fps = av_q2d(video->r_frame_rate);
        if (!packet_queue_.push(std::move(start)))
            break;

        while (running_ && reconnect_generation_ != generation) {
            StreamMessage message;
            message.kind = StreamMessage::Kind::Packet;
            message.generation = generation;
            // 这里只分配 AVPacket 描述对象，由 unique_ptr 接管；压缩数据在 av_read_frame 中取得。
            message.packet.reset(av_packet_alloc());
            if (!message.packet)
                throw std::bad_alloc();
            const auto read_started = latency::Clock::now();
            const int ret = av_read_frame(context, message.packet.get());
            const auto read_finished = latency::Clock::now();
            if (ret < 0) {
                if (running_) {
                    char error[256];
                    av_strerror(ret, error, sizeof(error));
                    std::cerr << log_tag() << "[PullStream] read ended: " << error << '\n';
                }
                break;
            }
            if (message.packet->stream_index != video_index)
                continue;
            // 无限期等待空位，不因超时丢掉压缩包；stop/解码失败通过 close 唤醒。
            if (!packet_queue_.push(std::move(message)))
                break;
            const auto enqueued_at = latency::Clock::now();
            read_time.add(read_started, read_finished);
            enqueue_time.add(read_finished, enqueued_at);
            total_time.add(read_started, enqueued_at);
            if (std::chrono::duration<double>(enqueued_at - stats_t).count() >= 10.0) {
                std::ostringstream log;
                log << "[Pull] channel=" << cfg_.channel_id << " avg";
                total_time.write(log, "total");
                read_time.write(log, "read");
                enqueue_time.write(log, "enqueue");
                latency::write_line(log.str());
                read_time = enqueue_time = total_time = {};
                stats_t = enqueued_at;
            }
        }
        input.reset();
        // End 在旧包之后、新 Start 之前：解码线程重置上下文及 PTS 关联记录。
        StreamMessage end;
        end.generation = generation;
        if (!running_ || !packet_queue_.push(std::move(end)))
            break;
        std::cout << log_tag() << "[PullStream] Connection closed. Reconnecting...\n";
    }
}

int PullStreamThread::interrupt_callback(void* opaque) {
    const auto* self = static_cast<const PullStreamThread*>(opaque);
    return !self->running_.load() || (self->reconnect_generation_.load() == self->generation_.load());
}
