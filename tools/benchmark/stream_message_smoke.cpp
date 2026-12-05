// 主机测试：只替代 FFmpeg 的释放函数，检查真实 StreamMessage/BlockingQueue 的所有权和并发语义。
// 不调用解码器、网络、MPP 或 RGA。
/* c++ -std=c++17 -Wall -Wextra -Werror -pthread -Isrc
       -Ithird_party/atk-arm64/ffmpeg-rkmpp/include
       tools/benchmark/stream_message_smoke.cpp -o /tmp/stream_message_smoke */
#include "capture/StreamMessage.hpp"
#include "common/BlockingQueue.hpp"
#include "common/LatencyStats.hpp"
#include <atomic>
#include <cassert>
#include <future>
#include <iostream>
#include <type_traits>

using namespace std::chrono_literals;
static std::atomic<int> packets_freed{0}, parameters_freed{0};

// 测试包由 new 创建，不与实际 FFmpeg 的 av_malloc/AVBufferRef 混用。
extern "C" void av_packet_free(AVPacket** packet) {
    if (!*packet) return;
    delete[] (*packet)->data;
    delete *packet;
    *packet = nullptr;
    ++packets_freed;
}
extern "C" void avcodec_parameters_free(AVCodecParameters** parameters) {
    if (!*parameters) return;
    delete[] (*parameters)->extradata;
    delete *parameters;
    *parameters = nullptr;
    ++parameters_freed;
}

static StreamMessage packet(uint64_t generation, int64_t pts) {
    StreamMessage message;
    message.kind = StreamMessage::Kind::Packet;
    message.generation = generation;
    message.packet.reset(new AVPacket{});
    message.packet->data = new uint8_t[8]{};
    message.packet->pts = pts;
    return message;
}

int main() {
    static_assert(!std::is_copy_constructible_v<StreamMessage>);
    static_assert(std::is_nothrow_move_constructible_v<StreamMessage>);
    {
        BlockingQueue<StreamMessage> queue(4);
        auto input = packet(1, 100);
        const auto* descriptor = input.packet.get();
        const auto* payload = input.packet->data;
        assert(queue.push(std::move(input)));
        assert(!input.packet);
        StreamMessage output;
        assert(queue.pop(output));
        assert(output.packet.get() == descriptor && output.packet->data == payload);
        assert(output.packet->pts == 100 && packets_freed == 0);
    }
    assert(packets_freed == 1); // 消费者最终释放恰好一次。

    {
        BlockingQueue<StreamMessage> queue(1);
        assert(queue.push(packet(1, 101)));
        std::promise<void> entered;
        auto producer = std::async(std::launch::async, [&] {
            auto message = packet(1, 102);
            entered.set_value();
            return queue.push(std::move(message));
        });
        entered.get_future().wait();
        assert(producer.wait_for(20ms) == std::future_status::timeout);
        queue.close();
        assert(producer.wait_for(1s) == std::future_status::ready);
        assert(!producer.get());
        assert(packets_freed == 2); // 被 close 拒绝的包也会释放。
        StreamMessage remaining;
        assert(queue.pop(remaining)); // close 不会自动丢弃已有项。
        remaining = {};
        assert(!queue.pop(remaining));
    }
    assert(packets_freed == 3);
    {
        BlockingQueue<StreamMessage> queue(4);
        auto consumer = std::async(std::launch::async, [&] {
            StreamMessage message;
            return queue.pop(message);
        });
        assert(consumer.wait_for(20ms) == std::future_status::timeout);
        queue.close();
        assert(consumer.wait_for(1s) == std::future_status::ready);
        assert(!consumer.get());
    }
    {
        // 重连边界和重复 PTS：FIFO 保证旧包 -> End -> 新 Start -> 新包。
        BlockingQueue<StreamMessage> queue(4);
        assert(queue.push(packet(1, 0)));
        StreamMessage end;
        end.generation = 1;
        assert(queue.push(std::move(end)));
        StreamMessage start;
        start.kind = StreamMessage::Kind::Start;
        start.generation = 2;
        start.parameters.reset(new AVCodecParameters{});
        start.parameters->extradata = new uint8_t[4]{};
        assert(queue.push(std::move(start)));
        assert(queue.push(packet(2, 0)));
        queue.close();
        StreamMessage message;
        assert(queue.pop(message) && message.generation == 1);
        latency::PtsTracker timing;
        timing.submit(message.packet->pts, latency::TimePoint{});
        assert(queue.pop(message) && message.kind == StreamMessage::Kind::End);
        timing = {}; // 与 DecodeThread::reset 的会话边界一致。
        assert(queue.pop(message) && message.kind == StreamMessage::Kind::Start);
        assert(message.generation == 2 && message.parameters);
        assert(queue.pop(message) && message.generation == 2);
        assert(parameters_freed == 1);
        timing.submit(message.packet->pts, latency::TimePoint{} + 10ms);
        latency::Stats duration;
        assert(timing.complete(0, latency::TimePoint{} + 15ms, duration));
        assert(duration.average_ms() == 5.0 && timing.discarded == 0);
        assert(!queue.pop(message));
    }
    assert(packets_freed == 5);
    std::cout << "stream_message_smoke: ownership, close wakeups and session ordering passed\n";
}
