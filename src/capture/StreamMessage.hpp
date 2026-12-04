#pragma once

#include <memory>
extern "C" {
#include <libavcodec/avcodec.h>
}

struct PacketDeleter {
    void operator()(AVPacket* packet) const { av_packet_free(&packet); }
};
struct CodecParametersDeleter {
    void operator()(AVCodecParameters* parameters) const { avcodec_parameters_free(&parameters); }
};
using PacketPtr = std::unique_ptr<AVPacket, PacketDeleter>;
using CodecParametersPtr = std::unique_ptr<AVCodecParameters, CodecParametersDeleter>;

// 单生产者、单消费者 FIFO：Start -> Packet... -> End -> Start...
// Start 独立持有参数快照，不向解码线程暴露 AVStream/AVFormatContext。
// Packet 只移动所有权，跨线程不复制压缩数据。End 丢弃旧解码器的缓存帧。
struct StreamMessage {
    enum class Kind { Start, Packet, End };
    Kind kind = Kind::End;
    uint64_t generation = 0; // 每次连接递增，用于隔离异步到达的解码错误。
    CodecParametersPtr parameters;
    AVRational time_base{0, 1};
    double source_fps = 0;
    PacketPtr packet;
};
