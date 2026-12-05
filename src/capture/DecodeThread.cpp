#include "capture/DecodeThread.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include "im2d.h"
#include "rga.h"
extern "C" {
#include <libavutil/imgutils.h>
#include <libavutil/hwcontext_drm.h>
#include <libavutil/opt.h>
}

// 只接受 DMA-BUF 描述符输出，图像缩放由 RGA 完成。
static AVPixelFormat choose_drm_prime(AVCodecContext*, const AVPixelFormat* formats) {
    for (const AVPixelFormat* format = formats; *format != AV_PIX_FMT_NONE; ++format) {
        if (*format == AV_PIX_FMT_DRM_PRIME)
            return *format;
    }
    std::cerr << "[Decode] decoder does not offer DRM_PRIME output\n";
    return AV_PIX_FMT_NONE;
}

static bool rga_resize_fd(int src_fd, int src_stride, int src_vstride, int dst_fd, int dst_stride, int sw,
                          int sh, int dw, int dh) {
    rga_buffer_t src_buf = wrapbuffer_fd(src_fd, sw, sh, RK_FORMAT_YCbCr_420_SP, // NV12半平面布局
                                         src_stride, src_vstride);
    rga_buffer_t dst_buf = wrapbuffer_fd(dst_fd, dw, dh, RK_FORMAT_YCbCr_420_SP, dst_stride, dh);
    rga_buffer_t pat_buf{};
    if (imconfig(IM_CONFIG_SCHEDULER_CORE, IM_SCHEDULER_RGA3_CORE0 | IM_SCHEDULER_RGA3_CORE1) !=
        IM_STATUS_SUCCESS)
        return false;
    const IM_STATUS ret = improcess(src_buf, dst_buf, pat_buf, im_rect{0, 0, sw, sh}, im_rect{0, 0, dw, dh},
                                    im_rect{0, 0, 0, 0}, IM_SYNC);
    if (ret <= 0) {
        std::cerr << "[Decode] RGA DMA-BUF resize failed: " << imStrError(ret) << " (" << ret << ")\n"
                  << std::flush;
        return false;
    }
    return true;
}

DecodeThread::DecodeThread(const PullStreamConfig& cfg, BlockingQueue<StreamMessage>& packets,
                           BlockingQueue<Frame>& enc_queue, std::function<bool(Frame)> submit_inference,
                           std::atomic<bool>& running, std::atomic<uint64_t>& reconnect_generation)
    : cfg_(cfg), packets_(packets), enc_queue_(enc_queue), submit_inference_(std::move(submit_inference)),
      running_(running), reconnect_generation_(reconnect_generation) {}

DecodeThread::~DecodeThread() {
    reset();
    av_frame_free(&frame_);
    if (output_buffer_group_)
        mpp_buffer_group_put(output_buffer_group_);
}

std::string DecodeThread::log_tag() const { return "[channel=" + cfg_.channel_id + "] "; }

void DecodeThread::reset() {
    if (frame_)
        av_frame_unref(frame_);
    avcodec_free_context(&codec_ctx_);
    decode_pending_ = {};
    frame_index_ = 0;
    source_pts_origin_ms_ = last_media_pts_ms_ = AV_NOPTS_VALUE;
    // next_frame_id_ 跨重连保持递增；原始 PTS 匹配仅在本次连接内有效。
}

void DecodeThread::run() {
    frame_ = av_frame_alloc();
    if (!frame_)
        throw std::bad_alloc();
    if (mpp_buffer_group_get_internal(&output_buffer_group_, MPP_BUFFER_TYPE_DRM) != MPP_OK)
        throw std::runtime_error("failed to create DRM output buffer group");
    StreamMessage message;
    uint64_t active_generation = 0;
    constexpr int idle_poll_ms = 2; // 对照实验：避免取输出完全依赖下一个输入包到来。
    while (running_) {
        const bool got_message = packets_.pop(message, codec_ctx_ ? idle_poll_ms : -1);
        if (!running_)
            break;
        if (!got_message) {
            if (packets_.is_closed()) break;
            // 超时只尝试接收现有输出，不送空包/EOS，也不并发访问 AVCodecContext。
            if (codec_ctx_ && receive(true) < 0) {
                reset();
                reconnect_generation_ = active_generation;
            }
            report_latency();
            continue;
        }
        switch (message.kind) {
        case StreamMessage::Kind::Start:
            reset();
            active_generation = message.generation;
            if (!open(message))
                throw std::runtime_error("decoder initialization failed");
            break;
        case StreamMessage::Kind::Packet:
            // 解码错误后丢弃旧会话余包，等待 End/Start 重建上下文。
            if (codec_ctx_ && !decode(message.packet.get(), message.input_ready)) {
                reset();
                reconnect_generation_ = message.generation;
            }
            break;
        case StreamMessage::Kind::End:
            reset();
            active_generation = 0;
            break;
        }
        message = {}; // 包被接受后释放自己的引用，不将其留到下一次阻塞 pop。
        report_latency();
    }
    reset();
}

bool DecodeThread::open(const StreamMessage& start) {
    // 只使用 Rockchip 硬解码器，要求输出 DRM_PRIME DMA buffer。
    const char* decoder_name = nullptr;
    if (start.parameters->codec_id == AV_CODEC_ID_H264) {
        decoder_name = "h264_rkmpp";
    } else if (start.parameters->codec_id == AV_CODEC_ID_HEVC) {
        decoder_name = "hevc_rkmpp";
    } else {
        std::cerr << log_tag() << "[Decode] hardware-only decoding supports H.264/HEVC only\n";
        return false;
    }
    const AVCodec* selected_codec = avcodec_find_decoder_by_name(decoder_name);
    if (!selected_codec) {
        std::cerr << log_tag() << "[Decode] missing hardware decoder " << decoder_name << "\n" << std::flush;
        return false;
    }
    std::cout << log_tag() << "[Decode] decoder=" << decoder_name << "\n";
    codec_ctx_ = avcodec_alloc_context3(selected_codec); // 这里只是在初始化并创建特定的解码器上下文
    if (!codec_ctx_) {
        std::cerr << "[Decode] avcodec_alloc_context3 failed\n" << std::flush;
        return false;
    }

    int ret = avcodec_parameters_to_context(
        codec_ctx_, start.parameters.get()); // 这里是复制视频流汇总对应编码器上下文的具体参数
    if (ret < 0) {
        std::cerr << "[Decode] avcodec_parameters_to_context failed\n" << std::flush;
        return false;
    }

    codec_ctx_->thread_count = 1;
    codec_ctx_->thread_type = 0;
    codec_ctx_->get_format = choose_drm_prime;
    time_base_ = start.time_base;
    codec_ctx_->pkt_timebase = time_base_;
    av_opt_set(codec_ctx_->priv_data, "afbc", "off", 0);
    av_opt_set(codec_ctx_->priv_data, "buf_mode", "half", 0);
    ret = avcodec_open2(
        codec_ctx_, selected_codec,
        nullptr); // ff_ret = avcodec_open2(pCodecCtx, pCodec, nullptr); 打开并初始化ffmpeg解码器
    if (ret < 0) {
        std::cerr << "[Decode] avcodec_open2 failed\n" << std::flush;
        return false;
    }

    std::cout << "[Decode] Successfully connected & opened decoder. Resolution: " << codec_ctx_->width << "x"
              << codec_ctx_->height << ", Format: " << av_get_pix_fmt_name(codec_ctx_->pix_fmt) << "\n"
              << std::flush;

    const double source_fps = start.source_fps;
    int target_fps = cfg_.fps;
    frame_step_ = 1;
    if (source_fps > 0.0 && target_fps > 0) {
        frame_step_ = std::max(1, (int)std::round(source_fps / target_fps));
    }
    std::cout << "[Decode] channel=" << cfg_.channel_id << " source_fps=" << (int)std::round(source_fps)
              << " target_fps=" << target_fps << " frame_step=" << frame_step_ << "\n"
              << std::flush;

    output_width_ = cfg_.output_width > 0 ? cfg_.output_width : codec_ctx_->width;
    output_height_ = cfg_.output_height > 0 ? cfg_.output_height : codec_ctx_->height;
    if (output_width_ <= 0 || output_height_ <= 0 || (output_width_ & 1) || (output_height_ & 1)) {
        std::cerr << log_tag() << "[Decode] invalid decoded output size " << output_width_ << "x"
                  << output_height_ << "\n"
                  << std::flush;
        return false;
    }
    const bool resize_after_decode =
        output_width_ != codec_ctx_->width || output_height_ != codec_ctx_->height;
    if (resize_after_decode) {
        std::cout << log_tag() << "[Decode] post_decode_resize=" << codec_ctx_->width << "x"
                  << codec_ctx_->height << " -> " << output_width_ << "x" << output_height_
                  << " (RGA DMA-BUF path)\n"
                  << std::flush;
    }

    source_frame_duration_ms_ =
        source_fps > 0.0 ? std::max<int64_t>(1, static_cast<int64_t>(std::llround(1000.0 / source_fps))) : 33;
    return true;
}

bool DecodeThread::decode(const AVPacket* packet, latency::TimePoint input_ready) {
    // 同一个包遇到 EAGAIN 必须保留，先取输出，再重试送入。
    const auto submit_started = latency::Clock::now();
    while (running_) {
        const int ret = avcodec_send_packet(codec_ctx_, packet);
        if (ret == 0) {
            if (packet->pts != AV_NOPTS_VALUE)
                decode_pending_.add(packet->pts, {input_ready, submit_started}, latency::Clock::now());
            return receive() >= 0;
        }
        if (ret != AVERROR(EAGAIN)) {
            std::cerr << log_tag() << "[Decode] send_packet failed: " << ret << '\n';
            return false;
        }
        // send/receive 同时 EAGAIN 违反 FFmpeg 状态机约定，不能忙循环。
        if (receive() <= 0) {
            std::cerr << log_tag() << "[Decode] no progress after send EAGAIN; reconnecting\n";
            return false;
        }
    }
    return true;
}

int DecodeThread::receive(bool idle_poll) {
    int count = 0;
    while (running_) {
        const int ret = avcodec_receive_frame(codec_ctx_, frame_);
        if (ret == AVERROR(EAGAIN))
            return count;
        if (ret < 0) {
            std::cerr << log_tag() << "[Decode] receive_frame failed: " << ret << '\n';
            return -1;
        }
        ++count;
        if (idle_poll) ++idle_frames_;
        dispatch(latency::Clock::now());
        av_frame_unref(frame_);
    }
    return count;
}

void DecodeThread::dispatch(latency::TimePoint received_at) {
    // 使用未归一化的原始 PTS；不拿媒体时间戳直接减单调时钟。
    const int64_t output_pts = frame_->pts != AV_NOPTS_VALUE ? frame_->pts : frame_->best_effort_timestamp;
    latency::FrameTrace trace;
    PendingDecode timing{};
    if (auto* pending = decode_pending_.find(output_pts, received_at)) {
        timing = *pending;
        trace.valid = true;
        trace.input_ready = timing.input_ready;
    }
    decode_pending_.erase(output_pts);
    int w = frame_->width;
    int h = frame_->height;
    if (w != cfg_.width || h != cfg_.height || (w & 1) || (h & 1)) {
        if (mismatch_count_++ % 30 == 0) {
            std::cerr << log_tag() << "[Decode] Decoded resolution " << w << "x" << h
                      << " does not match configured source " << cfg_.width << "x" << cfg_.height
                      << "; dropping frame\n"
                      << std::flush;
        }
        return;
    }

    frame_index_++;
    if (frame_step_ > 1 && (frame_index_ % frame_step_ != 0)) {
        return;
    }

    const size_t frame_size = static_cast<size_t>(output_width_) * output_height_ * 3 / 2;

    Frame frame_obj; // 自定义的frame结构体，后面我自己改一下，它需要包含一个对DMA缓冲池的引用计数。
    frame_obj.width = output_width_;
    frame_obj.height = output_height_;
    frame_obj.frame_id = ++next_frame_id_;
    frame_obj.pixel_format = PixelFormat::NV12;
    int64_t media_pts_ms = AV_NOPTS_VALUE;
    if (frame_->best_effort_timestamp != AV_NOPTS_VALUE && time_base_.num > 0 && time_base_.den > 0) {
        media_pts_ms = av_rescale_q(frame_->best_effort_timestamp, time_base_, AVRational{1, 1000});
        if (source_pts_origin_ms_ == AV_NOPTS_VALUE) {
            source_pts_origin_ms_ = media_pts_ms;
        }
        media_pts_ms -= source_pts_origin_ms_;
    }
    const int64_t fallback_step_ms = source_frame_duration_ms_ * frame_step_;
    if (media_pts_ms == AV_NOPTS_VALUE ||
        (last_media_pts_ms_ != AV_NOPTS_VALUE && media_pts_ms <= last_media_pts_ms_)) {
        media_pts_ms = last_media_pts_ms_ == AV_NOPTS_VALUE ? 0 : last_media_pts_ms_ + fallback_step_ms;
    }
    last_media_pts_ms_ = media_pts_ms;
    frame_obj.pts_ms = media_pts_ms;
    frame_obj.timestamp_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                 std::chrono::steady_clock::now().time_since_epoch())
                                 .count();

    const bool drm_frame = frame_->format == AV_PIX_FMT_DRM_PRIME; // 仅处理硬解码的 DRM_PRIME 输出
    if (drm_frame) {
        const auto* descriptor = reinterpret_cast<const AVDRMFrameDescriptor*>(frame_->data[0]);
        if (!descriptor || descriptor->nb_objects <= 0 || descriptor->nb_objects > AV_DRM_MAX_PLANES ||
            descriptor->nb_layers != 1) {
            std::cerr << log_tag() << "[Decode] invalid DRM_PRIME descriptor\n";
            return;
        }
        const auto& layer = descriptor->layers[0];
        // DRM_FORMAT_NV12 FourCC，避免引入板端缺失的 drm_fourcc.h。
        constexpr uint32_t nv12_fourcc = 0x3231564e;
        if (layer.format != nv12_fourcc || layer.nb_planes != 2) {
            std::cerr << log_tag() << "[Decode] expected two-plane NV12 DRM layout\n";
            return;
        }
        const auto& plane = layer.planes[0];
        const int object_index = plane.object_index;
        if (object_index < 0 || object_index >= descriptor->nb_objects) {
            return;
        }
        const int src_fd = descriptor->objects[object_index].fd;
        const int src_stride = static_cast<int>(plane.pitch);
        // 从 UV 偏移推导垂直 stride，支持解码器的行高对齐填充。
        if (src_fd < 0 || src_stride < w || plane.offset != 0 ||
            layer.planes[1].object_index != object_index || layer.planes[1].pitch != plane.pitch ||
            layer.planes[1].offset < plane.pitch * h || layer.planes[1].offset % plane.pitch != 0 ||
            descriptor->objects[object_index].format_modifier != 0) {
            std::cerr << log_tag() << "[Decode] unsupported DMA-BUF layout\n";
            return;
        }

        const int src_vstride = static_cast<int>(layer.planes[1].offset / plane.pitch);
        // 复制到应用自己的缓冲，避免叠框修改解码器的参考帧。
        MppBuffer output_buffer = nullptr; // 输出的buffer句柄由MPP创建
        const MPP_RET buffer_ret = mpp_buffer_get(output_buffer_group_, &output_buffer, frame_size);
        if (buffer_ret != MPP_OK || !output_buffer) {
            std::cerr << log_tag() << "[Decode] DRM output buffer allocation failed\n";
            return;
        }
        const int dst_fd = mpp_buffer_get_fd(output_buffer);
        const int dst_stride = output_width_;
        const bool rga_ok = rga_resize_fd(src_fd, src_stride, src_vstride, dst_fd, dst_stride, w, h,
                                          output_width_, output_height_);
        if (!rga_ok) {
            mpp_buffer_put(output_buffer);
            return;
        }
        frame_obj.dma_buffer = std::make_shared<MppBufferHolder>(output_buffer);
        frame_obj.dma_stride = dst_stride;
    } else {
        // 不再接受 CPU 像素输出格式。
        if (warn_count_++ % 100 == 0) {
            std::cerr << log_tag() << "[Decode] Warning: Unsupported frame format " << frame_->format << " ("
                      << av_get_pix_fmt_name((AVPixelFormat)frame_->format) << "). Skipping...\n"
                      << std::flush;
        }
        return;
    }

    // 与 V4L2 路径一致：编码队列满时最多等待 100ms。
    // 拉流/解码偶发 burst 不应因容量为 1 的队列立即丢掉编码帧；
    // 有界等待仍可在编码真正卡住时避免无限阻塞。
    if (running_) {
        trace.encode_begin = latency::Clock::now();
        frame_obj.trace = trace;
        enc_queue_.push(frame_obj, 100);
        submit_inference_(std::move(frame_obj));
        const auto dispatched_at = latency::Clock::now();
        // 按同一帧的 PTS 关联，跨多次 send/receive；不是一次 API 调用的耗时。
        // 这组统计包含分发尝试，独立于推流端仅统计成功输出帧的 [Latency]。
        if (trace.valid) {
            queue_time_.add(timing.input_ready, timing.submit_started);
            decode_time_.add(timing.submit_started, received_at);
            resize_time_.add(received_at, trace.encode_begin);
            dispatch_time_.add(trace.encode_begin, dispatched_at);
            total_time_.add(timing.input_ready, dispatched_at);
        }
    }
}

void DecodeThread::report_latency() {
    const auto now = latency::Clock::now();
    if (now - stats_t_ < std::chrono::seconds(10)) return;
    std::ostringstream log;
    log << "[Decode] channel=" << cfg_.channel_id << " frames=" << total_time_.samples
        << " idle_frames=" << idle_frames_ << " avg";
    total_time_.write(log, "total");
    queue_time_.write(log, "queue");
    decode_time_.write(log, "decode");
    resize_time_.write(log, "resize");
    dispatch_time_.write(log, "dispatch");
    latency::write_line(log.str());
    total_time_ = queue_time_ = decode_time_ = resize_time_ = dispatch_time_ = {};
    idle_frames_ = 0;
    stats_t_ = now;
}
