#pragma once

#include "common/LatencyStats.hpp"
#include <utility>

namespace latency {

// 随消息按值传递；入队后生产者不再修改消费者持有的快照。
struct FrameTrace {
    bool valid = false;
    TimePoint input_ready{};
    TimePoint encode_begin{};
    TimePoint stream_begin{};
    TimePoint encode_end{};
};

// 单线程拥有的有界关联表。重复键无法可靠关联，保留歧义标记直到删除/过期。
template<class T, bool Timed = true>
class PendingFrames {
public:
    void add(int64_t key, T value, TimePoint now) {
        expire(now);
        auto it = locate(key);
        if (it != entries_.end()) {
            it->ambiguous = true;
            return;
        }
        if (entries_.size() == 256) entries_.pop_front();
        entries_.push_back({key, std::move(value), now, false});
    }

    T* find(int64_t key, TimePoint now) {
        expire(now);
        auto it = locate(key);
        return it == entries_.end() || it->ambiguous ? nullptr : &it->value;
    }

    void erase(int64_t key) {
        auto it = locate(key);
        if (it != entries_.end()) entries_.erase(it);
    }

    void expire(TimePoint now) {
        if constexpr (Timed) {
            while (!entries_.empty() && now - entries_.front().created >= std::chrono::seconds(10))
                entries_.pop_front();
        }
    }

    size_t size() const { return entries_.size(); }

private:
    struct Entry { int64_t key; T value; TimePoint created; bool ambiguous; };
    std::deque<Entry> entries_;
    auto locate(int64_t key) {
        return std::find_if(entries_.begin(), entries_.end(),
                            [key](const Entry& e) { return e.key == key; });
    }
};

// 推流线程独占；四项使用同一批成功完整输出的帧。分片编码/发送允许重叠。
class FrameLatency {
public:
    bool observe(int64_t id, uint32_t part, bool last, const FrameTrace& trace,
                 bool handled, bool picture, TimePoint finished) {
        auto* progress = pending_.find(id, finished);
        if (!progress) {
            if (part != 0) return false; // 首片缺失或连接已切换。
            pending_.add(id, Progress{}, finished);
            progress = pending_.find(id, finished);
        }
        if (progress->done) return false;
        progress->valid = progress->valid && handled && trace.valid && part == progress->next;
        progress->picture = progress->picture || picture;
        ++progress->next;
        if (!last) return false;
        progress->done = true; // 保留完成标记，避免重复末片重复计数。
        if (!progress->valid || !progress->picture ||
            trace.encode_begin < trace.input_ready || trace.stream_begin < trace.encode_begin ||
            trace.encode_end < trace.stream_begin || finished < trace.encode_end ||
            finished - trace.input_ready >= std::chrono::seconds(10)) return false;
        total.add(trace.input_ready, finished);
        decode.add(trace.input_ready, trace.encode_begin);
        encode.add(trace.encode_begin, trace.encode_end);
        stream.add(trace.stream_begin, finished);
        return true;
    }

    void expire(TimePoint now) { pending_.expire(now); }
    void reset_connection() { pending_ = {}; }
    void reset_window() { total = decode = encode = stream = {}; }
    Stats total, decode, encode, stream;

private:
    struct Progress { uint32_t next = 0; bool valid = true; bool picture = false; bool done = false; };
    PendingFrames<Progress> pending_;
};

// 同一帧的所有分片复用一次归一化结果，不能逐片给时间戳加一帧。
class OutputTimeline {
public:
    int64_t timestamp(int64_t token, int64_t media_pts, int fps, TimePoint now) {
        if (auto* pts = frames_.find(token, now)) return *pts;
        if (origin_ < 0) origin_ = media_pts;
        int64_t pts = std::max<int64_t>(0, media_pts - origin_);
        if (last_ >= 0 && pts <= last_) pts = last_ + std::max<int64_t>(1, 1000 / fps);
        last_ = pts;
        frames_.add(token, pts, now);
        return pts;
    }

private:
    int64_t origin_ = -1, last_ = -1;
    // 媒体时间戳映射保持有界，但不因计时超时改变晚到分片的时间戳。
    PendingFrames<int64_t, false> frames_;
};

} // namespace latency
