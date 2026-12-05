#pragma once

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <iomanip>
#include <ostream>
#include <string>

namespace latency {

using Clock = std::chrono::steady_clock;
using TimePoint = Clock::time_point;

// 每个统计对象仅由所属工作线程访问。毫秒使用浮点数，保留亚毫秒精度。
struct Stats {
    uint64_t samples = 0;
    double total_ms = 0;

    void add(TimePoint start, TimePoint end = Clock::now()) {
        add_ms(std::chrono::duration<double, std::milli>(end - start).count());
    }

    void add_ms(double ms) {
        ++samples;
        total_ms += ms;
    }

    double average_ms() const { return samples ? total_ms / samples : 0.0; }

    // 所有耗时只打印窗口平均值；无样本显示 na。
    void write(std::ostream& out, const char* name) const {
        out << ' ' << name << "_ms=";
        if (samples) out << std::fixed << std::setprecision(2) << average_ms();
        else out << "na";
    }
};

// PTS 只作关联键，耗时使用单调时钟。跨统计窗口保留未完成记录。
// 缺失输出时只保留最近 256 个计时样本，不改变编解码器的帧队列。
class PtsTracker {
public:
    void submit(int64_t pts, TimePoint start) {
        submit(pts, start, start);
    }

    // stage_start 是该帧进入本阶段的时间，start 是提交给编解码器的时间。
    void submit(int64_t pts, TimePoint start, TimePoint stage_start) {
        auto duplicate = find(pts);
        if (duplicate != pending_.end()) {
            // 相同 PTS 尚未完成时无法辨认输出属于哪次提交，排除该样本。
            duplicate->ambiguous = true;
            ++discarded;
            return;
        }
        if (pending_.size() == 256) {
            pending_.pop_front();
            ++discarded;
        }
        pending_.push_back({pts, start, stage_start, false});
    }

    bool complete(int64_t pts, TimePoint end, Stats& stats, TimePoint* stage_start = nullptr) {
        auto it = find(pts);
        if (it == pending_.end()) {
            ++unmatched;
            return false;
        }
        if (it->ambiguous) {
            pending_.erase(it);
            ++unmatched;
            return false;
        }
        stats.add(it->start, end);
        if (stage_start) *stage_start = it->stage_start;
        pending_.erase(it);
        return true;
    }

    size_t pending() const { return pending_.size(); }
    uint64_t unmatched = 0;
    uint64_t discarded = 0;

private:
    struct Entry { int64_t pts; TimePoint start; TimePoint stage_start; bool ambiguous; };
    std::deque<Entry> pending_;
    std::deque<Entry>::iterator find(int64_t pts) {
        return std::find_if(pending_.begin(), pending_.end(),
                            [pts](const Entry& item) { return item.pts == pts; });
    }
};

// 三条线程都先组装完整日志；一次 stdio 写出，避免统计字段互相穿插。
inline void write_line(const std::string& line) {
    const std::string text = line + '\n';
    std::fwrite(text.data(), 1, text.size(), stderr);
    std::fflush(stderr);
}

}  // namespace latency
