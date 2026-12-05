// Host only: c++ -std=c++17 -Wall -Wextra -Werror -Isrc tools/benchmark/frame_latency_smoke.cpp -o /tmp/frame_latency_smoke
#include "common/FrameLatency.hpp"
#include <cassert>
#include <iostream>
#include <sstream>

using namespace std::chrono_literals;
using latency::TimePoint;

static latency::FrameTrace trace(TimePoint base, bool split = false) {
    return {true, base, base + 10ms, base + (split ? 15ms : 20ms), base + 20ms};
}

int main() {
    const TimePoint t{};
    latency::FrameLatency stats;
    auto single = trace(t);
    assert(stats.observe(1, 0, true, single, true, true, t + 25ms));
    assert(stats.total.average_ms() == 25);
    assert(stats.decode.average_ms() == 10);
    assert(stats.encode.average_ms() == 10);
    assert(stats.stream.average_ms() == 5);
    assert(!stats.observe(1, 0, true, single, true, true, t + 26ms)); // 重复末片
    assert(stats.total.samples == 1);

    // 编码与推流重叠；首片没有 EOI，不能提前结算。跨窗口也保留这帧的进度。
    auto split = trace(t + 100ms, true);
    auto first = split;
    first.encode_end = {};
    assert(!stats.observe(2, 0, false, first, true, true, t + 117ms));
    stats.reset_window();
    assert(stats.observe(2, 1, true, split, true, true, t + 126ms));
    assert(stats.total.samples == 1 && stats.total.average_ms() == 26);
    assert(stats.decode.average_ms() == 10 && stats.encode.average_ms() == 10);
    assert(stats.stream.average_ms() == 11); // 各阶段相加 31 > 总延迟 26。

    // 缺首片、中间片或末片；写失败和 flush 失败均通过 handled=false 传入。
    assert(!stats.observe(3, 1, true, split, true, true, t + 126ms));
    assert(!stats.observe(4, 0, false, first, true, true, t + 117ms));
    assert(!stats.observe(4, 2, true, split, true, true, t + 126ms));
    assert(!stats.observe(5, 0, false, first, true, true, t + 117ms));
    assert(!stats.observe(6, 0, false, first, false, true, t + 117ms));
    assert(!stats.observe(6, 1, true, split, true, true, t + 126ms));
    assert(!stats.observe(7, 0, true, split, false, true, t + 126ms));
    auto invalid = split;
    invalid.valid = false; // 编码端发现分片入队失败。
    assert(!stats.observe(8, 0, false, first, true, true, t + 117ms));
    assert(!stats.observe(8, 1, true, invalid, true, true, t + 126ms));
    assert(stats.total.samples == 1);

    // 参数集本身不是画面；已成功处理的头部可与后续画面片共同构成一帧。
    assert(!stats.observe(9, 0, true, single, true, false, t + 25ms));
    assert(!stats.observe(10, 0, false, first, true, false, t + 117ms));
    assert(stats.observe(10, 1, true, split, true, true, t + 126ms));
    assert(stats.total.samples == 2);

    // 输入未关联、异常时间线、超时帧不能伪装成 0ms。
    assert(!stats.observe(11, 0, true, {}, true, true, t + 25ms));
    auto wrong = single;
    wrong.encode_begin = t + 30ms;
    assert(!stats.observe(12, 0, true, wrong, true, true, t + 25ms));
    assert(!stats.observe(13, 0, true, single, true, true, t + 11s));
    assert(stats.total.samples == 2);

    // 输出重连使半帧失效，完整的新帧仍可计入；清空连接不清空窗口成功样本。
    assert(!stats.observe(14, 0, false, first, true, true, t + 117ms));
    stats.reset_connection();
    assert(!stats.observe(14, 1, true, split, true, true, t + 126ms));
    assert(stats.observe(15, 0, true, single, true, true, t + 25ms));
    assert(stats.total.samples == 3);
    assert(stats.decode.samples == 3 && stats.encode.samples == 3 && stats.stream.samples == 3);

    // 异步/乱序回包按键关联，重复键排除；新解码会话允许相同原始 PTS。
    latency::PendingFrames<int> pending;
    pending.add(100, 1, t);
    pending.add(200, 2, t + 1ms);
    assert(*pending.find(200, t + 2ms) == 2);
    assert(*pending.find(100, t + 2ms) == 1);
    pending.add(100, 3, t + 3ms);
    assert(!pending.find(100, t + 4ms));
    assert(!pending.find(999, t + 4ms));
    pending = {};
    pending.add(100, 4, t + 5ms);
    assert(*pending.find(100, t + 6ms) == 4);
    assert(!pending.find(100, t + 11s));
    for (int i = 0; i < 257; ++i) pending.add(i, i, t + 12s);
    assert(pending.size() == 256 && !pending.find(0, t + 12s));
    assert(*pending.find(256, t + 12s) == 256);
    pending.expire(t + 22s);
    assert(pending.size() == 0);
    latency::PendingFrames<int, false> media_mapping;
    media_mapping.add(1, 1000, t);
    assert(*media_mapping.find(1, t + 11s) == 1000); // 样本过期不能丢掉媒体 PTS 还原信息。

    // 每帧只归一化一次，分片不能把 30fps 的帧时间戳多推进几次。
    latency::OutputTimeline timeline;
    assert(timeline.timestamp(1, 100, 30, t) == 0);
    assert(timeline.timestamp(1, 100, 30, t + 1ms) == 0);
    assert(timeline.timestamp(2, 133, 30, t + 2ms) == 33);
    assert(timeline.timestamp(2, 133, 30, t + 3ms) == 33);
    // 输入重连媒体 PTS 从零开始，唯一提交编号不会重复。
    assert(timeline.timestamp(3, 0, 30, t + 4ms) == 66);
    assert(timeline.timestamp(3, 0, 30, t + 5ms) == 66);
    assert(timeline.timestamp(3, 0, 30, t + 11s) == 66);
    timeline = {};
    assert(timeline.timestamp(4, 10, 30, t + 6ms) == 0);

    stats.reset_window();
    std::ostringstream empty;
    stats.total.write(empty, "total");
    assert(empty.str() == " total_ms=na");
    std::cout << "frame_latency_smoke: frame matching, partition completion, overlap, failures and timestamps passed\n";
}
