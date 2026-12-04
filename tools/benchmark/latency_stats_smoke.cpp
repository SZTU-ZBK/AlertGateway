// 主机测试，不访问 MPP、网络或板子：
// c++ -std=c++17 -Wall -Wextra -Isrc tools/benchmark/latency_stats_smoke.cpp -o /tmp/latency_stats_smoke
#include "common/LatencyStats.hpp"
#include <cassert>
#include <cmath>
#include <iostream>
#include <sstream>

using namespace std::chrono_literals;

int main() {
    const latency::TimePoint t{};
    latency::Stats stats;
    latency::PtsTracker pending;

    // 输入与输出跨迭代且发生重排：必须匹配 PTS，不能匹配最近一次 put。
    pending.submit(100, t);
    pending.submit(200, t + 10ms);
    assert(pending.complete(200, t + 12ms, stats));
    assert(pending.complete(100, t + 30ms, stats));
    assert(stats.samples == 2);
    assert(std::abs(stats.average_ms() - 16.0) < 1e-9);
    assert(pending.pending() == 0);

    // 统计窗口重置不能清空尚未返回的帧。
    pending.submit(300, t + 31ms);
    stats = {};
    assert(pending.complete(300, t + 40ms, stats));
    assert(stats.samples == 1 && stats.average_ms() == 9.0);
    assert(!pending.complete(999, t + 41ms, stats));
    assert(stats.samples == 1 && pending.unmatched == 1);

    // 重复 PTS 无法区分所属输入，不伪造一个偏小的耗时。
    pending.submit(400, t + 42ms);
    pending.submit(400, t + 43ms);
    assert(!pending.complete(400, t + 44ms, stats));
    assert(!pending.complete(400, t + 45ms, stats));
    assert(stats.samples == 1 && pending.discarded == 1);

    // 编解码器漏输出时，诊断记录的内存有界；淘汰不能变成零延迟样本。
    pending = {};
    for (int i = 0; i < 257; ++i) pending.submit(i, t);
    assert(pending.pending() == 256 && pending.discarded == 1);
    assert(!pending.complete(0, t + 50ms, stats));
    assert(pending.complete(256, t + 50ms, stats));

    // 总耗时从对应帧进入阶段开始，编解码耗时只从提交调用开始。
    pending = {};
    stats = {};
    pending.submit(1000, t + 10ms, t);
    latency::TimePoint stage_started;
    assert(pending.complete(1000, t + 12ms, stats, &stage_started));
    assert(stats.average_ms() == 2.0);
    latency::Stats total;
    total.add(stage_started, t + 15ms);
    assert(total.average_ms() == 15.0);

    // 空窗口与真正的零耗时有区别；亚毫秒耗时不能整数截断。
    stats = {};
    std::ostringstream empty;
    stats.write(empty, "encode");
    assert(empty.str() == " encode_ms=na");
    stats.add(t, t + 120us);
    std::ostringstream measured;
    stats.write(measured, "encode");
    assert(measured.str() == " encode_ms=0.12");
    stats.add_ms(0.24);
    assert(stats.samples == 2 && std::abs(stats.average_ms() - 0.18) < 1e-9);
    std::cout << "latency_stats_smoke: all checks passed\n";
}
