// 主机测试：不链接 RKNN/MPP，不访问设备。
#include "infer/NpuInferenceScheduler.hpp"
#include <array>
#include <atomic>
#include <cassert>
#include <future>
#include <iostream>
#include <stdexcept>
#include <cstdio>
#include <unistd.h>

extern "C" MPP_RET mpp_buffer_put_with_caller(MppBuffer, const char*) { std::abort(); }
using namespace std::chrono_literals;

struct Output : NpuOutputBuffer {
    uint64_t frame = 0;
    std::string channel;
};
struct Gate {
    std::mutex mutex;
    std::condition_variable cv;
    bool open = false;
    void wait() {
        std::unique_lock<std::mutex> lock(mutex);
        assert(cv.wait_for(lock, 5s, [&] { return open; }));
    }
    void release() {
        std::lock_guard<std::mutex> lock(mutex);
        open = true;
        cv.notify_all();
    }
};
template<class F> void await(F predicate) {
    const auto deadline = std::chrono::steady_clock::now() + 3s;
    while (!predicate()) {
        assert(std::chrono::steady_clock::now() < deadline);
        std::this_thread::sleep_for(1ms);
    }
}
Frame frame(uint64_t id) { Frame f; f.frame_id = id; return f; }
NpuSchedulerConfig config() {
    NpuSchedulerConfig c;
    c.max_frame_age_ms = 0;
    c.stats_interval_sec = 100;
    return c;
}
void bind(NpuInferenceScheduler& scheduler, NpuInferenceScheduler::Postprocessor post,
          NpuInferenceScheduler::InferExecutor infer = {}, size_t buffer_count = 5) {
    if (!infer) infer = [](const NpuChannelConfig& c, const Frame& f, NpuOutputBuffer& b) {
        auto& output = static_cast<Output&>(b);
        output.frame = f.frame_id;
        output.channel = c.channel_id;
        return NpuInferenceResult{};
    };
    std::vector<std::unique_ptr<NpuOutputBuffer>> buffers;
    for (size_t i = 0; i < buffer_count; ++i) buffers.push_back(std::make_unique<Output>());
    scheduler.set_pipeline({infer, infer, infer}, {post, post}, std::move(buffers));
}
void check_output(NpuOutputBuffer& b, const NpuInferenceResult& r) {
    const auto& output = static_cast<Output&>(b);
    assert(output.frame == r.frame_id && output.channel == r.channel_id);
}
void check_idle(NpuInferenceScheduler& scheduler) {
    const auto s = scheduler.stats();
    assert(s.buffers_in_use == 0 && s.post_queued == 0 && s.post_active == 0);
}

// 真实双槽调度路径：第一帧推理期间必须能准备同通道第二帧，且不得覆写第一帧输入。
void preprocess_overlaps_infer() {
    NpuInferenceScheduler scheduler(config());
    Gate first_infer;
    std::array<std::atomic<uint64_t>, 2> inputs{};
    std::atomic<bool> first_running{false}, second_prepared{false};
    std::atomic<int> completed{0};
    NpuInferenceScheduler::Preprocessor prepare = [&](Frame& f, size_t slot) {
        inputs[slot] = f.frame_id;
        if (f.frame_id == 2) {
            assert(first_running);
            second_prepared = true;
        }
        return true;
    };
    NpuInferenceScheduler::PreparedInferExecutor infer = [&](const NpuChannelConfig& c, const Frame& f,
                                                            size_t slot, NpuOutputBuffer& b) {
        assert(inputs[slot] == f.frame_id);
        if (f.frame_id == 1) {
            first_running = true;
            first_infer.wait();
            assert(inputs[slot] == 1);
            first_running = false;
        }
        auto& output = static_cast<Output&>(b);
        output.frame = f.frame_id;
        output.channel = c.channel_id;
        return NpuInferenceResult{};
    };
    std::vector<NpuInferenceScheduler::OutputBuffers> buffers(1);
    for (int i = 0; i < 3; ++i) buffers[0].push_back(std::make_unique<Output>());
    scheduler.set_pipeline({prepare}, {infer}, {check_output, check_output}, std::move(buffers));
    scheduler.register_channel({"one", 1000, 1}, [&](const NpuInferenceResult& r) {
        assert(r.success && r.frame_id == static_cast<uint64_t>(completed + 1));
        ++completed;
    });
    scheduler.start();
    assert(scheduler.submit("one", frame(1)));
    await([&] { return first_running.load(); });
    assert(scheduler.submit("one", frame(2)));
    await([&] { return second_prepared.load(); });
    assert(completed == 0);
    first_infer.release();
    await([&] { return completed == 2; });
    scheduler.stop();
    check_idle(scheduler);
}

// 一个预处理线程服务三个 NPU 执行器；输入槽已满的执行器不得阻塞其他执行器，六个输入槽保持独占。
void single_preprocessor_serves_three_workers() {
    NpuInferenceScheduler scheduler(config());
    Gate first_infer;
    std::array<std::array<std::atomic<uint64_t>, 2>, 3> inputs{};
    std::array<std::atomic<int>, 3> prepared{}, used_slots{};
    std::atomic<int> running{0}, completed{0};
    std::mutex prepare_mutex;
    std::thread::id prepare_thread;
    std::vector<NpuInferenceScheduler::Preprocessor> preprocessors;
    std::vector<NpuInferenceScheduler::PreparedInferExecutor> executors;
    for (size_t worker = 0; worker < 3; ++worker) {
        preprocessors.push_back([&, worker](Frame& f, size_t slot) {
            std::lock_guard<std::mutex> lock(prepare_mutex);
            if (prepare_thread == std::thread::id{}) prepare_thread = std::this_thread::get_id();
            assert(prepare_thread == std::this_thread::get_id());
            assert(slot < 2);
            inputs[worker][slot] = f.frame_id;
            used_slots[worker].fetch_or(1 << slot);
            ++prepared[f.frame_id / 10];
            return true;
        });
        executors.push_back([&, worker](const NpuChannelConfig& c, const Frame& f,
                                       size_t slot, NpuOutputBuffer& b) {
            assert(inputs[worker][slot] == f.frame_id);
            if (f.frame_id % 10 == 1) {
                ++running;
                first_infer.wait();
                assert(inputs[worker][slot] == f.frame_id);
                --running;
            }
            auto& output = static_cast<Output&>(b);
            output.frame = f.frame_id;
            output.channel = c.channel_id;
            return NpuInferenceResult{};
        });
    }
    std::vector<NpuInferenceScheduler::OutputBuffers> buffers(3);
    for (auto& pool : buffers)
        for (int i = 0; i < 2; ++i) pool.push_back(std::make_unique<Output>());
    scheduler.set_pipeline(std::move(preprocessors), std::move(executors),
                           {check_output, check_output}, std::move(buffers));
    for (int channel = 0; channel < 3; ++channel)
        scheduler.register_channel({std::to_string(channel), 1000, 1}, [&](const NpuInferenceResult& r) {
            assert(r.success);
            ++completed;
        });
    scheduler.start();
    for (int channel = 0; channel < 3; ++channel) {
        const auto id = std::to_string(channel);
        assert(scheduler.submit(id, frame(channel * 10 + 1)));
        await([&] { return running == channel + 1; });
        assert(scheduler.submit(id, frame(channel * 10 + 2)));
        await([&] { return prepared[channel] == 2; });
        // 此通道两槽已被推理中和预处理/等待推理的任务占用，继续为其他通道供帧。
    }
    assert(completed == 0 && scheduler.stats().buffers_in_use == 6);
    for (const auto& slots : used_slots) assert(slots == 3);
    first_infer.release();
    await([&] { return completed == 6; });
    scheduler.stop();
    check_idle(scheduler);
}

// 挂起读取 0A 的后处理，依次占满六槽，再检查归还后继续派发。
void per_core_double_buffer() {
    auto cfg = config();
    cfg.postprocess_workers = 1;
    NpuInferenceScheduler scheduler(cfg);
    Gate release_post;
    std::atomic<bool> reading{false};
    std::atomic<int> written{0};
    std::vector<NpuInferenceScheduler::OutputBuffers> pools(3);
    std::vector<NpuInferenceScheduler::Preprocessor> prepare(3, [](Frame&, size_t) { return true; });
    std::vector<NpuInferenceScheduler::PreparedInferExecutor> infer;
    for (size_t core = 0; core < pools.size(); ++core) {
        auto& pool = pools[core];
        pool.push_back(std::make_unique<Output>());
        pool.push_back(std::make_unique<Output>());
        infer.emplace_back([&, core, a = pool[0].get(), b = pool[1].get()]
                           (const NpuChannelConfig& ch, const Frame& f, size_t, NpuOutputBuffer& buf) {
            assert(&buf == a || &buf == b);
            if (f.frame_id <= 6) {
                assert(core == (f.frame_id - 1) % 3);
                assert(&buf == (f.frame_id <= 3 ? a : b));
            }
            auto& output = static_cast<Output&>(buf);
            output.frame = f.frame_id;
            output.channel = ch.channel_id;
            ++written;
            return NpuInferenceResult{};
        });
    }
    scheduler.set_pipeline(std::move(prepare), std::move(infer), {
        [&](NpuOutputBuffer& buf, NpuInferenceResult& r) {
            if (r.frame_id == 1) {
                reading = true;
                release_post.wait();
            }
            check_output(buf, r);
        }}, std::move(pools));
    for (int i = 1; i <= 7; ++i) scheduler.register_channel({std::to_string(i), 1000, 1});
    scheduler.start();
    for (int i = 1; i <= 6; ++i) {
        assert(scheduler.submit(std::to_string(i), frame(i)));
        await([&] { return written == i; });
        if (i == 1) await([&] { return reading.load(); });
    }
    assert(scheduler.stats().buffers_in_use == 6);
    assert(scheduler.submit("7", frame(7)));
    assert(scheduler.stats().dispatched == 6);
    release_post.release();
    await([&] { return scheduler.stats().completed == 7; });
    scheduler.stop();
    check_idle(scheduler);
    scheduler.start();
    assert(scheduler.submit("7", frame(8)));
    await([&] { return scheduler.stats().completed == 8; });
    scheduler.stop();
    check_idle(scheduler);
}

void output_pool_exhaustion() {
    auto cfg = config();
    cfg.postprocess_queue_capacity = 3;
    NpuInferenceScheduler scheduler(cfg);
    Gate gate;
    std::array<std::atomic<uint64_t>, 6> last{};
    std::array<std::atomic<int>, 6> active{};
    std::atomic<int> post_count{0};
    bind(scheduler, [&](NpuOutputBuffer& b, NpuInferenceResult& r) {
        check_output(b, r);
        ++post_count;
        gate.wait(); // 输出池小于总队列容量，验证无空闲缓冲时暂停派发。
        check_output(b, r);
    });
    for (int i = 0; i < 6; ++i) scheduler.register_channel({std::to_string(i), 1000, 1},
        [&, i](const NpuInferenceResult& r) {
            assert(active[i].fetch_add(1) == 0);
            assert(r.success && r.frame_id > last[i]);
            last[i] = r.frame_id;
            assert(active[i].fetch_sub(1) == 1);
        });
    scheduler.start();
    for (int i = 0; i < 6; ++i) assert(scheduler.submit(std::to_string(i), frame(1)));
    await([&] {
        const auto s = scheduler.stats();
        return post_count == 2 && s.post_queued == 3 && s.buffers_in_use == 5;
    });
    for (uint64_t f = 2; f <= 100; ++f)
        for (int i = 0; i < 6; ++i) assert(scheduler.submit(std::to_string(i), frame(f)));
    auto s = scheduler.stats();
    assert(s.dispatched == 5 && s.mailbox_replaced >= 576);
    gate.release();
    await([&] { for (auto& id : last) if (id != 100) return false; return true; });
    scheduler.stop();
    check_idle(scheduler);
    s = scheduler.stats();
    assert(s.completed == s.dispatched && s.failed == 0); // 已做完的推理不因背压丢弃。
}

// 单路堵塞时，其排队上限生效，但另一通道仍可持续推理及回调。
void per_channel_backpressure(int capacity) {
    auto cfg = config();
    cfg.postprocess_queue_capacity = capacity;
    NpuInferenceScheduler scheduler(cfg);
    Gate gate;
    std::atomic<bool> slow_post{false};
    std::atomic<int> slow_inferred{0}, fast_completed{0}, slow_active{0};
    std::atomic<uint64_t> slow_last{0};
    std::mutex mutex;
    std::vector<uint64_t> ordered;
    bind(scheduler, [&](NpuOutputBuffer& b, NpuInferenceResult& r) {
        if (r.channel_id == "slow") {
            assert(slow_active.fetch_add(1) == 0);
            if (r.frame_id == 1) { slow_post = true; gate.wait(); }
        }
        check_output(b, r);
    }, [&](const NpuChannelConfig& c, const Frame& f, NpuOutputBuffer& b) {
        auto& output = static_cast<Output&>(b);
        output.frame = f.frame_id;
        output.channel = c.channel_id;
        if (c.channel_id == "slow") ++slow_inferred;
        return NpuInferenceResult{};
    }, 2 * capacity + cfg.postprocess_workers);
    scheduler.register_channel({"slow", 1000, 1}, [&](const NpuInferenceResult& r) {
        assert(r.success && slow_active == 1 && r.frame_id > slow_last);
        {
            std::lock_guard<std::mutex> lock(mutex);
            ordered.push_back(r.frame_id);
        }
        slow_last = r.frame_id;
        assert(slow_active.fetch_sub(1) == 1);
    });
    scheduler.register_channel({"fast", 1000, 1}, [&](const NpuInferenceResult& r) {
        assert(r.success);
        ++fast_completed;
    });
    scheduler.start();
    scheduler.submit("slow", frame(1));
    await([&] { return slow_post.load(); });
    for (int id = 2; id <= capacity + 1; ++id) {
        scheduler.submit("slow", frame(id));
        await([&] { return scheduler.stats().post_queued == static_cast<size_t>(id - 1); });
    }
    // 此时输出池仍有空闲空间，必须由 slow 自己的队列容量阻止继续推理。
    for (int id = capacity + 2; id <= 100; ++id) scheduler.submit("slow", frame(id));
    for (int id = 1; id <= 10; ++id) {
        scheduler.submit("fast", frame(id));
        await([&] { return fast_completed == id; });
        const auto stats = scheduler.stats();
        assert(slow_inferred == capacity + 1);
        assert(stats.post_queued == static_cast<size_t>(capacity));
        assert(stats.buffers_in_use <= static_cast<size_t>(2 * capacity + cfg.postprocess_workers));
    }
    gate.release();
    await([&] { return slow_last == 100; });
    scheduler.stop();
    check_idle(scheduler);
    std::vector<uint64_t> expected;
    for (int id = 1; id <= capacity + 1; ++id) expected.push_back(id);
    for (uint64_t id = 101 - cfg.inference_queue_capacity; id <= 100; ++id)
        expected.push_back(id);
    assert(ordered == expected && slow_active == 0);
}

// 注销/停止必须等待在途 NPU 完成，且取消结果不会进入已失效通道的队列。
void cancellation_during_infer(bool unregister) {
    NpuInferenceScheduler scheduler(config());
    Gate gate;
    std::atomic<bool> started{false};
    std::atomic<int> callbacks{0};
    bind(scheduler, check_output, [&](const NpuChannelConfig&, const Frame&, NpuOutputBuffer&) {
        started = true;
        gate.wait();
        return NpuInferenceResult{};
    });
    scheduler.register_channel({"one", 1000, 1}, [&](const NpuInferenceResult&) { ++callbacks; });
    scheduler.start();
    scheduler.submit("one", frame(1));
    await([&] { return started.load(); });
    auto cancelling = std::async(std::launch::async, [&] {
        if (unregister) scheduler.unregister_channel("one"); else scheduler.stop();
    });
    // 等到取消已经生效，避免仅依赖取消线程的启动时机。
    await([&] { return !scheduler.submit("one", frame(2)); });
    assert(cancelling.wait_for(20ms) == std::future_status::timeout);
    gate.release();
    assert(cancelling.wait_for(2s) == std::future_status::ready);
    cancelling.get();
    scheduler.stop();
    check_idle(scheduler);
    assert(callbacks == 0);
}

void same_channel_overlap_and_order() {
    NpuInferenceScheduler scheduler(config());
    Gate gate;
    std::atomic<bool> first_post{false};
    std::mutex mutex;
    std::vector<uint64_t> completed;
    bind(scheduler, [&](NpuOutputBuffer& b, NpuInferenceResult& r) {
        if (r.frame_id == 1) { first_post = true; gate.wait(); }
        check_output(b, r);
    });
    scheduler.register_channel({"one", 1000, 1}, [&](const NpuInferenceResult& r) {
        std::lock_guard<std::mutex> lock(mutex);
        completed.push_back(r.frame_id);
    });
    scheduler.start();
    scheduler.submit("one", frame(1));
    await([&] { return first_post.load(); });
    scheduler.submit("one", frame(2));
    await([&] { return scheduler.stats().dispatched == 2; }); // 上一帧仍在后处理，下一帧已推理。
    for (uint64_t f = 3; f <= 100; ++f) scheduler.submit("one", frame(f));
    assert(scheduler.stats().dispatched == 2);
    gate.release();
    await([&] { std::lock_guard<std::mutex> lock(mutex); return completed.size() == 5; });
    scheduler.stop();
    assert((completed == std::vector<uint64_t>{1, 2, 98, 99, 100}));
    check_idle(scheduler);
}

void cancellation(bool unregister) {
    auto cfg = config();
    cfg.postprocess_queue_capacity = 3;
    NpuInferenceScheduler scheduler(cfg);
    Gate gate;
    std::atomic<bool> in_callback{false};
    std::atomic<int> callbacks{0};
    bind(scheduler, check_output);
    scheduler.register_channel({"one", 1000, 1}, [&](const NpuInferenceResult&) {
        in_callback = true;
        ++callbacks;
        gate.wait();
    });
    scheduler.start();
    scheduler.submit("one", frame(1));
    await([&] { return in_callback.load(); });
    // 回调仍在执行，但已解码的输出槽必须归还，后续任务可复用它。
    assert(scheduler.stats().post_active == 1);
    assert(scheduler.stats().buffers_in_use == 0);
    for (int id = 2; id <= 4; ++id) {
        scheduler.submit("one", frame(id));
        await([&] { return scheduler.stats().post_queued == static_cast<size_t>(id - 1); });
    }
    for (int id = 5; id <= 7; ++id) scheduler.submit("one", frame(id));
    auto cancelling = std::async(std::launch::async, [&] {
        if (unregister) scheduler.unregister_channel("one"); else scheduler.stop();
    });
    await([&] { return !scheduler.submit("one", frame(5)); });
    assert(cancelling.wait_for(20ms) == std::future_status::timeout); // 必须等待活动回调结束。
    gate.release();
    assert(cancelling.wait_for(2s) == std::future_status::ready);
    cancelling.get();
    assert(callbacks == 1);
    scheduler.stop();
    check_idle(scheduler);
    // stop 不关闭通道队列；注销场景则重新注册同名通道。
    if (unregister) scheduler.register_channel({"one", 1000, 1}, [&](const NpuInferenceResult&) { ++callbacks; });
    scheduler.start();
    scheduler.submit("one", frame(5));
    await([&] { return callbacks == 2; });
    scheduler.stop();
    check_idle(scheduler);
}

void errors_return_slots() {
    NpuInferenceScheduler scheduler(config());
    std::atomic<int> callbacks{0};
    bind(scheduler, [](NpuOutputBuffer&, NpuInferenceResult& r) {
        if (r.frame_id == 2) throw std::runtime_error("injected postprocess failure");
    }, [](const NpuChannelConfig&, const Frame& f, NpuOutputBuffer&) {
        if (f.frame_id == 1) throw std::runtime_error("injected NPU failure");
        return NpuInferenceResult{};
    });
    scheduler.register_channel({"one", 1000, 1}, [&](const NpuInferenceResult& r) {
        assert(r.success == (r.frame_id >= 3));
        ++callbacks;
        if (r.frame_id == 3) throw std::runtime_error("injected callback failure");
    });
    scheduler.start();
    for (int id = 1; id <= 4; ++id) {
        scheduler.submit("one", frame(id));
        await([&] { const auto s = scheduler.stats(); return s.completed + s.failed == static_cast<uint64_t>(id); });
    }
    scheduler.stop();
    check_idle(scheduler);
    assert(callbacks == 4 && scheduler.stats().failed == 3 && scheduler.stats().completed == 1);
}
// 实际日志验证：区分排队、CPU 后处理、回调，并排除 worker 无任务休眠。
void detailed_post_timings() {
    auto cfg = config();
    cfg.stats_interval_sec = 1;
    NpuInferenceScheduler scheduler(cfg);
    Gate gate;
    std::atomic<bool> first_post{false};
    bind(scheduler, [&](NpuOutputBuffer& b, NpuInferenceResult& r) {
        if (r.frame_id == 1) { first_post = true; gate.wait(); }
        std::this_thread::sleep_for(20ms);
        check_output(b, r);
    });
    scheduler.register_channel({"one", 1000, 1}, [](const NpuInferenceResult&) {
        std::this_thread::sleep_for(30ms);
    });
    FILE* capture = std::tmpfile();
    assert(capture);
    std::fflush(stderr);
    const int saved_stderr = dup(STDERR_FILENO);
    assert(saved_stderr >= 0 && dup2(fileno(capture), STDERR_FILENO) >= 0);
    scheduler.start();
    std::this_thread::sleep_for(250ms); // 不能计入每帧 total/process/callback/pick。
    scheduler.submit("one", frame(1));
    await([&] { return first_post.load(); });
    scheduler.submit("one", frame(2));
    await([&] { return scheduler.stats().post_queued == 1; });
    gate.release();
    await([&] { return scheduler.stats().completed == 2; });
    await([&] { return scheduler.stats().completed == 0; }); // 一个窗口已经输出并清零。
    scheduler.stop();
    std::fflush(stderr);
    assert(dup2(saved_stderr, STDERR_FILENO) >= 0);
    close(saved_stderr);
    std::rewind(capture);
    std::string logs;
    char chunk[1024];
    while (const size_t bytes = std::fread(chunk, 1, sizeof(chunk), capture)) logs.append(chunk, bytes);
    std::fclose(capture);
    const auto begin = logs.find("[Post] frames=2 ");
    assert(begin != std::string::npos);
    const auto line = logs.substr(begin, logs.find('\n', begin) - begin);
    auto field = [&](const std::string& name) {
        const auto key = " " + name + "_ms=";
        const auto pos = line.find(key);
        assert(pos != std::string::npos);
        return std::stod(line.substr(pos + key.size()));
    };
    assert(field("process") >= 18 && field("callback") >= 28);
    assert(field("queue") >= 20); // 第二帧等待第一帧的处理及回调，约 50 ms。
    assert(field("total") >= 46 && field("total") < 200);
    assert(field("total") + 0.03 >= field("process") + field("callback"));
    assert(field("pick") >= 0 && field("pick") < 100 && field("lock") >= 0);
    check_idle(scheduler);
}

int main() {
    preprocess_overlaps_infer();
    single_preprocessor_serves_three_workers();
    per_core_double_buffer();
    output_pool_exhaustion();
    per_channel_backpressure(1);
    per_channel_backpressure(3);
    same_channel_overlap_and_order();
    cancellation(false);
    cancellation(true);
    cancellation_during_infer(false);
    cancellation_during_infer(true);
    errors_return_slots();
    detailed_post_timings();
    std::cout << "npu_postprocess_smoke: OK (single preprocessor, backpressure, buffer ownership, overlap, order, cancellation, failures, detailed timings)\n";
}
