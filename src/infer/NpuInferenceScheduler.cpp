#include "infer/NpuInferenceScheduler.hpp"
#include "common/BlockingQueue.hpp"

#include <algorithm>
#include <cmath>
#include <deque>
#include <iomanip>
#include <iostream>
#include <optional>
#include <pthread.h>
#include <sstream>
#include <stdexcept>
#include <sys/syscall.h>
#include <unistd.h>
#include <utility>

struct NpuInferenceScheduler::OutputSlot {
    size_t pool_index = 0;
    size_t index = 0;
};

struct NpuInferenceScheduler::PostJob {
    NpuInferenceResult result;
    Completion completion;
    OutputSlot output_slot;
    std::chrono::steady_clock::time_point submitted_at;
    std::chrono::steady_clock::time_point queued_at;
};

struct NpuInferenceScheduler::ChannelState {
    struct QueuedFrame {
        Frame frame;
        std::chrono::steady_clock::time_point submitted_at;
    };
    NpuChannelConfig config;
    Completion completion;
    // 所有访问均持调度锁，不需要额外的队列锁或条件变量。
    std::deque<QueuedFrame> pending_frames;
    std::chrono::steady_clock::time_point next_eligible_at{};
    bool preparing = false; // 正在预处理或等待推理的下一帧。
    bool running = false; // 仅表示该通道正在执行 NPU 推理。
    size_t running_npu_executor_index = 0;
    std::unique_ptr<BlockingQueue<PostJob>> post_queue;
    bool post_running = false; // 包括该通道的结果回调。
    bool registered = true;
    NpuChannelStats stats;
    std::vector<float> npu_samples;
    std::vector<float> queue_wait_samples;
    std::vector<float> e2e_samples;
};

struct NpuInferenceScheduler::PendingJob {
    NpuChannelConfig channel;
    Frame frame;
    OutputSlot output_slot;
    size_t input_slot = 0;
    bool prepared = false;
    float preprocess_ms = 0.0f;
    Completion completion;
    std::chrono::steady_clock::time_point submitted_at{};
    std::chrono::steady_clock::time_point dispatched_at{};
    std::chrono::steady_clock::time_point prepared_at{};
};

// 每个输入槽同时只属于预处理、等待推理或 NPU 推理其中一个阶段；由调度锁保护。
struct NpuInferenceScheduler::NpuInputState {
    explicit NpuInputState(size_t slots) : free_input_slots(slots) {
        for (size_t i = 0; i < slots; ++i) free_input_slots[i] = slots - 1 - i;
    }
    std::vector<size_t> free_input_slots;
    std::optional<PendingJob> ready_job;
};


namespace {

using Clock = std::chrono::steady_clock;

void name_worker(const char* role, size_t index) {
    const std::string name = std::string(role) + "-" + std::to_string(index);
    const int error = pthread_setname_np(pthread_self(), name.c_str());
    std::ostringstream log;
    log << "[Thread] name=" << name << " tid=" << syscall(SYS_gettid);
    if (error != 0) log << " setname_error=" << error;
    latency::write_line(log.str());
}

void append_sample(std::vector<float>* samples, float value) {
    constexpr size_t kMaxSamples = 512;
    if (samples->size() == kMaxSamples) samples->erase(samples->begin());
    samples->push_back(value);
}

float average(const std::vector<float>& values) {
    if (values.empty()) return 0.0f;
    float total = 0.0f;
    for (const float value : values) total += value;
    return total / values.size();
}

float percentile95(std::vector<float> values) {
    if (values.empty()) return 0.0f;
    const size_t index = static_cast<size_t>(std::ceil(values.size() * 0.95f)) - 1;
    std::nth_element(values.begin(), values.begin() + index, values.end());
    return values[index];
}

}  // namespace

NpuInferenceScheduler::NpuInferenceScheduler(NpuSchedulerConfig config)
    : config_(std::move(config)) {
    if (config_.postprocess_workers <= 0 || config_.postprocess_queue_capacity <= 0 ||
        config_.inference_queue_capacity <= 0 || config_.stats_interval_sec <= 0)
        throw std::invalid_argument("Invalid NPU/postprocess worker configuration");
}

NpuInferenceScheduler::~NpuInferenceScheduler() {
    stop();
}

void NpuInferenceScheduler::set_executor(Executor executor) {
    set_executors({std::move(executor)});
}

// 保留同步模拟执行器入口；生产路径绑定显式预处理及两个输入槽位。
void NpuInferenceScheduler::set_executors(std::vector<Executor> executors) {
    std::vector<InferExecutor> infer;
    for (auto& executor : executors) {
        if (!executor) throw std::invalid_argument("Empty NPU executor");
        infer.push_back([executor = std::move(executor)](const NpuChannelConfig& c, const Frame& f,
                                                        NpuOutputBuffer&) { return executor(c, f); });
    }
    std::vector<Postprocessor> post(config_.postprocess_workers,
                                    [](NpuOutputBuffer&, NpuInferenceResult&) {});
    std::vector<std::unique_ptr<NpuOutputBuffer>> buffers;
    for (int i = 0; i < config_.postprocess_workers + config_.postprocess_queue_capacity; ++i)
        buffers.push_back(std::make_unique<NpuOutputBuffer>());
    set_pipeline(std::move(infer), std::move(post), std::move(buffers));
}

void NpuInferenceScheduler::set_pipeline(std::vector<InferExecutor> executors,
                                        std::vector<Postprocessor> postprocessors,
                                        std::vector<std::unique_ptr<NpuOutputBuffer>> buffers) {
    std::vector<Preprocessor> prepare(executors.size(), [](Frame&, size_t) { return true; });
    std::vector<PreparedInferExecutor> infer;
    for (auto& executor : executors) {
        if (!executor) throw std::invalid_argument("Empty NPU executor");
        infer.push_back([executor = std::move(executor)](const NpuChannelConfig& c, const Frame& f,
                                                        size_t, NpuOutputBuffer& b) { return executor(c, f, b); });
    }
    // 同步模拟执行器没有预处理输入缓冲，保持原有单槽派发语义。
    std::vector<OutputBuffers> pools;
    pools.push_back(std::move(buffers));
    configure_pipeline(std::move(prepare), std::move(infer), std::move(postprocessors), std::move(pools), 1);
}

void NpuInferenceScheduler::set_pipeline(std::vector<Preprocessor> preprocessors,
                                        std::vector<PreparedInferExecutor> executors,
                                        std::vector<Postprocessor> postprocessors,
                                        std::vector<OutputBuffers> buffers) {
    if (buffers.size() != executors.size()) throw std::invalid_argument("Expected one output pool per executor");
    configure_pipeline(std::move(preprocessors), std::move(executors), std::move(postprocessors), std::move(buffers), 2);
}

void NpuInferenceScheduler::configure_pipeline(std::vector<Preprocessor> preprocessors,
                                              std::vector<PreparedInferExecutor> executors,
                                              std::vector<Postprocessor> postprocessors,
                                              std::vector<OutputBuffers> pools,
                                              size_t input_slots) {
    if (executors.empty() || executors.size() > 3 ||
        preprocessors.size() != executors.size() ||
        std::any_of(preprocessors.begin(), preprocessors.end(), [](const auto& f) { return !f; }) ||
        std::any_of(executors.begin(), executors.end(), [](const auto& f) { return !f; }) ||
        postprocessors.size() != static_cast<size_t>(config_.postprocess_workers) ||
        std::any_of(postprocessors.begin(), postprocessors.end(), [](const auto& f) { return !f; }) ||
        pools.empty() || std::any_of(pools.begin(), pools.end(), [](const OutputBuffers& buffers) {
            return buffers.empty() || std::any_of(buffers.begin(), buffers.end(), [](const auto& p) { return !p; });
        }))
        throw std::invalid_argument("Invalid NPU/postprocess pipeline or output pool");
    std::lock_guard<std::mutex> lock(mutex_);
    if (worker_running_) throw std::logic_error("Cannot change running NPU executors");
    preprocessors_ = std::move(preprocessors);
    executors_ = std::move(executors);
    npu_input_states_.clear();
    for (size_t i = 0; i < executors_.size(); ++i)
        npu_input_states_.push_back(std::make_unique<NpuInputState>(input_slots));
    postprocessors_ = std::move(postprocessors);
    output_pools_.clear();
    for (auto& buffers : pools) {
        auto& pool = output_pools_.emplace_back();
        pool.buffers = std::move(buffers);
        for (size_t i = 0; i < pool.buffers.size(); ++i) pool.free_slots.push_back(i);
    }
}

void NpuInferenceScheduler::register_channel(NpuChannelConfig channel, Completion completion) {
    if (channel.channel_id.empty() || channel.target_infer_fps <= 0 || channel.weight < 1) {
        throw std::invalid_argument("NpuInferenceScheduler channel requires id, target_infer_fps > 0 and weight >= 1");
    }
    std::lock_guard<std::mutex> lock(mutex_);
    if (channels_.count(channel.channel_id) != 0) {
        throw std::invalid_argument("NpuInferenceScheduler duplicate channel: " + channel.channel_id);
    }
    const std::string channel_id = channel.channel_id;
    ChannelState state;
    state.post_queue = std::make_unique<BlockingQueue<PostJob>>(config_.postprocess_queue_capacity);
    state.stats.channel_id = channel_id;
    state.config = std::move(channel);
    state.completion = std::move(completion);
    channels_.emplace(channel_id, std::move(state));
    channel_order_.push_back(channel_id);
    wakeup_.notify_all();
}

void NpuInferenceScheduler::unregister_channel(const std::string& channel_id) {
    std::unique_lock<std::mutex> lock(mutex_);
    const auto it = channels_.find(channel_id);
    if (it == channels_.end()) return;
    it->second.registered = false;
    it->second.pending_frames.clear();
    it->second.completion = {};
    discard_post_jobs_locked(it->second);
    for (auto& npu_input_state : npu_input_states_) {
        if (npu_input_state->ready_job && npu_input_state->ready_job->channel.channel_id == channel_id)
            discard_ready_locked(*npu_input_state);
    }
    wakeup_.notify_all();
    wakeup_.wait(lock, [&] {
        const auto current = channels_.find(channel_id);
        return current == channels_.end() ||
               (!current->second.preparing && !current->second.running && !current->second.post_running);
    });
    channels_.erase(channel_id);
    channel_order_.erase(std::remove(channel_order_.begin(), channel_order_.end(), channel_id), channel_order_.end());
    if (channel_order_.empty()) {
        next_round_robin_index_ = 0;
        next_post_channel_index_ = 0;
    } else {
        next_round_robin_index_ %= channel_order_.size();
        next_post_channel_index_ %= channel_order_.size();
    }
    wakeup_.notify_all();
}

bool NpuInferenceScheduler::submit(const std::string& channel_id, Frame frame) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!accepting_) return false;
    const auto it = channels_.find(channel_id);
    if (it == channels_.end() || !it->second.registered) return false;

    ChannelState& state = it->second;
    ++state.stats.received;
    if (state.pending_frames.size() >= static_cast<size_t>(config_.inference_queue_capacity)) {
        state.pending_frames.pop_front();
        ++state.stats.mailbox_replaced;
        ++stats_.mailbox_replaced;
    }
    if (state.preparing || state.running || state.post_queue->size() >= static_cast<size_t>(config_.postprocess_queue_capacity) ||
        Clock::now() < state.next_eligible_at) {
        ++state.stats.throttled;
    }
    state.pending_frames.push_back({std::move(frame), Clock::now()});
    wakeup_.notify_all();
    return true;
}

void NpuInferenceScheduler::start() {
    std::unique_lock<std::mutex> lock(mutex_);
    if (worker_running_) return;
    if (executors_.empty()) throw std::logic_error("NPU scheduler requires executors");
    accepting_ = true;
    stop_requested_ = false;
    worker_running_ = true;
    stats_window_started_at_ = Clock::now();
    try {
        for (size_t index = 0; index < postprocessors_.size(); ++index)
            post_workers_.emplace_back(&NpuInferenceScheduler::run_postprocess, this, index);
        for (size_t index = 0; index < executors_.size(); ++index)
            workers_.emplace_back(&NpuInferenceScheduler::run, this, index);
        pre_worker_ = std::thread(&NpuInferenceScheduler::run_preprocess, this);
    } catch (...) {
        accepting_ = false;
        stop_requested_ = true;
        lock.unlock();
        wakeup_.notify_all();
        if (pre_worker_.joinable()) pre_worker_.join();
        for (auto& worker : workers_) worker.join();
        for (auto& worker : post_workers_) worker.join();
        lock.lock();
        workers_.clear();
        post_workers_.clear();
        worker_running_ = false;
        throw;
    }
}

void NpuInferenceScheduler::stop() {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!worker_running_) return;
        accepting_ = false;
        stop_requested_ = true;
        for (auto& [_, state] : channels_) {
            state.pending_frames.clear();
            discard_post_jobs_locked(state);
        }
        for (auto& npu_input_state : npu_input_states_) discard_ready_locked(*npu_input_state);
    }
    wakeup_.notify_all();
    pre_worker_.join();
    for (auto& worker : workers_) worker.join();
    for (auto& worker : post_workers_) worker.join();
    std::lock_guard<std::mutex> lock(mutex_);
    workers_.clear();
    post_workers_.clear();
    worker_running_ = false;
}

bool NpuInferenceScheduler::is_running() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return worker_running_;
}

NpuSchedulerStats NpuInferenceScheduler::stats() const {
    std::lock_guard<std::mutex> lock(mutex_);
    NpuSchedulerStats snapshot = stats_;
    snapshot.post_active = post_active_;
    for (const auto& pool : output_pools_) snapshot.buffers_in_use += pool.buffers.size() - pool.free_slots.size();
    snapshot.channels.reserve(channels_.size());
    for (const auto& id : channel_order_) {
        const auto it = channels_.find(id);
        if (it != channels_.end()) {
            snapshot.post_queued += it->second.post_queue->size();
            NpuChannelStats channel = it->second.stats;
            const float elapsed_sec = std::max(0.001f, std::chrono::duration<float>(
                Clock::now() - stats_window_started_at_).count());
            channel.actual_fps = channel.completed / elapsed_sec;
            channel.npu_avg_ms = average(it->second.npu_samples);
            channel.npu_p95_ms = percentile95(it->second.npu_samples);
            channel.queue_wait_avg_ms = average(it->second.queue_wait_samples);
            channel.queue_wait_p95_ms = percentile95(it->second.queue_wait_samples);
            channel.e2e_p95_ms = percentile95(it->second.e2e_samples);
            snapshot.channels.push_back(std::move(channel));
        }
    }
    const float elapsed_sec = std::max(0.001f, std::chrono::duration<float>(
        Clock::now() - stats_window_started_at_).count());
    snapshot.npu_avg_ms = average(npu_samples_);
    snapshot.npu_p95_ms = percentile95(npu_samples_);
    snapshot.queue_wait_avg_ms = average(queue_wait_samples_);
    snapshot.queue_wait_p95_ms = percentile95(queue_wait_samples_);
    snapshot.e2e_p95_ms = percentile95(e2e_samples_);
    snapshot.busy_ratio = busy_ms_ / (elapsed_sec * 1000.0f * std::max<size_t>(1, executors_.size()));
    return snapshot;
}

void NpuInferenceScheduler::drop_stale_locked(Clock::time_point now) {
    if (config_.max_frame_age_ms == 0) return;
    const int64_t cutoff_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        now.time_since_epoch()).count() - config_.max_frame_age_ms;
    for (auto& [_, state] : channels_) {
        while (!state.pending_frames.empty() && state.pending_frames.front().frame.timestamp_ms > 0 &&
               state.pending_frames.front().frame.timestamp_ms < cutoff_ms) {
            state.pending_frames.pop_front();
            ++state.stats.stale_dropped;
            ++stats_.stale_dropped;
        }
    }
}

bool NpuInferenceScheduler::select_job_locked(size_t npu_executor_index, PendingJob* job,
                                              Clock::time_point* wake_at) {
    const Clock::time_point now = Clock::now();
    drop_stale_locked(now);
    *wake_at = Clock::time_point::max();
    auto& npu_input_state = *npu_input_states_[npu_executor_index];
    // 单个共享池只用于同步模拟入口；生产池与执行器一一对应。
    const size_t pool_index = output_pools_.size() == 1 ? 0 : npu_executor_index;
    auto& free_outputs = output_pools_[pool_index].free_slots;
    if (channel_order_.empty() || free_outputs.empty() ||
        npu_input_state.ready_job || npu_input_state.free_input_slots.empty()) return false;

    const size_t count = channel_order_.size();
    next_round_robin_index_ %= count;
    for (size_t offset = 0; offset < count; ++offset) { //遍历所有通道，查找适合进行推理的通道
        const size_t index = (next_round_robin_index_ + offset) % count;
        const auto it = channels_.find(channel_order_[index]);
        if (it == channels_.end()) continue;
        ChannelState& state = it->second;
        if (!state.registered || state.pending_frames.empty() || state.preparing ||
            (state.running && state.running_npu_executor_index != npu_executor_index) ||
            state.post_queue->size() >= static_cast<size_t>(config_.postprocess_queue_capacity)) continue;

        if (now < state.next_eligible_at) {
            *wake_at = std::min(*wake_at, state.next_eligible_at);
            continue;
        }

        job->output_slot = {pool_index, free_outputs.front()};
        free_outputs.erase(free_outputs.begin());
        job->input_slot = npu_input_state.free_input_slots.back(); // 领取 NPU 输入缓冲区。
        npu_input_state.free_input_slots.pop_back();
        job->channel = state.config;
        job->frame = std::move(state.pending_frames.front().frame);//获取该通道对应的帧，移动到job对象
        job->completion = state.completion;
        job->submitted_at = state.pending_frames.front().submitted_at;
        job->dispatched_at = now;
        state.pending_frames.pop_front();
        state.preparing = true;
        ++state.stats.dispatched;
        ++stats_.dispatched;
        next_round_robin_index_ = (index + 1) % count;
        return true;
    }
    return false;
}

void NpuInferenceScheduler::reset_stats_if_due_locked(Clock::time_point now) {
    if (stats_window_started_at_ == Clock::time_point{} ||
        now - stats_window_started_at_ < std::chrono::seconds(config_.stats_interval_sec)) {
        return;
    }
    const float seconds = std::chrono::duration<float>(now - stats_window_started_at_).count();
    std::ostringstream pre, npu, post;
    pre << "[Pre] frames=" << pre_jobs_ << " fps=" << std::fixed << std::setprecision(2)
        << pre_jobs_ / seconds << " avg";
    pre_time_.write(pre, "process");
    pre_ready_wait_time_.write(pre, "ready_wait");
    npu << "[NPU] frames=" << npu_jobs_ << " fps=" << std::fixed << std::setprecision(2)
        << npu_jobs_ / seconds << " avg total_ms=" << (npu_jobs_ ? busy_ms_ / npu_jobs_ : 0)
        << " dropped=" << stats_.mailbox_replaced + stats_.stale_dropped;
    post << "[Post] frames=" << post_completed_ << " fps=" << std::fixed << std::setprecision(2)
         << post_completed_ / seconds << " avg";
    post_total_time_.write(post, "total");
    post_queue_time_.write(post, "queue");
    post_process_time_.write(post, "process");
    post_callback_time_.write(post, "callback");
    post_lock_time_.write(post, "lock");
    post_pick_time_.write(post, "pick");
    latency::write_line(pre.str());
    latency::write_line(npu.str());
    latency::write_line(post.str());
    pre_jobs_ = npu_jobs_ = post_completed_ = 0;
    pre_time_ = pre_ready_wait_time_ = {};
    post_total_time_ = post_queue_time_ = post_process_time_ = post_callback_time_ = {};
    post_lock_time_ = post_pick_time_ = {};
    stats_ = {};
    stats_.channels.clear();
    for (auto& [_, state] : channels_) {
        state.stats.received = 0;
        state.stats.mailbox_replaced = 0;
        state.stats.stale_dropped = 0;
        state.stats.throttled = 0;
        state.stats.dispatched = 0;
        state.stats.completed = 0;
        state.stats.failed = 0;
        state.npu_samples.clear();
        state.queue_wait_samples.clear();
        state.e2e_samples.clear();
    }
    npu_samples_.clear();
    queue_wait_samples_.clear();
    e2e_samples_.clear();
    busy_ms_ = 0.0f;
    stats_window_started_at_ = now;
}

void NpuInferenceScheduler::release_output_locked(OutputSlot slot) {
    output_pools_[slot.pool_index].free_slots.push_back(slot.index);
}

// 调用方持调度锁；非阻塞排空该通道，归还每个任务独占的输出缓冲。
// 不 close 队列，stop 后可以重新 start。
void NpuInferenceScheduler::discard_post_jobs_locked(ChannelState& state) {
    PostJob job;
    while (state.post_queue->pop(job, 0)) release_output_locked(job.output_slot);
}

void NpuInferenceScheduler::discard_ready_locked(NpuInputState& npu_input_state) {
    if (!npu_input_state.ready_job) return;
    auto& job = *npu_input_state.ready_job;
    channels_.at(job.channel.channel_id).preparing = false;
    npu_input_state.free_input_slots.push_back(job.input_slot);
    release_output_locked(job.output_slot);
    npu_input_state.ready_job.reset();
}

void NpuInferenceScheduler::run_preprocess() {
    name_worker("pre", 0);
    const size_t npu_executor_count = executors_.size();
    size_t next_npu_executor_index = 0;
    for (;;) {
        PendingJob job;
        size_t npu_executor_index = 0;
        {
            std::unique_lock<std::mutex> lock(mutex_);
            for (;;) {
                if (stop_requested_) return;
                reset_stats_if_due_locked(Clock::now());
                auto wake_at = Clock::time_point::max();
                bool selected = false;
                // 轮询所有 NPU 执行器，跳过已有待推理任务或没有空闲输入槽的执行器。
                for (size_t offset = 0; offset < npu_executor_count; ++offset) {
                    npu_executor_index = (next_npu_executor_index + offset) % npu_executor_count;
                    Clock::time_point npu_executor_wake_at;
                    if (select_job_locked(npu_executor_index, &job, &npu_executor_wake_at)) { //查找每个NPU执行器是否有空闲的输入缓冲区，以及是否满足推理条件
                        next_npu_executor_index = (npu_executor_index + 1) % npu_executor_count;
                        selected = true;
                        break;
                    }
                    wake_at = std::min(wake_at, npu_executor_wake_at);
                }
                if (selected) break;
                const auto stats_due = stats_window_started_at_ + std::chrono::seconds(config_.stats_interval_sec);
                wakeup_.wait_until(lock, std::min(wake_at, stats_due));
            }
        }
        auto& npu_input_state = *npu_input_states_[npu_executor_index];
        const auto started = Clock::now();
        try {
            job.prepared = preprocessors_[npu_executor_index](job.frame, job.input_slot);
        } catch (const std::exception& error) {
            std::cerr << "[Preprocess] failed: " << error.what() << '\n';
        }
        job.prepared_at = Clock::now();
        job.preprocess_ms = std::chrono::duration<float, std::milli>(job.prepared_at - started).count();
        {
            std::lock_guard<std::mutex> lock(mutex_);
            auto& state = channels_.at(job.channel.channel_id);
            ++pre_jobs_;
            pre_time_.add_ms(job.preprocess_ms);
            if (stop_requested_ || !state.registered) {
                state.preparing = false;
                npu_input_state.free_input_slots.push_back(job.input_slot);
                release_output_locked(job.output_slot);
            } else {
                npu_input_state.ready_job.emplace(std::move(job));  //把预处理之后的结果传到下游的推理
            }
        }
        wakeup_.notify_all();
    }
}

void NpuInferenceScheduler::run(size_t npu_executor_index) {
    name_worker("npu", npu_executor_index);
    auto& npu_input_state = *npu_input_states_[npu_executor_index];
    for (;;) {
        PendingJob job;
        {
            std::unique_lock<std::mutex> lock(mutex_);
            for (;;) {
                if (stop_requested_) return;
                const auto now = Clock::now();
                auto wake_at = Clock::time_point::max();
                if (npu_input_state.ready_job) {
                    auto& state = channels_.at(npu_input_state.ready_job->channel.channel_id);
                    const int64_t cutoff_ms = std::chrono::duration_cast<std::chrono::milliseconds>(now.time_since_epoch()).count() - config_.max_frame_age_ms;
                    if (config_.max_frame_age_ms > 0 && npu_input_state.ready_job->frame.timestamp_ms > 0 &&
                        npu_input_state.ready_job->frame.timestamp_ms < cutoff_ms) {
                        ++state.stats.stale_dropped;
                        ++stats_.stale_dropped;
                        discard_ready_locked(npu_input_state);
                        wakeup_.notify_all();
                        continue;
                    }
                    if (state.post_queue->size() < static_cast<size_t>(config_.postprocess_queue_capacity)) {
                        if (now >= state.next_eligible_at) {
                            job = std::move(*npu_input_state.ready_job);
                            npu_input_state.ready_job.reset();
                            state.preparing = false;
                            state.running = true;
                            state.running_npu_executor_index = npu_executor_index;
                            state.next_eligible_at = now + std::chrono::milliseconds(1000 / state.config.target_infer_fps);
                            pre_ready_wait_time_.add(job.prepared_at, now);
                            break;
                        }
                        wake_at = state.next_eligible_at;
                    }
                }
                if (wake_at == Clock::time_point::max()) wakeup_.wait(lock);
                else wakeup_.wait_until(lock, wake_at);
            }
        }
        wakeup_.notify_all(); // ready_job 槽腾空，预处理线程可使用另一个输入缓冲。

        const auto started = Clock::now();
        NpuInferenceResult result;
        result.success = false;
        try {
            if (job.prepared)
                result = executors_[npu_executor_index](job.channel, job.frame, job.input_slot,
                                                       *output_pools_[job.output_slot.pool_index].buffers[job.output_slot.index]);
        } catch (const std::exception& error) {
            result.success = false;
            std::cerr << "[NpuScheduler] executor failed: " << error.what() << '\n';
        }
        const auto finished = Clock::now();
        result.preprocess_ms = job.preprocess_ms;
        result.channel_id = job.channel.channel_id;
        result.frame_id = job.frame.frame_id;
        result.frame_width = job.frame.width;
        result.frame_height = job.frame.height;
        result.pts_ms = job.frame.pts_ms;
        result.timestamp_ms = job.frame.timestamp_ms;
        job.frame = {}; // 后处理只需输出张量和尺寸，立即释放原图/DMA 引用。
        {
            std::lock_guard<std::mutex> lock(mutex_);
            ChannelState& state = channels_.at(job.channel.channel_id);
            npu_input_state.free_input_slots.push_back(job.input_slot);
            const float queue_ms = std::chrono::duration<float, std::milli>(
                job.dispatched_at - job.submitted_at).count();
            append_sample(&state.queue_wait_samples, queue_ms);
            append_sample(&queue_wait_samples_, queue_ms);
            append_sample(&state.npu_samples, result.npu_ms);
            append_sample(&npu_samples_, result.npu_ms);
            busy_ms_ += std::chrono::duration<float, std::milli>(finished - started).count();
            ++npu_jobs_;
            if (stop_requested_ || !state.registered) {
                release_output_locked(job.output_slot);
            } else if (!state.post_queue->push(
                           {std::move(result), std::move(job.completion), job.output_slot, job.submitted_at, Clock::now()}, 0)) {
                // 同通道仅有一个推理任务，派发时队列未满，正常情况下入队不会失败。
                release_output_locked(job.output_slot);
                ++state.stats.failed;
                ++stats_.failed;
                std::cerr << "[NpuScheduler] post queue push failed: " << job.channel.channel_id << '\n';
            }
            state.running = false;
        }
        wakeup_.notify_all();
    }
}

void NpuInferenceScheduler::run_postprocess(size_t worker_index) {
    name_worker("post", worker_index);
    for (;;) {
        PostJob job;
        Clock::time_point dequeued_at;
        const auto lock_started = Clock::now();
        {
            std::unique_lock<std::mutex> lock(mutex_);
            // 只测显式加锁；condition_variable::wait 的休眠及重获锁不计入此项。
            post_lock_time_.add(lock_started);
            for (;;) {
                if (stop_requested_) return;
                const auto pick_started = Clock::now();
                // 每路只取队首；正在后处理/回调的通道留给下一轮，其他通道仍可推进。
                const size_t count = channel_order_.size();
                bool found = false;
                for (size_t offset = 0; offset < count; ++offset) {
                    const size_t index = (next_post_channel_index_ + offset) % count;
                    auto& state = channels_.at(channel_order_[index]);
                    if (!state.registered || state.post_running || !state.post_queue->pop(job, 0)) continue;
                    dequeued_at = Clock::now();
                    state.post_running = true;
                    ++post_active_;
                    next_post_channel_index_ = (index + 1) % count;
                    found = true;
                    break;
                }
                // 包含空队列 pop(job, 0) 的耗时；在 wait 之前记账，排除无任务休眠。
                post_pick_time_.add(pick_started);
                if (found) break;
                wakeup_.wait(lock);
            }
        }
        wakeup_.notify_all(); // 该通道的队列腾出空间，允许 NPU 调度下一帧。
        const auto started = Clock::now();
        if (job.result.success) {
            try {
                postprocessors_[worker_index](*output_pools_[job.output_slot.pool_index].buffers[job.output_slot.index], job.result);
            } catch (const std::exception& error) {
                job.result.success = false;
                std::cerr << "[Postprocess] failed: " << error.what() << '\n';
            }
        }
        const auto processed_at = Clock::now();
        job.result.output_postprocess_ms = std::chrono::duration<float, std::milli>(processed_at - started).count();

        Completion completion;
        const auto callback_lock_started = Clock::now();
        {
            std::lock_guard<std::mutex> lock(mutex_);
            post_lock_time_.add(callback_lock_started);
            // 张量已解码，回调只使用检测结果，可以立即复用输出槽。
            release_output_locked(job.output_slot);
            const auto& state = channels_.at(job.result.channel_id);
            if (!stop_requested_ && state.registered) completion = job.completion;
        }
        wakeup_.notify_all();
        // 包含跟踪/结果发布及 MQTT 入队，同通道回调不会并发，且不占用 NPU worker。
        const auto callback_started = Clock::now();
        if (completion) {
            try {
                completion(job.result);
            } catch (const std::exception& error) {
                job.result.success = false;
                std::cerr << "[Postprocess] callback failed: " << error.what() << '\n';
            }
        }
        const auto finished = Clock::now();
        {
            std::lock_guard<std::mutex> lock(mutex_);
            post_lock_time_.add(finished);
            auto& state = channels_.at(job.result.channel_id);
            if (job.result.success) {
                ++state.stats.completed;
                ++stats_.completed;
            } else {
                ++state.stats.failed;
                ++stats_.failed;
            }
            const float elapsed = std::chrono::duration<float, std::milli>(finished - job.submitted_at).count();
            append_sample(&state.e2e_samples, elapsed);
            append_sample(&e2e_samples_, elapsed);
            // total 保持原口径：开始处理到回调结束，不包含排队及取任务阶段。
            post_total_time_.add(started, finished);
            post_queue_time_.add(job.queued_at, dequeued_at);
            post_process_time_.add(started, processed_at);
            post_callback_time_.add(callback_started, finished);
            ++post_completed_;
            state.post_running = false;
            --post_active_;
        }
        wakeup_.notify_all();
    }
}
