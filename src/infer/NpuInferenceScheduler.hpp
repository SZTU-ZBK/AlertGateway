#pragma once

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "common/Frame.hpp"
#include "common/LatencyStats.hpp"

// 进程级 NPU 调度配置：串行执行器或三个单核执行器共享公平选帧。
struct NpuSchedulerConfig {
    bool enabled = false;
    std::string mode = "global_serial";
    std::string core_mask = "0_1_2";
    int max_frame_age_ms = 250;
    int stats_interval_sec = 10;
    std::vector<int> core_ids{0, 1, 2};
    int postprocess_workers = 2;
    int postprocess_queue_capacity = 1; // 每通道等待后处理的队列容量。
    int inference_queue_capacity = 3; // 每通道等待推理的帧数，不含正在执行的帧；满时丢最旧帧。
};

struct NpuChannelConfig {
    std::string channel_id;
    int target_infer_fps = 0;
    int weight = 1;
};

// 执行器返回的检测结果及现有阶段统计。
struct NpuInferenceResult {
    std::string channel_id;
    uint64_t frame_id = 0;
    bool success = true;
    int frame_width = 0;
    int frame_height = 0;
    int64_t pts_ms = 0;
    int64_t timestamp_ms = 0;
    std::vector<Detection> detections;
    float preprocess_ms = 0.0f;
    float input_bind_ms = 0.0f;
    float input_sync_ms = 0.0f;
    float npu_ms = 0.0f;
    float output_postprocess_ms = 0.0f;
};

// 调度器只管理所有权和槽位；具体张量布局由 RKNN 后端实现，主机测试可使用模拟缓冲。
struct NpuOutputBuffer {
    virtual ~NpuOutputBuffer() = default;
};

struct NpuChannelStats {
    std::string channel_id;
    uint64_t received = 0;
    uint64_t mailbox_replaced = 0; // 保留统计字段名，表示待推理队列满时淘汰的帧数。
    uint64_t stale_dropped = 0;
    uint64_t throttled = 0;
    uint64_t dispatched = 0;
    uint64_t completed = 0;
    uint64_t failed = 0;
    float actual_fps = 0.0f;
    float npu_avg_ms = 0.0f;
    float npu_p95_ms = 0.0f;
    float queue_wait_avg_ms = 0.0f;
    float queue_wait_p95_ms = 0.0f;
    float e2e_p95_ms = 0.0f;
};

struct NpuSchedulerStats {
    uint64_t mailbox_replaced = 0;
    uint64_t stale_dropped = 0;
    uint64_t dispatched = 0;
    uint64_t completed = 0;
    uint64_t failed = 0;
    float npu_avg_ms = 0.0f;
    float npu_p95_ms = 0.0f;
    float queue_wait_avg_ms = 0.0f;
    float queue_wait_p95_ms = 0.0f;
    float e2e_p95_ms = 0.0f;
    float busy_ratio = 0.0f;
    size_t post_queued = 0;
    size_t post_active = 0;
    size_t buffers_in_use = 0;
    std::vector<NpuChannelStats> channels;
};

class NpuInferenceScheduler {
public:
    using Completion = std::function<void(const NpuInferenceResult&)>;
    // 同步模拟执行器入口；生产环境通过 set_pipeline 绑定三个独立阶段。
    using Executor = std::function<NpuInferenceResult(const NpuChannelConfig&, const Frame&)>;
    using InferExecutor = std::function<NpuInferenceResult(const NpuChannelConfig&, const Frame&, NpuOutputBuffer&)>;
    using Preprocessor = std::function<bool(Frame&, size_t)>;
    using PreparedInferExecutor = std::function<NpuInferenceResult(const NpuChannelConfig&, const Frame&, size_t, NpuOutputBuffer&)>;
    using OutputBuffers = std::vector<std::unique_ptr<NpuOutputBuffer>>;
    using Postprocessor = std::function<void(NpuOutputBuffer&, NpuInferenceResult&)>;

    explicit NpuInferenceScheduler(NpuSchedulerConfig config);
    ~NpuInferenceScheduler();

    NpuInferenceScheduler(const NpuInferenceScheduler&) = delete;
    NpuInferenceScheduler& operator=(const NpuInferenceScheduler&) = delete;

    const NpuSchedulerConfig& config() const { return config_; }
    void set_executor(Executor executor);
    void set_executors(std::vector<Executor> executors);
    void set_pipeline(std::vector<InferExecutor> executors, std::vector<Postprocessor> postprocessors,
                      std::vector<std::unique_ptr<NpuOutputBuffer>> buffers);
    void set_pipeline(std::vector<Preprocessor> preprocessors, std::vector<PreparedInferExecutor> executors,
                      std::vector<Postprocessor> postprocessors,
                      std::vector<OutputBuffers> executor_buffers);
    void register_channel(NpuChannelConfig channel, Completion completion = {});
    void unregister_channel(const std::string& channel_id);
    bool submit(const std::string& channel_id, Frame frame);
    void start();
    void stop();
    bool is_running() const;
    NpuSchedulerStats stats() const;

private:
    struct OutputSlot;
    struct OutputPool {
        OutputBuffers buffers;
        std::vector<size_t> free_slots;
    };
    struct ChannelState;
    struct PendingJob;
    struct PostJob;
    struct NpuInputState;

    void configure_pipeline(std::vector<Preprocessor> preprocessors, std::vector<PreparedInferExecutor> executors,
                            std::vector<Postprocessor> postprocessors,
                            std::vector<OutputBuffers> pools, size_t input_slots);
    void release_output_locked(OutputSlot slot);
    void run_preprocess();
    void run(size_t npu_executor_index);
    void run_postprocess(size_t worker_index);
    void discard_post_jobs_locked(ChannelState& state);
    void discard_ready_locked(NpuInputState& npu_input_state);
    bool select_job_locked(size_t npu_executor_index, PendingJob* job,
                           std::chrono::steady_clock::time_point* wake_at);
    void drop_stale_locked(std::chrono::steady_clock::time_point now);
    void reset_stats_if_due_locked(std::chrono::steady_clock::time_point now);

    NpuSchedulerConfig config_;
    mutable std::mutex mutex_;
    std::condition_variable wakeup_;
    std::thread pre_worker_;
    std::vector<std::thread> workers_;
    std::vector<std::thread> post_workers_;
    std::vector<Preprocessor> preprocessors_; // 与执行器一一对应，由同一个预处理线程调用。
    std::vector<PreparedInferExecutor> executors_;
    std::vector<std::unique_ptr<NpuInputState>> npu_input_states_;
    std::vector<Postprocessor> postprocessors_;
    std::vector<OutputPool> output_pools_;
    size_t post_active_ = 0;
    std::map<std::string, ChannelState> channels_;
    std::vector<std::string> channel_order_;
    size_t next_round_robin_index_ = 0;
    size_t next_post_channel_index_ = 0;
    bool accepting_ = false;
    bool stop_requested_ = false;
    bool worker_running_ = false;
    NpuSchedulerStats stats_;
    std::chrono::steady_clock::time_point stats_window_started_at_{};
    std::vector<float> npu_samples_;
    std::vector<float> queue_wait_samples_;
    std::vector<float> e2e_samples_;
    float busy_ms_ = 0.0f;
    uint64_t pre_jobs_ = 0, npu_jobs_ = 0, post_completed_ = 0;
    latency::Stats pre_time_, pre_ready_wait_time_;
    // 均在 mutex_ 下更新。total/queue/process/callback 按完成任务统计；lock/pick 按操作统计。
    latency::Stats post_total_time_, post_queue_time_, post_process_time_, post_callback_time_;
    latency::Stats post_lock_time_, post_pick_time_;
};

using NpuInferenceSchedulerPtr = std::shared_ptr<NpuInferenceScheduler>;
