#pragma once

#include <memory>
#include <string>

#include "common/Frame.hpp"
#include "infer/NpuInferenceScheduler.hpp"

struct ModelConfig;

// 每个执行器独占 RKNN 上下文和输入 DMA；后处理只访问独立的应用输出缓冲。
class RknnNpuExecutor {
public:
    explicit RknnNpuExecutor(const ModelConfig& config, int core_mask = 7);
    ~RknnNpuExecutor();

    RknnNpuExecutor(const RknnNpuExecutor&) = delete;
    RknnNpuExecutor& operator=(const RknnNpuExecutor&) = delete;

    bool start(std::string* error = nullptr);
    void stop();
    bool ready() const;
    NpuInferenceResult infer(const NpuChannelConfig& channel, const Frame& frame, NpuOutputBuffer& output);
    std::unique_ptr<NpuOutputBuffer> make_output_buffer() const;
    NpuInferenceScheduler::Postprocessor make_postprocessor() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    int core_mask_;
};
