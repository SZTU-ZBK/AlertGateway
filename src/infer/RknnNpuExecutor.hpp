#pragma once

#include <memory>
#include <string>

#include "common/Frame.hpp"
#include "infer/NpuInferenceScheduler.hpp"

struct ModelConfig;

// 每个执行器独占 RKNN 上下文和两个输入 DMA 槽位，预处理与推理使用不同槽位。
class RknnNpuExecutor {
public:
    explicit RknnNpuExecutor(const ModelConfig& config, int core_mask = 7);
    ~RknnNpuExecutor();

    RknnNpuExecutor(const RknnNpuExecutor&) = delete;
    RknnNpuExecutor& operator=(const RknnNpuExecutor&) = delete;

    bool start(std::string* error = nullptr);
    void stop();
    bool ready() const;
    bool prepare(Frame& frame, size_t input_slot);
    NpuInferenceResult infer(const NpuChannelConfig& channel, const Frame& frame, size_t input_slot,
                             NpuOutputBuffer& output);
    std::unique_ptr<NpuOutputBuffer> make_output_buffer() const;
    NpuInferenceScheduler::Postprocessor make_postprocessor() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    int core_mask_;
};
