#include "infer/RknnNpuExecutor.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <utility>
#include <vector>

#include "im2d.h"
#include "infer/ChannelInference.hpp"
#include "infer/RockchipYoloPostprocess.hpp"
#include "infer/YoloPostprocess.hpp"
#include "rga.h"
#include "rknn_api.h"

namespace {

// 槽位可能比执行器晚析构，最后一个引用负责销毁创建这些 DMA 缓冲的 context。
struct RknnContext {
    rknn_context handle = 0;
    ~RknnContext() {
        if (handle) rknn_destroy(handle);
    }
};

struct RknnOutputBuffer final : NpuOutputBuffer {
    std::shared_ptr<RknnContext> context;
    std::vector<rknn_tensor_mem*> native_memory;
    std::vector<std::vector<float>> floats;
    std::vector<rknn_output> outputs;

    ~RknnOutputBuffer() override {
        for (auto* mem : native_memory) rknn_destroy_mem(context->handle, mem);
    }
};

struct LetterboxGeometry {
    int width;
    int height;
    int left;
    int top;
};

LetterboxGeometry letterbox_geometry(int source_width, int source_height, int target_width, int target_height) {
    const float scale = std::min(static_cast<float>(target_width) / source_width,
                                 static_cast<float>(target_height) / source_height);
    const int width = std::max(2, static_cast<int>(std::round(source_width * scale)) & ~1);
    const int height = std::max(2, static_cast<int>(std::round(source_height * scale)) & ~1);
    return {width, height, (target_width - width) / 2, (target_height - height) / 2};
}

bool rga_to_rgb(const Frame& frame, bool letterbox, uint8_t* target, int target_width, int target_height) {
    const int format = frame.pixel_format == PixelFormat::NV12 ? RK_FORMAT_YCbCr_420_SP : RK_FORMAT_YUYV_422;
    rga_buffer_t source = frame.buffer_fd() >= 0
        ? wrapbuffer_fd(frame.buffer_fd(), frame.width, frame.height, format,
                        frame.dma_stride > 0 ? frame.dma_stride : frame.width,
                        frame.height)
        : wrapbuffer_virtualaddr(const_cast<uint8_t*>(frame.data()),
                                 frame.width, frame.height, format);
    rga_buffer_t destination = wrapbuffer_virtualaddr(target, target_width, target_height, RK_FORMAT_RGB_888);
    rga_buffer_t pattern{};
    im_rect source_rect{0, 0, frame.width, frame.height};
    im_rect destination_rect{0, 0, target_width, target_height};
    if (letterbox) {
        const auto geometry = letterbox_geometry(frame.width, frame.height, target_width, target_height);
        std::fill(target, target + static_cast<size_t>(target_width) * target_height * 3, 114);
        destination_rect = {geometry.left, geometry.top, geometry.width, geometry.height};
    }
    if (imconfig(IM_CONFIG_SCHEDULER_CORE, IM_SCHEDULER_RGA3_CORE0 | IM_SCHEDULER_RGA3_CORE1) != IM_STATUS_SUCCESS) return false;
    const IM_STATUS status = improcess(source, destination, pattern, source_rect, destination_rect,
                                       im_rect{0, 0, 0, 0}, IM_SYNC);
    if (status <= 0) {
        std::cerr << "[NpuExecutor] RGA preprocess failed: " << imStrError(status)
                  << " (" << status << ")\n" << std::flush;
        return false;
    }
    return true;
}

uint8_t clamp_byte(int value) {
    return static_cast<uint8_t>(value < 0 ? 0 : (value > 255 ? 255 : value));
}

void yuv_to_rgb(const Frame& frame, std::vector<uint8_t>* rgb) {
    rgb->resize(static_cast<size_t>(frame.width) * frame.height * 3);
    const uint8_t* source = frame.data();
    if (frame.pixel_format == PixelFormat::NV12) {
        const uint8_t* uv = source + frame.width * frame.height;
        for (int y = 0; y < frame.height; ++y) for (int x = 0; x < frame.width; ++x) {
            const int c = source[y * frame.width + x] - 16;
            const int index = (y / 2) * frame.width + (x & ~1);
            const int d = uv[index] - 128, e = uv[index + 1] - 128;
            uint8_t* out = rgb->data() + (y * frame.width + x) * 3;
            out[0] = clamp_byte((298 * c + 409 * e + 128) >> 8);
            out[1] = clamp_byte((298 * c - 100 * d - 208 * e + 128) >> 8);
            out[2] = clamp_byte((298 * c + 516 * d + 128) >> 8);
        }
        return;
    }
    for (int y = 0; y < frame.height; ++y) for (int x = 0; x < frame.width; x += 2) {
        const int index = (y * frame.width + x) * 2;
        const int y0 = source[index], u = source[index + 1], y1 = source[index + 2], v = source[index + 3];
        const int d = u - 128, e = v - 128;
        uint8_t* out = rgb->data() + (y * frame.width + x) * 3;
        for (int pixel = 0; pixel < 2; ++pixel) {
            const int c = (pixel == 0 ? y0 : y1) - 16;
            out[pixel * 3] = clamp_byte((298 * c + 409 * e + 128) >> 8);
            out[pixel * 3 + 1] = clamp_byte((298 * c - 100 * d - 208 * e + 128) >> 8);
            out[pixel * 3 + 2] = clamp_byte((298 * c + 516 * d + 128) >> 8);
        }
    }
}

void resize_rgb(const std::vector<uint8_t>& source, int source_width, int source_height,
                uint8_t* target, int target_width, int target_height, bool letterbox) {
    const auto geometry = letterbox ? letterbox_geometry(source_width, source_height, target_width, target_height)
                                    : LetterboxGeometry{target_width, target_height, 0, 0};
    if (letterbox) std::fill(target, target + static_cast<size_t>(target_width) * target_height * 3, 114);
    for (int y = 0; y < geometry.height; ++y) for (int x = 0; x < geometry.width; ++x) {
        const int source_x = x * source_width / geometry.width;
        const int source_y = y * source_height / geometry.height;
        const uint8_t* in = source.data() + (source_y * source_width + source_x) * 3;
        uint8_t* out = target + ((geometry.top + y) * target_width + geometry.left + x) * 3;
        out[0] = in[0]; out[1] = in[1]; out[2] = in[2];
    }
}

float elapsed_ms(std::chrono::steady_clock::time_point first,
                 std::chrono::steady_clock::time_point second) {
    return std::chrono::duration<float, std::milli>(second - first).count();
}

}  // namespace

struct RknnNpuExecutor::Impl {
    explicit Impl(const ModelConfig& model)
        : path(model.path), output_layout(model.output_layout) {
        yolo.conf_threshold = model.conf_threshold;
        yolo.iou_threshold = model.iou_threshold;
        yolo.target_classes = model.target_classes;
        yolo.model_input_size = 640;
    }

    std::string path;
    std::string output_layout;
    YoloConfig yolo;
    std::shared_ptr<RknnContext> context;
    rknn_tensor_mem* input_memory[2]{};
    rknn_tensor_attr input_attribute{};
    int output_count = 0;
    int box_output_index = -1;
    int class_output_index = -1;
    int model_width = 0;
    int model_height = 0;
    std::vector<rknn_tensor_attr> output_attributes;
    std::vector<rknn_tensor_attr> native_output_attributes;
    std::vector<uint8_t> cpu_rgb;
    bool started = false;
};

RknnNpuExecutor::RknnNpuExecutor(const ModelConfig& config, int core_mask)
    : impl_(std::make_unique<Impl>(config)), core_mask_(core_mask) {}

RknnNpuExecutor::~RknnNpuExecutor() {
    stop();
}

bool RknnNpuExecutor::start(std::string* error) {
    if (impl_->started) return true;
    auto fail = [this, error](const std::string& message) {
        if (error) *error = message;
        std::cerr << "[NpuExecutor] " << message << "\n";
        stop();
        return false;
    };
    if (impl_->output_layout != "decoded" && impl_->output_layout != "rockchip_dfl") {
        return fail("unsupported model.output_layout: " + impl_->output_layout);
    }

    std::ifstream model_file(impl_->path, std::ios::binary | std::ios::ate);
    if (!model_file) return fail("cannot open model: " + impl_->path);
    const size_t model_size = model_file.tellg();
    model_file.seekg(0);
    std::vector<char> model(model_size);
    model_file.read(model.data(), static_cast<std::streamsize>(model_size));
    if (!model_file) return fail("cannot read model: " + impl_->path);

    impl_->context = std::make_shared<RknnContext>();
    uint32_t flags = RKNN_FLAG_ENABLE_SRAM;
    if (impl_->output_layout == "rockchip_dfl") flags |= RKNN_FLAG_DISABLE_FLUSH_OUTPUT_MEM_CACHE;
    int ret = rknn_init(&impl_->context->handle, model.data(), model.size(), flags, nullptr);
    if (ret != RKNN_SUCC) return fail("rknn_init failed: " + std::to_string(ret));
    ret = rknn_set_core_mask(impl_->context->handle, static_cast<rknn_core_mask>(core_mask_));
    if (ret != RKNN_SUCC) return fail("rknn_set_core_mask failed: " + std::to_string(ret));

    rknn_input_output_num io{};
    ret = rknn_query(impl_->context->handle, RKNN_QUERY_IN_OUT_NUM, &io, sizeof(io));
    if (ret != RKNN_SUCC || io.n_input != 1) return fail("invalid RKNN input/output contract");
    impl_->output_count = io.n_output;
    rknn_tensor_attr input{};
    input.index = 0;
    ret = rknn_query(impl_->context->handle, RKNN_QUERY_INPUT_ATTR, &input, sizeof(input));
    if (ret != RKNN_SUCC || input.n_dims != 4 || input.fmt != RKNN_TENSOR_NHWC) return fail("invalid RKNN input tensor");
    impl_->model_height = static_cast<int>(input.dims[1]);
    impl_->model_width = static_cast<int>(input.dims[2]);
    if (impl_->model_width != 640 || impl_->model_height != 640) return fail("unsupported model input size");

    impl_->output_attributes.resize(impl_->output_count);
    for (int index = 0; index < impl_->output_count; ++index) {
        auto& attribute = impl_->output_attributes[index];
        attribute.index = index;
        ret = rknn_query(impl_->context->handle, RKNN_QUERY_OUTPUT_ATTR, &attribute, sizeof(attribute));
        if (ret != RKNN_SUCC) return fail("RKNN_QUERY_OUTPUT_ATTR failed: " + std::to_string(index));
        if (impl_->output_layout == "decoded") {
            if (attribute.n_elems == 4 * 8400) impl_->box_output_index = index;
            if (attribute.n_elems == 80 * 8400) impl_->class_output_index = index;
        }
    }
    if (impl_->output_layout == "decoded" && (impl_->output_count != 2 || impl_->box_output_index < 0 || impl_->class_output_index < 0)) {
        return fail("decoded model output contract mismatch");
    }
    if (impl_->output_layout == "rockchip_dfl") {
        std::string validation_error;
        if (!RockchipYoloPostprocess(impl_->yolo).validate(impl_->output_attributes, impl_->model_width, impl_->model_height, &validation_error)) {
            return fail("rockchip_dfl output contract mismatch: " + validation_error);
        }
        impl_->native_output_attributes.resize(io.n_output);
        for (uint32_t i = 0; i < io.n_output; ++i) {
            auto& native = impl_->native_output_attributes[i];
            native.index = i;
            ret = rknn_query(impl_->context->handle, RKNN_QUERY_NATIVE_OUTPUT_ATTR, &native, sizeof(native));
            if (ret != RKNN_SUCC) return fail("native output query failed at index " + std::to_string(i));
            if (const char* reason = RockchipYoloPostprocess::native_layout_error(impl_->output_attributes[i], native))
                return fail("native output " + std::to_string(i) + ": " + reason);
        }
    }

    const uint32_t bytes = input.size_with_stride > 0 ? input.size_with_stride : input.size;
    for (auto& memory : impl_->input_memory) {
        memory = rknn_create_mem(impl_->context->handle, bytes);
        if (!memory) return fail("rknn_create_mem(input) failed");
    }
    input.pass_through = 0;
    input.type = RKNN_TENSOR_UINT8;
    input.fmt = RKNN_TENSOR_NHWC;
    impl_->input_attribute = input;
    ret = rknn_set_io_mem(impl_->context->handle, impl_->input_memory[0], &impl_->input_attribute);
    if (ret != RKNN_SUCC) return fail("rknn_set_io_mem(input) failed: " + std::to_string(ret));
    impl_->started = true;
    std::cout << "[NpuExecutor] RKNN context ready, core_mask=" << core_mask_ << " SRAM input_bytes=" << bytes << "\n" << std::flush;
    return true;
}

void RknnNpuExecutor::stop() {
    if (!impl_) return;
    for (auto& memory : impl_->input_memory) {
        if (memory && impl_->context) {
            rknn_destroy_mem(impl_->context->handle, memory);
            memory = nullptr;
        }
    }
    impl_->context.reset();
    impl_->started = false;
}

bool RknnNpuExecutor::ready() const {
    return impl_ && impl_->started;
}

std::unique_ptr<NpuOutputBuffer> RknnNpuExecutor::make_output_buffer() const {
    auto buffer = std::make_unique<RknnOutputBuffer>();
    const bool decoded = impl_->output_layout == "decoded";
    buffer->outputs.resize(impl_->output_count);
    if (decoded) buffer->floats.resize(impl_->output_count);
    else {
        buffer->context = impl_->context;
        buffer->native_memory.reserve(impl_->output_count);
    }
    for (int i = 0; i < impl_->output_count; ++i) {
        const auto& attr = impl_->output_attributes[i];
        auto& output = buffer->outputs[i];
        output.index = i;
        output.want_float = decoded;
        output.is_prealloc = 1;
        if (decoded) {
            buffer->floats[i].resize(attr.n_elems);
            output.buf = buffer->floats[i].data();
            output.size = attr.n_elems * sizeof(float);
        } else {
            const auto bytes = impl_->native_output_attributes[i].size_with_stride;
            auto* mem = rknn_create_mem(buffer->context->handle, bytes);
            if (!mem) throw std::runtime_error("rknn_create_mem(output " + std::to_string(i) + ") failed");
            buffer->native_memory.push_back(mem);
            output.buf = mem->virt_addr;
            output.size = bytes;
        }
    }
    return buffer;
}

NpuInferenceScheduler::Postprocessor RknnNpuExecutor::make_postprocessor() const {
    // 只捕获模型元数据和独立 CPU 后处理器，不引用 RKNN context 或执行器自身。
    if (impl_->output_layout == "decoded") {
        auto processor = std::make_shared<YoloPostprocess>(impl_->yolo);
        return [processor, box = impl_->box_output_index, cls = impl_->class_output_index]
               (NpuOutputBuffer& storage, NpuInferenceResult& result) {
            const auto& outputs = static_cast<RknnOutputBuffer&>(storage).outputs;
            result.detections = processor->process(static_cast<const float*>(outputs[box].buf),
                static_cast<const float*>(outputs[cls].buf), 8400, result.frame_width, result.frame_height);
        };
    }
    auto processor = std::make_shared<RockchipYoloPostprocess>(impl_->yolo);
    return [processor, attrs = impl_->output_attributes, width = impl_->model_width, height = impl_->model_height]
           (NpuOutputBuffer& storage, NpuInferenceResult& result) {
        result.detections = processor->process(static_cast<RknnOutputBuffer&>(storage).outputs,
            attrs, width, height, result.frame_width, result.frame_height, true);
    };
}

bool RknnNpuExecutor::prepare(Frame& frame, size_t input_slot) {
    if (!ready() || frame.empty() || frame.width <= 0 || frame.height <= 0) return false;
    uint8_t* input = static_cast<uint8_t*>(impl_->input_memory[input_slot]->virt_addr);
    const bool letterbox = impl_->output_layout == "rockchip_dfl";
    if (!rga_to_rgb(frame, letterbox, input, impl_->model_width, impl_->model_height)) {
        yuv_to_rgb(frame, &impl_->cpu_rgb);
        resize_rgb(impl_->cpu_rgb, frame.width, frame.height, input,
                   impl_->model_width, impl_->model_height, letterbox);
    }
    // RGA 同步完成，只保留后续推理/后处理需要的帧编号、时间戳和原始尺寸。
    frame.dma_buffer.reset();
    frame.raw_data = {};
    frame.rgb_data.clear();
    return true;
}

NpuInferenceResult RknnNpuExecutor::infer(const NpuChannelConfig& channel, const Frame& frame,
                                       size_t input_slot, NpuOutputBuffer& storage) {
    NpuInferenceResult result;
    result.channel_id = channel.channel_id;
    result.frame_id = frame.frame_id;
    result.frame_width = frame.width;
    result.frame_height = frame.height;
    result.pts_ms = frame.pts_ms;
    result.timestamp_ms = frame.timestamp_ms;
    result.success = false;
    const auto started_at = std::chrono::steady_clock::now();
    auto* input = impl_->input_memory[input_slot];
    if (rknn_set_io_mem(impl_->context->handle, input, &impl_->input_attribute) != RKNN_SUCC) return result;
    const auto bound_at = std::chrono::steady_clock::now();
    const int sync_ret = rknn_mem_sync(impl_->context->handle, input, RKNN_MEMORY_SYNC_TO_DEVICE);
    const auto synced_at = std::chrono::steady_clock::now();
    if (sync_ret != RKNN_SUCC) return result;
    auto& buffer = static_cast<RknnOutputBuffer&>(storage);
    const auto ctx = impl_->context->handle;
    for (size_t i = 0; i < buffer.native_memory.size(); ++i) {
        if (rknn_set_io_mem(ctx, buffer.native_memory[i], &impl_->native_output_attributes[i]) != RKNN_SUCC)
            return result;
    }
    if (rknn_run(ctx, nullptr) != RKNN_SUCC) return result;

    if (impl_->output_layout == "rockchip_dfl") {
        for (auto* mem : buffer.native_memory) {
            if (rknn_mem_sync(ctx, mem, RKNN_MEMORY_SYNC_FROM_DEVICE) != RKNN_SUCC) return result;
        }
    } else {
        auto& outputs = buffer.outputs;
        if (rknn_outputs_get(ctx, impl_->output_count, outputs.data(), nullptr) != RKNN_SUCC) return result;
        if (rknn_outputs_release(ctx, impl_->output_count, outputs.data()) != RKNN_SUCC) return result;
    }
    const auto completed_at = std::chrono::steady_clock::now();
    result.input_bind_ms = elapsed_ms(started_at, bound_at);
    result.input_sync_ms = elapsed_ms(bound_at, synced_at);
    result.npu_ms = elapsed_ms(synced_at, completed_at); // 从输入同步完成到输出可读。
    result.success = true;
    return result;
}
