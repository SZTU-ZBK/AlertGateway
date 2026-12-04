#pragma once

// 完整图像采集接口，目前由 CaptureThread（V4L2）实现。
// RTMP/RTSP 路径由 ChannelPipeline 分别管理拉流、解码 worker。
// 下游仍通过帧提交回调和编码队列接收数据，不感知来源。
class IVideoSource {
public:
    virtual ~IVideoSource() = default;

    // 打开设备/连接流、启动内部线程，失败时抛出 std::runtime_error
    virtual void start() = 0;

    // 停止采集、关闭连接、join 内部线程；可多次调用，幂等
    virtual void stop() = 0;
};
