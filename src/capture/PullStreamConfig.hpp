#pragma once
#include <string>

// 拉流配置，从 config.json 读取后传入 PullStreamThread
struct PullStreamConfig {
    std::string channel_id = "single";
    std::string url; // RTSP/RTMP/HTTP-FLV 拉流地址，如 rtmp://127.0.0.1/live/desk
    int width;       // 期望分辨率宽（像素）
    int height;      // 期望分辨率高（像素）
    // 解码后的处理/输出分辨率。为 0 时保持解码分辨率；拉 4K 时可设为 1920x1080。
    int output_width = 0;
    int output_height = 0;
    int fps;               // 期望帧率
    int reconnect_sec = 5; // 断线重连等待秒数，默认 5 秒
};
