// camera.hpp —— 采集层抽象（与 PC 端 pc\camera\camera_capture.py 的语义对齐）
//
// 设计要点：上层只认 Camera 接口，拿到的永远是 BGR 三通道图。
// 换相机（海康 USB3 / GigE / 离线图片）不动上层一行。
//
// Frame::data 指向内部缓冲，**在下一次 grab() 或 close() 之前有效**。
// 想留住画面就自己 cv::Mat 拷一份。
#pragma once

#include <cstdint>
#include <memory>
#include <string>

#include "config.hpp"

namespace rm {

struct Frame {
  const uint8_t* data = nullptr;   // BGR8，行间距见 step
  int width = 0;
  int height = 0;
  int step = 0;                    // 每行字节数
  uint64_t ts_ms = 0;              // 采集时刻（毫秒，单调时钟）
};

class Camera {
 public:
  virtual ~Camera() = default;
  virtual bool open() = 0;
  virtual bool grab(Frame* out) = 0;
  virtual void close() = 0;
  virtual const char* name() const = 0;
};

// 离线相机：给一个图片目录或视频文件，循环出帧。
// 用来在没有相机（或相机被别的程序占着）时验证整条链路。
std::unique_ptr<Camera> make_file_camera(const std::string& path);

// 相机参数（全部来自 rm_config.yaml 的 camera 段）
struct CameraConfig {
  int device_index = 0;
  int width = 1440;
  int height = 1080;
  int exposure_us = 2000;       // 固定曝光 2 ms
  float gain_db = 8.0f;         // 固定增益 8 dB
  // Gamma 暗光提亮（<1 提亮暗部）：MV-CS016 没有 GainSelector/HCG 节点，用 Gamma 提亮
  bool gamma_enable = true;
  double gamma = 0.60;
  // 手动白平衡：MV-CS016-10UC 的 BalanceRatio 是 int 节点（1..16376，由 BalanceRatioSelector
  // 选 Red/Green/Blue）。相机不保存参数，每次 open() 都要重写；三项都 >0 且开关打开才生效。
  bool white_balance_manual = false;
  int wb_red = 0;
  int wb_green = 0;
  int wb_blue = 0;
  bool trigger_mode = false;    // 必须 false（外触发模式收不到帧）
  // 相机自带的自动曝光/自动增益。**必须 false**：
  // 自动曝光会让帧率和延迟不可控，而且和"压曝光滤环境光"的思路冲突。
  // 配置里写成 true 会打警告并按 false 处理（不给一个能让自瞄变哑的开关）。
  bool exposure_auto = false;
  bool gain_auto = false;
  bool white_balance_auto = false;   // 自动白平衡；必须 false，代码强制关闭
  bool auto_bright = false;     // 已禁用：启动时不再自动调亮
  double bright_lo = 45.0;
  double bright_hi = 70.0;
  double min_fps = 30.0;        // 曝光上限 = 1/min_fps
  double max_gain = 12.0;
  int max_iter = 8;             // 自动调亮最多迭代几次
};

CameraConfig load_camera_config(const cfg::Config& c);

#ifdef RM_HAS_MVS
// 海康 MVS 相机（USB3 / GigE）。要求目标机器装了 MVS SDK（Linux aarch64 版）。
std::unique_ptr<Camera> make_mvs_camera(const CameraConfig& cfg);
#endif

}  // namespace rm
