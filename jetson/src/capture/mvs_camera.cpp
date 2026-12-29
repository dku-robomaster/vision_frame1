// mvs_camera.cpp —— 海康 MVS 相机接入口（**需要在装了 MVS SDK 的机器上编译**）
//
// ⚠ 状态：**未在真机编译验证**。目标机器（Jetson）目前没装 MVS SDK，
//   所以这段代码只写好了接口和调用顺序，等 SDK 到位后打开编译开关再调。
//   编译开关：CMake 里检测到 MvCameraControl.h 就定义 RM_HAS_MVS。
//
// 调用顺序（与 PC 端 camera_capture.py 完全一致，那边是验证过的）：
//   MV_CC_Initialize → MV_CC_EnumDevices → MV_CC_CreateHandle → MV_CC_OpenDevice
//   → SetEnumValue(TriggerMode=0)            关触发，否则永远等不到帧
//   → SetEnumValue(TriggerSource=0)
//   → SetEnumValue(ExposureMode=0)           0=Timed（不是自动/手动）
//   → SetEnumValue(ExposureAuto=Off) + SetFloatValue(ExposureTime/Gain)
//   → SetEnumValue(PixelFormat=BGR8)         取流中不能改格式，必须在 StartGrabbing 前
//   → MV_CC_StartGrabbing → MV_CC_GetOneFrameTimeout → MV_CC_FreeImageBuffer
#include "camera.hpp"

#ifdef RM_HAS_MVS

#include <cstring>
#include <iostream>
#include <vector>

#include "MvCameraControl.h"

namespace rm {
namespace {

class MvsCamera : public Camera {
 public:
  explicit MvsCamera(const CameraConfig& cfg) : cfg_(cfg) {}
  const CameraConfig& cfg() const { return cfg_; }
  ~MvsCamera() override { close(); }

  bool open() override {
    MV_CC_DEVICE_INFO_LIST list{};
    int ret = MV_CC_EnumDevices(MV_USB_DEVICE | MV_GIGE_DEVICE, &list);
    if (ret != MV_OK || list.nDeviceNum == 0) {
      std::cerr << "[mvs] 枚举不到相机，ret=0x" << std::hex << ret << std::dec << std::endl;
      return false;
    }
    index_ = cfg_.device_index;
    exposure_us_ = cfg_.exposure_us;
    gain_db_ = cfg_.gain_db;
    if (index_ >= static_cast<int>(list.nDeviceNum)) {
      std::cerr << "[mvs] 设备号越界，只有 " << list.nDeviceNum << " 台" << std::endl;
      return false;
    }
    handle_ = nullptr;
    ret = MV_CC_CreateHandle(&handle_, list.pDeviceInfo[index_]);
    if (ret != MV_OK) {
      std::cerr << "[mvs] CreateHandle 失败 0x" << std::hex << ret << std::dec << std::endl;
      return false;
    }
    ret = MV_CC_OpenDevice(handle_);
    if (ret != MV_OK) {
      std::cerr << "[mvs] OpenDevice 失败 0x" << std::hex << ret << std::dec
                << "（设备被占用？）" << std::endl;
      return false;
    }

    // 枚举类节点必须用 SetEnumValue（用 SetIntValue 会静默失败）
    MV_CC_SetEnumValue(handle_, "TriggerMode", cfg_.trigger_mode ? 1 : 0);
    MV_CC_SetEnumValue(handle_, "TriggerSource", 0);
    MV_CC_SetEnumValue(handle_, "ExposureMode", 0);
    MV_CC_SetEnumValue(handle_, "ExposureAuto", 0);
    MV_CC_SetEnumValue(handle_, "GainAuto", 0);
    if (exposure_us_ > 0) {
      MV_CC_SetFloatValue(handle_, "ExposureTime", static_cast<float>(exposure_us_));
    }
    if (gain_db_ >= 0.f) {
      MV_CC_SetFloatValue(handle_, "Gain", gain_db_);
    }
    // 像素格式：必须在 StartGrabbing 之前改
    MV_CC_SetEnumValue(handle_, "PixelFormat", PixelType_Gvsp_BGR8_Packed);

    ret = MV_CC_StartGrabbing(handle_);
    if (ret != MV_OK) {
      std::cerr << "[mvs] StartGrabbing 失败 0x" << std::hex << ret << std::dec << std::endl;
      return false;
    }
    opened_ = true;
    buf_.resize(1920 * 1200 * 3);
    std::cout << "[mvs] 相机已打开" << std::endl;

    // 相机上电后用的是它自己的默认曝光，当前光线下往往很暗（PC 上踩过同一个坑）。
    // 这里自动把亮度扫到目标带：先拉曝光（上限由帧率下限决定），到顶再动增益。
    if (cfg_.auto_bright) {
      auto_bright(cfg_.bright_lo, cfg_.bright_hi, cfg_.min_fps, cfg_.max_gain, cfg_.max_iter);
    } else if (exposure_us_ > 0) {
      MV_CC_SetFloatValue(handle_, "ExposureTime", static_cast<float>(exposure_us_));
    }
    return true;
  }

  // 把平均亮度扫到 [lo, hi]；返回实测亮度（<0 表示取帧失败）
  double auto_bright(double lo = 45.0, double hi = 70.0, double min_fps = 30.0,
                     double max_gain = 12.0, int max_iter = 8) {
    Frame f;
    auto measure = [&]() -> double {
      if (!grab(&f)) return -1.0;
      double sum = 0.0;
      int n = 0;
      for (int y = 0; y < f.height; y += 8) {          // 每 8 行/列采一点，够快
        const unsigned char* row = f.data + static_cast<size_t>(y) * f.step;
        for (int x = 0; x < f.width; x += 8) {
          const unsigned char* px = row + x * 3;
          sum += (px[0] + px[1] + px[2]) / 3.0;
          ++n;
        }
      }
      return n > 0 ? sum / n : -1.0;
    };

    double t = 5000.0;                                  // 起始曝光（us）
    double g = (gain_db_ >= 0.f) ? gain_db_ : 0.0;
    MV_CC_SetFloatValue(handle_, "ExposureTime", static_cast<float>(t));
    MV_CC_SetFloatValue(handle_, "Gain", static_cast<float>(g));
    const double cap = 1e6 / (min_fps > 1.0 ? min_fps : 1.0);   // 曝光上限（us）
    const double mid = 0.5 * (lo + hi);

    double mean = measure();
    if (mean < 0) return mean;
    for (int it = 0; it < max_iter; ++it) {
      if (mean >= lo && mean <= hi) break;
      if (mean < lo) {
        const double factor = std::min(3.0, std::max(1.2, mid / std::max(mean, 0.5)));
        const double nt = std::min(cap, t * factor);
        if (nt <= t * 1.02) {                           // 曝光已到帧率上限
          if (g >= max_gain) break;
          g = std::min(max_gain, g + 3.0);
          MV_CC_SetFloatValue(handle_, "Gain", static_cast<float>(g));
        } else {
          t = nt;
          MV_CC_SetFloatValue(handle_, "ExposureTime", static_cast<float>(t));
        }
      } else {
        t = std::max(500.0, t * std::min(0.85, mid / std::max(mean, 1.0)));
        MV_CC_SetFloatValue(handle_, "ExposureTime", static_cast<float>(t));
      }
      mean = measure();
    }
    std::printf("[mvs] 自动调亮：曝光 %.0f us  增益 %.1f dB → 亮度 %.1f%s\n",
                t, g, mean,
                (mean < lo) ? "  （到上限了：加光或放宽帧率下限）" : "");
    return mean;
  }

  bool grab(Frame* out) override {
    if (!opened_) return false;
    MV_FRAME_OUT_INFO_EX info{};
    const int ret = MV_CC_GetOneFrameTimeout(handle_, buf_.data(),
                                             static_cast<unsigned int>(buf_.size()),
                                             &info, 1000);
    if (ret != MV_OK) {
      std::cerr << "[mvs] 取帧失败 0x" << std::hex << ret << std::dec << std::endl;
      return false;
    }
    out->data = buf_.data();
    out->width = static_cast<int>(info.nWidth);
    out->height = static_cast<int>(info.nHeight);
    out->step = static_cast<int>(info.nWidth) * 3;
    out->ts_ms = info.nDevTimeStampHigh;   // 设备时间戳（毫秒级，够用）
    return true;
  }

  void close() override {
    if (handle_) {
      if (opened_) {
        MV_CC_StopGrabbing(handle_);
        MV_CC_CloseDevice(handle_);
      }
      MV_CC_DestroyHandle(handle_);
      handle_ = nullptr;
    }
    opened_ = false;
  }

  const char* name() const override { return "mvs"; }

 private:
  CameraConfig cfg_;
  int index_ = 0;
  int exposure_us_ = 0;
  float gain_db_ = -1.f;
  bool opened_ = false;
  void* handle_ = nullptr;
  std::vector<unsigned char> buf_;
};

}  // namespace

std::unique_ptr<Camera> make_mvs_camera(const CameraConfig& cfg) {
  return std::make_unique<MvsCamera>(cfg);
}

}  // namespace rm

#endif  // RM_HAS_MVS
