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

#include <cstdio>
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
    auto set_enum = [&](const char* node, unsigned int v) -> bool {
      const int r = MV_CC_SetEnumValue(handle_, node, v);
      if (r != MV_OK) {
        std::cerr << "[mvs] 设置 " << node << "=" << v << " 失败 0x"
                  << std::hex << r << std::dec << std::endl;
      }
      return r == MV_OK;
    };
    set_enum("TriggerMode", cfg_.trigger_mode ? 1 : 0);
    set_enum("TriggerSource", 0);
    set_enum("ExposureMode", 0);
    set_enum("ExposureAuto", 0);
    set_enum("GainAuto", 0);
    const char* wb_node = "BalanceWhiteAuto";
    if (!set_enum(wb_node, 0)) {
      const char* alt_wb = "AutoWhiteBalance";   // 个别固件的旧节点名
      if (set_enum(alt_wb, 0)) wb_node = alt_wb;
    }
    if (exposure_us_ > 0) {
      const int r = MV_CC_SetFloatValue(handle_, "ExposureTime", static_cast<float>(exposure_us_));
      if (r != MV_OK) {
        std::cerr << "[mvs] 设置 ExposureTime=" << exposure_us_ << " 失败 0x"
                  << std::hex << r << std::dec << std::endl;
      }
    }
    if (gain_db_ >= 0.f) {
      const int r = MV_CC_SetFloatValue(handle_, "Gain", gain_db_);
      if (r != MV_OK) {
        std::cerr << "[mvs] 设置 Gain=" << gain_db_ << " 失败 0x"
                  << std::hex << r << std::dec << std::endl;
      }
    }
    // 增益类型：MV-CS016-10UC 没有 GainSelector/GainMode/HCG 节点（0x80000109），
    // 不支持切换 HCG；有 GainSelector 且提供 HCG 选项的机型才自动切过去。
    {
      MVCC_ENUMVALUE gs{};
      const int r_gs = MV_CC_GetEnumValue(handle_, "GainSelector", &gs);
      if (r_gs == MV_OK) {
        bool switched = false;
        for (unsigned i = 0; i < gs.nSupportedNum && i < 16; ++i) {
          MVCC_ENUMENTRY e{};
          e.nValue = gs.nSupportValue[i];
          if (MV_CC_GetEnumEntrySymbolic(handle_, "GainSelector", &e) == MV_OK &&
              std::strstr(e.chSymbolic, "HCG") != nullptr) {
            const int r = MV_CC_SetEnumValue(handle_, "GainSelector", e.nValue);
            std::printf("[mvs] GainSelector → %s (%s)\n", e.chSymbolic,
                        r == MV_OK ? "OK" : "FAIL");
            switched = true;
            break;
          }
        }
        if (!switched) std::printf("[mvs] GainSelector 存在但没有 HCG 选项\n");
      } else {
        std::printf("[mvs] 无 GainSelector/HCG 节点（ret=0x%x），保持固定增益 %.2f dB\n",
                    r_gs, gain_db_);
      }
    }
    // Gamma 提亮暗部：GammaSelector=User(1) + GammaEnable=true + Gamma（0.5~0.8 区间）
    if (cfg_.gamma_enable) {
      set_enum("GammaSelector", 1);
      const int r_ge = MV_CC_SetBoolValue(handle_, "GammaEnable", true);
      if (r_ge != MV_OK) {
        std::cerr << "[mvs] 设置 GammaEnable 失败 0x" << std::hex << r_ge << std::dec
                  << std::endl;
      }
      const int r_gam = MV_CC_SetFloatValue(handle_, "Gamma", static_cast<float>(cfg_.gamma));
      if (r_gam != MV_OK) {
        std::cerr << "[mvs] 设置 Gamma=" << cfg_.gamma << " 失败 0x" << std::hex << r_gam
                  << std::dec << std::endl;
      }
    }
    // 手动白平衡：BalanceWhiteAuto 已在上面强制 Off。MV-CS016-10UC 的 BalanceRatio 是
    // int 节点（1..16376），三通道由 BalanceRatioSelector 选择；相机断电不保存，每次 open() 重写。
    // 数值来自 2026-12-30 真机白桌标定（Red=1153, Green=1024, Blue=2751，白桌 R/G=0.999、B/G=0.998）。
    if (cfg_.white_balance_manual) {
      const char* ch_names[3] = {"Red", "Green", "Blue"};
      const int ch_vals[3] = {cfg_.wb_red, cfg_.wb_green, cfg_.wb_blue};
      if (cfg_.wb_red <= 0 || cfg_.wb_green <= 0 || cfg_.wb_blue <= 0) {
        std::cerr << "[mvs] 手动白平衡开关打开但 wb_red/wb_green/wb_blue 有非正值，跳过手动白平衡"
                  << std::endl;
      } else {
        for (int i = 0; i < 3; ++i) {
          const int r_sel =
              MV_CC_SetEnumValueByString(handle_, "BalanceRatioSelector", ch_names[i]);
          const int r_val =
              MV_CC_SetIntValueEx(handle_, "BalanceRatio", static_cast<int64_t>(ch_vals[i]));
          if (r_sel != MV_OK || r_val != MV_OK) {
            std::cerr << "[mvs] 设置手动白平衡 " << ch_names[i] << "=" << ch_vals[i]
                      << " 失败 sel=0x" << std::hex << r_sel << " val=0x" << r_val << std::dec
                      << std::endl;
          }
        }
      }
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

    // 固定曝光/增益/白平衡：不跑自动调亮，也不允许自动项重新打开。
    MVCC_FLOATVALUE fv{}, gv{};
    MVCC_ENUMVALUE ea{}, ga{}, wb{};
    const int r_fv = MV_CC_GetFloatValue(handle_, "ExposureTime", &fv);
    const int r_gv = MV_CC_GetFloatValue(handle_, "Gain", &gv);
    const int r_ea = MV_CC_GetEnumValue(handle_, "ExposureAuto", &ea);
    const int r_ga = MV_CC_GetEnumValue(handle_, "GainAuto", &ga);
    const int r_wb = MV_CC_GetEnumValue(handle_, wb_node, &wb);
    std::printf("[mvs] 固定控制回读：ExposureTime=%.0f us  Gain=%.2f dB  "
                "ExposureAuto=%d  GainAuto=%d  BalanceWhiteAuto=%d\n",
                r_fv == MV_OK ? fv.fCurValue : -1.f,
                r_gv == MV_OK ? gv.fCurValue : -1.f,
                r_ea == MV_OK ? static_cast<int>(ea.nCurValue) : -1,
                r_ga == MV_OK ? static_cast<int>(ga.nCurValue) : -1,
                r_wb == MV_OK ? static_cast<int>(wb.nCurValue) : -1);
    if (cfg_.white_balance_manual) {
      std::printf("[mvs] 手动白平衡回读：");
      const char* ch_names[3] = {"Red", "Green", "Blue"};
      for (int i = 0; i < 3; ++i) {
        MVCC_INTVALUE_EX iv{};
        const int r_sel =
            MV_CC_SetEnumValueByString(handle_, "BalanceRatioSelector", ch_names[i]);
        const int r_get = MV_CC_GetIntValueEx(handle_, "BalanceRatio", &iv);
        std::printf("%s%s=%lld", i ? "  " : "", ch_names[i],
                    (r_sel == MV_OK && r_get == MV_OK) ? static_cast<long long>(iv.nCurValue)
                                                       : -1LL);
      }
      std::printf("\n");
    }
    {
      MVCC_FLOATVALUE gv_gamma{};
      MVCC_ENUMVALUE gsel{};
      bool gen = false;
      const int r_gam = MV_CC_GetFloatValue(handle_, "Gamma", &gv_gamma);
      const int r_gen = MV_CC_GetBoolValue(handle_, "GammaEnable", &gen);
      const int r_gsel = MV_CC_GetEnumValue(handle_, "GammaSelector", &gsel);
      std::printf("[mvs] Gamma 回读：GammaEnable=%d  GammaSelector=%d  Gamma=%.2f\n",
                  r_gen == MV_OK ? static_cast<int>(gen) : -1,
                  r_gsel == MV_OK ? static_cast<int>(gsel.nCurValue) : -1,
                  r_gam == MV_OK ? gv_gamma.fCurValue : -1.f);
    }
    std::fflush(stdout);  // 服务常驻时把上面的启动回读日志立刻刷进 journal
    if ((r_ea == MV_OK && ea.nCurValue != 0) || (r_ga == MV_OK && ga.nCurValue != 0) ||
        (r_wb == MV_OK && wb.nCurValue != 0)) {
      std::cerr << "[mvs] ⚠ 自动曝光/自动增益/自动白平衡没有完全关闭，检查相机节点" << std::endl;
    }
    return true;
  }

  // 已禁用：固定曝光/增益，不再调用自动调亮。保留实现只为兼容旧代码引用。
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
