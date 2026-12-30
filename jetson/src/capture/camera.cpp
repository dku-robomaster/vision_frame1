// camera.cpp —— 相机参数从统一配置读
#include "camera.hpp"

#include <cstdio>

namespace rm {

CameraConfig load_camera_config(const cfg::Config& c) {
  CameraConfig cc;
  cc.device_index = c.get_int("camera.device_index", cc.device_index);
  cc.width = c.get_int("camera.width", cc.width);
  cc.height = c.get_int("camera.height", cc.height);
  cc.exposure_us = c.get_int("camera.exposure.exposure_time_us", cc.exposure_us);
  cc.gain_db = static_cast<float>(c.get_double("camera.exposure.gain_db", cc.gain_db));
  cc.gamma_enable = c.get_bool("camera.exposure.gamma_enable", cc.gamma_enable);
  cc.gamma = c.get_double("camera.exposure.gamma", cc.gamma);
  cc.white_balance_manual =
      c.get_bool("camera.exposure.white_balance_manual", cc.white_balance_manual);
  cc.wb_red = c.get_int("camera.exposure.wb_red", cc.wb_red);
  cc.wb_green = c.get_int("camera.exposure.wb_green", cc.wb_green);
  cc.wb_blue = c.get_int("camera.exposure.wb_blue", cc.wb_blue);
  cc.trigger_mode = c.get_bool("camera.trigger_mode", cc.trigger_mode);
  cc.exposure_auto = c.get_bool("camera.exposure.exposure_auto", cc.exposure_auto);
  cc.gain_auto = c.get_bool("camera.exposure.gain_auto", cc.gain_auto);
  cc.white_balance_auto = c.get_bool("camera.exposure.white_balance_auto", cc.white_balance_auto);
  cc.auto_bright = c.get_bool("camera.exposure.auto_bright", cc.auto_bright);
  if (cc.exposure_auto || cc.gain_auto || cc.white_balance_auto || cc.auto_bright) {
    std::printf("[camera] ⚠ 配置打开了自动曝光/自动增益/自动白平衡/自动调亮，全部强制关闭。\n"
                "         固定曝光由 camera.exposure.exposure_time_us 决定，固定增益由 gain_db 决定。\n");
    cc.exposure_auto = false;
    cc.gain_auto = false;
    cc.white_balance_auto = false;
    cc.auto_bright = false;
  }
  const std::vector<double> band = c.get_doubles("camera.exposure.target_bright");
  if (band.size() >= 2) {
    cc.bright_lo = band[0];
    cc.bright_hi = band[1];
  }
  cc.min_fps = c.get_double("camera.exposure.min_fps", cc.min_fps);
  cc.max_gain = c.get_double("camera.exposure.max_gain", cc.max_gain);
  cc.max_iter = c.get_int("camera.exposure.max_iter", cc.max_iter);
  std::printf("[camera] %dx%d, 固定曝光 %d us, 固定增益 %.1f dB, Gamma %s(%.2f), "
              "手动白平衡 %s(R=%d G=%d B=%d), 自动曝光/增益/白平衡/调亮 全关\n",
              cc.width, cc.height, cc.exposure_us, cc.gain_db,
              cc.gamma_enable ? "开" : "关", cc.gamma,
              cc.white_balance_manual ? "开" : "关", cc.wb_red, cc.wb_green, cc.wb_blue);
  return cc;
}

}  // namespace rm
