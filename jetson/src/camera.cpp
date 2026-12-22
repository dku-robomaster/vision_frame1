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
  cc.trigger_mode = c.get_bool("camera.trigger_mode", cc.trigger_mode);
  cc.exposure_auto = c.get_bool("camera.exposure.exposure_auto", cc.exposure_auto);
  cc.gain_auto = c.get_bool("camera.exposure.gain_auto", cc.gain_auto);
  if (cc.exposure_auto || cc.gain_auto) {
    std::printf("[camera] ⚠ 配置里相机自动曝光/自动增益是开的，已强制关掉。\n"
                "         自动曝光会让帧率和延迟不可控，和自瞄要的固定曝光冲突。\n"
                "         要调亮度请用 camera.exposure.auto_bright 那套。\n");
    cc.exposure_auto = false;
    cc.gain_auto = false;
  }
  cc.auto_bright = c.get_bool("camera.exposure.auto_bright", cc.auto_bright);
  const std::vector<double> band = c.get_doubles("camera.exposure.target_bright");
  if (band.size() >= 2) {
    cc.bright_lo = band[0];
    cc.bright_hi = band[1];
  }
  cc.min_fps = c.get_double("camera.exposure.min_fps", cc.min_fps);
  cc.max_gain = c.get_double("camera.exposure.max_gain", cc.max_gain);
  cc.max_iter = c.get_int("camera.exposure.max_iter", cc.max_iter);
  std::printf("[camera] %dx%d, 曝光 %d us, 增益 %.1f dB, 自动调亮 %s（目标亮度 %.0f~%.0f）\n",
              cc.width, cc.height, cc.exposure_us, cc.gain_db,
              cc.auto_bright ? "开" : "关", cc.bright_lo, cc.bright_hi);
  return cc;
}

}  // namespace rm
