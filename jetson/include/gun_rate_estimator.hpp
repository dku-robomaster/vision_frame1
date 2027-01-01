// gun_rate_estimator.hpp —— 用 ec_to_vision 的 gun_yaw_deg/gun_pitch_deg 估计云台角速度
//
// 协议没有角速度字段，C 板不能改固件；云台与相机/枪口刚体安装，所以云台转动的
// 角速度就是相机角速度。这里用视觉收到相邻两帧的到达时刻（steady clock，now_ms）
// 做差分，再过一阶低通：
//     raw = Δangle / Δt      （deg/s）
//     rate = alpha * clamp(raw) + (1 - alpha) * rate_prev
// 不可信的情况一律按 0（并清空低通状态），避免用坏数据做转动补偿：
//   · dt < 1 ms 或 dt > timeout_ms（重复帧/断档）
//   · |Δyaw| 或 |Δpitch| > angle_jump_deg（跳变/串帧/丢帧；yaw 先按 ±180° 折回）
//   · 帧到达后超过 timeout_ms 没有新帧（fresh(now) 为 false，由调用方门控）
#pragma once

#include <cmath>

namespace rm {

struct GunRateParams {
  double alpha = 0.5;             // 低通系数 (0,1]，越大越跟手、越小越平滑
  double max_deg_s = 720.0;       // yaw/pitch 各自限幅
  double timeout_ms = 250.0;      // 帧间隔超过它按断档处理；也是角速度新鲜度窗口
  double angle_jump_deg = 45.0;   // 单帧角度差分跳变阈值
};

class GunRateEstimator {
 public:
  explicit GunRateEstimator(const GunRateParams& p = {}) : p_(sanitize(p)) {}

  // 喂一帧 EC 回传的云台角（deg）与视觉到达时刻（ms）
  void update(double yaw_deg, double pitch_deg, double rx_ms) {
    if (have_) {
      const double dt_ms = rx_ms - last_rx_ms_;
      const double dt_s = dt_ms / 1000.0;
      double dyaw = yaw_deg - last_yaw_deg_;
      while (dyaw > 180.0) dyaw -= 360.0;
      while (dyaw < -180.0) dyaw += 360.0;
      const double dpitch = pitch_deg - last_pitch_deg_;
      const bool dt_ok = dt_ms >= 1.0 && dt_ms <= p_.timeout_ms;
      const bool jump = std::fabs(dyaw) > p_.angle_jump_deg ||
                        std::fabs(dpitch) > p_.angle_jump_deg;
      if (dt_ok && !jump) {
        const double yr = clamp(dyaw / dt_s, p_.max_deg_s);
        const double pr = clamp(dpitch / dt_s, p_.max_deg_s);
        yaw_rate_dps_ = p_.alpha * yr + (1.0 - p_.alpha) * yaw_rate_dps_;
        pitch_rate_dps_ = p_.alpha * pr + (1.0 - p_.alpha) * pitch_rate_dps_;
      } else {
        // 断档或跳变：本次差分不可信，低通状态也清掉，按 0 处理
        yaw_rate_dps_ = 0.0;
        pitch_rate_dps_ = 0.0;
      }
    } else {
      yaw_rate_dps_ = 0.0;
      pitch_rate_dps_ = 0.0;
    }
    have_ = true;
    last_rx_ms_ = rx_ms;
    last_yaw_deg_ = yaw_deg;
    last_pitch_deg_ = pitch_deg;
  }

  // 当前帧时间 now_ms 下估计是否新鲜（收到过帧且年龄 <= timeout_ms）
  bool fresh(double now_ms) const {
    return have_ && (now_ms - last_rx_ms_) >= 0.0 &&
           (now_ms - last_rx_ms_) <= p_.timeout_ms;
  }

  double yaw_rate_dps() const { return yaw_rate_dps_; }
  double pitch_rate_dps() const { return pitch_rate_dps_; }
  double last_rx_ms() const { return last_rx_ms_; }
  const GunRateParams& params() const { return p_; }

 private:
  static double clamp(double v, double lim) {
    if (v > lim) return lim;
    if (v < -lim) return -lim;
    return v;
  }
  static GunRateParams sanitize(GunRateParams p) {
    if (!(p.alpha >= 0.0 && p.alpha <= 1.0)) p.alpha = 0.5;
    if (!(p.max_deg_s > 0.0)) p.max_deg_s = 720.0;
    if (!(p.timeout_ms > 0.0)) p.timeout_ms = 250.0;
    if (!(p.angle_jump_deg > 0.0)) p.angle_jump_deg = 45.0;
    return p;
  }

  GunRateParams p_;
  bool have_ = false;
  double last_rx_ms_ = -1.0;
  double last_yaw_deg_ = 0.0;
  double last_pitch_deg_ = 0.0;
  double yaw_rate_dps_ = 0.0;
  double pitch_rate_dps_ = 0.0;
};

}  // namespace rm
