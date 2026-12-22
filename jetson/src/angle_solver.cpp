// angle_solver.cpp —— 相机系 → 云台角度
#include "angle_solver.hpp"

#include <cmath>
#include <cstdio>
#include <fstream>
#include <sstream>

namespace rm {
namespace {

constexpr double kDeg = M_PI / 180.0;

std::string trim(const std::string& s) {
  size_t a = 0, b = s.size();
  while (a < b && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
  while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
  return s.substr(a, b - a);
}

}  // namespace

bool AngleSolver::load(const cfg::Config& c) {
  cfg_.ball.v0 = c.get_double("ballistics.v0", cfg_.ball.v0);
  cfg_.ball.k1 = c.get_double("ballistics.k1", cfg_.ball.k1);
  cfg_.ball.gravity = c.get_double("ballistics.gravity", cfg_.ball.gravity);
  cfg_.ball.min_pitch_deg = c.get_double("ballistics.min_pitch_deg", cfg_.ball.min_pitch_deg);
  cfg_.ball.max_pitch_deg = c.get_double("ballistics.max_pitch_deg", cfg_.ball.max_pitch_deg);
  cfg_.ball.vision_delay_ms = c.get_double("ballistics.delays_ms.vision", cfg_.ball.vision_delay_ms);
  cfg_.ball.comm_delay_ms = c.get_double("ballistics.delays_ms.comm", cfg_.ball.comm_delay_ms);
  cfg_.ball.shoot_delay_ms = c.get_double("ballistics.delays_ms.shoot", cfg_.ball.shoot_delay_ms);
  // 摩擦轮 → 弹速的换算常数
  cfg_.ball.friction_wheel_radius_m =
      c.get_double("ballistics.friction_wheel_radius_m", cfg_.ball.friction_wheel_radius_m);
  cfg_.ball.friction_slip_factor =
      c.get_double("ballistics.friction_slip_factor", cfg_.ball.friction_slip_factor);
  // 外参（extrinsics 段）
  cfg_.x_off = c.get_double("extrinsics.x_off", cfg_.x_off);
  cfg_.y_off = c.get_double("extrinsics.y_off", cfg_.y_off);
  cfg_.z_off = c.get_double("extrinsics.z_off", cfg_.z_off);
  cfg_.pitch_off_deg = c.get_double("extrinsics.pitch_off_deg", cfg_.pitch_off_deg);
  cfg_.yaw_off_deg = c.get_double("extrinsics.yaw_off_deg", cfg_.yaw_off_deg);
  cfg_.solve_delay_ms = c.get_double("ballistics.delays_ms.solve", cfg_.solve_delay_ms);
  // 相机自运动补偿（chassis 段）：开关 + 兜底速度
  cfg_.self_motion_enable = c.get_bool("chassis.self_motion_compensation", cfg_.self_motion_enable);
  cfg_.cam_vel_x = c.get_double("chassis.vel_x", cfg_.cam_vel_x);
  cfg_.cam_vel_y = c.get_double("chassis.vel_y", cfg_.cam_vel_y);
  cfg_.cam_vel_z = c.get_double("chassis.vel_z", cfg_.cam_vel_z);
  std::printf("[solver] 弹道：v0=%.1f m/s, k1=%.2e /m, 延迟 v=%.0f c=%.0f s=%.0f solve=%.0f ms\n",
              cfg_.ball.v0, cfg_.ball.k1, cfg_.ball.vision_delay_ms, cfg_.ball.comm_delay_ms,
              cfg_.ball.shoot_delay_ms, cfg_.solve_delay_ms);
  std::printf("[solver] 自运动补偿：%s（兜底速度 %.2f, %.2f, %.2f m/s）\n",
              cfg_.self_motion_enable ? "开" : "关",
              cfg_.cam_vel_x, cfg_.cam_vel_y, cfg_.cam_vel_z);
  return true;
}

AimSolution AngleSolver::solve(const float cam_pos[3]) const {
  AimSolution out;
  // 相机系 → 枪口系：减去相机到枪口的平移
  const double gx = cam_pos[0] - cfg_.x_off;
  const double gy = cam_pos[1] - cfg_.y_off;
  const double gz = cam_pos[2] - cfg_.z_off;

  const double d = std::hypot(gx, gz);      // 水平距离
  if (d < 0.15) return out;                  // 太近，角度没有意义
  const double dh = -gy;                     // 高度差（y 朝下，取负）

  double flight = 0.0;
  const double pitch = solve_pitch(d, dh, cfg_.ball, &flight);
  if (!(pitch > -1.0 && pitch < 1.0)) return out;

  out.ok = true;
  out.yaw_rad = std::atan2(gx, gz) + cfg_.yaw_off_deg * kDeg;
  out.pitch_rad = pitch + cfg_.pitch_off_deg * kDeg;
  out.dist = d;
  out.flight_time_s = flight;
  out.hit_time_ms = hit_time_ms(cfg_.ball, flight) + cfg_.solve_delay_ms;
  return out;
}

}  // namespace rm
