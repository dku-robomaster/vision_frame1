// assist.cpp —— P8 辅助瞄准标记的实现
#include "assist.hpp"

#include <cmath>
#include <cstdio>
#include <opencv2/calib3d.hpp>
#include <opencv2/core.hpp>
#include <vector>

namespace rm {

void dir_world(double yaw, double pitch, double out[3]) {
  const double cp = std::cos(pitch);
  out[0] = std::sin(yaw) * cp;
  out[1] = std::cos(yaw) * cp;
  out[2] = std::sin(pitch);
}

void gravity_in_camera(double yaw, double pitch, double g, double out[3]) {
  // R_cw 的行 = 相机三轴在世界系里的方向；
  // 世界 Z 轴在相机系里 = (0, cosθ, -sinθ)，取负号得到重力方向
  const double s = std::sin(pitch), c = std::cos(pitch);
  (void)yaw;   // 重力只跟俯仰有关，偏航不影响
  out[0] = 0.0;
  out[1] = g * c;
  out[2] = -g * s;
}

void world_to_cam(double yaw_c, double pitch_c, const double dir_w[3], double out[3]) {
  const double sy = std::sin(yaw_c), cy = std::cos(yaw_c);
  const double sp = std::sin(pitch_c), cp = std::cos(pitch_c);
  const double r[3] = {cy, -sy, 0.0};             // 相机 x 轴（右）在世界系
  const double d[3] = {sy * sp, cy * sp, -cp};    // 相机 y 轴（下）在世界系
  const double f[3] = {sy * cp, cy * cp, sp};     // 相机 z 轴（光轴）在世界系
  // out = R_cwᵀ · dir_w：把世界方向分别投影到相机三轴上。
  // 注意是转置！R_cw 的**列**才是相机三轴的世界表示，
  // 所以 out[0] = r·dir_w（不是 dir_w[0]·r[0] + dir_w[1]·d[0] + …）。
  out[0] = r[0] * dir_w[0] + r[1] * dir_w[1] + r[2] * dir_w[2];
  out[1] = d[0] * dir_w[0] + d[1] * dir_w[1] + d[2] * dir_w[2];
  out[2] = f[0] * dir_w[0] + f[1] * dir_w[1] + f[2] * dir_w[2];
}

bool simulate_to_plane(const double dir_cam[3], const double g_cam[3], double z_plane,
                       const BallisticsConfig& cfg, double out_p[3],
                       double* out_flight_s) {
  if (z_plane <= 0.05) return false;
  double p[3] = {0, 0, 0};
  double v[3] = {cfg.v0 * dir_cam[0], cfg.v0 * dir_cam[1], cfg.v0 * dir_cam[2]};
  if (v[2] <= 1e-6) return false;   // 不朝前，飞不到目标平面

  const double dt = 2e-4;
  const int kMaxSteps = 20000;      // 4 s，15 m/s 够飞 60 m
  auto acc = [&](const double vv[3], double a[3]) {
    const double sp = std::sqrt(vv[0] * vv[0] + vv[1] * vv[1] + vv[2] * vv[2]);
    for (int i = 0; i < 3; ++i) a[i] = -cfg.k1 * sp * vv[i] + g_cam[i];
  };

  for (int step = 0; step < kMaxSteps; ++step) {
    double prev_p[3] = {p[0], p[1], p[2]};
    double k1v[3], k2v[3], k3v[3], k4v[3], k1p[3], k2p[3], k3p[3], k4p[3], tmp[3];
    acc(v, k1v);
    for (int i = 0; i < 3; ++i) { k1p[i] = v[i]; tmp[i] = v[i] + 0.5 * dt * k1v[i]; }
    acc(tmp, k2v);
    for (int i = 0; i < 3; ++i) { k2p[i] = tmp[i]; tmp[i] = v[i] + 0.5 * dt * k2v[i]; }
    acc(tmp, k3v);
    for (int i = 0; i < 3; ++i) { k3p[i] = tmp[i]; tmp[i] = v[i] + dt * k3v[i]; }
    acc(tmp, k4v);
    for (int i = 0; i < 3; ++i) { k4p[i] = tmp[i]; }
    for (int i = 0; i < 3; ++i) {
      p[i] += dt / 6.0 * (k1p[i] + 2.0 * k2p[i] + 2.0 * k3p[i] + k4p[i]);
      v[i] += dt / 6.0 * (k1v[i] + 2.0 * k2v[i] + 2.0 * k3v[i] + k4v[i]);
    }
    // 与目标深度平面的交点：线性插值（dt 很小，误差可忽略）
    if (prev_p[2] < z_plane && p[2] >= z_plane) {
      const double f = (z_plane - prev_p[2]) / (p[2] - prev_p[2]);
      for (int i = 0; i < 3; ++i) out_p[i] = prev_p[i] + f * (p[i] - prev_p[i]);
      if (out_flight_s) *out_flight_s = (step + 1) * dt;
      return true;
    }
    if (p[2] < -5.0) return false;   // 掉到地下了还够不着
  }
  return false;
}

AssistMarks compute_marks(double cur_yaw, double cur_pitch, double sol_yaw,
                           double sol_pitch, const double tgt_cam[3],
                           const BallisticsConfig& cfg) {
  AssistMarks m;
  if (tgt_cam[2] <= 0.05) return m;

  double g_cam[3];
  gravity_in_camera(cur_yaw, cur_pitch, cfg.gravity, g_cam);

  // ---- 红十字：当前炮口方向（枪口与相机同轴 → 相机光轴）----
  const double barrel[3] = {0.0, 0.0, 1.0};
  double p_cross[3];
  double t_cross = 0.0;
  if (simulate_to_plane(barrel, g_cam, tgt_cam[2], cfg, p_cross, &t_cross)) {
    m.has_cross = true;
    for (int i = 0; i < 3; ++i) m.cross_p[i] = p_cross[i];
    m.drop_m = p_cross[1];       // 相机系 y 向下，正值 = 低于光轴
    m.flight_s = t_cross;
  }

  // ---- 绿环：建议发射方向 ----
  double dir_w[3], dir_c[3];
  dir_world(sol_yaw, sol_pitch, dir_w);
  world_to_cam(cur_yaw, cur_pitch, dir_w, dir_c);
  double p_ring[3];
  if (simulate_to_plane(dir_c, g_cam, tgt_cam[2], cfg, p_ring, nullptr)) {
    m.has_ring = true;
    for (int i = 0; i < 3; ++i) m.ring_p[i] = p_ring[i];
  }

  m.valid = m.has_cross || m.has_ring;
  return m;
}

bool will_hit_now(double cur_yaw, double cur_pitch, double sol_yaw, double sol_pitch,
                  const double tgt_cam[3], const BallisticsConfig& cfg,
                  double half_w, double half_h) {
  if (half_w <= 0.0 || half_h <= 0.0) return false;
  const AssistMarks m = compute_marks(cur_yaw, cur_pitch, sol_yaw, sol_pitch, tgt_cam, cfg);
  if (!m.has_cross) return false;
  const double dx = m.cross_p[0] - tgt_cam[0];
  const double dy = m.cross_p[1] - tgt_cam[1];
  return std::fabs(dx) <= half_w && std::fabs(dy) <= half_h;
}

bool project_to_pixel(double fx, double fy, double cx, double cy, const double d[5],
                      const double pc[3], double* px, double* py) {
  double p1[3] = {pc[0], pc[1], pc[2]};
  const cv::Mat objpt(1, 3, CV_64F, p1);
  const cv::Mat rvec = (cv::Mat_<double>(3, 1) << 0.0, 0.0, 0.0);
  const cv::Mat tvec = (cv::Mat_<double>(3, 1) << 0.0, 0.0, 0.0);
  const cv::Mat K = (cv::Mat_<double>(3, 3) << fx, 0.0, cx,
                                          0.0, fy, cy,
                                          0.0, 0.0, 1.0);
  const cv::Mat D = (cv::Mat_<double>(1, 5) << d[0], d[1], d[2], d[3], d[4]);
  std::vector<cv::Point2d> proj;
  cv::projectPoints(objpt, rvec, tvec, K, D, proj);
  if (proj.empty()) return false;
  *px = proj[0].x;
  *py = proj[0].y;
  return true;
}

}  // namespace rm
