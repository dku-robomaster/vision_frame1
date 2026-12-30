// selector_test.cpp —— P5 验收 ②：切板时机正确性
//
// 造一辆 4 块板、90° 间隔、120°/s 自旋的车（平移 0.8 m/s），
// 每帧把「可见」的板（正对度 < 60°）投影成 4 个角点，合成 Detection，
// 然后走完整的 Aimer::step —— 也就是 **PnP + EKF + 选板 + 切换**全链路。
//
// 当前 Aimer 策略（多目标 PnP 后选离相机最近的一块，无正对度滞回）下的判据：
//   ① 观测帧里锁定的必须是几何距离最近的可见板（≥ 95%）
//   ② 可见检测必须全部通过 target_filter（armor 规则）并 PnP 成功（观测数一致，无漏检）
//   ③ 全程不允许「来回抖」（相邻换板间隔过短）
//   ④ 观测帧里锁定板的平均正对度 < 45°、最差 < 70°（仅真实观测帧，外推帧不计）
// 注：旧版“按正对度选板 + 滞回”的 45° 切板节拍已不适用。横向速度取 0.15 m/s，
// 让 150 步全程留在畸变多项式稳定的视场范围内（旧 0.8 m/s 在 5 s 后把投影点送到
// x/z≈2.7，广角畸变把像素坐标放大到 10^6 量级，属于测试场景失真）。
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include <opencv2/calib3d.hpp>
#include <opencv2/core.hpp>

#include "aimer.hpp"
#include "predictor.hpp"
#include "types.h"

namespace {
constexpr float kPi = 3.14159265358979f;
constexpr float kDeg = kPi / 180.f;

// 板在世界里的位姿：车心 p、第 k 块板、板半径 r、朝向 phi
void plate_pose(const float p[3], float phi, float r, cv::Mat* R, cv::Mat* t) {
  const float c = std::cos(phi), s = std::sin(phi);
  cv::Matx33d Ry(c, 0, s, 0, 1, 0, -s, 0, c);      // [0,0,1] → (sinφ,0,cosφ) = 板法线
  *R = cv::Mat(Ry);
  *t = (cv::Mat_<double>(3, 1) << p[0] + r * s, p[1], p[2] + r * c);
}

}  // namespace

int main(int argc, char** argv) {
  const int steps = argc > 1 ? std::atoi(argv[1]) : 120;
  const float dt = 1.f / 30.f;
  const float r = 0.15f;
  const float omega = 120.f * kDeg;          // rad/s
  const float vx = 0.15f, vz = -0.3f;

  rm::AimerConfig cfg;
  cfg.pred.plate_radius = r;
  cfg.ours = rm::TeamColor::kRed;            // 敌方 = 蓝 = B1..B4
  rm::Aimer aimer(cfg);

  const cv::Mat K = (cv::Mat_<double>(3, 3) << cfg.fx, 0, cfg.cx, 0, cfg.fy, cfg.cy, 0, 0, 1);
  const cv::Mat D = (cv::Mat_<double>(1, 5) << cfg.k1, cfg.k2, cfg.p1, cfg.p2, cfg.k3);
  const double w = cfg.armor_half_w, h = cfg.armor_half_h;
  const cv::Point3d obj[4] = {{-w, h, 0}, {-w, -h, 0}, {w, -h, 0}, {w, h, 0}};
  const cv::Mat obj_pts(4, 1, CV_64FC3, const_cast<cv::Point3d*>(obj));

  float p[3] = {0.10f, -0.02f, 3.0f};
  float phi0 = 0.2f;

  std::srand(20261031);
  std::vector<int> switch_at;
  int last_locked = -1;
  int obs_frames = 0, hold_frames = 0;
  int near_hit = 0, near_total = 0;
  int visible_total = 0, obs_mismatch = 0;
  double sum_face = 0.0;
  float max_face = 0.f;
  int face_n = 0;

  for (int k = 0; k < steps; ++k) {
    const uint64_t ts = 1000 + static_cast<uint64_t>(k * dt * 1000.f);
    const float phi_base = phi0 + omega * k * dt;

    // ---- 造观测：只给「正对度 < 60°」的板（真实检测器也只看得见这几块）----
    std::vector<rm::Detection> dets;
    float nearest_dist = 1e9f;   // 最近目标真值：板心到相机中心的欧氏距离（与 PnP ||tvec|| 同义）
    int nearest_cls = -1;
    for (int b = 0; b < 4; ++b) {
      const float phi = phi_base + b * (kPi / 2.f);
      cv::Mat R, t;
      plate_pose(p, phi, r, &R, &t);
      // 正对度：板法线与「板→相机」的夹角
      const double len = cv::norm(t);
      cv::Mat nrm = R * (cv::Mat_<double>(3, 1) << 0.0, 0.0, 1.0);
      const double dot = -(nrm.at<double>(0) * t.at<double>(0) +
                           nrm.at<double>(1) * t.at<double>(1) +
                           nrm.at<double>(2) * t.at<double>(2)) / len;
      const double face = std::acos(std::max(-1.0, std::min(1.0, std::fabs(dot))));
      // 只生成正面朝向相机（dot > 0）的板：target_filter 的 armor 规则要求正面朝向，
      // 真实 detector 也只看得见发光面；背面投影不喂给 Aimer，避免把正常过滤当误杀。
      if (dot > 0.0 && face < 60.0 * kDeg) {
        std::vector<cv::Point2d> proj;
        cv::projectPoints(obj_pts, R, t, K, D, proj);
        rm::Detection d;
        for (int i = 0; i < 4; ++i) {
          d.pts[i].x = static_cast<float>(proj[i].x);
          d.pts[i].y = static_cast<float>(proj[i].y);
        }
        d.class_id = b;             // B1..B4
        d.conf = 0.9f;
        dets.push_back(d);
        const float dist = static_cast<float>(cv::norm(t));
        if (dist < nearest_dist) { nearest_dist = dist; nearest_cls = b; }
      }
    }
    const int n_dets = static_cast<int>(dets.size());

    // ---- 诊断：PnP 恢复出的方位角 vs 真值（只打前 12 帧）----
    if (k < 12) {
      for (const auto& d : dets) {
        rm::MeasArmor m;
        if (!rm::solve_armor_pnp(d, cfg, &m)) continue;
        const float truth_phi = phi_base + d.class_id * (kPi / 2.f);
        std::printf("    帧%2d 板%d 真值方位 %+7.1f°  PnP %+7.1f°  偏差 %+6.1f°  正对 %5.1f°\n",
                    k, d.class_id + 1,
                    truth_phi / kDeg,
                    m.obs.yaw_rad / kDeg,
                    std::remainder(m.obs.yaw_rad - truth_phi, 2.f * kPi) / kDeg,
                    m.face_rad / kDeg);
      }
    }

    // 和主循环一致：每帧传当前帧尺寸（target_filter.max_area_frac 用）
    aimer.set_frame_size(1440, 1080);
    auto dec = aimer.step(dets, ts);
    if (dec.valid && dec.hold_frames == 0) {
      ++obs_frames;
      visible_total += n_dets;
      if (dec.n_obs != n_dets) ++obs_mismatch;   // 过滤误杀或 PnP 失败都会让观测数变少
      // 锁定的板此刻的真实正对度和几何距离（从几何直接算，不经过 PnP）
      float locked_face = -1.f;
      float locked_dist = -1.f;
      for (int b = 0; b < 4; ++b) {
        if (b != dec.class_id) continue;
        const float phi = phi_base + b * (kPi / 2.f);
        cv::Mat R, t;
        plate_pose(p, phi, r, &R, &t);
        const double len = cv::norm(t);
        locked_dist = static_cast<float>(len);
        cv::Mat nrm = R * (cv::Mat_<double>(3, 1) << 0.0, 0.0, 1.0);
        const double dot = -(nrm.at<double>(0) * t.at<double>(0) +
                             nrm.at<double>(1) * t.at<double>(1) +
                             nrm.at<double>(2) * t.at<double>(2)) / len;
        locked_face = static_cast<float>(std::acos(std::max(-1.0, std::min(1.0, std::fabs(dot))))) / kDeg;
      }
      if (locked_face >= 0) {
        sum_face += locked_face;
        if (locked_face > max_face) max_face = locked_face;
        ++face_n;
      }
      // 选择正确性：锁定的板应是本帧可见检测里几何距离最近的一块（容差 1 cm）
      const bool near_ok = nearest_cls >= 0 && locked_dist > 0.f &&
                           (dec.class_id == nearest_cls ||
                            std::fabs(locked_dist - nearest_dist) < 0.01f);
      if (nearest_cls >= 0) {
        ++near_total;
        if (near_ok) ++near_hit;
      }
      if (dec.class_id != last_locked) {
        switch_at.push_back(k);
        last_locked = dec.class_id;
      }
      if (k % 15 == 0) {
        std::printf("  帧%3d  锁定 %-3s  最近%s  正对 %5.1f°  转速 %+6.1f°/s  观测数 %d/%d\n",
                    k, dec.name, (near_ok ? "✓" : " "), locked_face, dec.omega_deg,
                    dec.n_obs, n_dets);
      }
    } else if (dec.valid) {
      ++hold_frames;
    }

    p[0] += vx * dt;
    p[2] += vz * dt;
  }

  // ---- 统计 ----
  std::printf("\n===== 选板统计 =====\n");
  std::printf("  观测帧 %d，外推帧 %d，切板/锁定 %zu 次\n", obs_frames, hold_frames, switch_at.size());
  for (size_t i = 0; i < switch_at.size(); ++i)
    std::printf("    第 %zu 次切板/锁定在帧 %d\n", i + 1, switch_at[i]);
  // 当前策略：全部敌方检测做 PnP 后选离相机最近的一块（不看正对度、无滞回）。
  // 旧版“按正对度选板 + 滞回”的 45° 切板节拍判据已不适用；这里改为核对
  // 每帧锁定 == 几何最近板、可见检测全部过过滤并 PnP、以及不来回抖。
  const double expect = (kPi / 4.f) / omega;
  // 来回抖：相邻换板间隔过短（< 理论 45°/ω 的 30%）算抖动
  int jitter = 0;
  for (size_t i = 1; i < switch_at.size(); ++i)
    if ((switch_at[i] - switch_at[i - 1]) * dt < expect * 0.3) ++jitter;

  const double near_rate = near_total > 0 ? 100.0 * near_hit / near_total : 0.0;
  const double mean_face = face_n > 0 ? sum_face / face_n : 999.0;
  std::printf("  最近目标命中率 %.1f%%（%d/%d，判据 ≥95%%）%s\n",
              near_rate, near_hit, near_total, near_rate >= 95.0 ? " ✓" : " ✗");
  std::printf("  可见检测进入观测 %d 个，观测数不一致 %d 帧（判据 0）%s\n",
              visible_total, obs_mismatch, obs_mismatch == 0 ? " ✓" : " ✗");
  std::printf("  锁定板的平均正对度 %.1f°（判据 <45°）%s\n",
              mean_face, mean_face < 45 ? " ✓" : " ✗");
  std::printf("  锁定板的最差正对度 %.1f°（判据 <70°）%s\n",
              max_face, max_face < 70 ? " ✓" : " ✗");
  std::printf("  抖动次数 %d（判据 0）%s\n", jitter, jitter == 0 ? " ✓" : " ✗");

  const bool pass = obs_frames >= steps - 2 && hold_frames == 0 && obs_mismatch == 0 &&
                    near_rate >= 95.0 && jitter == 0 && mean_face < 45.0 &&
                    max_face < 70.f && switch_at.size() >= 3;
  std::printf("\n  → %s\n", pass ? "通过" : "不通过");
  return pass ? 0 : 1;
}
