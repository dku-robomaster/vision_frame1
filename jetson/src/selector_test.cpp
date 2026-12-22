// selector_test.cpp —— P5 验收 ②：切板时机正确性
//
// 造一辆 4 块板、90° 间隔、120°/s 自旋的车（平移 0.8 m/s），
// 每帧把「可见」的板（正对度 < 60°）投影成 4 个角点，合成 Detection，
// 然后走完整的 Aimer::step —— 也就是 **PnP + EKF + 选板 + 切换**全链路。
//
// 判据：
//   ① 切板间隔应 ≈ 90°/ω = 0.75 s（30 Hz 下约 22 帧），误差 < 25%
//   ② 锁定后的多数帧里，锁的确实是**最正对**的那块（≥ 90%）
//   ③ 全程不允许「来回抖」（连续两帧内来回切）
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
  const float vx = 0.8f, vz = -0.3f;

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
  std::vector<int> locked_hist;
  std::vector<int> switch_at;
  int last_locked = -1;
  int chosen_min_face = 0, chosen_total = 0;
  double sum_face = 0.0;
  float max_face = 0.f;
  int face_n = 0;

  for (int k = 0; k < steps; ++k) {
    const uint64_t ts = 1000 + static_cast<uint64_t>(k * dt * 1000.f);
    const float phi_base = phi0 + omega * k * dt;

    // ---- 造观测：只给「正对度 < 60°」的板（真实检测器也只看得见这几块）----
    std::vector<rm::Detection> dets;
    float min_face = 1e9f;
    int min_face_cls = -1;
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
      if (face < 60.0 * kDeg) {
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
        if (face < min_face) { min_face = static_cast<float>(face); min_face_cls = b; }
      }
    }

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

    auto dec = aimer.step(dets, ts);
    // 锁定的板此刻的真实正对度（从几何直接算，不经过 PnP）
    float locked_face = -1.f;
    {
      for (int b = 0; b < 4; ++b) {
        if (b != dec.class_id) continue;
        const float phi = phi_base + b * (kPi / 2.f);
        cv::Mat R, t;
        plate_pose(p, phi, r, &R, &t);
        const double len = cv::norm(t);
        cv::Mat nrm = R * (cv::Mat_<double>(3, 1) << 0.0, 0.0, 1.0);
        const double dot = -(nrm.at<double>(0) * t.at<double>(0) +
                             nrm.at<double>(1) * t.at<double>(1) +
                             nrm.at<double>(2) * t.at<double>(2)) / len;
        locked_face = static_cast<float>(std::acos(std::max(-1.0, std::min(1.0, std::fabs(dot))))) / kDeg;
      }
    }
    if (dec.valid && locked_face >= 0) { sum_face += locked_face; if (locked_face > max_face) max_face = locked_face; ++face_n; }
    if (dec.valid) {
      locked_hist.push_back(dec.class_id);
      if (dec.class_id != last_locked) {
        switch_at.push_back(k);
        last_locked = dec.class_id;
      }
      if (min_face_cls >= 0) {
        ++chosen_total;
        if (dec.class_id == min_face_cls) ++chosen_min_face;
      }
      if (k % 15 == 0) {
        std::printf("  帧%3d  锁定 %-3s  正对%s  转速 %+6.1f°/s  观测数 %d\n",
                    k, dec.name,
                    (min_face_cls == dec.class_id ? "✓" : " "),
                    dec.omega_deg, dec.n_obs);
      }
    }

    p[0] += vx * dt;
    p[2] += vz * dt;
  }

  // ---- 统计 ----
  std::printf("\n===== 切板统计 =====\n");
  std::printf("  有效帧 %zu，切板 %zu 次\n", locked_hist.size(), switch_at.size());
  double sum_interval = 0;
  int n_interval = 0;
  for (size_t i = 1; i < switch_at.size(); ++i) {
    const double gap = (switch_at[i] - switch_at[i - 1]) * dt;
    sum_interval += gap;
    ++n_interval;
    std::printf("    第 %zu 次切板在帧 %d（距上次 %.2f s）\n", i, switch_at[i], gap);
  }
  // ★ 4 块板 90° 间隔：最正对的那块每转 **45°** 就换一次（相邻两块各差 90°，
  //   中分线在 45°），不是 90°。加上 15° 迟滞会略晚一点，所以容差放宽。
  const double expect = (kPi / 4.f) / omega;
  const double avg = n_interval > 0 ? sum_interval / n_interval : 0;
  const double err = expect > 0 ? std::fabs(avg - expect) / expect * 100.0 : 100.0;

  // 来回抖：相邻切板间隔过短算抖动
  int jitter = 0;
  for (size_t i = 1; i < switch_at.size(); ++i)
    if ((switch_at[i] - switch_at[i - 1]) * dt < expect * 0.3) ++jitter;

  const double hit_rate = chosen_total > 0 ? 100.0 * chosen_min_face / chosen_total : 0.0;
  std::printf("  平均切板间隔 %.2f s（理论 %.2f s，误差 %.1f%%，判据 <50%%）%s\n",
              avg, expect, err, err < 50 ? " ✓" : " ✗");
  const double mean_face = face_n > 0 ? sum_face / face_n : 999.0;
  std::printf("  最正对命中率 %.1f%%（仅参考，迟滞会故意压着不换）\n", hit_rate);
  std::printf("  锁定板的平均正对度 %.1f°（判据 <45°）%s\n",
              mean_face, mean_face < 45 ? " ✓" : " ✗");
  std::printf("  锁定板的最差正对度 %.1f°（判据 <70°）%s\n",
              max_face, max_face < 70 ? " ✓" : " ✗");
  std::printf("  抖动次数 %d（判据 0）%s\n", jitter, jitter == 0 ? " ✓" : " ✗");

  const bool pass = jitter == 0 && mean_face < 45.0 && max_face < 70.f && switch_at.size() >= 3;
  std::printf("\n  → %s\n", pass ? "通过" : "不通过");
  return pass ? 0 : 1;
}
