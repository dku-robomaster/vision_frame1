// assist_test.cpp —— P8 验收：辅助瞄准的两个标记
//
// 判据：
//   ① 红十字位置对不对：水平放置、相机水平时，弹丸在目标深度平面的下沉量
//      应该等于解析解 ½·g·t²（t = 距离/初速，含空气阻力的修正）
//   ② 绿环位置对不对：建议发射方向打出去，交点应该落在**目标位置**上
//   ③ 有抬枪需求时两个标记确实分开（不然这个功能等于没做）
//   ④ 俯仰不为 0 时重力在相机系里的方向对不对（抬头时重力要有 z 分量）
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/calib3d.hpp>

#include "assist.hpp"

namespace {
constexpr double kDeg = 180.0 / M_PI;
}

int main() {
  std::setbuf(stdout, nullptr);   // 崩了也要看到崩在哪一步
  rm::BallisticsConfig cfg;
  cfg.v0 = 15.0;
  cfg.k1 = 3.0e-4;
  cfg.gravity = 9.81;

  bool all_ok = true;

  // ---------- ① 水平相机、水平目标 ----------
  std::printf("== ① 水平放置：相机水平，弹丸在目标深度平面的下沉量 ==\n");
  {
    const double dist = 4.0;
    const double tgt[3] = {0.0, 0.0, dist};   // 目标在光轴上，4 m
    const auto m = rm::compute_marks(0.0, 0.0, 0.0, 0.0, tgt, cfg);
    // 解析：无阻力时 t = dist/v0，下沉 = ½gt²；有阻力时 t 略长
    const double t_ideal = dist / cfg.v0;
    const double drop_ideal = 0.5 * cfg.gravity * t_ideal * t_ideal;
    std::printf("  落点下沉 %.4f m   理想无阻力 %.4f m   飞行 %.4f s\n", m.drop_m,
                drop_ideal, m.flight_s);
    // 有阻力 → t 更长 → 下沉更大，所以实测值应当 ≥ 理想值
    const bool ok = m.has_cross && m.drop_m > drop_ideal * 0.98 &&
                    m.drop_m < drop_ideal * 1.20;
    std::printf("  → %s\n\n", ok ? "✓" : "✗");
    all_ok = all_ok && ok;
  }

  // ---------- ② 建议方向命中目标 ----------
  std::printf("== ② 绿环：建议发射方向在目标平面上的交点 ==\n");
  {
    // 目标在光轴上 4 m，但要打中它必须抬枪。
    // 这里用 P6 的逆解求一个能命中的俯仰角，再看 assist 的绿环是否落在目标上。
    const double dist = 4.0;
    const double tgt[3] = {0.0, 0.0, dist};
    const double pitch = rm::solve_pitch(dist, 0.0, cfg);
    std::printf("  逆解俯仰角 %.4f°（%.4f rad）\n", pitch * kDeg, pitch);
    const auto m = rm::compute_marks(0.0, 0.0, 0.0, pitch, tgt, cfg);
    const double ex = m.ring_p[0] - tgt[0], ey = m.ring_p[1] - tgt[1],
                 ez = m.ring_p[2] - tgt[2];
    const double err = std::sqrt(ex * ex + ey * ey + ez * ez);
    std::printf("  绿环 (%.4f, %.4f, %.4f)  目标 (%.4f, %.4f, %.4f)  偏差 %.4f m\n",
                m.ring_p[0], m.ring_p[1], m.ring_p[2], tgt[0], tgt[1], tgt[2], err);
    const bool ok = m.has_ring && err < 0.01;
    std::printf("  → %s\n\n", ok ? "✓" : "✗");
    all_ok = all_ok && ok;
  }

  // ---------- ③ 有抬枪需求时两个标记确实分开 ----------
  std::printf("== ③ 抬枪后：红十字与绿环应当分开 ==\n");
  {
    const double dist = 4.0;
    const double tgt[3] = {0.0, 0.0, dist};
    const double pitch = rm::solve_pitch(dist, 0.0, cfg);
    const auto m = rm::compute_marks(0.0, 0.0, 0.0, pitch, tgt, cfg);
    const double sep = std::sqrt((m.cross_p[0] - m.ring_p[0]) * (m.cross_p[0] - m.ring_p[0]) +
                                 (m.cross_p[1] - m.ring_p[1]) * (m.cross_p[1] - m.ring_p[1]));
    std::printf("  十字 (%.4f, %.4f, %.4f)\n  绿环 (%.4f, %.4f, %.4f)\n  间距 %.4f m\n",
                m.cross_p[0], m.cross_p[1], m.cross_p[2], m.ring_p[0], m.ring_p[1],
                m.ring_p[2], sep);
    const bool ok = sep > 0.05;
    std::printf("  → %s\n\n", ok ? "✓" : "✗");
    all_ok = all_ok && ok;
  }

  // ---------- ④ 相机抬头时重力在相机系里的方向 ----------
  std::printf("== ④ 相机抬头 20°：重力在相机系里的方向 ==\n");
  {
    double g_cam[3];
    rm::gravity_in_camera(0.0, 20.0 / kDeg, 9.81, g_cam);
    std::printf("  g_cam = (%.4f, %.4f, %.4f)\n", g_cam[0], g_cam[1], g_cam[2]);
    // 期望：(0, g·cosθ, -g·sinθ) = (0, 9.22, -3.35)
    const bool ok = std::fabs(g_cam[0]) < 1e-9 && std::fabs(g_cam[1] - 9.81 * std::cos(20.0 / kDeg)) < 1e-6 &&
                    std::fabs(g_cam[2] + 9.81 * std::sin(20.0 / kDeg)) < 1e-6;
    std::printf("  → %s\n\n", ok ? "✓" : "✗");
    all_ok = all_ok && ok;
  }

  // ---------- ⑤ 世界系方向 → 相机系方向的一致性 ----------
  std::printf("== ⑤ 方向变换自洽性 ==\n");
  {
    // 相机水平朝正前方（yaw=0）时，世界系正前方 = 相机系光轴
    double dw[3], dc[3];
    rm::dir_world(0.0, 0.0, dw);
    rm::world_to_cam(0.0, 0.0, dw, dc);
    // 相机 yaw=30° 时，世界正前方在相机系里的 x 分量应为负（偏左）
    rm::world_to_cam(30.0 / kDeg, 0.0, dw, dc);
    std::printf("  相机 yaw=30° 时，世界前方在相机系 = (%.4f, %.4f, %.4f)\n", dc[0], dc[1],
                dc[2]);
    const bool ok = std::fabs(dc[0] - (-std::sin(30.0 / kDeg))) < 1e-9 &&
                    std::fabs(dc[1]) < 1e-9 && std::fabs(dc[2] - std::cos(30.0 / kDeg)) < 1e-9;
    std::printf("  → %s\n\n", ok ? "✓" : "✗");
    all_ok = all_ok && ok;
  }

  // ---------- ⑥ 投影路径：画到画面上对不对 ----------
  std::printf("== ⑥ 投影回画面（用真实内参）==\n");
  {
    // 真实相机内参（1440x1080 标定结果）
    const cv::Mat K = (cv::Mat_<double>(3, 3) << 2518.2860, 0.0, 429.7546,
                                                 0.0, 2333.8585, 831.3437,
                                                 0.0, 0.0,      1.0);
    const cv::Mat D = (cv::Mat_<double>(1, 5) << 0.11806, -0.54834, 0.05290,
                                               -0.05489, 1.23564);
    const cv::Mat rvec = (cv::Mat_<double>(3, 1) << 0.0, 0.0, 0.0);
    const cv::Mat tvec = (cv::Mat_<double>(3, 1) << 0.0, 0.0, 0.0);

    // ---- 先探测：projectPoints 到底吃哪种参数形态 ----
    // 组合：物点 1×3/CV_64F 或 1×1/CV_64FC3；输出 vector<Point2f> 或 vector<Point2d>
    // 直接照搬 aimer.cpp 的形态（CV_64FC3 + Point2d）最保险，
    // 但不同 OpenCV 版本的 checkVector/convertTo 行为不一样，先试出来。
    int obj_kind = -1, out_kind = -1;
    for (int ok = 0; ok < 2 && obj_kind < 0; ++ok) {
      for (int oo = 0; oo < 2 && obj_kind < 0; ++oo) {
        try {
          double p1[3] = {0.10, 0.20, 3.0};
          cv::Point3d p3(0.10, 0.20, 3.0);
          cv::Mat obj = (ok == 0) ? cv::Mat(1, 3, CV_64F, p1)
                                  : cv::Mat(1, 1, CV_64FC3, &p3);
          std::vector<cv::Point2f> of;
          std::vector<cv::Point2d> od;
          double x = 0, y = 0;
          if (oo == 0) { cv::projectPoints(obj, rvec, tvec, K, D, of); x = of[0].x; y = of[0].y; }
          else          { cv::projectPoints(obj, rvec, tvec, K, D, od); x = od[0].x; y = od[0].y; }
          std::printf("  形态[物点%s × 输出%s] 可用 → 像素 (%.1f, %.1f)\n",
                      ok == 0 ? "1x3CV64F" : "1x1CV64FC3", oo == 0 ? "Point2f" : "Point2d", x, y);
          obj_kind = ok; out_kind = oo;
        } catch (const cv::Exception& e) {
          std::printf("  形态[物点%s × 输出%s] 被拒：%s\n",
                      ok == 0 ? "1x3CV64F" : "1x1CV64FC3", oo == 0 ? "Point2f" : "Point2d",
                      e.what());
        }
      }
    }
    if (obj_kind < 0) {
      std::printf("  → ✗ projectPoints 所有形态都被拒\n\n");
      all_ok = false;
    } else {
      auto proj = [&](const double pc[3]) -> cv::Point2d {
        double p1[3] = {pc[0], pc[1], pc[2]};
        cv::Point3d p3(pc[0], pc[1], pc[2]);
        cv::Mat obj = (obj_kind == 0) ? cv::Mat(1, 3, CV_64F, p1)
                                      : cv::Mat(1, 1, CV_64FC3, &p3);
        std::vector<cv::Point2f> of;
        std::vector<cv::Point2d> od;
        if (out_kind == 0) {
          cv::projectPoints(obj, rvec, tvec, K, D, of);
          return cv::Point2d(of[0].x, of[0].y);
        }
        cv::projectPoints(obj, rvec, tvec, K, D, od);
        return od[0];
      };
      // 场景：云台当前水平（枪口与相机同轴），目标在 3 m 外、需要抬枪才能打中。
      const double dist = 3.0;
      const double pitch_sol = rm::solve_pitch(dist, 0.0, cfg);  // P6 逆解出的建议俯仰
      // 目标在**当前（水平）相机系**里的位置：与枪口同高、正前方 3 m
      const double tgt[3] = {0.0, 0.0, dist};
      std::printf("  建议俯仰 %.4f°，目标（相机系）= (%.4f, %.4f, %.4f)\n",
                  pitch_sol * kDeg, tgt[0], tgt[1], tgt[2]);
      // 当前姿态 = 水平；建议姿态 = 抬枪 pitch_sol
      const auto m = rm::compute_marks(0.0, 0.0, 0.0, pitch_sol, tgt, cfg);
      const cv::Point2d p_tgt = proj(tgt);
      const cv::Point2d p_ring = proj(m.ring_p);
      const cv::Point2d p_cross = proj(m.cross_p);
      std::printf("  目标像素 (%.1f, %.1f)\n  绿环像素 (%.1f, %.1f)  差 %.2f px\n"
                  "  十字像素 (%.1f, %.1f)  比目标低 %.1f px\n",
                  p_tgt.x, p_tgt.y, p_ring.x, p_ring.y,
                  std::hypot(p_ring.x - p_tgt.x, p_ring.y - p_tgt.y), p_cross.x, p_cross.y,
                  p_cross.y - p_tgt.y);
      const bool ok = m.has_ring && m.has_cross &&
                      std::hypot(p_ring.x - p_tgt.x, p_ring.y - p_tgt.y) < 2.0 &&
                      p_cross.y > p_tgt.y + 50.0 &&   // 落点必须在目标下方明显一截
                      p_cross.x > 0 && p_cross.y > 0 && p_cross.x < 1440 && p_cross.y < 1080;
      std::printf("  → %s\n\n", ok ? "✓" : "✗");
      all_ok = all_ok && ok;
    }
  }

  // ---------- ⑦ will_hit_now：当前开火会不会命中 ----------
  std::printf("== ⑦ will_hit_now：按当前云台角发射的落点是否落在目标上 ==\n");
  {
    const double dist = 4.0;
    const double pitch_sol = rm::solve_pitch(dist, 0.0, cfg);
    const double tgt_level[3] = {0.0, 0.0, dist};
    // 当前云台水平：弹丸落点在目标下方，判定不命中
    const bool hit_level = rm::will_hit_now(0.0, 0.0, 0.0, pitch_sol, tgt_level, cfg, 0.066, 0.027);
    // 当前已抬到建议俯仰：目标在相机系里正好位于光轴弹道的落点上 → 命中
    const auto m = rm::compute_marks(0.0, pitch_sol, 0.0, pitch_sol, tgt_level, cfg);
    const double tgt_aimed[3] = {0.0, m.cross_p[1], dist};
    const bool hit_aimed = rm::will_hit_now(0.0, pitch_sol, 0.0, pitch_sol, tgt_aimed, cfg, 0.066, 0.027);
    // 目标偏离落点 5 cm（> 装甲板半高 2.7 cm）→ 不命中
    const double tgt_off[3] = {0.0, m.cross_p[1] + 0.05, dist};
    const bool hit_off = rm::will_hit_now(0.0, pitch_sol, 0.0, pitch_sol, tgt_off, cfg, 0.066, 0.027);
    std::printf("  水平姿态对水平目标: %s\n  抬头姿态对已瞄目标: %s\n  偏 5 cm: %s\n",
                hit_level ? "命中" : "不中", hit_aimed ? "命中" : "不中", hit_off ? "命中" : "不中");
    const bool ok = !hit_level && hit_aimed && !hit_off;
    std::printf("  → %s\n\n", ok ? "✓" : "✗");
    all_ok = all_ok && ok;
  }

  // ---------- ⑧ will_hit_now：枪口外参 + 出膛前云台转动补偿（shoot_delay） ----------
  std::printf("== ⑧ will_hit_now：枪口外参 + 出膛前云台转动补偿 ==\n");
  {
    const double dist = 4.0;
    const double tgt_z[3] = {0.0, 0.0, dist};
    const auto base = rm::compute_marks(0.0, 0.0, 0.0, 0.0, tgt_z, cfg);
    const double drop = base.cross_p[1];

    // (a) x_off=+0.09 m：目标放在带外参的红十字落点上；同轴枪口差 9 cm > half_w → 不中
    rm::MuzzleExtrinsics mx;
    mx.x = 0.09;
    const auto cmx = rm::compute_marks(0.0, 0.0, 0.0, 0.0, tgt_z, cfg, mx);
    const bool hit_mx_coax = rm::will_hit_now(0.0, 0.0, 0.0, 0.0, cmx.cross_p, cfg, 0.066, 0.027);
    const bool hit_mx = rm::will_hit_now(0.0, 0.0, 0.0, 0.0, cmx.cross_p, cfg, 0.066, 0.027, mx);
    // (b) yaw_off=+1°：4 m 处红十字右移 0.0698 m > half_w → 同轴不中、带外参命中
    rm::MuzzleExtrinsics my;
    my.yaw_deg = 1.0;
    const auto cmy = rm::compute_marks(0.0, 0.0, 0.0, 0.0, tgt_z, cfg, my);
    const bool hit_my_coax = rm::will_hit_now(0.0, 0.0, 0.0, 0.0, cmy.cross_p, cfg, 0.066, 0.027);
    const bool hit_my = rm::will_hit_now(0.0, 0.0, 0.0, 0.0, cmy.cross_p, cfg, 0.066, 0.027, my);

    // (c) 出膛前右转 yaw_rate=+20°/s × 15 ms：红十字右移 4·tan(0.3°)≈0.0209 m。
    //     目标 x=+0.070：不补不中（0.070>0.066），补后 dx≈0.049 命中
    rm::GimbalLead lyaw;
    lyaw.yaw_rate_rad_s = 20.0 * 3.14159265358979323846 / 180.0;
    lyaw.delay_s = cfg.shoot_delay_ms * 0.001;
    const double tgt_right[3] = {0.070, drop, dist};
    const bool yaw_no = rm::will_hit_now(0.0, 0.0, 0.0, 0.0, tgt_right, cfg, 0.066, 0.027);
    const bool yaw_yes = rm::will_hit_now(0.0, 0.0, 0.0, 0.0, tgt_right, cfg, 0.066, 0.027,
                                          rm::MuzzleExtrinsics{}, lyaw);
    // (d) 抬头 pitch_rate=+10°/s × 15 ms：红十字上移 4·tan(0.15°)≈0.0105 m。
    //     目标高 0.035 m（>half_h 0.027）：不补不中，补后剩 0.0245 命中
    rm::GimbalLead lup;
    lup.pitch_rate_rad_s = 10.0 * 3.14159265358979323846 / 180.0;
    lup.delay_s = cfg.shoot_delay_ms * 0.001;
    const double tgt_above[3] = {0.0, drop - 0.035, dist};
    const bool pitch_no = rm::will_hit_now(0.0, 0.0, 0.0, 0.0, tgt_above, cfg, 0.066, 0.027);
    const bool pitch_yes = rm::will_hit_now(0.0, 0.0, 0.0, 0.0, tgt_above, cfg, 0.066, 0.027,
                                            rm::MuzzleExtrinsics{}, lup);
    std::printf("  x_off=0.09: 同轴 %s / 带外参 %s\n  yaw_off=1°: 同轴 %s / 带外参 %s\n"
                "  右转 20°/s×15ms 目标 x=0.070: 无补偿 %s / 补偿 %s\n"
                "  抬头 10°/s×15ms 目标高 0.035m: 无补偿 %s / 补偿 %s\n",
                hit_mx_coax ? "命中" : "不中", hit_mx ? "命中" : "不中",
                hit_my_coax ? "命中" : "不中", hit_my ? "命中" : "不中",
                yaw_no ? "命中" : "不中", yaw_yes ? "命中" : "不中",
                pitch_no ? "命中" : "不中", pitch_yes ? "命中" : "不中");
    const bool ok = !hit_mx_coax && hit_mx && !hit_my_coax && hit_my &&
                    !yaw_no && yaw_yes && !pitch_no && pitch_yes;
    std::printf("  → %s\n\n", ok ? "✓" : "✗");
    all_ok = all_ok && ok;
  }

  std::printf("%s\n", all_ok ? "八项判据全部通过" : "有判据没过");
  return all_ok ? 0 : 1;
}
