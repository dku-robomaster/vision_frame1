// predictor_test.cpp —— P5 验收：离线合成目标序列（平移 + 自旋）下 EKF 收敛
//
// 造的靶：车心以 1.2 m/s 横 + 0.4 m/s 进 平移；绕竖直轴 120°/s 自旋；
// 板心半径 0.15 m；观测按 30 Hz 给，加噪声（位置 1 cm、朝向 1°）。
//
// 判据（与总览文档 P5 的验收项对应）：
//   ① 收敛后车心位置误差 < 5 cm
//   ② 速度误差 < 0.2 m/s
//   ③ 角速度误差 < 15°/s
//   ④ **外推 50 ms 的板心位置误差 < 3 cm**（这才是"打提前量"真正在乎的量）
#include <cmath>
#include <cstdio>
#include <cstdlib>

#include "predictor.hpp"

namespace {
constexpr float kPi = 3.14159265358979f;
constexpr float kDeg = kPi / 180.f;

struct Truth {
  float p[3];
  float v[3];
  float omega;      // rad/s
  float phi;        // rad
};

Truth advance(const Truth& s, float dt) {
  Truth t = s;
  for (int i = 0; i < 3; ++i) t.p[i] = s.p[i] + s.v[i] * dt;
  t.phi = s.phi + s.omega * dt;
  while (t.phi > kPi) t.phi -= 2 * kPi;
  return t;
}

float armor_pos(const Truth& s, float r, float out[3]) {
  out[0] = s.p[0] + r * std::sin(s.phi);
  out[1] = s.p[1];
  out[2] = s.p[2] + r * std::cos(s.phi);
  return 0.f;
}

// 极简高斯噪声（Box-Muller）
float gauss() {
  static bool has = false;
  static float z1 = 0.f;
  if (has) { has = false; return z1; }
  const float u1 = (std::rand() + 1.f) / (RAND_MAX + 2.f);
  const float u2 = (std::rand() + 1.f) / (RAND_MAX + 2.f);
  const float r = std::sqrt(-2.f * std::log(u1));
  z1 = r * std::sin(2.f * kPi * u2);
  has = true;
  return r * std::cos(2.f * kPi * u2);
}

}  // namespace

int main(int argc, char** argv) {
  const int steps = argc > 1 ? std::atoi(argv[1]) : 120;   // 120 帧 = 4 秒
  const float dt = 1.f / 30.f;
  const float r = 0.15f;

  rm::PredictorConfig cfg;
  cfg.plate_radius = r;
  rm::SpinningTargetEkf ekf(cfg);

  Truth s{};
  s.p[0] = 0.2f;  s.p[1] = -0.05f;  s.p[2] = 2.5f;
  s.v[0] = 1.2f;  s.v[1] = 0.f;     s.v[2] = -0.4f;
  s.omega = 120.f * kDeg;
  s.phi = 0.3f;

  std::srand(20261031);
  int n = 0;
  // 收敛后（去掉前 30 帧）统计
  double sum_pos = 0, sum_vel = 0, sum_w = 0, sum_pred = 0, max_pred = 0;
  int m = 0;

  for (int k = 0; k < steps; ++k) {
    const uint64_t ts = 1000 + static_cast<uint64_t>(k * dt * 1000.f);

    rm::ArmorObs obs;
    float ap[3];
    armor_pos(s, r, ap);
    obs.pos[0] = ap[0] + 0.01f * gauss();
    obs.pos[1] = ap[1] + 0.01f * gauss();
    obs.pos[2] = ap[2] + 0.01f * gauss();
    obs.yaw_rad = s.phi + 1.f * kDeg * gauss();
    obs.yaw_valid = 1.f;
    obs.ts_ms = ts;

    ekf.step(obs);

    if (k >= 30) {
      const float dp = std::sqrt(
          std::pow(ekf.center_pos(0) - s.p[0], 2) +
          std::pow(ekf.center_pos(1) - s.p[1], 2) +
          std::pow(ekf.center_pos(2) - s.p[2], 2));
      const float dv = std::sqrt(
          std::pow(ekf.center_vel(0) - s.v[0], 2) +
          std::pow(ekf.center_vel(1) - s.v[1], 2) +
          std::pow(ekf.center_vel(2) - s.v[2], 2));
      const float dw = std::fabs(ekf.phi_rate_deg_per_s() - s.omega / kDeg);

      // 外推 50 ms 的板心误差：真值往前走 50ms，滤波器也预测 50ms
      const Truth ft = advance(s, 0.05f);
      float pred_of_fe[3], ap_true[3];
      ekf.predict_armor_ms(50.f, 0.f, pred_of_fe);
      armor_pos(ft, r, ap_true);
      const float dpp = std::sqrt(
          std::pow(pred_of_fe[0] - ap_true[0], 2) +
          std::pow(pred_of_fe[1] - ap_true[1], 2) +
          std::pow(pred_of_fe[2] - ap_true[2], 2));

      sum_pos += dp; sum_vel += dv; sum_w += dw; sum_pred += dpp;
      if (dpp > max_pred) max_pred = dpp;
      ++m;

      if (k % 20 == 0) {
        std::printf("  帧%3d  车心误差 %.3f m  速度误差 %.3f m/s  角速度 %.1f°/s  外推50ms %.3f m\n",
                    k, dp, dv, ekf.phi_rate_deg_per_s(), dpp);
      }
    }
    s = advance(s, dt);
    ++n;
  }

  if (m == 0) { std::printf("样本不足\n"); return 1; }
  const double a_pos = sum_pos / m, a_vel = sum_vel / m, a_w = sum_w / m, a_pre = sum_pred / m;
  std::printf("\n===== 收敛后（%d 帧平均）=====\n", m);
  std::printf("  车心位置误差   %.3f m   （判据 < 0.05）%s\n", a_pos, a_pos < 0.05 ? " ✓" : " ✗");
  std::printf("  速度误差       %.3f m/s （判据 < 0.2） %s\n", a_vel, a_vel < 0.2 ? " ✓" : " ✗");
  std::printf("  角速度误差     %.1f °/s （判据 < 15）  %s\n", a_w, a_w < 15 ? " ✓" : " ✗");
  std::printf("  外推 50ms 板心 %.3f m（均）/ %.3f m（最差，判据 < 0.03 均）%s\n",
              a_pre, max_pred, a_pre < 0.03 ? " ✓" : " ✗");
  const bool pass = a_pos < 0.05 && a_vel < 0.2 && a_w < 15.0 && a_pre < 0.03;
  std::printf("\n  → %s\n", pass ? "通过" : "不通过");
  return pass ? 0 : 1;
}
