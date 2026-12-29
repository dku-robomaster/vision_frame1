// mpc_test.cpp —— P7 验收：MPC 输出平滑性
//
// 判据：
//   ① 阶跃目标：输出平滑收敛，**无超调**（不越过目标 1°），角速度不超限
//   ② 目标突变（切换）：指令不发生剧烈跳变（每帧角度变化 ≤ max_step_angle）
//   ③ 匀速横移目标：稳态滞后有界、不振荡
//   ④ 限幅有效：给一个到不了的参考，输出停在限位内且不震荡
//
// 另有 --sweep：扫参表，用数据挑默认权重（别拍脑袋定 Q/R/F）
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "mpc.hpp"

namespace {
constexpr double kDeg = 180.0 / M_PI;

struct Metrics {
  double settle_s = -1.0;
  double overshoot_deg = 0.0;
  double max_rate = 0.0;
  double ramp_lag_deg = 0.0;
  double ramp_osc_deg = 0.0;
};

// 阶跃响应：0 → 30°
Metrics step_metrics(const rm::MpcConfig& cfg, double target_deg = 30.0) {
  rm::MpcController c(cfg);
  const double target = target_deg / kDeg;
  Metrics m;
  std::vector<double> err;
  for (int i = 0; i < 400; ++i) {
    const rm::MpcOutput o = c.step(target, 0.0);
    m.max_rate = std::max(m.max_rate, std::fabs(o.yaw_rate));
    m.overshoot_deg = std::max(m.overshoot_deg, (o.yaw - target) * kDeg);
    err.push_back((o.yaw - target) * kDeg);
  }
  // 稳定时间：误差进 ±0.5° 且之后不再出去
  for (int i = 0; i < static_cast<int>(err.size()); ++i) {
    if (std::fabs(err[i]) < 0.5) {
      bool ok = true;
      for (int j = i; j < std::min(i + 40, static_cast<int>(err.size())); ++j)
        if (std::fabs(err[j]) > 0.5) { ok = false; break; }
      if (ok) { m.settle_s = i * cfg.dt; break; }
    }
  }
  return m;
}

// 匀速横移：参考必须在机械限位内，所以只跑 2.5 s（15°/s → 37.5°）
Metrics ramp_metrics(const rm::MpcConfig& cfg, double rate_deg = 15.0) {
  rm::MpcController c(cfg);
  const double rate = rate_deg / kDeg;
  double ref = 0.0;
  std::vector<double> tail;
  for (int i = 0; i < 125; ++i) {
    ref += rate * cfg.dt;
    const rm::MpcOutput o = c.step(ref, 0.0, rate, 0.0);
    if (i >= 75) tail.push_back((o.yaw - ref) * kDeg);
  }
  Metrics m;
  if (!tail.empty()) {
    double mean = 0.0;
    for (double v : tail) mean += v;
    mean /= static_cast<double>(tail.size());
    m.ramp_lag_deg = mean;
    for (double v : tail)
      m.ramp_osc_deg = std::max(m.ramp_osc_deg, std::fabs(v - mean));
  }
  return m;
}

void sweep() {
  std::printf("%-6s %-9s %-9s %-10s %-10s %-12s %-12s\n", "N", "r_acc", "q_rate",
              "稳定(s)", "超调(°)", "最大角速度", "匀速滞后(°)");
  for (int N : {5, 10, 15}) {
    for (double r : {6e-6, 2e-5, 6e-5, 2e-4}) {
      for (double qr : {0.005, 0.02, 0.08}) {
        rm::MpcConfig cfg;
        cfg.step = N;
        cfg.r_acc = r;
        cfg.q_rate = qr;
        cfg.q_angle = 1.0;
        cfg.f_angle = 2.0;
        cfg.f_rate = 0.2;
        const Metrics m1 = step_metrics(cfg);
        const Metrics m2 = ramp_metrics(cfg);
        std::printf("%-6d %-9.0e %-9.2f %-10.3f %-10.3f %-12.1f %-12.3f\n", N, r,
                    qr, m1.settle_s, m1.overshoot_deg, m1.max_rate * kDeg,
                    m2.ramp_lag_deg);
      }
    }
  }
}

}  // namespace

int main(int argc, char** argv) {
  if (argc > 1 && std::string(argv[1]) == "--sweep") {
    sweep();
    return 0;
  }
  rm::MpcConfig cfg;
  rm::MpcController mpc(cfg);
  if (!mpc.ready()) {
    std::printf("MPC 增益没建起来\n");
    return 1;
  }
  std::printf("MPC 参数：N=%d  dt=%.3f s  Q角度=%.1f Q角速度=%.1f  R=%.0e  F=%.1f\n",
              cfg.step, cfg.dt, cfg.q_angle, cfg.q_rate, cfg.r_acc, cfg.f_angle);
  std::printf("限幅：yaw %.1f°/s  pitch %.1f°/s  加速 %.0f/%.0f °/s²  "
              "每帧角度变化 ≤ %.2f°\n\n",
              cfg.max_yaw_rate * kDeg, cfg.max_pitch_rate * kDeg,
              cfg.max_yaw_acc * kDeg, cfg.max_pitch_acc * kDeg,
              cfg.max_step_angle * kDeg);

  // ---------- ① 阶跃目标 ----------
  std::printf("== ① 阶跃目标 0° → 30° ==\n");
  {
    rm::MpcController c(cfg);
    const double target = 30.0 / kDeg;
    double max_step = 0.0, prev = 0.0, over = 0.0, max_rate = 0.0;
    std::printf("   帧   输出角(°)   角速度(°/s)   加速度(°/s²)  误差(°)\n");
    for (int i = 0; i < 120; ++i) {
      const rm::MpcOutput o = c.step(target, 0.0);
      max_step = std::max(max_step, std::fabs(o.yaw - prev));
      prev = o.yaw;
      max_rate = std::max(max_rate, std::fabs(o.yaw_rate));
      over = std::max(over, (o.yaw - target) * kDeg);
      if (i % 10 == 0 || i == 119)
        std::printf("  %4d   %8.3f   %9.1f   %11.1f   %8.3f\n", i, o.yaw * kDeg,
                    o.yaw_rate * kDeg, o.yaw_acc * kDeg, (o.yaw - target) * kDeg);
    }
    const double err = std::fabs(c.state_yaw() - target) * kDeg;
    std::printf("  收敛误差 %.3f°   最大每帧变化 %.4f°   最大角速度 %.1f°/s   超调 %.4f°\n",
                err, max_step * kDeg, max_rate * kDeg, over);
    const bool ok = err < 1.0 && max_step <= cfg.max_step_angle + 1e-9 &&
                     max_rate <= cfg.max_yaw_rate + 1e-6 && over < 1.0;
    std::printf("  → %s\n\n", ok ? "✓" : "✗");
    if (!ok) return 1;
  }

  // ---------- ② 目标突变 ----------
  std::printf("== ② 目标突变：0° → 90°（模拟切换目标）==\n");
  {
    rm::MpcController c(cfg);
    for (int i = 0; i < 50; ++i) c.step(0.0, 0.0);
    double before = c.state_yaw();
    const double target = 90.0 / kDeg;
    double max_step = 0.0;
    for (int i = 0; i < 200; ++i) {
      const rm::MpcOutput o = c.step(target, 0.0);
      max_step = std::max(max_step, std::fabs(o.yaw - before));
      before = o.yaw;
    }
    std::printf("  突变后 200 帧内最大单帧角度变化 %.4f°（限幅 %.2f°）\n",
                max_step * kDeg, cfg.max_step_angle * kDeg);
    const bool ok = max_step <= cfg.max_step_angle + 1e-9;
    std::printf("  → %s\n\n", ok ? "✓" : "✗");
    if (!ok) return 1;
  }

  // ---------- ③ 匀速横移目标 ----------
  std::printf("== ③ 匀速横移目标（15°/s）==\n");
  {
    const Metrics m = ramp_metrics(cfg);
    std::printf("  稳态滞后 %.3f°（滞后 %.1f ms）  末端抖动 %.4f°\n", m.ramp_lag_deg,
                std::fabs(m.ramp_lag_deg) / 15.0 * 1000, m.ramp_osc_deg);
    const bool ok = std::fabs(m.ramp_lag_deg) < 3.0 && m.ramp_osc_deg < 0.5;
    std::printf("  → %s\n\n", ok ? "✓" : "✗");
    if (!ok) return 1;
  }

  // ---------- ④ 限幅 ----------
  // 2026-12-29：默认 yaw 边界改为 ±π（电控 yaw 无绝对限位，覆盖 atan2 值域），
  // 目标取 270° 才能验证输出被钳在 yaw_max；原 120° 已落在 ±180° 内。
  std::printf("== ④ 目标超出偏航指令边界（270°）==\n");
  {
    rm::MpcController c(cfg);
    double min_y = 1e9, max_y = -1e9;
    for (int i = 0; i < 300; ++i) {
      const rm::MpcOutput o = c.step(270.0 / kDeg, 0.0);
      min_y = std::min(min_y, o.yaw);
      max_y = std::max(max_y, o.yaw);
    }
    std::printf("  输出范围 %.2f° ~ %.2f°（限位 ±%.2f°）\n", min_y * kDeg,
                max_y * kDeg, cfg.yaw_max * kDeg);
    const bool ok = max_y <= cfg.yaw_max + 1e-9 && min_y >= cfg.yaw_min - 1e-9;
    std::printf("  → %s\n\n", ok ? "✓" : "✗");
    if (!ok) return 1;
  }

  std::printf("四项判据全部通过\n");
  return 0;
}
