// ballistics.cpp —— 弹道：RK4 数值积分 + 二分逆解
#include "ballistics.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

namespace rm {
namespace {

// 状态 [x, y, vx, vy]
struct State {
  double x, y, vx, vy;
};

inline void deriv(const State& s, double k1, double g, double out[4]) {
  const double v = std::sqrt(s.vx * s.vx + s.vy * s.vy);
  out[0] = s.vx;
  out[1] = s.vy;
  out[2] = -k1 * v * s.vx;
  out[3] = -k1 * v * s.vy - g;
}

inline State rk4_step(const State& s, double dt, double k1, double g) {
  double a[4], b[4], c[4], d[4];
  deriv(s, k1, g, a);
  State s2{s.x + 0.5 * dt * a[0], s.y + 0.5 * dt * a[1],
           s.vx + 0.5 * dt * a[2], s.vy + 0.5 * dt * a[3]};
  deriv(s2, k1, g, b);
  State s3{s.x + 0.5 * dt * b[0], s.y + 0.5 * dt * b[1],
           s.vx + 0.5 * dt * b[2], s.vy + 0.5 * dt * b[3]};
  deriv(s3, k1, g, c);
  State s4{s.x + dt * c[0], s.y + dt * c[1],
           s.vx + dt * c[2], s.vy + dt * c[3]};
  deriv(s4, k1, g, d);
  State out;
  out.x = s.x + dt / 6.0 * (a[0] + 2 * b[0] + 2 * c[0] + d[0]);
  out.y = s.y + dt / 6.0 * (a[1] + 2 * b[1] + 2 * c[1] + d[1]);
  out.vx = s.vx + dt / 6.0 * (a[2] + 2 * b[2] + 2 * c[2] + d[2]);
  out.vy = s.vy + dt / 6.0 * (a[3] + 2 * b[3] + 2 * c[3] + d[3]);
  return out;
}

// 步长：固定小步长就够（弹丸飞行 0.05~0.6 s，dt=0.2 ms 时最多 3000 步）
constexpr double kDt = 2e-4;
constexpr int kMaxSteps = 20000;

}  // namespace

ShotResult simulate(double pitch_rad, double x_target, const BallisticsConfig& cfg) {  ShotResult r;
  State s{0.0, 0.0, cfg.v0 * std::cos(pitch_rad), cfg.v0 * std::sin(pitch_rad)};
  double t = 0.0;
  State prev = s;
  for (int i = 0; i < kMaxSteps; ++i) {
    prev = s;
    s = rk4_step(s, kDt, cfg.k1, cfg.gravity);
    t += kDt;
    if (s.y < -50.0) return r;                     // 飞飞了，判失败
    if (s.x >= x_target) {
      // 在最后一步内线性插值到刚好 x_target 的位置
      const double frac = (x_target - prev.x) / std::max(1e-12, s.x - prev.x);
      const double y = prev.y + frac * (s.y - prev.y);
      const double vx = prev.vx + frac * (s.vx - prev.vx);
      const double vy = prev.vy + frac * (s.vy - prev.vy);
      r.ok = true;
      r.pitch_rad = pitch_rad;
      r.flight_time_s = t - kDt + frac * kDt;
      r.impact_height = y;
      r.impact_dist = x_target;
      r.speed_end = std::sqrt(vx * vx + vy * vy);
      return r;
    }
    if (t > 3.0) return r;                          // 兜底：3 秒还没到
  }
  return r;
}

ShotResult simulate_to_ground(double pitch_rad, const BallisticsConfig& cfg) {
  ShotResult r;
  State s{0.0, 0.0, cfg.v0 * std::cos(pitch_rad), cfg.v0 * std::sin(pitch_rad)};
  double t = 0.0;
  State prev = s;
  for (int i = 0; i < kMaxSteps; ++i) {
    prev = s;
    s = rk4_step(s, kDt, cfg.k1, cfg.gravity);
    t += kDt;
    if (s.y <= 0.0 && t > 1e-6) {
      const double frac = prev.y / std::max(1e-12, prev.y - s.y);
      r.ok = true;
      r.pitch_rad = pitch_rad;
      r.flight_time_s = t - kDt + frac * kDt;
      r.impact_height = 0.0;
      r.impact_dist = prev.x + frac * (s.x - prev.x);
      r.speed_end = std::sqrt(s.vx * s.vx + s.vy * s.vy);
      return r;
    }
    if (t > 3.0) break;
  }
  return r;
}

double solve_pitch(double dist, double height, const BallisticsConfig& cfg,
                   double* flight_time) {
  if (flight_time) *flight_time = 0.0;
  if (dist < 0.1) dist = 0.1;

  // 落点高度是 pitch 的单调增函数 → 二分
  double lo = cfg.min_pitch_deg * M_PI / 180.0;
  double hi = cfg.max_pitch_deg * M_PI / 180.0;

  auto residual = [&](double th, double* ft) -> double {
    ShotResult r = simulate(th, dist, cfg);
    if (!r.ok) return 1e9;
    if (ft) *ft = r.flight_time_s;
    return r.impact_height - height;
  };

  double f_lo = residual(lo, nullptr);
  double f_hi = residual(hi, nullptr);
  if (f_lo > 0.0) return lo;          // 最低角都打高了（目标很近很低）
  if (f_hi < 0.0) return hi;          // 最高角都够不着
  if (f_lo == 1e9 || f_hi == 1e9) return (lo + hi) * 0.5;

  double ft = 0.0;
  for (int i = 0; i < 40; ++i) {      // 40 次二分足够收敛到 1e-9 rad
    const double mid = 0.5 * (lo + hi);
    const double f_mid = residual(mid, &ft);
    if (std::fabs(f_mid) < 1e-5) {   // 落点差 < 0.01 mm
      if (flight_time) *flight_time = ft;
      return mid;
    }
    if (f_mid < 0.0) lo = mid;
    else hi = mid;
  }
  if (flight_time) *flight_time = ft;
  return 0.5 * (lo + hi);
}

int sample_trajectory(double pitch_rad, const BallisticsConfig& cfg, double t_max,
                      double* xs, double* ys, double* ts, int n) {
  if (n <= 0 || t_max <= 0.0) return 0;
  // 用和 simulate() 完全相同的 ODE 和步长，保证画出来的线和命中点自洽
  State s{0.0, 0.0, cfg.v0 * std::cos(pitch_rad), cfg.v0 * std::sin(pitch_rad)};
  double t = 0.0;
  const double dt_out = t_max / std::max(1, n - 1);
  double next_t = 0.0;
  int k = 0;
  while (k < n) {
    if (t >= next_t - 1e-12) {
      xs[k] = s.x;
      ys[k] = s.y;
      ts[k] = t;
      ++k;
      next_t += dt_out;
      continue;
    }
    s = rk4_step(s, kDt, cfg.k1, cfg.gravity);
    t += kDt;
    if (s.y < -50.0) break;
  }
  return k;
}

double analytic_vx(double x, double v0, double k1) { return v0 * std::exp(-k1 * x); }

double hit_time_ms(const BallisticsConfig& cfg, double flight_time_s) {
  return flight_time_s * 1000.0 + cfg.shoot_delay_ms + cfg.comm_delay_ms +
         cfg.vision_delay_ms;
}

}  // namespace rm
