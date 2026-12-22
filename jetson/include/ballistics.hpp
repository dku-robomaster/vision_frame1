// ballistics.hpp —— P6：弹道模型（完全空气阻力）
//
// 模型：a = -k1·|v|·v - g·ŷ   （二次阻力 + 重力，两轴都受阻力）
//
// 为什么用数值积分（RK4）而不是书上的分段解析式：
//   书上把上升段/下降段分开、用 k_z = k1/sinθ 的等效阻力，好处是能写成闭式；
//   但 sinθ → 0（小角度）时 k_z 会爆掉，得专门打补丁退化到理想抛体。
//   直接数值积分同一个 ODE 就把这些问题一起消掉了，代价是每帧多几次 RK4，
//   在 Orin 上完全可以忽略（逆解一次 ~30 次迭代 × 几十步 RK4）。
//   解析式保留在 analytic_vx() 里，用来交叉校验数值解对不对。
#pragma once

#include <cstdint>

namespace rm {

struct BallisticsConfig {
  double v0 = 15.0;              // 弹丸初速 m/s（17mm 摩擦轮，实测标定）
  double k1 = 3.0e-4;            // 二次阻力系数 1/m（理论值量级 1e-4~1e-3，必须实测）
  double gravity = 9.81;
  double min_pitch_deg = -8.0;   // 云台俯仰下限
  double max_pitch_deg = 20.0;   // 云台俯仰上限
  double shoot_delay_ms = 15.0;  // 拨盘/摩擦轮到出膛
  double comm_delay_ms = 20.0;   // 通信 + 电控响应
  double vision_delay_ms = 30.0; // 采集到解算完成（含曝光）
  // ── 摩擦轮 → 弹速的换算常数 ────────────────────────────────────────
  // 电控只回传摩擦轮的**实测角速度**，v0 由这边算：
  //     v0 = ω × friction_wheel_radius_m × friction_slip_factor
  // 放在视觉这边是因为弹道模型（v0/k1）本来就在这边，
  // 换弹道/换弹药只改一份配置，不用两个工程各维护一套常数。
  double friction_wheel_radius_m = 0.022;  // 摩擦轮半径（米），★ 用卡尺量
  double friction_slip_factor = 0.92;      // 滑动效率：v0 / (ω × r)
};

struct ShotResult {
  bool ok = false;
  double pitch_rad = 0.0;
  double flight_time_s = 0.0;
  double impact_height = 0.0;   // 在 x_target 处的高度（米）
  double impact_dist = 0.0;     // 实际到达的水平距离（用于正向求解的落点）
  double speed_end = 0.0;       // 落点速度（算伤害用）
};

// 正向：给俯仰角，跑到水平距离 x_target 处，返回该处的高度/飞行时间。
ShotResult simulate(double pitch_rad, double x_target, const BallisticsConfig& cfg);

// 正向（不定距离）：一直飞到落地（y 回到 0），返回落点水平距离。
ShotResult simulate_to_ground(double pitch_rad, const BallisticsConfig& cfg);

// 反向：给定水平距离 dist 与高度差 height（正=目标更高），二分求俯仰角。
// flight_time 非空时带回飞行时间。
double solve_pitch(double dist, double height, const BallisticsConfig& cfg,
                   double* flight_time = nullptr);

// 采样弹道轨迹（枪口系：x 向前、y 向上），给仿真/上位机把整条弹道画出来。
//   t_max   最长采样时间（一般传飞行时间）
//   n       采样点数（含起点）
//   xs, ys  输出的水平/竖直位置（米），长度 n
//   ts      对应时刻（秒）
// 返回实际写入的点数。
int sample_trajectory(double pitch_rad, const BallisticsConfig& cfg, double t_max,
                      double* xs, double* ys, double* ts, int n);

// 解析水平解：v(x) = v0·exp(-k1·x)。只用于交叉校验数值积分。
double analytic_vx(double x, double v0, double k1);

// 命中时刻（毫秒）：飞行 + 发射 + 通信 + 视觉延迟
double hit_time_ms(const BallisticsConfig& cfg, double flight_time_s);

}  // namespace rm
