// angle_solver.hpp —— P6：相机系目标点 → 云台角度（含枪口外参与延迟补偿）
//
// 链路：相机看到板心 P_cam → 减去「相机到枪口」的平移 → 枪口系 (x右 y下 z前)
//       → 水平距离 d = hypot(x,z)、高度差 Δh = -y（y 轴朝下，所以取负才是"高"）
//       → 弹道逆解 pitch、方位角 yaw → 加安装偏置 → TargetCmd
//
// 延迟补偿：弹丸不是瞬间到达。命中时刻
//     t_hit = t_vision + t_solve + t_comm + t_shoot + t_flight
// 所以解算用的目标位置必须是 **t_hit 之后**的位置，用 EKF 外推到那时再解一次。
#pragma once

#include <string>

#include "ballistics.hpp"
#include "config.hpp"

namespace rm {

struct SolverConfig {
  BallisticsConfig ball;
  // 相机 → 枪口的外参（米，相机系）。等机械装好后实测标定
  double x_off = 0.0;
  double y_off = 0.0;
  double z_off = 0.0;
  // 安装角偏置（度）
  double pitch_off_deg = 0.0;
  double yaw_off_deg = 0.0;
  // 解算补偿：视觉管线自身的延迟（ms），进 PipelineConfig 也行，先放这儿
  double solve_delay_ms = 5.0;

  // ── 相机自运动补偿 ──────────────────────────────────────────────────
  // 相机（云台）自己的平动速度（m/s，**相机系**：x右 y下 z前）。
  // 由 C 板回传（ec_to_vision 的 cam_vx/vy/vz），视觉自己算不出来。
  // C 板按底盘和云台运动合成出相机/枪口安装点的实际速度，再旋到相机系。
  //
  // 为什么需要它：子弹是从**发射时刻的枪口**飞出去的，而 EKF 外推给出的是
  // 目标相对**命中时刻的相机**的位置。两者差一个"相机在弹丸飞行时间内的位移"：
  //     瞄准方向 ∝ q(t_hit) + v_cam · t_flight
  // 3 m/s × 0.33 s ≈ 1 m，在 5 m 处就是 11° —— 不补，横移时必打偏。
  //
  // enable = false 时补偿量为 0（默认，等真机验证过再开）。
  bool self_motion_enable = false;
  double cam_vel_x = 0.0;
  double cam_vel_y = 0.0;
  double cam_vel_z = 0.0;
};

struct AimSolution {
  bool ok = false;
  double yaw_rad = 0.0;        // 云台目标 yaw（右正）
  double pitch_rad = 0.0;      // 云台目标 pitch（上正）
  double dist = 0.0;           // 到目标的水平距离（米）
  double flight_time_s = 0.0;  // 弹丸飞行时间
  double hit_time_ms = 0.0;    // 从这一帧算起到命中的总时间
};

class AngleSolver {
 public:
  explicit AngleSolver(const SolverConfig& cfg = {}) : cfg_(cfg) {}

  // 从统一配置文件（rm_config.yaml）读参数：ballistics 段 + extrinsics 段
  bool load(const cfg::Config& c);
  const SolverConfig& config() const { return cfg_; }
  SolverConfig& config() { return cfg_; }

  // 单个目标点（相机系，米）→ 云台角
  AimSolution solve(const float cam_pos[3]) const;

  // 带延迟补偿：用 lam 外推目标到命中时刻再解一次。
  //   predict(t_ms, out3) 由调用方提供（一般是 EKF 的 predict_armor_ms）
  //
  // 顺带做**相机自运动补偿**：外推出来的位置是"命中时刻的相机"下的，
  // 而弹丸从"发射时刻的枪口"出发，差 v_cam · t_flight，所以要把它加回去。
  template <class Predict>
  AimSolution solve_with_lead(const float cam_pos[3], Predict predict) const {
    AimSolution s = solve(cam_pos);
    if (!s.ok) return s;
    // 用第一遍的飞行时间外推，迭代两次足够（飞行时间对距离不敏感，误差 <1 mm）
    for (int iter = 0; iter < 2; ++iter) {
      float p[3];
      predict(s.hit_time_ms, p);
      if (cfg_.self_motion_enable) {
        // 相机在弹丸飞行时间内的位移（相机系，米）
        const double dt = s.flight_time_s;
        p[0] = static_cast<float>(p[0] + cfg_.cam_vel_x * dt);
        p[1] = static_cast<float>(p[1] + cfg_.cam_vel_y * dt);
        p[2] = static_cast<float>(p[2] + cfg_.cam_vel_z * dt);
      }
      AimSolution s2 = solve(p);
      if (!s2.ok) break;
      s = s2;
    }
    return s;
  }

 private:
  SolverConfig cfg_;
};

}  // namespace rm
