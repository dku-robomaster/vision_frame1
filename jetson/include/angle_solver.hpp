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

#include <cmath>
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
  // enable = false 时补偿量为 0（yaml 里 camera_motion.self_motion_compensation 默认已开）。
  bool self_motion_enable = false;
  double cam_vel_x = 0.0;
  double cam_vel_y = 0.0;
  double cam_vel_z = 0.0;

  // ── 相机/云台转动补偿（与上面共用一个总开关；angular_compensation 是子开关）──
  // 相机装在弹舱旁、与云台/枪口刚体运动：云台转动角速度就是相机角速度。
  // 相机系 x右 y下 z前，右手系；ω = (cam_rate_x, cam_rate_y, 0)：
  //   cam_rate_x = 绕 x 轴 = pitch 角速度（抬头为正）
  //   cam_rate_y = 绕 y 轴 = yaw 角速度（右转为正）
  // 由 ec_to_vision 的 gun_yaw_deg/gun_pitch_deg 到达时刻差分 + 低通估计（rad/s）。
  //
  // 发射→命中期间相机转过 ω·t_flight：EKF 外推出的 p_hit 是相对**命中时刻**相机系的，
  // 换回**发射时刻**相机系要反向转回去（数值上等于把命中时刻系的目标点转回发射时刻系）：
  //     p_launch = R(ω · t_flight) · p_hit + v_cam · t_flight
  // R 用 Rodrigues 精确旋转（第一阶即 p_hit + (ω × p_hit)·t_flight）。
  // 例：右转 yaw>0 时固定目标在命中时刻画面里偏左（p_hit.x<0），R_y(+ωt) 把它转回正前。
  bool angular_compensation = false;
  double cam_rate_x = 0.0;   // pitch 角速度，rad/s
  double cam_rate_y = 0.0;   // yaw 角速度，rad/s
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
  // 而弹丸从"发射时刻的枪口"出发，差一段转动 R(ω·t_flight) 和平动 v_cam·t_flight。
  // 两项都在每次迭代里用最新的 hit_time/flight_time 重新算。
  //
  // 假设：hit_time 内只把发射→命中这段（t_flight）的相机运动按当前角速度/速度外推；
  // 帧时刻→发射时刻这段未来的延迟（solve/comm/shoot）相机怎么动未知，EKF 的
  // 相对速度项已吸收其中的匀速平动/转动；角加速度与 ω×v 的二阶耦合未建模。
  template <class Predict>
  AimSolution solve_with_lead(const float cam_pos[3], Predict predict) const {
    AimSolution s = solve(cam_pos);
    if (!s.ok) return s;
    // 用上一遍的飞行时间/命中时刻外推，迭代两次足够（飞行时间对距离不敏感，误差 <1 mm）
    for (int iter = 0; iter < 2; ++iter) {
      float p[3];
      predict(s.hit_time_ms, p);
      if (cfg_.self_motion_enable) {
        const double dt = s.flight_time_s;
        double px = p[0], py = p[1], pz = p[2];
        if (cfg_.angular_compensation) {
          // R(ω·dt) · p：ω=(rate_x, rate_y, 0)，Rodrigues 旋转
          const double ax = cfg_.cam_rate_x * dt;
          const double ay = cfg_.cam_rate_y * dt;
          const double ang = std::sqrt(ax * ax + ay * ay);
          if (ang > 1e-9) {
            const double kx = ax / ang, ky = ay / ang;   // kz = 0
            const double c = std::cos(ang), sn = std::sin(ang);
            const double dot = kx * px + ky * py;        // k·p
            const double cx = ky * pz;                   // k×p，kz=0
            const double cy = -kx * pz;
            const double cz = kx * py - ky * px;
            const double omc = 1.0 - c;
            px = px * c + cx * sn + kx * dot * omc;
            py = py * c + cy * sn + ky * dot * omc;
            pz = pz * c + cz * sn;
          }
        }
        // 相机在弹丸飞行时间内的平动位移（相机系，米）
        p[0] = static_cast<float>(px + cfg_.cam_vel_x * dt);
        p[1] = static_cast<float>(py + cfg_.cam_vel_y * dt);
        p[2] = static_cast<float>(pz + cfg_.cam_vel_z * dt);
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
