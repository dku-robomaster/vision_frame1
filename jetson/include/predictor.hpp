// predictor.hpp —— 1v1 目标状态估计（自旋目标 EKF）
//
// 为什么需要它：装甲板不是静止的。小陀螺一开，同一辆车上 4 块板每 ~1 秒转过来一块，
// 直接拿当前帧的板去打，弹丸飞行的几十毫秒里板已经挪走了。所以要估计**整车状态**：
//
//   状态 x = [px, py, pz, vx, vy, vz, ω, φ]
//     p  机器人在相机系的位置（米，x右 y下 z前）
//     v  机器人中心速度（米/秒）
//     ω  绕竖直轴的角速度（弧度/秒）—— 小陀螺转速
//     φ  当前板的角位置（弧度）
//
//   模型（匀速 + 匀角速）：
//     p' = p + v·dt
//     φ' = φ + ω·dt
//
//   观测（两路，都来自 PnP 的板位姿）：
//     ① 板中心位置：z = p + r·[sin φ, 0, cos φ]     （r = 板心到车心的水平半径）
//     ② 板朝向角：  z = φ
//
// 与上交视觉 KinematicModel 的关系：思路相同（车心 + 旋转半径 + 角速度），
// 但这里把「板数 / 板序」简化掉了——1v1 只关心「哪块板最正对」，
// 板序交给 selection 那一层用 φ 取整判断，不必进滤波器。
#pragma once

#include <cstdint>

namespace rm {

struct ArmorObs {
  float pos[3] = {0.f, 0.f, 0.f};   // 板中心，相机系，米
  float yaw_rad = 0.f;              // 板法线在 x-z 平面内的朝向（绝对角）
  float yaw_valid = 0.f;            // 1 = 这一帧的 yaw 可用（正对度太差时置 0）
  // ★ 这块板相对车体朝向的角度偏移（1~4 号板 = 0/90/180/270°）。
  //   有了它，φ 跟的是**车体**而不是当前这块板，换板时不会把 90° 跳变
  //   误当成一次巨大旋转（实测没这一项时 ω 会从 120°/s 飙到 15081°/s）。
  float phi_offset = 0.f;
  uint64_t ts_ms = 0;
};

struct PredictorConfig {
  float plate_radius = 0.15f;   // 板心到车心水平距离（小装甲约 0.13~0.16 m，按车实测再调）
  float q_pos = 4e-4f;          // 位置过程噪声（米²）
  float q_vel = 1.0f;           // 速度过程噪声
  float q_w = 1.0f;             // 角速度过程噪声（原来给 25 太松：等于允许 286°/s 每秒变化，
                               //   滤波器不信任自己的 ω，实测角速度误差 19°/s 超标；收到 1.0）
  float q_phi = 1e-3f;          // 角位置过程噪声
  float r_pos = 1e-2f;          // 位置观测噪声（米²，PnP 量级 1 cm）
  float r_yaw = 3e-4f;          // 朝向观测噪声（rad²，约 1°）
  float max_dt = 0.2f;          // 两帧间隔超过它就重置（丢目标/卡顿）
};

class SpinningTargetEkf {
 public:
  explicit SpinningTargetEkf(const PredictorConfig& cfg = {});

  // 用第一帧观测初始化（速度未知，先给 0；角速度给一个先验，让 φ 别卡死）
  void init(const ArmorObs& obs);
  bool initialized() const { return initialized_; }
  void reset();

  // 推进到时刻 ts_ms（内部按 dt 积分）
  void predict(uint64_t ts_ms);

  // 用观测更新
  void update(const ArmorObs& obs);

  // 一步到位：predict + update
  void step(const ArmorObs& obs);

  // 预测 t_ms 毫秒后（从 last_ts_ 起算）某块板的中心位置；phi_offset 用于换板
  void predict_armor_ms(float t_ms, float phi_offset, float out_pos[3]) const;

  // 当前状态
  float center_pos(int axis) const { return x_[axis]; }
  float center_vel(int axis) const { return x_[3 + axis]; }
  float omega() const { return x_[6]; }
  float phi() const { return x_[7]; }
  float phi_rate_deg_per_s() const { return x_[6] * 57.29578f; }
  uint64_t last_ts_ms() const { return last_ts_; }
  int update_count() const { return n_update_; }
  // 把角速度夹到物理上限（防止估计发散后自我放大）
  void clamp_omega(float max_rad_s) {
    if (x_[6] > max_rad_s) x_[6] = max_rad_s;
    if (x_[6] < -max_rad_s) x_[6] = -max_rad_s;
  }

  // 位置标准差（对角元的平方根，米）
  float pos_std(int axis) const;

 private:
  void build_meas();      // 由 x_ 算 h(x) 和 H（两路观测）
  void mat_mul_8x8(const float A[64], const float B[64], float C[64]);
  void symmetrize();

  PredictorConfig cfg_;
  bool initialized_ = false;
  float x_[8] = {0};       // 状态
  float P_[64] = {0};      // 协方差（8x8）
  uint64_t last_ts_ = 0;
  int n_update_ = 0;
};

}  // namespace rm
