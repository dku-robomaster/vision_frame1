// mpc.hpp —— P7：输出层 MPC（云台指令生成）
//
// 为什么要 MPC：
//     P6 给出的是「应该瞄哪」的**瞬时**角度（yaw/pitch + 弹道补偿）。
//     直接把它发给云台会有三个问题：① 角度跳变 → 云台猛甩；② 没有角速度限制；
//     ③ 目标横移时只会一直追不上（每帧都从当前点重新算，等于纯比例控制）。
//     MPC 把「未来 N 步」一起规划，控制量用加速度，天然带平滑性。
//
// 状态与模型（两轴解耦，双积分器）：
//     x = [yaw, pitch, vyaw, vpitch]      u = [ayaw, apitch]
//     x_{k+1} = A x_k + B u_k
//     A = [[1,0,dt,0],[0,1,0,dt],[0,0,1,0],[0,0,0,1]]
//     B = [[dt²/2,0],[0,dt²/2],[dt,0],[0,dt]]
//
// 参考轨迹与误差动力学：
//     参考带角速度 ω_ref（目标在动），ref_k = [r + k·dt·ω, ω]
//     这个斜坡正好是离散系统的**不变解**（A·ref_k = ref_{k+1}），
//     所以 e_k = x_k − ref_k 满足线性递推 e_{k+1} = A e_k + B u_k。
//     于是代价 Σ w‖e‖² + Σ uᵀRu 是标准 QP，闭式解 u = K·e_0，K 离线算一次。
//
// 权重语义（照 MPC-master）：
//     Q  跟随精度（角度误差 + 角速度误差）
//     R  控制平滑（加速度惩罚）
//     F  预测末端精度（终端权重）
#pragma once

#include <string>
#include <vector>

#include "config.hpp"

namespace rm {

struct MpcConfig {
  // 下面的默认值是**扫参扫出来的**，不是拍脑袋定的（rm_mpc_test --sweep）
  // 关键结论：q_rate 不能大。角速度误差项是阻尼项，给大了会把速度罚死
  //（q_rate=0.2 时稳定时间 3~7 s，q_rate=0.02 时 0.62 s 且无超调）。
  int step = 10;              // 预测步数 N。WMJAimer 用 5，但 dt=20 ms 时 N=5 的
                              // 视界只有 0.1 s，稳定时间 1.34 s；N=10 视界 0.2 s，
                              // 稳定 0.70 s。视界不够长，MPC 就退化成不敢动。
  double dt = 0.02;           // 控制周期 s（50 Hz）
  double q_angle = 1.0;       // 角度跟随权重
  double q_rate = 0.01;       // 角速度跟随权重（阻尼项，不能大）
  double r_acc = 6.0e-6;      // 加速度惩罚（动作平滑）
  double f_angle = 2.0;       // 终端角度权重
  double f_rate = 0.2;        // 终端角速度权重

  // 硬限幅（WMJAimer 没做，这里补上）
  // 2026-12-29 对齐 C/Infantry_v2/USER_Files/params.yaml（默认值同 rm_config.yaml）
  double max_yaw_rate = 4.0;    // rad/s ≈ 229.2°/s，= gimbal_angle_omega_max（位置环输出上限），≤ yaw_max_omega 6.5
  double max_pitch_rate = 3.4;  // rad/s ≈ 194.8°/s，= gimbal_pitch_max_omega，≤ angle_omega_max 4.0
  double max_yaw_acc = 60.0;    // rad/s²（< 电控 yaw_omega_slew_rate 300）
  double max_pitch_acc = 40.0;  // rad/s²（< 电控 omega_slew_rate 120；限位墙限速 35 由电控层执行）
  double yaw_min = -3.141592653589793;   // rad = -π；电控 yaw 无绝对限位，覆盖 atan2 值域 ±π
  double yaw_max = 3.141592653589793;    // rad = +π
  double pitch_min = -0.5235987755982988;  // rad = -30°；电控 pitch_op_min_angle（相对底盘水平）
  double pitch_max = 0.5235987755982988;   // rad = +30°；电控 pitch_op_max_angle
  double max_step_angle = 0.10;  // rad，每帧最大角度变化（斜率限制）
};

struct MpcOutput {
  double yaw = 0.0;        // 云台角度指令 rad
  double pitch = 0.0;
  double yaw_rate = 0.0;   // 角速度指令 rad/s
  double pitch_rate = 0.0;
  double yaw_acc = 0.0;
  double pitch_acc = 0.0;
  bool saturated = false;  // 是否有量被限幅
};

class MpcController {
 public:
  explicit MpcController(const MpcConfig& cfg);

  // 从统一配置文件（rm_config.yaml）的 mpc 段读参数
  bool load(const cfg::Config& c);

  // 复位内部状态（切目标、重新捕获时调）
  void reset();

  // 外部反馈（有电控位置回传时用；否则内部自积分，属于开环）
  void set_state(double yaw, double pitch, double yaw_rate, double pitch_rate);

  // 走一步：ref 是云台要瞄准的绝对角（rad），rate_ref 是目标的角速度（rad/s）
  //   云台自己负责抵消底盘转动，视觉只给目标方向，不再叠加底盘角速度
  MpcOutput step(double ref_yaw, double ref_pitch, double ref_yaw_rate = 0.0,
                 double ref_pitch_rate = 0.0, double dt_actual = 0.0);   // 0 = 用 cfg.dt

  const MpcConfig& config() const { return cfg_; }
  void set_config(const MpcConfig& cfg) { cfg_ = cfg; build_gain(); }
  bool ready() const { return ready_; }
  // 当前内部状态（测试与调试用）
  double state_yaw() const { return x_[0]; }
  double state_pitch() const { return x_[1]; }
  double state_yaw_rate() const { return x_[2]; }
  double state_pitch_rate() const { return x_[3]; }

 private:
  void build_gain();
  double clampd(double v, double lo, double hi) const;

  MpcConfig cfg_;
  bool ready_ = false;
  // 状态：[yaw, pitch, vyaw, vpitch]
  double x_[4] = {0, 0, 0, 0};
  double u_[2] = {0, 0};
  // 增益 K：2N × 4
  std::vector<double> K_;
  int N_ = 0;
};

}  // namespace rm
