// aimer.hpp —— P5：PnP + 最近目标选择（"打哪块板"）
//
// 分工：
//   solve_armor_pnp   4 个灯条角点 → 相机系位姿（OpenCV solvePnP，IPPE 优先）
//   Aimer::step       敌方检测全部 PnP → 选离相机最近的一块 → EKF → 输出 TargetDecision
//
// 选板规则（多目标）：
//   ① 只考虑**敌方颜色**的板（我方阵营 cfg_.ours 运行期可切；我方红 → 只打蓝）
//   ② 每个敌方检测都做 PnP（保留尺寸/位姿过滤）；同色检测在这里直接跳过，不做 PnP
//   ③ 从 PnP 成功的候选里选**离相机最近**的一块（tvec 欧氏距离 depth 最小），
//      每帧按最近距离重新确定，不设正对度/确认帧/驻留滞回；切换走 lock_to 记日志
//   ④ 只有最近目标的观测喂 EKF 并进入输出；其它 PnP 目标不更新滤波器状态
//   ⑤ 丢目标后继续用上次锁定的 class 外推 **extrapolate_frames** 帧；超过就 reset 并判无效
//   ⑥ 被击打变灰的板不追（hit 标志由上层给，当前检测器没有这个能力，先留接口）
#pragma once

#include <string>
#include <vector>

#include "armor_filter.hpp"
#include "config.hpp"
#include "predictor.hpp"
#include "types.h"

namespace rm {

struct AimerConfig {
  // 相机内参（与 pc\camera\camera-param.yml 保持一致）
  double fx = 2518.2860, fy = 2333.8585, cx = 429.7546, cy = 831.3437;
  double k1 = 0.11806, k2 = -0.54834, p1 = 0.05290, p2 = -0.05489, k3 = 1.23564;
  // 物点（米）：132 × 54 mm 灯条矩形
  double armor_half_w = 0.066, armor_half_h = 0.027;
  // 按真实装甲尺寸筛误检（容差来自训练集实测，见 armor_filter.hpp）
  ArmorFilterConfig filter;
  // 我方阵营（set_ours 可在运行期按电控回传更新）
  TeamColor ours = TeamColor::kRed;
  // 旧版选板滞回参数：选择已改为按 PnP 距离取最近，保留字段仅兼容现有配置与调用方
  float switch_deg = 8.f;         // 已不参与选板
  int confirm_frames = 2;         // 已不参与选板
  int min_dwell_frames = 3;      // 已不参与选板
  int extrapolate_frames = 10;    // 丢目标后外推多少帧
  int lead_ms = 30;               // 打提前量：预测量取多少毫秒后
  // EKF 参数
  PredictorConfig pred;
};

// 从统一配置文件（rm_config.yaml）读参数。
// 内参在 intrinsics 段、物点在 armor 段、aimer 段（外推帧数等；旧选板阈值仍读取兼容）、
// EKF 噪声在 ekf 段。
AimerConfig load_aimer_config(const cfg::Config& c);

// 一次带类别的观测
struct MeasArmor {
  ArmorObs obs;          // EKF 要的部分（位置 + 朝向角）
  float pos[3] = {0};    // 板心（相机系，米，PnP 平移向量 tvec）
  float depth = 0.f;     // 板心到相机中心的欧氏距离（米，||tvec||），选最近目标比较它
  float face_rad = 0.f;  // 板法线与视线的夹角，0 = 正对
  int class_id = -1;
  float conf = 0.f;
  bool hit = false;      // 被击打变灰（当前检测器未提供，留接口）
};

// 灯条四角 → 位姿。成功返回 true，观测填进 out
bool solve_armor_pnp(const Detection& det, const AimerConfig& cfg, MeasArmor* out);

struct TargetDecision {
  bool valid = false;       // 有没有可打目标（false = 该回中）
  int class_id = -1;
  char name[4] = {0};
  float center[3] = {0};    // 车心（相机系）
  float armor[3] = {0};     // **预测后**的板心（打提前量用这个）
  float omega_deg = 0.f;    // 转速估计（反陀螺）
  float distance = 0.f;     // 到板心距离
  int hold_frames = 0;      // 丢目标后外推了几帧
  bool switched = false;    // 本帧是否切换了锁定目标（含首次锁定）
  int n_obs = 0;            // 本帧 PnP 成功的敌方目标数（多目标全部解算，仅最近者进 EKF）
};

class Aimer {
 public:
  explicit Aimer(const AimerConfig& cfg);
  TargetDecision step(const std::vector<Detection>& dets, uint64_t ts_ms);
  // 运行期更新我方阵营（每帧可由上层调用）；阵营确实变化时清空锁定与 EKF，
  // 避免把已变成我方的旧目标继续外推或输出。
  void set_ours(TeamColor c);
  const SpinningTargetEkf& ekf() const { return ekf_; }
  // 把当前锁定板外推到 t_ms 毫秒后的相机系位置（P6 延迟补偿用）
  bool predict_armor_at(double t_ms, float out[3]) const;
  int locked() const { return locked_class_; }
  void lock_to(int class_id, float face_deg, float dist_m, const char* reason);

  // 输入帧尺寸和标定尺寸不一致时，按比例缩放内参（fx/fy/cx/cy 同乘一个系数）。
  // 用途：拿一段别的分辨率/别的相机的视频跑管线时，至少让几何是自洽的。
  // ⚠ 只有**同一颗镜头**换个分辨率时这个缩放才是对的；换镜头（视角不同）就不准了，
  //    调用方要自己判断能不能用。
  void scale_intrinsics(double s);
  const AimerConfig& config() const { return cfg_; }

 private:
  AimerConfig cfg_;
  SpinningTargetEkf ekf_;
  int locked_class_ = -1;
  int lost_ = 0;
};

}  // namespace rm
