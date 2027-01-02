// assist.hpp —— P8：辅助瞄准（ASSIST 档）的两个标记
//
// 两个标记，一个物理含义：
//
//   红十字（落点）：**当前炮口方向**打出去（枪口在相机系的位置 + 枪管方向，
//                   见 MuzzleExtrinsics），弹丸在**目标深度平面**上落到哪儿。
//                   默认外参全 0 时就是"枪口与相机同轴"：从相机光心沿光轴出发。
//                   相机系 y 向下，所以这个点总是比目标低——低多少就是"不抬枪会打偏多少"。
//
//   绿环（建议命中点）：**能命中目标的建议发射方向**打出去，弹丸在目标深度
//                   平面上穿过的点。有了延迟补偿和提前量之后，这个点落在
//                   目标的**预测位置**上，不是当前位置。
//
// 为什么用"目标深度平面"而不是"地面"：
//   地面落点需要知道相机离地多高（没装云台前量不到），而且远处目标的地面
//   落点往往在目标后面很远，画面上根本看不见。目标深度平面是自洽的：
//   两个标记在同一个平面上，差值就是需要补的抬枪量，操作手一眼能看懂。
//
// 坐标系：
//   世界系  X 右，Y 前（水平），Z 上
//   相机系  x 右，y 下，z 前（OpenCV 约定）
//   云台 yaw 绕世界 Z，pitch 抬头为正
//   裁判/图传相机系 同样 x 右、y 下、z 前，原点在裁判相机光心
#pragma once

#include <cstdint>

#include "ballistics.hpp"

namespace rm {

struct AssistMarks {
  bool valid = false;
  bool has_cross = false;   // 红十字（当前炮口方向的落点）
  bool has_ring = false;    // 绿环（建议发射方向的命中点）
  double cross_p[3] = {0, 0, 0};   // 相机系，米
  double ring_p[3] = {0, 0, 0};    // 相机系，米
  double drop_m = 0.0;      // 十字落点的相机系 y 值（米，y 向下，>0 表示低于相机光心水平面；
                            // 默认同轴外参下即相对光轴的下沉量）
  double flight_s = 0.0;    // 到目标深度平面的飞行时间
};

// 相机 → 枪口外参（对应 rm_config.yaml 的 extrinsics 段，单位 m / 度）。
//   x/y/z：枪口中心在**相机系**中的位置（x 右、y 下、z 前），米。
//   yaw_deg：枪管轴线相对相机光轴的偏航，正 = 枪口偏右。
//   pitch_deg：枪管轴线相对相机光轴的俯仰，正 = 枪口抬。
// 默认全 0 = 与旧版"枪口与相机同轴"逐位一致；填了任何一个值就生效。
// gun_camera_coaxial / calibrated 只是配置里的记录标记，不参与是否启用外参的判断。
struct MuzzleExtrinsics {
  double x = 0.0;
  double y = 0.0;
  double z = 0.0;
  double yaw_deg = 0.0;
  double pitch_deg = 0.0;
};

// 出膛前云台转动补偿（will_hit_now 用）。
// “当前实际云台角”采样后到弹丸离开枪管之间还有 ballistics.delays_ms.shoot 的延迟；
// 若云台正以角速度 ω 转动，出膛瞬间的枪管方向 ≈ 当前方向再转 ω·delay_s：
//   yaw_rate_rad_s   正 = 向右转（绕相机 y 轴，与 yaw 增大同向）
//   pitch_rate_rad_s 正 = 抬头（绕相机 x 轴，与 pitch 增大同向）
//   delay_s          从当前姿态到出膛的时间（秒），一般取 shoot_delay_ms/1000
// 全 0（默认）= 不补偿，与旧行为逐位一致。
struct GimbalLead {
  double yaw_rate_rad_s = 0.0;
  double pitch_rate_rad_s = 0.0;
  double delay_s = 0.0;
};

// 裁判/图传相机（C 板转给操作手的那路画面）的内参 + 相机→裁判相机外参。
// 对应 rm_config.yaml 的 referee_camera 段。
//   外参方向写死为：p_ref = R_ref · (p_our − C)
//     p_our：我们工业相机系中的 3D 点（米，x 右 y 下 z 前）
//     C = (x_off, y_off, z_off)：裁判相机光心在**我们相机系**中的位置（米）
//     R_ref = (Ry(yaw)·Rx(pitch)·Rz(roll))ᵀ：把"我们相机系"的向量转到"裁判相机系"
//   yaw_off_deg   正 = 裁判相机相对我们相机向右偏航（其光轴在我们系中偏向 +x）
//   pitch_off_deg 正 = 裁判相机相对我们相机向上抬（其光轴在我们系中偏向 −y）
//   roll_off_deg  正 = 裁判相机相对我们相机绕光轴顺时针转（从其 x 轴向 +y 偏）
// 默认全 0：R_ref = I、C = 0 → p_ref = p_our；内参是 1280×720 的占位值。
struct RefereeCameraConfig {
  bool calibrated = false;
  int img_w = 1280;
  int img_h = 720;
  double fx = 700.0;
  double fy = 700.0;
  double cx = 640.0;
  double cy = 360.0;
  double k1 = 0.0;
  double k2 = 0.0;
  double p1 = 0.0;
  double p2 = 0.0;
  double k3 = 0.0;
  double x_off = 0.0;        // C：裁判相机光心在我们相机系中的位置
  double y_off = 0.0;
  double z_off = 0.0;
  double yaw_off_deg = 0.0;
  double pitch_off_deg = 0.0;
  double roll_off_deg = 0.0;
};

// 世界系方向（yaw/pitch）→ 笛卡尔
void dir_world(double yaw, double pitch, double out[3]);

// 相机系里的重力矢量（g_vec = R_cw · (0,0,-g)）
void gravity_in_camera(double yaw, double pitch, double g, double out[3]);

// 世界系方向 → 当前相机姿态下的相机系方向
void world_to_cam(double yaw_c, double pitch_c, const double dir_w[3], double out[3]);

// 相机系里从 start_p 发射（初速 v0·dir_cam），求与平面 z = z_plane 的交点。
// 弹道模型与 P6 完全一致：a = -k1·|v|·v + g_cam，RK4 积分。
// start_p == nullptr 时从原点发射（旧行为）。start_p 是枪口位置（相机系，米）。
bool simulate_to_plane(const double dir_cam[3], const double g_cam[3], double z_plane,
                       const BallisticsConfig& cfg, double out_p[3],
                       double* out_flight_s = nullptr, const double* start_p = nullptr);

// 枪管方向（相机系单位向量）：相机 z 轴先绕相机 x 轴（右）抬 pitch_deg，
// 再绕相机 y 轴（下）向右偏 yaw_deg。与 MuzzleExtrinsics 的符号约定一致。
void muzzle_dir_camera(double yaw_deg, double pitch_deg, double out[3]);

// 算两个标记。
//   cur_yaw/cur_pitch：当前云台姿态（也是相机姿态）
//   sol_yaw/sol_pitch：建议发射姿态（弹道解算 + 延迟补偿后的结果）
//   tgt_cam：目标在相机系的位置（米）
//   muzzle：相机→枪口外参；默认全 0 = 旧版同轴行为（逐位一致）
AssistMarks compute_marks(double cur_yaw, double cur_pitch, double sol_yaw,
                           double sol_pitch, const double tgt_cam[3],
                           const BallisticsConfig& cfg,
                           const MuzzleExtrinsics& muzzle = MuzzleExtrinsics{});

// 当前开火会不会命中（vision_to_ec.fire_ready 与 assist_to_ec.will_hit 共用的几何判据）。
//   cur_yaw/cur_pitch：当前实际云台角（电控回传的 gun_yaw_deg/gun_pitch_deg，弧度；
//                       拿不到实测角时调用方可传当前下发的指令角）
//   sol_yaw/sol_pitch：弹道解算给出的建议发射角（弧度，与 compute_marks 同域）
//   tgt_cam：目标预测命中位置（当前相机系，米；预测时刻已含 vision+solve+comm+shoot+flight）
//   muzzle：相机→枪口外参（与 compute_marks 同一套；默认全 0 = 同轴，与旧版逐位一致）
//   lead  ：出膛前云台转动补偿（默认全 0 = 不补偿）。非零时把枪管方向（及枪口偏移）
//           在当前相机系里再转 R(ω·delay_s)：云台右转时出膛点偏右、抬头时偏上；
//           重力仍用当前姿态，弹道仍求到目标深度平面 z = tgt_cam[2]，再与 tgt_cam 比。
//           它只补“当前角→出膛”这段的枪管转动；目标在 vision+solve+comm+shoot+flight
//           内的移动已由调用方通过 predict_armor_at(t_ms) 外推进 tgt_cam。
// 模型与 compute_marks 的红十字相同：用当前炮口方向发射，弹道在目标深度平面的落点为
// cross_p；当 cross_p 与 tgt_cam 的横向偏差 |dx| ≤ half_w 且纵向偏差 |dy| ≤ half_h
// （目标装甲板半宽/半高，米）时判定“按当前姿态开火会命中”。
// 只是几何判定：不含热量、卡弹、扳机等电控状态，也不含操作手反应时间。
bool will_hit_now(double cur_yaw, double cur_pitch, double sol_yaw, double sol_pitch,
                  const double tgt_cam[3], const BallisticsConfig& cfg,
                  double half_w, double half_h,
                  const MuzzleExtrinsics& muzzle = MuzzleExtrinsics{},
                  const GimbalLead& lead = GimbalLead{});

// 相机系的点 → 像素坐标（用内参 fx/fy/cx/cy + 畸变 k1..k3）。
// overlay 画标记、调试通道发像素坐标都用它，两边算出来的一定一致。
// ⚠ OpenCV 4.8 的 projectPoints 有两个坑（assist_test.cpp 里有探测过程）：
//   1) 输出必须用 vector<cv::Point2d>；给 vector<Point2f> 会直接抛
//      "mtype == type0 ... in function create"。
//   2) 物点要用 1×3 的 CV_64F（不是 CV_64FC3）。
bool project_to_pixel(double fx, double fy, double cx, double cy, const double d[5],
                      const double pc[3], double* px, double* py);

// 我们相机系 3D 点 → 裁判/图传相机系 3D 点：
//   p_ref = R_ref · (p_our − C)，R_ref = (Ry(yaw)·Rx(pitch)·Rz(roll))ᵀ
//   C = (cam.x_off, cam.y_off, cam.z_off)，角度取 cam.*_off_deg。
void our_to_referee_camera(const double p_our[3], const RefereeCameraConfig& cam,
                           double out_ref[3]);

// 我们相机系 3D 点 → 裁判相机像素（先 our_to_referee_camera，再用裁判内参/畸变
// project_to_pixel）。p_ref 在裁判相机后方（z <= 0.05 m）或 projectPoints 失败返回 false。
// 只做几何投影，不判断像素是否落在裁判画面内。
bool project_to_referee_pixel(const double p_our[3], const RefereeCameraConfig& cam,
                              double* px, double* py);

}  // namespace rm
