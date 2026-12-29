// assist.hpp —— P8：辅助瞄准（ASSIST 档）的两个标记
//
// 两个标记，一个物理含义：
//
//   红十字（落点）：**当前炮口方向**（相机光轴，枪口与相机同轴）打出去，
//                   弹丸在**目标深度平面**上落到哪儿。相机系 y 向下，
//                   所以这个点总是比目标低——低多少就是"不抬枪会打偏多少"。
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
  double drop_m = 0.0;      // 十字相对光轴的下沉量（米，>0 表示低于光轴）
  double flight_s = 0.0;    // 到目标深度平面的飞行时间
};

// 世界系方向（yaw/pitch）→ 笛卡尔
void dir_world(double yaw, double pitch, double out[3]);

// 相机系里的重力矢量（g_vec = R_cw · (0,0,-g)）
void gravity_in_camera(double yaw, double pitch, double g, double out[3]);

// 世界系方向 → 当前相机姿态下的相机系方向
void world_to_cam(double yaw_c, double pitch_c, const double dir_w[3], double out[3]);

// 相机系里从原点发射（初速 v0·dir_cam），求与平面 z = z_plane 的交点。
// 弹道模型与 P6 完全一致：a = -k1·|v|·v + g_cam，RK4 积分。
bool simulate_to_plane(const double dir_cam[3], const double g_cam[3], double z_plane,
                       const BallisticsConfig& cfg, double out_p[3],
                       double* out_flight_s = nullptr);

// 算两个标记。
//   cur_yaw/cur_pitch：当前云台姿态（也是相机姿态，枪口与相机同轴）
//   sol_yaw/sol_pitch：建议发射姿态（弹道解算 + 延迟补偿后的结果）
//   tgt_cam：目标在相机系的位置（米）
AssistMarks compute_marks(double cur_yaw, double cur_pitch, double sol_yaw,
                           double sol_pitch, const double tgt_cam[3],
                           const BallisticsConfig& cfg);

// 当前开火会不会命中（assist_to_ec.will_hit 的判据）。
//   cur_yaw/cur_pitch：当前实际云台角（电控回传的 gun_yaw_deg/gun_pitch_deg，弧度；
//                       拿不到实测角时调用方可传当前下发的指令角）
//   sol_yaw/sol_pitch：弹道解算给出的建议发射角（弧度，与 compute_marks 同域）
//   tgt_cam：目标预测命中位置（当前相机系，米）
// 模型与 compute_marks 的红十字相同：用当前炮口方向（相机光轴）发射，弹道在
// 目标深度平面 z = tgt_cam[2] 的落点为 cross_p；当 cross_p 与 tgt_cam 的
// 横向偏差 |dx| ≤ half_w 且纵向偏差 |dy| ≤ half_h（目标装甲板半宽/半高，米）时
// 判定“按当前姿态开火会命中”。只是几何判定，不含热量、卡弹、扳机等电控状态。
bool will_hit_now(double cur_yaw, double cur_pitch, double sol_yaw, double sol_pitch,
                  const double tgt_cam[3], const BallisticsConfig& cfg,
                  double half_w, double half_h);

// 相机系的点 → 像素坐标（用内参 fx/fy/cx/cy + 畸变 k1..k3）。
// overlay 画标记、调试通道发像素坐标都用它，两边算出来的一定一致。
// ⚠ OpenCV 4.8 的 projectPoints 有两个坑（assist_test.cpp 里有探测过程）：
//   1) 输出必须用 vector<cv::Point2d>；给 vector<Point2f> 会直接抛
//      "mtype == type0 ... in function create"。
//   2) 物点要用 1×3 的 CV_64F（不是 CV_64FC3）。
bool project_to_pixel(double fx, double fy, double cx, double cy, const double d[5],
                      const double pc[3], double* px, double* py);

}  // namespace rm
