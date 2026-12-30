// types.h —— 检测输出 / 算法之间传递的数据契约
//
// 坐标约定（全项目统一）：
//   相机坐标系 x 向右、y 向下、z 向前（OpenCV 约定）；角度单位为度；距离单位为米。
//   关键点顺序：左上 → 左下 → 右下 → 右上（灯条四角，逆时针）。
//
// ⚠ Detection 是“检测器 → 后续所有环节”的契约（detector.hpp 有完整说明）：
//   检测器只填 pts[4] / class_id / conf / bbox；类别编号约定见下面 kClassNames。
//   换检测算法（不再用 YOLO）时改检测器实现即可，后面的 PnP/选板/EKF/弹道/
//   传输/叠加都不依赖具体检测算法，也不用改这些结构。
#pragma once

#include <array>
#include <cstdint>
#include <string>

namespace rm {

// 装甲板类别编号约定（0..13；不是 YOLO 专属，任何检测器输出 Detection 都按这张表填）；
// 现在的参考实现（trt_module）里恰好与 YOLO names 顺序一致。
//   0..6 = 蓝方：B1..B5 数字板，BO 大装甲，BS 小装甲；
//   7..13 = 红方：R1..R5 数字板，RO 大装甲，RS 小装甲。
inline constexpr int kNumClasses = 14;
inline constexpr const char* kClassNames[kNumClasses] = {
    "B1", "B2", "B3", "B4", "B5", "BO", "BS",
    "R1", "R2", "R3", "R4", "R5", "RO", "RS",
};

struct Point2f {
  float x = 0.f, y = 0.f;
};

// 我方阵营。比赛前不知道自己是红还是蓝，所以必须是运行期可切的配置项：
// 敌方装甲板 = 与我方异色的那些（打错颜色就是打自己人）。
// ⚠ 枚举值必须与 Detection::color() 的映射一致（蓝=0、红=1），
//   否则 is_enemy() 会把同色当敌方——这个坑踩过一次，R1 在「我方红」时被当成了目标。
enum class TeamColor { kBlue = 0, kRed = 1 };

inline TeamColor parse_team_color(const std::string& s) {
  return (s == "blue" || s == "B" || s == "蓝") ? TeamColor::kBlue : TeamColor::kRed;
}
inline const char* team_color_name(TeamColor c) {
  return c == TeamColor::kRed ? "红方" : "蓝方";
}

// 一次检测结果
struct Detection {
  std::array<Point2f, 4> pts{};  // 灯条四角：左上/左下/右下/右上（原图像素）
  int class_id = -1;
  float conf = 0.f;
  float bbox[4] = {0.f, 0.f, 0.f, 0.f};  // x1,y1,x2,y2（原图像素，调试用）

  bool is_small() const { return class_id >= 0 && class_id < kNumClasses &&
                                 std::string(kClassNames[class_id]).back() == 'S'; }
  int color() const {  // 0=蓝 1=红 -1=未知
    if (class_id < 0 || class_id >= kNumClasses) return -1;
    return kClassNames[class_id][0] == 'B' ? 0 : 1;
  }
  int number() const {  // 装甲板数字 0-5；小装甲记 0
    if (class_id < 0 || class_id >= kNumClasses) return -1;
    char c = kClassNames[class_id][1];
    return (c >= '0' && c <= '9') ? (c - '0') : 0;
  }
  // 是否敌方装甲板：颜色与我方相反。我方红 → 只打蓝。
  bool is_enemy(TeamColor ours) const {
    const int c = color();
    if (c < 0) return false;
    return c != static_cast<int>(ours);
  }
};

// 解算出的装甲板位姿
struct Armor {
  float pos_cam[3] = {0.f, 0.f, 0.f};  // 相机系，米
  float yaw = 0.f;                     // 度
  int id = 0;                          // 装甲板编号
  int color = -1;
  float distance = 0.f;                // 米
};

// 发给云台/电控的目标指令
//
// 角度和角速度**两组都填**，具体发哪一组由 transport.ec.output_mode 决定：
//   · output_mode: position → 用电控的位置环，发 yaw/pitch（云台自己转到位）
//   · output_mode: velocity → 用电控的速度环，发 yaw_rate/pitch_rate（云台按速度积分）
// 两组都填：角度来自弹道解算；角速度是相邻帧解算角差分低通（电控按位置环执行，速率作参考）。
// 而且真实云台两种环都可能被抓；留两组就不用为了换环回去改算法。
struct TargetCmd {
  float yaw = 0.f;             // 度，云台偏航**角度**指令
  float pitch = 0.f;           // 度，云台俯仰**角度**指令
  float yaw_rate_deg = 0.f;    // 度/秒，云台偏航角速度参考（目标角相邻帧差分低通）
  float pitch_rate_deg = 0.f;  // 度/秒，云台俯仰角速度参考（目标角相邻帧差分低通）
  float distance = 0.f;        // 米
  float omega_deg = 0.f;       // 目标角速度（deg/s，反陀螺用）
  uint8_t target_id = 255;     // 目标板编号 1-7，255=无
  uint8_t gray_flag = 0;       // 目标是不是灰板（阵亡机器人，打了也不掉血）
  uint8_t shoot_flag = 0;
  uint64_t ts = 0;             // 毫秒
};

}  // namespace rm
