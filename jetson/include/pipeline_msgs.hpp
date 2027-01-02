// pipeline_msgs.hpp —— UMT 上流动的消息类型
//
// 设计：图像用 cv::Mat 在消息里传，靠 OpenCV 的引用计数共享数据，不深拷贝。
// 但**相机缓冲会被覆盖**，所以采集线程必须 clone 一次再发出去（见 pipeline_main.cpp）。
#pragma once

#include <cstdint>
#include <memory>
#include <opencv2/core.hpp>
#include <vector>

#include "detector.hpp"
#include "types.h"

namespace rm {

// 采集线程 → 检测线程
struct FrameMsg {
  cv::Mat img;                 // BGR
  uint64_t ts_ms = 0;          // 采集时刻（本机单调时钟）
  uint64_t seq = 0;
};

// 检测线程 → 预测/叠加/IO
struct DetsMsg {
  cv::Mat img;                 // 与 FrameMsg 共享（引用计数）
  std::vector<Detection> dets;
  uint64_t ts_ms = 0;
  uint64_t t_detect_end_ms = 0;
  uint64_t seq = 0;
  DetectTiming timing;
};

// 线程统计
// P8 辅助瞄准：predict 线程算出「建议发射方向」和「预测命中位置」，
// 交给 overlay 线程投影回画面画标记。
struct AssistMsg {
  bool valid = false;
  double sol_yaw = 0.0;        // 建议发射偏航（弧度，世界系）
  double sol_pitch = 0.0;      // 建议发射俯仰（弧度，世界系）
  double tgt_cam[3] = {0, 0, 0};  // 预测命中位置（相机系，米）：按 hit_time_ms 外推，含
                                  // vision+solve+comm+shoot+flight；fire_ready / will_hit 用它
  // 操作手辅助显示的预测点（相机系，米）：在上面 tgt_cam 的命中时刻上再加
  // assist.operator_reaction_ms（默认 0 → 与 tgt_cam 逐位相同）。只给操作手看的
  // 绿环/预测目标点/PC 叠加用，不改自动瞄准角、fire_ready、will_hit。
  double tgt_react_cam[3] = {0, 0, 0};
  uint64_t ts_ms = 0;
};

// 叠加线程 → 图像发送线程
// 用 shared_ptr 传，避免大图在总线里被拷来拷去（1440×1080 一张 4.6 MB）
struct CanvasMsg {
  std::shared_ptr<cv::Mat> img;   // 已经画好标记的合成画面（BGR）
  uint64_t ts_ms = 0;             // 这一帧的采集时刻
};

struct ThreadStats {
  uint64_t count = 0;
  uint64_t drop = 0;
  double t_first_ms = 0.0;
  double t_last_ms = 0.0;

  double fps() const {
    const double dt = t_last_ms - t_first_ms;
    return (count > 1 && dt > 1.0) ? (count - 1) * 1000.0 / dt : 0.0;
  }
};

}  // namespace rm
