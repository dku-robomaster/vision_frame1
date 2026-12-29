// detector.hpp —— 检测模块的对外契约（检测算法 ↔ 后面的所有环节）
//
// 后面的所有环节（aimer 的 PnP/选板、EKF、弹道、MPC、辅助标记、io/transport、
// overlay）只依赖这里的 Detector 接口和 types.h 的 Detection 数据，不依赖任何
// 具体检测算法。当前默认实现是 owl_detector.cpp 的 OWL-ViT 提案 + OpenCV 装甲板精修；
// 旧的 YOLO26-pose + TensorRT（trt_module.cpp 的 TrtModule）保留作参考/显式回退。
//
// 以后换检测算法时：
//   1) 新写一个类实现 Detector：detect() 把一帧 BGR 图变成原图坐标系下的
//      std::vector<Detection>；
//   2) 改 owl_detector.cpp 里的 make_default_detector() 让它返回新检测器
//      （同时在 CMakeLists.txt 的 SRC_DETECTION 里加入/替换实现源文件）；
//   pipeline_main.cpp 后面的所有线程一行都不用改。
//
// 检测输出契约（Detection，定义在 types.h）：
//   pts[4]   ：装甲板灯条四角，原图像素坐标，顺序 左上 → 左下 → 右下 → 右上；
//   class_id ：装甲板类别编号 0..13（约定见 types.h：0..6 蓝方、7..13 红方；
//              同组内 0..4 = 数字 1..5 板，5 = 大装甲 BO/RO，6 = 小装甲 BS/RS）；
//   conf     ：置信度 0..1；
//   bbox     ：x1,y1,x2,y2（原图像素；只给调试/叠加画框用，可为全 0）。
// 检测器只负责“图像 → Detection 列表 + 可选耗时统计”，不做颜色过滤、PnP、选板、
// EKF、弹道、控制或通信。
#pragma once

#include <memory>
#include <string>
#include <vector>

#include "types.h"

namespace rm {

// 一次检测的耗时统计（毫秒）；与具体检测算法无关。
struct DetectTiming {
  float pre_ms = 0.f;
  float infer_ms = 0.f;
  float post_ms = 0.f;
};

// 检测器公共参数（各实现可按需解释/忽略）。
struct DetectOptions {
  float conf_thres = 0.25f;
  float iou_thres = 0.45f;
  int input_w = 640;
  int input_h = 640;
  int num_classes = kNumClasses;
};

// 检测器抽象接口。一个实例只由检测线程独占使用。
class Detector {
 public:
  virtual ~Detector() = default;
  // 加载模型 / 初始化。model_path 的含义由实现决定（参考实现是 TensorRT .engine）。
  virtual bool load(const std::string& model_path) = 0;
  virtual bool ok() const = 0;
  // 输入 BGR 原图（bgr/width/height/step），输出原图坐标系下的检测结果。
  virtual std::vector<Detection> detect(const unsigned char* bgr, int width, int height,
                                        int step, const DetectOptions& opt,
                                        DetectTiming* timing = nullptr) = 0;
  // 实现名（日志 / 排查用）。
  virtual const char* name() const = 0;
};

// 当前工程默认检测器：OWL-ViT TensorRT 提案 + OpenCV 装甲板精修（见 owl_detector.cpp）。
// 换检测算法时只需要改这个工厂的返回值（和对应的 CMake 源文件）。
std::unique_ptr<Detector> make_default_detector();

}  // namespace rm
