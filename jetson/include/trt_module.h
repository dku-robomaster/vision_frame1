// trt_module.h —— 现役参考检测器：TensorRT 10 引擎封装 + YOLO26-pose 解码
//
// 模型输出是 [1, 30, 8400]，**不是** end2end 解码后的 [1,300,30]：
//   30 = 4 框(cx,cy,w,h) + 14 类分数 + 4×3 关键点(x,y,conf)
//   8400 = 80²+40²+20² 三个尺度的 anchor 点
// 所以和 YOLOv8-pose 一样要自己做「阈值筛选 + NMS + 坐标还原」。
//
// 这是 Detector 接口的一个实现（换检测算法时替换它，后面的 PnP/EKF/弹道/MPC/
// 传输/叠加不用改）；接口与输出契约见 detector.hpp。
#pragma once

#include <memory>
#include <string>
#include <vector>

#include "detector.hpp"

namespace rm {

// 兼容旧名字（rm_infer / trt_module.cpp 里的旧写法）；新代码用 DetectOptions/DetectTiming。
using InferOptions = DetectOptions;
using InferTiming = DetectTiming;

// letterbox 的还原参数：原图 -> 640 的缩放与左侧/顶部填充
struct LetterboxInfo {
  float scale = 1.f;
  int pad_x = 0;
  int pad_y = 0;
};

class TrtModule : public Detector {
 public:
  TrtModule() = default;
  ~TrtModule();
  TrtModule(const TrtModule&) = delete;
  TrtModule& operator=(const TrtModule&) = delete;

  // 加载 .engine（必须在目标设备上编译出来的那个）
  bool load(const std::string& engine_path) override;
  bool ok() const override { return context_ != nullptr; }

  // 输入 BGR 的 cv::Mat（内部做 letterbox + BGR→RGB + /255 + HWC→CHW）
  // 返回原图坐标系下的检测结果
  std::vector<Detection> detect(const unsigned char* bgr, int width, int height,
                                int step, const DetectOptions& opt,
                                DetectTiming* timing = nullptr) override;

  const char* name() const override { return "yolo26_trt"; }

  const std::string& input_name() const { return input_name_; }
  const std::string& output_name() const { return output_name_; }

 private:
  bool preprocess(const unsigned char* bgr, int w, int h, int step,
                  float* dst, LetterboxInfo* lb);
  std::vector<Detection> postprocess(const float* out, int num_anchors,
                                     const LetterboxInfo& lb, int img_w, int img_h,
                                     const DetectOptions& opt);

  void* runtime_ = nullptr;
  void* engine_ = nullptr;
  void* context_ = nullptr;
  void* stream_ = nullptr;
  float* dev_in_ = nullptr;
  float* dev_out_ = nullptr;
  float* host_in_ = nullptr;
  float* host_out_ = nullptr;
  int out_elems_ = 0;
  int out_channels_ = 0;   // 30
  int out_anchors_ = 0;    // 8400
  std::string input_name_, output_name_;
};

}  // namespace rm
