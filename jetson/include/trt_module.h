// trt_module.h —— TensorRT 10 引擎封装 + YOLO26-pose 解码
//
// 模型输出是 [1, 30, 8400]，**不是** end2end 解码后的 [1,300,30]：
//   30 = 4 框(cx,cy,w,h) + 14 类分数 + 4×3 关键点(x,y,conf)
//   8400 = 80²+40²+20² 三个尺度的 anchor 点
// 所以和 YOLOv8-pose 一样要自己做「阈值筛选 + NMS + 坐标还原」。
#pragma once

#include <memory>
#include <string>
#include <vector>

#include "types.h"

namespace rm {

struct InferOptions {
  float conf_thres = 0.25f;
  float iou_thres = 0.45f;
  int input_w = 640;
  int input_h = 640;
  int num_classes = kNumClasses;
};

// 一次推理的耗时统计（毫秒）
struct InferTiming {
  float pre_ms = 0.f;
  float infer_ms = 0.f;
  float post_ms = 0.f;
};

// letterbox 的还原参数：原图 -> 640 的缩放与左侧/顶部填充
struct LetterboxInfo {
  float scale = 1.f;
  int pad_x = 0;
  int pad_y = 0;
};

class TrtModule {
 public:
  TrtModule() = default;
  ~TrtModule();
  TrtModule(const TrtModule&) = delete;
  TrtModule& operator=(const TrtModule&) = delete;

  // 加载 .engine（必须在目标设备上编译出来的那个）
  bool load(const std::string& engine_path);
  bool ok() const { return context_ != nullptr; }

  // 输入 BGR 的 cv::Mat（内部做 letterbox + BGR→RGB + /255 + HWC→CHW）
  // 返回原图坐标系下的检测结果
  std::vector<Detection> detect(const unsigned char* bgr, int width, int height,
                                int step, const InferOptions& opt,
                                InferTiming* timing = nullptr);

  const std::string& input_name() const { return input_name_; }
  const std::string& output_name() const { return output_name_; }

 private:
  bool preprocess(const unsigned char* bgr, int w, int h, int step,
                  float* dst, LetterboxInfo* lb);
  std::vector<Detection> postprocess(const float* out, int num_anchors,
                                     const LetterboxInfo& lb, int img_w, int img_h,
                                     const InferOptions& opt);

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
