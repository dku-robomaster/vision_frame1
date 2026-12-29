// owl_detector.hpp —— 主循环默认检测器：OWL-ViT TensorRT 提案 + OpenCV 装甲板精修 + 灯条颜色分类
//
// 流程：
//   1) BGR 帧 letterbox 到 512×512（保持宽高比、RGB 归一化、0 填充）→ OWL encoder engine；
//   2) 图像侧 256 个 proposal embedding 与缓存文本 embedding 做点积 + shift/scale → sigmoid；
//      逐提示词阈值 + argmax → 反 letterbox 回原图 → 跨提示词 IoU 0.55 NMS，取前 4 个候选框；
//   3) 每个候选框内精修装甲板（移植 owl/target_refiner.py 的 armor 路径：V/W 双通道竖直开运算、
//      连通域 minAreaRect、灯条配对、数字亮度硬条件、可选亚像素）→ 灯条四角 TL→BL→BR→TR；
//   4) 采样灯条内部彩度像素按 B-R 判蓝/红：蓝 → class_id 6（BS），红 → class_id 13（RS）。
//
// 只支持 armor 模式（下游 PnP 用 132×54mm、类别颜色决定敌我）；black_rect / dot_matrix 不进主循环。
// 文本 embedding 与元数据默认放在 engine 同目录：owl_text_armor.json + owl_text_armor.bin。
// 热加载：detect() 每帧按这两个文件的 mtime+size 检测变化（含 RM_OWL_TEXT_META/_EMBED 覆盖路径），
// 重新读取并校验 mode/数量/字节数/md5 后原子替换内存配置；失败保留旧配置并打印 [owl] reload failed。
#pragma once

#include <memory>
#include <string>
#include <vector>

#include "detector.hpp"

namespace rm {

class OwlDetector : public Detector {
 public:
  OwlDetector();
  ~OwlDetector() override;
  OwlDetector(const OwlDetector&) = delete;
  OwlDetector& operator=(const OwlDetector&) = delete;

  // model_path：OWL encoder 的 TensorRT engine（如 models/encoder_512_fp16.engine）。
  // 文本 embedding / 阈值元数据从 engine 同目录读取（可用 RM_OWL_TEXT_META / RM_OWL_TEXT_EMBED 覆盖）。
  bool load(const std::string& model_path) override;
  bool ok() const override;

  std::vector<Detection> detect(const unsigned char* bgr, int width, int height,
                                int step, const DetectOptions& opt,
                                DetectTiming* timing = nullptr) override;

  const char* name() const override { return "owl_vit_opencv_armor"; }

  // 日志 / 测试用：实际加载的路径、当前生效的提示词/阈值。
  // 提示词与阈值会在 detect() 里按文件变化热重载；getter 加锁返回拷贝，避免跨线程引用悬空。
  const std::string& engine_path() const;
  const std::string& text_meta_path() const;
  const std::string& text_embed_path() const;
  std::vector<std::string> prompts() const;
  std::vector<float> thresholds() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace rm
