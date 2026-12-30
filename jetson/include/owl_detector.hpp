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
// 提示词与选择只在 load() 时从 rm_config.yaml 的 model.prompt_mode/prompts/prompt/prompt_threshold
// 读取（YAML 路径可用 RM_OWL_CONFIG 覆盖，默认 config/rm_config.yaml，相对启动 cwd）；
// 主循环只挂载 prompts[prompt] 一条，使用 bin 第 prompt 行 embedding。改 YAML 后需重启程序生效。
// json 只提供 embed_file/embed_dim/md5/nms/面积/框数等参数，其 prompts 必须与 YAML 完全一致。
// 运行中不热加载 prompts/阈值（json/bin 变化也要重启后生效）。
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
  // 提示词/选择/阈值读 RM_OWL_CONFIG（默认 config/rm_config.yaml）；文本 embedding 与元数据
  // 从 engine 同目录读取（可用 RM_OWL_TEXT_META / RM_OWL_TEXT_EMBED 覆盖）。
  bool load(const std::string& model_path) override;
  bool ok() const override;

  std::vector<Detection> detect(const unsigned char* bgr, int width, int height,
                                int step, const DetectOptions& opt,
                                DetectTiming* timing = nullptr) override;

  // ---- 异步流水接口（主循环用）：CPU 预处理/后处理与 GPU 推理重叠，结果顺序不变 ----
  // submit_async：预处理后用当前 CUDA stream 入队 H2D → TensorRT → D2H，立刻返回。
  //   调用方必须保证 bgr 在对应 collect_async() 返回前保持有效（后处理还会读原图）；
  //   最多 2 帧在途（双 host 槽），满了返回 false。不要和同一实例上的同步 detect() 混用。
  // is_ready_async：最早提交的一帧 GPU 是否已完成（不阻塞）。
  // collect_async：按提交顺序（FIFO）等最早一帧完成，做后处理并返回该帧结果；
  //   timing->infer_ms 是该帧在 GPU 上的 H2D+推理+D2H 区间（CUDA event 计时，不含排队）。
  bool submit_async(const unsigned char* bgr, int width, int height, int step,
                    const DetectOptions& opt);
  bool is_ready_async() const;
  std::vector<Detection> collect_async(DetectTiming* timing = nullptr);

  const char* name() const override { return "owl_vit_opencv_armor"; }

  // 日志 / 测试用：实际加载的路径、YAML 选择与当前生效的单条提示词/阈值。
  // 只在 load() 时写入，运行中不变；getter 加锁返回拷贝。
  const std::string& config_path() const;
  const std::string& prompt_mode() const;
  int prompt_index() const;
  int prompt_count() const;
  float prompt_threshold() const;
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
