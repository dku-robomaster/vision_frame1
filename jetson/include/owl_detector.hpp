// owl_detector.hpp —— 主循环默认检测器：OWL-ViT TensorRT 提案 + OpenCV 三目标框内精修
//
// 流程：
//   1) BGR 帧 letterbox 到 512×512（保持宽高比、RGB 归一化、0 填充）→ OWL encoder engine；
//   2) 图像侧 256 个 proposal embedding 与缓存文本 embedding 做点积 + shift/scale → sigmoid；
//      逐提示词阈值 + argmax → 反 letterbox 回原图 → 跨提示词 IoU 0.55 NMS，取前 4 个候选框；
//   3) 每个候选框内按当前目标精修（移植 owl/target_refiner.py）：
//        armor      — 灯条配对 + 灯条颜色分类：蓝 → 6（BS），红 → 13（RS），未知丢弃；
//        dot_matrix — 按 LED 颜色分类：蓝屏 → 6（BS），红屏 → 13（RS）。暗底 LED 方屏走
//                     led_square+contour（含断环兜底），颜色取方框内实测主导色；旧的彩色高饱和
//                     面板（_find_panel_scaled）不带颜色时回退到当前生效提示词行
//                     （row 0=Blue → BS，row 1=Red → RS）；
//        green_tape — 绿色电工胶带目标：不走框内精修，也不依赖 OWL 分数；postprocess 直接调用
//                     green_tape_detector.hpp 的全图绿色 mask → 连通域 → 凸包 4 点近似，取绿色
//                     面积最大的 1 个候选，不做颜色分类，固定 → 6（BS）（与红蓝无关），
//                     conf=clamp(几何 score 0.80~1.0)；
//   4) 输出四角 TL→BL→BR→TR，bbox 为四角外接框，conf=clamp(refine score)。
//
// 检测目标 target ∈ {armor, green_tape, dot_matrix}：
//   默认读 rm_config.yaml 的 model.prompt_mode，RM_OWL_TARGET（pipeline/rm_infer/test 的 --target）覆盖；
//   提示词组取 model.prompts.<target>，阈值取 model.thresholds.<target>，索引取 model.prompt
//   （RM_OWL_PROMPT_INDEX 覆盖）。每帧只把当前生效的一行送 OWL（Q=1）。
//   组大小固定：armor / green_tape 必须恰好 1 条（只有索引 0）；dot_matrix 必须恰好 2 条，
//   约定 0 = Blue LED（我方红方时检测敌方蓝方），1 = Red LED（我方蓝方时检测敌方红方）。
//   rm_pipeline 在自动模式下由 detection 线程按 g_our_color 同步调用 set_active_prompt_row() 切行；
//   显式 --prompt-index / RM_OWL_PROMPT_INDEX 时固定该行，不随阵营切换。
//   文本 embedding 与元数据按目标取 engine 同目录的 owl_text_<target>.json + .bin；
//   json 提供 mode/embed_file/embed_dim/md5/nms/面积/框数等参数，其 mode 与 prompts 必须与所选目标/YAML 一致。
// YAML 路径可用 RM_OWL_CONFIG 覆盖（默认 config/rm_config.yaml，相对启动 cwd）。改 YAML 后需重启程序生效，
// 运行中不热加载 prompts/阈值（json/bin 变化也要重启后生效）。
// 注意：green_tape（绿色电工胶带测试目标）只允许在 test 运行模式下启用——这条规则由 rm_pipeline 在打开相机/引擎前校验。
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

  // 同步切换当前生效的提示词行（0 起，< prompt_count()）。
  // 从 load() 时已校验的完整 [Q,512] embedding 表取第 row 行、重算 L2 归一化 te_norm；
  // 只允许由调用 detect()/submit_async()/collect_async() 的同一个 detection 线程调用，
  // 且调用方应先收完在途帧（避免上一帧用新行解码）。越界/未加载返回 false。
  // dot_matrix 行约定：0=Blue（我方红→敌方蓝），1=Red（我方蓝→敌方红）。
  bool set_active_prompt_row(int row);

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

  // 名字沿用旧值，兼容既有脚本/日志匹配；实际目标见 prompt_mode()。
  const char* name() const override { return "owl_vit_opencv_armor"; }

  // 日志 / 测试用：实际加载的路径、YAML 选择与当前生效的单条提示词/阈值。
  // active_prompt 可在运行中由 set_active_prompt_row() 切换；getter 返回当前值。
  const std::string& config_path() const;
  const std::string& prompt_mode() const;   // 当前检测目标：armor / green_tape / dot_matrix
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
