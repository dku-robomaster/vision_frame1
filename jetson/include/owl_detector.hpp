// owl_detector.hpp —— 主循环默认检测器：OWL-ViT TensorRT 提案 + OpenCV 三目标框内精修
//
// 流程：
//   1) BGR 帧 letterbox 到 512×512（保持宽高比、RGB 归一化、0 填充）→ OWL encoder engine；
//   2) 图像侧 256 个 proposal embedding 与缓存文本 embedding 做点积 + shift/scale → sigmoid；
//      逐提示词阈值 + argmax → 反 letterbox 回原图 → 跨提示词 IoU 0.55 NMS，取前 4 个候选框；
//   3) 每个候选框内按当前目标精修（移植 owl/target_refiner.py）：
//        armor      — 灯条配对 + 灯条颜色分类：蓝 → 6（BS），红 → 13（RS），未知丢弃；
//        dot_matrix — OWL 主检测路线保留：颜色候选 → 4×ROI → OWL 评分框选 → 框内 LED 方屏精修
//                     （亮环外沿，严格轮廓路径升级为 TLS 亚像素边线拟合，断环兜底保留），颜色取
//                     实测主导色：蓝屏 → 6（BS），红屏 → 13（RS）；旧的彩色高饱和面板
//                     （_find_panel_scaled）不带颜色时回退到当前生效提示词行（row 0=Blue → BS，
//                     row 1=Red → RS）。每帧 OWL 实测再送入 plate_tracker.hpp 的 PlateTracker
//                     （每色多板假设/四槽环/遮挡 ROI 局部搜索恢复，恢复解 conf≤0.48；恢复只用
//                     led_square 局部候选 + 颜色支撑核实，不替换 OWL 全帧主检测；纯预测不输出）。
//                     RM_DOT_TRACK=0 回退旧单帧 OWL 输出；
//        green_tape — 绿色电工胶带目标：HSV 几何候选（green_tape_detector.hpp：绿色 mask → 连通域
//                     → 四边形门槛 → 粘连胶带卷剥离 → 凸包边线 TLS 亚像素拟合 → 四角复验 →
//                     矩形约束边线拟合（RANSAC 边线 + 对边软平行 + 边线交点四角，失败回退旧法/粗四角）
//                     → 四角复验（内角∈[50°,130°]、最短边≥40 px、面积≥max(2000 px²,0.12% 整图)）→
//                     quad 内颜色/材质门（严格绿占比≥0.62 且 G−R 均值≥24.0，拒失焦彩边/反光渐变））
//                     → 以候选 bbox 中心裁
//                     3.5× 正方形 ROI（≥64、≤min(W,H)、越界平移回图内）→ resize 512 送 OWL →
//                     当前 prompt row0 "a green tape board" 在 256 proposal 上的最大 sigmoid ≥
//                     max(thresholds.green_tape, DetectOptions.conf_thres) 才确认通过 → 输出该
//                     候选；不做颜色分类，固定 → 6（BS），conf=clamp(几何质量分)。分数不足（胶带卷/
//                     背景/非目标绿物）返回空。同步 detect() 与异步 submit/collect 均生效（异步在
//                     submit 阶段算一次候选并缓存到双槽，collect 后处理复用）；green_tape 输出再做
//                     轻量时序：同位置帧间 α=0.65 加权平滑，位置跳变需连续 2 帧确认，连续 3 帧
//                     无候选重置；reset_tracking() 清零（逐图测试每张独立首帧直接输出）；
//   4) 输出四角 TL→BL→BR→TR，bbox 为四角外接框，conf=clamp(refine/几何 score)。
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

  // dot_matrix 时序跟踪器清零：仅测试/批量互不相关图片时用来隔离历史假设与环模型；
  // 主循环不调用（连续视频帧需要保留时序状态）。
  void reset_tracking();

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
