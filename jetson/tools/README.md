# jetson\tools —— 板端工具

`uart_probe.py` 只读探测串口上有没有视觉链路的帧，辅助确认接线、端口和波特率。它在 Jetson 上直接运行（默认尝试 `/dev/ttyTHS1`、`/dev/ttyTHS2`、`/dev/ttyUSB0`），不在 PC 上跑。

```bash
python3 jetson/tools/uart_probe.py
python3 jetson/tools/uart_probe.py --port /dev/ttyTHS1 --seconds 3
```

## OWL 三目标提示词工具（入口：rm_config.yaml，改完需重启）

主循环支持三个检测目标：`armor`（装甲板）、`green_tape`（绿色电工胶带目标，132×54 mm）、`dot_matrix`（LED 点阵屏）。`config/rm_config.yaml` 的 `model` 段按目标分组：`prompt_mode`（默认检测目标，当前 `dot_matrix`）、`prompt`（当前目标挂载该组第几条，0 开始）、`thresholds.<target>`（armor 0.060 / green_tape 0.020 / dot_matrix 0.050；green_tape 用 ROI OWL prompt `a green tape board` 最大 sigmoid ≥ max(0.020, conf_thres) 确认，conf 输出几何质量分）、`prompts.<target>`（提示词列表，顺序 = `models/owl_text_<target>.bin` 的行）。实际阈值 = `max(thresholds[target], model.conf_thres)`，`conf_thres` 默认 0.02（armor/dot_matrix 实际阈值仍 0.060/0.050 不变；green_tape 实际阈值 max(0.020, 0.02)=0.020）。`OwlDetector::load()` 启动时读一次，运行中不热加载；改 yaml 后重启 `rm_pipeline` / `rm_infer` 生效。

目标选择优先级：命令行 `--target armor|green_tape|dot_matrix`（`rm_pipeline` / `rm_infer` / `rm_owl_detector_test`）> 环境变量 `RM_OWL_TARGET` > YAML `model.prompt_mode`；提示词索引 `--prompt-index N` > `RM_OWL_PROMPT_INDEX` > YAML `model.prompt`。armor / green_tape 各 1 条，dot_matrix 2 条（row0 Blue / row1 Red，按我方阵营自动切行，Q=1 只启用一行）。当前词表：armor 1 条 `a glowing robot vehicle in a competition`（0.060）；green_tape 1 条 `a green tape board`（0.020）；dot_matrix 2 条（蓝 `center badge colored led armor panel showing emitting a blue 3`、红 `a glowing bright red armor box with the number 3 in red lights`，0.050）。检测路径：`armor` / `dot_matrix` 走 OWL-ViT TensorRT 评分框选 + OpenCV 框内精修；`dot_matrix` 颜色候选（0.5× 缩略图初筛 + 原图 ROI 结构初筛，`find_led_square_candidates`，严格为空走 relaxed fallback）→ `choose_led_focus` 裁 4× ROI → OWL-ViT 评分框选 → `refine_led_square_in_box`（minAreaRect 初值 + 亮环边线 TLS 亚像素拟合）精修 → 每帧 OWL 实测再入 `PlateTracker` 多板跟踪/ROI 恢复（`RM_DOT_TRACK=0` 回退）→ 按 `led_color` 输出蓝屏 BS(6) / 红屏 RS(13)（旧 `find_panel_scaled` 路径不带颜色时回退当前提示词行）；`green_tape` 由 `include/green_tape_detector.hpp` 的 `rm::green_tape::detect()` 做 HSV 几何候选（绿色 mask→连通域→四边形门槛→粘连胶带卷剥离→凸包边线 TLS 亚像素拟合，top-1），再以候选 bbox 中心裁 3.5× 正方形 ROI（≥64、≤min(W,H)、越界平移回图内）resize 512 送 OWL-ViT，用当前 prompt `a green tape board` 最大 sigmoid 分数门控（实际阈值 max(0.020, 0.02)=0.020）通过才输出，固定 6=BS、conf=几何质量分；分数不足返回空。`green_tape` 只允许运行模式 `test`，`--mode stream|competition|bench` 下会在打开相机/引擎前报错并非零退出；`armor` 按颜色输出 6=BS / 13=RS（未知丢弃）。检测器输出后完整管线按 class 颜色与所选阵营 `is_enemy` 过滤/映射（`green_tape` 颜色无关跳过）。2027 年方形 LED 点阵屏聚焦通道由 `target_filter.targets.<armor|dot_matrix>.led_square: true` 直接开关，不按 prompt 行号门控。

在 Jetson `~/rm_vision/jetson` 下（需要 python3 + PyYAML；改词/阈值还需要 torch + transformers + 缓存的 `google/owlvit-base-patch32`）：

```bash
./set_prompt.sh --show                                      # 只读：当前 mode/prompt/文本/阈值 + 三目标 json/bin md5 一致性
./set_prompt.sh --target green_tape "a green tape board" --threshold 0.020   # 写 prompts.green_tape / thresholds.green_tape 并重生成 owl_text_green_tape.{bin,json}
./set_prompt.sh --target dot_matrix --file prompts.txt      # 每行一条，# 后为注释；写 dot_matrix 组（2 条）
./set_prompt.sh --target dot_matrix --select 1              # 只改 yaml model.prompt（启动初始行，不重生成）
./set_prompt.sh --target green_tape --threshold 0.020       # 只改该目标阈值（yaml + json thresholds，bin 不变）
```

`set_prompt.sh` 是 `python3 tools/owl_prompt.py "$@"` 的包装；省略 `--target` 时写当前目标 `model.prompt_mode`。常用选项：`--target`、`--config`（默认 `../config/rm_config.yaml`）、`--select N`、`--threshold`（须在 (0,1)，默认沿用 `thresholds.<target>`）、`--prompt`（可重复）/`--file`、`--out-dir`（默认 `../models`）、`--show`。写 prompts 时先校验 token（每条含首尾 ≤16）与 YAML，再原子更新 `owl_text_<target>.bin` → `.json` → `rm_config.yaml`（只改 `model` 段对应目标键）；`--select N` 只改 yaml 的 `model.prompt`。

`python3 tools/gen_owl_text_embed.py [--target armor|green_tape|dot_matrix|all] [--config config/rm_config.yaml] [--out-dir models] [--force]`：默认 `--target all`，读 yaml 的 `model.prompts.<target>` 与 `model.thresholds.<target>`，生成 `owl_text_<target>.bin`（`[Q,512]` float32 行主序）+ `owl_text_<target>.json`（`mode=<target>`、`prompts`、`thresholds`、`embed_md5`、`max_area_frac`，armor 0.62 / green_tape 0.60 / dot_matrix 0.90；`nms_iou` 0.55、`min_box_px` 16、`max_props` 4、`max_targets` 6、`subpixel` false）。已有 json/bin 与 YAML 一致时跳过；只改阈值时仅同步 json（bin 不重算）；提示词变化才重算 embedding（保留已有 json 的 nms/面积/框数等参数）。json 的 `mode` 与 `prompts` 必须与目标/YAML 对应组一致，检测器启动时校验行数/`embed_md5`/阈值范围，不一致会明确报错并提示重新生成；当前 dot_matrix `embed_md5=514be2697b75f2ad88973f7c0fc96953`（2 行；其余以各 json 为准）。

验收：蓝方 `./build/rm_owl_detector_test --target dot_matrix --our-color red --image <蓝方抽帧.jpg> --iters 5`（自动 row0）；红方 `--our-color blue`（row1）；`--prompt-index 0/1` 固定行；`--target green_tape --image <图> --iters 10`；`--target armor --image <图> --iters 10`；`--image-dir <目录>` 批量逐帧输出。启动日志打印 target/mode/prompt_index/prompt_total/prompt_selected/threshold/md5/led_square；当前 models：armor 1 行、green_tape 1 行、dot_matrix 2 行（0=Blue / 1=Red）。

板卡部署、上传、探测环境这些从 PC 触发的脚本在 `pc\deploy\`，不要和板端脚本混在一起。其它板端运行代码在 `jetson\src`、`include`、`config`。
