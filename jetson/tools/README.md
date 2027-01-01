# jetson\tools —— 板端工具

`uart_probe.py` 只读探测串口上有没有视觉链路的帧，辅助确认接线、端口和波特率。它在 Jetson 上直接运行（默认尝试 `/dev/ttyTHS1`、`/dev/ttyTHS2`、`/dev/ttyUSB0`），不在 PC 上跑。

```bash
python3 jetson/tools/uart_probe.py
python3 jetson/tools/uart_probe.py --port /dev/ttyTHS1 --seconds 3
```

## OWL 三目标提示词工具（入口：rm_config.yaml，改完需重启）

主循环支持三个检测目标：`armor`（装甲板）、`green_tape`（绿色电工胶带目标，132×54 mm）、`dot_matrix`（LED 点阵屏）。`config/rm_config.yaml` 的 `model` 段按目标分组：`prompt_mode`（默认检测目标，当前 `dot_matrix`）、`prompt`、`thresholds.<target>`（armor 0.060 / green_tape 0.020 / dot_matrix 0.050；只有 armor 的阈值参与 OWL 分数判定，green_tape/dot_matrix 阈值仅作配置/元数据校验）、`prompts.<target>`（顺序 = `models/owl_text_<target>.bin` 的行）。`OwlDetector::load()` 启动时读一次，运行中不热加载；只有 `armor` 需要 OWL engine，`dot_matrix`/`green_tape` 跳过 engine 加载与全部 OWL/TensorRT 推理，纯 OpenCV 检测。改 yaml 后重启 `rm_pipeline` / `rm_infer` 生效；改提示词/embedding 后即使纯几何目标仍会按原规则校验元数据，需保持三套 bin/json 与 yaml 一致。

目标选择优先级：命令行 `--target armor|green_tape|dot_matrix`（`rm_pipeline` / `rm_infer` / `rm_owl_detector_test`）> 环境变量 `RM_OWL_TARGET` > YAML `model.prompt_mode`；提示词索引 `--prompt-index N` > `RM_OWL_PROMPT_INDEX` > YAML `model.prompt`。armor / green_tape 各 1 条、dot_matrix 2 条（row0 Blue / row1 Red）。当前词表：armor 1 条 `a glowing robot vehicle in a competition`；green_tape 1 条 `a green tape board`；dot_matrix 2 条（蓝 `center badge colored led armor panel showing emitting a blue 3`、红 `a glowing bright red armor box with the number 3 in red lights`）。检测路径：`armor` 走 OWL-ViT TensorRT 提案（阈值 max(0.060,0.04)）+ OpenCV 框内精修/灯条颜色分类（蓝 BS(6)/红 RS(13)/未知丢弃）；`dot_matrix` 由 `include/led_square_detector.hpp` 纯 OpenCV 颜色候选→LED 结构拒真→凸包边线亚像素拟合，按候选实测 LED 颜色输出蓝屏 BS(6)/红屏 RS(13)，每色最多 1 个，不跑 OWL/engine、不再按提示词行取色；`green_tape` 由 `include/green_tape_detector.hpp` 纯 HSV 绿色几何检出+凸包边线亚像素拟合，固定输出 BS(6)，不跑 OWL/engine。`green_tape` 只允许运行模式 `test`，其他模式在打开相机/引擎前报错非零退出。检测器输出后完整管线按 class 颜色与所选阵营 `is_enemy` 过滤/映射（green_tape 颜色无关跳过）。`armor` 的 2027 LED 方框聚焦通道仍由 `target_filter.targets.armor.led_square` 控制；`dot_matrix.led_square` 仅为兼容保留。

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

验收：蓝方 `./build/rm_owl_detector_test --target dot_matrix --our-color red --image <蓝方抽帧.jpg> --iters 5`；红方 `--our-color blue`；`--target green_tape --image <图> --iters 10`；`--target armor --image <图> --iters 10`；`--image-dir <目录>` 批量逐帧输出。`dot_matrix`/`green_tape` 的启动日志仍打印 target/mode/prompt_index/threshold 等配置校验信息，检测计时在 avg pre、infer=0 ms（纯 OpenCV，不触发 TensorRT/CUDA），`--draw` overlay 正常输出四角。

板卡部署、上传、探测环境这些从 PC 触发的脚本在 `pc\deploy\`，不要和板端脚本混在一起。其它板端运行代码在 `jetson\src`、`include`、`config`。
