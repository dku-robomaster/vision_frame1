# jetson\tools —— 板端现场排查脚本

`uart_probe.py` 用来只读探测串口上有没有视觉链路的帧，辅助确认接线、端口和波特率。它在 Jetson 上直接运行（默认尝试 `/dev/ttyTHS1`、`/dev/ttyTHS2`、`/dev/ttyUSB0`），不在 PC 上跑。

```bash
python3 jetson/tools/uart_probe.py
python3 jetson/tools/uart_probe.py --port /dev/ttyTHS1 --seconds 3
```

## OWL 三目标提示词工具（入口：rm_config.yaml，改完需重启）
主循环支持三个检测目标：`armor`（装甲板）、`black_rect`（复写纸/深色矩形）、`dot_matrix`（LED 点阵屏）。`config/rm_config.yaml` 的 `model` 段按目标分组保存配置：
`prompt_mode`（默认检测目标，当前 `dot_matrix`）、`prompt`（当前目标挂载该组第几条，0 开始）、`thresholds.<target>`（各目标阈值：armor 0.060 / black_rect 0.080 / dot_matrix 0.060；2027-12 起）、`prompts.<target>`（各目标提示词块列表，顺序 = `models/owl_text_<target>.bin` 的行）。实际阈值 = `max(thresholds[target], model.conf_thres)`，`conf_thres` 默认 0.04（低于三个目标阈值，让阈值按目标生效）。`OwlDetector::load()` 启动时读一次，运行中不热加载；改 yaml 后重启 `rm_pipeline`/`rm_infer` 生效。

目标选择优先级：命令行 `--target armor|black_rect|dot_matrix`（`rm_pipeline`/`rm_infer`/`rm_owl_detector_test`）> 环境变量 `RM_OWL_TARGET` > YAML `model.prompt_mode`；提示词索引同理 `--prompt-index N` > `RM_OWL_PROMPT_INDEX` > YAML `model.prompt`。只挂载所选目标的一条提示词（Q=1）。2027-12 词表：armor 8 条（0 中性 / 1 蓝专用 / 2 红专用 / 3 LED 方形补充 / 4..7 旧双灯条板），dot_matrix 7 条（0 中性 / 1 蓝专用 / 2 红专用 / 3..6 旧全亮大屏）。新词行（armor 0..3 / dot_matrix 0..2）自动启用 2027 LED 方屏聚焦通道（`target_filter.targets.<target>.led_square: true`），旧词行自动关闭、走旧整图流程。`black_rect`（复写纸）只允许运行模式 `test`：`rm_pipeline --target black_rect` 在 `--mode stream|competition|bench` 下会在打开相机/引擎前报错并非零退出。`armor` 按灯条 B−R 输出 6=BS / 13=RS；`black_rect` / `dot_matrix` 不做颜色分类，统一输出 6=BS（蓝方小装甲）。

在 Jetson `~/rm_vision/jetson` 下（需要 python3 + PyYAML；改词/阈值还需要 torch + transformers + 缓存的 `google/owlvit-base-patch32`）：
```bash
./set_prompt.sh --show                                     # 只读：当前 mode/prompt/文本/阈值 + 三目标 json/bin md5 一致性
./set_prompt.sh --target armor --show                      # 额外看 armor 组提示词
./set_prompt.sh --target armor "prompt 1" "prompt 2" --threshold 0.060  # 写 prompts.armor/thresholds.armor + 重生成 owl_text_armor.{bin,json}
./set_prompt.sh --target dot_matrix --file prompts.txt     # 每行一条，# 后为注释；写 dot_matrix 组
./set_prompt.sh --target black_rect --threshold 0.080      # 只改该目标阈值（yaml + json thresholds，bin 不变）
./set_prompt.sh --target armor --select 1                  # 改 yaml model.prompt（当前目标索引，不重生成）
./set_prompt.sh --from-owl-targets [--target armor]        # 旧流程：按 owl_targets.py 转换并写回 yaml（省略 target 默认 armor）
```
`set_prompt.sh` 是 `python3 tools/owl_prompt.py "$@"` 的包装。省略 `--target` 时写当前目标 `model.prompt_mode`（`--from-owl-targets` 省略时默认 `armor`，保留旧行为）。常用选项：`--target`、`--config`（默认脚本相对 `../config/rm_config.yaml`）、`--select N`、`--threshold`（须在 (0,1)，默认沿用 `thresholds.<target>`）、`--prompt`（可重复）/`--file`、`--out-dir`（默认 `../models`）、`--name`（默认 `owl_text_<target>`）、`--show`。写 prompts 时先校验 token（每条含首尾 ≤16）与 YAML，再原子更新 `owl_text_<target>.bin` → `.json` → `rm_config.yaml`（只改 model 段对应目标键，保留注释和其他段）；`--select N` 只原子改 yaml 的 `model.prompt`（全局当前目标索引）。

`python3 tools/gen_owl_text_embed.py [--target armor|black_rect|dot_matrix|all] [--config config/rm_config.yaml] [--out-dir models] [--force]`：默认 `--target all`，依次读取 yaml 的 `model.prompts.<target>` 与 `model.thresholds.<target>`，生成 `owl_text_<target>.bin`（`[Q,512]` float32 行主序）+ `owl_text_<target>.json`（`mode=<target>`、`prompts`、`thresholds` 全为该目标阈值、`embed_md5`、`max_area_frac` armor 0.62 / black_rect 0.60 / dot_matrix 0.90、`nms_iou` 0.55、`min_box_px` 16、`max_props` 4、`max_targets` 6、`subpixel` false）。已有 json/bin 与 YAML 一致时跳过不重写（当前 armor embed_md5=fc6c5c2478855aef9c0dcd7348af323d，dot_matrix embed_md5=ee13533ad7bbe552a95a08ea1fe95ca4）；只改阈值时仅同步 json（bin 不重算）；提示词变化才重算 embedding（保留已有 json 的 nms/面积/框数等参数）。json 的 `mode` 与 `prompts` 必须与所选目标/YAML 对应组完全一致，检测器启动时校验行数/`embed_md5`/阈值范围，不一致会明确报错并提示重新生成。旧 `--from-owl-targets` 仍可按 `~/owlvit/owl_targets.py` 临时生成（不写 yaml）；`--sync-owl-targets` 才写回 `owl_targets.py`/`final_prompts.json`，默认不再写回（`--no-sync-owl-targets` 保留兼容）。

验收：旧全亮大屏要切旧词行 `./build/rm_owl_detector_test --target dot_matrix --prompt-index 3 --image ~/owlvit/ref_dot_matrix.jpg --iters 5`（默认 prompt 0 是新屏词，旧屏 0.013 不过阈值）；旧装甲板 `--target armor --prompt-index 4 --image ~/owlvit/100.jpg`；`--target black_rect --image ~/owlvit/ref_black_rect.jpg` 测复写纸；2027 蓝方用 `--target dot_matrix --prompt-index 1 --image <抽帧.jpg>`（红方 `--target armor --prompt-index 2`）。启动日志打印 `target/mode/prompt_index/prompt_selected/threshold/md5/led_square` 与 meta 路径；`--config xxx.yaml` 会设为 `RM_OWL_CONFIG`，也可直接 `RM_OWL_CONFIG=/tmp/x.yaml ./build/...`。新词/阈值已同步到 `models/owl_text_armor.{bin,json}`（8 行）与 `models/owl_text_dot_matrix.{bin,json}`（7 行），改 `model.conf_thres`、`model.prompt` 等 yaml 参数需重启。

板卡部署、上传、探测环境这些从 PC 触发的脚本在 `pc\deploy\`，不要和板端脚本混在一起。其它板端运行代码在 `jetson\src`、`include`、`config`。
