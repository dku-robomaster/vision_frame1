# jetson\tools —— 板端现场排查脚本

`uart_probe.py` 用来只读探测串口上有没有视觉链路的帧，辅助确认接线、端口和波特率。它在 Jetson 上直接运行（默认尝试 `/dev/ttyTHS1`、`/dev/ttyTHS2`、`/dev/ttyUSB0`），不在 PC 上跑。

```bash
python3 jetson/tools/uart_probe.py
python3 jetson/tools/uart_probe.py --port /dev/ttyTHS1 --seconds 3
```

## OWL armor 提示词工具（入口：rm_config.yaml，改完需重启）
主循环提示词/阈值/选择写在 `config/rm_config.yaml` 的 `model` 段：`prompt_mode: armor`、`prompts`（块列表，顺序 = `owl_text_armor.bin` 的行）、`prompt`（挂载第几条，0 开始）、`prompt_threshold`。`OwlDetector::load()` 启动时读一次，运行中不热加载；改 yaml 后重启 `rm_pipeline`/`rm_infer` 生效。

在 Jetson `~/rm_vision/jetson` 下（需要 python3 + PyYAML；改词/阈值还需要 torch + transformers + 缓存的 `google/owlvit-base-patch32`）：
```bash
./set_prompt.sh --select 1                              # 只改 yaml model.prompt，不重生成 bin（重启生效）
./set_prompt.sh "prompt 1" "prompt 2" --threshold 0.085 # 写 yaml prompts/prompt_threshold + 重生成 bin/json
./set_prompt.sh --file prompts.txt                      # 每行一条，# 后为注释
./set_prompt.sh --threshold 0.09                        # 只改阈值（yaml + json thresholds，bin 不变）
./set_prompt.sh --show                                  # 只读：yaml 模式/索引/全部 prompts/当前挂载文本 + bin/json md5 与一致性
```
`set_prompt.sh` 是 `python3 tools/owl_prompt.py "$@"` 的包装。常用选项：`--config`（默认脚本相对 `../config/rm_config.yaml`）、`--select N`、`--threshold`（须在 (0,1)，默认沿用 yaml）、`--prompt`（可重复）/`--file`、`--out-dir`（默认 `../models`）、`--name`、`--show`。写 prompts 时先校验 token（每条含首尾 ≤16）与 YAML，再原子更新 `owl_text_armor.bin` → `.json` → `rm_config.yaml`（只改 model 段对应键，保留注释和其他段）；`--select N` 只原子改 yaml 的 `model.prompt`。`--show` 显示 yaml 的 `prompt_mode`/`prompt`/全部 prompts/当前挂载文本，以及 bin 实际 md5、json `embed_md5`、yaml 与 json prompts/阈值是否一致。

`python3 tools/gen_owl_text_embed.py [--config config/rm_config.yaml] [--out-dir models]` 默认从 yaml 的 `model.prompts` 读取全部提示词、从 `model.prompt_threshold` 读取阈值，生成 `[Q,512]` float32 bin + json（prompts 与 yaml 同步；保留已有 json 的 nms/面积/框数等参数）。json 的 `prompts` 必须与 yaml 完全一致，检测器启动时校验行数/`embed_md5`，不一致会明确报错并提示重新生成。旧 `--from-owl-targets` 仍可按 `~/owlvit/owl_targets.py` 临时生成（不写 yaml）；`--sync-owl-targets` 才写回 `owl_targets.py`/`final_prompts.json`，默认不再写回（`--no-sync-owl-targets` 保留兼容）。

验收：`./build/rm_owl_detector_test --image ~/owlvit/100.jpg --iters 5 [--config xxx.yaml]`（启动日志打印 `prompt_config/prompt_mode/prompt_index/prompt_selected/threshold/md5`；`--config` 会设为 `RM_OWL_CONFIG`，也可直接 `RM_OWL_CONFIG=/tmp/x.yaml ./build/...`）。换词/重启后用该测试核对分数与角点；改 `model.conf_thres`、`model.prompt` 等 yaml 参数均需重启。

板卡部署、上传、探测环境这些从 PC 触发的脚本在 `pc\deploy\`，不要和板端脚本混在一起。其它板端运行代码在 `jetson\src`、`include`、`config`。
