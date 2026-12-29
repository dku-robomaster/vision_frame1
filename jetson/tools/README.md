# jetson\tools —— 板端现场排查脚本

`uart_probe.py` 用来只读探测串口上有没有视觉链路的帧，辅助确认接线、端口和波特率。它在 Jetson 上直接运行（默认尝试 `/dev/ttyTHS1`、`/dev/ttyTHS2`、`/dev/ttyUSB0`），不在 PC 上跑。

```bash
python3 jetson/tools/uart_probe.py
python3 jetson/tools/uart_probe.py --port /dev/ttyTHS1 --seconds 3
```

## OWL armor 提示词工具（主循环热加载）
在 Jetson 上运行（需要 torch + transformers + 已缓存的 `google/owlvit-base-patch32`；在 `~/rm_vision/jetson` 下）：

```bash
# 一条命令换词：生成 embedding + 原子更新 models/owl_text_armor.{bin,json}
# 运行中的 rm_pipeline / rm_infer 检测线程自动热加载，无需重启/重编
./set_prompt.sh "prompt 1" "prompt 2" --threshold 0.085
./set_prompt.sh --show                 # 看当前挂载的 prompts/thresholds/md5/mtime，并与 owl_targets.py 对比
./set_prompt.sh --file prompts.txt     # 每行一条，# 后为注释
./set_prompt.sh --from-owl-targets     # 按当前 ~/owlvit/owl_targets.py 的 armor 提示词/阈值重新生成
```
`set_prompt.sh` 只是 `python3 tools/owl_prompt.py "$@"` 的包装。`tools/owl_prompt.py` 的选项：

| 选项 | 含义 |
| --- | --- |
| 位置参数 / `--prompt`（可重复） / `--file` | 提示词来源；每条含首尾特殊 token 必须 ≤16，超长报错并列出 token 数 |
| `--threshold` | 所有提示条目的阈值，默认 0.085，必须在 (0,1) |
| `--out-dir` | 模型目录，默认脚本相对 `../models`（`~/rm_vision/jetson/models`）；`--name` 改文件名前缀（默认 `owl_text_armor`） |
| `--show` | 只显示当前挂载的 prompts/thresholds/md5/文件 mtime，并核对 bin 实际 md5 与源文件一致性 |
| `--from-owl-targets` | 按 `--owl-targets`（默认 `~/owlvit/owl_targets.py`）里的 `TARGET_PROMPTS["armor"]`/`THRESH_BY_MODE["armor"]` 生成 |
| `--owl-targets` / `--final-prompts` | 默认同步写回的源文件路径（`~/owlvit/owl_targets.py`、`~/owlvit/final_prompts.json`）；存在/权限问题计算前报清楚 |
| `--no-sync-owl-targets` | 只更新模型文件，不写回 `owl_targets.py` / `final_prompts.json` |

默认写回 `owl_targets.py` 的 `TARGET_PROMPTS["armor"]`/`THRESH_BY_MODE["armor"]` 和 `final_prompts.json` 的 `armor`/`thresholds.armor`（仅替换对应片段，保留其余内容和注释），防止 `gen_owl_text_embed.py` 下次运行覆盖回旧词。模型文件更新顺序是**先 bin 后 json**（各用同目录临时文件 + fsync + `os.replace`）；检测器每帧按 mtime+size 轮询、校验 `embed_md5` 后原子换入内存，失败保留旧配置并打印 `[owl] reload failed (...) keep old`。元数据 `source` 会标明 `owl_prompt.py CLI` / `owl_prompt.py --file <路径>` / `TARGET_PROMPTS['armor'] in <路径>`，`created` 为当前时间。

旧脚本 `tools/gen_owl_text_embed.py --out-dir models` 保留兼容：按 `~/owlvit/owl_targets.py` 的 armor 词/阈值生成（与 `owl_prompt.py` 共用 `load_processor/validate_prompt_tokens/compute_embeddings/build_meta/write_embedding_atomic`），`final_prompts.json` 不一致时告警并以 `owl_targets.py` 为准；超长同样报错。换词后可用 `./build/rm_owl_detector_test --image ~/owlvit/100.jpg --iters 10 --draw /tmp/owl_100.jpg` 验收分数/角点；改 `rm_config.yaml`（例如 `model.conf_thres`）仍需重启。

板卡部署、上传、探测环境这些从 PC 触发的脚本在 `pc\deploy\`，不要和板端脚本混在一起。其它板端运行代码在 `jetson\src`、`include`、`config`。
