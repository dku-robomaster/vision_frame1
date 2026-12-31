#!/usr/bin/env bash
# set_prompt.sh —— 改 rm_config.yaml 的 OWL 三目标提示词/阈值/选择并重生成 embedding（包装 tools/owl_prompt.py）
#
# 三个检测目标：armor（装甲板）/ green_tape（绿色电工胶带目标，仅 --mode test 允许）/ dot_matrix（点阵屏）
# 每个目标独立 prompts / thresholds / models/owl_text_<target>.{bin,json}；--target 指定操作哪个目标。
#
# 在 Jetson 上：
#   cd ~/rm_vision/jetson
#   ./set_prompt.sh --show                                      # 看当前 mode/prompt/文本 + 三目标 json/bin md5 一致性
#   ./set_prompt.sh --target armor --show                       # 额外看 armor 组提示词
#   ./set_prompt.sh --target armor "prompt 1" "prompt 2" [--threshold 0.085]  # 改 armor prompts/阈值 + 重生成 armor bin/json
#   ./set_prompt.sh --target dot_matrix --file prompts.txt [--threshold 0.045]
#   ./set_prompt.sh --target green_tape --threshold 0.020       # 只改该目标阈值（bin 不变）
#   ./set_prompt.sh --target armor --select 1                   # 改 yaml model.prompt（当前目标索引，不重生成）
#   ./set_prompt.sh --from-owl-targets [--target armor]         # 旧流程：按 owl_targets.py 转换并写回 yaml
#
# 入口是 config/rm_config.yaml 的 model.prompt_mode / prompt / thresholds.<target> / prompts.<target>。
# 省略 --target 时写当前目标 model.prompt_mode（--from-owl-targets 省略时默认 armor，保留旧行为）。
# 生成的新 embedding 先写 bin 再写 json，最后原子写回 yaml；检测器启动 load() 时读取，
# 运行中不热加载。改完 yaml 后需重启 rm_pipeline / rm_infer 才生效（不用重新编译）。
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
exec python3 "$HERE/tools/owl_prompt.py" "$@"
