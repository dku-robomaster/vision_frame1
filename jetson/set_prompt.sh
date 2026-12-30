#!/usr/bin/env bash
# set_prompt.sh —— 改 rm_config.yaml 的 OWL armor 提示词/选择并重生成 embedding（包装 tools/owl_prompt.py）
#
# 在 Jetson 上：
#   cd ~/rm_vision/jetson
#   ./set_prompt.sh "prompt 1" "prompt 2" [--threshold 0.085]   # 改 yaml prompts/阈值 + 重生成 bin/json
#   ./set_prompt.sh --select 1                                  # 只改 yaml model.prompt（不重生成）
#   ./set_prompt.sh --threshold 0.09                            # 只改阈值（bin 不变）
#   ./set_prompt.sh --show                                      # 看 yaml 选择 + bin/json md5 一致性
#   ./set_prompt.sh --file prompts.txt
#   ./set_prompt.sh --from-owl-targets                          # 旧流程：按 owl_targets.py 转换并写回 yaml
#
# 入口是 config/rm_config.yaml 的 model.prompt_mode/prompts/prompt/prompt_threshold。
# 生成的新 embedding 先写 bin 再写 json，最后原子写回 yaml；检测器启动 load() 时读取，
# 运行中不热加载。改完 yaml 后需重启 rm_pipeline / rm_infer 才生效（不用重新编译）。
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
exec python3 "$HERE/tools/owl_prompt.py" "$@"
