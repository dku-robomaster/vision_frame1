#!/usr/bin/env bash
# set_prompt.sh —— 一条命令更换主循环挂载的 OWL armor 提示词（包装 tools/owl_prompt.py）
#
# 在 Jetson 上：
#   cd ~/rm_vision/jetson
#   ./set_prompt.sh "prompt 1" "prompt 2" [--threshold 0.085]
#   ./set_prompt.sh --show
#   ./set_prompt.sh --file prompts.txt
#   ./set_prompt.sh --from-owl-targets
#
# 生成的新 embedding 先写 bin 再写 json（原子替换）；正在运行的 rm_pipeline / rm_infer
# 会自动检测并热加载，不需要重启，也不需要重新编译。rm_config.yaml 的改动仍需重启。
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
exec python3 "$HERE/tools/owl_prompt.py" "$@"
