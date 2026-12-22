#!/usr/bin/env bash
# run_camera.sh —— 带 MVS 运行环境跑 rm_infer
#
# 为什么需要它：MVS 的库目录没进 ldconfig，而且运行时还要靠几个环境变量找到
# GenICam 的 producer 插件（.cti）和 CLProtocol。SSH 的非登录 shell 不会读
# ~/.bashrc，所以这些变量必须显式给。
#
# 用法：
#   ./run_camera.sh ./rm_infer --engine ~/rm_vision/best_fp16.engine --camera --frames 30
set -euo pipefail

# MVS 安装根目录（库和插件所在）。可用环境变量覆盖。
MVS_SDK_PATH="${MVCAM_SDK_PATH:-$HOME/Hikrobot/MVS}"

export MVCAM_SDK_PATH="$MVS_SDK_PATH"
export MVCAM_COMMON_RUNENV="$MVS_SDK_PATH/lib"
export MVCAM_GENICAM_CLPROTOCOL="$MVCAM_COMMON_RUNENV/CLProtocol"
export ALLUSERSPROFILE="$MVS_SDK_PATH/MVFG"
export LD_LIBRARY_PATH="$MVS_SDK_PATH/lib/aarch64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

if [ ! -d "$MVS_SDK_PATH/lib/aarch64" ]; then
  echo "[run_camera] 警告：找不到 $MVS_SDK_PATH/lib/aarch64（MVCAM_SDK_PATH 设对了吗？）" >&2
fi

exec "$@"
