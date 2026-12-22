#!/usr/bin/env bash
# build.sh —— 在 Jetson 上独立构建（不依赖 PC）
#
# 为什么要这个脚本：平时是 PC 上写代码 → deploy_jetson.py 上传 → 在 Jetson 上 cmake+make。
# 但编译本来就该在这块板子上做（TensorRT / OpenCV / MVS 都是 aarch64 的本地库），
# 所以给了这个脚本：在 Jetson 上直接 cd ~/rm_vision/jetson && ./build.sh 就能编，
# 不需要 PC 参与。
#
# 用法：
#   ./build.sh              # 增量编译
#   ./build.sh --clean      # 删掉 build 重来
#   ./build.sh --verbose    # 显示完整编译输出（默认只显示警告和错误）
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
BUILD_DIR="$HERE/build"
CLEAN=0
VERBOSE=0
JOBS="$(nproc)"

for arg in "$@"; do
  case "$arg" in
    --clean) CLEAN=1 ;;
    --verbose|-v) VERBOSE=1 ;;
    --jobs=*) JOBS="${arg#--jobs=}" ;;
    *) echo "[build] 未知参数 $arg" >&2; exit 2 ;;
  esac
done

if [ "$CLEAN" = "1" ]; then
  echo "[build] 清理 $BUILD_DIR"
  rm -rf "$BUILD_DIR"
fi

# MVS：头文件和库经常不在同一棵树里，交给 CMake 自动探测；
# 想手动指定就传 -DMVS_INCLUDE_DIR=... -DMVS_LIB_DIR=...
echo "[build] 配置"
cmake -B "$BUILD_DIR" -S "$HERE" -DCMAKE_BUILD_TYPE=Release 2>&1 |
  grep -E "MVS|OpenCV|TensorRT|Configuring|Generating|error|Error" || true

echo "[build] 编译（$JOBS 线程）"
START=$(date +%s)
if [ "$VERBOSE" = "1" ]; then
  cmake --build "$BUILD_DIR" -j"$JOBS"
else
  cmake --build "$BUILD_DIR" -j"$JOBS" 2>&1 |
    grep -E "error|Error|warning:|\[100%\]|Built target" || true
fi
END=$(date +%s)

echo
echo "[build] 完成，用时 $((END - START)) s"
ls -lh "$BUILD_DIR"/rm_infer "$BUILD_DIR"/rm_pipeline \
       "$BUILD_DIR"/rm_predictor_test "$BUILD_DIR"/rm_selector_test 2>/dev/null |
  awk '{printf "  %-24s %s\n", $NF, $5}'
echo
echo "跑推理（需要相机环境变量就用 run_camera.sh）："
echo "  ./run_camera.sh ./build/rm_pipeline --engine ~/rm_vision/best_fp16.engine --camera --seconds 5"
