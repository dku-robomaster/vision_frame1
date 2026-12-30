#!/usr/bin/env bash
# wait_can.sh —— 启动 rm_pipeline 前确认 can0 正常且 C 板/电调总线已有帧。
# 避免上电时 C 板还没就绪、pipeline 先发 0x310 无人 ACK 把 mttcan 拖进 bus-off 循环。
set -u
DEV="${1:-can0}"

i=0
while true; do
  i=$((i + 1))
  state=$(ip -details link show "$DEV" 2>/dev/null | sed -n 's/.*can state \([A-Z-]*\).*/\1/p' | head -1)
  is_up=$(ip -br link show "$DEV" 2>/dev/null | grep -c ' UP ')
  if [ "$is_up" != "1" ] || [ "$state" != "ERROR-ACTIVE" ]; then
    ip link set "$DEV" down 2>/dev/null || true
    sleep 0.2
    ip link set "$DEV" up type can bitrate 1000000 restart-ms 200 2>/dev/null || true
  fi
  if python3 - "$DEV" <<'PY'
import socket, sys, time
try:
    s = socket.socket(socket.AF_CAN, socket.SOCK_RAW, socket.CAN_RAW)
    s.bind((sys.argv[1],))
    s.settimeout(0.2)
    end = time.time() + 1.0
    while time.time() < end:
        try:
            s.recv(16)
            sys.exit(0)
        except socket.timeout:
            pass
    sys.exit(1)
except Exception:
    sys.exit(1)
PY
  then
    echo "[wait_can] $DEV 状态正常($state)，总线上已有帧，继续启动"
    exit 0
  fi
  if [ $((i % 10)) -eq 0 ]; then
    echo "[wait_can] 等待 $DEV 总线上出现 C 板/电调帧（已等 ${i}s，当前状态 ${state:-unknown}）"
  fi
  sleep 1
done
