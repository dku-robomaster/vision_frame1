#!/usr/bin/env bash
# wait_can.sh —— 启动 rm_pipeline 前的【有界】CAN 接口准备（不再是启动门槛）。
#
# 2026-12-30 改：只负责在有限时间内把 can0 找出来并配置成 1 Mbps / restart-ms 200，
# 不再要求总线上必须有 C 板/电调帧，也绝不无限等待。
#   · 无云台/无 C 板（CAN RX=0）时照常放行 rm_pipeline，相机→检测→UDP→viewer 必须能启动；
#   · 无帧时的“不发送 / 只监听 / 自动复位 can0 / 有帧自动恢复发送”由 CanTransport
#     的链路守护在进程内完成，不需要重启服务或 Jetson。
# 用法：wait_can.sh [can0]    环境变量 WAIT_CAN_SECS 可调最长准备时间（默认 3 秒）。
set -u
DEV="${1:-can0}"
MAX_WAIT="${WAIT_CAN_SECS:-3}"

state="不存在"
i=0
tries=$((MAX_WAIT * 2))
while [ "$i" -lt "$tries" ]; do
  state=$(ip -details link show "$DEV" 2>/dev/null | sed -n 's/.*can state \([A-Z-]*\).*/\1/p' | head -1)
  is_up=$(ip -br link show "$DEV" 2>/dev/null | grep -c ' UP ')
  if [ "$is_up" = "1" ] && [ "$state" = "ERROR-ACTIVE" ]; then
    echo "[wait_can] $DEV 已就绪（${state}），放行启动（不要求总线上有帧；无帧由链路守护降级）"
    exit 0
  fi
  if ip link show "$DEV" >/dev/null 2>&1; then
    ip link set "$DEV" down 2>/dev/null || true
    sleep 0.1
    ip link set "$DEV" up type can bitrate 1000000 restart-ms 200 2>/dev/null || true
  fi
  i=$((i + 1))
  sleep 0.5
done

echo "[wait_can] $DEV 未就绪（状态 ${state:-未知}），不阻塞启动：链路守护将只监听并定期重试，总线恢复后自动发送"
exit 0
