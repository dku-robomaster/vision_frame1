#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
uart_probe.py —— 看某个串口上到底有没有视觉链路的帧

用途：C 板一上电就该在 UART6 上每 20 ms 发一帧 cmd 2（ec_to_vision）。
      这个工具只读不写，把收到的字节按本项目的帧格式拆开统计，
      用来确认「接线对不对、是不是这个口、帧格式对不对」。

在 Jetson 上跑（板子上自带 python3 + pyserial）：

    python3 jetson/tools/uart_probe.py                     # 自动试 ttyTHS1/ttyTHS2/ttyUSB0
    python3 jetson/tools/uart_probe.py --port /dev/ttyTHS1 --seconds 3
    python3 jetson/tools/uart_probe.py --port /dev/ttyTHS1 --dump

判读：
    收到 cmd=2 (ec_to_vision)  → 这条链路是通的，C 板在发、Jetson 能收
    全是 0 字节                → 口选错了，或者 C 板没在发（固件没烧/开关没开）
    有字节但 CRC 全错          → 波特率不对（两边都该是 115200）
"""
import argparse
import sys
import time

SOF = 0xA5
HEADER = 5
CRC = 2
CANDIDATES = ("/dev/ttyTHS1", "/dev/ttyTHS2", "/dev/ttyUSB0", "/dev/ttyACM0")

CMD_NAMES = {1: "vision_to_ec", 2: "ec_to_vision", 3: "assist_to_ec",
             16: "debug_frame", 17: "debug_image"}


def crc16(data: bytes) -> int:
    """CRC16-CCITT-FALSE，和固件里逐位一致。"""
    crc = 0xFFFF
    for b in data:
        crc ^= (b & 0xFF) << 8
        for _ in range(8):
            if crc & 0x8000:
                crc = ((crc << 1) ^ 0x1021) & 0xFFFF
            else:
                crc = (crc << 1) & 0xFFFF
    return crc


def parse(buf: bytearray):
    """从缓冲里拆帧，返回 (帧列表, 消耗到的位置)。"""
    out = []
    pos = 0
    n = len(buf)
    while pos < n:
        i = buf.find(bytes([SOF]), pos)
        if i < 0 or n - i < HEADER:
            break
        length = buf[i + 3] | (buf[i + 4] << 8)
        if length > 512:
            pos = i + 1
            continue
        total = HEADER + length + CRC
        if n - i < total:
            break
        want = buf[i + HEADER + length] | (buf[i + HEADER + length + 1] << 8)
        got = crc16(bytes(buf[i:i + HEADER + length]))
        if want != got:
            pos = i + 1
            continue
        out.append((buf[i + 1], buf[i + 2], length, bytes(buf[i:i + total])))
        pos = i + total
    return out, pos


def probe(port: str, seconds: float, dump: bool) -> int:
    try:
        import serial
    except ImportError:
        print("需要 pyserial：pip install pyserial", file=sys.stderr)
        return 2
    try:
        s = serial.Serial(port, 115200, timeout=0.1)
    except Exception as e:
        print("  %-18s 打不开：%s" % (port, e))
        return 3

    buf = bytearray()
    frames = []
    t0 = time.time()
    while time.time() - t0 < seconds:
        k = s.in_waiting
        if k:
            buf += s.read(k)
        else:
            time.sleep(0.01)
    s.close()

    frames, _ = parse(buf)
    if not buf:
        print("  %-18s 收到 0 字节" % port)
        return 1
    stat = {}
    for cmd, ver, length, raw in frames:
        stat.setdefault(cmd, []).append((ver, length))
    print("  %-18s 收到 %d 字节，解出 %d 帧" % (port, len(buf), len(frames)))
    for cmd in sorted(stat):
        vs = stat[cmd]
        rate = len(vs) / max(0.001, seconds)
        print("      cmd=%-2d %-14s ver=%d 载荷=%d 字节 × %d 帧 (%.1f Hz)"
              % (cmd, CMD_NAMES.get(cmd, "?"), vs[0][0], vs[0][1], len(vs), rate))
    if dump and frames:
        print("      首帧:", frames[0][3][:32].hex(" "))
    if not frames:
        print("      ⚠ 有字节但没解出帧：多半是波特率不对（两边都该 115200）")
    return 0 if frames else 1


def main() -> int:
    ap = argparse.ArgumentParser(description="看串口上有没有视觉链路的帧")
    ap.add_argument("--port", default=None, help="指定串口；不给就自动试 %s" % (CANDIDATES,))
    ap.add_argument("--seconds", type=float, default=2.0, help="每个口听多久（秒）")
    ap.add_argument("--dump", action="store_true", help="打印首帧的十六进制")
    args = ap.parse_args()

    ports = [args.port] if args.port else list(CANDIDATES)
    print("听 %s，每个 %.1f s …" % ("、".join(ports), args.seconds))
    best = None
    for p in ports:
        rc = probe(p, args.seconds, args.dump)
        if rc == 0:
            best = p
    print()
    if best:
        print("结论：%s 上有视觉帧 → rm_config.yaml 里 transport.ec.device 就填它" % best)
        return 0
    print("结论：一个口都没收到有效帧。检查：")
    print("  1) C 板固件是不是新版（dvc_manifold.h 的 MANIFOLD_LINK_ENABLE = 1）")
    print("  2) 接线：Jetson pin 8(TX) → C 板 UART6 RX；pin 10(RX) → C 板 UART6 TX；pin 6 = GND")
    print("  3) 共地、3.3V TTL、两边都 115200")
    return 1


if __name__ == "__main__":
    sys.exit(main())
