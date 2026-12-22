#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""
bridge_selftest —— Jetson ↔ C 板 桥接的跨端一致性自检

为什么要这个
────────────
协议字段会增删。C 板那边的字段表是**生成**出来的（pc/protocol/gen_c_header.py），
但"生成得对不对"、"C 板解出来和 PC 侧算出来是不是一样"，
光看代码看不出来 —— 得让两套**独立实现**对撞一次：

    PC 侧  = pc/protocol/proto.py（直接读 jetson/config/protocol.yaml）
    C  侧  = C 板工程里的 dvc_manifold.cpp + 生成的 dvc_manifold_proto.h

两边不是同一份代码，所以对上了才说明真的没问题
（打包对齐、字节序、字段顺序、CRC 参数 —— 这些最容易翻车的地方）。

跑法
────
    python pc\protocol\bridge_selftest\run.py

    # 指定 C 板工程的位置（默认 E:\robomaster\C\chasis_test）
    python pc\protocol\bridge_selftest\run.py --cboard E:\robomaster\C\chasis_test

    # 只看结果不重新编译
    python pc\protocol\bridge_selftest\run.py --no-build

需要 g++（msys2 / mingw / 任意 C++ 编译器）。
"""
from __future__ import annotations

import argparse
import os
import shutil
import struct
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / "pc" / "protocol"))

from proto import Payload, crc16_ccitt_false, encode_frame, load_protocol  # noqa: E402


def _force_utf8_stdout():
    if os.name == "nt":
        try:
            import ctypes
            ctypes.windll.kernel32.SetConsoleOutputCP(65001)
            ctypes.windll.kernel32.SetConsoleCP(65001)
        except Exception:
            pass
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


_force_utf8_stdout()

DEFAULT_CBOARD = r"E:\robomaster\C\chasis_test"


# ────────────────────────────────────────────────────────────────────────────
#  造一条"脏"字节流 + 期望值
# ────────────────────────────────────────────────────────────────────────────
def f32(v):
    return struct.unpack("<f", struct.pack("<f", float(v)))[0]


def fmt(v):
    return "%.9g" % f32(v)


def build_case(proto):
    v2e = proto.schema("vision_to_ec")
    ast = proto.schema("assist_to_ec")
    e2v = proto.schema("ec_to_vision")

    def frame_v2e(seq, yaw, pitch, yrate, prate, dist, omega, valid, mode, tid, flags, ts):
        p = Payload(v2e)
        for k, v in (("yaw_deg", yaw), ("pitch_deg", pitch),
                     ("yaw_rate_deg_s", yrate), ("pitch_rate_deg_s", prate),
                     ("distance", dist), ("omega_deg_s", omega),
                     ("valid", valid), ("mode", mode), ("target_id", tid),
                     ("flags", flags), ("seq", seq), ("ts_ms", ts)):
            p.set(k, v)
        return encode_frame(v2e.cmd, p)

    def frame_ast(seq, ts, valid, tid, dist, aim, drop, tgt, iw, ih, flight, yaw, pitch, px_frame):
        p = Payload(ast)
        for k, v in (("seq", seq), ("ts_ms", ts), ("valid", valid), ("target_id", tid),
                     ("dist_m", dist), ("aim_px_x", aim[0]), ("aim_px_y", aim[1]),
                     ("drop_px_x", drop[0]), ("drop_px_y", drop[1]),
                     ("target_px_x", tgt[0]), ("target_px_y", tgt[1]),
                     ("img_w", iw), ("img_h", ih), ("flight_ms", flight),
                     ("yaw_deg", yaw), ("pitch_deg", pitch), ("px_frame", px_frame)):
            p.set(k, v)
        return encode_frame(ast.cmd, p)

    f1 = frame_v2e(100, 1.5, -2.25, 0.0, 0.0, 3.75, 1.5, 1, 2, 3, 5, 123456789)
    f2 = frame_v2e(101, 12.5, -3.25, 0.0, 0.0, 7.39, 0.75, 1, 1, 5, 0, 987654321)
    f3 = frame_v2e(102, 99.125, 88.5, 0.0, 0.0, 1.0, 0.0, 1, 2, 7, 1, 111222333)
    f4 = frame_v2e(103, -45.75, 12.125, 3.5, -2.25, 2.5, -4.5, 1, 0, 4, 2, 444555666)
    assist = frame_ast(9, 222333444, 1, 4, 6.75, (640.5, 360.25), (600.0, 720.5),
                       (645.25, 355.75), 1440, 1080, 312.5, 3.5, -1.25, 0)

    stream = bytearray()
    stream += bytes([0x00, 0x11, 0x22, 0xFF])      # 前置垃圾
    stream += f1                                    # 完整帧
    split = 17
    stream += f2[:split]                           # 半帧（前半）
    stream += f2[split:]                           # 半帧（后半）
    stream += assist                               # 完整帧
    bad = bytearray(f3)
    bad[8] ^= 0x5A                                 # 故意打坏一帧（CRC 应当抓到）
    stream += bytes(bad)
    # 噪声里的假帧头：0xA5 后面跟两个字节，会被当成"LEN 很大的一帧"，
    # 而它永远等不齐。正确实现必须跳过它继续找后面那帧真帧，
    # 否则解析器会卡在这里 —— 链路看着还活着，其实数据冻住了。
    stream += bytes([0xA5, 0x64, 0x00])
    stream += f4                                   # 最后一帧好的
    stream += bytes([0xDE, 0xAD, 0xBE, 0xEF])      # 尾部垃圾

    exp = {
        "CRC_STD": "%04X" % crc16_ccitt_false(b"123456789"),
        "V_YAW": fmt(-45.75), "V_PITCH": fmt(12.125),
        "V_YAWRATE": fmt(3.5), "V_PITCHRATE": fmt(-2.25),
        "V_DIST": fmt(2.5), "V_OMEGA": fmt(-4.5),
        "V_VALID": "1", "V_MODE": "0", "V_TARGET_ID": "4", "V_FLAGS": "2",
        "V_SEQ": "103", "V_TS": "444555666",
        "A_VALID": "1", "A_TARGET_ID": "4", "A_DIST": fmt(6.75),
        "A_AIM_X": fmt(640.5), "A_AIM_Y": fmt(360.25),
        "A_DROP_X": fmt(600.0), "A_DROP_Y": fmt(720.5),
        "A_TGT_X": fmt(645.25), "A_TGT_Y": fmt(355.75),
        "A_IMG_W": "1440", "A_IMG_H": "1080", "A_FLIGHT": fmt(312.5),
        "A_YAW": fmt(3.5), "A_PITCH": fmt(-1.25), "A_PX_FRAME": "0", "A_SEQ": "9",
        "RX_FRAMES": "4",        # f1 + f2 + assist + f4
        "CRC_ERRORS": "1",       # f3 被打坏
        "RESYNCS": "2",          # f3 挪位重找 + 跳过一个噪声里的假帧头
        "LOST_FRAMES": "1",      # seq 101 → 103，中间 102 丢了
        "STATUS": "1",           # 在线
        "TX_FRAMES": "1",
        "TX_RATE_1S": "50",      # 虚拟 1 秒、每 1 ms 调一次 → 20 ms 周期 = 50 帧
        "OVERFLOW_SEQ": "200",    # 一次喂 600 字节（超过内部缓冲）之后还能正常收帧
        "OVERFLOW_YAW": fmt(7.5),
        "SHORT_ACCEPTED": "0",    # 载荷长度不符的帧必须被丢掉，不能错位解出来
        "LENGTH_MISMATCH": "1",   # 而且要被计数（链路体检时能看见）
    }

    # C 板 → 视觉那一帧：两边编出来的字节必须一模一样
    p = Payload(e2v)
    for k, v in (("v0", 15.5), ("heat", 42.25), ("dial_ready", 1), ("mode", 2),
                 ("enemy_hp", 600), ("shoot_count", 1234),
                 ("gun_yaw_deg", 12.5), ("gun_pitch_deg", -3.25), ("ts_ms", 600000),
                 # VER 3 新增：相机自运动补偿 + 摩擦轮转速
                 ("chassis_vx", 1.5), ("chassis_vy", -0.5), ("chassis_vz", 3.0),
                 ("chassis_yaw_rate_deg_s", 90.0), ("friction_omega_rad_s", 700.0)):
        p.set(k, v)
    exp["TX_HEX"] = encode_frame(e2v.cmd, p).hex().upper()

    return bytes(stream), exp


# ────────────────────────────────────────────────────────────────────────────
#  编译 / 运行 / 比对
# ────────────────────────────────────────────────────────────────────────────
def find_compiler(explicit=None):
    if explicit:
        return explicit
    for name in ("g++", "clang++", "cl"):
        path = shutil.which(name)
        if path:
            return path
    return None


def build(cboard: Path, compiler: str, out_dir: Path):
    user_files = cboard / "USER_Files"
    manifold = user_files / "2_Device" / "Manifold"
    for p in (user_files / "2_Device" / "Manifold" / "dvc_manifold.cpp",
              manifold / "dvc_manifold_proto.h",
              user_files / "2_Device" / "Manifold" / "dvc_manifold.h"):
        if not p.exists():
            raise SystemExit("找不到 %s —— C 板工程路径对不对？（--cboard）" % p)

    out_dir.mkdir(parents=True, exist_ok=True)
    exe = out_dir / ("bridge_selftest.exe" if os.name == "nt" else "bridge_selftest")
    cmd = [compiler, "-std=c++11", "-O1", "-Wall",
           "-I", str(HERE / "stubs"),
           "-I", str(user_files),
           "-I", str(manifold),
           str(HERE / "main.cpp"),
           str(manifold / "dvc_manifold.cpp"),
           "-o", str(exe)]
    print("编译：%s" % " ".join(cmd[:1] + cmd[8:]))
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        print(proc.stdout)
        print(proc.stderr)
        raise SystemExit("编译失败")
    warns = [ln for ln in (proc.stderr or "").splitlines() if "warning" in ln]
    for w in warns:
        print("  警告：%s" % w.strip())
    return exe


def run(exe: Path, stream: Path):
    proc = subprocess.run([str(exe), str(stream)], capture_output=True, text=True,
                          encoding="utf-8", errors="replace")
    out = {}
    for line in proc.stdout.splitlines():
        key, _, val = line.partition(" ")
        if key:
            out[key] = val.strip()
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="Jetson ↔ C 板 桥接的跨端一致性自检")
    ap.add_argument("--cboard", default=DEFAULT_CBOARD, help="C 板工程路径（默认 %s）" % DEFAULT_CBOARD)
    ap.add_argument("--cc", default=None, help="C++ 编译器（默认自动找 g++/clang++）")
    ap.add_argument("--no-build", action="store_true", help="不重新编译，直接用已有的 exe")
    args = ap.parse_args(argv)

    cboard = Path(args.cboard)
    out_dir = HERE / "build"
    proto = load_protocol()

    stream_bytes, exp = build_case(proto)
    stream_path = out_dir / "test_stream.bin"
    out_dir.mkdir(parents=True, exist_ok=True)
    stream_path.write_bytes(stream_bytes)

    if args.no_build:
        exe = out_dir / ("bridge_selftest.exe" if os.name == "nt" else "bridge_selftest")
        if not exe.exists():
            raise SystemExit("没有可执行文件，先不带 --no-build 跑一次")
    else:
        compiler = find_compiler(args.cc)
        if not compiler:
            raise SystemExit("找不到 C++ 编译器（g++ / clang++），装一个或者用 --cc 指定")
        exe = build(cboard, compiler, out_dir)

    act = run(exe, stream_path)

    keys = sorted(set(exp) | set(act))
    bad = []
    print()
    print("=" * 64)
    print("  PC 侧协议库（protocol.yaml）  ↔  C 板侧桥接代码（生成的头文件）")
    print("  字节流 %d 字节：前置垃圾 / 完整帧 / 拆两半的帧 / 坏 CRC 的帧 / 噪声假帧头 / 尾部垃圾"
          % len(stream_bytes))
    print("=" * 64)
    for k in keys:
        e = exp.get(k, "<缺失>")
        a = act.get(k, "<缺失>")
        ok = (e == a)
        if not ok:
            bad.append(k)
        if k == "TX_HEX":
            print("  [%s] %-14s %s" % ("OK" if ok else "!!", k, a))
            if not ok:
                print("       期望: %s" % e)
        else:
            print("  [%s] %-14s %-16s %s" % ("OK" if ok else "!!", k, a,
                                             "" if ok else "← 期望 %s" % e))
    print("-" * 64)
    if bad:
        print("不一致 %d 项：%s" % (len(bad), "、".join(bad)))
        print("→ 常见原因：改了 protocol.yaml 但没跑 gen_c_header.py；"
              "或者 C 板工程不是最新的。")
        return 1
    print("全部 %d 项一致 ✔" % len(keys))
    return 0


if __name__ == "__main__":
    sys.exit(main())
