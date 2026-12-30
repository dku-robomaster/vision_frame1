#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""
bridge_selftest —— Jetson ↔ C 板 桥接的跨端一致性自检（CAN1 7 字节分片版）

为什么要这个
────────────
协议字段会增删，C 板那边的字段表是**生成**出来的（pc/protocol/gen_c_header.py），
但“生成得对不对”、C 板解出来和 PC 侧算出来的是不是一样，光看代码看不出来 ——
得让两套**独立实现**对撞一次：

    PC 侧 = pc/protocol/proto.py（直接读 jetson/config/protocol.yaml）
    C  侧 = C 板工程里的 dvc_manifold.cpp + 生成的 dvc_manifold_proto.h

这一版把传输层换成和真机一致的 CAN1 分片（标准帧 DLC=8，Data[0]=分片序号，
Data[1..7]=A5 帧字节流；0x310 Jetson→C 板，0x311 C 板→Jetson），
既验 C 板的接收拼帧/CRC/丢片恢复，也验 C 板发出的 ec_to_vision 分片能还原、
且与 PC 侧按 protocol.yaml 编出来的字节一模一样。

跑法
────
    python pc\protocol\bridge_selftest\run.py

    # 指定 C 板工程的位置（默认 E:\robomaster\C\Infantry_v2）
    python pc\protocol\bridge_selftest\run.py --cboard E:\robomaster\C\Infantry_v2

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

DEFAULT_CBOARD = r"E:\robomaster\C\Infantry_v2"


# ────────────────────────────────────────────────────────────────────────────
#  CAN 分片层（独立实现，对应 dvc_manifold.h / transport.cpp 的同一规则）
# ────────────────────────────────────────────────────────────────────────────
def can_record(can_id, dlc, data, flags=0):
    """一条 12 字节测试记录：uint16 id(LE) | uint8 dlc | uint8 flags | uint8 data[8]。"""
    assert len(data) == 8
    return struct.pack("<HBB", can_id, dlc, flags) + bytes(data)


def fragment(a5, can_id=0x310):
    """A5 整帧 → 若干条 0x310 标准数据帧（DLC=8，Data[0]=idx，Data[1..7]=7 字节，末尾补 0）。"""
    out = []
    n = (len(a5) + 6) // 7
    for i in range(n):
        chunk = a5[i * 7:(i + 1) * 7]
        data = bytes([i]) + chunk + bytes(7 - len(chunk))
        out.append(can_record(can_id, 8, data))
    return out


# ────────────────────────────────────────────────────────────────────────────
#  造一条 CAN 帧序列 + 期望值
# ────────────────────────────────────────────────────────────────────────────
def f32(v):
    return struct.unpack("<f", struct.pack("<f", float(v)))[0]


def fmt(v):
    return "%.9g" % f32(v)


def build_case(proto):
    v2e = proto.schema("vision_to_ec")
    ast = proto.schema("assist_to_ec")
    e2v = proto.schema("ec_to_vision")

    def frame_v2e(seq, yaw, pitch, yrate, prate, dist, omega, valid, mode, tid, flags, ts, fire_ready):
        p = Payload(v2e)
        for k, v in (("yaw_deg", yaw), ("pitch_deg", pitch),
                     ("yaw_rate_deg_s", yrate), ("pitch_rate_deg_s", prate),
                     ("distance", dist), ("omega_deg_s", omega),
                     ("valid", valid), ("mode", mode), ("target_id", tid),
                     ("flags", flags), ("seq", seq), ("ts_ms", ts),
                     ("fire_ready", fire_ready)):
            assert p.set(k, v), k
        return encode_frame(v2e.cmd, p)

    def frame_ast(seq, ts, valid, tid, dist, aim, drop, tgt, iw, ih, flight, yaw, pitch, px_frame,
                  will_hit):
        p = Payload(ast)
        for k, v in (("seq", seq), ("ts_ms", ts), ("valid", valid), ("target_id", tid),
                     ("dist_m", dist), ("aim_px_x", aim[0]), ("aim_px_y", aim[1]),
                     ("drop_px_x", drop[0]), ("drop_px_y", drop[1]),
                     ("target_px_x", tgt[0]), ("target_px_y", tgt[1]),
                     ("img_w", iw), ("img_h", ih), ("flight_ms", flight),
                     ("yaw_deg", yaw), ("pitch_deg", pitch), ("px_frame", px_frame),
                     ("will_hit", will_hit)):
            assert p.set(k, v), k
        return encode_frame(ast.cmd, p)

    # 有效 cmd1 帧
    f1 = frame_v2e(100, 1.5, -2.25, 0.0, 0.0, 3.75, 1.5, 1, 2, 3, 5, 123456789, 0)
    f2 = frame_v2e(101, 12.5, -3.25, 0.0, 0.0, 7.39, 0.75, 1, 1, 5, 0, 987654321, 1)
    f3 = frame_v2e(102, 99.125, 88.5, 0.0, 0.0, 1.0, 0.0, 1, 2, 7, 1, 111222333, 1)
    f4_bad_crc = frame_v2e(104, 7.5, 1.25, 0.0, 0.0, 5.0, 0.5, 1, 1, 2, 0, 135792468, 0)
    f5 = frame_v2e(103, -45.75, 12.125, 3.5, -2.25, 2.5, -4.5, 1, 0, 4, 2, 444555666, 1)

    # 短载荷 cmd1（只有 20 字节 < 35）：CRC 能过，但长度检查必须把它丢掉并计数
    short_v2e = encode_frame(v2e.cmd, Payload(v2e, bytes([0x11] * 20)))

    # 两帧 assist_to_ec（VER 3，61 B → 9 片）：第一帧被后面的覆盖，第二帧是最终期望值
    ast1 = frame_ast(9, 222333444, 1, 4, 6.75, (640.5, 360.25), (600.0, 720.5),
                     (645.25, 355.75), 1440, 1080, 312.5, 3.5, -1.25, 0, 0)
    ast2 = frame_ast(10, 333444555, 1, 6, 4.25, (100.5, 200.25), (110.0, 210.5),
                     (105.25, 205.75), 1440, 1080, 120.5, -2.5, 1.75, 1, 1)

    stream = bytearray()
    # ① 假帧头：idx=0 但 SOF 不是 0xA5 → 丢片错误 +1
    stream += can_record(0x310, 8, bytes([0, 0x00, 0x11, 0x22, 0xFF, 0, 0, 0]))
    # ② f1 完整 6 片 → 收下 seq=100
    stream += b"".join(fragment(f1))
    # ③ f2 丢中间片：发 idx 0,1,3,4,5（缺 2）→ 残帧丢弃、片错 +1，不产生 seq=101
    f2_fr = fragment(f2)
    for k in (0, 1, 3, 4, 5):
        stream += f2_fr[k]
    # ④ f3 完整 → seq 100→102，LOST_FRAMES +1
    stream += b"".join(fragment(f3))
    # ⑤ assist 第一帧（9 片）
    stream += b"".join(fragment(ast1))
    # ⑥ 载荷被打坏的 f4（分片层照收，CRC 层必须抓到）
    bad = bytearray(f4_bad_crc)
    bad[8] ^= 0x5A
    stream += b"".join(fragment(bytes(bad)))
    # ⑦ 首片 LEN=300 > 256 → 片错 +1
    stream += can_record(0x310, 8, bytes([0, 0xA5, 1, 2, 0x2C, 0x01, 0, 0]))
    # ⑧ DLC=7 的 0x310 帧 → 片错 +1，不参与拼帧
    stream += can_record(0x310, 7, bytes([0, 0xA5, 1, 2, 0x23, 0, 0, 0]))
    # ⑨ 其它 ID（不是 0x310）→ 直接忽略，不影响任何计数
    stream += can_record(0x123, 8, bytes([0, 0xA5, 1, 2, 0x23, 0, 0, 0]))
    # ⑩ f5 完整 → 最终 cmd1（seq=103）
    stream += b"".join(fragment(f5))
    # ⑪ 短载荷 cmd1（20 B → 5 片）→ 长度不符 +1，Vision_Data 保持 f5
    stream += b"".join(fragment(short_v2e))
    # ⑫ assist 第二帧（9 片）—— 约定放在流最后：C 侧末尾会重喂这 9 条验证 cmd3 不保活
    stream += b"".join(fragment(ast2))

    # 期望值（以 C 板最后的有效数据为准）
    exp = {
        "CRC_STD": "%04X" % crc16_ccitt_false(b"123456789"),
        "RX_FRAMES": "6",          # f1 + f3 + ast1 + f5 + short(过 CRC/长度不符) + ast2
        "CRC_ERRORS": "1",         # f4 改成坏 CRC
        "RESYNCS": "1",
        "LOST_FRAMES": "1",        # 100 → 102
        "FRAG_ERRORS": "4",        # 假首片 + f2 丢片 + LEN 超限 + DLC=7
        "LENGTH_MISMATCH": "1",    # 短载荷 cmd1
        "STATUS": "1",             # 有新鲜 cmd1
        "STATUS_AFTER_IDLE": "0",  # 没新 cmd1，1 秒后判离线
        "STATUS_ASSIST_ONLY": "0", # 只补喂 cmd3，不能保活
        "V_YAW": fmt(-45.75), "V_PITCH": fmt(12.125),
        "V_YAWRATE": fmt(3.5), "V_PITCHRATE": fmt(-2.25),
        "V_DIST": fmt(2.5), "V_OMEGA": fmt(-4.5),
        "V_VALID": "1", "V_MODE": "0", "V_TARGET_ID": "4", "V_FLAGS": "2",
        "V_SEQ": "103", "V_TS": "444555666",
        "V_FIRE_READY": "1", "V_VER": "2",
        "A_VALID": "1", "A_TARGET_ID": "6", "A_DIST": fmt(4.25),
        "A_AIM_X": fmt(100.5), "A_AIM_Y": fmt(200.25),
        "A_DROP_X": fmt(110.0), "A_DROP_Y": fmt(210.5),
        "A_TGT_X": fmt(105.25), "A_TGT_Y": fmt(205.75),
        "A_IMG_W": "1440", "A_IMG_H": "1080", "A_FLIGHT": fmt(120.5),
        "A_YAW": fmt(-2.5), "A_PITCH": fmt(1.75), "A_PX_FRAME": "1",
        "A_SEQ": "10", "A_VER": "3", "A_TS": "333444555", "A_WILL_HIT": "1",
        "TX_RATE_1S": "50",        # 20 ms 周期、邮箱全空 → 正好 50 帧
        "TX_FRAGS_1S": "300",      # 40 B = 6 片 × 50 帧
        "TX_IDS_OK_1S": "1",
        "TX_FRAMES": "1",
        "TX_FRAG_COUNT": "6",      # VER 8：40 B → 6 片
        "TX_FRAG_ORDER_OK": "1",
        "SELF_COLOR_DEFAULT": "0", # 上电默认红方
        "TX_SELF_COLOR": "1",      # Set_Self_Color(1) 后读回蓝方
        "TX_SKIPPED_BUSY_NONZERO": "1",
        "TX_SENT_WHEN_BUSY": "0",
        "TX_RECOVERED": "1",
    }

    # C 板 → 视觉那一帧（VER 8 全部字段）：两边编出来的字节必须一模一样
    p = Payload(e2v)
    for k, v in (("v0", 15.5), ("dial_ready", 1), ("mode", 2), ("shoot_count", 1234),
                 ("gun_yaw_deg", 12.5), ("gun_pitch_deg", -3.25), ("ts_ms", 600000),
                 ("cam_vx", 1.5), ("cam_vy", -0.5), ("cam_vz", 3.0),
                 ("self_color", 1)):
        assert p.set(k, v), k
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
    for p in (manifold / "dvc_manifold.cpp",
              manifold / "dvc_manifold_proto.h",
              manifold / "dvc_manifold.h"):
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
    ap = argparse.ArgumentParser(description="Jetson ↔ C 板 桥接的跨端一致性自检（CAN1 分片版）")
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
    print("  PC 侧协议库（protocol.yaml）  ↔  C 板侧 CAN 分片桥接（真实 dvc_manifold.cpp）")
    print("  CAN 帧序列 %d 字节（%d 条记录）：假帧头/完整帧/丢片/坏 CRC/非法 LEN/DLC=7/异 ID/短载荷"
          % (len(stream_bytes), len(stream_bytes) // 12))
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
