#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
proto.py —— PC 端协议库（帧格式**只**由 jetson/config/protocol.yaml 驱动）

和 Jetson 端 jetson/src/comm/transport.cpp + jetson/src/comm/messages.cpp 逐字节一致：
  · 帧结构：SOF(0xA5) | CMD(u8) | VER(u8) | LEN(u16 LE) | PAYLOAD(LEN) | CRC16(u16 LE)
  · CRC16 = CCITT-FALSE（poly 0x1021, init 0xFFFF, 不反射, xorout 0x0000）
  · CRC 覆盖 SOF 到 PAYLOAD 末尾（**不含 CRC 自身**）
  · 载荷字段按 protocol.yaml 里的出现顺序紧密排列，**无 padding**
  · 字节序全小端

设计上的一条硬规矩：**协议不写死在代码里**。
字段表、命令字、版本号、变长记录结构全部从 yaml 读；
和电控组/官方确认之后改 protocol.yaml 即可，这套工具不用动。

用法：
    python pc/protocol/proto.py --selftest
    python pc/protocol/proto.py --gen-testfile tmp/test.bin
    python pc/protocol/proto.py --show-schema
"""
from __future__ import annotations

import argparse
import math
import os
import struct
import sys
from dataclasses import dataclass, field as dc_field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

try:
    import yaml
except ImportError:  # pragma: no cover
    sys.stderr.write("需要 pyyaml：pip install pyyaml\n")
    raise


def _force_utf8_stdout() -> None:
    """中文 Windows 控制台默认 GBK，打印中文/符号会抛 UnicodeEncodeError。

    这里把控制台代码页切到 UTF-8，stdout/stderr 也切成 UTF-8，
    这样在 cmd / PowerShell / 被程序捕获的管道里都不会乱码。
    """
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

# ---------------------------------------------------------------- 常量

SOF = 0xA5
HEADER_SIZE = 5          # SOF + CMD + VER + LEN(u16 LE)
CRC_SIZE = 2
CRC_ALGORITHM = "CCITT-FALSE"

TYPE_WIDTHS: Dict[str, int] = {
    "u8": 1, "i8": 1,
    "u16": 2, "i16": 2,
    "u32": 4, "i32": 4,
    "f32": 4, "f64": 8,
}

# struct 格式：全小端
TYPE_PACK: Dict[str, str] = {
    "u8": "<B", "i8": "<b",
    "u16": "<H", "i16": "<h",
    "u32": "<I", "i32": "<i",
    "f32": "<f", "f64": "<d",
}

INT_RANGES: Dict[str, Tuple[int, int]] = {
    "u8": (0, 0xFF),
    "i8": (-0x80, 0x7F),
    "u16": (0, 0xFFFF),
    "i16": (-0x8000, 0x7FFF),
    "u32": (0, 0xFFFFFFFF),
    "i32": (-0x80000000, 0x7FFFFFFF),
}


# ---------------------------------------------------------------- CRC

def crc16_ccitt_false(data: bytes) -> int:
    """CRC16/CCITT-FALSE：poly 0x1021, init 0xFFFF, 不反射, xorout 0x0000。

    和 jetson/src/comm/transport.cpp 里的 rm::tx::crc16() 逐位一致。
    标准校验值：crc16_ccitt_false(b"123456789") == 0x29B1
    """
    crc = 0xFFFF
    for b in bytes(data):
        crc ^= (b & 0xFF) << 8
        for _ in range(8):
            if crc & 0x8000:
                crc = ((crc << 1) ^ 0x1021) & 0xFFFF
            else:
                crc = (crc << 1) & 0xFFFF
    return crc


# ---------------------------------------------------------------- 字段 / 模式

@dataclass
class Field:
    """一个字段的定义（含它在固定区里的字节偏移）。"""
    name: str
    type: str
    unit: str = ""
    desc: str = ""
    offset: int = 0

    @property
    def width(self) -> int:
        return TYPE_WIDTHS[self.type]

    @property
    def is_float(self) -> bool:
        return self.type in ("f32", "f64")


class Schema:
    """一段载荷的格式定义（固定区）。"""

    def __init__(self, name: str, cmd: Optional[int], ver: int,
                 fields: Sequence[Field], desc: str = "") -> None:
        self.name = name
        self.cmd = cmd
        self.ver = ver
        self.desc = desc
        self.fields: List[Field] = list(fields)
        self._index: Dict[str, int] = {f.name: i for i, f in enumerate(self.fields)}
        off = 0
        for f in self.fields:
            f.offset = off
            off += f.width
        self.size = off          # 固定区字节数

    # -- 查询 --
    def index_of(self, name: str) -> int:
        return self._index.get(name, -1)

    def field(self, name: str) -> Optional[Field]:
        idx = self.index_of(name)
        return self.fields[idx] if idx >= 0 else None

    def offset_of(self, idx: int) -> int:
        if idx < 0 or idx >= len(self.fields):
            return 0
        return self.fields[idx].offset

    def width_of(self, idx: int) -> int:
        if idx < 0 or idx >= len(self.fields):
            return 0
        return self.fields[idx].width

    def __repr__(self) -> str:  # pragma: no cover
        return "<Schema %s cmd=%s ver=%d size=%d>" % (self.name, self.cmd, self.ver, self.size)


class Protocol:
    """protocol.yaml 的内存表示。"""

    def __init__(self, doc: Dict[str, Any], path: str = "") -> None:
        self.path = path
        self.meta: Dict[str, Any] = dict(doc.get("meta") or {})
        self.schemas: Dict[str, Schema] = {}
        self.frames: Dict[str, Schema] = {}
        self.records: Dict[str, Schema] = {}
        for fr in doc.get("frames") or []:
            if not isinstance(fr, dict):
                continue
            sc = _build_schema(fr)
            if sc is None:
                continue
            self.schemas[sc.name] = sc
            self.frames[sc.name] = sc
        for rec in doc.get("records") or []:
            if not isinstance(rec, dict):
                continue
            sc = _build_schema(rec)
            if sc is None:
                continue
            self.schemas[sc.name] = sc
            self.records[sc.name] = sc
        self.by_cmd: Dict[int, Schema] = {
            sc.cmd: sc for sc in self.frames.values() if sc.cmd is not None
        }

    def schema(self, name: str) -> Schema:
        if name not in self.schemas:
            raise KeyError("protocol.yaml 里没有叫 %r 的 schema" % name)
        return self.schemas[name]

    def frame_by_cmd(self, cmd: int) -> Optional[Schema]:
        return self.by_cmd.get(cmd)


def _build_schema(node: Dict[str, Any]) -> Optional[Schema]:
    name = node.get("name")
    if not name:
        return None
    cmd = node.get("cmd")
    cmd_i = int(cmd) if cmd is not None else None
    ver = int(node.get("ver", 1) or 1)
    fields: List[Field] = []
    for f in node.get("fields") or []:
        if not isinstance(f, dict):
            continue
        fname = f.get("name")
        ftype = f.get("type")
        if not fname or ftype not in TYPE_WIDTHS:
            continue
        fields.append(Field(
            name=str(fname),
            type=str(ftype),
            unit=str(f.get("unit") or ""),
            desc=str(f.get("desc") or ""),
        ))
    return Schema(str(name), cmd_i, ver, fields, str(node.get("desc") or ""))


# ---------------------------------------------------------------- 路径

def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def default_protocol_path() -> Path:
    return _repo_root() / "jetson" / "config" / "protocol.yaml"


def default_config_path() -> Path:
    return _repo_root() / "jetson" / "config" / "rm_config.yaml"


def load_protocol(path: Optional[str] = None) -> Protocol:
    """读 protocol.yaml（pyyaml，不自己写解析器）。"""
    p = Path(path) if path else default_protocol_path()
    if not p.exists():
        raise FileNotFoundError("找不到协议定义文件：%s" % p)
    with open(p, "r", encoding="utf-8") as fh:
        doc = yaml.safe_load(fh)
    if not isinstance(doc, dict):
        raise ValueError("%s 的内容不是一张映射表" % p)
    return Protocol(doc, str(p))


def load_config(path: Optional[str] = None) -> Dict[str, Any]:
    """读 rm_config.yaml（参数总源）。"""
    p = Path(path) if path else default_config_path()
    if not p.exists():
        raise FileNotFoundError("找不到参数文件：%s" % p)
    with open(p, "r", encoding="utf-8") as fh:
        doc = yaml.safe_load(fh)
    return doc if isinstance(doc, dict) else {}


# ---------------------------------------------------------------- 载荷

def _pack_value(ftype: str, value: Any) -> bytes:
    """按字段类型做窄化转换后打包（小端）。

    和 C++ 的 put_raw() 一致：整数是 static_cast（向零截断 + 回绕），
    浮点是 static_cast<float>/double。
    """
    if ftype in ("f32", "f64"):
        v = float(value)
        try:
            return struct.pack(TYPE_PACK[ftype], v)
        except OverflowError:
            return struct.pack(TYPE_PACK[ftype], math.inf if v > 0 else -math.inf)
    # 整数：先按 C++ 的语义向零截断，再按位宽回绕
    iv = int(value)          # Python 的 int() 也是向零截断
    lo, hi = INT_RANGES[ftype]
    span = hi - lo + 1
    iv = ((iv - lo) % span) + lo
    return struct.pack(TYPE_PACK[ftype], iv)


def _unpack_value(ftype: str, raw: bytes) -> Any:
    return struct.unpack(TYPE_PACK[ftype], raw)[0]


class Payload:
    """一帧的载荷：固定区（按 schema 排布）+ 可选变长区。"""

    def __init__(self, schema: Optional[Schema] = None,
                 data: Optional[bytes] = None) -> None:
        self.schema = schema
        if data is None:
            self.buf = bytearray(schema.size if schema else 0)
        else:
            self.buf = bytearray(data)

    # -- 读写 --
    def set(self, field: str, value: Any) -> bool:
        if self.schema is None:
            return False
        f = self.schema.field(field)
        if f is None:
            return False
        off = f.offset
        if off + f.width > len(self.buf):
            return False
        self.buf[off:off + f.width] = _pack_value(f.type, value)
        return True

    def get(self, field: str) -> Any:
        if self.schema is None:
            return None
        f = self.schema.field(field)
        if f is None:
            return None
        off = f.offset
        if off + f.width > len(self.buf):
            return None
        return _unpack_value(f.type, bytes(self.buf[off:off + f.width]))

    def get_int(self, field: str) -> Optional[int]:
        v = self.get(field)
        return None if v is None else int(v)

    # -- 变长区 --
    def append_record(self, rec: Schema, values: "Payload") -> None:
        """按记录 schema 追加一条定长记录（缺失的字段补 0）。"""
        old = len(self.buf)
        self.buf.extend(b"\x00" * rec.size)
        for f in rec.fields:
            v = values.get(f.name)
            if v is None:
                continue
            self.buf[old + f.offset:old + f.offset + f.width] = _pack_value(f.type, v)

    def records(self, rec: Schema, fixed_size: int) -> List["Payload"]:
        """把变长区按记录 schema 切成一组 Payload。"""
        out: List[Payload] = []
        body = bytes(self.buf)
        if rec.size <= 0 or len(body) <= fixed_size:
            return out
        n = (len(body) - fixed_size) // rec.size
        for i in range(n):
            chunk = body[fixed_size + i * rec.size: fixed_size + (i + 1) * rec.size]
            out.append(Payload(rec, chunk))
        return out

    # -- 杂项 --
    def size(self) -> int:
        return len(self.buf)

    def to_bytes(self) -> bytes:
        return bytes(self.buf)

    def as_dict(self) -> Dict[str, Any]:
        """按 schema 顺序取出所有字段（载荷被截断时缺字段就不出现）。"""
        out: Dict[str, Any] = {}
        if self.schema is None:
            return out
        for f in self.schema.fields:
            if f.offset + f.width > len(self.buf):
                continue
            out[f.name] = _unpack_value(f.type, bytes(self.buf[f.offset:f.offset + f.width]))
        return out

    def __repr__(self) -> str:  # pragma: no cover
        return "<Payload %s len=%d>" % (self.schema.name if self.schema else "?", len(self.buf))


# ---------------------------------------------------------------- 组帧 / 拆帧

def encode_frame(cmd: int, payload: Payload) -> bytes:
    """组一帧：SOF | CMD | VER | LEN(u16 LE) | PAYLOAD | CRC16(u16 LE)。"""
    ver = payload.schema.ver if payload.schema is not None else 1
    body = payload.to_bytes()
    head = bytes((SOF, cmd & 0xFF, ver & 0xFF)) + struct.pack("<H", len(body) & 0xFFFF)
    out = head + body
    crc = crc16_ccitt_false(out)
    return out + struct.pack("<H", crc & 0xFFFF)


class DecodeStats:
    """解码过程的统计（对应 C++ 的 crc_errors / resyncs）。"""

    def __init__(self) -> None:
        self.crc_errors = 0       # CRC 校验失败的候选帧数
        self.resyncs = 0          # 放弃当前候选、重新寻找 SOF 的次数（含 CRC 错帧）
        self.skipped_bytes = 0    # 被判定为垃圾而跳过的字节数
        self.pos = 0              # 下一次从哪里继续找（失败时的恢复点）

    def __repr__(self) -> str:  # pragma: no cover
        return "<DecodeStats crc_errors=%d resyncs=%d skipped=%d>" % (
            self.crc_errors, self.resyncs, self.skipped_bytes)


def _find_next_valid_frame(data: bytes, start: int) -> Optional[int]:
    """从 start 开始，找下一个能解出**完整且 CRC 通过**的帧的位置；找不到返回 None。

    ⚠ 为什么不能只看"后面还有没有 SOF"：
      载荷里本来就会出现 0xA5 字节（f32 的一个字节就是 0xA5），
      所以"后面还有 SOF"根本不能证明前面那段是垃圾 —— 用它判断会误杀正在收的半帧。
      串口是有序字节流：真帧没收全时，它后面不可能先出现一个**完整**的帧。
      所以判据必须是"后面有没有一个完整且 CRC 正确的帧"。

    （jetson/src/comm/transport.cpp 的 decode_frame 用的是同一套判据，两边保持一致。）
    """
    n = len(data)
    i = start
    while i < n:
        if data[i] != SOF:
            i += 1
            continue
        if n - i < HEADER_SIZE:
            return None
        length = data[i + 3] | (data[i + 4] << 8)
        total = HEADER_SIZE + length + CRC_SIZE
        if n - i < total:
            i += 1
            continue
        want = data[i + HEADER_SIZE + length] | (data[i + HEADER_SIZE + length + 1] << 8)
        got = crc16_ccitt_false(data[i:i + HEADER_SIZE + length])
        if want != got:
            i += 1
            continue
        return i
    return None


def decode_frame(buf: bytes,
                 offset: int = 0,
                 protocol: Optional[Protocol] = None,
                 stats: Optional[DecodeStats] = None) -> Optional[Tuple[int, Payload, int]]:
    """从 buf[offset:] 里解出一帧。

    行为和 C++ 的 rm::tx::decode_frame() 一致：
      · 从任意位置开始扫 SOF，前面的垃圾不影响这一帧
      · 头没收全 → 返回 None，等更多字节
      · 载荷没收全 → 若后面还有一个**完整且 CRC 正确**的帧，说明当前这段是垃圾，
        继续往后扫；否则等更多字节
      · CRC 错 → 继续往后扫并计数（重同步）
      · 成功 → 返回 (cmd, payload, 帧末尾偏移)

    失败时通过 stats.pos 给出恢复点（确定是垃圾的部分可以被丢掉）。
    """
    data = bytes(buf)
    n = len(data)
    i = max(0, int(offset))
    own_stats = stats is None
    if own_stats:
        stats = DecodeStats()

    while True:
        # ① 扫 SOF（前面的垃圾、上一帧的尾巴都不该影响这一帧）
        skipped = 0
        while i < n and data[i] != SOF:
            i += 1
            skipped += 1
        if skipped:
            stats.skipped_bytes += skipped
        if i >= n:
            stats.pos = n
            return None
        if n - i < HEADER_SIZE:
            stats.pos = i          # 头还没收全，等下一批
            return None

        length = data[i + 3] | (data[i + 4] << 8)
        total = HEADER_SIZE + length + CRC_SIZE
        if n - i < total:
            # 载荷没收全 —— 后面如果还有一个完整且 CRC 正确的帧，
            # 说明当前这个帧头是噪声（多半是干扰打出来的 0xA5），跳过它继续往后找；
            # 找不到就说明真的还没收全，等下一批。
            # ⚠ 早先这里用的是"后面还有别的 SOF 就是垃圾"这种土办法，会误杀正在收的半帧 ——
            #   载荷里本来就有 0xA5 字节（f32 的一个字节就是 0xA5）。
            #   代价：cmd1/cmd3 各含好几个 f32，一帧里出现 0xA5 的概率约 2%，
            #   一旦这一帧被串口读切成两半，就必丢。
            nxt = _find_next_valid_frame(data, i + 1)
            if nxt is None:
                stats.pos = i          # 等更多字节
                return None
            stats.resyncs += 1
            stats.skipped_bytes += 1
            i = nxt
            continue

        want = data[i + HEADER_SIZE + length] | (data[i + HEADER_SIZE + length + 1] << 8)
        got = crc16_ccitt_false(data[i:i + HEADER_SIZE + length])
        if want != got:
            stats.crc_errors += 1
            stats.resyncs += 1
            stats.skipped_bytes += 1
            i += 1                # CRC 不对 → 挪一位重新找
            continue

        cmd = data[i + 1]
        body = data[i + HEADER_SIZE:i + HEADER_SIZE + length]
        schema = protocol.frame_by_cmd(cmd) if protocol is not None else None
        payload = Payload(schema, body)
        # 帧头里的 VER 留给上层做旧帧兼容（schema 只有最新版；旧 VER 4 debug_frame 固定区少 9 字节）
        payload.wire_ver = data[i + 2]
        stats.pos = i + total
        return (cmd, payload, i + total)


class Decoder:
    """带缓冲的解码器：喂字节 → 取帧（跨批次拼接、自动重同步）。"""

    def __init__(self, protocol: Optional[Protocol] = None) -> None:
        self.protocol = protocol if protocol is not None else load_protocol()
        self.buf = bytearray()
        self.stats = DecodeStats()

    def feed(self, data: bytes) -> None:
        self.buf.extend(data)

    def next_frame(self) -> Optional[Tuple[int, Payload, bytes]]:
        """取下一帧，返回 (cmd, payload, 原始帧字节)；没有完整帧返回 None。"""
        while True:
            before = self.stats.pos
            res = decode_frame(bytes(self.buf), 0, self.protocol, self.stats)
            if res is None:
                # 丢掉确定是垃圾的部分，剩下的留着等下一批
                if self.stats.pos > 0:
                    del self.buf[:self.stats.pos]
                return None
            cmd, payload, end = res
            raw = bytes(self.buf[:end])
            del self.buf[:end]
            return (cmd, payload, raw)


# ---------------------------------------------------------------- 业务层封装

def _payload_from_dict(schema: Schema, values: Dict[str, Any]) -> Payload:
    p = Payload(schema)
    for k, v in values.items():
        if not p.set(k, v):
            raise KeyError("%s 里没有字段 %r" % (schema.name, k))
    return p


def encode_vision_to_ec(values: Dict[str, Any], protocol: Optional[Protocol] = None) -> bytes:
    """编码一帧 vision_to_ec（视觉 → C 板）。"""
    proto = protocol if protocol is not None else load_protocol()
    schema = proto.schema("vision_to_ec")
    return encode_frame(schema.cmd, _payload_from_dict(schema, values))


def decode_vision_to_ec(buf: bytes,
                        offset: int = 0,
                        protocol: Optional[Protocol] = None,
                        stats: Optional[DecodeStats] = None
                        ) -> Optional[Tuple[Dict[str, Any], int]]:
    """解一帧 vision_to_ec，返回 (字段字典, 新偏移)；不是这一帧返回 None。"""
    proto = protocol if protocol is not None else load_protocol()
    schema = proto.schema("vision_to_ec")
    res = decode_frame(buf, offset, proto, stats)
    if res is None:
        return None
    cmd, payload, end = res
    if cmd != schema.cmd:
        return None
    return (payload.as_dict(), end)


def encode_ec_to_vision(values: Dict[str, Any], protocol: Optional[Protocol] = None) -> bytes:
    """编码一帧 ec_to_vision（C 板 → 视觉）。"""
    proto = protocol if protocol is not None else load_protocol()
    schema = proto.schema("ec_to_vision")
    return encode_frame(schema.cmd, _payload_from_dict(schema, values))


def decode_ec_to_vision(buf: bytes,
                        offset: int = 0,
                        protocol: Optional[Protocol] = None,
                        stats: Optional[DecodeStats] = None
                        ) -> Optional[Tuple[Dict[str, Any], int]]:
    """解一帧 ec_to_vision，返回 (字段字典, 新偏移)。"""
    proto = protocol if protocol is not None else load_protocol()
    schema = proto.schema("ec_to_vision")
    res = decode_frame(buf, offset, proto, stats)
    if res is None:
        return None
    cmd, payload, end = res
    if cmd != schema.cmd:
        return None
    return (payload.as_dict(), end)


def encode_debug_frame(values: Dict[str, Any],
                       dets: Optional[Sequence[Dict[str, Any]]] = None,
                       protocol: Optional[Protocol] = None) -> bytes:
    """编码一帧 debug_frame（视觉 → PC 调试通道）。

    变长区：固定区之后是 N 条 det 记录，每条记录的长度 = det schema 的固定区长度。
    n_det 字段**自动**等于记录条数（和变长区必须一致）。
    """
    proto = protocol if protocol is not None else load_protocol()
    schema = proto.schema("debug_frame")
    rec = proto.schema("det")
    dets = list(dets or [])
    vals = dict(values)
    given = vals.get("n_det")
    vals["n_det"] = len(dets)
    if given is not None and int(given) != len(dets):
        sys.stderr.write("[proto] 警告：n_det=%s 与实际记录数 %d 不一致，已按记录数填 %d\n"
                         % (given, len(dets), len(dets)))
    payload = _payload_from_dict(schema, vals)
    for det in dets:
        recp = _payload_from_dict(rec, det)
        payload.append_record(rec, recp)
    return encode_frame(schema.cmd, payload)


def decode_debug_frame(buf: bytes,
                       offset: int = 0,
                       protocol: Optional[Protocol] = None,
                       stats: Optional[DecodeStats] = None
                       ) -> Optional[Tuple[Dict[str, Any], List[Dict[str, Any]], int]]:
    """解一帧 debug_frame，返回 (固定区字段, det 记录列表, 新偏移)。"""
    proto = protocol if protocol is not None else load_protocol()
    schema = proto.schema("debug_frame")
    rec = proto.schema("det")
    res = decode_frame(buf, offset, proto, stats)
    if res is None:
        return None
    cmd, payload, end = res
    if cmd != schema.cmd:
        return None
    vals, dets = debug_parts(proto, payload)
    return (vals, dets, end)


# debug_frame VER 5 末尾追加的字段（旧 VER 4 帧里没有，固定区少 9 字节）。
# 解码旧录制时必须从当前 schema.size 里减掉，才能从正确的偏移切变长 det 记录。
DEBUG_V5_TAIL_FIELDS = ("img_w", "img_h", "marks_valid", "drop_m")


def debug_fixed_size(proto: Protocol, payload: Payload) -> int:
    """debug_frame 这一帧实际用的固定区长度（兼容 VER 4 旧帧）。"""
    schema = proto.schema("debug_frame")
    fixed = schema.size
    wire_ver = getattr(payload, "wire_ver", None)
    if wire_ver is not None and wire_ver < 5:
        # 帧头明确写了 VER<5：固定区只有追加字段之前的部分（75 字节），
        # 不能拿后面 det 记录的字节当新字段读
        for name in DEBUG_V5_TAIL_FIELDS:
            f = schema.field(name)
            if f is not None:
                fixed -= f.width
        return max(0, fixed)
    for name in DEBUG_V5_TAIL_FIELDS:
        f = schema.field(name)
        if f is not None and payload.get(name) is None:
            fixed -= f.width
    return max(0, fixed)


def debug_parts(proto: Protocol, payload: Payload) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """拆 debug_frame 载荷 → (固定区字段, det 记录列表)；VER 4 旧帧不吐出新版尾巴字段。"""
    schema = proto.schema("debug_frame")
    rec = proto.schema("det")
    fixed = debug_fixed_size(proto, payload)
    vals = payload.as_dict()
    if fixed < schema.size:
        for name in DEBUG_V5_TAIL_FIELDS:
            vals.pop(name, None)
    dets = [rp.as_dict() for rp in payload.records(rec, fixed)]
    return vals, dets


def n_det_consistent(values: Dict[str, Any], dets: Sequence[Dict[str, Any]]) -> bool:
    """检查 debug 帧的 n_det 字段和变长区实际记录数是否一致。"""
    return int(values.get("n_det", -1)) == len(dets)


# ---------------------------------------------------------------- 操作手提示 / 合成画面
def encode_assist_frame(values: Dict[str, Any],
                        protocol: Optional[Protocol] = None) -> bytes:
    """编码一帧 assist_to_ec（视觉 → C 板，给操作手的标记坐标 + 数字）。"""
    proto = protocol if protocol is not None else load_protocol()
    schema = proto.schema("assist_to_ec")
    return encode_frame(schema.cmd, _payload_from_dict(schema, values))


def decode_assist_frame(buf: bytes,
                        offset: int = 0,
                        protocol: Optional[Protocol] = None,
                        stats: Optional[DecodeStats] = None
                        ) -> Optional[Tuple[Dict[str, Any], int]]:
    """解一帧 assist_to_ec，返回 (字段字典, 新偏移)。"""
    proto = protocol if protocol is not None else load_protocol()
    schema = proto.schema("assist_to_ec")
    res = decode_frame(buf, offset, proto, stats)
    if res is None:
        return None
    cmd, payload, end = res
    if cmd != schema.cmd:
        return None
    return (payload.as_dict(), end)


def encode_image_frame(jpeg: bytes, width: int, height: int,
                       seq: int = 0, ts_ms: int = 0,
                       protocol: Optional[Protocol] = None) -> bytes:
    """编码一帧 debug_image（视觉 → PC，叠加后的合成画面）。

    固定区 14 字节，JPEG 原样追在后面。
    """
    proto = protocol if protocol is not None else load_protocol()
    schema = proto.schema("debug_image")
    vals = {"seq": seq, "ts_ms": ts_ms, "width": width, "height": height,
            "jpeg_len": len(jpeg)}
    payload = _payload_from_dict(schema, vals)
    payload.buf.extend(jpeg)
    return encode_frame(schema.cmd, payload)


def decode_image_frame(buf: bytes,
                       offset: int = 0,
                       protocol: Optional[Protocol] = None,
                       stats: Optional[DecodeStats] = None
                       ) -> Optional[Tuple[Dict[str, Any], bytes, int]]:
    """解一帧 debug_image，返回 (固定区字段, JPEG 字节, 新偏移)。"""
    proto = protocol if protocol is not None else load_protocol()
    schema = proto.schema("debug_image")
    res = decode_frame(buf, offset, proto, stats)
    if res is None:
        return None
    cmd, payload, end = res
    if cmd != schema.cmd:
        return None
    vals = payload.as_dict()
    jpeg = bytes(payload.buf[schema.size:])
    n = vals.get("jpeg_len")
    if n is not None and 0 <= int(n) < len(jpeg):
        jpeg = jpeg[:int(n)]
    return (vals, jpeg, end)


# ---------------------------------------------------------------- 自检

def _fmt_f32(v: float) -> float:
    """把 double 收敛到 f32 能表示的最近值（比较时用）。"""
    return struct.unpack("<f", struct.pack("<f", v))[0]


def selftest(protocol_path: Optional[str] = None) -> int:
    """自检：CRC 标准值、编解码往返、CRC 检错、垃圾重同步、debug 变长区。"""
    proto = load_protocol(protocol_path)
    failures: List[str] = []

    def check(name: str, ok: bool, extra: str = "") -> None:
        print("  [%s] %s%s" % ("OK " if ok else "失败", name, (" —— " + extra) if extra else ""))
        if not ok:
            failures.append(name)

    print("协议文件：%s" % proto.path)
    print("命令字表：%s" % ", ".join("%s=%d" % (s.name, s.cmd) for s in proto.frames.values()))
    print()

    # ① CRC 标准校验值
    crc_std = crc16_ccitt_false(b"123456789")
    check("CRC16-CCITT-FALSE 标准值 crc16('123456789') == 0x29B1", crc_std == 0x29B1,
          "实测 0x%04X" % crc_std)

    # ② vision_to_ec 往返
    v2e = {
        "yaw_deg": 12.5, "pitch_deg": -3.25,
        "yaw_rate_deg_s": 0.0, "pitch_rate_deg_s": 0.0,
        "distance": 3.75, "omega_deg_s": 1.5,
        "valid": 1, "mode": 2, "target_id": 3, "flags": 5,
        "seq": 4242, "ts_ms": 123456789,
    }
    frame = encode_vision_to_ec(v2e, proto)
    schema = proto.schema("vision_to_ec")
    expect_len = HEADER_SIZE + schema.size + CRC_SIZE
    check("vision_to_ec 帧长度正确（头 5 + 固定区 %d + CRC 2 = %d）" % (schema.size, expect_len),
          len(frame) == expect_len, "实测 %d" % len(frame))
    check("帧头 SOF=0xA5 / CMD / VER / LEN 小端",
          frame[0] == SOF and frame[1] == schema.cmd and frame[2] == schema.ver
          and frame[3] | (frame[4] << 8) == schema.size)

    res = decode_vision_to_ec(frame, 0, proto)
    ok = res is not None
    check("vision_to_ec 解码成功", ok)
    if ok:
        got, _ = res
        same = True
        for k, want in v2e.items():
            g = got.get(k)
            if g is None:
                same = False
                break
            if isinstance(want, float):
                if abs(float(g) - _fmt_f32(float(want))) > 1e-6:
                    same = False
                    break
            elif int(g) != int(want):
                same = False
                break
        check("vision_to_ec 字段往返一致（%d 个字段）" % len(v2e), same,
              "" if same else "got=%r" % got)

    # ③ 故意翻转一个字节 → CRC 必须抓到
    bad = bytearray(frame)
    bad[HEADER_SIZE + 5] ^= 0x01          # 翻一个载荷里的位
    st = DecodeStats()
    r = decode_frame(bytes(bad), 0, proto, st)
    check("翻转 1 位后 CRC 报错（crc_errors=%d）" % st.crc_errors,
          r is None and st.crc_errors >= 1)

    # ④ 前面塞垃圾 → 还能重同步找到帧
    garbage = bytes([0x00, 0xFF, 0xA5, 0x11, 0x22, 0x33, 0xA5, 0x44])
    st2 = DecodeStats()
    r2 = decode_frame(garbage + frame, 0, proto, st2)
    ok2 = r2 is not None and r2[0] == schema.cmd
    check("前置垃圾字节后仍能重同步解出帧", ok2,
          "跳过垃圾 %d 字节，重同步 %d 次" % (st2.skipped_bytes, st2.resyncs))

    # ④b 半截帧 → 等更多字节（不误判）
    st3 = DecodeStats()
    r3 = decode_frame(frame[:-4], 0, proto, st3)
    check("半截帧不误判为完整帧（返回 None）", r3 is None and st3.crc_errors == 0)

    # ④c 半帧 + 载荷里含 0xA5 → 不能被误判成垃圾丢掉
    #     （载荷里本来就有 0xA5 字节：f32 的一个字节就是 0xA5。
    #       早先的解码器用"后面还有别的 SOF 就是垃圾"来判，会把这种半帧直接丢掉 ——
    #       而 cmd1/cmd3 各含好几个 f32，一帧里出现 0xA5 的概率约 2%。）
    ax_frame = None
    ax_cut = 0
    for c in range(1, 500):
        trial = dict(v2e)
        trial["yaw_deg"] = c * 0.01337
        p_ax = _payload_from_dict(schema, trial)
        body = p_ax.to_bytes()
        if b"\xa5" in body:
            ax_frame = encode_frame(schema.cmd, p_ax)
            ax_cut = HEADER_SIZE + body.index(b"\xa5") + 1   # 切在 0xA5 之后
            break
    check("能构造出载荷里含 0xA5 的帧", ax_frame is not None)
    if ax_frame is not None:
        dec_ax = Decoder(proto)
        dec_ax.feed(ax_frame[:ax_cut])
        check("半帧（载荷里有 0xA5）不误判为垃圾", dec_ax.next_frame() is None)
        dec_ax.feed(ax_frame[ax_cut:])
        nf_ax = dec_ax.next_frame()
        check("补齐后仍能解出这一帧（载荷里的 0xA5 不该害它被丢）",
              nf_ax is not None and nf_ax[0] == schema.cmd)

    # ⑤ debug 帧带 3 条 det
    #    ⚠ 2026-11-13 起 protocol.yaml 里删了 debug_frame/det（不再往 PC 发调试帧），
    #      这一段只在定义还在时才跑。
    dets = [
        {"x1": 100.0, "y1": 200.0, "x2": 110.0, "y2": 260.0,
         "x3": 180.0, "y3": 260.0, "x4": 170.0, "y4": 200.0,
         "conf": 0.9, "class_id": 3},
        {"x1": 300.0, "y1": 400.0, "x2": 310.0, "y2": 460.0,
         "x3": 380.0, "y3": 460.0, "x4": 370.0, "y4": 400.0,
         "conf": 0.75, "class_id": 5},
        {"x1": 500.0, "y1": 600.0, "x2": 512.0, "y2": 660.0,
         "x3": 580.0, "y3": 660.0, "x4": 568.0, "y4": 600.0,
         "conf": 0.55, "class_id": 13},
    ]
    if "debug_frame" in proto.schemas and "det" in proto.schemas:
        dbg = {
            "seq": 7, "ts_ms": 999999, "mode": 2, "valid": 1,
            "yaw_deg": 12.5, "pitch_deg": -3.25, "distance": 3.75,
            "flight_ms": 35.5, "yaw_rate_deg_s": 0.0, "pitch_rate_deg_s": 0.0,
            "omega_deg_s": 1.5,
            "target_px_x": 700.5, "target_px_y": 540.5,
            "drop_px_x": 710.0, "drop_px_y": 530.0,
            "aim_px_x": 705.0, "aim_px_y": 535.0,
            "armor_cam_x": 0.1, "armor_cam_y": 0.2, "armor_cam_z": 3.75,
        }
        dframe = encode_debug_frame(dbg, dets, proto)
        dres = decode_debug_frame(dframe, 0, proto)
        check("debug 帧解码成功", dres is not None)
        if dres:
            vals, got_dets, _ = dres
            check("debug 变长区解出 3 条 det 记录", len(got_dets) == 3, "实测 %d 条" % len(got_dets))
            same = len(got_dets) == 3
            if same:
                for i, (want, g) in enumerate(zip(dets, got_dets)):
                    for k, wv in want.items():
                        gv = g.get(k)
                        if gv is None or abs(float(gv) - _fmt_f32(float(wv))) > 1e-6:
                            same = False
            check("debug 3 条 det 内容往返一致", same)
            check("debug 的 n_det(%s) 与记录数(%d) 一致" % (vals.get("n_det"), len(got_dets)),
                  n_det_consistent(vals, got_dets))
            check("debug 固定区字段往返一致", vals.get("seq") == 7 and vals.get("mode") == 2
                  and abs(vals.get("yaw_deg", 0) - 12.5) < 1e-6)
    else:
        print("  [SKIP] protocol.yaml 里没有 debug_frame/det，跳过调试帧测试")

    # ⑥ ec_to_vision 往返
    #     VER 4 起没有 heat / enemy_hp（血量和热量由 C 板直接发给操作手端）
    #     VER 5 起没有 chassis_yaw_rate_deg_s（视觉不用底盘角速度）
    #     VER 6 起没有 friction_omega_rad_s（弹速改用裁判系统 0x0207 的初速度）
    #     VER 8 末尾新增 self_color（u8，偏移 +32，0=红方 1=蓝方）
    e2v = {"v0": 15.0, "dial_ready": 1, "mode": 2,
           "shoot_count": 1234, "gun_yaw_deg": 12.5, "gun_pitch_deg": -3.25,
           "ts_ms": 555555,
           # VER 3 新增相机自运动补偿；VER 7 字段改名 cam_vx/vy/vz
           "cam_vx": 1.5, "cam_vy": -0.5, "cam_vz": 3.0,
           "self_color": 1}
    ef = encode_ec_to_vision(e2v, proto)
    eres = decode_ec_to_vision(ef, 0, proto)
    ok6 = eres is not None and abs(eres[0].get("v0", 0) - 15.0) < 1e-6 \
        and eres[0].get("mode") == 2 and eres[0].get("shoot_count") == 1234 \
        and eres[0].get("self_color") == 1
    check("ec_to_vision 往返一致", ok6)

    # ⑥c VER 3 的相机自运动补偿（VER 5/6 分别删了底盘角速度和摩擦轮转速）
    e2v_schema = proto.schema("ec_to_vision")
    check("ec_to_vision VER 8", e2v_schema.ver == 8, "实测 VER %d" % e2v_schema.ver)
    check("ec_to_vision 固定区 33 字节（VER 8 末尾加了 self_color）",
          e2v_schema.size == 33, "实测 %d" % e2v_schema.size)
    if eres is not None:
        got = eres[0]
        check("ec_to_vision 相机平动速度往返一致（cam_vx/vy/vz）",
              abs(float(got.get("cam_vx", 0)) - 1.5) < 1e-6
              and abs(float(got.get("cam_vy", 0)) + 0.5) < 1e-6
              and abs(float(got.get("cam_vz", 0)) - 3.0) < 1e-6,
              "实测 x=%r y=%r z=%r" % (got.get("cam_vx"), got.get("cam_vy"),
                                      got.get("cam_vz")))
        check("ec_to_vision.self_color 往返一致（1=蓝方）",
              got.get("self_color") == 1, "实测 %r" % (got.get("self_color"),))

    # ⑥b 删掉的字段不能再回来：heat/enemy_hp 归 C 板直接发给操作手端；
    #     chassis_yaw_rate_deg_s 视觉不用，云台自己反向抵消底盘转动；
    #     friction_omega_rad_s 不用了，弹速改由裁判系统 0x0207 转发。
    missing_ok = all(e2v_schema.index_of(k) < 0
                     for k in ("heat", "enemy_hp", "chassis_yaw_rate_deg_s",
                               "friction_omega_rad_s", "chassis_vx", "chassis_vy",
                               "chassis_vz"))
    check("ec_to_vision 里没有已删或改名的旧字段",
          missing_ok)

    # ⑦ 跨批次拼接（半帧 + 后半帧）
    dec = Decoder(proto)
    dec.feed(frame[:4])
    check("半帧时取不到完整帧", dec.next_frame() is None)
    dec.feed(frame[4:])
    nf = dec.next_frame()
    check("补齐后能解出完整帧", nf is not None and nf[0] == schema.cmd)

    # ⑧ 操作手提示帧（cmd 3）：54 字节固定区（VER 3 末尾加 will_hit）
    if "assist_to_ec" in proto.schemas:
        asc = proto.schema("assist_to_ec")
        check("assist_to_ec 固定区 54 字节（VER 3 末尾加了 will_hit）", asc.size == 54, "实测 %d" % asc.size)
        av = {"seq": 7, "ts_ms": 123456, "valid": 1, "target_id": 3, "dist_m": 4.25,
              "aim_px_x": 640.0, "aim_px_y": 360.0, "drop_px_x": 600.0, "drop_px_y": 720.0,
              "target_px_x": 645.0, "target_px_y": 355.0,
              "img_w": 1440, "img_h": 1080, "flight_ms": 312.5,
              "yaw_deg": 3.5, "pitch_deg": -1.25, "px_frame": 0, "will_hit": 1}
        af = encode_assist_frame(av, proto)
        check("assist_to_ec 整帧 = 5 + 54 + 2", len(af) == 61, "实测 %d" % len(af))
        ar = decode_assist_frame(af, protocol=proto)
        check("assist_to_ec 往返一致",
              ar is not None and abs(ar[0]["aim_px_x"] - 640.0) < 1e-6
              and ar[0]["img_w"] == 1440 and ar[0]["target_id"] == 3
              and ar[0]["will_hit"] == 1)

    # ⑨ 合成画面（cmd 17）：14 字节头 + JPEG
    if "debug_image" in proto.schemas:
        dsc = proto.schema("debug_image")
        check("debug_image 固定区 14 字节", dsc.size == 14, "实测 %d" % dsc.size)
        jpeg = b"\xff\xd8" + b"Z" * 1000 + b"\xff\xd9"
        imf = encode_image_frame(jpeg, 720, 540, seq=2, ts_ms=888, protocol=proto)
        check("debug_image 整帧 = 5 + 14 + JPEG + 2", len(imf) == 5 + 14 + len(jpeg) + 2,
              "实测 %d" % len(imf))
        imr = decode_image_frame(imf, protocol=proto)
        check("debug_image 往返一致（JPEG 一字不差）",
              imr is not None and imr[1] == jpeg and imr[0]["width"] == 720)

    print()
    if failures:
        print("自检失败 %d 项：%s" % (len(failures), "、".join(failures)))
        return 1
    print("自检全部通过 ✔")
    return 0


# ---------------------------------------------------------------- 测试文件生成

def gen_testfile(path: str, protocol_path: Optional[str] = None) -> int:
    """生成一个测试用的字节流文件（给 protocol_dump / bridge_selftest 用）。

    内容：垃圾字节 → vision_to_ec → ec_to_vision → debug(3 条 det) → 一帧被翻坏的帧 → 再一帧好的。
    """
    proto = load_protocol(protocol_path)
    out = bytearray()
    out += bytes([0x00, 0x11, 0x22, 0xA5, 0x33, 0x44])   # 垃圾前缀

    for i in range(3):
        out += encode_vision_to_ec({
            "yaw_deg": 12.5 + i, "pitch_deg": -3.25 + 0.5 * i,
            "yaw_rate_deg_s": 0.0, "pitch_rate_deg_s": 0.0,
            "distance": 3.0 + 0.25 * i, "omega_deg_s": 0.5,
            "valid": 1, "mode": 2, "target_id": i, "flags": 0,
            "seq": 100 + i, "ts_ms": 1000 + i * 20,
        }, proto)

    out += encode_ec_to_vision({
        "v0": 15.0, "heat": 30.0 + 5.0, "dial_ready": 1, "mode": 2, "enemy_hp": 600,
        "shoot_count": 10 + i, "gun_yaw_deg": 12.5, "gun_pitch_deg": -3.25,
        "ts_ms": 2000,
    }, proto)

    dets = [
        {"x1": 100.0, "y1": 200.0, "x2": 110.0, "y2": 260.0, "x3": 180.0, "y3": 260.0,
         "x4": 170.0, "y4": 200.0, "conf": 0.91, "class_id": 3},
        {"x1": 300.0, "y1": 400.0, "x2": 310.0, "y2": 460.0, "x3": 380.0, "y3": 460.0,
         "x4": 370.0, "y4": 400.0, "conf": 0.78, "class_id": 5},
        {"x1": 500.0, "y1": 600.0, "x2": 512.0, "y2": 660.0, "x3": 580.0, "y3": 660.0,
         "x4": 568.0, "y4": 600.0, "conf": 0.62, "class_id": 13},
    ]
    out += encode_debug_frame({
        "seq": 1, "ts_ms": 3000, "mode": 2, "valid": 1,
        "yaw_deg": 12.5, "pitch_deg": -3.25, "distance": 3.0, "flight_ms": 33.5,
        "yaw_rate_deg_s": 0.0, "pitch_rate_deg_s": 0.0, "omega_deg_s": 0.5,
        "target_px_x": 700.0, "target_px_y": 540.0,
        "drop_px_x": 710.0, "drop_px_y": 530.0,
        "aim_px_x": 705.0, "aim_px_y": 535.0,
        "armor_cam_x": 0.1, "armor_cam_y": 0.2, "armor_cam_z": 3.0,
    }, dets, proto)

    # 一帧被翻坏的 vision_to_ec（CRC 应当抓到）
    bad = bytearray(encode_vision_to_ec({
        "yaw_deg": 1.0, "pitch_deg": 2.0, "yaw_rate_deg_s": 0.0, "pitch_rate_deg_s": 0.0,
        "distance": 5.0, "omega_deg_s": 0.0, "valid": 1, "mode": 1, "target_id": 0,
        "flags": 0, "seq": 999, "ts_ms": 8888,
    }, proto))
    bad[HEADER_SIZE + 6] ^= 0x08
    out += bad

    # 再来一帧好的，验证重同步之后还能继续解
    out += encode_vision_to_ec({
        "yaw_deg": 33.5, "pitch_deg": 1.5, "yaw_rate_deg_s": 0.0, "pitch_rate_deg_s": 0.0,
        "distance": 2.0, "omega_deg_s": 0.0, "valid": 0, "mode": 0, "target_id": 255,
        "flags": 0, "seq": 101, "ts_ms": 5000,
    }, proto)

    p = Path(path)
    if p.parent and str(p.parent):
        p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "wb") as fh:
        fh.write(bytes(out))
    print("已写出测试字节流：%s（%d 字节）" % (p, len(out)))
    return 0


# ---------------------------------------------------------------- 入口

def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="PC 端协议库：帧格式由 jetson/config/protocol.yaml 驱动（与 Jetson 端逐字节一致）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""示例：
  python pc/protocol/proto.py --selftest
  python pc/protocol/proto.py --gen-testfile tmp/test.bin
  python pc/protocol/proto.py --show-schema
""")
    ap.add_argument("--protocol", default=None, help="protocol.yaml 路径（默认 jetson/config/protocol.yaml）")
    ap.add_argument("--selftest", action="store_true", help="跑自检（CRC 标准值 / 往返 / 检错 / 重同步 / debug 变长区）")
    ap.add_argument("--gen-testfile", metavar="路径", default=None, help="生成一个测试字节流文件")
    ap.add_argument("--show-schema", action="store_true", help="打印从 yaml 读到的所有 schema")
    args = ap.parse_args(argv)

    if args.selftest:
        return selftest(args.protocol)

    if args.gen_testfile:
        return gen_testfile(args.gen_testfile, args.protocol)

    proto = load_protocol(args.protocol)
    if args.show_schema:
        print("协议文件：%s" % proto.path)
        print("meta：%s" % proto.meta)
        for sc in list(proto.frames.values()) + list(proto.records.values()):
            kind = "帧" if sc.cmd is not None else "记录"
            print("\n[%s] %s  cmd=%s  ver=%d  固定区=%d 字节  —— %s"
                  % (kind, sc.name, sc.cmd, sc.ver, sc.size, sc.desc))
            for f in sc.fields:
                print("    +%-3d %-18s %-4s %-6s # %s"
                      % (f.offset, f.name, f.type, f.unit, f.desc))
        print()
        return 0

    ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
