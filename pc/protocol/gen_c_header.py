#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""
gen_c_header.py —— 从 jetson/config/protocol.yaml 生成 C 板侧的协议头文件

为什么要有这个工具
──────────────────
协议字段一定会增删（视觉那边加"底盘角速度"，电控这边加"热量"……）。
如果 C 板这边手写一份字段表，两边就要靠人工同步，迟早对不上，
而且是那种「编译能过、跑起来数值莫名其妙」的错 —— 最难查的那种。

所以沿用本项目已有的规矩：**protocol.yaml 是唯一定义**，C 板的头文件由它生成。
加一个字段的完整流程：

    ① 改 jetson/config/protocol.yaml（字段只能加在 fields 末尾！）
    ② 把该帧的 ver 加 1
    ③ python pc\protocol\gen_c_header.py          ← 本工具，重新生成 C 板头文件
    ④ 重新编译 C 板工程
    ⑤ 通知 Jetson 那边（板子不在身边就先把 protocol.yaml 准备好一起同步）

接收端对 ver 是宽容的：新版字段多了，老接收端只取自己认识的那一段；
长度对不上时 CRC 会挡住，丢帧计数，不会解出垃圾。

生成到哪里
──────────
默认：
    E:\\robomaster\\C\\chasis_test\\USER_Files\\2_Device\\Manifold\\dvc_manifold_proto.h

用法
────
    python pc\\protocol\\gen_c_header.py                 # 生成（覆盖）
    python pc\\protocol\\gen_c_header.py --check         # 只校验两边是否同步（退出码 1 = 不同步）
    python pc\\protocol\\gen_c_header.py --print         # 打印将生成的内容，不落盘
    python pc\\protocol\\gen_c_header.py --out 别的路径   # 生成到别处
    python pc\\protocol\\gen_c_header.py --frame vision_to_ec --frame ec_to_vision
"""
from __future__ import annotations

import argparse
import difflib
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))

from proto import Protocol, Schema, load_protocol  # noqa: E402


def _force_utf8_stdout() -> None:
    """中文 Windows 控制台默认 GBK，打印中文/符号会抛 UnicodeEncodeError。

    这里把控制台代码页切到 UTF-8，并把 stdout/stderr 也切成 UTF-8，
    这样无论在 cmd、PowerShell 还是在被程序捕获的管道里都不乱码。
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


# ────────────────────────────────────────────────────────────────────────────
#  C 侧的命名映射
#
#  yaml 里的帧名 → (C 前缀, C 结构体名, 中文说明, 方向)
#
#  ⚠ 加一条新帧时必须在这里加一行，否则生成器会报错提醒 ——
#    这样"C 板侧叫什么名字"永远是显式的决定，不会莫名其妙。
# ────────────────────────────────────────────────────────────────────────────
FRAME_MAP: Dict[str, Tuple[str, str, str, str]] = {
    "vision_to_ec": ("V2E", "Struct_RM_VisionToEc",
                     "视觉 → C 板：云台指令 + 目标信息",
                     "Jetson → C 板"),
    "ec_to_vision": ("E2V", "Struct_RM_EcToVision",
                     "C 板 → 视觉：弹速/热量/拨弹/档位/真实云台角",
                     "C 板 → Jetson"),
    "assist_to_ec": ("AST", "Struct_RM_AssistToEc",
                     "视觉 → C 板：给操作手的提示数据（标记坐标 + 数字）",
                     "Jetson → C 板"),
}

#  默认参与生成的帧（调试帧 cmd16/17 是 Jetson↔PC 的，与 C 板无关）
DEFAULT_FRAMES: List[str] = ["vision_to_ec", "ec_to_vision", "assist_to_ec"]

#  yaml 类型 → (C 类型宏, C 类型)
CTYPE: Dict[str, Tuple[str, str]] = {
    "u8":  ("RM_T_U8",  "uint8_t"),
    "i8":  ("RM_T_I8",  "int8_t"),
    "u16": ("RM_T_U16", "uint16_t"),
    "i16": ("RM_T_I16", "int16_t"),
    "u32": ("RM_T_U32", "uint32_t"),
    "i32": ("RM_T_I32", "int32_t"),
    "f32": ("RM_T_F32", "float"),
    "f64": ("RM_T_F64", "double"),
}


# ────────────────────────────────────────────────────────────────────────────
#  路径
# ────────────────────────────────────────────────────────────────────────────
def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def default_out_path() -> Path:
    """C 板工程里 Manifold 设备目录下的头文件。"""
    return (repo_root().parent / "C" / "chasis_test" / "USER_Files" /
            "2_Device" / "Manifold" / "dvc_manifold_proto.h")


# ────────────────────────────────────────────────────────────────────────────
#  头部固定部分（手写模板，不随字段变化）
# ────────────────────────────────────────────────────────────────────────────
PROLOGUE = r'''/* ============================================================================
 *  dvc_manifold_proto.h —— C 板 ↔ Jetson 视觉链路协议（字段表 + 帧编解码）
 *
 *  ##  ⚠⚠ 本文件是【自动生成】的，请不要手改  ⚠⚠
 *
 *  生成器： 视觉框架/pc/protocol/gen_c_header.py
 *  数据源： 视觉框架/jetson/config/protocol.yaml
 *  重新生成：python pc\protocol\gen_c_header.py
 *  校验同步：python pc\protocol\gen_c_header.py --check
 *
 *  ── 为什么是生成的而不是手写的 ──────────────────────────────────────────
 *  协议字段会增删。C 板这边如果手写字段表，两边就得人工同步，迟早对不上，
 *  而且是"编译能过、跑起来数值莫名其妙"的那种错 —— 最难查。
 *
 *      protocol.yaml = 唯一真相
 *      本文件        = 由它生成的 C 侧字段表
 *
 *  加一个字段的完整流程：
 *      ① 改 jetson/config/protocol.yaml（字段只能加在 fields 末尾！）
 *      ② 把该帧的 ver 加 1
 *      ③ python pc\protocol\gen_c_header.py
 *      ④ 重新编译 C 板工程
 *      ⑤ 通知 Jetson 那边同步 protocol.yaml
 *
 *  ── 帧格式（与 Jetson 端逐字节一致）─────────────────────────────────────
 *    +------+--------+------+--------+---------------+---------+
 *    | SOF  |  CMD   | VER  |  LEN   |    PAYLOAD    |  CRC16  |
 *    | 0xA5 | 1 byte | 1 B  | 2 (LE) |    LEN 字节    | 2 (LE)  |
 *    +------+--------+------+--------+---------------+---------+
 *
 *    CRC16 = CCITT-FALSE：poly 0x1021 / init 0xFFFF / 不反射 / xorout 0x0000
 *    覆盖范围 = SOF → PAYLOAD 末尾（不含 CRC 自身），小端存放
 *    标准校验值：CRC16("123456789") == 0x29B1   ← 写代码前先验这个
 *    载荷字段紧密排列、无 padding；全小端
 *
 *  ── 用法 ────────────────────────────────────────────────────────────────
 *  字段直接从结构体成员上取：
 *      Struct_RM_VisionToEc v;
 *      v.yaw_deg = 12.5f;
 *  帧的编解码用下面这几个函数：
 *      rm_proto_encode() / rm_proto_decode() / rm_proto_crc16()
 * ==========================================================================*/

#ifndef DVC_MANIFOLD_PROTO_H
#define DVC_MANIFOLD_PROTO_H

#include <stdint.h>
#include <stddef.h>
#include <string.h>

/* 字节序必须是小端（STM32F4 默认就是小端，这里只是把它钉死） */
#if defined(__BYTE_ORDER__) && defined(__ORDER_LITTLE_ENDIAN__)
#  if (__BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__)
#    error "本协议规定小端字节序，当前编译器不是小端"
#  endif
#endif

/* 静态断言（C 和 C++ 都能用） */
#ifdef __cplusplus
#  define RM_STATIC_ASSERT(cond, msg) static_assert(cond, msg)
#else
#  define RM_STATIC_ASSERT(cond, msg) _Static_assert(cond, msg)
#endif

#ifdef __cplusplus
static_assert(sizeof(float) == 4, "float 必须是 32 位 IEEE754（协议里 f32 就是 4 字节）");
#else
_Static_assert(sizeof(float) == 4, "float 必须是 32 位 IEEE754（协议里 f32 就是 4 字节）");
#endif

/* ═══════════════════════ 类型映射（yaml 的 type → C 类型）═════════════════ */
#define RM_T_U8   uint8_t
#define RM_T_I8   int8_t
#define RM_T_U16  uint16_t
#define RM_T_I16  int16_t
#define RM_T_U32  uint32_t
#define RM_T_I32  int32_t
#define RM_T_F32  float
#define RM_T_F64  double

/* ═══════════════════════ 帧头常量 ════════════════════════════════════════ */
#define RM_PROTO_SOF              0xA5u   /* 帧头 */
#define RM_PROTO_HEADER_SIZE      5u      /* SOF + CMD + VER + LEN(u16 LE) */
#define RM_PROTO_CRC_SIZE         2u      /* CRC16(u16 LE) */

/* LEN 超过这个值一律当垃圾处理。
 * 取值有两条约束：
 *   ① 要比实际会用到的帧都大（现在最大是 assist_to_ec 的 53 字节，留足余量）
 *   ② **必须 ≤ 接收缓冲长度 − 7**（帧头 5 + CRC 2），
 *      否则那种长度的"帧"永远拼不齐，会一直占着接收缓冲的头，
 *      把后面真正的帧挡在外面。dvc_manifold.h 里有静态断言盯着这一条。
 */
#define RM_PROTO_MAX_PAYLOAD      256u

'''

EPILOGUE = r'''
/* ═══════════════════════ 帧编解码原语 ═══════════════════════════════════ */

/**
 * @brief CRC16-CCITT-FALSE：poly 0x1021, init 0xFFFF, 不反射, xorout 0x0000
 * @param data 数据指针
 * @param len  长度（字节）
 * @return CRC 值
 *
 * 标准校验值：rm_proto_crc16((const uint8_t*)"123456789", 9) == 0x29B1
 */
static inline uint16_t rm_proto_crc16(const uint8_t *data, uint16_t len)
{
    uint16_t crc = 0xFFFFu;
    for (uint16_t i = 0; i < len; i++)
    {
        crc ^= (uint16_t)((uint16_t)data[i] << 8);
        for (uint8_t bit = 0; bit < 8; bit++)
        {
            if (crc & 0x8000u)
            {
                crc = (uint16_t)((uint16_t)(crc << 1) ^ 0x1021u);
            }
            else
            {
                crc = (uint16_t)(crc << 1);
            }
        }
    }
    return crc;
}

/**
 * @brief 组一帧：SOF | CMD | VER | LEN(u16 LE) | PAYLOAD | CRC16(u16 LE)
 * @param cmd          命令字
 * @param ver          协议版本
 * @param payload      载荷（按字段表紧密排列）
 * @param payload_len  载荷长度
 * @param out          输出缓冲
 * @param out_capacity 输出缓冲容量
 * @return 整帧字节数；0 = 缓冲不够
 */
static inline uint16_t rm_proto_encode(uint8_t cmd, uint8_t ver,
                                       const uint8_t *payload, uint16_t payload_len,
                                       uint8_t *out, uint16_t out_capacity)
{
    uint16_t total = (uint16_t)(RM_PROTO_HEADER_SIZE + payload_len + RM_PROTO_CRC_SIZE);
    if (out_capacity < total)
    {
        return 0;
    }
    out[0] = RM_PROTO_SOF;
    out[1] = cmd;
    out[2] = ver;
    out[3] = (uint8_t)(payload_len & 0xFFu);
    out[4] = (uint8_t)(payload_len >> 8);
    if (payload_len > 0)
    {
        memcpy(&out[RM_PROTO_HEADER_SIZE], payload, payload_len);
    }
    uint16_t crc = rm_proto_crc16(out, (uint16_t)(RM_PROTO_HEADER_SIZE + payload_len));
    out[RM_PROTO_HEADER_SIZE + payload_len] = (uint8_t)(crc & 0xFFu);
    out[RM_PROTO_HEADER_SIZE + payload_len + 1] = (uint8_t)(crc >> 8);
    return total;
}

/**
 * @brief 一整帧的解析结果
 */
typedef struct
{
    uint8_t cmd;            /* 命令字 */
    uint8_t ver;            /* 协议版本 */
    uint16_t payload_len;   /* 载荷长度 */
    const uint8_t *payload; /* 载荷首地址（指向调用者的缓冲，不拷贝） */
} Struct_RM_Frame;

/**
 * @brief 拆一帧（要求 buf 里已经有一整帧，且从帧头开始）
 * @param buf      字节流
 * @param buf_len  可用长度
 * @param frame    输出
 * @return true = 解出来了（CRC 已通过）；false = 不是完整帧或 CRC 不对
 */
static inline bool rm_proto_decode(const uint8_t *buf, uint16_t buf_len, Struct_RM_Frame *frame)
{
    if (buf_len < RM_PROTO_HEADER_SIZE)
    {
        return false;
    }
    if (buf[0] != RM_PROTO_SOF)
    {
        return false;
    }
    uint16_t len = (uint16_t)((uint16_t)buf[3] | ((uint16_t)buf[4] << 8));
    if (len > RM_PROTO_MAX_PAYLOAD)
    {
        return false;
    }
    uint16_t total = (uint16_t)(RM_PROTO_HEADER_SIZE + len + RM_PROTO_CRC_SIZE);
    if (buf_len < total)
    {
        return false;
    }
    uint16_t want = (uint16_t)((uint16_t)buf[RM_PROTO_HEADER_SIZE + len] |
                                ((uint16_t)buf[RM_PROTO_HEADER_SIZE + len + 1] << 8));
    uint16_t got = rm_proto_crc16(buf, (uint16_t)(RM_PROTO_HEADER_SIZE + len));
    if (want != got)
    {
        return false;
    }
    frame->cmd = buf[1];
    frame->ver = buf[2];
    frame->payload_len = len;
    frame->payload = &buf[RM_PROTO_HEADER_SIZE];
    return true;
}

#endif /* DVC_MANIFOLD_PROTO_H */
'''


# ────────────────────────────────────────────────────────────────────────────
#  逐帧生成
# ────────────────────────────────────────────────────────────────────────────
def emit_frame(sc: Schema, prefix: str, struct_name: str, desc: str, direction: str) -> str:
    out: List[str] = []
    out.append("")
    out.append("/* ═════════════════════════════════════════════════════════════════")
    out.append(" *  帧 %s：%s" % (sc.name, desc))
    out.append(" *  方向：%s    命令字：%d    版本：%d    固定区：%d 字节    整帧：%d 字节"
               % (direction, sc.cmd, sc.ver, sc.size, sc.size + 5 + 2))
    out.append(" * ═════════════════════════════════════════════════════════════════ */")
    out.append("#define RM_CMD_%-18s %du" % (sc.name.upper(), sc.cmd))
    out.append("#define RM_VER_%-18s %du" % (sc.name.upper(), sc.ver))
    out.append("#define RM_LEN_%-18s %du" % (sc.name.upper(), sc.size))
    out.append("")

    # 字段表（X 宏）：加一个字段只需要在这里加一行
    out.append("/* 字段表：X(字段名, 类型) —— 结构体、长度、校验全从这里长出来 */")
    out.append("#define RM_FIELDS_%s(X) \\" % sc.name.upper())
    lines = []
    for f in sc.fields:
        token = CTYPE[f.type][0]
        lines.append("    X(%-20s %-8s) \\" % (f.name + ",", token))
    # 去掉最后一行的续行反斜杠
    out.extend(lines[:-1])
    if len(lines) == 1:
        out.append("%s" % lines[0].rstrip(" \\"))
    else:
        out.append("%s" % lines[-1].rstrip(" \\"))
    out.append("")

    out.append("/* 结构体：packed 是必须的 —— 协议载荷没有对齐填充 */")
    out.append("#define RM_%s_MEMBER(name, type)   type name;" % prefix)
    out.append("typedef struct __attribute__((packed))")
    out.append("{")
    out.append("    RM_FIELDS_%s(RM_%s_MEMBER)" % (sc.name.upper(), prefix))
    out.append("} %s;" % struct_name)
    out.append("")
    out.append("RM_STATIC_ASSERT(sizeof(%s) == RM_LEN_%s," % (struct_name, sc.name.upper()))
    out.append("              \"%s 的固定区长度与 protocol.yaml 不一致（跑一下 gen_c_header.py）\");"
               % sc.name)
    out.append("")
    # 逐字段偏移断言：把字节布局钉死，任何对齐/打包改动都会在这里炸掉
    out.append("/* 逐字段偏移断言：保证结构体布局 == 协议载荷布局（没有对齐填充） */")
    for f in sc.fields:
        out.append("RM_STATIC_ASSERT(offsetof(%s, %s) == %d,"
                   % (struct_name, f.name, f.offset))
        out.append("              \"%s.%s 必须在偏移 %d\" );" % (sc.name, f.name, f.offset))
    out.append("")

    # 字段偏移表（给人看的，方便对着协议文档核对）
    out.append("/* 字段偏移（对照协议文档用） */")
    for f in sc.fields:
        out.append("/*   +%-3d %-18s %-4s %-6s  %s */"
                   % (f.offset, f.name, f.type, f.unit or "-", (f.desc or "").replace("\n", " ")))
    out.append("")
    return "\n".join(out)


def generate(proto: Protocol, frame_names: Sequence[str]) -> str:
    parts: List[str] = [PROLOGUE]

    # 逐帧
    for name in frame_names:
        if name not in FRAME_MAP:
            raise KeyError("生成器不认识帧 %r —— 请在 gen_c_header.py 的 FRAME_MAP 里加一行" % name)
        sc = proto.schema(name)
        if sc.cmd is None:
            raise ValueError("帧 %r 没有 cmd，不是独立帧" % name)
        prefix, struct_name, desc, direction = FRAME_MAP[name]
        parts.append(emit_frame(sc, prefix, struct_name, desc, direction))

    parts.append(EPILOGUE)
    return "".join(parts)


# ────────────────────────────────────────────────────────────────────────────
#  入口
# ────────────────────────────────────────────────────────────────────────────
def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="从 protocol.yaml 生成 C 板侧的协议头文件（dvc_manifold_proto.h）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""示例：
  python pc\\protocol\\gen_c_header.py                 生成并覆盖
  python pc\\protocol\\gen_c_header.py --check         校验两边是否同步（不同步返回 1）
  python pc\\protocol\\gen_c_header.py --print         只打印不落盘
""")
    ap.add_argument("--protocol", default=None, help="protocol.yaml 路径（默认 jetson/config/protocol.yaml）")
    ap.add_argument("--out", default=None, help="输出头文件路径（默认 C 板工程里的 Manifold 目录）")
    ap.add_argument("--frame", action="append", default=None,
                    help="只生成指定的帧（可重复）。默认：%s" % "、".join(DEFAULT_FRAMES))
    ap.add_argument("--check", action="store_true", help="只校验现有文件是否与 yaml 同步，不写文件")
    ap.add_argument("--print", dest="do_print", action="store_true", help="打印将生成的内容，不落盘")
    args = ap.parse_args(argv)

    proto = load_protocol(args.protocol)
    frame_names = args.frame if args.frame else list(DEFAULT_FRAMES)

    text = generate(proto, frame_names)

    # 摘要
    print("协议文件：%s" % proto.path)
    print("生成目标：%s" % (args.out or default_out_path()))
    print("")
    for name in frame_names:
        sc = proto.schema(name)
        print("  [cmd %-2d ver %d] %-16s 固定区 %3d 字节 → 整帧 %3d 字节  (%d 个字段)"
              % (sc.cmd, sc.ver, sc.name, sc.size, sc.size + 7, len(sc.fields)))
    print("")

    if args.do_print:
        sys.stdout.write(text)
        return 0

    out_path = Path(args.out) if args.out else default_out_path()

    if args.check:
        if not out_path.exists():
            print("[检查] 目标文件不存在：%s" % out_path)
            print("[检查] 结论：[不同步] 先跑一次生成")
            return 1
        old = out_path.read_text(encoding="utf-8")
        if old == text:
            print("[检查] 结论：[已同步] %s" % out_path)
            return 0
        print("[检查] 结论：[不同步] %s 与 protocol.yaml 对不上" % out_path)
        diff = list(difflib.unified_diff(old.splitlines(), text.splitlines(),
                                         fromfile="现有文件", tofile="按 yaml 应有的内容",
                                         lineterm="", n=2))
        for line in diff[:80]:
            print("  " + line)
        if len(diff) > 80:
            print("  …… 还有 %d 行差异" % (len(diff) - 80))
        print("")
        print("修复：python pc\\protocol\\gen_c_header.py")
        return 1

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(text, encoding="utf-8", newline="\n")
    print("已生成：%s（%d 字节）" % (out_path, len(text.encode("utf-8"))))
    print("下一步：把 C 板工程里的 dvc_manifold.h/.cpp 一起编译。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
