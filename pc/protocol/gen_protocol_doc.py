"""gen_protocol_doc.py —— 从 protocol.yaml 生成独立的 Markdown 字段表

输出的是字段表本身，不改写接口文档。接口文档从 pc/protocol/docs/07-接口文档.md 进入，
§9 的字段在 pc/protocol/docs/07-03-传输帧格式.md；改完 protocol.yaml 后可导出本表来核对。

用法：
    python pc/protocol/gen_protocol_doc.py                 # 打到 stdout
    python pc/protocol/gen_protocol_doc.py --out pc/out/protocol.md
    python pc/protocol/gen_protocol_doc.py --check        # 只检查协议文件是否自洽
"""
import argparse
import io
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import proto  # noqa: E402

FRAME_ORDER = ["vision_to_ec", "ec_to_vision", "assist_to_ec", "debug_frame", "debug_image"]


def frame_block(schema, prot, out):
    out.append("### `%s`（CMD %s, VER %d，固定区 %d 字节）" % (
        schema.name, schema.cmd, schema.ver, schema.size))
    out.append("")
    if getattr(schema, "desc", ""):
        out.append("> %s" % schema.desc)
        out.append("")

    out.append("| 偏移 | 字段 | 类型 | 单位 | 说明 |")
    out.append("|---|---|---|---|---|")
    for f in schema.fields:
        out.append("| %d | `%s` | %s | %s | %s |" % (
            f.offset, f.name, f.type, f.unit or "—", f.desc or ""))
    out.append("")

    # 变长区
    rec = prot.schemas.get("det")
    if schema.name == "debug_frame" and rec is not None:
        out.append("**变长区**：紧跟固定区，`n_det` 条 `det` 记录，每条 %d 字节。" % rec.size)
        out.append("")


def record_block(rec, out):
    out.append("### 记录 `%s`（%d 字节）" % (rec.name, rec.size))
    out.append("")
    if getattr(rec, "desc", ""):
        out.append("> %s" % rec.desc)
        out.append("")
    out.append("| 偏移 | 字段 | 类型 | 单位 | 说明 |")
    out.append("|---|---|---|---|---|")
    for f in rec.fields:
        out.append("| %d | `%s` | %s | %s | %s |" % (
            f.offset, f.name, f.type, f.unit or "—", f.desc or ""))
    out.append("")


def build(prot):
    out = []
    out.append("# 帧格式（由 pc/protocol/gen_protocol_doc.py 从 protocol.yaml 生成）")
    out.append("")
    meta = prot.meta
    out.append("| 项 | 值 |")
    out.append("|---|---|")
    out.append("| 协议版本 | %s |" % meta.get("version", "?"))
    out.append("| CRC | %s（poly 0x1021, init 0xFFFF, 不反射, xorout 0x0000） |" % meta.get("crc", "?"))
    out.append("| 字节序 | %s |" % meta.get("endian", "little"))
    out.append("| 帧结构 | SOF(0xA5) + CMD(u8) + VER(u8) + LEN(u16 LE) + PAYLOAD + CRC16(u16 LE) |")
    out.append("")

    out.append("## 命令字")
    out.append("")
    out.append("| CMD | 名称 | VER | 固定区字节 |")
    out.append("|---|---|---|---|")
    for name in FRAME_ORDER:
        sc = prot.frames.get(name)
        if sc is None:
            continue
        out.append("| %s | `%s` | %d | %d |" % (sc.cmd, sc.name, sc.ver, sc.size))
    out.append("")

    for name in FRAME_ORDER:
        sc = prot.frames.get(name)
        if sc is not None:
            frame_block(sc, prot, out)

    for name, rec in prot.records.items():
        record_block(rec, out)

    return "\n".join(out)


def check(prot, path=None):
    """协议文件自洽性检查（不是代码检查，纯粹看定义有没有互相矛盾）。

    还会检查一个**格式陷阱**：C++ 那边的手写解析器不支持多行标量，
    desc 写成跨行会让板子上直接读不出来（"缩进异常"）。这里提前拦住。
    """
    problems = []
    seen_cmd = {}
    for name, sc in prot.frames.items():
        if sc.cmd is None:
            problems.append("%s 没有 cmd" % name)
            continue
        if sc.cmd in seen_cmd:
            problems.append("cmd %d 被 %s 和 %s 重复使用" % (sc.cmd, seen_cmd[sc.cmd], name))
        seen_cmd[sc.cmd] = name
        if sc.size <= 0:
            problems.append("%s 固定区长度为 0" % name)
        if not sc.fields:
            problems.append("%s 没有字段" % name)
    for name, sc in prot.frames.items():
        if sc.ver < 1:
            problems.append("%s 的 ver=%d 非法（必须 ≥1）" % (name, sc.ver))
    # det 记录只服务于 debug_frame 的变长区。2026-11-13 起不再往 PC 发调试帧，
    # 这两样可以从 yaml 里删掉 —— 所以只有当 debug_frame 还在时才要求 det 配套。
    if "debug_frame" in prot.frames and "det" not in prot.records:
        problems.append("有 debug_frame 但没有 det 记录定义（变长区要用）")
    # 字段重名
    for name, sc in list(prot.frames.items()) + list(prot.records.items()):
        names = [f.name for f in sc.fields]
        dup = set(n for n in names if names.count(n) > 1)
        if dup:
            problems.append("%s 里字段重名：%s" % (name, ", ".join(sorted(dup))))
    # 多行标量：C++ 侧的手写解析器不支持，会在板子上报缩进异常
    if path:
        lines = io.open(path, encoding='utf-8').read().split('\n')
        prev = ''
        for i, raw in enumerate(lines, 1):
            t = raw.strip()
            if not t or t.startswith('#'):
                prev = raw
                continue
            ind = len(raw) - len(raw.lstrip())
            pind = len(prev) - len(prev.lstrip())
            if prev and ind > pind and ':' not in t and not t.startswith('-'):
                problems.append('第 %d 行是多行标量的续行（%s…）：C++ 解析器不支持，'
                                '请把 desc 写成一行' % (i, t[:20]))
            prev = raw

    # 用 u8 存可能超 255 的量
    for name, sc in list(prot.frames.items()) + list(prot.records.items()):
        for f in sc.fields:
            if f.type == "u8" and any(k in f.name for k in ("hp", "heat", "count", "ts_ms")):
                problems.append("%s.%s 用 u8 可能溢出（%s）" % (name, f.name, f.desc))
    return problems


def main(argv=None):
    ap = argparse.ArgumentParser(description="从 protocol.yaml 生成 Markdown 字段表")
    ap.add_argument("--protocol", default=None, help="协议文件，默认 jetson/config/protocol.yaml")
    ap.add_argument("--out", default="", help="写到这个文件（默认打到 stdout）")
    ap.add_argument("--check", action="store_true", help="只做自洽性检查")
    args = ap.parse_args(argv)

    prot = proto.load_protocol(args.protocol)
    problems = check(prot, prot.path)
    if problems:
        print("协议文件有 %d 处值得看的地方：" % len(problems))
        for p in problems:
            print("  ⚠ %s" % p)
    else:
        print("协议文件自洽性检查通过（%d 帧 / %d 记录）" % (len(prot.frames), len(prot.records)))
    if args.check:
        return 1 if problems else 0

    text = build(prot)
    if args.out:
        open(args.out, "w", encoding="utf-8").write(text)
        print("写到 %s（%d 字）" % (args.out, len(text)))
    else:
        print()
        print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
