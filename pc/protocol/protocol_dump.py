"""protocol_dump.py —— 把一段字节流解成人能看懂的文本

帧格式全从 jetson/config/protocol.yaml 读，这里不写死任何字段。

用法：
    # 解一个录下来的字节文件（最常用：板子上 /tmp/rm_debug.bin 拉回来看）
    python pc/protocol/protocol_dump.py --file pc/out/rm_debug.bin

    # 只解前 20 帧
    python pc/protocol/protocol_dump.py --file pc/out/rm_debug.bin --limit 20

    # 读串口（需要 pyserial）
    python pc/protocol/protocol_dump.py --serial COM5 --baud 460800

    # 顺带把原始十六进制打出来
    python pc/protocol/protocol_dump.py --file pc/out/rm_debug.bin --raw --limit 3
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import proto  # noqa: E402


def dump_hex(data, indent="    "):
    for off in range(0, len(data), 16):
        chunk = data[off:off + 16]
        hexs = " ".join("%02X" % b for b in chunk)
        text = "".join(chr(b) if 32 <= b < 127 else "." for b in chunk)
        print("%s%04X  %-47s  %s" % (indent, off, hexs, text))


def print_frame(cmd, payload, prot, save_img=""):
    schema = prot.frame_by_cmd(cmd)
    if schema is None:
        print("  未知命令字 0x%02X（载荷 %d 字节）" % (cmd, payload.size()))
        dump_hex(payload.to_bytes())
        return

    # 合成画面：别把 40 KB 的 JPEG 打成十六进制
    if schema.name == "debug_image":
        vals = payload.as_dict()
        jpeg = bytes(payload.buf[schema.size:])
        n = int(vals.get("jpeg_len", 0) or 0)
        if 0 < n <= len(jpeg):
            jpeg = jpeg[:n]
        print("  debug_image  cmd=%d  ver=%d  载荷=%d 字节"
              % (cmd, schema.ver, payload.size()))
        print("    seq = %s   ts_ms = %s" % (vals.get("seq"), vals.get("ts_ms")))
        print("    图像 %s×%s   JPEG %d 字节" % (vals.get("width"), vals.get("height"), len(jpeg)))
        if save_img:
            os.makedirs(save_img, exist_ok=True)
            fn = os.path.join(save_img, "img_%06d.jpg" % int(vals.get("seq", 0) or 0))
            open(fn, "wb").write(jpeg)
            print("    存到 %s" % fn)
        return

    print("  %s  cmd=%d  ver=%d  载荷=%d 字节" % (schema.name, cmd, schema.ver, payload.size()))
    values = payload.as_dict()
    if schema.name == "debug_frame" and "det" in prot.schemas:
        # 兼容 VER 4 旧帧（固定区 75 字节）和 VER 5（84 字节，带 img_w/img_h/marks_valid/drop_m）
        values, _ = proto.debug_parts(prot, payload)
    for f in schema.fields:
        v = values.get(f.name)
        if v is None:
            continue          # 旧帧没有的新追加字段不打印
        shown = ("%.6g" % v) if isinstance(v, float) else str(v)
        unit = (" " + f.unit) if f.unit else ""
        desc = ("   # " + f.desc) if f.desc else ""
        print("    %-18s = %-12s%s%s" % (f.name, shown, unit, desc))

    # 变长区（目前只有 debug_frame 有）
    rec = prot.schemas.get("det")
    if rec is not None and schema.name == "debug_frame":
        fixed = proto.debug_fixed_size(prot, payload)
        dets = payload.records(rec, fixed)
        print("    变长区 %d 字节 → %d 条 det 记录（每条 %d 字节）" % (
            payload.size() - fixed, len(dets), rec.size))
        for i, rp in enumerate(dets):
            rv = rp.as_dict()
            print("      det%-2d  (%.1f,%.1f) (%.1f,%.1f) (%.1f,%.1f) (%.1f,%.1f)  "
                  "conf=%.3f  class=%d" % (
                      i,
                      rv.get("x1", 0), rv.get("y1", 0), rv.get("x2", 0), rv.get("y2", 0),
                      rv.get("x3", 0), rv.get("y3", 0), rv.get("x4", 0), rv.get("y4", 0),
                      rv.get("conf", 0), rv.get("class_id", -1)))
        ndet = values.get("n_det", -1)
        if ndet != len(dets):
            print("    ⚠ n_det=%s 与变长区记录数 %d 不一致" % (ndet, len(dets)))


def dump_bytes(data, prot, limit, raw, save_img=""):
    dec = proto.Decoder(prot)
    dec.feed(data)
    n = 0
    while n < limit:
        got = dec.next_frame()
        if got is None:
            break
        cmd, payload, _ = got
        n += 1
        print("\n[帧 %d]" % n)
        if raw:
            print("  原始载荷:")
            dump_hex(payload.to_bytes())
        print_frame(cmd, payload, prot, save_img)
    print("\n===== 统计 =====")
    print("  解出 %d 帧，CRC 错 %d，重同步 %d，跳过垃圾 %d 字节，剩余缓冲 %d 字节" % (
        n, dec.stats.crc_errors, dec.stats.resyncs, dec.stats.skipped_bytes, len(dec.buf)))
    if n == 0 and data:
        print("  ⚠ 一帧都没解出来。先确认协议文件对不对、波特率/字节序是否一致。")


def dump_serial(port, baud, prot, limit, seconds, raw, save_img=""):
    try:
        import serial
    except ImportError:
        print("[error] 没装 pyserial。装一下：pip install pyserial")
        print("        或者先把串口数据存成文件，再用 --file 解。")
        return
    ser = serial.Serial(port, baud, timeout=0.1)
    print("串口 %s @ %d 8N1，读 %.1f 秒（Ctrl+C 提前结束）..." % (port, baud, seconds))
    dec = proto.Decoder(prot)
    n = 0
    t0 = time.time()
    try:
        while n < limit and time.time() - t0 < seconds:
            chunk = ser.read(4096)
            if not chunk:
                continue
            dec.feed(chunk)
            while n < limit:
                got = dec.next_frame()
                if got is None:
                    break
                cmd, payload, _ = got
                n += 1
                print("\n[帧 %d] %.3f s" % (n, time.time() - t0))
                if raw:
                    dump_hex(payload.to_bytes())
                print_frame(cmd, payload, prot)
    except KeyboardInterrupt:
        print("\n（中断）")
    finally:
        ser.close()
    print("\n===== 统计 =====\n  解出 %d 帧，CRC 错 %d，重同步 %d，跳过垃圾 %d 字节" % (
        n, dec.stats.crc_errors, dec.stats.resyncs, dec.stats.skipped_bytes))


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="按 protocol.yaml 解析字节流（跟 Jetson 发出来的东西逐字节对应）")
    ap.add_argument("--file", help="读这个字节文件")
    ap.add_argument("--serial", help="读这个串口（需要 pyserial）")
    ap.add_argument("--baud", type=int, default=460800, help="串口波特率，默认 460800")
    ap.add_argument("--seconds", type=float, default=5.0, help="串口读多久，默认 5 秒")
    ap.add_argument("--protocol", default=None, help="协议文件，默认 jetson/config/protocol.yaml")
    ap.add_argument("--limit", type=int, default=10 ** 9, help="最多解几帧")
    ap.add_argument("--raw", action="store_true", help="把原始十六进制也打出来")
    ap.add_argument("--save-img", default="", help="把收到的合成画面存到这个目录")
    args = ap.parse_args(argv)

    prot = proto.load_protocol(args.protocol)
    print("协议文件：%s" % prot.path)
    print("命令字表：%s" % ", ".join("%s=%d" % (name, sc.cmd)
                                    for name, sc in prot.frames.items()))

    if args.file:
        data = open(args.file, "rb").read()
        print("字节文件：%s（%d 字节）" % (args.file, len(data)))
        dump_bytes(data, prot, args.limit, args.raw, args.save_img)
    elif args.serial:
        dump_serial(args.serial, args.baud, prot, args.limit, args.seconds, args.raw, args.save_img)
    else:
        ap.error("要么给 --file，要么给 --serial")
    return 0


if __name__ == "__main__":
    sys.exit(main())
