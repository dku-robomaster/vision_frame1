# -*- coding: utf-8 -*-
"""把 debug_image 流拼成一个视频，方便肉眼检查叠加效果。

用法：
    python pc\\monitor\\make_overlay_video.py --dir pc\\out\\functional_test
    python pc\\monitor\\make_overlay_video.py --bin pc\\out\\functional_test\\dbg.bin --out pc\\out\\overlay.mp4
"""
import argparse
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "protocol"))

import proto  # noqa: E402


def load_images(paths):
    prot = proto.load_protocol()
    dec = proto.Decoder(prot)
    for p in paths:
        dec.feed(open(p, "rb").read())
    out = []
    while True:
        got = dec.next_frame()
        if got is None:
            break
        cmd, payload, _ = got
        sc = prot.frame_by_cmd(cmd)
        if not sc or sc.name != "debug_image":
            continue
        meta = payload.as_dict()
        n = int(meta.get("jpeg_len") or 0)
        jpeg = bytes(payload.buf[sc.size:])
        if 0 < n <= len(jpeg):
            jpeg = jpeg[:n]
        im = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        if im is not None:
            out.append((meta, im))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="把合成画面拼成视频")
    ap.add_argument("--dir", default=os.path.join(ROOT, "pc", "out", "functional_test"),
                    help="从哪个目录找 *.bin（会把这批最新的合成画面都用上）")
    ap.add_argument("--bin", default=None, help="指定单个 bin 文件")
    ap.add_argument("--out", default=os.path.join(ROOT, "pc", "out", "overlay.mp4"))
    ap.add_argument("--fps", type=float, default=0.0, help="0 = 按帧时间戳自动算")
    args = ap.parse_args(argv)

    if args.bin:
        paths = [args.bin]
    else:
        paths = sorted(
            (os.path.join(args.dir, f) for f in os.listdir(args.dir) if f.endswith(".bin")),
            key=os.path.getmtime)
        paths = paths[-2:] if len(paths) >= 2 else paths      # ec.bin + dbg.bin
    frames = load_images(paths)
    if not frames:
        print("没找到 debug_image 帧")
        return 1
    print("解出 %d 帧，尺寸 %dx%d" % (len(frames), frames[0][1].shape[1], frames[0][1].shape[0]))

    # 按帧头的时间戳算真实帧率，这样回放速度和当时一致
    ts = np.array([int(m["ts_ms"]) for m, _ in frames], dtype=np.int64)
    span = (ts[-1] - ts[0]) / 1000.0
    fps = args.fps if args.fps > 0 else (len(frames) - 1) / span if span > 0 else 25.0
    print("时间跨度 %.2f s → %.1f fps" % (span, fps))

    h, w = frames[0][1].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    vw = cv2.VideoWriter(args.out, fourcc, fps, (w, h))
    if not vw.isOpened():
        print("打不开 VideoWriter（缺 mp4v 编码器？换成 .avi + MJPG）")
        return 1
    for _, im in frames:
        vw.write(im if im.shape[:2] == (h, w) else cv2.resize(im, (w, h)))
    vw.release()
    print("写到 %s（%.1f MB）" % (args.out, os.path.getsize(args.out) / 1e6))
    return 0


if __name__ == "__main__":
    sys.exit(main())
