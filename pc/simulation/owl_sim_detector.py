#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Jetson 侧：对仿真的渲染帧跑 OWL-ViT 提案 + OpenCV 精修，写 sim.py 的 dets.json。

由 pc\\simulation\\owl_sim_bridge.py 上传到 Jetson 的 ~/owlvit 并调用，也可以直接在板子上跑：

    python3 ~/owlvit/owl_sim_detector.py --frames <帧目录> --out <输出目录>

读 <frames>/frame_*.png，逐张调用 OwlTargetPipeline.detect()，写 <out>/dets.json：
  {"frames": [{"frame": i, "detections": [
      {"corners": [[x,y],[x,y],[x,y],[x,y]], "confidence": score, "class": "R6"}]}]}
corners 顺序 TL→BL→BR→TR（左上→左下→右下→右上），和 owl_targets.py 的输出一致；
PnP、尺寸过滤、EKF 都由仿真自己做，这里只给四角和精修置信度。
"""
import argparse
import glob
import json
import math
import os
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))


def _err(msg):
    sys.stderr.write(msg + "\n")
    sys.stderr.flush()


def _say(msg):
    try:
        print(msg, flush=True)
    except UnicodeEncodeError:
        sys.stdout.buffer.write((msg + "\n").encode("utf-8", "replace"))


def armor_class(frame_bgr, corners):
    """按四角内的灯条颜色给 R6/B6；分不出来按仿真默认红车给 R6。

    只影响 sim.py 画面上的类别标签：外部检测不按 --our-color 过滤，匹配只看四角几何。
    """
    try:
        import cv2
        import numpy as np
    except Exception:
        return "R6"
    try:
        q = np.asarray(corners, np.float32).reshape(4, 2)
        h, w = frame_bgr.shape[:2]
        x0 = int(max(0, math.floor(float(q[:, 0].min()))))
        y0 = int(max(0, math.floor(float(q[:, 1].min()))))
        x1 = int(min(w, math.ceil(float(q[:, 0].max())) + 1))
        y1 = int(min(h, math.ceil(float(q[:, 1].max())) + 1))
        if x1 - x0 < 2 or y1 - y0 < 2:
            return "R6"
        roi = frame_bgr[y0:y1, x0:x1].astype(np.int16)
        mask = np.zeros(roi.shape[:2], np.uint8)
        cv2.fillPoly(mask, [np.round(q - np.array([x0, y0], np.float32)).astype(np.int32)], 1)
        px = roi[mask > 0]
        if px.size == 0:
            return "R6"
        b, g, r = px[:, 0], px[:, 1], px[:, 2]
        # 只看红/蓝通道各自比另外两通道高出的部分；白字、暗底、灰背景不计数。
        red_ex = int(np.maximum(0, r - np.maximum(g, b)).sum())
        blue_ex = int(np.maximum(0, b - np.maximum(g, r)).sum())
        if blue_ex > red_ex:
            return "B6"
        return "R6"
    except Exception:
        return "R6"


def main(argv=None):
    ap = argparse.ArgumentParser(description="对仿真的渲染帧跑 OWL-ViT 检测，写 sim.py 的 dets.json")
    ap.add_argument("--frames", required=True, help="sim.py 渲染的帧目录（里面是 frame_000000.png ...）")
    ap.add_argument("--out", required=True, help="输出目录；写 <out>/dets.json")
    ap.add_argument("--target", choices=["armor", "black_rect", "dot_matrix"], default="armor",
                    help="目标模式（默认 armor）；仿真真值只有装甲板")
    ap.add_argument("--conf", type=float, default=0.0,
                    help="精修置信度下限 0~1，低于它的目标不写进 dets.json（默认 0.0 不筛）")
    ap.add_argument("--threshold", type=float, default=None,
                    help="OWL 提案阈值，覆盖该模式的默认阈值（armor 0.085 / black_rect 0.080 / dot_matrix 0.045）")
    ap.add_argument("--engine", default="encoder_512_fp16.engine",
                    help="TensorRT 引擎路径；相对路径先按当前目录、再按本脚本目录找（默认 encoder_512_fp16.engine）")
    ap.add_argument("--subpixel", action="store_true",
                    help="精修用亚像素档（detect 的 fast=False，比默认实时档慢）")
    ap.add_argument("--verbose", action="store_true", help="每帧打印一行")
    a = ap.parse_args(argv)

    # 1) 帧文件：sim.py 每批从 0 开始编号，按编号排序处理
    rx = re.compile(r"^frame_(\d+)\.png$")
    items = []
    if os.path.isdir(a.frames):
        for path in glob.glob(os.path.join(a.frames, "frame_*.png")):
            m = rx.match(os.path.basename(path))
            if m:
                items.append((int(m.group(1)), path))
    items.sort(key=lambda x: x[0])
    if not items:
        _err("[owl_sim_detector] 帧目录里没有 frame_*.png：%s" % a.frames)
        return 2

    # 2) 引擎：相对路径先在 cwd 找，再在脚本目录（~/owlvit）找
    engine = a.engine
    if not os.path.isabs(engine):
        if os.path.isfile(engine):
            engine = os.path.abspath(engine)
        elif os.path.isfile(os.path.join(HERE, engine)):
            engine = os.path.join(HERE, engine)
    if not os.path.isfile(engine):
        _err("[owl_sim_detector] 找不到 OWL 引擎：%s（--engine 可给绝对路径，或确认在 ~/owlvit 下运行）" % a.engine)
        return 2

    # 3) 导入检测库（owl_targets.py / owl_rt.py / target_refiner.py 必须在脚本所在目录）
    if HERE not in sys.path:
        sys.path.insert(0, HERE)
    try:
        import cv2
        import numpy as np
        from owl_targets import OwlTargetPipeline
    except Exception as e:
        _err("[owl_sim_detector] 导入检测库失败：%s: %s（脚本目录 %s）" % (type(e).__name__, e, HERE))
        return 3

    t_load = time.perf_counter()
    try:
        pipe = OwlTargetPipeline(engine, target=a.target)
    except Exception as e:
        _err("[owl_sim_detector] 初始化 OwlTargetPipeline 失败：%s: %s" % (type(e).__name__, e))
        return 3
    if a.threshold is not None:
        # thresholds 与 prompts 一一对应；整表覆盖成同一个值，等价于 --threshold 对所有提示词生效
        pipe.thresholds = [float(a.threshold)] * len(pipe.prompts)
    load_s = time.perf_counter() - t_load

    frames_out = []
    n_det = 0
    n_read_fail = 0
    t_det = 0.0
    for idx, path in items:
        img = cv2.imread(path)
        if img is None:
            _err("[owl_sim_detector] 读不了图片，按无检测处理：%s" % path)
            n_read_fail += 1
            frames_out.append({"frame": idx, "detections": []})
            continue
        t0 = time.perf_counter()
        try:
            res = pipe.detect(img, fast=not a.subpixel)
        except Exception as e:
            _err("[owl_sim_detector] 第 %d 帧检测失败（%s）：%s: %s" % (idx, os.path.basename(path), type(e).__name__, e))
            return 4
        t_det += time.perf_counter() - t0
        dets = []
        for c in res.get("targets") or []:
            score = float(c.get("score", 0.0))
            if score < a.conf:
                continue
            try:
                cs = np.asarray(c.get("corners"), np.float64).reshape(4, 2)
            except Exception:
                continue
            if not np.isfinite(cs).all():
                continue
            if a.target == "armor":
                cls = armor_class(img, cs)
            else:
                cls = str(c.get("type") or a.target)
            dets.append({
                "corners": [[round(float(x), 2), round(float(y), 2)] for x, y in cs],
                "confidence": round(max(0.0, min(1.0, score)), 4),
                "class": cls,
            })
        n_det += len(dets)
        frames_out.append({"frame": idx, "detections": dets})
        if a.verbose:
            _say("  frame %d: %d 个目标%s" % (idx, len(dets),
                 "" if not dets else "（最高分 %.3f）" % max(d["confidence"] for d in dets)))

    # 4) 原子写 dets.json，避免桥接脚本拉到半个文件
    try:
        os.makedirs(a.out, exist_ok=True)
        out_path = os.path.join(a.out, "dets.json")
        tmp = out_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump({"frames": frames_out}, fh, ensure_ascii=False)
            fh.write("\n")
        os.replace(tmp, out_path)
    except Exception as e:
        _err("[owl_sim_detector] 写 %s 失败：%s: %s" % (os.path.join(a.out, "dets.json"), type(e).__name__, e))
        return 5

    n = len(items)
    _say("[owl_sim_detector] 引擎 %s  target=%s  OWL阈值=%s  conf>=%.2f  %s" % (
        os.path.basename(engine), a.target,
        "默认(按提示词)" if a.threshold is None else ("%.3f" % a.threshold), a.conf,
        "亚像素" if a.subpixel else "fast"))
    _say("[owl_sim_detector] %d 帧 → %d 个目标%s；加载 %.2f s，检测 %.2f s（%.1f ms/帧）→ %s" % (
        n, n_det, ("，%d 帧读图失败" % n_read_fail) if n_read_fail else "",
        load_s, t_det, (t_det / max(1, n - n_read_fail)) * 1000.0, out_path))
    return 0


if __name__ == "__main__":
    sys.exit(main())
