# -*- coding: utf-8 -*-
"""用 ONNX Runtime 在电脑上跑我们自己的 YOLO（best.onnx）。

**这是真检测**，不是仿真画的框。前处理/后处理和 jetson/src/algorithms/detection/trt_module.cpp 保持一致：
  · letterbox 到 640×640，等比缩放 + 居中填充
  · 输出 [1, 30, 8400]，按锚点取：4 个 bbox + 14 个类别 + 4×3 个关键点
  · 类别感知 NMS
  · 关键点按 letterbox 反算回原图

用法（一般由 sim.py 自动调用）：
    python pc\\simulation\\yolo_onnx.py --frames <图目录> --out <dets.json>
        [--conf 0.25] [--iou 0.5] [--model pc\\models\\best.onnx] [--our-color blue]
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))

CLASS_NAMES = ["B1", "B2", "B3", "B4", "B5", "BO", "BS",
               "R1", "R2", "R3", "R4", "R5", "RO", "RS"]
IN_W = IN_H = 640


def letterbox(img):
    h, w = img.shape[:2]
    scale = min(IN_W / w, IN_H / h)
    nw, nh = int(round(w * scale)), int(round(h * scale))
    pad_x, pad_y = (IN_W - nw) // 2, (IN_H - nh) // 2
    out = np.full((IN_H, IN_W, 3), 114, np.uint8)
    out[pad_y:pad_y + nh, pad_x:pad_x + nw] = cv2.resize(img, (nw, nh),
                                                         interpolation=cv2.INTER_LINEAR)
    return out, scale, pad_x, pad_y


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, x2 - x1), max(0.0, y2 - y1)
    inter = iw * ih
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


class Detector:
    def __init__(self, model_path, conf=0.25, iou_thr=0.5):
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.log_severity_level = 3
        self.sess = ort.InferenceSession(model_path, so,
                                         providers=["CPUExecutionProvider"])
        self.inp = self.sess.get_inputs()[0].name
        self.out = self.sess.get_outputs()[0].name
        self.conf = conf
        self.iou_thr = iou_thr
        shape = self.sess.get_inputs()[0].shape
        self.ch = int(shape[1]) if isinstance(shape[1], int) else 30

    def detect(self, img):
        lb, scale, pad_x, pad_y = letterbox(img)
        blob = cv2.dnn.blobFromImage(lb, 1 / 255.0, (IN_W, IN_H), swapRB=True,
                                     crop=False)
        out = self.sess.run([self.out], {self.inp: blob})[0]     # [1, 30, 8400]
        p = out[0]                                               # [30, 8400]
        nc = self.ch - 4 - 12                                    # 关键点占 12 列
        if nc <= 0:
            nc = 14
        cls = p[4:4 + nc]                                        # [nc, 8400]
        score = cls.max(axis=0)
        cls_id = cls.argmax(axis=0)
        keep = score >= self.conf
        if not np.any(keep):
            return []
        idx = np.where(keep)[0]
        cx, cy, bw, bh = p[0, idx], p[1, idx], p[2, idx], p[3, idx]
        boxes = np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], axis=1)
        kps = p[4 + nc:4 + nc + 12, idx].T.reshape(-1, 4, 3)      # [N,4,3]
        scores = score[idx]
        cids = cls_id[idx]

        order = np.argsort(-scores)
        boxes, scores, cids, kps = boxes[order], scores[order], cids[order], kps[order]

        res = []
        dead = np.zeros(len(boxes), bool)
        for i in range(len(boxes)):
            if dead[i]:
                continue
            res.append((boxes[i], float(scores[i]), int(cids[i]), kps[i]))
            for j in range(i + 1, len(boxes)):
                if dead[j] or cids[j] != cids[i]:
                    continue
                if iou(boxes[i], boxes[j]) > self.iou_thr:
                    dead[j] = True

        out_list = []
        h, w = img.shape[:2]
        for box, sc, cid, kp in res:
            def unpad(v, pad, lim):
                return float(min(lim - 1, max(0.0, (v - pad) / scale)))
            corners = []
            for k in range(4):
                corners.append([unpad(kp[k][0], pad_x, w), unpad(kp[k][1], pad_y, h)])
            out_list.append({
                "corners": corners,
                "confidence": sc,
                "class": CLASS_NAMES[cid] if cid < len(CLASS_NAMES) else str(cid),
                "bbox": [unpad(box[0], pad_x, w), unpad(box[1], pad_y, h),
                         unpad(box[2], pad_x, w), unpad(box[3], pad_y, h)],
            })
        return out_list


def main():
    ap = argparse.ArgumentParser(description="用 ONNX 跑我们自己的 YOLO")
    ap.add_argument("--frames", required=True, help="图片目录")
    ap.add_argument("--out", required=True, help="结果 JSON")
    ap.add_argument("--model", default=os.path.join(ROOT, "pc", "models", "best.onnx"))
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--our-color", default=None, choices=["red", "blue"],
                    help="只要敌方颜色（不填就全要）")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    if not os.path.exists(a.model):
        print("找不到模型 %s" % a.model)
        return 1

    det = Detector(a.model, a.conf, a.iou)
    files = sorted(f for f in os.listdir(a.frames) if f.endswith(".png"))
    if a.limit:
        files = files[:a.limit]
    print("模型 %s，%d 张图" % (os.path.basename(a.model), len(files)))

    enemy_prefix = None
    if a.our_color == "red":
        enemy_prefix = "B"          # 我方红 → 敌方蓝 → B 开头
    elif a.our_color == "blue":
        enemy_prefix = "R"

    frames = []
    n_det = 0
    for i, f in enumerate(files):
        img = cv2.imdecode(np.fromfile(os.path.join(a.frames, f), np.uint8),
                           cv2.IMREAD_COLOR)
        if img is None:
            continue
        dets = det.detect(img)
        if enemy_prefix:
            dets = [d for d in dets if d["class"].startswith(enemy_prefix)]
        idx = int(f[6:12]) if len(f) >= 12 else i
        frames.append({"frame": idx, "detections": dets})
        n_det += len(dets)
        if (i + 1) % 20 == 0:
            print("  已处理 %d/%d，累计检测 %d" % (i + 1, len(files), n_det))

    with open(a.out, "w", encoding="utf-8") as fp:
        json.dump({"plates_w": 0.118, "plates_h": 0.0916, "frames": frames},
                  fp, ensure_ascii=False)
    print("完成：%d 帧，%d 个检测 → %s" % (len(frames), n_det, a.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
