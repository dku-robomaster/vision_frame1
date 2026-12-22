# -*- coding: utf-8 -*-
"""ultralytics 后端：直接跑 best.pt（舰长的 (yolo) 环境里就有）。

为什么两个后端都做：舰长 (yolo) 环境有 ultralytics 没 onnxruntime，
tts0 环境反过来。谁在就用谁，不用额外装东西。
"""
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))


class UltralyticsDetector:
    def __init__(self, model_path, conf=0.25, iou_thr=0.5):
        from ultralytics import YOLO
        self.conf, self.iou = conf, iou_thr
        self.m = YOLO(model_path)
        self.names = [self.m.names[i] for i in sorted(self.m.names)]
        self.dev = None
        try:
            import torch
            self.dev = 0 if torch.cuda.is_available() else "cpu"
        except Exception:
            self.dev = "cpu"

    def detect(self, img):
        r = self.m.predict(img, conf=self.conf, iou=self.iou, verbose=False,
                           device=self.dev)[0]
        if r.boxes is None or r.keypoints is None:
            return []
        kps = r.keypoints.xy
        kps = kps.cpu().numpy() if hasattr(kps, "cpu") else np.asarray(kps)
        cls = r.boxes.cls
        cnf = r.boxes.conf
        xyxy = r.boxes.xyxy
        cls = cls.cpu().numpy() if hasattr(cls, "cpu") else np.asarray(cls)
        cnf = cnf.cpu().numpy() if hasattr(cnf, "cpu") else np.asarray(cnf)
        xyxy = xyxy.cpu().numpy() if hasattr(xyxy, "cpu") else np.asarray(xyxy)
        out = []
        for i in range(len(cls)):
            if kps.shape[1] < 4:
                continue
            ci = int(cls[i])
            out.append({
                "corners": [[float(x), float(y)] for x, y in kps[i][:4]],
                "confidence": float(cnf[i]),
                "class": self.names[ci] if ci < len(self.names) else str(ci),
                "bbox": [float(v) for v in xyxy[i]],
            })
        return out


def load_any(model_dir, conf=0.25, iou_thr=0.5, prefer="auto"):
    """prefer: auto = 优先 ultralytics(.pt)，其次 onnxruntime(.onnx)
               pt   = 只要 .pt（走 CUDA，会和 EEVEE 抢显卡）
               onnx = 只要 .onnx（CPU，显卡留给渲染；和板上 trt 后处理同源）
    """
    pt = os.path.join(model_dir, "best.pt")
    onnx = os.path.join(model_dir, "best.onnx")

    def _pt():
        import ultralytics  # noqa: F401
        if not os.path.exists(pt):
            raise RuntimeError("有 ultralytics 但找不到 best.pt")
        return UltralyticsDetector(pt, conf, iou_thr), "ultralytics + best.pt"

    def _onnx():
        import onnxruntime  # noqa: F401
        if not os.path.exists(onnx):
            raise RuntimeError("有 onnxruntime 但找不到 best.onnx")
        from yolo_onnx import Detector
        return Detector(onnx, conf, iou_thr), "onnxruntime + best.onnx"

    order = {"auto": (_pt, _onnx), "pt": (_pt,), "onnx": (_onnx,)}.get(
        prefer, (_pt, _onnx))
    notes = []
    for fn in order:
        try:
            return fn()
        except Exception as e:
            notes.append("%s: %s" % (fn.__name__.strip("_"), e))

    raise RuntimeError(
        "当前 python 环境跑不了检测：\n    " + "\n    ".join(notes) +
        "\n装一个就行：pip install ultralytics（用 best.pt）"
        " 或 pip install onnxruntime（用 best.onnx）")
