# -*- coding: utf-8 -*-
"""自检：用假后端 + 假按键验证 photo_mode 的拍照/退出逻辑（不需要相机）。

用途：改完 camera_capture.py 的拍照模式后，没有相机也能确认按键处理没坏。
用法：
    python pc/camera/selftest_photo_mode.py
"""
import os
import shutil
import sys
import types

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import camera_capture as cc          # noqa: E402

OUT = os.path.join(ROOT, "pc", "out", "_photo_mock")
shutil.rmtree(OUT, ignore_errors=True)


class FakeBackend:
    name = "MOCK"

    def __init__(self):
        self.n = 0

    def open(self, idx=0):
        return True

    def read(self):
        self.n += 1
        img = np.full((1080, 1440, 3), 40, np.uint8)
        cv2.putText(img, "frame %d" % self.n, (60, 120),
                    cv2.FONT_HERSHEY_SIMPLEX, 2.0, (0, 255, 0), 3)
        return img, img.shape[0] * img.shape[1] * 3

    def close(self):
        pass


# 假按键：先按 3 次空格（拍照），再按 ESC（退出）
KEYS = [32, 32, 32, 27]
_orig_waitkey = cv2.waitKey
_state = {"i": 0}


def fake_waitkey(delay=0):
    if _state["i"] < len(KEYS):
        k = KEYS[_state["i"]]
        _state["i"] += 1
        return k
    return 27


cv2.waitKey = fake_waitkey
cv2.imshow = lambda *a, **k: None
cv2.namedWindow = lambda *a, **k: None
cv2.resizeWindow = lambda *a, **k: None
cv2.destroyWindow = lambda *a, **k: None
cv2.destroyAllWindows = lambda *a, **k: None

args = types.SimpleNamespace(photo_dir=OUT, photo_prefix="photo", preview_scale=0.5)
cc.imwrite = lambda p, img: (cv2.imencode(".png", img)[1].tofile(p), True)[1]

rc = cc.photo_mode(FakeBackend(), args)
files = sorted(os.listdir(OUT)) if os.path.isdir(OUT) else []
print("返回码：", rc)
print("拍到的文件数：", len(files))
for f in files:
    print("   ", f)
print("读取校验：", cv2.imdecode(np.fromfile(os.path.join(OUT, files[0]), np.uint8),
                                cv2.IMREAD_COLOR).shape if files else "无")
assert rc == 0 and len(files) == 3, "拍照模式逻辑不对"
shutil.rmtree(OUT, ignore_errors=True)
print("OK（临时目录已清理）")
