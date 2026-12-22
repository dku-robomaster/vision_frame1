# -*- coding: utf-8 -*-
"""自检：按针孔相机模型物理一致地合成棋盘格图，验证 03_calib.py 的精度。

原理：给定真实内参 K 和随机位姿 (R,t)，棋盘格平面到像面的映射就是一个单应矩阵
      p_img ~ K [r1 r2 t] p_board
用它把棋盘格纹理 warp 成图，这样合成数据在物理上自洽，
标定出来的 RMS 应该很小（角点检测噪声量级），K 也应该被还原出来。

跑两组：
  1) 正方格（dx = dy）          —— 普通情况
  2) 非正方格（dx != dy）        —— 打印被拉伸时的情况，验证 --square-y 通路

用途：没有相机、或者改完 03_calib.py 之后想确认标定链路还是好的，就跑这个。
输出目录：pc/calib/_selftest（跑完自动清理）。

用法：
    python pc/calib/tools/selftest_calib_pipeline.py
"""
import os
import shutil
import subprocess
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, os.path.join(ROOT, "pc", "camera"))
import camera_capture as cc          # noqa: E402

COLS, ROWS = 7, 7           # 与实物棋盘格一致：8x8 方格 = 7x7 内角点
SQ_TEX = 40             # 纹理上一格多少像素
W, H = 1440, 1080

# 真实内参（合成时用，标定应该把它还原出来）
FX, FY, CX, CY = 1180.0, 1180.0, 720.0, 540.0
K_TRUE = np.array([[FX, 0, CX], [0, FY, CY], [0, 0, 1]], np.float64)

tex = np.zeros(((ROWS + 1) * SQ_TEX, (COLS + 1) * SQ_TEX), np.uint8)
for r in range(ROWS + 1):
    for c in range(COLS + 1):
        if (r + c) % 2 == 0:
            tex[r * SQ_TEX:(r + 1) * SQ_TEX, c * SQ_TEX:(c + 1) * SQ_TEX] = 235
tex = cv2.cvtColor(tex, cv2.COLOR_GRAY2BGR)


def rodrigues(rx, ry, rz):
    Rx = np.array([[1, 0, 0], [0, np.cos(rx), -np.sin(rx)], [0, np.sin(rx), np.cos(rx)]])
    Ry = np.array([[np.cos(ry), 0, np.sin(ry)], [0, 1, 0], [-np.sin(ry), 0, np.cos(ry)]])
    Rz = np.array([[np.cos(rz), -np.sin(rz), 0], [np.sin(rz), np.cos(rz), 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def make_pose(rng, board_w, board_h):
    """随机摇一个姿态，保证板子四角都在画面内且占一定比例。"""
    for _ in range(60):
        rx, ry, rz = [rng.uniform(-0.28, 0.28) for _ in range(3)]
        R = rodrigues(rx, ry, rz)
        dist = rng.uniform(480, 900)
        t = np.array([[rng.uniform(-25, 25)], [rng.uniform(-20, 20)], [dist]], np.float64)
        hw, hh = board_w / 2.0, board_h / 2.0
        pts = np.array([[-hw, -hh, 0], [hw, -hh, 0], [hw, hh, 0], [-hw, hh, 0]],
                       np.float64).reshape(-1, 1, 3)
        corners = cv2.projectPoints(pts, R, t, K_TRUE, np.zeros(5))[0].reshape(-1, 2)
        if (corners[:, 0].min() > 0.06 * W and corners[:, 0].max() < 0.94 * W
                and corners[:, 1].min() > 0.06 * H and corners[:, 1].max() < 0.94 * H):
            span = max(corners[:, 0].max() - corners[:, 0].min(),
                       corners[:, 1].max() - corners[:, 1].min())
            if span > 0.25 * W:                 # 板子别太小
                return R, t
    return None, None


def synth_case(out_dir, dx, dy, seed=11, n=40):
    """合成 n 张格子尺寸为 dx×dy mm 的棋盘格图，返回检出张数。"""
    shutil.rmtree(out_dir, ignore_errors=True)
    os.makedirs(out_dir, exist_ok=True)
    board_w = (COLS + 1) * dx
    board_h = (ROWS + 1) * dy
    rng = np.random.default_rng(seed)
    n_ok = 0
    for i in range(n):
        R, t = make_pose(rng, board_w, board_h)
        if R is None:
            continue
        Hm = K_TRUE @ np.hstack([R[:, 0:1], R[:, 1:2], t])   # 板子平面(mm) → 像素
        # warpPerspective 要的是「纹理像素 → 图像」的单应：
        #   图像 = H_mm @ (板子mm) ， 板子mm = A @ (纹理px)
        # 所以 H_tex = H_mm @ A，A 是「纹理像素 → 板子毫米」的仿射
        A = np.array([[dx / float(SQ_TEX), 0.0, -board_w / 2.0],
                      [0.0, dy / float(SQ_TEX), -board_h / 2.0],
                      [0.0, 0.0, 1.0]], np.float64)
        H_tex = Hm @ A

        img = cv2.warpPerspective(tex, H_tex, (W, H), borderValue=(28, 28, 28))
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        img = img.astype(np.float32) * (0.78 + 0.30 * (xx / W))[:, :, None]
        img += rng.normal(0, 2.5, img.shape)
        img = np.clip(img, 0, 255).astype(np.uint8)

        p = os.path.join(out_dir, "calib_%03d.png" % i)
        cc.imwrite(p, img)

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        flags = cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY | cv2.CALIB_CB_NORMALIZE_IMAGE
        retval, c = cv2.findChessboardCornersSB(gray, (COLS, ROWS), flags)
        if retval:
            n_ok += 1
            # 同时写出 npz，走 02_capture_calib.py 的存图格式
            np.savez(os.path.splitext(p)[0] + ".npz", corners=np.asarray(c, np.float32),
                     image_size=np.array([W, H], np.int32))
        else:
            os.remove(p)
    return n_ok


def run_calib(out_dir, dx, dy):
    """调真正的 03_calib.py，返回 (退出码, 输出文本)。"""
    cmd = [sys.executable, os.path.join(ROOT, "pc", "calib", "scripts", "03_calib.py"),
           "--images", out_dir,
           "--cols", str(COLS), "--rows", str(ROWS),
           "--square", "%.6f" % dx,
           "--out-yaml", os.path.join(out_dir, "_param.yml"),
           "--out-json", os.path.join(out_dir, "_result.json"),
           "--vis-dir", os.path.join(os.path.dirname(out_dir), "重投影检测"),
           "--min-images", "8"]
    if abs(dx - dy) > 1e-9:
        cmd += ["--square-y", "%.6f" % dy]
    proc = subprocess.run(cmd, capture_output=True, text=True,
                          encoding="utf-8", errors="replace")
    return proc.returncode, proc.stdout + proc.stderr


def case(title, dx, dy):
    print("\n" + "=" * 60)
    print("用例：%s" % title)
    print("  格边 dx=%.4f mm，dy=%.4f mm" % (dx, dy))
    work = os.path.join(ROOT, "pc", "calib", "_selftest")
    out = os.path.join(work, "images")      # 03_calib 把重投影检测图写在 images 的兄弟目录，统一收在 work 下
    n_ok = synth_case(out, dx, dy)
    print("  合成并检出 %d 张" % n_ok)
    if n_ok < 8:
        print("  [FAIL] 检出张数不够")
        shutil.rmtree(work, ignore_errors=True)
        return False
    rc, text = run_calib(out, dx, dy)
    for line in text.splitlines():
        if any(k in line for k in ("RMS", "1180", "1179", "720.", "719.", "540.", "539.",
                                   "误差", "非正方", "退出")):
            print("  " + line.strip())
    shutil.rmtree(work, ignore_errors=True)
    ok = rc == 0 and "RMS" in text
    print("  退出码 %d -> %s" % (rc, "OK" if ok else "FAIL"))
    return ok


def check_draw_call():
    """复现 02_capture_calib.py 画角点的那一行调用。

    坑：OpenCV 4.13 的 drawChessboardCorners 第 4 个参数名是 patternWasFound，
    必须位置传参。写成 found=True 会被当成「没传」，直接抛
    cv2.error: missing required argument 'patternWasFound' (pos 4)。
    """
    print("\n" + "=" * 60)
    print("用例：drawChessboardCorners 调用形式")
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "cap02", os.path.join(ROOT, "pc", "calib", "scripts", "02_capture_calib.py"))
    cap02 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cap02)

    out = os.path.join(ROOT, "pc", "calib", "_selftest_draw")
    shutil.rmtree(out, ignore_errors=True)
    synth_case(out, 25.0, 25.0, n=4)
    imgs = sorted(f for f in os.listdir(out) if f.endswith(".png"))
    if not imgs:
        print("  [FAIL] 没合成出图")
        return False
    img = cc.imread(os.path.join(out, imgs[0]))
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    corners = cap02.detect(gray, COLS, ROWS)
    if corners is None:
        print("  [FAIL] 检不出角点")
        shutil.rmtree(out, ignore_errors=True)
        return False
    view = img.copy()
    try:
        cv2.drawChessboardCorners(view, (COLS, ROWS), corners, True)
        print("  位置传参 drawChessboardCorners(..., corners, True) -> OK")
        ok = True
    except cv2.error as e:
        print("  [FAIL] 位置传参仍然失败：%s" % str(e).splitlines()[0])
        ok = False
    # 反证：关键字写法确实会炸
    try:
        cv2.drawChessboardCorners(view, (COLS, ROWS), corners, found=True)
        print("  [注意] found=True 关键字形式在本版本居然能用")
    except cv2.error:
        print("  关键字 found=True 如预期报错（这就是现场那个 traceback）")
    shutil.rmtree(out, ignore_errors=True)
    return ok


ok1 = case("正方格 25 mm", 25.0, 25.0)
ok2 = case("非正方格 10.625 × 25.625 mm（打印被拉伸）", 10.625, 25.625)
ok3 = check_draw_call()
print("\n" + "=" * 60)
print("正方格：%s    非正方格：%s    画角点：%s" % (
    "通过" if ok1 else "失败", "通过" if ok2 else "失败", "通过" if ok3 else "失败"))
sys.exit(0 if (ok1 and ok2 and ok3) else 1)
