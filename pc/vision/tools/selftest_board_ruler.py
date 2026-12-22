"""selftest_board_ruler.py —— 「棋盘格当尺子量纸样」这个方法的自检。

不需要相机、不需要打印机：把一块 7×7 棋盘格和一张 132×54 mm 纸样**放在同一个
物理平面上**，按已知位姿投影成合成照片，再走 pc\vision\06_pnp.py 的 measure_pattern_on_board，
看能不能把纸样的 132 × 54 mm 量回来。

这个方法的意义：它绕开了「光心在哪量不到」的问题——尺子就是同一张图里的棋盘格。

用法： python pc\\vision\\tools\\selftest_board_ruler.py
"""

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "pc", "camera"))

import camera_capture as cc  # noqa: E402
import importlib.util

spec = importlib.util.spec_from_file_location("pnp", os.path.join(ROOT, "pc", "vision", "06_pnp.py"))
pnp = importlib.util.module_from_spec(spec)
sys.modules["pnp"] = pnp
spec.loader.exec_module(pnp)

COLS, ROWS = 7, 7
SQ_X, SQ_Y = 25.625, 26.875      # mm
BAR_W, BAR_H, SPAN = 22.0, 54.0, 132.0


def render_scene(K, D, W, H, dist_mm, yaw_deg, pitch_deg, pat_off_x=350.0):
    """棋盘格 + 纸样 同平面渲染。返回 BGR 图。"""
    import cv2
    img = np.full((H, W, 3), 245, np.uint8)

    R = (np.array([[np.cos(np.radians(yaw_deg)), 0, np.sin(np.radians(yaw_deg))],
                   [0, 1, 0],
                   [-np.sin(np.radians(yaw_deg)), 0, np.cos(np.radians(yaw_deg))]])
         @ np.array([[1, 0, 0],
                     [0, np.cos(np.radians(pitch_deg)), -np.sin(np.radians(pitch_deg))],
                     [0, np.sin(np.radians(pitch_deg)), np.cos(np.radians(pitch_deg))]]))
    # 板面中心放到 (0,0,dist)：棋盘格中心（3.5 格）对准原点 → 平移补偿
    bw, bh = COLS * SQ_X, ROWS * SQ_Y
    t = np.array([[-bw / 2.0], [-bh / 2.0], [float(dist_mm)]])   # mm（已是毫米）

    def proj(pts3):
        p, _ = cv2.projectPoints(np.asarray(pts3, np.float64), R, t, K, D)
        return p.reshape(-1, 2)

    # ---- 棋盘格：8×8 方格，从 (-半格) 起 ----
    half_x, half_y = SQ_X / 2.0, SQ_Y / 2.0
    for i in range(COLS + 1):
        for j in range(ROWS + 1):
            if (i + j) % 2 == 0:
                continue
            x0 = -half_x + i * SQ_X
            y0 = -half_y + j * SQ_Y
            quad = [[x0, y0, 0], [x0 + SQ_X, y0, 0], [x0 + SQ_X, y0 + SQ_Y, 0], [x0, y0 + SQ_Y, 0]]
            cv2.fillConvexPoly(img, proj(quad).astype(np.int32), (25, 25, 25))

    # ---- 纸样：同一平面，往右挪 pat_off_x ----
    cy = 0.0
    for sign in (-1, 1):
        xo = pat_off_x + sign * SPAN / 2.0
        xi = xo - sign * BAR_W
        xs = sorted([xo, xi])
        quad = [[xs[0], cy - BAR_H / 2, 0], [xs[0], cy + BAR_H / 2, 0],
                [xs[1], cy + BAR_H / 2, 0], [xs[1], cy - BAR_H / 2, 0]]
        cv2.fillConvexPoly(img, proj(quad).astype(np.int32), (20, 20, 20))
    return img


def main():
    K, D, W, H = pnp.load_calib()
    cb = cc.chessboard_defaults()
    print("[ok] 棋盘格参数 %d×%d，格边 %.3f × %.3f mm" % (cb[0], cb[1], cb[2], cb[3]))
    print("[ok] 内参 fx=%.1f fy=%.1f\n" % (K[0, 0], K[1, 1]))

    out_dir = os.path.join(ROOT, "pc", "out", "board_ruler_selftest")
    os.makedirs(out_dir, exist_ok=True)

    print("设定距离  偏航   俯仰 | 量回跨距   量回高度   误差(跨距)  棋盘格RMS")
    ok = 0
    n = 0
    for dist_mm in (1200.0, 1600.0, 2000.0):
        for yaw in (0.0, 10.0, -10.0):
            for pitch in (0.0, 8.0):
                img = render_scene(K, D, W, H, dist_mm, yaw, pitch)
                r = pnp.measure_pattern_on_board(img, K, D,
                                                 cb[0], cb[1], cb[2], cb[3])
                n += 1
                if not r["ok"]:
                    print("  %.2f m   %+5.1f  %+5.1f | %s" % (dist_mm / 1000, yaw, pitch, r["why"]))
                    continue
                e = (r["span_mm"] - SPAN) / SPAN * 100
                if abs(e) < 1.0:
                    ok += 1
                print("  %.2f m  %+5.1f  %+5.1f | %8.2f mm %8.2f mm  %+6.2f%%   %.3f px"
                      % (dist_mm / 1000, yaw, pitch, r["span_mm"], r["height_mm"],
                         e, r["corner_rms"]))
                if abs(yaw) < 1 and abs(pitch) < 1:
                    cc.imwrite(os.path.join(out_dir, "scene_%.1fm.png" % (dist_mm / 1000)), img)
    print("\n通过 %d/%d（跨距误差 < 1%%）" % (ok, n))
    return 0 if ok >= n * 0.8 else 1


if __name__ == "__main__":
    sys.exit(main())
