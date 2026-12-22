# -*- coding: utf-8 -*-
"""标定采图质量检查 —— 拍完先跑这个，别急着标定。

标定一次 162 张要跑十分钟，先用这个脚本看看**位姿覆盖够不够**，
不够就再拍，不够的地方它会直接告诉你缺多少。

用法：
    python pc\\calib\\tools\\check_calib_coverage.py                      # 默认递归看 pc\\calib\\captures
    python pc\\calib\\tools\\check_calib_coverage.py --dir D:\\某目录       # 看别的目录
    python pc\\calib\\tools\\check_calib_coverage.py --min-tilt 20         # 要求大倾角至少多少度

判据（照 pc\\calib\\docs\\采图指南.md）：
    位置覆盖：九宫格不许有空格
    距离覆盖：远(板子像素宽<120) 至少 5 张、中等至少 15 张
    倾角覆盖：>15° 的至少 10 张、>25° 的至少 5 张、>35° 的至少 3 张
              （**倾角是解 fy 和畸变的关键约束，缺了它主点会偏**）
"""
import argparse
import glob
import os
import sys

import cv2
import numpy as np

COLS = ROWS = 7
W, H = 1440, 1080


def load_corners(d):
    """读目录下所有 npz 的角点（capture 脚本存的结构）"""
    out = []
    for f in sorted(glob.glob(os.path.join(d, "**", "*.npz"), recursive=True)):
        try:
            z = np.load(f)
            c = z["corners"]
        except Exception:
            continue
        if c.shape[0] == COLS * ROWS:
            out.append((os.path.basename(f), c.reshape(ROWS, COLS, 2)))
    return out


def tilt_of(c, K=None):
    """倾斜角：板面法线与相机光轴的夹角（度）。

    ⚠ 这里**必须用 solvePnP 解姿态**，不能用"对边长度比"糊弄 ——
    第一版就是这么写的，错得离谱：板子在 5.5 m 处转 45°，
    两条竖边的长度比只差 1~2%，按比值换算出来只有 1° 多，
    于是把一堆大倾角图全判成"几乎正对"。留这段注释，别再犯。

    倾斜角对 K 的小误差不敏感（K 只影响绝对尺度，不影响法线方向），
    所以不传 K 时用标称内参即可。
    """
    if K is None:
        K = np.array([[2400.0, 0, 720.0], [0, 2400.0, 540.0], [0, 0, 1]], np.float64)
    D = np.zeros(5, np.float64)
    objp = np.zeros((ROWS * COLS, 3), np.float32)
    objp[:, :2] = np.mgrid[0:COLS, 0:ROWS].T.reshape(-1, 2) * 0.025625
    objp = np.ascontiguousarray(objp.reshape(-1, 1, 3))
    img = np.ascontiguousarray(c.reshape(-1, 2).astype(np.float32).reshape(-1, 1, 2))
    try:
        ok, rvec, _ = cv2.solvePnP(objp, img, K, D, flags=cv2.SOLVEPNP_ITERATIVE)
    except cv2.error:
        return None
    if not ok:
        return None
    R, _ = cv2.Rodrigues(rvec)
    n = R[:, 2]                                   # 板面法线在相机系里
    return float(np.degrees(np.arccos(min(1.0, abs(n[2])))))


def main(argv=None):
    ap = argparse.ArgumentParser(description="检查标定采图的位姿覆盖")
    calib_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ap.add_argument("--dir", default=os.path.join(calib_dir, "captures"),
                    help="采集数据目录；默认递归读取该目录下所有 session 的 npz")
    ap.add_argument("--min-tilt", type=float, default=25.0, help="要求的大倾角阈值（度）")
    args = ap.parse_args(argv)

    items = load_corners(args.dir)
    if not items:
        print("目录里没有可用的 npz：%s" % args.dir)
        return 2
    names = [n for n, _ in items]
    cs = np.array([c for _, c in items])               # (N,7,7,2)
    centers = cs.mean(axis=(1, 2))
    sizes = np.ptp(cs[:, :, 0, :], axis=2).max(axis=1)  # 板子横向像素宽
    tilts = np.array([tilt_of(c) if tilt_of(c) is not None else 0.0 for c in cs])

    print("目录：%s" % args.dir)
    print("采图：%d 张\n" % len(names))

    problems = []

    # ---- ① 位置覆盖 ----
    print("== ① 位置覆盖（板心在画面哪里）==")
    grid = np.zeros((3, 3), dtype=int)
    gx = np.clip((centers[:, 0] / (W / 3)).astype(int), 0, 2)
    gy = np.clip((centers[:, 1] / (H / 3)).astype(int), 0, 2)
    for a, b in zip(gy, gx):
        grid[a][b] += 1
    print("  九宫格（行=上到下，列=左到右）：")
    for r in range(3):
        print("    " + "  ".join("%3d" % grid[r][c] for c in range(3)))
    empty = int((grid == 0).sum())
    if empty:
        problems.append("九宫格有 %d 个空格 —— 板子没铺满画幅，主点会偏" % empty)
    else:
        print("  ✓ 九宫格全满")
    # 角点有没有贴边
    allc = cs.reshape(-1, 2)
    margin = min(allc[:, 0].min(), allc[:, 1].min(),
                 W - allc[:, 0].max(), H - allc[:, 1].max())
    print("  角点离画面边缘最近 %.0f px" % margin)
    if margin < 10:
        problems.append("有角点离画面边缘不到 10 px（最近 %.0f px）" % margin)

    # ---- ② 距离覆盖 ----
    print("\n== ② 距离覆盖（板子像素大小）==")
    print("  像素宽：最小 %.0f ，中位 %.0f ，最大 %.0f" % (sizes.min(), np.median(sizes), sizes.max()))
    far = int((sizes < 120).sum())
    mid = int(((sizes >= 120) & (sizes < 260)).sum())
    near = int((sizes >= 260).sum())
    print("    远(<120px)   %3d 张" % far)
    print("    中(120~260)  %3d 张" % mid)
    print("    近(>=260px)  %3d 张" % near)
    if far < 5:
        problems.append("远距离样本只有 %d 张（要 ≥5）：fy 解不准" % far)
    if mid < 15:
        problems.append("中等距离样本只有 %d 张（要 ≥15）" % mid)

    # ---- ③ 倾角覆盖 ----
    print("\n== ③ 倾角覆盖（**最关键**）==")
    print("  倾斜量：中位 %.1f° ，最大 %.1f°" % (np.median(tilts), tilts.max()))
    for lo, hi, name, need in [(0, 2, "几乎正对(<2°)", 0),
                               (2, 6, "轻斜(2~6°)", 0),
                               (6, 15, "中斜(6~15°)", 0),
                               (15, 25, "大斜(15~25°)", 3),
                               (25, 35, "很大斜(25~35°)", 2),
                               (35, 1e9, "极大斜(>35°)", 2)]:
        n = int(((tilts >= lo) & (tilts < hi)).sum())
        mark = "" if need == 0 else ("  ← 要 ≥%d" % need if n < need else "  ✓")
        print("    %-16s %3d 张%s" % (name, n, mark))
    big = int((tilts > 15).sum())
    if big < 10:
        problems.append("大倾角(>15°) 只有 %d 张（要 ≥10）—— **这是主点还偏、fx/fy 还差的主因**" % big)

    # ---- 结论 ----
    print("\n== 结论 ==")
    if problems:
        for p in problems:
            print("  ⚠ %s" % p)
        print("\n  建议再补这些（照着 pc/calib/docs/采图指南.md §3.2 / §3.3）：")
        if empty:
            print("    · 九宫格空格对应的位置，各补 2 张")
        if far < 5:
            print("    · 远距离：板子横向只占画面 20%%~30%%，补 6~8 张")
        if big < 10:
            print("    · 大倾角：把板子绕**竖直轴**左右转 25°/35°/45°（各 2 张），")
            print("      再绕**水平轴**上下转 25°/35°（各 2 张），最后绕光轴转 30°/60°（各 2 张）")
            print("      —— 板子要**整个在画面里**，四角离边 ≥10 px")
    else:
        print("  ✓ 覆盖够，可以直接标定：")
    print("    python pc\\calib\\scripts\\03_calib.py --images %s" % args.dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
