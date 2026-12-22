"""validate_pnp_chessboard.py —— 用棋盘格验证「4 点 + 已知矩形 → 距离」这条链路。

为什么可以用棋盘格验 PnP：
    装甲板的 PnP 本质是「一张已知尺寸的平面矩形 + 它上面 4 个点的像素坐标 →
    相机系位姿」。棋盘格是同样性质的目标，而且它的尺寸是我们**量准了的**
    （格边 25.625 × 26.875 mm），所以可以拿它当「已知尺寸的替身装甲板」。

验证方式（不需要相机，用已经采好的 32 张标定图）：
    ① 49 个角点全用上 → solvePnP → 解出板子位姿，得到基准距离 d49
       （49 点约束远多于 4 点，d49 就是"真值"）
    ② 只取 4 个角点组成子矩形 → 走和装甲板完全相同的 4 点 PnP → 得到 d4
    ③ 比较 d4 与 d49：差多少毫米，就是装甲板那条链路的距离误差量级
    ④ 同时报告重投影误差（应与标定 RMS 0.69 px 同量级）

用法：
    python pc\\vision\\tools\\validate_pnp_chessboard.py
    python pc\\vision\\tools\\validate_pnp_chessboard.py --cols 7 --rows 7 --square 25.625 --square-y 26.875
"""

import argparse
import glob
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, os.path.join(ROOT, "pc", "camera"))

import camera_capture as cc  # noqa: E402

CALIB_IMG = os.path.join(ROOT, "pc", "calib", "captures")
RM_CONFIG = cc.RM_CONFIG_PATH            # 参数总源：jetson/config/rm_config.yaml


def load_calib(path=RM_CONFIG):
    """从参数总源的 intrinsics 段读内参 K / D。

    intrinsics 段是扁平的：fx/fy/cx/cy + k1/k2/p1/p2/k3，这里拼回 3x3 的 K
    和 OpenCV 要的 5 个畸变系数。
    """
    ins = cc.rm_config_section("intrinsics", path=path)
    try:
        fx = float(ins["fx"]); fy = float(ins["fy"])
        cx = float(ins["cx"]); cy = float(ins["cy"])
    except (KeyError, TypeError, ValueError):
        raise SystemExit("[error] %s 的 intrinsics 段里没有 fx/fy/cx/cy，先跑 03_calib.py"
                         % path)
    K = np.array([[fx, 0.0, cx],
                  [0.0, fy, cy],
                  [0.0, 0.0, 1.0]], np.float64)
    D = np.array([float(ins.get(k, 0.0)) for k in ("k1", "k2", "p1", "p2", "k3")],
                 np.float64)
    return K, D


def board_object_points(cols, rows, sx, sy):
    """7×7 内角点 → 3D 物点（mm），顺序与 findChessboardCornersSB 一致：行优先。"""
    obj = np.zeros((cols * rows, 3), np.float64)
    obj[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2)
    obj[:, 0] *= sx
    obj[:, 1] *= sy
    return obj


def solve(obj, img_pts, K, D, flags=None):
    """解 PnP，返回 (ok, rvec, tvec, rms_px, distance_m)。"""
    import cv2
    use = flags if flags is not None else cv2.SOLVEPNP_ITERATIVE
    try:
        ok, rvec, tvec = cv2.solvePnP(obj, img_pts, K, D, flags=use)
        if not ok:
            return False, None, None, float("nan"), float("nan")
        proj, _ = cv2.projectPoints(obj, rvec, tvec, K, D)
        e = proj.reshape(-1, 2) - np.asarray(img_pts, np.float64).reshape(-1, 2)
        rms = float(np.sqrt((e ** 2).sum(axis=1).mean()))
        dist = float(np.linalg.norm(np.asarray(tvec).reshape(3))) / 1000.0  # mm → m
        return True, rvec, tvec, rms, dist
    except Exception:
        return False, None, None, float("nan"), float("nan")


def main():
    ap = argparse.ArgumentParser(description="棋盘格验证 PnP 链路")
    ap.add_argument("--dir", default=CALIB_IMG)
    d_cols, d_rows, d_square, d_square_y = cc.chessboard_defaults()
    ap.add_argument("--cols", type=int, default=d_cols,
                    help="横向内角点数（默认 %d，取自参数总源）" % d_cols)
    ap.add_argument("--rows", type=int, default=d_rows,
                    help="纵向内角点数（默认 %d，取自参数总源）" % d_rows)
    ap.add_argument("--square", type=float, default=d_square,
                    help="格边长 mm（默认 %.4f，取自参数总源）" % d_square)
    ap.add_argument("--square-y", type=float, default=d_square_y,
                    help="纵向格边长 mm（默认 %.4f，取自参数总源）" % d_square_y)
    ap.add_argument("--sub", default="3x3", help="子矩形取几乘几格，如 3x3 / 2x2 / 4x3")
    args = ap.parse_args()

    import cv2

    K, D = load_calib()
    print("[ok] 内参 fx=%.1f fy=%.1f cx=%.1f cy=%.1f" % (K[0, 0], K[1, 1], K[0, 2], K[1, 2]))

    npz_files = sorted(glob.glob(os.path.join(args.dir, "**", "*.npz"), recursive=True))
    if not npz_files:
        print("[error] %s 下没有 .npz（先跑 pc\\calib\\scripts\\02_capture_calib.py）" % args.dir)
        return 1

    obj_all = board_object_points(args.cols, args.rows, args.square, args.square_y)
    # 子矩形：取左上角起 sub_w × sub_h 格
    try:
        sw, sh = [int(x) for x in args.sub.lower().split("x")]
    except ValueError:
        print("[error] --sub 格式应为 3x3")
        return 1
    idx = []
    for r in range(sh + 1):
        for c in range(sw + 1):
            idx.append(r * args.cols + c)
    # 子矩形 4 个角（顺序：左上 左下 右下 右上，与装甲板一致）
    quad = [idx[0], idx[(sh + 1) * (sw + 1) - (sw + 1)],
            idx[-1], idx[sw]]
    obj_sub = obj_all[quad]
    print("[ok] 子矩形 %dx%d 格 → 物点尺寸 %.2f × %.2f mm，4 个角点用于 4 点 PnP"
          % (sw, sh, sw * args.square, sh * args.square_y))

    rows = []
    for f in npz_files:
        d = np.load(f, allow_pickle=True)
        corners = d["corners"] if "corners" in d else list(d.values())[0]
        corners = np.asarray(corners, np.float64).reshape(-1, 2)
        if corners.shape[0] != args.cols * args.rows:
            print("  [skip] %s 角点数 %d != %d" % (os.path.basename(f), corners.shape[0],
                                                  args.cols * args.rows))
            continue

        ok1, _, t1, rms49, d49 = solve(obj_all, corners, K, D)
        if not ok1:
            continue
        sub_pts = corners[quad]
        ok2, _, t2, rms4, d4 = solve(obj_sub, sub_pts, K, D, flags=cv2.SOLVEPNP_IPPE)
        if not ok2:
            ok2, _, t2, rms4, d4 = solve(obj_sub, sub_pts, K, D)
        if not ok2:
            continue
        rows.append(dict(f=os.path.basename(f), d49=d49, d4=d4, rms49=rms49, rms4=rms4))

    if not rows:
        print("[error] 没有可用的样本")
        return 1

    e49 = np.array([r["rms49"] for r in rows])
    e4 = np.array([r["rms4"] for r in rows])
    dd = np.array([(r["d4"] - r["d49"]) * 1000.0 for r in rows])       # mm
    rel = np.array([abs(r["d4"] - r["d49"]) / r["d49"] * 100 for r in rows])

    print("\n===== 结果（%d 张图）=====" % len(rows))
    print("  ① 49 点解（基准）重投影 RMS : 中位 %.3f px  最差 %.3f px"
          % (np.median(e49), e49.max()))
    print("  ② 4 点解重投影 RMS         : 中位 %.3f px  最差 %.3f px"
          % (np.median(e4), e4.max()))
    print("  ③ 距离差 d4 - d49          : 中位 %+.1f mm  平均绝对 %.1f mm  最差 %.1f mm"
          % (np.median(dd), np.median(np.abs(dd)), np.abs(dd).max()))
    print("  ④ 相对距离误差             : 中位 %.2f%%  p90 %.2f%%  最差 %.2f%%"
          % (np.median(rel), np.percentile(rel, 90), rel.max()))
    print("  ⑤ 距离跨度                 : %.2f ~ %.2f m（基准）"
          % (min(r["d49"] for r in rows), max(r["d49"] for r in rows)))

    good = (rel < 2.0).mean() * 100
    print("\n  判据：相对误差 < 2%% 的样本占 %.0f%%" % good)
    if np.median(e49) < 1.0 and np.median(rel) < 2.0:
        print("  [通过] 4 点 + 已知矩形 → 距离，这条链路在真实图像上是可靠的")
    else:
        print("  [注意] 指标不达标，检查内参与物点尺寸")

    # 打印最差几张
    worst = sorted(rows, key=lambda r: -abs(r["d4"] - r["d49"]))[:3]
    print("\n  最差样本：")
    for r in worst:
        print("    %-40s d49 %.3f m  d4 %.3f m  差 %+.0f mm"
              % (r["f"], r["d49"], r["d4"], (r["d4"] - r["d49"]) * 1000))

    # 按距离分档：误差随距离怎么涨（这才是实战关心的）
    print("\n  按距离分档（4 点解 vs 49 点基准）：")
    print("    距离区间        样本   相对误差中位   最差     4点重投影RMS中位")
    edges = [0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 10.0]
    for lo, hi in zip(edges[:-1], edges[1:]):
        sub = [r for r in rows if lo <= r["d49"] < hi]
        if not sub:
            continue
        rr = np.array([abs(x["d4"] - x["d49"]) / x["d49"] * 100 for x in sub])
        e4s = np.array([x["rms4"] for x in sub])
        print("    %4.1f–%4.1f m   %4d   %8.2f%%   %6.2f%%   %8.3f px"
              % (lo, hi, len(sub), np.median(rr), rr.max(), np.median(e4s)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
