#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""calib.py —— 相机标定计算

用法：

    conda activate tts0
    python pc/calib/scripts/calib.py                 # 默认读 pc/calib/captures 下所有批次，针孔模型
    python pc/calib/scripts/calib.py --model fisheye # 鱼眼镜头（短焦、广角）
    python pc/calib/scripts/calib.py --cols 9 --rows 6 --square 25.0
    python pc/calib/scripts/calib.py --images pc/calib/captures/session_<时间> --out-yaml jetson/config/rm_config.yaml

做法：
    1. 读采集好的棋盘格图，找角点（优先用 capture_calib.py 存下来的 npz，找不到再重新检测）
    2. 标定（针孔 / 鱼眼两种模型）
    3. 统计每张图的重投影误差，输出总 RMS
    4. 画一张重投影对比图，肉眼确认
    5. 把 K、D、误差写回参数总源 jetson/config/rm_config.yaml 的 intrinsics 段，
       并存一份 json 报告

判断标准：
    RMS < 0.5 px      很好
    RMS < 1.0 px      可用（项目要求）
    RMS 1~2 px        凑合，检查是不是板子不平 / 角点检测偏
    RMS > 2 px        重拍：板子要平、光要匀、姿态要多样
    姿态角散布         参考 15°~90°：太小姿态单一，太大先怀疑有图位姿算错
    距离散布           参考 ≤ 500 mm：正常距离手举板子，正常应在几十厘米内
"""

import argparse
import glob
import json
import math
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))          # 视觉框架\pc\calib\scripts
CALIB_DIR = os.path.dirname(HERE)                          # 视觉框架\pc\calib
ROOT = os.path.dirname(os.path.dirname(CALIB_DIR))         # 视觉框架
CAM_DIR = os.path.join(ROOT, "pc", "camera")
CAPTURES_DIR = os.path.join(CALIB_DIR, "captures")
RESULTS_DIR = os.path.join(CALIB_DIR, "results")
# 工程参考范围，不是数学定律：用来把“拟合残差小”但位姿离谱的标定拦下来。
POSE_ANGLE_REF_DEG = (15.0, 90.0)
POSE_DIST_SPREAD_REF_MM = 500.0
if CAM_DIR not in sys.path:
    sys.path.insert(0, CAM_DIR)

import camera_capture as cc          # noqa: E402  复用 imwrite / now_str


def log(msg):
    print(msg, flush=True)


def detect(gray, cols, rows):
    """返回 corners 或 None。

    findChessboardCornersSB 的返回顺序是 (retval, corners)，
    与经典的 findChessboardCorners(corners, retval) 相反。
    """
    flags = (cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY
             | cv2.CALIB_CB_NORMALIZE_IMAGE)
    try:
        retval, corners = cv2.findChessboardCornersSB(gray, (cols, rows), flags)
    except cv2.error:
        return None
    if not retval or corners is None:
        return None
    return np.asarray(corners, dtype=np.float32)


def load_dataset(img_dir, cols, rows, dx=1.0, dy=1.0):
    """返回 (image_paths, object_points, image_points, sizes)。

    dx / dy 是相邻角点在棋盘格坐标系里的间距（通常都等于格边长 mm）。
    打印被拉伸、格子不是正方时，dx 和 dy 可以不一样。
    """
    paths = sorted(glob.glob(os.path.join(img_dir, "**", "*.png"), recursive=True))
    paths = [p for p in paths if "reproj" not in os.path.basename(p)]
    objs, imgs, used, sizes = [], [], [], []
    for p in paths:
        npz = os.path.splitext(p)[0] + ".npz"
        corners = None
        if os.path.exists(npz):
            try:
                d = np.load(npz)
                corners = d["corners"]
            except Exception:                    # noqa: BLE001
                corners = None
        img = cc.imread(p)          # cv2.imread 在中文路径下会返回 None
        if img is None:
            log("[skip] 读不出来：%s" % os.path.basename(p))
            continue
        if corners is None:
            corners = detect(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cols, rows)
        if corners is None:
            log("[skip] 棋盘格没检测出来：%s" % os.path.basename(p))
            continue
        h, w = img.shape[:2]
        # 物点：棋盘格坐标系，单位 mm
        obj = np.zeros((rows * cols, 3), dtype=np.float32)
        grid = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2).astype(np.float32)
        obj[:, 0] = grid[:, 0] * dx
        obj[:, 1] = grid[:, 1] * dy
        objs.append(obj)
        imgs.append(corners.reshape(-1, 2).astype(np.float64))
        used.append(p)
        sizes.append((w, h))
    return used, objs, imgs, sizes


def calibrate_pinhole(objs, imgs, size):
    # 经典 API 要求 objectPoints 为 float32(Point3f)、imagePoints 为 float32(Point2f)
    objp = [o.astype(np.float32) for o in objs]
    imgp = [i.astype(np.float32) for i in imgs]
    rms, K, D, rvecs, tvecs = cv2.calibrateCamera(objp, imgp, size, None, None)
    return rms, K, D, rvecs, tvecs


def calibrate_fisheye(objs, imgs, size):
    objp = [o.reshape(1, -1, 3).astype(np.float64) for o in objs]
    imgp = [i.reshape(1, -1, 2).astype(np.float64) for i in imgs]
    flags = cv2.fisheye.CALIB_RECOMPUTE_EXTRINSIC | cv2.fisheye.CALIB_FIX_SKEW
    K = np.eye(3, dtype=np.float64)
    D = np.zeros((4, 1), dtype=np.float64)
    rms, K, D, rvecs, tvecs = cv2.fisheye.calibrate(objp, imgp, size, K, D, flags=flags)
    return rms, K, D, rvecs, tvecs


def per_view_errors(objs, imgs, K, D, rvecs, tvecs, fisheye=False):
    errs = []
    for obj, img, rvec, tvec in zip(objs, imgs, rvecs, tvecs):
        if fisheye:
            proj, _ = cv2.fisheye.projectPoints(
                obj.reshape(1, -1, 3).astype(np.float64), rvec.reshape(3, 1),
                tvec.reshape(3, 1), K, D)
            proj = proj.reshape(-1, 2)
        else:
            proj, _ = cv2.projectPoints(obj.astype(np.float64), rvec, tvec, K, D)
            proj = proj.reshape(-1, 2)
        err = np.linalg.norm(proj - img, axis=1)
        errs.append(float(err.mean()))
    return errs


def check_pose_spread(objs, rvecs, tvecs):
    """看拍摄姿态够不够多样。

    板子始终朝着相机，所以位置跨度小是正常的；
    真正决定外参稳不稳的是角度变化，所以这里算欧拉角的最大偏转。
    返回 (角度散布°, 距离散布mm)：
      角度散布 = 三轴欧拉角各自(最大-最小)中的最大值；
      距离散布 = 相机在棋盘坐标系里的位置包围盒对角线长度。
    """
    angles, centers = [], []
    for rvec, tvec in zip(rvecs, tvecs):
        R, _ = cv2.Rodrigues(np.asarray(rvec).reshape(3, 1))
        sy = math.sqrt(R[0, 0] ** 2 + R[1, 0] ** 2)
        if sy > 1e-6:
            angles.append([math.atan2(R[2, 1], R[2, 2]),
                           math.atan2(-R[2, 0], sy),
                           math.atan2(R[1, 0], R[0, 0])])
        else:
            angles.append([math.atan2(-R[1, 2], R[1, 1]), math.atan2(R[2, 0], R[0, 0]), 0.0])
        centers.append(-R.T @ np.asarray(tvec).reshape(3, 1))
    a = np.degrees(np.array(angles))
    ang_spread = float(np.max(a.max(axis=0) - a.min(axis=0)))
    c = np.hstack(centers).reshape(-1, 3)
    dist_spread = float(np.linalg.norm(c.max(axis=0) - c.min(axis=0)))
    return ang_spread, dist_spread


def write_yaml(path, calib, model, size, rms, n_img):
    """把标定结果写回参数总源的 intrinsics 段。

    按行替换，别的段和注释原样保留 —— C++ 端（jetson/src/system/config.cpp）读的是
    同一个文件，不能把它重排，也丢不起里面的注释。
    产出的写法限定在 C++ 解析器支持的子集：标量 + # 注释。
    """
    K = np.asarray(calib["K"], np.float64)
    D = np.asarray(calib["D"], np.float64).ravel()
    values = {
        "fx": float(K[0][0]),
        "fy": float(K[1][1]),
        "cx": float(K[0][2]),
        "cy": float(K[1][2]),
        "model": model,
        "calibrated": True,
        "calib_date": cc.now_str()[:8],
        "calib_images": int(n_img),
        "reprojection_rms_px": round(float(rms), 4),
    }
    if model == "fisheye":
        # 鱼眼的 D 是 4 个系数（k1,k2,k3,k4），和针孔的 k1,k2,p1,p2,k3 不是一回事，
        # 硬塞进去会被当成针孔系数用错。只写 fx/fy/cx/cy，D 留在 json 报告里。
        log("[warn] 鱼眼模型：D 是 4 系数口径，与 intrinsics 段的针孔布局不兼容，"
            "畸变系数只写进 json 报告")
    else:
        if D.size >= 5:
            values.update({"k1": float(D[0]), "k2": float(D[1]),
                           "p1": float(D[2]), "p2": float(D[3]),
                           "k3": float(D[4])})
        elif D.size >= 4:
            values.update({"k1": float(D[0]), "k2": float(D[1]),
                           "p1": float(D[2]), "p2": float(D[3]), "k3": 0.0})
    ok = cc.rm_config_set("intrinsics", values, path=path)
    if not ok:
        log("[warn] 没能写回 %s 的 intrinsics 段" % path)
    return ok


def _ensure_target(path):
    """写回目标不存在时，从默认参数总源复制一份当模板。

    正常用法下 --out-yaml 指向的就是 jetson/config/rm_config.yaml，文件一定在。
    但偶尔会想写到别处（试验/对比），这时不该因为"文件不存在"就整个失败。
    """
    if os.path.isfile(path):
        return True
    src = getattr(cc, "RM_CONFIG_PATH", "") if hasattr(cc, "RM_CONFIG_PATH") else ""
    if src and os.path.isfile(src):
        try:
            import shutil
            shutil.copyfile(src, path)
            log("[info] %s 不存在，已从 %s 复制一份当模板" % (os.path.basename(path), src))
            return True
        except OSError as e:
            log("[warn] 复制模板失败：%s" % e)
    return False


def main():
    ap = argparse.ArgumentParser(description="相机标定计算")
    ap.add_argument("--images", default=CAPTURES_DIR,
                    help="采集图目录；默认递归读取 pc\\calib\\captures 下所有批次，也可只给某一个 session 目录")
    d_cols, d_rows, d_square, d_square_y = cc.chessboard_defaults(CAM_DIR)
    ap.add_argument("--cols", type=int, default=d_cols, help="横向内角点数（默认 %d）" % d_cols)
    ap.add_argument("--rows", type=int, default=d_rows, help="纵向内角点数（默认 %d）" % d_rows)
    ap.add_argument("--square", type=float, default=d_square,
                    help="格边长 mm（默认 %.1f，取自 jetson/config/rm_config.yaml）" % d_square)
    ap.add_argument("--square-y", type=float, default=d_square_y,
                    help="纵向格边长 mm，0 = 与 --square 相同。"
                         "打印被拉伸、格子不是正方时才需要（此时 x/y 间距不同）")
    ap.add_argument("--model", default="pinhole", choices=["pinhole", "fisheye"],
                    help="畸变模型：针孔 / 鱼眼")
    ap.add_argument("--out-yaml", default=cc.RM_CONFIG_PATH,
                    help="写回这个配置文件的 intrinsics 段"
                         "（默认 jetson/config/rm_config.yaml）")
    ap.add_argument("--out-json", default=os.path.join(RESULTS_DIR, "calib_result.json"))
    ap.add_argument("--vis-dir", default=os.path.join(RESULTS_DIR, "重投影检测"),
                    help="重投影对比图输出目录（默认 pc\\calib\\results\\重投影检测）")
    ap.add_argument("--min-images", type=int, default=8, help="少于这个数就拒绝标定")
    args = ap.parse_args()

    img_dir = os.path.abspath(args.images)
    if not os.path.isdir(img_dir):
        log("[error] 找不到目录：%s" % img_dir)
        log("       先跑 python pc/calib/scripts/capture_calib.py 采图")
        return 1

    log("===== 读取数据集 =====")
    dx = args.square
    dy = args.square_y if args.square_y > 0 else args.square
    if abs(dx - dy) > 1e-6:
        log("[note] 格子非正方：dx=%.4f mm，dy=%.4f mm（打印被拉伸过？）" % (dx, dy))
    used, objs, imgs, sizes = load_dataset(img_dir, args.cols, args.rows, dx, dy)
    log("可用图片：%d 张" % len(used))
    if len(used) < args.min_images:
        log("[error] 只有 %d 张（至少要 %d 张），标不准的。" % (len(used), args.min_images))
        log("        回去多拍点：姿态要多样（正对 / 斜 / 近 / 远）。")
        return 2

    size = sizes[0]
    if any(s != size for s in sizes):
        log("[warn] 图片尺寸不一致，以第一张 %dx%d 为准，其余可能标歪" % size)

    log("\n===== 标定（%s 模型）=====" % args.model)
    if args.model == "fisheye":
        rms, K, D, rvecs, tvecs = calibrate_fisheye(objs, imgs, size)
    else:
        rms, K, D, rvecs, tvecs = calibrate_pinhole(objs, imgs, size)

    errs = per_view_errors(objs, imgs, K, D, rvecs, tvecs, fisheye=(args.model == "fisheye"))
    ang_spread, dist_spread = check_pose_spread(objs, rvecs, tvecs)

    log("RMS 重投影误差：%.4f px    [参考：< 1.0 px 可用；< 0.5 px 很好]" % rms)
    log("单图误差：最好 %.3f / 最差 %.3f px" % (min(errs), max(errs)))
    log("内参 K：")
    for row in K:
        log("    %12.6f %12.6f %12.6f" % tuple(row))
    log("畸变 D：%s" % np.asarray(D).ravel().round(6).tolist())
    ang_lo, ang_hi = POSE_ANGLE_REF_DEG
    log("姿态角散布 pose_angle_spread_deg：%.2f°    [参考：%.0f°~%.0f°]" % (ang_spread, ang_lo, ang_hi))
    log("距离散布 pose_distance_spread_mm：%.1f mm（%.2f m）    [参考：≤ %.0f mm]"
        % (dist_spread, dist_spread / 1000.0, POSE_DIST_SPREAD_REF_MM))

    # ---- 合格判据（详见 pc/calib/docs/采图指南--内参.md「结果检查」）----
    fx_v, fy_v = float(K[0][0]), float(K[1][1])
    cx_v, cy_v = float(K[0][2]), float(K[1][2])
    w_half, h_half = size[0] / 2.0, size[1] / 2.0
    ratio = fx_v / fy_v if fy_v else 0.0

    log("")
    log("== 合格判据 ==")
    log("  主点   (%.1f, %.1f)  期望 (%.1f, %.1f)  偏差(实测-期望) (%+.1f, %+.1f) px    [参考：各轴 |偏差| ≤ 30 px]"
        % (cx_v, cy_v, w_half, h_half, cx_v - w_half, cy_v - h_half))
    log("  fx/fy  = %.4f  期望 1.0000（相对 1 的偏差 %+.2f%%）    [参考：|偏差| ≤ 2%%]"
        % (ratio, (ratio - 1.0) * 100.0))
    log("  RMS    = %.4f px    [参考：< 1.0 px]" % rms)
    log("  姿态角散布 pose_angle_spread_deg = %.2f°    参考 %.0f°~%.0f°" % (ang_spread, ang_lo, ang_hi))
    log("  距离散布   pose_distance_spread_mm = %.1f mm    参考 ≤ %.0f mm"
        % (dist_spread, POSE_DIST_SPREAD_REF_MM))

    bad = []
    if abs(cx_v - w_half) > 30 or abs(cy_v - h_half) > 30:
        bad.append("主点偏离画面中心超过 30 px")
        log("  [warn] 主点偏差过大。八成是标定板没铺满画幅（板子一直在画面同一侧）。"
            "见 pc/calib/docs/采图指南--内参.md「怎么拍？」的位置覆盖")
    if abs(ratio - 1.0) > 0.02:
        bad.append("fx/fy 差超过 2%")
        log("  [warn] fx/fy 偏差过大。像素是正方形，理论上两者应该相等。"
            "最常见原因是**方格横竖尺寸填错**（square_mm / square_y_mm），"
            "其次是板子不平。用卡尺量跨 7 格的总长除以 7，见采图指南--内参「开始拍前必做」")
    if rms > 1.0:
        bad.append("RMS 超过 1 px")
        log("  [warn] RMS 超过 1 px。建议：板子压平、光照均匀、角点清晰、姿态更多样。")
    if ang_spread < ang_lo:
        bad.append("姿态角散布不足 %.0f°" % ang_lo)
        log("  [warn] 拍摄姿态偏单一，重拍一些斜着看的图会明显更准（采图指南--内参「怎么拍？」的倾角覆盖）。")
    elif ang_spread > ang_hi:
        bad.append("姿态角散布超过 %.0f°" % ang_hi)
        log("  [warn] 姿态角散布异常偏大。不要当成覆盖广：先怀疑部分图的位姿不可信"
            "（过远、过斜、模糊或误检），检查离群视图后重拍。")
    if dist_spread > POSE_DIST_SPREAD_REF_MM:
        bad.append("距离散布超过 %.0f mm" % POSE_DIST_SPREAD_REF_MM)
        log("  [warn] 距离散布超过参考上限 500 mm（0.5 m）。正常距离手举板子时不应出现米级散布；"
            "先删掉位姿离谱的图再重标。")
    if not bad:
        log("  [ok] 以上判据全过，这组内参可以用。")
    else:
        log("  ⚠ %d 项不达标：%s" % (len(bad), "；".join(bad)))
        log("  ⚠ 注意：RMS 小不代表内参对（过拟合也能小），主点、fx/fy 和位姿散布都要看。")

    # 重投影对比图
    vis_dir = os.path.abspath(args.vis_dir)
    os.makedirs(vis_dir, exist_ok=True)
    worst = int(np.argmax(errs))
    for k, p in enumerate(used):
        if k not in (0, worst):
            continue
        img = cc.imread(p)
        obj = objs[k]
        if args.model == "fisheye":
            proj, _ = cv2.fisheye.projectPoints(obj.reshape(1, -1, 3).astype(np.float64),
                                                rvecs[k].reshape(3, 1), tvecs[k].reshape(3, 1),
                                                K, D)
            proj = proj.reshape(-1, 2)
        else:
            proj, _ = cv2.projectPoints(obj.astype(np.float64), rvecs[k], tvecs[k], K, D)
            proj = proj.reshape(-1, 2)
        for (px, py), (qx, qy) in zip(imgs[k], proj):
            cv2.circle(img, (int(round(px)), int(round(py))), 4, (0, 255, 0), 2)
            cv2.circle(img, (int(round(qx)), int(round(qy))), 2, (0, 0, 255), -1)
        cv2.putText(img, "err %.3f px" % errs[k], (12, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, "err %.3f px" % errs[k], (12, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 1, cv2.LINE_AA)
        out = os.path.join(vis_dir, "reproj_%02d_%s" % (k, os.path.basename(p)))
        cc.imwrite(out, img)
        log("[vis] %s（绿=实测角点，红=重投影）" % out)

    report = {
        "model": args.model,
        "cols": args.cols, "rows": args.rows, "square_mm": args.square,
        "square_y_mm": dy,
        "image_size": list(size),
        "rms_px": float(rms),
        "per_view_error_px": [round(e, 4) for e in errs],
        "pose_angle_spread_deg": round(ang_spread, 2),
        "pose_distance_spread_mm": round(dist_spread, 1),
        "K": [[float(v) for v in row] for row in K],
        "D": [float(v) for v in np.asarray(D).ravel()],
        "pose_spread_mm": float(dist_spread),
        "images": [os.path.basename(p) for p in used],
        "time": cc.now_str(),
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    log("[json] %s" % args.out_json)

    _ensure_target(os.path.abspath(args.out_yaml))
    if write_yaml(os.path.abspath(args.out_yaml),
                  {"K": K, "D": D, "chessboard": "%dx%d" % (args.cols, args.rows),
                   "square_mm": args.square, "square_y_mm": dy},
                  args.model, size, rms, len(used)):
        log("[yml]  %s 的 intrinsics 段已更新" % args.out_yaml)
    log("\n下一步：把标定出来的 K/D 用到 PnP 里解算装甲板位置（pc/docs/构建大纲.md 的 P2）。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
