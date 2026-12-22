#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""02_capture_calib.py —— 棋盘格标定图像采集

用法（相机接在 PC 上时）：

    conda activate tts0
    python pc\calib\scripts\02_capture_calib.py                     # 默认值从 jetson/config/rm_config.yaml 读
    python pc\calib\scripts\02_capture_calib.py --cols 9 --rows 6 --square 25.0
    python pc\calib\scripts\02_capture_calib.py --exposure 2000 --gain 0

操作：
    空格 = 拍照（只有检测到棋盘格才存，废图不落盘）
    Q / ESC = 结束
    D = 删除上一张（误拍时用）

拍法建议（直接影响标定质量）：
    * 板子要完全出现在画面里，四角都别切掉
    * 板子占画面 30%~70%
    * 姿态要有多样：正对、左右倾斜、上下倾斜、前后远近各来几张
    * 棋盘格要平整，板子弯了角点会偏
    * 光照均匀，避免大片反光和阴影
    * 同一个位置别连着拍太多张，姿态重复对标定没有帮助

产出：
    pc/calib/captures/session_<开始时间>/calib_000_<时间戳>.png     原始图（不含画点）
    pc/calib/captures/session_<开始时间>/calib_000_<时间戳>.npz     该图对应的角点
    pc/calib/captures/session_<开始时间>/calib_000_<时间戳>.json    该图的元信息
    pc/calib/captures/session_<开始时间>/session.json               本次采集的汇总
    不传 --out 时，每次启动自动新建一个 session_<开始时间> 子目录，批次互不混放。
"""

import argparse
import json
import os
import sys
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))          # 视觉框架\pc\calib\scripts
CALIB_DIR = os.path.dirname(HERE)                          # 视觉框架\pc\calib
ROOT = os.path.dirname(os.path.dirname(CALIB_DIR))         # 视觉框架
CAM_DIR = os.path.join(ROOT, "pc", "camera")
if CAM_DIR not in sys.path:
    sys.path.insert(0, CAM_DIR)

import camera_capture as cc          # noqa: E402  复用采集后端，避免重复写 MVS 代码


def log(msg):
    print(msg, flush=True)


def detect(gray, cols, rows):
    """用 SB 算法找棋盘格角点。返回 corners 或 None。

    注意：findChessboardCornersSB 的返回顺序是 (retval, corners)，
    和经典的 findChessboardCorners(corners, retval) 相反，别写反了。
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


def put_text(img, text, org, scale=0.7, color=(255, 255, 255), thick=1):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def main():
    ap = argparse.ArgumentParser(description="棋盘格标定图像采集")
    d_cols, d_rows, d_square, d_square_y = cc.chessboard_defaults(CAM_DIR)
    ap.add_argument("--cols", type=int, default=d_cols, help="棋盘格横向内角点数（默认 %d）" % d_cols)
    ap.add_argument("--rows", type=int, default=d_rows, help="棋盘格纵向内角点数（默认 %d）" % d_rows)
    ap.add_argument("--square", type=float, default=d_square,
                    help="格边长 mm（默认 %.1f，取自 jetson/config/rm_config.yaml）" % d_square)
    ap.add_argument("--square-y", type=float, default=d_square_y,
                    help="纵向格边长 mm，0 = 与 --square 相同（打印被拉伸时才需要）")
    ap.add_argument("--out", default="",
                    help="存图目录；不传则自动新建 pc\\calib\\captures\\session_<开始时间>")
    ap.add_argument("--device", type=int, default=0, help="相机序号")
    ap.add_argument("--backend", default="auto", choices=["auto", "mvs", "cv"])
    ap.add_argument("--exposure", type=float, default=0, help="曝光 us，0 = 不改（覆盖自动调亮的结果）")
    ap.add_argument("--gain", type=float, default=0, help="增益 dB，0 = 不改")
    ap.add_argument("--width", type=int, default=0, help="采集宽度，0 = 不改")
    ap.add_argument("--height", type=int, default=0, help="采集高度，0 = 不改")
    ap.add_argument("--preview-scale", type=float, default=0.5, help="预览缩放，默认 0.5")
    ap.add_argument("--min-images", type=int, default=12, help="建议的最少有效张数")
    args = ap.parse_args()

    session_stamp = cc.now_str()
    out_dir = (os.path.abspath(args.out) if args.out else
               os.path.join(CALIB_DIR, "captures", "session_" + session_stamp))
    os.makedirs(out_dir, exist_ok=True)

    if not cc.gui_available():
        log("[error] 需要 GUI 才能读键盘。opencv 是 headless 版的话：")
        log("       pip uninstall -y opencv-python-headless && pip install opencv-python")
        return 1

    backend = cc.build_backend(args.backend, args.device)
    backend.open(args.device)
    log("[ok] 相机已打开（后端 %s）" % backend.name)
    if args.exposure:
        backend.set_param("ExposureTime", args.exposure)
    if args.gain:
        backend.set_param("Gain", args.gain)
    if args.width:
        backend.set_param("Width", args.width)
    if args.height:
        backend.set_param("Height", args.height)

    # 自动调亮已在 backend.open() 里按参数总源 rm_config.yaml 的
    # camera.exposure.auto_bright 完成；
    # 下面 --exposure / --gain 是手动覆盖（会盖掉自动调亮的结果）。

    # 回读确认：节点名/类型不对时设置会静默失败，不回读就不知道有没有生效
    try:
        got = []
        for node in ("ExposureTime", "Gain", "ExposureAuto", "GainAuto"):
            v = backend._try_get(node, "float")
            if v is not None:
                got.append("%s=%s" % (node, v))
        if got:
            log("[cam] " + "  ".join(got))
        ea = backend._try_get("ExposureAuto", "float")
        if ea not in (None, 0):
            log("[warn] ExposureAuto=%s（非 0）→ 手动 --exposure 会被自动曝光覆盖，"
                "先设 ExposureAuto=Off" % ea)
    except Exception:                                # noqa: BLE001
        pass

    win_name = "calib capture  %dx%d inner  pid=%d" % (args.cols, args.rows, os.getpid())
    win = None
    saved = []          # 已保存的 (png, npz, json)
    rejected = 0
    idx = 0
    last_msg = ""
    last_msg_t = 0.0

    log("\n===== 棋盘格采集 =====")
    sy = args.square_y if args.square_y > 0 else args.square
    if abs(sy - args.square) > 1e-6:
        log("  棋盘格：%dx%d 内角点，格边 %.3f × %.3f mm（横向 × 纵向）"
            % (args.cols, args.rows, args.square, sy))
    else:
        log("  棋盘格：%dx%d 内角点，格边 %.1f mm" % (args.cols, args.rows, args.square))
    log("  空格 = 拍照    D = 撤销上一张    Q/ESC = 结束")
    log("  目录：%s" % out_dir)

    try:
        while True:
            img, _ = backend.read()
            if img is None:
                time.sleep(0.005)
                continue

            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            corners = detect(gray, args.cols, args.rows)
            ok = corners is not None

            # 亮度读数：夜里「画面怎么又暗了」这种事，让它自己说
            bright = float(gray.mean())
            if bright < 20:
                btxt, bcol = "亮度 %.1f  太暗：提高 --exposure 或开灯" % bright, (0, 0, 255)
            elif bright < 45:
                btxt, bcol = "亮度 %.1f  偏暗：角点会飘，建议加曝光" % bright, (0, 200, 255)
            else:
                btxt, bcol = "亮度 %.1f  正常" % bright, (0, 255, 0)

            # 对焦清晰度：Laplacian 方差，越大越锐。拧对焦环时看这个数就够了。
            focus = float(cv2.Laplacian(gray, cv2.CV_64F).var())
            if focus < 30:
                ftxt, fcol = "清晰度 %.0f  虚焦：拧对焦环" % focus, (0, 0, 255)
            elif focus < 120:
                ftxt, fcol = "清晰度 %.0f  偏软" % focus, (0, 200, 255)
            else:
                ftxt, fcol = "清晰度 %.0f  锐" % focus, (0, 255, 0)

            view = img.copy()
            if ok:
                # 坑：OpenCV 4.13 的 drawChessboardCorners 第 4 个参数名是
                # patternWasFound，必须**位置传参**，写成 found=True 会被当成缺参数
                # （error: missing required argument 'patternWasFound' (pos 4)）
                try:
                    cv2.drawChessboardCorners(view, (args.cols, args.rows), corners, True)
                except cv2.error as e:
                    log("[warn] 画角点失败（不影响拍照）：%s" % str(e).splitlines()[0])
                put_text(view, "READY - press SPACE", (12, 30), 0.8, (0, 255, 0))
            else:
                put_text(view, "chessboard not found", (12, 30), 0.8, (0, 160, 255))
            put_text(view, btxt, (12, 62), 0.7, bcol)
            put_text(view, ftxt, (12, 94), 0.7, fcol)
            put_text(view, "saved: %d   rejected: %d" % (len(saved), rejected), (12, 126), 0.7)

            shown = view
            if 0 < args.preview_scale < 1:
                shown = cv2.resize(view, None, fx=args.preview_scale, fy=args.preview_scale,
                                   interpolation=cv2.INTER_NEAREST)
            if win is None:
                cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
                cv2.resizeWindow(win_name, shown.shape[1], shown.shape[0])
                win = win_name
            cv2.imshow(win, shown)
            key = cv2.waitKey(1) & 0xFF

            if key == 32:                       # 空格
                if not ok:
                    rejected += 1
                    log("[reject] 没检测到 %dx%d 棋盘格，这张不存" % (args.cols, args.rows))
                    continue
                stamp = cc.now_str()
                stem = os.path.join(out_dir, "calib_%03d_%s" % (idx, stamp))
                png = stem + ".png"
                npz = stem + ".npz"
                js = stem + ".json"
                if not cc.imwrite(png, img):
                    log("[warn] 写图失败：%s" % png)
                    continue
                np.savez(npz, corners=corners,
                         image_size=np.array([img.shape[1], img.shape[0]], dtype=np.int32))
                with open(js, "w", encoding="utf-8") as f:
                    json.dump({"image": os.path.basename(png),
                               "corners": os.path.basename(npz),
                               "cols": args.cols, "rows": args.rows,
                               "square_mm": args.square,
                               "square_y_mm": args.square_y if args.square_y > 0 else args.square,
                               "width": img.shape[1], "height": img.shape[0],
                               "time": stamp}, f, indent=2)
                saved.append((png, npz, js))
                idx += 1
                log("[shot] %s  (共 %d 张)" % (os.path.basename(png), len(saved)))
            elif key in (ord("d"), ord("D")):
                if saved:
                    png, npz, js = saved.pop()
                    for p in (png, npz, js):
                        try:
                            os.remove(p)
                        except OSError:
                            pass
                    idx = max(0, idx - 1)
                    log("[undo] 删除 %s" % os.path.basename(png))
            elif key in (27, ord("q"), ord("Q")):
                break
    except KeyboardInterrupt:
        log("\n[info] Ctrl+C 停止")
    finally:
        backend.close()
        try:
            cv2.destroyAllWindows()
        except Exception:                        # noqa: BLE001
            pass

    session = {"cols": args.cols, "rows": args.rows, "square_mm": args.square,
               "square_y_mm": sy,
               "count": len(saved), "rejected": rejected,
               "images": [os.path.basename(p) for p, _, _ in saved],
               "time": cc.now_str()}
    with open(os.path.join(out_dir, "session.json"), "w", encoding="utf-8") as f:
        json.dump(session, f, indent=2, ensure_ascii=False)

    log("\n===== 采集结束 =====")
    log("有效图片：%d 张    废图：%d 张" % (len(saved), rejected))
    log("目录：%s" % out_dir)
    if len(saved) < args.min_images:
        log("[warn] 建议至少 %d 张（姿态多样的才有用），现在只有 %d 张，可能标不准"
            % (args.min_images, len(saved)))
    log("下一步：python pc/calib/scripts/03_calib.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
