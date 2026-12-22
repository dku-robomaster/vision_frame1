"""05_corner_check.py —— 角点顺序一致性检查。

要回答的问题：**模型输出的 4 个关键点，顺序是不是稳定的「左上→左下→右下→右上」？**

角点顺序错了，PnP 的物点对应关系就错了，距离会整体偏掉 —— 而这种错误
在可视化里往往看不出来（框还是那个框）。所以必须用几何不变量来卡：

  ① 四点构成凸四边形，且遍历方向在所有样本上**一致**（有向面积符号不变）
  ② 边长比 |kp0-kp3| : |kp0-kp1| 应接近灯条矩形的 132:54 / 230:58
  ③ kp0 应是「左端竖边」的上端点：即 kp0 与 kp1 的连线明显短于 kp0 与 kp3
     （竖边 = 灯条长度 54/58 mm，横边 = 灯条间距 132/230 mm）

用法：
    python pc\vision\05_corner_check.py --images E:\\...\\images --limit 200 --sheet
"""

import argparse
import glob
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))          # 仓库根（脚本在 pc/vision 下）
sys.path.insert(0, HERE)              # 找 vision_types.py（同目录）
sys.path.insert(0, os.path.join(ROOT, "pc", "camera"))

import vision_types as vt  # noqa: E402
import camera_capture as cc  # noqa: E402

DEFAULT_IMAGES = os.path.join(ROOT, "pc", "data", "XJTLU_2023_Detection_ALL", "images")
DEFAULT_WEIGHTS = os.path.join(ROOT, "pc", "models", "best.pt")

# 理论边长比（横边 / 竖边）：小 132/54，大 230/58
THEO_RATIO = {"small": 132.0 / 54.0, "big": 230.0 / 58.0}


def signed_area(pts):
    """有向面积（图像坐标 y 向下）。符号即遍历方向。"""
    x, y = pts[:, 0], pts[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def is_convex(pts):
    n = len(pts)
    signs = []
    for i in range(n):
        a, b, c = pts[i], pts[(i + 1) % n], pts[(i + 2) % n]
        cross = np.cross(b - a, c - b)
        signs.append(np.sign(cross))
    signs = [s for s in signs if s != 0]
    return len(signs) == 4 and len(set(signs)) == 1


def check_one(det):
    """对单个检测做几何检查，返回统计字典。"""
    p = np.asarray(det.pts, np.float64)
    sa = signed_area(p)
    v_edge = float(np.linalg.norm(p[1] - p[0]))   # 竖边（灯条长）
    h_edge = float(np.linalg.norm(p[3] - p[0]))   # 横边（灯条间距）
    ratio = h_edge / v_edge if v_edge > 1e-6 else 0.0
    theo = THEO_RATIO["small" if det.is_small else "big"]
    return {
        "area_sign": int(np.sign(sa)),
        "convex": is_convex(p),
        "v_edge": v_edge, "h_edge": h_edge, "ratio": ratio, "theo": theo,
        "ratio_err": abs(ratio - theo) / theo,
        "small": det.is_small,
        "name": vt.CLASS_NAMES[det.class_id] if 0 <= det.class_id < 14 else "?",
    }


def main():
    ap = argparse.ArgumentParser(description="4 角点顺序一致性检查")
    ap.add_argument("--images", default=DEFAULT_IMAGES)
    ap.add_argument("--weights", default=DEFAULT_WEIGHTS)
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--conf", type=float, default=0.3)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="0")
    ap.add_argument("--sheet", action="store_true", help="输出角点标注拼图")
    ap.add_argument("--sheet-n", type=int, default=12)
    ap.add_argument("--out-dir", default=os.path.join(ROOT, "pc", "out", "corner_check"))
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(args.images, "**", "*.jpg"), recursive=True))
    files += sorted(glob.glob(os.path.join(args.images, "**", "*.png"), recursive=True))
    files = sorted(set(files))
    if args.limit:
        files = files[:args.limit]
    if not files:
        print("[error] 没找到图片：%s" % args.images)
        return 1

    from ultralytics import YOLO
    model = YOLO(args.weights)

    stats = []
    sheet_imgs = []
    os.makedirs(args.out_dir, exist_ok=True)

    for f in files:
        img = cc.imread(f)
        if img is None:
            continue
        r = model.predict(source=img, conf=args.conf, imgsz=args.imgsz,
                          verbose=False, device=args.device)[0]
        dets = vt.detections_from_result(r)
        for d in dets:
            st = check_one(d)
            st["file"] = f
            stats.append(st)
        if args.sheet and len(sheet_imgs) < args.sheet_n and dets:
            import cv2
            v = img.copy()
            for d in dets:
                pts = d.pts.astype(np.int32)
                cv2.polylines(v, [pts], True, (0, 255, 255), 2)
                for i, (x, y) in enumerate(pts):
                    cv2.circle(v, (int(x), int(y)), 7, (0, 255, 255), -1)
                    cv2.putText(v, str(i + 1), (int(x) + 10, int(y) - 9),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
                cv2.putText(v, "%s %s" % (st["name"], "S" if d.is_small else "B"),
                            (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
            sheet_imgs.append(v)

    if not stats:
        print("[error] 一个检测都没出来")
        return 1

    signs = np.array([s["area_sign"] for s in stats])
    convex = sum(1 for s in stats if s["convex"])
    ratio_err = np.array([s["ratio_err"] for s in stats])
    small = [s for s in stats if s["small"]]
    big = [s for s in stats if not s["small"]]

    print("\n===== 角点顺序一致性检查 =====")
    print("  样本图 %d 张，检出 %d 个" % (len(files), len(stats)))
    print("  ① 遍历方向 : 面积符号 %+d 的占 %.1f%%（另一侧 %.1f%%）"
          % (signs[0], (signs == signs[0]).mean() * 100, (signs != signs[0]).mean() * 100))
    print("     → %s" % ("顺序一致 ✅" if (signs == signs[0]).mean() > 0.99 else
                        "存在翻转 ⚠️（%.1f%% 的样本方向相反）" % ((signs != signs[0]).mean() * 100)))
    print("  ② 凸四边形 : %d/%d (%.1f%%)" % (convex, len(stats), convex / len(stats) * 100))
    print("  ③ 灯条矩形长宽比 |kp0-kp3| / |kp0-kp1|")
    print("     理论：132/54 = 2.44（该数据集实测为**小装甲**；大装甲应是 230/58 = 3.97）")
    print("     ⚠ 图像里的长宽比会被**视角压缩**（横向按 cos(yaw) 缩），")
    print("       所以要看 **p90**（接近正面的那些），不能拿中位数直接对理论值")
    if small:
        r = np.array([s["ratio"] for s in small])
        print("     小装甲类 n=%3d  中位 %.2f  p90 %.2f" % (len(small), np.median(r), np.percentile(r, 90)))
    if big:
        r = np.array([s["ratio"] for s in big])
        print("     数字类   n=%3d  中位 %.2f  p90 %.2f" % (len(big), np.median(r), np.percentile(r, 90)))
    allr = np.array([s["ratio"] for s in stats])
    print("     全部     n=%3d  中位 %.2f  p90 %.2f  max %.2f"
          % (len(allr), np.median(allr), np.percentile(allr, 90), allr.max()))
    print("     → p90 与理论 2.44 的吻合度 = 物点长宽比是否取对")
    ratio_err = np.array([s["ratio_err"] for s in stats])
    print("     与理论 2.44 的偏差：中位 %.1f%%  p90 %.1f%%（偏差主要来自视角压缩）"
          % (np.median(ratio_err) * 100, np.percentile(ratio_err, 90) * 100))

    if args.sheet and sheet_imgs:
        import cv2
        CW, CH = 480, 360
        tiles = []
        for v in sheet_imgs:
            h, w = v.shape[:2]
            s = min(CW / w, CH / h)
            r = cv2.resize(v, (max(1, int(w * s)), max(1, int(h * s))))
            tile = np.zeros((CH, CW, 3), np.uint8)
            tile[:r.shape[0], :r.shape[1]] = r
            tiles.append(tile)
        cols = 3
        while len(tiles) % cols:
            tiles.append(np.zeros((CH, CW, 3), np.uint8))
        rows = [np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]
        out = os.path.join(args.out_dir, "corner_order_sheet.png")
        cc.imwrite(out, np.vstack(rows))
        print("\n  角点拼图: %s" % out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
