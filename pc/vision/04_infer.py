"""04_infer.py —— YOLO26-pose-4kpt 推理：框 + 4 灯条角点 + 类别 + 置信度。

模型：YOLO26n-pose，nc=14（蓝/红 × 编号 1-5 + O + S），kpt_shape=[4,3]。
关键点顺序：**左上 → 左下 → 右下 → 右上**（与 types.py 冻结的顺序一致）。

用法：
    python pc\vision\04_infer.py --image 某张图.jpg                 # 单图
    python pc\vision\04_infer.py --images E:\\某目录                  # 整个目录
    python pc\vision\04_infer.py --images ... --limit 50 --vis        # 抽 50 张并画图
    python pc\vision\04_infer.py --video pc\\out\\xxx.avi                 # 视频逐帧
    python pc\vision\04_infer.py --camera                            # 直接读我们的相机
    python pc\vision\04_infer.py --images ... --out-json dets.json   # 结果落盘
"""

import argparse
import glob
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))          # 仓库根（脚本在 pc/vision 下）
sys.path.insert(0, HERE)              # 找 vision_types.py（同目录）
sys.path.insert(0, os.path.join(ROOT, "pc", "camera"))

import vision_types as vt          # noqa: E402  （冻结的数据结构）
import camera_capture as cc  # noqa: E402

DEFAULT_WEIGHTS = os.path.join(ROOT, "pc", "models", "best.pt")
DATASET_IMAGES = os.path.join(ROOT, "pc", "data", "XJTLU_2023_Detection_ALL", "images")

CLASS_COLORS = {
    "B": (255, 160, 0), "R": (0, 0, 255),
}


def pick_color(name):
    return CLASS_COLORS.get(name[:1], (0, 255, 0))


def draw(img, dets):
    """画框 + 角点（按编号 1..4，顺序即冻结顺序）。"""
    import cv2
    out = img.copy()
    for d in dets:
        name = vt.CLASS_NAMES[d.class_id] if 0 <= d.class_id < 14 else "?"
        color = pick_color(name)
        if d.bbox is not None:
            b = d.bbox.astype(int)
            cv2.rectangle(out, (b[0], b[1]), (b[2], b[3]), color, 2)
        pts = d.pts.astype(np.int32)
        cv2.polylines(out, [pts], True, color, 2)
        for i, (x, y) in enumerate(pts):
            cv2.circle(out, (int(x), int(y)), 6, color, -1)
            cv2.putText(out, str(i + 1), (int(x) + 9, int(y) - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        cv2.putText(out, "%s %.2f" % (name, d.conf), (10, 26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
    return out


def run_model(model, image, args):
    """对一张 BGR 图推理 → Detection 列表。"""
    h, w = image.shape[:2]
    r = model.predict(source=image, conf=args.conf, imgsz=args.imgsz,
                      verbose=False, device=args.device)[0]
    dets = vt.detections_from_result(r, conf_min=args.conf)
    for d in dets:                       # ultralytics 给的是原图坐标（letterbox 会还原）
        d.pts[:, 0] = np.clip(d.pts[:, 0], 0, w - 1)
        d.pts[:, 1] = np.clip(d.pts[:, 1], 0, h - 1)
    return dets


def main():
    ap = argparse.ArgumentParser(description="YOLO26-pose 4 角点推理")
    ap.add_argument("--weights", default=DEFAULT_WEIGHTS)
    ap.add_argument("--image", default="", help="单张图片")
    ap.add_argument("--images", default="", help="图片目录")
    ap.add_argument("--video", default="", help="视频文件")
    ap.add_argument("--camera", action="store_true", help="直接读我们的海康相机")
    ap.add_argument("--limit", type=int, default=0, help="最多处理几张/多少帧（0=不限）")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="0", help="0=GPU, cpu=CPU")
    ap.add_argument("--vis", action="store_true", help="保存可视化图")
    ap.add_argument("--vis-dir", default=os.path.join(ROOT, "pc", "out", "infer_vis"))
    ap.add_argument("--out-json", default="", help="把检测结果写成 json")
    args = ap.parse_args()

    if not os.path.exists(args.weights):
        print("[error] 模型不存在：%s" % args.weights)
        return 1
    from ultralytics import YOLO
    model = YOLO(args.weights)
    print("[ok] 模型：%s" % args.weights)
    print("     task=%s  nc=%d  kpt_shape=%s"
          % (model.task, len(model.names), getattr(model.model.model[-1], "kpt_shape", None)))

    if args.vis:
        os.makedirs(args.vis_dir, exist_ok=True)

    records = []
    t_all = time.perf_counter()
    n_frames = 0

    # ---------- 图片 / 目录 ----------
    if args.image or args.images:
        files = []
        if args.image:
            files = [args.image]
        else:
            root = args.images
            files = sorted(glob.glob(os.path.join(root, "**", "*.jpg"), recursive=True)) + \
                sorted(glob.glob(os.path.join(root, "**", "*.png"), recursive=True))
            files = sorted(set(files))
        if args.limit:
            files = files[:args.limit]
        print("[img] %d 张" % len(files))
        for i, f in enumerate(files, 1):
            img = cc.imread(f)
            if img is None:
                continue
            t0 = time.perf_counter()
            dets = run_model(model, img, args)
            dt = time.perf_counter() - t0
            n_frames += 1
            rec = {"source": f, "n": len(dets), "ms": round(dt * 1000, 1),
                   "dets": [{"cls": d.class_id, "name": vt.CLASS_NAMES[d.class_id],
                             "conf": round(d.conf, 3),
                             "pts": [[round(float(x), 1), round(float(y), 1)] for x, y in d.pts],
                             "small": d.is_small} for d in dets]}
            records.append(rec)
            if i <= 10 or i % 50 == 0:
                print("  [%d/%d] %-28s 检出 %d  用时 %5.1f ms"
                      % (i, len(files), os.path.basename(f)[:28], len(dets), dt * 1000))
            if args.vis:
                cc.imwrite(os.path.join(args.vis_dir, os.path.basename(f)), draw(img, dets))

    # ---------- 视频 ----------
    elif args.video:
        import cv2
        cap = cv2.VideoCapture(args.video)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        print("[vid] %s  共 %d 帧" % (os.path.basename(args.video), total))
        idx = 0
        while True:
            ok, img = cap.read()
            if not ok:
                break
            dets = run_model(model, img, args)
            n_frames += 1
            if idx < 200:
                records.append({"frame": idx, "n": len(dets),
                                "dets": [{"cls": d.class_id, "conf": round(d.conf, 3),
                                          "pts": [[round(float(x), 1), round(float(y), 1)]
                                                  for x, y in d.pts]} for d in dets]})
            if args.vis and idx % 10 == 0:
                cc.imwrite(os.path.join(args.vis_dir, "f%05d.png" % idx), draw(img, dets))
            idx += 1
            if args.limit and idx >= args.limit:
                break
        cap.release()

    # ---------- 我们的相机 ----------
    elif args.camera:
        backend = cc.build_backend("auto", 0)
        backend.open(0)
        print("[cam] 像素格式 %s" % getattr(backend, "_pixel_format", "?"))
        idx = 0
        t0 = time.perf_counter()
        while True:
            img, _ = backend.read()
            if img is None:
                time.sleep(0.005)
                continue
            dets = run_model(model, img, args)
            n_frames += 1
            records.append({"frame": idx, "n": len(dets),
                            "dets": [{"cls": d.class_id, "conf": round(d.conf, 3),
                                      "pts": [[round(float(x), 1), round(float(y), 1)]
                                              for x, y in d.pts]} for d in dets]})
            idx += 1
            if idx % 30 == 0:
                fps = idx / (time.perf_counter() - t0)
                print("  帧 %d  检出 %d  累计 %.1f fps" % (idx, len(dets), fps))
            if args.limit and idx >= args.limit:
                break
        backend.close()

    else:
        ap.print_help()
        return 1

    dt_all = time.perf_counter() - t_all
    total_det = sum(r["n"] for r in records)
    print("\n===== 汇总 =====")
    print("  帧/图数 : %d" % n_frames)
    print("  检出数   : %d（平均 %.2f 个/帧）" % (total_det, total_det / max(1, n_frames)))
    if n_frames:
        print("  平均速度 : %.1f fps（%.1f ms/帧）" % (n_frames / dt_all, dt_all / n_frames * 1000))
    if args.out_json:
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(records, f, ensure_ascii=False, indent=1)
        print("  结果     : %s" % args.out_json)
    return 0


if __name__ == "__main__":
    sys.exit(main())
