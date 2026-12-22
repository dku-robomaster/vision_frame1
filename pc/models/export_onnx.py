"""export_onnx.py —— 把 best.pt（YOLO26n-pose-4kpt）导出成 ONNX，并做数值核对。

为什么先导 ONNX 再上 Jetson：
    .pt 里打包了 PyTorch 框架，Jetson 上跑不动；
    ONNX 是「模型的 json」，TensorRT 这类推理引擎都吃它。但 ONNX 只是中间格式，
    真正快还得在 Jetson 上针对那块芯片编译成 .engine（P4 再做）。

这个脚本做三件事：
  1) 导出（batch=1、固定 640、不简化命名），放到 pc\\models\\best.onnx
  2) 打印 ONNX 的输入/输出张量名与形状（C++ 端要照着写）
  3) **数值核对**：同一张图分别用 PyTorch 和 ONNX 跑，比较输出差异——
     导出错位/算子降级这类问题，不做这一步是发现不了的

用法：
    python pc\\models\\export_onnx.py
    python pc\\models\\export_onnx.py --imgsz 640 --opset 12 --no-verify
"""

import argparse
import glob
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
WEIGHTS = os.path.join(ROOT, "pc", "models", "best.pt")
DATASET = os.path.join(ROOT, "pc", "data", "XJTLU_2023_Detection_ALL", "images")


def main():
    ap = argparse.ArgumentParser(description="导出 ONNX 并核对")
    ap.add_argument("--weights", default=WEIGHTS)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--opset", type=int, default=12)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--half", action="store_true", help="FP16 导出（Jetson 上更省，但本项目先 FP32）")
    ap.add_argument("--no-verify", action="store_true")
    ap.add_argument("--images", default=DATASET)
    ap.add_argument("--verify-n", type=int, default=4)
    args = ap.parse_args()

    if not os.path.exists(args.weights):
        print("[error] 权重不存在：%s" % args.weights)
        return 1

    from ultralytics import YOLO

    print("[1/3] 导出 ONNX")
    model = YOLO(args.weights)
    print("      模型：task=%s  nc=%d  kpt_shape=%s"
          % (model.task, len(model.names), getattr(model.model.model[-1], "kpt_shape", None)))
    onnx_path = model.export(
        format="onnx",
        imgsz=args.imgsz,
        opset=args.opset,
        batch=args.batch,
        half=args.half,
        simplify=False,
        dynamic=False,
        device="cpu",          # 导出本身用 CPU 就够了，避免占显存
    )
    if isinstance(onnx_path, str) and os.path.exists(onnx_path):
        # 统一挪到 pc\models 下，文件名固定，方便后续脚本/C++ 引用
        dst = os.path.join(ROOT, "pc", "models", "best.onnx")
        if os.path.abspath(onnx_path) != os.path.abspath(dst):
            import shutil
            shutil.copy2(onnx_path, dst)
        print("      -> %s  (%.1f MB)" % (dst, os.path.getsize(dst) / 1e6))
        onnx_path = dst
    else:
        print("[error] 导出失败：%r" % (onnx_path,))
        return 1

    print("\n[2/3] ONNX 输入/输出张量")
    import onnx
    import onnxruntime as ort

    m = onnx.load(onnx_path)
    for x in m.graph.input:
        dims = [d.dim_value or d.dim_param for d in x.type.tensor_type.shape.dim]
        print("  input : %-24s %s  dtype=%s"
              % (x.name, dims, x.type.tensor_type.elem_type))
    for y in m.graph.output:
        dims = [d.dim_value or d.dim_param for d in y.type.tensor_type.shape.dim]
        print("  output: %-24s %s  dtype=%s"
              % (y.name, dims, y.type.tensor_type.elem_type))
    print("  算子数 %d   节点数 %d" % (len(set(n.op_type for n in m.graph.node)),
                                     len(m.graph.node)))

    if args.no_verify:
        return 0

    print("\n[3/3] 数值核对（PyTorch vs ONNX）")
    files = sorted(glob.glob(os.path.join(args.images, "*.jpg")))[:args.verify_n]
    if not files:
        print("  [skip] 没找到核对用的图片：%s" % args.images)
        return 0

    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    out_names = [o.name for o in sess.get_outputs()]

    import cv2

    def letterbox(img, size):
        h, w = img.shape[:2]
        r = min(size / h, size / w)
        nh, nw = int(round(h * r)), int(round(w * r))
        resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((size, size, 3), 114, np.uint8)
        top, left = (size - nh) // 2, (size - nw) // 2
        canvas[top:top + nh, left:left + nw] = resized
        return canvas

    max_diffs = []
    group_diffs = {"框(像素)": [], "类别分数": [], "关键点(像素)": []}
    for f in files:
        img = cv2.imdecode(np.fromfile(f, dtype="uint8"), cv2.IMREAD_COLOR)
        if img is None:
            continue
        lb = letterbox(img, args.imgsz)
        x = cv2.cvtColor(lb, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        x = np.transpose(x, (2, 0, 1))[None]          # 1,3,640,640

        # PyTorch
        import torch
        t = torch.from_numpy(x)
        with torch.no_grad():
            y_pt = model.model(t)[0]
        if isinstance(y_pt, (list, tuple)):
            y_pt = y_pt[0]
        y_pt = np.asarray(y_pt.cpu().numpy())

        # ONNX
        outs = sess.run(out_names, {in_name: x})
        y_ox = np.asarray(outs[0])

        if y_pt.shape != y_ox.shape:
            print("  %-14s 形状不同：pt %s vs onnx %s"
                  % (os.path.basename(f), y_pt.shape, y_ox.shape))
            max_diffs.append(float("nan"))
            continue

        # 输出布局：4(框 xywh) | nc(类别分数) | 4*kpt_dim(关键点 x,y,conf)
        nc = len(model.names)
        kpt_dim = int(np.prod(getattr(model.model.model[-1], "kpt_shape", (4, 3))))
        i_box, i_cls, i_kpt = 0, 4, 4 + nc
        d_box = float(np.abs(y_pt[:, i_box:i_cls] - y_ox[:, i_box:i_cls]).max())
        d_cls = float(np.abs(y_pt[:, i_cls:i_kpt] - y_ox[:, i_cls:i_kpt]).max())
        kp_pt = y_pt[:, i_kpt:i_kpt + kpt_dim].reshape(kpt_dim // 3, 3, -1)
        kp_ox = y_ox[:, i_kpt:i_kpt + kpt_dim].reshape(kpt_dim // 3, 3, -1)
        d_kp = float(np.abs(kp_pt[:, :2] - kp_ox[:, :2]).max())
        group_diffs["框(像素)"].append(d_box)
        group_diffs["类别分数"].append(d_cls)
        group_diffs["关键点(像素)"].append(d_kp)
        d = max(d_box, d_cls, d_kp)
        max_diffs.append(d)
        print("  %-14s 框差 %.2e px   分数差 %.2e   关键点差 %.2e px"
              % (os.path.basename(f), d_box, d_cls, d_kp))

    print("\n  输出布局：4 框(xywh) | %d 类别分数 | %d 关键点(4×(x,y,conf))"
          % (len(model.names), 12 if args.imgsz else 12))
    ok = [d for d in max_diffs if not np.isnan(d)]
    if ok:
        worst = max(ok)
        print("  最大差 %.2e" % worst)
        print("  判据：像素量（框/关键点）< 0.05 px、分数 < 0.01 视为导出无损")
        passed = (max(group_diffs["框(像素)"]) < 0.05
                  and max(group_diffs["关键点(像素)"]) < 0.05
                  and max(group_diffs["类别分数"]) < 0.01)
        print("  → %s" % ("通过" if passed else "不通过，检查导出参数"))
        if not passed:
            return 1

    # ---- 端到端：让 ultralytics 直接跑 ONNX，和 pt 的检测结果对比 ----
    print("\n  端到端对比（ultralytics 解码后的框与角点，原图像素）")
    from ultralytics import YOLO as _Y
    m_pt = _Y(args.weights)
    m_ox = _Y(onnx_path)
    worst_box, worst_kp, n_pairs = 0.0, 0.0, 0
    for f in files[:2]:
        r1 = m_pt.predict(source=f, imgsz=args.imgsz, conf=0.25, verbose=False, device="cpu")[0]
        r2 = m_ox.predict(source=f, imgsz=args.imgsz, conf=0.25, verbose=False, device="cpu")[0]
        n1 = 0 if r1.boxes is None else len(r1.boxes)
        n2 = 0 if r2.boxes is None else len(r2.boxes)
        if n1 != n2 or n1 == 0:
            print("    %-14s 检出数 pt %d vs onnx %d" % (os.path.basename(f), n1, n2))
            continue
        b1 = r1.boxes.xyxy.cpu().numpy()
        b2 = r2.boxes.xyxy.cpu().numpy()
        k1 = r1.keypoints.xy.cpu().numpy()
        k2 = r2.keypoints.xy.cpu().numpy()
        db = float(np.abs(b1 - b2).max())
        dk = float(np.abs(k1 - k2).max())
        worst_box = max(worst_box, db)
        worst_kp = max(worst_kp, dk)
        n_pairs += n1
        print("    %-14s 检出 %d 个  框最大差 %.3f px  角点最大差 %.3f px"
              % (os.path.basename(f), n1, db, dk))
    if n_pairs:
        print("  → 端到端最大差：框 %.3f px、角点 %.3f px（%d 个目标）%s"
              % (worst_box, worst_kp, n_pairs,
                 "  通过" if max(worst_box, worst_kp) < 1.0 else "  偏大"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
