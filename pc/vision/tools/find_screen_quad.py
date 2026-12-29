# -*- coding: utf-8 -*-
"""找"发光的矩形面板"的四个角 —— 不依赖外观，不依赖训练。

为什么要有这个：
  2027 装甲模块的受击面变成点阵屏之后，旧模型（认两侧灯条）就用不了了。
  但**一块亮的矩形屏在几何上比两根模糊的灯条更好定位** —— 它有直边、有尖角、
  对比度高。所以这条路线不是"退路"，很可能是新装甲上的**主路**。

它不关心屏上显示什么（编号、图案、颜色都行），只关心"这里有一块亮的矩形"。
理论上对任何外观都成立 —— 也就把"等官方样式"这件事的影响降到最低。

用法：
    # 自带合成自检（不需要任何照片）
    python pc\\vision\\tools\\find_screen_quad.py --selftest

    # 用真实照片试（比如拿手机屏拍一张）
    python pc\\vision\\tools\\find_screen_quad.py --image 某张照片.jpg --draw pc\\out\\quad.jpg

输出的四个角按模型约定的顺序：左上 → 左下 → 右下 → 右上
（和 jetson/src/algorithms/pnp/aimer.cpp 里物点顺序一致，可以直接喂 solvePnP）
"""
import argparse
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))


# ---------------------------------------------------------------- 几何小工具
def order_quad(pts):
    """把 4 个点排成 左上 → 左下 → 右下 → 右上（和 aimer 的物点顺序一致）"""
    pts = np.asarray(pts, np.float32).reshape(4, 2)
    c = pts.mean(axis=0)
    ang = np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0])   # 图像 y 向下
    # 按角度排序：左上(-135°)、右上(-45°)、右下(45°)、左下(135°)
    order = np.argsort(ang)
    pts = pts[order]
    # 排序后是 左上, 右上, 右下, 左下 → 改成 左上, 左下, 右下, 右上
    return np.array([pts[0], pts[3], pts[2], pts[1]], np.float32)


def quad_from_hull(hull):
    """在凸包上找围成面积最大的四个点（近似，迭代局部搜索）。

    为什么不用 minAreaRect：透视下矩形投影成的是**梯形**，
    minAreaRect 给的是"最贴合的那个矩形"，角点会系统性偏掉。
    为什么不用 approxPolyDP 硬要 4 点：屏幕有圆角 + 光晕，
    逼近出来的点数不稳定，而真实的四个角一定在凸包上。
    """
    hull = np.asarray(hull, np.float32).reshape(-1, 2)
    n = len(hull)

    def area4(idx):
        return abs(cv2.contourArea(hull[list(idx)].reshape(-1, 1, 2)))

    # 初值：四个极端方向
    sx = hull[:, 0] + hull[:, 1]
    dx = hull[:, 0] - hull[:, 1]
    best = [int(np.argmin(sx)), int(np.argmax(dx)), int(np.argmax(sx)), int(np.argmin(dx))]
    best_area = area4(best)

    # 爬山：每个角点沿凸包往两边挪，面积变大就接受
    for _ in range(60):
        improved = False
        for k in range(4):
            for delta in (-3, -2, -1, 1, 2, 3):
                cand = list(best)
                cand[k] = (cand[k] + delta) % n
                if len(set(cand)) < 4:
                    continue
                a = area4(cand)
                if a > best_area + 1e-6:
                    best, best_area, improved = cand, a, True
        if not improved:
            break
    return hull[best]


def quad_metrics(q):
    """返回 (宽高比, 矩形度, 面积)"""
    q = np.asarray(q, np.float32).reshape(4, 2)
    top = np.linalg.norm(q[3] - q[0])
    bot = np.linalg.norm(q[2] - q[1])
    left = np.linalg.norm(q[1] - q[0])
    right = np.linalg.norm(q[2] - q[3])
    w = (top + bot) / 2.0
    h = (left + right) / 2.0
    ratio = w / max(h, 1e-6)
    area = abs(cv2.contourArea(q.reshape(-1, 1, 2)))
    # 矩形度：实际面积 / 外接旋转矩形面积
    rect = cv2.minAreaRect(q.reshape(-1, 1, 2))
    rect_area = rect[1][0] * rect[1][1]
    fill = area / max(rect_area, 1e-6)
    return ratio, fill, area


# ---------------------------------------------------------------- 主检测
def solve_plate_pose(q, K, obj_size):
    """用已知的板子物理尺寸(米)解位姿。物点顺序与 q 一致：左上→左下→右下→右上"""
    w, h = obj_size[0] / 2.0, obj_size[1] / 2.0
    obj = np.array([[-w, h, 0], [-w, -h, 0], [w, -h, 0], [w, h, 0]], np.float32)
    obj = np.ascontiguousarray(obj.reshape(-1, 1, 3))
    img = np.ascontiguousarray(np.asarray(q, np.float32).reshape(-1, 1, 2))
    D = np.zeros(5, np.float64)
    try:
        # ⚠ 这里**不能用 SOLVEPNP_IPPE**：它对平面目标会返回两个解（其中一个是镜像），
        #    cv2 只给第一个，实测重投影 RMS 会到 42 px（ITERATIVE 只要 0.13 px）。
        #    IPPE 只适合正多边形；我们这是 132×54 的长方形，用 ITERATIVE。
        ok, rvec, tvec = cv2.solvePnP(obj, img, np.asarray(K, np.float64), D,
                                      flags=cv2.SOLVEPNP_ITERATIVE)
    except cv2.error:
        return False, None, None
    return bool(ok), rvec, tvec


def pose_quality(q, rvec, tvec, K, obj_size):
    """返回 (重投影 RMS, 距离 m, 板面法线与视线夹角 度)"""
    w, h = obj_size[0] / 2.0, obj_size[1] / 2.0
    obj = np.array([[-w, h, 0], [-w, -h, 0], [w, -h, 0], [w, h, 0]], np.float32)
    obj = np.ascontiguousarray(obj.reshape(-1, 1, 3))
    proj, _ = cv2.projectPoints(obj, rvec, tvec, np.asarray(K, np.float64),
                                np.zeros(5, np.float64))
    proj = proj.reshape(-1, 2)
    rms = float(np.sqrt(((proj - np.asarray(q, np.float32).reshape(-1, 2)) ** 2).sum(axis=1).mean()))
    dist = float(np.linalg.norm(tvec))
    R, _ = cv2.Rodrigues(rvec)
    n = R[:, 2]                                    # 板面法线（相机系）
    los = tvec.reshape(3) / max(dist, 1e-9)        # 视线方向
    ang = float(np.degrees(np.arccos(min(1.0, abs(float(np.dot(n, los)))))))
    return rms, dist, ang


def find_screen_quads(img, max_n=3, min_area=400, aspect=(0.5, 5.0),
                      bright_pct=99.0, verbose=False, K=None, obj_size=(0.132, 0.054)):
    """在一帧里找像"发光矩形屏"的四边形，返回 [(quad4x2, score)]。

    ⚠ **不要用图像里的宽高比去卡"是不是装甲板"** —— 这是第一版犯的错，
    也是舰长一眼看出来的问题：装甲板几乎不会正对相机。
    一块 132×54 的板子绕竖直轴转 θ 之后，图像里的宽高比大约是 2.44·cos θ：

        θ = 0°   → 2.44        θ = 45°  → 1.73
        θ = 55°  → 1.40        θ = 70°  → 0.84

    所以拿 1.6~3.6 当门槛，超过 48° 就全被丢掉 —— 而比赛里斜着看才是常态。

    正确的做法是分两级：
      · 图像空间只做**粗筛**（够不够大、是不是凸的、填充率别太低），
        门槛放得很松（0.5~5.0），只为滤掉细长的噪声；
      · **形状约束放在位姿空间**：交给 solvePnP 用已知的 132×54 去解，
        再用重投影误差、距离是否合理、板面法线是否贴着视线来判断。
        板子斜到什么角度，PnP 自己知道，不需要我们预先筛。
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)

    # 自适应阈值：取最亮的一小撮像素（屏是全画面最亮的东西之一）
    thr = np.percentile(gray, bright_pct)
    thr = max(thr, 60)
    mask = (gray >= thr).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for c in cnts:
        area = cv2.contourArea(c)
        if area < min_area:
            continue
        # 角点：取凸包里**围成面积最大**的四个点。
        # 不用 approxPolyDP(eps=0.02) 硬要 4 点 —— 屏幕有圆角、光晕会吃掉角，
        # 强行逼近经常给出 3/5/6 点，而真正的四个角一直都在凸包上。
        hull = cv2.convexHull(c).reshape(-1, 2)
        if len(hull) < 4:
            continue
        q = order_quad(quad_from_hull(hull))
        ratio, fill, qa = quad_metrics(q)
        # 图像空间只做粗筛（斜看时宽高比会掉到 0.8 以下，门槛必须松）
        if not (aspect[0] <= ratio <= aspect[1]):
            continue
        if fill < 0.55:
            continue
        # 位姿空间校验：有内参就用已知物点解一次，靠重投影和距离判真假
        pose_pen = 1.0
        if K is not None:
            ok, rvec, tvec = solve_plate_pose(q, K, obj_size)
            if not ok:
                continue
            rms, dist, normal_deg = pose_quality(q, rvec, tvec, K, obj_size)
            if not (0.3 <= dist <= 15.0):
                continue
            if rms > 3.0:
                continue
            # 板面法线与视线的夹角超过 85° 就等于侧着一条线，解出来的位姿不可信
            if normal_deg > 85.0:
                continue
            pose_pen = 1.0 / (1.0 + rms)
        # 亮度得分：quad 内部的平均灰度
        inner = np.zeros(gray.shape, np.uint8)
        cv2.fillConvexPoly(inner, q.astype(np.int32), 255)
        mean_v = float(cv2.mean(gray, mask=inner)[0])
        score = mean_v * fill * pose_pen
        if verbose:
            print("    候选 图像比=%.2f fill=%.2f 亮度=%.0f 面积=%.0f → 分 %.0f"
                  % (ratio, fill, mean_v, qa, score))
        out.append((q, score))
    out.sort(key=lambda t: -t[1])
    return out[:max_n]


# ---------------------------------------------------------------- 合成自检
def render_screen_case(rng, W=1440, H=1080, digits="7"):
    """合成一张"暗背景 + 一块透视变形的点阵屏"，返回 (img, gt_quad)"""
    img = np.full((H, W, 3), 18, np.uint8)
    # 背景加点噪声和渐变，别太干净
    noise = rng.integers(-6, 7, (H, W, 3), dtype=np.int16)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    # 屏的物理尺寸比例取 132:54 ≈ 2.44
    pw, ph = 132.0, 54.0
    # 屏内纹理：点阵屏 = 深色底 + 亮点点阵（整块是面光源）
    sw, sh = 320, 130
    tex = np.full((sh, sw, 3), 70, np.uint8)          # 屏底色（不是纯黑，屏本身在发光）
    for y in range(0, sh, 6):
        tex[y:y + 3, :] = 120                          # 点阵行
    for x in range(0, sw, 6):
        tex[:, x:x + 3] = 120                          # 点阵列
    cv2.putText(tex, digits, (sw // 3, int(sh * 0.78)), cv2.FONT_HERSHEY_SIMPLEX,
                sh / 110.0, (245, 245, 245), 3, cv2.LINE_AA)

    # 随机位姿：距离决定大小
    dist = rng.uniform(1.5, 6.0)
    f = 2400.0     # 和我们的相机一致
    scale = f * pw * 0.001 / dist                     # 屏宽像素
    cx = rng.uniform(W * 0.25, W * 0.75)
    cy = rng.uniform(H * 0.3, H * 0.7)
    # 随机透视倾斜
    tilt = rng.uniform(0, 40) * np.pi / 180.0
    yaw = rng.uniform(-tilt, tilt)
    pitch = rng.uniform(-tilt, tilt) * 0.4
    halfw = scale / 2
    halfh = halfw / (pw / ph)
    src = np.float32([[-halfw, -halfh], [-halfw, halfh], [halfw, halfh], [halfw, -halfh]])
    # 简单透视：远边缩短
    k = np.tan(yaw)
    dst = src.copy()
    dst[0, 0] += k * halfw
    dst[3, 0] += k * halfw
    dst[0, 1] += np.tan(pitch) * halfh
    dst[1, 1] += np.tan(pitch) * halfh
    dst[:, 0] += cx
    dst[:, 1] += cy
    quadrant = np.float32([[0, 0], [0, sh], [sw, sh], [sw, 0]])   # 左上→左下→右下→右上
    M = cv2.getPerspectiveTransform(quadrant, dst)
    warped = cv2.warpPerspective(tex, M, (W, H))
    m = (warped.sum(axis=2) > 30).astype(np.uint8)
    img[m > 0] = warped[m > 0]

    # 辉光（面光源）
    glow = cv2.GaussianBlur(img, (0, 0), 8)
    img = cv2.addWeighted(img, 1.0, glow, 0.35, 0)

    # 模糊 + 噪声（远处更糊）
    blur = int(np.clip(9 - dist, 1, 7)) * 2 + 1
    img = cv2.GaussianBlur(img, (blur, blur), 0)
    noise = rng.integers(-8, 9, img.shape, dtype=np.int16)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    return img, dst.astype(np.float32)


def selftest(n=40, seed=0):
    rng = np.random.default_rng(seed)
    errs = []
    hits = 0
    for i in range(n):
        img, gt = render_screen_case(rng, digits=str(rng.integers(0, 100)))
        got = find_screen_quads(img, max_n=1)
        if not got:
            print("  第 %2d 例：没找到" % i)
            continue
        q = got[0][0]
        # 角点误差（按顺序对齐后取均值）
        e = np.linalg.norm(q - gt, axis=1).mean()
        errs.append(e)
        if e < 10.0:
            hits += 1
    if not errs:
        print("自检失败：一例都没找到")
        return 1
    errs = np.array(errs)
    print("\n合成自检 %d 例：找到 %d 例，其中角点误差 <10px 的 %d 例"
          % (n, len(errs), hits))
    print("  角点误差：中位 %.1f px，均值 %.1f px，最大 %.1f px"
          % (np.median(errs), errs.mean(), errs.max()))
    ok = hits >= n * 0.7
    print("  %s" % ("✓ 通过（≥70% 的样例角点误差 <10 px）" if ok else
                    "✗ 不够（<70% 命中）"))
    return 0 if ok else 2


def main(argv=None):
    ap = argparse.ArgumentParser(description="找发光矩形屏的四个角（外观无关）")
    ap.add_argument("--image", help="单张图")
    ap.add_argument("--dir", help="整个目录")
    ap.add_argument("--draw", help="把结果画出来存到哪")
    ap.add_argument("--selftest", action="store_true", help="跑合成自检，不需要照片")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args(argv)

    if args.selftest or (not args.image and not args.dir):
        return selftest()

    paths = []
    if args.image:
        paths = [args.image]
    else:
        paths = sorted(os.path.join(args.dir, f) for f in os.listdir(args.dir)
                       if f.lower().endswith((".jpg", ".png", ".bmp")))
    total = 0
    for p in paths:
        img = cv2.imread(p)
        if img is None:
            print("读不到", p)
            continue
        quads = find_screen_quads(img, verbose=args.verbose)
        total += len(quads)
        print("%-40s 找到 %d 个候选" % (os.path.basename(p), len(quads)))
        for q, sc in quads:
            r, f, a = quad_metrics(q)
            print("    角点 %s  宽高比 %.2f  矩形度 %.2f  分 %.0f"
                  % (np.round(q, 1).tolist(), r, f, sc))
        if args.draw and quads:
            vis = img.copy()
            for k, (q, sc) in enumerate(quads):
                col = [(0, 255, 0), (0, 200, 255), (255, 120, 0)][k % 3]
                cv2.polylines(vis, [q.astype(np.int32)], True, col, 2)
                for j, pt in enumerate(q):
                    cv2.circle(vis, tuple(pt.astype(int)), 5, (0, 0, 255), -1)
                    cv2.putText(vis, str(j), tuple((pt + 8).astype(int)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.imencode(".jpg", vis)[1].tofile(args.draw)
            print("    画到", args.draw)
    print("\n共 %d 个候选" % total)
    return 0


if __name__ == "__main__":
    sys.exit(main())
