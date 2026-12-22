r"""06_pnp.py —— 灯条四角 → PnP → 装甲板位置/偏航 → TargetCmd。

物点（灯条四角，单位米）：
    小装甲（S 类）：132 × 54 mm   →  {(-0.066, 0.027), (-0.066, -0.027),
                                       ( 0.066,-0.027), ( 0.066, 0.027)}
    大装甲（其它）：230 × 58 mm   →  {(-0.115, 0.029), (-0.115,-0.029),
                                       ( 0.115,-0.029), ( 0.115, 0.027→0.029)}
    顺序：**左上 → 左下 → 右下 → 右上**（与模型输出顺序、types.py 冻结顺序一致）
    尺寸来自：① 2023 官方装甲板图纸（小 135 宽 / 大 292 宽）
              ② 上交视觉 PredictorKalman.cpp 的实测取值

标定内参来自参数总源 jetson\config\rm_config.yaml 的 intrinsics 段
（针孔模型，本机 RMS 0.5627 px）。

用法（在仓库根执行）：
    python pc\vision\06_pnp.py --synthetic                 # 合成数据自检（不需要真实装甲板）
    python pc\vision\06_pnp.py --image 图.jpg --vis         # 真图：检测 → PnP → 打印
    python pc\vision\06_pnp.py --camera --limit 100         # 相机实时跑
"""

import argparse
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))          # 仓库根（脚本在 pc/vision 下）
sys.path.insert(0, HERE)              # 找 vision_types.py（同目录）
sys.path.insert(0, os.path.join(ROOT, "pc", "camera"))

import vision_types as vt  # noqa: E402
import camera_capture as cc  # noqa: E402

CAM_PARAM = cc.RM_CONFIG_PATH      # 参数总源：jetson/config/rm_config.yaml

# 灯条矩形尺寸（米）。顺序：左上 → 左下 → 右下 → 右上。
#
# 【实测依据】(05_corner_check.py + 数据集几何统计, 800 张图 / 1512 个配对)
#   灯条跨距 / 板宽 : 中位 0.928, p90 0.988   （小装甲理论 132/135 = 0.978 ✓）
#   灯条长 / 板高   : 中位 0.526                （理论 54/130 = 0.415，透视偏差）
#   灯条矩形长宽比  : 正面样本中位 2.31          （理论 132/54 = 2.44 ✓）
#   → 该数据集里的装甲板**全部是小装甲**，且**所有类别几何一致**（S 类与非 S 类相同）
#   → 跨距取 132 mm，与上交视觉 PredictorKalman.cpp 的 small 取值完全一致
#
# 【待实测修正】板高/灯条长还没用真板量过（理论 54~60 mm）；
#   灯条长每差 6 mm，3 m 处距离误差约 10%。等真实装甲板到手，改这里即可。
ARMOR_BAR = {
    "bar": np.array([[-0.066, 0.027, 0.0],      # 132 × 54 mm（默认，实测结论）
                     [-0.066, -0.027, 0.0],
                     [0.066, -0.027, 0.0],
                     [0.066, 0.027, 0.0]], np.float64),
    "small": np.array([[-0.066, 0.027, 0.0],    # 上交视觉 small：132 × 54
                       [-0.066, -0.027, 0.0],
                       [0.066, -0.027, 0.0],
                       [0.066, 0.027, 0.0]], np.float64),
    "big": np.array([[-0.115, 0.029, 0.0],       # 上交视觉 big：230 × 58
                     [-0.115, -0.029, 0.0],
                     [0.115, -0.029, 0.0],
                     [0.115, 0.029, 0.0]], np.float64),
}
GEOM_DEFAULT = "bar"
GEOM = GEOM_DEFAULT          # 当前使用的物点规格（CLI --geom 可改）


def load_calib(path=CAM_PARAM):
    """从参数总源的 intrinsics 段读 K/D，图像尺寸从 camera 段读。

    intrinsics 段是扁平的（fx/fy/cx/cy + k1/k2/p1/p2/k3），这里拼回 3x3 的 K
    和 OpenCV 要的 5 个畸变系数。
    """
    ins = cc.rm_config_section("intrinsics", path=path)
    cam = cc.rm_config_section("camera", path=path)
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
    w = int(cam.get("width") or 0)
    h = int(cam.get("height") or 0)
    return K, D, w, h


def object_points(is_small=False, geom=None):
    """取物点。geom ∈ {bar, small, big}；默认 bar（实测结论：一套尺寸通吃）。"""
    return ARMOR_BAR[geom or GEOM]


def solve_pnp(pts_img, is_small, K, D):
    """solvePnP + solvePnPGeneric(IPPE)，两套解都算出来对比。

    返回：
        distance  相机到灯条矩形中心的距离 (m)
        bearing   板中心的**方位角** atan2(x, z)：枪该往哪转（度）
        plate_yaw 装甲板**自身转角** γ：板正不正对（度，0 = 正对相机）
        pitch     板中心的俯仰角（度）
    """
    import cv2
    obj = object_points()
    img = np.asarray(pts_img, np.float64).reshape(4, 2)

    out = {"ok": False, "distance": 0.0, "bearing": 0.0, "plate_yaw": 0.0,
           "pitch": 0.0, "pos": np.zeros(3), "generic": None}

    # --- 通用解：solvePnP（迭代/最小二乘）---
    try:
        ok, rvec, tvec = cv2.solvePnP(obj, img, K, D, flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok:
            return out
    except cv2.error:
        return out

    pos = np.asarray(tvec).reshape(3)
    dist = float(np.linalg.norm(pos))
    bearing = math.degrees(math.atan2(pos[0], pos[2]))       # 方位角
    pitch = math.degrees(math.atan2(pos[1], math.hypot(pos[0], pos[2])))
    R, _ = cv2.Rodrigues(rvec)
    plate_yaw = math.degrees(math.atan2(float(R[0, 2]), float(R[2, 2])))
    # 板正面法线（物体系 +z 指向板正面——实测确认：正对相机时原始角 ≈ 180°）
    n = R @ np.array([0.0, 0.0, 1.0])
    # 横向偏差：法线的方位角 与 视线方位角 的差（不含俯仰，0 = 正对）
    n_az = math.degrees(math.atan2(float(n[0]), float(n[2])))
    view_az = math.degrees(math.atan2(float(-pos[0]), float(-pos[2])))
    face = (n_az - view_az) % 360.0
    if face > 180.0:
        face -= 360.0

    out.update(ok=True, distance=dist, bearing=bearing, plate_yaw=plate_yaw,
               pitch=pitch, pos=pos, face_deg=face)

    # --- 重投影误差（RMS, px）---
    # 这是检验「物点长宽比」的关键指标：绝对尺寸错了可以被距离吸收，
    # 但长宽比错了就拟合不上（重投影误差会明显变大）。
    try:
        proj, _ = cv2.projectPoints(obj, rvec, tvec, K, D)
        err = proj.reshape(4, 2) - img
        out["rms_px"] = float(np.sqrt((err ** 2).sum(axis=1).mean()))
    except cv2.error:
        out["rms_px"] = float("nan")

    # --- IPPE：平面矩形专用，给出两个候选解 ---
    # 注意 solvePnPGeneric 的返回是 (retval, rvecs, tvecs, reprojectionError)
    try:
        res = list(cv2.solvePnPGeneric(obj, img, K, D, flags=cv2.SOLVEPNP_IPPE))
        if len(res) == 4 and isinstance(res[0], int):
            rvecs, tvecs = res[1], res[2]
        else:
            rvecs, tvecs = res[0], res[1]
        cands = []
        for tv in tvecs:
            p = np.asarray(tv).reshape(3)
            d = float(np.linalg.norm(p))
            b = math.degrees(math.atan2(p[0], p[2]))
            cands.append((d, b))
        if cands:
            best = min(cands, key=lambda c: abs(c[0] - dist) + abs(c[1] - bearing) * 0.1)
            out["generic"] = {"distance": best[0], "bearing": best[1],
                              "diff_dist_mm": (best[0] - dist) * 1000.0,
                              "diff_bearing_deg": best[1] - bearing,
                              "n_solutions": len(cands)}
    except cv2.error as e:
        out["generic"] = {"error": str(e).splitlines()[0]}
    return out


def synthetic_check(K, D, n=40):
    """自检：用我们的 K 把已知灯条矩形投影出去，再解回来，看误差。

    构造：板中心在距离 d、方位角 β 处，板自身绕 y 轴转 γ。
    期望：解出的 距离=d、方位角=β、板转角=γ。
    这是**没有真实装甲板时唯一能验证整条链路**的办法。
    """
    import cv2
    print("\n===== 合成数据自检（K 来自本机标定）=====")
    print("  K = fx %.1f fy %.1f cx %.1f cy %.1f" % (K[0, 0], K[1, 1], K[0, 2], K[1, 2]))
    rows = []
    stress = []
    for is_small in (False,):
        obj = object_points()
        for dist in (1.0, 2.0, 3.0, 4.0, 5.0):
            for beta in (-40, -20, 0, 20, 40):
                for delta in (-20, -10, 0, 10, 20):
                    # ★ 实战工况：板大致正对相机。
                    #   物体系 +z 指向板正面 → 正对时转角 = β + 180
                    for pitch in (-10, 0, 10):
                        gamma = beta + 180.0 + delta
                        R, t = _pose(dist, beta, gamma, pitch)
                        proj, _ = cv2.projectPoints(obj, R, t, K, D)
                        res = solve_pnp(proj.reshape(4, 2), is_small, K, D)
                        if not res["ok"]:
                            rows.append(None)
                            continue
                        rows.append((dist, beta, gamma, res["distance"], res["bearing"],
                                     res["plate_yaw"], res["face_deg"], abs(delta)))
                # 压力工况：板完全侧对（与视线夹 40°），平面 PnP 天然退化
                R, t = _pose(dist, beta, 180.0, 0)
                proj, _ = cv2.projectPoints(obj, R, t, K, D)
                res = solve_pnp(proj.reshape(4, 2), is_small, K, D)
                if res["ok"]:
                    stress.append(abs(res["distance"] - dist) / dist * 100)
    ok_rows = [r for r in rows if r]
    def adiff(a, b):
        """角度差，wrap 到 (-180, 180]。"""
        d = (a - b) % 360.0
        return d - 360.0 if d > 180.0 else d
    err_d = np.array([abs(r[3] - r[0]) / r[0] * 100 for r in ok_rows])
    err_b = np.array([abs(r[4] - r[1]) for r in ok_rows])
    err_g = np.array([abs(adiff(r[5], r[2])) for r in ok_rows])
    err_f = np.array([abs(adiff(r[6], r[7])) for r in ok_rows])
    print("  样本 %d 个（解出 %d 个）" % (len(rows), len(ok_rows)))
    print("  【实战工况：板大致正对相机】")
    print("    距离误差   : 中位 %.4f%%  最差 %.4f%%" % (np.median(err_d), err_d.max()))
    print("    方位角误差 : 中位 %.4f°  最差 %.4f°" % (np.median(err_b), err_b.max()))
    print("    板转角误差 : 中位 %.4f°  最差 %.4f°" % (np.median(err_g), err_g.max()))
    print("    正对度误差 : 中位 %.4f°  最差 %.4f°  （板偏离视线的角度）"
          % (np.median(err_f), err_f.max()))
    if stress:
        s = np.array(stress)
        print("  【压力工况：板侧对 40°（平面 PnP 退化区）】")
        print("    距离误差   : 中位 %.2f%%  最差 %.2f%%  （>10%% 占 %.0f%%）"
              % (np.median(s), s.max(), (s > 10).mean() * 100))
    bad = [r for r in ok_rows if abs(r[3] - r[0]) / r[0] > 0.02]
    if bad:
        print("  [note] %d/%d 个实战样本距离误差 > 2%%（多为 1 m + 40° 偏角的极端组合）："
              % (len(bad), len(ok_rows)))
        for r in bad[:3]:
            print("        距离%.1fm 方位%+.0f° 转角%+.0f° -> 解出 %.3fm 方位%+.2f° 转角%+.2f°"
                  % (r[0], r[1], r[2], r[3], r[4], r[5]))
    # 判据：中位 < 1% 且 p90 < 3% 即为通过（单点极端工况不作为失败）
    passed = (np.median(err_d) < 1.0) and (np.percentile(err_d, 90) < 3.0)
    print("  [%s] 距离误差中位 %.4f%% / p90 %.3f%%（判据：中位<1%% 且 p90<3%%）"
          % ("通过" if passed else "未通过", np.median(err_d), np.percentile(err_d, 90)))
    return passed


def _pose(dist, beta, gamma, pitch):
    """构造位姿：板中心在距离 dist、方位角 beta 处，板自身转角 gamma。"""
    R = (np.array([[math.cos(math.radians(gamma)), 0, math.sin(math.radians(gamma))],
                   [0, 1, 0],
                   [-math.sin(math.radians(gamma)), 0, math.cos(math.radians(gamma))]])
         @ np.array([[1, 0, 0],
                     [0, math.cos(math.radians(pitch)), -math.sin(math.radians(pitch))],
                     [0, math.sin(math.radians(pitch)), math.cos(math.radians(pitch))]]))
    b = math.radians(beta)
    t = np.array([[dist * math.sin(b)], [0.0], [dist * math.cos(b)]])
    return R, t


def find_pattern_quad(img):
    """在打印的灯条纸样上找出 4 个角点。

    纸样：两条黑色竖条（22 × 54 mm），外缘跨距 132 mm。
    做法：暗部阈值 → 找候选矩形（长宽比 ~2.4）→ 取左右两条 → 取并集外框四角。
    顺序：左上 → 左下 → 右下 → 右上（与物点、与模型输出一致）。
    """
    import cv2
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    H, W = gray.shape
    thr = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                cv2.THRESH_BINARY_INV, 51, 15)
    # ★ 只能用开运算（去毛刺），不能用闭运算：闭运算会把黑条胀大几像素，
    #   跨距被高估 → 距离系统性偏近（实测 2.5% 误差就是这么来的）
    thr = cv2.morphologyEx(thr, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    cnts, _ = cv2.findContours(thr, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cand = []
    for c in cnts:
        a = cv2.contourArea(c)
        if a < 0.00008 * W * H:
            continue
        x, y, bw, bh = cv2.boundingRect(c)
        if bw < 5 or bh < 5:
            continue
        ar = bh / float(bw)
        fill = a / float(bw * bh)
        if 1.6 < ar < 4.0 and fill > 0.7:      # 22×54 的条 → 长宽比 ≈ 2.45
            cand.append((x, y, bw, bh, a))
    if len(cand) < 2:
        return None
    cand.sort(key=lambda b: b[0])              # 按 x 排
    # 取一对：纵向重叠、横向分开、面积最大
    best = None
    for i in range(len(cand)):
        for j in range(i + 1, len(cand)):
            a, b = cand[i], cand[j]
            ay0, ay1 = a[1], a[1] + a[3]
            by0, by1 = b[1], b[1] + b[3]
            ov = max(0, min(ay1, by1) - max(ay0, by0))
            if ov < 0.5 * min(a[3], b[3]):
                continue
            if b[0] <= a[0] + a[2]:            # 必须分开
                continue
            score = a[4] + b[4] + ov * 3
            if best is None or score > best[0]:
                best = (score, a, b)
    if best is None:
        return None
    _, left, right = best

    # ★ 用两条黑条的**真实外角** + 亚像素细化，不要用并集 AABB。
    #   AABB 是整数像素，2 m 处 132 mm 只有 166 px，1 px 就是 0.6% 距离误差。
    def bar_corners(box):
        x, y, bw, bh = box[:4]
        sub = gray[max(0, y - 2):y + bh + 2, max(0, x - 2):x + bw + 2]
        if sub.size == 0:
            return None
        m = (sub < 128).astype(np.uint8) * 255
        cc_, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cc_:
            return None
        c = max(cc_, key=cv2.contourArea)
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.03 * peri, True)
        if len(approx) != 4:
            return None
        pts = approx.reshape(-1, 2).astype(np.float32)
        pts += np.array([max(0, x - 2), max(0, y - 2)], np.float32)
        try:
            cv2.cornerSubPix(gray, pts.reshape(-1, 1, 2), (5, 5), (-1, -1),
                             (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01))
        except cv2.error:
            pass
        return pts.reshape(-1, 2)

    lc = bar_corners(left)
    rc = bar_corners(right)
    if lc is None or rc is None:
        # 退化：退回 AABB
        x0 = float(left[0]); y0 = float(min(left[1], right[1]))
        x1 = float(right[0] + right[2]); y1 = float(max(left[1] + left[3], right[1] + right[3]))
        quad = np.array([[x0, y0], [x0, y1], [x1, y1], [x1, y0]], np.float32)
        return quad, (x1 - x0), (y1 - y0)

    # 左条：x 最小、y 最小 → 左上；x 最小、y 最大 → 左下
    # 右条：x 最大、y 最小 → 右上；x 最大、y 最大 → 右下
    lt = lc[np.argmin(lc[:, 0] * 2 + lc[:, 1])]     # 左上
    lb = lc[np.argmin(lc[:, 0] * 2 - lc[:, 1])]     # 左下
    rt = rc[np.argmax(rc[:, 0] * 2 - rc[:, 1])]     # 右上
    rb = rc[np.argmax(rc[:, 0] * 2 + rc[:, 1])]     # 右下
    quad = np.array([lt, lb, rb, rt], np.float32)   # 左上→左下→右下→右上
    wpx = float(np.linalg.norm(rt - lt))
    hpx = float(np.linalg.norm(lb - lt))
    return quad, wpx, hpx


def measure_pattern_on_board(img, K, D, cols, rows, square_mm, square_y_mm):
    """用棋盘格当尺子，量出纸样在物理平面上的真实尺寸（不需要卷尺）。

    原理：
      ① 棋盘格 49 个角点 ↔ 已知 3D 格点(mm) → solvePnP 得板面位姿 (R, t)
         板面在相机系里就是一个平面：n·X = d，n = R·[0,0,1]，d = n·t
      ② 纸样 4 个角点的像素坐标 → 去畸变 → 归一化射线 → 与该平面求交
         得到角点在**板面坐标系**里的真实 3D 位置（毫米）
      ③ 量这 4 点的 3D 间距 = 纸样在物理平面上的真实跨距/高度
         → 直接和 132 × 54 mm 比，比值就是物点该乘的修正系数

    这样「光心在哪」这个未知量完全不参与——棋盘格和纸样在同一张图上、
    同一个平面里，尺子就是棋盘格本身。
    """
    import cv2
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # ① 找棋盘格
    found, corners = cv2.findChessboardCornersSB(
        gray, (cols, rows), flags=cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY)
    if not found:
        return {"ok": False, "why": "没找到棋盘格（7×7 内角点要完整入镜）"}
    corners = np.asarray(corners, np.float64).reshape(-1, 2)

    obj = np.zeros((cols * rows, 3), np.float64)
    obj[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2)
    obj[:, 0] *= square_mm
    obj[:, 1] *= square_y_mm
    ok, rvec, tvec = cv2.solvePnP(obj, corners, K, D, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        return {"ok": False, "why": "棋盘格 PnP 失败"}
    R, _ = cv2.Rodrigues(rvec)
    t = np.asarray(tvec).reshape(3)
    n = R @ np.array([0.0, 0.0, 1.0])       # 板面法线（相机系）
    d = float(n @ t)                        # 平面 n·X = d

    # ② 纸样 4 角 → 反投影到板面
    got = find_pattern_quad(img)
    if got is None:
        return {"ok": False, "why": "没找到纸样（两条黑条要完整入镜）"}
    quad = got[0]

    und = cv2.undistortPoints(quad.reshape(-1, 1, 2), K, D).reshape(-1, 2)
    rays = np.concatenate([und, np.ones((len(und), 1))], axis=1)   # 归一化方向
    pts3d = []
    for r in rays:
        denom = float(n @ r)
        if abs(denom) < 1e-9:
            return {"ok": False, "why": "射线与板面平行"}
        lam = d / denom
        pts3d.append(lam * r)
    pts3d = np.array(pts3d)

    # ③ 量真实尺寸（顺序：左上 左下 右下 右上）
    span = float(np.linalg.norm(pts3d[3] - pts3d[0]))   # 左上→右上 = 跨距
    height = float(np.linalg.norm(pts3d[1] - pts3d[0]))  # 左上→左下 = 高度
    # 板面原点（棋盘格左上角）到纸样的距离，用于提示是否贴偏
    origin = t
    center = pts3d.mean(axis=0)
    return {"ok": True, "span_mm": span, "height_mm": height,
            "board_dist_mm": float(np.linalg.norm(t)),
            "pattern_dist_mm": float(np.linalg.norm(center)),
            "corner_rms": float(np.sqrt(((np.asarray(
                cv2.projectPoints(obj, rvec, tvec, K, D)[0]).reshape(-1, 2) - corners) ** 2)
                .sum(axis=1).mean())),
            "quad": quad}


def main():
    ap = argparse.ArgumentParser(description="灯条四角 PnP 解算")
    ap.add_argument("--synthetic", action="store_true", help="只做合成数据自检")
    ap.add_argument("--pattern", action="store_true",
                    help="纸样模式：直接找打印纸样的两条黑条→4 角→PnP（不跑 YOLO）")
    ap.add_argument("--pattern-pair", nargs=2, metavar=("A", "B"), default=None,
                    help="差分法：两个位置的纸样照片，只量位移（不需要绝对距离）")
    ap.add_argument("--pattern-board", nargs="+", default=None, metavar="IMG",
                    help="纸样与棋盘格同框：用棋盘格当尺子直接量纸样真实尺寸（不用卷尺）")
    ap.add_argument("--ruler-measured", type=float, default=0.0,
                    help="打印件上 100 mm 校验尺的实测长度(mm)。给了就能剔除打印缩放的影响")
    ap.add_argument("--delta", type=float, default=0.0,
                    help="差分法用：两位置的实测位移(m)，给方向见输出提示")
    ap.add_argument("--dist", type=float, default=0.0,
                    help="纸样模式用：光心到纸面的距离(m)。⚠ 量镜头前表面会有偏差，优先用 --pattern-pair")
    ap.add_argument("--image", default="", help="单图：检测 + PnP")
    ap.add_argument("--images", default="", help="图片目录")
    ap.add_argument("--camera", action="store_true", help="实时跑相机")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--weights", default=os.path.join(ROOT, "pc", "models", "best.pt"))
    ap.add_argument("--conf", type=float, default=0.3)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="0")
    ap.add_argument("--vis", action="store_true")
    ap.add_argument("--geom", default="bar", choices=["bar", "small", "big"], help="物点规格")
    ap.add_argument("--out-dir", default=os.path.join(ROOT, "pc", "out", "pnp"))
    args = ap.parse_args()

    global GEOM
    GEOM = args.geom
    K, D, W, H = load_calib()
    print("[ok] 物点规格：%s" % GEOM)
    print("[ok] 标定：%dx%d  fx=%.1f fy=%.1f cx=%.1f cy=%.1f"
          % (W, H, K[0, 0], K[1, 1], K[0, 2], K[1, 2]))

    if args.synthetic:
        return 0 if synthetic_check(K, D) else 1

    # ---------- 纸样 + 棋盘格同框：用棋盘格当尺子 ----------
    if args.pattern_board:
        cb = cc.chessboard_defaults()
        cols, rows, sq, sqy = cb[0], cb[1], cb[2], cb[3]
        print("[board] 棋盘格 %d×%d 内角点，格边 %.3f × %.3f mm（当尺子用）"
              % (cols, rows, sq, sqy))
        spans, heights, rms = [], [], []
        for p in args.pattern_board:
            img = cc.imread(p)
            if img is None:
                print("  [skip] 读不到 %s" % p)
                continue
            r = measure_pattern_on_board(img, K, D, cols, rows, sq, sqy)
            if not r["ok"]:
                print("  %-26s %s" % (os.path.basename(p), r["why"]))
                continue
            print("  %-26s 跨距 %7.2f mm  高度 %7.2f mm  棋盘格RMS %.3f px  板面距 %.0f mm"
                  % (os.path.basename(p), r["span_mm"], r["height_mm"],
                     r["corner_rms"], r["board_dist_mm"]))
            spans.append(r["span_mm"])
            heights.append(r["height_mm"])
            rms.append(r["corner_rms"])
        if not spans:
            return 1
        sm = float(np.median(spans))
        hm = float(np.median(heights))
        print("\n  样本数 %d（取中位）" % len(spans))
        print("\n【结论】")

        # 打印机缩放用实测校验尺剔除：纸样设计 132×54，若打印缩了 k 倍，纸上就是 132k×54k。
        # 相机量出来的值应该等于 132k —— 这一步只验相机+棋盘格+PnP 的尺度，和打印缩没缩无关。
        k = 1.0
        if args.ruler_measured > 0:
            k = args.ruler_measured / 100.0
            print("  打印缩放：校验尺实测 %.1f mm / 设计 100.0 mm → 缩放 k = %.4f（%.1f%%）"
                  % (args.ruler_measured, k, k * 100))
            print("  纸上纸样真实尺寸应为 132 × %.4f = %.2f mm，54 × %.4f = %.2f mm"
                  % (k, 132.0 * k, k, 54.0 * k))
        exp_s = 132.0 * k
        exp_h = 54.0 * k
        es = (sm - exp_s) / exp_s * 100.0
        eh = (hm - exp_h) / exp_h * 100.0
        print("  相机量得：跨距 %.2f mm（偏差 %+.2f%%）  高度 %.2f mm（偏差 %+.2f%%）"
              % (sm, es, hm, eh))
        if abs(es) < 1.0 and abs(eh) < 2.0:
            print("\n  → 相机 + 棋盘格 + PnP 的尺度一致，**物点 132 × 54 mm 成立**")
            if args.ruler_measured > 0 and abs(k - 1.0) > 0.01:
                print("    （这张纸打印时被缩了 %.1f%%，但不影响结论——比值里已经剔除）" % ((1 - k) * 100))
                print("    想要 1:1 的纸样：python pc\\vision\\tools\\make_light_bar_pattern.py --ruler-measured %.0f"
                      % args.ruler_measured)
        else:
            print("\n  → 偏差超出预期，逐项排查：")
            print("    ① 纸样和棋盘格是否在**同一平面**（贴同一块硬板，别一前一后）")
            print("    ② 校验尺实测值是否量准（这一项最要紧）")
            print("    ③ 相机标定是否在这台相机上用同一分辨率做的")
            print("    ④ 镜头有没有动过对焦/变焦")
        return 0

    # ---------- 纸样模式：不跑 YOLO，直接找打印纸样 ----------
    if args.pattern or args.pattern_pair:
        import cv2

        def pattern_solve(img, tag, verbose=True):
            """返回 (ok, distance, quad, wpx)。"""
            got = find_pattern_quad(img)
            if got is None:
                if verbose:
                    print("  %-16s 没找到纸样（两条黑条要完整入镜、背景别太暗）" % tag)
                return False, float("nan"), None, 0.0
            quad, wpx, hpx = got
            res = solve_pnp(quad, False, K, D)
            if not res["ok"]:
                if verbose:
                    print("  %-16s PnP 失败" % tag)
                return False, float("nan"), quad, wpx
            if verbose:
                print("  %-16s 像素尺寸 %.0f × %.0f px  解出距离 %.3f m  方位 %+.2f°  重投影 %.2f px"
                      % (tag, wpx, hpx, res["distance"], res["bearing"], res.get("rms_px", 0)))
            if verbose and args.vis:
                v = img.copy()
                for i, (x, y) in enumerate(quad):
                    cv2.circle(v, (int(x), int(y)), 8, (0, 0, 255), -1)
                    cv2.putText(v, str(i + 1), (int(x) + 10, int(y) - 8),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                cv2.polylines(v, [quad.astype(np.int32)], True, (0, 0, 255), 2)
                os.makedirs(args.out_dir, exist_ok=True)
                cc.imwrite(os.path.join(args.out_dir, tag), v)
            return True, res["distance"], quad, wpx

        def pattern_one(img, tag):
            ok, dist, quad, wpx = pattern_solve(img, tag)
            if not ok:
                return False
            if args.dist > 0:
                err = (dist - args.dist) * 1000.0
                rel = abs(err) / args.dist * 100.0
                print("      参考 %.3f m → 误差 %+.0f mm（%.2f%%）" % (args.dist, err, rel))
                scale = dist / args.dist
                print("      若这是系统偏差：物点尺度应 × %.4f → 跨距 %.1f mm、高 %.1f mm"
                      % (scale, 132.0 * scale, 54.0 * scale))
                print("      ⚠ 只有「与光心的距离」才准；量的是镜头前表面就直接看下面的差分法")
            return True

        # ---- 差分法：两个位置，只量位移，不需要绝对距离 ----
        if args.pattern_pair:
            a_path, b_path = args.pattern_pair
            ia, ib = cc.imread(a_path), cc.imread(b_path)
            if ia is None or ib is None:
                print("[error] 读不到图：%s / %s" % (a_path, b_path))
                return 1
            print("[pair] 差分法：两个位置解出的距离之差，应等于两位置的实测位移")
            oka, za, _, _ = pattern_solve(ia, os.path.basename(a_path))
            okb, zb, _, _ = pattern_solve(ib, os.path.basename(b_path))
            if not (oka and okb):
                print("[error] 有一张没解出来")
                return 1
            dz = za - zb
            print("\n  A 位置 %.4f m   B 位置 %.4f m   差 %+.4f m（%s 更远）"
                  % (za, zb, dz, "B" if dz < 0 else "A"))
            if args.delta > 0:
                adz = abs(dz)
                ratio = args.delta / adz if adz > 1e-6 else float("nan")
                err = (adz - args.delta) * 1000.0
                print("  实测位移 %.4f m，解出 |位移| %.4f m → 差 %+.1f mm"
                      % (args.delta, adz, err))
                print("  尺度比 = 实测位移 / 解出位移 = %.4f" % ratio)
                print("\n  【结论】")
                if abs(ratio - 1.0) < 0.005:
                    print("    尺度比 %.4f（偏差 %+.2f%%）→ **物点 132 × 54 mm 正确**，可以直接用"
                          % (ratio, (ratio - 1) * 100))
                else:
                    print("    尺度比 %.4f（偏差 %+.1f%%）→ 解出的距离偏%s，物点尺寸应修正为："
                          % (ratio, (ratio - 1) * 100, "近" if ratio > 1 else "远"))
                    print("      跨距 132 × %.4f = %.1f mm" % (ratio, 132.0 * ratio))
                    print("      高度  54 × %.4f = %.1f mm" % (ratio, 54.0 * ratio))
                    print("    先确认：同一台相机、同一次标定、镜头没动过焦距")
                print("    （差分法把「光心到镜头前表面」这个未知长度消掉了，只比较位移）")
            else:
                print("  提示：加 --delta <实测位移(m)> 才能给出尺度结论")
            return 0

        if args.image:
            img = cc.imread(args.image)
            if img is None:
                print("[error] 读不到图：%s" % args.image)
                return 1
            return 0 if pattern_one(img, os.path.basename(args.image)) else 1
        if args.camera:
            backend = cc.build_backend("auto", 0)
            backend.open(0)
            print("[cam] 纸样模式：把纸样贴正对着相机，按 4 个角点解距离")
            idx, ok_n = 0, 0
            while True:
                img, _ = backend.read()
                if img is None:
                    time.sleep(0.005)
                    continue
                idx += 1
                if idx % 5 == 0:
                    ok_n += 1 if pattern_one(img, "cam_%05d" % idx) else 0
                if args.limit and idx >= args.limit:
                    break
            backend.close()
            print("\n  共试 %d 帧，成功解出 %d 帧" % (max(1, idx // 5), ok_n))
            return 0
        print("[error] --pattern 需要配 --image 或 --camera")
        return 1

    if not (args.image or args.images or args.camera):
        ap.print_help()
        return 1

    from ultralytics import YOLO
    model = YOLO(args.weights)

    def handle(img, tag, save=False, quiet=False):
        import cv2
        r = model.predict(source=img, conf=args.conf, imgsz=args.imgsz,
                          verbose=False, device=args.device)[0]
        dets = vt.detections_from_result(r)
        view = img.copy()
        for d in dets:
            res = solve_pnp(d.pts, d.is_small, K, D)
            name = vt.CLASS_NAMES[d.class_id]
            if res["ok"]:
                g = res["generic"]
                extra = ""
                if g and "diff_dist_mm" in g:
                    extra = " | IPPE 差 %.2fmm / %.2f°" % (g["diff_dist_mm"], g["diff_bearing_deg"])
                if not quiet:
                    print("  %-16s %-3s conf %.2f  距离 %.3f m  方位 %+.2f°  板转角 %+.2f°  重投影 %.2f px%s"
                          % (tag, name, d.conf, res["distance"], res["bearing"],
                             res["plate_yaw"], res.get("rms_px", 0), extra))
                if save:
                    cv2.circle(view, (int(d.pts[:, 0].mean()), int(d.pts[:, 1].mean())),
                               10, (0, 0, 255), 2)
                    cv2.putText(view, "%.2fm %+.1fdeg" % (res["distance"], res["bearing"]),
                                (int(d.pts[:, 0].mean()) + 12, int(d.pts[:, 1].mean())),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            else:
                if not quiet:
                    print("  %-22s %-3s conf %.2f  PnP 失败" % (tag, name, d.conf))
            if save:
                for i, (x, y) in enumerate(d.pts):
                    cv2.circle(view, (int(x), int(y)), 6, (0, 255, 255), -1)
                    cv2.putText(view, str(i + 1), (int(x) + 9, int(y) - 8),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        if save:
            os.makedirs(args.out_dir, exist_ok=True)
            cc.imwrite(os.path.join(args.out_dir, tag), view)
        return dets

    if args.image:
        img = cc.imread(args.image)
        if img is None:
            print("[error] 读不到图：%s" % args.image)
            return 1
        handle(img, os.path.basename(args.image), args.vis)

    elif args.images:
        import glob
        files = sorted(glob.glob(os.path.join(args.images, "**", "*.jpg"), recursive=True))
        if args.limit:
            files = files[:args.limit]
        print("[img] %d 张" % len(files))
        for f in files:
            img = cc.imread(f)
            if img is None:
                continue
            handle(img, os.path.basename(f), args.vis)

    elif args.camera:
        backend = cc.build_backend("auto", 0)
        backend.open(0)
        idx = 0
        n_det = 0
        t0 = time.perf_counter()
        print("[cam] 实时链路：相机 → YOLO → 角点 → PnP")
        while True:
            img, _ = backend.read()
            if img is None:
                time.sleep(0.005)
                continue
            dets = handle(img, "cam_%05d.png" % idx, args.vis and idx % 30 == 0, quiet=True)
            n_det += len(dets)
            idx += 1
            if idx % 60 == 0:
                el = time.perf_counter() - t0
                print("  帧 %4d  累计 %.1f fps  本帧检出 %d" % (idx, idx / el, len(dets)))
            if args.limit and idx >= args.limit:
                break
        el = time.perf_counter() - t0
        backend.close()
        print("\n===== 实时链路统计 =====")
        print("  帧数 %d   总耗时 %.1f s   整链帧率 %.1f fps (%.1f ms/帧)"
              % (idx, el, idx / el, el / idx * 1000))
        print("  检出 %d 个目标" % n_det)
    return 0


if __name__ == "__main__":
    sys.exit(main())
