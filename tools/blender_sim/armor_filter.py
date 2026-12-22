# -*- coding: utf-8 -*-
"""尺寸过滤器的 **Python 镜像** —— 和 jetson/include/armor_filter.hpp 一一对应。

为什么要有一份 Python 的：
  ① 仿真台（tools/blender_sim）里要能直接用这套判据，才能量化"滤掉多少误检、
     误伤多少真检"；那份 C++ 在板上跑，这两份必须永远一致。
  ② 判据的容差是从训练集标签实测出来的（见下方"实测"注释），
     改容差时要能立刻在 PC 上重跑统计，不用每次都传到板子上。

判据（关键点顺序：左上 → 左下 → 右下 → 右上）：
  ① 四点必须构成凸四边形（自交 = 角点顺序错）
  ② 灯条在图上至少 min_strip_px 像素
  ③ 两条灯条（竖边）长度之差 ≤ tol
  ④ 两条灯条（竖边）夹角 ≤ tol
  ⑤ 板横向长度 / 灯条长度 在允许区间内

实测（训练集 XJTLU_2023_Detection_ALL 全部 13499 个标注框）：
  ③ |L左-L右|/max : P50=0.059  P95=0.233  P99=0.343  P99.9=0.530
  ④ 夹角          : P50=2.2°   P95=11.5°  P99=20.2°   P99.9=38.2°
  ⑤ 横向/灯条长   : P0.1=0.19  P50=2.212  P95=4.244  P99=5.136  P99.9=7.24
所以容差取 ③0.40 / ④30° / ⑤[0.05,12] —— 能放过 99% 以上的真检。
"""
import math

import numpy as np

# 和 rm_config.yaml 的 armor_filter 段保持一致
DEFAULT = {
    "enabled": True,
    "strip_len_diff_tol": 0.40,
    "strip_parallel_tol_deg": 30.0,
    "ratio_min": 0.05,
    "ratio_max": 12.0,
    "min_strip_px": 4.0,
    "min_depth_m": 0.30,
    "max_depth_m": 12.0,
    "require_front_facing": True,
    "branch_depth_ratio": 3.0,
    "max_reproj_px": 8.0,
}

REJECT_NAME = {
    "not_convex": "四点不构成凸四边形（角点顺序错或自交）",
    "too_small": "灯条太短（像素不足）",
    "len_diff": "两条灯条长度差太多",
    "not_parallel": "两条灯条不平行",
    "ratio": "灯条长宽比超出允许范围",
}


def load_config(path=None):
    """从 rm_config.yaml 的 armor_filter 段读容差；读不到就用默认值。"""
    cfg = dict(DEFAULT)
    if not path:
        return cfg
    try:
        import yaml
        with open(path, encoding="utf-8") as fh:
            doc = yaml.safe_load(fh) or {}
        sec = doc.get("armor_filter") or {}
        for k in cfg:
            if k in sec:
                cfg[k] = sec[k]
    except Exception:
        pass
    return cfg


def quad_metrics(pts):
    """pts: 4 个 (x, y)，顺序 左上→左下→右下→右上。返回度量字典。"""
    p = np.asarray(pts, np.float64).reshape(4, 2)
    p0, p1, p2, p3 = p
    v1 = p1 - p0                     # 左灯条：上→下
    v2 = p2 - p3                     # 右灯条：上→下
    hl = float(np.linalg.norm(v1))
    hr = float(np.linalg.norm(v2))
    hmax = max(hl, hr)
    havg = 0.5 * (hl + hr)
    len_diff = abs(hl - hr) / hmax if hmax > 1e-6 else 1.0
    c_l = (p0 + p1) / 2.0
    c_r = (p3 + p2) / 2.0
    sep = float(np.linalg.norm(c_r - c_l))
    ratio = sep / havg if havg > 1e-6 else 0.0
    if hl > 1e-6 and hr > 1e-6:
        c = float(np.dot(v1, v2) / (hl * hr))
        c = max(-1.0, min(1.0, c))
        parallel = math.degrees(math.acos(c))
    else:
        parallel = 180.0
    # 凸性：四条边叉积同号
    e = [v1, p2 - p1, p3 - p2, p0 - p3]
    signs = []
    for i in range(4):
        a, b = e[i], e[(i + 1) % 4]
        cr = a[0] * b[1] - a[1] * b[0]
        signs.append(0 if abs(cr) < 1e-9 else (1 if cr > 0 else -1))
    convex = signs[0] != 0 and len(set(signs)) == 1
    return {
        "hl": hl, "hr": hr, "sep": sep, "ratio": ratio,
        "len_diff": len_diff, "parallel_deg": parallel, "convex": convex,
        "min_strip": min(hl, hr),
    }


def check_quad(pts, cfg=None):
    """返回 (通过?, 理由)。pts: 4 个 (x,y)，顺序 左上→左下→右下→右上。"""
    cfg = cfg or DEFAULT
    if not cfg.get("enabled", True):
        return True, "ok"
    m = quad_metrics(pts)
    if not m["convex"]:
        return False, "not_convex"
    if m["min_strip"] < cfg["min_strip_px"]:
        return False, "too_small"
    if m["len_diff"] > cfg["strip_len_diff_tol"]:
        return False, "len_diff"
    if m["parallel_deg"] > cfg["strip_parallel_tol_deg"]:
        return False, "not_parallel"
    if m["ratio"] < cfg["ratio_min"] or m["ratio"] > cfg["ratio_max"]:
        return False, "ratio"
    return True, "ok"


def check_pose(depth_m, face_dot, reproj_px=0.0, branch_ratio=1.0, cfg=None):
    """位姿级判据：深度范围 / 正面朝向 / 重投影 / PnP 两支一致性。"""
    cfg = cfg or DEFAULT
    if not cfg.get("enabled", True):
        return True, "ok"
    if depth_m < cfg["min_depth_m"] or depth_m > cfg["max_depth_m"]:
        return False, "距离超出范围"
    if cfg.get("require_front_facing", True) and face_dot <= 0.0:
        return False, "解出了背面（法线背对相机）"
    if reproj_px > cfg["max_reproj_px"]:
        return False, "重投影误差过大"
    if branch_ratio > cfg["branch_depth_ratio"]:
        return False, "关键点退化（PnP 两支深度差过大）"
    return True, "ok"
