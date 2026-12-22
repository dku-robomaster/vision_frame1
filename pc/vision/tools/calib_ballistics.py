#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
calib_ballistics.py —— P6 收尾：打靶数据反解弹道参数（k1 / v0）

为什么需要它：
    k1 = ρ·Cd·A / 2m 只是理论量级（1e-4 ~ 1e-3 /m），实弹差异很大；
    v0 也要按同一批弹丸、同一电压实测。这两个数不填，弹道解算就只是
    "算得自洽"，不是"打得准"。

两种记录方式：
    模式 A（推荐，信息量最大）
        固定枪口高度，在若干已知水平距离 d 处，让枪口以已知俯仰角 θ 击发，
        记录弹着点相对枪口的高度 h。
        每条记录：dist_m, pitch_deg, impact_h_m
        → 残差 = simulate(d, θ) 的落点高度 − 实测落点高度

    模式 B（只有落点距离时）
        枪口固定俯仰角 θ，测出弹着点的水平距离 R。
        每条记录：dist_m(=实测水平射程), pitch_deg, impact_h_m(可填 0)
        → 残差 = simulate_to_ground(θ) 的射程 − 实测射程

用法：
    python pc/vision/tools/calib_ballistics.py --selftest
    python pc/vision/tools/calib_ballistics.py --records shots.csv --v0 15.0
    python pc/vision/tools/calib_ballistics.py --records shots.csv --v0 15.0 --solve-v0
    python pc/vision/tools/calib_ballistics.py --records shots.csv --v0 15.0 --write

CSV 第一行是表头：dist_m,pitch_deg,impact_h_m

--write 写回参数总源 jetson/config/rm_config.yaml 的 ballistics 段（v0 / k1），
按行替换，注释和别的段原样保留。
"""
import argparse
import csv
import json
import math
import os
import sys

import numpy as np
from scipy.optimize import least_squares, minimize_scalar

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, os.path.join(ROOT, "pc", "camera"))

import camera_capture as cc          # noqa: E402  复用参数总源的读写

G = 9.81
DT = 1e-4


# ---------------------------------------------------------------- 弹道模型
def simulate(dist_m, pitch_deg, v0, k1, mode="A"):
    """返回落点高度（模式 A）或射程（模式 B）。"""
    th = math.radians(pitch_deg)
    x = y = 0.0
    vx = v0 * math.cos(th)
    vy = v0 * math.sin(th)
    for _ in range(60000):                      # 最多 6 秒
        sp = math.hypot(vx, vy)
        ax = -k1 * sp * vx
        ay = -k1 * sp * vy - G
        # RK4
        k1x = vx
        k1y = vy
        k2x = vx + 0.5 * DT * ax
        k2y = vy + 0.5 * DT * ay
        sp2 = math.hypot(k2x, k2y)
        ax2, ay2 = -k1 * sp2 * k2x, -k1 * sp2 * k2y - G
        k3x = vx + 0.5 * DT * ax2
        k3y = vy + 0.5 * DT * ay2
        sp3 = math.hypot(k3x, k3y)
        ax3, ay3 = -k1 * sp3 * k3x, -k1 * sp3 * k3y - G
        k4x = vx + DT * ax3
        k4y = vy + DT * ay3
        sp4 = math.hypot(k4x, k4y)
        ax4, ay4 = -k1 * sp4 * k4x, -k1 * sp4 * k4y - G
        x += DT / 6.0 * (k1x + 2 * k2x + 2 * k3x + k4x)
        y += DT / 6.0 * (k1y + 2 * k2y + 2 * k3y + k4y)
        vx += DT / 6.0 * (ax + 2 * ax2 + 2 * ax3 + ax4)
        vy += DT / 6.0 * (ay + 2 * ay2 + 2 * ay3 + ay4)
        if mode == "A":
            if x >= dist_m:
                return y
        else:
            if y <= 0.0 and x > 0.05:
                return x
    return float("nan")


def impact_height(dist_m, pitch_deg, v0, k1):
    return simulate(dist_m, pitch_deg, v0, k1, mode="A")


def ground_range(pitch_deg, v0, k1):
    return simulate(1.0, pitch_deg, v0, k1, mode="B")


# ---------------------------------------------------------------- 反解
def solve_k1_per_shot(rec, v0):
    """每发单独反解 k1（1D 根），文档要求取中位数。"""
    mode = rec.get("mode", "A")
    def f(k1):
        if mode == "A":
            return impact_height(rec["dist_m"], rec["pitch_deg"], v0, k1) - rec["impact_h_m"]
        return ground_range(rec["pitch_deg"], v0, k1) - rec["dist_m"]
    lo, hi = 1e-6, 2e-2
    if f(lo) * f(hi) > 0:
        return None
    from scipy.optimize import brentq
    return brentq(f, lo, hi, xtol=1e-10)


def solve_global(recs, v0, solve_v0=False):
    """全局最小二乘：残差 = 落点/射程 偏差。"""
    mode = recs[0].get("mode", "A")

    def residuals(p):
        k1, vv = p[0], p[1]
        out = []
        for r in recs:
            if mode == "A":
                out.append(impact_height(r["dist_m"], r["pitch_deg"], vv, k1) - r["impact_h_m"])
            else:
                out.append(ground_range(r["pitch_deg"], vv, k1) - r["dist_m"])
        return out

    x0 = [3e-4, v0]
    if solve_v0:
        sol = least_squares(residuals, x0, bounds=([1e-6, 5.0], [2e-2, 30.0]))
        return float(sol.x[0]), float(sol.x[1]), np.array(sol.fun)
    # 只解 k1：粗扫 + 精化
    grid = np.linspace(1e-5, 5e-3, 400)
    err = [np.sum(np.square(residuals([k, v0]))) for k in grid]
    k_best = float(grid[int(np.argmin(err))])
    res = minimize_scalar(lambda k: float(np.sum(np.square(residuals([k, v0])))),
                           bracket=None, bounds=None, method="bounded",
                           options={"xatol": 1e-12}) if False else None
    # scipy 的 minimize_scalar 在有 bounds 时不能用 bracket，用网格夹逼
    i = int(np.argmin(err))
    lo = grid[max(i - 1, 0)]
    hi = grid[min(i + 1, len(grid) - 1)]
    res = minimize_scalar(lambda k: float(np.sum(np.square(residuals([k, v0])))),
                           bounds=(lo, hi), method="bounded", options={"xatol": 1e-12})
    return float(res.x), v0, np.array(residuals([float(res.x), v0]))


# ---------------------------------------------------------------- 自检
def selftest():
    """用已知的 (v0, k1) 生成假记录，再看能不能解回来。"""
    print("=== 自检：用已知参数生成记录，再反解 ===")
    v0_true, k1_true = 15.0, 6.5e-4
    recs = []
    for dist, pitch, imp in [(2.0, 2.5, 0.062), (3.0, 3.4, 0.031),
                              (4.0, 4.3, 0.004), (5.0, 5.2, -0.031)]:
        recs.append({"dist_m": dist, "pitch_deg": pitch, "impact_h_m": imp,
                     "mode": "A"})
    # 用真值生成实测落点高度
    for r in recs:
        r["impact_h_m"] = impact_height(r["dist_m"], r["pitch_deg"], v0_true, k1_true)
    print("  真值：v0=%.2f m/s  k1=%.3e /m" % (v0_true, k1_true))
    print("  合成记录：")
    for r in recs:
        print("    d=%.1f m  pitch=%.1f°  落点=%+.4f m" %
              (r["dist_m"], r["pitch_deg"], r["impact_h_m"]))

    per = [solve_k1_per_shot(r, v0_true) for r in recs]
    per_v = [p for p in per if p is not None]
    med = float(np.median(per_v)) if per_v else float("nan")
    print("  逐发反解 k1： %s" % "  ".join("%.4e" % p for p in per_v))
    print("  中位数      = %.4e /m   （真值 %.4e，偏差 %.1f%%）" %
          (med, k1_true, abs(med - k1_true) / k1_true * 100))

    k1_g, v0_g, res = solve_global(recs, v0_true)
    print("  全局最小二乘 k1 = %.4e /m   残差 = %s m" %
          (k1_g, " ".join("%+.4f" % r for r in res)))

    # 同时解 v0
    k1_2, v0_2, res2 = solve_global(recs, v0_true, solve_v0=True)
    print("  同时解 v0    = %.4f m/s (真 %.2f)   k1 = %.4e /m   残差 = %s m" %
          (v0_2, v0_true, k1_2, " ".join("%+.4f" % r for r in res2)))
    print("  ⚠ 这不是 bug：v0 与 k1 在落点数据里强相关、**不可辨识**。")
    print("    同时放开两个参数，残差都能压到 0，解会沿一条曲线漂走（k1 偏了 %.0f%%）。"
          % (abs(k1_2 - k1_true) / k1_true * 100))
    print("    → 必须独立测 v0（测速仪 / 固定参考距离），再用 --v0 固定后只解 k1。")

    ok = abs(med - k1_true) / k1_true < 0.01 and abs(k1_g - k1_true) / k1_true < 0.01
    print("  → %s（判据：v0 已知时 k1 恢复误差 < 1%%）" % ("通过" if ok else "不通过"))
    return 0 if ok else 1


# ---------------------------------------------------------------- 主流程
def main():
    ap = argparse.ArgumentParser(description="打靶数据反解 k1 / v0")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--records", help="CSV：dist_m,pitch_deg,impact_h_m")
    ball = cc.rm_config_section("ballistics")
    d_v0 = float(ball.get("v0") or 15.0)
    ap.add_argument("--v0", type=float, default=d_v0,
                    help="已知初速 m/s（默认 %.3f，取自参数总源）" % d_v0)
    ap.add_argument("--solve-v0", action="store_true", help="同时反解 v0")
    ap.add_argument("--mode", choices=["A", "B"], default="A",
                    help="A=有落点高度；B=只有实测水平射程")
    ap.add_argument("--write", action="store_true",
                    help="写回参数总源的 ballistics 段（v0 / k1）")
    ap.add_argument("--config", default=None,
                    help="参数总源路径（默认 jetson/config/rm_config.yaml）")
    ap.add_argument("--yaml", default=None,
                    help="（旧名，等同 --config；jetson/config/ballistics.yaml 已废弃）")
    args = ap.parse_args()

    config_path = args.yaml or args.config or cc.RM_CONFIG_PATH

    if args.selftest:
        return selftest()
    if not args.records:
        ap.print_help()
        return 1

    recs = []
    with open(args.records, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            recs.append({
                "dist_m": float(row["dist_m"]),
                "pitch_deg": float(row["pitch_deg"]),
                "impact_h_m": float(row.get("impact_h_m") or 0.0),
                "mode": args.mode,
            })
    print("读到 %d 条记录（模式 %s）" % (len(recs), args.mode))
    for r in recs:
        print("  d=%6.2f m  pitch=%6.2f°  落点=%+7.4f m" %
              (r["dist_m"], r["pitch_deg"], r["impact_h_m"]))

    per = [solve_k1_per_shot(r, args.v0) for r in recs]
    good = [p for p in per if p is not None]
    if good:
        med = float(np.median(good))
        print("\n逐发反解 k1： %s" % "  ".join("%.4e" % p for p in good))
        print("中位数（文档指定方法）= %.4e /m" % med)

    k1, v0, res = solve_global(recs, args.v0, args.solve_v0)
    print("\n全局最小二乘： k1 = %.4e /m   v0 = %.3f m/s" % (k1, v0))
    print("每发残差（m）： %s" % "  ".join("%+.4f" % r for r in res))
    print("残差 RMS = %.2f mm" % (np.sqrt(np.mean(np.square(res))) * 1000))

    if args.write:
        path = os.path.abspath(config_path)
        # 按行替换，别的段和注释原样保留（C++ 端读的是同一个文件）
        if cc.rm_config_set("ballistics", {"v0": float(v0), "k1": float(k1)},
                            path=path):
            print("\n已写回 %s 的 ballistics 段：v0=%.3f  k1=%.6e /m"
                  % (path, v0, k1))
        else:
            print("\n写回 %s 失败（ballistics 段不存在？）" % path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
