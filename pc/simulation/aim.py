# -*- coding: utf-8 -*-
"""框架自己的 EKF（目标状态估计）的桥 —— 和 shot.py 一个套路。

`jetson/src/tools/sim_aim.cpp` 链的是 `jetson/src/algorithms/prediction/predictor.cpp` 里那份
SpinningTargetEkf，和板子上跑的是**同一份代码、同一份参数**
（rm_config.yaml 的 ekf 段 + aimer.lead_ms）。

为什么仿真必须用它：
    原来仿真画的绿环 `aim` 其实就是检测出来的板心本身（sim_solve.cpp 的
    "ring" 直接输出 target），根本没做提前量预测；于是屏幕上的 MISS 量的是
    "不提前量会差多少"，而不是"框架预测得准不准"。要验框架，就得用框架的 EKF。

⚠ 四块装甲板在仿真里长得一模一样（都是数字 3），检测器分不出是哪一块。
    真实系统里板号（1~4）决定 phi_offset；仿真里改用**底盘姿态**（odometry，
    真实系统里来自 IMU）把 PnP 出来的绝对方位角折算成板相对车体的偏移。
    这不是拿真值作弊：这里用的只是"车朝哪"，检测本身（框、角点、类别）
    仍然全部来自检测器。
"""
import json
import os
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))

CANDIDATES = [
    os.path.join(ROOT, "pc", "out", "bin", "sim_aim.exe"),
    os.path.join(ROOT, "pc", "out", "bin", "sim_aim"),
    os.path.join(ROOT, "jetson", "build", "rm_sim_aim"),
]


class Ekf:
    """常驻的 sim_aim 进程：逐帧喂观测，拿回 EKF 的状态和预测位置。"""

    def __init__(self, config_path=None, timeout=10):
        exe = None
        for p in CANDIDATES:
            if os.path.exists(p):
                exe = p
                break
        if exe is None:
            raise RuntimeError(
                "找不到 sim_aim。先在 PC 上编：\n"
                "  g++ -std=c++17 -O2 -D_USE_MATH_DEFINES -I jetson/include "
                "jetson/src/tools/sim_aim.cpp jetson/src/algorithms/prediction/predictor.cpp jetson/src/system/config.cpp "
                "-o pc/out/bin/sim_aim.exe")
        self.exe = exe
        self.cwd = ROOT
        self.cfg = os.path.join("jetson", "config", "rm_config.yaml")
        self.env = dict(os.environ)
        msys = r"E:\msys2\ucrt64\bin"
        if os.path.isdir(msys):
            self.env["PATH"] = msys + os.pathsep + self.env.get("PATH", "")
        self.proc = subprocess.Popen(
            [os.path.relpath(exe, self.cwd), "--config", self.cfg],
            cwd=self.cwd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, env=self.env, bufsize=1,
            universal_newlines=True)
        self.timeout = timeout

    def step(self, ts_ms, obs, lead_ms=None, predict_only=False, predict_phi_offset=None):
        """喂一帧观测，返回 EKF 的状态。

        obs: [{"pos":[x,y,z], "yaw_rad":..., "phi_offset":...}]
        lead_ms: 提前量（毫秒）。不给就用配置里的 aimer.lead_ms。
        predict_only: 只预测、**不更新**滤波器。
            （仿真要"先解弹道拿到飞行时间，再按飞行时间预测"，
              同一帧不能更新两次，否则滤波器状态会被污染。）
        """
        if self.proc.poll() is not None:
            return None
        req = {"ts_ms": float(ts_ms), "obs": obs}
        if lead_ms is not None:
            req["lead_ms"] = float(lead_ms)
        if predict_only:
            req["predict_only"] = True
        if predict_phi_offset is not None:
            req["predict_phi_offset"] = float(predict_phi_offset)
        try:
            self.proc.stdin.write(json.dumps(req) + "\n")
            self.proc.stdin.flush()
            line = self.proc.stdout.readline()
        except Exception:
            return None
        if not line:
            return None
        try:
            r = json.loads(line)
        except Exception:
            return None
        return r

    def close(self):
        try:
            if self.proc and self.proc.poll() is None:
                self.proc.stdin.close()
                self.proc.wait(timeout=3)
        except Exception:
            try:
                self.proc.kill()
            except Exception:
                pass
