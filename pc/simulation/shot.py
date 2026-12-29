# -*- coding: utf-8 -*-
"""弹道解算的薄封装 —— 调 jetson/src/tools/sim_solve.cpp 编出来的程序。

弹道**不是仿真写的**：sim_solve 直接链 ballistics.cpp / angle_solver.cpp，
和板上跑的是同一份 ODE、同一份延迟模型、同一份外参。

编译（PC 上要 MSYS2）：
    g++ -std=c++17 -O2 -D_USE_MATH_DEFINES -I jetson/include ^
        jetson/src/tools/sim_solve.cpp jetson/src/algorithms/ballistics/ballistics.cpp ^
        jetson/src/algorithms/ballistics/angle_solver.cpp jetson/src/system/config.cpp -o pc/out/bin/sim_solve.exe
"""
import json
import os
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))

CANDIDATES = [
    os.path.join(ROOT, "pc", "out", "bin", "sim_solve.exe"),
    os.path.join(ROOT, "pc", "out", "bin", "sim_solve"),
    os.path.join(ROOT, "jetson", "build", "rm_sim_solve"),
]


class Solver:
    def __init__(self, config_path=None):
        exe = None
        for p in CANDIDATES:
            if os.path.exists(p):
                exe = p
                break
        if exe is None:
            raise RuntimeError(
                "找不到 sim_solve。先在 PC 上编：\n"
                "  g++ -std=c++17 -O2 -D_USE_MATH_DEFINES -I jetson/include "
                "jetson/src/tools/sim_solve.cpp jetson/src/algorithms/ballistics/ballistics.cpp "
                "jetson/src/algorithms/ballistics/angle_solver.cpp jetson/src/system/config.cpp -o pc/out/bin/sim_solve.exe\n"
                "或者在板上（CMake 目标 rm_sim_solve）")
        self.exe = exe
        self.cwd = ROOT
        self.cfg = os.path.join("jetson", "config", "rm_config.yaml")
        self.env = dict(os.environ)
        # 无条件把 msys2 放最前：PATH 里先命中别的 libstdc++ 会直接崩
        msys = r"E:\msys2\ucrt64\bin"
        if os.path.isdir(msys):
            self.env["PATH"] = msys + os.pathsep + self.env.get("PATH", "")

    def solve(self, target_cam, cur_yaw_deg=0.0, cur_pitch_deg=0.0, v0=None, traj_n=16):
        req = {"target": [float(v) for v in target_cam],
               "cur_yaw_deg": float(cur_yaw_deg),
               "cur_pitch_deg": float(cur_pitch_deg),
               "traj_n": int(traj_n)}
        if v0 is not None:
            req["v0"] = float(v0)
        p = subprocess.run([os.path.relpath(self.exe, self.cwd), "--config", self.cfg],
                           cwd=self.cwd, input=json.dumps(req).encode(),
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                           env=self.env, timeout=20)
        out = p.stdout.decode("utf-8", "replace")
        for line in reversed(out.splitlines()):
            line = line.strip()
            if line.startswith("{"):
                return json.loads(line)
        return {"ok": False, "err": out or p.stderr.decode("utf-8", "replace")}
