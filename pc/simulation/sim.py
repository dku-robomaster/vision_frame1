# -*- coding: utf-8 -*-
"""一条命令跑完仿真：渲染一帧 → 立刻检测 → 立刻显示（带落点和误差）。

    python pc\\simulation\\sim.py --motion spin --speed 360

窗口里**每一帧都是检测过的**，没有"只渲染不检测"的阶段。
默认一直跑，按 ESC / Q 退出。

换装甲板模型：--armor-model <文件.blend 或建模脚本>；换检测算法：--cmd "你的命令"。

分辨率越低越流畅（Blender 在 640×480 能做 6~8 帧/秒，1440×1080 只有 0.5~1 帧/秒）：

    python pc\\simulation\\sim.py --fast          # 640×480，看流畅度用
    python pc\\simulation\\sim.py                 # 1440×1080，测精度用
"""
import argparse
import atexit
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
WIN = "RM Sim"

# 四块装甲板相对车体的角度偏移（度），顺序 = 真值里的板顺序：前/右/后/左。
# 相机系里板的法线方位角 = A - 车体朝向，A = 前180° / 右90° / 后0° / 左-90°；
# EKF 用的 phi_offset = A - 180 → 前 0° / 右 270° / 后 180° / 左 90°。
PLATE_PHI_OFFSET = [0.0, 270.0, 180.0, 90.0]
PLATE_NAME_INDEX = {"前装甲板": 0, "右装甲板": 1, "后装甲板": 2, "左装甲板": 3}


_CHILD = {"procs": []}


def _track_proc(p):
    if p is not None:
        _CHILD["procs"].append(p)
    return p


def _kill_proc(p):
    """停掉一个子进程；Windows 上连同它启动的子进程一起杀（cmd 包装的 .cmd / shell 命令）。"""
    if p is None or p.poll() is not None:
        return
    try:
        if os.name == "nt":
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(p.pid)],
                           capture_output=True, timeout=15)
        else:
            p.terminate()
        try:
            p.wait(timeout=3)
        except Exception:
            pass
    except Exception:
        pass
    if p.poll() is None:
        try:
            p.kill()
        except Exception:
            pass


def _kill_child():
    procs = list(_CHILD.get("procs") or [])
    _CHILD["procs"] = []
    for p in procs:
        _kill_proc(p)


atexit.register(_kill_child)


def _blender_cmdlines():
    """[(pid, 命令行)]。老的写法用 wmic，但这台机器上 wmic 已经没了
    （Win11 移除），subprocess 直接抛异常、又被 except 吞掉，
    于是这块清理**一次都没执行过**——上回没退干净的 Blender 会一直占显卡，
    表现就是跑一会儿越来越卡。这里改成 CIM，wmic 在就先用 wmic。
    """
    out = []
    ps = ("Get-CimInstance Win32_Process -Filter \"Name='blender.exe'\" | "
          "ForEach-Object { $_.ProcessId.ToString() + [char]9 + $_.CommandLine }")
    for cmd in (["wmic", "process", "where", "name='blender.exe'",
                 "get", "ProcessId,CommandLine"],
                ["powershell", "-NoProfile", "-Command", ps]):
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=25,
                               creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except Exception:
            continue
        if r.returncode != 0 or not (r.stdout or "").strip():
            continue
        for line in r.stdout.splitlines():
            parts = line.split("\t", 1)
            if len(parts) == 2:
                pid, cl = parts[0].strip(), parts[1]
            else:                       # wmic 的表格输出
                cl = line
                pid = line.strip().split()[-1] if line.strip() else ""
            if pid.isdigit():
                out.append((int(pid), cl))
        if out:
            return out
    return out


def kill_stale_blender():
    """启动时清掉上一次没退干净的 Blender（它们会一直占着显卡，表现就是**卡**）。

    只杀命令行里带 blender_sim 的进程，不会动舰长自己开的 Blender。
    """
    killed = 0
    for pid, cl in _blender_cmdlines():
        if "blender_sim" not in cl:
            continue
        subprocess.run(["taskkill", "/F", "/PID", str(pid)],
                       capture_output=True)
        killed += 1
    if killed:
        print("清掉 %d 个上次没退干净的 Blender（它们在占显卡）" % killed)
        time.sleep(1.0)


def find_blender(given=None):
    for cand in (given, os.environ.get("BLENDER_EXE"), shutil.which("blender"),
                 r"E:\blender\blender.exe"):
        if cand and os.path.exists(cand):
            return cand
    for base in (r"C:\Program Files\Blender Foundation",
                 os.path.expandvars(r"%LOCALAPPDATA%\Programs\Blender Foundation")):
        if os.path.isdir(base):
            for d in sorted(os.listdir(base), reverse=True):
                p = os.path.join(base, d, "blender.exe")
                if os.path.exists(p):
                    return p
    return None


def load_armor_size(root):
    """装甲板灯条的物理尺寸（米），从框架自己的配置里读。

    以前这里写死 0.118 × 0.0916 —— 那是从旧模型量的，和框架的 PnP 物点
    （rm_config.yaml: armor.half_w/half_h = 0.066/0.027，即 132×54 mm）对不上，
    于是角点误差和距离误差天生就压不下去。**物点必须只有一份**。
    """
    cfg = os.path.join(root, "jetson", "config", "rm_config.yaml")
    w, h = 0.132, 0.054
    try:
        import yaml
        with open(cfg, encoding="utf-8") as fh:
            d = yaml.safe_load(fh) or {}
        a = d.get("armor") or {}
        w = float(a.get("width_mm", w * 1000)) / 1000.0
        h = float(a.get("height_mm", h * 1000)) / 1000.0
    except Exception as e:
        print("读不到 %s（%s），用默认 132×54 mm" % (cfg, e))
    return w, h


def load_delays_ms(root):
    """视觉延迟 + 通信延迟（毫秒），从框架配置里读。

    打提前量时，除了弹丸的飞行时间，系统本身的延迟也得算进去：
    板在"被看见"到"炮弹到"之间已经转过去一截了。
    """
    cfg = os.path.join(root, "jetson", "config", "rm_config.yaml")
    try:
        import yaml
        with open(cfg, encoding="utf-8") as fh:
            d = yaml.safe_load(fh) or {}
        dl = ((d.get("ballistics") or {}).get("delays_ms") or {})
        return float(dl.get("vision", 0.0)) + float(dl.get("comm", 0.0))
    except Exception:
        return 0.0


def armor_cache_path(model):
    """模型对应的缓存文件；换模型或模型文件更新后自动换缓存。"""
    if not model:
        return os.path.join(HERE, "_armor_cache.blend")
    p = os.path.abspath(model)
    st = os.stat(p)
    key = "%s|%d|%d" % (p, st.st_size, st.st_mtime_ns)
    tag = hashlib.md5(key.encode("utf-8")).hexdigest()[:10]
    stem = os.path.splitext(os.path.basename(p))[0]
    return os.path.join(HERE, "_armor_cache_%s_%s.blend" % (stem, tag))


def rd(p):
    prev, stable = -1, 0
    for _ in range(200):
        try:
            sz = os.path.getsize(p)
        except OSError:
            time.sleep(0.005)
            continue
        stable = stable + 1 if sz == prev and sz > 1024 else 0
        if stable >= 2:
            img = cv2.imdecode(np.fromfile(p, dtype=np.uint8), cv2.IMREAD_COLOR)
            if img is not None:
                return img
        prev = sz
        time.sleep(0.006)
    return None


def rd_rgba(p):
    prev, stable = -1, 0
    for _ in range(200):
        try:
            sz = os.path.getsize(p)
        except OSError:
            time.sleep(0.005)
            continue
        stable = stable + 1 if sz == prev and sz > 1024 else 0
        if stable >= 2:
            img = cv2.imdecode(np.fromfile(p, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
            if img is not None:
                return img
        prev = sz
        time.sleep(0.006)
    return None


_CJK_FONT = {"checked": False, "path": None, "cache": {}}


def _cjk_font_path():
    if not _CJK_FONT["checked"]:
        _CJK_FONT["checked"] = True
        for cand in (os.environ.get("RM_SIM_FONT", ""),
                     r"C:\Windows\Fonts\msyh.ttc",
                     r"C:\Windows\Fonts\simhei.ttf",
                     r"C:\Windows\Fonts\simsun.ttc",
                     "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"):
            if cand and os.path.isfile(cand):
                _CJK_FONT["path"] = cand
                break
    return _CJK_FONT["path"]


def draw_overlay_lines(vis, lines, x=10, y0=8, line_h=24, size=20, color=(0, 255, 0)):
    """左上角状态文字：cv2.putText 的 Hershey 字体只有 ASCII，中文要先改用 PIL 画。"""
    font_path = _cjk_font_path()
    if font_path:
        try:
            from PIL import Image, ImageDraw, ImageFont
            key = (font_path, int(size))
            font = _CJK_FONT["cache"].get(key)
            if font is None:
                font = ImageFont.truetype(font_path, int(size))
                _CJK_FONT["cache"][key] = font
            pil = Image.fromarray(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
            dr = ImageDraw.Draw(pil)
            fill = (color[2], color[1], color[0])
            for k, s in enumerate(lines):
                dr.text((x, y0 + k * line_h), s, font=font, fill=fill)
            vis[:] = cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)
            return
        except Exception:
            pass
    for k, s in enumerate(lines):
        cv2.putText(vis, s, (x, y0 + 20 + k * line_h), cv2.FONT_HERSHEY_SIMPLEX,
                    0.65, color, 2)


def order_quad(q):
    q = np.asarray(q, np.float32).reshape(4, 2)
    c = q.mean(axis=0)
    a = np.arctan2(q[:, 1] - c[1], q[:, 0] - c[0])
    q = q[np.argsort(a)]
    return np.array([q[0], q[3], q[2], q[1]], np.float32)


def solve_pnp(q, K, w, h):
    """和 jetson/src/algorithms/pnp/aimer.cpp 的 solve_armor_pnp 同一口径。

    平面 PnP 有两解（IPPE），其中一解是**背面**（法线背对相机）。
    我们只看得见发光面，所以优先取**正面朝相机**的那一解，
    同号时再比���投影误差。

    返回 None 或 dict：
      dist      到板心的距离（米）
      pos       板心（相机系，米）
      yaw_rad   板法线的方位角 atan2(nx, nz)（弧度）
      dot       法线 · (板→相机)；> 0 = 正面
      reproj    重投影 RMS 误差（像素）
    """
    ww, hh = w / 2.0, h / 2.0
    obj = np.array([[-ww, hh, 0], [-ww, -hh, 0], [ww, -hh, 0], [ww, hh, 0]], np.float64)
    img = np.asarray(q, np.float64).reshape(-1, 1, 2)
    Kd = np.asarray(K, np.float64)
    Dd = np.zeros(5)

    cands = []
    try:
        # useExtrinsicGuess=False 时返回 4 个值：(retval, rvecs, tvecs, reprojErrs)
        _ok, rvecs, tvecs, _errs = cv2.solvePnPGeneric(obj, img, Kd, Dd,
                                                       flags=cv2.SOLVEPNP_IPPE)
        for rvec, tvec in zip(rvecs, tvecs):
            proj, _ = cv2.projectPoints(obj, rvec, tvec, Kd, Dd)
            err = float(((proj.reshape(4, 2) - img.reshape(4, 2)) ** 2).sum())
            R, _ = cv2.Rodrigues(rvec)
            n = (R @ np.array([0.0, 0.0, 1.0])).reshape(3)
            t = np.asarray(tvec, np.float64).reshape(3)
            dist = float(np.linalg.norm(t))
            if dist < 1e-6:
                continue
            dot = float(np.clip(n @ (-t / dist), -1.0, 1.0))
            cands.append((err, dist, dot, t, n))
    except cv2.error:
        cands = []

    if cands:
        best = None
        for c in cands:
            if best is None:
                best = c
                continue
            if (c[2] > 0.0) and (best[2] <= 0.0):
                best = c
            elif (c[2] > 0.0) == (best[2] > 0.0) and c[0] < best[0]:
                best = c
        err, dist, dot, t, n = best
    else:
        ok, rvec, tvec = cv2.solvePnP(obj, img, Kd, Dd, flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok:
            return None
        proj, _ = cv2.projectPoints(obj, rvec, tvec, Kd, Dd)
        err = float(((proj.reshape(4, 2) - img.reshape(4, 2)) ** 2).sum())
        R, _ = cv2.Rodrigues(rvec)
        n = (R @ np.array([0.0, 0.0, 1.0])).reshape(3)
        t = np.asarray(tvec, np.float64).reshape(3)
        dist = float(np.linalg.norm(t))
        if dist < 1e-6:
            return None
        dot = float(np.clip(n @ (-t / dist), -1.0, 1.0))

    return {
        "dist": dist,
        "pos": t,
        "yaw_rad": float(math.atan2(n[0], n[2])),
        "dot": dot,
        "reproj": float(math.sqrt(err / 4.0)),
    }


def proj(K, p):
    x, y, z = p
    if z <= 1e-6:
        return None
    return (int(K[0][0] * x / z + K[0][2]), int(K[1][1] * y / z + K[1][2]))


def match(dets, gts):
    """检测 <-> 真值配对。

    以前是"每个真值找最近的检测、距离 < 150 px 就算配上"。150 px 在远距离太松：
    3 m 处两块板在图上只隔几十像素，检测会被配到**相邻的另一块板**上，
    于是角点误差、距离误差全算错（看起来像 PnP 崩了）。
    现在要求**互相最近**，而且阈值随板子大小走（板越小容差越小）。
    """
    if not dets or not gts:
        return []
    gc = [np.array(g["corners_px"], np.float64).mean(axis=0) for g in gts]
    dc = [np.array(d["corners"], np.float64).mean(axis=0) for d in dets]
    D = np.array([[float(np.linalg.norm(dc[j] - gc[i])) for j in range(len(dets))]
                  for i in range(len(gts))])
    pairs, used_g, used_d = [], set(), set()
    order = np.dstack(np.unravel_index(np.argsort(D, axis=None), D.shape))[0]
    for gi, di in order:
        gi, di = int(gi), int(di)
        if gi in used_g or di in used_d:
            continue
        if int(np.argmin(D[gi])) != di or int(np.argmin(D[:, di])) != gi:
            continue                      # 不是互相最近 -> 不配
        q = np.array(gts[gi]["corners_px"], np.float64)
        size = min(np.linalg.norm(q[1] - q[0]), np.linalg.norm(q[2] - q[1]))
        if D[gi, di] > max(20.0, 3.0 * size):
            continue
        pairs.append((gi, di))
        used_g.add(gi)
        used_d.add(di)
    return pairs


class _LiveDets(object):
    """实时模式的检测来源：按帧号读外部命令写进 <out>/dets_live/frame_%06d.json 的结果。"""

    def __init__(self, folder):
        self.folder = folder

    def get(self, idx, default=None):
        p = os.path.join(self.folder, "frame_%06d.json" % idx)
        try:
            with open(p, encoding="utf-8") as fh:
                doc = json.load(fh)
            if int(doc.get("frame", idx)) != idx:
                return default
            ds = doc.get("detections")
            return ds if isinstance(ds, list) else default
        except Exception:
            return default


def run_external(cmd, fdir, out):
    """按 protocol.md 的**文件协议**跑外部视觉框架，读回 dets.json。

    协议：外部框架读 <out>/frames 下的图，写 <out>/dets.json：
      {"plates_w":0.118,"plates_h":0.0916,
       "frames":[{"frame":0,"detections":[
          {"corners":[[x,y],[x,y],[x,y],[x,y]],"confidence":0.9,"class":"R3"}]}]}
    命令里的 {frames}、{out} 会被替换成实际路径。

    ⚠ 以前这个协议只写在文档里，sim.py 根本没读 dets.json（--cmd 分支直接把
      dets 设成空），所以"接入别的视觉框架"这条路是断的。
    """
    c = cmd.replace("{frames}", fdir).replace("{out}", out)
    print("外部框架：%s" % c)
    try:
        subprocess.run(c, shell=True, cwd=ROOT, timeout=900)
    except Exception as e:
        print("外部框架跑失败：%s" % e)
        return {}
    path = os.path.join(out, "dets.json")
    if not os.path.exists(path):
        print("外部框架没写 %s" % path)
        return {}
    try:
        with open(path, encoding="utf-8") as fh:
            doc = json.load(fh)
    except Exception as e:
        print("dets.json 读不了：%s" % e)
        return {}
    res = {}
    for fr in doc.get("frames") or []:
        try:
            idx = int(fr.get("frame", 0))
        except Exception:
            continue
        ds = []
        for d in fr.get("detections") or []:
            cs = d.get("corners")
            if not cs or len(cs) != 4:
                continue
            try:
                pts = [[float(p[0]), float(p[1])] for p in cs]
            except Exception:
                continue
            ds.append({"corners": pts,
                       "confidence": float(d.get("confidence", 1.0)),
                       "class": str(d.get("class", "?"))})
        res[idx] = ds
    print("外部框架返回 %d 帧、共 %d 个检测" % (len(res), sum(len(v) for v in res.values())))
    return res


def true_center(gt_list, t, plate_index=None):
    """t 时刻某块装甲板在相机系里的真实位置（米）。

    plate_index: 0=前 1=右 2=后 3=左。**必须指定**：
        四块板都在转，用"最近的那块"当真值会在换板时对错对象，
        预测误差会凭空多出几十毫米。
    """
    if not gt_list:
        return None
    ts = [f["t"] for f in gt_list]

    def pick(f):
        ps = f.get("plates") or []
        if plate_index is None:
            ps = [p for p in ps if p.get("visible", True)]
            return min(ps, key=lambda q: q["center_cam"][2]) if ps else None
        if plate_index >= len(ps):
            return None
        p = ps[plate_index]
        return p if p.get("visible", True) else None

    if t <= ts[0]:
        p = pick(gt_list[0])
        return np.array(p["center_cam"]) if p else None
    if t >= ts[-1]:
        a1 = pick(gt_list[-2]) if len(gt_list) > 1 else None
        a2 = pick(gt_list[-1])
        if a1 and a2 and ts[-1] > ts[-2]:
            v = (np.array(a2["center_cam"]) - np.array(a1["center_cam"])) / (ts[-1] - ts[-2])
            return np.array(a2["center_cam"]) + v * (t - ts[-1])
        return np.array(a2["center_cam"]) if a2 else None
    i = max(0, int(np.searchsorted(ts, t)) - 1)
    p1, p2 = pick(gt_list[i]), pick(gt_list[i + 1])
    if not p1 or not p2:
        return None
    k = (t - ts[i]) / max(1e-9, ts[i + 1] - ts[i])
    return np.array(p1["center_cam"]) * (1 - k) + np.array(p2["center_cam"]) * k


def main():
    ap = argparse.ArgumentParser(description="RoboMaster 视觉仿真（边渲边测边显示）")
    ap.add_argument("--motion", default="spin",
                    choices=["spin", "translate", "spin+translate"])
    ap.add_argument("--speed", type=float, default=360.0,
                    help="spin: deg/s；translate: m/s；spin+translate: 旋转 deg/s")
    ap.add_argument("--trans-speed", type=float, default=1.0,
                    help="spin+translate 时的平动速度 m/s")
    ap.add_argument("--frames", type=int, default=0, help="0 = 一直跑")
    ap.add_argument("--batch", type=int, default=2000, help="每批帧数；只在批间重启 Blender")
    ap.add_argument("--dist", type=float, default=3.0)
    ap.add_argument("--width", type=int, default=800)
    ap.add_argument("--height", type=int, default=600)
    ap.add_argument("--fast", action="store_true", help="640×480，看流畅度用")
    ap.add_argument("--engine", default="auto", choices=["auto", "eevee", "cycles"],
                    help="auto = EEVEE（跑在显卡上，最快）；cycles = 光追，慢 7 倍")
    ap.add_argument("--samples", type=int, default=8)
    ap.add_argument("--blur", type=float, default=0.5)
    ap.add_argument("--light-hz", type=float, default=0.0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--conf", type=float, default=0.25, help="YOLO 置信度阈值（低了满屏误检）")
    ap.add_argument("--det", default="auto", choices=["auto", "pt", "onnx"],
                    help="auto=有 .pt 就用 .pt；pt 走 CUDA 会和 EEVEE 抢显卡，"
                         "想让渲染速率稳就用 onnx（CPU）")
    ap.add_argument("--our-color", default=None, choices=["red", "blue"])
    ap.add_argument("--cmd", default="__ours__",
                    help="外部视觉框架命令；默认用我们自己的 YOLO；传 \"\" 关掉检测")
    ap.add_argument("--live", action="store_true",
                    help="实时流模式：Blender 持续渲染，外部 --cmd 只启动一次并逐帧写 <out>\\dets_live\\frame_%%06d.json；"
                         "只配合外部 --cmd 用（批量文件协议的命令需支持 --live 或读 RM_SIM_LIVE=1，例如 owl_sim_bridge.py）")
    ap.add_argument("--v0", type=float, default=22.0)
    ap.add_argument("--no-shot", action="store_true")
    ap.add_argument("--no-aim", action="store_true",
                    help="不用框架的 EKF（弹点退化成当前检测位置）")
    ap.add_argument("--no-window", action="store_true")
    ap.add_argument("--no-bg", action="store_true", help="不要背景板（纯暗场）")
    ap.add_argument("--video", default=None)
    ap.add_argument("--blender", default=None)
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--armor-model", default="",
                    help="替换装甲板模型：.blend（含前/右/后/左装甲板四个对象）或建模脚本；默认用内置 Text")
    a = ap.parse_args()

    if a.fast:
        a.width, a.height = 640, 480
    if a.live and (not a.cmd or a.cmd.strip() in ("", "__ours__")):
        print("--live 只能配合外部检测命令 --cmd 使用，例如：\n"
              "  python pc\\simulation\\sim.py --live --fast --cmd \"python pc\\simulation\\owl_sim_bridge.py --frames {frames} --out {out}\"")
        return 2

    if a.armor_model:
        a.armor_model = os.path.abspath(a.armor_model)
        if not os.path.isfile(a.armor_model):
            print("找不到装甲板模型：%s" % a.armor_model)
            return 1
    out = os.path.abspath(a.out or os.path.join(ROOT, "pc", "out", "run"))
    fdir, gdir = os.path.join(out, "frames"), os.path.join(out, "gt")
    for d in (fdir, gdir):
        os.makedirs(d, exist_ok=True)
        for f in os.listdir(d):
            if f.endswith((".png", ".json")):
                os.remove(os.path.join(d, f))

    ldir = os.path.join(out, "dets_live")
    if a.live:
        # 实时模式的逐帧检测结果由外部命令写进来；先清掉上一轮残留，避免新帧配上旧检测
        os.makedirs(ldir, exist_ok=True)
        for f in os.listdir(ldir):
            if f.endswith((".json", ".tmp")):
                os.remove(os.path.join(ldir, f))

    try:
        import cv2
        import glob as _g
        cands = _g.glob(os.path.join(ROOT, "pc", "data", "上交视频", "*.mp4"))
        if cands:
            # 挑**最亮**的一帧当背景：原来固定取第 120 帧，实测那一帧
            # mean=8.4（几乎是纯黑），而训练集照片 mean=73.6，
            # 于是装甲板看起来"亮得和背景不相称"，模型也更难认。
            cap = cv2.VideoCapture(cands[0])
            best, best_m = None, -1.0
            try:
                total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            except Exception:
                total = 600
            for _i in range(0, max(60, min(total, 1500)), 15):
                cap.set(cv2.CAP_PROP_POS_FRAMES, _i)
                okb, frm = cap.read()
                if okb and frm is not None:
                    m = float(frm.mean())
                    if m > best_m:
                        best, best_m = frm, m
            cap.release()
            frame, okb = best, best is not None
            if okb and frame is not None:
                bp = os.path.join(out, "backdrop.png")
                cv2.imencode(".png", frame)[1].tofile(bp)
                print("背景板：%s（第 %d 帧附近最亮，mean=%.1f）"
                      % (os.path.basename(cands[0]), _i, best_m))
    except Exception as e:
        print("背景板准备失败：%s" % e)

    kill_stale_blender()
    blender = find_blender(a.blender)
    if blender is None:
        print("找不到 blender.exe，用 --blender 指定")
        return 1

    # 检测器：默认在进程内跑我们自己的 ONNX（比每帧起子进程快得多）
    det = None
    ext_cmd = None
    if a.cmd == "__ours__":
        sys.path.insert(0, HERE)
        try:
            from detector import load_any
            det, how = load_any(os.path.join(ROOT, "pc", "models"), a.conf, 0.5, a.det)
            print("检测器：我们自己的 YOLO —— %s" % how)
        except Exception as e:
            print("检测加载失败：%s" % e)
            det = None
    elif a.cmd:
        ext_cmd = a.cmd
        print("检测器：外部框架 %s" % ext_cmd)
    else:
        print("检测器：关掉了（只看真值）")

    enemy_prefix = {"red": "B", "blue": "R"}.get(a.our_color)
    solver = None
    if not a.no_shot:
        try:
            sys.path.insert(0, HERE)
            import shot
            solver = shot.Solver()
        except Exception as e:
            print("弹道不可用：" + str(e).splitlines()[0])

    cache = armor_cache_path(a.armor_model)
    save_cache = not os.path.exists(cache) or a.rebuild

    # 物点尺寸（必须和框架的 PnP 物点一致）+ 尺寸过滤容差 + 系统延迟
    armor_w, armor_h = load_armor_size(ROOT)
    delays_ms = load_delays_ms(ROOT)
    sys.path.insert(0, HERE)
    try:
        import armor_filter as filt
    except Exception as e:
        print("尺寸过滤器加载失败（%s），关掉" % e)

        class _NoFilter(object):
            @staticmethod
            def check_quad(q, cfg=None):
                return True, "ok"

        filt = _NoFilter()
    filt_cfg = filt.load_config(os.path.join(ROOT, "jetson", "config", "rm_config.yaml"))
    print("物点 %.0f×%.0f mm，尺寸过滤器 %s，延迟 %.0f ms"
          % (armor_w * 1000, armor_h * 1000,
             "开" if filt_cfg.get("enabled") else "关", delays_ms))

    # 框架自己的 EKF（jetson/src/algorithms/prediction/predictor.cpp 那份）—— 预测弹点靠它
    ekf = None
    if not a.no_aim:
        try:
            import aim
            ekf = aim.Ekf()
            print("目标状态估计：框架自己的 EKF（sim_aim）")
        except Exception as e:
            print("EKF 不可用（%s）：预测弹点将退化成「当前检测位置」" % str(e).splitlines()[0])

    st = {"n_gt": 0, "n_hit": 0, "cerr": [], "derr": [], "miss": [], "short": [],
          "pred": [], "rej": {}, "n_raw": 0}
    vw = None
    total_shown = 0
    t0 = 0.0
    batch_no = 0
    gt_hist = []
    ext_dets = None
    ext_source = None
    last_lead = None


    def process_frame(shown, t_batch):
        """处理一帧已渲染好的图（含 ext_source 的检测结果），叠加、打分、显示。
        返回 True=处理过，False=读图/真值失败跳过，"quit"=用户按了 ESC/Q。"""
        nonlocal total_shown, last_lead, vw, gt_hist
        raw = rd_rgba(os.path.join(fdir, "frame_%06d.png" % shown))
        if raw is None:
            return False
        img = raw[:, :, :3] if raw.shape[2] == 4 else raw
        try:
            gj = json.load(open(os.path.join(gdir, "frame_%06d.json" % shown),
                                encoding="utf-8"))
        except Exception:
            return False
        fr = gj["frame"]
        gt_hist.append(fr)
        if len(gt_hist) > 400:
            gt_hist = gt_hist[-400:]
        K = np.array([[gj["fx"], 0, gj["cx"]], [0, gj["fy"], gj["cy"]], [0, 0, 1]],
                     np.float64)
        vis = img.copy()
        gts = [p for p in (fr.get("plates") or []) if p.get("visible", True)]
        st["n_gt"] += len(gts)

        for g in gts:
            cv2.polylines(vis, [order_quad(g["corners_px"]).astype(np.int32)],
                          True, (255, 120, 0), 1)
        if gts:
            # 取**最大的**短边：最正对的那块板才是检测器实际要看的尺寸。
            # 取最小值的话，永远侧对着的那块板（10 px）会一直触发"目标太小"的警告。
            st["short"].append(max(float(g.get("short_px", 0.0)) for g in gts))
            if len(st["short"]) > 200:
                st["short"] = st["short"][-200:]

        # ---- 检测（每一帧都做）----
        if det is not None:
            dets = det.detect(img)
            if enemy_prefix:
                dets = [d for d in dets if d["class"].startswith(enemy_prefix)]
        elif ext_source is not None:
            dets = list(ext_source.get(shown, []) or [])
        else:
            dets = []

        # ---- 尺寸过滤（和 jetson/include/armor_filter.hpp 同一套判据）----
        # 目标转起来以后误检的特征很稳定：两条灯条不等长、不平行、角点顺序错。
        # 容差是从训练集 13506 个标注框实测出来的，不是拍脑袋。
        kept = []
        for d in dets:
            q = np.asarray(d["corners"], np.float32).reshape(4, 2)
            ok, why = filt.check_quad(q, filt_cfg)
            if ok:
                kept.append(d)
            else:
                st["rej"][why] = st["rej"].get(why, 0) + 1
        n_raw = len(dets)
        dets = kept
        st["n_raw"] += n_raw

        # ---- 每个检测做 PnP，顺便把观测喂给框架自己的 EKF ----
        poses = {}
        obs = []
        for di, dd in enumerate(dets):
            q = order_quad(dd["corners"])
            pose = solve_pnp(q, K, armor_w, armor_h)
            if pose is None:
                continue
            poses[di] = pose
            # 板相对车体的角度偏移（0/90/180/270）。
            # 仿真里四块板长得一样（都是数字 3），检测器分不出是哪一块；
            # 靠**底盘姿态**（odometry，真实系统里来自 IMU）折算。
            rel = math.degrees(pose["yaw_rad"]) + float(fr.get("yaw_deg", 0.0)) - 180.0
            off = round(rel / 90.0) * 90.0 % 360.0
            obs.append({"pos": [float(v) for v in pose["pos"]],
                        "yaw_rad": float(pose["yaw_rad"]),
                        "phi_offset": math.radians(off)})
            pose["phi_offset"] = math.radians(off)

        ekf_state = None
        if ekf is not None and obs:
            ekf_state = ekf.step(fr["t"] * 1000.0, obs)

        # EKF 现在锁的是哪一块板（用它的 phi_offset 反查）——
        # 算预测误差时必须对同一块板，否则换板瞬间会凭空多出几十毫米。
        track_idx = None
        if ekf_state and ekf_state.get("initialized"):
            off_deg = float(ekf_state.get("phi_offset_deg", 0.0)) % 360.0
            best = min(range(len(PLATE_PHI_OFFSET)),
                       key=lambda i: abs(((PLATE_PHI_OFFSET[i] - off_deg + 180.0)
                                          % 360.0) - 180.0))
            if abs(((PLATE_PHI_OFFSET[best] - off_deg + 180.0) % 360.0) - 180.0) < 20.0:
                track_idx = best

        pairs = match(dets, gts) if (dets and gts) else []
        st["n_hit"] += len(pairs)
        # 没对上真值的检测也要画出来（品红）。以前只画匹配上的那些，
        # 于是"检出了但没落到真值 150 px 以内"在屏幕上完全看不见，
        # 左上角那个 det 统计的又是匹配数——看起来就像根本不检测。
        matched = set(di for _, di in pairs)
        for di, dd in enumerate(dets):
            if di in matched:
                continue
            q = order_quad(dd["corners"])
            cv2.polylines(vis, [q.astype(np.int32)], True, (255, 0, 255), 1)
            cv2.putText(vis, "%s %.2f" % (dd.get("class", "?"), dd.get("confidence", 0)),
                        tuple((q[0] + np.array([0, -8])).astype(int)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 0, 255), 1)
        for gi, di in pairs:
            g, dd = gts[gi], dets[di]
            q = order_quad(dd["corners"])
            e = float(np.linalg.norm(q - order_quad(g["corners_px"]), axis=1).mean())
            st["cerr"].append(e)
            cv2.polylines(vis, [q.astype(np.int32)], True, (0, 255, 0), 2)
            for pt in q:
                cv2.circle(vis, tuple(pt.astype(int)), 3, (0, 255, 255), -1)
            cv2.putText(vis, "%s %.2f" % (dd.get("class", "?"), dd.get("confidence", 0)),
                        tuple((q[0] + np.array([0, -8])).astype(int)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            pose = poses.get(di)
            if pose is None:
                continue
            st["derr"].append(pose["dist"] - float(np.linalg.norm(g["center_cam"])))
            # 检测出来的板心（现在）：白点
            pc = proj(K, pose["pos"])
            if pc:
                cv2.circle(vis, pc, 4, (255, 255, 255), -1)

            if solver:
                try:
                    # ① 先按"现在看到的位置"解一次弹道，拿到命中时刻（已含飞行+系统延迟）
                    sol0 = solver.solve(pose["pos"], v0=a.v0)
                    hit_ms = float(sol0.get("hit_time_ms", 0.0)) if sol0.get("ok") else 0.0
                    target = pose["pos"]
                    # ② 提前量 = 命中时刻 hit_time_ms（angle_solver 已把 shoot/comm/vision 算进去，
                    #    不能再加一遍 delays_ms）；按**当前这块板**的 phi_offset 预测它的位置
                    if ekf_state is not None and ekf_state.get("initialized"):
                        st2 = ekf.step(fr["t"] * 1000.0, obs,
                                       lead_ms=hit_ms,
                                       predict_only=True,
                                       predict_phi_offset=pose.get("phi_offset"))
                        if st2 and st2.get("initialized"):
                            target = np.array(st2["armor"], np.float64)
                    # ③ 用预测位置重新解弹道 —— 绿环就是**预测的弹点**
                    sol = solver.solve(target, v0=a.v0)
                    if sol.get("ok"):
                        cp = proj(K, sol["cross"])
                        if cp:
                            cv2.line(vis, (cp[0] - 8, cp[1]), (cp[0] + 8, cp[1]), (0, 0, 255), 2)
                            cv2.line(vis, (cp[0], cp[1] - 8), (cp[0], cp[1] + 8), (0, 0, 255), 2)
                            cv2.putText(vis, "cur", (cp[0] + 10, cp[1] + 4),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1)
                        rp = proj(K, sol["ring"])
                        if rp:
                            cv2.circle(vis, rp, 9, (0, 255, 0), 2)
                            cv2.putText(vis, "aim", (rp[0] + 12, rp[1] + 4),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)
                        pts = [proj(K, x) for x in sol["traj"]]
                        pts = [x for x in pts if x]
                        if len(pts) > 1:
                            cv2.polylines(vis, [np.array(pts, np.int32)], False,
                                          (0, 220, 255), 1)
                        # 提前量：让面板能直接看出"绿圈为什么在那边"
                        plate_idx = PLATE_NAME_INDEX.get(g.get("name"), track_idx)
                        if last_lead is None or (track_idx is not None and plate_idx == track_idx):
                            last_lead = (hit_ms, float(target[0]) - float(pose["pos"][0]))
                        # 从当前板心画一条箭头到预测板心
                        p_now = proj(K, pose["pos"])
                        p_new = proj(K, target)
                        if p_now and p_new:
                            cv2.arrowedLine(vis, p_now, p_new, (0, 255, 255), 1,
                                            tipLength=0.25)
                        # 预测误差：弹着点 vs 那一刻板的真实位置。
                        # 必须对**同一块板**：四块板都在转，用"最近的那块"当真值
                        # 会在换板时对错对象，误差凭空多几十毫米。
                        tc = true_center(gt_hist,
                                         fr["t"] + float(sol.get("hit_time_ms", hit_ms)) / 1000.0,
                                         plate_idx)
                        if os.environ.get("RM_SIM_DEBUG"):
                            print("t=%.2f yaw=%+.0f 检测(%s %.2f) PnP中心=(%.2f,%.2f,%.2f) "
                                  "EKFω=%+.0f°/s 预测板心=(%.2f,%.2f,%.2f) "
                                  "lead=%.0fms 真值板心=%s"
                                  % (fr["t"], fr.get("yaw_deg", 0), dd.get("class", "?"),
                                     dd.get("confidence", 0),
                                     pose["pos"][0], pose["pos"][1], pose["pos"][2],
                                     (ekf_state or {}).get("omega_deg", 0.0),
                                     target[0], target[1], target[2],
                                     hit_ms,
                                     "-" if tc is None else
                                     "(%.2f,%.2f,%.2f)" % (tc[0], tc[1], tc[2])))
                        if tc is not None:
                            err = float(np.linalg.norm(np.array(sol["traj"][-1]) - tc))
                            st["miss"].append(err)
                            st["pred"].append(err)
                except Exception:
                    pass

        # ---- 屏幕面板 ----
        total_shown += 1
        el = time.time() - t_batch
        n_vis = len(gts)
        lines = ["frame %d  yaw %.0f  t=%.1fs" % (total_shown, fr.get("yaw_deg", 0), fr["t"]),
                 "det %d  match %d/%d  visible %d"
                 % (len(dets), st["n_hit"], st["n_gt"], n_vis)]
        if n_vis == 0:
            lines.append("no plate facing camera")
        if st["short"]:
            sp = float(np.mean(st["short"][-10:]))
            if sp < 25.0:
                lines.append("目标只有 %.0f px：这个模型约 40 px 以下认不出，把 --dist 调小"
                             % sp)
        if st["cerr"]:
            lines.append("corner %.1f px" % float(np.mean(st["cerr"][-6:])))
        if st["derr"]:
            lines.append("dist %+.0f mm" % (float(np.mean(st["derr"][-6:])) * 1000))
        if st["miss"]:
            lines.append("预测弹点误差 %.0f mm" % (float(np.mean(st["miss"][-6:])) * 1000))
        if last_lead is not None:
            lines.append("提前 %.0f ms  预测位移 %+.0f mm（右为正）"
                         % (last_lead[0], last_lead[1] * 1000))
        if st["rej"]:
            lines.append("尺寸过滤剔除 %d（%s）"
                         % (sum(st["rej"].values()),
                            " ".join("%s×%d" % (k, v) for k, v in sorted(st["rej"].items()))))
        lines.append("%.1f fps" % (total_shown / max(0.1, el)))
        draw_overlay_lines(vis, lines, x=10, y0=8, line_h=24, size=20,
                           color=(0, 255, 0))

        if a.video:
            if vw is None:
                vw = cv2.VideoWriter(a.video, cv2.VideoWriter_fourcc(*"mp4v"), 30,
                                     (img.shape[1], img.shape[0]))
            vw.write(vis)
        if not a.no_window:
            cv2.imshow(WIN, vis)
            if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                return "quit"
        return True


    if a.live:
        # 实时模式：Blender 只启一次持续渲染，外部命令只启一次、边收帧边写 dets_live
        live_cmd = ext_cmd.replace("{frames}", fdir).replace("{out}", out)
        env = os.environ.copy()
        env["RM_SIM_LIVE"] = "1"
        env["RM_SIM_LIVE_FRAMES"] = str(max(0, a.frames))
        env.setdefault("PYTHONUNBUFFERED", "1")
        print("实时模式：Blender 持续渲染 + 外部检测流（--batch 忽略；%s）" % (
            "跑满 %d 帧后结束" % a.frames if a.frames > 0 else "一直跑到 ESC/Q 或 Ctrl+C"))
        print("实时外部框架：%s" % live_cmd)
        t_live_start = time.time()
        log = open(os.path.join(out, "render.log"), "wb")
        try:
            bridge_proc = _track_proc(subprocess.Popen(live_cmd, shell=True, cwd=ROOT, env=env))
            bcmd = [blender, "--background", "--factory-startup",
                    "--python", os.path.join(HERE, "scene.py"), "--",
                    "--motion", a.motion, "--speed", str(a.speed),
                    "--frames", str(max(0, a.frames)), "--dist", str(a.dist),
                    "--width", str(a.width), "--height", str(a.height),
                    "--blur", str(a.blur), "--light-hz", str(a.light_hz),
                    "--engine", a.engine, "--samples", str(a.samples),
                    "--t0", str(t0), "--out", out, "--live"]
            if a.rebuild:
                bcmd.append("--rebuild")
            if a.armor_model:
                bcmd += ["--armor-model", a.armor_model]
            bcmd += ["--cache", cache]
            if save_cache:
                bcmd.append("--save-cache")
            blender_proc = _track_proc(subprocess.Popen(bcmd, stdout=log, stderr=subprocess.STDOUT))
            print("Blender 启动中（PID %d），桥接进程 PID %d；等第一帧检测结果回来就开窗口…"
                  % (blender_proc.pid, bridge_proc.pid))
            ext_source = _LiveDets(ldir)
            shown = -1
            blender_rc = None
            bridge_rc = None
            last_wait_note = time.time()
            while True:
                # 把已经同时有 png + gt + dets_live 的帧按顺序立即处理掉
                while True:
                    nxt = shown + 1
                    if a.frames > 0 and nxt >= a.frames:
                        break
                    if not (os.path.exists(os.path.join(fdir, "frame_%06d.png" % nxt)) and
                            os.path.exists(os.path.join(gdir, "frame_%06d.json" % nxt)) and
                            os.path.exists(os.path.join(ldir, "frame_%06d.json" % nxt))):
                        break
                    shown = nxt
                    r = process_frame(shown, t_live_start)
                    if r == "quit":
                        print("实时模式：按了 ESC/Q，退出（已显示 %d 帧）" % total_shown)
                        _kill_child()
                        if log is not None and not log.closed:
                            log.close()
                        return finish(st, vw, a, wait_key=False)
                if a.frames > 0 and shown >= a.frames - 1:
                    break
                if blender_proc.poll() is not None and blender_rc is None:
                    blender_rc = blender_proc.returncode
                if bridge_proc.poll() is not None and bridge_rc is None:
                    bridge_rc = bridge_proc.returncode
                if blender_rc is not None:
                    if blender_rc != 0:
                        raise RuntimeError("Blender 异常退出（code %d），已显示 %d 帧；看 %s"
                                           % (blender_rc, total_shown, os.path.join(out, "render.log")))
                    if a.frames <= 0:
                        raise RuntimeError("Blender 无限模式意外退出（code 0），已显示 %d 帧" % total_shown)
                if bridge_rc is not None:
                    if bridge_rc != 0:
                        raise RuntimeError("外部检测进程异常退出（code %d），已显示 %d 帧"
                                           % (bridge_rc, total_shown))
                    if a.frames <= 0:
                        raise RuntimeError("外部检测进程无限模式意外退出（code 0），已显示 %d 帧" % total_shown)
                if blender_rc is not None and bridge_rc is not None and shown < a.frames - 1:
                    raise RuntimeError("Blender 和外部检测进程都已退出，只处理了 %d/%d 帧"
                                       % (total_shown, a.frames))
                # 没有新帧：等几 ms；窗口已经出现时顺手响应 ESC/Q
                if not a.no_window and total_shown > 0:
                    if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                        print("实时模式：按了 ESC/Q，退出（已显示 %d 帧）" % total_shown)
                        _kill_child()
                        if log is not None and not log.closed:
                            log.close()
                        return finish(st, vw, a, wait_key=False)
                now = time.time()
                if total_shown == 0 and now - last_wait_note > 5.0:
                    last_wait_note = now
                    print("等待第一帧检测结果…已等 %.0f s（Blender %s，桥接 %s）" % (
                        now - t_live_start,
                        "运行中" if blender_proc.poll() is None else "已退出",
                        "运行中" if bridge_proc.poll() is None else "已退出"))
                time.sleep(0.003)
            # 有限帧全部处理完
            el = time.time() - t_live_start
            print("实时模式：%d 帧全部处理完，用时 %.1f s（%.1f fps）" % (
                total_shown, el, total_shown / max(0.1, el)))
            for p in (bridge_proc, blender_proc):
                if p is not None and p.poll() is None:
                    try:
                        p.wait(timeout=2.0)
                    except Exception:
                        pass
            _kill_child()
            if log is not None and not log.closed:
                log.close()
            return finish(st, vw, a)
        except KeyboardInterrupt:
            print("\n实时模式：收到 Ctrl+C，清理 Blender 和桥接进程…")
            _kill_child()
            if log is not None and not log.closed:
                log.close()
            try:
                finish(st, vw, a, wait_key=False)
            except Exception:
                pass
            return 130
        except Exception as e:
            print("实时模式出错：%s" % e)
            _kill_child()
            if log is not None and not log.closed:
                log.close()
            return 1


    while True:
        batch_no += 1
        # --frames 给了个数就别再让 Blender 闷头渲满 --batch 帧：
        # 以前 --frames 6 也要等 2000 帧渲完才退出。
        if a.frames > 0:
            n_frames = max(1, min(a.batch, a.frames - total_shown))
        else:
            n_frames = a.batch
        cmd = [blender, "--background", "--factory-startup",
               "--python", os.path.join(HERE, "scene.py"), "--",
               "--motion", a.motion, "--speed", str(a.speed),
               "--frames", str(n_frames), "--dist", str(a.dist),
               "--width", str(a.width), "--height", str(a.height),
               "--blur", str(a.blur), "--light-hz", str(a.light_hz),
               "--engine", a.engine, "--samples", str(a.samples),
               "--t0", str(t0), "--out", out]
        if a.rebuild:
            cmd.append("--rebuild")
        if a.armor_model:
            cmd += ["--armor-model", a.armor_model]
        cmd += ["--cache", cache]
        if save_cache:
            cmd.append("--save-cache")
        log = open(os.path.join(out, "render.log"), "wb")
        proc = _track_proc(subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT))
        save_cache = False

        shown = -1
        t_batch = time.time()
        if ext_cmd:
            # 外部框架走**文件协议**：先把整批渲完，再让它跑，最后读 dets.json 回放
            while proc.poll() is None:
                time.sleep(0.05)
            log.close()
            _kill_child()
            proc = None
            ext_dets = run_external(ext_cmd, fdir, out)
            ext_source = ext_dets
        while True:
            nxt = None
            for i in range(shown + 1, n_frames):
                if os.path.exists(os.path.join(fdir, "frame_%06d.png" % i)) and \
                   os.path.exists(os.path.join(gdir, "frame_%06d.json" % i)):
                    nxt = i
                    break
            if nxt is None:
                if proc is None or proc.poll() is not None:
                    break
                time.sleep(0.01)
                continue
            shown = nxt
            r = process_frame(shown, t_batch)
            if r == "quit":
                _kill_child()
                if log is not None and not log.closed:
                    log.close()
                return finish(st, vw, a)
        # 批次结束
        if log is not None and not log.closed:
            log.close()
        _kill_child()
        t0 += n_frames / 30.0
        if a.frames > 0 and total_shown >= a.frames:
            break
        print("批 %d 完成（累计 %d 帧，%.1f 秒）" % (batch_no, total_shown,
                                                time.time() - t_batch))
    return finish(st, vw, a)


def finish(st, vw, a, wait_key=True):
    if vw is not None:
        vw.release()
        print("视频 → %s" % a.video)
    print("\n===== 结果 =====")
    print("原始检出 %d -> 尺寸过滤后 %d（剔了 %d）"
          % (st["n_raw"], st["n_raw"] - sum(st["rej"].values()), sum(st["rej"].values())))
    if st["rej"]:
        for k, v in sorted(st["rej"].items()):
            print("   %-12s %d" % (filt.REJECT_NAME.get(k, k), v))
    print("匹配 %d / 真值 %d" % (st["n_hit"], st["n_gt"]))
    if st["cerr"]:
        print("角点误差 %.1f px" % float(np.mean(st["cerr"])))
    if st["derr"]:
        print("距离误差 %+.0f mm" % (float(np.mean(st["derr"])) * 1000))
    if st["miss"]:
        print("预测弹点误差 %.0f mm（弹着点 vs 那一刻板的真实位置）"
              % (float(np.mean(st["miss"])) * 1000))
    if not a.no_window:
        if wait_key:
            print("\n窗口保持打开，按 ESC 或 Q 关闭。")
            while True:
                if cv2.waitKey(50) & 0xFF in (27, ord("q")):
                    break
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())
