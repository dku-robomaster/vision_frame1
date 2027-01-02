"""viewer.py —— PC 端监看：解压 Jetson 的压缩画面，用 cmd 16 的数值坐标重画清晰矢量叠加

配合 Jetson 的 **`--mode test` / `--mode stream`（监看画面开启时）** 用：
  · cmd 17 `debug_image`：JPEG 底图（720 宽左右，压缩后细节会糊）；
  · cmd 16 `debug_frame`：数值状态 + 逐检测四角点 + 绿环/红十字/预测点像素坐标 + 原图尺寸。
本程序把 JPEG 只当底图：检测框、四角点、类别标签（BS/RS…）、红十字、绿环、HIT/DROP 文字
全部按数值坐标乘 `底图宽高 / 原图宽高` 后用 OpenCV 矢量重画（LINE_AA 抗锯齿），
所以底图再糊，辅助标记和文字依然清晰，坐标仍来自 Jetson 的解算结果而不是 PC 端重新识别。

数值帧和图像帧按 Jetson 的 `ts_ms` 配对（取时间差最近的一帧，默认容差 150 ms），
不会把晚到的数值硬画到旧图上。Jetson 打开 `transport.debug.clean_base: true` 时
（cmd16.marks_valid bit3）图像帧是无叠加底图，PC 重画后没有旧叠加重影；开关关闭或旧固件
（VER 4 帧）也能用，只是底图上会残留一份 Jetson 画好又压糊的旧标记。旧 VER 4 数值帧
没有 img_w/img_h，会按 720 宽 4:3 → 1440×1080 推断并继续解析变长 det 记录。

用法：
    # ① UDP 直连（推荐：带宽够，不像串口那样堵）
    python pc/monitor/viewer.py --udp 5600

    # ② 回放录下来的字节流
    python pc/monitor/viewer.py --file pc\\out\\debug.bin

    # ③ 串口
    python pc/monitor/viewer.py --serial COM7 --baud 460800

按键：ESC/Q 退出　空格 暂停/继续　S 存当前画面（清晰矢量版）到 pc/out/viewer/　+/- 缩放
"""
import argparse
from collections import deque
import math
import os
import select
import socket
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "protocol"))
ROOT = os.path.dirname(os.path.dirname(HERE))
SAVE_DIR = os.path.join(ROOT, "pc", "out", "viewer")
import cv2  # noqa: E402
import numpy as np  # noqa: E402
import proto  # noqa: E402

# ---- 快速 CRC16（只在本进程内替换 proto.crc16_ccitt_false，不改协议/其它进程） ----
# proto 的逐位实现每字节循环 8 次；一个 ~21KB 的图包纯 Python 要 9-15ms，
# 25fps 下每 40ms 就吃掉四分之一主循环预算，抖动时直接把显示节拍挤掉。
# 查表版结果逐位一致（CCITT-FALSE: poly 0x1021, init 0xFFFF, 不反射, xorout 0），
# 导入时先用标准校验值和一个 257 字节样本和原实现比对，一致才替换。
def _build_crc16_table():
    table = []
    for i in range(256):
        crc = i << 8
        for _ in range(8):
            if crc & 0x8000:
                crc = ((crc << 1) ^ 0x1021) & 0xFFFF
            else:
                crc = (crc << 1) & 0xFFFF
        table.append(crc)
    return tuple(table)


_CRC16_TABLE = _build_crc16_table()


def crc16_ccitt_false_fast(data):
    """CRC16/CCITT-FALSE 查表版，输出与 proto.crc16_ccitt_false 一致。"""
    crc = 0xFFFF
    table = _CRC16_TABLE
    for b in data:
        crc = ((crc << 8) & 0xFFFF) ^ table[((crc >> 8) ^ b) & 0xFF]
    return crc


_ORIG_CRC16 = proto.crc16_ccitt_false


def install_fast_crc():
    """校验无误后把 proto.crc16_ccitt_false 换成本进程内的查表版；返回是否已安装。"""
    if proto.crc16_ccitt_false is crc16_ccitt_false_fast:
        return True
    probe = bytes(range(256)) + b"123456789"
    if (crc16_ccitt_false_fast(b"123456789") == 0x29B1
            and crc16_ccitt_false_fast(probe) == _ORIG_CRC16(probe)):
        proto.crc16_ccitt_false = crc16_ccitt_false_fast
        return True
    return False


FAST_CRC = install_fast_crc()

# 与 jetson/include/types.h 的 kClassNames 保持一致（0..6 蓝方，7..13 红方）
CLASS_NAMES = ["B1", "B2", "B3", "B4", "B5", "BO", "BS",
               "R1", "R2", "R3", "R4", "R5", "RO", "RS"]

# debug_frame.marks_valid 位定义（protocol.yaml VER 5）
MARK_DROP = 0x01
MARK_AIM = 0x02
MARK_TARGET = 0x04
MARK_CLEAN_BASE = 0x08

DEFAULT_MAX_SYNC_MS = 150.0
# 显示上限（最小显示间隔 = 1/render_hz）。新图到达就画，只受这个上限约束；
# 不再用固定节拍去和 25fps 图流对相位，避免"晚到一点就错过整拍、旧图被覆盖"。
DEFAULT_RENDER_HZ = 35.0
# 窗口固定逻辑尺寸（scale=1.0）。OpenCV 默认 WINDOW_AUTOSIZE 会在 640×480 与
# 512×384（Jetson 压缩回退帧）之间自动改窗口大小；首次显示显式建 WINDOW_NORMAL
# 并 resizeWindow 一次，之后只在用户 +/- 缩放时再调整。
WINDOW_BASE_W = 640
WINDOW_BASE_H = 480
IDLE_NUM_REFRESH_S = 0.12
UDP_RCVBUF_BYTES = 16 * 1024 * 1024
MAX_RECV_BATCH = 64

# BGR
COL_BOX = (0, 255, 255)        # 黄框
COL_CORNER = (0, 0, 255)       # 四角红点
COL_HIT = (60, 255, 60)        # 绿环 / HIT
COL_DROP = (70, 70, 255)       # 红十字 / DROP
COL_TARGET = (255, 255, 0)     # 预测点 TGT（青）
COL_TEXT = (120, 255, 120)     # 状态面板正文
COL_WARN = (0, 200, 255)       # 状态面板告警
COL_PANEL_BG = (14, 18, 14)
COL_PANEL_EDGE = (55, 105, 55)
COL_PILL_BG = (16, 16, 16)
FONT = cv2.FONT_HERSHEY_SIMPLEX


# ================================================================ 小工具

def _finite(v, default=None):
    try:
        f = float(v)
    except (TypeError, ValueError):
        return default
    return f if math.isfinite(f) else default


def _ts_diff_ms(a, b):
    """u32 毫秒时钟的带符号差 a - b（处理 49 天回绕）。"""
    return ((int(a) - int(b) + 0x80000000) & 0xFFFFFFFF) - 0x80000000


def _rate(times):
    """从一段时间戳（ms）估算帧率；样本不足或时间不前进返回 None。"""
    ts = [float(t) for t in times if t is not None]
    if len(ts) < 2:
        return None
    span = ts[-1] - ts[0]
    if span <= 0:
        return None
    return (len(ts) - 1) * 1000.0 / span


def infer_source_size(state, out_w, out_h):
    """数值坐标所在的原始画面尺寸。

    返回 (src_w, src_h, guessed)。新固件（VER 5）直接读 img_w/img_h；
    旧固件没有这两个字段时按部署默认推断：720×540 的 4:3 底图来自 1440×1080 原图，
    其余按底图尺寸 1:1。guessed=True 仅用于状态栏提示。
    """
    iw = _finite(state.get("img_w") if state else None, 0.0) or 0.0
    ih = _finite(state.get("img_h") if state else None, 0.0) or 0.0
    if iw >= 16 and ih >= 16:
        return int(round(iw)), int(round(ih)), False
    if out_w >= 700 and out_h > 0 and abs(out_w / float(out_h) - 4.0 / 3.0) < 0.03:
        return 1440, 1080, True
    return out_w, out_h, True


def mark_flags_for(state, src_w, src_h):
    """返回有效的 marks_valid 位（旧 VER 4 帧没有该字段，按坐标是否非零推断）。"""
    if not state:
        return 0
    mode = int(_finite(state.get("mode"), 2) or 0)
    valid = int(_finite(state.get("valid"), 0) or 0)
    if "marks_valid" in state:
        flags = int(_finite(state.get("marks_valid"), 0) or 0) & 0xFF
        if mode == 0 or valid == 0:
            flags &= ~(MARK_DROP | MARK_AIM | MARK_TARGET)
        return flags
    # 旧 VER 4：只有 valid && mode!=0 才填标记；未填时 px 保持 0
    if mode == 0 or valid == 0:
        return 0
    flags = 0
    for bit, name in ((MARK_DROP, "drop_px"), (MARK_AIM, "aim_px"), (MARK_TARGET, "target_px")):
        px = _finite(state.get(name + "_x"))
        py = _finite(state.get(name + "_y"))
        if px is None or py is None:
            continue
        if abs(px) + abs(py) < 1e-6:
            continue
        if -2 * src_w <= px <= 3 * src_w and -2 * src_h <= py <= 3 * src_h:
            flags |= bit
    return flags


# ================================================================ 矢量绘制

def _draw_pill_label(img, text, x, y, color, font_scale=0.5, thickness=1,
                     pad_x=5, pad_y=3, bg=COL_PILL_BG, avoid=None, fallback=None):
    """深色底 + 彩色字的标签，自动夹在画面内；和 avoid 矩形重叠时改用 fallback 位置。"""
    h, w = img.shape[:2]
    if not text:
        return (0, 0, 0, 0)
    (tw, th), base = cv2.getTextSize(text, FONT, font_scale, thickness)
    box_w = tw + 2 * pad_x
    box_h = th + base + 2 * pad_y

    def _clamp(px, py):
        px = max(2, min(int(round(px)), max(2, w - box_w - 2)))
        py = max(2, min(int(round(py)), max(2, h - box_h - 2)))
        return px, py

    x, y = _clamp(x, y)
    if avoid is not None and fallback is not None:
        ax0, ay0, ax1, ay1 = avoid
        if x < ax1 and x + box_w > ax0 and y < ay1 and y + box_h > ay0:
            x, y = _clamp(fallback[0], fallback[1])
    x2 = min(w - 1, x + box_w - 1)
    y2 = min(h - 1, y + box_h - 1)
    cv2.rectangle(img, (x, y), (x2, y2), bg, -1)
    cv2.rectangle(img, (x, y), (x2, y2), color, 1, cv2.LINE_AA)
    cv2.putText(img, text, (x + pad_x, y + pad_y + th), FONT, font_scale,
                color, thickness, cv2.LINE_AA)
    return (x, y, box_w, box_h)


def _panel_geom(w, h, lines, *, x=8, y=8, font_scale=None, line_h=None):
    """状态面板的几何信息：x0,y0,x1,y1,font_scale,line_h,pad_x,pad_y,items。"""
    if not lines:
        return None
    ui = max(0.72, min(1.35, w / 720.0))
    if font_scale is None:
        font_scale = 0.46 * ui
    if line_h is None:
        line_h = int(round(20 * ui))
    pad_x = max(4, int(round(8 * ui)))
    pad_y = max(3, int(round(5 * ui)))
    items = []
    max_w = 0
    for ln in lines:
        if isinstance(ln, (tuple, list)):
            text, color = ln[0], ln[1]
        else:
            text, color = ln, COL_TEXT
        (tw, th), _ = cv2.getTextSize(text, FONT, font_scale, 1)
        max_w = max(max_w, tw)
        items.append((text, color, th))
    pw = min(w - 2 * x, max_w + 2 * pad_x) if w > 2 * x + 8 else w
    ph = min(h - 2 * y, len(items) * line_h + 2 * pad_y) if h > 2 * y + 8 else h
    x0, y0 = max(0, min(x, w - 1)), max(0, min(y, h - 1))
    x1, y1 = min(w, x0 + pw), min(h, y0 + ph)
    return x0, y0, x1, y1, font_scale, line_h, pad_x, pad_y, items


def _draw_text_panel(img, lines, *, x=8, y=8, font_scale=None, line_h=None,
                     bg=COL_PANEL_BG, border=COL_PANEL_EDGE, alpha=0.74):
    """左上角半透明状态面板。lines 为 str 或 (str, color)。返回面板矩形 (x0,y0,x1,y1)。"""
    h, w = img.shape[:2]
    geom = _panel_geom(w, h, lines, x=x, y=y, font_scale=font_scale, line_h=line_h)
    if geom is None:
        return None
    x0, y0, x1, y1, font_scale, line_h, pad_x, pad_y, items = geom
    if x1 <= x0 or y1 <= y0:
        return None
    roi = img[y0:y1, x0:x1]
    if alpha < 1.0:
        fill = np.full_like(roi, bg)
        roi[:] = cv2.addWeighted(roi, 1.0 - alpha, fill, alpha, 0.0)
    else:
        roi[:] = bg
    cv2.rectangle(img, (x0, y0), (x1 - 1, y1 - 1), border, 1, cv2.LINE_AA)
    for i, (text, color, th) in enumerate(items):
        ty = y0 + pad_y + th + i * line_h
        if ty >= y1 - 1:
            break
        tx = x0 + pad_x
        cv2.putText(img, text, (tx, ty), FONT, font_scale, color, 1, cv2.LINE_AA)
    return (x0, y0, x1, y1)


def _draw_detections(canvas, dets, sx, sy, ui, avoid=None):
    w, h = canvas.shape[1], canvas.shape[0]
    fs = max(0.42, 0.52 * ui)
    pad_x = max(4, int(round(5 * ui)))
    pad_y = max(2, int(round(3 * ui)))
    r_halo = max(3, int(round(4 * ui)))
    r_dot = max(2, int(round(3 * ui)))
    for d in dets or []:
        coords = []
        ok = True
        for k in ("x1", "y1", "x2", "y2", "x3", "y3", "x4", "y4"):
            v = _finite(d.get(k))
            if v is None:
                ok = False
                break
            coords.append(v)
        if not ok:
            continue
        xs = [coords[0] * sx, coords[2] * sx, coords[4] * sx, coords[6] * sx]
        ys = [coords[1] * sy, coords[3] * sy, coords[5] * sy, coords[7] * sy]
        if max(xs) < 0 or min(xs) > w or max(ys) < 0 or min(ys) > h:
            continue
        if max(abs(v) for v in xs + ys) > 1.0e6:
            continue
        pts = [(int(round(xs[i])), int(round(ys[i]))) for i in range(4)]
        poly = np.array(pts, np.int32).reshape(-1, 1, 2)
        cv2.polylines(canvas, [poly], True, COL_BOX, 2, cv2.LINE_AA)
        for p in pts:
            cv2.circle(canvas, p, r_halo, (0, 0, 0), -1, cv2.LINE_AA)
            cv2.circle(canvas, p, r_dot, COL_CORNER, -1, cv2.LINE_AA)
        cid = int(_finite(d.get("class_id"), -1))
        name = CLASS_NAMES[cid] if 0 <= cid < len(CLASS_NAMES) else "C%d" % cid
        conf = _finite(d.get("conf"))
        label = name if conf is None or conf <= 0 else "%s %.2f" % (name, conf)
        left = min(xs)
        top = min(ys)
        (tw, th), base = cv2.getTextSize(label, FONT, fs, 1)
        lh = th + base + 2 * pad_y
        ly = top - lh - 4
        if ly < 2:
            ly = max(ys) + 4
        # 默认在框上方；上方被裁或撞到左上角状态面板时改放框下方
        _draw_pill_label(canvas, label, left, ly, COL_BOX, font_scale=fs,
                         thickness=1, pad_x=pad_x, pad_y=pad_y,
                         avoid=avoid, fallback=(left, max(ys) + 4))


def _in_frame(x, y, w, h, margin=0.0):
    return (0.0 - margin) <= x <= (w - 1 + margin) and (0.0 - margin) <= y <= (h - 1 + margin)


def _draw_marks(canvas, state, flags, sx, sy, ui, avoid=None):
    w, h = canvas.shape[1], canvas.shape[0]
    fs = max(0.42, 0.50 * ui)
    pad_x = max(4, int(round(5 * ui)))
    pad_y = max(2, int(round(3 * ui)))

    def _mark_xy(name):
        px = _finite(state.get(name + "_px_x"))
        py = _finite(state.get(name + "_px_y"))
        if px is None or py is None:
            return None
        x, y = px * sx, py * sy
        return (x, y) if _in_frame(x, y, w, h) else None

    aim_xy = _mark_xy("aim") if (flags & MARK_AIM) else None
    drop_xy = _mark_xy("drop") if (flags & MARK_DROP) else None
    target_xy = _mark_xy("target") if (flags & MARK_TARGET) else None
    # 预测点与绿环/红十字几乎重合时不再另画（否则会在环里多一个挤在一起的菱形）
    distinct_target = target_xy is not None
    if distinct_target:
        for ref in (aim_xy, drop_xy):
            if ref is not None and math.hypot(target_xy[0] - ref[0], target_xy[1] - ref[1]) < 15 * ui:
                distinct_target = False

    if distinct_target:
        x, y = target_xy
        r = max(4, int(round(5.5 * ui)))
        ix, iy = int(round(x)), int(round(y))
        diamond = np.array([(ix, iy - r), (ix + r, iy), (ix, iy + r), (ix - r, iy)],
                           np.int32).reshape(-1, 1, 2)
        cv2.polylines(canvas, [diamond], True, (0, 0, 0), 5, cv2.LINE_AA)
        cv2.polylines(canvas, [diamond], True, COL_TARGET, 2, cv2.LINE_AA)
        _draw_pill_label(canvas, "TGT", x + 8 * ui, y + 4 * ui, COL_TARGET,
                         font_scale=fs, thickness=1, pad_x=pad_x, pad_y=pad_y,
                         avoid=avoid, fallback=(x - 42 * ui, y - 9 * ui))

    if aim_xy is not None:
        x, y = aim_xy
        r = max(8, int(round(12 * ui)))
        ix, iy = int(round(x)), int(round(y))
        # 深色描边 + 亮绿环，亮/暗背景上都清楚
        cv2.circle(canvas, (ix, iy), r + 1, (0, 0, 0), 5, cv2.LINE_AA)
        cv2.circle(canvas, (ix, iy), r, COL_HIT, 2, cv2.LINE_AA)
        tick = max(3, int(round(4 * ui)))           # 环心小十字
        cv2.line(canvas, (ix - tick, iy), (ix + tick, iy), COL_HIT, 1, cv2.LINE_AA)
        cv2.line(canvas, (ix, iy - tick), (ix, iy + tick), COL_HIT, 1, cv2.LINE_AA)
        ready = int(_finite(state.get("fire_ready"), 0) or 0) == 1
        txt = "HIT READY" if ready else "HIT"
        _draw_pill_label(canvas, txt, ix + r + 4, iy - r - 16 * ui, COL_HIT,
                         font_scale=fs, thickness=1, pad_x=pad_x, pad_y=pad_y,
                         avoid=avoid, fallback=(ix + r + 4, iy + r + 2))

    if drop_xy is not None:
        x, y = drop_xy
        arm = max(9, int(round(11 * ui)))
        ix, iy = int(round(x)), int(round(y))
        # 红十字画在绿环之上：两个点几乎重合时两边都看得见
        cv2.line(canvas, (ix - arm, iy), (ix + arm, iy), (0, 0, 0), 5, cv2.LINE_AA)
        cv2.line(canvas, (ix, iy - arm), (ix, iy + arm), (0, 0, 0), 5, cv2.LINE_AA)
        cv2.line(canvas, (ix - arm, iy), (ix + arm, iy), COL_DROP, 3, cv2.LINE_AA)
        cv2.line(canvas, (ix, iy - arm), (ix, iy + arm), COL_DROP, 3, cv2.LINE_AA)
        dm = _finite(state.get("drop_m"))
        txt = "DROP %.2fm" % dm if dm is not None else "DROP"
        _draw_pill_label(canvas, txt, ix + arm + 4, iy + max(4, int(round(6 * ui))),
                         COL_DROP, font_scale=fs, thickness=1, pad_x=pad_x, pad_y=pad_y,
                         avoid=avoid, fallback=(ix + arm + 4, iy - arm - 24 * ui))


def _draw_paused(canvas, ui):
    text = "PAUSED"
    fs = max(0.6, 0.8 * ui)
    (tw, th), base = cv2.getTextSize(text, FONT, fs, 2)
    x = canvas.shape[1] - tw - 22
    y = 8
    _draw_pill_label(canvas, text, x, y, (0, 200, 255), font_scale=fs, thickness=2,
                     pad_x=8, pad_y=4, bg=COL_PANEL_BG)


def render_overlay(img, state, *, status_lines=None, paused=False):
    """只做矢量叠加（不改原图），返回新画布。

    img: 解压后的 BGR 底图（任意分辨率）。
    state: 一帧 debug_frame 的字典（含 dets 列表），None 表示没有配对数值帧。
    """
    canvas = img.copy()
    h, w = canvas.shape[:2]
    avoid = None
    if status_lines:
        geom = _panel_geom(w, h, status_lines)
        if geom is not None:
            avoid = (geom[0], geom[1], geom[2], geom[3])
        # 面板先画：它是底层的 HUD；检测标签会避让，瞄准标记允许画在它上面（不能被状态栏挡住）
        _draw_text_panel(canvas, status_lines)
    if state:
        src_w, src_h, _ = infer_source_size(state, w, h)
        sx = w / float(max(1, src_w))
        sy = h / float(max(1, src_h))
        ui = max(0.72, min(1.35, w / 720.0))
        _draw_detections(canvas, state.get("dets") or [], sx, sy, ui, avoid=avoid)
        flags = mark_flags_for(state, src_w, src_h)
        # 旧帧没有 marks_valid bit3：按底图是旧式带叠加图处理
        _draw_marks(canvas, state, flags, sx, sy, ui, avoid=avoid)
    if paused:
        ui = max(0.72, min(1.35, w / 720.0))
        _draw_paused(canvas, ui)
    return canvas


# ================================================================ 录像

class VideoRecorder:
    """把收到的画面按帧时间戳写成视频，时间戳间隔不均匀时补重复帧保持时长。"""

    def __init__(self, path, fps=20.0):
        self.path = path
        self.fps = max(1.0, float(fps))
        self.vw = None
        self.size = None
        self.t0 = None
        self.last_t = None
        self.last_img = None
        self.written = 0
        self.frames_in = 0
        self.failed = False

    def add(self, img, ts_ms=None):
        if img is None or self.failed:
            return
        h, w = img.shape[:2]
        now = float(ts_ms) if ts_ms else time.monotonic() * 1000.0
        if self.vw is None:
            d = os.path.dirname(self.path)
            if d:
                os.makedirs(d, exist_ok=True)
            fourcc = cv2.VideoWriter_fourcc(*("MJPG" if self.path.lower().endswith(".avi") else "mp4v"))
            vw = cv2.VideoWriter(self.path, fourcc, self.fps, (w, h))
            if not vw.isOpened():
                self.failed = True
                print("[viewer] 录像失败：打不开输出文件或编码器（%s）" % self.path)
                return
            self.vw = vw
            self.size = (w, h)
            self.t0 = now
            self.last_t = now
            self.last_img = img
            self.vw.write(img)
            self.written = 1
            self.frames_in = 1
            return
        if (w, h) != self.size:
            img = cv2.resize(img, self.size, interpolation=cv2.INTER_AREA)
        t = now
        if t < self.last_t:
            t = self.last_t + 1000.0 / self.fps
        target = int(round((t - self.t0) * self.fps / 1000.0))
        # 超过 2 秒没有新画面就重新对时，避免卡顿或暂停后补出成百上千张重复帧
        if target - self.written > int(self.fps * 2):
            self.t0 = t - self.written * 1000.0 / self.fps
            target = self.written
        while self.written < target:
            self.vw.write(self.last_img)
            self.written += 1
        self.vw.write(img)
        self.written += 1
        self.last_img = img
        self.last_t = t
        self.frames_in += 1

    def close(self):
        if self.vw is not None:
            self.vw.release()
            self.vw = None
            print("[viewer] 录像已保存：%s（收到 %d 帧画面，写入 %d 帧，%.1f fps）"
                  % (self.path, self.frames_in, self.written, self.fps))
        elif not self.failed:
            print("[viewer] 未收到任何画面帧，录像文件未生成：%s" % self.path)


# ================================================================ Viewer

class Viewer:
    def __init__(self, prot, win="RM vision", scale=1.0, record_path="", record_fps=20.0,
                 max_sync_ms=DEFAULT_MAX_SYNC_MS, render_hz=DEFAULT_RENDER_HZ):
        self.prot = prot
        self.win = win
        self.scale = scale
        self._win_created = False
        self._win_resize_pending = True
        self.recorder = VideoRecorder(record_path, record_fps) if record_path else None
        self.decoder = proto.Decoder(prot)
        self.paused = False
        self.last_img = None
        self.last_img_meta = {}
        # 收包与显示解耦：JPEG 先放进 pending_img，到显示节拍才解码/重绘/imshow。
        # 新图覆盖旧图（只保留最新一帧），数值帧只更新状态缓存。
        self.pending_img = None
        self.render_hz = max(1.0, float(render_hz))
        self.render_interval = 1.0 / self.render_hz
        self._dirty = False
        self.last_render_t = None
        self.last_img_drawn_t = None
        self.last_rendered = None
        self.status = {}
        self.data_cache = deque(maxlen=96)      # [{"ts_ms": int, "state": {...}}]
        self.n_img = 0
        self.n_img_drawn = 0
        self.n_img_skipped = 0
        self.n_data = 0
        self.save_idx = 0
        self.t0 = time.time()
        self.t0_mono = time.monotonic()
        self.n_raw = 0
        self.gui_ok = True
        self.max_sync_ms = float(max_sync_ms)
        self.img_ts_hist = deque(maxlen=20)
        self.data_ts_hist = deque(maxlen=50)
        self.last_sync_dt = None
        self.n_frames_rendered = 0
        self.display_times = deque(maxlen=512)
        self.draw_times = deque(maxlen=512)
        self.img_arrival_times = deque(maxlen=64)   # 本机单调钟：图包到达时刻
        self.queue_hist = deque(maxlen=2048)        # 每张已显示新图的入队→显示 ms
        self.feed_calls = 0
        self.feed_ms_total = 0.0
        self.feed_ms_max = 0.0
        self.render_ms_total = 0.0
        self.render_ms_max = 0.0
        self.last_render_ms = 0.0
        self.decode_ms_total = 0.0
        self.decode_ms_max = 0.0
        self.last_decode_ms = 0.0
        self.last_img_queue_ms = 0.0
        self.img_queue_ms_total = 0.0
        self.img_queue_ms_max = 0.0

    # -- 数值帧与图像帧配对 --
    def state_for_image(self, img_ts):
        """取 ts_ms 最接近图像帧的那条 debug_frame；超出容差返回 (None, 最近差值)。"""
        if not self.data_cache:
            return None, None
        if img_ts is None:
            return None, None
        best = min(self.data_cache, key=lambda e: abs(_ts_diff_ms(e["ts_ms"], img_ts)))
        dt = _ts_diff_ms(best["ts_ms"], img_ts)
        if abs(dt) > self.max_sync_ms:
            return None, dt
        return best["state"], dt

    def _status_lines(self, state, sync_dt, img_w, img_h):
        fif = _rate(self.img_ts_hist)
        fda = _rate(self.data_ts_hist)
        farr = _rate(list(self.img_arrival_times)[-25:])
        fdisp = _rate(list(self.display_times)[-25:])
        perf = "disp %s  recv %s  lag %s  skip %d" % (
            ("%.1ffps" % fdisp) if fdisp else "-",
            ("%.1ffps" % farr) if farr else "-",
            ("%.1fms" % self.last_img_queue_ms) if self.n_img_drawn else "-",
            self.n_img_skipped)
        lines = []
        if state is not None:
            s = state
            def g(k, d=0.0):
                return _finite(s.get(k), d)
            sync_txt = "%+dms" % int(round(sync_dt)) if sync_dt is not None else "n/a"
            line1 = "yaw %+.2f  pitch %+.2f  d %.2fm  fly %.1fms  om %+.1f" % (
                g("yaw_deg"), g("pitch_deg"), g("distance"), g("flight_ms"), g("omega_deg_s"))
            line2 = "valid %d  ready %d  mode %d  det %d  seq %d  sync %s" % (
                int(g("valid")), int(g("fire_ready")), int(g("mode")),
                len(s.get("dets") or []), int(g("seq")), sync_txt)
            src_w, src_h, guessed = infer_source_size(s, img_w, img_h)
            flags = int(g("marks_valid")) if "marks_valid" in s else 0
            base = "clean" if (flags & MARK_CLEAN_BASE) else "baked"
            line3 = "%dx%d <- %dx%d%s  img %s  num %s  base %s" % (
                img_w, img_h, src_w, src_h, "(guess)" if guessed else "",
                ("%.1ffps" % fif) if fif else "-",
                ("%.1ffps" % fda) if fda else "-", base)
            lines.append((perf, COL_TEXT))
            lines.append((line1, COL_TEXT))
            lines.append((line2, COL_TEXT))
            lines.append((line3, COL_WARN if guessed else COL_TEXT))
            return lines
        # 没有配上的数值帧
        if sync_dt is not None:
            line1 = "NO SYNC: nearest debug_frame %+dms (> %.0fms)" % (int(round(sync_dt)), self.max_sync_ms)
        else:
            line1 = "waiting for matching debug_frame (cmd 16)"
        line2 = "%dx%d  img %s  num %s  base unknown" % (
            img_w, img_h, ("%.1ffps" % fif) if fif else "-", ("%.1ffps" % fda) if fda else "-")
        return [(perf, COL_TEXT), (line1, COL_WARN), (line2, COL_WARN)]

    def _compose(self, state, sync_dt, *, paused=False, img=None):
        base = self.last_img if img is None else img
        img_h, img_w = base.shape[:2]
        lines = self._status_lines(state, sync_dt, img_w, img_h)
        return render_overlay(base, state, status_lines=lines, paused=paused)

    # -- 收包 --
    def feed(self, data, *, replay=False, now=None):
        """解析一个数据报，只更新最新状态/待显示图像，不做 imshow。

        now 仅用于离线压力测试注入单调时钟；UDP 主循环用 time.monotonic()。
        """
        t_feed = time.perf_counter()
        now = time.monotonic() if now is None else float(now)
        self.n_raw += 1
        self.decoder.feed(data)
        while True:
            got = self.decoder.next_frame()
            if got is None:
                break
            cmd, payload, _ = got
            schema = self.prot.frame_by_cmd(cmd)
            name = schema.name if schema else ""
            if name == "debug_image":
                meta = payload.as_dict()
                jpeg = bytes(payload.buf[schema.size:])
                n = int(payload.get("jpeg_len") or 0)
                if 0 < n <= len(jpeg):
                    jpeg = jpeg[:n]
                ts = meta.get("ts_ms")
                self.n_img += 1
                self.img_arrival_times.append(now)
                if ts:
                    self.img_ts_hist.append(int(ts))
                if self.pending_img is not None:
                    # 还没显示就被更新的一帧覆盖：旧图直接跳过，不排名也不解码
                    self.n_img_skipped += 1
                if self.recorder is not None:
                    # 录像要保留每一帧清晰重绘，单独同步处理；显示仍走最新图覆盖。
                    img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
                    if img is not None:
                        self.pending_img = {"img": img, "meta": meta, "ts_ms": ts, "arrival": now}
                        self._dirty = True
                        state, dt = self.state_for_image(ts)
                        rendered = self._compose(state, dt, paused=False, img=img)
                        self.recorder.add(rendered, ts)
                else:
                    self.pending_img = {"jpeg": jpeg, "meta": meta, "ts_ms": ts, "arrival": now}
                    self._dirty = True
            elif name == "debug_frame":
                # VER 4 旧帧固定区 75 字节、没有尾巴字段；VER 5 是 84 字节。按帧头 VER 兼容。
                v, dets = proto.debug_parts(self.prot, payload)
                state = dict(v)
                state["dets"] = dets
                state["n_dets"] = len(dets)
                self.status = state
                ts = int(v.get("ts_ms") or 0)
                self.data_cache.append({"ts_ms": ts, "state": state})
                if ts:
                    self.data_ts_hist.append(ts)
                self.n_data += 1
                self._dirty = True
            elif name == "assist_to_ec":
                self.status.update(payload.as_dict())
                self._dirty = True
        dt_ms = (time.perf_counter() - t_feed) * 1000.0
        self.feed_calls += 1
        self.feed_ms_total += dt_ms
        if dt_ms > self.feed_ms_max:
            self.feed_ms_max = dt_ms

    def _take_pending_image(self):
        """取出最新待显示图并解码；返回 (是否是新的有效图, 到达时刻)。"""
        p = self.pending_img
        if p is None:
            return False, None
        self.pending_img = None
        t0 = time.perf_counter()
        if "img" in p:
            img = p["img"]
        else:
            img = cv2.imdecode(np.frombuffer(p["jpeg"], np.uint8), cv2.IMREAD_COLOR)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        self.last_decode_ms = dt_ms
        self.decode_ms_total += dt_ms
        if dt_ms > self.decode_ms_max:
            self.decode_ms_max = dt_ms
        if img is None:
            return False, None
        self.last_img = img
        self.last_img_meta = p["meta"]
        return True, p.get("arrival")

    def _waiting_canvas(self):
        canvas = np.zeros((WINDOW_BASE_H, WINDOW_BASE_W, 3), np.uint8)
        cv2.putText(canvas, "waiting for debug stream ...", (14, 38),
                    FONT, 0.8, COL_HIT, 2, cv2.LINE_AA)
        cv2.putText(canvas,
                    "raw packets %d   img 0   data %d   %.1fs" %
                    (self.n_raw, self.n_data, time.time() - self.t0),
                    (14, 80), FONT, 0.6, COL_HIT, 1, cv2.LINE_AA)
        cv2.putText(canvas, "check Jetson transport.debug.udp_host = this PC IP",
                    (14, 118), FONT, 0.58, COL_WARN, 1, cv2.LINE_AA)
        cv2.putText(canvas, "need cmd 16 (numbers) + cmd 17 (JPEG) on the same UDP port",
                    (14, 154), FONT, 0.5, (180, 180, 180), 1, cv2.LINE_AA)
        return canvas

    def _window_logical_size(self):
        """窗口固定逻辑尺寸：640×480 按当前 scale 缩放，不跟随来帧尺寸。"""
        return (max(1, int(round(WINDOW_BASE_W * self.scale))),
                max(1, int(round(WINDOW_BASE_H * self.scale))))

    def _resize_window_to_scale(self):
        w, h = self._window_logical_size()
        cv2.resizeWindow(self.win, w, h)
        self._win_resize_pending = False

    def _resize_window_if_ready(self):
        """窗口已建好时，按键改 scale 后立即调整到新的固定逻辑尺寸。"""
        if not (self.gui_ok and self._win_created and self._win_resize_pending):
            return
        try:
            self._resize_window_to_scale()
        except cv2.error as e:
            self.gui_ok = False
            print("[viewer] 打不开显示窗口（当前环境没有 GUI）：%s" % str(e).splitlines()[-1])

    def draw(self, *, replay=False, now=None):
        """按当前最新图/状态完整重绘一次并 imshow（不做帧率节拍判断）。"""
        t_draw = time.perf_counter()
        now = time.monotonic() if now is None else float(now)
        had_new, arrival = self._take_pending_image()
        if had_new:
            # 先把这一帧记入统计，_status_lines 里算出的 disp fps 就包含当前帧
            self.n_img_drawn += 1
            self.display_times.append(now)
            self.last_img_drawn_t = now
            if arrival is not None:
                q_ms = max(0.0, (now - arrival) * 1000.0)
                self.last_img_queue_ms = q_ms
                self.img_queue_ms_total += q_ms
                self.queue_hist.append(q_ms)
                if q_ms > self.img_queue_ms_max:
                    self.img_queue_ms_max = q_ms
        if self.last_img is None:
            canvas = self._waiting_canvas()
            self.last_rendered = canvas
        else:
            ts = self.last_img_meta.get("ts_ms")
            state, dt = self.state_for_image(ts)
            self.last_sync_dt = dt
            canvas = self._compose(state, dt, paused=(self.paused and not replay))
            self.last_rendered = canvas
        if self.scale != 1.0:
            canvas = cv2.resize(canvas, None, fx=self.scale, fy=self.scale,
                                interpolation=cv2.INTER_AREA)
        if self.gui_ok:
            try:
                if not self._win_created:
                    cv2.namedWindow(self.win, cv2.WINDOW_NORMAL)
                    self._win_created = True
                    self._win_resize_pending = True
                if self._win_resize_pending:
                    self._resize_window_to_scale()
                cv2.imshow(self.win, canvas)
            except cv2.error as e:
                self.gui_ok = False
                print("[viewer] 打不开显示窗口（当前环境没有 GUI）：%s" % str(e).splitlines()[-1])
        self._dirty = False
        self.last_render_t = now
        self.draw_times.append(now)
        self.n_frames_rendered += 1
        dt_ms = (time.perf_counter() - t_draw) * 1000.0
        self.last_render_ms = dt_ms
        self.render_ms_total += dt_ms
        if dt_ms > self.render_ms_max:
            self.render_ms_max = dt_ms

    def seconds_until_due(self, now=None):
        """距离下一次允许渲染还有多少秒；没有待渲染更新返回 None。

        有新图：到期即画，只受最小显示间隔（1/render_hz，默认 35Hz 上限）约束，
        不再对齐任何固定节拍；图像只在新图未显示就被更新图覆盖时才跳过。
        没有新图（仅数值/按键/缩放更新）：等最近一张新图显示后 IDLE_NUM_REFRESH_S
        才允许纯数值刷新，避免它插到下一张图前面。
        """
        now = time.monotonic() if now is None else float(now)
        if not self._dirty:
            return None
        due = now
        if self.last_render_t is not None:
            due = max(due, self.last_render_t + self.render_interval)
        if self.pending_img is None and self.last_img_drawn_t is not None and self.last_img is not None:
            due = max(due, self.last_img_drawn_t + IDLE_NUM_REFRESH_S)
        return max(0.0, due - now)

    def tick(self, *, now=None, replay=False):
        """显示节拍：有更新且已到允许渲染时刻才画一次，返回是否画了。"""
        now = time.monotonic() if now is None else float(now)
        wait = self.seconds_until_due(now)
        if wait is None or wait > 0.0:
            return False
        self.draw(replay=replay, now=now)
        return True

    def _read_key(self, wait=1):
        """读一个按键（0..255，无按键 255）。

        Windows 上 cv2.waitKey(1) 实测中位要 9-15ms（系统定时器粒度），每帧显示后
        调它会把 25fps 的余量吃光；pollKey() 实测 <0.1ms 且同样泵窗口消息。
        wait<=1 时用 pollKey()，wait>1（--file 等按键）仍用 waitKey(wait) 让出 CPU。
        """
        if not self.gui_ok:
            return 0xFF
        if wait <= 1 and hasattr(cv2, "pollKey"):
            return cv2.pollKey() & 0xFF
        return cv2.waitKey(wait) & 0xFF

    def poll(self):
        """非阻塞处理一次窗口消息/按键；返回 False 表示用户要求退出。"""
        return self.key(0)

    def key(self, wait=1):
        if not self.gui_ok:
            return True
        k = self._read_key(wait)
        if k in (27, ord("q"), ord("Q")):
            return False
        if k == 32:
            self.paused = not self.paused
            self._dirty = True
        elif k in (ord("s"), ord("S")):
            if self.last_img is not None:
                os.makedirs(SAVE_DIR, exist_ok=True)
                fn = os.path.join(SAVE_DIR, "viewer_%06d.png" % self.save_idx)
                self.save_idx += 1
                ts = self.last_img_meta.get("ts_ms")
                state, dt = self.state_for_image(ts)
                # 存下来的就是带清晰矢量叠加的画面（不是糊掉的 JPEG 底图）
                canvas = self._compose(state, dt, paused=self.paused)
                cv2.imencode(".png", canvas)[1].tofile(fn)
                print("[viewer] 存到 %s" % fn)
        elif k in (ord("+"), ord("=")):
            new_scale = min(2.0, self.scale * 1.25)
            if new_scale != self.scale:
                self.scale = new_scale
                self._win_resize_pending = True
                self._resize_window_if_ready()
            self._dirty = True
        elif k in (ord("-"), ord("_")):
            new_scale = max(0.25, self.scale / 1.25)
            if new_scale != self.scale:
                self.scale = new_scale
                self._win_resize_pending = True
                self._resize_window_if_ready()
            self._dirty = True
        return True

    def stats_line(self):
        elapsed = max(1e-6, time.monotonic() - self.t0_mono)

        def _fps(times):
            if len(times) < 2:
                return 0.0
            span = times[-1] - times[0]
            return (len(times) - 1) / span if span > 0 else 0.0

        avg_feed = self.feed_ms_total / self.feed_calls if self.feed_calls else 0.0
        avg_draw = self.render_ms_total / self.n_frames_rendered if self.n_frames_rendered else 0.0
        avg_q = self.img_queue_ms_total / self.n_img_drawn if self.n_img_drawn else 0.0
        avg_dec = self.decode_ms_total / self.n_img_drawn if self.n_img_drawn else 0.0
        lags = sorted(self.queue_hist)
        if lags:
            q50 = lags[len(lags) // 2]
            q95 = lags[min(len(lags) - 1, int(len(lags) * 0.95))]
        else:
            q50 = q95 = 0.0
        return ("收包 %d (%.1f/s) 图 %d 数据 %d | 显示新图 %d 帧 (%.1f fps, 跳过旧图 %d) "
                "重绘 %d 次 (%.1f fps) | feed 均 %.2f 最大 %.2f ms | 渲染+imshow 均 %.2f 最大 %.2f ms | "
                "解码 均 %.2f 最大 %.2f ms | 图入队到显示 均 %.1f 中位 %.1f p95 %.1f 最大 %.1f ms" % (
                    self.n_raw, self.n_raw / elapsed, self.n_img, self.n_data,
                    self.n_img_drawn, _fps(self.display_times), self.n_img_skipped,
                    self.n_frames_rendered, _fps(self.draw_times),
                    avg_feed, self.feed_ms_max, avg_draw, self.render_ms_max,
                    avg_dec, self.decode_ms_max,
                    avg_q, q50, q95, self.img_queue_ms_max))

    def close(self):
        if self.recorder is not None:
            self.recorder.close()


def run_udp(v, port, bind="0.0.0.0", seconds=0.0):
    try:
        cv2.setNumThreads(1)       # 避免 OpenCV 内部线程池和 Windows GUI 消息泵抖
    except Exception:
        pass
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, UDP_RCVBUF_BYTES)
    except OSError:
        pass
    s.bind((bind, port))
    s.setblocking(False)
    try:
        rcvbuf = s.getsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF)
    except OSError:
        rcvbuf = 0
    print("[viewer] 监听 UDP %s:%d（RCVBUF=%dKB，显示上限 %.0ffps，新图到达即显示，按键 %s，Ctrl+C 退出）" % (
        bind, port, rcvbuf // 1024, v.render_hz,
        "pollKey" if hasattr(cv2, "pollKey") else "waitKey"))
    v.draw()
    v.last_render_t = None       # 首帧数据到达立即显示，不从等待画面起算节拍
    ui_interval = 1.0 / 30.0
    next_ui = time.monotonic()
    deadline = time.monotonic() + seconds if seconds > 0 else None
    try:
        while True:
            now = time.monotonic()
            if deadline is not None and now >= deadline:
                break
            if v._dirty:
                due_wait = v.seconds_until_due(now)
                wait = min(0.0 if due_wait is None else due_wait,
                           max(0.0, next_ui - now))
            else:
                wait = max(0.0, next_ui - now)
            wait = min(wait, 0.05)
            if deadline is not None:
                wait = min(wait, max(0.0, deadline - now))
            try:
                select.select([s], [], [], wait)
            except (OSError, ValueError):
                break
            # 非阻塞排空当前所有到达的数据报；积压时最多连续处理 MAX_RECV_BATCH 个，
            # 让显示/按键仍有执行机会。feed 只解析和缓存最新图，不会 imshow。
            for _ in range(MAX_RECV_BATCH):
                try:
                    data, _ = s.recvfrom(65535)
                except (BlockingIOError, InterruptedError):
                    break
                except OSError:
                    break
                if data:
                    v.feed(data)
            now = time.monotonic()
            did_draw = v.tick(now=now)
            if did_draw or now >= next_ui:
                if not v.poll():
                    break
                next_ui = time.monotonic() + ui_interval
    finally:
        s.close()


def run_file(v, path, fps=10.0):
    data = open(path, "rb").read()
    print("[viewer] 回放 %s（%d 字节）" % (path, len(data)))
    v.feed(data, replay=True)
    v.draw(replay=True)
    while True:
        if not v.key(30):
            break


def run_serial(v, port, baud):
    try:
        import serial
    except ImportError:
        print("[error] 没装 pyserial（pip install pyserial），或者改用 --udp / --file")
        return
    ser = serial.Serial(port, baud, timeout=0.05)
    print("[viewer] 串口 %s @ %d（Ctrl+C 退出）" % (port, baud))
    while True:
        chunk = ser.read(4096)
        if chunk:
            v.feed(chunk)
        v.tick()
        if not v.key(1):
            break


def main(argv=None):
    ap = argparse.ArgumentParser(description="PC 端监看 Jetson 画面（矢量重画清晰的检测/瞄准叠加）")
    ap.add_argument("--udp", type=int, default=0, help="监听 UDP 端口（和 transport.debug.udp_port 一致）")
    ap.add_argument("--file", default="", help="回放字节流文件")
    ap.add_argument("--serial", default="", help="读串口")
    ap.add_argument("--baud", type=int, default=460800, help="串口波特率")
    ap.add_argument("--protocol", default=None, help="协议文件，默认 jetson/config/protocol.yaml")
    ap.add_argument("--scale", type=float, default=1.0, help="初始缩放（0.5 = 一半）")
    ap.add_argument("--record", nargs="?", const="AUTO", default="", metavar="FILE",
                    help="把重绘后的清晰画面录成视频；不写文件名时存到 pc\\out\\viewer\\video_时间.mp4")
    ap.add_argument("--record-fps", type=float, default=20.0,
                    help="录像文件的帧率，默认 20（按帧时间戳补帧保持真实时长）")
    ap.add_argument("--seconds", type=float, default=0.0,
                    help="运行多少秒后自动退出（0 = 一直运行；测试/定时录像用）")
    ap.add_argument("--max-sync-ms", type=float, default=DEFAULT_MAX_SYNC_MS,
                    help="数值帧与图像帧允许的最大时间差 ms（默认 150，超过则这一帧不画几何叠加）")
    ap.add_argument("--render-hz", type=float, default=DEFAULT_RENDER_HZ,
                    help="显示刷新上限 fps（默认 35；新图到达就尽快显示，只受这个最小间隔约束，不再用固定节拍丢帧）")
    args = ap.parse_args(argv)

    prot = proto.load_protocol(args.protocol)
    record_path = ""
    if args.record:
        record_path = args.record
        if record_path == "AUTO":
            os.makedirs(SAVE_DIR, exist_ok=True)
            record_path = os.path.join(SAVE_DIR, "video_%s.mp4" % time.strftime("%Y%m%d_%H%M%S"))
        print("[viewer] 录像输出：%s（收到首帧画面后创建）" % record_path)
    v = Viewer(prot, scale=args.scale, record_path=record_path, record_fps=args.record_fps,
               max_sync_ms=args.max_sync_ms, render_hz=args.render_hz)
    print("[viewer] 协议：%s" % prot.path)
    try:
        if args.udp:
            run_udp(v, args.udp, seconds=args.seconds)
        elif args.file:
            run_file(v, args.file)
        elif args.serial:
            run_serial(v, args.serial, args.baud)
        else:
            ap.error("要给 --udp / --file / --serial 之一")
    except KeyboardInterrupt:
        pass
    finally:
        v.close()
        cv2.destroyAllWindows()
        print("[viewer] 图 %d 帧 / 数据 %d 帧" % (v.n_img, v.n_data))
        print("[viewer] %s" % v.stats_line())
    return 0


if __name__ == "__main__":
    sys.exit(main())
