# -*- coding: utf-8 -*-
"""
camera_capture.py —— 海康威视 MV-C5016-10UC 取流 / 参数 / 录像

用途
    读取连在电脑上的海康工业相机，实时显示画面，打印并保存相机参数，把录像存到本地。

后端
    MVS（海康机器视觉客户端自带的 Python 绑定 MvCameraControl_class）—— 首选，
    能读到全部参数、能设曝光增益 ROI。
    OpenCV（DirectShow / MSMF）—— 兜底，只能设分辨率/帧率，参数基本读不到。

参数从哪来
    jetson\\config\\rm_config.yaml —— 全项目**唯一**参数源（PC 的 Python 和
    Jetson 的 C++ 读同一个文件）。相机型号、序列号、曝光、棋盘格规格都在那儿。
    --save-exposure 会把自动调亮的结果写回那个文件的 camera.exposure 段。

MVS 装在哪（自动探测，也可用环境变量 MVS_ROOT 指定）
    E:\\Hikrobot_MVS_client\\MVS
    C:\\Program Files (x86)\\MVS
    C:\\Program Files\\MVS

用法（Windows）
    conda activate tts0
    python camera_capture.py --list                 # 列出设备
    python camera_capture.py --doctor               # 自检：SDK 是否就绪、能否看到相机
    python camera_capture.py --device 0 --seconds 30 # 录 30 秒
    python camera_capture.py --device 0 --exposure 3000 --gain 6 --fps 60 --no-preview
"""

import argparse
import ctypes
import json
import os
import re
import sys
import time
from datetime import datetime

import numpy as np

# 静音 OpenCV 的 DSHOW/FFMPEG 噪声日志（不影响功能）
os.environ.setdefault("OPENCV_LOG_LEVEL", "0")

DEFAULT_OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "out")
CAMERA_MODEL = "MV-CS016-10UC"        # 实测型号（铭牌上的 S 常被看成 5）

# MVS 里想读/写的常用节点，按优先级尝试；读不到就跳过，不报错
READ_NODES = [
    ("ExposureTime", "float", "曝光时间 (us)"),
    ("Gain", "float", "增益 (dB)"),
    ("ExposureAuto", "enum", "自动曝光 (0=关 1=单次 2=持续)"),
    ("GainAuto", "enum", "自动增益 (0=关 1=单次 2=持续)"),
    ("ExposureMode", "enum", "曝光模式 (0=Timed 1=TriggerWidth 2=TriggerControlled)"),
    ("AcquisitionFrameRateEnable", "bool", "帧率使能"),
    ("AcquisitionFrameRate", "float", "实际帧率 (fps)"),
    ("TriggerMode", "enum", "触发模式 (0=off 1=on)"),
    ("TriggerSource", "enum", "触发源"),
    ("PixelFormat", "enum", "像素格式"),
    ("Width", "int", "宽度"),
    ("Height", "int", "高度"),
    ("OffsetX", "int", "ROI 起点 X"),
    ("OffsetY", "int", "ROI 起点 Y"),
    ("PayloadSize", "int", "单帧字节数"),
    ("MaxPacketSize", "int", "最大包长"),
    ("ReverseMode", "enum", "图像反转"),
]

# 像素格式：**按符号名处理，绝不写死数值**。
#
# 教训：这台 MV-CS016-10UC 用的是 GenICam 老版 SFNC 数值表
#       Mono8=0x01080001  BayerRG8=0x01080009  RGB8Packed=0x02180014  BGR8Packed=0x02180015
# 而新版 PFNC 把 RGB8/BGR8 的数值对调了（BGR8=0x02180014，RGB8=0x02180015）。
# 按 PFNC 写死数值会同时踩两个坑：
#   ① 0x01080009 被当成 Mono8 → 画面全灰（其实是 Bayer 原始数据）
#   ② 0x02180014 被当成 BGR8 → 红蓝反色（其实是 RGB8Packed）
# 所以下面只保留「符号名 → 转换方式」，数值全部从相机自己的枚举表读。

# 符号名 → OpenCV 的 Bayer 转换码
BAYER_CV_BY_NAME = {
    "BayerGR8": "COLOR_BayerGR2BGR",
    "BayerRG8": "COLOR_BayerRG2BGR",
    "BayerGB8": "COLOR_BayerGB2BGR",
    "BayerBG8": "COLOR_BayerBG2BGR",
}

# 兜底：相机枚举表读不出来时的数值表（PFNC 新版）
PFNC_FALLBACK = {
    "BGR8": 0x02180014,
    "BGR8Packed": 0x02180014,
    "RGB8": 0x02180015,
    "RGB8Packed": 0x02180015,
    "Mono8": 0x01080001,
    "BayerRG8": 0x01080009,
    "BayerGR8": 0x01080008,
    "BayerGB8": 0x0108000A,
    "BayerBG8": 0x0108000B,
}

# 旧的数值 → 名字表（仅用于日志兜底显示）
PIXEL_FORMAT_NAME = {
    0x02180014: "RGB8Packed",
    0x02180015: "BGR8Packed",
    0x01080001: "Mono8",
    0x01080008: "BayerGR8",
    0x01080009: "BayerRG8",
    0x0108000A: "BayerGB8",
    0x0108000B: "BayerBG8",
}
PIXEL_FORMAT_BY_NAME = {v: k for k, v in PIXEL_FORMAT_NAME.items()}
PIXEL_FORMAT_PREFERENCE = ["BGR8", "RGB8", "BayerRG8", "Mono8"]


def now_str():
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _dec(v):
    """ctypes 字符数组 / bytes → str。"""
    if v is None:
        return ""
    if isinstance(v, (bytes, bytearray)):
        data = bytes(v)
    elif isinstance(v, str):
        data = v.encode("utf-8", "ignore")
    else:
        try:
            data = bytes(v)          # ctypes c_ubyte_Array
        except Exception:            # noqa: BLE001
            return str(v)
    for enc in ("utf-8", "gbk", "latin-1"):
        try:
            return data.decode(enc).split("\x00")[0].strip()
        except UnicodeDecodeError:
            continue
    return data.decode("latin-1", "ignore").split("\x00")[0].strip()


def log(*a):
    print(*a, flush=True)


# --------------------------------------------------------------------------- #
# MVS 引导：找安装目录 → 铺 sys.path / DLL 路径 → 导入绑定
# --------------------------------------------------------------------------- #

def find_mvs_root():
    cands = [os.environ.get("MVS_ROOT"),
             r"E:\Hikrobot_MVS_client\MVS",
             r"C:\Program Files (x86)\MVS",
             r"C:\Program Files\MVS"]
    for root in cands:
        if not root:
            continue
        marker = os.path.join(root, "Development", "Samples", "Python", "MvImport")
        if os.path.isdir(marker):
            return root
    return None


def bootstrap_mvs():
    """返回 MvCameraControl_class 模块；找不到就抛异常（带排查提示）。"""
    root = find_mvs_root()
    if not root:
        raise RuntimeError(
            "找不到 MVS 安装目录。请确认海康 MVS 客户端已安装，"
            "或用环境变量指定，例如：set MVS_ROOT=E:\\Hikrobot_MVS_client\\MVS"
        )
    py_samples = os.path.join(root, "Development", "Samples", "Python")
    mvimport = os.path.join(py_samples, "MvImport")
    for p in (mvimport, py_samples):
        if os.path.isdir(p) and p not in sys.path:
            sys.path.insert(0, p)

    dll_dirs = [r"C:\Program Files (x86)\Common Files\MVS\Runtime\Win64_x64",
                os.path.join(root, "Development", "Bin", "win64"),
                os.path.join(root, "Runtime", "Win64_x64")]
    for d in dll_dirs:
        if not os.path.isdir(d):
            continue
        os.environ["PATH"] = d + os.pathsep + os.environ.get("PATH", "")
        try:
            os.add_dll_directory(d)
        except Exception:                            # noqa: BLE001
            pass

    last_err = None
    for mod_name in ("MvCameraControl_class", "MvCameraControl"):
        try:
            mod = __import__(mod_name)
            log("[MVS] 已加载绑定：%s（根目录 %s）" % (mod_name, root))
            return mod
        except Exception as e:                        # noqa: BLE001
            last_err = e
    raise RuntimeError("无法导入 MVS Python 绑定：%s" % last_err)


# --------------------------------------------------------------------------- #
# 后端 1：海康 MVS
# --------------------------------------------------------------------------- #

class MvsBackend:
    """基于 MvCameraControl_class 的 USB3 / GigE 相机后端。"""

    name = "MVS"

    def __init__(self):
        self.MvCam = bootstrap_mvs()
        self.cam = self.MvCam.MvCamera()
        self.devices = []
        self.device = None
        self._opened = False
        self._grabbing = False
        self._pf_table = None
        self._pf_by_value = {}
        self._pixel_format = ""
        self._prefer_pixel = "BGR8"          # 彩色相机首选 BGR8（OpenCV 直接可用）
        # 自动调亮配置：open() 结束时按这个跑一遍，值由参数总源
        # rm_config.yaml 的 camera.exposure 段覆盖，命令行参数可以再改（见 main）。
        self.auto_bright_cfg = {"enabled": True, "target": (45.0, 70.0),
                                "min_fps": 60.0, "max_gain": 12.0}
        self._config_path = None           # 参数总源路径（None = 默认那个）
        self._ab_locked = set()             # 命令行显式指定过的键，yml 不许再改
        self.auto_bright_result = None      # (曝光us, 增益dB, 亮度)
        init = getattr(self.cam, "MV_CC_Initialize", None)
        self._init_ret = init() if init is not None else 0

    # -- 枚举 ------------------------------------------------------------- #
    def _extract(self, dev):
        """从设备信息结构里挑出型号 / 序列号 / IP。"""
        info = {"name": "", "model": "", "serial": "", "ip": "", "layer": ""}
        try:
            layer = int(dev.nTLayerType)
        except Exception:                            # noqa: BLE001
            layer = 0
        m = self.MvCam
        # 不同传输层的设备信息放在 SpecialInfo 联合体的不同成员里
        member = None
        if layer == m.MV_USB_DEVICE:
            member = "stUsb3VInfo"
        elif layer == m.MV_GIGE_DEVICE:
            member = "stGigEInfo"
        elif layer == m.MV_GENTL_CAMERALINK_DEVICE:
            member = "stCMLInfo"
        elif layer == m.MV_GENTL_CXP_DEVICE:
            member = "stCXPInfo"
        elif layer == m.MV_GENTL_XOF_DEVICE:
            member = "stXofInfo"
        elif layer == m.MV_GENTL_XOC_DEVICE:
            member = "stXOCInfo"
        for name in (member, "stUsb3VInfo", "stGigEInfo"):
            if not name:
                continue
            try:
                sub = getattr(dev.SpecialInfo, name)
            except Exception:                        # noqa: BLE001
                continue
            model = _dec(getattr(sub, "chModelName", b""))
            serial = _dec(getattr(sub, "chSerialNumber", b""))
            if model:
                info["model"] = model
            if serial:
                info["serial"] = serial
            ip = getattr(sub, "nCurrentIp", None)
            if ip:
                info["ip"] = "%d.%d.%d.%d" % ((ip >> 24) & 0xFF, (ip >> 16) & 0xFF,
                                              (ip >> 8) & 0xFF, ip & 0xFF)
            if info["model"]:
                break
        info["name"] = info["model"] or ("设备 %s" % info["serial"]) or "unknown"
        return info

    def _list_devices_impl(self):
        m = self.MvCam
        layer = m.MV_GIGE_DEVICE | m.MV_USB_DEVICE
        dev_list = m.MV_CC_DEVICE_INFO_LIST()
        # 注意：MV_CC_EnumDevices 返回的是错误码（0 = 成功），设备数量在 nDeviceNum 里
        ret = self.cam.MV_CC_EnumDevices(layer, dev_list)
        if ret != 0:
            raise RuntimeError("MV_CC_EnumDevices 失败 ret=0x%x" % ret)
        n = int(dev_list.nDeviceNum)
        out = []
        for i in range(n):
            dev = ctypes.cast(dev_list.pDeviceInfo[i],
                              ctypes.POINTER(m.MV_CC_DEVICE_INFO)).contents
            info = self._extract(dev)
            info["index"] = len(out)
            info["_raw"] = dev
            out.append(info)
        self.devices = out
        return out

    # -- 打开 / 关闭 ------------------------------------------------------ #
    def open(self, device_index=0):
        devices = self._list_devices_impl()
        if not devices:
            raise RuntimeError(
                "MVS SDK 已就绪（初始化返回 %s），但没有枚举到任何相机。\n"
                "排查顺序：① 相机供电与 USB3 线是否插好（必须插 USB3 口，不能是 USB2）\n"
                "          ② 设备管理器里是否出现 Hikrobot / USB3 Vision 设备\n"
                "          ③ MVS 客户端 GUI 里能否搜到设备" % self._init_ret
            )
        if device_index >= len(devices):
            raise RuntimeError("设备号 %d 越界，当前只找到 %d 台相机" % (device_index, len(devices)))
        self.device = devices[device_index]
        log("[MVS] 选中设备：%s  序列号=%s" % (self.device["name"], self.device["serial"]))

        ret = self.cam.MV_CC_CreateHandle(self.device["_raw"])
        if ret != 0:
            raise RuntimeError("MV_CC_CreateHandle 失败 ret=0x%x" % ret)
        ret = self.cam.MV_CC_OpenDevice()
        if ret != 0:
            raise RuntimeError("MV_CC_OpenDevice 失败 ret=0x%x（设备可能被占用）" % ret)
        self._opened = True

        for node, value in (("TriggerMode", 0), ("TriggerSource", 0),
                            ("ExposureMode", 0)):       # 0 = Timed（定时曝光）
            self._try_set(node, value, kind="enum", quiet=True)

        # ★ 每次打开都按参数总源把曝光/增益写一遍。
        #   为什么：拔插 USB 后相机会回到**自己的默认参数**（实测那个默认在当前
        #   光线下是暗的），于是「拔插一次就变暗」；而手动设过的值不会被相机记住。
        #   写死成配置里的值之后，同一个配置文件 = 同一个亮度，与拔插无关。
        self._apply_saved_exposure()

        # 像素格式：优先彩色打包（BGR8Packed → RGB8Packed → Bayer* → Mono8）
        self._pixel_format = self._pick_pixel_format()

        # 开始取流（不启动的话 GetImageBuffer 永远拿不到帧）
        ret = self.cam.MV_CC_StartGrabbing()
        if ret != 0:
            raise RuntimeError("MV_CC_StartGrabbing 失败 ret=0x%x" % ret)
        self._grabbing = True
        time.sleep(0.2)

        # 自动调亮：必须等取流起来才能量亮度，所以放在最后一步。
        # 任何异常都只记一条日志——宁可画面暗，也不能打不开相机。
        cfg = getattr(self, "auto_bright_cfg", None) or {}
        if cfg.get("enabled"):
            try:
                mg = cfg.get("max_gain")
                self.auto_bright_result = auto_bright(
                    self,
                    target=tuple(cfg.get("target") or (45.0, 70.0)),
                    min_fps=float(cfg.get("min_fps") or 60.0),
                    max_gain=float(12.0 if mg is None else mg))
            except Exception as e:                   # noqa: BLE001
                log("[auto] 自动调亮失败（不影响取流）：%s" % str(e).splitlines()[0])
                self.auto_bright_result = None
        return True

    def _apply_saved_exposure(self, quiet=False):
        """把参数总源 rm_config.yaml 里 camera.exposure 段的值写进相机。

        顺序必须是「先关自动，再写手动值」——反过来的话自动曝光会立刻把手动值改掉，
        看起来就是「设了没用」。写失败不抛异常，只记一条日志，不影响取流。
        """
        cam = rm_config_section("camera", path=getattr(self, "_config_path", None))
        exp = cam.get("exposure")
        if not isinstance(exp, dict) or not exp:
            log("[warn] 参数总源里没有 camera.exposure 段，曝光沿用相机当前设置")
            exp = {}

        def _auto_val(v):
            if v is False or v is None:
                return 0                      # Off
            if v is True or str(v).lower() == "continuous":
                return 2                      # Continuous
            if str(v).lower() == "once":
                return 1                      # Once
            return 0

        ea = _auto_val(exp.get("exposure_auto", False))
        ga = _auto_val(exp.get("gain_auto", False))
        self._try_set("ExposureAuto", ea, kind="enum", quiet=True)
        self._try_set("GainAuto", ga, kind="enum", quiet=True)
        t_us = exp.get("exposure_time_us")
        g_db = exp.get("gain_db")
        if t_us:
            self._try_set("ExposureTime", float(t_us), quiet=True)
        if g_db is not None:
            self._try_set("Gain", float(g_db), quiet=True)

        # 自动调亮的参数也放在参数总源里：换场景只要改那里，不用改代码。
        # 命令行显式给过的键（记在 _ab_locked 里）优先级更高，这里不覆盖。
        cfg = getattr(self, "auto_bright_cfg", None)
        if isinstance(cfg, dict):
            locked = getattr(self, "_ab_locked", set()) or set()
            if "auto_bright" in exp and "enabled" not in locked:
                cfg["enabled"] = bool(exp.get("auto_bright"))
            tb = exp.get("target_bright")
            if tb is not None and "target" not in locked:
                cfg["target"] = parse_band(tb, cfg["target"])
            if exp.get("min_fps") and "min_fps" not in locked:
                cfg["min_fps"] = float(exp["min_fps"])
            if exp.get("max_gain") is not None and "max_gain" not in locked:
                cfg["max_gain"] = float(exp["max_gain"])

        if not quiet:
            got_t = self._try_get("ExposureTime", "float")
            got_g = self._try_get("Gain", "float")
            log("[cam] 曝光按参数总源应用：ExposureAuto=%d GainAuto=%d  "
                "ExposureTime=%s us  Gain=%s dB"
                % (ea, ga,
                   ("%.0f" % got_t) if isinstance(got_t, (int, float)) else got_t,
                   ("%.2f" % got_g) if isinstance(got_g, (int, float)) else got_g))
            if ea:
                log("      ⚠ ExposureAuto=%d 时手动曝光会被覆盖；要固定亮度请设 exposure_auto: false" % ea)

    def _pick_pixel_format(self, prefer=None):
        """设置像素格式，返回最终的**符号名**。

        ① 数值从相机自己的 GenICam 枚举表里取（不同相机数值表不一样）
        ② 改像素格式必须先停流：取流中改会被拒（0x80000106）
        """
        table = self._load_pixel_formats()
        names = list(table.keys()) if table else list(PFNC_FALLBACK.keys())
        want = prefer or self._prefer_pixel

        order = []
        if isinstance(want, str) and want:
            wl = want.lower()
            order = [n for n in names if n.lower() == wl]
            if not order:
                order = [n for n in names if wl in n.lower() and "8" in n]
            if not order:
                order = [n for n in names if wl in n.lower()]
        if not order:
            # 默认：打包彩色 > Bayer > 灰度
            def rank(n):
                nl = n.lower()
                if nl.startswith("bgr"):
                    return 0
                if nl.startswith("rgb"):
                    return 1
                if "bayer" in nl:
                    return 2
                if nl.startswith("mono"):
                    return 3
                return 9
            order = sorted([n for n in names if rank(n) < 9], key=rank)

        for nm in order:
            val = table.get(nm, PFNC_FALLBACK.get(nm))
            if val is None:
                continue
            if self._set_pixel_value(val):
                return nm
        return self._pixel_symbolic()

    def _set_pixel_value(self, val):
        """设置 PixelFormat。取流中不允许改，必须先停流再改再开流。"""
        was = getattr(self, "_grabbing", False)
        try:
            if was:
                self.cam.MV_CC_StopGrabbing()
                self._grabbing = False
        except Exception:                            # noqa: BLE001
            pass
        ok = False
        try:
            ok = self.cam.MV_CC_SetEnumValue("PixelFormat", val) == 0
        except Exception:                            # noqa: BLE001
            ok = False
        try:
            if was:
                self.cam.MV_CC_StartGrabbing()
                self._grabbing = True
        except Exception:                            # noqa: BLE001
            pass
        return ok

    def _dump_genicam_xml(self):
        """取 GenICam XML（相机自己的枚举表在里面）。"""
        import re as _re
        try:
            dll = sys.modules["MvCameraControl_class"].MvCamCtrldll
        except Exception:                            # noqa: BLE001
            return ""
        try:
            dll.MV_XML_GetGenICamXML.argtypes = (ctypes.c_void_p, ctypes.c_void_p,
                                                 ctypes.c_uint32,
                                                 ctypes.POINTER(ctypes.c_uint32))
            dll.MV_XML_GetGenICamXML.restype = ctypes.c_uint32
            n = ctypes.c_uint32(0)
            dll.MV_XML_GetGenICamXML(self.cam.handle, None, 0, ctypes.byref(n))
            if not n.value:
                return ""
            buf = ctypes.create_string_buffer(n.value)
            dll.MV_XML_GetGenICamXML(self.cam.handle, buf, n, ctypes.byref(n))
            return buf.value.decode("utf-8", "ignore")
        except Exception:                            # noqa: BLE001
            return ""

    def _load_pixel_formats(self):
        """解析相机的 PixelFormat 枚举，返回 {符号名: 数值}。"""
        if getattr(self, "_pf_table", None) is not None:
            return self._pf_table
        table = {}
        xml = self._dump_genicam_xml()
        if xml:
            m = re.search(r'<Enumeration[^>]*Name="PixelFormat".*?</Enumeration>', xml, re.S)
            if m:
                for em in re.finditer(r'<EnumEntry[^>]*?Name="([^"]+)".*?<Value>([^<]+)</Value>',
                                      m.group(0), re.S):
                    try:
                        table[em.group(1)] = int(em.group(2).strip(), 0)
                    except ValueError:
                        pass
        self._pf_table = table
        self._pf_by_value = {v: k for k, v in table.items()}
        return table

    def _pixel_name(self):
        """当前像素格式的符号名（读不到就返回空串）。"""
        val = self._try_get("PixelFormat", "enum")
        if val is None:
            return ""
        by_value = getattr(self, "_pf_by_value", None) or {}
        return by_value.get(val, "")

    def _pixel_symbolic(self):
        """当前像素格式的符号名。

        MVS 的 MV_CC_GetEnumEntrySymbolic 需要先填好 nCurValue（它只翻译一个值，
        不是枚举所有项），绕来绕去不如直接查我们自己解析出来的枚举表。
        """
        return self._pixel_name()

    def _try_set_by_string(self, node, text):
        try:
            return self.cam.MV_CC_SetEnumValueByString(node, text) == 0
        except Exception:                            # noqa: BLE001
            return False

    def close(self):
        if self._opened:
            for fn in ("MV_CC_StopGrabbing", "MV_CC_CloseDevice", "MV_CC_DestroyHandle"):
                try:
                    getattr(self.cam, fn)()
                except Exception:                    # noqa: BLE001
                    pass
            self._opened = False

    # -- 参数 -------------------------------------------------------------- #
    def _try_get(self, node, kind):
        try:
            if kind == "float":
                v = self.MvCam.MVCC_FLOATVALUE()
                r = self.cam.MV_CC_GetFloatValue(node, v)
                return v.fCurValue if r == 0 else None
            if kind == "int":
                v = self.MvCam.MVCC_INTVALUE()
                r = self.cam.MV_CC_GetIntValue(node, v)
                return v.nCurValue if r == 0 else None
            if kind == "bool":
                v = ctypes.c_bool(False)
                r = self.cam.MV_CC_GetBoolValue(node, v)
                return bool(v.value) if r == 0 else None
            if kind == "enum":
                v = self.MvCam.MVCC_ENUMVALUE()
                r = self.cam.MV_CC_GetEnumValue(node, v)
                return v.nCurValue if r == 0 else None
        except Exception:                            # noqa: BLE001
            return None
        return None

    def _try_set(self, node, value, quiet=False, kind=None):
        """设置一个节点。kind 可指定 "enum" / "int" / "float" / "bool"。

        注意：枚举节点必须用 MV_CC_SetEnumValue，用 SetIntValue 会返回
        0x80000109（节点类型不符），而且是静默失败——之前像素格式就是
        这么设不进去的。
        """
        try:
            if kind == "enum" or not isinstance(value, (int, float, bool)):
                r = self.cam.MV_CC_SetEnumValue(node, int(value))
            elif isinstance(value, bool):
                r = self.cam.MV_CC_SetBoolValue(node, value)
            elif isinstance(value, float):
                r = self.cam.MV_CC_SetFloatValue(node, value)
            else:
                r = self.cam.MV_CC_SetIntValue(node, value)
            return r == 0
        except Exception as e:                        # noqa: BLE001
            if not quiet:
                log("  ! 设置 %s 失败：%s" % (node, e))
            return False

    def get_params(self):
        params = {}
        for node, kind, desc in READ_NODES:
            val = self._try_get(node, kind)
            if val is None:
                continue
            if node == "PixelFormat" and kind == "enum":
                val = "%s (0x%08x)" % (self._pixel_name() or "?", val)
            params[node] = {"value": val, "type": kind, "desc": desc}
        return params

    def set_param(self, key, value, kind=None):
        if kind is None:
            kind = "float"
            for node, k, _ in READ_NODES:
                if node == key:
                    kind = k
                    break
        return self._try_set(key, value, kind=kind)

    # -- 取流 -------------------------------------------------------------- #
    def read(self):
        frame = self.MvCam.MV_FRAME_OUT()
        ret = self.cam.MV_CC_GetImageBuffer(frame, 500)
        if ret != 0:
            return None, 0
        try:
            fi = frame.stFrameInfo
            w = int(fi.nWidth)
            h = int(fi.nHeight)
            pf = int(fi.enPixelType)
            nbytes = int(fi.nFrameLen)
            data = ctypes.string_at(frame.pBufAddr, nbytes)
        finally:
            try:
                self.cam.MV_CC_FreeImageBuffer(frame)
            except Exception:                        # noqa: BLE001
                pass
        if w <= 0 or h <= 0 or not nbytes:
            return None, 0
        img = _to_bgr_by_name(data, w, h, self._pixel_name(), pf)
        return img, nbytes


def _to_bgr_by_name(data, w, h, name, pf=None):
    """裸缓冲 → BGR 图像。**按符号名判断**（数值表各相机不一样）。

    名字里带 Bayer → 做拜耳还原；Mono → 灰度三通道；
    BGR → 内存顺序就是 B,G,R，OpenCV 直接用；RGB → 交换 R/B。
    """
    import cv2
    n = (name or "").strip()
    nl = n.lower()
    if "bayer" in nl:
        code = BAYER_CV_BY_NAME.get(n)
        if code is None:                            # 名字带后缀（BayerRG8_1 之类）
            for key, cv_code in BAYER_CV_BY_NAME.items():
                if key.lower() in nl:
                    code = cv_code
                    break
        if code:
            arr = np.frombuffer(data[:w * h], dtype=np.uint8).reshape(h, w)
            return cv2.cvtColor(arr, getattr(cv2, code))
    if nl.startswith("mono"):
        arr = np.frombuffer(data[:w * h], dtype=np.uint8).reshape(h, w)
        return np.dstack([arr, arr, arr])
    if "bgr" in nl:
        return np.frombuffer(data[:w * h * 3], dtype=np.uint8).reshape(h, w, 3)
    if "rgb" in nl:
        arr = np.frombuffer(data[:w * h * 3], dtype=np.uint8).reshape(h, w, 3)
        return arr[:, :, ::-1].copy()
    # 名字不认识：退回按数值猜（老逻辑）
    return _to_bgr(data, w, h, pf)


def _to_bgr(data, w, h, pf):
    """裸缓冲 → BGR 图像（按数值猜，仅在拿不到符号名时兜底）。"""
    import cv2
    if pf in (0x02180014, 0x02180018):               # BGR8 / BGR8 packed
        return np.frombuffer(data[:w * h * 3], dtype=np.uint8).reshape(h, w, 3)
    if pf == 0x02180015:                             # RGB8 → 交换 R/B
        arr = np.frombuffer(data[:w * h * 3], dtype=np.uint8).reshape(h, w, 3)
        return arr[:, :, ::-1].copy()
    if pf in (0x01080001, 0x01080009):               # Mono8
        arr = np.frombuffer(data[:w * h], dtype=np.uint8).reshape(h, w)
        return np.dstack([arr, arr, arr])
    if pf in BAYER_CODES:
        arr = np.frombuffer(data[:w * h], dtype=np.uint8).reshape(h, w)
        return cv2.cvtColor(arr, getattr(cv2, BAYER_CODES[pf]))
    # 未知格式：按 Mono8 兜底，至少能看出画面全不全
    arr = np.frombuffer(data[:w * h], dtype=np.uint8).reshape(h, w)
    return np.dstack([arr, arr, arr])


# --------------------------------------------------------------------------- #
# 后端 2：OpenCV 兜底
# --------------------------------------------------------------------------- #

class OpenCvBackend:
    name = "OpenCV"

    def __init__(self, device_index=0, backend=None):
        import cv2
        self.cv2 = cv2
        self.device_index = device_index
        self.backend = backend
        self.cap = None

    @staticmethod
    def list_devices():
        import cv2
        found = []
        for i in range(6):
            cap = _open_cv(i)
            if cap is not None and cap.isOpened():
                w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                fps = cap.get(cv2.CAP_PROP_FPS)
                found.append({"index": i, "name": "OpenCV index %d" % i,
                              "model": "", "serial": "", "layer": "DirectShow",
                              "resolution": "%dx%d @ %.1f" % (w, h, fps)})
                cap.release()
        return found

    def open(self, device_index=0):
        self.device_index = device_index
        cap = _open_cv(device_index)
        if cap is None or not cap.isOpened():
            raise RuntimeError("OpenCV 打不开相机 %d。海康 USB3 相机不是 UVC 设备，"
                               "必须装 MVS 客户端的驱动并用 MVS 后端采集。" % device_index)
        self.cap = cap
        return True

    def close(self):
        if self.cap is not None:
            self.cap.release()
            self.cap = None

    def get_params(self):
        cv2 = self.cv2
        p = {
            "Width": int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "Height": int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            "AcquisitionFrameRate": round(self.cap.get(cv2.CAP_PROP_FPS), 2),
        }
        return {k: {"value": v, "type": "int", "desc": "OpenCV 能力有限，仅此几项可读"}
                for k, v in p.items()}

    def set_param(self, key, value):
        cv2 = self.cv2
        mapping = {
            "Width": cv2.CAP_PROP_FRAME_WIDTH,
            "Height": cv2.CAP_PROP_FRAME_HEIGHT,
            "AcquisitionFrameRate": cv2.CAP_PROP_FPS,
        }
        if key in mapping:
            self.cap.set(mapping[key], float(value))
            return True
        return False

    def read(self):
        ok, img = self.cap.read()
        if not ok:
            return None, 0
        return img, 0


# --------------------------------------------------------------------------- #
# 工具
# --------------------------------------------------------------------------- #

def _open_cv(index):
    import cv2
    for backend in (cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY):
        try:
            cap = cv2.VideoCapture(index, backend)
            if cap.isOpened():
                return cap
            cap.release()
        except Exception:                            # noqa: BLE001
            pass
    return None


def imwrite(path, img):
    """存图，兼容中文路径（OpenCV 的 imwrite 不支持非 ASCII 路径）。"""
    import cv2
    ok, buf = cv2.imencode(os.path.splitext(path)[1] or ".png", img)
    if not ok:
        return False
    buf.tofile(path)
    return True

def imread(path):
    """读图，兼容中文路径（cv2.imread 在非 ASCII 路径下会返回 None）。"""
    import cv2
    try:
        data = np.fromfile(path, dtype=np.uint8)
        if data.size == 0:
            return None
        return cv2.imdecode(data, cv2.IMREAD_COLOR)
    except Exception:                            # noqa: BLE001
        return None


def yaml_load(path):
    """读 yaml，失败返回空字典（没装 pyyaml 也不该炸）。"""
    try:
        import yaml
        with open(path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    except Exception:                            # noqa: BLE001
        return {}


# --------------------------------------------------------------------------- #
# 参数总源：jetson/config/rm_config.yaml
#
# PC 上的 Python 和 Jetson 上的 C++ 读的是**同一个文件**
# （C++ 侧是 jetson/src/system/config.cpp 里那个 YAML 子集解析器）。
# 改参数只改那一个文件，这里只负责读、以及**按行替换**写回去。
#
# 为什么写回要「按行替换」而不是 yaml.safe_dump 整份重写：
#   rm_config.yaml 里全是有用的注释（★ 占位、⚠ 待重标、量级说明）。
#   safe_dump 一把梭会把这些全丢掉 —— 文件还能解析，但人看不懂了。
#   按行替换只动值的部分，注释、缩进、段落结构全保留。
#
# 写回只产生 C++ 解析器支持的子集：缩进嵌套 map、行内列表 [a, b]、标量、# 注释。
# 不产生锚点/别名/多文档/引号包裹的键/流式块标量。
# --------------------------------------------------------------------------- #

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # 视觉框架
RM_CONFIG_PATH = os.path.join(ROOT_DIR, "jetson", "config", "rm_config.yaml")

_RM_CONFIG_CACHE = {}


def rm_config_path(path=None):
    """参数总源路径（没给就用 jetson/config/rm_config.yaml）。"""
    return path or RM_CONFIG_PATH


def rm_config_load(path=None):
    """读参数总源。读不到就 warn 一声并返回空字典，调用方自己决定默认值。

    缓存是为了不反复读同一个文件；写回之后缓存会被清掉。
    """
    path = rm_config_path(path)
    if path in _RM_CONFIG_CACHE:
        return _RM_CONFIG_CACHE[path]
    doc = {}
    try:
        import yaml
        with open(path, "r", encoding="utf-8") as f:
            doc = yaml.safe_load(f) or {}
        if not isinstance(doc, dict):
            doc = {}
    except FileNotFoundError:
        log("[warn] 参数总源不存在：%s" % path)
        log("       参数将退回内置默认值（曝光 / 棋盘格规格）。")
        doc = {}
    except Exception as e:                       # noqa: BLE001
        log("[warn] 读参数总源失败：%s（%s）" % (path, e))
        log("       参数将退回内置默认值（曝光 / 棋盘格规格）。")
        doc = {}
    _RM_CONFIG_CACHE[path] = doc
    return doc


def rm_config_get(dotted, default=None, path=None):
    """按点号路径取值，例如 rm_config_get('camera.exposure.gain_db')。"""
    cur = rm_config_load(path)
    for part in str(dotted).split("."):
        if not isinstance(cur, dict) or part not in cur:
            return default
        cur = cur[part]
    return cur


def rm_config_section(name, path=None):
    """取一段（camera / intrinsics / ballistics ...），永远是 dict。"""
    sec = rm_config_load(path).get(name)
    return sec if isinstance(sec, dict) else {}


def _yaml_comment_pos(line):
    """行内 '#' 注释的起始下标；引号里的 # 不算。没有注释返回 -1。

    规则和 C++ 侧 config.cpp 的 strip_comment 一致：# 前面是行首或空白才算注释。
    """
    in_s = in_d = False
    for i, c in enumerate(line):
        if c == "'" and not in_d:
            in_s = not in_s
        elif c == '"' and not in_s:
            in_d = not in_d
        elif c == '#' and not in_s and not in_d:
            if i == 0 or line[i - 1] in " \t":
                return i
    return -1


def _yaml_key_pos(line):
    """键后面那个冒号的下标；不是 key: value 行返回 -1。"""
    in_s = in_d = False
    for i, c in enumerate(line):
        if c == "'" and not in_d:
            in_s = not in_s
        elif c == '"' and not in_s:
            in_d = not in_d
        elif c == ':' and not in_s and not in_d:
            return i
    return -1


def _yaml_index(lines):
    """扫一遍行，返回 [(行号, 缩进, 路径元组, 值文本)]。

    值文本为空表示这一行是个段（下面还有子键）。
    """
    stack = []                                  # [(缩进, 键名)]
    out = []
    for i, raw in enumerate(lines):
        body_raw = raw.strip()
        if not body_raw or body_raw.startswith("#"):
            continue
        indent = len(raw) - len(raw.lstrip(" "))
        cp = _yaml_comment_pos(raw)
        body = raw[:cp] if cp >= 0 else raw
        colon = _yaml_key_pos(body)
        if colon < 0:
            continue
        key = body[:colon].strip()
        rest = body[colon + 1:].strip()
        while stack and stack[-1][0] >= indent:
            stack.pop()
        path = tuple(k for _, k in stack) + (key,)
        if not rest:
            stack.append((indent, key))
        out.append((i, indent, path, rest))
    return out


def _yaml_section_end(lines, sec_line, sec_indent):
    """某段内容的最后一行之后的下标（用于往段里插新键）。"""
    last = sec_line
    for j in range(sec_line + 1, len(lines)):
        raw = lines[j]
        s = raw.strip()
        if s and not s.startswith("#"):
            indent = len(raw) - len(raw.lstrip(" "))
            if indent <= sec_indent:
                break
            last = j
        elif s.startswith("#") and last == sec_line:
            last = j
    return last + 1


def _fmt_float(val, old=None):
    """浮点数的写法。原值是科学计数法就保持那个风格。"""
    f = float(val)
    if old and ("e" in old or "E" in old):
        mant = old.split("e")[0].split("E")[0]
        dec = len(mant.split(".")[1]) if "." in mant else 0
        return "%.*e" % (max(dec, 1), f)
    r = round(f, 6)
    if r == int(r) and abs(r) < 1e15:
        return "%.1f" % r
    return repr(r)


def _fmt_value(val, old=None):
    """把一个值写成 YAML 标量文本（只产出 C++ 解析器认的写法）。"""
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, int):
        return str(val)
    if isinstance(val, float):
        return _fmt_float(val, old)
    s = str(val)
    if old and len(old) >= 2 and old[0] in "'\"" and old[-1] == old[0]:
        return old[0] + s + old[0]          # 原来带引号就沿用同样的引号
    if not s or s.strip() != s or any(ch in s for ch in ":#[]{}&*!|>%@`,"):
        return "'" + s.replace("'", "''") + "'"
    return s


def _replace_yaml_value(line, new_text):
    """只换掉 line 里的值，键名、缩进、行尾注释原样保留。"""
    cp = _yaml_comment_pos(line)
    comment = line[cp:] if cp >= 0 else ""
    body = line[:cp] if cp >= 0 else line
    colon = _yaml_key_pos(body)
    if colon < 0:
        return line
    prefix = body[:colon + 1]
    tail = body[colon + 1:]
    ws = tail[len(tail.rstrip()):]            # 注释前面的那几个空格
    return prefix + " " + new_text + ws + comment


def rm_config_set(section, values, path=None):
    """把 values 写回参数总源的 section 段（按行替换，注释不丢）。

    section: 段名，支持 'camera.exposure' 这种点号路径
    values:  {键: 值}，值可以是 float / int / bool / str
    返回 True / False。
    """
    path = rm_config_path(path)
    try:
        with open(path, "r", encoding="utf-8") as f:
            text = f.read()
    except Exception as e:                       # noqa: BLE001
        log("[warn] 读参数总源失败：%s（%s）" % (path, e))
        return False

    lines = text.split("\n")
    trailing_nl = text.endswith("\n")
    sec_path = tuple(section.split("."))

    index = _yaml_index(lines)
    sec_line = sec_indent = None
    for (i, indent, p, rest) in index:
        if p == sec_path and not rest:
            sec_line, sec_indent = i, indent
            break
    if sec_line is None:
        log("[warn] %s 里没有 %s 段，没写回" % (path, section))
        return False

    changed = []
    for key, val in values.items():
        target = sec_path + (key,)
        hit = None
        for (i, indent, p, rest) in index:
            if p == target and rest:
                hit = (i, rest)
                break
        if hit is None:
            at = _yaml_section_end(lines, sec_line, sec_indent)
            lines.insert(at, " " * (sec_indent + 2) + "%s: %s"
                         % (key, _fmt_value(val)))
            index = _yaml_index(lines)
        else:
            i, old = hit
            lines[i] = _replace_yaml_value(lines[i], _fmt_value(val, old))
            index = _yaml_index(lines)
        changed.append(key)

    out = "\n".join(lines)
    if trailing_nl and not out.endswith("\n"):
        out += "\n"
    try:
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            f.write(out)
    except Exception as e:                       # noqa: BLE001
        log("[warn] 写回 %s 失败：%s" % (path, e))
        return False
    _RM_CONFIG_CACHE.pop(path, None)
    log("[cfg] 已写回 %s 的 %s 段：%s"
        % (os.path.basename(path), section, ", ".join(changed)))
    return True


def chessboard_defaults(cam_dir=None):
    """从参数总源的 camera.chessboard 段读标定板规格。

    返回 (cols, rows, square_mm, square_y_mm)——capture_calib.py 和 calib.py 都拿它当默认值，
    这样「格边多长」只需要在一个地方填一次。
    square_y_mm 为 0 或空表示与 square_mm 相同（正方格）。
    """
    cb = rm_config_section("camera").get("chessboard")
    if not isinstance(cb, dict) or not cb:
        log("[warn] 参数总源里没有 camera.chessboard 段，用默认 7x7 / 25.0 mm")
        cb = {}
    try:
        cols = int(cb.get("cols") or 7)
        rows = int(cb.get("rows") or 7)
        square = float(cb.get("square_mm") or 25.0)
    except (TypeError, ValueError):
        cols, rows, square = 7, 7, 25.0
    try:
        square_y = float(cb.get("square_y_mm") or 0.0)
    except (TypeError, ValueError):
        square_y = 0.0
    return cols, rows, square, square_y


def make_writer(path_without_ext, fps, size):
    """优先 mp4v 写 mp4，失败退回 MJPG 写 avi。返回 (writer, 路径)。

    注意：mp4v（MPEG-4 Part 2）的 timebase 分母上限 65535，即 fps 不能超过 65.535，
    84 fps 这类高帧率下 mpeg4 编不出来，只能退回 avi。
    """
    import cv2
    for suffix, fourcc in ((".mp4", "mp4v"), (".avi", "MJPG")):
        if suffix == ".mp4" and fps > 60:
            continue
        path = path_without_ext + suffix
        try:
            writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*fourcc), fps, size)
            if writer.isOpened():
                return writer, path
            writer.release()
        except Exception:                            # noqa: BLE001
            pass
    return None, None


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #

def build_backend(choice, device_index):
    if choice in ("auto", "mvs"):
        try:
            return MvsBackend()
        except Exception as e:                        # noqa: BLE001
            if choice == "mvs":
                raise
            log("[warn] MVS 后端不可用：%s" % str(e).splitlines()[0])
            log("[warn] 回退到 OpenCV 后端（只能读画面，参数基本读不到）")
    return OpenCvBackend(device_index)


def dump_params(backend, out_json=None):
    params = backend.get_params()
    log("\n===== 相机参数 =====")
    if not params:
        log("（没有读到任何参数）")
    for node, info in params.items():
        log("  %-28s = %-14s  %s" % (node, info["value"], info.get("desc", "")))
    if out_json:
        d = os.path.dirname(out_json)
        if d:
            os.makedirs(d, exist_ok=True)
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump({"camera_model": CAMERA_MODEL,
                       "backend": backend.name,
                       "time": datetime.now().isoformat(timespec="seconds"),
                       "params": params}, f, ensure_ascii=False, indent=2)
        log("\n参数已保存：%s" % out_json)
    return params


DARK_THRESHOLD = 12.0      # 平均亮度低于这个值，基本等于黑屏


def warn_if_dark(img, where=""):
    """画面太暗时给一句能直接照抄的命令。"""
    try:
        m = float(img.mean())
    except Exception:                                # noqa: BLE001
        return None
    if m < DARK_THRESHOLD:
        log("[warn] 画面很暗（平均亮度 %.1f，阈值 %.0f）%s" % (m, DARK_THRESHOLD, where))
        log("       提亮：--auto-bright（默认就开，除非给了 --exposure/--gain）")
        log("       手动：--gain 12 或 --auto-gain continuous；或加大 --exposure（会掉帧率）")
    return m


def update_config_exposure(exposure_us, gain_db, path=None):
    """把定好的曝光/增益写回参数总源的 camera.exposure 段。

    按行替换，别的段和注释原样保留（C++ 端读的是同一个文件，不能把它重排）。
    """
    ok = rm_config_set("camera.exposure", {
        "exposure_time_us": int(round(exposure_us)),
        "gain_db": round(float(gain_db), 2),
        "exposure_auto": False,
        "gain_auto": False,
    }, path=path)
    if ok:
        log("[auto] 已写回 %s 的 camera.exposure：exposure_time_us=%d  gain_db=%.2f"
            % (os.path.basename(rm_config_path(path)),
               int(round(exposure_us)), float(gain_db)))
    else:
        log("[warn] 写回参数总源失败：%s" % rm_config_path(path))
    return ok


def parse_band(text, default=(45.0, 70.0)):
    """把 "45,70" / "45~70" / [45, 70] 解析成 (低, 高)。"""
    if isinstance(text, (list, tuple)) and len(text) >= 2:
        text = "%s,%s" % (text[0], text[1])
    try:
        s = str(text).replace("，", ",").replace("~", ",").replace("-", ",")
        parts = [float(p) for p in s.replace(" ", "").split(",") if p]
        if len(parts) >= 2:
            lo, hi = parts[0], parts[1]
            if hi < lo:
                lo, hi = hi, lo
            return (max(1.0, lo), max(lo + 1.0, hi))
    except Exception:                                # noqa: BLE001
        pass
    return default


def auto_bright(backend, target=(45.0, 70.0), min_fps=60.0, max_gain=12.0,
                samples=10, max_iter=12):
    """把画面自动调到目标亮度带，返回 (曝光us, 增益dB, 实测亮度)。

    先加曝光、后加增益，因为这两件事的代价不一样：

    * 曝光只是把帧率压低到一个下限：这台相机实测 12 ms 以内都还能跑 83 fps，
      超过之后帧率 ≈ 1/曝光（30 ms → 35 fps，60 ms → 18 fps）。
      所以「帧率下限 min_fps」直接换算成「曝光上限 1/min_fps」。
    * 增益是拿噪声换亮度（3 dB ≈ 1.41 倍），画面会变糙，能不用就不用。

    结论：只要还能保住 min_fps，就一直接加曝光；曝光顶到帧率上限了才动增益。

    亮度 ≈ 曝光 × 增益（实测近似线性），所以每轮步长取「目标中心 / 实测」的比值，
    两三轮到五六轮就收敛，不用事先猜环境光。
    """
    try:
        cur_t = float(backend._try_get("ExposureTime", "float") or 3000.0)
    except Exception:                                # noqa: BLE001
        cur_t = 3000.0
    try:
        cur_g = float(backend._try_get("Gain", "float") or 0.0)
    except Exception:                                # noqa: BLE001
        cur_g = 0.0

    exp_cap = 1e6 / max(1.0, float(min_fps))
    lo, hi = target
    mid = 0.5 * (lo + hi)

    def measure():
        vals = []
        for _ in range(samples):
            img, _ = backend.read()
            if img is not None:
                vals.append(float(img.mean()))
            time.sleep(0.01)
        return float(np.mean(vals)) if vals else -1.0

    mean = measure()
    if mean < 0:
        log("[auto] 读不到帧，自动调亮跳过")
        return cur_t, cur_g, mean
    log("[auto] 起始：曝光 %.0f us、增益 %.1f dB → 亮度 %.1f"
        "（目标 %.0f~%.0f，帧率下限 %.0f fps，曝光上限 %.0f us）"
        % (cur_t, cur_g, mean, lo, hi, min_fps, exp_cap))

    for it in range(max_iter):
        if lo <= mean <= hi:
            break
        if mean < lo:
            factor = min(3.0, max(1.2, mid / max(mean, 0.3)))
            new_t = min(exp_cap, cur_t * factor)
            if new_t <= cur_t * 1.02:                # 曝光已经顶到帧率上限了
                if cur_g >= max_gain - 1e-6:
                    log("[auto] 曝光（受 %.0f fps 下限限制，上限 %.0f us）和增益（%.1f dB）"
                        "都到顶了，亮度只能到 %.1f" % (min_fps, exp_cap, max_gain, mean))
                    log("       要更亮就放宽限制：--min-fps 30（用帧率换亮度）"
                        " 或 --max-gain 16（用噪点换亮度）")
                    break
                cur_g = min(float(max_gain), cur_g + 3.0)
                backend._try_set("Gain", float(cur_g), quiet=True)
                log("[auto] 曝光到帧率上限（%.0f us），增益提到 %.1f dB" % (new_t, cur_g))
            else:
                cur_t = new_t
                backend._try_set("ExposureTime", float(cur_t), quiet=True)
        else:                                        # 太亮了：先收曝光，曝光到底再收增益
            new_t = max(500.0, cur_t * min(0.85, max(0.4, mid / max(mean, 1.0))))
            if new_t >= cur_t * 0.98:
                if cur_g <= 0.0:
                    break
                cur_g = max(0.0, cur_g - 3.0)
                backend._try_set("Gain", float(cur_g), quiet=True)
                log("[auto] 曝光已到底，增益降到 %.1f dB" % cur_g)
            else:
                cur_t = new_t
                backend._try_set("ExposureTime", float(cur_t), quiet=True)
        time.sleep(0.25)
        mean = measure()
        log("[auto] 第 %d 轮：曝光 %.0f us  增益 %.1f dB → 亮度 %.1f"
            % (it + 1, cur_t, cur_g, mean))

    log("[auto] 定档：曝光 %.0f us  增益 %.1f dB → 亮度 %.1f" % (cur_t, cur_g, mean))
    return cur_t, cur_g, mean


def apply_settings(backend, args):
    """把命令行参数落到相机上。

    手动给曝光/增益之前，必须先把对应的 Auto 节点关掉，
    否则相机的一键自动会立刻把手动值顶掉（表现为「设了没反应」）。
    """
    if args.exposure is not None:
        backend.set_param("ExposureAuto", 0, kind="enum")   # Off = 手动
        log("[set] ExposureTime = %s us（已关闭自动曝光）" % args.exposure)
        backend.set_param("ExposureTime", float(args.exposure))
    if args.gain is not None:
        backend.set_param("GainAuto", 0, kind="enum")       # Off = 手动
        log("[set] Gain = %s dB（已关闭自动增益）" % args.gain)
        backend.set_param("Gain", float(args.gain))
    if getattr(args, "auto_exposure", "") in ("off", "once", "continuous"):
        m = {"off": 0, "once": 1, "continuous": 2}
        backend.set_param("ExposureAuto", m[args.auto_exposure], kind="enum")
        log("[set] ExposureAuto = %s" % args.auto_exposure)
    if getattr(args, "auto_gain", "") in ("off", "once", "continuous"):
        m = {"off": 0, "once": 1, "continuous": 2}
        backend.set_param("GainAuto", m[args.auto_gain], kind="enum")
        log("[set] GainAuto = %s" % args.auto_gain)
    if args.width and args.height:
        log("[set] 分辨率 = %sx%s" % (args.width, args.height))
        backend.set_param("Width", int(args.width))
        backend.set_param("Height", int(args.height))
    if args.fps:
        log("[set] AcquisitionFrameRate = %s" % args.fps)
        backend.set_param("AcquisitionFrameRateEnable", True)
        backend.set_param("AcquisitionFrameRate", float(args.fps))
    if args.roi:
        try:
            x, y, w, h = [int(v) for v in args.roi.replace(" ", "").split(",")]
            log("[set] Offset = (%d,%d) 尺寸 %dx%d" % (x, y, w, h))
            backend.set_param("OffsetX", x)
            backend.set_param("OffsetY", y)
            backend.set_param("Width", w)
            backend.set_param("Height", h)
        except Exception:                            # noqa: BLE001
            log("[warn] --roi 格式应为 x,y,w,h")


def gui_available():
    """当前 opencv 是否带 highgui（headless 版没有 imshow）。"""
    try:
        import cv2
    except Exception:                                # noqa: BLE001
        return False
    if not hasattr(cv2, "imshow"):
        return False
    try:
        cv2.namedWindow("__probe__", cv2.WINDOW_NORMAL)
        cv2.destroyWindow("__probe__")
        return True
    except Exception:                                # noqa: BLE001
        return False


class SingleInstance:
    """单实例锁：防止重复启动导致窗口越开越多、相机被抢。"""

    def __init__(self, path):
        self.path = path
        self.fh = None

    def acquire(self):
        import msvcrt
        try:
            d = os.path.dirname(self.path)
            if d:
                os.makedirs(d, exist_ok=True)
            if not os.path.exists(self.path):
                with open(self.path, "wb"):
                    pass
            self.fh = open(self.path, "r+b")
            self.fh.seek(0)
            msvcrt.locking(self.fh.fileno(), msvcrt.LK_NBLCK, 1)   # 锁住第 0 字节
            # pid 写在第 1 字节往后，不动被锁的那一字节
            self.fh.seek(1)
            self.fh.write((" pid=%d" % os.getpid()).encode())
            self.fh.flush()
            return True
        except Exception:                            # noqa: BLE001
            if self.fh is not None:
                try:
                    self.fh.close()
                except Exception:                    # noqa: BLE001
                    pass
                self.fh = None
            return False

    def release(self):
        import msvcrt
        if self.fh is None:
            return
        try:
            self.fh.seek(0)
            msvcrt.locking(self.fh.fileno(), msvcrt.LK_UNLCK, 1)
        except Exception:                            # noqa: BLE001
            pass
        try:
            self.fh.close()
        except Exception:                            # noqa: BLE001
            pass
        self.fh = None


def capture(backend, args):
    import cv2

    out_dir = os.path.abspath(args.out)
    os.makedirs(out_dir, exist_ok=True)
    stem = os.path.join(out_dir, "%s_%s" % (CAMERA_MODEL, now_str()))

    preview = not args.no_preview
    if preview and not gui_available():
        log("[warn] 当前 opencv 没有 GUI 支持（headless 版），预览已自动关闭")
        log("       需要画面窗口就装完整版：pip uninstall -y opencv-python-headless && pip install opencv-python")
        preview = False

    writer = None
    video_path = None
    t_start = time.perf_counter()
    frames = 0
    total_bytes = 0
    first_saved = False
    pending = []            # 先攒几帧，量出真实帧率再开录像（否则视频会慢放）
    measured_fps = None
    write_acc = 0.0         # 丢帧计数：录像帧率低于采集帧率时按比例丢，保持实时
    step = 1.0
    win = None
    win_name = "%s  %s  pid=%d" % (CAMERA_MODEL, backend.name, os.getpid())
    log("\n===== 开始采集（Ctrl+C 结束）=====")

    def write_frame(img):
        """按 step 比例丢帧后写入视频。"""
        nonlocal write_acc
        if writer is None:
            return
        write_acc += 1.0
        if write_acc >= step:
            write_acc -= step
            writer.write(img)

    try:
        while True:
            img, nbytes = backend.read()
            if img is None:
                time.sleep(0.005)
                if time.perf_counter() - t_start > 5 and frames == 0:
                    log("[warn] 连续 5 秒没取到帧，检查相机连接与触发模式（TriggerMode 须为 off）")
                    break
                continue
            frames += 1
            total_bytes += nbytes

            h, w = img.shape[:2]

            # 前 20 帧用来测真实帧率
            if writer is None and measured_fps is None:
                pending.append((img, nbytes))
                if len(pending) < 20:
                    if args.seconds and (time.perf_counter() - t_start) >= args.seconds:
                        break
                    continue
                dt = time.perf_counter() - t_start
                measured_fps = len(pending) / dt if dt > 0 else 30.0
                fps = args.fps if args.fps else measured_fps
                writer, video_path = make_writer(stem, fps, (w, h))
                if writer is None:
                    log("[error] 无法创建视频文件，停止录像")
                else:
                    log("[rec] 视频：%s  (%dx%d @ %.1f fps，实测 %.1f fps)"
                        % (video_path, w, h, fps, measured_fps))
                # 录像帧率低于采集帧率时按比例丢帧，避免视频变成慢放
                step = max(1.0, measured_fps / fps) if fps > 0 else 1.0
                for pim, _ in pending:
                    write_frame(pim)
                    if not first_saved:
                        png = stem + "_first_frame.png"
                        if imwrite(png, pim):
                            log("[rec] 首帧：%s" % png)
                        else:
                            log("[warn] 首帧保存失败：%s" % png)
                        warn_if_dark(pim, "（录像开始时）")
                        first_saved = True
                pending = []
                continue

            if writer is not None:
                if not first_saved:
                    png = stem + "_first_frame.png"
                    if imwrite(png, img):
                        log("[rec] 首帧：%s" % png)
                    else:
                        log("[warn] 首帧保存失败：%s" % png)
                    first_saved = True
                write_frame(img)

            if args.save_frames and frames % max(1, args.save_frames) == 0:
                imwrite("%s_f%05d.png" % (stem, frames), img)

            if preview:
                try:
                    shown = img
                    if 0 < args.preview_scale < 1:
                        shown = cv2.resize(img, None, fx=args.preview_scale, fy=args.preview_scale,
                                           interpolation=cv2.INTER_NEAREST)
                    # 窗口只创建一次并固定尺寸，避免每帧重建导致窗口乱跳
                    if win is None:
                        cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
                        cv2.resizeWindow(win_name, shown.shape[1], shown.shape[0])
                        win = win_name
                    cv2.imshow(win, shown)
                    try:
                        cv2.setWindowTitle(win, "%s  %.0f fps" % (win_name,
                                frames / max(1e-6, time.perf_counter() - t_start)))
                    except Exception:                # noqa: BLE001
                        pass
                    if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                        log("[info] 收到退出指令")
                        break
                except Exception as e:                # noqa: BLE001
                    log("[warn] 预览不可用，已关闭：%s" % str(e).splitlines()[0])
                    preview = False

            if args.seconds and (time.perf_counter() - t_start) >= args.seconds:
                break
    except KeyboardInterrupt:
        log("\n[info] Ctrl+C 停止")
    finally:
        if writer is not None:
            writer.release()
        elif pending:
            # 没攒够 20 帧就结束了，按当前帧率把已拍的写出去
            dt = time.perf_counter() - t_start
            fps = args.fps if args.fps else (len(pending) / dt if dt > 0 else 30.0)
            writer, video_path = make_writer(stem, fps, (pending[0][0].shape[1], pending[0][0].shape[0]))
            if writer is not None:
                for pim, _ in pending:
                    writer.write(pim)
                writer.release()
        dt = time.perf_counter() - t_start
        log("\n===== 采集结束 =====")
        log("帧数        : %d" % frames)
        log("实际帧率    : %.1f fps" % (frames / dt if dt > 0 else 0))
        log("数据量      : %.1f MB" % (total_bytes / 1048576.0))
        if video_path and os.path.exists(video_path):
            log("录像文件    : %s (%.1f MB)" % (video_path, os.path.getsize(video_path) / 1048576.0))
        backend.close()
        if preview:
            # 必须清干净：否则崩溃残留的窗口会一直堆在桌面上
            try:
                cv2.destroyAllWindows()
            except Exception:                        # noqa: BLE001
                pass
    return video_path


def photo_mode(backend, args):
    """交互拍照模式：空格键拍照，Q/ESC 退出。

    棋盘格标定的照片就是这么拍的：举着板子调好角度，按空格存一张。
    """
    import cv2

    if not gui_available():
        log("[error] 拍照模式需要 GUI（opencv 没有 highgui），请装完整版 opencv-python")
        return 1

    photo_dir = os.path.abspath(args.photo_dir)
    os.makedirs(photo_dir, exist_ok=True)
    win_name = "%s  PHOTO mode  pid=%d" % (CAMERA_MODEL, os.getpid())
    count = 0
    frames_seen = 0
    win = None
    log("\n===== 拍照模式 =====")
    log("  空格 = 拍照    Q / ESC = 退出")
    log("  照片目录：%s" % photo_dir)

    try:
        while True:
            img, _ = backend.read()
            if img is None:
                time.sleep(0.005)
                continue
            shown = img
            if count == 0 and frames_seen == 0:
                frames_seen += 1
                warn_if_dark(img, "（拍照模式，角点可能检测不到）")
            if 0 < args.preview_scale < 1:
                shown = cv2.resize(img, None, fx=args.preview_scale, fy=args.preview_scale,
                                   interpolation=cv2.INTER_NEAREST)
            h, w = shown.shape[:2]
            # 画面上的提示（putText 只认 ASCII）
            cv2.putText(shown, "SPACE: capture   Q/ESC: quit", (12, 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(shown, "SPACE: capture   Q/ESC: quit", (12, 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(shown, "saved: %d" % count, (12, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(shown, "saved: %d" % count, (12, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 1, cv2.LINE_AA)

            if win is None:
                cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
                cv2.resizeWindow(win_name, w, h)
                win = win_name
            cv2.imshow(win, shown)
            key = cv2.waitKey(1) & 0xFF
            if key == 32:                       # 空格
                path = os.path.join(photo_dir, "%s_%03d_%s.png"
                                    % (args.photo_prefix, count, now_str()))
                if imwrite(path, img):
                    count += 1
                    log("[shot] %s  (共 %d 张)" % (path, count))
                else:
                    log("[warn] 保存失败：%s" % path)
            elif key in (27, ord("q"), ord("Q")):
                break
    except KeyboardInterrupt:
        log("\n[info] Ctrl+C 停止")
    finally:
        backend.close()
        try:
            cv2.destroyAllWindows()
        except Exception:                        # noqa: BLE001
            pass
    log("[done] 一共拍了 %d 张，目录：%s" % (count, photo_dir))
    return 0


def doctor():
    log("===== 自检 =====")
    ok = False
    try:
        be = MvsBackend()
        log("[ok] MVS SDK 可用：绑定已加载，MV_CC_Initialize 返回 %s" % be._init_ret)
        devs = be._list_devices_impl()
        if devs:
            ok = True
            log("[ok] 枚举到 %d 台相机：" % len(devs))
            for d in devs:
                log("     - [%d] %s  序列号=%s  层=%s"
                    % (d["index"], d["name"], d["serial"], d["layer"]))
        else:
            log("[warn] SDK 正常，但没有枚举到相机")
            log("       → ① 相机是否供电  ② USB3 线是否插在 USB3 口  "
                "③ 设备管理器里有没有 Hikrobot 设备  ④ MVS 客户端 GUI 里能否搜到")
    except Exception as e:                            # noqa: BLE001
        log("[fail] MVS SDK 不可用：%s" % str(e).splitlines()[0])
    try:
        devs = OpenCvBackend.list_devices()
        log("[info] OpenCV 可见的视频设备：%s" % (devs if devs else "无"))
    except Exception as e:                            # noqa: BLE001
        log("[info] OpenCV 枚举异常：%s" % e)
    log("\n结论：%s" % ("可以开始采集" if ok else "先解决上面的问题"))
    return ok


def list_all():
    found = []
    try:
        be = MvsBackend()
        found = be._list_devices_impl()
    except Exception as e:                            # noqa: BLE001
        log("[warn] MVS SDK 不可用：%s" % str(e).splitlines()[0])
    try:
        have = {f["index"] for f in found}
        found += [d for d in OpenCvBackend.list_devices() if d["index"] not in have]
    except Exception:                                # noqa: BLE001
        pass
    if not found:
        log("没有发现任何相机。检查供电、USB3 线、设备管理器、MVS 客户端。")
        return 1
    log("发现 %d 个视频设备：" % len(found))
    for d in found:
        log("  [%d] %-28s model=%-16s serial=%-14s layer=%s"
            % (d["index"], d["name"], d.get("model", ""), d.get("serial", ""), d.get("layer", "")))
    return 0


def main():
    ap = argparse.ArgumentParser(description="海康 MV-C5016-10UC 取流 / 参数 / 录像",
                                 formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--list", action="store_true", help="列出可用相机后退出")
    ap.add_argument("--doctor", action="store_true", help="自检 SDK 与设备后退出")
    ap.add_argument("--backend", default="auto", choices=["auto", "mvs", "cv"], help="采集后端")
    ap.add_argument("--device", type=int, default=0, help="相机序号")
    ap.add_argument("--seconds", type=float, default=0, help="录制时长（秒），0 = 一直录到 Ctrl+C")
    ap.add_argument("--out", default=DEFAULT_OUT, help="输出目录")
    ap.add_argument("--name", default="", help="录像文件名（不含扩展名）")
    ap.add_argument("--exposure", type=float, default=None, help="曝光时间 us")
    ap.add_argument("--gain", type=float, default=None, help="增益 dB")
    ap.add_argument("--auto-exposure", default="", choices=["", "off", "once", "continuous"],
                    help="自动曝光；不给则保持相机当前设置")
    ap.add_argument("--auto-gain", default="", choices=["", "off", "once", "continuous"],
                    help="自动增益；不给则保持相机当前设置")
    ap.add_argument("--auto-bright", dest="auto_bright", action="store_true", default=None,
                    help="启动后自动把画面调到目标亮度带（默认开；给了 --exposure/--gain 则默认关）")
    ap.add_argument("--no-auto-bright", dest="auto_bright", action="store_false",
                    help="关掉自动调亮，完全按 --exposure/--gain 或 yml 的固定值来")
    ap.add_argument("--target-bright", default="",
                    help="自动调亮的目标亮度带（0~255 的平均灰度），如 45,70；不给则用 yml 里的")
    ap.add_argument("--min-fps", type=float, default=None,
                    help="自动调亮的帧率下限：曝光最多加到 1/min-fps 秒，再暗就靠增益")
    ap.add_argument("--max-gain", type=float, default=None,
                    help="自动调亮允许的最大增益 dB（增益换亮度，越大噪点越多）")
    ap.add_argument("--save-exposure", action="store_true",
                    help="把自动调亮定下来的曝光/增益写回参数总源的 camera.exposure 段")
    ap.add_argument("--config", default=None,
                    help="参数总源路径（默认 jetson\\config\\rm_config.yaml）")
    ap.add_argument("--fps", type=float, default=None, help="帧率")
    ap.add_argument("--width", type=int, default=None, help="宽")
    ap.add_argument("--height", type=int, default=None, help="高")
    ap.add_argument("--roi", default="", help="ROI x,y,w,h")
    ap.add_argument("--pixel", default="", help="像素格式，如 BayerRG8 / BGR8 / Mono8（默认自动选彩色）")
    ap.add_argument("--save-frames", type=int, default=0, help="每隔 N 帧存一张 PNG（0=不存）")
    ap.add_argument("--no-preview", action="store_true", help="不显示预览窗口（后台采集）")
    ap.add_argument("--preview-scale", type=float, default=0.5,
                    help="预览窗口缩放比例，0.5 = 半尺寸显示（默认 0.5，省 CPU）")
    ap.add_argument("--save-params", default="", help="把参数存到这个 json 文件")
    ap.add_argument("--photo", action="store_true",
                    help="交互拍照模式：空格拍照，Q/ESC 退出（标定采图用）")
    ap.add_argument("--photo-dir", default="", help="拍照模式的存图目录（默认 <out>\\photos）")
    ap.add_argument("--photo-prefix", default="photo", help="拍照模式的文件名前缀")
    args = ap.parse_args()

    if args.doctor:
        sys.exit(0 if doctor() else 1)
    if args.list:
        sys.exit(list_all())
    if not args.photo_dir:
        args.photo_dir = os.path.join(os.path.abspath(args.out), "photos")

    # 单实例：防止重复启动把窗口和相机抢成一团
    lock = SingleInstance(os.path.join(os.path.abspath(args.out), ".capture.lock"))
    if not lock.acquire():
        log("[error] 已经有一个采集程序在运行了，先关掉它（或换一个 --out 目录）")
        sys.exit(2)
    import atexit
    atexit.register(lock.release)

    backend = build_backend(args.backend, args.device)
    if args.pixel and hasattr(backend, "_prefer_pixel"):
        backend._prefer_pixel = args.pixel
    if args.config and hasattr(backend, "_config_path"):
        backend._config_path = args.config

    # 自动调亮（默认开）：现场光一变就差十几倍，让相机自己量，不要靠人猜。
    # 显式给了 --exposure/--gain 就默认关掉，那是舰长想自己定死。
    cli_auto = args.auto_bright              # None = 命令行没表态
    if args.auto_bright is None:
        args.auto_bright = args.exposure is None and args.gain is None
    cfg = getattr(backend, "auto_bright_cfg", None)
    if isinstance(cfg, dict):
        locked = set()
        if cli_auto is not None or args.exposure is not None or args.gain is not None:
            locked.add("enabled")            # 命令行定过自动调亮的开关，yml 不许再翻
        if args.target_bright:
            locked.add("target")
        if args.fps or args.min_fps:
            locked.add("min_fps")
        if args.max_gain is not None:
            locked.add("max_gain")
        if hasattr(backend, "_ab_locked"):
            backend._ab_locked = locked
        cfg["enabled"] = bool(args.auto_bright)
        if args.target_bright:
            cfg["target"] = parse_band(args.target_bright, cfg["target"])
        if args.fps:
            cfg["min_fps"] = float(args.fps)
        elif args.min_fps:
            cfg["min_fps"] = float(args.min_fps)
        if args.max_gain is not None:
            cfg["max_gain"] = float(args.max_gain)

    backend.open(args.device)
    log("\n[ok] 相机已打开（后端 %s）" % backend.name)
    # 默认自由运行（相机最大帧率）；--fps 会把它固定到指定帧率
    if not args.fps:
        backend.set_param("AcquisitionFrameRateEnable", False)
    apply_settings(backend, args)
    if args.auto_bright:
        log("[auto] 要关掉自动调亮：--no-auto-bright（自己给 --exposure/--gain）")
    if args.save_exposure:
        res = getattr(backend, "auto_bright_result", None)
        if res and res[2] > 0:
            update_config_exposure(res[0], res[1], path=args.config)
    params_json = args.save_params or os.path.join(os.path.abspath(args.out),
                                                    "camera_params_%s.json" % now_str())
    dump_params(backend, params_json)
    if args.photo:
        sys.exit(photo_mode(backend, args))
    capture(backend, args)


if __name__ == "__main__":
    main()
