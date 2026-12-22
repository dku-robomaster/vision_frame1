# -*- coding: utf-8 -*-
r"""生成 Jetson 视觉管线框图（PNG）。

两张图：
  jetson管线框图.png     七线程 + UMT 总线 + 三个出口 + 两个配置源
  jetson分层框图.png     源码分层：哪一层归哪个文件、依赖方向

用法：python assets\draw_jetson_framework.py
"""
import math
import os

from PIL import Image, ImageDraw, ImageFont

OUT_DIR = os.path.dirname(os.path.abspath(__file__))

W, H = 2400, 1720
BG = "#f6f7f9"


def pick(*names):
    for n in names:
        p = os.path.join(r"C:\Windows\Fonts", n)
        if os.path.exists(p):
            return p
    raise RuntimeError("font not found")


FP = pick("msyh.ttc", "simhei.ttf", "msyh.ttf")
FB = pick("msyhbd.ttc", "simhei.ttf", "msyhbd.ttc")


def F(size, bold=False):
    return ImageFont.truetype(FB if bold else FP, size)


C = {
    "cam":  ("#e9f1fd", "#4a7ebb"),
    "pipe": ("#eaf6e8", "#4f9d4a"),
    "bus":  ("#fff3e2", "#d97b1e"),
    "cfg":  ("#f3edfb", "#7b5ea7"),
    "out":  ("#eef1f5", "#5a6672"),
    "ec":   ("#fdeaf3", "#c94f8a"),
    "pc":   ("#eef4fb", "#54749c"),
    "note": ("#fffbe6", "#b99a2f"),
    "safe": ("#fdecec", "#c0392b"),
}


class Canvas:
    def __init__(self, w, h, title, subtitle):
        self.img = Image.new("RGB", (w, h), BG)
        self.d = ImageDraw.Draw(self.img)
        self.f_title = F(46, True)
        self.f_sub = F(24)
        self.f_hdr = F(26, True)
        self.f_box = F(25, True)
        self.f_txt = F(21)
        self.f_small = F(19)
        self.f_tiny = F(17)
        self.d.text((48, 28), title, font=self.f_title, fill="#11161d")
        self.d.text((50, 88), subtitle, font=self.f_sub, fill="#5a6672")

    def box(self, x, y, w, h, title, lines, kind, tag=None, tagpos="tr"):
        bg, edge = C[kind]
        self.d.rounded_rectangle([x, y, x + w, y + h], radius=14,
                                 fill=bg, outline=edge, width=3)
        self.d.text((x + 18, y + 11), title, font=self.f_box, fill="#1d2733")
        ty = y + 46
        for ln in lines:
            # 一条内容里可能有 \n（多行），拆开逐行画，避免压字
            for sub in str(ln).split("\n"):
                self.d.text((x + 22, ty), "· " + sub, font=self.f_txt, fill="#3c4653")
                ty += 28
        if tag:
            tw = self.d.textlength(tag, font=self.f_small) + 18
            tx = x + w - tw - 8 if tagpos == "tr" else x + 8
            self.d.rounded_rectangle([tx, y + 8, tx + tw, y + 38], radius=8,
                                     fill=edge, outline=edge)
            self.d.text((tx + 9, y + 12), tag, font=self.f_small, fill="#ffffff")

    def hdr(self, x, y, w, text, color, h=38):
        self.d.rounded_rectangle([x, y, x + w, y + h], radius=10, fill=color)
        self.d.text((x + 16, y + 5), text, font=self.f_hdr, fill="#ffffff")

    def arrow(self, p1, p2, color="#5a6672", width=4, dashed=False, head=13):
        x1, y1 = p1
        x2, y2 = p2
        if dashed:
            L = math.hypot(x2 - x1, y2 - y1)
            n = max(1, int(L / 16))
            for i in range(n):
                if i % 2 == 0:
                    a = i / n
                    b = min(1.0, i / n + 0.55 / n)
                    self.d.line([x1 + (x2 - x1) * a, y1 + (y2 - y1) * a,
                                 x1 + (x2 - x1) * b, y1 + (y2 - y1) * b],
                                fill=color, width=width)
        else:
            self.d.line([x1, y1, x2, y2], fill=color, width=width)
        ang = math.atan2(y2 - y1, x2 - x1)
        for s in (2.6, -2.6):
            self.d.line([x2, y2, x2 + head * math.cos(ang + s), y2 + head * math.sin(ang + s)],
                        fill=color, width=width)

    def elbow(self, pts, color="#4f9d4a", width=4, head=13):
        """折线箭头：pts 是折点序列，最后一段带箭头。"""
        for i in range(len(pts) - 2):
            self.d.line([pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1]],
                        fill=color, width=width)
        x1, y1 = pts[-2]
        x2, y2 = pts[-1]
        self.d.line([x1, y1, x2, y2], fill=color, width=width)
        ang = math.atan2(y2 - y1, x2 - x1)
        for s in (2.6, -2.6):
            self.d.line([x2, y2, x2 + head * math.cos(ang + s), y2 + head * math.sin(ang + s)],
                        fill=color, width=width)

    def label(self, x, y, text, color="#5a6672", font=None):
        self.d.text((x, y), text, font=font or self.f_small, fill=color)

    def save(self, name):
        p = os.path.join(OUT_DIR, name)
        self.img.save(p)
        print("写到", p)


# ══════════════════════════════════════════════════════════════════
#  图 1：管线总图
# ══════════════════════════════════════════════════════════════════
def draw_pipeline():
    c = Canvas(W, 1720, "Jetson 视觉管线 · 线程与数据流",
               "Orin Nano ｜ 八线程 + UMT 消息总线 ｜ 出口：C 板（指令 + 操作手提示）· 调试通道 · 本地画面")
    c.hdr(60, 140, 300, "① 输入", "#4a7ebb")
    c.hdr(430, 140, 900, "② 管线 · 八线程", "#4f9d4a")
    c.hdr(1400, 140, 940, "③ 输出与配置", "#5a6672")

    # ---- 相机 ----
    c.box(60, 200, 300, 150, "海康相机",
          ["MV-CS016-10UC", "USB3 Vision", "1440×1080 BGR8"], "cam")
    c.arrow((360, 275), (430, 275))

    # ---- 管线面板 ----
    c.d.rounded_rectangle([430, 200, 1330, 1180], radius=18, fill="#ffffff",
                          outline="#4f9d4a", width=4)

    px, pw = 470, 380
    qx, qw = 930, 360

    rows_l = [
        (235, "① sensors 采集", ["camera.cpp / mvs_camera.cpp",
                                 "grab() → clone → 发帧", "1440×1080 → 640 letterbox"], "pipe"),
        (395, "② detection 检测", ["trt_module.cpp（TensorRT）",
                                   "阈值 → 逐类 NMS → 反 letterbox", "输出 4 灯条角点 + 类别"], "pipe"),
        (555, "③ predict 预测", ["aimer.cpp：PnP → EKF → 选板",
                                 "angle_solver.cpp：弹道逆解", "assist.cpp：红十字 / 绿环"], "pipe"),
        (715, "④ control 控制", ["mpc.cpp：输出层 MPC",
                                 "限幅 + 斜率限制", "平滑后的云台指令"], "pipe"),
    ]
    rows_r = [
        (235, "⑤ overlay 叠加", ["画框 / 车心 / 预测点", "红十字 / 绿环（辅助瞄准）",
                                 "显示 或 存 PNG"], "pipe"),
        (555, "⑥ io 通信", ["cmd 1：云台指令 50 Hz", "cmd 3：操作手提示 25 Hz",
                            "收 ec_to_vision（弹速等）"], "pipe"),
        (875, "⑦ debug 调试", ["cmd 16：数值帧 25 Hz", "可关（比赛模式自动关）",
                               "⑧ 图像线程 cmd 17 仅 test"], "pipe"),
    ]
    for y, title, lines, kind in rows_l:
        c.box(px, y, pw, 130, title, lines, kind)
    for y, title, lines, kind in rows_r:
        c.box(qx, y, qw, 130, title, lines, kind)

    # ---- 线程之间的箭头 + 话题标签 ----
    ax = px + pw // 2          # 竖直箭头所在的 x

    def v_arrow(y1, y2, topic):
        c.arrow((ax, y1), (ax, y2), color="#4f9d4a")
        c.d.text((ax + 10, (y1 + y2) // 2 - 14), topic, font=F(19, True), fill="#2f7a2f")

    v_arrow(365, 395, "frames")
    v_arrow(525, 555, "dets")
    v_arrow(685, 715, "target")

    # predict → overlay（assist）：走两列之间的空档，折线
    c.elbow([(px + pw, 620), (890, 620), (890, 300), (qx, 300)], color="#4f9d4a")
    c.d.text((852, 276), "assist", font=F(18, True), fill="#2f7a2f")

    # control → io（cmd）：同样走空档
    c.elbow([(px + pw, 780), (890, 780), (890, 700), (qx, 700)], color="#4f9d4a")
    c.d.text((852, 748), "cmd", font=F(18, True), fill="#2f7a2f")

    # ---- UMT 总线 ----
    c.d.rounded_rectangle([470, 1010, 1290, 1090], radius=12, fill="#fff3e2",
                          outline="#d97b1e", width=3)
    c.label(488, 1022, "UMT 消息总线（进程内）", "#8a4b12", F(24, True))
    c.label(820, 1024, "frames · dets · target · cmd · assist", "#8a4b12")
    for x in (560, 660, 1000):
        c.arrow((x, 1010), (x, 875), dashed=True, color="#d97b1e")

    # ---- 输出：与来源线程同高，箭头走直线 ----
    c.box(1400, 235, 940, 130, "操作手端（图传接收端 + 自定义终端）",
          ["视频：官方图传发送端自带相机 720P@30，我们的图送不进去",
           "数据：cmd 3 → C 板 → 官方 0x0310 → 自定义终端在图传画面上画标记"], "out")
    c.arrow((1290, 300), (1400, 300), color="#5a6672", dashed=True)

    c.box(1400, 555, 940, 130, "C 板（电控）  UART",
          ["收 vision_to_ec：云台角/角速度 · 目标距离 · 目标角速度",
           "发 ec_to_vision：实测弹速 v0 · 热量 · 拨弹 · 档位 · 真实云台角"], "ec", tag="cmd 1 / 2")
    c.arrow((1290, 620), (1400, 620), color="#c94f8a")

    c.box(1400, 875, 940, 130, "调试通道 → PC",
          ["debug_frame：云台角 · 飞行时间 · 红十字/绿环像素 · 逐个检测框",
           "后端可切 serial / UDP / file；★ 比赛模式自动关闭"], "pc", tag="cmd 16")
    c.arrow((1290, 940), (1400, 940), color="#54749c")

    # ---- 帧格式提示 ----
    c.d.rounded_rectangle([1400, 1015, 2340, 1090], radius=10, fill="#ffffff",
                          outline="#5a6672", width=2)
    c.label(1418, 1026, "帧格式：SOF 0xA5 | CMD | VER | LEN | PAYLOAD | CRC16（小端）",
            "#3c4653", F(21))

    # ---- 配置 ----
    c.box(1400, 1230, 455, 190, "rm_config.yaml",
          ["参数总源：相机 / 内参 / 外参", "弹道 / 选板 / EKF / MPC",
           "链路 / 运行模式"], "cfg")
    c.box(1885, 1230, 455, 190, "protocol.yaml",
          ["帧格式唯一定义", "字段表（名字 / 类型 / 单位）",
           "三方共用：Jetson / PC / 文档"], "cfg")
    c.arrow((1650, 1230), (1280, 1180), dashed=True, color="#7b5ea7")
    c.arrow((2050, 1230), (1290, 1160), dashed=True, color="#7b5ea7")

    # ---- 底部说明 ----
    c.d.rounded_rectangle([60, 1460, 2340, 1690], radius=16, fill="#ffffff",
                          outline="#5a6672", width=3)
    c.label(88, 1480, "三种运行模式（runtime.mode，也可用 --mode 临时切）", "#1d2733", F(26, True))
    c.d.text((88, 1525), "test         开发调试：全开，往 PC 发调试帧、存合成画面都按配置走",
             font=F(21), fill="#3c4653")
    c.d.text((88, 1560), "competition  比赛：★ 只和 C 板通信，往 PC 发 / 存图 / 开窗口 一律强制关",
             font=F(21), fill="#3c4653")
    c.d.text((88, 1595), "bench        台架：相机 + 推理 + 存图，不对外发任何帧（标定、测帧率用）",
             font=F(21), fill="#3c4653")
    c.d.text((1180, 1525), "启动时会打印一行横幅，说明当前模式与四项开关的实际状态，",
             font=F(21), fill="#3c4653")
    c.d.text((1180, 1560), "不用猜「到底发不发、发不发图」。",
             font=F(21), fill="#3c4653")
    c.d.text((1180, 1595), "配置与代码对不对：rm_config_check（缺键 / 多余键 / 逐键对账）",
             font=F(21), fill="#3c4653")

    c.save("jetson管线框图.png")


# ══════════════════════════════════════════════════════════════════
#  图 2：源码分层
# ══════════════════════════════════════════════════════════════════
def draw_layers():
    c = Canvas(2400, 1420, "Jetson 视觉源码 · 分层与依赖",
               "依赖只向下：上层可以调下层，下层不知道上层存在")

    layers = [
        ("应用层 · 管线编排", "pipeline_main.cpp",
         ["七线程的创建与编排 · 消息总线的发布订阅 · 运行模式"],
         "cfg"),
        ("算法层", "aimer.cpp · predictor.cpp · ballistics.cpp · angle_solver.cpp\n"
                   "mpc.cpp · assist.cpp",
         ["选板 / EKF / 弹道逆解 / MPC / 辅助瞄准标记"], "pipe"),        ("传输层", "transport.cpp · messages.cpp",
         ["帧编解码 · CRC16 · 重同步 · 通道（串口/UDP/文件）\n"
          "应用层消息按字段名编解码"], "ec"),
        ("采集层", "camera.cpp · mvs_camera.cpp · file_camera.cpp",
         ["Camera 抽象（open/grab/close）· 海康 MVS · 离线图片目录"], "cam"),
        ("推理层", "trt_module.cpp",
         ["TensorRT 引擎加载 · letterbox · 阈值 + 逐类 NMS · 反 letterbox"], "pipe"),
        ("基础层", "config.cpp · types.h · pipeline_msgs.hpp",
         ["YAML 子集解析器 · 共享数据结构 · UMT 消息结构"], "bus"),
    ]

    y = 170
    for title, files, lines, kind in layers:
        bg, edge = C[kind]
        file_lines = files.split("\n")
        h = 96 + 28 * len(file_lines) + 28 * len(lines)
        c.d.rounded_rectangle([120, y, 1560, y + h], radius=14, fill=bg,
                              outline=edge, width=3)
        c.d.text((146, y + 14), title, font=F(27, True), fill="#1d2733")
        fy = y + 58
        for fl in file_lines:
            c.d.text((146, fy), fl, font=F(21), fill="#2b3542")
            fy += 28
        ty = fy + 6
        for ln in lines:
            for sub in str(ln).split("\n"):
                c.d.text((146, ty), "· " + sub, font=F(20), fill="#3c4653")
                ty += 26
        y += h + 20

    # 依赖箭头（向下）
    ay = 170
    for title, files, lines, kind in layers:
        file_lines = files.split("\n")
        h = 96 + 28 * len(file_lines) + 28 * len(lines)
        if title != layers[-1][0]:
            c.arrow((200, ay + h), (200, ay + h + 20), color="#5a6672", width=3)
        ay += h + 20

    # 右侧：两个配置文件的作用
    c.box(1640, 170, 700, 300, "rm_config.yaml（参数）",
          ["被 config.cpp 读进内存",
           "· 各模块的 load_xxx_config(cfg) 取自己要的键",
           "· 路径寻址：intrinsics.fx / ballistics.delays_ms.vision",
           "· 诊断：缺键 / 多余键 / 逐键对账（rm_config_check）",
           "· 命令行 --xxx 只是临时覆盖，不是主入口"], "cfg")

    c.box(1640, 520, 700, 300, "protocol.yaml（帧格式）",
          ["被 transport.cpp 读成 Schema（字段名 + 偏移 + 宽度）",
           "· messages.cpp 按字段名 set/get，不写死偏移",
           "· PC 端 proto.py 读同一个文件",
           "· gen_protocol_doc.py 从它生成字段表",
           "· VER + LEN 让加字段不破坏旧接收端"], "cfg")

    c.box(1640, 870, 700, 280, "数据流三段（互相独立）",
          ["① 像素流：相机 → Frame → 图像缓冲",
           "② 目标流：Detection → TargetDecision → TargetCmd",
           "③ 字节流：TargetCmd → vision_to_ec 帧 → 串口",
           "③ 这一段换协议不影响 ①②"], "out")

    c.save("jetson分层框图.png")


if __name__ == "__main__":
    draw_pipeline()
    draw_layers()
