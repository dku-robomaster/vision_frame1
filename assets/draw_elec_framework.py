# -*- coding: utf-8 -*-
"""生成 RM 步兵电控框架框图 (PNG)。"""
import os, math
from PIL import Image, ImageDraw, ImageFont

W, H = 2400, 1720
BG = "#f6f7f9"
img = Image.new("RGB", (W, H), BG)
d = ImageDraw.Draw(img)

FONT_DIR = r"C:\Windows\Fonts"
def pick(*names):
    for n in names:
        p = os.path.join(FONT_DIR, n)
        if os.path.exists(p):
            return p
    raise RuntimeError("font not found")

FP = pick("msyh.ttc", "simhei.ttf", "msyh.ttf")
FB = pick("msyhbd.ttc", "simhei.ttf", "msyhbd.ttf")

def F(size, bold=False):
    return ImageFont.truetype(FB if bold else FP, size)

f_title = F(46, True); f_sub = F(24); f_hdr = F(26, True)
f_box = F(25, True);  f_txt = F(21); f_small = F(19)

C = {
    "in":   ("#e9f1fd", "#4a7ebb"),
    "com":  ("#eaf6e8", "#4f9d4a"),
    "arb":  ("#fff3e2", "#d97b1e"),
    "ctl":  ("#fdf0e4", "#c9762a"),
    "safe": ("#fdecec", "#c0392b"),
    "out":  ("#eef1f5", "#5a6672"),
    "rt":   ("#f3edfb", "#7b5ea7"),
    "vis":  ("#fdeaf3", "#c94f8a"),
    "task": ("#eef4fb", "#54749c"),
    "note": ("#fffbe6", "#b99a2f"),
}

def box(x, y, w, h, title, lines, kind, tag=None, radius=16):
    bg, edge = C[kind]
    d.rounded_rectangle([x, y, x + w, y + h], radius=radius, fill=bg, outline=edge, width=3)
    d.text((x + 18, y + 12), title, font=f_box, fill="#1d2733")
    ty = y + 46
    for ln in lines:
        d.text((x + 22, ty), "· " + ln, font=f_txt, fill="#3c4653")
        ty += 28
    if tag:
        tw = d.textlength(tag, font=f_small) + 18
        d.rounded_rectangle([x + w - tw - 10, y + 10, x + w - 10, y + 40], radius=8,
                            fill=edge, outline=edge)
        d.text((x + w - tw, y + 14), tag, font=f_small, fill="#ffffff")

def arrow(p1, p2, color="#5a6672", width=4, dashed=False, head=13):
    x1, y1 = p1; x2, y2 = p2
    if dashed:
        L = math.hypot(x2 - x1, y2 - y1); n = max(1, int(L / 16))
        for i in range(n):
            if i % 2 == 0:
                a = i / n; b = min(1.0, (i + 0.55) / n)
                d.line([x1 + (x2 - x1) * a, y1 + (y2 - y1) * a,
                        x1 + (x2 - x1) * b, y1 + (y2 - y1) * b], fill=color, width=width)
    else:
        d.line([x1, y1, x2, y2], fill=color, width=width)
    ang = math.atan2(y2 - y1, x2 - x1)
    for s in (2.6, -2.6):
        d.line([x2, y2, x2 + head * math.cos(ang + s), y2 + head * math.sin(ang + s)],
               fill=color, width=width)

# ---------------- 标题 ----------------
d.text((48, 28), "RoboMaster 步兵 · 电控框架与视觉接口", font=f_title, fill="#11161d")
d.text((50, 88), "STM32F407 (C 板) + FreeRTOS ｜ Jetson Orin Nano 视觉 ｜ 手动 / 自动双通道仲裁 ｜ 1v1 简化策略",
       font=f_sub, fill="#5a6672")

def colhdr(x, y, w, text, color):
    d.rounded_rectangle([x, y, x + w, y + 38], radius=10, fill=color)
    d.text((x + 16, y + 5), text, font=f_hdr, fill="#ffffff")

colhdr(60, 140, 320, "① 输入 / 感知", "#4a7ebb")
colhdr(470, 140, 960, "② 主控 · STM32F407 (C 板) · FreeRTOS", "#3b4856")
colhdr(1500, 668, 340, "③ 执行机构 / 动力", "#7b5ea7")

# ---------------- 主控面板 ----------------
d.rounded_rectangle([470, 175, 1430, 1400], radius=20, fill="#ffffff", outline="#3b4856", width=4)

def sbox(x, y, w, h, title, lines, kind, tag=None):
    bg, edge = C[kind]
    d.rounded_rectangle([x, y, x + w, y + h], radius=12, fill=bg, outline=edge, width=3)
    d.text((x + 16, y + 10), title, font=f_box, fill="#1d2733")
    ty = y + 44
    for ln in lines:
        d.text((x + 20, ty), "· " + ln, font=f_txt, fill="#3c4653")
        ty += 28
    if tag:
        tw = d.textlength(tag, font=f_small) + 18
        d.rounded_rectangle([x + w - tw - 8, y + 8, x + w - 8, y + 38], radius=8,
                            fill=edge, outline=edge)
        d.text((x + w - tw, y + 12), tag, font=f_small, fill="#ffffff")

sbox(500, 205, 900, 135, "通信层  Communication",
     ["板间通信 UART2 · 上位机 USB CDC",
      "裁判系统协议解析 · 视觉串口收发（帧头 0xAA55 + CRC16 + 时间戳）"], "com")

sbox(500, 360, 900, 172, "感知与状态层  Perception",
     ["遥控映射 · IMU 姿态解算 (AHRS) · 电机编码器 fdb",
      "视觉帧解析 + 有效性校验（NaN / 超时 / 置信度 / 目标 ID 一致性）",
      "裁判状态缓存：敌方颜色 · 血量 · 热量 · 弹速",
      "底盘运动 → 相机自运动 → 用 IMU 补偿 PnP（几何耦合，不是信号耦合）"], "in")

sbox(500, 552, 900, 165, "模式仲裁与状态机  Arbitration",
     ["底盘模式 · 云台模式 · 发射模式（手动 / 自动 / 双通道）",
      "发射权限仲裁器：自动失效时自动降级手动，手动链路始终独立可用",
      "看门狗：视觉心跳超时 > 200 ms → 拒绝下发 + OLED / 蜂鸣器报警"], "arb", tag="关键")

sbox(500, 737, 900, 190, "控制层  Control (PID)",
     ["底盘：麦轮运动学解算 + 4×PID 速度环（vx, vy, wz）",
      "云台：yaw / pitch 双 PID + 串口联动 + 角度限幅",
      "发射：摩擦轮 PID（恒定转速）+ 拨弹 PID（供弹节奏）",
      "机械臂（可选）：六自由度直驱"], "ctl")

sbox(500, 947, 900, 125, "安全与异常处理  Safety",
     ["遥控失联 → 立即停机 · 电机过温 / 超限 → 卸载",
      "弹速异常 · 视觉非法数据 → 拒绝下发，保持当前位"], "safe")

sbox(500, 1092, 900, 120, "输出层  Output",
     ["CAN 报文：M3508 / M2006 / GM6020",
      "PWM：舵机 · 蜂鸣器 · LED · OLED"], "out")

sbox(500, 1232, 900, 160, "FreeRTOS 任务与周期",
     ["通信 2 ms · 底盘 5 ms · 云台 5 ms · 发射 5 ms · IMU 100 Hz",
      "OLED / LED / 音乐 100 ms · 视觉心跳上报 20 ms",
      "任务间仅通过全局结构体与消息队列通信，禁止跨层直接调用"], "task")

# ---------------- 左列 ----------------
box(60, 195, 320, 195, "视觉  Jetson Orin Nano",
    ["相机 → 四点检测 → EKF",
     "→ 目标角 / 距离 / 开火许可",
     "← 云台角 / 弹速 / 机构状态",
     "UART / USB-TTL 双向",
     "只接云台 / 发射"], "vis")

box(60, 405, 320, 190, "图传 / 操作手屏幕",
    ["相机 → 图传（原始画面）",
     "Jetson 本地合成 → 图传（可选）",
     "红 = 落点　绿 = 建议命中点",
     "Jetson → PC：只发坐标/状态",
     "操作手按键 → C 板切模式"], "vis")

box(60, 610, 320, 100, "裁判系统  (UART)",
    ["血量 · 热量 · 弹速 · 状态"], "com")

box(60, 725, 320, 100, "上位机调试  (USB CDC)",
    ["Serial Port Assistant · ROS2"], "com")

box(60, 840, 320, 100, "遥控器 / 键盘",
    ["DBUS · CAN · UART2 可切换"], "in")

box(60, 955, 320, 100, "IMU  BMI088 + IST8310",
    ["四元数 → 姿态角（AHRS）"], "in")

box(60, 1070, 320, 100, "电机编码器反馈  (CAN)",
    ["转速 / 位置 → fdb 反馈"], "in")

box(60, 1185, 320, 100, "限位 · 电压监测",
    ["状态监测与过流保护"], "in")

box(60, 1300, 320, 165, "1v1 简化策略",
    ["只锁单一目标 ID",
     "不做优先级 / 斩杀线",
     "目标丢失→外推后回中",
     "死车（灰板）不追"], "note")

# ---------------- 右列 ----------------
box(1500, 712, 340, 120, "底盘  4×M3508",
    ["麦轮 · 四轮运动学解算"], "rt")
box(1500, 852, 340, 120, "云台  2×GM6020",
    ["yaw / pitch 直连"], "rt")
box(1500, 992, 340, 150, "发射机构",
    ["2×M3508 摩擦轮", "1×M2006 拨弹 · 弹速测量"], "rt")
box(1500, 1162, 340, 120, "电源",
    ["24V 电池 + 保险丝", "摩擦轮大电流单独走线"], "rt")
box(1500, 1300, 340, 110, "机械臂（可选）",
    ["六自由度直驱"], "rt")

# 图例
d.rounded_rectangle([1500, 195, 1840, 640], radius=16, fill="#ffffff", outline="#5a6672", width=3)
d.text((1518, 208), "图例 · 数据流说明", font=f_box, fill="#1d2733")
legend = [("视觉侧数据", "#c94f8a"), ("通信 / 裁判系统", "#4f9d4a"), ("传感器输入", "#4a7ebb"),
          ("控制律与仲裁", "#c9762a"), ("执行机构", "#7b5ea7"), ("保护与异常", "#c0392b")]
ly = 258
for name, col in legend:
    d.rectangle([1520, ly + 4, 1548, ly + 24], fill=col)
    d.text((1562, ly), name, font=f_txt, fill="#3c4653")
    ly += 38
d.line([1520, ly + 6, 1548, ly + 6], fill="#5a6672", width=4)
d.text((1562, ly - 10), "实线 = 控制流 / 数据流", font=f_txt, fill="#3c4653")
ly += 38
for i in range(3):
    d.line([1520 + i * 12, ly + 14, 1528 + i * 12, ly + 14], fill="#5a6672", width=4)
d.text((1562, ly), "虚线 = 图传链路", font=f_txt, fill="#3c4653")
ly += 38
d.text((1520, ly), "箭头方向 = 数据流向", font=f_txt, fill="#3c4653")

# ---------------- 连线 ----------------
arrow((380, 235), (495, 255), color="#c94f8a")
arrow((495, 290), (380, 300), color="#c94f8a")
arrow((220, 392), (220, 403), color="#c94f8a", dashed=True, head=10)
arrow((380, 660), (495, 320), color="#4f9d4a")
arrow((380, 775), (495, 340), color="#4f9d4a")
arrow((380, 890), (495, 430), color="#4a7ebb")
arrow((380, 1005), (495, 462), color="#4a7ebb")
arrow((380, 1120), (495, 892), color="#4a7ebb")
arrow((380, 1235), (495, 1012), color="#c0392b")

arrow((1405, 775), (1495, 775), color="#c9762a")
arrow((1405, 835), (1495, 910), color="#c9762a")
arrow((1405, 895), (1495, 1045), color="#c9762a")
arrow((1405, 955), (1495, 1350), color="#c9762a")

# ---------------- 底部：双通道仲裁 + 辅助瞄准 ----------------
d.rounded_rectangle([60, 1500, 1840, 1700], radius=18, fill="#fffbe6", outline="#b99a2f", width=3)
d.text((84, 1510), "手动 / 自动 双通道仲裁 · 视觉辅助瞄准（两条链路完全解耦）", font=f_box, fill="#4a3d10")

d.rounded_rectangle([84, 1552, 740, 1612], radius=10, fill="#fdeaf3", outline="#c94f8a", width=2)
d.text((100, 1564), "自动通道：视觉 → 目标 yaw/pitch 绝对角 + 距离 + 开火许可", font=f_small, fill="#8c2f5c")
d.rounded_rectangle([84, 1626, 740, 1688], radius=10, fill="#eaf6e8", outline="#4f9d4a", width=2)
d.text((100, 1640), "手动通道：操作手摇杆 → 手动角度（独立，不依赖视觉）", font=f_small, fill="#2f6b2c")

d.rounded_rectangle([768, 1552, 998, 1688], radius=10, fill="#fff3e2", outline="#d97b1e", width=3)
d.text((790, 1564), "仲裁器", font=f_box, fill="#7a4a10")
d.text((782, 1606), "模式：手动 / 自动", font=f_small, fill="#7a4a10")
d.text((782, 1636), "看门狗超时 → 降级手动", font=f_small, fill="#7a4a10")

d.rounded_rectangle([1026, 1552, 1316, 1688], radius=10, fill="#ffffff", outline="#7b5ea7", width=2)
d.text((1044, 1564), "Jetson 叠加图传画面", font=f_small, fill="#4b3a6b")
d.text((1044, 1600), "红十字 = 当前炮口落点", font=f_small, fill="#c0392b")
d.text((1044, 1636), "绿环 = 建议命中位置", font=f_small, fill="#2f6b2c")

d.rounded_rectangle([1344, 1552, 1594, 1688], radius=10, fill="#ffffff", outline="#7b5ea7", width=2)
d.text((1362, 1564), "图传 → 操作手屏幕", font=f_small, fill="#4b3a6b")
d.text((1362, 1600), "操作手把炮筒", font=f_small, fill="#3c4653")
d.text((1362, 1636), "移到绿环即可命中", font=f_small, fill="#3c4653")

d.rounded_rectangle([1622, 1552, 1820, 1688], radius=10, fill="#ffffff", outline="#5a6672", width=2)
d.text((1638, 1564), "云台 / 发射执行", font=f_small, fill="#3c4653")
d.text((1638, 1600), "自动挂掉时", font=f_small, fill="#3c4653")
d.text((1638, 1636), "手动不受影响", font=f_small, fill="#3c4653")

arrow((740, 1582), (768, 1582), color="#c94f8a")
arrow((740, 1656), (768, 1656), color="#4f9d4a")
arrow((998, 1620), (1026, 1620), color="#d97b1e")
arrow((1316, 1620), (1344, 1620), color="#7b5ea7")
arrow((1594, 1620), (1622, 1620), color="#5a6672")

out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "电控框架框图.png")
img.save(out, "PNG")
print("saved:", out, img.size)
