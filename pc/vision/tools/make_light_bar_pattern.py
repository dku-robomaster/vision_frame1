"""make_light_bar_pattern.py —— 生成 1:1 的灯条纸样（验物点绝对尺寸用）。

为什么要这张纸：
    物点 132 × 54 mm 是从官方图纸量出来的，还差最后一环——绝对尺寸的实测校验。
    而 PnP 解的是**光心**到目标平面的距离，光心在镜头内部量不到，所以不能用
    「卷尺量镜头到纸面」。这张纸只提供「一个已知尺寸的平面靶标」，配合
    pc\vision\06_pnp.py 的 --pattern-board（棋盘格当尺子）或 --pattern-pair（差分法）使用。

★ 打印补偿：
    很多打印机默认「适应页面 / 缩放以适合」，会把整页缩小几个到十几个百分点。
    所以先打一张，用直尺量底部那条 100 mm 校验尺，把**实测值**传进来，
    程序按 100/实测 反向放大重出一版；用同样设置再打，就能得到真正的 1:1。
        python pc\\vision\\tools\\make_light_bar_pattern.py --ruler-measured 91

用法：
    python pc\\vision\\tools\\make_light_bar_pattern.py                       # 正常版
    python pc\\vision\\tools\\make_light_bar_pattern.py --ruler-measured 91    # 补偿版
→ 产出 pc\\out\\pattern\\ 下的 png 与 pdf
"""

import argparse
import os
import sys

from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))

DPI = 300
PAGE_W_MM, PAGE_H_MM = 297.0, 210.0     # A4 横向

BAR_W_MM = 22.0                          # 单条灯条宽（官方图量得 ≈22）
BAR_H_MM = 54.0                          # 灯条有效段长
SPAN_MM = 132.0                          # 两条灯条外缘跨距（= 物点矩形宽）
RULER_MM = 100.0                         # 底部校验尺设计长度


def font(size_px):
    for name in ("msyh.ttc", "simhei.ttf", "arial.ttf"):
        try:
            return ImageFont.truetype(name, size_px)
        except OSError:
            continue
    return ImageFont.load_default()


def main():
    ap = argparse.ArgumentParser(description="生成 1:1 灯条纸样")
    ap.add_argument("--ruler-measured", type=float, default=0.0,
                    help="打印件上量到的 100 mm 校验尺实际长度(mm)。给了就按 100/实测 反向补偿")
    args = ap.parse_args()

    f = RULER_MM / args.ruler_measured if args.ruler_measured > 0 else 1.0

    def PX(v):      # 页面坐标（不补偿）
        return int(round(v * DPI / 25.4))

    def G(v):       # 设计尺寸（按 f 补偿）
        return int(round(v * f * DPI / 25.4))

    W, H = PX(PAGE_W_MM), PX(PAGE_H_MM)
    img = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(img)

    cx = W // 2
    cy = PX(76)
    bar_w, bar_h, half_span = G(BAR_W_MM), G(BAR_H_MM), G(SPAN_MM / 2.0)

    # ---- 两条灯条 ----
    for sign in (-1, 1):
        outer = cx + sign * half_span
        x0 = outer - bar_w if sign > 0 else outer
        y0 = cy - bar_h // 2
        d.rectangle([x0, y0, x0 + bar_w, y0 + bar_h], fill=(0, 0, 0))

    rect = [cx - half_span, cy - bar_h // 2, cx + half_span, cy + bar_h // 2]

    # ---- 物点矩形（红色虚线示意）----
    step = G(4)
    for x in range(rect[0], rect[2], step * 2):
        d.line([x, rect[1], min(x + step, rect[2]), rect[1]], fill=(200, 0, 0), width=1)
        d.line([x, rect[3], min(x + step, rect[2]), rect[3]], fill=(200, 0, 0), width=1)
    for y in range(rect[1], rect[3], step * 2):
        d.line([rect[0], y, rect[0], min(y + step, rect[3])], fill=(200, 0, 0), width=1)
        d.line([rect[2], y, rect[2], min(y + step, rect[3])], fill=(200, 0, 0), width=1)

    # ---- 中心十字 ----
    cross = PX(4)
    d.line([cx - cross, cy, cx + cross, cy], fill=(160, 160, 160), width=1)
    d.line([cx, cy - cross, cx, cy + cross], fill=(160, 160, 160), width=1)

    # ---- 尺寸标注 ----
    ty = rect[1] - PX(13)
    d.line([rect[0], ty, rect[2], ty], fill=(0, 0, 0), width=2)
    d.line([rect[0], ty - PX(3), rect[0], ty + PX(3)], fill=(0, 0, 0), width=2)
    d.line([rect[2], ty - PX(3), rect[2], ty + PX(3)], fill=(0, 0, 0), width=2)
    d.text((cx - PX(9), ty - PX(11)), "132 mm", font=font(PX(5.5)), fill=(0, 0, 0))

    lx = rect[0] - PX(12)
    d.line([lx, rect[1], lx, rect[3]], fill=(0, 0, 0), width=2)
    for yy in (rect[1], rect[3]):
        d.line([lx - PX(3), yy, lx + PX(3), yy], fill=(0, 0, 0), width=2)
    d.text((lx - PX(17), cy - PX(4)), "54 mm", font=font(PX(5.5)), fill=(0, 0, 0))

    # ---- 标题 ----
    title = "灯条纸样 132 × 54 mm"
    if f != 1.0:
        title += "（补偿版 ×%.3f）" % f
    d.text((PX(18), PX(12)), title, font=font(PX(8.5)), fill=(0, 0, 0))

    # ---- 说明（从图案下方开始排，自动跟随图案大小）----
    notes = [
        "1) 打印务必选「实际大小 / 100%」，不要勾选适应页面、不要缩放",
        "2) 打印后用直尺量下方校验尺。不是 100.0 mm 也没关系：把实测值 L 记下，",
        "   跑 pc\vision\06_pnp.py --pattern-board 图.jpg --ruler-measured L 即可剔除打印缩放的干扰",
        "3) 方法一（推荐）：把这张纸和棋盘格贴在同一块硬板上（同一平面、间隔 10 cm 以上）拍一张，",
        "   跑 python pc\vision\06_pnp.py --pattern-board 那张图.jpg —— 棋盘格当尺子量出纸样真实尺寸",
        "4) 方法二：只有纸样也行。沿直线把纸样挪一段，量「移动的位移」（不必量到镜头的距离），",
        "   两个位置各拍一张：python pc\vision\06_pnp.py --pattern-pair A.jpg B.jpg --delta 0.5",
        "5) 不要用卷尺量「镜头到纸面」：PnP 要的是光心距离，光心在镜头内部，量不到",
    ]
    if f == 1.0:      # 只有正常版才提示「怎么出补偿版」
        notes.append("6) 想要 1:1 的纸样：加 --ruler-measured L 再生成一版补偿纸样")
    ny = cy + bar_h // 2 + PX(13)
    for t in notes:
        d.text((PX(18), ny), t, font=font(PX(5.0)), fill=(50, 50, 50))
        ny += PX(6.6)

    # ---- 校验尺（页面底部）----
    ry = H - PX(21)
    rx0 = PX(38)
    d.line([rx0, ry, rx0 + G(RULER_MM), ry], fill=(0, 0, 0), width=max(1, PX(0.8)))
    for i in range(11):
        x = rx0 + G(RULER_MM / 10.0) * i
        d.line([x, ry - PX(3), x, ry + PX(3)], fill=(0, 0, 0), width=max(1, PX(0.6)))
    d.text((rx0, ry - PX(9)), "校验尺：这两端必须正好 100.0 mm（不是 100 就说明打印被缩放）",
           font=font(PX(4.8)), fill=(0, 0, 0))

    if ny > ry - PX(12):
        print("[warn] 版式可能压到校验尺（补偿倍数 f=%.3f 偏大）" % f)

    out_dir = os.path.join(ROOT, "pc", "out", "pattern")
    os.makedirs(out_dir, exist_ok=True)
    suffix = "" if f == 1.0 else "_补偿x%.3f" % f
    png = os.path.join(out_dir, "灯条纸样_132x54mm%s.png" % suffix)
    pdf = os.path.join(out_dir, "灯条纸样_132x54mm%s.pdf" % suffix)
    img.save(png, dpi=(DPI, DPI))
    img.save(pdf, "PDF", resolution=DPI)

    print("生成：")
    print("  %s" % png)
    print("  %s" % pdf)
    print()
    if f != 1.0:
        print("补偿：实测校验尺 %.1f mm → 反向放大 ×%.4f（请用**同样的打印设置**再打一版）"
              % (args.ruler_measured, f))
        print("      期望结果：校验尺 = 100.0 mm，两条黑条外缘跨距 = 132.0 mm")
    else:
        print("纸面设计几何（打印后应完全一致）：")
        print("  每条黑条 %.1f × %.1f mm" % (BAR_W_MM, BAR_H_MM))
        print("  两黑条外缘跨距 %.1f mm（= 物点矩形宽）" % SPAN_MM)
        print("  两黑条内缘间距 %.1f mm" % (SPAN_MM - 2 * BAR_W_MM))
        print("  底部校验尺 %.1f mm" % RULER_MM)
        print()
        print("若打印后量出来不是这个尺寸：把校验尺的**实测值**传进来重生成一版，")
        print("例如实测 91 mm → python pc\\vision\\tools\\make_light_bar_pattern.py --ruler-measured 91")
    return 0


if __name__ == "__main__":
    sys.exit(main())
