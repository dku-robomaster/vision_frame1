# -*- coding: utf-8 -*-
"""仿真场景：四个装甲板的步兵车，按我们的工业相机参数渲染。

默认用 Text 脚本建四块装甲板；可以用 --armor-model 换 .blend 或建模脚本。
两个运动模式：
    spin       小陀螺：整车绕竖直轴转，速度 deg/s
    translate  规则平动：整车左右走，速度 m/s

用法（Blender 里跑，不开界面）：
    E:\\blender\\blender.exe --background --factory-startup ^
        --python pc\\simulation\\scene.py -- --motion spin --speed 360 --frames 120

产物：
    <out>/frame_000000.png       渲染图
    <out>/ground_truth.json      每一帧、每一块装甲的真值（四个角的像素 + 相机系坐标）
"""
import argparse
import hashlib
import json
import math
import os
import sys

import bpy
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Vector

# ---------------------------------------------------------------- 参数
argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
ap = argparse.ArgumentParser()
ap.add_argument("--motion", default="spin",
                choices=["spin", "translate", "spin+translate"],
                help="spin=小陀螺；translate=在视野里前后左右走；"
                     "spin+translate=边转边走")
ap.add_argument("--speed", type=float, default=360.0,
                help="spin: deg/s；translate: m/s（沿回路的速度）")
ap.add_argument("--trans-speed", type=float, default=1.0,
                help="spin+translate 时平动速度 m/s（沿回路）")
ap.add_argument("--frames", type=int, default=120)
ap.add_argument("--fps", type=int, default=30)
ap.add_argument("--dist", type=float, default=3.0, help="车到相机的距离 m")
ap.add_argument("--width", type=int, default=1440)
ap.add_argument("--height", type=int, default=1080)
ap.add_argument("--out", default="")
ap.add_argument("--samples", type=int, default=16)
ap.add_argument("--bg", default="",
                help="背景图（赛场照片或视频帧）；默认自动从 pc/data/上交视频 抽一帧")
ap.add_argument("--no-bg", action="store_true", help="不要背景，纯色暗场")
ap.add_argument("--transparent", action="store_true",
                help="透明背景（只出装甲，带 alpha，交由 sim.py 合到真实赛场）")
ap.add_argument("--engine", default="auto", choices=["auto", "eevee", "cycles"])
ap.add_argument("--gpu", type=int, default=1, help="1 = 用显卡，0 = 用 CPU")
ap.add_argument("--min-visible-px", type=float, default=4.0,
                help="灯条投影短边小于这个像素就当看不见（不画真值框）")
ap.add_argument("--t0", type=float, default=0.0, help="起始时间秒（分批渲染时接着上一次）")
ap.add_argument("--rebuild", action="store_true", help="忽略 .blend 缓存，重新建模")
ap.add_argument("--save-cache", action="store_true", help="建好后存成 .blend 缓存")
ap.add_argument("--armor-model", default="",
                help="替换装甲板模型：.blend（含前/右/后/左装甲板四个对象）或建模脚本；默认内置 Text")
ap.add_argument("--cache", default="", help="缓存 .blend 路径（通常由 sim.py 传）")
ap.add_argument("--live", action="store_true",
                help="实时持续渲染：不写关键帧、不累积 ground_truth 列表，逐帧按 t 直接设置姿态和灯光并写 frame/gt；与 sim.py --live 配合")
ap.add_argument("--blur", type=float, default=0.5,
                help="运动模糊的快门比例，0 = 关；0.5 就是半个帧周期")
ap.add_argument("--light-hz", type=float, default=0.0,
                help="背景光闪烁频率 Hz，0 = 不闪")
ap.add_argument("--light-amp", type=float, default=0.7,
                help="背景光变化幅度（相对基准亮度的比例）")
ap.add_argument("--led-hot", type=float, default=0.45,
                help="灯条发光色往白拉的程度（0=纯色，真实照片约 0.45）")
ap.add_argument("--exposure", type=float, default=0.0, help="曝光补偿 EV")
ap.add_argument("--bloom", type=float, default=0.0, help="合成器辉光强度（0=关）")
ap.add_argument("--led-boost", type=float, default=1.0, help="灯条自发光倍率")
ap.add_argument("--bg-gain", type=float, default=1.0,
                help="背景板亮度倍数（1.0 = 原图亮度）")
ap.add_argument("--venue", type=float, default=0.35,
                help="赛场顶灯亮度倍率（0=不点灯）。没有它板面全黑、数字是暗红的，"
                     "模型基本认不出来")
a = ap.parse_args(argv)

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
OUT = os.path.abspath(a.out or os.path.join(ROOT, "pc", "out", "sim"))
W, H = a.width, a.height

# 标定是在 1440×1080 下做的，换分辨率必须等比缩放内参
REF_W, REF_H = 1440, 1080
FX = 2403.126545 * W / REF_W
FY = 2374.586301 * H / REF_H
CX = 693.213767 * W / REF_W
CY = 490.470598 * H / REF_H

os.makedirs(os.path.join(OUT, "frames"), exist_ok=True)
os.makedirs(os.path.join(OUT, "gt"), exist_ok=True)

# 场景缓存：建一次模型要十几秒，把建好的场景存成 .blend，之后直接打开加速启动。
ARMOR_MODEL = os.path.abspath(a.armor_model) if a.armor_model else ""
if ARMOR_MODEL and not os.path.isfile(ARMOR_MODEL):
    raise RuntimeError("找不到装甲板模型：%s" % ARMOR_MODEL)
if a.cache:
    BLEND_CACHE = os.path.abspath(a.cache)
elif ARMOR_MODEL:
    _st = os.stat(ARMOR_MODEL)
    _key = "%s|%d|%d" % (ARMOR_MODEL, _st.st_size, _st.st_mtime_ns)
    _tag = hashlib.md5(_key.encode("utf-8")).hexdigest()[:10]
    _stem = os.path.splitext(os.path.basename(ARMOR_MODEL))[0]
    BLEND_CACHE = os.path.join(HERE, "_armor_cache_%s_%s.blend" % (_stem, _tag))
else:
    BLEND_CACHE = os.path.join(HERE, "_armor_cache.blend")
if os.path.exists(BLEND_CACHE) and not a.rebuild:
    bpy.ops.wm.open_mainfile(filepath=BLEND_CACHE)
os.makedirs(os.path.join(OUT, "gt"), exist_ok=True)

# ---------------------------------------------------------------- 建模（或读缓存）
CACHED = os.path.exists(BLEND_CACHE) and not a.rebuild
if CACHED:
    plates = [bpy.data.objects.get(n) for n in
              ["前装甲板", "右装甲板", "后装甲板", "左装甲板"]]
    plates = [p for p in plates if p is not None]
    car = bpy.data.objects.get("car")
    if not plates or car is None:
        CACHED = False

if not CACHED:
    if ARMOR_MODEL and ARMOR_MODEL.lower().endswith(".blend"):
        bpy.ops.wm.open_mainfile(filepath=ARMOR_MODEL)
    else:
        # 建模脚本（默认 Text，或用户传的脚本）自己会建场景，必须让它先跑完。
        _script = ARMOR_MODEL or os.path.join(HERE, "Text")
        _ns = {"__name__": "__armor__"}
        exec(compile(open(_script, encoding="utf-8").read(), _script, "exec"), _ns)

    PLATE_NAMES = ["前装甲板", "右装甲板", "后装甲板", "左装甲板"]
    _missing = [n for n in PLATE_NAMES if bpy.data.objects.get(n) is None]
    if _missing:
        raise RuntimeError("装甲板模型缺少对象：%s（需要前/右/后/左装甲板四个对象）"
                           % "、".join(_missing))
    plates = [bpy.data.objects.get(n) for n in PLATE_NAMES]
    for _p in plates:
        _has_led = any(_o.type == "MESH" and "发光面" in _o.name
                       for _o in [_p] + list(_p.children_recursive))
        if not _has_led:
            raise RuntimeError("装甲板 %s 下没有名字含“发光面”的网格；"
                               "真值靠这些网格取灯条四角" % _p.name)

    keep = set()
    for p in plates:
        keep.add(p.name)
        for ob in p.children_recursive:
            keep.add(ob.name)
    for ob in list(bpy.data.objects):
        if ob.name not in keep:
            bpy.data.objects.remove(ob, do_unlink=True)
    plates = [bpy.data.objects.get(n) for n in PLATE_NAMES
              if bpy.data.objects.get(n)]
    bpy.context.view_layer.update()

    pts = []
    for p in plates:
        pts += [p.matrix_world @ Vector(c) for c in p.bound_box]
    cx = (min(p.x for p in pts) + max(p.x for p in pts)) / 2
    cy = (min(p.y for p in pts) + max(p.y for p in pts)) / 2
    cz = (min(p.z for p in pts) + max(p.z for p in pts)) / 2

    car = bpy.data.objects.new("car", None)
    bpy.context.scene.collection.objects.link(car)
    for p in plates:
        mw = p.matrix_world.copy()
        p.parent = car
        p.matrix_world = mw
    bpy.context.view_layer.update()
    car.location = (-cx, -cy, -cz)
    bpy.context.view_layer.update()

# 车心偏移（缓存和新建都要用）：先把 car 归正为原点无旋转，确保四块板都以 car 为父，
# 再量四块板整体包围盒中心在 car 局部坐标里的位置。
# 旧缓存里 car 可能没被正确居中/父子关系缺失（板子整体偏高约 0.17 m），读缓存时一并修正。
bpy.context.view_layer.update()
car.rotation_euler = (0.0, 0.0, 0.0)
car.location = (0.0, 0.0, 0.0)
if car.animation_data is not None:
    # 缓存里可能留着上次非实时渲染写的关键帧；实时模式不插关键帧，
    # frame_set 会把这些旧关键帧重新套到 car 上，把居中/姿态修正全部覆盖。
    car.animation_data_clear()
bpy.context.view_layer.update()
for p in plates:
    if p.parent is not car:
        mw = p.matrix_world.copy()
        p.parent = car
        p.matrix_world = mw
bpy.context.view_layer.update()
_pts = []
for p in plates:
    _pts += [p.matrix_world @ Vector(c) for c in p.bound_box]
cx = (min(p.x for p in _pts) + max(p.x for p in _pts)) / 2
cy = (min(p.y for p in _pts) + max(p.y for p in _pts)) / 2
cz = (min(p.z for p in _pts) + max(p.z for p in _pts)) / 2
car_center_local = Vector((cx, cy, cz))

# ---------------------------------------------------------------- 相机
for _o in list(bpy.data.objects):
    if _o.type == "CAMERA":
        bpy.data.objects.remove(_o, do_unlink=True)
cd = bpy.data.cameras.new("cam")
cd.sensor_fit = "AUTO"
cd.sensor_width = 36.0
cd.lens = FX * cd.sensor_width / W
cd.shift_x = (W / 2.0 - CX) / W
cd.shift_y = (CY - H / 2.0) / W      # 两个轴都按宽度归一化
cd.clip_start = 0.02
cd.clip_end = 300.0
cam = bpy.data.objects.new("cam", cd)
bpy.context.scene.collection.objects.link(cam)
bpy.context.scene.camera = cam
# 舰长模型的正面对着世界 -Y，机器人竖轴是 +Z。
# 所以相机要站在 -Y 一侧朝 +Y 看（图像右 = +X、上 = +Z），
# 这样看到的就是车正对着我们——和实车视角一致。
cam.rotation_euler = (math.pi / 2, 0.0, 0.0)
cam.location = (0.0, -a.dist, 0.0)
bpy.context.view_layer.update()

SC = bpy.context.scene
SC.render.resolution_x = W
SC.render.resolution_y = H
SC.render.resolution_percentage = 100
SC.render.fps = a.fps
SC.render.image_settings.file_format = "PNG"
SC.render.image_settings.color_mode = "RGBA" if a.transparent else "RGB"
SC.render.film_transparent = bool(a.transparent)
# 引擎选择：auto = 有 GPU 就用 Cycles+OPTIX（质量稳），否则 EEVEE
# auto 用 EEVEE：它本身就跑在显卡上，而且实测比 Cycles+OPTIX 快约 7 倍
# （同一场景 640×480×8 帧：EEVEE 3.1 秒，Cycles GPU 12.5 秒）。
# 想要光追质量再手动 --engine cycles。
eng = a.engine
if eng == "auto":
    eng = "eevee"
if eng == "cycles":
    SC.render.engine = "CYCLES"
    SC.cycles.samples = max(8, a.samples)
    SC.cycles.use_denoising = True
    if a.gpu:
        try:
            prefs = bpy.context.preferences.addons["cycles"].preferences
            prefs.compute_device_type = "OPTIX"
            prefs.get_devices()
            for d in prefs.devices:
                d.use = (d.type == "OPTIX")
            SC.cycles.device = "GPU"
            print("GPU: OPTIX")
        except Exception as e:
            print("GPU 设置失败，退回 CPU：", e)
            SC.cycles.device = "CPU"
    else:
        SC.cycles.device = "CPU"
else:
    SC.render.engine = "BLENDER_EEVEE"
    if hasattr(SC.eevee, "taa_render_samples"):
        SC.eevee.taa_render_samples = max(8, a.samples)
try:
    SC.view_settings.view_transform = "Standard"
except Exception:
    pass

# 运动模糊：EEVEE 的 motion blur 依赖**场景动画**（关键帧），
# 所以下面渲染循环里要先把每帧姿态写成关键帧，再 frame_set + 渲染。
# 实时模式不写关键帧，运动模糊拿不到帧内速度，直接关掉。
if a.blur > 0 and not a.live:
    SC.render.use_motion_blur = True
    SC.render.motion_blur_shutter = float(a.blur)
    for attr, val in (("motion_blur_steps", 8), ("motion_blur_max", 64)):
        if hasattr(SC.eevee, attr):
            setattr(SC.eevee, attr, val)

# 背景光：一盏会周期性变亮的灯，模拟赛场上别的机器人灯条扫过来、
# 或者转播灯周期的明暗变化。用关键帧写进动画，这样运动模糊也会带上它。
bg_lights = []
if a.light_hz > 0:
    for k, (lpos, lpow, lsize) in enumerate((
            ((-1.2, -1.0, 1.4), 220.0, 1.2),
            (( 1.4, -0.8, 1.1), 160.0, 1.0))):
        ld = bpy.data.lights.new("bg%d" % k, type="AREA")
        ld.size = lsize
        ld.color = (0.55, 0.65, 1.0)
        ld.energy = lpow
        lo = bpy.data.objects.new("bg%d" % k, ld)
        SC.collection.objects.link(lo)
        lo.location = lpos
        bg_lights.append((lo, lpow, k))

# ---------------------------------------------------------------- 曝光 / 辉光
if a.exposure:
    SC.view_settings.exposure = float(a.exposure)
    print("EXPOSURE %+.2f EV" % a.exposure)

if a.led_boost != 1.0:
    _n = 0
    for _mat in bpy.data.materials:
        if not _mat.use_nodes:
            continue
        for _nd in _mat.node_tree.nodes:
            if _nd.type != "BSDF_PRINCIPLED":
                continue
            _st = _nd.inputs.get("Emission Strength")
            if _st is None or _st.default_value <= 0.0:
                continue
            _st.default_value *= a.led_boost
            _n += 1
    print("LED 自发光 x%.1f（%d 个材质）" % (a.led_boost, _n))

if a.bloom > 0:
    # Blender 5.x：合成器变成 node group，输出用 NodeGroupOutput
    nt = getattr(SC, "node_tree", None)
    try:
        if nt is None:
            nt = bpy.data.node_groups.new("comp", "CompositorNodeTree")
            SC.compositing_node_group = nt
        SC.use_nodes = True
    except Exception as e:
        print("合成器建树失败：%s" % e)
    if nt is not None:
        nt.nodes.clear()
        rl = nt.nodes.new("CompositorNodeRLayers")
        gl = nt.nodes.new("CompositorNodeGlare")
        ok_type = None
        for cand in ("Bloom", "BLOOM", "Fog Glow", "FOG_GLOW"):
            try:
                gl.inputs["Type"].default_value = cand
                ok_type = cand
                break
            except Exception:
                continue
        try:
            gl.inputs["Quality"].default_value = "High"
        except Exception:
            pass
        for nm, val in (("Threshold", 1.0), ("Strength", float(a.bloom)),
                        ("Size", 0.6), ("Saturation", 1.0)):
            try:
                gl.inputs[nm].default_value = val
            except Exception:
                pass
        try:
            nt.interface.new_socket("Image", in_out="OUTPUT",
                                    socket_type="NodeSocketColor")
        except Exception:
            pass
        comp = nt.nodes.new("NodeGroupOutput")
        nt.links.new(rl.outputs["Image"], gl.inputs["Image"])
        nt.links.new(gl.outputs["Image"], comp.inputs["Image"])
        print("辉光：%s，强度 %.2f" % (ok_type, a.bloom))

# ---------------------------------------------------------------- 赛场顶灯
# 建模脚本里的三盏灯（主光/补光/轮廓光）是**产品展示用**的，位置在板子旁边
# 0.3 m 处，而且 scene.py 建场景时把非装甲板的对象全删了，所以它们根本不在。
# 结果：板面全黑、白色数字被灯条的红光染成暗红 —— 和训练集里的现场照片差太远，
# 模型认不出来（实测 2 m 处 30 帧一个都检不出）。
# 这里补一盏**赛场的顶灯**：固定在世界坐标、离车几米远，像真的赛场那样照亮板面。
if a.venue > 0:
    import mathutils
    ld = bpy.data.lights.new("venue", type="AREA")
    ld.shape = "RECTANGLE"
    ld.size = max(2.0, a.dist * 1.5)
    ld.size_y = max(2.0, a.dist * 1.5)
    ld.energy = 900.0 * a.venue
    ld.color = (0.92, 0.95, 1.0)
    lo = bpy.data.objects.new("venue", ld)
    SC.collection.objects.link(lo)
    lo.location = (0.0, -a.dist + 1.2, 1.9)
    d = mathutils.Vector((0.0, 0.0, 0.06)) - lo.location
    lo.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()
    # 正面补一盏弱的，避免板子转到侧面时完全没光
    ld2 = bpy.data.lights.new("fill", type="AREA")
    ld2.size = max(1.5, a.dist)
    ld2.energy = 260.0 * a.venue
    ld2.color = (1.0, 0.95, 0.92)
    lo2 = bpy.data.objects.new("fill", ld2)
    SC.collection.objects.link(lo2)
    lo2.location = (0.0, -a.dist - 1.0, 0.9)
    d2 = mathutils.Vector((0.0, 0.0, 0.06)) - lo2.location
    lo2.rotation_euler = d2.to_track_quat("-Z", "Y").to_euler()
    print("赛场顶灯：%.0f W + 补光 %.0f W" % (ld.energy, ld2.energy))

# ---------------------------------------------------------------- 背景板
# 为什么要它：模型是在真实赛场画面上训练的。只在纯色暗场里渲装甲，
# 模型基本认不出（实测 det 1/118）；把装甲放进真实赛场画面之后就能检出。
def _make_backdrop():
    # ⚠ Blender 自带的 python 没有 cv2，读视频帧的事交给 sim.py 先做好，
    #   这里只负责把 PNG 读进来当材质。
    src = a.bg
    if not src:
        for cand in (os.path.join(OUT, "backdrop.png"),
                     os.path.join(ROOT, "pc", "out", "backdrop.png")):
            if os.path.exists(cand):
                src = cand
                break
    if not src or not os.path.exists(src):
        return False
    if src in bpy.data.images:
        bpy.data.images.remove(bpy.data.images[src])
    tex = bpy.data.images.load(src)
    tex.pack()
    w, h = tex.size[0], tex.size[1]
    if w == 0 or h == 0:
        return False
    mat = bpy.data.materials.new("bg_mat")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    tn = nt.nodes.new("ShaderNodeTexImage")
    tn.image = tex
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Strength"].default_value = float(a.bg_gain)
    ou = nt.nodes.new("ShaderNodeOutputMaterial")
    nt.links.new(tn.outputs["Color"], em.inputs["Color"])
    nt.links.new(em.outputs["Emission"], ou.inputs["Surface"])
    bpy.ops.mesh.primitive_plane_add(size=1.0)
    pl = bpy.context.active_object
    pl.name = "backdrop"
    # 相机在 -Y 看向 +Y，所以背景板放在车后面（+Y 方向），法线朝 -Y
    span_h = 2.0 * (a.dist + 3.0) * math.tan(math.radians(17.0))
    span_w = span_h * w / float(h)
    pl.scale = (span_w, span_h, 1.0)
    pl.location = (0.0, 3.2, 0.0)
    pl.rotation_euler = (math.pi / 2, 0.0, 0.0)
    pl.data.materials.append(mat)
    return True


if not a.no_bg and not a.transparent:
    try:
        if _make_backdrop():
            print("背景板已加载")
    except Exception as e:
        print("背景板失败：", e)

# ---------------------------------------------------------------- 灯条的"红芯过曝"
# 现在渲出来是纯 (255,0,0) 的细红条。真实照片里的灯条是**过曝**的：红通道先打满，
# 绿蓝也抬到 0.4 上下，看着是"红芯发白"。把强度调大没用（R 早被裁掉了，只会更纯的红），
# 得把发光色往白拉、再把强度压回 1，让 R 刚过 1、G/B 留在 0.4~0.5。
# 实测（2 m、赛道背景）：这一项让前装甲板置信度从 0.44 抬到 0.69。
if a.led_hot > 0.0:
    _n = 0
    for _mat in bpy.data.materials:
        if not _mat.use_nodes:
            continue
        for _nd in _mat.node_tree.nodes:
            if _nd.type != "BSDF_PRINCIPLED":
                continue
            _st = _nd.inputs.get("Emission Strength")
            _col = _nd.inputs.get("Emission Color") or _nd.inputs.get("Emission")
            if _st is None or _col is None or _st.default_value <= 0.0:
                continue
            _c = list(_col.default_value)[:3]
            _m = max(_c) or 1.0
            _base = [x / _m for x in _c]              # 最高通道归一化到 1
            _hot = [_base[k] * (1.0 - a.led_hot) + a.led_hot for k in range(3)]
            _peak = 1.15                              # R 刚过 1 → 正好裁成 255
            _col.default_value = (_hot[0] * _peak, _hot[1] * _peak,
                                  _hot[2] * _peak, 1.0)
            _st.default_value = 1.0
            _n += 1
    print("灯条红芯：%d 个发光材质，hot=%.2f" % (_n, a.led_hot))

# 环境光（赛场是暗的）
w = bpy.data.worlds.new("w")
w.use_nodes = True
w.node_tree.nodes["Background"].inputs[0].default_value = (0.012, 0.013, 0.017, 1)
SC.world = w

# ---------------------------------------------------------------- 真值：每块板的灯条四角
def strip_quad(plate):
    """取这块板上"灯条发光面"的所有顶点，投影到画面，取面积最大的四角。

    用发光面而不是外壳：视觉框架看到的就是这两条亮条，物点也该按它算。
    """
    verts = []
    for ob in plate.children_recursive:
        if ob.type != "MESH" or "发光面" not in ob.name:
            continue
        mw = ob.matrix_world
        for v in ob.data.vertices:
            verts.append(mw @ v.co)
    if not verts:
        return None, None
    uv = []
    for p in verts:
        co = world_to_camera_view(SC, cam, p)
        uv.append((co.x * W, (1.0 - co.y) * H))
    import numpy as np
    arr = np.array(uv, np.float32)
    hull = cv2_convex_hull(arr)
    quad = max_area_quad(hull)
    # 相机系坐标：世界系 → 相机局部系（相机有位置和旋转，不能再直接用世界坐标）
    inv = cam.matrix_world.inverted()
    cam_pts = []
    for p in verts:
        loc = inv @ p
        cam_pts.append((loc.x, loc.y, -loc.z))   # OpenCV 习惯：x 右、y 下、z 前
    return quad, cam_pts


def cv2_convex_hull(pts):
    """不引 cv2，自己写个单调链凸包"""
    import numpy as np
    p = np.array(sorted(map(tuple, pts.tolist())))
    if len(p) < 3:
        return p

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower, upper = [], []
    for pt in p:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], pt) <= 0:
            lower.pop()
        lower.append(tuple(pt))
    for pt in reversed(p):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], pt) <= 0:
            upper.pop()
        upper.append(tuple(pt))
    return np.array(lower[:-1] + upper[:-1], np.float32)


def max_area_quad(hull):
    """凸包上围成面积最大的四点（和 find_screen_quad 里同一套做法）"""
    import numpy as np
    n = len(hull)
    if n <= 4:
        return hull.reshape(-1, 2)

    def area4(idx):
        q = hull[list(idx)]
        s = 0.0
        for i in range(4):
            x1, y1 = q[i]
            x2, y2 = q[(i + 1) % 4]
            s += x1 * y2 - x2 * y1
        return abs(s) / 2.0

    sx = hull[:, 0] + hull[:, 1]
    dx = hull[:, 0] - hull[:, 1]
    best = [int(np.argmin(sx)), int(np.argmax(dx)), int(np.argmax(sx)), int(np.argmin(dx))]
    ba = area4(best)
    for _ in range(80):
        improved = False
        for k in range(4):
            for d in (-3, -2, -1, 1, 2, 3):
                cand = list(best)
                cand[k] = (cand[k] + d) % n
                if len(set(cand)) < 4:
                    continue
                a2 = area4(cand)
                if a2 > ba + 1e-6:
                    best, ba, improved = cand, a2, True
        if not improved:
            break
    return hull[best]


def order_quad(q):
    """左上 → 左下 → 右下 → 右上"""
    import numpy as np
    q = np.asarray(q, np.float32).reshape(4, 2)
    c = q.mean(axis=0)
    ang = np.arctan2(q[:, 1] - c[1], q[:, 0] - c[0])
    q = q[np.argsort(ang)]
    return np.array([q[0], q[3], q[2], q[1]], np.float32)


# ---------------------------------------------------------------- 姿态动画（关键帧）
# 运动模糊必须靠场景动画，所以先把每一帧的姿态写成关键帧，
# 再 frame_set 逐帧渲染 —— 否则 EEVEE 不知道上一帧在哪，模糊出不来。
#
# 关键帧必须 LINEAR。Blender 默认是 BEZIER + AUTO_CLAMPED：整数帧上的角度是对的
# （实测每帧精确 6.000°），但**帧内速度**会来回摆——同一个帧周期里每 1/4 帧的角度
# 增量在 0.020~0.070 rad 之间跳（快慢差 3 倍多），运动模糊跟着一长一短；
# 而且首尾关键帧是被压平的，每一批的开头和结尾各"缓"一下。
try:
    bpy.context.preferences.edit.keyframe_new_interpolation_type = "LINEAR"
except Exception:
    pass

dt = 1.0 / a.fps
SC.frame_start = 0
SC.frame_end = max(0, a.frames - 1)

# ---------------------------------------------------------------- 平动的轨迹
# 平动要在**画面能看见的范围**里前后左右依次走。
# 以前写的是 speed * (t - frames*dt/2)：2000 帧一批等于 ±speed×33 米，
# 实测 speed=180、t=2 s 时车心已经跑到 x=-5640 m，整批渲出来全是空图。
# 现在改成沿一个**矩形回路**匀速走（左右一条边，前后一条边，闭环）：
#   · 横向幅值按内参算，保证走到最边上时整块板还在画面里
#   · 纵深范围同理，按"最近那一档"算幅值
# 相机在 (0, -dist, 0) 朝 +Y 看；深度 d = 相机到车的距离（沿视线）。
# 在深度 d 处，画面能容下的横向半宽 = d * (W/2) / fx。
HALF_W_AT_NEAR = 0.70          # 横向幅值取最近处可见半宽的 70%
D_NEAR = 0.65 * a.dist        # 最近距离
D_FAR = 1.45 * a.dist         # 最远距离
AX = HALF_W_AT_NEAR * D_NEAR * (W / 2.0) / FX      # 横向半幅（米）
DZ = D_FAR - D_NEAR                                 # 纵深跨度（米）
PERIM = 2.0 * (2.0 * AX + DZ)                      # 回路总长（米）


def path_at(s):
    """沿矩形回路走 s 米后的位置：返回 (横向偏移 x, 深度 d)。

    顺序：近边向右 → 右边往后 → 远边向左 → 左边往前 → 回到近边向右。
    """
    s = s % PERIM
    w_run = 2.0 * AX          # 一条横边长
    d_run = DZ               # 一条纵边长
    if s < w_run:                       # 近边：向右
        return (-AX + s, D_NEAR)
    s -= w_run
    if s < d_run:                       # 右边：往后
        return (AX, D_NEAR + s)
    s -= d_run
    if s < w_run:                       # 远边：向左
        return (AX - s, D_FAR)
    s -= w_run
    return (-AX, D_FAR - s)              # 左边：往前


for i in (range(a.frames) if not a.live else ()):
    t = a.t0 + i * dt
    do_spin = a.motion in ("spin", "spin+translate")
    do_move = a.motion in ("translate", "spin+translate")
    if do_spin:
        car.rotation_euler = (0.0, 0.0, math.radians(a.speed * t))
    else:
        car.rotation_euler = (0.0, 0.0, 0.0)
    if do_move:
        x_off, d = path_at(a.trans_speed * t if a.motion == "spin+translate"
                           else a.speed * t)
    else:
        x_off, d = 0.0, a.dist
    # 车心的世界位置 = 目标板心位置 - 旋转后的模型中心偏移；板心落在 (x_off, -dist+d, 0)
    coff = car.rotation_euler.to_matrix() @ car_center_local
    car.location = (x_off - coff.x, (d - a.dist) - coff.y, -coff.z)
    car.keyframe_insert("rotation_euler", frame=i)
    car.keyframe_insert("location", frame=i)

if a.motion in ("translate", "spin+translate"):
    print("平动回路：横向 ±%.2f m，深度 %.2f~%.2f m，周长 %.2f m"
          % (AX, D_NEAR, D_FAR, PERIM))

# 背景灯的明暗周期也写成关键帧
if bg_lights:
    per = 1.0 / a.light_hz
    for lo, base, k in bg_lights:
        for i in (range(a.frames) if not a.live else ()):
            t = i * dt
            phase = math.sin(2 * math.pi * t / per + k * 1.7)
            lo.data.energy = max(0.0, base * (1.0 + a.light_amp * phase))
            lo.data.keyframe_insert("energy", frame=i)

# ---------------------------------------------------------------- 渲染循环
def write_json_atomic(path, obj):
    """先写 .tmp 再 os.replace，sim.py 不会读到写了一半的 gt。"""
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False)
        f.flush()
        try:
            os.fsync(f.fileno())
        except OSError:
            pass
    os.replace(tmp, path)


gt = []
live_frames = (a.frames if a.frames > 0 else None) if a.live else None
i = 0
while True:
    if a.live:
        if live_frames is not None and i >= live_frames:
            break
    elif i >= a.frames:
        break
    t = a.t0 + i * dt
    if a.live:
        # 实时模式：每帧直接按 t 算姿态和灯光，不插关键帧、不保留历史 gt 列表
        if a.motion in ("spin", "spin+translate"):
            car.rotation_euler = (0.0, 0.0, math.radians(a.speed * t))
        else:
            car.rotation_euler = (0.0, 0.0, 0.0)
        if a.motion in ("translate", "spin+translate"):
            x_off, d = path_at(a.trans_speed * t if a.motion == "spin+translate"
                               else a.speed * t)
        else:
            x_off, d = 0.0, a.dist
        coff = car.rotation_euler.to_matrix() @ car_center_local
        car.location = (x_off - coff.x, (d - a.dist) - coff.y, -coff.z)
        if bg_lights:
            per = 1.0 / a.light_hz
            tt = i * dt
            for lo, base, k in bg_lights:
                phase = math.sin(2 * math.pi * tt / per + k * 1.7)
                lo.data.energy = max(0.0, base * (1.0 + a.light_amp * phase))
    SC.frame_set(i)
    bpy.context.view_layer.update()

    plates_gt = []
    for p in plates:
        quad, cam_pts = strip_quad(p)
        if quad is None or len(quad) < 4:
            continue
        q = order_quad(quad)
        import numpy as np
        cp = np.array(cam_pts)
        # "看不看得见"按**灯条在画面里还剩多少像素**判，不是按角度拍脑袋：
        #   · 板面法线要大致朝向相机（dot > 0.05，否则灯条在背面）
        #   · 投影出来的四边形，短边至少还剩 a.min_visible_px 像素
        #     （小于这个宽度的亮条，任何检测器都找不出来，画框只会自欺欺人）
        n_world = (p.matrix_world.to_3x3() @ Vector((0, 0, 1))).normalized()
        c_world = p.matrix_world @ Vector((0, 0, 0))
        facing = n_world.dot((cam.location - c_world).normalized()) > 0.05
        qn = order_quad(quad).reshape(4, 2)
        side_a = float(np.linalg.norm(qn[1] - qn[0]))
        side_b = float(np.linalg.norm(qn[2] - qn[1]))
        short_px = min(side_a, side_b)
        visible = bool(facing and short_px >= a.min_visible_px)
        plates_gt.append({
            "name": p.name,
            "visible": visible,
            "short_px": round(short_px, 2),
            "corners_px": [[round(float(x), 2), round(float(y), 2)] for x, y in q],
            "center_cam": [round(float(v), 5) for v in cp.mean(axis=0)],
        })

    entry = {"frame": i, "t": round(t, 4),
             "yaw_deg": round(math.degrees(car.rotation_euler.z), 2),
             "plates": plates_gt}
    if not a.live:
        gt.append(entry)

    SC.render.filepath = os.path.join(OUT, "frames", "frame_%06d.png" % i)
    bpy.ops.render.render(write_still=True)

    frame_doc = {"width": W, "height": H, "fx": FX, "fy": FY,
                 "cx": CX, "cy": CY, "fps": a.fps, "frame": entry}
    gt_path = os.path.join(OUT, "gt", "frame_%06d.json" % i)
    if a.live:
        write_json_atomic(gt_path, frame_doc)
    else:
        # 逐帧写一个小真值文件，这样 sim.py 可以"边渲边读边显示"
        with open(gt_path, "w", encoding="utf-8") as f:
            json.dump(frame_doc, f, ensure_ascii=False)
    i += 1

if not a.live:
    with open(os.path.join(OUT, "ground_truth.json"), "w", encoding="utf-8") as f:
        json.dump({"width": W, "height": H, "fx": FX, "fy": FY,
                   "cx": CX, "cy": CY, "fps": a.fps, "motion": a.motion,
                   "speed": a.speed, "t0": a.t0, "frames": gt}, f, ensure_ascii=False, indent=1)

if a.save_cache and not CACHED:
    car.rotation_euler = (0.0, 0.0, 0.0)
    car.location = (0.0, 0.0, 0.0)
    bpy.context.view_layer.update()
    bpy.ops.wm.save_as_mainfile(filepath=BLEND_CACHE)
    print("CACHED %s" % BLEND_CACHE)

if a.live:
    print("SIMDONE %d 帧 %s %.1f → %s（实时）" % (i, a.motion, a.speed, OUT))
else:
    print("SIMDONE %d 帧 %s %.1f → %s" % (a.frames, a.motion, a.speed, OUT))
