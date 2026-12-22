"""selftest_pattern_mode.py —— 纸样识别模式的自检（不需要相机、不需要打印机）。

做法：把 132×54 mm 纸样按**已知距离**投影成一张合成「照片」，再走 pc\vision\06_pnp.py 的
纸样识别 + PnP，看解出的距离是否等于设定距离。这样在没有实物纸样的时候也能验证代码。

用法： python pc/vision/tools/selftest_pattern_mode.py
"""
import os, sys
import numpy as np, cv2
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))    # 仓库根
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "pc", "camera"))
import camera_capture as cc
import importlib.util
spec = importlib.util.spec_from_file_location("pnp", os.path.join(ROOT, "pc", "vision", "06_pnp.py"))
pnp = importlib.util.module_from_spec(spec); sys.modules["pnp"] = pnp
spec.loader.exec_module(pnp)

K, D, W, H = pnp.load_calib()
BAR_W, BAR_H, SPAN = 0.022, 0.054, 0.132   # 米

def render(dist, beta=0.0, gamma_off=0.0, pitch=0.0, noise=True):
    img = np.full((H, W, 3), 245, np.uint8)
    R, t = pnp._pose(dist, beta, gamma_off, pitch)
    objs = []
    for sign in (-1, 1):
        xo = sign * SPAN / 2.0
        xi = xo - sign * BAR_W
        xs = sorted([xo, xi])
        objs.append(np.array([[xs[0], -BAR_H/2, 0], [xs[0], BAR_H/2, 0],
                              [xs[1], BAR_H/2, 0], [xs[1], -BAR_H/2, 0]], np.float64))
    for o in objs:
        p, _ = cv2.projectPoints(o, R, t, K, D)
        cv2.fillConvexPoly(img, p.reshape(4, 2).astype(np.int32), (20, 20, 20))
    if noise:
        img = np.clip(img.astype(np.int16) + np.random.randint(-6, 7, img.shape), 0, 255).astype(np.uint8)
    return img

print("距离   设定方位  识别到的像素宽   解出距离   误差")
ok = 0; n = 0
for dist in (1.0, 2.0, 3.0, 4.0, 5.0):
    for beta in (0.0, 15.0, -15.0):
        img = render(dist, beta=beta, gamma_off=15.0)
        got = pnp.find_pattern_quad(img)
        n += 1
        if got is None:
            print("  %.1f m  方位%+5.1f   未识别" % (dist, beta))
            continue
        quad, wpx, hpx = got
        r = pnp.solve_pnp(quad, False, K, D)
        if not r["ok"]:
            print("  %.1f m  方位%+5.1f   PnP 失败" % (dist, beta))
            continue
        err = (r["distance"] - dist) / dist * 100
        if abs(err) < 2.0: ok += 1
        print("  %.1f m  方位%+5.1f  %6.0f px     %.3f m   %+.2f%%"
              % (dist, beta, wpx, r["distance"], err))
print("\n通过 %d/%d（误差<2%%）" % (ok, n))
