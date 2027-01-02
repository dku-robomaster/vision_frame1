# -*- coding: utf-8 -*-
"""viewer.py 矢量叠加的离线单测（不需要 Jetson / GUI / UDP 5600）。

运行（仓库根目录）：
    python -m unittest pc.monitor.test_viewer_overlay -v
或：
    python pc\\monitor\\test_viewer_overlay.py
"""
import copy
import os
import socket
import sys
import tempfile
import threading
import time
import unittest

import cv2
import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(REPO, "pc", "protocol"))
sys.path.insert(0, HERE)
import proto  # noqa: E402
import viewer  # noqa: E402


def make_base(w=720, h=540, color=(40, 40, 40)):
    """带轻微噪声的深色底图，避免纯色 JPEG 出现太多块效应。"""
    rng = np.random.default_rng(7)
    img = np.full((h, w, 3), color, np.uint8)
    noise = rng.integers(-4, 5, size=(h, w, 1), dtype=np.int16)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    return img


def encode_jpeg_frame(img, ts_ms, seq=1, quality=60, prot=None):
    prot = prot or proto.load_protocol()
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    assert ok
    jpeg = buf.tobytes()
    return proto.encode_image_frame(jpeg, img.shape[1], img.shape[0], seq=seq, ts_ms=ts_ms, protocol=prot)


def make_state(**kw):
    st = {
        "seq": 7, "ts_ms": 10000, "mode": 2, "valid": 1, "fire_ready": 1,
        "yaw_deg": 12.5, "pitch_deg": -3.25, "distance": 3.75, "flight_ms": 35.5,
        "omega_deg_s": 1.5, "yaw_rate_deg_s": 0.0, "pitch_rate_deg_s": 0.0,
        "aim_px_x": 500.0, "aim_px_y": 400.0,
        "drop_px_x": 404.0, "drop_px_y": 600.0,
        "target_px_x": 900.0, "target_px_y": 400.0,
        "drop_m": 0.17,
        "img_w": 1440, "img_h": 1080,
        "marks_valid": 0x0F,
        "dets": [{
            "x1": 200.0, "y1": 200.0, "x2": 200.0, "y2": 300.0,
            "x3": 300.0, "y3": 300.0, "x4": 300.0, "y4": 200.0,
            "conf": 0.87, "class_id": 6,     # BS
        }],
    }
    st.update(kw)
    return st


def encode_debug(st, prot=None):
    """把带 dets 的 state 字典编码成 wire frame（dets 走变长区，不进固定区字段表）。"""
    vals = {k: v for k, v in st.items() if k not in ("dets", "n_dets")}
    return proto.encode_debug_frame(vals, st.get("dets") or [], prot or proto.load_protocol())


def count_near(img, bgr, tol=70):
    diff = np.abs(img.astype(np.int16) - np.array(bgr, np.int16)[None, None, :])
    return int(np.all(diff <= tol, axis=2).sum())


def has_near(img, x, y, bgr, tol=90, radius=3):
    h, w = img.shape[:2]
    x0, x1 = max(0, int(x) - radius), min(w, int(x) + radius + 1)
    y0, y1 = max(0, int(y) - radius), min(h, int(y) + radius + 1)
    patch = img[y0:y1, x0:x1]
    diff = np.abs(patch.astype(np.int16) - np.array(bgr, np.int16)[None, None, :])
    return bool(np.all(diff <= tol, axis=2).any())


def legacy_protocol():
    """模拟 VER 4 旧协议（debug_frame 固定区 75 字节，没有 VER 5 的尾巴字段）。"""
    with open(proto.default_protocol_path(), encoding="utf-8") as fh:
        doc = yaml.safe_load(fh)
    for fr in doc["frames"]:
        if fr["name"] == "debug_frame":
            fr["ver"] = 4
            fr["fields"] = [f for f in fr["fields"] if f["name"] not in proto.DEBUG_V5_TAIL_FIELDS]
    return proto.Protocol(doc, "legacy-v4")


class ViewerOverlayTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.prot = proto.load_protocol()

    def setUp(self):
        # 单测不弹真实窗口：imshow/namedWindow/resizeWindow 全部录下来供断言。
        self.win_calls = []
        self._orig_cv2 = (viewer.cv2.namedWindow, viewer.cv2.resizeWindow, viewer.cv2.imshow)
        viewer.cv2.namedWindow = lambda name, *args: self.win_calls.append(
            ("namedWindow", name) + tuple(args))
        viewer.cv2.resizeWindow = lambda name, w, h: self.win_calls.append(
            ("resizeWindow", name, w, h))
        viewer.cv2.imshow = lambda name, img: self.win_calls.append(
            ("imshow", name, tuple(img.shape)))

    def tearDown(self):
        (viewer.cv2.namedWindow, viewer.cv2.resizeWindow, viewer.cv2.imshow) = self._orig_cv2

    def _calls(self, kind):
        return [c for c in self.win_calls if c[0] == kind]

    # ---------- 协议 ----------
    def test_protocol_v5_layout_and_roundtrip(self):
        s = self.prot.schema("debug_frame")
        self.assertEqual(s.ver, 5)
        self.assertEqual(s.size, 84)
        self.assertEqual([f.name for f in s.fields[-4:]], ["img_w", "img_h", "marks_valid", "drop_m"])
        self.assertEqual([f.offset for f in s.fields[-4:]], [75, 77, 79, 80])
        # 旧字段偏移不能动（C 板/旧复盘用到的固定区）
        self.assertEqual(s.field("fire_ready").offset, 74)
        self.assertEqual(s.field("seq").offset, 0)

        dets = make_state()["dets"]
        raw = encode_debug(make_state(), self.prot)
        vals, got, end = proto.decode_debug_frame(raw, 0, self.prot)
        self.assertEqual(end, len(raw))
        self.assertEqual(vals["img_w"], 1440)
        self.assertEqual(vals["img_h"], 1080)
        self.assertEqual(vals["marks_valid"], 0x0F)
        self.assertAlmostEqual(vals["drop_m"], 0.17, places=5)
        self.assertEqual(len(got), 1)
        self.assertEqual(got[0]["class_id"], 6)
        self.assertAlmostEqual(got[0]["x3"], 300.0)

    def test_fast_crc_matches_bitwise_and_installed(self):
        # viewer 进程内把逐位 CRC 换成查表版以降低每包 feed 耗时；结果必须逐位一致。
        self.assertTrue(viewer.FAST_CRC)
        self.assertIs(proto.crc16_ccitt_false, viewer.crc16_ccitt_false_fast)
        self.assertEqual(viewer.crc16_ccitt_false_fast(b"123456789"), 0x29B1)
        self.assertEqual(viewer.crc16_ccitt_false_fast(b"123456789"), viewer._ORIG_CRC16(b"123456789"))
        rng = np.random.default_rng(20270102)
        for n in (0, 1, 2, 17, 255, 4096, 22000):
            raw = rng.integers(0, 256, size=n, dtype=np.uint8).tobytes()
            self.assertEqual(viewer.crc16_ccitt_false_fast(raw), viewer._ORIG_CRC16(raw), n)
        # 真实 debug_image 帧（>20KB）经查表路径也通过 CRC 并解出
        base = make_base(640, 480)
        raw = encode_jpeg_frame(base, ts_ms=1000, seq=9, quality=65, prot=self.prot)
        self.assertGreater(len(raw), 2000)
        v = self._viewer()
        v.feed(raw)
        self.assertEqual(v.n_img, 1)
        self.assertEqual(v.n_raw, 1)

    def test_legacy_v4_wire_still_decodes(self):
        old = legacy_protocol()
        self.assertEqual(old.schema("debug_frame").size, 75)
        st = make_state()
        for k in proto.DEBUG_V5_TAIL_FIELDS:
            st.pop(k, None)
        raw = encode_debug(st, old)
        self.assertEqual(raw[2], 4)                       # 帧头 VER=4
        self.assertEqual(len(raw), 5 + 75 + 40 + 2)
        vals, dets, end = proto.decode_debug_frame(raw, 0, self.prot)   # 用新 schema 解旧帧
        self.assertEqual(end, len(raw))
        self.assertEqual(len(dets), 1)
        self.assertAlmostEqual(dets[0]["x4"], 300.0)
        self.assertNotIn("img_w", vals)
        old_payload = proto.Payload(self.prot.schema("debug_frame"), raw[5:-2])
        old_payload.wire_ver = 4
        self.assertEqual(proto.debug_fixed_size(self.prot, old_payload), 75)

    # ---------- 渲染 ----------
    def test_render_vector_positions_colors_and_clear_scaling(self):
        img = make_base(720, 540)
        st = make_state()
        out = viewer.render_overlay(img, st)
        # 框 (200..300,200..300) 在 1440 原图 → 720 底图 (100..150,100..150)
        self.assertTrue(has_near(out, 125, 100, viewer.COL_BOX))       # 上边
        self.assertTrue(has_near(out, 100, 125, viewer.COL_BOX))       # 左边
        self.assertTrue(has_near(out, 150, 125, viewer.COL_BOX))       # 右边
        self.assertTrue(has_near(out, 100, 100, viewer.COL_CORNER))    # 四角红点
        self.assertTrue(has_near(out, 150, 150, viewer.COL_CORNER))
        # 绿环 / 红十字 / 预测点：原图 (500,400)/(404,600)/(900,400) → 底图 (250,200)/(202,300)/(450,200)
        self.assertTrue(has_near(out, 250, 200 - 12, viewer.COL_HIT))  # 环顶
        self.assertTrue(has_near(out, 250 - 12, 200, viewer.COL_HIT))  # 环左
        self.assertTrue(has_near(out, 202 - 8, 300, viewer.COL_DROP))  # 红十字横臂
        self.assertTrue(has_near(out, 202, 300 - 8, viewer.COL_DROP))  # 红十字竖臂
        self.assertTrue(has_near(out, 450, 200, viewer.COL_TARGET))    # 青菱形中心
        # 底图别的区域不动
        self.assertTrue(np.array_equal(out[400:500, 500:650], img[400:500, 500:650]))
        # 矢量线中心是饱和纯色（不是被缩放/JPEG 糊开的灰边）
        self.assertTrue(np.array_equal(out[100, 125], np.array(viewer.COL_BOX, np.uint8)) or
                        np.abs(out[100, 125].astype(int) - np.array(viewer.COL_BOX)).max() <= 5)
        # 纯色像素数量：清晰矢量叠加应该产生足够多的饱和色像素
        self.assertGreater(count_near(out, viewer.COL_BOX, 25), 150)
        self.assertGreater(count_near(out, viewer.COL_HIT, 25), 50)

    def test_render_scale_uses_source_size_not_image_size(self):
        # 原始画面 640x480，底图 320x240（既非 1440 也非 720 宽）→ 比例必须是 0.5
        img = make_base(320, 240)
        st = make_state(img_w=640, img_h=480, marks_valid=0, dets=[{
            "x1": 100.0, "y1": 100.0, "x2": 100.0, "y2": 200.0,
            "x3": 200.0, "y3": 200.0, "x4": 200.0, "y4": 100.0, "conf": 0.5, "class_id": 7,
        }])
        out = viewer.render_overlay(img, st)
        self.assertTrue(has_near(out, 75, 50, viewer.COL_BOX))    # (150,100)*0.5 = (75,50)
        self.assertTrue(has_near(out, 50, 75, viewer.COL_BOX))    # (100,150)*0.5 = (50,75)
        self.assertFalse(has_near(out, 150, 100, viewer.COL_BOX))

    def test_marks_bits_are_honoured(self):
        img = make_base(720, 540)
        # 只给绿环保留有效位：落点字段即使非零也不能画红十字
        st = make_state(marks_valid=viewer.MARK_AIM)
        out = viewer.render_overlay(img, st)
        self.assertTrue(has_near(out, 250, 200 - 12, viewer.COL_HIT))
        self.assertFalse(has_near(out, 190, 300, viewer.COL_DROP, tol=60, radius=4))
        # valid=0 / mode=0 时三个几何标记全部不画（旧帧的推断路径也要遵守）
        for extra in ({"valid": 0}, {"mode": 0}):
            st2 = make_state(**extra)
            out2 = viewer.render_overlay(img, st2)
            self.assertFalse(has_near(out2, 250, 200 - 12, viewer.COL_HIT, tol=60, radius=4), extra)
            self.assertFalse(has_near(out2, 202, 300, viewer.COL_DROP, tol=60, radius=4), extra)
        # 旧帧没有 marks_valid：valid=1 且坐标非零时推断为有效
        legacy = make_state()
        legacy.pop("marks_valid")
        legacy.pop("img_w")
        legacy.pop("img_h")
        legacy.pop("drop_m")
        out3 = viewer.render_overlay(img, legacy)
        self.assertTrue(has_near(out3, 250, 200 - 12, viewer.COL_HIT))
        self.assertTrue(has_near(out3, 202 - 8, 300, viewer.COL_DROP))
        # 旧帧 valid=0：即使残留非零坐标也不能画
        legacy["valid"] = 0
        out4 = viewer.render_overlay(img, legacy)
        self.assertFalse(has_near(out4, 250, 200 - 12, viewer.COL_HIT, tol=60, radius=4))

    def test_status_panel_and_paused(self):
        img = make_base(720, 540)
        lines = [("yaw +12.34  pitch -3.21  d 3.75m  fly 35.5ms  om +1.5", viewer.COL_TEXT),
                 ("valid 1  ready 1  mode 2  det 1  seq 7  sync -20ms", viewer.COL_TEXT),
                 ("720x540 <- 1440x1080  img 9.9fps  num 24.8fps  base clean", viewer.COL_TEXT)]
        out = viewer.render_overlay(img, make_state(), status_lines=lines, paused=True)
        self.assertGreater(count_near(out, viewer.COL_TEXT, tol=70), 100)
        self.assertTrue(has_near(out, 690, 20, (0, 200, 255), tol=70, radius=30))    # PAUSED 在右上角
        # 状态面板区域被深色底覆盖（左上角原底图是 (44,44,44)，面板内底色更暗）
        geom = viewer._panel_geom(720, 540, lines)
        px, py = geom[2] - 4, geom[1] + 4
        self.assertLess(int(out[py, px].sum()), 90, (px, py, out[py, px]))
        # 面板在上层，但检测标签会避让面板：BS 标签挪到框下方而不是被面板盖住
        self.assertGreater(count_near(out[150:190, 94:175], viewer.COL_BOX, tol=80), 20)

    def test_render_none_state_only_panel(self):
        img = make_base(720, 540)
        out = viewer.render_overlay(img, None, status_lines=[("NO SYNC", viewer.COL_WARN)])
        self.assertGreater(count_near(out, viewer.COL_WARN, tol=70), 20)
        self.assertTrue(np.array_equal(out[300:, :], img[300:, :]))

    # ---------- Viewer 收包 / 配对 ----------
    def _viewer(self, **kw):
        v = viewer.Viewer(self.prot, **kw)
        v.gui_ok = False
        return v

    def test_feed_sync_nearest_and_stale_no_geometry(self):
        base = make_base(720, 540)
        v = self._viewer(max_sync_ms=150)
        st_a = make_state(ts_ms=10000, dets=[{"x1": 200.0, "y1": 200.0, "x2": 200.0, "y2": 300.0,
                                              "x3": 300.0, "y3": 300.0, "x4": 300.0, "y4": 200.0,
                                              "conf": 0.87, "class_id": 6}], marks_valid=0x0F)
        st_b = make_state(ts_ms=10400, dets=[{"x1": 800.0, "y1": 600.0, "x2": 800.0, "y2": 700.0,
                                              "x3": 900.0, "y3": 700.0, "x4": 900.0, "y4": 600.0,
                                              "conf": 0.75, "class_id": 13}], marks_valid=0x0F)
        v.feed(encode_debug(st_a, self.prot))
        self.assertEqual(v.n_data, 1)
        self.assertEqual(v.n_img, 0)
        self.assertIsNone(v.last_rendered)      # feed 不再逐包渲染
        v.feed(encode_jpeg_frame(base, ts_ms=10040, seq=1, quality=70, prot=self.prot))
        self.assertEqual(v.n_img, 1)
        self.assertIsNotNone(v.pending_img)      # 新图缓存待显示（不在此处 imshow）
        v.draw()
        self.assertEqual(v.last_sync_dt, -40)
        self.assertTrue(has_near(v.last_rendered, 125, 100, viewer.COL_BOX))     # 用 st_a 的框
        # 新数值帧到达后再来的图像帧按最近 ts 选 st_b，而不是永远用最新状态
        v.feed(encode_debug(st_b, self.prot))
        v.feed(encode_jpeg_frame(base, ts_ms=10380, seq=2, quality=70, prot=self.prot))
        v.draw()
        self.assertEqual(v.last_sync_dt, 20)
        self.assertTrue(has_near(v.last_rendered, 425, 300, viewer.COL_BOX))     # st_b 的框 (800..900,600..700)*.5
        self.assertFalse(has_near(v.last_rendered, 125, 100, viewer.COL_BOX, tol=40, radius=3))
        # 超出容差：不把旧数值画到新图上
        v.feed(encode_jpeg_frame(base, ts_ms=10700, seq=3, quality=70, prot=self.prot))
        v.draw()
        self.assertIsNone(v.state_for_image(10700)[0])
        out = v.last_rendered
        # 面板会占据左上角，看其余区域的框位置没有黄色
        self.assertFalse(has_near(out, 425, 300, viewer.COL_BOX, tol=40, radius=4))
        self.assertFalse(has_near(out, 125, 100, viewer.COL_BOX, tol=40, radius=4))
        # 图像帧先到、数值帧后到：下一次 draw（由数值帧触发）应能配上并重绘
        v.feed(encode_jpeg_frame(base, ts_ms=20000, seq=4, quality=70, prot=self.prot))
        v.draw()
        self.assertFalse(has_near(v.last_rendered, 425, 300, viewer.COL_BOX, tol=40, radius=4))
        st_c = copy.deepcopy(st_b)
        st_c["ts_ms"] = 20010
        v.feed(encode_debug(st_c, self.prot))
        v.draw()
        self.assertEqual(v.last_sync_dt, 10)
        self.assertTrue(has_near(v.last_rendered, 425, 300, viewer.COL_BOX, tol=70, radius=4))

    def test_feed_accepts_legacy_v4_wire_via_new_viewer(self):
        old = legacy_protocol()
        base = make_base(720, 540)
        st = make_state(ts_ms=30000)
        for k in proto.DEBUG_V5_TAIL_FIELDS:
            st.pop(k, None)
        raw = encode_debug(st, old)
        v = self._viewer()
        v.feed(raw)
        self.assertEqual(v.n_data, 1)
        self.assertEqual(v.status["n_dets"], 1)
        self.assertAlmostEqual(v.status["dets"][0]["x1"], 200.0)
        v.feed(encode_jpeg_frame(base, ts_ms=30000, seq=1, quality=70, prot=self.prot))
        v.draw()
        self.assertEqual(v.last_sync_dt, 0)
        # 旧帧没有 img_w/h：720×540 4:3 推断为 1440×1080，比例 0.5 仍正确
        self.assertTrue(has_near(v.last_rendered, 125, 100, viewer.COL_BOX, tol=70, radius=4))
        self.assertTrue(has_near(v.last_rendered, 250, 200 - 12, viewer.COL_HIT, tol=70, radius=4))
        self.assertTrue(has_near(v.last_rendered, 202 - 8, 300, viewer.COL_DROP, tol=70, radius=4))
        self.assertTrue(has_near(v.last_rendered, 450, 200, viewer.COL_TARGET, tol=70, radius=4))

    def test_record_contains_vector_overlay_even_on_clean_base(self):
        base = make_base(720, 540)          # 纯暗底图（相当于 clean_base 无旧叠加）
        st = make_state(ts_ms=50000)
        with tempfile.TemporaryDirectory() as td:
            vid = os.path.join(td, "out.avi")   # MJPG，避免依赖本机 mp4 编码器
            v = self._viewer(record_path=vid, record_fps=10.0)
            v.feed(encode_debug(st, self.prot))
            for i, ts in enumerate((50000, 50100, 50200)):
                st_i = dict(st, ts_ms=ts)
                v.feed(encode_debug(st_i, self.prot))
                v.feed(encode_jpeg_frame(base, ts_ms=ts, seq=i + 1, quality=70, prot=self.prot))
            v.close()
            self.assertTrue(os.path.exists(vid) and os.path.getsize(vid) > 1000)
            cap = cv2.VideoCapture(vid)
            ok, frame = cap.read()
            cap.release()
            self.assertTrue(ok)
            self.assertEqual(frame.shape[:2], (540, 720))
            # 底图暗、没有叠加；录像帧里必须有清晰的黄框/绿环（说明录的是重绘后的画面）
            self.assertGreater(count_near(frame, viewer.COL_BOX, 60), 60)
            self.assertGreater(count_near(frame, viewer.COL_HIT, 60), 15)
            self.assertGreater(count_near(frame, viewer.COL_TEXT, 70), 80)
            self.assertFalse(v.recorder.failed)

    def test_run_udp_end_to_end_on_free_local_port(self):
        # 用临时空闲端口（不碰舰长正在用的 5600）；Viewer.gui_ok=False 不弹窗口
        base = make_base(720, 540)
        st = make_state(ts_ms=70000)
        probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
        probe.close()
        v = self._viewer()
        err = []

        def server():
            try:
                viewer.run_udp(v, port, bind="127.0.0.1", seconds=0.7)
            except Exception as e:      # pragma: no cover
                err.append(e)

        th = threading.Thread(target=server, daemon=True)
        th.start()
        time.sleep(0.12)
        tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        tx.sendto(encode_debug(st, self.prot), ("127.0.0.1", port))
        tx.sendto(encode_jpeg_frame(base, ts_ms=70000, seq=1, quality=70, prot=self.prot),
                  ("127.0.0.1", port))
        time.sleep(0.15)
        tx.sendto(encode_jpeg_frame(base, ts_ms=70100, seq=2, quality=70, prot=self.prot),
                  ("127.0.0.1", port))
        tx.close()
        th.join(timeout=3.0)
        self.assertFalse(th.is_alive())
        self.assertFalse(err, err)
        self.assertGreaterEqual(v.n_img, 2)
        self.assertGreaterEqual(v.n_data, 1)
        self.assertTrue(has_near(v.last_rendered, 125, 100, viewer.COL_BOX, tol=70, radius=4))

    # ---------- 固定窗口尺寸（不随帧尺寸忽大忽小） ----------
    def test_waiting_canvas_is_640x480(self):
        v = viewer.Viewer(self.prot, win="RM test waiting canvas")
        canvas = v._waiting_canvas()
        self.assertEqual(canvas.shape, (480, 640, 3))
        self.assertGreater(count_near(canvas, viewer.COL_HIT, tol=90), 80)
        self.assertGreater(count_near(canvas, viewer.COL_WARN, tol=90), 30)

    def test_window_fixed_across_frame_sizes(self):
        name = "RM test fixed window"
        v = viewer.Viewer(self.prot, win=name)
        # 等待画面：首次显示才建窗，WINDOW_NORMAL + 一次 resizeWindow 固定 640×480
        v.draw(now=0.0)
        self.assertEqual(self._calls("namedWindow"),
                         [("namedWindow", name, viewer.cv2.WINDOW_NORMAL)])
        self.assertEqual(self._calls("resizeWindow"), [("resizeWindow", name, 640, 480)])
        self.assertEqual([c[2] for c in self._calls("imshow")], [(480, 640, 3)])

        # 640×480 流帧
        base = make_base(640, 480)
        v.feed(encode_jpeg_frame(base, ts_ms=1000, seq=1, quality=65, prot=self.prot))
        v.draw(now=0.04)
        # 512×384 回退帧：数值坐标按 640×480 原图给出，叠加仍按比例画在 512×384 画布上
        small = make_base(512, 384)
        st = make_state(ts_ms=1200, img_w=640, img_h=480, marks_valid=0, dets=[{
            "x1": 400.0, "y1": 200.0, "x2": 400.0, "y2": 300.0,
            "x3": 500.0, "y3": 300.0, "x4": 500.0, "y4": 200.0,
            "conf": 0.8, "class_id": 6,
        }])
        v.feed(encode_debug(st, self.prot))
        v.feed(encode_jpeg_frame(small, ts_ms=1200, seq=2, quality=65, prot=self.prot))
        v.draw(now=0.08)
        self.assertEqual(v.last_rendered.shape, (384, 512, 3))   # 画布仍是原始 512×384
        # 原图框 (400..500, 200..300) × 0.8 → 画布 (320..400, 160..240)
        self.assertTrue(has_near(v.last_rendered, 360, 160, viewer.COL_BOX, tol=80, radius=4))
        self.assertTrue(has_near(v.last_rendered, 320, 200, viewer.COL_BOX, tol=80, radius=4))
        self.assertTrue(has_near(v.last_rendered, 400, 200, viewer.COL_BOX, tol=80, radius=4))
        self.assertFalse(has_near(v.last_rendered, 450, 250, viewer.COL_BOX, tol=60, radius=4))
        # 再切回 640×480，窗口尺寸仍不动
        v.feed(encode_jpeg_frame(base, ts_ms=1400, seq=3, quality=65, prot=self.prot))
        v.draw(now=0.12)
        v.feed(encode_jpeg_frame(base, ts_ms=1600, seq=4, quality=65, prot=self.prot))
        v.draw(now=0.16)

        self.assertEqual(len(self._calls("namedWindow")), 1)
        self.assertEqual(self._calls("resizeWindow"), [("resizeWindow", name, 640, 480)])
        self.assertEqual([c[2] for c in self._calls("imshow")],
                         [(480, 640, 3), (480, 640, 3), (384, 512, 3), (480, 640, 3), (480, 640, 3)])

    def test_initial_scale_sets_window_size(self):
        name = "RM test scale 0.5"
        v = viewer.Viewer(self.prot, win=name, scale=0.5)
        self.assertEqual(v._window_logical_size(), (320, 240))
        v.draw(now=0.0)
        self.assertEqual(self._calls("resizeWindow"), [("resizeWindow", name, 320, 240)])
        self.assertEqual([c[2] for c in self._calls("imshow")], [(240, 320, 3)])
        v.draw(now=0.04)
        self.assertEqual(len(self._calls("resizeWindow")), 1)
        self.assertEqual(len(self._calls("namedWindow")), 1)

    def test_plus_minus_resize_window(self):
        name = "RM test zoom keys"
        v = viewer.Viewer(self.prot, win=name)
        v.draw(now=0.0)
        self.assertEqual(self._calls("resizeWindow"), [("resizeWindow", name, 640, 480)])

        keys = [ord("+"), ord("+"), ord("-"), ord("-")]
        orig_poll = viewer.cv2.pollKey
        viewer.cv2.pollKey = lambda: keys.pop(0) if keys else -1
        try:
            self.assertTrue(v.key(1))                  # 1.0 → 1.25
            self.assertAlmostEqual(v.scale, 1.25)
            self.assertEqual(self._calls("resizeWindow")[-1], ("resizeWindow", name, 800, 600))
            self.assertTrue(v._dirty)
            v.draw(now=0.04)                           # 随后的重绘不重复 resize
            self.assertEqual(len(self._calls("resizeWindow")), 2)
            self.assertEqual([c[2] for c in self._calls("imshow")][-1], (600, 800, 3))

            self.assertTrue(v.key(1))                  # 1.25 → 1.5625
            self.assertAlmostEqual(v.scale, 1.5625)
            self.assertEqual(self._calls("resizeWindow")[-1], ("resizeWindow", name, 1000, 750))
            v.draw(now=0.08)
            self.assertEqual(len(self._calls("resizeWindow")), 3)

            self.assertTrue(v.key(1))                  # 1.5625 → 1.25
            self.assertAlmostEqual(v.scale, 1.25)
            self.assertEqual(self._calls("resizeWindow")[-1], ("resizeWindow", name, 800, 600))
            self.assertTrue(v.key(1))                  # 1.25 → 1.0
            self.assertAlmostEqual(v.scale, 1.0)
            self.assertEqual(self._calls("resizeWindow")[-1], ("resizeWindow", name, 640, 480))
            self.assertTrue(v.key(1))                  # 无按键
            v.draw(now=0.12)
            self.assertEqual(len(self._calls("resizeWindow")), 5)
            self.assertEqual([c[2] for c in self._calls("imshow")][-1], (480, 640, 3))
            self.assertEqual(len(self._calls("namedWindow")), 1)
        finally:
            viewer.cv2.pollKey = orig_poll

    def test_gui_error_degrades_cleanly(self):
        name = "RM test no gui"
        v = viewer.Viewer(self.prot, win=name)
        orig_named = viewer.cv2.namedWindow

        def broken(*args, **kwargs):
            raise cv2.error("simulated: no GUI")

        viewer.cv2.namedWindow = broken
        try:
            v.draw(now=0.0)                 # 不抛异常，自动降级
        finally:
            viewer.cv2.namedWindow = orig_named
        self.assertFalse(v.gui_ok)
        self.assertEqual(self._calls("namedWindow"), [])
        self.assertEqual(self._calls("imshow"), [])
        self.assertEqual(v.n_frames_rendered, 1)
        v.draw(now=0.04)                    # 降级后不再尝试打开窗口
        self.assertEqual(self._calls("imshow"), [])
        self.assertEqual(v.n_frames_rendered, 2)

    # ---------- 收包/显示解耦与显示节流 ----------
    def test_key_uses_nonblocking_pollkey(self):
        # Windows 上 waitKey(1) 每次实际阻塞约 9-15ms；显示循环必须走 pollKey()。
        v = viewer.Viewer(self.prot, win="RM test pollkey")
        calls = {"poll": 0, "wait": []}
        orig_poll = viewer.cv2.pollKey
        orig_wait = viewer.cv2.waitKey
        try:
            viewer.cv2.pollKey = lambda: (calls.__setitem__("poll", calls["poll"] + 1), 32)[1]  # 空格
            viewer.cv2.waitKey = lambda _ms: (calls["wait"].append(_ms), -1)[1]
            self.assertTrue(v.key(1))                 # 空格：暂停切换，不调用 waitKey
            self.assertEqual(calls["poll"], 1)
            self.assertEqual(calls["wait"], [])
            self.assertTrue(v.paused)
            self.assertTrue(v.poll())                 # 再按空格：取消暂停
            self.assertEqual(calls["poll"], 2)
            self.assertEqual(calls["wait"], [])
            self.assertFalse(v.paused)
            self.assertTrue(v.key(30))                # wait>1（--file 等按键）仍走 waitKey
            self.assertEqual(calls["wait"], [30])
            viewer.cv2.pollKey = lambda: 27
            self.assertFalse(v.poll())                # Q/ESC 退出
            viewer.cv2.pollKey = lambda: -1
            self.assertTrue(v.poll())                 # 无按键
        finally:
            viewer.cv2.pollKey = orig_poll
            viewer.cv2.waitKey = orig_wait

    def test_feed_does_not_render_until_tick(self):
        base = make_base(720, 540)
        v = viewer.Viewer(self.prot, win="RM test no per-packet draw")
        calls = []
        orig_imshow = viewer.cv2.imshow
        viewer.cv2.imshow = lambda win, img: calls.append((win, img.shape))
        try:
            st = make_state(ts_ms=60000)
            for i in range(5):
                v.feed(encode_debug(dict(st, ts_ms=60000 + i * 40), self.prot), now=60.0 + i * 0.04)
            for i in range(2):
                v.feed(encode_jpeg_frame(base, ts_ms=60000 + i * 40, seq=i + 1, quality=70,
                                         prot=self.prot), now=60.0 + i * 0.04)
            self.assertEqual(v.n_raw, 7)
            self.assertEqual(len(calls), 0)             # 7 个数据报 0 次 imshow
            self.assertEqual(v.n_img, 2)
            self.assertEqual(v.n_img_drawn, 0)
            self.assertEqual(v.n_img_skipped, 1)        # 第一张未显示就被第二张覆盖
            self.assertTrue(v.tick(now=60.10))          # 首个显示节拍立即渲染最新图
            self.assertEqual(len(calls), 1)
            self.assertEqual(v.n_img_drawn, 1)
            self.assertEqual(v.last_img_meta["seq"], 2)
            self.assertAlmostEqual(v.last_img_queue_ms, 60.0, delta=0.5)  # 60.04 到 60.10 才显示
            # 渲染后 20ms 内即使有新数值也不重绘；满 50ms 才重绘
            v.feed(encode_debug(dict(st, ts_ms=60100), self.prot), now=60.12)
            self.assertFalse(v.tick(now=60.12))
            self.assertEqual(len(calls), 1)
            # 刚显示过图像时，纯数值刷新不抢在下一次图像前；图像断流 >120ms 才刷新
            self.assertFalse(v.tick(now=60.151))
            self.assertEqual(len(calls), 1)
            self.assertTrue(v.tick(now=60.23))
            self.assertEqual(len(calls), 2)
            self.assertEqual(v.n_img_drawn, 1)           # 仅数值更新，未重复计图像帧
        finally:
            viewer.cv2.imshow = orig_imshow

    def test_latest_image_wins_and_tick_caps_rate(self):
        v = viewer.Viewer(self.prot, win="RM test latest image", render_hz=20.0)
        calls = []
        orig_imshow = viewer.cv2.imshow
        viewer.cv2.imshow = lambda win, img: calls.append(img.shape)
        try:
            red = np.full((540, 720, 3), (0, 0, 255), np.uint8)
            green = np.full((540, 720, 3), (0, 255, 0), np.uint8)
            blue = np.full((540, 720, 3), (255, 0, 0), np.uint8)
            v.feed(encode_jpeg_frame(red, ts_ms=10000, seq=1, quality=85, prot=self.prot), now=0.00)
            v.feed(encode_jpeg_frame(green, ts_ms=10100, seq=2, quality=85, prot=self.prot), now=0.04)
            v.feed(encode_jpeg_frame(blue, ts_ms=10200, seq=3, quality=85, prot=self.prot), now=0.08)
            self.assertIsNone(v.last_img)
            self.assertTrue(v.tick(now=0.20))
            self.assertEqual(len(calls), 1)
            self.assertEqual(v.n_img, 3)
            self.assertEqual(v.n_img_drawn, 1)
            self.assertEqual(v.n_img_skipped, 2)
            self.assertEqual(v.last_img_meta["seq"], 3)
            self.assertAlmostEqual(v.last_img_queue_ms, 120.0, delta=1.0)
            # 底图是最后到的纯蓝图：右下角未被 HUD 覆盖的像素应是蓝色
            px = v.last_rendered[500, 650].astype(int)
            self.assertGreater(int(px[0]), 180)
            self.assertLess(int(px[2]), 80)
            # 新图 0.21 到，但要到 0.25 之后才允许下一次重绘
            yellow = np.full((540, 720, 3), (0, 255, 255), np.uint8)
            v.feed(encode_jpeg_frame(yellow, ts_ms=10300, seq=4, quality=85, prot=self.prot), now=0.21)
            self.assertFalse(v.tick(now=0.24))
            self.assertEqual(v.last_img_meta["seq"], 3)
            self.assertTrue(v.tick(now=0.251))
            self.assertEqual(len(calls), 2)
            self.assertEqual(v.last_img_meta["seq"], 4)
            self.assertEqual(v.n_img_drawn, 2)
            px = v.last_rendered[500, 650].astype(int)
            self.assertLess(int(px[0]), 80)
            self.assertGreater(int(px[1]), 180)
            self.assertGreater(int(px[2]), 180)
        finally:
            viewer.cv2.imshow = orig_imshow

    def _jpeg_near(self, target_bytes=22000):
        img = make_base(720, 540)
        best = None
        for q in range(95, 20, -2):
            ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])
            self.assertTrue(ok)
            n = len(buf)
            if best is None or abs(n - target_bytes) < abs(best[1] - target_bytes):
                best = (buf.tobytes(), n, q)
            if n <= target_bytes:
                break
        return best

    def test_stress_10s_25hz_numeric_10hz_22kb_image_no_backlog(self):
        """10 秒模拟：25Hz cmd16 + 10Hz cmd17（~22KB JPEG），图像优先显示（上限 20Hz）。

        使用注入的单调时钟精确模拟 10 秒，不真的 sleep。新图到达即显示（只受 render_hz
        上限的最小间隔约束），断言每张图都显示、旧图不积压、单次渲染含 imshow < 50ms。
        """
        jpeg, jlen, q = self._jpeg_near(22000)
        print("\n[stress] jpeg %d bytes (q=%d), 10s: 250 cmd16 + 100 cmd17" % (jlen, q))
        self.assertGreater(jlen, 15000)
        self.assertLess(jlen, 28000)
        img_wires = []
        img_ts = []
        for i in range(100):
            ts = 1000 + int(round((0.05 + i * 0.10) * 1000))
            img_ts.append(ts)
            img_wires.append(proto.encode_image_frame(jpeg, 720, 540, seq=i + 1, ts_ms=ts,
                                                       protocol=self.prot))
        num_wires = []
        for i in range(250):
            ts = 1000 + int(round(i * 0.04 * 1000))
            num_wires.append(encode_debug(make_state(ts_ms=ts, seq=i), self.prot))

        v = viewer.Viewer(self.prot, win="RM test stress 10s", render_hz=20.0)
        calls = []
        orig_imshow = viewer.cv2.imshow
        viewer.cv2.imshow = lambda win, img: calls.append(img.shape)
        try:
            img_i = 0
            num_i = 0
            shown = []          # [(t, seq)]
            last_drawn = 0
            t0 = time.perf_counter()
            for ms in range(0, 10001):
                t = ms / 1000.0
                while num_i < 250 and num_i * 0.04 <= t + 1e-9:
                    v.feed(num_wires[num_i], now=t)
                    num_i += 1
                while img_i < 100 and 0.05 + img_i * 0.10 <= t + 1e-9:
                    v.feed(img_wires[img_i], now=t)
                    img_i += 1
                v.tick(now=t)
                if v.n_img_drawn != last_drawn:
                    last_drawn = v.n_img_drawn
                    shown.append((t, v.last_img_meta.get("seq")))
            wall = time.perf_counter() - t0
        finally:
            viewer.cv2.imshow = orig_imshow

        print("[stress] wall=%.2fs n_raw=%d imshow=%d img_drawn=%d skipped=%d render(max/avg)=%.2f/%.2fms "
              "feed(max/avg)=%.2f/%.2fms queue(max/avg)=%.1f/%.1fms img_fps=%.2f draw_fps=%.2f" % (
                  wall, v.n_raw, len(calls), v.n_img_drawn, v.n_img_skipped,
                  v.render_ms_max, v.render_ms_total / v.n_frames_rendered,
                  v.feed_ms_max, v.feed_ms_total / v.feed_calls,
                  v.img_queue_ms_max, v.img_queue_ms_total / v.n_img_drawn,
                  (len(shown) - 1) / (shown[-1][0] - shown[0][0]),
                  (v.n_frames_rendered - 1) / (v.draw_times[-1] - v.draw_times[0])))
        self.assertEqual(v.n_raw, 350)
        self.assertEqual(v.n_data, 250)
        self.assertEqual(v.n_img, 100)
        self.assertEqual(len(calls), v.n_frames_rendered)
        # 每张图都显示，没有积压/跳过；最后显示的就是最后收到的第 100 张
        self.assertEqual(v.n_img_drawn, 100)
        self.assertEqual(v.n_img_skipped, 0)
        self.assertIsNone(v.pending_img)
        self.assertEqual([s for _, s in shown], list(range(1, 101)))
        self.assertEqual(v.last_img_meta["seq"], 100)
        self.assertAlmostEqual(shown[-1][1], 100)
        # 图像显示帧率 ≈ 10fps，相邻图像显示间隔 ≤ 2 个 50ms 显示节拍
        img_fps = (len(shown) - 1) / (shown[-1][0] - shown[0][0])
        self.assertGreater(img_fps, 9.5)
        self.assertLess(img_fps, 10.5)
        max_gap = max(shown[i + 1][0] - shown[i][0] for i in range(len(shown) - 1))
        self.assertLessEqual(max_gap, 0.12)
        # imshow 不是每包一次：350 个数据报只重绘约 100 次（跟随 10Hz 新图）
        draw_fps = (v.n_frames_rendered - 1) / (v.draw_times[-1] - v.draw_times[0])
        self.assertGreater(draw_fps, 9.5)
        self.assertLessEqual(draw_fps, 10.6)
        self.assertLessEqual(v.n_frames_rendered, 103)
        self.assertGreater(v.n_frames_rendered, 99)
        self.assertEqual(len(calls), v.n_frames_rendered)
        # 单次渲染（含解 JPEG、矢量重绘、imshow 调用）与收包处理都远低于 50ms
        self.assertLess(v.render_ms_max, 50.0)
        self.assertLess(v.render_ms_total / v.n_frames_rendered, 25.0)
        # feed 含协议 CRC16（纯 Python，22KB 图约 8ms）；偶发 GC/调度尖峰放宽到 100ms，
        # 真正的“单帧显示逻辑 <50ms”由上面的 render_ms_max 断言。
        self.assertLess(v.feed_ms_max, 100.0)
        self.assertLess(v.feed_ms_total / v.feed_calls, 20.0)
        # 图像从到达到显示的排队延迟不累积：最多等一个 50ms 显示节拍
        self.assertLess(v.img_queue_ms_max, 60.0)
        self.assertLess(v.img_queue_ms_total / v.n_img_drawn, 40.0)
        # 最后一张图仍与数值帧配上并画出矢量框
        self.assertIsNotNone(v.state_for_image(v.last_img_meta["ts_ms"])[0])
        self.assertTrue(has_near(v.last_rendered, 125, 100, viewer.COL_BOX, tol=70, radius=4))

    def test_25hz_jittered_stream_displays_every_image_no_skip(self):
        """25Hz 图源（到达间隔 21-58ms 抖动，实测同量级）+ 25Hz 数值：一张都不跳。

        旧逻辑用固定 25Hz 节拍对相位：图在节拍后到达就错过整拍，被下一张覆盖。
        新逻辑在新图到达后 1ms 内（tick 精度）就显示，只受 35Hz（28.57ms）最小间隔约束；
        只有到达间隔小于最小间隔时才会把显示推迟到最小间隔，但不会丢图。
        """
        base = make_base(640, 480)
        jpeg = encode_jpeg_frame(base, ts_ms=0, seq=0, quality=65, prot=self.prot)
        # 从真实编码帧里剥出 JPEG 负载，复用同一张图构造不同 seq/ts 的帧
        pic = viewer.proto.Decoder(self.prot)
        pic.feed(jpeg)
        _cmd, payload, _raw = pic.next_frame()
        schema = self.prot.frame_by_cmd(_cmd)
        jpeg_bytes = bytes(payload.buf[schema.size:])
        n_jpeg = int(payload.get("jpeg_len") or 0)
        if 0 < n_jpeg <= len(jpeg_bytes):
            jpeg_bytes = jpeg_bytes[:n_jpeg]

        v = viewer.Viewer(self.prot, win="RM test 25hz jitter", render_hz=viewer.DEFAULT_RENDER_HZ)
        self.assertEqual(v.render_hz, 35.0)
        v.gui_ok = False       # 不弹窗，只测调度与统计
        # 抖动间隔模式（ms）：合计 4000ms 左右，跨越 28.57ms 最小间隔两侧与 >50ms 的迟到帧
        pattern = [40, 31, 51, 21, 49, 45, 34, 40, 58, 30, 26, 44, 38, 42, 40, 53,
                   27, 47, 33, 41, 39, 40, 36, 44, 29, 52, 40, 40, 41, 39]
        arr_img = []
        t_ms = 100.0
        for k in range(100):
            t_ms += pattern[k % len(pattern)]
            arr_img.append(int(round(t_ms)))
        arr_num = list(range(60, 100 + arr_img[-1], 40))
        img_i = num_i = 0
        last_drawn = 0
        shown = []
        wait_draws = 0
        # 最后一张图后只再多跑 100ms（< 120ms 断流阈值），不让断流后的纯数值刷新混进来
        for ms in range(0, arr_img[-1] + 100):
            while num_i < len(arr_num) and arr_num[num_i] <= ms:
                v.feed(encode_debug(make_state(ts_ms=arr_num[num_i], seq=num_i), self.prot), now=ms / 1000.0)
                num_i += 1
            while img_i < len(arr_img) and arr_img[img_i] <= ms:
                if img_i == 0:
                    wait_draws = v.n_frames_rendered   # 首图到达前只画过等待画面
                frame = proto.encode_image_frame(jpeg_bytes, 640, 480, seq=img_i + 1,
                                                 ts_ms=arr_img[img_i], protocol=self.prot)
                v.feed(frame, now=ms / 1000.0)
                img_i += 1
            v.tick(now=ms / 1000.0)
            if v.n_img_drawn != last_drawn:
                last_drawn = v.n_img_drawn
                shown.append((ms, v.last_img_meta.get("seq")))
        self.assertEqual(v.n_img, 100)
        self.assertEqual(v.n_img_drawn, 100)
        self.assertEqual(v.n_img_skipped, 0)
        self.assertIsNone(v.pending_img)
        self.assertEqual([s for _, s in shown], list(range(1, 101)))
        self.assertLess(v.img_queue_ms_max, 35.0)
        # 每张图从到达到显示的延迟分布：中位应远低于旧逻辑的 27ms
        self.assertLess(v.img_queue_ms_total / v.n_img_drawn, 12.0)
        # 首图到达后每次渲染都对应一张新图（100 次）；图像显示期间纯数值包不额外触发重绘
        self.assertEqual(v.n_frames_rendered, wait_draws + 100)
        # 状态面板带实时 显示fps/收图fps/延迟
        lines = v._status_lines(v.status, 0.0, 640, 480)
        self.assertTrue(lines[0][0].startswith("disp "), lines[0])
        self.assertIn("fps", lines[0][0])
        self.assertIn("recv ", lines[0][0])
        self.assertIn("lag ", lines[0][0])
        self.assertIn("skip 0", lines[0][0])

    def test_performance_render_720p(self):
        img = make_base(720, 540)
        st = make_state(dets=[{
            "x1": 100.0 + i * 40, "y1": 150.0 + i * 20, "x2": 100.0 + i * 40, "y2": 250.0 + i * 20,
            "x3": 180.0 + i * 40, "y3": 250.0 + i * 20, "x4": 180.0 + i * 40, "y4": 150.0 + i * 20,
            "conf": 0.8, "class_id": i % 14,
        } for i in range(10)])
        lines = [("yaw +12.34  pitch -3.21  d 3.75m  fly 35.5ms  om +1.5", viewer.COL_TEXT),
                 ("valid 1  ready 1  mode 2  det 10  seq 7  sync -20ms", viewer.COL_TEXT),
                 ("720x540 <- 1440x1080  img 9.9fps  num 24.8fps  base clean", viewer.COL_TEXT)]
        n = 100
        t0 = time.perf_counter()
        for _ in range(n):
            viewer.render_overlay(img, st, status_lines=lines)
        ms = (time.perf_counter() - t0) * 1000.0 / n
        print("\n[perf] render_overlay 720x540 + 10 dets + 3 marks + status: %.2f ms/frame" % ms)
        self.assertLess(ms, 25.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
