#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Jetson 侧常驻流服务：加载一次 OwlTargetPipeline，经 stdin/stdout 逐帧收 PNG、回检测结果。

由 pc\\simulation\\owl_sim_bridge.py --live 上传到 Jetson 的 ~/owlvit 并常驻启动，也可以手工起：

    python3 ~/owlvit/owl_sim_stream_server.py --target armor

协议（stdin/stdout 都是二进制，大端）：
  请求  = uint32 frame_idx + uint32 png_len + png_len 字节的 PNG
  响应  = uint32 json_len + json_len 字节的 UTF-8 JSON：
          {"frame": idx, "detections": [{"corners": [[x,y]×4], "confidence": .., "class": "R6"}],
           "det_ms": 12.3, "error": "..."（仅单帧失败时带）}
stdout 只写协议帧：启动时把原来的 fd 1 留给协议，fd 1 dup 到 stderr，之后 TensorRT / torch /
owl_targets 往 stdout 打的任何日志都会进 stderr。EOF（stdin 关闭）时正常退出。
"""
import os
import sys

# 必须在 import owl_targets / owl_rt（tensorrt、torch 等）之前把 stdout 让给协议
_PROTO_FD = os.dup(1)
os.dup2(2, 1)
sys.stdout = sys.stderr
_PROTO = os.fdopen(_PROTO_FD, "wb", buffering=0)

import argparse
import json
import signal
import struct
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
MAX_PNG_LEN = 64 * 1024 * 1024


def log(msg):
    try:
        sys.stderr.write(msg + "\n")
        sys.stderr.flush()
    except Exception:
        pass


def _unlink_log(path):
    if path:
        try:
            os.unlink(path)
        except OSError:
            pass


def write_all(data):
    mv = memoryview(data)
    while len(mv):
        n = _PROTO.write(mv)
        if n is None or n <= 0:
            raise OSError("协议写回返回 %r" % (n,))
        mv = mv[n:]


def read_exact(stream, n, allow_clean_eof=False):
    buf = bytearray()
    while len(buf) < n:
        try:
            chunk = stream.read(n - len(buf))
        except Exception as e:
            raise EOFError("读 stdin 失败：%s: %s" % (type(e).__name__, e))
        if not chunk:
            if not buf and allow_clean_eof:
                return None
            raise EOFError("连接提前关闭：还需要 %d 字节，只收到 %d 字节" % (n, len(buf)))
        buf += chunk
    return bytes(buf)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Jetson 常驻 OWL-ViT 检测流服务（stdin/stdout 二进制协议）")
    ap.add_argument("--target", choices=["armor", "black_rect", "dot_matrix"], default="armor",
                    help="目标模式（默认 armor）")
    ap.add_argument("--conf", type=float, default=0.0,
                    help="精修置信度下限 0~1，低于它的目标不返回（默认 0.0 不筛）")
    ap.add_argument("--threshold", type=float, default=None,
                    help="OWL 提案阈值，覆盖该模式的默认阈值")
    ap.add_argument("--engine", default="encoder_512_fp16.engine",
                    help="TensorRT 引擎路径；相对路径先按当前目录、再按本脚本目录找")
    ap.add_argument("--subpixel", action="store_true",
                    help="精修用亚像素档（detect 的 fast=False，比默认实时档慢）")
    ap.add_argument("--verbose", action="store_true", help="每 30 帧往 stderr 打一行进度")
    ap.add_argument("--log-file", default=None,
                    help="stderr 被重定向到的远程日志路径；正常 EOF 退出时顺手删掉它（异常退出保留给桥接排查）")
    a = ap.parse_args(argv)
    try:
        # SSH 通道被关时 sshd 可能发 SIGHUP；忽略它，靠 stdin EOF 走正常退出和日志清理
        signal.signal(signal.SIGHUP, signal.SIG_IGN)
    except Exception:
        pass

    engine = a.engine
    if not os.path.isabs(engine):
        if os.path.isfile(engine):
            engine = os.path.abspath(engine)
        elif os.path.isfile(os.path.join(HERE, engine)):
            engine = os.path.join(HERE, engine)
    if not os.path.isfile(engine):
        log("[owl_stream] 找不到 OWL 引擎：%s" % a.engine)
        return 2

    if HERE not in sys.path:
        sys.path.insert(0, HERE)
    try:
        import cv2
        import numpy as np
        from owl_targets import OwlTargetPipeline
        from owl_sim_detector import armor_class
    except Exception as e:
        log("[owl_stream] 导入检测库失败：%s: %s（脚本目录 %s）" % (type(e).__name__, e, HERE))
        return 3

    t0 = time.perf_counter()
    try:
        pipe = OwlTargetPipeline(engine, target=a.target)
    except Exception as e:
        log("[owl_stream] 初始化 OwlTargetPipeline 失败：%s: %s" % (type(e).__name__, e))
        traceback.print_exc(file=sys.stderr)
        return 3
    if a.threshold is not None:
        pipe.thresholds = [float(a.threshold)] * len(pipe.prompts)
    log("[owl_stream] 就绪：引擎 %s  target=%s  OWL阈值=%s  conf>=%.2f  %s；初始化 %.2f s" % (
        os.path.basename(engine), a.target,
        "默认(按提示词)" if a.threshold is None else ("%.3f" % a.threshold), a.conf,
        "亚像素" if a.subpixel else "fast", time.perf_counter() - t0))

    stdin = sys.stdin.buffer
    n_frames = 0
    n_targets = 0
    t_start = time.perf_counter()
    while True:
        try:
            hdr = read_exact(stdin, 8, allow_clean_eof=True)
        except EOFError as e:
            log("[owl_stream] 读请求头失败：%s（已处理 %d 帧）" % (e, n_frames))
            _unlink_log(a.log_file)
            return 1
        if hdr is None:
            break
        frame_idx, png_len = struct.unpack(">II", hdr)
        if png_len == 0 or png_len > MAX_PNG_LEN:
            log("[owl_stream] 非法帧长度：frame=%d png_len=%d" % (frame_idx, png_len))
            _unlink_log(a.log_file)
            return 2
        try:
            png = read_exact(stdin, png_len)
        except EOFError as e:
            log("[owl_stream] 读 PNG 失败：frame=%d %s" % (frame_idx, e))
            _unlink_log(a.log_file)
            return 1

        t_det = time.perf_counter()
        dets = []
        error = None
        try:
            im = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR)
            if im is None:
                raise ValueError("PNG 解码失败（%d 字节）" % len(png))
            res = pipe.detect(im, fast=not a.subpixel)
            for c in res.get("targets") or []:
                score = float(c.get("score", 0.0))
                if score < a.conf:
                    continue
                try:
                    cs = np.asarray(c.get("corners"), np.float64).reshape(4, 2)
                except Exception:
                    continue
                if not np.isfinite(cs).all():
                    continue
                cls = armor_class(im, cs) if a.target == "armor" else str(c.get("type") or a.target)
                dets.append({
                    "corners": [[round(float(x), 2), round(float(y), 2)] for x, y in cs],
                    "confidence": round(max(0.0, min(1.0, score)), 4),
                    "class": cls,
                })
        except Exception as e:
            error = "%s: %s" % (type(e).__name__, e)
            dets = []
            log("[owl_stream] 第 %d 帧检测异常，本帧按空结果回包：%s" % (frame_idx, error))
            traceback.print_exc(file=sys.stderr)
        det_ms = (time.perf_counter() - t_det) * 1000.0
        resp = {"frame": int(frame_idx), "detections": dets, "det_ms": round(float(det_ms), 2)}
        if error:
            resp["error"] = error
        payload = json.dumps(resp, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        try:
            write_all(struct.pack(">I", len(payload)) + payload)
        except Exception as e:
            log("[owl_stream] 回写第 %d 帧失败：%s: %s（已处理 %d 帧）" % (frame_idx, type(e).__name__, e, n_frames))
            _unlink_log(a.log_file)
            return 1
        n_frames += 1
        n_targets += len(dets)
        if a.verbose and (n_frames == 1 or n_frames % 30 == 0):
            log("[owl_stream] 第 %d 帧：%d 目标 %.1f ms" % (frame_idx, len(dets), det_ms))

    el = time.perf_counter() - t_start
    log("[owl_stream] stdin EOF，退出：共 %d 帧 %d 目标，%.1f s（%.1f ms/帧）" % (
        n_frames, n_targets, el, el * 1000.0 / max(1, n_frames)))
    _unlink_log(a.log_file)
    return 0


if __name__ == "__main__":
    sys.exit(main())
