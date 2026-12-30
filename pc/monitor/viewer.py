"""viewer.py —— PC 端看图：接收 Jetson 发来的合成画面（带标记）+ 状态数据

配合 Jetson 的 **`--mode test` / `--mode stream`（调试画面开启时）** 用：把叠加了检测框/车心/
红十字/绿环的整幅画面编码成 JPEG 发过来（cmd 17），同时另有 cmd 16 的数值帧。
这个程序把两者画在一起。**给 C 板发帧那条链路不受影响**，所以可以边打边看。

用法：
    # ① UDP 直连（推荐：带宽够，不像串口那样堵）
    python pc/monitor/viewer.py --udp 5600

    # ② 回放录下来的字节流
    python pc/monitor/viewer.py --file pc\\out\\debug.bin

    # ③ 串口
    python pc/monitor/viewer.py --serial COM7 --baud 460800

按键：ESC/Q 退出　空格 暂停/继续　S 存当前画面到 pc/out/viewer/　+/- 缩放
"""
import argparse
import os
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


class VideoRecorder:
    """把收到的叠加画面按帧时间戳写成视频，时间戳间隔不均匀时补重复帧保持时长。"""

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


class Viewer:
    def __init__(self, prot, win="RM vision", scale=1.0, record_path="", record_fps=20.0):
        self.prot = prot
        self.win = win
        self.scale = scale
        self.recorder = VideoRecorder(record_path, record_fps) if record_path else None
        self.decoder = proto.Decoder(prot)
        self.paused = False
        self.last_img = None
        self.status = {}
        self.n_img = 0
        self.n_data = 0
        self.save_idx = 0
        self.t0 = time.time()
        self.n_raw = 0
        self.gui_ok = True

    def feed(self, data, *, replay=False):
        self.n_raw += 1
        self.decoder.feed(data)
        need_draw = False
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
                img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
                if img is not None:
                    self.last_img = img
                    self.n_img += 1
                    if self.recorder is not None:
                        self.recorder.add(img, meta.get("ts_ms"))
                    need_draw = True
            elif name == "debug_frame":
                v = payload.as_dict()
                dets = [r.as_dict() for r in payload.records(self.prot.schema("det"), schema.size)]
                self.status = v
                self.status["n_dets"] = len(dets)
                self.n_data += 1
                need_draw = True
            elif name == "assist_to_ec":
                self.status.update(payload.as_dict())
                need_draw = True
        if need_draw:
            self.draw(replay=replay)

    def draw(self, *, replay=False):
        if self.last_img is None:
            # 还没收到图：先画一块黑板写状态
            canvas = np.zeros((360, 640, 3), np.uint8)
            cv2.putText(canvas, "waiting for debug stream ...", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(canvas,
                        "raw packets %d   img 0   data %d   %.1fs" %
                        (self.n_raw, self.n_data, time.time() - self.t0),
                        (10, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(canvas, "check Jetson transport.debug.udp_host = this PC IP",
                        (10, 94), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 200, 255), 1)
        else:
            canvas = self.last_img.copy()
        if self.paused and not replay:
            cv2.putText(canvas, "PAUSED", (canvas.shape[1] - 160, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 200, 255), 2)
        lines = []
        s = self.status
        if s:
            lines.append("yaw %+.2f  pitch %+.2f  dist %.2f m"
                         % (s.get("yaw_deg") or 0, s.get("pitch_deg") or 0, s.get("distance") or 0))
            lines.append("flight %.0f ms  omega %+.1f deg/s  valid %s"
                         % (s.get("flight_ms") or 0, s.get("omega_deg_s") or 0,
                            s.get("valid", "-")))
            lines.append("dets %s  mode %s  fire_ready %s"
                         % (s.get("n_dets", "-"), s.get("mode", "-"),
                            s.get("fire_ready", "-")))
        if self.last_img is not None:
            lines.append("%dx%d  img frames %d  data frames %d"
                         % (self.last_img.shape[1], self.last_img.shape[0],
                            self.n_img, self.n_data))
        for i, t in enumerate(lines):
            cv2.putText(canvas, t, (10, 26 + i * 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        (0, 255, 0), 2)
        if self.scale != 1.0:
            canvas = cv2.resize(canvas, None, fx=self.scale, fy=self.scale,
                                interpolation=cv2.INTER_AREA)
        if not self.gui_ok:
            return
        try:
            cv2.imshow(self.win, canvas)
        except cv2.error as e:
            self.gui_ok = False
            print("[viewer] 打不开显示窗口（当前环境没有 GUI）：%s" % str(e).splitlines()[-1])

    def key(self, wait=1):
        if not self.gui_ok:
            time.sleep(0.02)
            return True
        k = cv2.waitKey(wait) & 0xFF
        if k in (27, ord("q"), ord("Q")):
            return False
        if k == 32:
            self.paused = not self.paused
        elif k in (ord("s"), ord("S")):
            if self.last_img is not None:
                os.makedirs(SAVE_DIR, exist_ok=True)
                fn = os.path.join(SAVE_DIR, "viewer_%06d.png" % self.save_idx)
                self.save_idx += 1
                cv2.imencode(".png", self.last_img)[1].tofile(fn)
                print("[viewer] 存到 %s" % fn)
        elif k in (ord("+"), ord("=")):
            self.scale = min(2.0, self.scale * 1.25)
        elif k in (ord("-"), ord("_")):
            self.scale = max(0.25, self.scale / 1.25)
        return True

    def close(self):
        if self.recorder is not None:
            self.recorder.close()


def run_udp(v, port, bind="0.0.0.0", seconds=0.0):
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4 * 1024 * 1024)
    except OSError:
        pass
    s.bind((bind, port))
    s.settimeout(0.2)
    print("[viewer] 监听 UDP %s:%d（Ctrl+C 退出）" % (bind, port))
    v.draw()
    last_draw = time.time()
    deadline = time.time() + seconds if seconds > 0 else None
    while True:
        if deadline is not None and time.time() >= deadline:
            break
        try:
            data, _ = s.recvfrom(65535)
        except socket.timeout:
            data = b""
        if data:
            v.feed(data)
        else:
            now = time.time()
            if now - last_draw >= 0.25:
                v.draw(replay=True)
                last_draw = now
        if not v.key():
            break


def run_file(v, path, fps=10.0):
    data = open(path, "rb").read()
    print("[viewer] 回放 %s（%d 字节）" % (path, len(data)))
    v.feed(data, replay=True)
    while v.key(0) is not None:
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
        if not v.key():
            break


def main(argv=None):
    ap = argparse.ArgumentParser(description="PC 端看 Jetson --mode stream 的叠加画面")
    ap.add_argument("--udp", type=int, default=0, help="监听 UDP 端口（和 transport.debug.udp_port 一致）")
    ap.add_argument("--file", default="", help="回放字节流文件")
    ap.add_argument("--serial", default="", help="读串口")
    ap.add_argument("--baud", type=int, default=460800, help="串口波特率")
    ap.add_argument("--protocol", default=None, help="协议文件，默认 jetson/config/protocol.yaml")
    ap.add_argument("--scale", type=float, default=1.0, help="初始缩放（0.5 = 一半）")
    ap.add_argument("--record", nargs="?", const="AUTO", default="", metavar="FILE",
                    help="把收到的叠加画面录成视频；不写文件名时存到 pc\\out\\viewer\\video_时间.mp4")
    ap.add_argument("--record-fps", type=float, default=20.0,
                    help="录像文件的帧率，默认 20（按帧时间戳补帧保持真实时长）")
    ap.add_argument("--seconds", type=float, default=0.0,
                    help="运行多少秒后自动退出（0 = 一直运行；测试/定时录像用）")
    args = ap.parse_args(argv)

    prot = proto.load_protocol(args.protocol)
    record_path = ""
    if args.record:
        record_path = args.record
        if record_path == "AUTO":
            os.makedirs(SAVE_DIR, exist_ok=True)
            record_path = os.path.join(SAVE_DIR, "video_%s.mp4" % time.strftime("%Y%m%d_%H%M%S"))
        print("[viewer] 录像输出：%s（收到首帧画面后创建）" % record_path)
    v = Viewer(prot, scale=args.scale, record_path=record_path, record_fps=args.record_fps)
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
    return 0


if __name__ == "__main__":
    sys.exit(main())
