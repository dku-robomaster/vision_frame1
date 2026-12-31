#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""PC 侧桥接：sim.py --cmd 调本脚本，把渲染帧送到 Jetson 上跑 OWL-ViT 检测。

批量文件协议（默认，旧 batch 模式）：
    python pc\\simulation\\sim.py --frames 20 --batch 20 --fast ^
      --cmd "python pc\\simulation\\owl_sim_bridge.py --frames {frames} --out {out}"

流程：上传本目录的 owl_sim_detector.py 到 Jetson 的 owlvit 目录（默认 ~/owlvit）→ 把这批
frame_*.png 传到 ~/owlvit/sim_tmp_<pid>_<ts>/frames → 在板子上逐帧检测 →
把 sim_tmp.../out/dets.json 拉回 <out>\\dets.json → 删掉远程临时目录。

实时模式（--live 或环境变量 RM_SIM_LIVE=1，sim.py --live 会设）：
    python pc\\simulation\\sim.py --live --fast --cmd "python pc\\simulation\\owl_sim_bridge.py --frames {frames} --out {out}"
上传 owl_sim_stream_server.py + owl_sim_detector.py，开一个 SSH 常驻通道跑流服务；轮询帧目录，
每张 PNG 写完整后发过去、阻塞等该帧回包，原子写 <out>\\dets_live\\frame_%06d.json。

只用标准库 + paramiko；密码从环境变量 RM_JETSON_PASSWORD 读，当前进程没有时读 Windows 用户环境变量。
成功时写 <out>\\dets.json 并返回 0；失败时打印原因、不写 dets.json（并删掉旧文件，避免仿真读到上一轮的）。
"""
import argparse
import json
import os
import posixpath
import shlex
import socket
import stat
import struct
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_HOST = "10.203.55.231"
DEFAULT_USER = "robomaster"
DEFAULT_REMOTE_DIR = "~/owlvit"
DEFAULT_ENGINE = "encoder_512_fp16.engine"
DEFAULT_TIMEOUT = 600.0
DEFAULT_REPLY_TIMEOUT = 120.0
PNG_IEND = b"\x00\x00\x00\x00IEND\xaeB`\x82"


def _say(msg):
    try:
        print(msg, flush=True)
    except UnicodeEncodeError:
        sys.stdout.buffer.write((msg + "\n").encode("utf-8", "replace"))


def _err(msg):
    try:
        sys.stderr.write(msg + "\n")
        sys.stderr.flush()
    except UnicodeEncodeError:
        sys.stderr.buffer.write((msg + "\n").encode("utf-8", "replace"))


def _win_user_env(name):
    """读 Windows 当前用户的用户环境变量（setx 设过、但当前窗口还没继承时也能拿到）。"""
    try:
        import winreg
    except ImportError:
        return None
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as k:
            val, _typ = winreg.QueryValueEx(k, name)
            return val if isinstance(val, str) else None
    except OSError:
        return None


def _setting(name):
    v = os.environ.get(name)
    if v:
        return v
    if os.name == "nt":
        return _win_user_env(name)
    return None


def _local_frames(frames_dir):
    import re
    rx = re.compile(r"^frame_(\d+)\.png$")
    out = []
    for fn in os.listdir(frames_dir):
        if rx.match(fn):
            out.append((int(rx.match(fn).group(1)), fn))
    out.sort(key=lambda x: x[0])
    return out


def _run_remote(cli, cmd, timeout):
    """在 Jetson 上跑一条命令，边跑边收 stdout/stderr，返回 (rc, out_bytes, err_bytes)。"""
    chan = cli.get_transport().open_session()
    chan.exec_command(cmd)
    out, err = bytearray(), bytearray()
    t0 = time.time()
    try:
        while True:
            while chan.recv_ready():
                out += chan.recv(65536)
            while chan.recv_stderr_ready():
                err += chan.recv_stderr(65536)
            if chan.exit_status_ready() and not chan.recv_ready() and not chan.recv_stderr_ready():
                break
            if time.time() - t0 > timeout:
                raise TimeoutError("Jetson 检测超过 %.0f 秒未结束" % timeout)
            time.sleep(0.02)
        rc = chan.recv_exit_status()
    finally:
        chan.close()
    return rc, bytes(out), bytes(err)


def _rmtree(sftp, path):
    """递归删远程临时目录（只删自己建的 sim_tmp_*）。"""
    for e in sftp.listdir_attr(path):
        p = posixpath.join(path, e.filename)
        if stat.S_ISDIR(e.st_mode):
            _rmtree(sftp, p)
        else:
            sftp.remove(p)
    sftp.rmdir(path)


class _BridgeError(RuntimeError):
    def __init__(self, msg, code=4):
        RuntimeError.__init__(self, msg)
        self.code = code


def _remote_log_tail(sftp, path, lines=12):
    """失败时把远程服务日志的最后几行贴出来；读不到不算错。"""
    if sftp is None or not path:
        return ""
    try:
        with sftp.open(path, "rb") as fh:
            data = fh.read()
        txt = data.decode("utf-8", "replace").strip()
        if not txt:
            return ""
        tail = txt.splitlines()[-lines:]
        return "\n  Jetson 日志（%s）：\n    %s" % (posixpath.basename(path), "\n    ".join(tail))
    except Exception:
        return ""


def _chan_read_exact(chan, n):
    """从 SSH channel 的 stdout 读满 n 字节；通道关闭抛 EOFError，超时抛 socket.timeout。"""
    buf = bytearray()
    while len(buf) < n:
        chunk = chan.recv(n - len(buf))
        if not chunk:
            raise EOFError("远端关闭了通道")
        buf += chunk
    return bytes(buf)


def run_live(a):
    """实时模式：SSH 一次、常驻远端流服务、逐帧收发 PNG/检测结果，写 <out>\\dets_live。"""
    frames_dir = os.path.abspath(a.frames)
    out_dir = os.path.abspath(a.out)
    ldir = os.path.join(out_dir, "dets_live")
    os.makedirs(ldir, exist_ok=True)
    for fn in os.listdir(ldir):
        if fn.endswith((".json", ".tmp")):
            try:
                os.remove(os.path.join(ldir, fn))
            except OSError:
                pass

    detector_local = os.path.join(HERE, "owl_sim_detector.py")
    server_local = os.path.join(HERE, "owl_sim_stream_server.py")
    for p in (detector_local, server_local):
        if not os.path.isfile(p):
            _err("[owl_sim_bridge] 缺少 %s（和本脚本同目录）" % p)
            return 2
    password = _setting("RM_JETSON_PASSWORD")
    if not password:
        _err("[owl_sim_bridge] 没有找到 RM_JETSON_PASSWORD。先设置 Jetson 登录密码的环境变量（用户环境变量即可）："
             "\n    [Environment]::SetEnvironmentVariable('RM_JETSON_PASSWORD', '<密码>', 'User')"
             "\n  或在当前窗口 $env:RM_JETSON_PASSWORD='<密码>' 后重跑。")
        return 2
    host = a.host or _setting("RM_JETSON_HOST") or DEFAULT_HOST
    user = a.user or _setting("RM_JETSON_USER") or DEFAULT_USER
    try:
        import paramiko
    except Exception as e:
        _err("[owl_sim_bridge] 当前 Python 没有 paramiko（%s）。用 conda tts0 的 python 跑桥接，例如 "
             r"E:\anaconda\envs\tts0\python.exe" % e)
        return 2
    try:
        total_frames = int(os.environ.get("RM_SIM_LIVE_FRAMES", "0") or "0")
    except ValueError:
        total_frames = 0
    total_frames = max(0, total_frames)

    _say("[owl_sim_bridge] 实时模式：%s → Jetson %s@%s（%s）；首帧要等 SSH、引擎加载和 Blender 首次渲染"
         % (frames_dir, user, host, "跑满 %d 帧" % total_frames if total_frames > 0 else "一直跑到被停止"))
    t_launch = time.time()
    cli = None
    sftp = None
    chan = None
    rlog = None
    try:
        try:
            cli = paramiko.SSHClient()
            cli.set_missing_host_key_policy(paramiko.AutoAddPolicy())
            cli.connect(host, port=22, username=user, password=password, timeout=15,
                        banner_timeout=20, auth_timeout=20, allow_agent=False, look_for_keys=False)
            cli.get_transport().set_keepalive(15)
            sftp = cli.open_sftp()
        except Exception as e:
            raise _BridgeError("连不上 Jetson %s@%s：%s（检查板子是否开机/同网段，或用 --host 指定 IP；密码在 RM_JETSON_PASSWORD）"
                               % (user, host, e), 3)

        home = sftp.normalize(".")
        rdir = a.remote_dir
        if rdir == "~":
            rdir = home
        elif rdir.startswith("~/"):
            rdir = posixpath.join(home, rdir[2:])
        rdir = posixpath.normpath(rdir)
        try:
            sftp.stat(posixpath.join(rdir, "owl_targets.py"))
        except OSError:
            raise _BridgeError("Jetson 的 %s 里没有 owl_targets.py（用 --remote-dir 指定 OWL-ViT 运行目录）" % rdir, 3)
        engine = a.engine
        if not posixpath.isabs(engine):
            engine = posixpath.join(rdir, engine)
        try:
            sftp.stat(engine)
        except OSError:
            raise _BridgeError("Jetson 上找不到引擎 %s（用 --engine 指定，或确认 ~/owlvit 里有 encoder_512_fp16.engine）" % engine, 3)

        remote_detector = posixpath.join(rdir, "owl_sim_detector.py")
        remote_server = posixpath.join(rdir, "owl_sim_stream_server.py")
        try:
            sftp.put(detector_local, remote_detector)
            sftp.put(server_local, remote_server)
        except Exception as e:
            raise _BridgeError("上传检测脚本到 %s 失败：%s" % (rdir, e), 3)

        rlog = posixpath.join(rdir, "sim_stream_%d_%d.log" % (os.getpid(), int(time.time()) % 1000000))
        cmd = "cd %s && exec %s %s --target %s --engine %s --log-file %s 2> %s" % (
            shlex.quote(rdir), shlex.quote(a.remote_python), shlex.quote(remote_server),
            shlex.quote(a.target),
            shlex.quote(a.engine if not posixpath.isabs(a.engine) else engine),
            shlex.quote(rlog), shlex.quote(rlog))
        if a.conf is not None:
            cmd += " --conf %s" % shlex.quote(repr(float(a.conf)))
        if a.threshold is not None:
            cmd += " --threshold %s" % shlex.quote(repr(float(a.threshold)))
        if a.subpixel:
            cmd += " --subpixel"
        try:
            chan = cli.get_transport().open_session()
            chan.settimeout(a.reply_timeout)
            chan.exec_command(cmd)
        except Exception as e:
            raise _BridgeError("在 Jetson 上启动流服务失败：%s%s" % (e, _remote_log_tail(sftp, rlog)), 3)

        idx = 0
        n_targets = 0
        det_ms_all = []
        lat_ms_all = []
        t_first_png = None
        t_first_done = None
        while total_frames <= 0 or idx < total_frames:
            path = os.path.join(frames_dir, "frame_%06d.png" % idx)
            prev_len = None
            data = None
            mtime = None
            # 等这一帧 PNG 写完：直接读内容，连续两次长度相同且文件尾是 PNG 的 IEND 块。
            # 不能拿 os.stat 的大小当判据：Windows 上 Blender 还开着写句柄时目录里的 size 会滞后，
            # 而用 open 句柄读到的内容已经是完整 PNG（写了尾巴、size 还是旧的）。
            while True:
                if chan.exit_status_ready():
                    rc = chan.recv_exit_status()
                    raise _BridgeError("Jetson 流服务提前退出（exit %s，正在等第 %d 帧）%s"
                                       % (rc, idx, _remote_log_tail(sftp, rlog)), 4)
                try:
                    with open(path, "rb") as fh:
                        chunk = fh.read()
                except OSError:
                    chunk = None
                if chunk is not None and len(chunk) >= 32 and chunk.endswith(PNG_IEND):
                    if prev_len == len(chunk):
                        data = chunk
                        try:
                            mtime = os.stat(path).st_mtime
                        except OSError:
                            mtime = time.time()
                        break
                    prev_len = len(chunk)
                else:
                    prev_len = None
                time.sleep(0.002)
            t_png_ready = time.time()
            if t_first_png is None:
                t_first_png = t_png_ready
            t_send = time.time()
            try:
                chan.sendall(struct.pack(">II", idx, len(data)))
                chan.sendall(data)
                hdr = _chan_read_exact(chan, 4)
                (jlen,) = struct.unpack(">I", hdr)
                if jlen <= 0 or jlen > 8 * 1024 * 1024:
                    raise _BridgeError("第 %d 帧回包长度异常：%d 字节" % (idx, jlen), 4)
                payload = _chan_read_exact(chan, jlen)
            except _BridgeError:
                raise
            except (TimeoutError, socket.timeout):
                raise _BridgeError("Jetson 第 %d 帧 %.0f s 内没有回包（可加 --reply-timeout，或检查板子是否卡住）" % (idx, a.reply_timeout), 4)
            except (EOFError, OSError) as e:
                rc = chan.recv_exit_status() if chan.exit_status_ready() else "?"
                raise _BridgeError("Jetson 流通道在第 %d 帧中断（%s，exit=%s）%s"
                                   % (idx, e, rc, _remote_log_tail(sftp, rlog)), 4)
            t_recv = time.time()
            try:
                resp = json.loads(payload.decode("utf-8"))
            except Exception as e:
                raise _BridgeError("第 %d 帧回包不是合法 JSON：%s" % (idx, e), 4)
            if not isinstance(resp, dict) or int(resp.get("frame", -1)) != idx:
                raise _BridgeError("第 %d 帧回包帧号不对：%s" % (idx, resp.get("frame") if isinstance(resp, dict) else type(resp).__name__), 4)
            dets_raw = resp.get("detections")
            if not isinstance(dets_raw, list):
                raise _BridgeError("第 %d 帧回包缺少 detections 列表" % idx, 4)
            dets = []
            for d in dets_raw:
                try:
                    cs = d.get("corners")
                    if not isinstance(cs, (list, tuple)) or len(cs) != 4:
                        continue
                    pts = [[float(p[0]), float(p[1])] for p in cs]
                    dets.append({"corners": pts,
                                 "confidence": float(d.get("confidence", 1.0)),
                                 "class": str(d.get("class", "?"))})
                except Exception:
                    continue
            det_ms = float(resp.get("det_ms", (t_recv - t_send) * 1000.0))
            doc = {"frame": idx, "detections": dets, "det_ms": round(det_ms, 2)}
            if resp.get("error"):
                doc["error"] = str(resp.get("error"))
                _err("[owl_sim_bridge] 第 %d 帧 Jetson 检测报错，按空结果继续：%s" % (idx, doc["error"]))
            tmp = os.path.join(ldir, "frame_%06d.json.tmp" % idx)
            dst = os.path.join(ldir, "frame_%06d.json" % idx)
            try:
                with open(tmp, "w", encoding="utf-8") as fh:
                    json.dump(doc, fh, ensure_ascii=False, separators=(",", ":"))
                    fh.flush()
                    try:
                        os.fsync(fh.fileno())
                    except OSError:
                        pass
                os.replace(tmp, dst)
            except OSError as e:
                raise _BridgeError("写 %s 失败：%s" % (dst, e), 4)
            t_done = time.time()
            lat_ms = (t_done - mtime) * 1000.0
            n_targets += len(dets)
            det_ms_all.append(det_ms)
            lat_ms_all.append(lat_ms)
            if idx == 0:
                t_first_done = t_done
                avg_fps = 1.0 / max(1e-6, t_done - t_first_png)
                _say("[owl_sim_bridge] 首帧完成：frame 0，%d 目标，det %.1f ms，端到端 %.0f ms；启动到首帧 %.1f s（其中等 PNG 就绪 %.1f s），后续平均 %.1f fps"
                     % (len(dets), det_ms, lat_ms, t_done - t_launch, t_first_png - t_launch, avg_fps))
            elif idx % 30 == 0:
                avg_fps = (idx + 1) / max(1e-6, t_done - t_first_png)
                _say("[owl_sim_bridge] frame %d：%d 目标，det %.1f ms，端到端 %.0f ms，平均 %.1f fps"
                     % (idx, len(dets), det_ms, lat_ms, avg_fps))
            idx += 1

        # 有限帧跑完：给远端发 EOF 让它正常退出（会顺手删自己的日志），再关通道
        try:
            chan.shutdown_write()
            if chan.status_event.wait(3.0) and chan.exit_status_ready():
                rc = chan.recv_exit_status()
                if rc not in (0, None):
                    _err("[owl_sim_bridge] Jetson 流服务退出码 %s" % rc)
        except Exception:
            pass
        el = time.time() - (t_first_png or t_launch)
        avg_det = sum(det_ms_all) / max(1, len(det_ms_all))
        avg_lat = sum(lat_ms_all) / max(1, len(lat_ms_all))
        _say("[owl_sim_bridge] 实时结束：%d 帧，%d 目标；Jetson det 平均 %.1f ms，端到端平均 %.0f ms；首帧等到 %.1f s，平均 %.1f fps，总 %.1f s"
             % (idx, n_targets, avg_det, avg_lat, (t_first_done - t_launch) if t_first_done else -1.0,
                idx / max(1e-6, el), time.time() - t_launch))
        return 0
    except KeyboardInterrupt:
        _say("[owl_sim_bridge] 收到中断，关闭流通道让 Jetson 服务退出…")
        return 130
    except _BridgeError as e:
        _err("[owl_sim_bridge] 实时检测失败：%s" % e)
        return e.code
    except Exception as e:
        _err("[owl_sim_bridge] 实时检测失败：%s: %s%s" % (type(e).__name__, e, _remote_log_tail(sftp, rlog)))
        return 4
    finally:
        if chan is not None:
            try:
                chan.close()
            except Exception:
                pass
        if sftp is not None:
            if rlog:
                if a.keep_remote:
                    _say("[owl_sim_bridge] 保留远程日志：%s" % rlog)
                else:
                    for _ in range(5):
                        try:
                            sftp.remove(rlog)
                            break
                        except FileNotFoundError:
                            break
                        except OSError:
                            time.sleep(0.05)
            try:
                sftp.close()
            except Exception:
                pass
        if cli is not None:
            try:
                cli.close()
            except Exception:
                pass


def main(argv=None):
    ap = argparse.ArgumentParser(description="把 sim.py 的渲染帧送到 Jetson 跑 OWL-ViT 检测并取回 dets.json")
    ap.add_argument("--frames", required=True, help="sim.py 渲染的帧目录，由 --cmd 的 {frames} 替换")
    ap.add_argument("--out", required=True, help="sim.py 的输出目录，由 --cmd 的 {out} 替换；写 <out>/dets.json")
    ap.add_argument("--target", choices=["armor", "green_tape", "dot_matrix"], default="armor",
                    help="透传给 owl_sim_detector.py（默认 armor；仿真真值只有装甲板）")
    ap.add_argument("--conf", type=float, default=None,
                    help="精修置信度下限 0~1，透传给 owl_sim_detector.py（省略用它的默认 0.0）")
    ap.add_argument("--threshold", type=float, default=None,
                    help="OWL 提案阈值，透传给 owl_sim_detector.py（省略按 target 用默认值）")
    ap.add_argument("--engine", default=DEFAULT_ENGINE, help="Jetson 上的 TensorRT 引擎（默认 %s）" % DEFAULT_ENGINE)
    ap.add_argument("--subpixel", action="store_true", help="透传给 owl_sim_detector.py：精修走亚像素档")
    ap.add_argument("--host", default=None, help="Jetson IP；默认 RM_JETSON_HOST，再默认 %s" % DEFAULT_HOST)
    ap.add_argument("--user", default=None, help="SSH 用户；默认 RM_JETSON_USER，再默认 %s" % DEFAULT_USER)
    ap.add_argument("--remote-dir", default=DEFAULT_REMOTE_DIR,
                    help="Jetson 上的 owlvit 目录（含 owl_targets.py/owl_rt.py/target_refiner.py/引擎），默认 %s" % DEFAULT_REMOTE_DIR)
    ap.add_argument("--remote-python", default="python3", help="Jetson 上的 Python（默认 python3）")
    ap.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT, help="Jetson 检测超时秒（默认 %.0f）" % DEFAULT_TIMEOUT)
    ap.add_argument("--live", action="store_true",
                    help="实时流模式：常驻 SSH 通道逐帧收发（也认 sim.py --live 设的环境变量 RM_SIM_LIVE=1）")
    ap.add_argument("--reply-timeout", type=float, default=DEFAULT_REPLY_TIMEOUT,
                    help="实时模式单帧等 Jetson 回包的超时秒（默认 %.0f）" % DEFAULT_REPLY_TIMEOUT)
    ap.add_argument("--keep-remote", action="store_true", help="调试：保留远程临时目录不删")
    a = ap.parse_args(argv)
    if a.live or os.environ.get("RM_SIM_LIVE") == "1":
        return run_live(a)

    frames_dir = os.path.abspath(a.frames)
    out_dir = os.path.abspath(a.out)
    os.makedirs(out_dir, exist_ok=True)
    det_path = os.path.join(out_dir, "dets.json")
    part_path = det_path + ".part"
    for p in (det_path, part_path):
        try:
            os.remove(p)
        except OSError:
            pass

    # 先做本地检查，错误不发 SSH
    detector_local = os.path.join(HERE, "owl_sim_detector.py")
    if not os.path.isfile(detector_local):
        _err("[owl_sim_bridge] 缺少 %s（和本脚本同目录）" % detector_local)
        return 2
    frames = _local_frames(frames_dir) if os.path.isdir(frames_dir) else []
    if not frames:
        _err("[owl_sim_bridge] 帧目录里没有 frame_*.png：%s" % frames_dir)
        return 2

    password = _setting("RM_JETSON_PASSWORD")
    if not password:
        _err("[owl_sim_bridge] 没有找到 RM_JETSON_PASSWORD。先设置 Jetson 登录密码的环境变量（用户环境变量即可）："
             "\n    [Environment]::SetEnvironmentVariable('RM_JETSON_PASSWORD', '<密码>', 'User')"
             "\n  或在当前窗口 $env:RM_JETSON_PASSWORD='<密码>' 后重跑。")
        return 2
    host = a.host or _setting("RM_JETSON_HOST") or DEFAULT_HOST
    user = a.user or _setting("RM_JETSON_USER") or DEFAULT_USER

    try:
        import paramiko
    except Exception as e:
        _err("[owl_sim_bridge] 当前 Python 没有 paramiko（%s）。用 conda tts0 的 python 跑桥接，例如 "
             r"E:\anaconda\envs\tts0\python.exe" % e)
        return 2

    total_bytes = 0
    try:
        total_bytes = sum(os.path.getsize(os.path.join(frames_dir, fn)) for _i, fn in frames)
    except OSError:
        pass
    _say("[owl_sim_bridge] %d 帧（%.1f MB）→ Jetson %s@%s，先上传帧再检测…" % (
        len(frames), total_bytes / 1048576.0, user, host))

    t_start = time.time()
    cli = None
    sftp = None
    tmp = None
    static_tmp = None
    try:
        try:
            cli = paramiko.SSHClient()
            cli.set_missing_host_key_policy(paramiko.AutoAddPolicy())
            cli.connect(host, port=22, username=user, password=password, timeout=15,
                        banner_timeout=20, auth_timeout=20, allow_agent=False, look_for_keys=False)
            cli.get_transport().set_keepalive(15)
            sftp = cli.open_sftp()
        except Exception as e:
            _err("[owl_sim_bridge] 连不上 Jetson %s@%s：%s（检查板子是否开机/同网段，或用 --host 指定 IP；密码在 RM_JETSON_PASSWORD）"
                 % (user, host, e))
            return 3

        home = sftp.normalize(".")
        rdir = a.remote_dir
        if rdir == "~":
            rdir = home
        elif rdir.startswith("~/"):
            rdir = posixpath.join(home, rdir[2:])
        rdir = posixpath.normpath(rdir)
        try:
            sftp.stat(posixpath.join(rdir, "owl_targets.py"))
        except OSError:
            _err("[owl_sim_bridge] Jetson 的 %s 里没有 owl_targets.py（用 --remote-dir 指定 OWL-ViT 运行目录）" % rdir)
            return 3
        engine = a.engine
        if not posixpath.isabs(engine):
            engine = posixpath.join(rdir, engine)
        try:
            sftp.stat(engine)
        except OSError:
            _err("[owl_sim_bridge] Jetson 上找不到引擎 %s（用 --engine 指定，或确认 ~/owlvit 里有 encoder_512_fp16.engine）" % engine)
            return 3

        # 检测脚本每次覆盖上传，保证和仓库里的 pc\simulation\owl_sim_detector.py 一致
        remote_detector = posixpath.join(rdir, "owl_sim_detector.py")
        sftp.put(detector_local, remote_detector)

        tmp = posixpath.join(rdir, "sim_tmp_%d_%d" % (os.getpid(), int(time.time()) % 1000000))
        rframes = posixpath.join(tmp, "frames")
        rout = posixpath.join(tmp, "out")
        static_tmp = tmp
        for d in (tmp, rframes, rout):
            sftp.mkdir(d)

        t_up = time.time()
        for _i, fn in frames:
            sftp.put(os.path.join(frames_dir, fn), posixpath.join(rframes, fn))
        up_s = time.time() - t_up

        cmd = "cd %s && %s %s --frames %s --out %s --target %s --engine %s" % (
            shlex.quote(rdir), shlex.quote(a.remote_python), shlex.quote(remote_detector),
            shlex.quote(rframes), shlex.quote(rout), shlex.quote(a.target), shlex.quote(a.engine if not posixpath.isabs(a.engine) else engine))
        if a.conf is not None:
            cmd += " --conf %s" % shlex.quote(repr(float(a.conf)))
        if a.threshold is not None:
            cmd += " --threshold %s" % shlex.quote(repr(float(a.threshold)))
        if a.subpixel:
            cmd += " --subpixel"

        t_det = time.time()
        try:
            rc, out_b, err_b = _run_remote(cli, cmd, a.timeout)
        except TimeoutError as e:
            _err("[owl_sim_bridge] %s（--timeout %.0f；可以调大，或减少 --frames/--batch）" % (e, a.timeout))
            return 4
        det_s = time.time() - t_det
        out_txt = out_b.decode("utf-8", "replace").strip()
        err_txt = err_b.decode("utf-8", "replace").strip()
        if out_txt:
            _say(out_txt)
        if err_txt and rc == 0:
            _err(err_txt)
        if rc != 0:
            _err("[owl_sim_bridge] Jetson 检测失败（exit %d）%s" % (rc, (":\n" + err_txt) if err_txt else ""))
            return 4

        remote_dets = posixpath.join(rout, "dets.json")
        t_down = time.time()
        try:
            sftp.get(remote_dets, part_path)
        except Exception as e:
            _err("[owl_sim_bridge] 取回 %s 失败：%s" % (remote_dets, e))
            return 4
        down_s = time.time() - t_down

        # 校验后再落到 <out>\dets.json，sim.py 只会在文件存在时读它
        try:
            with open(part_path, encoding="utf-8") as fh:
                doc = json.load(fh)
            fl = doc.get("frames")
            if not isinstance(fl, list):
                raise ValueError("缺少 frames 列表")
            n_det = 0
            seen = set()
            for fr in fl:
                if not isinstance(fr, dict) or not isinstance(fr.get("detections", []), list):
                    raise ValueError("帧条目格式不对")
                seen.add(int(fr.get("frame", 0)))
                n_det += len(fr.get("detections", []))
            if len(seen) != len(frames):
                raise ValueError("返回 %d 帧，上传了 %d 帧" % (len(seen), len(frames)))
            os.replace(part_path, det_path)
        except Exception as e:
            _err("[owl_sim_bridge] dets.json 校验失败：%s" % e)
            return 5

        _say("[owl_sim_bridge] 完成：%d 帧 → %d 个检测；上传 %.1f s，检测 %.1f s，下载 %.1f s，总 %.1f s → %s" % (
            len(frames), n_det, up_s, det_s, down_s, time.time() - t_start, det_path))
        return 0
    finally:
        if sftp is not None:
            if tmp is not None and not a.keep_remote:
                try:
                    _rmtree(sftp, tmp)
                except Exception as e:
                    _err("[owl_sim_bridge] 清理远程临时目录失败（%s）：%s" % (tmp, e))
            elif static_tmp is not None and a.keep_remote:
                _say("[owl_sim_bridge] 保留远程目录：%s" % static_tmp)
            try:
                sftp.close()
            except Exception:
                pass
        if cli is not None:
            try:
                cli.close()
            except Exception:
                pass


if __name__ == "__main__":
    sys.exit(main())
