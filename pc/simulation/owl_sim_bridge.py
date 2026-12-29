#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""PC 侧桥接：sim.py --cmd 调本脚本，把一批渲染帧送到 Jetson 上跑 OWL-ViT 检测，取回 dets.json。

    python pc\\simulation\\sim.py --frames 20 --batch 20 --fast ^
      --cmd "python pc\\simulation\\owl_sim_bridge.py --frames {frames} --out {out}"

流程：上传本目录的 owl_sim_detector.py 到 Jetson 的 owlvit 目录（默认 ~/owlvit）→ 把这批
frame_*.png 传到 ~/owlvit/sim_tmp_<pid>_<ts>/frames → 在板子上逐帧检测 →
把 sim_tmp.../out/dets.json 拉回 <out>\\dets.json → 删掉远程临时目录。

只用标准库 + paramiko；密码从环境变量 RM_JETSON_PASSWORD 读，当前进程没有时读 Windows 用户环境变量。
成功时写 <out>\\dets.json 并返回 0；失败时打印原因、不写 dets.json（并删掉旧文件，避免仿真读到上一轮的）。
"""
import argparse
import json
import os
import posixpath
import shlex
import stat
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_HOST = "10.203.55.231"
DEFAULT_USER = "robomaster"
DEFAULT_REMOTE_DIR = "~/owlvit"
DEFAULT_ENGINE = "encoder_512_fp16.engine"
DEFAULT_TIMEOUT = 600.0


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


def main(argv=None):
    ap = argparse.ArgumentParser(description="把 sim.py 的渲染帧送到 Jetson 跑 OWL-ViT 检测并取回 dets.json")
    ap.add_argument("--frames", required=True, help="sim.py 渲染的帧目录，由 --cmd 的 {frames} 替换")
    ap.add_argument("--out", required=True, help="sim.py 的输出目录，由 --cmd 的 {out} 替换；写 <out>/dets.json")
    ap.add_argument("--target", choices=["armor", "black_rect", "dot_matrix"], default="armor",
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
    ap.add_argument("--keep-remote", action="store_true", help="调试：保留远程临时目录不删")
    a = ap.parse_args(argv)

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
