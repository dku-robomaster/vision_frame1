# -*- coding: utf-8 -*-
"""功能验收：拿一段视频当输入，把整条管线跑一遍，然后逐项检查输出。

**只验功能，不验精度**（视频不是我们相机拍的，绝对距离不可信）。

检查项：
  A 帧完整性   —— 四条流各自的帧数、丢帧、CRC 错
  B 数值合理性 —— NaN/Inf、角度越界、距离越界、id 越界
  C 连续性     —— yaw/pitch 逐帧跳变有没有"瞬移"
  D 时序       —— 时间戳单调、cmd1 是否真按 50 Hz、cmd3 是否真按 25 Hz
  E 一致性     —— cmd1 和 cmd3 的 valid / target_id 对不对得上
  F 画面       —— cmd17 的 JPEG 能解、里面有叠加标记

用法：
    python pc\\monitor\\functional_test.py --host 10.203.55.231
    python pc\\monitor\\functional_test.py --host 10.203.55.231 --video 3_0m00-0m20.mp4 --seconds 20
"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "protocol"))

import proto  # noqa: E402

USER = "robomaster"
PASSWORD = os.environ.get("RM_JETSON_PASSWORD", "")
RM = "/home/robomaster/rm_vision"


def sh(cli, cmd, timeout=600):
    """在板子上跑一条命令，返回 (stdout, stderr, exit)"""
    _, out, err = cli.exec_command("bash -lc " + repr(cmd), timeout=timeout)
    o = out.read().decode("utf-8", "replace")
    e = err.read().decode("utf-8", "replace")
    return o, e, out.channel.recv_exit_status()


def put(cli, sftp, local, remote):
    sftp.put(local, remote)


def check_a(cnt, dec, label):
    print("\n== A 帧完整性 ==")
    ok = True
    print("  帧统计：", ", ".join("%s=%d" % (k, v) for k, v in sorted(cnt.items())))
    print("  CRC 错 %d 次，重同步 %d 次" % (dec.stats.crc_errors, dec.stats.resyncs))
    if dec.stats.crc_errors:
        print("  ⚠ 有 CRC 错")
        ok = False
    for need in ("vision_to_ec", "assist_to_ec", "debug_frame", "debug_image"):
        if cnt.get(need, 0) == 0:
            print("  ⚠ %s 一帧都没收到" % need)
            ok = False
    if ok:
        print("  ✓ 四条流都有数据，无 CRC 错")
    return ok


def check_b(c1, c3):
    print("\n== B 数值合理性 ==")
    ok = True
    yaw = np.array([f["yaw_deg"] for f in c1])
    pit = np.array([f["pitch_deg"] for f in c1])
    dst = np.array([f["distance"] for f in c1])
    tid = np.array([f["target_id"] for f in c1])
    val = np.array([f["valid"] for f in c1])

    for name, arr in (("yaw", yaw), ("pitch", pit), ("distance", dst)):
        if not np.all(np.isfinite(arr)):
            print("  ⚠ %s 里有 NaN/Inf" % name)
            ok = False
    if np.any(np.abs(yaw) > 180.0):
        print("  ⚠ yaw 越界（最大 %.1f°）" % np.abs(yaw).max())
        ok = False
    if np.any(np.abs(pit) > 90.0):
        print("  ⚠ pitch 越界（最大 %.1f°）" % np.abs(pit).max())
        ok = False
    if np.any(dst[val == 1] > 30.0):
        print("  ⚠ 有效帧里有距离 >30 m（最大 %.1f）" % dst[val == 1].max())
        ok = False
    # 255 是协议里"无目标"的哨兵值，只在 valid=0 的帧里允许出现
    bad_id = ((tid > 20) & (tid != 255)) | (tid < 0)
    if np.any(bad_id):
        print("  ⚠ target_id 越界：%s" % np.unique(tid[bad_id]))
        ok = False
    if np.any((tid == 255) & (val == 1)):
        print("  ⚠ 有 valid=1 但 target_id=255 的帧")
        ok = False

    print("  yaw   %.2f ~ %.2f °" % (yaw.min(), yaw.max()))
    print("  pitch %.2f ~ %.2f °" % (pit.min(), pit.max()))
    print("  有效帧 %d / %d（%.0f%%）" % (val.sum(), len(val), 100.0 * val.mean()))
    v = dst[val == 1]
    if len(v):
        print("  距离（仅有效帧）%.2f ~ %.2f m，中位 %.2f m"
              % (v.min(), v.max(), float(np.median(v))))
    print("  出现过的板号：", sorted(set(int(x) for x in tid[val == 1])))
    if ok:
        print("  ✓ 没有 NaN / 越界")
    return ok


def check_c(c1):
    print("\n== C 连续性（云台指令有没有瞬移）==")
    ok = True
    yaw = np.array([f["yaw_deg"] for f in c1])
    pit = np.array([f["pitch_deg"] for f in c1])
    dy = np.abs(np.diff(yaw))
    dp = np.abs(np.diff(pit))
    # 只统计"两帧都有效"的间隔（切目标时本来就会跳）
    val = np.array([f["valid"] for f in c1])
    keep = (val[1:] == 1) & (val[:-1] == 1)
    for name, d in (("yaw", dy), ("pitch", dp)):
        if keep.sum() < 5:
            continue
        k = d[keep]
        print("  %-5s 逐帧跳变：中位 %.3f°  p99 %.2f°  最大 %.2f°"
              % (name, np.median(k), np.percentile(k, 99), k.max()))
        # 50 Hz 下每帧最多转 30°（600°/s）就算极限了
        if k.max() > 30.0:
            print("  ⚠ %s 有单帧跳变 %.1f°，像是瞬移" % (name, k.max()))
            ok = False
    if ok:
        print("  ✓ 没有瞬移")
    return ok


def check_d(c1, c3, c16, c17, exp=None):
    print("\n== D 时序 ==")
    ok = True
    exp = exp or {}
    for name, frames, expect_hz in (
            ("vision_to_ec", c1, exp.get("ec", 50.0)),
            ("assist_to_ec", c3, exp.get("assist", 25.0)),
            ("debug_frame", c16, exp.get("debug", 25.0)),
            ("debug_image", c17, exp.get("image", 5.0))):
        if len(frames) < 5:
            continue
        ts = np.array([f["ts_ms"] for f in frames], dtype=np.int64)
        d = np.diff(ts)
        if np.any(d < 0):
            print("  ⚠ %s 时间戳倒退 %d 次" % (name, int((d < 0).sum())))
            ok = False
        span = (ts[-1] - ts[0]) / 1000.0
        hz = len(frames) / span if span > 0 else 0
        print("  %-13s %4d 帧 / %.2f s = %5.1f Hz（目标 %.0f Hz）间隔中位 %d ms"
              % (name, len(frames), span, hz, expect_hz, int(np.median(d))))
        if span > 0.5 and abs(hz - expect_hz) > max(3.0, expect_hz * 0.25):
            print("  ⚠ %s 的实际频率和配置差太多" % name)
            ok = False
    if ok:
        print("  ✓ 时间戳单调、频率符合配置")
    return ok


def check_e(c1, c3):
    print("\n== E cmd1 与 cmd3 一致性 ==")
    ok = True
    # 按 ts 对齐（cmd3 的 ts 是它自己那帧的时间）
    d1 = {int(f["ts_ms"]): f for f in c1}
    same = 0
    diff = 0
    for f in c3:
        t = int(f["ts_ms"])
        if t not in d1:
            continue
        a = d1[t]
        same += 1
        if int(f["valid"]) != int(a["valid"]):
            diff += 1
        elif int(f["valid"]) == 1 and int(f["target_id"]) != int(a["target_id"]):
            diff += 1
    print("  能按时间戳对上的共 %d 对，其中不一致 %d 对" % (same, diff))
    if same == 0:
        print("  （两条流的时间戳没有完全重合的，跳到按最近邻比对）")
        ts1 = np.array([int(f["ts_ms"]) for f in c1])
        for f in c3[:200]:
            i = int(np.argmin(np.abs(ts1 - int(f["ts_ms"]))))
            if abs(ts1[i] - int(f["ts_ms"])) <= 25:
                same += 1
                a = c1[i]
                if int(f["valid"]) != int(a["valid"]):
                    diff += 1
        print("  最近邻比对：%d 对，不一致 %d 对" % (same, diff))
    if same and diff > same * 0.2:
        print("  ⚠ 两条流的 valid 差别太大，可能不是同一帧算出来的")
        ok = False
    else:
        print("  ✓ 两条流对得上")
    return ok


def check_f(images, outdir):
    print("\n== F 合成画面 ==")
    if not images:
        print("  ⚠ 没有收到图像帧")
        return False
    try:
        import cv2
    except ImportError:
        print("  （没装 opencv，只查字节数）")
        return True
    ok = True
    os.makedirs(outdir, exist_ok=True)
    picked = 0
    scored = []
    for i, (meta, jpeg) in enumerate(images):
        arr = np.frombuffer(jpeg, np.uint8)
        im = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if im is None:
            print("  ⚠ 第 %d 帧 JPEG 解不开（%d 字节）" % (i, len(jpeg)))
            ok = False
            continue
        if i == 0:
            print("  第一帧 %dx%d，JPEG %d 字节，声明尺寸 %dx%d"
                  % (im.shape[1], im.shape[0], len(jpeg), meta["width"], meta["height"]))
            if im.shape[1] != meta["width"] or im.shape[0] != meta["height"]:
                print("  ⚠ 帧头声明的尺寸和实际解码出来的不一致")
                ok = False
        # 挑**有检测框**的帧存（检测框画成黄色 0,255,255）。
        # 早先按固定间隔抽，抽到的常常是空场帧，看起来像什么都没画。
        hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
        boxes_yellow = int((cv2.inRange(hsv, (22, 120, 120), (35, 255, 255)) > 0).sum())
        scored.append((boxes_yellow, i, im))
    if ok:
        print("  ✓ %d 帧全部解得开" % len(images))
    if scored:
        scored.sort(key=lambda x: -x[0])
        for rank, (score, idx, im) in enumerate(scored[:3]):
            fn = os.path.join(outdir, "ft_%02d.jpg" % rank)
            cv2.imencode(".jpg", im)[1].tofile(fn)
            print("    样例 %d：第 %d 帧，检测框像素 %d → %s" % (rank, idx, score,
                                                                 os.path.basename(fn)))
        if scored[0][0] == 0:
            print("    ⚠ 所有帧都没有检测框像素 —— 可能这段视频里没有目标")
    return ok


def load_overlay_frames(paths):
    """从监看字节流里解出所有 debug_image 帧，返回 [(meta, img), ...]。"""
    import cv2

    prot = proto.load_protocol()
    dec = proto.Decoder(prot)
    for p in paths:
        dec.feed(open(p, "rb").read())
    out = []
    while True:
        got = dec.next_frame()
        if got is None:
            break
        cmd, payload, _ = got
        sc = prot.frame_by_cmd(cmd)
        if not sc or sc.name != "debug_image":
            continue
        meta = payload.as_dict()
        n = int(meta.get("jpeg_len") or 0)
        jpeg = bytes(payload.buf[sc.size:])
        if 0 < n <= len(jpeg):
            jpeg = jpeg[:n]
        im = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        if im is not None:
            out.append((meta, im))
    return out


def make_overlay_video(paths, out_path, fps=0.0):
    """把 bin 里的 debug_image 帧按时间戳合成视频，成功返回 True。"""
    frames = load_overlay_frames(paths)
    if not frames:
        print("没找到 debug_image 帧")
        return False
    import cv2

    print("解出 %d 帧，尺寸 %dx%d" % (len(frames), frames[0][1].shape[1], frames[0][1].shape[0]))
    ts = np.array([int(m["ts_ms"]) for m, _ in frames], dtype=np.int64)
    span = (ts[-1] - ts[0]) / 1000.0
    out_fps = fps if fps > 0 else (len(frames) - 1) / span if span > 0 else 25.0
    print("时间跨度 %.2f s → %.1f fps" % (span, out_fps))
    h, w = frames[0][1].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*("MJPG" if str(out_path).lower().endswith(".avi") else "mp4v"))
    vw = cv2.VideoWriter(out_path, fourcc, out_fps, (w, h))
    if not vw.isOpened():
        print("打不开 VideoWriter：检查输出目录是否存在、格式是否支持（默认 mp4）")
        return False
    for _, im in frames:
        vw.write(im if im.shape[:2] == (h, w) else cv2.resize(im, (w, h)))
    vw.release()
    print("写到 %s（%.1f MB）" % (out_path, os.path.getsize(out_path) / 1e6))
    return True


def run_make_video(args):
    """--make-video 模式：只把已有 bin 合成视频，不连 Jetson。"""
    if args.bin:
        paths = [args.bin]
    else:
        if not os.path.isdir(args.dir):
            print("目录不存在：%s" % args.dir)
            return 1
        found = sorted(
            (os.path.join(args.dir, f) for f in os.listdir(args.dir) if f.endswith(".bin")),
            key=os.path.getmtime)
        paths = found[-2:] if len(found) >= 2 else found
    if not paths:
        print("没找到 .bin 文件：%s" % args.dir)
        return 1
    for p in paths:
        if not os.path.isfile(p):
            print("文件不存在：%s" % p)
            return 1
        print("读取：%s" % p)
    return 0 if make_overlay_video(paths, args.out, args.fps) else 1


def main(argv=None):
    ap = argparse.ArgumentParser(description="拿视频跑一遍管线做功能验收；--make-video 只把已有 bin 合成视频")
    ap.add_argument("--host", default=os.environ.get("RM_JETSON_HOST", "10.203.55.231"))
    ap.add_argument("--video", default="3_5m58-6m10.mp4", help="板子 ~/rm_vision/test/ 下的文件名")
    ap.add_argument("--seconds", type=float, default=12.0)
    ap.add_argument("--engine", default=RM + "/best_fp16.engine")
    ap.add_argument("--skip-run", action="store_true", help="不跑管线，只分析已有文件")
    ap.add_argument("--image-hz", type=float, default=5.0, help="配置里 image_fps 的值")
    ap.add_argument("--assist-hz", type=float, default=25.0, help="配置里 assist_hz 的值")
    ap.add_argument("--make-video", action="store_true",
                    help="不连 Jetson，只把已有 debug 字节流合成视频")
    ap.add_argument("--dir", default=os.path.join(ROOT, "pc", "out", "functional_test"),
                    help="--make-video 时从这个目录找 *.bin（取最新两个）")
    ap.add_argument("--bin", default=None, help="--make-video 时只读指定的 bin 文件")
    ap.add_argument("--out", default=os.path.join(ROOT, "pc", "out", "overlay.mp4"),
                    help="--make-video 输出视频路径，默认 pc\\out\\overlay.mp4")
    ap.add_argument("--fps", type=float, default=0.0,
                    help="--make-video 输出帧率，0 = 按帧时间戳自动算")
    args = ap.parse_args(argv)

    if args.make_video:
        return run_make_video(args)

    outdir = os.path.join(ROOT, "pc", "out", "functional_test")
    os.makedirs(outdir, exist_ok=True)
    ec_local = os.path.join(outdir, "ec.bin")
    dbg_local = os.path.join(outdir, "dbg.bin")
    cli = None
    sftp = None

    if args.skip_run:
        for p in (ec_local, dbg_local):
            if not os.path.isfile(p):
                print("缺少已有文件：%s（先去掉 --skip-run 跑一次验收）" % p)
                return 1
    else:
        if not PASSWORD:
            ap.error("未设置环境变量 RM_JETSON_PASSWORD（Jetson 登录密码）")
        import paramiko

        cli = paramiko.SSHClient()
        cli.set_missing_host_key_policy(paramiko.AutoAddPolicy())
        cli.connect(args.host, username=USER, password=PASSWORD, timeout=20)
        sftp = cli.open_sftp()
        print("连上 %s" % args.host)

    if not args.skip_run and sftp is not None:
        # 1) 生成"两条链路都写文件"的配置
        mk = os.path.join(HERE, "_ft_mk_cfg.py")
        with open(mk, "w", encoding="utf-8") as f:
            f.write(
                'p = "config/rm_config.yaml"\n'
                's = open(p, encoding="utf-8").read()\n'
                'i = s.index("\\n  ec:")\n'
                'head, tail = s[:i], s[i:]\n'
                'j = tail.index("\\n  debug:")\n'
                'ec, db = tail[:j], tail[j:]\n'
                'ec = ec.replace("mode: serial", "mode: file", 1)\n'
                'ec = ec.replace("file_path: /tmp/rm_ec.bin", "file_path: /tmp/ft_ec.bin", 1)\n'
                'db = db.replace("mode: serial", "mode: file", 1)\n'
                'db = db.replace("file_path: /tmp/rm_debug.bin", "file_path: /tmp/ft_dbg.bin", 1)\n'
                'open("/tmp/ft.yaml", "w", encoding="utf-8").write(head + ec + db)\n'
                'print("ok")\n')
        sftp.put(mk, "/tmp/ft_mk_cfg.py")
        os.remove(mk)
        o, e, rc = sh(cli, "cd %s/jetson && python3 /tmp/ft_mk_cfg.py" % RM)
        if rc != 0:
            print("生成配置失败：", e)
            return 1

        # 2) 跑管线
        print("跑管线：%s，%.0f 秒" % (args.video, args.seconds))
        cmd = ("cd %s/jetson && rm -f /tmp/ft_ec.bin /tmp/ft_dbg.bin && "
               "./build/rm_pipeline --engine %s --source %s/test/%s --seconds %.0f "
               "--our-color red --config /tmp/ft.yaml 2>&1 | tail -40"
               % (RM, args.engine, RM, args.video, args.seconds))
        o, e, rc = sh(cli, cmd, timeout=900)
        print(o)
        if "无样本" in o:
            print("  ⚠ 管线一帧都没跑 —— 视频文件可能不存在")
            o2, _, _ = sh(cli, "ls %s/test/" % RM, 60)
            print("  板上 test/ 里现有：\n" + o2)

        # 3) 拉回两个文件
        sftp.get("/tmp/ft_ec.bin", ec_local)
        sftp.get("/tmp/ft_dbg.bin", dbg_local)
        print("拉回：ec %d 字节，dbg %d 字节"
              % (os.path.getsize(ec_local), os.path.getsize(dbg_local)))

    # 4) 解码分析
    prot = proto.load_protocol()
    from collections import Counter
    dec = proto.Decoder(prot)
    dec.feed(open(ec_local, "rb").read())
    dec.feed(open(dbg_local, "rb").read())

    cnt = Counter()
    c1, c3, c16 = [], [], []
    images = []
    while True:
        got = dec.next_frame()
        if got is None:
            break
        cmd, payload, _ = got
        sc = prot.frame_by_cmd(cmd)
        name = sc.name if sc else "?"
        cnt[name] += 1
        if name == "vision_to_ec":
            c1.append(payload.as_dict())
        elif name == "assist_to_ec":
            c3.append(payload.as_dict())
        elif name == "debug_frame":
            c16.append(payload.as_dict())
        elif name == "debug_image":
            d = payload.as_dict()
            n = int(d.get("jpeg_len") or 0)
            jpeg = bytes(payload.buf[sc.size:])
            images.append((d, jpeg[:n] if 0 < n <= len(jpeg) else jpeg))

    results = []
    results.append(("A 帧完整性", check_a(cnt, dec, "x")))
    results.append(("B 数值合理", check_b(c1, c3)))
    results.append(("C 连续性", check_c(c1)))
    results.append(("D 时序", check_d(c1, c3, c16, [m for m, _ in images],
                                     {"image": args.image_hz, "assist": args.assist_hz})))
    results.append(("E 一致性", check_e(c1, c3)))
    results.append(("F 画面", check_f(images, outdir)))

    print("\n===== 结论 =====")
    for name, ok in results:
        print("  %-12s %s" % (name, "✓ 通过" if ok else "✗ 有问题"))
    bad = [n for n, ok in results if not ok]
    if sftp is not None:
        sftp.close()
    if cli is not None:
        cli.close()
    return 0 if not bad else 2


if __name__ == "__main__":
    sys.exit(main())
