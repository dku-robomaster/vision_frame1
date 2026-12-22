"""build_engine_jetson.py —— 把 pc\\models\\best.onnx 传上 Jetson，用 trtexec 编成 .engine。

这一步验证的不是「导出格式对不对」，而是**这份 ONNX 在目标设备上到底能不能编、跑多快**。
ONNX 只是中间格式；TensorRT 会把算子针对这块芯片重新排版融合，并且和芯片型号绑定，
所以必须在 Jetson 上就地编译、不能从 PC 拷 .engine 过去。

流程：
    ① sftp 上传 best.onnx → ~/rm_vision/
    ② trtexec --fp16 编 engine（工作区限 1 GB：这块板 swap 为 0，不能让它吃满内存）
    ③ 打印 engine 大小、GPU 计算耗时（mean/median/p90）、吞吐
    ④ 把 engine 拉回 PC 一份留档（可选）

用法：
    python pc\\deploy\\build_engine_jetson.py
    python pc\\deploy\\build_engine_jetson.py --fp32          # 先试 FP32 排查精度问题
    python pc\\deploy\\build_engine_jetson.py --no-download  # 不下回 PC
"""

import argparse
import os
import re
import sys

HOST = "10.203.22.175"
USER = "robomaster"
PASSWORD = os.environ.get("RM_JETSON_PASSWORD", "")
REMOTE_DIR = "rm_vision"

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))


def run(cli, cmd, timeout=1800, echo=True):
    _in, out, err = cli.exec_command(cmd, timeout=timeout)
    text = out.read().decode("utf-8", "replace") + err.read().decode("utf-8", "replace")
    if echo:
        for line in text.splitlines():
            print("   " + line)
    return text


def main():
    ap = argparse.ArgumentParser(description="在 Jetson 上编译 TensorRT engine")
    ap.add_argument("--host", default=HOST)
    ap.add_argument("--user", default=USER)
    ap.add_argument("--password", default=PASSWORD)
    ap.add_argument("--onnx", default=os.path.join(ROOT, "pc", "models", "best.onnx"))
    ap.add_argument("--fp32", action="store_true", help="用 FP32（默认 FP16）")
    ap.add_argument("--workspace", type=int, default=1024, help="工作区 MB，默认 1024")
    ap.add_argument("--no-download", action="store_true")
    args = ap.parse_args()

    if not args.password:
        print("[error] 未设置 Jetson 登录密码：先设置环境变量 RM_JETSON_PASSWORD，或临时使用 --password")
        return 1
    if not os.path.exists(args.onnx):
        print("[error] 找不到 %s（先跑 pc\\models\\export_onnx.py）" % args.onnx)
        return 1

    import paramiko

    cli = paramiko.SSHClient()
    cli.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    print("[连接] %s@%s ..." % (args.user, args.host))
    cli.connect(args.host, username=args.user, password=args.password,
                timeout=20, allow_agent=False, look_for_keys=False)
    print("[ok]\n")

    name = os.path.basename(args.onnx)
    prec = "fp32" if args.fp32 else "fp16"
    engine = "best_%s.engine" % prec

    print("[1/4] 建目录并上传")
    run(cli, "mkdir -p ~/%s" % REMOTE_DIR)
    sftp = cli.open_sftp()
    remote_onnx = "%s/%s" % (REMOTE_DIR, name)
    print("   %s -> ~/%s (%.1f MB)" % (name, remote_onnx,
                                       os.path.getsize(args.onnx) / 1e6))
    sftp.put(args.onnx, remote_onnx)
    try:
        print("   远端大小：%.2f MB" % (sftp.stat(remote_onnx).st_size / 1e6))
    except Exception:                                 # noqa: BLE001
        pass

    print("\n[2/4] trtexec 编译（%s，工作区 %d MB）" % (prec.upper(), args.workspace))
    flag = "" if args.fp32 else "--fp16 "
    cmd = ("cd ~/%s && /usr/src/tensorrt/bin/trtexec "
           "--onnx=%s %s--saveEngine=%s "
           "--memPoolSize=workspace:%d "
           "--warmUp=500 --iterations=200 2>&1 | tail -60"
           % (REMOTE_DIR, name, flag, engine, args.workspace))
    out = run(cli, cmd, timeout=1800)

    print("\n[3/4] 解析结果")
    ok = ("Engine saved" in out) or ("PASSED" in out) or ("%s" % engine in out)
    m = re.findall(r"GPU Compute Time: min = ([\d.]+) ms, max = ([\d.]+) ms, mean = ([\d.]+) ms, median = ([\d.]+) ms, percentile\(95%\) = ([\d.]+) ms, percentile\(99%\) = ([\d.]+) ms",
                   out)
    if m:
        v = [float(x) for x in m[-1]]
        print("   GPU 计算耗时：mean %.2f ms  median %.2f ms  p95 %.2f ms  p99 %.2f ms"
              % (v[2], v[3], v[4], v[5]))
        print("   折算吞吐：约 %.1f fps（仅推理，不含取图/预处理/后处理）" % (1000.0 / max(v[3], 1e-6)))
    tp = re.findall(r"Throughput: ([\d.]+) qps", out)
    if tp:
        print("   trtexec 吞吐：%s qps" % tp[-1])
    try:
        sz = sftp.stat("%s/%s" % (REMOTE_DIR, engine)).st_size / 1e6
        print("   engine 大小：%.1f MB（%s）" % (sz, "FP32" if args.fp32 else "FP16"))
    except Exception:                                 # noqa: BLE001
        print("   [warn] 没找到 engine，编译可能失败")
    print("   → %s" % ("编译成功" if ok else "没检测到成功标志，检查上面日志"))

    print("\n[4/4] 留档")
    local_engine = os.path.join(ROOT, "jetson", "models", engine)
    if ok and not args.no_download:
        try:
            sftp.get("%s/%s" % (REMOTE_DIR, engine), local_engine)
            print("   已拉回 PC：%s (%.1f MB)" % (local_engine,
                                                 os.path.getsize(local_engine) / 1e6))
            print("   ⚠ .engine 与 Jetson 的 TensorRT 版本/芯片绑定，"
                  "PC 上没有 TensorRT 就跑不了，只作留档与版本追溯")
        except Exception as e:                        # noqa: BLE001
            print("   [warn] 拉回失败：%s" % e)
    sftp.close()
    cli.close()
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
