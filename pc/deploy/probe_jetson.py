"""probe_jetson.py —— 连 Jetson 摸环境（只跑只读命令，不改它）。

P3/P4 要用到的信息都在这里：
    芯片、JetPack/L4T、CUDA、TensorRT、Python、磁盘、内存、当前功耗模式、
    有没有 python3-dev / pycuda / torch、trtexec 在哪。

用法：
    python pc\\deploy\\probe_jetson.py
    python pc\\deploy\\probe_jetson.py --host 10.203.22.175 --user robomaster
"""

import argparse
import os
import sys

HOST = "10.203.22.175"
USER = "robomaster"
PASSWORD = os.environ.get("RM_JETSON_PASSWORD", "")

CMDS = [
    ("主机名 / 内核", "uname -a"),
    ("L4T / JetPack", "cat /etc/nv_tegra_release 2>/dev/null || cat /etc/nv_tegra_release 2>/dev/null; "
                      "dpkg-query -W -f='${Package} ${Version}\\n' nvidia-l4t-core 2>/dev/null"),
    ("机型", "cat /proc/device-tree/model 2>/dev/null; echo"),
    ("CUDA", "nvcc --version 2>/dev/null | tail -3 || echo 'no nvcc'; ls /usr/local/cuda*/version 2>/dev/null"),
    ("TensorRT", "dpkg-query -W -f='${Package} ${Version}\\n' '*tensorrt*' 2>/dev/null | head -8; "
                 "ls /usr/src/tensorrt/bin/trtexec 2>/dev/null || which trtexec || echo 'trtexec 没在默认路径'"),
    ("Python", "python3 --version; python3 -c 'import tensorrt as t; print(\"tensorrt\", t.__version__)' "
               "2>/dev/null || echo 'python3 里没有 tensorrt 包'"),
    ("torch / onnxruntime", "python3 -c 'import torch;print(\"torch\", torch.__version__, torch.cuda.is_available())' "
                            "2>/dev/null || echo '没装 torch'; "
                            "python3 -c 'import onnxruntime;print(\"ort\", onnxruntime.__version__)' "
                            "2>/dev/null || echo '没装 onnxruntime'"),
    ("内存", "free -h"),
    ("磁盘", "df -h / | tail -2"),
    ("功耗模式", "sudo -n nvpmodel -q 2>/dev/null || nvpmodel -q 2>/dev/null || echo '需要权限，跳过'"),
    ("时钟", "sudo -n jetson_clocks --show 2>/dev/null | head -6 || echo '需要权限，跳过'"),
    ("USB 摄像头", "ls /dev/video* 2>/dev/null || echo '没有 /dev/video* 设备'"),
    ("用户组", "id"),
]


def main():
    ap = argparse.ArgumentParser(description="探测 Jetson 环境")
    ap.add_argument("--host", default=HOST)
    ap.add_argument("--user", default=USER)
    ap.add_argument("--password", default=PASSWORD)
    ap.add_argument("--timeout", type=float, default=20.0)
    args = ap.parse_args()

    if not args.password:
        print("[error] 未设置 Jetson 登录密码：先设置环境变量 RM_JETSON_PASSWORD，或临时使用 --password")
        return 1

    import paramiko

    cli = paramiko.SSHClient()
    cli.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    print("[连接] %s@%s ..." % (args.user, args.host))
    try:
        cli.connect(args.host, username=args.user, password=args.password,
                    timeout=args.timeout, allow_agent=False, look_for_keys=False)
    except Exception as e:                            # noqa: BLE001
        print("[error] 连不上：%s" % e)
        return 1
    print("[ok] 连上了\n")

    for title, cmd in CMDS:
        try:
            _in, out, err = cli.exec_command(cmd, timeout=args.timeout)
            text = (out.read().decode("utf-8", "replace")
                    + err.read().decode("utf-8", "replace")).strip()
        except Exception as e:                        # noqa: BLE001
            text = "<执行失败: %s>" % e
        print("=" * 70)
        print("## %s" % title)
        for line in (text or "(空)").splitlines():
            print("   " + line)
        print()

    cli.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
