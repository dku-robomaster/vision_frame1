"""在 Jetson 上跑一条命令，把输出带回来（中文输出按 UTF-8 解）。

用法：
    python pc/deploy/jetson_run.py "cd ~/rm_vision/jetson/build && make -j4 2>&1 | tail -60"
    python pc/deploy/jetson_run.py "ls -l ~/rm_vision"

板子换了 IP 时不用改代码：
    $env:RM_JETSON_HOST='10.203.55.231'; python pc/deploy/jetson_run.py "uname -a"
"""
import os
import sys

import paramiko

HOST = os.environ.get("RM_JETSON_HOST", "10.203.22.175")   # 环境变量可覆盖
USER = "robomaster"
PASSWORD = os.environ.get("RM_JETSON_PASSWORD", "")


def main():
    if not PASSWORD:
        print("[error] 未设置环境变量 RM_JETSON_PASSWORD（Jetson 登录密码）")
        sys.exit(2)
    cmd = sys.argv[1] if len(sys.argv) > 1 else "uname -a"
    timeout = int(sys.argv[2]) if len(sys.argv) > 2 else 900
    cli = paramiko.SSHClient()
    cli.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    cli.connect(HOST, username=USER, password=PASSWORD, timeout=20)
    chan = cli.get_transport().open_session()
    chan.settimeout(timeout)
    chan.exec_command(cmd)
    out = b""
    err = b""
    try:
        while True:
            if chan.recv_ready():
                out += chan.recv(65536)
            if chan.recv_stderr_ready():
                err += chan.recv_stderr(65536)
            if chan.exit_status_ready() and not chan.recv_ready() and not chan.recv_stderr_ready():
                break
    except socket_timeout():
        pass
    rc = chan.recv_exit_status()
    try:
        sys.stdout.write(out.decode("utf-8", "replace"))
        sys.stderr.write(err.decode("utf-8", "replace"))
    except UnicodeEncodeError:
        sys.stdout.buffer.write(out)
        sys.stderr.buffer.write(err)
    print("\n[exit %d]" % rc)
    cli.close()


def socket_timeout():
    import socket

    return socket.timeout


if __name__ == "__main__":
    main()
