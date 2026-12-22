"""在 PC 和 Jetson 之间传文件。

用法：
    python pc/deploy/jetson_fetch.py get <板子上路径> <本地路径>
    python pc/deploy/jetson_fetch.py put <本地路径> <板子上路径>
"""
import sys

import os

import paramiko

HOST = os.environ.get("RM_JETSON_HOST", "10.203.22.175")   # 环境变量可覆盖
USER = "robomaster"
PASSWORD = os.environ.get("RM_JETSON_PASSWORD", "")


def main():
    if len(sys.argv) < 4:
        print(__doc__)
        return 2
    if not PASSWORD:
        print("[error] 未设置环境变量 RM_JETSON_PASSWORD（Jetson 登录密码）")
        return 2
    mode, src, dst = sys.argv[1], sys.argv[2], sys.argv[3]
    cli = paramiko.SSHClient()
    cli.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    cli.connect(HOST, username=USER, password=PASSWORD, timeout=20)
    sftp = cli.open_sftp()
    if mode == "get":
        sftp.get(src, dst)
        print("拉回 %s (%d 字节)" % (dst, sftp.stat(src).st_size))
    elif mode == "put":
        sftp.put(src, dst)
        print("上传 %s → %s (%d 字节)" % (src, dst, sftp.stat(dst).st_size))
    else:
        print("模式只能是 get 或 put")
        return 2
    sftp.close()
    cli.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
