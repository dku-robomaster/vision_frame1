"""install_mvs_jetson.py —— 把舰长下好的 MVS Linux aarch64 安装包传到 Jetson 并装好。

为什么需要这个脚本：
    Jetson 上访问海康官网是 403，下载不了；PC 能下。
    所以路线是「PC 下载 → 本脚本上传并安装 → 重新编译带相机的 C++」。

支持的安装包形态（按内容自动识别）：
    · .deb 包                              → dpkg -i
    · .tar.gz / .tar.xz / .zip 里含 MVS/   → 解到 /opt/MVS
    · 已经解开的 MVS 目录                  → 直接传上去放到 /opt/MVS

用法：
    python pc\\deploy\\install_mvs_jetson.py --pkg "E:\\downloads\\MVS_Linux_ARM64.tar.gz"
    python pc\\deploy\\install_mvs_jetson.py --dir "E:\\downloads\\MVS"        # 已解开的目录
    python pc\\deploy\\install_mvs_jetson.py --check                          # 只检查现状
"""

import argparse
import os
import sys

HOST = "10.203.22.175"
USER = "robomaster"
PASSWORD = os.environ.get("RM_JETSON_PASSWORD", "")
REMOTE_TMP = "/tmp/mvs_pkg"
REMOTE_MVS = "/opt/MVS"

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))


def sh(cli, cmd, timeout=1800, tail=None, quiet=False):
    _i, o, e = cli.exec_command(cmd, timeout=timeout)
    out = o.read().decode("utf-8", "replace") + e.read().decode("utf-8", "replace")
    lines = out.splitlines()
    if tail:
        lines = lines[-tail:]
    if not quiet:
        for ln in lines:
            print("   " + ln)
    return out


def check(cli):
    print("[检查] MVS 现状")
    sh(cli, "ls -d %s 2>/dev/null || echo '没有 %s'" % (REMOTE_MVS, REMOTE_MVS))
    sh(cli, "ls %s/include/MvCameraControl.h 2>/dev/null || echo '没有 MvCameraControl.h'" % REMOTE_MVS)
    sh(cli, "find %s -name 'libMvCameraControl.so*' 2>/dev/null | head -3; echo ---" % REMOTE_MVS)
    sh(cli, "lsusb | grep -i hikrobot || echo 'USB 上没看到海康相机'")


def main():
    ap = argparse.ArgumentParser(description="在 Jetson 上安装 MVS SDK")
    ap.add_argument("--host", default=HOST)
    ap.add_argument("--user", default=USER)
    ap.add_argument("--password", default=PASSWORD)
    ap.add_argument("--pkg", default="", help="本地安装包（.deb / .tar.gz / .tar.xz / .zip）")
    ap.add_argument("--dir", default="", help="已经解开的 MVS 目录（含 include/ 与 lib/）")
    ap.add_argument("--check", action="store_true", help="只检查现状")
    ap.add_argument("--no-rebuild", action="store_true", help="装完不重新编译")
    args = ap.parse_args()

    if not args.password:
        print("[error] 未设置 Jetson 登录密码：先设置环境变量 RM_JETSON_PASSWORD，或临时使用 --password")
        return 1

    import paramiko

    cli = paramiko.SSHClient()
    cli.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    print("[连接] %s@%s" % (args.user, args.host))
    cli.connect(args.host, username=args.user, password=args.password,
                timeout=20, allow_agent=False, look_for_keys=False)
    print("[ok]\n")

    if args.check or (not args.pkg and not args.dir):
        check(cli)
        cli.close()
        return 0

    sftp = cli.open_sftp()
    sh(cli, "mkdir -p %s" % REMOTE_TMP, quiet=True)

    if args.pkg:
        if not os.path.exists(args.pkg):
            print("[error] 找不到安装包：%s" % args.pkg)
            return 1
        name = os.path.basename(args.pkg)
        remote = "%s/%s" % (REMOTE_TMP, name)
        print("[1/4] 上传 %s（%.1f MB）" % (name, os.path.getsize(args.pkg) / 1e6))
        sftp.put(args.pkg, remote)
        sh(cli, "ls -lh %s" % remote)

        low = name.lower()
        print("\n[2/4] 安装")
        if low.endswith(".deb"):
            sh(cli, "echo '%s' | sudo -S -p '' dpkg -i %s 2>&1 | tail -12; echo rc=$?"
               % (args.password, remote))
        else:
            # 压缩包：解开看里面是不是 MVS 目录
            sh(cli, "cd %s && (tar xf %s 2>/dev/null || unzip -o %s 2>/dev/null) ; ls -la" %
               (REMOTE_TMP, name, remote), tail=14)
            sh(cli, "find %s -maxdepth 3 -name MvCameraControl.h 2>/dev/null | head -3" % REMOTE_TMP)
            src = sh(cli, "find %s -maxdepth 2 -type d -name MVS 2>/dev/null | head -1" % REMOTE_TMP,
                     quiet=True).strip()
            if not src:
                src = sh(cli, "dirname $(find %s -name MvCameraControl.h | head -1) 2>/dev/null"
                         % REMOTE_TMP, quiet=True).strip()
                src = os.path.dirname(os.path.dirname(src)) if src else ""
            if src:
                print("   找到 MVS 目录：%s → 复制到 %s" % (src, REMOTE_MVS))
                sh(cli, "echo '%s' | sudo -S -p '' rm -rf %s && "
                        "echo '%s' | sudo -S -p '' cp -a %s %s && "
                        "echo '%s' | sudo -S -p '' chmod -R a+rX %s"
                   % (args.password, REMOTE_MVS, args.password, src, REMOTE_MVS,
                      args.password, REMOTE_MVS), tail=6)
            else:
                print("   [warn] 解压后没找到 MVS 目录，检查一下包的内部结构")

    elif args.dir:
        if not os.path.isdir(args.dir):
            print("[error] 不是目录：%s" % args.dir)
            return 1
        print("[1/4] 上传目录 %s" % args.dir)
        sh(cli, "echo '%s' | sudo -S -p '' mkdir -p %s && "
                "echo '%s' | sudo -S -p '' chown -R $USER %s"
           % (args.password, REMOTE_MVS, args.password, REMOTE_MVS), quiet=True)
        n = 0
        for dirpath, _dirs, files in os.walk(args.dir):
            rel = os.path.relpath(dirpath, args.dir).replace("\\", "/")
            remote_dir = REMOTE_MVS if rel == "." else "%s/%s" % (REMOTE_MVS, rel)
            sh(cli, "mkdir -p '%s'" % remote_dir, quiet=True)
            for f in files:
                sftp.put(os.path.join(dirpath, f), "%s/%s" % (remote_dir, f))
                n += 1
        print("   共 %d 个文件" % n)

    print("\n[3/4] 验证")
    check(cli)
    # 让动态库能被找到
    sh(cli, "echo '%s' | sudo -S -p '' sh -c 'echo /opt/MVS/lib/aarch64 > /etc/ld.so.conf.d/mvs.conf && ldconfig' 2>&1 | tail -3"
       % args.password)

    if not args.no_rebuild:
        print("\n[4/4] 带相机重新编译")
        sh(cli, "cd ~/rm_vision/jetson && rm -rf build && "
                "cmake -B build -DCMAKE_BUILD_TYPE=Release -DMVS_ROOT=/opt/MVS 2>&1 | tail -6",
           tail=8)
        sh(cli, "cd ~/rm_vision/jetson && cmake --build build -j4 2>&1 | tail -25", tail=25)

    sftp.close()
    cli.close()
    print("\n装完可以试：")
    print("  ./rm_infer --engine ~/rm_vision/best_fp16.engine --camera --frames 50")
    return 0


if __name__ == "__main__":
    sys.exit(main())
