"""deploy_jetson.py —— 把 jetson/ 的 C++ 骨架传到 Jetson，编译，跑一次推理。

为什么要脚本上传：PC 上写代码、Jetson 上编译。
.engine 不能从 PC 拷，但**源码可以**；所有 aarch64 相关的编译都在板子上完成。

用法：
    python pc\\deploy\\deploy_jetson.py                 # 上传 + 编译 + 跑一张图
    python pc\\deploy\\deploy_jetson.py --no-run        # 只编译
    python pc\\deploy\\deploy_jetson.py --clean         # 先删 build 再编译
"""

import argparse
import os
import sys

HOST = "10.203.55.231"      # 2026-11-20 实测的地址（DHCP 分配，会变；
                            # 变了就用 --host 或环境变量 RM_JETSON_HOST 指定）
USER = "robomaster"
PASSWORD = os.environ.get("RM_JETSON_PASSWORD", "")
REMOTE_ROOT = "rm_vision"

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
LOCAL_SRC = os.path.join(ROOT, "jetson")


def sh(cli, cmd, timeout=900, tail=None, quiet=False):
    _i, o, e = cli.exec_command(cmd, timeout=timeout)
    out = o.read().decode("utf-8", "replace") + e.read().decode("utf-8", "replace")
    lines = out.splitlines()
    if tail:
        lines = lines[-tail:]
    if not quiet:
        for ln in lines:
            print("   " + ln)
    return out


def main():
    ap = argparse.ArgumentParser(description="部署并编译 Jetson C++ 骨架")
    ap.add_argument("--host", default=os.environ.get("RM_JETSON_HOST", HOST),
                    help="板子地址，默认读环境变量 RM_JETSON_HOST")
    ap.add_argument("--user", default=USER)
    ap.add_argument("--password", default=PASSWORD)
    ap.add_argument("--no-run", action="store_true")
    ap.add_argument("--clean", action="store_true")
    ap.add_argument("--image", default="1.jpg")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--frames", type=int, default=30)
    ap.add_argument("--our-color", default="red", choices=["red", "blue"])
    args = ap.parse_args()

    if not args.password:
        print("[error] 未设置 Jetson 登录密码：先设置环境变量 RM_JETSON_PASSWORD，或临时使用 --password")
        return 1
    if not os.path.isdir(LOCAL_SRC):
        print("[error] 没有 %s" % LOCAL_SRC)
        return 1

    import paramiko

    cli = paramiko.SSHClient()
    cli.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    print("[连接] %s@%s" % (args.user, args.host))
    cli.connect(args.host, username=args.user, password=args.password,
                timeout=20, allow_agent=False, look_for_keys=False)
    sftp = cli.open_sftp()

    def ensure_dir(path):
        try:
            sftp.stat(path)
        except IOError:
            sftp.mkdir(path)

    print("[1/4] 上传源码")
    ensure_dir(REMOTE_ROOT)
    ensure_dir("%s/jetson" % REMOTE_ROOT)
    n_files = 0
    for dirpath, _dirs, files in os.walk(LOCAL_SRC):
        # jetson 下现在还有文档、板端模型和调试工具；它们不参与 CMake 构建，不上传
        _dirs[:] = [d for d in _dirs if d not in ("docs", "models", "tools", "build", "__pycache__")]
        rel = os.path.relpath(dirpath, LOCAL_SRC).replace("\\", "/")
        remote_dir = "%s/jetson/%s" % (REMOTE_ROOT, rel) if rel != "." else "%s/jetson" % REMOTE_ROOT
        if rel != ".":
            # 逐级建目录
            parts = remote_dir.split("/")
            for i in range(2, len(parts) + 1):
                ensure_dir("/".join(parts[:i]))
        for f in files:
            if f.endswith((".o", ".pyc")) or f == "CMakeCache.txt":
                continue
            local = os.path.join(dirpath, f)
            remote = "%s/%s" % (remote_dir, f)
            sftp.put(local, remote)
            n_files += 1
            print("   %-42s -> ~/%s" % (os.path.relpath(local, ROOT), remote))
    print("   共 %d 个文件" % n_files)

    print("\n[2/4] 编译")
    if args.clean:
        sh(cli, "rm -rf ~/%s/jetson/build" % REMOTE_ROOT, quiet=True)
    out = sh(cli, "cd ~/%s/jetson && cmake -B build -DCMAKE_BUILD_TYPE=Release 2>&1 | tail -5"
             % REMOTE_ROOT, tail=5)
    out2 = sh(cli, "cd ~/%s/jetson && cmake --build build -j4 2>&1 | tail -40"
              % REMOTE_ROOT, tail=40, timeout=1200)
    built = "[100%]" in out2 or "Built target" in out2
    print("   → %s" % ("编译成功" if built else "编译失败，看上面报错"))

    print("\n[3/4] 准备测试图")
    sh(cli, "mkdir -p ~/%s/test" % REMOTE_ROOT, quiet=True)
    img_dir = os.path.join(ROOT, "pc", "data", "XJTLU_2023_Detection_ALL", "images")
    for name in (args.image, "10.jpg", "100.jpg"):
        local_img = os.path.join(img_dir, name)
        if os.path.exists(local_img):
            sftp.put(local_img, "%s/test/%s" % (REMOTE_ROOT, name))
            print("   上传 %s" % name)
        else:
            print("   [warn] 本地没有 %s" % local_img)

    if not built or args.no_run:
        sftp.close()
        cli.close()
        return 0 if built else 1

    print("\n[4/4] 跑一次推理（--source 目录轮播，默认红方视角）")
    engine = "%s/best_fp16.engine" % REMOTE_ROOT
    sh(cli, "cd ~/%s/jetson/build && ./rm_infer --engine ~/%s --source ~/%s/test "
            "--our-color %s --conf %s --frames %d --draw /tmp/rm_draw.jpg 2>&1"
            % (REMOTE_ROOT, engine, REMOTE_ROOT, args.our_color, args.conf, args.frames),
       tail=40)

    sftp.close()
    cli.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
