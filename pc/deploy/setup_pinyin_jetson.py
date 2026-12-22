"""setup_pinyin_jetson.py —— 在 Jetson 的 GNOME 里启用中文拼音输入法。

现状（已探明）：ibus-libpinyin 1.15.7 早就装好了、ibus-daemon 也在跑、
Noto CJK 字体齐全。缺的只是三件事：
  ① GNOME 的输入源里没有 ('ibus','libpinyin') 这一项
  ② im-config 没有用户级配置（图形会话不知道该用 ibus）
  ③ 会话/系统环境变量缺 GTK_IM_MODULE / QT_IM_MODULE / XMODIFIERS
     （Qt、X11 老程序靠这三个变量才认 ibus；纯 GNOME 程序不设也能用）

用法：
    python pc\\deploy\\setup_pinyin_jetson.py            # 配置 + 校验
    python pc\\deploy\\setup_pinyin_jetson.py --check    # 只看现状
"""

import argparse
import os
import sys

HOST = "10.203.22.175"
USER = "robomaster"
PASSWORD = os.environ.get("RM_JETSON_PASSWORD", "")


def sh(cli, cmd, timeout=180, show=True):
    _i, o, e = cli.exec_command(cmd, timeout=timeout)
    txt = (o.read().decode("utf-8", "replace") + e.read().decode("utf-8", "replace")).strip()
    if show:
        for line in (txt or "(空)").splitlines():
            print("   " + line)
    return txt


def main():
    ap = argparse.ArgumentParser(description="Jetson 中文拼音输入法配置")
    ap.add_argument("--host", default=HOST)
    ap.add_argument("--user", default=USER)
    ap.add_argument("--password", default=PASSWORD)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()

    if not args.password:
        print("[error] 未设置 Jetson 登录密码：先设置环境变量 RM_JETSON_PASSWORD，或临时使用 --password")
        return 1

    import paramiko

    cli = paramiko.SSHClient()
    cli.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    cli.connect(args.host, username=args.user, password=args.password,
                timeout=20, allow_agent=False, look_for_keys=False)
    B = "export DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/1000/bus; "
    SUDO = "echo '%s' | sudo -S -p '' " % args.password

    print("[现状]")
    print("  GNOME 输入源：")
    sh(cli, B + "gsettings get org.gnome.desktop.input-sources sources")
    print("  im-config：")
    sh(cli, "cat ~/.config/im-config/data.json 2>/dev/null || echo '   没有用户配置'")
    print("  系统环境变量：")
    sh(cli, "grep -E 'IM_MODULE|XMODIFIERS' /etc/environment 2>/dev/null || echo '   都没设'")
    print("  ibus 引擎（从 SSH 可能连不上会话总线，正常）：")
    sh(cli, B + "ibus list-engine 2>&1 | grep -i pinyin | head -3 || echo '   (SSH 环境下查不到，见下方 4)')")

    if args.check:
        cli.close()
        return 0

    print("\n[1/4] 把 libpinyin 加进 GNOME 输入源")
    sh(cli, B + "gsettings set org.gnome.desktop.input-sources sources "
               "\"[('xkb','us'),('ibus','libpinyin')]\" && "
               "gsettings get org.gnome.desktop.input-sources sources")

    print("\n[2/4] 让图形会话默认用 ibus（im-config）")
    sh(cli, "im-config -n ibus 2>&1 | tail -3; cat ~/.config/im-config/data.json 2>/dev/null")

    print("\n[3/4] 补系统级环境变量（Qt / X11 程序靠它认 ibus）")
    sh(cli, SUDO + "sh -c \"grep -q GTK_IM_MODULE /etc/environment || "
                   "printf 'GTK_IM_MODULE=ibus\\nQT_IM_MODULE=ibus\\nXMODIFIERS=@im=ibus\\n' >> /etc/environment\"; "
                   "grep -E 'IM_MODULE|XMODIFIERS' /etc/environment")

    print("\n[4/4] 校验")
    print("  输入源：")
    sh(cli, B + "gsettings get org.gnome.desktop.input-sources sources")
    print("  ibus 引擎（SSH 下可能仍然连不上，不影响 GUI 内使用）：")
    sh(cli, B + "ibus engine 2>&1 | head -2")
    print("  中文字体数量：")
    sh(cli, "fc-list :lang=zh | wc -l")

    cli.close()
    print("\n完成。**需要注销再登录一次**（或重启）图形会话才生效。")
    print("登录后：Super+空格 切换中英文，右上角输入法指示器里应能看到「拼音」。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
