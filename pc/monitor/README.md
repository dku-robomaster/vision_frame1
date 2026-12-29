# pc\monitor —— 看实时叠加画面、做功能验收、把监看画面导出成视频
两个脚本都在 PC 上运行，读的是 Jetson 的监看数据，和给 C 板发控制帧的链路无关，开着不影响自瞄。下面 PC 上的命令都在仓库根目录执行，Jetson 上的命令在板子的 `~/rm_vision` 目录执行。
## 1. 实时看画面并录像：viewer.py
UDP 要两边配合：`viewer.py` 启动后只在本机监听端口，不会主动连 Jetson；Jetson 要先开监看模式，把画面和数值推给 PC。
1. 在 Jetson 上启动监看模式，把 `192.168.1.23` 换成 PC 的 IP：
```bash
./run_camera.sh ./build/rm_pipeline --camera --mode stream --pc-ip 192.168.1.23 --pc-port 5600
```
检测器引擎默认取 `config/rm_config.yaml` 的 `model.engine`（当前是 OWL `models/encoder_512_fp16.engine`）；临时切回旧 YOLO 对照时才需要显式 `--engine ~/rm_vision/best_fp16.engine`（还需相应切回 YOLO 检测器，正常使用不要加）。
不给 `--pc-ip` 就发到配置 `transport.debug.udp_host`，默认是广播地址。板子默认发数值帧 25 Hz、叠加画面 10 Hz，端口 5600。
2. 在 PC 上接收并显示：
```powershell
python pc\monitor\viewer.py --udp 5600
```
窗口显示 Jetson 发来的叠加画面，以及云台角、距离、检测框数等状态。收不到时检查三点：`--pc-ip` 是 PC 当前 IP，两边在同一网段，Windows 防火墙允许 Python 接收 UDP 5600。
按键：空格暂停显示，S 把当前这一帧存成 `pc\out\viewer\viewer_000000.png`，`+`/`-` 缩放，Q 或 ESC 退出。S 只存单张图。
要边看边自动录成视频，启动时加 `--record`：
```powershell
python pc\monitor\viewer.py --udp 5600 --record
python pc\monitor\viewer.py --udp 5600 --record D:\rm\live.mp4
```
不写文件名时自动存成 `pc\out\viewer\video_年月日_时分秒.mp4`；写了路径就存到指定位置（`.avi` 用 MJPG，其余用 mp4）。程序收到每一帧叠加画面就同时写进视频，按 Q/ESC/Ctrl+C 退出时自动保存。视频默认 20 fps，按画面自带的帧时间戳补重复帧，所以回放速度和当时一致；要改帧率加 `--record-fps 30`。只有 Jetson 在发画面（`--mode stream` 且 `transport.debug.send_images: true`）时才有内容可录。
离线看已有字节流：`python pc\monitor\viewer.py --file pc\out\functional_test\dbg.bin`，显示文件里最后一帧画面和状态。`--serial COM7 --baud 460800` 从串口读；串口带宽不够，只适合看数值。
## 2. 功能验收和导出视频：functional_test.py
### 2.1 功能验收（默认）
这是离线回放验收，不用相机：拿 Jetson 上一段提前录好的测试视频文件，用 `--source` 喂给 `rm_pipeline` 跑完整流程，把数据取回 PC 检查六项：四条流都有帧、数值合理、云台指令不瞬移、发送频率正确、cmd1 和 cmd3 一致、合成画面能解码并且画了检测框。只验功能，不验测距精度。
```powershell
$env:RM_JETSON_PASSWORD = '<Jetson 登录密码>'
python pc\monitor\functional_test.py --host <Jetson IP> --video 3_5m58-6m10.mp4 --seconds 12
```
`--video` 是 Jetson 上 `~/rm_vision/test/` 里的文件名，不是 PC 上的路径，脚本不会上传视频，也不会录新视频；这个名字的文件必须已经在板子上，没有就先拷一个进去或换成已有的文件名。脚本用 SSH 登录 Jetson，临时生成 `/tmp/ft.yaml`，用这段视频跑 `rm_pipeline`，把发往 C 板的帧写到 `/tmp/ft_ec.bin`，把监看数值和画面写到 `/tmp/ft_dbg.bin`，再拉回 PC 的 `pc\out\functional_test\`，叫 `ec.bin` 和 `dbg.bin`。同时从合成画面里挑检测框最多的 3 帧存成 `ft_00.jpg`、`ft_01.jpg`、`ft_02.jpg`，只供快速查看。
结束时打印六项通过或失败；全部通过退出码为 0，否则为 2。`--skip-run` 不重跑 Jetson，只分析 `pc\out\functional_test\` 里已有的 `ec.bin` 和 `dbg.bin`，不连 SSH、不需要密码；文件不存在会提示先跑一次验收。
### 2.2 把已有 bin 合成视频：--make-video
这个模式不连 Jetson、不需要密码，也不跑功能检查。它直接读 `dbg.bin` 这类监看字节流，解出里面所有 `debug_image` 的 JPEG 帧，按每帧时间戳合成 mp4，不用先存图片，也不读取 PNG/JPG。`ft_XX.jpg` 和 viewer 存的 PNG 都不能当输入。
```powershell
python pc\monitor\functional_test.py --make-video --bin pc\out\functional_test\dbg.bin --out pc\out\overlay.mp4
```
不写 `--bin` 时从 `--dir`（默认 `pc\out\functional_test`）里取最新的两个 `.bin`，通常是验收生成的 `ec.bin` 和 `dbg.bin`；输出默认 `pc\out\overlay.mp4`。帧率默认按帧时间戳自动算，想固定加 `--fps 25`。没有 `debug_image` 帧时会提示“没找到 debug_image 帧”并退出 1。
