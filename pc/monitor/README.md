# pc\monitor —— 看实时叠加画面、做功能验收、把监看画面导出成视频
两个脚本都在 PC 上运行，读的是 Jetson 的监看数据，和给 C 板发控制帧的链路无关，开着不影响自瞄。下面 PC 上的命令都在仓库根目录执行，Jetson 上的命令在板子的 `~/rm_vision` 目录执行。
## 1. 实时看画面并录像：viewer.py
viewer 把 cmd 17 的 JPEG 只当底图：检测框、四角点、类别标签（BS/RS 等）、绿环、红十字、HIT/DROP 文字和状态面板全部用 cmd 16 的数值坐标在 PC 端重新画（OpenCV 矢量 + 抗锯齿），所以 JPEG 压缩/缩放把底图弄糊之后，辅助标记和文字仍然清晰，坐标仍是 Jetson 算出来的原值。数值帧和图像帧按 `ts_ms` 取最近的一帧配对（默认容差 150 ms，可用 `--max-sync-ms` 调），超过容差就不画几何叠加，避免把旧坐标硬画到新图上。

cmd 16（`debug_frame` VER 5）末尾新增了 `img_w/img_h`（坐标所在的原图宽高）、`marks_valid`（bit0 红十字 / bit1 绿环 / bit2 预测点有效，bit3 图像是无叠加底图）和 `drop_m`。缩放比例按 `底图宽高 / img_w,img_h` 计算，离线源不是 1440×1080 或 JPEG 因超过 `image_max_bytes` 被二次缩小时也不会偏。旧 VER 4 固件的帧仍能解码（按 720 宽 4:3 → 1440×1080 推断原图尺寸，标记有效位按坐标是否非零推断），升级期间 PC 端可以先更新。

Jetson 配 `transport.debug.clean_base: true` 时，发给 PC 的画面是无叠加底图（Jetson 本地显示/存图仍带旧叠加，C 板/图传链路不受影响），PC 重画后没有旧叠加重影；默认 `false` 保持旧消费者（旧 viewer、`functional_test.py --make-video`）兼容，这时 viewer 仍会画清晰矢量，只是底图上会残留一份被压糊的旧标记。

UDP 要两边配合：`viewer.py` 启动后只在本机监听端口，不会主动连 Jetson；Jetson 要先开监看模式，把画面和数值推给 PC。
1. 在 Jetson 上启动监看模式，把 `192.168.1.23` 换成 PC 的 IP：
```bash
./run_camera.sh ./build/rm_pipeline --camera --mode stream --pc-ip 192.168.1.23 --pc-port 5600
```
检测器引擎默认取 `config/rm_config.yaml` 的 `model.engine`（当前是 OWL `models/encoder_512_fp16.engine`）；临时切回旧 YOLO 对照时才需要显式 `--engine ~/rm_vision/best_fp16.engine`（还需相应切回 YOLO 检测器，正常使用不要加）。
不给 `--pc-ip` 就发到配置 `transport.debug.udp_host`，默认是广播地址。板子默认发数值帧 25 Hz、监看画面 25 Hz 上限（640×480 JPEG，无叠加底图），端口 5600。
2. 在 PC 上接收并显示：
```powershell
python pc\monitor\viewer.py --udp 5600
```
窗口显示 JPEG 底图 + PC 端重画的清晰矢量叠加和状态面板（云台角、距离、检测框数、`valid/ready/mode`、配对时间差和帧率）。收不到时检查三点：`--pc-ip` 是 PC 当前 IP，两边在同一网段，Windows 防火墙允许 Python 接收 UDP 5600。窗口首次显示时用 `cv2.WINDOW_NORMAL` 固定为 640×480 逻辑尺寸（随 `--scale` 等比缩放），之后收到 512×384 等回退帧也不会随帧尺寸忽大忽小；启动等待画面同样是 640×480，`+`/`-` 仍可缩放窗口并保持固定。
收包和显示已经解耦：`feed()` 只解析协议、更新最新数值缓存，并把最新一张 JPEG 放在 `pending_img`（全程只保留最新一张，不排队）；UDP 主循环用非阻塞 `recvfrom` 一次排空当前到达的数据报，`SO_RCVBUF` 提到 16 MB（Windows 实际值启动日志会打印）。显示改成新图驱动：有新图就尽快 `draw()`，只受 `--render-hz` 的最小显示间隔约束（默认 35 Hz 上限 = 28.6 ms，不再用固定 25 Hz 节拍去和图流对相位，避免图晚到几毫秒就错过整拍、旧图被新图覆盖）；纯数值包不触发重绘，只有图像断流超过 120 ms 时数值更新才刷新 HUD。主循环按键/窗口消息用非阻塞 `cv2.pollKey()`（Windows 上 `cv2.waitKey(1)` 实测每次实际阻塞 9–15 ms，会把 25 fps 的余量吃光；`pollKey()` 实测 <0.1 ms）；`--file` 等按键仍用 `waitKey`。viewer 进程内还把 `proto.crc16_ccitt_false` 换成逐位一致的查表实现（导入时用标准值 0x29B1 和样本和原实现比对，一致才替换；不改协议文件、不影响其它进程），单个 ~20 KB 图包的 `feed()` 从 9–15 ms 降到约 1–2 ms，减少主循环抖动。状态面板首行实时显示 `disp`（实际显示新图 fps）/`recv`（本机收图 fps）/`lag`（最近一张入队→显示 ms）/`skip`（被覆盖的旧图数）。
退出时会打印一行统计：收包数/速率、收到图帧/数据帧数、实际显示新图帧数与 fps、跳过旧图数、feed 耗时、解码耗时、渲染+imshow 耗时、图像从入队到显示的均值/中位/p95/最大。25 fps 图流在 Windows 实测（10 秒 251 张图）：显示新图 251 帧 = 25.0 fps，跳过旧图 0，收图 251 / 数据 251；feed 均 1.69 / 最大 6.09 ms，解码均 0.95 / 最大 2.92 ms，渲染+imshow 均 2.19 / 最大 26.88 ms，入队→显示均 7.3 / 中位 0.0 / p95 31 / 最大 47 ms（不累积；延迟尾部来自 35 Hz 最小间隔对到达间隔 18–28 ms 的突发帧最多等约 10 ms）。修复前同样的流是显示 195–196 帧（19.5–19.6 fps）、跳过 54–55 张。
按键：空格暂停显示，S 把当前这一帧（带清晰矢量叠加）存成 `pc\out\viewer\viewer_000000.png`，`+`/`-` 缩放（窗口尺寸固定跟随缩放，不随帧尺寸变化），Q 或 ESC 退出。S 只存单张图。
要边看边自动录成视频，启动时加 `--record`：
```powershell
python pc\monitor\viewer.py --udp 5600 --record
python pc\monitor\viewer.py --udp 5600 --record D:\rm\live.mp4
```
不写文件名时自动存成 `pc\out\viewer\video_年月日_时分秒.mp4`；写了路径就存到指定位置（`.avi` 用 MJPG，其余用 mp4）。程序收到每一帧画面就同时把**重绘后的清晰画面**写进视频（所以 Jetson 开 `clean_base: true` 录出来也带矢量叠加和状态面板）；录像在 `feed()` 里对每张新图单独同步重绘，不受显示端跳旧图影响，按 Q/ESC/Ctrl+C 退出时自动保存。视频默认 20 fps，按画面自带的帧时间戳补重复帧，所以回放速度和当时一致；要改帧率加 `--record-fps 30`。只有 Jetson 在发画面（`--mode stream` 且 `transport.debug.send_images: true`）时才有内容可录。
离线看已有字节流：`python pc\monitor\viewer.py --file pc\out\functional_test\dbg.bin`，显示文件里最后一帧画面和状态。`--serial COM7 --baud 460800` 从串口读；串口带宽不够，只适合看数值。
离线自测（不需要 Jetson、不占 5600）：`python -m unittest pc.monitor.test_viewer_overlay -v`，覆盖新 VER 5 帧、旧 VER 4 兼容、缩放坐标与颜色、状态面板、数值/图像配对容差、录像带矢量叠加、本地 UDP 回环、查表 CRC16 与逐位实现逐字节一致、显示循环走非阻塞 `pollKey()`、固定窗口尺寸（等待画布 640×480，连续绘制和 512×384 回退帧不重复 `resizeWindow`，仅首次建窗与 +/- 缩放时调整），以及收包不逐包 `imshow`、`render_hz` 上限/最新图覆盖、10 秒 25Hz 数值 + 10Hz 约 22KB JPEG 压力测试和 25Hz 图流（到达间隔 21–58 ms 抖动）全部显示不跳图测试（断言不积压、排队延迟不累积、单次渲染耗时 <50ms）。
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
