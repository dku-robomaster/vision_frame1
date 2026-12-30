# jetson

Jetson 上的 C++ 实时视觉主程序：相机取帧、OWL+OpenCV 检测、PnP/EKF、弹道/目标解算，以及 C 板通信。

## 1. 编译

```bash
ssh robomaster@<Jetson IP>
cd ~/rm_vision/jetson
./build.sh                 # 增量编译；--clean 干净重编，-v 看详细输出
```

改完代码或 `config/` 后重新 `./build.sh`。真实相机必须通过 `run_camera.sh` 启动（它会补 MVS 环境变量）。

## 2. 运行整个程序

```bash
# 默认：test 模式 + dot_matrix（点阵屏），一直运行，Ctrl+C 退出
./run_camera.sh ./build/rm_pipeline --camera --seconds 0
```

`--seconds 0`（或负数）= 一直运行；`--seconds 5` = 跑 5 秒自动停。连 C 板时先拉起 CAN（1 Mbps）：

```bash
sudo ip link set can0 up type can bitrate 1000000
```

离线单图/目录/视频：

```bash
./build/rm_pipeline --source ~/owlvit/ref_dot_matrix.jpg --mode test --target dot_matrix --seconds 1
./build/rm_pipeline --source ~/owlvit/100.jpg --mode bench --target armor --seconds 1
```

## 3. 命令行切换模式与检测目标

`rm_pipeline` 支持 `--mode`（运行模式）和 `--target`（检测目标），不传就用 `config/rm_config.yaml` 里的默认值。

| `--mode` | 含义 |
| --- | --- |
| `test`（默认） | 开发/检测测试：按配置发调试帧/存图，检测正常输出 |
| `stream` | 把叠加画面推给 PC 监看，可与 C 板通信 |
| `competition` | 比赛：只和 C 板通信，关闭 PC 调试和存图 |
| `bench` | 台架：只本地采集/推理/统计，不向 C 板或 PC 发送 |

| `--target` | 检测对象 | 输出类别 |
| --- | --- | --- |
| `dot_matrix`（默认） | 点阵屏 / LED 面板 | `BS`（蓝方小装甲，`class_id=6`） |
| `black_rect` | 复写纸 / 深色矩形 | `BS`（蓝方小装甲，`class_id=6`）；**只允许 `--mode test`** |
| `armor` | 旧装甲板（灯条+数字） | 按灯条颜色分类：蓝 `BS(6)` / 红 `RS(13)` |

`black_rect` 搭配其他模式会在启动前报错退出（非零），不会打开相机：

```bash
./run_camera.sh ./build/rm_pipeline --camera --mode bench --target black_rect
# [error] 非法运行组合：检测目标 target=black_rect（复写纸）只允许 --mode test ...
```

常用示例：

```bash
# 显式点阵屏（test 默认）
./run_camera.sh ./build/rm_pipeline --camera --mode test --target dot_matrix --seconds 0
# 复写纸：必须 test
./run_camera.sh ./build/rm_pipeline --camera --mode test --target black_rect --seconds 0
# 旧装甲板（可比赛模式）
./run_camera.sh ./build/rm_pipeline --camera --mode competition --target armor --seconds 0
```

其它参数：`--prompt-index N` 临时覆盖 YAML 里的提示词编号；`--our-color red|blue` 测试时固定我方阵营（默认跟随电控 `ec_to_vision.self_color`，上电红方，手柄 Y 键红↔蓝切换）；电控 X 键切换 AUTO(2)→ASSIST(1)→OFF(0)。`rm_infer` 和 `rm_owl_detector_test` 也支持 `--target`。

## 4. 提示词配置

主循环的检测目标、提示词和阈值都在 `config/rm_config.yaml` 的 `model` 段：

- `prompt_mode`：默认检测目标（当前 `dot_matrix`）；可用 `--target` 覆盖
- `prompt`：当前目标挂载该组第几条提示词（0 开始，改完重启）
- `thresholds.<target>`：各目标阈值（armor 0.085 / black_rect 0.080 / dot_matrix 0.045）
- `prompts.<target>`：各目标提示词列表，顺序与 `models/owl_text_<target>.bin/.json` 行对应

误检过滤在 `target_filter` 段：`min_side_px` / `min_area_px` / `max_area_frac` 是三个目标通用检查；`targets.<target>` 下每个目标各自配置 `aspect_min` / `aspect_max`、位姿门限，以及 PnP 物点 `width_mm` / `height_mm`（armor 132×54，black_rect 260×200，dot_matrix 160×160；`allow_swap_wh: true` 自动识别纸张/屏幕横竖方向）。`armor` 额外保留灯条等长/平行检查，另外两个目标不走灯条规则。

改 `prompt` 或 `prompt_mode` 后**重启程序**生效；改提示词文本后用 `./set_prompt.sh`（或 `python3 tools/gen_owl_text_embed.py`）重新生成对应目标的 bin/json。查看当前配置：

```bash
./set_prompt.sh --show
./set_prompt.sh --target dot_matrix --show
```

## 5. 离线检测与自测

```bash
# 单独跑检测器（默认 dot_matrix；可加 --target armor|black_rect|dot_matrix）
./build/rm_owl_detector_test --image ~/owlvit/ref_dot_matrix.jpg --iters 10
./build/rm_owl_detector_test --target black_rect --image ~/owlvit/ref_black_rect.jpg --iters 10
./build/rm_owl_detector_test --target armor --image ~/owlvit/100.jpg --iters 10
./build/rm_infer --source ~/owlvit/ref_dot_matrix.jpg --target dot_matrix --frames 1

# 配置、协议、各模块自测
./build/rm_config_check config/rm_config.yaml config/protocol.yaml
./build/rm_transport_test config/rm_config.yaml config/protocol.yaml
./build/rm_predictor_test 150
./build/rm_ballistics_test
```

更详细的模块说明和排错见 `docs/08-Jetson框架说明.md`、`docs/08-Jetson踩坑与排错.md`；提示词工具见 `tools/README.md`。PC 的 `jetson\` 是主副本，板子 `~/rm_vision/jetson` 是上传副本，改完上传/编译。

## 6. 免密登录与上电自启动

Jetson 已配置：`robomaster` 账户无密码（SSH 本机公钥/空密码、GDM 桌面自动登录），`sudo` 免密。

已安装并启用 systemd 服务 `rm-vision.service`：每次上电自动拉起 `can0` 并运行
`rm_pipeline --camera --mode test --target black_rect --seconds 0`。
服务启动前跑 `jetson/wait_can.sh`，但它只做**有界**的接口准备（最多 `WAIT_CAN_SECS`，默认 3 秒：试着把 `can0` 配成 1 Mbps / restart-ms 200），**不要求总线上有帧**，超时也 `exit 0` 放行 `rm_pipeline`。无云台/C 板（CAN RX=0）时相机→检测→UDP→viewer 照常启动和录像；unit 里 `TimeoutStartSec=20`，不会再卡在 `activating(start-pre)`。

无 CAN / 总线异常时的降级与自动恢复在 `CanTransport`（`src/comm/transport.cpp`）里：
独立 RX-only 监听线程持续看总线上任意 CAN 帧；**只有最近 400 ms 内总线上有帧（有别的节点能 ACK）才允许写 0x310**，否则进入降级态：`write()` 不碰内核发送队列（直接丢弃并计数，对上层仍算成功，不会触发 50 次失败退出），避免无 ACK 造成 `echo_skb occupied` / bus-off 循环；降级期间每 3 秒自动 `ip link set can0 down/up`（需要 root 权限时自动走免密 sudo），复位 mttcan 并继续只监听。C 板/云台重新接回、总线上出现帧后自动恢复发送，无需重启服务/Jetson。接口在启动时不存在也不阻塞：`CanTransport::open()` 仍返回 true，后台持续重试。

相机连续 5 次取帧失败（线松/掉电 `0x80000007`）时 `rm_pipeline` 主动退出，由 systemd `Restart=always` 重启并重新 `open` 相机，USB 重新插上后自动恢复；UDP 调试链路无连接状态，viewer 重启后继续收，录像在收到第一帧后才创建文件。

```bash
ssh robomaster@<Jetson IP>              # 无需密码
sudo systemctl status rm-vision         # 查看运行状态
journalctl -u rm-vision -f              # 看实时日志
sudo systemctl stop rm-vision           # 手动调程序前先停掉服务（否则相机被占用）
./run_camera.sh ./build/rm_pipeline --camera --seconds 0   # 手动运行完再启回服务
sudo systemctl start rm-vision
```

改完代码/配置后要重新编译并 `sudo systemctl restart rm-vision` 才会生效。

## 7. PC 看调试画面

Jetson 往 `transport.debug.udp_host`（当前 `10.203.1.81`，PC 的 WLAN IP；DHCP 变了要改）发 UDP 画面，端口 `5600`。PC 上：

```powershell
python pc\monitor\viewer.py --udp 5600
python pc\monitor\viewer.py --udp 5600 --record
python pc\monitor\viewer.py --udp 5600 --seconds 5   # 跑 5 秒自动退出，方便测试
```

没收到帧也会显示等待窗口；录像在收到第一帧图像后才创建文件，一帧都没收到时退出会提示“未收到任何画面帧，录像文件未生成”。`transport.debug.image_max_bytes: 30000` 限制单帧（帧头+JPEG+CRC）大小，这条 WiFi 上 36 KB 以上的 UDP 包会丢，超限时自动降 JPEG 质量/缩图。

当前测试配置：`camera.exposure.exposure_time_us: 6000`、`gain_db: 8.0`、`gamma_enable: true`、`gamma: 0.60`（MV-CS016-10UC 没有 `GainSelector`/`GainMode`/`HCG` 节点，不支持切 HCG，改用 Gamma 提亮暗部），其余相机自动项保持关闭；自启服务参数 `--mode test --target black_rect --seconds 0`。

目标解算结果由预测线程直接推给 io 线程发 `vision_to_ec`，已删除 MPC（不再做 MPC 平滑/限幅）。`yaw_deg/pitch_deg` 始终按位置控制填解算目标角，`yaw_rate_deg_s/pitch_rate_deg_s` 同时填相邻帧目标角差分低通得到的角速度参考；`transport.ec.output_mode` 保留只为配置兼容。
