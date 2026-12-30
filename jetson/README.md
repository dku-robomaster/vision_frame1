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
| `dot_matrix`（默认） | 点阵屏 / LED 面板（旧全亮大屏 + 2027 方形 LED 点阵屏） | `BS`（蓝方小装甲，`class_id=6`） |
| `black_rect` | 复写纸 / 深色矩形 | `BS`（蓝方小装甲，`class_id=6`）；**只允许 `--mode test`** |
| `armor` | 装甲板（旧双灯条板 + 2027 新方形 LED 点阵板） | 按颜色分类：蓝 `BS(6)` / 红 `RS(13)` |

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



### 2027-12 新方形 LED 点阵装甲板 / 点阵屏适配（最新）
2027 官方新装甲板不再是“两侧灯条 + 白色数字”，而是方形黑色 LED 点阵模块：外圈一圈 LED 点阵边框 + 中央点阵数字 1/3/4/7，整块蓝/红同色；最终目标仍是点阵屏。5m@15mm 官方视频在 1440×810 抽帧上屏只有 ~35×30px，整图送 512×512 OWL 只剩 ~13px，旧提示词分数 0.01~0.03，怎么调阈值都检不到。实测把屏周围裁 160px 放大后，新提示词能稳定到 0.15~0.35，OWL 框中心误差 1~5px。因此新增“颜色候选 → 聚焦 ROI → OWL 确认 → LED 方框精修”通道（`OwlDetector`，由 `target_filter.targets.<armor|dot_matrix>.led_square: true` 开启）：

- 高亮蓝/红 LED 颜色 mask（蓝 B≥195 且 B−G≥65 且 B−R≥105；红 R≥195 且 R−G≥65 且 R−B≥90），0.5× 最近邻缩略图上做闭运算 3×3 + 膨胀 + 连通域（≥6px、方形 0.55~1.85、面积≥30）；候选回原图做结构初筛（过曝 V≥253 比例 <1% 且 V 标准差 <45 的实心塑料拒掉；蓝箱内部饱和 >75% 且 V 标准差 <52 拒掉）。
- 选面积最大的候选：ROI 边长 = max(112, 4×候选长边)，封顶整帧；只在 ROI 上跑一次 OWL（仍是 Q=1），输出框映回原图 → `refine_led_square_in_box`（V≥max(60, 0.30×p99V) 且 S≥0.60，主色通道占优，闭运算后 max-area 轮廓 `minAreaRect` 四角；aspect 0.50~2.0、fill 0.55~1.35、亮像素占比 ≥0.06；score=0.55+0.25·min(1,2.5·sat_frac)+0.10·min(1,fill)）。
- 适用范围：`armor` 旧灯条配对返回空时走新 LED 方框路径，并按主色输出 BS/RS；`dot_matrix` 旧全亮面板 `find_panel_scaled` 返回空时走新 LED 方框路径（输出仍统一 BS）；旧路径（旧双灯条板 / 旧全亮 LED 大屏）保持原样。聚焦通道只对 2027 新提示词行生效（armor 0..3 / dot_matrix 0..2）；切到旧词行（armor 4..7 / dot_matrix 3..6）自动按旧整图流程走，避免旧图中的灯条/大屏 LED 点被误当候选。
- 提示词与阈值（`model` 段）：`armor` 8 条 / `dot_matrix` 7 条；0 = 颜色中立 `"a glowing neon square on a robot"`（蓝/红都能用），1 = 蓝方专用 `"a glowing blue square on a robot"`，2 = 红方专用 `"a glowing red square on a robot"`；armor 3 = `"a glowing LED square on a robot"`；其后保留旧词（armor 4..7 为旧双灯条板 4 条，dot_matrix 3..6 为旧全亮屏 4 条）。阈值 `thresholds.armor` 0.085→**0.060**、`thresholds.dot_matrix` 0.045→**0.060**，`black_rect` 0.080 不变；`conf_thres` 仍 0.04。
- `target_filter`：armor aspect [0.05,12]→**[0.35,6.0]**（兼容旧板正对 2.44 与新方板 ≈1.0）；dot_matrix aspect [0.222,4.5]→**[0.50,2.0]**（新方屏实测投影 0.72~1.32）；dot_matrix `max_depth_m` 12.0→**18.0**（5m@15mm 小屏按 160mm + 本机 fx=2403 解出 9.5~14.3m，四角略收时 16.0m；原 12m 会刷掉一半）。物理尺寸不变：armor 132×54、dot_matrix 160×160、black_rect 260×200。
- 用法：蓝方 2027 新板 — `--target dot_matrix`（默认 prompt 0 中性词即可，`--prompt-index 1` 分数更高）或 `--target armor`（同样可用 `--prompt-index 1`），测试用 `--our-color red` 把蓝方当敌方才会画框；红方 — `--target armor --prompt-index 2 --our-color blue` 输出 RS。旧目标 — 旧双灯条板加 `--prompt-index 4`（armor）、旧全亮 LED 大屏加 `--prompt-index 3`（dot_matrix），此时自动关闭 LED 聚焦通道，结果与 2026 版一致。
- 实测（Jetson，1440×810 抽帧 101 张 2fps，rm_pipeline --mode test）：dot_matrix 409 张叠加图覆盖 101/101 唯一帧并全部命中（100%），检测 459 帧/6s=77.7fps、检测线程处理 p50 21.4ms、OWL 提案分 0.159（0.060~0.304）、精修 conf 0.858（0.799~0.896）、Aimer 剔除 0；armor 435 张覆盖 101/101 全命中，76.5fps、p50 22.2ms、剔除 0；红方 3 号 99 帧用 armor+prompt-index 2 命中 97/99（98.0%），锁定 RS。离线裁剪分数：中性词蓝 0.190(min 0.120)/红 0.156(min 0.064)；蓝专用 0.252(min 0.187)；红专用 0.214(min 0.085)。
## 4. 提示词配置

主循环的检测目标、提示词和阈值都在 `config/rm_config.yaml` 的 `model` 段：

- `prompt_mode`：默认检测目标（当前 `dot_matrix`）；可用 `--target` 覆盖
- `prompt`：当前目标挂载该组第几条提示词（0 开始，改完重启）
- `thresholds.<target>`：各目标阈值（armor 0.060 / black_rect 0.080 / dot_matrix 0.060；2027-12 实测调整）
- `prompts.<target>`：各目标提示词列表，顺序与 `models/owl_text_<target>.bin/.json` 行对应。当前 armor 8 条（0 中性 / 1 蓝专用 / 2 红专用 / 3 LED 方形补充 / 4..7 旧双灯条板），dot_matrix 7 条（0 中性 / 1 蓝专用 / 2 红专用 / 3..6 旧全亮大屏）

误检过滤在 `target_filter` 段：`min_side_px` / `min_area_px` / `max_area_frac` 是三个目标通用检查；`targets.<target>` 下每个目标各自配置 `aspect_min` / `aspect_max`、位姿门限，以及 PnP 物点 `width_mm` / `height_mm`（armor 132×54，black_rect 260×200，dot_matrix 160×160；`allow_swap_wh: true` 自动识别纸张/屏幕横竖方向）。`armor` 额外保留灯条等长/平行检查，另外两个目标不走灯条规则。2027 新方屏还引入 `led_square: true`（armor / dot_matrix 各自开关）和收紧后的边界：armor aspect [0.35,6.0]、dot_matrix aspect [0.50,2.0]、dot_matrix max_depth_m 18.0（原 12.0）。

改 `prompt` 或 `prompt_mode` 后**重启程序**生效；改提示词文本后用 `./set_prompt.sh`（或 `python3 tools/gen_owl_text_embed.py`）重新生成对应目标的 bin/json。查看当前配置：

```bash
./set_prompt.sh --show
./set_prompt.sh --target dot_matrix --show
```

## 5. 离线检测与自测

```bash
# 单独跑检测器（默认 dot_matrix；可加 --target armor|black_rect|dot_matrix）
# 旧全亮 LED 大屏/旧双灯条板必须切到旧词行（3 / 4 起），自动关闭 2027 LED 聚焦通道
./build/rm_owl_detector_test --target dot_matrix --prompt-index 3 --image ~/owlvit/ref_dot_matrix.jpg --iters 10
./build/rm_owl_detector_test --target black_rect --image ~/owlvit/ref_black_rect.jpg --iters 10
./build/rm_owl_detector_test --target armor --prompt-index 4 --image ~/owlvit/100.jpg --iters 10
# 2027 新方形 LED 屏（蓝方 --prompt-index 1 分数最高，默认 0 中性词也可；红方用 armor --prompt-index 2）
./build/rm_owl_detector_test --target dot_matrix --prompt-index 1 --image <2027蓝方抽帧.jpg> --iters 5
./build/rm_infer --source ~/owlvit/ref_dot_matrix.jpg --target dot_matrix --prompt-index 3 --frames 1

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

当前测试配置：`camera.exposure.exposure_time_us: 2800`（硬约束 <3000）、`gain_db: 14.6`、`gamma_enable: true`、`gamma: 0.60`、手动白平衡 `white_balance_manual: true`（`wb_red: 1153` / `wb_green: 1024` / `wb_blue: 2751`，实测白桌 R/G≈1.00、B/G≈1.00）；其余相机自动项保持关闭。MV-CS016-10UC 没有 `GainSelector`/`GainMode`/`HCG`、Sharpness、NoiseReduction 节点；2800 µs 无补光时用 14.6 dB 增益补亮（nf10 2.56 比 6000 µs/8 dB 的 1.83 高），加补光/开大光圈可降低增益。自启服务参数 `--mode test --target black_rect --seconds 0`；2027 新装甲板/点阵屏默认新 prompt（armor prompt 0–3、dot_matrix prompt 0–3，旧词用 `--prompt-index 3`（dot）/`4`（armor））。

目标解算结果由预测线程直接推给 io 线程发 `vision_to_ec`，已删除 MPC（不再做 MPC 平滑/限幅）。`yaw_deg/pitch_deg` 始终按位置控制填解算目标角，`yaw_rate_deg_s/pitch_rate_deg_s` 同时填相邻帧目标角差分低通得到的角速度参考；`transport.ec.output_mode` 保留只为配置兼容。

## 8. 相机参数写在哪

全部相机参数在 `jetson/config/rm_config.yaml` 的 `camera.exposure` 段（PC 主副本 `E:\robomaster\视觉框架\jetson\config\rm_config.yaml` 与 Jetson `~/rm_vision/jetson/config/rm_config.yaml` 同一份内容；改完重启 `sudo systemctl restart rm-vision` 生效，不用重编）。代码在 `src/capture/mvs_camera.cpp` 的 `open()` 每次打开相机时写入，`config.cpp` 里有对应键表；PC 端 `pc/camera/camera_capture.py` 也读同一段 yaml 并写同样的节点。

| 键 | 当前值 | 说明 |
| --- | --- | --- |
| `exposure_time_us` | `2800` | 固定曝光 µs，**硬约束 <3000**（此前 6000 仅临时测试用，已作废） |
| `gain_db` | `14.6` | 固定增益 dB（节点上限 16.981）；2800 µs 无补光时用于补亮 |
| `exposure_auto` / `gain_auto` / `white_balance_auto` / `auto_bright` | 全 `false` | 代码强制关闭自动项 |
| `gamma_enable` / `gamma` | `true` / `0.60` | `GammaSelector=1(User)` + `GammaEnable=true` + `Gamma`，提亮暗部；0.5–0.8 区间 |
| `white_balance_manual` | `true` | 手动白平衡（`BalanceWhiteAuto=0`） |
| `wb_red` / `wb_green` / `wb_blue` | `1153` / `1024` / `2751` | `BalanceRatio` int 节点（1..16376），`BalanceRatioSelector` 0/1/2=Red/Green/Blue；2026-12-30 室内白桌标定（白桌 R/G≈1.00、B/G≈1.00）。照明变化需重标 |

MV-CS016-10UC 真机**没有** `GainSelector` / `GainMode` / `HCG`（不能切 HCG）、`Sharpness`、`NoiseReduction`、`BlackLevel` 数值、色温节点；有 `BalanceRatioSelector`+`BalanceRatio(int)`、`GammaSelector/GammaEnable/Gamma`、`Saturation/Hue`（默认关）。2800 µs 下 nf10 2.56 比 6000 µs/8 dB 的 1.83 高约 40%，加补光/开大光圈可降低增益；换照明后重新标定白平衡。
