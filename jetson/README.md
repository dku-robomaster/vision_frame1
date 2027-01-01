# jetson

Jetson 上的 C++ 实时视觉主程序：相机取帧、OWL-ViT + OpenCV 检测、PnP/EKF、弹道/目标解算，以及 C 板通信。

## 目录
- [编译与运行](#编译与运行)
- [模式与检测目标](#模式与检测目标)
- [检测目标与提示词](#检测目标与提示词)
- [误检过滤](#误检过滤)
- [离线检测与自测](#离线检测与自测)
- [相机参数](#相机参数)
- [上电自启与监看](#上电自启与监看)
- [更多文档](#更多文档)

## 编译与运行

```bash
ssh robomaster@<Jetson IP>
cd ~/rm_vision/jetson
./build.sh                 # 增量编译；--clean 干净重编，-v 看详细输出
# 默认：test 模式 + dot_matrix（点阵屏），一直运行，Ctrl+C 退出
./run_camera.sh ./build/rm_pipeline --camera --seconds 0
# 连 C 板前先拉起 CAN（1 Mbps）
sudo ip link set can0 up type can bitrate 1000000
# 离线单图 / 目录 / 视频
./build/rm_pipeline --source ~/owlvit/ref_dot_matrix.jpg --mode test --target dot_matrix --seconds 1
./build/rm_pipeline --source ~/owlvit/100.jpg --mode bench --target armor --seconds 1
```

改完代码或 `config/` 后重新 `./build.sh`；真实相机必须通过 `run_camera.sh` 启动（补 MVS 环境变量）。`--seconds 0`（或负数）一直运行，`--seconds 5` 跑 5 秒自动停。

## 模式与检测目标

`--mode`（运行模式）和 `--target`（检测目标）不传就用 `config/rm_config.yaml` 里的默认值。

| `--mode` | 含义 |
| --- | --- |
| `test`（默认） | 开发/检测测试：按配置发调试帧/存图 |
| `stream` | 叠加画面推给 PC 监看，可与 C 板通信 |
| `competition` | 比赛：只和 C 板通信，关闭 PC 调试和存图 |
| `bench` | 台架：只本地采集/推理/统计，不向 C 板或 PC 发送 |

| `--target` | 检测对象 | 输出类别 |
| --- | --- | --- |
| `dot_matrix`（默认） | 点阵屏 / LED 面板（含 2027 年方形 LED 点阵屏） | 按 LED 颜色分类：蓝屏 `BS(6)` / 红屏 `RS(13)`；完整管线按 class 颜色与所选阵营过滤（我方红打蓝 BS，我方蓝打红 RS） |
| `green_tape` | 绿色电工胶带目标，尺寸与老装甲板相同（132×54 mm） | 不做颜色分类，颜色无关，固定 `BS`（蓝方小装甲，`class_id=6`）；**只允许 `--mode test`** |
| `armor` | 装甲板（含 2027 年方形 LED 点阵装甲板） | 按颜色分类：蓝 `BS(6)` / 红 `RS(13)` / 未知丢弃 |

`green_tape` 搭配其他模式会在启动前报错退出（非零），不会打开相机。示例：`./run_camera.sh ./build/rm_pipeline --camera --mode test --target green_tape --seconds 0`；`armor` 可跑比赛模式，`--mode competition --target armor`。

其它参数：`--prompt-index N` 临时固定提示词行（`dot_matrix` 只有 0/1）；`--our-color red|blue` 测试时固定我方阵营（默认跟随电控 `ec_to_vision.self_color`，上电红方，手柄 Y 键红↔蓝切换）；电控 X 键切换 AUTO(2)→ASSIST(1)→OFF(0)。`rm_infer` 和 `rm_owl_detector_test` 也支持 `--target`。

## 检测目标与提示词

检测器 `OwlDetector`（`src/algorithms/detection/owl_detector.cpp`）：`armor` / `dot_matrix` 用 OWL-ViT 出候选框，再用 OpenCV 在框内精修；`green_tape` 不走 OWL 评分，由 `include/green_tape_detector.hpp` 的 `rm::green_tape::detect()` 做纯颜色几何全图检出（HSV 绿色 mask + 轮廓四边形门槛，只取绿色面积最大的 1 个候选，conf≈0.80~1.00，输出 BS）。目标、提示词和阈值都在 `config/rm_config.yaml` 的 `model` 段：

- `prompt_mode` / `prompt`：默认检测目标（当前 `dot_matrix`，`--target` 可覆盖）与当前目标挂载的提示词行（0 开始，改完重启）。
- `thresholds.<target>`：各目标阈值，armor 0.060 / green_tape 0.020（仅配置/元数据校验，不参与判定） / dot_matrix 0.050；armor / dot_matrix 实际阈值 = max(它, `model.conf_thres`=0.04)。
- `prompts.<target>`：三套模型 `owl_text_armor` / `owl_text_green_tape` / `owl_text_dot_matrix`（`.bin/.json` 行与列表一一对应）。`armor` 1 条：`a glowing robot vehicle in a competition`；`green_tape` 1 条：`a green tape board`；`dot_matrix` 2 条：row0 Blue（我方红→敌方蓝）`center badge colored led armor panel showing emitting a blue 3`，row1 Red（我方蓝→敌方红）`a glowing bright red armor box with the number 3 in red lights`，运行中按我方阵营自动切行，`--prompt-index 0/1` 显式固定。

2027 年方形 LED 点阵屏在 5 m 抽帧里只有约 35×30 px，整图送 512 的 OWL 只剩约 13 px，分数极低。`target_filter.targets.<armor|dot_matrix>.led_square: true` 开启 LED 聚焦通道：高亮蓝/红 LED 颜色候选 → 选最大候选裁 4× ROI（≥112 px）→ OWL → LED 方框精修；严格候选为空时走 relaxed fallback，精修轮廓因过曝断环时用框内颜色像素外接方形兜底。`dot_matrix` 与 `armor` 都以原精修路径优先，返回空时走 LED 方框路径。PC（RTX 3060 + HF OWL-ViT 512，PC 512 C++ refine 真命中口径）复现 2027 官方 216 帧：蓝 106/106=100%（错配红帧 7/110，额外蓝集 `newarmor_out/frames` 101/101）、红 110/110=100%（错配蓝帧 31/106，额外红集 `frames_red3` 99/99）；Jetson 真机 TensorRT 以板端结果为准。改 `prompt` 或 `prompt_mode` 后**重启程序**生效；改提示词文本后用 `./set_prompt.sh`（或 `python3 tools/gen_owl_text_embed.py`）重新生成对应目标的 bin/json，`./set_prompt.sh --show` 查看当前配置。

## 误检过滤

误检过滤配置在 `config/rm_config.yaml` 的 `target_filter` 段，规则定义在 `include/armor_filter.hpp` 的 `TargetFilterRule`：通用凸性/最短边/面积/面积占比/长宽比，加位姿的深度、正面朝向、重投影、IPPE 两支深度比。`src/algorithms/pnp/aimer.cpp` 的 `solve_armor_pnp` 在 PnP 前查通用几何、PnP 后查位姿，按当前目标取 `target_filter.targets.<armor|green_tape|dot_matrix>.*`；`src/system/config.cpp` 有键表校验。`armor` 另查灯条等长/平行（`strip_len_diff_tol` 0.40、`strip_parallel_tol_deg` 30.0），`green_tape` 和 `dot_matrix` 不做灯条检查。三个目标各自一组独立规则：长宽比、PnP 物理尺寸（armor 132×54、green_tape 132×54、dot_matrix 160×160 mm）、深度、正面朝向、重投影等，完整数值见 `config/rm_config.yaml` 的 `target_filter.targets` 和 [config/算法参数说明.md](config/算法参数说明.md)。`green_tape` 与 `dot_matrix` 各按自己的规则过滤。

## 离线检测与自测

```bash
# 单独跑检测器（默认 dot_matrix；可加 --target armor|green_tape|dot_matrix）
./build/rm_owl_detector_test --target dot_matrix --our-color red --image <蓝方抽帧.jpg> --iters 5   # 自动 row0
./build/rm_owl_detector_test --target dot_matrix --our-color blue --image <红方抽帧.jpg> --iters 5  # 自动 row1
./build/rm_owl_detector_test --target green_tape --image <绿色胶带目标图.jpg> --iters 10
./build/rm_owl_detector_test --target armor --image ~/owlvit/100.jpg --iters 10
./build/rm_config_check config/rm_config.yaml config/protocol.yaml
./build/rm_transport_test config/rm_config.yaml config/protocol.yaml
# 另有 rm_predictor_test 150、rm_ballistics_test 等模块验收程序
```

## 相机参数

全部在 `config/rm_config.yaml` 的 `camera.exposure` 段；改完重启 `sudo systemctl restart rm-vision` 生效，不用重编。`src/capture/mvs_camera.cpp` 的 `open()` 每次打开相机时写入，`src/system/config.cpp` 有键表；PC 端 `pc/camera/camera_capture.py` 读同一段。

| 键 | 当前值 | 说明 |
| --- | --- | --- |
| `exposure_time_us` | `2800` | 固定曝光 µs，**硬约束 <3000** |
| `gain_db` | `14.6` | 固定增益 dB（节点上限 16.981） |
| `gamma_enable` / `gamma` | `true` / `0.60` | 提亮暗部 |
| `white_balance_manual` / `wb_red` / `wb_green` / `wb_blue` | `true` / `1153` / `1024` / `2751` | 手动白平衡，2026-12-30 室内白桌标定；照明变化需重标 |

自动曝光/增益/白平衡/自动调亮全部 `false`（代码强制关闭）；MV-CS016-10UC 没有 `GainSelector` / `GainMode` / `HCG`、`Sharpness`、`NoiseReduction` 节点。

## 上电自启与监看

免密登录与免密 sudo 已配好；systemd 服务 `rm-vision.service` 上电拉起 `can0` 并运行 `run_camera.sh ./build/rm_pipeline --camera --mode test --target green_tape --seconds 0`（自启服务显式 `--target green_tape`，覆盖 yaml 的 `model.prompt_mode: dot_matrix`）。启动前的 `wait_can.sh` 最多等 `WAIT_CAN_SECS`（默认 3 秒）就放行；无 CAN/总线无帧时 `CanTransport`（`src/comm/transport.cpp`）进入降级、不写发送队列，每 3 秒复位 `can0`，总线重新有帧自动恢复。相机连续 5 次取帧失败会主动退出，由 systemd 自动重启并重新打开相机。

```bash
sudo systemctl status rm-vision
journalctl -u rm-vision -f
sudo systemctl stop rm-vision        # 手动跑程序前先停服务，否则相机被占用
sudo systemctl start rm-vision
```

PC 看调试画面（Jetson 发到 `transport.debug.udp_host`，当前 `10.203.1.81`，端口 `5600`）：`python pc\monitor\viewer.py --udp 5600`，加 `--record` 录像。

单帧上限 `transport.debug.image_max_bytes: 30000`，超限自动降 JPEG 质量/缩图。目标解算结果由预测线程直接发 `vision_to_ec`（无 MPC）：`yaw_deg/pitch_deg` 为位置控制目标角，`yaw_rate_deg_s/pitch_rate_deg_s` 为角速度参考。

## 更多文档

模块说明与排错见 [docs/08-Jetson框架说明.md](docs/08-Jetson框架说明.md)、[docs/08-Jetson踩坑与排错.md](docs/08-Jetson踩坑与排错.md)；参数含义见 [config/算法参数说明.md](config/算法参数说明.md)；提示词工具见 [tools/README.md](tools/README.md)。PC 的 `jetson\` 是主副本，板子 `~/rm_vision/jetson` 是上传副本，改完上传/编译。
