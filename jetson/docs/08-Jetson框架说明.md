# 08 · Jetson 视觉框架说明
踩坑记录和故障排错单列在 [08-Jetson踩坑与排错.md](08-Jetson踩坑与排错.md)。
Jetson 上跑的是一个**八线程管线**：相机出一帧图像，沿着
「检测 → 预测 → 控制」三级流水线走一遍，最后变成给 C 板的 CAN 分片帧。
所有参数从一个 YAML 读，所有帧格式从一个 YAML 读。

相机 ──► 检测 ──► 预测 ──► 控制 ──► CAN 分片帧（0x310/0x311）──► C 板
     (Detector 接口) (PnP+EKF+弹道) (MPC)
## src 文件速查
源码按类别分在 `src/` 的子目录里；内部消息层没有 `.cpp`，是 `include/umt/`（UMT 总线）和 `include/pipeline_msgs.hpp`（线程间消息结构）；对外发送/接收在 `src/comm/`。
### app/ · 入口与运行
| 文件 | 干什么 |
| --- | --- |
| `pipeline_main.cpp` | `rm_pipeline` 主入口：多线程管线编排、运行模式、发帧/显示/存图 |
| `main.cpp` | `rm_infer` 入口：取一帧 → 默认检测器（OWL+OpenCV）→ 按阵营过滤 → 打印/画图 |
### algorithms/ · 算法
| 子目录 | 文件 | 干什么 |
| --- | --- | --- |
| `detection/` | `owl_detector.cpp`、`trt_module.cpp` | `owl_detector.cpp` 是当前默认检测器：OWL-ViT TensorRT 提案 + OpenCV 装甲板灯条精修 + 颜色分类（BS/RS）；`trt_module.cpp` 是旧 YOLO26-pose + TensorRT，保留供对照/显式回退；两者都实现 `include/detector.hpp` 的 `Detector` |
| `pnp/` | `aimer.cpp` | PnP 解算、装甲板选择、切板策略 |
| `prediction/` | `predictor.cpp` | 位置预测：自旋目标 EKF（位置、速度、角速度、板角位置） |
| `ballistics/` | `ballistics.cpp`、`angle_solver.cpp` | 弹道解算：RK4 积分和俯仰逆解；目标点→云台 yaw/pitch（含外参、延迟、自运动补偿） |
| `control/` | `mpc.cpp` | MPC 增益求解和每步控制输出（平滑、限幅） |
| `assist/` | `assist.cpp` | 辅助瞄准标记（红十字、绿环）计算和投影；`will_hit_now()` 判“当前开火会不会命中” |
### capture/ · 采集
| 文件 | 干什么 |
| --- | --- |
| `camera.cpp` | 相机配置读取和 `Camera` 抽象基类 |
| `mvs_camera.cpp` | 海康 MVS 真实相机接入（需要 MVS SDK，CMake 检测到才编） |
| `file_camera.cpp` | 离线相机：图片目录或视频循环出帧 |
### comm/ · 对外发送和接收
| 文件 | 干什么 |
| --- | --- |
| `transport.cpp` | 传输通道：SocketCAN 分片（`CanTransport`，0x310/0x311）/ 串口 / UDP / 文件、CRC16、拆帧和重同步 |
| `messages.cpp` | 对外帧编解码和链路配置：云台指令、C 板回传、辅助提示、调试帧 |
### system/ · 配置与模式
| 文件 | 干什么 |
| --- | --- |
| `config.cpp` | `rm_config.yaml` 的 YAML 子集解析和缺键/多余键诊断 |
| `runtime.cpp` | 运行模式 `test`、`stream`、`competition`、`bench` 的开关解析和启动横幅 |
### tools/ · 工具
| 文件 | 干什么 |
| --- | --- |
| `config_check.cpp` | 配置体检：列缺键、多余键、逐键对账 |
| `sim_aim.cpp` | 给仿真台编 `sim_aim.exe` 的 EKF 命令行（链接 `algorithms/prediction/predictor.cpp`） |
| `sim_solve.cpp` | 给仿真台编 `sim_solve.exe` 的弹道命令行（链接 `algorithms/ballistics/`） |
### tests/ · 测试程序
| 文件 | 干什么 |
| --- | --- |
| `armor_filter_test.cpp` | 装甲板尺寸过滤器自测（不需要 OpenCV） |
| `assist_test.cpp` | 辅助瞄准标记验收 |
| `ballistics_test.cpp` | 弹道解算和延迟补偿验收 |
| `mpc_test.cpp` | MPC 平滑性、限幅、滞后和抖动验收 |
| `predictor_test.cpp` | EKF 合成目标序列收敛验收 |
| `selector_test.cpp` | PnP + EKF + 选板 + 切换全链路验收 |
| `transport_test.cpp` | 配置解析 + CRC + 组帧拆帧 + 重同步 + CAN 分片/重组验收 |

## 1. 八个线程

主循环起 **8 个工作线程**（下表①～⑧），另加 main 线程以及 CUDA、libusb、OpenCV/OpenMP 线程池等运行时线程；它们是已经并行运行的 UMT 生产者/消费者，不是顺序调用。硬件是 6 核 Cortex-A78AE，12-29 相机 bench 实测（512×512 OWL）：sensors 56.8 fps、detection 43.4 fps（检测线程 p50 23.04 ms，其中 TRT 推理 p50 12.08 ms），`tegrastats` 的 `GR3D_FREQ` 约 30–68%（均值约 50%），整机 CPU 约 1.5 核忙——瓶颈在 detection 线程内“预处理→推理→后处理”串行，不在线程数不够。

| # | 线程 | 干什么 | 主要文件 |
|---|---|---|---|
| ① | `sensors` 采集 | 从相机 grab 一帧，clone 一份，发到总线 | `camera.cpp`、`mvs_camera.cpp` |
| ② | `detection` 检测 | 通过 `Detector` 接口调用默认检测器（OWL-ViT letterbox 预处理 + TRT 提案 + 逐提示词阈值/NMS + OpenCV 装甲板精修 + 灯条颜色分类），输出 `Detection` 列表 | `detector.hpp`；默认实现 `owl_detector.cpp`（旧 `trt_module.cpp` 保留） |
| ③ | `predict` 预测 | PnP 解算位置 → EKF 估计运动 → 选板 → 弹道解算 → 算辅助瞄准标记 | `aimer.cpp`、`predictor.cpp`、`angle_solver.cpp`、`ballistics.cpp`、`assist.cpp` |
| ④ | `control` 控制 | MPC 把目标角变成平滑、限幅过的云台指令 | `mpc.cpp` |
| ⑤ | `io` 通信 | 组 `vision_to_ec`（cmd 1，云台指令）和 `assist_to_ec`（cmd 3，操作手提示 + `will_hit`）发给 C 板；收 `ec_to_vision`（含 `gun_yaw/gun_pitch`、`cam_vx/vy/vz`） | `transport.cpp`、`messages.cpp` |
| ⑥ | `overlay` 叠加 | 画框、画车心、画预测点、画红十字绿环；显示或存 PNG | `pipeline_main.cpp` |
| ⑦ | `debug` 调试 | 组 `debug_frame` 发给 PC（只发数值不发图） | `transport.cpp`、`messages.cpp` |
| ⑧ | `image` 图像 | **只在 stream / test 模式**：把叠加后的合成画面编码成 JPEG 发给 PC | `pipeline_main.cpp`、`messages.cpp` |

电控回传的 `v0/cam_vx/cam_vy/cam_vz/gun_yaw_deg/gun_pitch_deg/mode` 等字段由 `io` 线程接收后，哪些进弹道解算、哪些只进调试帧、哪些用来判 `will_hit`，见 [config/算法参数说明.md](../config/算法参数说明.md)「电控回传参数怎么进入视觉算法」。

### 2.1 为什么这么分线程

| 线程 | 如果不分开会怎样 |
|---|---|
| 采集 | 相机在取下一帧的时候，上一帧的图像还得留着给检测用 → 必须 clone 一份 |
| 检测 | 推理要 8 ms，不能挡住采集，否则帧率掉一半 |
| 预测 | PnP + EKF 是几十毫秒级，不能挡住推理 |
| 控制 | MPC 必须以固定周期跑（50 Hz），不能被检测的抖动带偏 |
| 通信 | CAN/串口写可能阻塞，不能挡住任何计算线程 |
| 叠加 | 画图很慢（存 PNG 尤其慢），必须独立，否则会拖慢整条链 |

### 2.2 总线上的五个话题

| 话题 | 消息类型 | 谁发 | 谁收 | 内容 |
|---|---|---|---|---|
| `frames` | `FrameMsg` | 采集 | 检测 | 克隆后的图像 + 时间戳 |
| `dets` | `DetsMsg` | 检测 | 预测、叠加、调试 | `Detection` 列表（四角点 + 类别 + 置信度）+ 时间戳 |
| `target` | `TargetCmd` | 预测 | 控制 | 解算出的目标角、距离、目标板号 |
| `cmd` | `TargetCmd` | 控制 | 通信、叠加、调试 | MPC 之后最终要发的云台指令 |
| `assist` | `AssistMsg` | 预测 | 叠加、调试 | 红十字/绿环要用的数据 |

### 2.3 为什么要发两条帧给 C 板

| 帧 | cmd | 频率 | 给谁 | 干什么 |
|---|---|---|---|---|
| `vision_to_ec` | 1 | 50 Hz | 电控 | 云台转到哪、目标多远 |
| `assist_to_ec` | 3 | 25 Hz | **操作手**（经 C 板转发） | 标记坐标 + 距离数字 |

分开的理由：这两条帧的**消费者不同**。云台指令必须准、必须快（50 Hz、42 字节）；
给操作手的提示可以慢一点、内容也不一样（54 字节，带像素坐标和 `will_hit`）。混在一帧里会让
电控被迫解析自己用不上的字段，也让"操作手那侧改布局"牵动云台链路。

### 2.4 UMT 消息总线
消息总线（话题和收发）见 §2.2；UMT 容易踩的两个坑见 [08-Jetson踩坑与排错.md](08-Jetson踩坑与排错.md)「UMT 消息总线的两个坑」。

---

## 3. 源码分层

依赖只向下：上层可以调下层，下层不知道上层存在。

| 层 | 文件 | 职责 |
|---|---|---|
| 应用层 | `pipeline_main.cpp` | 八线程的创建与编排、发布订阅、运行模式 |
| 算法层 | `aimer.cpp` `predictor.cpp` `ballistics.cpp` `angle_solver.cpp` `mpc.cpp` `assist.cpp` | 选板 / EKF / 弹道 / MPC / 辅助瞄准 / `will_hit` 判定 |
| 传输层 | `transport.cpp` `messages.cpp` | 帧编解码、CRC16、重同步、CAN 7 字节分片/重组、通道（SocketCAN/串口/UDP/文件）、应用层消息 |
| 采集层 | `camera.cpp` `mvs_camera.cpp` `file_camera.cpp` | `Camera` 抽象（open/grab/close）、海康 MVS、离线图片目录 |
| 检测层 | `detector.hpp`（接口与输出契约）；默认 `owl_detector.cpp`（旧 `trt_module.cpp`） | `Detector` 抽象接口 + `Detection` 输出；OWL encoder 加载、文本 embedding 相似度、proposal NMS、OpenCV 灯条精修与 B/R 颜色分类 |
| 基础层 | `config.cpp` `types.h` `pipeline_msgs.hpp` | YAML 子集解析器、共享数据结构、UMT 消息结构 |

### 3.1 三个数据流，互相独立

| 流 | 路径 | 换协议影响它吗 |
|---|---|---|
| ① 像素流 | 相机 → `Frame` → 图像缓冲 | 不影响 |
| ② 目标流 | `Detection` → `TargetDecision` → `TargetCmd` | 不影响 |
| ③ 字节流 | `TargetCmd` / 标记坐标 → `vision_to_ec` / `assist_to_ec` 帧 → CAN 分片（0x310） | 就是它自己 |

所以想换帧格式、或者把串口换成 UDP，只动第 ③ 段，前两段一行不用改。

### 3.2 换检测器（`include/detector.hpp`）

检测线程只通过 `rm::Detector` 接口调用检测器，输出契约是 `rm::Detection`（`types.h`）：`pts[4]` 四个灯条角点（左上 → 左下 → 右下 → 右上，原图像素）、`class_id`（装甲板类别编号 0..13）、`conf`、`bbox`（调试/叠加用）。后面的 PnP/选板/EKF/弹道/MPC/传输/叠加只认 `Detection`，不依赖具体检测算法。

当前默认检测器已换为 OWL-ViT + OpenCV：`OwlDetector::load()` 加载 `models/encoder_512_fp16.engine` 并读取同目录 `owl_text_armor.json`（提示词、逐条阈值、NMS/面积上限等参数）与 `owl_text_armor.bin`（[Q,512] float32 文本 embedding）；`detect()` 做 512×512 letterbox + 归一化（与 `owl_rt.preprocess_bgr(fast=True)` 数值一致，含其 blobFromImage 均值通道顺序）→ TRT 同步推理 → 图像/文本相似度 sigmoid + argmax + 逐提示词阈值 → 跨提示词 IoU 0.55 NMS（最多 4 个提案，最小边 16px，面积上限 0.62 全图）→ 每个提案框内移植 `target_refiner.py` 的 armor 路径（ROI 外扩 15%/至少 8px、缩到 ≤256、V/W 双通道竖直开运算、连通域 minAreaRect、灯条配对含数字亮度硬条件 frac≥0.012、前 2 对、可选梯度亚像素）→ 灯条内部高彩度像素（chroma≥24）按 B−R 加权均值判蓝/红，蓝 `class_id=6`（BS）、红 `13`（RS），`conf=clamp(refine_score,0,1)`，`bbox` 为四角外接框，`pts` 顺序 TL→BL→BR→TR。颜色样本不足（<8 个彩度像素）或信号弱（|B−R|≤12）时丢弃该检测。

主循环只支持 **armor** 模式：下游 PnP 按 132×54 mm 物点解算且用类别颜色判敌我；`black_rect` / `dot_matrix` 没有物理尺寸和颜色语义，不接入主循环（元数据若 `mode != "armor"`，`load()` 或热加载会直接拒绝/保留旧配置）。提示词热加载：`OwlDetector::detect()` 开头（`maybe_reload()`）每帧用 `last_write_time`+`file_size` 检查 `owl_text_armor.json` 与 `owl_text_armor.bin`（含 `RM_OWL_TEXT_META`/`RM_OWL_TEXT_EMBED` 覆盖路径）；变化时在栈上重建一份 `TextState` 并完整校验（mode=armor、prompts/thresholds 数量、`Q×embed_dim×4` 字节、json 的 `embed_md5` 与 bin 实际 MD5、数值范围），全部通过才加锁一次性换入 prompts/thresholds/te_norm/NMS 等，失败保留旧配置并打印 `[owl] reload failed (...) keep old`（同一失败签名 ≥2s 限频，每帧重试直到成功）；成功打印 `[owl] reloaded prompts (N, md5=...): "..."@thr ...`。`OwlDetector::prompts()/thresholds()` getter 加锁返回拷贝，跨线程也不会引用悬空。日常换词在 Jetson `~/rm_vision/jetson` 下执行 `./set_prompt.sh ...`（包装 `tools/owl_prompt.py`：生成新 embedding → 先原子替换 bin 再替换 json → 默认同步写回 `~/owlvit/owl_targets.py` 和 `final_prompts.json`，`--no-sync-owl-targets` 关闭；`--show` 看当前挂载、`--from-owl-targets` 按源文件生成、`--file` 从文件读）；`tools/gen_owl_text_embed.py` 保留兼容并与 `owl_prompt.py` 共用函数。改 `rm_config.yaml`（如 `model.conf_thres`）仍需重启。亚像素默认关（`owl_text_armor.json` 的 `"subpixel": false`，环境变量 `RM_OWL_SUBPIXEL=1` 优先可临时打开）。旧的 YOLO26 + TensorRT 实现 `TrtModule` 仍在 `trt_module.cpp`，供对照/显式回退；`rm_infer` 也通过 `make_default_detector()` 使用默认检测器。

更换主循环挂载提示词的快捷命令与日志说明见 [../README.md](../README.md) 的「更换主循环挂载的提示词（OWL armor）」（`./set_prompt.sh "p1" "p2" [--threshold 0.085]` / `--show` / `--file` / `--from-owl-targets`；运行中的进程自动热加载，无需重启）。

---

## 4. 参数从哪来：`rm_config.yaml`

**唯一参数源**：`jetson/config/rm_config.yaml`。PC 的 Python 工具和 Jetson 的 C++ 读同一个文件。

```cpp
// 模块自己取自己要的（aimer.cpp 的例子）
rm::AimerConfig load_aimer_config(const cfg::Config& c) {
  cfg.fx = c.get_double("intrinsics.fx", 0);        // 点号路径寻址
  cfg.ours = parse_team_color(c.get_string("aimer.ours", "red"));
  ...
}
```

- 寻址方式：`section.sub.key`，例如 `intrinsics.fx`、`ballistics.delays_ms.vision`
- 找不到就用代码里的默认值兜底，同时把路径记进「缺键」清单
- 读过的键记下来，文件里有但没人读的列成「多余键」

### 4.1 命令行不是主入口

命令行只是**临时覆盖**。没给命令行的选项，一律取配置文件里的值：

| 命令行 | 配置文件里对应的 |
|---|---|
| `--engine` | `model.engine` |
| `--conf` | `model.conf_thres` |
| `--seconds` | `pipeline.seconds` |
| `--display` | `pipeline.display` |
| `--display-scale` | `pipeline.display_scale` |
| `--save-dir` | `pipeline.save_dir` |
| `--save-every` | `pipeline.save_every` |
| `--our-color` | `aimer.ours` |
| `--mode` | `runtime.mode` |

### 4.2 配置体检

```bash
cd ~/rm_vision/jetson && ./build/rm_config_check config/rm_config.yaml
```

输出三类：**缺键**（系统要、文件里没有）、**多余键**（文件里有、没人读）、
**逐键对账**（每个键的当前值 + 说明）。退出码 0 表示完全对得上。

`rm_pipeline` 启动时也会打一份诊断（它知道每个模块实际读了哪些键，比工具更准）。

---

## 5. 帧格式从哪来：`protocol.yaml`

**唯一定义**：`jetson/config/protocol.yaml`。三方共用：Jetson 的编码器、
PC 端的 `proto.py`、文档生成器 `gen_protocol_doc.py`。

```
SOF(0xA5) | CMD | VER | LEN(u16 LE) | PAYLOAD | CRC16(u16 LE)
```

CRC16 是 CCITT-FALSE（poly 0x1021 / init 0xFFFF / 不反射 / xorout 0x0000），
覆盖 SOF 到 PAYLOAD 末尾。标准校验值 `CRC16("123456789") = 0x29B1`。

三帧走 C 板那条链路：`vision_to_ec`(cmd 1) / `ec_to_vision`(cmd 2) / `assist_to_ec`(cmd 3)。
另外两帧走监看链路（`transport.debug`，和 C 板无关）：`debug_frame`(cmd 16) / `debug_image`(cmd 17)。
字段表见 `pc/protocol/docs/07-03-传输帧格式.md` §9。

**怎么改**：`protocol.yaml` 文件头有五种操作的逐步说明（加字段 / 删字段 / 改类型 /
加新帧 / 加变长记录），每种都写了改哪里、跑什么测试、要通知谁。

---

## 6. 四种运行模式

同一个程序要干四件事，行为却不一样，所以分模式。
模式在 `rm_config.yaml` 的 `runtime.mode`，命令行 `--mode` 可以临时覆盖。

| 模式 | 往 C 板发 | 往 PC 发 | 发合成画面 | 存图 | 显示 | 什么时候用 |
|---|---|---|---|---|---|---|
| `test` | 按配置 | 按 `transport.debug.enabled`（现在是开） | 同左 | 按配置 | 按配置 | 平时开发 |
| `stream` | 按配置（**照发**） | **强制开** | **强制开** | **强制关** | **强制关** | 调枪、调弹道时**边打边看画面** |
| `competition` | **开** | **强制关** | **强制关** | **强制关** | **强制关** | 比赛 |
| `bench` | **关** | **强制关** | **强制关** | 按配置 | **强制关** | 标定、测帧率、验证相机 |
---

## 7. 怎么跑

### 7.0 板子地址

板子的 IP 由 DHCP 分配，**会变**。工具都支持用环境变量指定：

```powershell
$env:RM_JETSON_HOST = '10.203.55.231'      # 板子当前地址
python pc\deploy\deploy_jetson.py --clean --no-run
python pc\deploy\jetson_run.py "uname -a"
```

`deploy_jetson.py` 也有 `--host` 参数，优先级：命令行 > 环境变量 > 默认值。

### 7.0b 跟 C 板的接线（2026-12-24 起走 CAN1）

Jetson 外接 CAN 适配器（SocketCAN 接口名写进 `transport.ec.device`，默认 `can0`），接到 C 板 CAN1（PD0 RX / PD1 TX，经收发器）；和发射机构、云台 Pitch 同总线，1 Mbps。

| 线 | 说明 |
|---|---|
| CAN_H / CAN_L | C 板 CAN1 ↔ Jetson CAN 适配器（CAN_H 对 CAN_H、CAN_L 对 CAN_L） |
| 终端电阻 | 总线两端各 120 Ω（C 板和适配器在两端时两头都要有） |
| 共地 | C 板与适配器必须共地 |

上电先配置 1 Mbps 并拉起接口，再启动 `rm_pipeline`：

```bash
sudo ip link set can0 up type can bitrate 1000000
candump can0        # 可选：应能看到 0x310（Jetson→C 板）和 0x311（C 板→Jetson）
```

`rm_config.yaml` 里 `transport.ec.mode: can`、`device: can0`、`tx_hz: 50`、`output_mode: position`。
帧格式是 A5 帧按 7 字节分片：0x310 发 cmd1/cmd3，0x311 收 cmd2；细节见 C 板工程 `USER_Files/2_Device/Manifold/README.md`。
旧 UART（`transport.ec.mode: serial`，40-pin 排针 `/dev/ttyTHS1`，115200）仅作兼容保留。
### 7.1 编译

```powershell
cd E:\robomaster\视觉框架
python pc\deploy\deploy_jetson.py --clean --no-run     # 上传 + 编译（不跑）
```

板子上也可以直接编：

```bash
cd ~/rm_vision/jetson && ./build.sh --clean
```

### 7.2 跑

```bash
cd ~/rm_vision/jetson

# 用相机（必须经 run_camera.sh 补 MVS 环境变量）
./run_camera.sh ./build/rm_pipeline --camera --seconds 5 --our-color red

# 用离线视频（不需要相机）
./build/rm_pipeline --source ~/rm_vision/test/3_5m58-6m10.mp4 --seconds 4

# 比赛模式：只和 C 板通信
./run_camera.sh ./build/rm_pipeline --camera --mode competition

# 台架模式：不往外发，存图看
./build/rm_pipeline --camera --mode bench --save-dir /tmp/bench
```

### 7.2b 用别人的视频跑
分辨率不一致的注意事项和自己录视频的命令见 [08-Jetson踩坑与排错.md](08-Jetson踩坑与排错.md)「分辨率和镜头不一致」。

### 7.3 在 PC 上看叠加画面（监看模式）
> 画面给 Jetson 接显示器"。实践下来这条路对"边打边看"不管用：
> 官方图传的相机不是这颗工业相机，操作手看到的画面里没有我们的框和红点；
> 给 Jetson 接显示器只能在桌面旁边站着看，上车之后没法用。
> 所以 CMD 16/17 接回来了，并且做成了独立的 `stream` 模式。

1. **Jetson 侧**开监看模式，告诉它 PC 在哪：
   ```bash
   ./run_camera.sh ./build/rm_pipeline --camera --mode stream --pc-ip 192.168.1.23 --pc-port 5600
   ```
   不给 `--pc-ip` 就用配置里的 `transport.debug.udp_host`（默认广播地址）。
2. **PC 侧**收：
   ```powershell
   python pc\monitor\viewer.py --udp 5600
   ```
   按键：空格暂停、`S` 存当前画面、`+/-` 缩放、`ESC` 退出。
3. 启动横幅会明说这一轮到底发不发图，不用猜：
   ```
   [mode] stream（监看模式：C 板照常收帧 + 叠加画面推给 PC）
           往 C 板发帧：是    往 PC 发调试帧：是    发合成画面：是    存合成画面：否    开窗口显示：否
   [dbg] 合成画面 → 255.255.255.255:5600，10.0 fps，最长边缩到 720 宽，JPEG 质量 75（约 400 KB/s）
   ```

**带宽**：720 宽 + 质量 75 的 JPEG 一帧约 40 KB，10 fps = 400 KB/s
无线丢包就把 `transport.debug.image_fps` 降到 5；要看清装甲板上的数字把 `image_quality` 提到 85。
**串口带不动**：460800 bps 只有 46 KB/s，最多 1 fps、还得缩到 480 宽。

三种接法（都在 `transport.debug` 段里切）：

| 接法 | 配置 | PC 侧命令 | 什么时候用 |
|---|---|---|---|
| UDP（推荐） | `mode: udp` | `python pc\monitor\viewer.py --udp 5600` | 实时看画面 |
| 串口 | `mode: serial` | `python pc\monitor\viewer.py --serial COM7 --baud 460800` | 没有网线时；**画面要降速**：`image_fps: 1`、`image_max_width: 480` |
| 文件（离线复盘） | `mode: file` | `python pc\monitor\viewer.py --file pc\out\rm_debug.bin` | 事后复盘"这一枪为什么偏" |

**只想看数值不要画面**：把 `send_images` 设成 false，只收 cmd 16 的数值帧，
带宽降到 1 KB/s 级别，这时候串口也能连。

**SSH 无头运行必须 `pipeline.display: false`**（`stream`/`bench`/`competition` 都强制关），
否则 imshow 会报错。板子上想直接看窗口只有 `test` 模式 + `--display` 一条路。

### 7.4 常用命令行

| 参数 | 含义 |
|---|---|
| `--camera` / `--source <路径>` | 输入源：相机 / 图片目录 / 视频文件 |
| `--engine <文件>` | TensorRT 引擎（默认取配置里的 `model.engine`，即 `models/encoder_512_fp16.engine` OWL encoder） |
| `--config <文件>` | 参数总源（默认 `config/rm_config.yaml`） |
| `--protocol <文件>` | 帧格式定义（默认 `config/protocol.yaml`） |
| `--mode test\|stream\|competition\|bench` | 运行模式 |
| `--pc-ip <IP>` / `--pc-port <端口>` | 监看通道的目标（PC 的地址）。给了它就等于这一轮开了监看，不用改配置 |
| `--our-color red\|blue` | 我方阵营（覆盖配置） |
| `--conf 0.25` | 置信度阈值 |
| `--seconds 5` | 跑几秒 |
| `--display` / `--display-scale` | 开窗口 / 缩放 |
| `--save-dir <目录>` / `--save-every N` | 存合成画面 |

### 7.5 验收程序

板子上每个模块都有独立的验收程序，出问题先跑它们：

| 程序 | 验什么 |
|---|---|
| `rm_predictor_test 150` | EKF：车心 / 速度 / 角速度 / 外推 50 ms |
| `rm_selector_test 150` | 切板策略：抖动 / 锁定板正对度 |
| `rm_ballistics_test` | 弹道：逆解回代 / k1=0 退化 / 延迟补偿 |
| `rm_mpc_test` | MPC：30° 阶跃 / 切换限幅 / 匀速滞后 / 末端抖动 |
| `rm_assist_test` | 辅助瞄准：两个标记 + 投影回画面 |
| `rm_transport_test config/rm_config.yaml config/protocol.yaml` | 配置解析 + CRC + 组帧拆帧 + 重同步 |
| `rm_config_check config/rm_config.yaml` | 配置体检：缺键 / 多余键 / 逐键对账 |
