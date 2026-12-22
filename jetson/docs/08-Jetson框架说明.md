# 08 · Jetson 视觉框架说明

> 这份文档讲 `jetson/` 下面那套 C++ 到底是怎么组织的：有哪些线程、数据怎么流、
> 每个文件负责什么、参数和协议从哪来、怎么跑、怎么排错。
> 配套框图：`pc/assets/jetson管线框图.png`、`pc/assets/jetson分层框图.png`

---

## 0. 一句话概括

Jetson 上跑的是一个**八线程管线**：相机出一帧图像，沿着
「检测 → 预测 → 控制」三级流水线走一遍，最后变成给 C 板的串口帧。
所有参数从一个 YAML 读，所有帧格式从一个 YAML 读。

```
相机 ──► 检测 ──► 预测 ──► 控制 ──► 串口帧 ──► C 板
         (YOLO)   (PnP+EKF+弹道) (MPC)
```

---

## 1. 管线总图

![Jetson 视觉管线 · 线程与数据流](../../pc/assets/jetson管线框图.png)

---

## 2. 八个线程

八个线程共享一份推理器和一份相机，用 **UMT 消息总线**互相传消息。

| # | 线程 | 干什么 | 主要文件 |
|---|---|---|---|
| ① | `sensors` 采集 | 从相机 grab 一帧，clone 一份，发到总线 | `camera.cpp`、`mvs_camera.cpp` |
| ② | `detection` 检测 | TensorRT 推理 + 阈值 + 逐类 NMS + 反 letterbox，出检测框 | `trt_module.cpp` |
| ③ | `predict` 预测 | PnP 解算位置 → EKF 估计运动 → 选板 → 弹道解算 → 算辅助瞄准标记 | `aimer.cpp`、`predictor.cpp`、`angle_solver.cpp`、`ballistics.cpp`、`assist.cpp` |
| ④ | `control` 控制 | MPC 把目标角变成平滑、限幅过的云台指令 | `mpc.cpp` |
| ⑤ | `io` 通信 | 组 `vision_to_ec`（cmd 1，云台指令）和 `assist_to_ec`（cmd 3，操作手提示）发给 C 板；收 `ec_to_vision` | `transport.cpp`、`messages.cpp` |
| ⑥ | `overlay` 叠加 | 画框、画车心、画预测点、画红十字绿环；显示或存 PNG | `pipeline_main.cpp` |
| ⑦ | `debug` 调试 | 组 `debug_frame` 发给 PC（只发数值不发图） | `transport.cpp`、`messages.cpp` |
| ⑧ | `image` 图像 | **只在 stream / test 模式**：把叠加后的合成画面编码成 JPEG 发给 PC | `pipeline_main.cpp`、`messages.cpp` |

### 2.1 为什么这么分线程

| 线程 | 如果不分开会怎样 |
|---|---|
| 采集 | 相机在取下一帧的时候，上一帧的图像还得留着给检测用 → 必须 clone 一份 |
| 检测 | 推理要 8 ms，不能挡住采集，否则帧率掉一半 |
| 预测 | PnP + EKF 是几十毫秒级，不能挡住推理 |
| 控制 | MPC 必须以固定周期跑（50 Hz），不能被检测的抖动带偏 |
| 通信 | 串口写是阻塞的，不能挡住任何计算线程 |
| 叠加 | 画图很慢（存 PNG 尤其慢），必须独立，否则会拖慢整条链 |

### 2.2 总线上的五个话题

| 话题 | 消息类型 | 谁发 | 谁收 | 内容 |
|---|---|---|---|---|
| `frames` | `FrameMsg` | 采集 | 检测 | 克隆后的图像 + 时间戳 |
| `dets` | `DetsMsg` | 检测 | 预测、叠加、调试 | 检测框列表 + 时间戳 |
| `target` | `TargetCmd` | 预测 | 控制 | 解算出的目标角、距离、目标板号 |
| `cmd` | `TargetCmd` | 控制 | 通信、叠加、调试 | MPC 之后最终要发的云台指令 |
| `assist` | `AssistMsg` | 预测 | 叠加、调试 | 红十字/绿环要用的数据 |

**用总线而不是函数调用的理由**：预测线程算完的东西，通信线程要用、叠加线程也要用。
如果用函数返回，得同时返回给两个人；用总线，谁需要谁订阅。

### 2.3 为什么要发两条帧给 C 板

| 帧 | cmd | 频率 | 给谁 | 干什么 |
|---|---|---|---|---|
| `vision_to_ec` | 1 | 50 Hz | 电控 | 云台转到哪、目标多远 |
| `assist_to_ec` | 3 | 25 Hz | **操作手**（经 C 板转发） | 标记坐标 + 距离数字 |

分开的理由：这两条帧的**消费者不同**。云台指令必须准、必须快（50 Hz、34 字节）；
给操作手的提示可以慢一点、内容也不一样（52 字节，带像素坐标）。混在一帧里会让
电控被迫解析自己用不上的字段，也让"操作手那侧改布局"牵动云台链路。

`assist_to_ec` 的来龙去脉见 `pc/protocol/docs/07-接口文档.md` §12.2：官方图传发送端自带相机，
我们的图像送不进去，所以只能把"标记在哪"当数据送过去，由 C 板包成官方的 0x0310 帧。

### 2.4 UMT 的两个坑（都踩过）

1. **Publisher 必须在 `main()` 里、起线程之前创建**。
   Subscriber 在绑定那一刻如果看不到 publisher，`pop_for` 会抛
   `MessageError_Stopped`（"no publisher on this message"）。
   第一次写成 `catch(...) { break; }`，结果检测线程在第一帧之前就退出了 ——
   现象是「采集 127 帧、检测 0 帧」。

2. **`pop_for` 要分开 catch 三种异常**：
   `MessageError_Timeout`（超时，正常）、`MessageError_Stopped`（还没就绪，sleep 5 ms 重试）、
   `MessageError_Empty`（空队列）。写成一个 `catch(...) { break; }` 就把线程干掉了。

---

## 3. 源码分层

![Jetson 视觉源码 · 分层与依赖](../../pc/assets/jetson分层框图.png)

依赖只向下：上层可以调下层，下层不知道上层存在。

| 层 | 文件 | 职责 |
|---|---|---|
| 应用层 | `pipeline_main.cpp` | 七线程的创建与编排、发布订阅、运行模式 |
| 算法层 | `aimer.cpp` `predictor.cpp` `ballistics.cpp` `angle_solver.cpp` `mpc.cpp` `assist.cpp` | 选板 / EKF / 弹道 / MPC / 辅助瞄准 |
| 传输层 | `transport.cpp` `messages.cpp` | 帧编解码、CRC16、重同步、通道（串口/UDP/文件）、应用层消息 |
| 采集层 | `camera.cpp` `mvs_camera.cpp` `file_camera.cpp` | `Camera` 抽象（open/grab/close）、海康 MVS、离线图片目录 |
| 推理层 | `trt_module.cpp` | TensorRT 引擎加载、letterbox、解码、NMS |
| 基础层 | `config.cpp` `types.h` `pipeline_msgs.hpp` | YAML 子集解析器、共享数据结构、UMT 消息结构 |

### 3.1 三个数据流，互相独立

| 流 | 路径 | 换协议影响它吗 |
|---|---|---|
| ① 像素流 | 相机 → `Frame` → 图像缓冲 | 不影响 |
| ② 目标流 | `Detection` → `TargetDecision` → `TargetCmd` | 不影响 |
| ③ 字节流 | `TargetCmd` / 标记坐标 → `vision_to_ec` / `assist_to_ec` 帧 → 串口 | 就是它自己 |

所以想换帧格式、或者把串口换成 UDP，只动第 ③ 段，前两段一行不用改。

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
字段表见 `pc/protocol/docs/07-接口文档.md` §9。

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

**stream（监看）模式到底干什么**：

| 项 | stream | 说明 |
|---|---|---|
| 相机采集 / 推理 / 预测 / MPC | 开 | 和比赛时完全一样 |
| 往 C 板发帧 | **照发**（`transport.ec.enabled` 怎么说就怎么做） | 所以在车上开着它，自瞄照常工作 |
| 往 PC 发数值帧（cmd 16） | 开 | 云台角、距离、飞行时间、绿环/红十字像素、逐框四角点 |
| 往 PC 发画面（cmd 17） | 开 | 叠加后的整幅图，720 宽 JPEG，默认 10 fps |
| 存合成画面 | **强制关** | 这个模式的画面是给 PC 看的，不往 SD 卡写 |
| 开板子上的窗口 | **强制关** | SSH 无头跑，`imshow` 会报错 |

用法就两条命令：

```bash
# Jetson（PC 的 IP 用 ipconfig 查；不想查就留配置里的广播地址）
./run_camera.sh ./build/rm_pipeline --engine ~/rm_vision/best_fp16.engine \
                 --camera --mode stream --pc-ip 192.168.1.23
```

```powershell
# PC
python pc\monitor\viewer.py --udp 5600
```

⚠ 监看通道走的是 `transport.debug` 段，和 C 板那条链路**完全不相干**：
独立的 socket、独立的帧，所以它开不开都不影响自瞄。它也**不能挂在串口上**——
720 宽的 JPEG 一帧约 40 KB，10 fps 就是 400 KB/s，串口 460800 也带不动。

**bench（台架）模式到底干什么**：

| 项 | bench | 说明 |
|---|---|---|
| 相机采集 | 开 | 走真实相机（`--camera`）或离线视频（`--source`） |
| 推理 + 检测 + EKF + 弹道 | 开 | 整条算法链照跑，结果和比赛时完全一样 |
| 往 C 板发帧 | **关** | 电控板可能还连着，乱发帧会干扰对方；台架阶段也常常还没接电控 |
| 往 PC 发调试帧 | **关** | 同上 |
| 存合成画面 | 按配置 | 标定和调参时 `save_dir` 给个路径，就能看到带红十字绿环的图 |
| 开窗口显示 | **强制关** | 台架模式是给无头环境用的（SSH、后台跑） |

所以 bench = "**自己算，不吭声**"：跑完整条管线但不往外发任何东西，
适合标定（要存图看）、测帧率（要排除串口和存图的干扰）、验证相机（曝光、亮度）。

⚠ 注意 bench 模式**强制**关窗口显示（不像 test 那样读配置），
所以要开着窗口看画面就用 test 模式。

`competition` 和 `bench` 的区别就一条：**比赛模式要跟 C 板说话，台架模式不说话**。

几个设计上的取舍：

- **比赛模式是「强制关」不是「读配置」**。配置文件里 `transport.debug.enabled: true`
  是为了平时开发方便留的，比赛时不该被它带偏 —— 所以比赛模式直接压死。
- **比赛模式不往硬盘写图**。赛场上 SD 卡被写坏是常事，而且存图没有任何价值。
- **台架模式不往外发**。标定、测帧率的时候电控板可能还连着，
  乱发帧会干扰对方，所以连 C 板也不发。

启动时会打一行横幅，不用猜「到底发不发、发不发图」：

```
[mode] competition（比赛模式：只和 C 板通信）
        往 C 板发帧：是    往 PC 发调试帧：否    存合成画面：否    开窗口显示：否
        参数来自 config/rm_config.yaml（模式在 runtime.mode，命令行 --mode 可临时覆盖）
```

**模式只决定「要不要做」，不决定「怎么做」** —— 帧格式、算法、参数一概不变。
所以比赛模式不会因为切了模式就少算一步或者换个参数。

---

## 7. 怎么跑

### 7.0 板子地址

板子的 IP 由 DHCP 分配，**会变**。工具都支持用环境变量指定，不用改代码：

```powershell
$env:RM_JETSON_HOST = '10.203.55.231'      # 板子当前地址
python pc\deploy\deploy_jetson.py --clean --no-run
python pc\deploy\jetson_run.py "uname -a"
```

`deploy_jetson.py` 也有 `--host` 参数，优先级：命令行 > 环境变量 > 默认值。

### 7.0b 跟 C 板的接线（2026-11-13 实测通过）

走 **40-pin 排针**，不用 USB-TTL：

| Jetson 40-pin | 信号 | 接到 C 板 |
|---|---|---|
| pin 6 | GND | GND（必须共地） |
| pin 8 | UART_TX（**出**） | C 板 **USART6 RX** |
| pin 10 | UART_RX（**入**） | C 板 **USART6 TX** |

对应设备节点 **`/dev/ttyTHS1`**（设备树 `serial@3100000` = UARTA；pinmux 里那组引脚叫 `UART1_TX_PR2/UART1_RX_PR3`）。
`/dev/ttyTHS2`（`serial@3140000` = UARTE）不是排针上那个，别选错。

⚠ 两个方向是**交叉**的：Jetson 的 TX 要接 C 板的 RX，不是 TX 接 TX。

跑之前确认串口权限（`/dev/ttyTHS1` 是 `root:dialout 660`）：

```bash
sudo usermod -aG dialout robomaster   # 加完要重新登录才生效
python3 jetson/tools/uart_probe.py            # 只读不写，直接告诉你哪个口在收帧
```

实测结果（50 Hz、53 字节/帧、CRC 全过）：
```
[serial] /dev/ttyTHS1 已打开，115200 bps 8N1
===== 电控链路 =====
  发 120 帧 / 5965 字节   收 150 帧 / 7950 字节
  CRC 错 0   重同步 0   发送失败 0
```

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
./run_camera.sh ./build/rm_pipeline --engine ~/rm_vision/best_fp16.engine \
                 --camera --seconds 5 --our-color red

# 用离线视频（不需要相机）
./build/rm_pipeline --engine ~/rm_vision/best_fp16.engine \
                 --source ~/rm_vision/test/3_5m58-6m10.mp4 --seconds 4

# 比赛模式：只和 C 板通信
./run_camera.sh ./build/rm_pipeline --engine ~/rm_vision/best_fp16.engine \
                 --camera --mode competition

# 台架模式：不往外发，存图看
./build/rm_pipeline --engine ~/rm_vision/best_fp16.engine \
                 --camera --mode bench --save-dir /tmp/bench
```

### 7.2b 拿一段别人的视频跑（分辨率不一致会怎样）

管线启动后第一帧会检查输入尺寸和标定尺寸是否一致，不一致就**按比例缩放内参**
并打警告：

`
[aimer] 输入尺寸和标定尺寸不一致，内参按 0.4444 缩放：fx=1068.1 fy=1055.4 cx=308.1 cy=218.0
[aimer] ⚠ 输入是 640×480，标定是 1440×1080。几何已按比例对齐，但如果这不是同一颗镜头，
        绝对距离不可信（只适合功能验证）。
`

⚠ **这个缩放只解决几何自洽，不解决测得准**：

- 同一颗镜头换分辨率（1440 → 720）→ 缩放是对的，距离准
- 换成**别的相机**（视角不同）→ 缩放只能让 PnP 不报错，**绝对距离会按焦距比失真**。
  比如拿一段 640×480 的手机视频当输入，它的真实焦距可能只有 300~600，
  而缩放后我们按 1068 算，距离会偏大 2~3 倍

所以：**别人的视频只能验功能**（检测、跟踪、切板、弹道、串口整条链跑不跑得通），
**自己录的视频才能验精度**（同一颗镜头 = 同一套 K）。

自己录一段的命令：

`powershell
# PC 上（相机接在 PC）录一段，把打印好的灯条纸样放在 1/2/3 m 处来回晃
python pc\camera\camera_capture.py --seconds 20 --name armortest
python pc\deploy\jetson_fetch.py put <录好的文件路径> /home/robomaster/rm_vision/test/armortest.mp4
`

`ash
cd ~/rm_vision/jetson
./build/rm_pipeline --engine ~/rm_vision/best_fp16.engine \
                 --source ~/rm_vision/test/armortest.mp4 --seconds 20
`

这样解出来的距离就是真的，可以拿卷尺量着对。

### 7.3 在 PC 上看叠加画面（监看模式）

> **2026-11-20 改回来了。** 11-13 曾经把调试链路默认关掉、推荐"数值看 C 板 serial plot、
> 画面给 Jetson 接显示器"。实践下来这条路对"边打边看"不管用：
> 官方图传的相机不是这颗工业相机，操作手看到的画面里没有我们的框和红点；
> 给 Jetson 接显示器只能在桌面旁边站着看，上车之后没法用。
> 所以 CMD 16/17 接回来了，并且做成了独立的 `stream` 模式。

三件事，按顺序：

1. **Jetson 侧**开监看模式，告诉它 PC 在哪：
   ```bash
   ./run_camera.sh ./build/rm_pipeline --engine ~/rm_vision/best_fp16.engine \
                    --camera --mode stream --pc-ip 192.168.1.23 --pc-port 5600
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

**带宽账**：720 宽 + 质量 75 的 JPEG 一帧约 40 KB，10 fps = 400 KB/s，网口随便吃。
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
| `--engine <文件>` | TensorRT 引擎（默认取配置里的 `model.engine`） |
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

---

## 8. 排错

| 症状 | 先看什么 |
|---|---|
| 一帧都收不到 | `camera.trigger_mode` 是不是 true（外触发模式下永远等不到帧） |
| 画面全黑 | 镜头盖有没有开（这个坑踩过：不是参数问题） |
| 亮度不对 | `camera.exposure.*`：曝光上限受 `min_fps` 约束，增益上限 `max_gain` |
| 改了配置没反应 | 跑 `rm_config_check`；另外程序要重启才读新配置 |
| 串口收不到数据 | 两边波特率（现在都是 **115200**）、帧格式（cmd 字、ver、字段偏移）必须一致；用 `protocol_dump.py` 解一下 |
| 收到帧但数值是乱的 | C 板侧 `Get_Length_Mismatch_Count()` 不为 0 → 两边 protocol.yaml 没同步，跑 `python pc\protocol\gen_c_header.py --check` |
| CRC 错一片 | 波特率不对，或者线没共地；`rm_transport_test` 能先自检本地帧格式 |
| 串口一个字节都收不到 | 先跑 **`python3 jetson/tools/uart_probe.py`**（只读不写）：它会把 ttyTHS1/ttyTHS2 都听一遍，直接告诉你是哪个口在收帧 |
| 帧率上不去 | 检测线程 p50/p95 在启动日志里；推理 8 ms 是主要开销 |
| 距离系统性偏 | 内参要重标（主点偏 290 px、fx/fy 差 7.9%，见 `pc/calib/采图指南.md`） |

启动日志会打印各线程的帧数和延迟统计（取帧 / 推理 / 检测线程 / 预测线程），
先看这几行，能立刻分出是相机慢、推理慢、还是算法慢。

---

## 9. 文件清单

```
jetson/
├── CMakeLists.txt              目标：rm_pipeline / rm_infer / 5 个验收程序 / rm_config_check
├── build.sh                    板子上编译（--clean 干净重来）
├── run_camera.sh               带 MVS 环境变量跑（用相机必须经它）
├── README.md  QUICKSTART.md    快速上手
├── config/
│   ├── rm_config.yaml          ★ 参数总源（全项目唯一）
│   └── protocol.yaml           ★ 帧格式唯一定义（三方共用）
├── include/
│   ├── types.h                 Detection / Armor / TargetCmd / TeamColor
│   ├── pipeline_msgs.hpp       UMT 消息结构
│   ├── camera.hpp  config.hpp  transport.hpp  messages.hpp  runtime.hpp
│   ├── aimer.hpp  predictor.hpp  ballistics.hpp  angle_solver.hpp
│   ├── mpc.hpp  assist.hpp  trt_module.h
│   └── umt/                    消息总线（三个头文件）
├── src/
│   ├── pipeline_main.cpp       ★ 七线程编排
│   ├── transport.cpp  messages.cpp   传输层
│   ├── aimer.cpp  predictor.cpp  ballistics.cpp  angle_solver.cpp
│   ├── mpc.cpp  assist.cpp     算法层
│   ├── camera.cpp  mvs_camera.cpp  file_camera.cpp   采集层
│   ├── trt_module.cpp          推理层
│   ├── config.cpp  runtime.cpp 基础层
│   └── *_test.cpp              验收程序
└── build/                      编译产物
```
