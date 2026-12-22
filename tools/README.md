# tools —— 工具与自检脚本

不需要相机就能验证代码链路的自检。改完采集/标定/协议代码后跑一遍，
能省掉"到底是代码错了还是硬件掉了"的排查时间。

```powershell
conda activate tts0
cd E:\robomaster\视觉框架
$env:PYTHONIOENCODING='utf-8'    # 不然中文输出可能报编码错
```

## 一、自检（不碰硬件）

| 脚本 | 验证什么 | 期望结果 |
| --- | --- | --- |
| `selftest_photo_mode.py` | 拍照模式的按键逻辑（假后端 + 假按键） | 拍到 3 张、ESC 干净退出、图能读出来，输出 `OK` |
| `selftest_calib_pipeline.py` | 标定整条链路（物理一致地合成棋盘格图 → 调真 `03_calib.py`） | RMS ≈ 0.025 px，还原出的内参与真值一致，退出码 0 |
| `selftest_board_ruler.py` | 「棋盘格当尺子」验物点尺寸的方法本身对不对 | 通过 |
| `selftest_pattern_mode.py` | 灯条纸样识别模式 | 通过 |
| `proto.py --selftest` | **帧格式**：CRC 标准值、组帧拆帧往返、CRC 错、重同步、变长区 | 17 项全过 |
| `gen_protocol_doc.py --check` | `protocol.yaml` 自洽性（命令字重复、u8 溢出等） | 通过 |
| `gen_c_header.py --check` | **C 板侧协议头**和 `protocol.yaml` 是不是同步的 | 同步则退出码 0 |
| `bridge_selftest/run.py` | **跨端一致性**：PC 侧协议库 ↔ C 板侧桥接代码，两套独立实现对撞 | 37 项全过 |
| 板子上 `rm_config_check` | **配置体检**：缺键 / 多余键 / 逐键对账（见下） | 对得上则退出码 0 |

两个 selftest 会自己清理临时目录，不留垃圾。

## 二、配置体检（`rm_config_check`）

参数总源 `jetson/config/rm_config.yaml` 和代码要对得上。这个工具专门查这件事：

```bash
# 板子上（不依赖 OpenCV/TensorRT，单独能跑）
cd ~/rm_vision/jetson && ./build/rm_config_check config/rm_config.yaml
```

三类输出：

| 输出 | 含义 | 怎么办 |
| --- | --- | --- |
| `[缺键]` | 系统需要、但文件里没有 | 按提示补上（现在会用默认值兜底，但说明配置没写全） |
| `[多余键]` | 文件里有、但没有任何程序会读 | 删掉，或者检查是不是拼错了键名 |
| `[逐键对账]` | 每个必需键的当前值 + 说明 | 核对手上这份是不是你以为的那份 |

退出码 0 = 完全对得上；1 = 有缺键或多余键；2 = 文件读不了。

**「必需键清单」写在 `jetson/src/config.cpp` 的 `required_keys()` 里** ——
代码新增了一个参数，要记得往那里加一条，否则体检工具不知道有这个键。

`rm_pipeline` 启动时也会自己打一份同样的诊断（它知道每个模块实际读了哪些键，比工具更准）。

## 三、协议工具（读 `jetson/config/protocol.yaml`，格式改了不用改代码）

| 脚本 | 干什么 |
| --- | --- |
| `proto.py` | 协议库：CRC16-CCITT-FALSE、schema、Payload、组帧/拆帧、业务层编解码 |
| `protocol_dump.py` | 字节流 → 人能看懂的文本（`--file` 文件 / `--serial COMx` 串口；`--save-img` 存合成画面） |
| `find_screen_quad.py` | **2027 点阵屏装甲**：找「发光矩形」的四个角，外观无关、不需要训练 |
| `functional_test.py` | **功能验收**：拿一段视频跑完整管线，把输出拆开逐项检查（帧完整性 / 数值 / 连续性 / 时序 / 一致性 / 画面）|
| `viewer.py` | **看 Jetson `--mode stream` 送来的叠加画面**（`--udp` / `--file` / `--serial`），叠数值状态 |
| `gen_protocol_doc.py` | 从 `protocol.yaml` 生成 Markdown 字段表（07 文档里那张表） |
| `gen_c_header.py` | 从 `protocol.yaml` 生成 **C 板侧**的协议头文件（`dvc_manifold_proto.h`）—— C 板那边不共用我们的头文件，靠这个保持同步 |
| `bridge_selftest/run.py` | 跨端一致性自检：PC 侧协议库 ↔ C 板侧桥接代码（需要 g++） |
| `uart_probe.py` | **查线**：只读不写，看某个串口上有没有视觉链路的帧（确认接线/端口/波特率对不对） |

**实时看叠加画面**（Jetson 上开监看模式，PC 这边收；C 板的帧照发不受影响）：

```bash
# Jetson：--pc-ip 给 PC 的地址，不给就用配置里的广播地址
./run_camera.sh ./build/rm_pipeline --engine ~/rm_vision/best_fp16.engine \
                 --camera --mode stream --pc-ip 192.168.1.23
```

```powershell
# PC：收图 + 数值，空格暂停、S 存图、+/- 缩放
python tools\viewer.py --udp 5600
```

链路参数在 `jetson/config/rm_config.yaml` 的 `transport.debug` 段
（`mode: udp`、`send_images: true`、`image_fps`、`image_max_width`、`image_quality`）。
网线稳可以到 15 fps；无线丢包就降到 5。**串口带不动画面**，只能看数值。

板子 IP 会变，用环境变量指定，不用改代码：

```powershell
$env:RM_JETSON_HOST = '10.203.55.231'
python tools\deploy_jetson.py --clean --no-run
```

典型用法：

```powershell
# 板子上跑完，把两条链路的字节流传回来
python tools\jetson_fetch.py get /tmp/rm_debug.bin out\rm_debug.bin
python tools\jetson_fetch.py get /tmp/rm_ec_rx.bin out\rm_ec_rx.bin

# 看视觉发出去的指令
python tools\protocol_dump.py --file out\rm_ec_rx.bin --limit 5
```

## 四、部署与板子操作

`deploy_jetson.py`、`build_engine_jetson.py`、`jetson_run.py`、`jetson_fetch.py`、`probe_jetson.py`、`install_mvs_jetson.py`、`setup_pinyin_jetson.py`、`functional_test.py` 连接板子时从环境变量 `RM_JETSON_PASSWORD` 读取登录密码。先在当前终端设置（不要提交到仓库）：

```powershell
$env:RM_JETSON_PASSWORD = '<Jetson 的 robomaster 登录密码>'
```

部分脚本也支持临时传 `--password`；不设置密码时脚本会直接报错退出。

| 脚本 | 干什么 |
| --- | --- |
| `deploy_jetson.py` | 上传 `jetson/` 到板子并编译（`--clean` 干净重来，`--no-run` 只编译） |
| `jetson_run.py` | 在板子上跑一条命令并带回输出：`python tools\jetson_run.py "cd ~/rm_vision/jetson/build && ./rm_transport_test"` |
| `jetson_fetch.py` | 传文件：`get <板子路径> <本地>` / `put <本地> <板子路径>` |
| `probe_jetson.py` | 摸板子环境（系统/内存/TensorRT/OpenCV/相机），只读 |
| `install_mvs_jetson.py` | 装海康 MVS SDK（`--check` 只看现状） |
| `build_engine_jetson.py` | 在板子上把 ONNX 编成 TensorRT engine |
| `setup_pinyin_jetson.py` | 给板子装拼音输入法（`--check`） |

## 五、标定与模型

| 脚本 | 干什么 |
| --- | --- |
| `export_onnx.py` | `best.pt` → ONNX + 数值核对 |
| `calib_ballistics.py` | 弹道打点反解 `v0`/`k1`（`--write` 写回 `rm_config.yaml` 的 `ballistics` 段） |
| `validate_pnp_chessboard.py` | 用标定图验 4 点 PnP |
| `make_light_bar_pattern.py` | 生成 1:1 灯条纸样（132×54 mm） |

## selftest_calib_pipeline.py 的原理

给定一个**已知的**内参 K 和随机位姿 (R, t)，棋盘格平面到像面的映射就是一个单应矩阵：

```
p_img  ~  K [ r1  r2  t ] p_board
```

用它把棋盘格纹理 warp 成"照片"。这样合成出来的数据集在物理上是自洽的，
所以拿真 `03_calib.py` 去标定，**应该**能把 K 还原出来、RMS 应该极小。

真值 fx=fy=1180.0、cx=720.0、cy=540.0、零畸变；实测还原 fx=1180.62、cx=720.09、RMS 0.025 px。
数字对不上就说明代码被改坏了。

> 注意：这个自检用的是"平面 + 针孔"模型。真实相机有畸变、有噪声，
> 实拍数据的 RMS 会在 0.2~1 px 量级，不会像自检这么低——这是正常的。
