# RoboMaster 步兵机器人视觉框架

相机：**海康 MV-CS016-10UC**（USB3，1440×1080，BGR8）
主计划与决策记录：**[docs\05-实施步骤总览.md](docs\05-实施步骤总览.md)**

---

## 目录结构

```
视觉框架\
├─ README.md                        本文件：总索引
│
├─ pc\                              ① PC 端算法脚本（按流水线编号）
│   ├─ 04_infer.py                    推理：框 + 4 灯条角点 + 类别
│   ├─ 05_corner_check.py             角点顺序一致性检查 + 拼图
│   ├─ 06_pnp.py                      灯条物点 + PnP（IPPE 双解）+ 合成自检
│   └─ vision_types.py                冻结的数据结构（Detection / Armor / TargetCmd）
│
├─ camera\                          ② 采集层（代码）
│   ├─ camera_capture.py              MVS 取流 + 参数读写 + 录像 + 交互拍照
│   └─ README.md                      用法、实测参数、五个坑、排查表
│
├─ calib\                           ③ 标定
│   ├─ 采图指南.md                    **拍多少张、位姿怎么分布、为什么这么拍**
│   ├─ 02_capture_calib.py            棋盘格采集（空格拍照，检测不到不存）
│   ├─ 03_calib.py                    标定计算 → 写回参数总源 + 合格判据检查
│   ├─ README.md                      标定流程、误差判据、坑
│   ├─ 棋盘格_8x8方格_7x7内角点.png     标定板图案（打印这个）
│   ├─ images\                        242 组采集图（png + npz + json），重标算会读
│   └─ reproj\                        重投影对比图
│
├─ jetson\                          ④ Jetson 上的 C++ 管线（P4–P9）
│   ├─ CMakeLists.txt                 g++17 + OpenCV + libnvinfer + cudart
│   ├─ config\rm_config.yaml          **参数总源**（所有模块都从这读）
│   ├─ config\protocol.yaml           **帧格式唯一定义**（Jetson/PC/文档三方共用）
│   ├─ include\  src\                 源码（types / camera / config / transport / messages / 算法）
│   ├─ build.sh  run_camera.sh        板子上编译 / 带 MVS 环境变量跑
│   └─ README.md  QUICKSTART.md       接口约定、阵营切换、实测耗时、编译坑
│
├─ tools\                           ⑤ 工具与自检（不碰硬件也能跑）
│   ├─ README.md                      工具清单与用法
│   ├─ blender_sim\                   Blender 仿真台（sim.py 为入口）
│   ├─ bridge_selftest\              PC 协议库 ↔ C 板桥接代码的跨端自检
│   └─ 其余 *.py                      协议、部署、标定、模型导出与各模块自检
│
├─ model\                           ⑥ 模型产物；PC 脚本默认读这里的 best.pt
│   ├─ best.pt                        原始权重（21.8 MB）
│   ├─ best.onnx                      导出件（9.8 MB）
│   └─ best_fp16.engine               Jetson TensorRT（8.2 MB，与芯片+TRT 版本绑定）
│
├─ docs\                            ⑦ 文档
│   ├─ 05-实施步骤总览.md             主计划（事实核对 / 决策 / 架构 / P0–P9 / 风险）
│   ├─ 06-未完成清单与实施步骤.md      未完成项总账：缺什么 / 卡在谁手上 / 完成判据
│   ├─ 07-接口文档.md                 **接口文档**：所有接口（含未实现的）+ 字段表
│   ├─ 08-Jetson框架说明.md           **Jetson 框架说明**：线程 / 分层 / 参数 / 协议 / 模式 / 排错
│   ├─ 09-2027新装甲应对方案.md        **2027 点阵屏装甲怎么办**：规则原文 / 风险 / 三层方案 / 时间表
│   ├─ 10-Blender仿真台.md           **没有实物怎么测**：Blender 渲染 / 内参验证 / 合成训练数据
│   ├─ 11-整理记录.md                 2026-12-22 的目录调整、路径迁移与还原办法
│   ├─ 相机手册-获取说明.md
│   └─ MVS工业相机客户端_用户手册_V5.1.0.pdf
│
├─ assets\                          图与图纸
│   ├─ 电控框架框图.png  draw_elec_framework.py
│   ├─ jetson管线框图.png  jetson分层框图.png  draw_jetson_framework.py
│   └─ armor\                         官方装甲板图纸（135 mm 小装甲 / 230 mm 大装甲）
│
├─ data\                            输入数据（不是运行产物）
│   ├─ XJTLU_2023_Detection_ALL\      外部公开数据集（训练/验证用，1.2 GB）
│   └─ 上交视频\                      实测视频 4 段（3_5m58-6m10.mp4 是主要测试片）
│
├─ out\                             运行输出区
│   └─ bin\                           本机已编好的 4 个仿真/自检小工具；其余子目录由脚本按需新建
│
└─ archive\                         历史产物与备份（不参与运行，可整体移走）
    ├─ out\                           2026-11～12 月初的仿真、实测与自检输出，保留原子目录名
    └─ backups\                       可再生的缓存 / Blender 自动备份 / 桥接自检编译目录
```

**脚本编号 = 流水线顺序：** 01 = `camera\camera_capture.py`，02/03 = 标定两步，04/05/06 = `pc\` 下的推理/角点/PnP。

## 快速开始

```powershell
conda activate tts0
cd E:\robomaster\视觉框架
```

克隆到新机器后，`data\`、`archive\`、`out\` 和 `calib\images\` 里的大体积数据不在 Git 仓库内，需要按原目录名放回本地。连接 Jetson 的工具从环境变量 `RM_JETSON_PASSWORD` 读取板子登录密码，不保存明文密码。

| 想做什么 | 命令 |
| --- | --- |
| 看相机在不在 | `python camera\camera_capture.py --list` |
| 自检 | `python camera\camera_capture.py --doctor` |
| 录一段 | `python camera\camera_capture.py --device 0 --seconds 10` |
| 随手拍一张 | `python camera\camera_capture.py --photo` |
| 采标定图 | `python calib\02_capture_calib.py` |
| 算标定 | `python calib\03_calib.py` |
| 不接相机自检 | `python tools\selftest_photo_mode.py` / `python tools\selftest_calib_pipeline.py` |
| 棋盘格验 PnP | `python tools\validate_pnp_chessboard.py` |
| 生成灯条纸样 | `python tools\make_light_bar_pattern.py` → `out\pattern\灯条纸样_132x54mm.pdf` |
| 纸样自检 | `python tools\selftest_pattern_mode.py` |
| **验物点尺寸·方法一** | 纸样+棋盘格贴同一硬板拍一张 → `python pc\06_pnp.py --pattern-board 图.jpg` |
| **验物点尺寸·方法二** | 挪一段量位移，拍两张 → `python pc\06_pnp.py --pattern-pair A.jpg B.jpg --delta 0.5` |
| 打印被缩放过 | 量校验尺得 L → 加 `--ruler-measured L`（剔除缩放），或重生成补偿版 `make_light_bar_pattern.py --ruler-measured L` |
| 方法一自检 | `python tools\selftest_board_ruler.py` |
| 跑推理 | `python pc\04_infer.py --images <图目录> --limit 60 --vis` |
| 查角点顺序 | `python pc\05_corner_check.py --limit 300 --sheet` |
| PnP 自检 | `python pc\06_pnp.py --synthetic` |
| 实时链路 | `python pc\06_pnp.py --camera --limit 300` |
| 导出 ONNX | `python tools\export_onnx.py` → `model\best.onnx` |
| 编 TensorRT engine | `python tools\build_engine_jetson.py`（上传 ONNX，板子上编） |
| 摸 Jetson 环境 | `python tools\probe_jetson.py` |
| **编译并跑 C++ 管线** | `python tools\deploy_jetson.py` |
| 装 MVS SDK（Jetson） | `python tools\install_mvs_jetson.py --pkg <本地安装包>`（`--check` 只看现状） |
| 板子上跑一条命令 | `python tools\jetson_run.py "cd ~/rm_vision/jetson/build && ./rm_transport_test"` |
| 传层单测 | `python tools\jetson_run.py "cd ~/rm_vision/jetson && ./build/rm_transport_test config/rm_config.yaml config/protocol.yaml"` |
| 解一段字节流 | `python tools\protocol_dump.py --file <字节流文件>` |
| **在 PC 上看叠加画面** | Jetson：`--mode stream --pc-ip <PC 的 IP>`；PC：`python tools\viewer.py --udp 5600` |

> 棋盘格的**格边毫米数**填在 `jetson\config\rm_config.yaml` 的 `camera.chessboard.square_mm`，
> 采集和标定两个脚本都读这一处，不用在命令行重复填。
>
> **所有参数**（相机、内参、外参、弹道、MPC、链路）都在 `jetson\config\rm_config.yaml`，
> 改完不用重新编译；**所有帧格式**都在 `jetson\config\protocol.yaml`，Jetson/PC/文档三方共用。
>
> **运行模式**（`runtime.mode`，也可用 `--mode` 临时切）：
> `test` 开发调试全开 ｜ `stream` **监看：C 板照常收帧 + 叠加画面推给 PC** ｜
> `competition` 比赛**只和 C 板通信**、往 PC 发与存图强制关 ｜ `bench` 台架不往外发。
> 详见 [Jetson 框架说明](docs/08-Jetson框架说明.md) §6。

## Jetson 框架

七线程管线 + UMT 消息总线，框图和逐层说明见 **[docs/08-Jetson框架说明.md](docs/08-Jetson框架说明.md)**。

![Jetson 视觉管线](assets/jetson管线框图.png)

## 当前状态

| 阶段 | 状态 |
| --- | --- |
| 相机接入 | ✅ 已通：枚举到 1 台、1440×1080 BGR8、实测 78–85 fps、录像/拍照正常<br>⚠ 2026-10-30 晚 USB 掉线，需重新插拔 |
| 相机标定 | ✅ **2026-11-06 完成（242 张）**：主点 (693, 490)、fx/fy 差 1.20%、RMS 0.8943；<br>功能判据更硬：4 点 PnP 对 49 点基准的距离相对误差 **中位 0.10%、p90 0.28%**，且误差与目标在画面里的位置**不相关**（相关系数 −0.03）—— 主点那点偏移没有造成系统性偏差；上交片段 pitch 从撞 −20.05° 限位变成 −9.53°。<br>⚠ 想再收紧：删掉倾角 >60° 的那 70 张（0.6 m 极近距离、角点误差 0.868 px）重标一次，RMS 会回到 0.4 量级 |
| 推理 | ✅ 已通：`pc\04_infer.py` + 训练好的 `best.pt`，GPU 13 ms/图（15 fps） |
| 角点顺序 | ✅ 已验：左上→左下→右下→右上（`pc\05_corner_check.py`，300 图 593 检出） |
| PnP | ✅ 已通：物点 **132 × 54 mm**（官方 2026 手册量得），真实图重投影 0.07–1.30 px（`pc\06_pnp.py`） |
| 棋盘格验 PnP | ✅ **通过（新 K）**：4 点解 vs 49 点基准，距离差中位 **−2.7 mm**、相对误差 **0.22%**，98% 样本 < 2%；**4–6 m 档仅 0.14%** |
| 实时链路 | ✅ 已通：相机 → YOLO → 角点 → PnP → TargetCmd，整链 **稳态约 55 fps（18–20 ms/帧）**；相机 78 fps 是上限 |
| ONNX | ✅ 已导出并核对：`model\best.onnx`，端到端对拍差 **0.21 px** |
| TensorRT engine | ✅ Jetson 上编好：FP16 8.6 MB，trtexec **7.50 ms** |
| **Jetson C++ 骨架** | ✅ **已跑通**：`jetson\` 编译通过，单帧 **7.3–7.6 ms**；与 PyTorch 对拍框/角点差 **0.6–0.7 px**；红蓝方切换已验证 |
| Jetson 相机 | ✅ **MVS SDK 已装到板子上**（2026-11-20 确认）：USB3 Vision 设备认到、SDK 装好，`rm_pipeline --camera` 可走真实相机；离线目录输入照旧可跑整链。<br>⚠ SDK 在板子上是**分开装的**（头文件 `/opt/MVS/include`、运行库 `~/Hikrobot/MVS/lib/aarch64`），跑之前必须经 `run_camera.sh` 补环境变量 |
| **监看通道（cmd 16/17）** | ✅ **已接回 + 上板实测（2026-11-20）**：`--mode stream` 时给 C 板的帧一个字不改，另外把叠加画面（720 宽 JPEG，10 fps）+ 数值状态用 UDP 推给 PC，`python tools\viewer.py --udp 5600` 直接看。<br>实测 8 秒收到 **77 帧画面 + 197 帧数值**，画面里检测框 / `B5` / 红十字 `drop 0.18m` / 状态字都在；**同时 `/dev/ttyTHS1` 串口是开的**，证明监看不影响自瞄 |
| 物点绝对尺寸 | ⏳ 纸样用 `python tools\make_light_bar_pattern.py` 重新生成到 `out\pattern\`，打印后量准距离拍一张即可校验 |
| 模型重训 | ⬜ **现阶段不重训**，直接用舰长训练好的 `best.pt`。<br>该模型不输出 S 类，但**板尺寸由比赛场景决定**（1v1 步兵 = 小装甲 = 132×54），不靠 class 判断，故对 1v1 链路不致命 |
| **P5 预测与选板** | ✅ **已通**：`Aimer`（PnP→EKF→选板）+ 五线程管线；EKF 板心误差 9 mm、ω 误差 6.5°/s；切板抖动 0、锁定板平均正对 23.7° |
| **P6 弹道** | ✅ **软件已通**：`rm_ballistics_test` 四项全过（逆解回代 0.01 mm、k1=0 退化差 0.0002°、延迟补偿 0.716→0.000 m）。<br>⬜ `k1`/`v0`/枪口外参待实测（`tools\calib_ballistics.py` 已就位，k1 恢复误差 0.0%） |
| **P7 输出层 MPC** | ✅ **已通**：`rm_mpc_test` 四项全过（30° 阶跃零超调、切换单帧 5.73°=限幅、匀速滞后 0.300°=一帧、限位有效）。<br>六线程管线：`sensors→detection→predict→control(MPC)→io` + `overlay` |
| **P8 辅助瞄准** | ✅ **已通**：`rm_assist_test` 六项全过（弹道下沉量对解析解、绿环落点 == 目标 0.0000 m、<br>两标记分离、重力在相机系方向、世界→相机变换、投影绿环与目标像素差 0.00 px）。<br>红线=当前炮口落点，绿环=建议发射命中点，均投在目标深度平面。<br>合成画面出口：`rm_pipeline --save-dir <目录>`（图传接线待接） |
| P9 通信与整车 | 🟡 **视觉侧软件全部就绪，板子上实测过**：帧格式（`protocol.yaml`，5 帧）+ 传输层（CRC16/组帧/重同步）+ 应用层消息 + 链路（串口/UDP/文件）全通；`rm_transport_test` 29 项全过、配置体检零缺键零冗余；**test 模式端到端验证过**（Jetson 经 UDP 把合成画面发到 PC，收到 18 帧，画面里检测框/十字/绿环都在）。<br>⬜ 未上真车：电控协议待确认、云台收角度还是角速度待定、图传转发（C 板→0x0310）未做、双目外参标定未做 |

> **参数与协议**
> | 文件 | 是什么 | 谁读 |
> | --- | --- | --- |
> | `jetson\config\rm_config.yaml` | **参数总源**：相机、内参、外参、弹道、MPC、链路 | Jetson C++、PC 端 Python |
> | `jetson\config\protocol.yaml` | **帧格式唯一定义**：SOF/CMD/VER/LEN/PAYLOAD/CRC + 各帧字段表 | Jetson 编码器、PC 工具、文档生成器 |

阻塞项：
1. 相机 USB 掉线 → 重新插拔 USB3 线（必须插 USB3 口）。
2. 模型不认 S 类 → 影响的是「按类别区分大小装甲」这条路；本项目的 1v1 场景不需要它。
3. **电控接口待确认**（见 `docs\07-接口文档.md` §15）：云台收角度还是角速度、帧格式能否直接用、波特率、开火权、能否回传真实云台角。

## 约定

- 推理与标定的**分辨率必须一致**；若推理用 ROI 裁剪，标定也要在同样的 ROI 下做。
- 相机 → 枪口的外参（P6）记在 `jetson\config\rm_config.yaml` 的 `extrinsics` 段。
- 代码里所有读写图片的地方都走 `camera_capture.imwrite()/imread()`，
  因为 OpenCV 原生的 `imwrite/imread` 在中文路径下会**静默失败**。
