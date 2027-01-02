# 08 · Jetson 视觉框架说明
踩坑记录和故障排错单列在 [08-Jetson踩坑与排错.md](08-Jetson踩坑与排错.md)。
Jetson 上跑的是一个**八线程管线**：相机出一帧图像，沿着
「检测 → 预测 → 控制」三级流水线走一遍，最后变成给 C 板的 CAN 分片帧。
所有参数从一个 YAML 读，所有帧格式从一个 YAML 读。

相机 ──► 检测 ──► 预测（目标解算）──► CAN 分片帧（0x310/0x311）──► C 板
     (Detector 接口) (PnP+EKF+弹道+目标解算)
## src 文件速查
源码按类别分在 `src/` 的子目录里；内部消息层没有 `.cpp`，是 `include/umt/`（UMT 总线）和 `include/pipeline_msgs.hpp`（线程间消息结构）；对外发送/接收在 `src/comm/`。
### app/ · 入口与运行
| 文件 | 干什么 |
| --- | --- |
| `pipeline_main.cpp` | `rm_pipeline` 主入口：多线程管线编排、运行模式、发帧/显示/存图 |
| `main.cpp` | `rm_infer` 入口：取一帧 → 默认检测器（`armor`/`dot_matrix` 走 OWL+OpenCV，`green_tape` 走 HSV 几何候选→ROI OWL prompt 评分确认→亚像素精修）→ 按阵营过滤 → 打印/画图 |
### algorithms/ · 算法
| 子目录 | 文件 | 干什么 |
| --- | --- | --- |
| `detection/` | `owl_detector.cpp`、`trt_module.cpp` | `owl_detector.cpp` 是当前默认检测器：`armor` / `dot_matrix` 走 OWL-ViT TensorRT 评分框选 + OpenCV 框内精修（`armor` 灯条配对+颜色分类 BS/RS，灯条为空时走 LED 方框；`dot_matrix` 颜色候选聚焦 ROI→OWL→`refine_led_square_in_box`，按 led_color 输出蓝屏 BS(6)/红屏 RS(13)）；`green_tape` 走 HSV 几何候选（`include/green_tape_detector.hpp`，含亚像素拟合）→候选 bbox 中心 3.5× ROI 512×512→OWL-ViT 当前 prompt 最大 sigmoid 门控→通过才输出（固定 BS(6)）；`trt_module.cpp` 是旧 YOLO26-pose + TensorRT，保留供对照/显式回退；两者都实现 `include/detector.hpp` 的 `Detector` |
| `pnp/` | `aimer.cpp` | PnP 解算（`solve_armor_pnp` 在 PnP 前/后按当前目标做 `target_filter` 过滤）、最近目标选择与切板策略 |
| `prediction/` | `predictor.cpp` | 位置预测：自旋目标 EKF（位置、速度、角速度、板角位置） |
| `ballistics/` | `ballistics.cpp`、`angle_solver.cpp` | 弹道解算：RK4 积分和俯仰逆解；目标点→云台 yaw/pitch（含外参、延迟、自运动补偿） |
| `assist/` | `assist.cpp` | 辅助瞄准标记（红十字、绿环）计算和投影（红十字/绿环从枪口 `extrinsics` 出发；`project_to_referee_pixel` 把相机系点按 `referee_camera` 投到裁判/图传相机画面）；`will_hit_now()` 判“当前开火会不会命中” |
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
| `config.cpp` | `rm_config.yaml` 的 YAML 子集解析、缺键/多余键诊断和 `target_filter` / `model` 键表校验 |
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
| `armor_filter_test.cpp` | 误检过滤器自测：旧装甲板判据 + armor/green_tape/dot_matrix 通用几何/独立长宽比/位姿规则（不需要 OpenCV） |
| `assist_test.cpp` | 辅助瞄准标记验收 |
| `ballistics_test.cpp` | 弹道解算和延迟补偿验收 |
| `predictor_test.cpp` | EKF 合成目标序列收敛验收 |
| `selector_test.cpp` | PnP + EKF + 选板 + 切换全链路验收 |
| `transport_test.cpp` | 配置解析 + CRC + 组帧拆帧 + 重同步 + CAN 分片/重组验收 |

## 1. 八个线程

主循环起 **8 个工作线程**（下表①～⑧），另加 main 线程以及 CUDA、libusb、OpenCV/OpenMP 线程池等运行时线程；它们是已经并行运行的 UMT 生产者/消费者，不是顺序调用。硬件是 6 核 Cortex-A78AE，12-29 相机 bench 实测（512×512 OWL）：sensors 56.8 fps、detection 43.4 fps（检测线程 p50 23.04 ms，其中 TRT 推理 p50 12.08 ms），`tegrastats` 的 `GR3D_FREQ` 约 30–68%（均值约 50%），整机 CPU 约 1.5 核忙——瓶颈在 detection 线程内“预处理→推理→后处理”串行，不在线程数不够。

| # | 线程 | 干什么 | 主要文件 |
|---|---|---|---|
| ① | `sensors` 采集 | 从相机 grab 一帧，clone 一份，发到总线 | `camera.cpp`、`mvs_camera.cpp` |
| ② | `detection` 检测 | 通过 `Detector` 接口调用默认检测器：`armor` 走 OWL-ViT letterbox 预处理 + TRT 提案 + 阈值/NMS + 框内 OpenCV 精修（蓝 BS(6)/红 RS(13)/未知丢弃）；`dot_matrix` 颜色候选初筛→`choose_led_focus` 裁 4× ROI→OWL-ViT 模型评分框选→`refine_led_square_in_box` 精修→按 led_color 输出蓝 BS(6)/红 RS(13)；`green_tape` 走 HSV 几何候选 `green_tape::detect()`→3.5× 正方 ROI 512×512→OWL-ViT 当前 prompt 最大 sigmoid ≥ max(0.020, conf_thres) 确认→输出该候选（固定 BS(6)），输出 `Detection` 列表 | `detector.hpp`；默认实现 `owl_detector.cpp`（旧 `trt_module.cpp` 保留） |
| ③ | `predict` 预测 | 按当前目标的 `target_filter` 规则过滤误检（`solve_armor_pnp` 在 PnP 前/后检查） → PnP 解算位置 → EKF 估计运动 → 选板 → 弹道解算 → 算辅助瞄准标记 | `aimer.cpp`、`armor_filter.hpp`、`predictor.cpp`、`angle_solver.cpp`、`ballistics.cpp`、`assist.cpp` |
| ⑤ | `io` 通信 | 组 `vision_to_ec`（cmd 1，云台指令）和 `assist_to_ec`（cmd 3，操作手提示 + `will_hit`）发给 C 板；收 `ec_to_vision`（含 `gun_yaw/gun_pitch`、`cam_vx/vy/vz`） | `transport.cpp`、`messages.cpp` |
| ⑥ | `overlay` 叠加 | 画框、画车心、画预测点、画红十字绿环（工业相机内参 + `extrinsics`）；同一组 3D 标记点另按 `referee_camera` 投到裁判相机像素，写 `g_ref_*` 给 io 线程组 `assist_to_ec`；显示或存 PNG | `pipeline_main.cpp` |
| ⑦ | `debug` 调试 | 组 `debug_frame` 发给 PC（只发数值不发图） | `transport.cpp`、`messages.cpp` |
| ⑧ | `image` 图像 | **只在 stream / test 模式**：把叠加后的合成画面编码成 JPEG 发给 PC | `pipeline_main.cpp`、`messages.cpp` |

电控回传的 `v0/cam_vx/cam_vy/cam_vz/gun_yaw_deg/gun_pitch_deg/mode` 等字段由 `io` 线程接收后，哪些进弹道解算、哪些只进调试帧、哪些用来判 `will_hit`，见 [config/算法参数说明.md](../config/算法参数说明.md)「电控回传参数怎么进入视觉算法」。
`camera_motion` 自运动补偿默认启用：平动用 `cam_vx/vy/vz`，转动由 `gun_yaw_deg/gun_pitch_deg` 到达时刻差分 + 低通估计云台角速度（相机与云台/枪口刚体安装），`solve_with_lead` 按 `p ← R(ω·t_flight)·p + v_cam·t_flight` 补偿；EC 帧过期（>250 ms）或角度跳变时转动估计按 0。需真机实测校准 EC 角度噪声与延迟。

### 2.1 为什么这么分线程

| 线程 | 如果不分开会怎样 |
|---|---|
| 采集 | 相机在取下一帧的时候，上一帧的图像还得留着给检测用 → 必须 clone 一份 |
| 检测 | 推理要 8 ms，不能挡住采集，否则帧率掉一半 |
| 预测 | PnP + EKF 是几十毫秒级，不能挡住推理 |
| 输出 | 预测线程解算的目标角直接进 `vision_to_ec`（不再经 MPC 平滑/限幅），位置角与角速度参考一起发，电控自己闭环 |
| 通信 | CAN/串口写可能阻塞，不能挡住任何计算线程 |
| 叠加 | 画图很慢（存 PNG 尤其慢），必须独立，否则会拖慢整条链 |

### 2.2 总线上的五个话题

| 话题 | 消息类型 | 谁发 | 谁收 | 内容 |
|---|---|---|---|---|
| `frames` | `FrameMsg` | 采集 | 检测 | 克隆后的图像 + 时间戳 |
| `dets` | `DetsMsg` | 检测 | 预测、叠加、调试 | `Detection` 列表（四角点 + 类别 + 置信度）+ 时间戳 |
| `cmd` | `TargetCmd` | 预测 | 通信、叠加、调试 | 预测线程解算出的目标角/角速度、距离、目标板号（直接下发，无 MPC） |
| `assist` | `AssistMsg` | 预测 | 叠加、调试 | 红十字/绿环要用的数据 |

### 2.3 为什么要发两条帧给 C 板

| 帧 | cmd | 频率 | 给谁 | 干什么 |
|---|---|---|---|---|
| `vision_to_ec` | 1 | 75 Hz | 电控 | 云台转到哪、目标多远 |
| `assist_to_ec` | 3 | 25 Hz | **操作手**（经 C 板转发） | 标记坐标（`px_frame=1`：裁判/图传相机画面，`referee_camera` 外参+内参投影）+ 距离数字 |

分开的理由：这两条帧的**消费者不同**。云台指令必须准、必须快（75 Hz，`round(1000/75)=13 ms` 节拍、42 字节）；
给操作手的提示可以慢一点、内容也不一样（25 Hz，`round(1000/25)=40 ms` 节拍、54 字节，带像素坐标和 `will_hit`）。混在一帧里会让
电控被迫解析自己用不上的字段，也让"操作手那侧改布局"牵动云台链路。

`io` 线程的发送节拍与解算帧率解耦：每个 `transport.ec.tx_hz` 节拍都尝试发送，无新 `TargetCmd` 时零阶保持重发最新 cmd（`ts_ms` 刷新为发送时刻）；超过过期阈值（`min(100 ms, transport.ec.timeout_ms)`）没有新 cmd 就不再重发旧目标，非 OFF 档回显 `cur_mode` 并改发 `valid=0`、`yaw/pitch` 为最近电控回传 gun 角的无目标心跳，`assist_to_ec` 仍按 `assist_hz` 发送且此时 `valid=0`。

两路辅助坐标的分工：PC 监看画面（工业相机原图）上的红十字/绿环用 `intrinsics`（工业相机）+ `extrinsics`（相机→枪口）；`assist_to_ec` 的 `aim_px/drop_px/target_px` 由 overlay 线程把同一组相机系 3D 点（目标预测命中位置、红十字、绿环）再按 `referee_camera`（相机→裁判/图传相机外参 + 裁判相机内参）投影，`px_frame=1`、`img_w/img_h=referee_camera.img_w/img_h`。`referee_camera` 默认是占位值（单位旋转/零平移、1280×720 占位内参），未标定也按占位值投影；标定见 `pc\calib\docs\采图指南--外参.md`。

`fire_ready` / `will_hit` 是同一份几何判定（io 线程每轮算一次 `geo_hit`）：距离带/转速收敛/非外推（`cmd.shoot_flag`）且 `will_hit_now` 命中——用当前实际云台角（EC 回传 300 ms 内优先，否则 `cmd` 角）、枪口外参 `extrinsics`、出膛前 `delays_ms.shoot` 内按 `camera_motion` 角速度估计的枪管转动，算红十字在目标深度平面的落点，与 `am.tgt_cam`（已含 vision+solve+comm+shoot+flight 提前量）比 `|dx|≤armor.half_w`、`|dy|≤armor.half_h`。不是红绿像素重合；不含操作手反应时间。`assist.operator_reaction_ms`（默认 150）只把操作手看到的绿环/预测目标点再外推这么多毫秒（`AssistMsg::tgt_react_cam`），不改自动瞄准角与 `fire_ready`/`will_hit`。`debug_frame.fire_ready` 读 io 写出的 `g_fire_ready`，与 `vision_to_ec.fire_ready` 同源。

### 2.4 UMT 消息总线
消息总线（话题和收发）见 §2.2；UMT 容易踩的两个坑见 [08-Jetson踩坑与排错.md](08-Jetson踩坑与排错.md)「UMT 消息总线的两个坑」。

---

## 3. 源码分层

依赖只向下：上层可以调下层，下层不知道上层存在。

| 层 | 文件 | 职责 |
|---|---|---|
| 应用层 | `pipeline_main.cpp` | 八线程的创建与编排、发布订阅、运行模式 |
| 算法层 | `aimer.cpp` `predictor.cpp` `ballistics.cpp` `angle_solver.cpp` `assist.cpp` | 选板 / EKF / 弹道 / 辅助瞄准 / `will_hit` 判定 |
| 传输层 | `transport.cpp` `messages.cpp` | 帧编解码、CRC16、重同步、CAN 7 字节分片/重组、通道（SocketCAN/串口/UDP/文件）、应用层消息 |
| 采集层 | `camera.cpp` `mvs_camera.cpp` `file_camera.cpp` | `Camera` 抽象（open/grab/close）、海康 MVS、离线图片目录 |
| 检测层 | `detector.hpp`（接口与输出契约）；默认 `owl_detector.cpp`（旧 `trt_module.cpp`） | `Detector` 抽象接口 + `Detection` 输出；`armor`/`dot_matrix` 用 OWL encoder + OpenCV 框内精修（`dot_matrix` 颜色候选聚焦 ROI→OWL→`refine_led_square_in_box`，按 led_color 输出蓝 BS(6)/红 RS(13)）；`green_tape` 用 `include/green_tape_detector.hpp` HSV 几何候选（含亚像素拟合）→ROI OWL prompt 评分确认→精修输出（固定 BS(6)） |
| 基础层 | `config.cpp` `types.h` `pipeline_msgs.hpp` | YAML 子集解析器、共享数据结构、UMT 消息结构 |

### 3.1 三个数据流，互相独立

| 流 | 路径 | 换协议影响它吗 |
|---|---|---|
| ① 像素流 | 相机 → `Frame` → 图像缓冲 | 不影响 |
| ② 目标流 | `Detection` → `TargetDecision` → `TargetCmd` | 不影响 |
| ③ 字节流 | `TargetCmd` / 标记坐标 → `vision_to_ec` / `assist_to_ec` 帧 → CAN 分片（0x310） | 就是它自己 |

所以想换帧格式、或者把串口换成 UDP，只动第 ③ 段，前两段一行不用改。

### 3.2 换检测器（`include/detector.hpp`）

检测线程只通过 `rm::Detector` 接口调用检测器，输出契约是 `rm::Detection`（`types.h`）：`pts[4]` 四个角点（左上 → 左下 → 右下 → 右上，原图像素）、`class_id`（装甲板类别编号 0..13）、`conf`、`bbox`（调试/叠加用）。后面的 PnP/选板/EKF/弹道/传输/叠加只认 `Detection`，不依赖具体检测算法。

当前默认检测器 `OwlDetector`（OWL-ViT 路线 + 时序/亚像素增强）：`armor` 与 `dot_matrix` 走 OWL-ViT TensorRT 评分框选 + OpenCV 框内精修（`dot_matrix` 颜色候选→4×ROI→OWL→`refine_led_square_in_box`，每帧实测再入 `PlateTracker`）；`green_tape` 走 HSV 几何候选 `include/green_tape_detector.hpp`（绿色 mask→连通域→四边形门槛→胶带卷剥离 r=12/16/20/24→凸包边线 TLS 亚像素拟合→四角复验，不过回退粗四角/丢弃→只返回 top-1）→候选 bbox 中心 3.5× 正方形 ROI（≥64、≤min(W,H)、越界平移回图内）→resize 512 送 OWL-ViT→用当前 prompt row0 `a green tape board` 在 256 proposal 上的最大 sigmoid 分数门控（实际阈值 = max(thresholds.green_tape=0.020, conf_thres=0.02)=0.020）→通过才输出几何候选（固定 BS(6)，conf=几何质量分），分数不足返回空；同步 `detect()` 与异步 `submit_async()/collect_async()` 都生效（异步 submit 阶段算一次候选并缓存进双槽，collect 后处理复用）。`OwlDetector::load()` 三个目标都加载 `models/encoder_512_fp16.engine` 与对应 `owl_text_<target>` 文本 embedding；配置兼容：目标取 `model.prompt_mode` / `--target` / `RM_OWL_TARGET`（默认 `dot_matrix`）；`model.prompts.<target>`、`model.thresholds.<target>`、`model.prompt`、`owl_text_<target>.json/.bin` 启动时按 OWL 原规则校验（`armor` 1 条、`green_tape` 1 条、`dot_matrix` 2 条 row0 Blue / row1 Red），`set_active_prompt_row()` 按我方阵营切换 `dot_matrix` 实际送 OWL 的提示词行。改配置或提示词后重启生效，改文本仍用 `./set_prompt.sh` 重新生成 bin/json。

精修与输出：`armor` 走灯条配对并采样灯条内部彩度像素按 B−R 判蓝/红（蓝 `class_id` 6=BS，红 13=RS，未知丢弃）。`dot_matrix` 在 `refine_in_box_target` 里先走 `find_panel_scaled` 彩色高饱和面板路径（V=max、S=C/V≥0.75、轮廓/凸包/4 点近似，score=0.55+0.25·sat_frac+0.10·fill），返回空时走 `refine_led_square_in_box` LED 方框路径：颜色 mask 最大轮廓 `minAreaRect` 作初值，严格轮廓路径（fill≥0.55）在亮环 mask 凸包上用边线 TLS 亚像素拟合（法向扫描候选 + 凸包顶点分组 TLS 后备，仅当与亮环 mask IoU 高于旧 minAreaRect 才采用；向内 0.99 收缩校正采样偏置；不调用 outer_quad_fit 外扩到灰壳）；过曝断环、fill 0.22~0.55 时保留框内颜色像素外接方形兜底；取方框内实测主导色 `led_color`：蓝屏 BS(6)/红屏 RS(13)，旧彩色面板路径不带颜色时回退当前生效提示词行。`dot_matrix` 每帧 OWL 实测再送入 `plate_tracker.hpp` 的 `PlateTracker`（每色最多 6 个多板假设 + 四槽环模型；只在预测板位/环槽位 ROI 小图内用 `led_square` 局部候选 + 颜色支撑核实恢复，恢复 conf≤0.48，纯预测不输出；`RM_DOT_TRACK=0` 回退旧单帧 OWL 输出）。`green_tape` 由 `include/green_tape_detector.hpp` 的 `rm::green_tape::detect()` 做 HSV 几何候选（亚像素拟合）：H∈[58,102]、S≥50、V≥35、G≥R+16、G≥B−2；5×5 椭圆闭 + 3×3 开；连通域面积 ≥ max(800 px², 0.05% 整图)；四边形门槛、粘连胶带卷剥离（r=12/16/20/24 椭圆开运算；150 帧实测首次通过半径 12 三帧、16 一帧、24 两帧；旧表到 96 会让 photo_012/014 的胶带卷干扰轮廓穷举大核，单帧 171/661 ms）后做凸包边线 TLS 亚像素拟合；精修后的四角必须重新通过几何复验（凸性、最短边≥4 px、四边形面积≥80 px²、aspect∈[0.45,2.60]、fill∈[0.86,1.10]，与 target_filter.targets.green_tape 的 PnP 前规则同口径），不过回退未拟合的合格粗四角、粗四角也不过则丢弃（修复真机 TLS 精修把四角拉成极瘦长/畸形四边形的问题）；按绿色面积只输出唯一 top-1 候选（`detect()` 末尾 resize(1)，调用方 `gc.front()` + postprocess 只 push 1 个 Detection，owl_detector_test 150 帧每帧 dets=1、multi=0），不做颜色分类，固定输出 BS(6)，conf = 几何质量分（实测 0.778~0.993，中位 0.826）；候选 bbox 中心 3.5× 正方形 ROI（≥64、≤min(W,H)）resize 512 送 OWL-ViT，对 row0 prompt `a green tape board` 取 256 proposal 最大 sigmoid，实际阈值 max(0.020, conf_thres=0.02)=0.020，通过才输出；Jetson 真机 150/150 命中（全部 class 6=BS），OWL score 0.0280~0.7133、p5 0.0435、中位 0.2620、max 0.7133（150/150 pass，阈值 0.020）；输出 aspect 0.5739~1.5061（规则 [0.45,2.60]，非凸 0，最短边≥54.91 px）；photo_005/006 两帧因精修后 fill 0.830/0.838<0.86 回退粗四角（其余 148 帧四角逐位不变；两帧 OWL 分数 0.0696→0.0435、0.0488→0.0335 仍高于 0.020）。整管线实测：隔离 bench（停服务，离线 150 张 JPG，8 s，两次）sensors 56.7/56.6 fps、detection/overlay/predict 53.3/53.6 fps，pre p50 13.7~14.2 ms / p95 19.3~20.2 ms、infer p50 11.60/11.61 ms、post p50 0.37 ms（优化前 44.5 fps，pre p50 14.10 / p95 20.01 ms，open 巨帧 p99 102 ms）；真实相机独立 8 s：sensors 78.9 fps、detection/overlay/predict 57.5 fps（服务长跑 58.7~60.2 fps）；图传 25.0 fps。四角 TL→BL→BR→TR、bbox=四角外接框；`armor`/`dot_matrix` 的 conf=clamp(refine score)。

2027 年方形 LED 点阵屏：外圈 LED 点阵边框 + 中央点阵数字，整块蓝/红同色；5m@15mm 在 1440×810 上约 35×30px，整图送 512 的 OWL 只剩约 13 px、分数极低。`target_filter.targets.<armor|dot_matrix>.led_square: true`（默认开）启用聚焦通道：`find_led_square_candidates` 在 0.5× 最近邻缩略图上做蓝/红颜色筛选（严格：蓝 B−G>64,B−R>104,B>194；红 R−G>64,R−B>89,R>194；闭/膨/连通域 + 宽高/面积/长宽比门槛），候选框回原图做 ROI 结构初筛（过曝亮芯比例/亮度方差/内圈饱和度，排除实心蓝箱红桶）；严格候选为空时走 relaxed fallback（蓝 B−G>24,B−R>24,B>60；红 R−G>24,R−B>24,R>60，按过曝点或暗屏高对比内圈低饱和放行）；`choose_led_focus` 选面积最大候选裁 4× ROI（边长 max(112, 4×候选长边)，封顶整帧）送 OWL-ViT（Q=1，当前生效提示词行评分+argmax+NMS），输出框加 ROI 偏移映回原图；`refine_led_square_in_box` 用颜色 mask 最大轮廓 `minAreaRect` 初值 + 亮环 mask 边线 TLS 亚像素拟合（凸包顶点 TLS 后备，只在优于旧四角时采用）精修四角（过曝断环、fill 0.22~0.55 时用框内颜色像素外接方形兜底）并取方框内实测主导色 `led_color`，蓝屏输出 BS(6)、红屏输出 RS(13)；旧 `find_panel_scaled` 路径不带颜色时回退当前提示词行。`armor` 旧灯条配对返回空时同样走 LED 方框路径。`led_square` 由 `target_filter` 直接开关，不按 prompt 行号门控。Jetson 真机 TensorRT 本次板端全量实测 2027 官方 216 帧：蓝 106/106=100%（BS=class 6）、红 110/110=100%（RS=class 13）；`dot_matrix` 每帧 OWL 实测再入 `PlateTracker` 多板假设/四槽环/遮挡 ROI 局部恢复（恢复 conf≤0.48、纯预测不输出；`RM_DOT_TRACK=0` 回退旧单帧 OWL）；四角 TLS 拟合对官方 216 帧：99 帧 IoU 改善 / 6 帧变差（其余 111 帧保持旧四角），IoU 均值 0.8030→0.8124、Chamfer 均值 2.0629→1.9061px（旧 minAreaRect→新拟合）；PC HF 历史复现为蓝 105/106、红 108/110（本次未重跑 PC HF）。

误检过滤：配置在 `rm_config.yaml` 的 `target_filter` 段，规则定义在 `include/armor_filter.hpp` 的 `TargetFilterRule`（通用凸性/最短边/面积/面积占比/长宽比 + 位姿深度/正面朝向/重投影/IPPE 两支深度比），`src/system/config.cpp` 有键表校验。`src/algorithms/pnp/aimer.cpp` 的 `solve_armor_pnp` 在 PnP 前查通用几何、PnP 后查位姿，按当前检测目标（`aimer.set_target(effective_target)`，来源 `--target` > `RM_OWL_TARGET` > `model.prompt_mode`）取 `target_filter.targets.<armor|green_tape|dot_matrix>.*`；`armor` 另查灯条等长/平行（`strip_len_diff_tol` / `strip_parallel_tol_deg`），`green_tape` / `dot_matrix` 不做灯条检查。armor / green_tape / dot_matrix 各自一组独立规则：长宽比（默认 armor [0.35,6.0] / green_tape [0.45,2.60] / dot_matrix [0.50,2.0]）、PnP 物理尺寸（132×54 / 132×54 / 160×160 mm，`allow_swap_wh` 按观测宽高自动交换）、深度范围、是否要求正面朝向、重投影上限等，数值见 [config/算法参数说明.md](../config/算法参数说明.md)「误检过滤（target_filter）」与 yaml。长宽比用投影后的四边：宽 = 上下边均值、高 = 左右边均值；整图面积由 predict 线程每帧 `aimer.set_frame_size(dm.img.cols, dm.img.rows)` 更新，帧尺寸无效时跳过占比上限；`RM_AIMER_DEBUG=1` 时被剔除的检测会打印目标名、原因、aspect、宽高和对应规则。overlay 线程与 cmd16 调试线程发送检测前也用同一套 `target_filter_quad` + 当前目标 rule（`target_filter_rule_for`，整图面积 = 当前帧 `dm.img.cols*rows`）做 PnP 前几何过滤：不合格检测不画进 canvas、不进 viewer/保存帧、不计入调试帧 det；`[ovl][filter]` / `[dbg][filter]` 打印 raw/pass/drop 计数（stderr）。Aimer 内部完整的 PnP 前/后过滤保持不变。`green_tape` 与 `dot_matrix` 各按自己的规则过滤。颜色过滤：`armor` 与 `dot_matrix` 都按 class 颜色与所选阵营 `is_enemy` 过滤——蓝 BS(6) / 红 RS(13)，我方红打蓝屏 BS、我方蓝打红屏 RS，错配色检测被滤掉。predict 线程只把敌方检测送入 Aimer（`Aimer::step` 内同样执行 `is_enemy`），overlay 也只画敌方检测的黄色框 + 四个红色角点 + 类别名；`target_id` 按敌方基址映射（我方红：蓝 BS 6 → 板号 7；我方蓝：红 RS 13 → 13-7+1 = 板号 7）。只有 `green_tape` 不做颜色分类、固定输出 BS(6) 且颜色无关：predict 全部送入 Aimer（`Aimer::step` 内跳过 `is_enemy`），overlay 画全部检测的黄色框 + 四个红色角点 + 类别名；其 `target_id` 按 BS→板号 7。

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

运行模式与检测目标的组合规则：默认是 `runtime.mode: test` + `model.prompt_mode: dot_matrix`（点阵屏）；`armor`、`dot_matrix` 允许所有模式；`green_tape`（绿色电工胶带目标）只允许 `test`，`stream` / `competition` / `bench` 在 `rm_pipeline` 启动（打开相机/引擎）前就会打印包含当前 `--mode` 与 `green_tape` 的错误并以非零退出码结束。`rm_pipeline --seconds 0`（或负数）表示一直运行，直到 Ctrl+C（SIGINT/SIGTERM）或其它线程把 `g_running` 置 false；`--seconds > 0` 保持定时退出。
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

`rm_config.yaml` 里 `transport.ec.mode: can`、`device: can0`、`tx_hz: 75`、`assist_hz: 25`、`output_mode: position`。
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

### 7.2a 主循环检测吞吐与发送频率（2026-12-30）

默认检测器在 `rm_pipeline` 里走双槽异步流水（`OwlDetector::submit_async/collect_async`）：`armor` 与 `dot_matrix` 均由 GPU 推理（OWL encoder + 文本评分）与 CPU 预处理/后处理重叠，单 worker 按提交顺序 FIFO 发布 `DetsMsg`，`seq/ts` 不乱序；`green_tape` 在 `submit_async()` 里先算 `green_tape::detect()` 候选并缓存到该帧双槽，以候选 bbox 中心 3.5× 正方形 ROI 预处理后同样送 GPU OWL 推理，`collect_async()` 用当前 prompt 最大 sigmoid 分数门控后输出。隔离 bench（停相机服务，离线源 6s）：`dot_matrix` blue detection 81.2 fps / predict 50.4 fps、red 79.8 / 52.4 fps；与 green_tape 相机服务+25fps 图传并发时 detection 39.3~40.6 fps（`RM_DOT_TRACK=0` 对照 39.3 fps，tracker post 开销 +0.12 ms，属服务资源竞争而非 tracker）。`green_tape` OWL 路线整管线实测（停服务，离线 `/tmp/green_jpg` 150 张 8 s，`--mode test --target green_tape`）：优化前 44.5 fps（sensors 56.9、pre p50 14.10 ms/p95 20.01 ms、infer p50 11.62 ms、post p50 0.38 ms）→ 优化后两次 53.3/53.6 fps（sensors 56.7/56.6、overlay/predict 53.3/53.6、pre p50 14.24/13.66 ms、p95 19.34/20.23 ms、infer p50 11.60/11.61 ms、post p50 0.37 ms）；真实相机独立 8 s：sensors 78.9 fps、detection/overlay/predict 57.5 fps；`rm-vision.service` 真实相机长跑 58.7~60.2 fps。优化点：`green_tape::detect` 的胶带卷剥离半径表从 r=12..96 收到 12/16/20/24（150 帧候选与四角不变，失败轮廓不再穷举大核）；`preprocess` 无填充满幅（green_tape 512×512 ROI）时跳过 3 MB 清零与临时 float Mat，直接 convertTo 写入 pinned 平面（数值 0 差异）；精修后四角复验+回退与 top-1 约束不改变 148/150 帧四角，OWL 分数分布仅 photo_005/006 两帧下降（仍 150/150 pass）。

15 W 模式实测（`./run_camera.sh ./build/rm_pipeline --camera --mode bench --seconds 6`，两次，旧 75/25 配置）：sensors 78.9 fps，detection 67.9 fps，GPU 区间 p50 14.5 ms，预处理 p50 4.0 ms / 后处理 p50 0.76 ms；「取帧→检测完成」p50 29.3 ms / p95 34.9 ms（同二进制同步回退 + 容量 2 队列对照：39.8 / 46.6 ms，吞吐 48.8 fps）。`transport.ec.tx_hz: 75`（`Channel::should_send` 取整节拍 13 ms ≈ 76.9 Hz 上限）；file 后端（不碰 CAN）实测 vision_to_ec 实发 68.0 fps、间隔 p50 14.7 ms / p95 14.8 ms，assist_to_ec 实发 25 Hz。真实 C 板与 CAN 物理总线未在环。2027-01-02 回退 OWL 路线后，板端用离线官方帧目录满速输入 `--mode bench --target dot_matrix`（8 s）实测：蓝帧 106 张三次，detection 79.6/79.6/78.9 fps、overlay 79.6/79.6/78.9 fps、predict 61.2/62.0/61.2 fps、sensors 82.3/82.3/82.0 fps，总处理 629/630/624 帧（78.6/78.75/78.0 帧/秒）；红帧 110 张一次，sensors 78.4 fps、detection 77.4 fps、overlay 77.4 fps、predict 62.0 fps、总处理 612 帧（76.5 帧/秒）。检测-预处理 p50 5.4~5.9 ms、推理 p50 11.1~11.2 ms、检测-后处理 p50 1.0~1.1 ms、取帧→检测完成 p50 21.5~24.6 ms。整条管线检测/叠加吞吐与预测线程均 >50 fps；`tx_hz: 75`（13 ms 节拍）、`assist_hz: 25`（40 ms 节拍）、`operator_reaction_ms: 150.0`。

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
   不给 `--pc-ip` 就用配置里的 `transport.debug.udp_host`（当前为 PC 的实际 IP 单播地址；广播 `255.255.255.255` 在部分 PC/路由器上收不到，收不到时填 PC 的 `ipconfig` 地址）。
2. **PC 侧**收：
   ```powershell
   python pc\monitor\viewer.py --udp 5600
   python pc\monitor\viewer.py --udp 5600 --record      # 收到首帧后开始录像，退出时保存
   python pc\monitor\viewer.py --udp 5600 --seconds 5   # 跑 5 秒自动退出/保存
   ```
   按键：空格暂停、`S` 存当前画面、`+/-` 缩放、`ESC` 退出。
3. 启动横幅会明说这一轮到底发不发图，不用猜：
   ```
   [mode] stream（监看模式：C 板照常收帧 + 叠加画面推给 PC）
           往 C 板发帧：是    往 PC 发调试帧：是    发合成画面：是    存合成画面：否    开窗口显示：否
   [dbg] 合成画面 → 10.203.1.81:5600，25.0 fps，最长边缩到 640 宽，JPEG 质量 65，单帧≤26000 B（约 635 KB/s），底图=无叠加以供PC矢量重画
   ```

**发送节拍**：图像线程订阅容量 1 的 `canvas` 队列（只保留最新一帧），把取到的新帧留在 `pending`，到 `1000 / image_fps` 的累加节拍才缩图、编码并发送；节拍没到不再丢弃刚取到的新帧。超时/落后一个周期就重排下一次时刻，不连续补发。`ts_ms` 始终是这张 canvas 的采集时刻，`seq` 每发一帧递增；`clean_base: true` 时发的是无叠加底图，PC 端按 cmd16 坐标重画矢量叠加。
**单帧大小**：当前 640 宽 + 质量 65 的无叠加底图 JPEG 约 19 KB（实测中位 18884 B，整条 UDP 数据报最大约 19 KB，低于 36 KB 的丢包阈值）。`transport.debug.image_max_bytes: 26000` 限制单帧（帧头+JPEG+CRC）大小：超限时自动降 JPEG 质量（最低 35），仍超就缩图；0 表示不限。无线丢包就把 `image_fps` 降到 20 或更低；要看清装甲板上的数字把 `image_quality` 提到 75–85（同样受 `image_max_bytes` 约束，超限会自动降质量）。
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
| `--target armor\|green_tape\|dot_matrix` | 检测目标（覆盖 yaml `model.prompt_mode`；默认 `dot_matrix`；`green_tape` 只允许 `--mode test`） |
| `--prompt-index N` | 提示词索引（覆盖 yaml `model.prompt`，所选目标组内 0 起） |
| `--pc-ip <IP>` / `--pc-port <端口>` | 监看通道的目标（PC 的地址）。给了它就等于这一轮开了监看，不用改配置 |
| `--our-color red\|blue` | 我方阵营（覆盖配置） |
| `--conf 0.02` | 置信度全局下限（覆盖 yaml `model.conf_thres` 0.02；实际阈值 = max(thresholds[target]=armor 0.060 / dot_matrix 0.050 / green_tape 0.020, conf)；green_tape 用 ROI OWL prompt 分数门控） |
| `--seconds 5` | 跑几秒；`--seconds 0`（或负数）一直运行到 Ctrl+C |
| `--display` / `--display-scale` | 开窗口 / 缩放 |
| `--save-dir <目录>` / `--save-every N` | 存合成画面 |

### 7.5 验收程序

板子上每个模块都有独立的验收程序，出问题先跑它们：

| 程序 | 验什么 |
|---|---|
| `rm_predictor_test 150` | EKF：车心 / 速度 / 角速度 / 外推 50 ms |
| `rm_selector_test 150` | 切板策略：抖动 / 锁定板正对度 |
| `rm_ballistics_test` | 弹道：逆解回代 / k1=0 退化 / 延迟补偿 |
| `rm_assist_test` | 辅助瞄准：两个标记 + 投影回画面 |
| `rm_transport_test config/rm_config.yaml config/protocol.yaml` | 配置解析 + CRC + 组帧拆帧 + 重同步 |
| `rm_config_check config/rm_config.yaml` | 配置体检：缺键 / 多余键 / 逐键对账 |


## green_tape 加固（2027-01-02：live 失焦误检、四角拟合、时序平滑）

- 四角拟合：`green_tape_detector.hpp` 新增矩形约束边线拟合 `refine_quad_fit_rect`（沿四条边外法向密集采样 → 每边 RANSAC+TLS 稳健直线（内点容差 1.25 px）→ 对边方向软平行（对边方向差 ≤30° 取内点加权平均公共方向，强透视保留各自方向）→ 沿公共法向取各自内点投影中位数定边线位置 → 相邻边线求交得四角（四角一定是拟合边线交点），迭代 3 轮；要求内点 RMS≤1.8 px、单边最大 RMS≤2.0 px、内点率≥0.35，不过则回退旧独立 TLS 精修或粗四角。`method` 仍为 `green_quad+contour` / `green_quad+open<r>`。
- 最终四角门槛：凸性、四个内角∈[50°,130°]、最短边≥40 px、连通域面积≥max(2000 px², 0.12% 整图)、aspect∈[0.45,2.60]、fill∈[0.86,1.10]（新拟合的 fill 分子用 max(轮廓面积, 凸包面积)，防反光缺口低估）；quad 内颜色/材质门：严格绿（H∈[58,102]、S≥50、V≥35、G≥R+16、G≥B−2）像素占比≥0.62 且 G−R 均值≥24.0。不过颜色门的候选不进 top-1、不触发 OWL。`thresholds.green_tape` 保持 0.020。
- 时序：`OwlDetector` green_tape 输出做轻量平滑（与上一帧角点平均位移 ≤max(6 px, 0.08×对角线) 时按 α=0.65 加权；位置跳变需连续 2 帧在同一新位置才确认，跳变第一帧不输出；连续 3 帧无候选或 OWL 未过则重置；`reset_tracking()` 同时清零，逐图评测每图独立首帧直接输出）。
- 实测（Jetson 板端，150 张 PNG）：150/150 命中、150/150 走新拟合（内点 RMS 0.266–0.484 px）、class6=150、class13=0、multi=0、OWL pass 150/150；对边方向差中位 0.00°（旧 4.15°、p95 10.3°）、输出内角 69.9°–110.1°（旧 59.6°–117.1°）；与绿色 mask 轮廓 Chamfer 均值 4.66 px（旧 14.22 px；中位 2.08 vs 2.03 px）、IoU 均值 0.8983（旧 0.8941；粘连卷帧 009/010/011 旧版四角错位 IoU=0、Chamfer 445–633 px，新版 IoU 0.50–0.52、Chamfer 6.4–7.6 px，分母含粘连胶带卷）。live 杂物原图 160 帧（两批）离线 0 候选 0 det；隔离 bench 52.3/52.5 fps；25 fps 图传不变。
- 已知遗留：大面积绿色塑料袋/包装等软质绿色物颜色、四边形几何都接近目标，仍可能通过（2027-01-02 12:48 在线 12 s 282 帧：真绿板 3 帧 BS 0.988–0.994 框住，绿色袋 3 帧 BS 0.870–0.906 误检）；待下一轮加纹理/高光/平面一致性判据。
