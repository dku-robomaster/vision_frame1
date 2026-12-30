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
| `main.cpp` | `rm_infer` 入口：取一帧 → 默认检测器（OWL+OpenCV）→ 按阵营过滤 → 打印/画图 |
### algorithms/ · 算法
| 子目录 | 文件 | 干什么 |
| --- | --- | --- |
| `detection/` | `owl_detector.cpp`、`trt_module.cpp` | `owl_detector.cpp` 是当前默认检测器：OWL-ViT TensorRT 提案 + OpenCV 三目标框内精修（armor 灯条+颜色分类 BS/RS；dot_matrix 彩色面板；black_rect 暗矩形；后两者输出 BS）；`trt_module.cpp` 是旧 YOLO26-pose + TensorRT，保留供对照/显式回退；两者都实现 `include/detector.hpp` 的 `Detector` |
| `pnp/` | `aimer.cpp` | PnP 解算、三目标独立误检过滤（target_filter）、最近目标选择与切板策略 |
| `prediction/` | `predictor.cpp` | 位置预测：自旋目标 EKF（位置、速度、角速度、板角位置） |
| `ballistics/` | `ballistics.cpp`、`angle_solver.cpp` | 弹道解算：RK4 积分和俯仰逆解；目标点→云台 yaw/pitch（含外参、延迟、自运动补偿） |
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
| `armor_filter_test.cpp` | 误检过滤器自测：旧装甲板判据 + 三目标通用几何/独立长宽比/位姿规则（不需要 OpenCV） |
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
| ② | `detection` 检测 | 通过 `Detector` 接口调用默认检测器（OWL-ViT letterbox 预处理 + TRT 提案 + 阈值/NMS + 按当前目标的 OpenCV 框内精修；armor 做灯条颜色分类，dot_matrix/black_rect 输出 BS），输出 `Detection` 列表 | `detector.hpp`；默认实现 `owl_detector.cpp`（旧 `trt_module.cpp` 保留） |
| ③ | `predict` 预测 | 按当前目标规则过滤误检 → PnP 解算位置 → EKF 估计运动 → 选板 → 弹道解算 → 算辅助瞄准标记 | `aimer.cpp`、`armor_filter.hpp`、`predictor.cpp`、`angle_solver.cpp`、`ballistics.cpp`、`assist.cpp` |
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
| 算法层 | `aimer.cpp` `predictor.cpp` `ballistics.cpp` `angle_solver.cpp` `assist.cpp` | 选板 / EKF / 弹道 / MPC / 辅助瞄准 / `will_hit` 判定 |
| 传输层 | `transport.cpp` `messages.cpp` | 帧编解码、CRC16、重同步、CAN 7 字节分片/重组、通道（SocketCAN/串口/UDP/文件）、应用层消息 |
| 采集层 | `camera.cpp` `mvs_camera.cpp` `file_camera.cpp` | `Camera` 抽象（open/grab/close）、海康 MVS、离线图片目录 |
| 检测层 | `detector.hpp`（接口与输出契约）；默认 `owl_detector.cpp`（旧 `trt_module.cpp`） | `Detector` 抽象接口 + `Detection` 输出；OWL encoder 加载、按目标文本 embedding 相似度、proposal NMS、OpenCV 三目标精修（armor 灯条+B/R 颜色分类；dot_matrix 彩色面板；black_rect 暗矩形） |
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

当前默认检测器是 OWL-ViT + OpenCV：`OwlDetector::load()` 加载 `models/encoder_512_fp16.engine`，支持三个检测目标 `armor`（装甲板）/ `black_rect`（复写纸）/ `dot_matrix`（点阵屏）。默认目标取 `rm_config.yaml` 的 `model.prompt_mode`（当前 `dot_matrix`，命令行 `--target armor|black_rect|dot_matrix` 或 `RM_OWL_TARGET` 可覆盖）；提示词组取 `model.prompts.<target>`，阈值取 `model.thresholds.<target>`（armor 0.060 / black_rect 0.080 / dot_matrix 0.060；2027-12 起），索引取 `model.prompt`（`--prompt-index N` 或 `RM_OWL_PROMPT_INDEX` 可覆盖）；`RM_OWL_CONFIG` 可覆盖 yaml 路径（默认 `config/rm_config.yaml`）。只挂载所选目标的一条提示词（Q=1）和 `models/owl_text_<target>.bin` 对应行，实际阈值 = max(thresholds[target], model.conf_thres)，`conf_thres` 默认 0.04；改 prompt 索引或阈值后重启主循环生效，不再热加载。`owl_text_<target>.json` 提供 `mode/prompts/thresholds/embed_file/embed_dim/embed_md5/nms_iou/max_area_frac/min_box_px/max_props/max_targets/subpixel` 并校验 mode、prompt 列表与 yaml 对应组一致、行数/md5/阈值范围；改 prompt 文本后用 `tools/gen_owl_text_embed.py --target <target>` 或 `./set_prompt.sh --target <target>` 重新生成该目标 bin/json（2027-12 重新生成：armor `embed_md5=fc6c5c2478855aef9c0dcd7348af323d` 8 行、dot_matrix `embed_md5=ee13533ad7bbe552a95a08ea1fe95ca4` 7 行）。

精修与输出：`armor` 走既有灯条配对路径，并采样灯条内部彩度像素按 B−R 判蓝/红（蓝 `class_id` 6=BS，红 13=RS，未知丢弃）；`dot_matrix` 只走 `_find_panel_scaled` 彩色高饱和面板路径（V=max、S=C/V≥0.75、轮廓/凸包/4 点近似，score=0.55+0.25·sat_frac+0.10·fill）；`black_rect` 只走 `_find_dark_scaled` 暗矩形路径（Otsu 暗区、轮廓/凸包/4 点近似、面积/边长/截断检查、V 通道内外对比度≥12，score=0.55+0.20·min(1,contrast/40)）。`black_rect`/`dot_matrix` 不做颜色分类，统一输出 `class_id` 6=BS，四角 TL→BL→BR→TR、bbox=四角外接框、conf=clamp(refine score)；默认 `subpixel=false` 与 Python fast 档对齐，`RM_OWL_SUBPIXEL=1` 可选开亚像素。2027-12 新增 2027 新方形 LED 点阵屏通道（`model` 新提示词行 + `target_filter.targets.<armor|dot_matrix>.led_square: true`）：`find_led_square_candidates` 在全图 0.5× 最近邻缩略图上找高亮蓝/红 LED 方形候选（蓝 B≥195/B−G≥65/B−R≥105，红 R≥195/R−G≥65/R−B≥90；3×3 闭+膨胀+连通域，≥6px/方形 0.55~1.85/面积≥30），回原图按“中心 40% 高饱和占比 + V≥253 比例 + V 标准差”排除蓝箱/红桶这类实心塑料；取面积最大候选裁 ROI（边长 max(112, 4×候选长边)，封顶整帧），只对该 ROI 跑一次 OWL（整图时 5m 小屏缩到 512 只有 13px、分数 0.02；裁 160px 放大后 0.15~0.35、框中心差 1~5px），输出框加 ROI 偏移映回原图；精修 `refine_led_square_in_box`（V≥max(60,0.30·p99V) 且 S≥0.60，主色通道占优；闭运算后最大轮廓 minAreaRect 四角；aspect 0.50~2.0 / fill 0.55~1.35 / 亮像素占比≥0.06；score=0.55+0.25·min(1,2.5·sat_frac)+0.10·min(1,fill)）。`armor`：旧灯条配对返回空时走 LED 方框路径，按主色输出 BS/RS；`dot_matrix`：旧 `find_panel_scaled` 返回空时走 LED 方框路径，仍统一输出 BS。聚焦通道只对新提示词行（armor 0..3 / dot_matrix 0..2）生效，切到旧词行（armor 4..7 / dot_matrix 3..6）自动关闭并走旧整图流程。运行规则：默认 `runtime.mode: test` + `model.prompt_mode: dot_matrix`；`armor`/`dot_matrix` 允许所有运行模式；`black_rect`（复写纸）只允许 `--mode test`，`--mode stream|competition|bench` 在打开相机/引擎前报错并非零退出。

误检过滤：`aimer.cpp` 的 `solve_armor_pnp` 按当前检测目标（`aimer.set_target(effective_target)`，来源 `--target` > `RM_OWL_TARGET` > `model.prompt_mode`）从 `target_filter` 取规则，armor / black_rect / dot_matrix 各一组。PnP 前查通用几何（凸性、最短边、面积、面积占当前帧整图比例、长宽比），PnP 后查位姿（深度、可选正面朝向、重投影、IPPE 两支深度比）；灯条等长/平行只用于 armor（`strip_checks`），black_rect/dot_matrix 不做灯条检查。长宽比用投影后的四边：宽 = 上下边均值、高 = 左右边均值，`宽/高` 的允许范围各目标独立配置（2027-12 起默认 armor [0.35,6.0] / black_rect [0.167,6.0] / dot_matrix [0.50,2.0]；dot_matrix max_depth_m 18.0）。整图面积由 predict 线程每帧 `aimer.set_frame_size(dm.img.cols, dm.img.rows)` 更新，帧尺寸无效时跳过占比上限；`RM_AIMER_DEBUG=1` 时被剔除的检测会打印目标名、原因、aspect、宽高和对应规则。PnP 物点：armor 用 `armor.half_w/half_h`（132×54 mm）；black_rect / dot_matrix 用各自 `target_filter.targets.<target>.width_mm/height_mm`（260×200 / 160×160，`allow_swap_wh` 按观测宽高自动交换）。参数表见 [config/算法参数说明.md](../config/算法参数说明.md)「误检过滤（target_filter）」。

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

运行模式与检测目标的组合规则：默认是 `runtime.mode: test` + `model.prompt_mode: dot_matrix`（点阵屏）；`armor`、`dot_matrix` 允许所有模式；`black_rect`（复写纸）只允许 `test`，`stream` / `competition` / `bench` 在 `rm_pipeline` 启动（打开相机/引擎）前就会打印包含当前 `--mode` 与 `black_rect` 的错误并以非零退出码结束。`rm_pipeline --seconds 0`（或负数）表示一直运行，直到 Ctrl+C（SIGINT/SIGTERM）或其它线程把 `g_running` 置 false；`--seconds > 0` 保持定时退出。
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

`rm_config.yaml` 里 `transport.ec.mode: can`、`device: can0`、`tx_hz: 75`、`output_mode: position`。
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

默认 OWL 检测器在 `rm_pipeline` 里走双槽异步流水（`OwlDetector::submit_async/collect_async`）：GPU 推理当前帧时，CPU 预处理下一帧、后处理上一帧；单 worker 按提交顺序 FIFO 发布 `DetsMsg`，`seq/ts` 不乱序。延迟感知调度只在预计 GPU 完成前约 7.5 ms 才准备下一帧（`gpu_est_ms` 用上一帧 CUDA event 实测的 GPU 区间）；`frames` 队列容量为 1（相机 78.9 fps > 检测 ~68 fps，必然丢帧时只保留最新帧，排队少约一帧）。相机 1440×1080、固定曝光 2 ms / 增益 8 dB、512 letterbox、OpenCV 精修与颜色阈值全部不变，异步路径与同步 `detect()` 共用同一 `preprocess/postprocess`，三张回归图检测结果与基线一致（上面 68 fps 是旧版 armor 阈值 0.085 的历史实测记录；2027-12 当前默认 `dot_matrix` 阈值 0.060 并新增 LED 方屏聚焦通道，Jetson 无 CAN 的 test 实测 detection 76~78 fps、检测线程处理 p50 21~22 ms、OWL 提案分 0.159 均值、精修 conf 0.858 均值，异步流水实现未变）。

15 W 模式实测（`./run_camera.sh ./build/rm_pipeline --camera --mode bench --seconds 6`，两次）：sensors 78.9 fps，detection 67.9 fps，GPU 区间 p50 14.5 ms，预处理 p50 4.0 ms / 后处理 p50 0.76 ms；「取帧→检测完成」p50 29.3 ms / p95 34.9 ms（同二进制同步回退 + 容量 2 队列对照：39.8 / 46.6 ms，吞吐 48.8 fps）。`transport.ec.tx_hz: 75`（`Channel::should_send` 取整节拍 13 ms ≈ 76.9 Hz 上限）；file 后端（不碰 CAN）实测 vision_to_ec 实发 68.0 fps、间隔 p50 14.7 ms / p95 14.8 ms，assist_to_ec 实发 25 Hz、`assist_hz` 未动。CAN 1 Mbps 负载估计：vision_to_ec 42 B/帧 = 6 片 × 68 fps + assist_to_ec 61 B/帧 = 9 片 × 25 fps ≈ 634 片/s ≈ 7–8% 总线（含位填充上界）。真实 C 板与 CAN 物理总线未在环。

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
   [dbg] 合成画面 → 10.203.1.81:5600，10.0 fps，最长边缩到 720 宽，JPEG 质量 75，单帧≤30000 B（约 400 KB/s）
   ```

**单帧大小**：720 宽 + 质量 75 的 JPEG 一帧约 24–60 KB（曝光越亮越大）。实测这条 WiFi/Windows 链路 36 KB 以上的 UDP 大包会整包丢，所以 `transport.debug.image_max_bytes: 30000` 限制单帧（帧头+JPEG+CRC）大小：超限时自动降 JPEG 质量（最低 35），仍超就缩图；0 表示不限。无线丢包就把 `image_fps` 降到 5；要看清装甲板上的数字把 `image_quality` 提到 85（同样受 `image_max_bytes` 约束）。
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
| `--target armor\|black_rect\|dot_matrix` | 检测目标（覆盖 yaml `model.prompt_mode`；默认 `dot_matrix`；`black_rect` 只允许 `--mode test`） |
| `--prompt-index N` | 提示词索引（覆盖 yaml `model.prompt`，所选目标组内 0 起） |
| `--pc-ip <IP>` / `--pc-port <端口>` | 监看通道的目标（PC 的地址）。给了它就等于这一轮开了监看，不用改配置 |
| `--our-color red\|blue` | 我方阵营（覆盖配置） |
| `--conf 0.04` | 置信度全局下限（覆盖 yaml `model.conf_thres` 0.04；实际阈值 = max(thresholds[target]=0.060/0.080, conf)） |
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

## 2027-12 新方形 LED 点阵装甲板/点阵屏适配（最新实测）
2027 官方新装甲板是方形黑色 LED 点阵屏：外圈 LED 点阵边框 + 中央点阵数字 1/3/4/7，蓝/红单色（旧板是双灯条+白数字；旧 `ref_dot_matrix` 是全亮密排点阵大屏）。5m@15mm 视频抽 1440×810 帧上目标仅 ~35×30px；整图送 512×512 OWL 只剩 ~13px，旧阈值下 0 检出；裁 160px 放大后新提示词 OWL 分数蓝 0.19~0.25 / 红 0.16~0.21，框中心误差 1~5px。

- 修改文件：`src/algorithms/detection/owl_detector.cpp`（LED 颜色候选/结构初筛/聚焦 ROI/`refine_led_square_in_box`/armor 新路径及主色分类/新词行启用切换）、`include/armor_filter.hpp` + `src/algorithms/pnp/aimer.cpp`（`TargetFilterRule.led_square`、armor/dot_matrix aspect 默认值、dot_matrix max_depth 18.0）、`src/system/config.cpp`（required_keys 增加两条 `led_square`）、`config/rm_config.yaml`（只改 `model` 与 `target_filter` 段，camera 段未动）、`tools/gen_owl_text_embed.py` + `tools/owl_prompt.py`（默认阈值/示例）、`models/owl_text_armor.{bin,json}`（8 行，md5 fc6c5c24…）、`models/owl_text_dot_matrix.{bin,json}`（7 行，md5 ee13533a…）。
- 提示词：armor 0 中性 `a glowing neon square on a robot` / 1 蓝专用 `a glowing blue square on a robot` / 2 红专用 `a glowing red square on a robot` / 3 LED 方形补充 `a glowing LED square on a robot` / 4..7 旧双灯条板；dot_matrix 0 中性 / 1 蓝专用 / 2 红专用 / 3..6 旧全亮大屏。阈值 armor 0.085→0.060、dot_matrix 0.045→0.060、black_rect 0.080 不变。
- 过滤：armor aspect [0.05,12]→[0.35,6.0]；dot_matrix aspect [0.222,4.5]→[0.50,2.0]，max_depth_m 12.0→18.0（5m@15mm 按 160mm+本机 fx=2403 解出 9.5~14.3m，四角略收至 16.0m）；物理尺寸 armor 132×54 / dot_matrix 160×160 / black_rect 260×200 不变。
- 全链路实测（`rm_pipeline --mode test --our-color red`，源为 101 张 1440×810 抽帧目录循环；图像匹配去重统计）：dot_matrix（默认 prompt 0）6s：409 张叠加图，覆盖 101/101 唯一帧、命中 101/101=100%，detection 459 帧 77.7fps、检测线程处理 p50 21.4ms、OWL 提案分 0.159（0.060~0.304）、精修 conf 0.858（0.799~0.896）、Aimer 剔除 0 条、锁定 BS 12.01m；armor（prompt 0 中性）6s：435 张叠加图覆盖 101/101 全命中，76.5fps、p50 22.2ms、剔除 0、锁定 BS 4.58m；红方 3 号 99 帧 `--target armor --prompt-index 2 --our-color blue` 4s：282 张覆盖 99/99，命中 97/99=98.0%，锁定 RS 4.14m、剔除 0。`--target armor --prompt-index 1`（蓝专用）单帧检测 1 目标 BS conf 0.892。
- 旧图回归（Jetson `rm_owl_detector_test`）：`ref_dot_matrix.jpg --target dot_matrix --prompt-index 3` → 1 目标 0.892；`100.jpg --target armor --prompt-index 4` → 1 目标 BS 0.922；`10.jpg --prompt-index 4` → 2 目标 0.966/0.722；`1.jpg --prompt-index 4` → 1 目标 RS 0.925；`ref_black_rect.jpg --target black_rect` → 1 目标 0.750；均与 2026 基线一致。新词行（0..3 / 0..2）在旧图上的整图分低（旧屏 0.013、旧板 0.055），故旧目标必须用旧词行命令。
- 输出图片与统计：`E:\deepseek_harness_workspace\newarmor_out\result_images\overlays\`（27 张 1440×810 代表帧叠加图整图）、`...\crops\`（同帧 4× 放大特写 960×960）；全量叠加图 `...\final\{dot_matrix,armor,red_armor}\`（409/435/282 张）；匹配统计 `...\overlay_stats.json`；脚本 `...\scripts\`。

