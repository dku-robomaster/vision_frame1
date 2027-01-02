# jetson

Jetson 上的 C++ 实时视觉主程序：相机取帧、OpenCV 几何检测（`armor` 仍走 OWL-ViT + OpenCV）、PnP/EKF、弹道/目标解算，以及 C 板通信。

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

检测器 `OwlDetector`（`src/algorithms/detection/owl_detector.cpp`，2027-01-02 回退到 `36ffda2` 的 OWL 路线）：`armor` / `dot_matrix` 用 OWL-ViT TensorRT 出候选框并评分，再用 OpenCV 在框内精修。`dot_matrix` 路径：0.5× 缩略图中阈值蓝/红颜色候选（`find_led_square_candidates`，严格阈值候选为空时走 relaxed fallback）→ 原图 ROI 结构初筛（过曝亮芯/亮度方差/内圈饱和度，排除实心塑料）→ `choose_led_focus` 选最大候选裁 4× ROI → OWL-ViT 模型评分框选（按我方阵营当前提示词行，Q=1）→ `refine_led_square_in_box`（`minAreaRect` 初值 + 亮环 mask 边线 TLS 亚像素拟合，凸包顶点 TLS 后备）精修四角并取实测主导色 `led_color` → 每帧 OWL 实测再入 `PlateTracker` 多板跟踪/ROI 局部恢复（恢复 conf≤0.48，`RM_DOT_TRACK=0` 回退旧单帧 OWL）→ 按 `led_color` 输出蓝屏 BS(6)/红屏 RS(13)（旧 `find_panel_scaled` 面板路径不带颜色时回退当前提示词行）。`green_tape` 由 `include/green_tape_detector.hpp` 的 `rm::green_tape::detect()` 做 HSV 几何候选（绿色 mask → 连通域 → 四边形门槛 → 粘连胶带卷剥离（r=12/16/20/24，150 帧实测首次通过半径 12/16/24）→ 凸包边线 TLS 亚像素拟合；精修改写四角后按输出规则复验：凸性、最短边≥4 px、四边形面积≥80 px²、aspect∈[0.45,2.60]、fill∈[0.86,1.10]，不过回退未拟合的合格粗四角，粗四角也不过则丢弃；`detect()` 只返回唯一 top-1 候选，不再暴露多个候选），再以候选 bbox 中心裁 3.5× 正方形 ROI（≥64、≤min(W,H)、越界平移回图内）resize 512 送 OWL-ViT，用当前 prompt `a green tape board` 在 256 proposal 上的最大 sigmoid 分数门控（实际阈值 = max(0.020, conf_thres=0.02)=0.020），通过才输出该候选（不做颜色分类，固定输出 BS(6)，conf=几何质量分≈0.78~0.99），分数不足返回空；同步 detect() 与异步 submit/collect 均生效（异步在 submit 阶段缓存候选）。目标、提示词和阈值都在 `config/rm_config.yaml` 的 `model` 段：

- `prompt_mode` / `prompt`：默认检测目标（当前 `dot_matrix`，`--target` 可覆盖）与当前目标挂载的提示词行（0 开始，改完重启）。
- `thresholds.<target>`：各目标阈值，armor 0.060（实际阈值 = max(它, `model.conf_thres`=0.02)=0.060）；dot_matrix 0.050（实际阈值 = max(0.050, 0.02)=0.050，OWL 评分超阈值的提案才进框内精修）；green_tape 0.020（ROI OWL prompt 最大 sigmoid 实际阈值 = max(0.020, 0.02)=0.020；`conf_thres` 由 0.04 降到 0.02，避免把 0.02~0.04 的真实目标抬掉）。
- `prompts.<target>`：三套模型 `owl_text_armor` / `owl_text_green_tape` / `owl_text_dot_matrix`（`.bin/.json` 行与列表一一对应，加载时照旧校验）。`armor` 1 条、`dot_matrix` 2 条（row0 Blue / row1 Red）、`green_tape` 1 条（row0 `a green tape board`，用于 ROI OWL 评分确认）都真正送 OWL。`--prompt-index 0/1` / 阵营切行调用 `set_active_prompt_row()` 切换 `dot_matrix` 当前送 OWL 的提示词行；`green_tape` 固定 BS(6)、与红蓝无关。

2027 年方形 LED 点阵屏在 5 m 抽帧里只有约 35×30 px，整图送 512 的 OWL 只剩约 13 px，分数极低。`target_filter.targets.<armor|dot_matrix>.led_square: true` 开启聚焦通道：`find_led_square_candidates` 在 0.5× 最近邻缩略图上做蓝/红颜色筛选（严格：蓝 B−G>64,B−R>104,B>194；红 R−G>64,R−B>89,R>194；闭/膨/连通域 + 宽高/面积/长宽比门槛），候选框回原图做 ROI 结构初筛（过曝亮芯比例 ≥1% 或亮度方差/内圈饱和度判 LED，排除实心塑料）；严格候选为空时走 relaxed fallback（蓝 B−G>24,B−R>24,B>60；红 R−G>24,R−B>24,R>60，按过曝点或暗屏高对比内圈低饱和放行）；`choose_led_focus` 选面积最大候选裁 4× ROI（边长 max(112, 4×候选长边)，封顶整帧）送 OWL-ViT（Q=1 当前生效提示词行），输出框加 ROI 偏移映回原图；`refine_led_square_in_box` 用颜色 mask 最大轮廓 `minAreaRect` 初值 + 亮环 mask 边线 TLS 亚像素拟合（小目标/圆角用凸包顶点 TLS 后备；仅拟合后与亮环 mask IoU 高于旧四角才采用；过曝断环、fill 0.22~0.55 时用框内颜色像素外接方形兜底）并取实测主导色 `led_color`，蓝屏输出 BS(6)、红屏输出 RS(13)；旧 `find_panel_scaled` 彩色面板路径不带颜色时回退当前提示词行；`armor` 也保留同一 LED 聚焦 + 精修路径（灯条配对为空时走 LED 方框）。Jetson 真机 TensorRT 本次板端全量实测 2027 官方 216 帧：蓝 106/106=100%（全部 BS=class 6）、红 110/110=100%（全部 RS=class 13）；每帧 OWL 实测再入 `PlateTracker`（每色多板假设/四槽环/遮挡 ROI 局部恢复，恢复 conf≤0.48、纯预测不输出；`RM_DOT_TRACK=0` 回退旧单帧 OWL）；PC HF 历史复现为蓝 105/106、红 108/110（本次未重跑 PC HF）。`green_tape`：HSV 几何候选 → 3.5× 正方形 ROI（512×512）→ OWL-ViT 当前 prompt 最大 sigmoid ≥0.020 确认 → 复验通过的亚像素/粗四角输出；Jetson 真机 150/150 命中（全部 class 6=BS、0 错色、150/150 OWL pass、150 帧每帧恰好 1 det/multi=0；输出 aspect 0.5739~1.5061、最短边≥54.91 px、全部凸；OWL score 0.0280~0.7133、中位 0.2620、p5 0.0435，实测阈值 0.020；photo_005/006 两帧因 TLS 精修后 fill 0.830/0.838<0.86 回退粗四角，其余 148 帧四角逐位不变）；216 张官方点阵屏帧作负样本 0 误检。`green_tape` OWL 路线整管线实测：隔离 bench（停服务，离线 150 张 JPG，`--source /tmp/green_jpg --mode test --target green_tape --seconds 8`，两次）sensors 56.7/56.6 fps、detection/overlay/predict 53.3/53.6 fps、pre p50 13.7~14.2 ms（p95 19.3~20.2）、infer p50 11.60/11.61 ms、post p50 0.37 ms；真实相机独立 8 s：sensors 78.9 fps、detection/overlay/predict 57.5 fps；`rm-vision.service` 真实相机长跑统计 58.7~60.2 fps；图传仍 25.0 fps。overlay 与 cmd16 调试帧同样先过 `target_filter_quad`（当前目标 rule，凸性/最短边/面积/面积占比/aspect），不合格检测不画不发（`[ovl][filter]`/`[dbg][filter]` 计数）。改 `prompt` 或 `prompt_mode` 后**重启程序**生效；改提示词文本后用 `./set_prompt.sh`（或 `python3 tools/gen_owl_text_embed.py`）重新生成对应目标的 bin/json。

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

监看画面默认 `transport.debug.image_fps: 25`、`image_max_width: 640`、`image_quality: 65`、单帧上限 `transport.debug.image_max_bytes: 26000`（超限自动降 JPEG 质量/缩图）。发送线程用容量 1 的队列只留最新 canvas，按累加节拍到点才编码发送，节拍前不丢弃刚取到的新帧；PC viewer 按新图重绘（`--render-hz` 默认 25，与 25 fps 图流对齐）。目标解算结果由预测线程直接发 `vision_to_ec`（无 MPC）：`yaw_deg/pitch_deg` 为位置控制目标角，`yaw_rate_deg_s/pitch_rate_deg_s` 为角速度参考。控制帧按 `transport.ec.tx_hz: 75` 限速（75 Hz，`should_send` 取整节拍 `round(1000/75)=13 ms`，约 76.9 Hz 上限；每拍取最新解算结果，解算未更新时按 75 Hz 节拍零阶保持重发最新目标、`ts` 刷新为发送时刻，超过 `min(100 ms, timeout_ms)` 无新解算则发 `valid=0` 心跳）；操作手提示帧 `assist_to_ec` 按 `transport.ec.assist_hz: 25` 限速（25 Hz，40 ms 节拍，在官方 0x0310 的 50 Hz 上限内）。`transport.debug.clean_base: true` 保持给 PC 发无叠加底图（PC viewer 按 cmd16 数值重画）；`assist.operator_reaction_ms: 150`。

两路辅助投影分开：PC 叠加（工业相机原图）的红十字/绿环用 `extrinsics` 相机→枪口外参（弹道从枪口出发、沿枪管方向；默认全 0 = 旧同轴行为）；C 板 `assist_to_ec` 的像素用 `referee_camera` 段（裁判/图传相机内参 + 相机→裁判相机外参）投影，`px_frame=1`、`img_w/img_h=referee_camera.img_w/img_h`。`referee_camera` 默认是占位值（单位旋转/零平移、1280×720 占位内参，`calibrated: false`），未标定也按占位值投影；标定方法见 `pc\calib\docs\采图指南--外参.md`。

`vision_to_ec.fire_ready` 与 `assist_to_ec.will_hit` 共用几何命中判据：`cmd.shoot_flag`（距离 1.2~7 m、|ω|<400°/s、非外推帧）且当前实际云台角（含枪口外参、`delays_ms.shoot` 内云台角速度转动补偿）的红十字落点与目标预测命中点 `tgt_cam`（已含 `vision+solve+comm+shoot+flight` 提前量）横向差 ≤ `armor.half_w`、纵向差 ≤ `armor.half_h`。不含操作手反应时间；`assist.operator_reaction_ms`（默认 150 ms）只给操作手显示的绿环/预测目标点/PC 叠加加提前量，不改自动瞄准角与 `fire_ready`/`will_hit`。

## 更多文档

模块说明与排错见 [docs/08-Jetson框架说明.md](docs/08-Jetson框架说明.md)、[docs/08-Jetson踩坑与排错.md](docs/08-Jetson踩坑与排错.md)；参数含义见 [config/算法参数说明.md](config/算法参数说明.md)；提示词工具见 [tools/README.md](tools/README.md)。PC 的 `jetson\` 是主副本，板子 `~/rm_vision/jetson` 是上传副本，改完上传/编译。


## green_tape 加固（2027-01-02：live 失焦误检、四角拟合、时序平滑）

- 四角拟合：`green_tape_detector.hpp` 新增矩形约束边线拟合 `refine_quad_fit_rect`（沿四条边外法向密集采样 → 每边 RANSAC+TLS 稳健直线（内点容差 1.25 px）→ 对边方向软平行（对边方向差 ≤30° 取内点加权平均公共方向，强透视保留各自方向）→ 沿公共法向取各自内点投影中位数定边线位置 → 相邻边线求交得四角（四角一定是拟合边线交点），迭代 3 轮；要求内点 RMS≤1.8 px、单边最大 RMS≤2.0 px、内点率≥0.35，不过则回退旧独立 TLS 精修或粗四角。`method` 仍为 `green_quad+contour` / `green_quad+open<r>`。
- 最终四角门槛：凸性、四个内角∈[50°,130°]、最短边≥40 px、连通域面积≥max(2000 px², 0.12% 整图)、aspect∈[0.45,2.60]、fill∈[0.86,1.10]（新拟合的 fill 分子用 max(轮廓面积, 凸包面积)，防反光缺口低估）；quad 内颜色/材质门：严格绿（H∈[58,102]、S≥50、V≥35、G≥R+16、G≥B−2）像素占比≥0.62 且 G−R 均值≥24.0。不过颜色门的候选不进 top-1、不触发 OWL。`thresholds.green_tape` 保持 0.020。
- 时序：`OwlDetector` green_tape 输出做轻量平滑（与上一帧角点平均位移 ≤max(6 px, 0.08×对角线) 时按 α=0.65 加权；位置跳变需连续 2 帧在同一新位置才确认，跳变第一帧不输出；连续 3 帧无候选或 OWL 未过则重置；`reset_tracking()` 同时清零，逐图评测每图独立首帧直接输出）。
- 实测（Jetson 板端，150 张 PNG）：150/150 命中、150/150 走新拟合（内点 RMS 0.266–0.484 px）、class6=150、class13=0、multi=0、OWL pass 150/150；对边方向差中位 0.00°（旧 4.15°、p95 10.3°）、输出内角 69.9°–110.1°（旧 59.6°–117.1°）；与绿色 mask 轮廓 Chamfer 均值 4.66 px（旧 14.22 px；中位 2.08 vs 2.03 px）、IoU 均值 0.8983（旧 0.8941；粘连卷帧 009/010/011 旧版四角错位 IoU=0、Chamfer 445–633 px，新版 IoU 0.50–0.52、Chamfer 6.4–7.6 px，分母含粘连胶带卷）。live 杂物原图 160 帧（两批）离线 0 候选 0 det；隔离 bench 52.3/52.5 fps；25 fps 图传不变。
- 已知遗留：大面积绿色塑料袋/包装等软质绿色物颜色、四边形几何都接近目标，仍可能通过（2027-01-02 12:48 在线 12 s 282 帧：真绿板 3 帧 BS 0.988–0.994 框住，绿色袋 3 帧 BS 0.870–0.906 误检）；待下一轮加纹理/高光/平面一致性判据。
