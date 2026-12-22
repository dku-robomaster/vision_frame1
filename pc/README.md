# PC 端（pc\）

PC 端负责相机取流、标定、离线验证和面向赛场模型的算法实验，也负责协议维护、仿真、监看以及向 Jetson 部署。**Jetson 上真正跑自瞄的是 `jetson\src` 的 C++ 管线；`pc\vision` 是同一套思路在电脑上的 Python 实现和验证工具，方便看检测结果、量精度和调参。**

下面的命令都在仓库根 `E:\robomaster\视觉框架` 下执行，默认用 `conda activate tts0`；先看各模块 README：

| 子目录 | 做什么 | 入口 |
| --- | --- | --- |
| `docs\` | 跨模块的总计划、未完成总账、整理记录 | [构建大纲](docs/构建大纲.md)、[06-未完成清单](docs/06-未完成清单与实施步骤.md)、[11-整理记录](docs/11-整理记录.md) |
| `camera\` | 海康 MVS 相机取流、曝光/增益/帧率参数、录像、拍照、参数写回；相机手册 | [camera\README.md](camera/README.md) |
| `calib\` | 相机标定：`scripts\` 采集/计算，`tools\` 检查/自检，`docs\` 采图指南，`assets\` 标定板，`captures\` 按批次存原始数据，`results\` 存报告与重投影图 | [calib\README.md](calib/README.md)、[采图指南](calib/docs/采图指南.md) |
| `vision\` | 冻结的数据结构、YOLO 推理、角点顺序检查、PnP 测距与纸样测量 | [vision\README.md](vision/README.md) |
| `models\` | `best.pt`、`best.onnx` 与导出脚本；Jetson 的 `.engine` 在 `jetson\models` | [models\README.md](models/README.md) |
| `simulation\` | Blender 仿真：按相机参数渲染四装甲步兵车、调用自己的检测与 EKF，输出真值 | [simulation\README.md](simulation/README.md)、[仿真台说明](simulation/docs/10-Blender仿真台.md) |
| `protocol\` | PC 端协议库、字节流解码、接口文档/ C 板头文件生成、跨端自检 | [protocol\README.md](protocol/README.md)、[接口文档](protocol/docs/07-接口文档.md) |
| `monitor\` | 接收 Jetson 监看流并显示、对合成视频做功能验收、导出叠加视频 | [monitor\README.md](monitor/README.md) |
| `deploy\` | 在 PC 上执行的 Jetson 操作：部署编译、查环境、传文件、装 MVS、装输入法、编 TensorRT engine | [deploy\README.md](deploy/README.md) |
| `data\` | 本地输入数据，不进 Git。目前有 `XJTLU_2023_Detection_ALL\`；`上交视频\` 原视频已不在本机 | 见下文 |
| `装甲板规格图片\2026\` | 官方小/大装甲板图纸与尺寸图；进 Git | — |
| `out\` | 所有运行产物，不进 Git。`out\bin\` 有本机已编的 4 个测试/仿真 exe，其余子目录由脚本按需重建 | — |

## 按流水线看 PC 的六个编号脚本

**01 采集**：`camera\camera_capture.py` 封装 MVS SDK（找不到时才退回 OpenCV 后端），负责枚举相机、读/写参数、自动调亮、取流录像、交互拍照；`jetson\config\rm_config.yaml` 的相机和内参也由它和标定脚本读写。不接相机时可以跑 `camera\selftest_photo_mode.py` 验证拍照按键逻辑。

**02/03 标定**：`calib\scripts\02_capture_calib.py` 拍棋盘格，只保存检测到角点的帧；每次启动自动在 `calib\captures\session_<开始时间>\` 下写同名 png/npz/json 三件套和 `session.json`，242 张现有数据分成 6 个批次，每批同时保存 `.png` 原图、`.npz` 角点和 `.json` 元信息。`calib\scripts\03_calib.py` 默认递归读这些批次算 K/D、打印每张图的误差和合格判据，把结果写回 `jetson\config\rm_config.yaml` 的 `intrinsics` 段并生成 `calib\results\calib_result.json`，同时在 `calib\results\重投影检测\` 画绿圈（实测角点）和红点（标定反投影）的对比图。`calib\tools\` 放采图质量检查和标定链路自检；拍图指南在 `calib\docs\`，打印用棋盘格图在 `calib\assets\`。

**04 推理**：`vision\04_infer.py` 用项目内 `models\best.pt`（YOLO26n-pose，输出检测框、类别、置信度、4 个灯条角点）对单图、目录、视频或相机取流推理，可选把带框和角点编号的图写到 `out\infer_vis\`。它只是 PC 上的推理验证；`ultralytics` 装在能加载它的环境里，当前 `tts0` 没有该包。

**05 角点检查**：`vision\05_corner_check.py` 检查模型给出的四点是否稳定按「左上→左下→右下→右上」排列，统计凸性、边长比、方向符号，并可输出拼图。角和边的物理含义错位会让 PnP 距离系统性偏掉，所以这一步独立验证。

**06 几何解算**：`vision\06_pnp.py` 把四个灯条角点与 132×54 mm（小）或 230×58 mm（大）物点对应，通过 PnP/IPPE 解出装甲板相对相机的位姿、距离、偏航、重投影误差，输出 `TargetCmd` 数据结构。支持合成自检、实时相机链路、纸样识别、双位置差分以及与棋盘格同框的尺寸校验。`vision\vision_types.py` 是 Python 端冻结的数据结构，C++ 端对应 `jetson\include\types.h`。

**配套工具**全部放在使用它的模块里：`vision\tools\` 的验证脚本、标定/识别自检、纸样生成、弹道参数反解、2027 点阵屏找角原型；`models\export_onnx.py` 导出与数值核对；`protocol\` 的协议库与生成器；`simulation\` 的 Blender 台；`monitor\` 的回放监看；`deploy\` 的板卡操作。

## 常用命令

| 目的 | 命令 |
| --- | --- |
| 相机枚举 / 自检 | `python pc\camera\camera_capture.py --list`　`python pc\camera\camera_capture.py --doctor` |
| 拍照模式自检（不接相机） | `python pc\camera\selftest_photo_mode.py` |
| 采标定图 / 算标定 | `python pc\calib\scripts\02_capture_calib.py`　`python pc\calib\scripts\03_calib.py` |
| 标定范围检查 / 链路自检 | `python pc\calib\tools\check_calib_coverage.py`　`python pc\calib\tools\selftest_calib_pipeline.py` |
| 跑推理 | `python pc\vision\04_infer.py --images <图目录> --limit 60 --vis` |
| 查角点顺序 | `python pc\vision\05_corner_check.py --images <图目录> --limit 300 --sheet` |
| PnP 合成自检 / 实时 | `python pc\vision\06_pnp.py --synthetic`　`python pc\vision\06_pnp.py --camera --limit 300` |
| 棋盘格验 4 点 PnP | `python pc\vision\tools\validate_pnp_chessboard.py` |
| 生成并自检灯条纸样 | `python pc\vision\tools\make_light_bar_pattern.py` → `python pc\vision\tools\selftest_pattern_mode.py` |
| 棋盘格当尺验物点 | `python pc\vision\tools\selftest_board_ruler.py` |
| 2027 屏角点合成自检 | `python pc\vision\tools\find_screen_quad.py --selftest` |
| 弹道参数反解自检 | `python pc\vision\tools\calib_ballistics.py --selftest` |
| 导出 ONNX | `python pc\models\export_onnx.py` |
| Blender 仿真 | `python pc\simulation\sim.py --motion spin --speed 360` |
| 协议自检 / 文档检查 | `python pc\protocol\proto.py --selftest`　`python pc\protocol\gen_protocol_doc.py --check` |
| PC 看 Jetson 监看流 | `python pc\monitor\viewer.py --udp 5600` |
| 部署编译 Jetson | `python pc\deploy\deploy_jetson.py` |
| 编译 TensorRT engine | `python pc\deploy\build_engine_jetson.py` |
| 看板 / 传文件 | `python pc\deploy\probe_jetson.py`　`python pc\deploy\jetson_run.py "uname -a"` |

## 输入、输出和本机现状

- `pc\data\XJTLU_2023_Detection_ALL\`：外部公开数据集（42,920 个文件），只作为离线验证输入。`data\上交视频\` 在之前的整理中存在过，现在本机没有该目录；`simulation\sim.py` 找不到视频时会退回纯色暗场渲染，不报错。需要真实背景时把视频放回 `pc\data\上交视频\`。
- `pc\out\`：脚本自动新建。当前本机只有 `out\bin\armor_filter_test.exe`、`config_check.exe`、`sim_aim.exe`、`sim_solve.exe`。`sim_aim.exe`/`sim_solve.exe` 是仿真调用 Jetson C++ EKF/弹道代码的桥；另两个是离线自检。
- `pc\calib\captures\` 有 6 个采集批次的 242 组标定数据（579.49 MiB），每组 png/npz/json 放在对应 `session_<时间>\` 里；`calib\results\calib_result.json` 是标定报告，`calib\results\重投影检测\` 是那轮的 5 张对比图。重跑标定会改写 `jetson\config\rm_config.yaml` 的 `intrinsics`，没有把握时先备份参数或传 `--out-yaml` 写到别处。
- `pc\models\best.pt` 与 `pc\models\best.onnx` 是 PC 模型源；`jetson\models\best_fp16.engine` 与特定 Jetson 芯片和 TensorRT 版本绑定。`deploy\build_engine_jetson.py` 编完把新 engine 下载到 `jetson\models\`。
- 大文件被 `.gitignore` 排除：`pc\data\`、`pc\out\`、`pc\calib\captures\`、Python/Blender/桥接编译缓存和 `.vscode\`。Git 仓库只保证源码、文档、模型、标定结果与图纸同步。

## 已验证与待注意

PC 端已有真实相机测试、242 张标定、YOLO 推理、角点检查、PnP 合成与棋盘格验证、ONNX 对拍和 Blender 仿真的记录；详细数字与日期在 `docs\构建大纲.md`、`docs\06-未完成清单与实施步骤.md`。板端 C++ 已在 Jetson 上编译跑通，模型/协议/监看均有上板记录，但**未上真车**；电控接口仍有待确认项。

2026-12-22 复跑时，`pc\protocol\proto.py --selftest` 全部通过，`pc\protocol\gen_protocol_doc.py --check` 通过，`out\bin\armor_filter_test.exe` 通过 131 项；`pc\vision\06_pnp.py --synthetic` 在当前环境对 375 个样本仍报未通过（中位距离误差 0.0000%，p90 79.203%，判据 p90<3%，集中在 1 m 侧对极端姿态）。`config_check.exe` 运行以 `0xC0000005` 退出、原因未定位。这些是已有算法/二进制问题，不属于目录迁移。
