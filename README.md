# RoboMaster 步兵机器人视觉框架

相机：**海康 MV-CS016-10UC**（USB3，1440×1080，BGR8）。仓库按运行位置分成两部分：**`pc\` 是在电脑上跑的采集、标定、算法、工具和资源；`jetson\` 是上板编译运行的 C++ 视觉代码、配置与板端模型。** 每部分的入口分别是 [pc\README.md](pc/README.md) 与 [jetson\README.md](jetson/README.md)。

## 顶层结构

```
视觉框架\
├─ README.md                    本文件：只做总入口
├─ pc\                          PC 端：所有在电脑上运行的程序、输入、输出和文档
│   ├─ README.md                  PC 总说明（各模块做什么、每条命令在哪）
│   ├─ docs\                      构建大纲、未完成总账、整理记录
│   ├─ camera\                    01 相机采集 + 拍照自检 + 相机手册
│   ├─ calib\                     02/03 标定：scripts\ 脚本、tools\ 自检、captures\ 批次原图、results\ 报告与重投影图、assets\ 棋盘格、docs\ 指南
│   ├─ vision\                    04/05/06 推理、角点检查、PnP + 视觉验证工具
│   ├─ models\                    best.pt / best.onnx + ONNX 导出脚本
│   ├─ simulation\                Blender 仿真台（渲染、检测、真值、弹道）
│   ├─ protocol\                  PC 协议库、字节流解码、文档/头文件生成、跨端自检
│   ├─ monitor\                   PC 监看画面、功能验收、叠加视频
│   ├─ deploy\                    从 PC 操作 Jetson：部署、编译、探测、传文件
│   ├─ data\                      本地输入数据（不进 Git）
│   ├─ 装甲板规格图片\2026\       官方装甲板图纸与尺寸图
│   └─ out\                       运行输出；out\bin\ 是本机已编好的 4 个小工具
└─ jetson\                      Jetson 端
    ├─ README.md  QUICKSTART.md   C++ 管线说明与上板命令
    ├─ CMakeLists.txt  build.sh  run_camera.sh
    ├─ include\  src\  config\   源码、参数总源、帧格式唯一定义
    ├─ docs\                     08 Jetson 框架说明
    ├─ models\                   best_fp16.engine（与芯片和 TensorRT 版本绑定）
    └─ tools\                    uart_probe.py（板端串口排查）
```

## 从哪里开始

- 先看 PC 端各模块、命令和输出目录：**[pc\README.md](pc\README.md)**
- 看 PC 端视觉算法：**[pc\vision\README.md](pc\vision\README.md)**
- 看协议工具与接口：**[pc\protocol\README.md](pc\protocol\README.md)**、**[07-接口文档.md](pc\protocol\docs\07-接口文档.md)**
- 看没有实物怎么做仿真：**[pc\simulation\README.md](pc\simulation\README.md)**、**[10-Blender仿真台.md](pc\simulation\docs\10-Blender仿真台.md)**
- 看 Jetson 框架：**[jetson\README.md](jetson\README.md)**、**[08-Jetson框架说明.md](jetson\docs\08-Jetson框架说明.md)**
- 主计划、状态与未完成项：**[构建大纲.md](pc\docs\构建大纲.md)**、**[06-未完成清单与实施步骤.md](pc\docs\06-未完成清单与实施步骤.md)**
- 2027 点阵屏新装甲的研究记录：**[09-2027新装甲应对方案.md](pc\vision\docs\09-2027新装甲应对方案.md)**

所有命令都在仓库根 `E:\robomaster\视觉框架` 执行。相机、标定自检和部分离线工具只需要 PC 的 `tts0` 环境；纯 C++ 自检和板端推理在 Jetson 上跑。Git 只跟踪源码、文档、模型和小图纸；`pc\data\`、`pc\out\`、`pc\calib\captures\` 是大体积本地数据，不随仓库同步。Jetson 连接密码只从环境变量 `RM_JETSON_PASSWORD` 读取。
