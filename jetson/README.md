# jetson
在 Jetson 开发板上编译运行的 C++ 实时视觉代码。负责相机取帧、装甲板检测、目标预测、弹道与 MPC 输出，以及和 C 板通信。
## 文件和目录
| 路径 | 做什么 |
| --- | --- |
| `config/rm_config.yaml` | 参数总源（所有模块都从这里读） |
| `config/protocol.yaml` | 通信帧格式唯一定义 |
| `CMakeLists.txt` | 构建配置和验收程序目标 |
| `build.sh` | 在板子上独立编译 |
| `run_camera.sh` | 带 MVS 环境变量运行；用真实相机必须经它 |
| `include/` | C++ 头文件（含 `umt/` 消息总线） |
| `src/` | C++ 源码：`app/` 入口、`algorithms/` 算法、`capture/` 采集、`comm/` 对外收发、`system/` 配置与模式、`tools/` 工具、`tests/` 自测 |
| `docs/` | 框架说明、使用方法和排错文档 |
| `models/` | 留档的 TensorRT 引擎（板端编好后拉回，和芯片/TensorRT 绑定） |
| `tools/` | 板端串口只读排查工具及说明 |
## 板子上的目录
```bash
# 板端实际目录：~/rm_vision/jetson 和 PC 的 jetson\ 内容一致
~/rm_vision/
├── best_fp16.engine        板子上实际使用的 TensorRT 引擎（在板子上编译）
├── best.onnx               ONNX 中间文件
├── test/                   测试图
└── jetson/                 deploy_jetson.py 上传的完整副本（跳过 build/ 和缓存）
    ├── CMakeLists.txt
    ├── README.md
    ├── build.sh             编译入口
    ├── run_camera.sh        带 MVS 环境变量运行
    ├── config/              rm_config.yaml 参数总源、protocol.yaml 通信帧格式定义
    ├── docs/                框架说明和排错文档
    ├── include/             C++ 头文件（检测、预测、弹道、MPC、通信、消息总线）
    ├── models/              留档的 TensorRT 引擎
    ├── src/
    │   ├── app/            rm_pipeline、rm_infer 入口与运行模式
    │   ├── algorithms/     detection 检测、pnp PnP/选板、prediction EKF、ballistics 弹道、control MPC、assist 辅助标记
    │   ├── capture/        相机采集（MVS、离线图片/视频）
    │   ├── comm/           对外收发层：transport 通道、messages 帧编解码
    │   ├── system/         config 配置解析、runtime 运行模式
    │   ├── tools/          config_check 体检、sim_aim/sim_solve 仿真命令行
    │   └── tests/          各模块自测/验收程序
    ├── tools/               板端串口只读排查工具
    └── build/               编译产物（板端生成）
```
`deploy_jetson.py` 会把 PC 的 `jetson\` 整份传到板子，除 `build\` 和缓存外内容一致；`jetson\models\best_fp16.engine` 也会同步过去留档，但运行命令实际加载的是 `~/rm_vision/best_fp16.engine`。
内部消息层是 `include/umt/` 和 `include/pipeline_msgs.hpp`（只有头文件）；`src/comm/` 是给 C 板和 PC 发帧/收帧的对外通信层。
## 编译和运行
先 SSH 登录 Jetson（密码单独配置，不要写进仓库），再进入源码目录：
```bash
ssh robomaster@<Jetson IP>
cd ~/rm_vision/jetson
./build.sh                       # 增量编译；--clean 干净重来，-v 看完整输出
```
编译产物在 `~/rm_vision/jetson/build/`，改完源码再跑一次 `./build.sh` 即可。
```bash
# 用相机：必须经 run_camera.sh 补 MVS 环境变量
./run_camera.sh ./build/rm_pipeline --engine ~/rm_vision/best_fp16.engine \
                 --camera --seconds 5 --our-color red

# 用离线图片或视频
./build/rm_infer --engine ~/rm_vision/best_fp16.engine \
                 --source ~/rm_vision/test --our-color red --frames 100 --draw /tmp/draw.jpg
```
常用验收程序：
```bash
./build/rm_predictor_test 150    # EKF：车心/速度/角速度/外推
./build/rm_selector_test 150     # 切板
./build/rm_ballistics_test       # 弹道解算
./build/rm_mpc_test              # MPC 控制
./build/rm_assist_test           # 辅助标记
./build/rm_transport_test config/rm_config.yaml config/protocol.yaml
                                 # 配置解析、CRC、组帧拆帧、重同步
```
参数只改 `config/rm_config.yaml`，帧格式只改 `config/protocol.yaml`；改参数不用重新编译，PC 工具和板端读同一份协议定义。
## 在板子上改代码
```bash
cd ~/rm_vision/jetson
vim src/algorithms/pnp/aimer.cpp   # 也可用 nano / vi / code
./build.sh
```
板子上有 `vim`、`nano`、`code`（VS Code）和 `git`；也可以从 PC 用 VS Code Remote-SSH 打开 `~/rm_vision/jetson`。
## PC 和板子是两份副本
PC 上的 `E:\robomaster\视觉框架\jetson` 是主副本，板子上的 `~/rm_vision/jetson` 是上传过去的副本，两边不会自动同步：
- PC 改完传到板子并编译：`python pc\deploy\deploy_jetson.py --no-run`（设置好 `RM_JETSON_HOST` 和 `RM_JETSON_PASSWORD`）
- 板子上改完取回 PC：`scp -r robomaster@<Jetson IP>:~/rm_vision/jetson/src .`
只改一边，别两边同时改。
