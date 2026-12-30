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
| `include/` | C++ 头文件（含 `umt/` 消息总线；检测接口/输出契约在 `detector.hpp`，`types.h` 的 `Detection`） |
| `src/` | C++ 源码：`app/` 入口、`algorithms/` 算法、`capture/` 采集、`comm/` 对外收发、`system/` 配置与模式、`tools/` 工具、`tests/` 自测 |
| `docs/` | 框架说明、使用方法和排错文档 |
| `models/` | 检测器模型：`encoder_512_fp16.engine`（OWL-ViT encoder，当前默认）、`owl_text_armor.bin/.json`（armor 文本 embedding + 后处理元数据）、`best_fp16.engine`（旧 YOLO26，保留对照） |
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
    ├── models/              OWL encoder + 文本 embedding（默认）；best_fp16.engine 为旧 YOLO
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
`deploy_jetson.py` 会把 PC 的 `jetson\` 整份传到板子，除 `build\` 和缓存外内容一致。当前主循环默认加载 `models/encoder_512_fp16.engine`（OWL-ViT encoder，输入 512×512），并要求同目录有 `owl_text_armor.json` + `owl_text_armor.bin`；提示词/选择来自 `config/rm_config.yaml` 的 `model` 段。这两个模型文件在板子上生成/部署（engine 与芯片+TensorRT 版本绑定，181 MB 不进 git）。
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
# 默认检测器已是 OWL+OpenCV：engine 不传就用 config/rm_config.yaml 的 model.engine
# 用相机：必须经 run_camera.sh 补 MVS 环境变量
./run_camera.sh ./build/rm_pipeline --camera --seconds 5 --our-color red

# 用离线单图/目录/视频
./build/rm_infer --source ~/owlvit/100.jpg --our-color red --frames 1 --draw /tmp/draw.jpg
./build/rm_pipeline --source ~/owlvit --seconds 3 --mode bench

# OWL+OpenCV 检测器单图/帧率验证（打印全部检测，不做敌我颜色过滤）
./build/rm_owl_detector_test --image ~/owlvit/100.jpg --iters 30 --draw /tmp/owl_100.jpg
./build/rm_owl_detector_test --image ~/owlvit/100.jpg --subpixel   # 可选梯度亚像素精修
```
常用验收程序：
```bash
./build/rm_predictor_test 150    # EKF：车心/速度/角速度/外推
./build/rm_selector_test 150     # 切板
./build/rm_ballistics_test       # 弹道解算
./build/rm_mpc_test              # MPC 控制
./build/rm_assist_test           # 辅助标记
./build/rm_transport_test config/rm_config.yaml config/protocol.yaml
                                 # 配置解析、CRC、组帧拆帧、重同步、CAN 分片/重组
```
电控链路走 CAN1：运行前先拉起适配器（1 Mbps，接口名与 `transport.ec.device` 一致）：
```bash
sudo ip link set can0 up type can bitrate 1000000
```
### 更换主循环挂载的提示词（OWL armor）
入口在 `config/rm_config.yaml` 的 `model` 段，改完 YAML 后**重启** `rm_pipeline`/`rm_infer` 生效（`OwlDetector::load()` 启动时读一次，运行中不热加载）：
```yaml
prompt_mode: armor       # 主循环只支持 armor，其他值 load() 报错
prompts:                 # 顺序与 owl_text_armor.bin 的行一一对应
  - "a robot vehicle with a white number and glowing LED lights"
  - "a robot vehicle with glowing lights on both sides of a white number"
prompt: 0                # 挂载第几条（0 开始）；只改这个数字 + 重启即可切换
prompt_threshold: 0.085  # 当前提示词阈值，实际取 max(它, model.conf_thres)
```
修改 `prompts` 文本或 `prompt_threshold` 后要重新生成 `models/owl_text_armor.bin/.json`（Jetson 上，在 `~/rm_vision/jetson` 下）：
```bash
cd ~/rm_vision/jetson
./set_prompt.sh --select 1                              # 只改 yaml model.prompt（不重生成 bin）
./set_prompt.sh "prompt 1" "prompt 2" --threshold 0.085 # 写 yaml prompts/prompt_threshold 并重生成 bin+json
./set_prompt.sh --file prompts.txt                      # 每行一条，# 注释
./set_prompt.sh --show                                  # 看 yaml 当前选择 + bin/json md5 与是否一致
python3 tools/gen_owl_text_embed.py --config config/rm_config.yaml --out-dir models  # 按 yaml 全量重生成
```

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
