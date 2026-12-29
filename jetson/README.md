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
| `models/` | 检测器模型：`encoder_512_fp16.engine`（OWL-ViT encoder，当前默认）、`owl_text_armor.bin/.json`（armor 文本 embedding + 阈值元数据）、`best_fp16.engine`（旧 YOLO26，保留对照） |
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
`deploy_jetson.py` 会把 PC 的 `jetson\` 整份传到板子，除 `build\` 和缓存外内容一致。当前主循环默认加载 `models/encoder_512_fp16.engine`（OWL-ViT encoder，输入 512×512），并要求同目录有 `owl_text_armor.json` + `owl_text_armor.bin`；这两个模型文件在板子上生成/部署（engine 与芯片+TensorRT 版本绑定，181 MB 不进 git）。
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
默认检测器是 `src/algorithms/detection/owl_detector.cpp`（`OwlDetector`）：OWL-ViT TensorRT 给候选框 → OpenCV 在框内找装甲板双灯条（移植 `owl/target_refiner.py` 的 armor 路径，含数字亮度硬条件）→ 灯条内部彩度像素按 B−R 判蓝/红，输出 `class_id` 6=BS（蓝）/13=RS（红）、`pts` TL→BL→BR→TR、`conf` = 精修分 clamp 到 0..1。只支持 armor 模式；黑矩形/点阵屏没有接入主循环（下游 PnP 按 132×54 mm、颜色决定敌我，不能混用）。proposal NMS/面积上限/阈值在 `owl_text_armor.json`，可用 `./set_prompt.sh`（`tools/owl_prompt.py`）一条命令换词并热加载，旧脚本 `tools/gen_owl_text_embed.py` 继续兼容；接口仍走 `include/detector.hpp` 的 `Detector`，PnP/选板/EKF/弹道/MPC/传输/叠加不用动。旧的 YOLO `TrtModule` 仍在 `trt_module.cpp`，供对照或显式回退。

### 更换主循环挂载的提示词（OWL armor）
主循环**不是**在运行时读 `owl_targets.py`：`OwlDetector::load()` 启动时加载 `models/owl_text_armor.json`（`prompts`、逐条 `thresholds`、`nms_iou`、`max_area_frac`、`subpixel` 等）和 `models/owl_text_armor.bin`（`[Q,512]` float32 行主序文本 embedding，行顺序与 `prompts` 一致）。运行时 `detect()` 每帧检查这两个文件的 **mtime+size**：有变化就完整重读并校验（`mode=armor`、prompts/thresholds 数量、`Q×512×4` 字节、json 的 `embed_md5` 与 bin 实际 MD5），全部通过才原子替换内存里的 prompts/thresholds/embedding/NMS 参数，下一帧立即生效；任何失败保留旧配置并打印 `[owl] reload failed (...) keep old`（同一失败签名限频 ≥2s，每个轮询周期继续重试直到成功）。**换词不需要重启、不需要重新编译**；改 `rm_config.yaml`（例如 `model.conf_thres`）仍然需要重启。

一条命令换词（Jetson 上，在 `~/rm_vision/jetson` 下）：
```bash
cd ~/rm_vision/jetson
./set_prompt.sh "prompt 1" "prompt 2" --threshold 0.085   # 位置参数每条一 prompt
./set_prompt.sh --file prompts.txt                        # 每行一条，# 注释
./set_prompt.sh --show                                    # 看当前挂载 prompts/thresholds/md5/mtime
./set_prompt.sh --from-owl-targets                        # 按当前 owl_targets.py 重新生成
```
`set_prompt.sh` 只是 `python3 tools/owl_prompt.py "$@"` 的包装，参数完全相同：位置参数每条一 prompt、`--prompt` 可重复、`--file` 每行一条（`#` 后为注释）、`--threshold`（默认 0.085，必须在 (0,1)）。每条 prompt 含首尾特殊 token 不超过 **16 token**，超长会明确报错并列出 token 数。脚本做 4 件事：

1. 读/校验当前准备写回的路径（默认 `--owl-targets ~/owlvit/owl_targets.py`、`--final-prompts ~/owlvit/final_prompts.json`），权限/缺失问题在计算前就报清楚；
2. 用 `tools/gen_owl_text_embed.py` 的同一套函数（`OwlViTProcessor/OwlViTForObjectDetection` 的 `text_model → text_projection(out[1])`）计算 `[Q,512]` float32 embedding，并与 `owl_rt.load_text_embeds` 逐位一致；
3. **原子更新** `models/owl_text_armor.bin`（先）→ `models/owl_text_armor.json`（后）；检测线程看到新 json 时 bin 必已是新的；若撞上“bin 已换、json 未换”的短窗口，md5 校验会失败保留旧配置，下一帧 json 更新后自动重试成功。元数据里 `created` 更新、`source` 标明命令行/文件来源、`embed_md5` 为新 bin 的 MD5；
4. 默认同步写回 `~/owlvit/owl_targets.py` 的 `TARGET_PROMPTS["armor"]` 与 `THRESH_BY_MODE["armor"]`（只改这两个片段，保留其余内容和注释）以及 `~/owlvit/final_prompts.json` 的 `armor`/`thresholds.armor`（文件存在才改），保证下次 `gen_owl_text_embed.py` 不会覆盖回旧词。加 `--no-sync-owl-targets` 关闭；路径用 `--owl-targets`/`--final-prompts` 覆盖。`--out-dir` 默认脚本相对 `../models`（即 `~/rm_vision/jetson/models`），文件名前缀 `--name`（改成别的名字时需配 `RM_OWL_TEXT_META`/`RM_OWL_TEXT_EMBED`）。

运行中看效果（不用重启正在跑的 `rm_pipeline`/`rm_infer`）：
```bash
# 启动一个进程（示例：bench 模式跑参考图目录）
./build/rm_pipeline --source /tmp/owl_bench_deploy --seconds 30 --mode bench --our-color red
# 另开一个终端换词/换阈值，几秒内原进程日志会出现：
#   [owl] reloaded prompts (2, md5=...): "a machine"@0.085 "a robot"@0.085 | embed=... nms_iou=...
./set_prompt.sh "a machine" "a robot" --threshold 0.085
# 改回定稿 4 条
./set_prompt.sh "a robot vehicle with a white number and glowing LED lights" \
  "a robot vehicle with glowing lights on both sides of a white number" \
  "a robot vehicle with glowing lights in a competition" \
  "a glowing robot vehicle in a competition" --threshold 0.085
```
旧流程/兼容：`python3 tools/gen_owl_text_embed.py --out-dir models` 仍可按 `~/owlvit/owl_targets.py` 的 armor 提示词/阈值生成（与 `owl_prompt.py` 共用 embedding 计算与原子写；`final_prompts.json` 不一致时告警并以 `owl_targets.py` 为准）。临时换一套文件而不写回源文件：`python3 tools/owl_prompt.py "p1" "p2" --out-dir /tmp/x --no-sync-owl-targets` 后配 `RM_OWL_TEXT_META=/tmp/x/owl_text_armor.json RM_OWL_TEXT_EMBED=/tmp/x/owl_text_armor.bin ./run_camera.sh ./build/rm_pipeline ...`；这两个环境变量指定的路径加载后固定，运行时同样被监视热加载。`RM_OWL_SUBPIXEL=1` 仍优先于 json 的 `subpixel`。

验收：`./build/rm_owl_detector_test --image ~/owlvit/100.jpg --iters 10 --draw /tmp/owl_100.jpg` 看框、类别、分数；`./set_prompt.sh --show` 核对挂载 prompts/thresholds/md5；用 `rm_config_check` 确认配置未被带坏。约束：主循环元数据 `mode` 必须是 `"armor"`，其他模式 `load()`/热加载会拒绝并保留旧配置；实际每条阈值取 `max(owl_text_armor.json thresholds, rm_config.yaml model.conf_thres)`；不要手工改 `.bin` 而不改 json（行数/顺序必须一致，md5 不过会被拒绝）；黑矩形/点阵屏提示词只用于独立 Python 管线：`~/owlvit/switch_target.sh black_rect|dot_matrix|armor|all`。换词后先离线测分数与误检再上车。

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
