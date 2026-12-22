# jetson/ —— P4：Jetson 上的 C++ 推理骨架

PC 上写代码，**在板子上编译运行**。`.engine` 与芯片型号 + TensorRT 版本绑定，
不能从 PC 拷过去，只能在 Jetson 上就地编（见 `pc\deploy\build_engine_jetson.py`）。

## 现在有什么

```
jetson/
├── CMakeLists.txt          # g++17 + OpenCV 4.8 + libnvinfer + cudart；检测到 MVS SDK 才编相机层
├── include/
│   ├── types.h             # Detection / Armor / TargetCmd + TeamColor（与 pc\vision\vision_types.py 对应）
│   ├── trt_module.h        # TrtModule 接口（engine 加载 / detect）
│   └── camera.hpp          # Camera 抽象：open/grab/close，上层只认 BGR 帧
└── src/
    ├── trt_module.cpp      # letterbox → 推理 → YOLO26-pose 解码 → NMS → 坐标还原
    ├── file_camera.cpp     # 离线相机：图片目录 / 视频，循环出帧（没相机也能验链路）
    ├── mvs_camera.cpp      # 海康 MVS 相机（**需要 MVS SDK**）
    └── main.cpp            # 取帧 → 推理 → 按阵营过滤 → 打印/画图
```

## 阵营（红蓝）是运行期可切的

比赛前不一定知道自己是哪一方，所以 `TeamColor` 是配置项，敌方 = 与我方异色：

```bash
./rm_infer --engine best_fp16.engine --source ~/rm_vision/test --our-color red
# 我方红 → 只保留 B*（蓝方）装甲板；R* 会被丢掉
```

`Detection::is_enemy(ours)` 判的是 `color() != int(ours)`。
**枚举值必须和 `color()` 的映射一致（蓝=0 红=1）** —— 这里踩过一次：
枚举写成 红=0/蓝=1 时，「我方红」把 R1 当成了目标。已改并验证。

## 相机层

| 实现 | 条件 | 说明 |
| --- | --- | --- |
| `FileCamera` | 总是可用 | 图片目录或视频循环出帧，用来在没有相机时跑通链路 |
| `MvsCamera` | ✅ **MVS SDK 已装（2026-11-20）** | 海康 USB3，取 BGR8 帧，**打开时自动调亮** |

**SDK 在这块板上是「分开装的」**，所以 CMake 分头探测：

```
头文件   /opt/MVS/include                   （deb 解出来的包体）
运行库   ~/Hikrobot/MVS/lib/aarch64         （实际安装的树，7 个 .cti 插件齐全）
udev     /etc/udev/rules.d/80-drivers-SDK-2bdf.rules → 相机节点 root:plugdev 可读写
```

手动指定：`cmake -B build -DMVS_INCLUDE_DIR=... -DMVS_LIB_DIR=...`

**运行时必须带环境变量**：ldconfig 里没有 MVS 的库目录，而且 SDK 要靠
`MVCAM_COMMON_RUNENV` / `MVCAM_GENICAM_CLPROTOCOL` / `ALLUSERSPROFILE` 找 GenICam 插件。
CMake 已把 rpath 写进可执行文件，其余交给 `run_camera.sh`：

```bash
cd ~/rm_vision/jetson
./run_camera.sh ./build/rm_infer --engine ~/rm_vision/best_fp16.engine --camera --frames 60
```

（SSH 的非登录 shell 不读 `~/.bashrc`，这些变量指望 shell 替你设好是不行的。）

**打开时自动调亮**：相机上电用自己那套默认曝光，暗环境里几乎是黑的（PC 上同一个坑）。
`MvsCamera::open()` 先拉曝光、到帧率上限再动增益，实测：

```
[mvs] 自动调亮：曝光 33333 us  增益 9.0 dB → 亮度 45.3
```

`--exposure 8000` 可跳过自动调亮、钉死曝光（比赛更希望固定）。

## 实测（Jetson Orin Nano，15W 档，jetson_clocks 已锁频）

| 项 | 数值 |
| --- | --- |
| engine | FP16，8.6 MB |
| 单帧推理 | **7.3–7.6 ms**（锁频前 7.68 → 锁频后 7.47，15W 档 GPU 本身限频，收益有限） |
| 预处理 letterbox | 2.3–3.9 ms（CPU，第一个要优化的点） |
| 后处理（解 + NMS） | 0.4–0.7 ms |
| 与 PyTorch 对拍 | 框/角点差 **0.6–0.7 px** |
| 离线目录跑整链 | 38–44 fps（**瓶颈是 cv::imread 读盘**） |
| **真相机整链** | **29 fps**（33 ms 曝光卡在 30fps 下限，亮度 45.3）；曝光短些能到 73 fps（实测 100 帧 13.6 ms/帧） |

## 怎么用

**编译从来都在这块板子上**，PC 只负责写代码和上传（PC 上没有 TensorRT、也没有 aarch64 的
OpenCV/MVS，根本编不出能跑的东西）。三种工作方式，按场景挑：

```powershell
# ① PC 上写代码 → 一条命令上传 + 编译 + 跑（平时用这个）
python pc\deploy\deploy_jetson.py
python pc\deploy\deploy_jetson.py --clean --frames 30 --conf 0.3 --our-color blue
```

```bash
# ② SSH 到板子，直接改直接编（完全不需要 PC 参与）
ssh robomaster@10.203.22.175
cd ~/rm_vision/jetson
./build.sh              # 增量编译
./build.sh --clean      # 干净重来（实测 12 秒编完四个可执行）
./build.sh -v           # 看完整输出
```

```bash
# ③ VSCode Remote-SSH（板子自带 code / git / rsync）
#    在 PC 的 VSCode 里 Remote-SSH 连 10.203.22.175，打开 ~/rm_vision/jetson 直接编
```

```bash
# 板子上跑
cd ~/rm_vision/jetson
./run_camera.sh ./build/rm_pipeline --engine ~/rm_vision/best_fp16.engine --camera --seconds 5
./build/rm_infer --engine ~/rm_vision/best_fp16.engine --source ~/rm_vision/test \
                 --our-color red --conf 0.25 --frames 100 --draw /tmp/draw.jpg
# P8 辅助瞄准：把带红十字/绿环的合成画面存下来（这就是图传该吃的画面）
./build/rm_pipeline --engine ~/rm_vision/best_fp16.engine --source ~/rm_vision/test \
                 --seconds 4 --our-color red \
                 --config config/rm_config.yaml --protocol config/protocol.yaml \
                 --save-dir /tmp/assist_out --save-every 8
# 监看模式：给 C 板的帧照发，同时把叠加画面推给 PC（PC 上 python pc\monitor\viewer.py --udp 5600）
./run_camera.sh ./build/rm_pipeline --engine ~/rm_vision/best_fp16.engine \
                 --camera --mode stream --pc-ip 192.168.1.23
# P8 验收（几何/投影，六项判据）
./build/rm_assist_test
# P9 验收（配置解析 + CRC + 组帧拆帧 + 重同步，29 项）
./build/rm_transport_test config/rm_config.yaml config/protocol.yaml
```

参数全在 `config/rm_config.yaml`（相机/内参/外参/弹道/MPC/链路），
帧格式全在 `config/protocol.yaml`（Jetson、PC 工具、文档生成器读同一个文件）。

板子上的工具链：g++ 13.3 / cmake 3.28 / OpenCV 4.8 / TensorRT 10.16 / vim nano code / git rsync。

## 模型接口（C++ 端要照着解）

```
输入  images   [1, 3, 640, 640]  float32   RGB，已 /255，letterbox 到 640 且灰边填 114
输出  output0  [1, 30, 8400]     float32
      30 = 4 框(cx,cy,w,h) + 14 类分数 + 4×3 关键点(x,y,conf)
      8400 = 80²+40²+20² 三个尺度的 anchor
```

**这不是 end2end 解码后的 `[1,300,30]`**，所以和 YOLOv8-pose 一样要自己做
「阈值筛选 + 类别感知 NMS(0.45) + 反 letterbox」。别照抄 YOLOv5 那套（多一个 obj 通道）。

## 实测（Jetson Orin Nano，15W 档）

| 项 | 数值 |
| --- | --- |
| engine | FP16，8.6 MB |
| 单帧推理 | **7.59 ms**（131.7 fps，连跑 20 次均值） |
| 预处理 letterbox | 3.81 ms（CPU，后续可优化） |
| 后处理（解 + NMS） | 0.69 ms |
| 与 PyTorch 对拍 | 框/角点差 **0.6–0.7 px**（验收线 1 px） |

## 编译时踩过的坑

1. **`project(... LANGUAGES CUDA)` 会直接配置失败** —— 这块板没有 `nvcc`
   （只有 CUDA 运行时 + 头文件）。我们也不写 `.cu`：kernel 全在 engine 里，
   C++ 侧只用 `cudart` 的拷贝接口。所以 `project(rm_infer LANGUAGES CXX)` 就够了。
2. **TensorRT 10 取消了 `destroy()`** —— 对象一律 `delete`。
3. `cudaMalloc(&floatPtr, ...)` 必须 `reinterpret_cast<void**>`；
   `cudaStreamCreate` 同理；`std::lround` 要 `#include <cmath>`。
4. 加载 engine 时那句 *"Using an engine plan file across different models of devices"*
   是同族设备的提示，可以忽略（性能按实测算）。
