# Jetson 上独立编译与运行（不经过 PC）

## 板子上的目录

```
~/rm_vision/
├── best_fp16.engine        8.2M   TensorRT 引擎（板子上编的，与芯片绑定）
├── best.onnx               9.8M   ONNX 中间件（留档）
├── test/                         测试图（1.jpg / 10.jpg / 100.jpg）
└── jetson/                        源码
    ├── build.sh                   ← 编译入口
    ├── run_camera.sh              带 MVS 环境变量跑（相机必须用它）
    ├── CMakeLists.txt
    ├── config/rm_config.yaml      参数总源（所有模块都从这读）
    ├── config/protocol.yaml       帧格式唯一定义
    ├── include/                   头文件（含 umt/ 消息总线）
    ├── src/                       源码
    └── build/                     ← **编译产物在这里**
        ├── rm_infer              单线程最小工具
        ├── rm_pipeline            UMT 多线程管线
        ├── rm_predictor_test      EKF 验收
        ├── rm_selector_test       切板策略验收
        ├── rm_ballistics_test     弹道验收
        ├── rm_mpc_test            MPC 验收
        ├── rm_assist_test         辅助瞄准验收
        └── rm_transport_test      配置 + 传输层验收
```

`~/rm_vision` 一共 21 MB。可执行是 **ARM aarch64 ELF**，只能在板子上跑。

## 三条命令

```bash
ssh robomaster@10.203.22.175          # 密码单独配置，不要写进仓库

cd ~/rm_vision/jetson
./build.sh                            # 编译（干净重来加 --clean，看完整输出加 -v）
```

编译产物就在 `~/rm_vision/jetson/build/`。改完源码再跑一次 `./build.sh` 即可（增量 0 秒，
全量 12 秒）。

## 跑

```bash
cd ~/rm_vision/jetson

# ① 用相机（必须经 run_camera.sh 补 MVS 环境变量）
./run_camera.sh ./build/rm_pipeline --engine ~/rm_vision/best_fp16.engine \
                 --camera --seconds 5 --our-color red

# ② 用离线图片目录
./build/rm_infer --engine ~/rm_vision/best_fp16.engine \
                 --source ~/rm_vision/test --our-color red --frames 100 --draw /tmp/draw.jpg

# ③ 验收测试
./build/rm_predictor_test 150      # EKF：车心/速度/角速度/外推 50ms
./build/rm_selector_test 150       # 切板：抖动/锁定板正对度
./build/rm_ballistics_test         # 弹道：逆解 / 退化 / 延迟补偿
./build/rm_mpc_test                # MPC：阶跃 / 限位 / 滞后 / 抖动
./build/rm_assist_test             # 辅助瞄准：两个标记 + 投影
./build/rm_transport_test config/rm_config.yaml config/protocol.yaml
                                  # 配置解析 + CRC + 组帧拆帧 + 重同步
```

参数全在 `config/rm_config.yaml`，帧格式全在 `config/protocol.yaml`：
改参数不用重新编译，改帧格式 PC 工具也不用改代码（读的是同一个文件）。

## 在板子上改代码

```bash
cd ~/rm_vision/jetson
vim src/aimer.cpp          # 或者 nano / vi / code
./build.sh                 # 改完直接编
```

板子上有 `vim`、`nano`、`code`（VS Code），也有 `git` / `rsync`。
也可以从 PC 用 VSCode 的 Remote-SSH 连上来，打开 `~/rm_vision/jetson`。

## 注意：PC 和板子是两个副本

PC 上的 `E:\robomaster\视觉框架\jetson` 是主副本，板子上的 `~/rm_vision/jetson` 是上传过去的。
两边**不会自动同步**：

- PC 改了想在板子上生效 → 在 PC 上跑 `python pc\deploy\deploy_jetson.py --no-run`（只上传+编译）
- 板子上改了想回 PC → 从 PC 拉回来：`scp -r robomaster@10.203.22.175:~/rm_vision/jetson/src .`
- 或者干脆只用一边改，别两边都改
