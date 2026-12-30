# 相机参数：只调这 5 项
相机参数有几十个，真正要动手调的只有下面 5 项。其他保持默认。
| 项目 | 在哪调 | 调成什么样 |
| --- | --- | --- |
| 曝光时间 | `jetson\config\rm_config.yaml` 的 `camera.exposure.exposure_time_us`，单位微秒；试参数用 `--exposure`。 | 够用就行，尽量短。灯条亮但不变白块，数字边缘看得清，快速移动时没有明显拖影。太长画面会糊、帧率会掉；太短画面黑。 |
| 增益 | 同一个位置，`gain_db`，单位 dB；试参数用 `--gain`。 | 尽量低。画面不够亮先加曝光或开大光圈，仍不够才加增益；当前曝光硬约束 <3000 µs，默认 2800 µs / 14.6 dB（无补光时补偿曝光，噪点偏高），加补光/开大光圈可降回 10 dB 左右。增益越高噪点越多。 |
| 光圈 | 镜头上手动转。 | 先试 f/4～f/5.6。画面暗就往小的 f 值转（光圈开大），但别开到最大。定好锁紧。 |
| 对焦 | 镜头上手动转。 | 在实际比赛距离对着装甲板调，直到灯条和数字边缘最清楚，然后锁紧。换镜头或动过相机位置要重调。 |
| 白平衡 | 自动白平衡强制关闭（`BalanceWhiteAuto=0`）；手动三通道写在 `jetson\config\rm_config.yaml` 的 `camera.exposure.white_balance_manual / wb_red / wb_green / wb_blue`（`BalanceRatio` int 1..16376，Selector 0/1/2=Red/Green/Blue），`mvs_camera.cpp` 与 `camera_capture.py` 每次打开相机写入。 | 当前标定值 R=1153 / G=1024 / B=2751（2026-12-30 室内照明，白桌 R/G≈1.00、B/G≈1.00）；换灯或加补光后对准白桌重新标定。MV-CS016-10UC 没有色温/BalanceColorTemperature 节点，不要用自动白平衡。 |
帧率不用单独调：曝光时间决定帧率上限，每帧至少要用掉这么长的曝光。曝光 10 ms，帧率最多 100 fps；实际帧率还可能被读出和传输拖低。要求实际帧率不低于 30 fps，就把曝光控制在 `1000000 / 30 ≈ 33333` 微秒以内。确实要固定帧率时用 `--fps 60`。
## 必须禁用的自动功能
自动曝光、自动增益、自动白平衡和启动自动调亮全部禁用：配置项 `exposure_auto`、`gain_auto`、`white_balance_auto`、`auto_bright` 都保持 `false`；程序打开相机时会强制关闭对应节点，配置写成 `true` 也只打警告并按关闭处理。`camera_capture.py` 的 `--auto-bright`、`--auto-exposure continuous`、`--auto-gain continuous` 会被忽略。自动模式会跟着画面明暗改参数，亮度和延迟都不稳定。
## 调参步骤
1. 装好镜头；自动曝光、自动增益、自动白平衡由程序强制关闭。
2. 在实际距离对焦并锁紧；光圈先定在 f/4～f/5.6。
3. 用下面的命令手动试。增益先设 0 dB，曝光从 1000 微秒左右开始往上加，边看预览边调，直到灯条不过曝、数字边缘清楚、快速移动不拖影。
```powershell
cd E:\robomaster\视觉框架\pc\camera
python camera_capture.py --exposure 2000 --gain 8
```
4. 画面还暗，先把光圈开大或补光；仍不够再加增益，不超过 10 dB。
5. 用 `camera_capture.py` 录一段实际运动的视频，再跑 `pc\vision\infer.py` 和 `pc\vision\corner_check.py`，检出稳定、角点不跳就算定好。
6. 把最终曝光和增益填进 `rm_config.yaml` 的 `camera.exposure`；自动项保持全关。
## 当前配置说明
当前配置为固定 `exposure_time_us: 2000`（2 ms）、`gain_db: 8.0`、`white_balance_auto: false`、`auto_bright: false`，用于 3 m/s、6 rad/s 运动下的短曝光。
