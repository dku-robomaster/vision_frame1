# Blender 仿真台
四装甲板步兵车，按相机内参渲染，仿真默认用 PC 端 YOLO 检测（主循环默认检测器已是 Jetson 上的 OWL-ViT + OpenCV，仿真里用 `--cmd` 接 OWL 见下文「用 OWL-ViT 检测跑仿真」）。仿真只负责出图和出真值；PnP、EKF、弹道、显示和打分仍用框架自己的代码。
## 快速开始
```powershell
python pc\simulation\sim.py --motion spin --speed 360
```
默认一直跑，按 ESC 或 Q 退出；加 `--frames 120` 只跑固定帧数。第一次运行会建装甲模型并缓存，之后启动更快；换了模型或想强制重建加 `--rebuild`。
屏幕上：
- 绿框是检出且和真值对上的目标，品红框是没对上真值的检出，蓝框是仿真真值。
- 白点是当前检测到的板心（PnP 结果）；红十字 `cur` 是当前炮口方向的落点；绿环 `aim` 是按 EKF 预测位置解出的建议命中点，黄线是建议弹道轨迹。
- 黄色箭头从当前检测板心指向 EKF 预测的“炮弹到达时的板心”，箭头方向和长度就是提前量；左上角“提前 X ms 预测位移 Y mm（右为正）”是同一件事的数值。关掉 EKF 或弹道后不画。
- 左上角其余数字是帧号与朝向、检出/匹配数、角点误差、距离误差、预测弹点误差和 MISS。
## 换检测后端（只换检测器）
检测器不限 YOLO：传统颜色/灯条、分割、关键点模型或别的神经网络都能接，只要最后能给出每块装甲板的四个角点。
默认用 `pc\models\best.onnx`（或 `best.pt`），`--det` 选后端：`auto` 有 `.pt` 用 `.pt`、否则用 `.onnx`，`onnx` 走 CPU，`pt` 走 CUDA（会和 EEVEE 抢显卡）。`--conf` 改置信度阈值，`--our-color red|blue` 只看敌方颜色。
换成别的视觉算法用 `--cmd`，走文件协议：仿真先把这一批渲染成图片，再把 `{frames}` 和 `{out}` 替换成目录路径后执行你的命令，最后读 `<out>\dets.json` 并按帧回放。
```powershell
python pc\simulation\sim.py --dist 2.0 ^
  --cmd "python my_detector.py --frames {frames} --out {out}"
```
你的程序要提供的东西：
- 读 `<out>\frames\frame_000000.png` 这种图片（编号从 0 开始，分辨率和 `--width/--height` 一致）。
- 写 `<out>\dets.json`：
```json
{"frames":[{"frame":0,"detections":[
  {"corners":[[641,469],[641,512],[745,512],[745,469]],"confidence":0.93,"class":"R5"}
]}]}
```
`corners` 必填，是检测到的装甲板四个角点像素坐标，顺序固定为左上→左下→右下→右上；`confidence` 可省（默认 1.0），`class` 可省。某帧没目标就写 `"detections": []` 或不写这一帧。没有 `dets.json`、角落数量不对或格式不对的检测会被忽略。
外部命令只在每批图片渲完后运行一次，不是逐帧实时调用；它只负责给四角点，后面的尺寸过滤、PnP、EKF、弹道和显示都由仿真自己做。更多接口细节见 [protocol.md](protocol.md)。

`--cmd` 不是整套视觉框架的替换。PnP、EKF、弹道这三步固定用下面的代码，没有命令行切换项：

| 环节 | 用哪份代码 | 怎么关 / 怎么换 |
| --- | --- | --- |
| PnP | `sim.py` 的 `solve_pnp()`，OpenCV IPPE 取正面解，和 `jetson/src/algorithms/pnp/aimer.cpp` 同口径 | 没有开关；要换改 `sim.py` |
| EKF | `aim.py` 调 `pc\out\bin\sim_aim.exe`（`jetson/src/tools/sim_aim.cpp` + `jetson/src/algorithms/prediction/predictor.cpp` 的 SpinningTargetEkf，读 `rm_config.yaml`） | `--no-aim` 关掉，绿环退化成当前检测位置；要换改 `predictor.cpp` 后重编 `sim_aim.exe` |
| 弹道 | `shot.py` 调 `pc\out\bin\sim_solve.exe`（`jetson/src/tools/sim_solve.cpp` + `jetson/src/algorithms/ballistics/ballistics.cpp` + `angle_solver.cpp`） | `--no-shot` 关掉；要换改源码后重编 `sim_solve.exe` |
## 用 OWL-ViT 检测跑仿真
`owl_sim_bridge.py` 把仿真每批渲好的帧经 SSH 送到 Jetson，在板子上用 OWL-ViT 提案加 OpenCV 精修出新检测的四角点，再把 `dets.json` 拿回 PC。换的只有检测器，尺寸过滤、PnP、EKF、弹道、显示和打分仍是仿真自己的。
先确认三件事：
- Jetson 开机且和 PC 同网段。默认连 `10.203.55.231`，板子 IP 变了用 `--host` 或环境变量 `RM_JETSON_HOST`。
- Jetson 的 `~/owlvit` 里有 `owl_targets.py`、`owl_rt.py`、`target_refiner.py` 和 `encoder_512_fp16.engine`。`owl_sim_detector.py` 不用手动放，桥接脚本每次从 `pc\simulation\` 覆盖上传。
- Windows 设过 Jetson 登录密码的用户环境变量 `RM_JETSON_PASSWORD`，没设桥接脚本会直接报错退出。
在仓库根目录 `E:\robomaster\视觉框架` 执行，用带 `cv2`、`numpy`、`paramiko` 的 Python（下面假定已 `conda activate tts0`；没激活就把两处 `python` 都换成 `E:\anaconda\envs\tts0\python.exe`）：
```powershell
python pc\simulation\sim.py --motion spin --speed 360 --dist 2.0 --frames 20 --batch 20 --fast --cmd "python pc\simulation\owl_sim_bridge.py --frames {frames} --out {out}"
```
终端先打印 `外部框架：...` 和桥接进度：上传多少帧、Jetson 上 `[owl_sim_detector]` 报的帧数/目标数/每帧耗时、总耗时。之后弹出 `RM 仿真` 窗口回放这一批，绿框是和真值对上的检测，品红框是没对上的，蓝框是真值，左上角照常显示 `det / match`、角点误差和距离误差。这批看完窗口不会自己关，按 ESC 或 Q 退出；不想弹窗口就加 `--no-window`，终端照样打印检测与打分结果。本机用这条 20 帧 `--fast` 命令加 `--no-window` 实测整轮 10.5 秒（Blender 渲染、上传、Jetson 检测、下载、回放）；Jetson 检测 20 帧 0.55 秒，约 27 ms/帧，16 个检测全部通过尺寸过滤，匹配 16 个。
桥接参数接在 `--cmd` 的引号里面，例如 `... --frames {frames} --out {out} --threshold 0.04`：
| 参数 | 含义 | 默认 |
| --- | --- | --- |
| `--target` | `armor` / `black_rect` / `dot_matrix`，用哪套 OWL 提示词和精修 | `armor` |
| `--threshold` | OWL 提案阈值；低于它的提案不精修 | 按模式取 `owl_targets.py` 的值（armor 0.085） |
| `--conf` | 精修置信度下限 0~1，低于它的目标不写进 `dets.json` | 0.0（不筛） |
| `--engine` `--subpixel` | Jetson 上的引擎文件 / 精修用亚像素档（比默认 fast 慢） | `encoder_512_fp16.engine` / 关 |
| `--host` `--timeout` | Jetson IP / Jetson 检测超时秒 | `10.203.55.231` / 600 |
仿真真值只有四块装甲板，`black_rect` 和 `dot_matrix` 只适合看 OWL 在仿真场景里找矩形、点阵框的效果，这两类的框不会和真值配上。`dets.json` 的 `class` 只显示在框标签上，外部检测在 `sim.py` 里不经过 `--our-color` 过滤，匹配真值只看四角点位置；检测脚本按四角内灯条颜色填 `R6` 或 `B6`，分不清时按仿真的红色灯条填 `R6`。
这是批处理文件桥接，不是实时视频流：每批要等 Blender 渲完、整批上传、Jetson 逐帧检测、下载回来，窗口才回放这一批。一帧的实际耗时是渲染加传输加检测；帧多时用 `--frames 60 --batch 30` 让每 30 帧来回一次。`sim.py` 给外部命令的硬超时是 900 秒，桥接自己的超时是 `--timeout`。640×480 的仿真小目标上默认阈值有时整帧没有提案，实测加 `--threshold 0.04` 后 20 帧里有 19 帧出检测，误检也会变多；`--dist` 也别超过 2 m 太多，正面装甲板在 2 m、640×480 下宽约 80 px。
桥接失败时不会写 `<out>\dets.json`，上一轮的旧文件会先删掉，终端里能看到原因：`连不上 Jetson` 查 `RM_JETSON_PASSWORD`、板子 IP（`--host` 或 `RM_JETSON_HOST`）；`找不到 OWL 引擎` 查 `~/owlvit` 的引擎名（`--engine`）；`Jetson 检测失败` 或 `dets.json 校验失败` 看紧挨着的 `[owl_sim_detector]` 报错。也可以在板子上手动跑 `python3 ~/owlvit/owl_sim_detector.py --frames <帧目录> --out <输出目录> --verbose` 单独排查。
## 换装甲板模型
加 `--armor-model` 指定模型，支持 `.blend` 文件或原来的建模脚本。默认用内置 `Text` 脚本。
```powershell
python pc\simulation\sim.py --armor-model pc\simulation\RM_Infantry_4Armor.blend --rebuild
```
做替换模型最简单的方法：复制 `pc\simulation\RM_Infantry_4Armor.blend`，在 Blender 里改里面的装甲板，保存成自己的 `.blend`。模型要满足三个条件：
- 必须有四个根对象，名字分别是 `前装甲板`、`右装甲板`、`后装甲板`、`左装甲板`。
- 每块板下面至少有一个网格对象名字带 `发光面`（例如 `左灯条_发光面`）；仿真的真值框是从这些网格的顶点算出来的。
- 每块板局部 +Z 朝外（正面），四个根对象的位置沿用模板即可；发光灯条的物理尺寸要和 `jetson\config\rm_config.yaml` 的 `armor.width_mm/height_mm` 一致，改了尺寸也要同步改配置。
模型文件变了缓存会自动换；也可以手动加 `--rebuild` 强制重建。原来的建模脚本也能传：`--armor-model pc\simulation\Text`。
## 常用参数
| 参数 | 含义 | 默认 |
| --- | --- | --- |
| `--motion` | `spin` 小陀螺 / `translate` 平动 / `spin+translate` 边转边走 | spin |
| `--speed` `--trans-speed` | 旋转 deg/s 或平动 m/s；同时运动时分别控制转速和平动 | 360 / 1.0 |
| `--frames` `--batch` | 跑多少帧（0=一直跑）/ 每批渲染多少帧 | 0 / 2000 |
| `--dist` `--width` `--height` | 相机到车心距离 m / 分辨率 | 3.0 / 800×600 |
| `--fast` | 640×480，看流畅度用 | 关 |
| `--det` `--conf` `--our-color` | 检测后端 / 置信度阈值 / 只看敌方颜色 | auto / 0.25 / 全要 |
| `--cmd` | 外部检测命令；默认 `__ours__` 用内置 YOLO，`""` 关掉检测 | `__ours__` |
| `--armor-model` | 替换装甲板模型（`.blend` 或脚本） | 内置 `Text` |
| `--rebuild` | 忽略缓存重建场景 | 关 |
| `--no-shot` `--no-aim` | 不做弹道 / 不用 EKF（预测退化成当前检测位置） | 关 |
| `--no-window` `--no-bg` | 不开窗口 / 不要背景板 | 关 |
| `--video` | 把结果另存成视频 | 无 |
| `--v0` | 弹速 m/s | 22 |
## 文件
| 文件 | 干什么 |
| --- | --- |
| `sim.py` | 唯一入口：渲染 + 检测 + 打分 + 显示 |
| `scene.py` | Blender 侧：加载或建装甲模型、布场景、渲染、出真值 |
| `Text` | 默认装甲建模脚本 |
| `RM_Infantry_4Armor.blend` | 现成的四装甲板模型，可当替换模板 |
| `detector.py` `yolo_onnx.py` | 内置 YOLO 检测后端（`.pt` / `.onnx`） |
| `shot.py` `aim.py` `armor_filter.py` | 弹道、EKF、尺寸过滤（调用或对应框架代码） |
| `owl_sim_bridge.py` | PC 侧桥接：把一批渲染帧送到 Jetson 跑 OWL-ViT 检测，取回 `dets.json`（`--cmd` 用） |
| `owl_sim_detector.py` | Jetson 侧检测脚本：OWL-ViT 提案 + 精修，写文件协议格式的 `dets.json`；由桥接脚本上传到 `~/owlvit` |
| `protocol.md` | 外部检测算法的文件协议说明 |
