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
- 红框是误检删除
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
## 实时 OWL 检测
在仓库根目录用 `tts0` 环境（`RM_JETSON_PASSWORD` 已设）运行，一直跑到按 ESC/Q：
```powershell
python pc\simulation\sim.py --live --motion spin --speed 360 --dist 2.0 --fast --cmd "python pc\simulation\owl_sim_bridge.py --frames {frames} --out {out}"
```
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
| `--frames` `--batch` | 跑多少帧（0=一直跑；`--live` 时 `--batch` 忽略）/ 每批渲染多少帧 | 0 / 2000 |
| `--dist` `--width` `--height` | 相机到车心距离 m / 分辨率 | 3.0 / 800×600 |
| `--fast` | 640×480，看流畅度用 | 关 |
| `--det` `--conf` `--our-color` | 检测后端 / 置信度阈值 / 只看敌方颜色 | auto / 0.25 / 全要 |
| `--cmd` | 外部检测命令；默认 `__ours__` 用内置 YOLO，`""` 关掉检测 | `__ours__` |
| `--live` | 实时流模式：Blender 持续渲染，外部 `--cmd` 逐帧写 `dets_live`，边测边显示（只配合外部 `--cmd`） | 关 |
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
| `owl_sim_bridge.py` `owl_sim_detector.py` `owl_sim_stream_server.py` | OWL-ViT 外部检测与实时流桥接 |
| `protocol.md` | 外部检测算法的文件协议说明 |
