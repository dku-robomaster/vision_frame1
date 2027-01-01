# 08 · Jetson 踩坑与排错
主文档见 [08-Jetson框架说明.md](08-Jetson框架说明.md)。
## UMT 消息总线的两个坑（都踩过）
1. **Publisher 必须在 `main()` 里、起线程之前创建**。
   Subscriber 在绑定那一刻如果看不到 publisher，`pop_for` 会抛
   `MessageError_Stopped`（"no publisher on this message"）。
   第一次写成 `catch(...) { break; }`，结果检测线程在第一帧之前就退出了 ——
   现象是「采集 127 帧、检测 0 帧」。
2. **`pop_for` 要分开 catch 三种异常**：
   `MessageError_Timeout`（超时，正常）、`MessageError_Stopped`（还没就绪，sleep 5 ms 重试）、
   `MessageError_Empty`（空队列）。写成一个 `catch(...) { break; }` 就把线程干掉了。
## 分辨率和镜头不一致
管线启动后第一帧会检查输入尺寸和标定尺寸是否一致，不一致就**按比例缩放内参**并打警告：
```
[aimer] 输入尺寸和标定尺寸不一致，内参按 0.4444 缩放：fx=1068.1 fy=1055.4 cx=308.1 cy=218.0
[aimer] ⚠ 输入是 640×480，标定是 1440×1080。几何已按比例对齐，但如果这不是同一颗镜头，
        绝对距离不可信（只适合功能验证）。
```
⚠ **这个缩放只解决几何自洽，不解决测得准**：
- 同一颗镜头换分辨率（1440 → 720）→ 缩放是对的，距离准
- 换成**别的相机**（视角不同）→ 缩放只能让 PnP 不报错，**绝对距离会按焦距比失真**。
  比如拿一段 640×480 的手机视频当输入，它的真实焦距可能只有 300~600，
  而缩放后我们按 1068 算，距离会偏大 2~3 倍
所以：**别人的视频只能验功能**（检测、跟踪、切板、弹道、串口整条链跑不跑得通），
**自己录的视频才能验精度**（同一颗镜头 = 同一套 K）。
自己录一段的命令：
```powershell
# PC 上（相机接在 PC）录一段，把打印好的灯条纸样放在 1/2/3 m 处来回晃
python pc\camera\camera_capture.py --seconds 20 --name armortest
python pc\deploy\jetson_fetch.py put <录好的文件路径> /home/robomaster/rm_vision/test/armortest.mp4
```
```bash
cd ~/rm_vision/jetson
./build/rm_pipeline --source ~/rm_vision/test/armortest.mp4 --seconds 20
```
这样解出来的距离就是真的，可以拿卷尺量着对。
## 常见症状排查
| 症状 | 先看什么 |
|---|---|
| 一帧都收不到 | `camera.trigger_mode` 是不是 true（外触发模式下永远等不到帧） |
| 画面全黑 | 镜头盖有没有开（这个坑踩过：不是参数问题） |
| 亮度不对 | `camera.exposure.*`：曝光上限受 `min_fps` 约束，增益上限 `max_gain` |
| 改了配置没反应 | 跑 `rm_config_check`；另外程序要重启才读新配置 |
| CAN 一帧都收不到 | 先看 `ip link show can0` 是否 UP、比特率是不是 **1000000**；`candump can0` 看 0x310/0x311 有没有帧；终端电阻和共地 |
| 串口收不到数据（仅 mode: serial） | 两边波特率（115200）、帧格式（cmd 字、ver、字段偏移）必须一致；用 `protocol_dump.py` 解一下 |
| 收到帧但数值是乱的 | C 板侧 `Get_Length_Mismatch_Count()` 不为 0 → 两边 protocol.yaml 没同步，跑 `python pc\protocol\gen_c_header.py --check` |
| CRC 错 / 分片丢片 | CAN 优先查总线（终端电阻、共地、总线负载）与 `Get_Can_Frag_Error_Count()`；串口查波特率；`rm_transport_test` 能先自检分片/重组 |
| 串口一个字节都收不到 | 先跑 **`python3 jetson/tools/uart_probe.py`**（只读不写）：它会把 ttyTHS1/ttyTHS2 都听一遍，直接告诉你是哪个口在收帧 |
| 帧率上不去 | 检测线程 p50/p95 在启动日志里；推理 8 ms 是主要开销 |
| 距离系统性偏 | 先查外参/安装和物点尺寸；当前标定（2027-01-01，586 张图）fx/fy 差约 0.66%、主点偏 (-0.2,+0.5) px、重投影 RMS 0.239 px，若仍系统偏需重标，见 `pc/calib/docs/采图指南--内参.md` |
启动日志会打印各线程的帧数和延迟统计（取帧 / 推理 / 检测线程 / 预测线程），
先看这几行，能立刻分出是相机慢、推理慢、还是算法慢。
