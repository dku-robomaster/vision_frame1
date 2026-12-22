# 相机采集（MVS 海康 MV-CS016-10UC）

> 相机型号：**MV-CS016-10UC**（海康机器视觉 USB3 面阵工业相机，1.6 MP）
> 序列号：**DB1921799** ｜ 分辨率 1440×1080 ｜ 像素格式 **BGR8Packed**（= 0x02180015）
> 程序：`camera_capture.py` ｜ 输出目录：`E:\robomaster\视觉框架\pc\out\`
> 手册：`docs\MVS工业相机客户端_用户手册_V5.1.0.pdf`

---

## 1. 已验证可用的状态

| 项 | 状态 |
| --- | --- |
| MVS 客户端 | V5.1.1 → `E:\Hikrobot_MVS_client\MVS` |
| MVS SDK | Development / Runtime 4.9.0.3 |
| USB3 驱动 | `mvu3v` 4.9.0.1 已绑定（Class=MvisionUSB，VID_2BDF&PID_0001） |
| Python 绑定 | `Development\Samples\Python\MvImport\MvCameraControl_class.py`（纯 Python ctypes 封装，**没有 .pyd**） |
| 枚举设备 | ✅ 找到 1 台：`MV-CS016-10UC` / `DB1921799` |
| 取流 | ✅ 1440×1080 BGR8Packed，实测 **78–85 fps**（理论上限 165 fps） |
| 颜色 | ✅ 红蓝顺序已验证（打包彩色 vs Bayer 还原，平均差 2.31 灰阶） |
| 录像 | ✅ 5 秒 → 约 400 帧，mp4 / avi + 首帧 PNG + 参数 json |
| 预览窗口 | ✅ `opencv-python` 4.13.0.90（完整版，已替换 headless 版） |

## 2. 必须知道的坑（都踩过）

**坑一：模块名不是 `MvCameraControl`。**
MVS 5.x 只提供 `MvCameraControl_class`（纯 Python 的 ctypes 封装），而且不在 `sys.path` 里。
程序已经自动处理：探测安装目录 → 铺 `sys.path` → 铺 DLL 目录 → 导入。
找不到时用环境变量指定：`set MVS_ROOT=E:\Hikrobot_MVS_client\MVS`

**坑二：`MV_CC_EnumDevices` 返回的是错误码，不是设备数量。**
设备数量在 `deviceList.nDeviceNum`，设备指针在 `deviceList.pDeviceInfo[i]`。
把返回值当数量用，会得到「枚举到 0 台」的假象——这就是之前排了半天的问题。

**坑三：`opencv-python-headless` 没有 GUI。**
headless 版调 `cv2.imshow` 会抛
`The function is not implemented. Rebuild the library with Windows, GTK+ 2.x or Cocoa support`。
现已换成完整版 `opencv-python`（版本号保持 4.13.0.90）。
换回：`pip uninstall -y opencv-python && pip install opencv-python-headless`

**坑四：mp4v 编不了 60 fps 以上。**
MPEG-4 Part 2 的 timebase 分母上限 65535，84 fps 会报
`timebase 1000/84049 not supported by MPEG 4 standard`。
所以高帧率下自动退回 AVI/MJPG（对帧率没限制，文件大一些）。
程序现在会先量出真实帧率再开录像，录像帧率与采集帧率不一致时按比例丢帧，保证视频是实时的、不慢放。

**坑五：崩溃会让预览窗口永久留在桌面上。**
旧版在 `finally` 里调 `cv2.destroyAllWindows()`，可它自己又抛异常（headless 版），
于是窗口永远不关；再启动一次就多一个窗口，看起来像"不断跳窗口"。
现在：窗口只创建一次并固定尺寸（不再每帧重建）、标题带 pid 和实时帧率、
退出路径无论是否异常都会清窗口。

**坑六：像素格式不能写死数值——这台相机用的是 GenICam 老版 SFNC 数值表。**

| 符号名 | 本机数值 | 新版 PFNC 里同名的数值 |
| --- | --- | --- |
| Mono8 | 0x01080001 | 0x01080001（相同） |
| **BayerRG8** | **0x01080009** | 0x01100003（不同！） |
| **RGB8Packed** | **0x02180014** | 0x02180015（RGB/BGR 数值对调） |
| **BGR8Packed** | **0x02180015** | 0x02180014（对调） |

按 PFNC 写死数值会同时踩两个坑：

- `0x01080009` 被当成 Mono8 → **画面全灰**（其实是 Bayer 原始数据，缺一次拜耳还原）
- `0x02180014` 被当成 BGR8 → **红蓝反色**（其实是 RGB8Packed，内存顺序是 R,G,B）

现在程序的做法是：**从相机自己的 GenICam XML 里解析 PixelFormat 枚举**，
按**符号名**匹配（"BGR8" → 相机里的 "BGR8Packed"），再按名字决定转换方式
（带 Bayer 就做拜耳还原、带 Mono 就灰度三通道、带 BGR 直接用、带 RGB 交换 R/B）。
换一台相机也不用改代码。

验证方式：打包彩色（BGR8Packed）与 Bayer 原始数据还原两条独立路径，
平均差 2.31 灰阶 → 通道顺序正确。

**坑七：枚举节点必须用 `MV_CC_SetEnumValue`，用 `SetIntValue` 会静默失败。**
返回 0x80000109（节点类型不符）。之前像素格式、TriggerMode、ExposureMode
都是这么"设了但没生效"的——程序自己都不知道失败过。
现在 `_try_set(..., kind="enum")` 走正确的接口。

**坑八：取流中不能改像素格式。**
正在取流时设 PixelFormat 会返回 0x80000106（参数不可用）。
必须 `StopGrabbing → 设置 → StartGrabbing`。程序已按这个顺序处理。

**坑九：曝光节点的语义和名字想的不一样，别按「自动/手动」去设。**

这台相机的枚举是：

| 节点 | 可选值 | 含义 |
| --- | --- | --- |
| `ExposureMode` | `Timed(0)` / `TriggerWidth(1)` / `TriggerControlled(2)` | **曝光时长怎么定**，不是自动手动 |
| `ExposureAuto` | `Off(0)` / `Once(1)` / `Continuous(2)` | 这才是「自动曝光」开关 |
| `GainAuto` | `Off(0)` / `Once(1)` / `Continuous(2)` | 自动增益开关（这台相机没有 `GainMode` 节点） |

之前程序写的是 `ExposureMode=1`，本意是「手动曝光」，实际含义是 **TriggerWidth**
（曝光由触发脉宽决定）——没有触发时曝光就被钉死了。
而且这个 bug 之前是**隐形**的：那时枚举节点设不进去（坑七），命令根本没生效；
坑七修好之后它才真正开始捣乱，表现为画面突然变得很暗。

现在：只设 `ExposureMode=Timed(0)`，并把 **rm_config.yaml 里 `camera.exposure` 段的
曝光/增益每次打开都重写一遍**（见坑十）；命令行 `--auto-exposure` / `--auto-gain` 仍可显式覆盖。
另外手动给 `--exposure` / `--gain` 时，程序会**先关掉对应的 Auto 节点**，
否则相机的一键自动会立刻把手动值顶掉（表现为「设了没反应」）。

**单实例锁。**
`pc\out\.capture.lock` 是文件锁。已经有一个采集程序在跑时，再启动会被拒绝并以退出码 2 退出：

```
[error] 已经有一个采集程序在运行了，先关掉它（或换一个 --out 目录）
```

这样就不会出现两个程序抢相机、窗口越开越多的情况。
旧版本留下的残留窗口，用任务管理器结束对应的 python 进程即可（窗口随进程一起消失）。

**坑十：拔插 USB 后相机会回到自己的默认参数，画面变暗。**

现象：同一套命令，正常用着是亮的；把相机拔下来插回去再跑，画面就变暗了，
而且**每次拔插都这样**，看起来像「时好时坏」。

原因：相机**不会记住**我们通过 SDK 设的曝光/增益（除非显式存 UserSet）。
拔插后重新枚举，回来的是一份自己的出厂/用户集参数，那份默认值在当前光线下就是暗的。
旧代码里 `open()` 故意不碰 `ExposureAuto`/`GainAuto`，所以拔插后跟着相机默认走。

修法：`open()` 现在无条件调用 `_apply_saved_exposure()`，
把 `rm_config.yaml` 的 `camera.exposure` 段写进相机（顺序：先 `ExposureAuto/GainAuto=Off`，
再写 `ExposureTime`/`Gain`，反过来会被自动曝光顶掉），并回读打印：

```
[cam] 曝光按 rm_config.yaml 应用：ExposureAuto=0 GainAuto=0  ExposureTime=3000.0 us  Gain=3.0156 dB
```

从此「同一个配置文件 = 同一个亮度」，与拔插无关。

**排查亮度问题时先看这三个数**：预览窗口左上角的
① 实时亮度（低于 20 红、20–45 黄、45 以上绿）
② 清晰度（Laplacian 方差：<30 虚焦、30–120 偏软、>120 锐；调好的标定图约 **257–315**）
③ 启动时那行回读的 `ExposureTime`/`Gain`

**别把「暗」全怪到曝光上。** 2026-10-30 夜里踩过一次：
房间灯是开着的，但画面平均亮度只有 4.6——原因是**镜头正对着一个很近的深色物体、而且完全虚焦**，
画面里只剩几条彩色反光。把曝光拉到 40 ms 后亮度回到 66，可清晰度只有 **54**（好图是 283），
一眼就能看出是虚焦而不是没光。所以「暗」和「糊」要看两个不同的指标，
只盯亮度会误判成环境光问题。

2026-10-30 夜间实测曝光-亮度对照（房间灯关、对着文档）：

| 曝光 | 3000 us | 10 ms | 20 ms | **40 ms** | 80 ms | 150 ms |
| --- | --- | --- | --- | --- | --- | --- |
| 平均亮度 | 4.6（全黑） | 15.1 | 29.1 | **55.4（可用）** | 100.7 | 151.9 |

**自动调亮**：现在由 `rm_config.yaml` 的 `camera.exposure.auto_bright / target_bright / min_fps / max_gain`
驱动，`open()` 里就完成，详见下面「画面亮度」一节（§6）。要点是**先加曝光、后加增益**，
曝光上限由帧率下限换算（`1e6/min_fps` us）；到顶了它会明说「亮度只能到 X」，
而不是假装调好了。`pc\calib\scripts\02_capture_calib.py` 不再有自己的自动调亮，跟着 yml 走。

## 3. 用法

```powershell
conda activate tts0
cd E:\robomaster\视觉框架\pc\camera

python camera_capture.py --list                  # 列出所有相机
python camera_capture.py --doctor                # 自检：SDK 状态 + 设备可见性
python camera_capture.py --device 0 --seconds 30 # 录 30 秒，带预览窗口
python camera_capture.py --device 0 --exposure 3000 --gain 3 --no-preview
python camera_capture.py --device 0 --roi 0,0,1280,1024 --seconds 10
python camera_capture.py --device 0 --pixel Mono8 --seconds 10   # 强制像素格式
python camera_capture.py --photo                                # 交互拍照模式
```

**拍照模式**（`--photo`）：空格拍照，Q/ESC 退出。

```powershell
python camera_capture.py --photo --photo-dir E:\robomaster\视觉框架\pc\out\photos
python camera_capture.py --photo --photo-prefix armor --exposure 2000
```

画面上会显示已拍张数；照片按 `前缀_序号_时间戳.png` 命名存到 `--photo-dir`（默认 `pc\out\photos`）。
这是标定采图和"随手拍一张装甲板"都用的入口，标定的专用版本见 `..\calib\scripts\02_capture_calib.py`（会自动检测棋盘格，废图不存）。

常用参数：

| 参数 | 含义 |
| --- | --- |
| `--list` | 枚举相机（型号、序列号、接口层） |
| `--doctor` | 自检：SDK 状态 + 设备可见性 + OpenCV 兜底结果 |
| `--device N` | 用第 N 台相机 |
| `--backend auto\|mvs\|cv` | 采集后端，默认 auto（MVS 优先，失败退 OpenCV） |
| `--seconds N` | 录制时长，0 = 录到 Ctrl+C |
| `--out DIR` | 输出目录，默认 `E:\robomaster\视觉框架\pc\out` |
| `--exposure us` | 曝光时间（会自动关掉自动曝光，手动值才生效） |
| `--gain dB` | 增益（会自动关掉自动增益） |
| `--auto-exposure off\|once\|continuous` | 自动曝光；不给就保持相机当前设置 |
| `--auto-gain off\|once\|continuous` | 自动增益；不给就保持相机当前设置 |
| `--auto-bright` / `--no-auto-bright` | 启动时自动调亮（默认开；给了 `--exposure`/`--gain` 则默认关） |
| `--target-bright 45,70` | 自动调亮的目标平均灰度（0~255） |
| `--min-fps N` | 自动调亮的帧率下限，曝光上限 = `1e6/N` us |
| `--max-gain dB` | 自动调亮允许的最大增益 |
| `--save-exposure` | 把自动调亮定下来的曝光/增益写回 `rm_config.yaml` |
| `--fps` | 帧率 |
| `--width/--height`、`--roi x,y,w,h` | 分辨率与 ROI |
| `--pixel` | 像素格式：BGR8 / RGB8 / BayerRG8 / Mono8（默认自动选 BGR8） |
| `--save-frames N` | 每 N 帧存一张 PNG |
| `--no-preview` | 不开预览窗口（后台采集） |
| `--preview-scale 0.5` | 预览窗口缩放比例，0.5 = 半尺寸（默认 0.5，省 CPU） |
| `--save-params FILE` | 参数存到指定 json |

## 4. 产出

每次运行会在输出目录里生成：

| 文件 | 内容 |
| --- | --- |
| `MV-CS016-10UC_<时间戳>.mp4` | 录像（帧率 ≤ 60 时用 mp4；> 60 fps 自动用 `.avi`，因为 mp4v 编不了） |
| `MV-CS016-10UC_<时间戳>_first_frame.png` | 首帧截图 |
| `camera_params_<时间戳>.json` | 读到的全部相机参数 |

录像的帧率是**实测值**：程序先跑 20 帧量出真实帧率再开录像，所以视频是实时的、不慢放。
用 `--fps 30` 则由相机自己降到 30 fps。

## 6. 画面亮度（室内/夜间）

同一个房间，白天和晚上能差十几倍。2026-10-30 夜里实测：`3000 us + 3 dB` 平均亮度只有 **2.6**，
基本等于黑屏——不是相机坏了，是环境光真的不够。

**现在默认自动调亮，不用再手猜。**

`MvsBackend.open()` 取流起来之后会自己扫一遍：量当前亮度 → 按「目标/实测」的比例调 →
收敛到目标带 `45~70` 才停。所有经 `camera_capture` 打开相机的脚本（含 `pc\vision\04_infer.py`、
`pc\vision\06_pnp.py`）都自动带上，日志长这样：

```
[auto] 起始：曝光 3000 us、增益 3.0 dB → 亮度 2.6（目标 45~70，帧率下限 60 fps，曝光上限 16667 us）
[auto] 第 1 轮：曝光 9000 us  增益 3.0 dB → 亮度 9.1
[auto] 第 2 轮：曝光 16667 us  增益 3.0 dB → 亮度 17.3
[auto] 曝光到帧率上限（16667 us），增益提到 6.0 dB
[auto] 第 3 轮：曝光 16667 us  增益 6.0 dB → 亮度 24.6
...
[auto] 定档：曝光 16667 us  增益 12.0 dB → 亮度 48.8
```

**为什么先加曝光、后加增益**：这两件事的代价不一样。

| 手段 | 换来的 | 付出的代价 |
| --- | --- | --- |
| 曝光时间 | 亮度，线性 | 超过 12 ms 后帧率 ≈ 1/曝光（30 ms → 35 fps） |
| 增益 | 亮度，3 dB ≈ 1.41 倍 | 噪点变多，画面变糙 |

所以曝光先顶到「帧率下限」对应的上限（`1e6 / min_fps` us），到顶了才动增益。
这台相机的增益上限是 **12 dB**（再往上设会被静默夹回 12）。

夜间实测曝光-亮度对照（房间灯关、对着工作台）：

| 曝光 | 增益 | 平均亮度 | 实测帧率 |
| --- | --- | --- | --- |
| 3000 us | 3 dB | **2.6**（全黑，原来的默认值） | 83 |
| 6000 us | 3 dB | 5.9 | 82 |
| 6000 us | 12 dB | 17.1 | 82 |
| 12000 us | 12 dB | **35.0**（仍保 83 fps） | 83 |
| 16667 us | 12 dB | **48.8**（现在的默认起点） | 62 |
| 30000 us | 12 dB | 82.9 | 35 |
| 60000 us | 12 dB | 141.3 | 18 |

参数（都可写在 `rm_config.yaml` 的 `camera.exposure` 段，命令行同名参数优先级更高）：

| 参数 | 默认 | 含义 |
| --- | --- | --- |
| `auto_bright` | `true` | 打开相机后自动调亮 |
| `target_bright` | `[45, 70]` | 目标平均灰度（0~255） |
| `min_fps` | `60` | 帧率下限，直接换算成曝光上限 `1e6/min_fps` us |
| `max_gain` | `12` | 增益上限 dB |
| `exposure_time_us` / `gain_db` | `16667` / `12.0` | 自动调亮的起点；也是关掉自动调亮时的固定值 |

```powershell
python camera_capture.py --target-bright 80,110   # 要更亮
python camera_capture.py --min-fps 30             # 允许掉到 30 fps，换更亮的曝光
python camera_capture.py --no-auto-bright --exposure 12000 --gain 12   # 定死，自己管
python camera_capture.py --save-exposure          # 把这次定下来的档写回 yml
```

**注意**：给了 `--exposure` 或 `--gain` 时自动调亮默认关闭（舰长要定死就别让程序改）。
`--auto-bright` 是**启动时调一次**，不是实时跟踪；中途开灯关灯，重开一次程序即可。

**自动增益会把增益顶到上限，噪点明显**——标定和训练采图要固定增益（`--no-auto-bright` + 固定值），
否则两次采图的噪声底不一样，复现不了。

## 7. 实测参数与调整建议

| 参数 | 实测值 | 备注 |
| --- | --- | --- |
| ExposureTime | 5952 us（相机当前值） | 装甲板在 3–5 m 外，室外强光下建议 500–2000 us；室内夜间 5000 us 也偏暗，要靠增益 |
| Gain | 0 dB（手动） | 夜间用 `--auto-gain continuous`（自动会加到约 17 dB）；标定采图要固定增益，不要自动 |
| ExposureMode | Timed(0) | 本机枚举是 Timed / TriggerWidth / TriggerControlled，**不是自动手动** |
| ExposureAuto / GainAuto | 默认不动 | 只有命令行显式给 `--auto-exposure` / `--auto-gain` 才改 |
| AcquisitionFrameRate | 165 fps 上限 | 实际采集 78 fps，瓶颈在 USB3 传输与转换 |
| PixelFormat | **BGR8Packed**（本机 0x02180015） | 彩色。注意本机用的是 GenICam 老版 SFNC 数值表，`RGB8Packed=0x02180014`，与新版 PFNC 相反 |
| Width×Height | 1440×1080 | 推理若降到 640×640，记得用 ROI 裁剪而不是缩放 |

## 8. 排查

| 现象 | 原因与处理 |
| --- | --- |
| `No module named 'MvCameraControl'` | 用的是老写法；现在是 `MvCameraControl_class`，程序会自动处理 |
| `The function is not implemented` | 装成了 `opencv-python-headless`，没有 GUI。程序会自动关掉预览；要窗口就 `pip uninstall -y opencv-python-headless && pip install opencv-python` |
| `timebase ... not supported by MPEG 4 standard` | 帧率超过 60，mp4v 编不了，程序会自动退回 avi |
| `找不到 MVS 安装目录` | 装到了别处 → 设 `MVS_ROOT` 环境变量 |
| 枚举到 0 台 | ① 供电 ② USB3 口 ③ 驱动 `mvu3v` 是否在设备管理器里绑定 ④ `MVCAM_COMMON_RUNENV` 是否指向安装目录 |
| 能枚举但 0 帧 | `MV_CC_StartGrabbing` 没调用，或 `TriggerMode` 被置成 on（程序已默认设 off 并启动取流） |
| 画面全灰 / 一片白 | 曝光太大或镜头没盖；把 ExposureTime 调小看变化。**若整幅没有一点颜色**，多半是像素格式停在 Bayer/Mono 且没做还原——程序现在每次启动都会按相机枚举表重设 BGR8Packed |
| **画面很暗但颜色正常** | 环境光的问题（房间关灯）。默认已自动调亮，看日志里 `[auto] 定档` 那行；不理想就 `--target-bright 50,80` 或 `--min-fps 30` |
| 设了 `--exposure` 没反应 | 自动曝光把它顶掉了——程序现在会先关 ExposureAuto 再设值 |
| 画面模糊 | 镜头未对焦 / 镜头盖没拆；本机首帧就是糊的 |
| 颜色发绿或发紫 | 像素格式不是 BGR8Packed（用 `--pixel BGR8` 强制） |
| 红蓝反了 | 像素格式数值表认错（见坑六）。程序按符号名处理，不会再犯；历史录像作废 |
| OpenCV 后端打不开 | 海康 USB3 不是 UVC，必须走 MVS 后端，OpenCV 只是兜底 |

## 9. 之后的用法（对齐项目流程）

- 标定时用这个程序取流，采棋盘格图 → 产出 `rm_config.yaml`（`intrinsics` 段的 `K` 内参、`D` 畸变、图像尺寸）
- Jetson 端的采集层要写成和 `Camera` 抽象接口一致的 C++ 实现，SDK 调用换成 MVS 的 C++ API
- 训练用的推理分辨率必须和标定分辨率一致（若用 ROI 裁剪，标定也要在同样的 ROI 下做）

相关文档：`..\docs\构建大纲.md`（P1 相机与标定 / P2 Python 最小验证）、`docs\相机手册-获取说明.md`
