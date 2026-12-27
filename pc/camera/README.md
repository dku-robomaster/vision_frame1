# 相机采集（海康 MV-CS016-10UC + MVL-HF0824M-10MP）
相机：海康 MV-CS016-10UC，USB3 工业相机，1.6 MP，序列号 DB1921799，分辨率 1440×1080。型号以 `camera_capture.py --list` 的输出和铭牌为准
镜头：海康 MVL-HF0824M-10MP，8 mm 定焦、F2.4~F16 手动光圈、手动对焦、1/1.8" 10MP、C-Mount。
| 资料 | 用途 |
| --- | --- |
| [docx/README.md](docx/README.md) | 检测需要调哪些参数，曝光、增益、光圈、对焦、白平衡怎么定 |
| [docx/排障与踩坑.md](docx/排障与踩坑.md) | **给agent用的**没画面、太暗、太糊、颜色不对、录像或 SDK 报错 |
| [用户手册/MVS工业相机客户端_用户手册_V5.1.0.pdf](用户手册/MVS工业相机客户端_用户手册_V5.1.0.pdf) | MVS 客户端与 SDK 中文手册 |
| [用户手册/MVL-HF0824M-10MP_20240118.pdf](用户手册/MVL-HF0824M-10MP_20240118.pdf) | 本镜头规格书 |
| [用户手册/MVL-KF0814M-12MPE_20221022.pdf](用户手册/MVL-KF0814M-12MPE_20221022.pdf) | 另一型号镜头规格书 |
本机 MVS SDK：`E:\Hikrobot_MVS_client\MVS`，Python 绑定在 `Development\Samples\Python\MvImport\MvCameraControl_class.py`，`camera_capture.py` 会自动查找；装在别处时设环境变量 `MVS_ROOT`。下载：https://www.hikrobotics.com/cn/machinevision/service/download/?module=0
## 1. 已验证可用
| 项 | 结果 |
| --- | --- |
| 识别相机 | 找到 1 台 MV-CS016-10UC，序列号 DB1921799 |
| 取流 | 1440×1080 BGR8Packed，实测 78–85 fps |
| 颜色 | 红蓝顺序正确 |
| 录像 | 5 秒录制约 400 帧 |
| 预览窗口 | 正常显示 |
## 2. 用法
先进入环境并切到脚本目录：
```powershell
conda activate tts0
cd E:\robomaster\视觉框架\pc\camera
```
### 2.1 三种工作方式
| 做什么 | 命令 | 结果 |
| --- | --- | --- |
| 检查设备 | `python camera_capture.py --list`、`python camera_capture.py --doctor` | 打印相机列表或 SDK、设备自检结果；不采集，不写文件。 |
| 录像（默认） | `python camera_capture.py --seconds 10` | 打开预览并录 10 秒。不写 `--seconds` 或写 `0` 就一直录到 Ctrl+C；加 `--no-preview` 不显示预览但仍录像。 |
| 交互拍照 | `python camera_capture.py --photo` | 按空格保存一张 PNG，按 Q/ESC 退出；不录像。默认存到 `pc\out\photos`，可用 `--photo-dir DIR` 改目录、`--photo-prefix armor` 改前缀。 |
### 2.2 常用参数
| 参数 | 作用 |
| --- | --- |
| `--device N` | 选第 N 台相机，默认 0。 |
| `--backend auto\|mvs\|cv` | 采集后端，默认优先 MVS，失败试 OpenCV。 |
| `--out DIR` | 输出目录，默认 `E:\robomaster\视觉框架\pc\out`。 |
| `--config FILE` | 参数来源文件，默认 `jetson\config\rm_config.yaml`。 |
| `--exposure us`、`--gain dB` | 手动曝光、增益；会关闭对应自动模式，并默认关闭自动调亮。 |
| `--auto-exposure`、`--auto-gain` | `off`、`once`、`continuous`；不传保持相机当前设置。 |
| `--auto-bright` / `--no-auto-bright` | 启动时自动粗调开关，默认开；给了 `--exposure` 或 `--gain` 时默认关。 |
| `--target-bright 45,70`、`--min-fps N`、`--max-gain dB` | 自动粗调的目标平均灰度、最低帧率、增益上限。 |
| `--save-exposure` | 把自动粗调定下的曝光、增益写回配置。 |
| `--fps N` | 限制采集帧率和录像帧率；不传用实测自由帧率。 |
| `--width W --height H`、`--roi x,y,w,h` | 设置分辨率或裁剪区域。 |
| `--pixel FMT` | 像素格式：`BGR8`、`RGB8`、`BayerRG8`、`Mono8` 等；默认自动选 BGR8。 |
| `--save-frames N` | 录像时每采集 N 帧另存一张 PNG；默认不存。 |
| `--no-preview`、`--preview-scale 0.5` | 不显示预览，或设置预览缩放比例。 |
| `--save-params FILE` | 相机参数改存到指定 JSON。 |
## 3. 输出文件
`--list`、`--doctor` 不产生文件；其余方式每次打开相机会在 `--out` 写一份 `camera_params_<时间戳>.json`，`--save-params FILE` 可改路径。
| 运行方式 | 生成内容 |
| --- | --- |
| 录像（默认） | `MV-CS016-10UC_<时间戳>.mp4` 或 `.avi`：一个主视频；`MV-CS016-10UC_<时间戳>_first_frame.png`：录像第一帧。≤60 fps 且 mp4v 可用时存 mp4，否则退回 avi（MJPG）。 |
| 录像并指定 `--save-frames N` | 除了上面的视频和首帧，每采集 N 帧另存一张原图 `MV-CS016-10UC_<时间戳>_f<五位帧号>.png`；视频照常录制。 |
| 交互拍照 `--photo` | 每按一次空格保存一张 `photo_000_<时间戳>.png`（前缀可改）到 `--photo-dir`，默认 `pc\out\photos`；不生成视频和首帧图。 |
录像默认先取前 20 帧实测帧率，再按实测值写文件，所以视频按真实时间播放。传了 `--fps N` 就按 N 写，采集帧率更高时抽掉多余帧。
## 4. 自动调亮（只负责启动粗调）
打开相机时自动试拍几帧，把整幅画面的平均灰度调到 `target_bright: [45, 70]`，选定曝光和增益后保持固定，不实时跟踪光线。平均灰度正常不代表检测可用：画面大部分暗、只有灯条极亮时平均值也可能合格，但灯条已过曝、数字看不清。视觉检测怎么定参数见 [docx/README.md](docx/README.md)。
调整规则：太暗先加曝光，最多加到 `1000000 / min_fps` 微秒；到顶仍暗，才按 3 dB 一档加增益到 `max_gain`。太亮先减曝光到最低 500 微秒；仍亮再减增益到 0 dB。到达限制就停，太暗加不上会打印警告，仍可正常取流。日志最后一行 `[auto] 定档` 是最终曝光、增益和平均灰度。
当前离线配置：`auto_bright: true`、`exposure_time_us: 8000`、`gain_db: 12.0`、`target_bright: [45, 70]`、`min_fps: 30`、`max_gain: 12`。这些是旧硬件的历史粗调起点，不是检测推荐参数；换新镜头后要实测重定。所有走 `camera_capture` 的 MVS 脚本（录像、拍照、`infer.py`、`pnp.py`、`capture_calib.py`）都读这段配置。
正式检测、比赛、标定和训练采图要固定数值，建议把 `auto_bright` 设为 `false`；`camera_capture.py` 给 `--exposure` 或 `--gain` 时会自动关闭它，`capture_calib.py` 需要在配置里改。
