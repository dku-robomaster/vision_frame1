# pc\out —— 本地运行输出目录
脚本运行产生的文件默认放这里。除本 README 外都被 `.gitignore` 忽略，不会进 Git，可以删了重建；`bin\` 里现有的可执行文件被仿真和自检脚本复用，不要随手删。
## 目录里现在有什么
| 路径 | 是什么 | 来源 |
| --- | --- | --- |
| `bin\sim_aim.exe` | 给 Blender 仿真用的目标状态估计命令行，内部用框架的 EKF | `jetson\src\sim_aim.cpp`，由 `pc\simulation\aim.py` 调用 |
| `bin\sim_solve.exe` | 给 Blender 仿真用的弹道和解算命令行 | `jetson\src\sim_solve.cpp` 等，由 `pc\simulation\shot.py` 调用 |
| `bin\armor_filter_test.exe` | 装甲板尺寸过滤器的自测 | `jetson\src\armor_filter_test.cpp` |
| `bin\config_check.exe` | 检查配置和代码是否对得上：缺键、多余键 | `jetson\src\config_check.cpp`，已知运行时会报 `0xC0000005` 退出 |
## 运行其他脚本后会出现
| 路径 | 生成方式 | 内容 |
| --- | --- | --- |
| `MV-CS016-10UC_<时间戳>.mp4` 或 `.avi`、`_first_frame.png`、`_f<帧号>.png`、`camera_params_*.json` | `pc\camera\camera_capture.py`（默认输出到这里） | 录像、首帧图、抽帧图、打开相机时读到的参数快照 |
| `photos\` | `camera_capture.py --photo` | 按空格拍下的 PNG |
| `_photo_mock\` | `pc\camera\selftest_photo_mode.py` | 拍照模式自检用的临时图 |
| `.capture.lock` | `camera_capture.py` | 防止两个进程同时开相机的锁文件，正常退出会清掉 |
| `functional_test\ec.bin`、`dbg.bin`、`ft_00.jpg`～`ft_02.jpg` | `pc\monitor\functional_test.py` | 功能验收拉回 PC 的原始字节流和 3 张预览图 |
| `overlay.mp4` | `pc\monitor\functional_test.py --make-video` | 由监看字节流合成的叠加画面视频，可用 `--out` 改路径 |
| `viewer\viewer_000000.png` 等 | `pc\monitor\viewer.py` 按 S 存图 | 当前叠加画面的单帧截图 |
| `viewer\video_<时间>.mp4` | `pc\monitor\viewer.py --record` | 实时监看时自动录下的画面 |
| `corner_check\` | `pc\vision\corner_check.py --sheet` | 角点标注拼图 |
| `pattern\` | `pc\vision\tools\make_light_bar_pattern.py` | 1:1 灯条纸样 PNG 和 PDF |
| `protocol.md` | `pc\protocol\gen_protocol_doc.py --out pc\out\protocol.md` | 生成的协议字段文档 |
| `sim\` 或 `--out` 指定的目录 | `pc\simulation\scene.py` 等仿真脚本 | 渲染帧、真值、检测结果和评测输出 |
| `rm_debug.bin`、`rm_ec_rx.bin`、`debug.bin` 等 | 从 Jetson 拷回的监看或串口字节流 | 给 `viewer.py --file`、`protocol_dump.py`、`functional_test.py --make-video` 读取 |
