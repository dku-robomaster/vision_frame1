# Agent 工作指南

这份文档告诉接手仓库的 Agent：这里是什么、先做什么、不能碰什么、改完怎么算完成。人也可以看。

## 记住这一条

改代码就同步改 README。命令、路径、参数默认值、行为、限制只要有变化，对应 README 必须同一轮更新。README 和代码对不上，任务不算完成。

README 按目录层级写：最外层只说明 `pc` 和 `jetson` 各自做什么；上级目录的 README 只说明直接子文件夹各自做什么；具体到某个板块的 README 才说明该板块内每个文件做什么、怎么运行。板块内容已经有统一入口文档时（例如 `pc\protocol\docs\07-接口文档.md` 已经列了各分册和用途），README 只给入口链接，不再重复列子文档清单和各自内容。已经符合这个层级的 README 不用重复改写。

README 写给要用它的人，不写给作者或评审看。说人话：读者要做什么、敲什么命令、会看到什么、得到什么文件。技术小白能照做，术语第一次出现用大白话解释，例如“PnP：由图像里的四个角点反推板子的位置”。
- 完成状态只报结果，写“预览窗口：能正常显示”。不要写“需要完整版 opencv-python，不能装 headless 版”，那是原因和排障信息，放排障文档。
- 结论短到只剩动作和结果。SDK 只写本机位置和下载链接，例如“本机 MVS SDK：`E:\Hikrobot_MVS_client\MVS`，下载：URL”；不要再补 MVS 包含什么、官网还能下什么、目录缺什么。与读者下一步无关就不写。
- 同一件事只说一次，文件用途和目录说明也一样：下级入口已经写了，上级只链接不重抄。产出按运行方式分组，一行或一段列出这种运行方式产生的全部文件；不要把“默认录像”作为表格标签重复三遍。参数表负责查参数，上面的示例不必把每个参数含义再讲一遍。
- 不写实现过程、历史沿革、内部模块名和“作者觉得”的说明。每句话都要能回答“读者要做什么”或“读者会得到什么”；删掉不影响操作和判断的句子直接删掉。项目历史和详细验证数字放 `pc\docs\`。
- 尽量不用成对星号加粗，靠标题、列表、表格、代码块和反引号表达层级。排版紧凑，不要到处留空行：标题下紧跟正文或列表，连续列表项之间不空行，只在标题前、代码块或表格前后留 Markdown 渲染必需的最少空行。
- 交付前重读：能否再删一半？有没有重复行、没用的背景、只有作者才关心的细节？有就删。

接口文档分两种用途写：`pc\protocol\docs\07-00-模式与收发速查.md` 给人看，只写结论和主要信息（谁给谁发、哪个模式发），不要扩成字段手册；`07-01`～`07-06` 给 Agent 查完整字段、偏移、版本历史和实现细节。改字段或模式后先改明细，再同步速查里受影响的结论，不要把明细整段复制进速查。

## 仓库做什么

RoboMaster 步兵机器人的视觉代码，分为运行位置不同的两半。

| 位置 | 干什么 |
| --- | --- |
| `jetson\` | 上板编译运行的 C++：相机取帧、模型推理、装甲板选择、EKF、弹道、MPC、通信。真正控制比赛机器人自瞄的是这里。 |
| `pc\camera\` | 电脑连海康 MV-CS016-10UC 相机（配套镜头 MVL-HF0824M-10MP）：取流、调参、录像、拍照；也是参数读写工具。 |
| `pc\calib\` | 相机标定：`scripts\` 采样和计算，`captures\` 原始数据，`results\` 报告和重投影图，`tools\` 检查与自检，`docs\` 内参/外参采图指南，`assets\` 标定板。 |
| `pc\vision\` | 电脑上的推理、角点检查、PnP 解算和验证，不直接上车发指令。 |
| `pc\models\` | PC 用权重 `best.pt`、`best.onnx` 和导出脚本；Jetson 的 `.engine` 在 `jetson\models\`。 |
| `pc\simulation\` | Blender 仿真：渲染目标、调自己的检测与 EKF、输出真值。 |
| `pc\protocol\` | PC 协议库、字节流解码、接口文档和 C 头文件生成、跨端自检。 |
| `pc\monitor\` | PC 看 Jetson 监看流、做功能验收、把调试画面导成视频。 |
| `pc\deploy\` | 在 PC 上通过 SSH 操作 Jetson：探测、部署、传文件、装环境、编 engine。 |
| `pc\docs\` | 构建大纲、未完成清单、整理记录。改代码前可查背景，但 README 才是当前用法的入口。 |
| `pc\data\`、`pc\out\`（除其中的 `README.md`）、`pc\calib\captures\` | 大体积本地数据与输出，被 `.gitignore` 忽略，克隆仓库不会自带。 |

两个唯一来源不要绕开：所有参数在 `jetson\config\rm_config.yaml`，所有通信帧格式在 `jetson\config\protocol.yaml`。PC 和 Jetson 都读它们，改 YAML 时保留注释和结构，改协议字段后同步生成器和文档。

## 先选对环境

所有命令在仓库根 `E:\robomaster\视觉框架` 执行。先确认解释器，不要凭系统默认 `python` 判断。

- conda `tts0`：CUDA、PyTorch 以及相机采集、标定、PnP、协议、部署脚本的常用环境。有 cv2、numpy、scipy、yaml、onnx、onnxruntime、paramiko、torch；当前没有 ultralytics。
- conda `yolo`：模型推理用，有 ultralytics、torch、cv2、numpy、yaml、scipy；当前没有 onnxruntime 和 paramiko。
- 模型导出同时需要 ultralytics、onnx、onnxruntime、torch；当前没有一个环境同时齐备，先检查缺包再处理，别默认能跑。
- 完整第三方依赖清单见根目录 `requirements.txt`。海康 MVS SDK、Blender 内置的 `bpy`/`mathutils`、Jetson 的 CUDA/TensorRT/OpenCV 不是 pip 包，按清单注释单独安装。
- 海康 MVS SDK 本机装在 `E:\Hikrobot_MVS_client\MVS`，Python 绑定是 `Development\Samples\Python\MvImport\MvCameraControl_class.py`；相机采集用 conda `tts0`，`camera_capture.py` 会自动查找，装在别处时设 `MVS_ROOT`。
- 跑 Python 自检加 `-B` 或设置 `PYTHONDONTWRITEBYTECODE=1`，避免留下 `__pycache__`。中文路径读写图片用 `camera_capture.imread/imwrite`，不要直接依赖 OpenCV 原生接口。

## 动手前

1. 先 `git status --short`，看有没有别人或舰长未提交的改动。不要覆盖、回退或顺手格式化不属于你任务的修改。
2. 读目标模块的 `README.md` 和相关代码，别按文件名猜行为。本仓库有多个 Agent 协同，文件可能在你操作期间被更新，改前重读。
3. 舰长删除的大数据（如 `pc\data\上交视频\`）和整理过的目录不要擅自恢复或整体搬迁。任务需要改结构时，先列清文件去向，再改代码与所有引用。
4. 不确定或未经验证就直说，不把猜测写成结论。发现已有失败，先分清是不是你的改动引入的。

## 改代码时

- Python 路径从 `__file__` 推出，不新增写死的 `E:\...` 本机路径；命令示例可以从仓库根写相对路径。中文注释简短说明为什么，算法参数改动要说明依据。
- 改共享模块（`camera_capture`、`vision_types`、协议库、`rm_config.yaml`、`protocol.yaml`）先搜所有调用方。PC 与 Jetson 共享字段时两边一起核对。
- `pc\calib\scripts\calib.py` 默认会覆盖 `jetson\config\rm_config.yaml` 的 `intrinsics`，并写 `pc\calib\results\`。试参数或重标实验先用 `--out-yaml`、`--out-json`、`--vis-dir` 指向临时目录，跑完清理。
- `capture_calib.py` 用摄像头和 GUI，不能在没有硬件的环境里假装跑过。它默认每次新建 `pc\calib\captures\session_<开始时间>\`，不要破坏已有批次。
- 凭据只从环境变量 `RM_JETSON_PASSWORD` 读取，不把密码、密钥或 `.vscode\` 内容写进代码、README、日志或提交。
- 只清理自己生成的临时目录和缓存。`pc\out\` 下原有 `bin` 可复用；`pc\calib\captures\` 原始采集、`pc\models\` 和 `jetson\models\` 的权重、`jetson\config\` 的参数都不要随意覆盖。

## 改完怎么验

先做最小验证，再据影响面扩大。下表是常用离线自检，更多命令见各模块 README。

| 改了什么 | 至少跑什么 |
| --- | --- |
| 任意 Python 文件 | 用目标环境做语法编译检查，确认没有新的 SyntaxWarning。 |
| 相机、标定脚本或标定路径 | `python -B pc\calib\tools\check_calib_coverage.py`、`python -B pc\calib\tools\selftest_calib_pipeline.py`、`python -B pc\vision\tools\validate_pnp_chessboard.py`。 |
| 协议库、生成器、帧格式 | `python -B pc\protocol\proto.py --selftest`、`python -B pc\protocol\gen_protocol_doc.py --check`；头文件生成用 `gen_c_header.py --print` 先看输出。 |
| 视觉几何、纸样、角点工具 | 各工具自带的 `--selftest` 或合成的自检；涉及真实图时注意当前环境是否装了依赖。 |
| C++ 自检工具或配置 | 对应可执行文件或 `python -B pc\protocol\bridge_selftest\run.py --cboard <C板工程>`；没有硬件就写“未上板验证”。 |

已知旧问题不要误判成新回归：`pc\vision\pnp.py --synthetic` 在当前数据上仍报 p90 79.203% 未通过；`pc\out\bin\config_check.exe` 会以 `0xC0000005` 退出；`pc\vision\tools\selftest_pattern_mode.py` 只打印 5/15 在阈值内且不设失败退出码；跨端桥接自检需要匹配的 C 板工程，当前默认路径可能不存在。修它们需要单独任务和前后对比数据，不在无关改动里顺手认定已修好。

验证结果只写实际跑过的。没装 `ultralytics` 就不要说重新验证了 YOLO；没连相机、Jetson、Blender 就明确说明。测试临时输出放临时目录或用已有忽略目录，结束后删掉自己的临时文件。

## 交付

- 没被要求就不要 commit 或 push；不执行 `git reset --hard`、强制 checkout 之类会吞掉别人改动的操作。用户要求提交时只提交本次相关文件，检查 diff 和工作树。
- 最终回复说清改了什么、验证结果、没验证的部分。附上关键命令或文件路径即可，不复述整篇 README。
- 再次检查：代码改了，对应 README 改了吗？旧路径、旧默认值、旧说法还在吗？README 里有没有粗体堆砌、空话和小白看不懂的术语？有就修掉再交。
