# pc\calib —— 相机标定

目标：算出相机内参 `K` 和畸变 `D`，写回 `jetson\config\rm_config.yaml` 的 `intrinsics` 段，供 PnP 解算装甲板位置。相机是海康 MV-CS016-10UC，分辨率 1440×1080；标定板是 8×8 方格、7×7 内角点。

## 目录

```
pc\calib\
├─ README.md                         本文件：流程与目录说明
├─ docs\采图指南.md                  拍多少、怎么摆位姿、怎样量格边（重标前先读）
├─ scripts\                          主流程脚本
│  ├─ 02_capture_calib.py            空格拍照，只存检出角点的帧
│  └─ 03_calib.py                    读角点算内参，写回配置和报告
├─ tools\                            离线检查/自检，不参与采集和标定主流程
│  ├─ check_calib_coverage.py        拍完先查位置/距离/倾角覆盖够不够
│  └─ selftest_calib_pipeline.py     合成棋盘格→调真标定脚本的链路自检
├─ assets\
│  └─ 棋盘格_8x8方格_7x7内角点.png   要打印的标定板图案
├─ captures\                         原始采集数据，每个 session 一个子目录（不进 Git）
│  ├─ session_20261106_171028\       30 张
│  ├─ session_20261106_214557\       132 张
│  ├─ session_20261106_225954\       18 张
│  ├─ session_20261106_230911\       18 张
│  ├─ session_20261106_231433\       17 张
│  └─ session_20261106_231641\       27 张，含原始 session.json
└─ results\                          标定产物
   ├─ calib_result.json              最近一次标定报告（K、D、RMS、逐图误差）
   └─ 重投影检测\                     5 张对比图：绿圈实测角点，红点反投影，左上角为误差
```

`captures\` 共 6 个批次、242 张有效图，每张由同名三件套组成：`.png` 原图、`.npz` 预检出的 49 个角点像素坐标（`float32 (49,2)`）与 `image_size`、`.json` 采集参数。批次按一次启动采集命名，索引在每次启动时从 `calib_000` 重新编号，所以不同批次可以有相同的索引——靠 `session_时间戳` 文件夹区分，不再混放进同一个目录。`session.json` 记录该次采集的张数、残张数、时间与文件名。

## 重标流程

```powershell
conda activate tts0
cd E:\robomaster\视觉框架

# 1. 打印 assets\棋盘格_8x8方格_7x7内角点.png，量准横纵格边填到 rm_config.yaml 的 camera.chessboard
# 2. 采集：不给 --out 时每次自动新建 captures\session_<开始时间>\
python pc\calib\scripts\02_capture_calib.py
#    空格=保存并编号，D=撤销上一张（连删同名三件套），Q/ESC=结束

# 3. 先检查覆盖（默认递归读取 captures 下所有 session 的 npz）
python pc\calib\tools\check_calib_coverage.py

# 4. 标定（默认读 captures 下全部批次；也可只给某一个 session 目录）
python pc\calib\scripts\03_calib.py
python pc\calib\scripts\03_calib.py --model fisheye
python pc\calib\scripts\03_calib.py --images pc\calib\captures\session_20261106_231641
```

`02_capture_calib.py` 的棋盘格规格、视场参数全部从 `jetson\config\rm_config.yaml` 的 `camera.chessboard` 读；可用 `--cols --rows --square --square-y --exposure --gain` 临时覆盖。`--out 某目录` 可指定一个固定输出目录，此时不自动新建 session 子目录。采集中途误拍按 D 会连同该张的 png/npz/json 一起撤销。

`03_calib.py` 默认递归收集 `captures\**\*.png` 和同名 `.npz`（过去的分批数据仍能一起用），用实际图或缓存角点做针孔/鱼眼标定，输出到 `results\`，并把 `intrinsics` 写回 `jetson\config\rm_config.yaml`。重跑前想保留旧内参，先备份该配置，或用 `--out-yaml` 写入别的文件；`--vis-dir` 可覆盖重投影图输出目录。`tools\selftest_calib_pipeline.py` 传入自己的 `--images --out-yaml --out-json --vis-dir`，只写临时目录，不碰真实配置与结果。

`results\重投影检测\` 的图名仍保留内部前缀 `reproj_XX_原图文件名.png`；`XX` 是该图在本次数据顺序里的序号。绿圈与红点越重合越好。`calib_result.json` 中 `rms_px` 是全样本重投影均方根误差，`per_view_error_px` 是逐图误差，`pose_angle_spread_deg`、`pose_distance_spread_mm` 描述姿态覆盖。RMS 小只说明模型拟合这组照片；主点、fx/fy 与真实尺度仍要结合棋盘格验证。

| RMS | 判断 |
| --- | --- |
| < 0.5 px | 很好 |
| < 1.0 px | 可用（项目要求） |
| 1~2 px | 凑合，查板子是否平、光照是否均匀 |
| > 2 px | 重拍：板要平、光要匀、姿态要多样 |

镜头视场不宽、边缘不弯用默认针孔模型；视场很宽、边缘明显拉伸可用 `--model fisheye`。现有报告对应的是 **242 张全量批次**的结果；想复现旧报告或只重标某一批，用 `--images` 指定那个 `session_*` 目录即可。

详细拍法与格边量法见 [docs\采图指南.md](docs/采图指南.md)。重投影的直观含义是：把已知三维位置的棋盘格角点按当前内参、畸变和位姿投回照片，比较它和实际检出像素的偏差；它衡量几何拟合好坏，不等同于实际测距误差。

常用离线工具：

```powershell
python pc\calib\tools\check_calib_coverage.py
python pc\calib\tools\check_calib_coverage.py --dir pc\calib\captures\session_20261106_231641
python pc\calib\tools\selftest_calib_pipeline.py
python pc\vision\tools\validate_pnp_chessboard.py      # 默认也递归读 pc\calib\captures
```
