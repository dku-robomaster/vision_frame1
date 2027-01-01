# pc\calib —— 相机标定
标定跟着 `docs\` 下的两份采图指南走：[采图指南--内参.md](docs/采图指南--内参.md)、[采图指南--外参.md](docs/采图指南--外参.md)。
给 YOLO26 做 4 关键点数据集（相机、场地、拍法、标签格式、自动初标与检查软件提醒）见 [给YOLO26做数据集.md](docs/给YOLO26做数据集.md)。
目标：算出相机内参 `K` 和畸变 `D`，写回 `jetson\config\rm_config.yaml` 的 `intrinsics` 段，供 PnP 解算装甲板位置。相机是海康 MV-CS016-10UC，分辨率 1440×1080，配套镜头为海康 MVL-HF0824M-10MP（8 mm 定焦、C-Mount）；标定板是 8×8 方格、7×7 内角点。现有标定数据是换镜头前拍的，装上新镜头后必须重新标定。

## 目录

```
pc\calib\
├─ README.md                        综述
├─ docs                             内参/外参采图指南+算法资料
├─ scripts\                         主流程脚本
│  ├─ capture_calib.py           空格拍照，只存检出角点的帧
│  └─ calib.py                   读角点算内参，写回配置和报告
├─ tools\                           离线检查/自检，不参与采集和标定主流程
│  ├─ check_calib_coverage.py       拍完先查位置/距离/倾角覆盖够不够
│  └─ selftest_calib_pipeline.py    合成棋盘格→调真标定脚本的链路自检
├─ assets\
│  └─ 棋盘格_8x8方格_7x7内角点.png    要打印的标定板图案
├─ captures\                         原始采集数据，每个session一个子目录
└─ results\                          标定产物
   ├─ calib_result.json              最近一次标定报告（K、D、RMS、逐图误差）
   └─ 重投影检测\                     绿圈实测角点，红点反投影，左上角为误差
```

## 图片数据采用
`captures\` 共 6 个批次、242 张有效图，每张由同名三件套组成：`.png` 原图、`.npz` 预检出的 49 个角点像素坐标（`float32 (49,2)`）与 `image_size`、`.json` 采集参数。批次按一次启动采集命名，索引在每次启动时从 `calib_000` 重新编号，所以不同批次可以有相同的索引——靠 `session_时间戳` 文件夹区分，不再混放进同一个目录。`session.json` 记录该次采集的张数、残张数、时间与文件名。

## 重标程序用途
`capture_calib.py` 的棋盘格规格、视场参数从 `jetson\config\rm_config.yaml` 的 `camera.chessboard` 读；可用 `--cols --rows --square --square-y --exposure --gain` 临时覆盖。`--out 某目录` 可指定一个固定输出目录

`calib.py` 收集 `captures\**\*.png` 和同名 `.npz`（过去的分批数据仍能一起用），用实际图或缓存角点做标定，输出到 `results\`，并把 `intrinsics` 写回 `jetson\config\rm_config.yaml`。重跑前想保留旧内参，先备份该配置，或用 `--out-yaml` 写入别的文件；`--vis-dir` 可覆盖重投影图输出目录。`tools\selftest_calib_pipeline.py` 传入自己的 `--images --out-yaml --out-json --vis-dir`，只写临时目录，不碰真实配置与结果。

`results\重投影检测\` 里绿圈是实测角点，红点是按标定参数投回去的位置，文件名保留内部前缀 `reproj_XX_原图文件名.png`。标定结果是否合格，以及打印和报告里的 RMS、主点偏差、fx/fy 比值、姿态角散布、距离散布各是什么、参考范围是多少，统一看 [docs\采图指南--内参.md](docs/采图指南--内参.md) 的「结果检查」。`calib.py` 会按那里的标准在终端标出通过或警告。

外参没有自动标定脚本，分两套，都按 [docs\采图指南--外参.md](docs/采图指南--外参.md) 标：`extrinsics` 是相机→枪口的平移和角度（枪口位置 + 枪管相对光轴夹角），供云台解算和 PC 叠加的红十字/绿环（`compute_marks` 的弹道起点与枪管方向），量出填入 `extrinsics` 段后用多距离静止靶验证；`referee_camera` 是相机→裁判/图传相机的平移 `C` + 三个姿态角（`R_ref=(Ry(yaw)·Rx(pitch)·Rz(roll))ᵀ`），另含裁判相机自己的内参/画幅，只供 C 板 `assist_to_ec` 那路把相机系 3D 点投到裁判画面（`px_frame=1`），未标定时是占位默认值（单位旋转/零平移、1280×720 占位内参，仍按占位值投影）。两套矩阵不同、不能互填。

## 鱼眼标定
默认针孔模型。鱼眼模型下针对于超广角相机，忽略切向畸变认为径向畸变非常大`--model fisheye` 只是实验不能正式使用：它改用 OpenCV 鱼眼模型拟合并重投影，四个畸变系数只写入报告 JSON，不写回 `rm_config.yaml`；PC 的 `pnp.py` 和 Jetson 端目前仍按针孔五系数解畸变，不能直接拿鱼眼结果。
