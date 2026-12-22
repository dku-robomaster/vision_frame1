# 相机标定流程

目标：算出内参 `K` 和畸变 `D`，写进 `..\jetson\config\rm_config.yaml` 的 `intrinsics` 段，供 PnP 解算装甲板位置用。

相机：MV-CS016-10UC，1440×1080。
标定板：`棋盘格_8x8方格_7x7内角点.png`（**8×8 个方格 = 7×7 内角点**，已验证 OpenCV 能检出）。

> 📖 **要重标的话先读 [`采图指南.md`](采图指南.md)** —— 它讲清楚拍多少张、位姿怎么分布、
> 每张有什么要求，以及**为什么**这么拍。上一轮标定主点偏了 290 像素、fx/fy 差了 7.9%，
> 两个都是"拍法"导致的，不是算法问题。本文只讲流程，不讲拍法。

---

## 一、前置

| 项 | 要求 |
| --- | --- |
| 棋盘格 | 打印本目录的 `棋盘格_8x8方格_7x7内角点.png`，即 **7×7 内角点**（8×8 方格） |
| 格边 | 打印后**量准**，填到 `..\jetson\config\rm_config.yaml` 的 `camera.chessboard` 段（两个脚本都读它） |
| 板子 | 平整，贴在硬板上；弯了角点会偏 |
| 光照 | 均匀，避免反光和硬阴影 |
| 环境 | conda `tts0`，相机接在 PC 上 |

> 格边填错的话，标定 RMS 照样漂亮，但**所有距离会整体偏**——这种错在结果里看不出来。
> 横竖两个尺寸**要分开量**（打印机两个方向缩放不同），量法见采图指南 §1.1。

```yaml
# ..\jetson\config\rm_config.yaml（intrinsics 段）
chessboard:
  cols: 7
  rows: 7
  square_mm: 25.625     # 横向格边长
  square_y_mm: 26.875   # 纵向格边长；0 = 与上面相同（正方格）
  pattern_file: 棋盘格_8x8方格_7x7内角点.png
```

**怎么量格边：** 量整张板子比量单个格子准（尺子边缘误差会被平均掉）。
横向 `板宽 / 8`，纵向 `板高 / 8`。本次实测板子 **20.5 cm × 21.5 cm**
→ 205/8 = 25.625 mm，215/8 = 26.875 mm。

**两轴不一样怎么办：** 打印被拉伸、或者量测本身有误差，都会出现 x/y 不相等。
两个脚本都支持 `--square-y`（纵向格边），按实测填即可——**相机看到的就是这张纸**，
模型只要如实描述它就行。若强行按正方格算（26.25），距离会有约 2% 的偏差。

## 二、采图

```powershell
conda activate tts0
cd E:\robomaster\视觉框架

python pc\calib\02_capture_calib.py                 # 默认值全从 rm_config.yaml 读
python pc\calib\02_capture_calib.py --exposure 2000 --gain 0
python pc\calib\02_capture_calib.py --square 25.625 --square-y 26.875   # 临时覆盖
```

操作：

| 键 | 作用 |
| --- | --- |
| 空格 | 拍照（**只有检测到棋盘格才存**，废图直接丢弃） |
| D | 撤销上一张 |
| Q / ESC | 结束 |

画面上会实时显示角点检测结果：绿框+`READY` 表示检测到了，可以按空格；
`chessboard not found` 表示没看到板子。

**拍法（决定标定质量）：**

- 板子四角都在画面里，别切掉
- 板子占画面 30%~70%
- **姿态要多样**：正对、左右斜、上下斜、近、远，各来几张
  （脚本会统计"姿态最大偏转"，低于 15° 会警告）
- 同一个位置别连拍多张

产出：

```
pc/calib/images/calib_000_<时间戳>.png     原始图
pc/calib/images/calib_000_<时间戳>.npz     该图角点
pc/calib/images/calib_000_<时间戳>.json    元信息
pc/calib/session.json                      本次汇总
```

**张数：** 12~30 张比较稳（脚本少于 12 张会提醒）。

## 三、算标定

```powershell
python pc\calib\03_calib.py                                # 默认针孔模型
python pc\calib\03_calib.py --model fisheye                # 鱼眼镜头用这个
python pc\calib\03_calib.py --square 25.625 --square-y 26.875
```

输出：

```
RMS 重投影误差：0.25 px
单图误差：最好 0.18 / 最差 0.41 px
内参 K：
     1180.624670     0.000000   720.087505
        0.000000  1180.622374   539.965877
        0.000000     0.000000     1.000000
畸变 D：[...]
[vis] pc/calib/reproj/reproj_00_xxx.png      重投影对比图（绿=实测，红=重投影）
[json] pc/calib/calib_result.json
[yml]  jetson/config/rm_config.yaml 已更新
```

**误差判断：**

| RMS | 结论 |
| --- | --- |
| < 0.5 px | 很好 |
| < 1.0 px | 可用（项目要求） |
| 1~2 px | 凑合，查板子平不平、光照均不均 |
| > 2 px | 重拍：板子要平、光要匀、姿态要多样 |

重投影对比图一定要看一眼：绿点和红点应该基本重合，重合不了就是标定没救。

## 四、怎么选模型

- 镜头视场角不大（对焦清晰、边缘不弯）→ **针孔**（默认）
- 视场角很宽、边缘明显拉伸 → **鱼眼**（`--model fisheye`）

判据：两种都跑一遍，**RMS 更小的那个**就是要用的。畸变系数 `D` 里
针孔模型通常出现 k1、k2、p1、p2、k3 五项，鱼眼模型是四个 k1~k4。

## 五、写回的文件

`jetson/config/rm_config.yaml` 的 `intrinsics` 段会被更新：

```yaml
calibration:
  done: true
  date: '20261030'
  image_width: 1440
  image_height: 1080
  K: [[fx, 0, cx], [0, fy, cy], [0, 0, 1]]
  D: [k1, k2, p1, p2, k3]
  distortion_model: pinhole
  reprojection_error_px: 0.2531
  calib_images: 18
  chessboard: 7x7
  square_mm: 25.0
```

## 六、坑（都踩过）

| 坑 | 说明 |
| --- | --- |
| OpenCV 中文路径 | `cv2.imwrite` / `cv2.imread` 在非 ASCII 路径下**静默失败**（不报错，图就是没出来）。用 `camera_capture.imwrite()` / `imread()` |
| `findChessboardCornersSB` 返回顺序 | 是 `(retval, corners)`，经典 `findChessboardCorners` 是 `(corners, retval)`，写反了会一直"检测失败" |
| `drawChessboardCorners` 第 4 个参数 | OpenCV 4.13 里参数名是 `patternWasFound`，**必须位置传参**：`cv2.drawChessboardCorners(view, (c,r), corners, True)`。写成 `found=True` 会报 `missing required argument 'patternWasFound' (pos 4)`，而且是**在检测到棋盘格之后**才炸，一按空格就整段崩 |
| 经典 API 的点类型 | `calibrateCamera` 要求物点是 `float32`(Point3f)、像点是 `float32`(Point2f)，用 float64 会报 `Unsupported format` |
| 相机掉线 | USB3 相机供电/休眠掉线后，Windows 里会整个消失（`Present=False`），程序报"枚举到 0 台"。重新插拔即可 |
| 分辨率必须一致 | 标定用的分辨率要和推理时一致；若推理用 ROI 裁剪，标定也要在同样的 ROI 下做 |
| 8×8 方格的板子 | 7×7 内角点对应 8×8 方格，**四角同色**，检测器对这种板子比"异色角"更敏感；拍的时候板子要完整入画（缺一条边就检不出来） |

## 七、相关

- `..\camera\camera_capture.py` —— 采集底层（MVS 后端），本目录的脚本复用它
- `tools\selftest_calib_pipeline.py` —— 不接相机也能验证标定链路
- `..\docs\05-实施步骤总览.md` —— 总计划，P1 是标定、P2 是 PnP 解算
- 标定出来之后：P2 的 `solvePnPGeneric` 用 `K`、`D` 解算装甲板三维位置
