# pc\vision —— PC 端推理、角点检查与几何解算

这是 PC 端的推理、角点检查和 PnP 解算，也是 `jetson\src` 算法可观察、可测量、可复现实验的版本。脚本可以从仓库根直接运行；默认权重是 `pc\models\best.pt`，默认数据集是 `pc\data\XJTLU_2023_Detection_ALL\images`，默认相机参数来自 `jetson\config\rm_config.yaml`，默认输出落在 `pc\out\`。

| 文件 | 做什么 |
| --- | --- |
| `infer.py` | YOLO26n-pose 4 关键点推理：输出框、类别、置信度、四个灯条角点。可单图、目录、视频、实时相机；`--vis` 把标记图写到 `pc\out\infer_vis`；`--out-json` 保存检测结果。权重用 `--weights` 可换，`--device cpu` 可不用 GPU。依赖 `ultralytics`，没装时只能做不加载权重的路径检查。 |
| `corner_check.py` | 验证关键点顺序稳定性，不直接相信可视化：检查凸四边形、有向面积符号一致、横边/竖边比接近装甲板比例，`--sheet` 生成抽查拼图到 `pc\out\corner_check`。 |
| `pnp.py` | 四角点到已知物点的 PnP。默认物点规格 `bar`=132×54 mm；可选 `small`/`big`。包含 IPPE 双解与选解、重投影误差、合成自检、实时相机、纸样模式；`--out-dir` 默认 `pc\out\pnp`。`--synthetic` 不需要相机和权重。 |
| `vision_types.py` | 冻结的数据结构：`Detection`、`Armor`、`TargetCmd` 等，由推理脚本产出，PnP 和 C++ 侧按同一语义使用；不是独立入口。 |
| `docs\09-2027新装甲应对方案.md` | 2027 点阵屏装甲的规则、风险、三条应对路线与时间表；与 `tools\find_screen_quad.py` 配套的研究记录。 |
| `tools\` | 围绕视觉链路的离线验证与原型，见下表。 |

`tools\` 每个脚本都在使用它的同一模块下，不再放在仓库根的公共 `tools\`：

| 工具 | 做什么 / 怎么用 |
| --- | --- |
| `tools\validate_pnp_chessboard.py` | 用已采的棋盘格 `.npz` 当已知尺寸目标：49 点基准对比 4 点 PnP 的距离误差，验证算法和标定内参。默认递归读取 `pc\calib\captures`。 |
| `tools\make_light_bar_pattern.py` | 生成 1:1 的 132×54 mm 灯条纸样 PNG/PDF 到 `pc\out\pattern\`；实测校验尺后加 `--ruler-measured L` 重出补偿版。配合 `pnp.py --pattern-board` / `--pattern-pair`。 |
| `tools\selftest_board_ruler.py` | 合成「棋盘格 + 纸样同框」验证 `pnp.py` 的 measure_pattern_on_board，能不用打印机先验方法。会把场景图写到 `pc\out\board_ruler_selftest\`。 |
| `tools\selftest_pattern_mode.py` | 按 1～5 m、多方位合成纸样，验证 `pnp.py` 的纸样识别与 PnP 距离误差；需要 cv2/numpy 和可读的标定参数。 |
| `tools\find_screen_quad.py` | 2027 点阵屏路线原型：找发光矩形四角，不靠外观分类；`--selftest` 是合成自检，`--image`/`--dir` 处理照片，`--draw` 指定输出叠加图，例如 `python pc\vision\tools\find_screen_quad.py --image foo.jpg --draw pc\out\quad.jpg`。 |
| `tools\calib_ballistics.py` | P6 打靶数据反解 k1/v0；`--selftest`、`--records shots.csv`、`--write`。写回的是 `jetson\config\rm_config.yaml` 的 ballistics 段，属于 Jetson 参数整定，不是相机标定。 |

常用命令：

```powershell
python pc\vision\infer.py --images pc\data\XJTLU_2023_Detection_ALL\images --limit 60 --vis
python pc\vision\corner_check.py --limit 300 --sheet
python pc\vision\pnp.py --synthetic
python pc\vision\tools\find_screen_quad.py --selftest
```

注意：当前 `tts0` 环境没有安装 `ultralytics`，不代表 `infer.py` 或 `corner_check.py` 有误；可以在装有 ultralytics 的 `yolo` 环境运行推理。2026-12-22 在 `tts0` 复跑 `pnp.py --synthetic` 时，375 个样本中位距离误差 0.0000%、p90 79.203%，判据 p90<3% 未通过；合成路径不加载权重，结果与目录整理无关。后续调整算法时应保留真实图和棋盘格验证结果再判断是否改善。
