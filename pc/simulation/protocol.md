# 仿真 ↔ 视觉框架 接口

仿真只做两件事：**出图**和**出真值**。检测全部由你自己的视觉框架完成，
仿真里没有任何内置检测器。

---

## 1. 仿真给视觉框架的东西

目录 `<out>/`：

```
frames/frame_000000.png      # 1440×1080（或 --width/--height 指定）BGR 图
ground_truth.json            # 给评分用，视觉框架**不需要读**
```

`ground_truth.json`：

```json
{
  "width": 1440, "height": 1080,
  "fx": 2403.13, "fy": 2374.59, "cx": 693.21, "cy": 490.47,
  "fps": 30, "motion": "spin", "speed": 360.0,
  "frames": [
    {
      "frame": 0, "t": 0.0, "yaw_deg": 0.0,
      "plates": [
        {
          "name": "前装甲板",
          "corners_px": [[640.1,468.8],[640.1,512.1],[746.1,512.1],[746.1,468.8]],
          "center_cam": [0.0, 0.0, 2.41]
        }
      ]
    }
  ]
}
```

要点：

| 字段 | 含义 |
|---|---|
| `fx/fy/cx/cy` | **就是板上标定出来的那组内参**（换分辨率时已等比缩放） |
| `corners_px` | 该块装甲**灯条发光面**的四角，像素坐标，顺序 左上→左下→右下→右上 |
| `center_cam` | 板心在**相机系**的坐标（米，x 右、y 下、z 前） |
| `plates` | 一个车 4 块板，转到侧面/背面的也在里面 |

> 视觉框架**不需要**读 ground_truth.json。不读就不会作弊，
> 这也是为什么它单独放一个文件、和图像分开。

---

## 2. 视觉框架要还给仿真的东西

写一个 `<out>/dets.json`：

```json
{
  "plates_w": 0.118, "plates_h": 0.0916,
  "frames": [
    {
      "frame": 0,
      "detections": [
        {"corners": [[641,469],[641,512],[745,512],[745,469]], "confidence": 0.93},
        {"corners": [[301,240],[301,300],[318,300],[318,240]], "confidence": 0.81}
      ]
    }
  ]
}
```

字段说明：

| 字段 | 必须 | 含义 |
|---|---|---|
| `frame` | 是 | 对应 `frame_%06d.png` 的编号 |
| `corners` | 是 | 4 个像素坐标，顺序 **左上→左下→右下→右上**（和 PnP 物点顺序一致） |
| `confidence` | 否 | 0~1，缺省按 1.0；用来排序和过滤 |
| `plates_w` / `plates_h` | 否 | 灯条发光面的物理尺寸（米）。不填就用仿真真值里的，评分更宽松 |
| 空帧 | — | 该帧没有目标就写 `"detections": []`，或者干脆不写这一帧 |

**这就是全部需要交互的信息。** 视觉框架可以完全不知道仿真存在，
只要"读图 → 写这个 JSON"。

---

## 2.5 协议是怎么落地到 sim.py 的

`sim.py --cmd "你的命令"` 走的就是上面这套**文件协议**（不是管道、不是 socket）：

```powershell
python pc\simulation\sim.py --dist 2.0 ^
  --cmd "你的框架.exe --frames {frames} --out {out}\dets.json"
```

`{frames}`、`{out}` 会被替换成这次运行的帧目录和输出目录。仿真会：

1. 先把这一批帧渲完；
2. 跑你给的命令（工作目录 = 仓库根）；
3. 读 `<out>/dets.json`，按 `frame` 编号对回图像，再逐帧显示 + 打分。

< 之前 `--cmd` 只在文档里存在，`sim.py` 的分支直接把 dets 设成空、从来不读
dets.json，所以"接别的视觉框架"这条路是断的。现在通了，并且用
`pc\simulation\yolo_onnx.py` 实测过一轮：8 帧、6 个检测、匹配 5 个、
角点误差 5.5 px。

---

## 3. 怎么跑

仿真的三步：

```powershell
# ① 出图（只有运动模式和速度两个参数）
E:\blender\blender.exe --background --factory-startup ^
    --python pc\simulation\scene.py -- --motion spin --speed 360 --frames 120 --out pc\out\run

# ② 调你的视觉框架（一条命令，读 pc\out\run\frames，写 pc\out\run\dets.json）
python pc\simulation\bridge.py --dir pc\out\run --cmd "你的框架可执行文件 --frames pc\out\run\frames --out pc\out\run\dets.json"

# ③ 打分 + 屏幕上显示误差
python pc\simulation\grade.py --dir pc\out\run --window
```

`bridge.py` 只做一件事：跑你给的那条命令，然后检查 `dets.json` 格式对不对。
它自己**不做任何检测**。

---

## 4. 板上的视觉框架怎么接

板上跑的是 TensorRT，PC 上跑不了。三种接法：

1. **在板上跑**：把 `pc\out\run\frames` 拷到板子，在板上跑一个"读图片序列 → 写 dets.json"的程序，
   再把 `dets.json` 拷回来。`rm_infer --source` 已经能读序列，只差把每帧结果按上面的格式写出去
   （在 `main.cpp` 里加一段写 JSON 的代码，约 40 行）。
2. **套壳**：写一个小程序链接 `jetson/src` 里的 `trt_module.cpp` + `aimer.cpp`，
   读帧、写 dets.json。和 `sim_solve.cpp` 同一个套路。
3. **网络**：仿真把帧发到板上，板上回结果。最灵活，但要写协议。

推荐第 2 条：改一处、可复用、和板上代码同源。
