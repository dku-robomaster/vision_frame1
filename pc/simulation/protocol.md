# 仿真 ↔ 外部视觉算法接口
内置检测（默认 `pc\models\best.onnx`/`best.pt`）负责出四角点。要用别的检测算法，给 `sim.py` 传 `--cmd "你的命令"`，走下面这套文件协议；它只替换检测器，仿真仍用框架自己的代码做尺寸过滤、PnP、EKF、弹道和打分。
## 仿真给你的
每次渲染一批帧，放到 `<out>\frames\`：
```
frame_000000.png   # 仿真出的图，分辨率由 --width/--height 决定
```
命令里的 `{frames}` 换成帧目录，`{out}` 换成输出目录。命令在仓库根目录执行。
## 你要写回的
写 `<out>\dets.json`：
```json
{
  "frames": [
    {
      "frame": 0,
      "detections": [
        {"corners": [[641,469],[641,512],[745,512],[745,469]], "confidence": 0.93, "class": "R5"}
      ]
    }
  ]
}
```
| 字段 | 必填 | 含义 |
| --- | --- | --- |
| `frame` | 是 | 对应 `frame_000000.png` 的帧号 |
| `corners` | 是 | 4 个像素坐标，顺序 左上→左下→右下→右上（和 PnP 物点顺序一致） |
| `confidence` | 否 | 0~1，默认 1.0 |
| `class` | 否 | 类别名，如 `R5`、`B3`；不影响几何解算，外部检测也不经过 `--our-color` 颜色过滤，只显示在框的标签上 |
某帧没目标就写 `"detections": []`，或者不写这一帧。缺 `corners`、角点数不是 4 的检测会被忽略。
## 示例
```powershell
python pc\simulation\sim.py --dist 2.0 ^
  --cmd "python my_detector.py --frames {frames} --out {out}"
```
`run_external()` 会在每批图片渲完后运行这条命令，再读 `<out>\dets.json` 按帧回放；不是逐帧实时调用。你的程序也可以跑在 Jetson 上，只要把帧目录传过去并拿回同样格式的 `dets.json`。
OWL-ViT 检测的现成实现：PC 侧 `pc\simulation\owl_sim_bridge.py` 经 SSH 调 Jetson `~/owlvit/owl_sim_detector.py`，按上面的协议写出 `dets.json`；跑法和参数见 [README.md](README.md) 的「用 OWL-ViT 检测跑仿真」一节。
