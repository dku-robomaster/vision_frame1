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
## 实时流模式（--live）
`sim.py --live --cmd "你的命令"` 不走上面的整批 `dets.json`：外部命令只启动一次（`cwd` 仍是仓库根，环境变量多一个 `RM_SIM_LIVE=1`，`RM_SIM_LIVE_FRAMES` 是总帧数，0 或不设表示一直跑），同时 Blender 用 `scene.py --live` 只启动一次持续渲染。`--batch` 在实时模式忽略，`--live` 只配合外部 `--cmd`（默认 `__ours__` 会报错退出）。
实时模式下仿真逐帧写 `<out>\frames\frame_%06d.png` 和 `<out>\gt\frame_%06d.json`（不写总的 `ground_truth.json`），外部命令自己等帧文件写完，然后把每帧结果原子写到 `<out>\dets_live\frame_%06d.json`：
```json
{"frame": 0, "detections": [
  {"corners": [[285.0,191.0],[285.0,232.0],[369.0,232.0],[369.0,192.0]], "confidence": 0.92, "class": "R6"}
], "det_ms": 31.2}
```
`corners`、`confidence`、`class` 含义和批处理相同；`det_ms` 可省，仿真不用它。仿真看到某帧的 `png + gt + dets_live` 同时存在就立刻按上面的老流程做尺寸过滤、PnP、EKF、弹道、叠加和显示，不等整批。`<out>\dets_live\` 里的旧文件在 sim 启动和桥接启动时都会清掉。按下 ESC/Q 或收到 Ctrl+C 时 sim 会杀掉外部命令的进程树（Windows 用 `taskkill /F /T`），有限帧跑完也会清理；外部命令应能自己退出，不留后台进程。
`pc\simulation\owl_sim_bridge.py --live`（或它读到 `RM_SIM_LIVE=1`）是现成实现：SSH 一次，把 `owl_sim_stream_server.py` 和 `owl_sim_detector.py` 覆盖上传到 Jetson `~/owlvit`，在常驻通道里运行流服务，轮询 `frame_%06d.png` 直到大小稳定且文件尾是 PNG 的 `IEND` 块，然后按下面的二进制协议逐帧收发，桥接单帧等回包默认超时 120 秒（`--reply-timeout`）。
Jetson 流服务（`owl_sim_stream_server.py`）的 stdin/stdout 只走二进制协议，TensorRT/torch 的日志都被赶到 stderr：请求 = 8 字节大端头 `uint32 frame_idx, uint32 png_len` + `png_len` 字节 PNG；响应 = 4 字节大端 `uint32 json_len` + UTF-8 JSON `{"frame": idx, "detections": [...], "det_ms": 12.3}`，单帧解码/检测出错时多一个 `"error"` 字段并继续处理下一帧。stdin EOF 时服务正常退出。用法、实测性能和启动延迟见 [README.md](README.md) 的「实时 OWL 检测（--live）」一节。
