# pc\models —— PC 端模型与导出

这里放 PC 可以直接读取的模型产物和导出脚本，不放 Jetson 的 `.engine`。

| 文件 | 说明 |
| --- | --- |
| `best.pt` | 原始训练权重（22,889,031 字节，SHA-256 `01A36D8E…B0FCD8`）。YOLO26n-pose，4 关键点、14 类，类别含蓝/红方 B/R、1～5、O、S；模型实际不输出 S 类，当前 1v1 小装甲链路不依赖它。`04_infer.py`、`05_corner_check.py`、`06_pnp.py` 和仿真默认读这里。 |
| `best.onnx` | 由 `export_onnx.py` 从 `best.pt` 导出的中间格式，供 ONNX Runtime 在 PC 上推理/对拍，也是上板编 TensorRT engine 的上游输入。 |
| `export_onnx.py` | 把 `best.pt` 导出成 `best.onnx`（batch=1、imgsz=640、opset=12），打印张量名与形状，并用同一张图比较 PyTorch 与 ONNX 输出。默认在 `pc\data\XJTLU_2023_Detection_ALL\images` 取 4 张核对。需要 ultralytics、torch、onnx、onnxruntime；当前 `tts0` 缺 ultralytics。 |

```powershell
python pc\models\export_onnx.py
python pc\models\export_onnx.py --no-verify
```

`best_fp16.engine` 是 TensorRT 在 Jetson 上就地编译的结果，与 Orin 的芯片和 TensorRT 版本绑定，所以放在 `jetson\models\best_fp16.engine`，只作板端使用和版本留档；PC 的 `pc\out\bin` 不依赖它。重新编译并拉回用 `python pc\deploy\build_engine_jetson.py`，默认把 ONNX 传到板子、编好后把 engine 存到 `jetson\models\`。
