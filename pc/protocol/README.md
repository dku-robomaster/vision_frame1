# pc\protocol —— PC 端协议工具与跨端自检

协议字段的**唯一定义**是 `jetson\config\protocol.yaml`，Jetson C++ 编码器、PC 工具和接口文档都读它。这里放 PC 侧读取、检查、生成和验证协议的全部脚本；修改 YAML 后不需要改 Python 里的字段表。

| 文件 | 做什么 |
| --- | --- |
| `proto.py` | PC 端协议库：CRC16-CCITT-FALSE、schema、载荷编解码、组帧/拆帧、重同步、业务消息。`python pc\protocol\proto.py --selftest` 做格式自检。 |
| `protocol_dump.py` | 把 `--file` 字节流、`--serial` 串口里的视觉帧解成可读文本，`--save-img` 可存 debug_image；用于复盘 `rm_debug.bin`、`rm_ec_rx.bin` 等。 |
| `gen_protocol_doc.py` | 从 YAML 导出独立的 Markdown 字段表，打印到屏幕或 `--out` 写到指定文件（常用 `pc\out\protocol.md`）；`--check` 只做协议文件自洽检查。它不改写接口文档。 |
| `gen_c_header.py` | 从 YAML 生成 C 板侧 `dvc_manifold_proto.h`，`--check` 检查同步、`--print` 不落盘、`--out` 指定路径。默认目标是外部 C 板工程 `E:\robomaster\C\Infantry_v2\USER_Files\2_Device\Manifold\`；该工程不在本仓库，未安装时检查会报目标不存在，不代表 YAML 有错。 |
| `bridge_selftest\` | PC 侧 Python 协议库与 C 板实际桥接代码的跨端一致性自检（CAN1 7 字节分片：0x310/0x311，独立的 C++ 实现 + 生成的协议头），需要 g++；`python pc\protocol\bridge_selftest\run.py --cboard <C板工程路径>`。编译产物在 `bridge_selftest\build\`，已被 Git 忽略，可重建。 |

接口文档从 [docs/07-接口文档.md](docs/07-接口文档.md) 进入，分册清单和链接都在里面。

常用命令：

```powershell
python pc\protocol\proto.py --selftest
python pc\protocol\gen_protocol_doc.py --check
python pc\protocol\gen_protocol_doc.py --out pc\out\protocol.md
python pc\protocol\protocol_dump.py --file pc\out\debug.bin --limit 20
python pc\protocol\gen_c_header.py --print
python pc\protocol\bridge_selftest\run.py --cboard E:\robomaster\C\Infantry_v2
```

`gen_c_header.py --print` 可先看将生成的完整内容，不碰外部工程。PC 看 Jetson 发来的监看画面在 `pc\monitor\`；板端串口只读探测脚本 `uart_probe.py` 在 `jetson\tools\`。
