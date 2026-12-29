# pc\deploy —— 从 PC 上管理 Jetson
用于在电脑上对jetson控制

| 脚本 | 做什么 | 备注 |
| --- | --- | --- |
| `deploy_jetson.py` | 把 `jetson\` 整份上传到 `~/rm_vision/jetson`（含 `docs\`、`models\`、`tools\`，只跳过 `build\` 和缓存），在板上 cmake 编译，可选跑一次推理。 | `--no-run` 只编译，`--clean` 清远端 build，`--host`/`RM_JETSON_HOST`。 |
| `build_engine_jetson.py` | 把 `pc\models\best.onnx` 传到板子，用 trtexec 编成 FP16（或 `--fp32`）engine，测时延/吞吐，完成后把 `best_fp16.engine` 拉回 `jetson\models\`。 | 只用于旧 YOLO 对照引擎；当前默认的 OWL 引擎 `encoder_512_fp16.engine` 与文本 embedding `owl_text_armor.{bin,json}` 的板端生成/更换见 `jetson\README.md`（`tools/gen_owl_text_embed.py`）。需要板端 trtexec；本脚本不会给 PC 生成可运行引擎。 |
| `probe_jetson.py` | 只读探测板子系统、JetPack/L4T、CUDA、TensorRT、Python 包、磁盘、内存、功耗模式。 | 不改板端。 |
| `jetson_run.py` | 在板子上执行一条命令并返回 UTF-8 输出。 | `python pc\deploy\jetson_run.py "uname -a"`。 |
| `jetson_fetch.py` | PC 与板子间传文件：`get <板端> <本地>` / `put <本地> <板端>`。 | 参数见文件头注释。 |
| `install_mvs_jetson.py` | 传海康 MVS Linux aarch64 安装包/解压目录到板子并安装到 `/opt/MVS`，随后可重编相机层。 | `--check` 只看现状，`--pkg`/`--dir` 指定本地包。和板端 `/opt/MVS/include`、运行库路径配套。 |
| `setup_pinyin_jetson.py` | 在 Jetson 的 GNOME 里启用 ibus-libpinyin 中文输入法，做配置与校验。 | `--check` 只检查，不改。 |

连接凭据：脚本默认 `USER=robomaster`，主机地址可用 `--host` 或环境变量 `RM_JETSON_HOST` 覆盖；密码只从 `RM_JETSON_PASSWORD` 读取，不在仓库保存。

```powershell
$env:RM_JETSON_PASSWORD = '<板子密码>'
python pc\deploy\probe_jetson.py --host <板子IP>
python pc\deploy\deploy_jetson.py --host <板子IP> --no-run
python pc\deploy\build_engine_jetson.py --host <板子IP>
python pc\deploy\jetson_run.py "cd ~/rm_vision/jetson/build && ./rm_transport_test config/rm_config.yaml config/protocol.yaml"
```

板端编译入口仍是 `jetson\CMakeLists.txt`、`build.sh`、`run_camera.sh`，详细说明见 `jetson\README.md` 与 `jetson\docs\08-Jetson框架说明.md`。板子上的 `~/rm_vision/jetson` 和 PC 的 `jetson\` 保持同一套内容；`uart_probe.py` 在 `jetson\tools\`，会随部署一起上传到板子。
