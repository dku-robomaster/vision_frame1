# pc\monitor —— PC 上看画面、做验收、导出叠加视频

这三个程序都依赖 `pc\protocol\proto.py` 解码，运行在 PC；它们消费的是 Jetson 输出的 debug_image/debug_frame 等监看数据或保存下来的字节流，**不是**自瞄必须经过的链路。

| 文件 | 做什么 |
| --- | --- |
| `viewer.py` | 实时/回放监看：UDP 接 Jetson `--mode stream --pc-ip <PC IP>` 发来的叠加画面和数值，也可 `--file` 重放字节流或 `--serial` 读串口。空格暂停、S 存图、+/- 缩放，ESC/Q 退出；S 保存到 `pc\out\viewer\viewer_序号.png`。 |
| `functional_test.py` | 功能验收，不验绝对精度。通过 SSH 让板子以文件模式跑 `rm_pipeline`，拉回字节流，检查 A 帧完整性、B 数值合理、C 指令连续、D 时序、E cmd1/cmd3 一致性、F JPEG 可解与叠加像素；把 `ec.bin`、`dbg.bin` 和抽出的 `ft_XX.jpg` 放在 `pc\out\functional_test\`。需要 `RM_JETSON_PASSWORD`，用到 `paramiko` 和板端已有 test 视频。 |
| `make_overlay_video.py` | 把验收得到的 debug_image 流按真实时间戳合成 mp4，用于肉眼检查；默认从 `pc\out\functional_test\` 找最新 bin，输出 `pc\out\overlay.mp4`，也可 `--bin`/`--out` 指定。 |

```powershell
# 实时监看：板子先跑 --mode stream --pc-ip <PC IP>，再看下面
python pc\monitor\viewer.py --udp 5600

# 离线回放一帧流
python pc\monitor\viewer.py --file pc\out\debug.bin

# 功能验收与叠加视频（密码从环境变量读）
$env:RM_JETSON_PASSWORD = '<板子密码>'
python pc\monitor\functional_test.py --host <板子IP> --video 3_5m58-6m10.mp4 --seconds 12
python pc\monitor\make_overlay_video.py --dir pc\out\functional_test --out pc\out\overlay.mp4
```

`functional_test.py` 默认的视频名是板子 `~/rm_vision/test/` 下的文件；本机 `pc\data\上交视频` 已被清理时，本地不会自动补齐该测试片。默认的 `out` 输出目录会按需新建。
