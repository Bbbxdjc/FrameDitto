# FrameDitto C0 · 传统基线

C0 用音量控制参考照片的嘴部开合。它每 40 ms 计算一次音频 RMS，平滑开度，再用固定三角网格对嘴部做逐片仿射变形。嘴部以外保持原图。生成过程全部在 CPU 上运行，无模型权重或训练步骤。

## 课堂演示页面

用 Chrome 或 Edge 直接打开 [web/classical/index.html](../web/classical/index.html)。内置蒙娜丽莎示例可以直接开启麦克风。导入新图片后，依次点左嘴角、右嘴角、上唇中央和下唇中央，再打开麦克风。页面可全屏演示，也可把画面连同麦克风声音录制并下载。浏览器按支持情况导出 MP4 或 WebM。处理在浏览器本地完成。

如果浏览器拒绝从本地文件访问麦克风，可以从仓库根目录启动本地静态服务，再访问 `http://localhost:8000/web/classical/`：

```bash
python3 -m http.server 8000 --bind 127.0.0.1
```

使用整合版 Web 服务时，也可从 `/classical/` 打开本页。首次开启需要在浏览器中允许麦克风权限。课堂投屏时可以先在页面开启麦克风，再点「全屏演示」。

## 安装

在仓库根目录运行。建议 Python 3.11，依赖支持 Python 3.9–3.12。安装可执行的 `ffmpeg`（含 H.264 / AAC 编码器）和 `ffprobe`，并确保两者在 `PATH` 中。

```bash
python3 -m venv classical/.venv
source classical/.venv/bin/activate
python -m pip install -r classical/requirements.txt
ffmpeg -version
ffprobe -version
```

标注窗口和画面预览用 Tkinter。可运行 `python -m tkinter` 检查窗口支持。麦克风还需要 `python -m pip install -r classical/requirements-mic.txt`，并允许终端访问麦克风。

## 快速复现

```bash
python -m classical demo --out classical/outputs/demo

python -m classical render \
  --portrait classical/outputs/demo/portrait.png \
  --landmarks classical/outputs/demo/mouth.json \
  --audio classical/outputs/demo/bursts.wav \
  --out classical/outputs/c0.mp4 --stills classical/outputs/stills

python -m classical inspect classical/outputs/c0.mp4

python -m classical replay \
  --portrait classical/outputs/demo/portrait.png \
  --landmarks classical/outputs/demo/mouth.json \
  --audio classical/outputs/demo/bursts.wav \
  --log classical/outputs/replay.csv
```

样例由代码生成，声音是可复现的合成音量段。视频旁边会生成 `c0.frames.csv` 和 `c0.metrics.json`。CSV 包含媒体时间戳、能量、目标开度和实际开度。逐帧播放和对比用 MP4，流式测速用 `replay`。给 `replay` 加 `--preview` 可以看画面；流式回放和麦克风预览的窗口均静音。

## 换成自己的照片和录音

尽量用正脸、嘴唇清楚、自然闭嘴或微张的参考照，裁切可以与 Ditto 输入一致。照片裁切后再标点。同一张照片的标注可以复用。

```bash
python -m classical annotate --portrait face.png --out mouth.json
python -m classical render --portrait face.png --landmarks mouth.json \
  --audio speech.wav --out classical/outputs/c0-speech.mp4
python -m classical mic --portrait face.png --landmarks mouth.json \
  --log classical/outputs/mic.csv
```

依次点图像左、右嘴角，再在每条唇线点三个从左到右的点。四条唇线依次是上唇外缘、上唇内缘、下唇内缘、下唇外缘。按 Enter 保存，Backspace 撤销。也可以照样例的 `mouth.json` 手动填写。嘴部变形配置用 `--gate-dbfs`、`--full-dbfs`、`--attack-ms`、`--release-ms` 和 `--max-open`。正式对比前用开发片段校准一次并固定配置。

麦克风可用 `--duration 10` 截止，或用 Esc / Ctrl+C 停止；`--device` 接受设备索引。若设备只能按原生采样率打开，仍按约 40 ms 窗口计算能量。

## 同 Ditto / FrameDitto 对照

先用同一人像和同一段音频各生成一份视频。如果参考成片带原声，自动估计两条音轨之间的固定偏移：

```bash
python -m classical align \
  --c0 classical/outputs/c0-speech.mp4 --reference ditto.mp4 \
  --auto-offset --out classical/outputs/compare.mp4 \
  --report classical/outputs/alignment.json
```

左边是 C0，右边是参考画面，成片使用 C0 音轨。自动模式搜索最多 45 秒的共同原声，默认搜索 ±2 秒。报告给出波形匹配分数、两条视频的音画起点和实际应用的偏移。匹配太弱或有多个接近的偏移时，工具会提示手调。

也可以用 `--offset-ms 240` 代替 `--auto-offset`，意思是把右边开头的 240 ms 裁掉，让右边提前。负号会让右边延后。两者都省略时，按各自的首帧对齐。参考视频没有声音时依然可以手动对齐。

自动对齐测的是**两份成片的音源偏移**。画面对齐精度受帧间隔和源帧率限制；发音和嘴型是否同步需要用相同的外部评测流程（如 SyncNet）单独评分。对比画面补齐的首尾只用于演示，原始的各方法输出用于定量评测。

## 延迟口径

- **媒体时间**：导出视频第 n 帧的时间是 n × 40 ms，取紧接其后的 40 ms 音频。尾块不足 40 ms 只使用实际样本。音轨和画面以同一媒体起点封装，尾部长短可差一帧。
- **流式延迟**：实时要先等待音频块到达。回放 CSV 同时记录音频时间、释放时刻和帧内存就绪时刻，报告首帧延迟、P50/P90、有效 FPS、掉帧以及调度晚点。这个计时终点在屏幕显示和编码之前。
- **公平比较**：同一条语音、参考帧和裁切，同一帧率和评测区间。各方法在同一台机器上以同样的音频输入节奏测，先约定都以帧内存就绪为终点。头部在 C0 中固定，报告时注明。

回归验证：

```bash
python -m unittest classical.test_smoke
```
