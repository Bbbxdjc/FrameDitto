# FrameDitto 实时同步对照

在一个浏览器页面打开一次麦克风。左侧 C0 在浏览器根据音量驱动嘴部，右侧显示 GPU 服务器上的 Ditto / Frame80。两边使用同一张人像、同一条 16 kHz 单声道音频和同一个帧号。

`/integration/` 可以直接使用内置示例或你上传的人像，运行时无需 `web/presentation/`。课程幻灯片及其预设人像来自可选的 `/presentation/`。

## 在 GPU 服务器启动

在具备兼容 NVIDIA GPU 的 **Linux x86_64** 服务器上，从仓库根目录按 [安装说明](../../README.md#install-the-gpu-demo) 安装环境和官方 Ditto 权重，再启动服务。

```sh
cd ditto-talkinghead
source tmp/frameditto/runtime/activate.sh
.conda-env/bin/python realtime_web.py --profile ditto --host 127.0.0.1 --port 7860
```

`ditto` 和 `frame80` 使用官方权重。运行 `ditto_gru` 或 `frame80_gru` 时，需要对应的训练权重。融合 TensorRT 引擎用于 `frame80_gru`，通过 `--frame80-motion-engine` 指定。参数示例见 [Frame80 和 GRU 权重说明](../../README.md#frame80-and-gru-checkpoints)。

课堂电脑通过 SSH 转发连接，终端保持运行：

```sh
ssh -N -L 7860:127.0.0.1:7860 <user>@<gpu-server>
```

用 Chrome 或 Edge 打开 **http://localhost:7860/integration/**。上传正脸照片后，GPU 服务会自动检测左嘴角、右嘴角、上唇和下唇。检测完成后点「开启麦克风」，等画面显示「音频已开始采集」后开始说话。如需通过域名访问，请用 HTTPS，并把同一服务的 WebSocket 一起转发。Ditto 单路页面在 `/`，C0 单路页面在 `/classical/`。

## 同步方式

浏览器只请求一次麦克风。AudioWorklet 每 20 ms 产出 320 个单声道采样点。每块 PCM 同时计算 C0 嘴部开度、发送给服务器。服务端返回第 `n` 帧后，浏览器从缓存里取对应的 C0 开度，让两个画布在同一次动画回调中更新。短抖动由小播放缓冲消化，积压或跳帧时两边一起跳过。

同步模式会让较快的 C0 等 Ditto。页面的「落后采集」根据已送出的音频块数和当前帧号估算，含 40 ms 输入窗口，属于媒体时间轴读数。真实麦克风到屏幕延迟和发音口型准确度需要实机测量。演示页面为静音预览，便于课堂投屏时避免回授。带声录制仍可用独立 C0 页面。

## 界面和服务文件

| 位置（相对仓库根目录） | 职责 |
| --- | --- |
| `web/classical/index.html` | 独立 C0 演示，可直接打开 |
| `web/ditto/index.html` | Ditto 单路演示，由 GPU 服务提供 |
| `web/integration/index.html`、`style.css` | 双路布局、控制区、全屏 |
| `web/integration/app.js` | 载图、自动检测嘴部、麦克风会话、WebSocket 和成对绘制 |
| `web/integration/classical.js` | C0 分片仿射渲染，沿用独立网页的几何变形方法 |
| `web/integration/capture-worklet.js` | 单源 16 kHz PCM 分块 |
| `web/integration/timeline.js` | 按帧号配对、播放缓冲、积压丢弃及音量到开度映射 |
| `ditto-talkinghead/realtime_web.py` | 发送页面、上传人像、管理 GPU 会话和传输生成帧 |
| `ditto-talkinghead/stream_pipeline_online.py` | 原有在线模型推理 |

## 接口

| 接口 | 约定 |
| --- | --- |
| `GET /api/integration` | 返回 `protocol`、`ready`、`profile`、`sample_rate`、`fps`、`timing_profile`、`landmarks_url`、`upload_url`、`live_url_prefix` |
| `GET /api/integration/example` | 返回仓库内置 PNG 人像 |
| `POST /api/integration/landmarks` | multipart 的 `file` 字段。返回四组归一化坐标 `{"points": [[x, y], ...]}`，依次为左右嘴角及上下唇中心。 |
| `POST /api/integration/upload` | multipart 的 `file` 字段。支持 PNG/JPEG/WebP，最多 20 MB。返回 `{"id": "..."}` |
| `WS /live/{id}`，文本下行 | `{"type":"preparing","status":"…"}`，模型就绪后发 `{"type":"ready","status":"…"}`，出错时发 `{"error":"…"}` |
| `WS /live/{id}`，二进制上行 | 模型就绪后发送 Float32LE PCM，16 kHz 单声道；集成页每包 320 样本 |
| `WS /live/{id}`，二进制下行 | 4 字节大端无符号帧号，随后为 JPEG。帧号从 0 开始，源时间为帧号 / 25 秒 |
| `WS /live/{id}`，文本上行 | `stop` 结束会话 |

Frame80 + GRU 会话可在 WebSocket URL 加 `timing=1`。该模式用同一连接发送 `clock:<浏览器单调时钟（毫秒）>`，服务端以 JSON 回传收发时刻。定时 JPEG 帧在 4 字节帧号后增加六个大端 Float64，依次为对应输入帧首包到达、当前窗口收齐、HuBERT 特征就绪、渲染完成、JPEG 编码完成、服务端发包时刻，之后是 JPEG。

服务沿用单 GPU 会话。集成页把选择的人像和音频实时发送到此 GPU 服务。使用 SSH 转发时保留回环绑定。集成上传在正常处理的会话结束后删除，未开启会话的上载件或进程异常时留下的临时文件位于 `ditto-talkinghead/tmp/web-uploads/`。
