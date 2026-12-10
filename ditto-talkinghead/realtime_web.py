"""Minimal single-user microphone-to-avatar demo for Ditto's online SDK."""
import argparse
import asyncio
import io
import os
import queue
import struct
import time
import uuid
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from threading import Lock

import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from starlette.websockets import WebSocketState
from PIL import Image, ImageOps

from stream_pipeline_online import StreamSDK


ROOT = Path(__file__).resolve().parent
WEB_ROOT = ROOT.parent / "web"
PRESENTATION_ROOT = WEB_ROOT / "presentation"
SAMPLE_RATE = 16000
FPS = 25
FRAME_SAMPLES = SAMPLE_RATE // FPS
TIMED_PACKET_SAMPLES = FRAME_SAMPLES // 2
TIMED_FRAME_HEADER = struct.Struct("!I6d")
NAILONG_PORTRAIT = PRESENTATION_ROOT / "assets" / "heroes" / "nailong.webp"
# Normalized crop for the fixed, front-facing Nailong gallery asset.
NAILONG_CROP = tuple(pixel / 512 for pixel in (64, 28, 448, 412))
PROFILES = {
    "ditto": ((3, 5, 2), 70, 10, None),
    "ditto_gru": ((3, 5, 2), 70, 10, "ditto_overlap_gru_hdtf100"),
    "frame80": ((3, 2, 1), 78, 1, None),
    "frame80_gru": ((3, 2, 1), 78, 1, "frame80_full_sync_hdtf100"),
}


@dataclass(frozen=True)
class LiveModel:
    sdk: StreamSDK
    chunksize: tuple[int, int, int]
    overlap: int
    steps: int
    checkpoint: Path | None = None
    fixed_motion_reference: bool = False


UPLOADS = ROOT / "tmp" / "web-uploads"
UPLOADS.mkdir(parents=True, exist_ok=True)
app = FastAPI(title="Ditto realtime avatar")
app.state.profile = None
live_models: dict[str, LiveModel] = {}
active = False
# The registrar and its TensorRT buffers are shared by upload analysis and live setup.
avatar_lock = Lock()


@app.get("/")
async def home():
    return FileResponse(WEB_ROOT / "ditto" / "index.html")


@app.get("/api/integration")
async def integration_config():
    default = live_models.get(app.state.profile)
    return {
        "protocol": "frameditto-jpeg-v1",
        "sample_rate": SAMPLE_RATE,
        "fps": FPS,
        "profile": app.state.profile,
        "profiles": list(live_models),
        "fixed_motion_reference": default.fixed_motion_reference if default else False,
        "ready": default is not None,
        "timing_profile": "frame80_gru",
        "landmarks_url": "/api/integration/landmarks",
        "upload_url": "/api/integration/upload",
        "live_url_prefix": "/live/",
    }


@app.get("/api/integration/example")
async def integration_example():
    return FileResponse(ROOT / "example" / "image.png", media_type="image/png")


@app.post("/upload")
async def upload(file: UploadFile = File(...)):
    return await save_portrait(file)


@app.post("/api/integration/upload")
async def integration_upload(file: UploadFile = File(...)):
    return await save_portrait(file, temporary=True)


async def read_portrait(file):
    if file.content_type not in {"image/png", "image/jpeg", "image/webp"}:
        raise HTTPException(415, "Please upload a PNG, JPEG, or WebP portrait.")
    limit = 20 * 1024 * 1024
    data = await file.read(limit + 1)
    if len(data) > limit:
        raise HTTPException(413, "Image must be under 20 MB.")
    try:
        with Image.open(io.BytesIO(data)) as image:
            image = ImageOps.exif_transpose(image).convert("RGB")
            image.thumbnail((768, 768), Image.Resampling.LANCZOS)
            return image
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        raise HTTPException(400, "Invalid image.") from exc


async def save_portrait(file, temporary=False):
    with await read_portrait(file) as image:
        prefix = "integration-" if temporary else ""
        path = UPLOADS / f"{prefix}{uuid.uuid4().hex}.jpg"
        image.save(path, format="JPEG", quality=92)
    return {"id": path.name}


def detect_mouth(model, image):
    with avatar_lock:
        return model.sdk.avatar_registrar.source2info.mouth_points(image)


def prepare_avatar(sdk, *args, **kwargs):
    with avatar_lock:
        sdk.setup(*args, **kwargs)


@app.post("/api/integration/landmarks")
async def integration_landmarks(file: UploadFile = File(...)):
    model = live_models.get(app.state.profile)
    if model is None:
        raise HTTPException(503, "模型还未加载，请稍后再试。")
    with await read_portrait(file) as image:
        points = await asyncio.to_thread(detect_mouth, model, np.asarray(image))
    if points is None:
        raise HTTPException(422, "未检测到清晰的嘴部。请选择一张正脸、嘴部无遮挡的照片。")
    return {"points": points.tolist()}


def monotonic_ms():
    return time.perf_counter() * 1000


class LiveFrameTiming:
    """Keep input arrival and HuBERT stamps indexed by output frame."""

    def __init__(self, frames_per_chunk):
        self.frames_per_chunk = frames_per_chunk
        self.audio_packets = deque()
        self.by_frame = {}
        self.next_frame = 0

    def start_chunk(self, window_received):
        arrivals = [self.audio_packets.popleft() for _ in range(2 * self.frames_per_chunk)]
        first_index = self.next_frame
        self.next_frame += self.frames_per_chunk

        def features_ready():
            ready = monotonic_ms()
            for offset in range(self.frames_per_chunk):
                self.by_frame[first_index + offset] = (arrivals[2 * offset], window_received, ready)
            # A slow client can skip frames. Bound the history in that case.
            for index in range(first_index - 150 - self.frames_per_chunk, first_index - 150):
                self.by_frame.pop(index, None)

        return features_ready


class TeeWriter:
    def __init__(self, original, frames, record=False):
        self.original = original
        self.frames = frames
        self.record = record
        self.frame_index = 0

    def __call__(self, image, fmt="bgr"):
        rendered = monotonic_ms()
        if self.record:
            self.original(image, fmt=fmt)
        rgb = image if fmt == "rgb" else image[..., ::-1]
        out = io.BytesIO()
        Image.fromarray(rgb).save(out, format="JPEG", quality=78)
        packet = (self.frame_index, out.getvalue(), rendered, monotonic_ms())
        self.frame_index += 1
        try:
            self.frames.put_nowait(packet)
        except queue.Full:
            try:
                self.frames.get_nowait()
            except queue.Empty:
                pass
            try:
                self.frames.put_nowait(packet)
            except queue.Full:
                pass

    def close(self):
        self.original.close()


@app.websocket("/live/{image_id}")
async def live(websocket: WebSocket, image_id: str):
    global active
    await websocket.accept()
    is_nailong = image_id == "hero-nailong"
    image_path = NAILONG_PORTRAIT if is_nailong else UPLOADS / Path(image_id).name
    if not image_path.is_file():
        await websocket.send_json({"error": "Upload a portrait first."})
        await websocket.close()
        return
    profile = websocket.query_params.get("profile", websocket.app.state.profile)
    model = live_models.get(profile)
    if model is None:
        await websocket.send_json({"error": "The selected GPU model is not available."})
        await websocket.close()
        return
    if active:
        await websocket.send_json({"error": "The GPU demo is already in use."})
        await websocket.close()
        return
    active = True
    frames = queue.Queue(maxsize=3)
    timing = (
        LiveFrameTiming(model.chunksize[1])
        if websocket.query_params.get("timing") == "1" and profile == "frame80_gru"
        else None
    )
    stop_sender = asyncio.Event()
    local_sdk = None

    async def send_frames():
        while not stop_sender.is_set():
            try:
                frame = await asyncio.to_thread(frames.get, True, 0.5)
            except queue.Empty:
                continue
            index, jpeg, rendered, encoded = frame
            input_stamps = timing.by_frame.pop(index, None) if timing else None
            if input_stamps:
                header = TIMED_FRAME_HEADER.pack(index, *input_stamps, rendered, encoded, monotonic_ms())
            else:
                header = index.to_bytes(4, "big")
            await websocket.send_bytes(header + jpeg)

    sender = asyncio.create_task(send_frames())
    try:
        await websocket.send_json({"type": "preparing", "status": "Preparing avatar on GPU…"})
        local_sdk = model.sdk
        output_path = str(ROOT / "tmp" / f"live-{uuid.uuid4().hex}.mp4")
        chunksize = model.chunksize
        motion_reference_options = {}
        if is_nailong:
            motion_reference_options["preset_face_crop"] = NAILONG_CROP
        if model.fixed_motion_reference:
            motion_reference_options.update(fix_kp_cond=1, fix_kp_cond_dim=None)
        await asyncio.to_thread(
            prepare_avatar,
            local_sdk,
            str(image_path),
            output_path,
            online_mode=True,
            overlap_v2=model.overlap,
            sampling_timesteps=model.steps,
            motion_gru_checkpoint=model.checkpoint,
            **motion_reference_options,
        )
        # The live preview does not need an MP4; avoid synchronous x264 work
        # in the output path so generated frames can reach the browser sooner.
        local_sdk.writer = TeeWriter(local_sdk.writer, frames, record=False)
        await websocket.send_json({"type": "ready", "status": "Ready. Speak into your microphone."})

        # The configured HuBERT chunks are left context, new frames, right context.
        hop = chunksize[1] * FRAME_SAMPLES
        window = sum(chunksize) * FRAME_SAMPLES + 80
        audio_buffer = np.zeros((chunksize[0] * FRAME_SAMPLES,), dtype=np.float32)
        async def process(raw, received):
            nonlocal audio_buffer
            if not raw:
                return
            if len(raw) % 4 or len(raw) > SAMPLE_RATE * 4:
                raise ValueError("Expected up to 1 second of mono Float32LE PCM per packet.")
            samples = np.frombuffer(raw, dtype="<f4")
            if timing:
                if len(samples) != TIMED_PACKET_SAMPLES:
                    raise ValueError("Timed sessions require 20 ms PCM packets.")
                timing.audio_packets.append(received)
            if not np.isfinite(samples).all():
                raise ValueError("PCM samples must be finite.")
            audio_buffer = np.concatenate((audio_buffer, samples))
            while len(audio_buffer) >= window:
                chunk = audio_buffer[:window].copy()
                audio_buffer = audio_buffer[hop:]
                features_ready = timing.start_chunk(received) if timing else None
                await asyncio.to_thread(local_sdk.run_chunk, chunk, chunksize, features_ready=features_ready)
                if local_sdk.worker_exception is not None:
                    raise local_sdk.worker_exception

        while True:
            message = await websocket.receive()
            received = monotonic_ms()
            if message.get("type") == "websocket.disconnect":
                break
            if message.get("bytes") is not None:
                await process(message["bytes"], received)
            elif message.get("text") == "stop":
                break
            elif timing and (text := message.get("text", "")).startswith("clock:"):
                await websocket.send_json({
                    "type": "clock", "client": float(text.removeprefix("clock:")),
                    "received": received, "sent": monotonic_ms(),
                })
    except WebSocketDisconnect:
        pass
    except Exception as exc:
        try:
            await websocket.send_json({"error": f"{type(exc).__name__}: {exc}"})
        except Exception:
            pass
    finally:
        if local_sdk is not None:
            try:
                await asyncio.to_thread(local_sdk.close)
            except Exception as exc:
                print(f"Ditto stream close failed: {exc}", flush=True)
        stop_sender.set()
        sender.cancel()
        await asyncio.gather(sender, return_exceptions=True)
        active = False
        if image_path.name.startswith("integration-"):
            image_path.unlink(missing_ok=True)
        if websocket.client_state is WebSocketState.CONNECTED:
            try:
                await websocket.close()
            except (OSError, RuntimeError, WebSocketDisconnect):
                pass


if (PRESENTATION_ROOT / "index.html").is_file():
    app.mount("/presentation", StaticFiles(directory=PRESENTATION_ROOT, html=True), name="presentation")
app.mount("/integration", StaticFiles(directory=WEB_ROOT / "integration", html=True), name="integration")
app.mount("/classical", StaticFiles(directory=WEB_ROOT / "classical", html=True), name="classical")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--data-root", default="checkpoints/ditto_trt_Ampere_Plus")
    parser.add_argument("--cfg-pkl", default="checkpoints/ditto_cfg/v0.4_hubert_cfg_trt_online.pkl")
    parser.add_argument("--profile", choices=PROFILES, default="ditto_gru")
    parser.add_argument("--motion-gru-checkpoint", type=Path)
    parser.add_argument("--frame80-motion-engine", type=Path)
    parser.add_argument("--gpu-render", action="store_true")
    parser.add_argument("--fixed-motion-reference", action="store_true",
                        help="Use the initial DiT motion condition for every live inference window")
    parser.add_argument("--include-original-ditto", action="store_true",
                        help="Offer the original Ditto as a second model on the integration page")
    args = parser.parse_args()
    if args.gpu_render and args.frame80_motion_engine is None:
        parser.error("--gpu-render requires --frame80-motion-engine")
    chunksize, overlap, steps, model_dir = PROFILES[args.profile]
    checkpoint = None
    if args.frame80_motion_engine is not None:
        if args.profile != "frame80_gru" or args.motion_gru_checkpoint is not None:
            parser.error("--frame80-motion-engine requires frame80_gru and includes the GRU weights")
        if not args.frame80_motion_engine.is_file():
            parser.error(f"Combined engine does not exist: {args.frame80_motion_engine}")
    elif model_dir is not None:
        default = ROOT / "tmp" / "frameditto" / model_dir / "causal_motion_gru.pt"
        checkpoint = args.motion_gru_checkpoint or Path(os.environ.get("DITTO_MOTION_GRU_CHECKPOINT") or default)
        if not checkpoint.is_file():
            parser.error(f"Motion GRU checkpoint does not exist: {checkpoint}")
    elif args.motion_gru_checkpoint is not None:
        parser.error("--motion-gru-checkpoint requires a GRU profile")
    app.state.profile = args.profile
    sdk = StreamSDK(args.cfg_pkl, args.data_root, frame80_motion_engine=args.frame80_motion_engine,
                    gpu_render=args.gpu_render)
    live_models[args.profile] = LiveModel(sdk, chunksize, overlap, steps, checkpoint,
                                        args.fixed_motion_reference)
    if args.include_original_ditto and args.profile != "ditto":
        original_chunksize, original_overlap, original_steps, _ = PROFILES["ditto"]
        live_models["ditto"] = LiveModel(StreamSDK(args.cfg_pkl, args.data_root), original_chunksize,
                                        original_overlap, original_steps)
    if args.frame80_motion_engine is not None:
        print(f"Profile {args.profile} uses TensorRT motion engine {args.frame80_motion_engine}", flush=True)
    import uvicorn
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
