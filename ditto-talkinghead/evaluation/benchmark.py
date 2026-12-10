"""Replay HDTF audio through Ditto's online SDK and record timing and motion."""
import argparse
from dataclasses import dataclass
import json
from itertools import chain
import os
from pathlib import Path
import subprocess
import time

import cv2
from imageio_ffmpeg import get_ffmpeg_exe
import numpy as np
from scipy.io import wavfile

FPS = 25
SAMPLE_RATE = 16_000
SAMPLES_PER_FRAME = SAMPLE_RATE // FPS
FFMPEG = os.environ.get("FFMPEG") or get_ffmpeg_exe()


@dataclass(frozen=True)
class Profile:
    chunks: tuple[int, int, int]
    overlap: int
    steps: int


PROFILES = {
    "ditto": Profile((3, 5, 2), 70, 10),
    "ditto_gru": Profile((3, 5, 2), 70, 10),
    "frame80": Profile((3, 2, 1), 78, 1),
    "frame80_gru": Profile((3, 2, 1), 78, 1),
    "frame80_fused_gru": Profile((3, 2, 1), 78, 1),
}
GRU_PROFILES = {"ditto_gru", "frame80_gru", "frame80_fused_gru"}


class FrameCapture:
    def __init__(self, original, frame_count, keep_images):
        self.original = original
        self.frame_count = frame_count
        self.keep_images = keep_images
        self.images = []
        self.times = []

    def __call__(self, image, fmt="bgr"):
        if len(self.times) == self.frame_count:
            return
        self.times.append(time.perf_counter())
        if self.keep_images:
            self.images.append(image if fmt == "rgb" else image[..., ::-1])

    def close(self):
        self.original.close()


class PoseCapture:
    def __init__(self, stitch, frame_count):
        self.stitch = stitch
        self.frame_count = frame_count
        self.angles = []

    @property
    def d0(self):
        return self.stitch.d0

    @d0.setter
    def d0(self, value):
        self.stitch.d0 = value

    def __call__(self, source, motion, **controls):
        from core.atomic_components.motion_stitch import bin66_to_degree

        if len(self.angles) < self.frame_count:
            self.angles.append([float(bin66_to_degree(motion[axis]).item())
                                for axis in ("pitch", "yaw", "roll")])
        return self.stitch(source, motion, **controls)


def read_clip(path, source_path):
    video = cv2.VideoCapture(str(path))
    try:
        fps = video.get(cv2.CAP_PROP_FPS)
        frame_count = round(video.get(cv2.CAP_PROP_FRAME_COUNT))
        ok, image = video.read()
    finally:
        video.release()
    if not ok or abs(fps - FPS) > 0.01 or frame_count < 16:
        raise ValueError(f"Expected a readable 25 fps clip with at least 16 frames: {path}")
    if not cv2.imwrite(str(source_path), image):
        raise OSError(f"Could not write reference image {source_path}")
    raw = subprocess.run(
        [FFMPEG, "-v", "error", "-i", str(path), "-map", "0:a:0", "-ac", "1", "-ar",
         str(SAMPLE_RATE), "-f", "f32le", "-"],
        check=True, stdout=subprocess.PIPE,
    ).stdout
    audio = np.frombuffer(raw, dtype="<f4")
    samples = frame_count * SAMPLES_PER_FRAME
    if len(audio) < samples - SAMPLES_PER_FRAME:
        raise ValueError(f"Audio is shorter than the video by more than one frame: {path}")
    return np.pad(audio[:samples], (0, max(0, samples - len(audio)))), frame_count


def replay(sdk, profile, source_path, output_path, audio, frame_count, paced,
           motion_gru_checkpoint=None, motion_gru_fusion=False):
    np.random.seed(302)
    setup_start = time.perf_counter()
    options = {}
    if motion_gru_checkpoint is not None:
        options["motion_gru_checkpoint"] = motion_gru_checkpoint
    if motion_gru_fusion:
        options["motion_gru_fusion"] = True
    sdk.setup(str(source_path), str(output_path), online_mode=True,
              overlap_v2=profile.overlap, sampling_timesteps=profile.steps, max_size=512,
              **options)
    setup_seconds = time.perf_counter() - setup_start
    capture = FrameCapture(sdk.writer, frame_count, keep_images=not paced)
    sdk.writer = capture
    stitch = sdk.motion_stitch
    pose = PoseCapture(stitch, frame_count)
    if not paced:
        sdk.motion_stitch = pose

    left, new, right = profile.chunks
    hop_samples = new * SAMPLES_PER_FRAME
    window = sum(profile.chunks) * SAMPLES_PER_FRAME + 80
    motion_hop = sdk.audio2motion.valid_clip_len
    # Give the last real frames the same next-window fusion as interior frames.
    # At end of stream the future portion is silence, and only real frames
    # contribute to timing, pose statistics, and the encoded video.
    required_frames = (frame_count + motion_hop - 1) // motion_hop * motion_hop
    if (motion_gru_checkpoint is None and getattr(sdk, "frame80_motion", None) is None) or motion_gru_fusion:
        required_frames += motion_hop
    chunk_count = (required_frames + new - 1) // new
    audio_padded = np.pad(audio, (left * SAMPLES_PER_FRAME,
                                  max(0, (chunk_count - 1) * hop_samples + window
                                      - left * SAMPLES_PER_FRAME - len(audio))))
    started = time.perf_counter()
    try:
        for index in range(chunk_count):
            offset = index * hop_samples
            if paced:
                available = min(len(audio), (index + 1) * hop_samples + right * SAMPLES_PER_FRAME + 80)
                wait = started + available / SAMPLE_RATE - time.perf_counter()
                if wait > 0:
                    time.sleep(wait)
            sdk.run_chunk(audio_padded[offset:offset + window], profile.chunks)
            if sdk.worker_exception is not None:
                raise sdk.worker_exception
    finally:
        try:
            sdk.close()
        finally:
            sdk.motion_stitch = stitch
    if len(capture.times) != frame_count:
        raise RuntimeError(f"Expected {frame_count} real output frames, got {len(capture.times)}")
    return np.asarray(capture.times) - started, setup_seconds, capture.images, np.asarray(pose.angles)


def write_video(images, audio, destination):
    images = iter(images)
    first = next(images)
    height, width = first.shape[:2]
    audio_path = destination.with_suffix(".wav")
    temporary = destination.with_name("pending.mp4")
    pcm = (np.clip(audio, -1, 1) * 32767).astype(np.int16)
    wavfile.write(audio_path, SAMPLE_RATE, pcm)
    command = [FFMPEG, "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo",
               "-pixel_format", "rgb24", "-video_size", f"{width}x{height}", "-framerate", str(FPS),
               "-i", "-", "-i", str(audio_path), "-map", "0:v:0", "-map", "1:a:0",
               "-c:v", "libx264", "-threads", "2", "-pix_fmt", "yuv420p", "-vf",
               "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-c:a", "aac", str(temporary)]
    try:
        with subprocess.Popen(command, stdin=subprocess.PIPE) as process:
            for image in chain((first,), images):
                process.stdin.write(image.tobytes())
            process.stdin.close()
            if process.wait():
                raise RuntimeError(f"FFmpeg returned {process.returncode}")
        temporary.replace(destination)
    finally:
        audio_path.unlink(missing_ok=True)
        temporary.unlink(missing_ok=True)


def benchmark_clip(sdk, profile, reference, directory, paced, motion_gru_checkpoint=None,
                   motion_gru_fusion=False):
    directory.mkdir(parents=True, exist_ok=True)
    source_path = directory / "source.png"
    output = directory / "video.mp4"
    audio, frame_count = read_clip(reference, source_path)
    times, setup_seconds, images, angles = replay(
        sdk, profile, source_path, output, audio, frame_count, paced=False,
        motion_gru_checkpoint=motion_gru_checkpoint, motion_gru_fusion=motion_gru_fusion)
    write_video(images, audio, output)
    np.save(directory / "pose_deg.npy", angles)
    metrics = {
        "frames": frame_count, "duration_s": frame_count / FPS, "setup_s": setup_seconds,
        "sdk_unpaced_rtf": float(times[-1] / (frame_count / FPS)),
        "pose_acceleration_rms_deg_s2": float(np.sqrt(np.mean((np.diff(angles, n=2, axis=0) * FPS**2)**2))),
        "pose_velocity_rms_deg_s": float(np.sqrt(np.mean((np.diff(angles, axis=0) * FPS)**2))),
    }
    if paced:
        times, _, _, _ = replay(sdk, profile, source_path, output, audio, frame_count, paced=True,
                                motion_gru_checkpoint=motion_gru_checkpoint, motion_gru_fusion=motion_gru_fusion)
        frame_delay = 1000 * (times - np.arange(1, frame_count + 1) / FPS)
        metrics.update(sdk_ffd_ms=float(times[0] * 1000),
                       sdk_frame_delay_p50_ms=float(np.percentile(frame_delay, 50)),
                       sdk_frame_delay_p90_ms=float(np.percentile(frame_delay, 90)))
    pending = directory / "timing.pending"
    pending.write_text(json.dumps(metrics, indent=2) + "\n")
    pending.replace(directory / "timing.json")
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("tmp/frameditto/hdtf/manifest.json"))
    parser.add_argument("--output", type=Path, default=Path("tmp/frameditto/results"))
    parser.add_argument("--data-root", default="checkpoints/ditto_trt_Ampere_Plus")
    parser.add_argument("--cfg-pkl", default="checkpoints/ditto_cfg/v0.4_hubert_cfg_trt_online.pkl")
    parser.add_argument("--profiles", choices=PROFILES, nargs="+", default=["ditto"])
    parser.add_argument("--motion-gru-checkpoint", type=Path)
    parser.add_argument("--frame80-motion-engine", type=Path)
    parser.add_argument("--gpu-render", action="store_true")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--paced-count", type=int, default=10, help="number of clips per profile to replay in real time")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if (args.limit is not None and args.limit < 1) or args.paced_count < 0:
        parser.error("limit must be positive and paced-count must be nonnegative")
    if args.gpu_render and args.frame80_motion_engine is None:
        parser.error("--gpu-render requires --frame80-motion-engine")
    if args.frame80_motion_engine is not None:
        if args.profiles != ["frame80_gru"] or args.motion_gru_checkpoint is not None:
            parser.error("The combined engine is only for frame80_gru and includes the GRU weights")
        if not args.frame80_motion_engine.is_file():
            parser.error("The combined motion engine must exist")
    elif GRU_PROFILES.intersection(args.profiles) and (
        args.motion_gru_checkpoint is None or not args.motion_gru_checkpoint.is_file()
    ):
        parser.error("GRU profiles require an existing --motion-gru-checkpoint")

    from stream_pipeline_online import StreamSDK

    cv2.setNumThreads(2)
    clips = json.loads(args.manifest.read_text())["clips"][:args.limit]
    sdk = StreamSDK(args.cfg_pkl, args.data_root, frame80_motion_engine=args.frame80_motion_engine,
                    gpu_render=args.gpu_render)
    for index, clip in enumerate(clips):
        for name in args.profiles:
            directory = args.output / name / clip["id"]
            timing_path = directory / "timing.json"
            paced = index < args.paced_count
            if not args.overwrite and timing_path.is_file() and (directory / "video.mp4").is_file():
                previous = json.loads(timing_path.read_text())
                if not paced or "sdk_ffd_ms" in previous:
                    continue
            checkpoint = args.motion_gru_checkpoint if name in GRU_PROFILES else None
            metrics = benchmark_clip(sdk, PROFILES[name], args.manifest.parent / clip["video"],
                                     directory, paced, motion_gru_checkpoint=checkpoint,
                                     motion_gru_fusion=name == "frame80_fused_gru")
            print(f"{name} {index + 1}/{len(clips)} {clip['id']} {json.dumps(metrics)}", flush=True)


if __name__ == "__main__":
    main()
