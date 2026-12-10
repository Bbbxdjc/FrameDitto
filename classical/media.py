from contextlib import contextmanager
from fractions import Fraction
import json
import math
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from scipy.signal import correlate, correlation_lags

from .audio import FPS, SAMPLE_RATE


def require_program(name):
    if shutil.which(name) is None:
        raise ValueError(f"{name} must be installed and on PATH.")
    return name


def ffmpeg():
    return [require_program("ffmpeg"), "-hide_banner", "-loglevel", "error", "-nostdin"]


def decode_audio(path, sample_rate=SAMPLE_RATE, limit_seconds=None):
    command = ffmpeg() + ["-i", str(path), "-map", "0:a:0", "-ac", "1", "-ar", str(sample_rate)]
    if limit_seconds is not None:
        command += ["-t", str(limit_seconds)]
    pcm = subprocess.check_output(command + ["-f", "f32le", "pipe:1"])
    samples = np.frombuffer(pcm, dtype="<f4")
    if not len(samples) or not np.isfinite(samples).all():
        raise ValueError(f"Audio is empty or contains invalid samples: {path}")
    return samples


def probe(path, require_audio=True):
    raw = subprocess.check_output([
        require_program("ffprobe"), "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)
    ])
    media = json.loads(raw)
    streams = media["streams"]
    video = next((item for item in streams if item["codec_type"] == "video"), None)
    audio = next((item for item in streams if item["codec_type"] == "audio"), None)
    if video is None or (require_audio and audio is None):
        raise ValueError(f"Expected a video track{' and an audio track' if require_audio else ''} in {path}.")
    v_start = float(video.get("start_time", 0))
    v_duration = float(video.get("duration", media.get("format", {}).get("duration", 0)))
    if v_duration <= 0:
        raise ValueError(f"Could not determine the video duration in {path}.")
    frame_rate = video.get("avg_frame_rate", "0/0")
    if frame_rate == "0/0":
        frame_rate = video["r_frame_rate"]
    timing = {
        "width": video["width"],
        "height": video["height"],
        "fps": float(Fraction(frame_rate)),
        "video_frames": int(video["nb_frames"]) if video.get("nb_frames", "N/A").isdigit() else None,
        "video_duration_ms": 1000 * v_duration,
        "video_start_ms": 1000 * v_start,
    }
    if audio is None:
        return timing
    a_start = float(audio.get("start_time", 0))
    a_duration = float(audio["duration"]) if "duration" in audio else None
    timing.update({
        "audio_duration_ms": 1000 * a_duration if a_duration is not None else None,
        "audio_start_ms": 1000 * a_start,
        "video_minus_audio_start_ms": 1000 * (v_start - a_start),
        "video_minus_audio_end_ms": (
            1000 * (v_start + v_duration - a_start - a_duration) if a_duration is not None else None
        ),
    })
    return timing


@contextmanager
def encoder(destination, audio, size):
    command = ffmpeg() + [
        "-y", "-f", "rawvideo", "-pixel_format", "rgb24",
        "-video_size", f"{size[0]}x{size[1]}", "-framerate", str(FPS), "-i", "pipe:0",
        "-i", str(audio), "-map", "0:v:0", "-map", "1:a:0",
        "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-c:v", "libx264", "-preset", "fast",
        "-pix_fmt", "yuv420p", "-c:a", "aac", "-ar", str(SAMPLE_RATE), "-ac", "1",
        "-movflags", "+faststart", str(destination),
    ]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as process:
        try:
            yield process.stdin
            process.stdin.close()
        except BaseException:
            process.kill()
            raise
        status = process.wait()
        if status:
            raise subprocess.CalledProcessError(status, command)


def estimate_lag(primary, reference, max_offset_ms):
    """Return how much later the same waveform occurs in the reference audio."""
    rate = 8000
    a, b = (decode_audio(path, rate, limit_seconds=45).astype(float) for path in (primary, reference))
    limit = round(max_offset_ms * rate / 1000)
    offsets = correlation_lags(len(b), len(a))
    dots = correlate(b, a, method="fft")
    keep = np.abs(offsets) <= limit
    offsets, dots = offsets[keep], dots[keep]
    a0, b0 = np.maximum(-offsets, 0), np.maximum(offsets, 0)
    count = np.minimum(len(a) - a0, len(b) - b0)
    keep = count >= max(rate // 4, 0.6 * min(len(a), len(b)))
    offsets, dots, a0, b0, count = (array[keep] for array in (offsets, dots, a0, b0, count))
    if not len(offsets):
        raise ValueError("Not enough overlapping audio to estimate an offset.")

    a_sum, a_energy = window_stats(a, a0, count)
    b_sum, b_energy = window_stats(b, b0, count)
    variance = (a_energy - a_sum ** 2 / count) * (b_energy - b_sum ** 2 / count)
    valid = variance > 1e-14
    scores = np.divide(
        dots - a_sum * b_sum / count, np.sqrt(np.maximum(variance, 0)),
        out=np.full(len(offsets), -1.0), where=valid
    )
    best = int(np.argmax(scores))
    others = np.abs(offsets - offsets[best]) >= round(0.03 * rate)
    runner_up = float(scores[others].max()) if others.any() else None
    if scores[best] < 0.75 or (runner_up is not None and scores[best] - runner_up < 0.03):
        raise ValueError("Audio match is weak or ambiguous. Use shared audio or specify --offset-ms.")
    if abs(offsets[best]) == limit:
        raise ValueError("Audio match is on the search boundary. Increase --max-offset-ms.")
    return {
        "audio_lag_ms": float(offsets[best]) * 1000 / rate,
        "correlation": min(1.0, float(scores[best])),
        "runner_up_correlation": runner_up,
        "audio_seconds_searched": min(len(a), len(b)) / rate,
    }


def window_stats(samples, start, length):
    total = np.concatenate(([0.0], np.cumsum(samples)))
    power = np.concatenate(([0.0], np.cumsum(samples ** 2)))
    stop = start + length
    return total[stop] - total[start], power[stop] - power[start]


def compare(primary, reference, output, offset_ms, auto_offset_ms=None):
    if output.resolve() in (primary.resolve(), reference.resolve()):
        raise ValueError("Comparison output must differ from both input videos.")
    a, b = probe(primary), probe(reference, require_audio=auto_offset_ms is not None)
    estimate = None
    if auto_offset_ms is not None:
        estimate = estimate_lag(primary, reference, auto_offset_ms)
        offset_ms = (
            estimate["audio_lag_ms"] + a["video_minus_audio_start_ms"] - b["video_minus_audio_start_ms"]
        )
    if not math.isfinite(offset_ms) or not -a["video_duration_ms"] < offset_ms < b["video_duration_ms"]:
        raise ValueError("The chosen offset leaves no overlap between the videos.")

    width, height = a["width"] // 2 * 2, a["height"] // 2 * 2
    panel = (
        f"fps={FPS},scale={width}:{height}:force_original_aspect_ratio=decrease,"
        f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2,setsar=1,format=yuv420p"
    )
    offset_seconds = offset_ms / 1000
    reference_shift = "setpts=PTS-STARTPTS"
    if offset_ms > 0:
        reference_shift += f",trim=start={offset_seconds:.6f},setpts=PTS-STARTPTS"
    elif offset_ms < 0:
        reference_shift += f",tpad=start_duration={-offset_seconds:.6f}:start_mode=clone"
    filters = (
        f"[0:v:0]setpts=PTS-STARTPTS,{panel}[c0];"
        f"[1:v:0]{reference_shift},{panel},tpad=stop=-1:stop_mode=clone[ref];"
        "[c0][ref]hstack=inputs=2:shortest=1[v]"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        temp = Path(tmp) / "compare.mp4"
        subprocess.run(ffmpeg() + [
            "-y", "-i", str(primary), "-i", str(reference), "-filter_complex", filters,
            "-map", "[v]", "-map", "0:a:0", "-c:v", "libx264", "-preset", "fast",
            "-c:a", "copy", "-movflags", "+faststart", str(temp),
        ], check=True)
        result = probe(temp)
        temp.replace(output)
    return {"offset_applied_ms": offset_ms, "audio_match": estimate, "comparison": result,
            "primary": a, "reference": b}
