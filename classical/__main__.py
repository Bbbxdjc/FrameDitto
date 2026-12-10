import argparse
import csv
from dataclasses import asdict
import json
import math
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

import numpy as np

from .audio import BLOCK_SAMPLES, FPS, SAMPLE_RATE, EnergyConfig, MouthEnvelope, audio_blocks
from .demo import make_demo
from .media import compare, decode_audio, encoder, probe
from .portrait import Portrait, load_image
from .preview import Preview, annotate


BLOCK_SECONDS = 1 / FPS


def print_json(value):
    print(json.dumps(value, indent=2, allow_nan=False))


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def percentiles(values):
    if not values:
        return {"p50": None, "p90": None}
    p50, p90 = np.percentile(values, [50, 90])
    return {"p50": float(p50), "p90": float(p90)}


def summaries(rows, elapsed):
    delivered = [row for row in rows if row["status"] == "delivered"]
    dropped = len(rows) - len(delivered)
    return {
        "frames_delivered": len(delivered),
        "frames_dropped": dropped,
        "dropped_fraction": dropped / len(rows) if rows else None,
        "effective_fps": len(delivered) / elapsed if elapsed > 0 else None,
        "first_frame_latency_ms": delivered[0]["frame_ready_ms"] if delivered else None,
        "input_to_frame_ready_ms": percentiles([
            row["frame_ready_ms"] - row["pts_ms"] for row in delivered
        ]),
        "delivery_to_frame_ready_ms": percentiles([
            row["frame_ready_ms"] - row["input_delivered_ms"] for row in delivered
        ]),
    }


def row_for(index, count, energy, pts_ms, input_ms=None, ready_ms=None, status="delivered"):
    dbfs, target, opening = energy
    return {
        "frame": index, "samples": count, "dbfs": dbfs, "target_open": target, "opening": opening,
        "pts_ms": pts_ms, "input_delivered_ms": input_ms, "frame_ready_ms": ready_ms, "status": status,
    }


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = row_for(0, 0, (0, 0, 0), 0).keys()
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def validate_outputs(paths, sources):
    outputs = [path.resolve() for path in paths]
    if len(outputs) != len(set(outputs)) or set(outputs) & {path.resolve() for path in sources}:
        raise ValueError("Output paths must be distinct and cannot overwrite inputs.")


def open_engine(args):
    portrait = Portrait(
        load_image(args.portrait),
        json.loads(args.landmarks.read_text(encoding="utf-8")),
        args.max_open,
    )
    config = EnergyConfig(args.gate_dbfs, args.full_dbfs, args.attack_ms, args.release_ms)
    return portrait, MouthEnvelope(config)


def render(args):
    out = args.out
    log, report = out.with_suffix(".frames.csv"), out.with_suffix(".metrics.json")
    stills = [args.stills / f"mouth-{label}.png" for label in ("closed", "half", "open")] if args.stills else []
    validate_outputs([out, log, report, *stills], [args.portrait, args.landmarks, args.audio])
    portrait, envelope = open_engine(args)
    samples = decode_audio(args.audio)
    out.parent.mkdir(parents=True, exist_ok=True)
    rows, render_ms = [], []
    with TemporaryDirectory(dir=out.parent) as folder:
        temp = Path(folder)
        started = time.perf_counter()
        with encoder(temp / "video.mp4", args.audio, portrait.image.size) as video:
            for index, (pos, samples_block) in enumerate(audio_blocks(samples)):
                tick = time.perf_counter()
                energy = envelope.update(samples_block)
                frame = portrait.render(energy[2])
                render_ms.append((time.perf_counter() - tick) * 1000)
                video.write(frame.tobytes())
                rows.append(row_for(index, len(samples_block), energy, 1000 * pos / SAMPLE_RATE))
        elapsed = time.perf_counter() - started
        metadata = probe(temp / "video.mp4")
        if metadata["video_frames"] != len(rows) or not math.isclose(metadata["fps"], FPS):
            raise ValueError("Encoded frame count or FPS differs from the C0 timeline.")
        if (abs(metadata["video_minus_audio_start_ms"]) > 1 or
                abs(metadata["video_minus_audio_end_ms"]) > 1000 * BLOCK_SECONDS + 1):
            raise ValueError("Encoded streams do not line up within the expected frame time.")
        result = {
            "mode": "offline", "media": metadata, "source_audio_samples": len(samples),
            "fps_target": FPS, "audio_config": asdict(envelope.config), "max_open": args.max_open,
            "render_frame_ms": percentiles(render_ms), "offline_fps_including_encoding": len(rows) / elapsed,
        }
        write_rows(temp / "frames.csv", rows)
        write_json(temp / "metrics.json", result)
        (temp / "video.mp4").replace(out)
        (temp / "frames.csv").replace(log)
        (temp / "metrics.json").replace(report)
    if stills:
        args.stills.mkdir(parents=True, exist_ok=True)
        for path, opening in zip(stills, (0.0, 0.5, 1.0)):
            portrait.render(opening).save(path)
    print_json(result)


def replay(args):
    report = args.log.with_suffix(".metrics.json")
    validate_outputs([args.log, report], [args.portrait, args.landmarks, args.audio])
    portrait, envelope = open_engine(args)
    samples = decode_audio(args.audio)
    window = Preview(portrait.image) if args.preview else None
    rows = []
    elapsed = 0.0
    origin = time.perf_counter()
    try:
        for index, (pos, samples_block) in enumerate(audio_blocks(samples)):
            block_start = pos / SAMPLE_RATE
            deadline = origin + block_start + len(samples_block) / SAMPLE_RATE
            wait = deadline - time.perf_counter()
            if wait > 0:
                time.sleep(wait)
            delivered = time.perf_counter()
            energy = envelope.update(samples_block)
            pts_ms, input_ms = 1000 * block_start, 1000 * (delivered - origin)
            if delivered - deadline >= BLOCK_SECONDS and pos + BLOCK_SAMPLES < len(samples):
                rows.append(row_for(index, len(samples_block), energy, pts_ms, input_ms, status="dropped"))
                continue
            frame = portrait.render(energy[2])
            elapsed = time.perf_counter() - origin
            rows.append(row_for(index, len(samples_block), energy, pts_ms, input_ms, elapsed * 1000))
            if window:
                window.show(frame)
                if window.closed:
                    break
    except KeyboardInterrupt:
        pass
    finally:
        if window:
            window.close()
    result = {
        "mode": "paced_replay", "clock": "monotonic", "fps_target": FPS,
        "activation_point": "frame pixels ready in memory before display or encoding",
        "elapsed_s": elapsed, **summaries(rows, elapsed),
        "replay_scheduler_lateness_ms": percentiles([
            row["input_delivered_ms"] - row["pts_ms"] - 1000 * row["samples"] / SAMPLE_RATE
            for row in rows
        ]),
        "audio_config": asdict(envelope.config), "max_open": args.max_open,
    }
    write_rows(args.log, rows)
    write_json(report, result)
    print_json(result)


def mic(args):
    try:
        import sounddevice as sd
    except ImportError as error:
        raise ValueError("Install classical/requirements-mic.txt to use a microphone.") from error

    from .mic import capture
    report = args.log.with_suffix(".metrics.json")
    validate_outputs([args.log, report], [args.portrait, args.landmarks])
    portrait, envelope = open_engine(args)
    window = Preview(portrait.image) if args.preview else None
    try:
        rows, info = capture(sd, args.device, args.duration, portrait, envelope, window, row_for)
    except sd.PortAudioError as error:
        raise ValueError(f"Microphone unavailable: {error}. Try replay with a recording.") from error
    finally:
        if window:
            window.close()
    summary = summaries(rows, info["elapsed_s"])
    if summary["first_frame_latency_ms"] is not None:
        summary["first_frame_latency_ms"] -= rows[0]["pts_ms"]
    result = {
        "mode": "mic", "clock": "PortAudio stream time", **info, **summary,
        "audio_config": asdict(envelope.config), "max_open": args.max_open,
    }
    write_rows(args.log, rows)
    write_json(report, result)
    print_json(result)


def alignment(args):
    targets = [args.out, args.report] if args.report else [args.out]
    validate_outputs(targets, [args.c0, args.reference])
    if not 1 <= args.max_offset_ms <= 5000:
        raise ValueError("--max-offset-ms must be between 1 and 5000.")
    result = compare(
        args.c0, args.reference, args.out, args.offset_ms or 0,
        args.max_offset_ms if args.auto_offset else None,
    )
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        write_json(args.report, result)
    print_json(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__ or "FrameDitto C0 classical baseline")
    commands = parser.add_subparsers(dest="command", required=True)
    demo = commands.add_parser("demo", help="generate a repeatable synthetic portrait and audio fixture")
    demo.add_argument("--out", type=Path, required=True)
    mark = commands.add_parser("annotate", help="click the lip landmarks on a portrait")
    mark.add_argument("--portrait", type=Path, required=True)
    mark.add_argument("--out", type=Path, required=True)
    mark.add_argument("--max-open", type=float, default=0.15)

    for name in ("render", "replay", "mic"):
        command = commands.add_parser(name)
        command.add_argument("--portrait", type=Path, required=True)
        command.add_argument("--landmarks", type=Path, required=True)
        command.add_argument("--gate-dbfs", type=float, default=-45)
        command.add_argument("--full-dbfs", type=float, default=-20)
        command.add_argument("--attack-ms", type=float, default=25)
        command.add_argument("--release-ms", type=float, default=100)
        command.add_argument("--max-open", type=float, default=0.15)
        if name != "mic":
            command.add_argument("--audio", type=Path, required=True)
        if name == "render":
            command.add_argument("--out", type=Path, required=True)
            command.add_argument("--stills", type=Path)
        else:
            command.add_argument("--log", type=Path, required=True)
            command.add_argument("--preview", action=argparse.BooleanOptionalAction, default=name == "mic")
        if name == "mic":
            command.add_argument("--device", type=int)
            command.add_argument("--duration", type=float)

    align = commands.add_parser("align", help="create a side-by-side comparison with a reference video")
    align.add_argument("--c0", type=Path, required=True)
    align.add_argument("--reference", type=Path, required=True)
    align.add_argument("--out", type=Path, required=True)
    align.add_argument("--report", type=Path)
    offsets = align.add_mutually_exclusive_group()
    offsets.add_argument("--auto-offset", action="store_true")
    offsets.add_argument("--offset-ms", type=float)
    align.add_argument("--max-offset-ms", type=float, default=2000)
    inspect = commands.add_parser("inspect", help="check video/audio stream timing")
    inspect.add_argument("video", type=Path)

    args = parser.parse_args()
    try:
        if args.command in ("render", "align") and args.out.suffix.lower() != ".mp4":
            raise ValueError("The output filename must end with .mp4.")
        if args.command == "demo":
            make_demo(args.out)
        elif args.command == "annotate":
            validate_outputs([args.out], [args.portrait])
            annotate(load_image(args.portrait), args.out, args.max_open)
        elif args.command == "inspect":
            print_json(probe(args.video))
        else:
            actions = {"render": render, "replay": replay, "mic": mic, "align": alignment}
            actions[args.command](args)
    except (ValueError, KeyError, OSError, subprocess.CalledProcessError) as error:
        print(f"C0: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
