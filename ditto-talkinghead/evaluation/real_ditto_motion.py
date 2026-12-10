"""Extract official-style 265-dimensional motion targets from real HDTF video."""
import argparse
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np
import torch

from core.atomic_components.avatar_registrar import AvatarRegistrar
from core.atomic_components.cfg import parse_cfg
from core.utils.crop import parse_bbox_from_landmark
from evaluation.benchmark import FFMPEG


def read_segment(item):
    capture = cv2.VideoCapture(item["path"])
    try:
        width = round(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = round(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    finally:
        capture.release()
    scale = min(1.0, 512 / max(width, height))
    width, height = (max(2, 2 * round(length * scale / 2)) for length in (width, height))
    command = [
        FFMPEG, "-v", "error", "-ss", str(item["start"]), "-i", item["path"],
        "-an", "-vf", f"fps=25,scale={width}:{height}", "-frames:v", str(item["frames"]),
        "-threads", "1", "-pix_fmt", "rgb24", "-f", "rawvideo", "-",
    ]
    frames = np.frombuffer(subprocess.check_output(command), dtype=np.uint8).reshape(-1, height, width, 3)
    if len(frames) != item["frames"]:
        raise ValueError(f"Incorrect number of frames for {item['id']}")
    return frames


def track_crop(frames, registrar):
    boxes, last = [], None
    for frame in frames:
        result = registrar._crop(frame, last_lmk=last, crop_flag_do_rot=False)
        if result is None:
            if last is None:
                continue
            result = registrar._crop(frame, crop_flag_do_rot=False)
            if result is None:
                last = None
                continue
        _, _, last = result
        bbox = parse_bbox_from_landmark(last, scale=2.2, vx_ratio=0., vy_ratio=-.1)["bbox"]
        if np.isfinite(bbox).all():
            boxes.append(bbox[[0, 2]])
        else:
            last = None
    if len(boxes) < len(frames) * .95:
        raise ValueError(f"Track covered {len(boxes)}/{len(frames)} frames")
    low, high = np.mean(boxes, axis=0)
    center = np.rint((low + high) * .5)
    side = 2 * round((high[0] - low[0]) * .5)
    if side <= 0:
        raise ValueError("Invalid clip-wide face crop")
    rotation = 256 / side
    matrix = np.array([[rotation, 0, 128 - center[0] * rotation],
                       [0, rotation, 128 - center[1] * rotation]], dtype=np.float32)
    return matrix, len(boxes)


@torch.inference_mode()
def extract(frames, matrix, model):
    chunks = []
    for start in range(0, len(frames), 16):
        crop = np.stack([cv2.warpAffine(frame, matrix, (256, 256)) for frame in frames[start:start + 16]])
        inputs = torch.from_numpy(crop).cuda().permute(0, 3, 1, 2).float() / 255
        pitch, yaw, roll, shift, exp, scale, _canonical = model(inputs)
        chunks.append(torch.cat((scale.reshape(-1, 1) - 1, pitch, yaw, roll,
                                 shift.reshape(-1, 3), exp.reshape(-1, 63)), -1).cpu().numpy())
    motion = np.concatenate(chunks)
    assert motion.shape == (len(frames), 265) and np.isfinite(motion).all()
    return motion


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--shard", type=int, required=True)
    parser.add_argument("--shards", type=int, required=True)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((args.base / "manifest.json").read_text())
    registrar_cfg, *_ = parse_cfg("checkpoints/ditto_cfg/v0.4_hubert_cfg_pytorch.pkl", "checkpoints/ditto_pytorch")
    registrar = AvatarRegistrar(**registrar_cfg).source2info
    model = registrar.motion_extractor.model.eval()
    for item in (manifest["train"] + manifest["valid"])[args.shard::args.shards]:
        destination = args.output / (item["id"] + ".npz")
        if destination.is_file():
            continue
        frames = read_segment(item)
        matrix, tracked = track_crop(frames, registrar)
        motion = extract(frames, matrix, model)
        pending = destination.with_suffix(".pending.npz")
        np.savez(pending, motion=motion, face_crop=matrix, tracked=tracked)
        pending.replace(destination)
        print("LABEL", item["id"], motion.shape, f"{tracked}/{len(frames)}", flush=True)


if __name__ == "__main__":
    main()
