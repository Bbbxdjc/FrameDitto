"""Measure aligned mouth aperture and closure on generated HDTF videos."""
import argparse
import json
from pathlib import Path
from time import monotonic, sleep

import cv2
import mediapipe as mp
import numpy as np

TASK = "checkpoints/ditto_pytorch/aux_models/face_landmarker.task"


def lip_track(path, detector):
    capture = cv2.VideoCapture(str(path))
    history = []
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            faces = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)).face_landmarks
            if not faces:
                history.append((np.nan, np.nan))
                continue
            points = np.array([(p.x * rgb.shape[1], p.y * rgb.shape[0]) for p in faces[0]])
            eye = np.linalg.norm(points[33] - points[263])
            gaps = [np.linalg.norm(points[i] - points[j]) for i, j in ((13, 14), (82, 87), (312, 317))]
            width = np.linalg.norm(points[61] - points[291])
            history.append((np.mean(gaps) / eye, width / eye) if eye > 1 else (np.nan, np.nan))
    finally:
        capture.release()
    result = np.asarray(history)
    if result.shape != (81, 2):
        raise ValueError(f"Unexpected video length in {path}: {result.shape}")
    if not np.isfinite(result).any():
        raise ValueError(f"No face detected in {path}")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--videos", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=Path("tmp/frameditto/hdtf/manifest.json"))
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--wait-seconds", type=float, default=0)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    clips = json.loads(args.manifest.read_text())["clips"]
    args.output.mkdir(parents=True, exist_ok=True)
    opts = mp.tasks.vision.FaceLandmarkerOptions(base_options=mp.tasks.BaseOptions(model_asset_path=TASK))
    with mp.tasks.vision.FaceLandmarker.create_from_options(opts) as detector:
        for clip in clips[args.shard::args.shards]:
            name = clip["id"]
            path = args.videos / name / "video.mp4" if args.videos else args.manifest.parent / clip["video"]
            target = args.output / f"{name}.npy"
            if target.is_file():
                continue
            deadline = monotonic() + args.wait_seconds
            while not path.is_file() and monotonic() < deadline:
                sleep(1)
            if not path.is_file():
                raise FileNotFoundError(path)
            track = lip_track(path, detector)
            pending = target.with_suffix(".pending.npy")
            np.save(pending, track)
            pending.replace(target)
            print(f"TRACK {name} {np.isfinite(track[:, 0]).sum()}", flush=True)


if __name__ == "__main__":
    main()
