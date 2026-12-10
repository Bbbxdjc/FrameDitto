"""Prepare HDTF clips and train the full-window motion GRU."""
import json
from pathlib import Path
import re
import subprocess

import cv2
import numpy as np
import torch

from core.models.causal_motion_gru import CausalMotionGRU, LIP_MOTION_INDICES
from evaluation.benchmark import FFMPEG, FPS, SAMPLE_RATE, SAMPLES_PER_FRAME

DATA = Path("tmp/frameditto/hdtf")
LIPS = np.asarray(LIP_MOTION_INDICES)


def speaker(name):
    return re.sub(r"\d+$", "", name.split("_")[1]).lower() or name.split("_")[1].lower()


def split_data(output, train_count, valid_count, test_count):
    manifest_path = output / "manifest.json"
    if manifest_path.exists():
        return json.loads(manifest_path.read_text())
    rng = np.random.default_rng(302)
    eval_manifest = json.loads((DATA / "manifest.json").read_text())["clips"]
    test = [dict(id=entry["id"], speaker=speaker(entry["id"]), path=str(DATA / entry["video"]),
                 start=0.0, frames=80) for entry in eval_manifest]
    rng.shuffle(test)
    test = test[:test_count]
    excluded = {speaker(entry["id"]) for entry in eval_manifest}
    videos = sorted((DATA / "full" / "videos").glob("*.mp4"))
    rng.shuffle(videos)
    items = []
    for path in videos:
        identity = speaker(path.stem)
        if identity in excluded:
            continue
        capture = cv2.VideoCapture(str(path))
        fps = capture.get(cv2.CAP_PROP_FPS)
        duration = capture.get(cv2.CAP_PROP_FRAME_COUNT) / fps if fps else 0
        capture.release()
        if duration < 18:
            continue
        excluded.add(identity)
        items.append(dict(id=path.stem, speaker=identity, path=str(path),
                          start=round(float(rng.uniform(2, min(75, duration - 14))), 3),
                          frames=300))
        if len(items) == train_count + valid_count:
            break
    if len(items) != train_count + valid_count or len(test) != test_count:
        raise RuntimeError("Insufficient local HDTF sources")
    for item in items[train_count:]:
        item["frames"] = 200
    manifest = dict(train=items[:train_count], valid=items[train_count:], test=test)
    assert sum(len(group) for group in manifest.values()) == len({
        item["speaker"] for group in manifest.values() for item in group})
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def audio_for(item):
    duration = item["frames"] / FPS
    decoded = subprocess.check_output([
        FFMPEG, "-v", "error", "-ss", str(item["start"]), "-i", item["path"], "-map", "0:a:0",
        "-t", str(duration + 0.2), "-ac", "1", "-ar", str(SAMPLE_RATE), "-f", "f32le", "-",
    ])
    samples = np.frombuffer(decoded, dtype="<f4")
    if len(samples) < item["frames"] * SAMPLES_PER_FRAME - 640:
        raise ValueError("Audio shorter than requested segment")
    if np.sqrt(np.mean(samples**2)) < 0.003:
        raise ValueError("Audio is nearly silent")
    return samples


def portrait(item, path, registrar):
    cap = cv2.VideoCapture(item["path"])
    errors = []
    try:
        for delta in (0, 0.5, 1, 2):
            cap.set(cv2.CAP_PROP_POS_MSEC, 1000 * (item["start"] + delta))
            ok, frame = cap.read()
            if not ok or not cv2.imwrite(str(path), frame):
                continue
            try:
                return registrar(str(path), max_dim=512)
            except TypeError as error:
                if str(error) != "cannot unpack non-iterable NoneType object":
                    raise
                errors.append("Face crop unavailable")
            except (IndexError, ValueError, AssertionError, RuntimeError) as error:
                errors.append(str(error))
    finally:
        cap.release()
    raise ValueError(f"No usable portrait: {errors[-1:]}")


def load_pairs(output, items):
    pairs = []
    for item in items:
        path = output / "pairs" / (item["id"] + ".npz")
        if path.exists():
            with np.load(path) as data:
                pairs.append((torch.from_numpy(data["windows"]), torch.from_numpy(data["target"])))
    return pairs


def predict_windows(model, windows, frames):
    state = None
    predictions = []
    for index, window in enumerate(windows.unbind(1)):
        valid_frames = min(model.hop_frames, frames - index * model.hop_frames)
        prediction, state = model(window, state, valid_frames=valid_frames)
        predictions.append(prediction)
    return torch.cat(predictions, dim=1)


def train_model(output, manifest, threads, *, overlap_frames, device):
    torch.set_num_threads(threads)
    torch.manual_seed(302)
    rng = np.random.default_rng(302)
    train = load_pairs(output, manifest["train"])
    valid = load_pairs(output, manifest["valid"])
    if len(train) < 24 or len(valid) < 4:
        raise RuntimeError(f"Insufficient valid data: {len(train)} train / {len(valid)} validation")
    window_frames = train[0][0].shape[1]
    hop_frames = window_frames - overlap_frames
    model = CausalMotionGRU(
        window_frames=window_frames, hop_frames=hop_frames,
    ).to(device)
    scale = torch.cat([target for _, target in train]).std(0).clamp_min(0.005).to(device)
    lip_indices = torch.from_numpy(LIPS).to(device)
    angles = torch.arange(66, device=device) * 3 - 97.5
    train = [tuple(value.to(device) for value in pair) for pair in train]
    valid = [tuple(value.to(device) for value in pair) for pair in valid]
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.001)

    def loss(prediction, target):
        error = (prediction - target) / scale
        pose_error = ((prediction[..., 1:199].unflatten(-1, (3, 66)).softmax(-1)
                      - target[..., 1:199].unflatten(-1, (3, 66)).softmax(-1)) * angles).sum(-1)
        return (error.square().mean() + 0.8 * error.diff(dim=1).square().mean() +
                0.4 * error.diff(n=2, dim=1).square().mean() +
                0.4 * error.index_select(-1, lip_indices).square().mean() +
                0.2 * pose_error.diff(dim=1).square().mean() +
                0.6 * pose_error.diff(n=2, dim=1).square().mean())

    checkpoint = output / "causal_motion_gru.pt"
    log = dict(train_clips=len(train), validation_clips=len(valid),
               train_frames=sum(len(target) for _, target in train),
               validation_frames=sum(len(target) for _, target in valid),
               window_frames=window_frames, hop_frames=hop_frames, validation=[])
    best = float("inf")
    best_step = 0
    batch_size = 16
    # Aligned-window training rolls out complete clips with the model's own history.
    log.update(sequence_frames=len(train[0][1]), warmup_frames=0)
    for step in range(1, 901):
        batch = [train[index] for index in rng.choice(len(train), size=batch_size, replace=False)]
        windows, target = [torch.stack(values) for values in zip(*batch)]
        optimizer.zero_grad()
        prediction = predict_windows(model, windows, target.shape[1])
        value = loss(prediction, target)
        value.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step % 30:
            continue
        with torch.inference_mode():
            scores = []
            for windows, target in valid:
                prediction = predict_windows(model, windows[None], len(target))
                scores.append(loss(prediction, target[None]).item())
            val = float(np.mean(scores))
        log["validation"].append(dict(step=step, loss=val))
        if val < best:
            best, best_step = val, step
            torch.save(dict(hidden_size=model.gru.hidden_size,
                            window_frames=window_frames, hop_frames=hop_frames, model=model.state_dict()),
                       output / "checkpoint.pending.pt")
            (output / "checkpoint.pending.pt").replace(checkpoint)
        print(f"step={step} validation={val:.6f} best_step={best_step}", flush=True)
        if step >= 360 and step - best_step >= 180:
            break
    log.update(best_step=best_step, best_validation_loss=best, updates=step)
    (output / "training.json").write_text(json.dumps(log, indent=2) + "\n")
