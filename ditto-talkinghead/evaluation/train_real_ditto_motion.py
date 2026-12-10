"""Train a causal GRU against real LivePortrait motion with Ditto's released loss."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from core.models.causal_motion_gru import CausalMotionGRU
from evaluation.causal_gru_full_sync import driving_points, load_scenes
from evaluation.causal_gru_sync import RenderExpert, sync_loss


GROUPS = (1, 66, 66, 66, 3, 63)
WINDOW = 80
SEQUENCE = 80
WARMUP_FRAMES = 40


def grouped_mse(error):
    return torch.stack([part.square().mean() for part in error.split(GROUPS, dim=-1)]).sum()


def motion_losses(predicted, target, prior):
    error = predicted - target
    velocity = error.diff(dim=1)
    return torch.stack((
        grouped_mse(error),
        grouped_mse(velocity),
        grouped_mse(velocity.diff(dim=1)),
        grouped_mse(predicted[:, 0] - prior),
    ))


def load_split(base, labels, items, hop):
    windows, motion = [], []
    for item in items:
        file = item["id"] + ".npz"
        with np.load(base / "pairs" / file) as pair, np.load(labels / file) as label:
            assert pair["windows"].shape == (item["frames"] // hop, WINDOW, 265)
            assert label["motion"].shape == (item["frames"], 265)
            windows.append(pair["windows"])
            motion.append(label["motion"])
    return torch.from_numpy(np.stack(windows)).cuda(), torch.from_numpy(np.stack(motion)).cuda()


def rollout(model, windows, state=None):
    frames = []
    for window in windows.unbind(dim=1):
        output, state = model(window, state)
        frames.append(output)
    return torch.cat(frames, dim=1), state


def batch_loss(model, windows, motion, rows, start, warmup):
    # Warm the recurrent state on the same cached streaming windows used at inference.
    hop = model.hop_frames
    hops = torch.arange(start - warmup, start + SEQUENCE // hop, device=windows.device)
    segment = windows[rows[:, None], hops]
    state = None
    if warmup:
        with torch.no_grad():
            _, state = rollout(model, segment[:, :warmup])
    prediction, _ = rollout(model, segment[:, warmup:], state)
    frame = start * hop
    return motion_losses(prediction, motion[rows, frame:frame + SEQUENCE],
                         motion[rows, max(0, frame-1)])


def save_checkpoint(model, output):
    state = dict(window_frames=model.window_frames, hop_frames=model.hop_frames,
                 hidden_size=model.gru.hidden_size,
                 model={key: value.detach().cpu() for key, value in model.state_dict().items()})
    pending = output / "checkpoint.pending.pt"
    torch.save(state, pending)
    pending.replace(output / "causal_motion_gru.pt")


def train(args):
    torch.set_num_threads(2)
    torch.manual_seed(302)
    manifest = json.loads((args.manifest or args.base / "manifest.json").read_text())
    hop = args.hop
    warmup = WARMUP_FRAMES // hop
    windows, target = load_split(args.base, args.labels, manifest["train"], hop)
    val_windows, val_target = load_split(args.base, args.labels, manifest["valid"], hop)
    model = CausalMotionGRU(hop_frames=hop) if args.from_scratch else CausalMotionGRU.load_checkpoint(
        args.base / "causal_motion_gru.pt", 265)
    assert model.hop_frames == hop and model.window_frames == WINDOW
    model = model.cuda()
    expert = RenderExpert(args.data / "external")
    scenes = load_scenes(args.base, args.data, args.geometry or args.base, manifest["valid"])
    assert len(scenes) == len(val_windows)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=.02)
    rng = np.random.default_rng(302)
    reference_frames = torch.arange(len(val_windows), device="cuda")

    @torch.no_grad()
    def validate():
        model.eval()
        losses = torch.stack([batch_loss(model, val_windows, val_target, reference_frames, start,
                                         min(start, warmup))
                              for start in (0, 40 // hop, 80 // hop)]).mean(0)
        full, _ = rollout(model, val_windows)
        scores = []
        for sequence, scene in zip(full, scenes, strict=True):
            for start in (39, 72):
                frames = slice(start, start + 5)
                points = driving_points(sequence[frames], scene, frames)
                image = expert.render_sequence(scene, points)
                vision = expert.vision_embedding(image, scene["box"])
                _, cosine, margin = sync_loss(expert, scene, start, vision)
                scores.append(torch.stack((cosine, margin)))
        model.train()
        positive, margin = torch.stack(scores).mean(0).tolist()
        return dict(losses=losses.tolist(), sync_cosine=positive, sync_margin=margin)

    report = {
        "steps": args.steps, "batch": args.batch, "video_frames_per_example": SEQUENCE, "hop_frames": hop,
        "train_clips": len(windows), "validation_clips": len(val_windows),
        "scratch": args.from_scratch,
        "loss_fields": ["position", "velocity", "acceleration", "start_anchor"],
        "selection": "held-out Wav2Lip SyncNet positive cosine, no SyncNet gradients",
        "initial": validate(), "validation": [],
    }
    print("initial", json.dumps(report["initial"]), flush=True)
    best = -float("inf")
    for step in range(1, args.steps + 1):
        if step == args.steps * 3 // 4 + 1:
            optimizer.param_groups[0]["lr"] *= .25
        rows = torch.from_numpy(rng.choice(len(windows), size=args.batch, replace=False)).cuda()
        start = 0 if step % 4 == 0 else int(rng.integers(1, windows.shape[1] - SEQUENCE // hop + 1))
        losses = batch_loss(model, windows, target, rows, start, min(start, warmup))
        optimizer.zero_grad()
        losses.sum().backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        if step == (2 if args.from_scratch else 1):
            assert all(parameter.grad is not None and torch.count_nonzero(parameter.grad)
                       for parameter in model.parameters())
            print("gradient_probe", norm.item(), flush=True)
        optimizer.step()
        if step % 75 and step != args.steps:
            continue
        result = dict(step=step, **validate())
        report["validation"].append(result)
        if result["sync_cosine"] > best:
            best = result["sync_cosine"]
            report["best_step"] = step
            save_checkpoint(model, args.output)
        (args.output / "training.json").write_text(json.dumps(report, indent=2) + "\n")
        print("VALIDATE", json.dumps(result), "best", report["best_step"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "labels", "output", "data"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--hop", type=int, choices=(2, 10), default=2)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--geometry", type=Path)
    parser.add_argument("--from-scratch", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.batch <= 64 or args.steps < 2:
        parser.error("Invalid batch size or training length")
    args.output.mkdir(parents=True, exist_ok=True)
    train(args)


if __name__ == "__main__":
    main()
