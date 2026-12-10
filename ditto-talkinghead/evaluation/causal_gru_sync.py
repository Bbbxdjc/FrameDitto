"""Tune a causal Ditto mouth residual with a separate, frozen audiovisual expert."""
import argparse
from functools import partial
import json
from pathlib import Path
import sys

import cv2
import librosa
import numpy as np
from scipy.signal import lfilter
import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from core.atomic_components.audio2motion import _cvt_LP_motion_info
from core.atomic_components.avatar_registrar import AvatarRegistrar
from core.atomic_components.cfg import parse_cfg
from core.atomic_components.motion_stitch import MotionStitch
from core.models.causal_motion_gru import CausalMotionGRU, LIP_MOTION_INDICES
from core.models.decoder import Decoder
from core.models.warp_network import WarpNetwork
from evaluation.causal_gru_hdtf import audio_for


STITCH_OPTIONS = (
    "N_d", "use_d_keys", "relative_d", "drive_eye", "delta_eye_arr", "delta_eye_open_n",
    "fade_type", "fade_out_keys", "overall_ctrl_info", "ch_info",
)
LIPS = np.asarray(LIP_MOTION_INDICES)
MEL_SHIFTS = (0, -6, -3, 3, 6)
MEL_BASIS = librosa.filters.mel(sr=16000, n_fft=800, n_mels=80, fmin=55, fmax=7600)


def configs():
    return parse_cfg("checkpoints/ditto_cfg/v0.4_hubert_cfg_pytorch.pkl", "checkpoints/ditto_pytorch")


def audio_features(item):
    audio = lfilter([1, -0.97], [1], audio_for(item)).astype(np.float32)
    spectrum = librosa.stft(audio, n_fft=800, hop_length=200, win_length=800)
    decibels = 20 * np.log10(np.maximum(1e-5, MEL_BASIS @ np.abs(spectrum))) - 20
    return np.clip(8 * (decibels + 100) / 100 - 4, -4, 4)


def prepare(base, output, items):
    registrar_cfg, _, _, stitch_cfg, _, _, _, options = configs()
    registrar = AvatarRegistrar(**registrar_cfg)
    crop_keys = ("crop_scale", "crop_vx_ratio", "crop_vy_ratio", "crop_flag_do_rot")
    source_info = partial(registrar, max_dim=512, **{key: options[key] for key in crop_keys})
    stitch = MotionStitch(stitch_cfg)
    opts = {key: options[key] for key in STITCH_OPTIONS if key in options}
    bounds = options["v_min_max_for_clip"][:2]
    base_model = CausalMotionGRU.load_checkpoint(base / "causal_motion_gru.pt", 265)
    cache = output / "cache"
    cache.mkdir(exist_ok=True)
    with torch.inference_mode():
        for item in items:
            name = item["id"]
            dest = cache / (name + ".npz")
            pair = base / "pairs" / (name + ".npz")
            if dest.is_file() or not pair.is_file():
                continue
            with np.load(pair) as record:
                windows = torch.from_numpy(record["windows"])
                target = record["target"][:, LIPS]
            predicted, states = [], []
            state = None
            for window in windows:
                motion, state, hidden = base_model.predict_base(window[None], state)
                predicted.append(motion[0])
                states.append(hidden[0])
            motion = torch.cat(predicted).numpy()[:len(target)]
            hidden = torch.cat(states).numpy()[:len(target)]
            source = source_info(str(pair.with_suffix(".png")))
            x_info = source["x_s_info_lst"][0]
            origin = _cvt_LP_motion_info(np.clip(windows[0, 0].numpy(), *bounds), "arr2dic")
            np.random.seed(302)
            stitch.setup(x_s_info=x_info, d0=origin, flag_stitching=False, **opts)
            to_motion = lambda frame: _cvt_LP_motion_info(frame, "arr2dic")
            pairs = [stitch(x_info, to_motion(frame)) for frame in np.clip(motion, *bounds)]
            exp_gain = stitch.use_d_keys.get("exp", 1) if isinstance(stitch.use_d_keys, dict) else 1.
            lip_scale = np.float32(x_info["scale"].item() * exp_gain)
            matrix = cv2.invertAffineTransform(source["M_c2o_lst"][0][:2])
            crop = cv2.warpAffine(source["img_rgb_lst"][0], matrix, (512, 512))
            boxes, _ = registrar.source2info.insightface_det(crop[:, :, ::-1].copy(), max_num=1)
            if not len(boxes):
                raise ValueError(f"Training face could not be located for {name}")
            box = np.clip(boxes[0, :4], 0, 512).astype(np.float32)
            data = dict(appearance=source["f_s_lst"][0].astype(np.float16),
                        source=pairs[0][0][0], driving=np.concatenate([pair[1] for pair in pairs]),
                        lip_scale=lip_scale, bounds=bounds[:, LIPS], box=box,
                        lips=motion[:, LIPS], hidden=hidden, target=target, mel=audio_features(item))
            pending = dest.with_suffix(".pending.npz")
            np.savez(pending, **data)
            pending.replace(dest)
            print(name, len(motion), flush=True)


class RenderExpert:
    def __init__(self, external):
        _, _, _, stitch_cfg, warp_cfg, decoder_cfg, _, _ = configs()
        self.stitch = MotionStitch(stitch_cfg).stitch_net.model.eval().requires_grad_(False)
        self.warp = WarpNetwork(**warp_cfg).model.eval().requires_grad_(False)
        self.decode = Decoder(**decoder_cfg).model.eval().requires_grad_(False)
        sys.path.insert(0, str(external))
        from wav2lip_models.syncnet import SyncNet_color

        self.expert = SyncNet_color().cuda().eval().requires_grad_(False)
        ckpt = torch.load(external / "lipsync_expert.pth", map_location="cpu", weights_only=True)
        self.expert.load_state_dict({k.removeprefix("module."): v for k, v in ckpt["state_dict"].items()})
        self.coordinates = (torch.arange(96, device="cuda") + 0.5) / 96
        self.expression_indices = torch.tensor(LIPS - 202, device="cuda")

    def render(self, appearance, source, driving):
        with torch.autocast("cuda", dtype=torch.float16):
            stitched = self.stitch(source, driving)
            return self.decode(self.warp(appearance, source, stitched)).float().clamp(0, 1)

    def embedding(self, record, correction, frames):
        lips = record["lips"][frames]
        bounds = record["bounds"]
        effective = (lips + correction).clamp(*bounds) - lips.clamp(*bounds)
        addition = effective.new_zeros((len(lips), 63)).index_copy(-1, self.expression_indices, effective)
        driving = record["driving"][frames] + addition.reshape(-1, 21, 3) * record["lip_scale"]
        return self.vision_embedding(self.render_sequence(record, driving), record["box"])

    def render_sequence(self, record, driving):
        images = []
        appearance, source = record["appearance"].float(), record["source"][None]
        for subframes in driving.split(1):
            args = (appearance, source, subframes)
            images.append(checkpoint(self.render, *args, use_reentrant=False) if torch.is_grad_enabled()
                          else self.render(*args))
        return torch.cat(images)

    def vision_embedding(self, images, box):
        x1, y1, x2, y2 = box
        x = (x1 + self.coordinates * (x2 - x1)) / 256 - 1
        y = (y1 + self.coordinates[48:] * (y2 - y1)) / 256 - 1
        grid_x, grid_y = torch.meshgrid(x, y, indexing="xy")
        grid = torch.stack((grid_x, grid_y), -1)
        crops = F.grid_sample(images[:, [2, 1, 0]], grid[None].expand(5, -1, -1, -1),
                              align_corners=False)
        combined = crops.reshape(1, 15, 48, 96)
        return F.normalize(self.expert.face_encoder(combined).flatten(1), dim=1)

    @torch.no_grad()
    def speech_embedding(self, mel, start):
        offsets = [int(3.2 * (start + shift)) for shift in MEL_SHIFTS]
        audio = torch.stack([mel[:, offset:offset + 16] for offset in offsets])
        return F.normalize(self.expert.audio_encoder(audio[:, None]).flatten(1), dim=1)


def load_cached(output, items):
    clips = []
    for item in items:
        cache = output / "cache" / (item["id"] + ".npz")
        if cache.is_file():
            with np.load(cache) as data:
                clips.append({key: torch.from_numpy(data[key]).cuda() for key in data})
    return clips


def sync_loss(expert, record, start, vision):
    speech = expert.speech_embedding(record["mel"], start)
    similarity = (vision @ speech.T)[0]
    positive, negatives = similarity[0], similarity[1:]
    sync = 1 - positive + F.softplus(10 * (negatives - positive + 0.04)).mean() / 10
    return sync, positive, positive - negatives.mean()


def loss_for(mouth_residual, expert, record, start):
    frames = slice(start, start + 5)
    lips = record["lips"][frames]
    correction = mouth_residual(record["hidden"][frames], lips)
    vision = expert.embedding(record, correction, frames)
    sync, positive, margin = sync_loss(expert, record, start, vision)
    target = record["target"][frames]
    position = F.smooth_l1_loss((lips + correction) * 100, target * 100)
    velocity_error = ((lips + correction - target).diff(dim=0) * 100).square().mean(-1)
    seam = (torch.arange(start + 1, start + 5, device=lips.device) % 10) == 0
    velocity = (velocity_error * (1 + 3 * seam.float())).mean()
    regularization = (correction * 100).square().mean()
    loss = sync + 0.18 * position + 0.12 * velocity + 0.12 * regularization
    return loss, positive, margin


def train(base, output, data, manifest, steps, *, linear_mouth=False, decay_after=None,
          initial_linear=None):
    state = torch.load(base / "causal_motion_gru.pt", map_location="cpu", weights_only=True)
    parameters = CausalMotionGRU.checkpoint_parameters(state)
    if state.get("refine_mouth") or state.get("linear_mouth"):
        raise ValueError("Start from the 80-frame GRU before mouth tuning")
    if linear_mouth:
        mouth = torch.nn.Linear(state["hidden_size"], len(LIP_MOTION_INDICES)).cuda()
        torch.nn.init.zeros_(mouth.weight)
        torch.nn.init.zeros_(mouth.bias)
        indices = torch.tensor(LIP_MOTION_INDICES)
        if initial_linear is not None:
            initial = torch.load(initial_linear, map_location="cpu", weights_only=True)
            if not initial.get("linear_mouth"):
                raise ValueError("Expected a packed linear-mouth checkpoint")
            for key, original in parameters.items():
                if not key.startswith("readout.projection.") and not torch.equal(initial["model"][key], original):
                    raise ValueError(f"The initial checkpoint uses a different frozen GRU: {key}")
            with torch.no_grad():
                for suffix, parameter in mouth.named_parameters():
                    key = "readout.projection." + suffix
                    packed = initial["model"][key]
                    visible, alignment = packed.split((265, len(LIP_MOTION_INDICES)), dim=0)
                    if not torch.equal(alignment, parameters[key].index_select(0, indices)):
                        raise ValueError("The initial checkpoint uses different alignment rows")
                    parameter.copy_((visible.index_select(0, indices) - alignment) / 0.012)

        def mouth_residual(hidden, _lips):
            return 0.012 * mouth(hidden)

        def checkpoint_weights():
            packed = dict(parameters)
            for suffix, delta in mouth.state_dict().items():
                key = "readout.projection." + suffix
                original = parameters[key]
                updated = original.index_add(0, indices, 0.012 * delta.cpu())
                packed[key] = torch.cat((updated, original.index_select(0, indices)), dim=0)
            return packed
    else:
        model = CausalMotionGRU(hidden_size=state["hidden_size"], window_frames=state["window_frames"],
                                hop_frames=state["hop_frames"], refine_mouth=True)
        missing, extra = model.load_state_dict(parameters, strict=False)
        assert missing and all(key.startswith("readout.mouth.") for key in missing) and not extra
        model = model.cuda().eval().requires_grad_(False)
        mouth = model.readout.mouth.requires_grad_(True)
        mouth_residual = model.readout.mouth_residual

        def checkpoint_weights():
            return {key: value.detach().cpu() for key, value in model.state_dict().items()}

    expert = RenderExpert(data / "external")
    items = load_cached(data, manifest["train"])
    validation = load_cached(data, manifest["valid"])
    if len(items) < 24 or len(validation) < 4:
        raise RuntimeError(f"Insufficient cached clips: {len(items)} train / {len(validation)} validation")
    learning_rate = 0.000375 if initial_linear is not None else 0.0015
    optimizer = torch.optim.AdamW(mouth.parameters(), lr=learning_rate)
    seed = 303 if initial_linear is not None else 302
    rng = np.random.default_rng(seed)

    @torch.no_grad()
    def evaluate():
        scores = [loss_for(mouth_residual, expert, record, start)
                  for record in validation for start in (39, 72)]
        return torch.stack([torch.stack(score) for score in scores]).mean(0).tolist()

    report = dict(train_clips=len(items), validation_clips=len(validation), sync_expert="Wav2Lip color",
                  linear_mouth=linear_mouth,
                  learning_rate=learning_rate, decay_after=decay_after, sampling_seed=seed,
                  initial_linear=str(initial_linear) if initial_linear is not None else None,
                  pretraining=evaluate(), validation=[])
    print("initial", report["pretraining"], flush=True)
    best = float("inf")
    best_step = 0
    for step in range(1, steps + 1):
        if decay_after is not None and step == decay_after + 1:
            for group in optimizer.param_groups:
                group["lr"] = learning_rate * 0.25
        record = items[int(rng.integers(len(items)))]
        offsets = np.arange(10, len(record["lips"]) - 12)
        boundary = offsets % 10 >= 6
        starts = offsets[boundary] if step % 2 else offsets[~boundary]
        start = int(rng.choice(starts))
        loss, _, _ = loss_for(mouth_residual, expert, record, start)
        optimizer.zero_grad()
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(mouth.parameters(), 1.0, error_if_nonfinite=True)
        if step == 1 and norm.item() == 0:
            raise RuntimeError("No gradient reached the mouth residual")
        optimizer.step()
        if step % 25 and step != steps:
            continue
        scores = evaluate()
        report["validation"].append(dict(step=step, loss=scores[0], cosine=scores[1], margin=scores[2],
                                         learning_rate=optimizer.param_groups[0]["lr"]))
        if scores[0] < best:
            best, best_step = scores[0], step
            state["model"] = checkpoint_weights()
            state["refine_mouth"] = not linear_mouth
            state["linear_mouth"] = linear_mouth
            torch.save(state, output / "checkpoint.pending.pt")
            (output / "checkpoint.pending.pt").replace(output / "causal_motion_gru.pt")
        report["best_step"] = best_step
        (output / "training.json").write_text(json.dumps(report, indent=2) + "\n")
        print(step, "loss/cosine/margin", scores, "best", best_step, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "train"))
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data", type=Path, help="Reuse the renderer and audio cache from another run")
    parser.add_argument("--linear-mouth", action="store_true")
    parser.add_argument("--initial-linear", type=Path, help="Warm-start linear mouth tuning from a saved readout")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--steps", type=int, default=250)
    parser.add_argument("--decay-after", type=int, help="Quarter the learning rate after this training step")
    args = parser.parse_args()
    if args.steps <= 0 or args.decay_after is not None and not 0 < args.decay_after < args.steps:
        parser.error("Training steps must be positive and decay must occur within training")
    if args.initial_linear is not None and (args.phase != "train" or not args.linear_mouth):
        parser.error("--initial-linear requires the linear-mouth training phase")
    manifest = json.loads((args.base / "manifest.json").read_text())
    args.output.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.manual_seed(302)
    if args.phase == "prepare":
        prepare(args.base, args.output, (manifest["train"] + manifest["valid"])[args.shard::args.shards])
    else:
        train(args.base, args.output, args.data or args.output, manifest, args.steps,
              linear_mouth=args.linear_mouth, decay_after=args.decay_after, initial_linear=args.initial_linear)


if __name__ == "__main__":
    main()
