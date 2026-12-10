"""Train the complete causal motion GRU through Ditto's frozen renderer."""
import argparse
from functools import partial
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from core.atomic_components.audio2motion import _cvt_LP_motion_info
from core.atomic_components.avatar_registrar import AvatarRegistrar
from core.atomic_components.motion_stitch import MotionStitch
from core.models.causal_motion_gru import CausalMotionGRU
from evaluation.benchmark import FFMPEG
from evaluation.causal_gru_sync import LIPS, STITCH_OPTIONS, RenderExpert, configs, sync_loss


def degrees(logits):
    angles = torch.arange(66, device=logits.device, dtype=logits.dtype) * 3 - 97.5
    return logits.reshape(-1, 3, 66).softmax(-1) @ angles


def rotation(angles):
    pitch, yaw, roll = angles.deg2rad().unbind(-1)
    a, b, c = pitch.cos(), yaw.cos(), roll.cos()
    d, e, f = pitch.sin(), yaw.sin(), roll.sin()
    zeros, ones = a.new_zeros(a.shape), a.new_ones(a.shape)
    x = torch.stack((ones, zeros, zeros, zeros, a, -d, zeros, d, a), -1).reshape(-1, 3, 3)
    y = torch.stack((b, zeros, e, zeros, ones, zeros, -e, zeros, b), -1).reshape(-1, 3, 3)
    z = torch.stack((c, -f, zeros, f, c, zeros, zeros, zeros, ones), -1).reshape(-1, 3, 3)
    return (z @ y @ x).transpose(-1, -2)


def driving_points(motion, scene, frames):
    motion = motion.clamp(*scene["motion_bounds"])
    adjusted = scene["motion_gain"] * motion + scene["motion_offset"]
    angles = degrees(adjusted[:, 1:199]) + scene["pose_delta"]
    shift = adjusted[:, 199:202] * scene["translation_mask"]
    exp = adjusted[:, 202:] * scene["exp_mask"] + scene["eye"][frames]
    pitch, yaw, _ = ((angles - scene["source_angles"]) * scene["gaze_gain"]).unbind(-1)
    positive_yaw = yaw > 0
    corrections = torch.stack((
        yaw * torch.where(positive_yaw, 0.0007, 0.001), -pitch * 0.001,
        yaw * torch.where(positive_yaw, 0.001, 0.0007), -pitch * 0.001,
    ), dim=-1)
    gaze_indices = torch.tensor([33, 34, 45, 46], device=motion.device)
    exp = exp.index_add(-1, gaze_indices, corrections)
    return ((scene["canonical"] @ rotation(angles)) + exp.reshape(-1, 21, 3)) * (
        adjusted[:, :1] + 1
    )[:, :, None] + shift[:, None]


def scene_geometry(stitch, options, face, origin, count):
    opts = {key: options[key] for key in STITCH_OPTIONS if key in options}
    np.random.seed(302)
    stitch.setup(x_s_info=face, d0=origin, flag_stitching=False, **opts)
    groups = (("scale", 1), ("pitch", 66), ("yaw", 66), ("roll", 66), ("t", 3), ("exp", 63))
    source_motion = _cvt_LP_motion_info(face, "dic2arr", ignore_keys={"kp"})
    origin_motion = _cvt_LP_motion_info(origin, "dic2arr", ignore_keys={"kp"})
    gains = np.concatenate([
        np.full(size, stitch.use_d_keys.get(key, 1) if isinstance(stitch.use_d_keys, dict) else 1,
                dtype=np.float32) if key in stitch.use_d_keys else np.zeros(size, dtype=np.float32)
        for key, size in groups
    ])
    ctrl = options["overall_ctrl_info"]
    assert set(ctrl) <= {"delta_pitch", "delta_yaw", "delta_roll"}
    if stitch.drive_eye and stitch.delta_eye_arr is not None:
        eye = stitch.delta_eye_arr[np.asarray(stitch.delta_eye_idx_list)[np.arange(count) % len(stitch.delta_eye_idx_list)]]
        eye = eye * stitch.fix_exp_a3
    else:
        eye = np.zeros((count, 63), dtype=np.float32)
    eye = eye + face["exp"] * stitch.fix_exp_a2
    return dict(
        motion_gain=gains,
        motion_offset=source_motion - gains * origin_motion,
        exp_mask=stitch.fix_exp_a1.reshape(-1),
        eye=np.asarray(eye, dtype=np.float32),
        canonical=face["kp"].reshape(21, 3),
        source_angles=degrees(torch.from_numpy(source_motion[1:199])).numpy()[0],
        pose_delta=np.array([ctrl.get("delta_" + axis, 0.) for axis in ("pitch", "yaw", "roll")], dtype=np.float32),
        gaze_gain=np.array([0.28, 0.26, 0.] if stitch.drive_eye else [0., 0., 0.], dtype=np.float32),
        translation_mask=np.array([1., 1., 0.], dtype=np.float32),
        motion_bounds=options["v_min_max_for_clip"][:2],
    )


def real_motion(item, image_shape, matrix, extractor):
    height, width = image_shape[:2]
    command = [
        FFMPEG, "-v", "error", "-ss", str(item["start"]), "-i", item["path"],
        "-an", "-vf", f"fps=25,scale={width}:{height}", "-frames:v", str(item["frames"]),
        "-threads", "1", "-pix_fmt", "rgb24", "-f", "rawvideo", "-",
    ]
    frames = np.frombuffer(subprocess.check_output(command), dtype=np.uint8).reshape(-1, height, width, 3)
    if len(frames) < item["frames"]:
        raise ValueError(f"Short real-video reference for {item['id']}")
    resized = np.stack([cv2.warpAffine(frame, matrix, (256, 256)) for frame in frames])
    inputs = torch.from_numpy(resized).cuda().permute(0, 3, 1, 2).float() / 255
    traces = []
    for batch in inputs.split(16):
        with torch.autocast("cuda", dtype=torch.float16):
            pitch, yaw, roll, _translation, exp, _scale, _points = extractor(batch)
        pose = degrees(torch.cat((pitch, yaw, roll), dim=-1).float())
        traces.append(torch.cat((pose, exp.reshape(len(batch), 63).float()), -1).cpu())
    return torch.cat(traces).numpy()


@torch.inference_mode()
def prepare(base, output, items):
    registrar_cfg, _, _, stitch_cfg, _, _, _, options = configs()
    registrar = AvatarRegistrar(**registrar_cfg)
    registrar.source2info._get_f3d = lambda _: None
    extractor = registrar.source2info.motion_extractor.model.eval()
    crop_keys = ("crop_scale", "crop_vx_ratio", "crop_vy_ratio", "crop_flag_do_rot")
    source_info = partial(registrar, max_dim=512, **{key: options[key] for key in crop_keys})
    stitch = MotionStitch(stitch_cfg)
    cache = output / "geometry"
    cache.mkdir(exist_ok=True)
    for item in items:
        name = item["id"]
        target = cache / (name + ".npz")
        pair = base / "pairs" / (name + ".npz")
        if target.is_file() or not pair.is_file():
            continue
        with np.load(pair) as data:
            origin_motion = data["windows"][0, 0]
            teacher = data["target"]
        source = source_info(str(pair.with_suffix(".png")))
        face = source["x_s_info_lst"][0]
        bounds = options["v_min_max_for_clip"][:2]
        convert = lambda array: _cvt_LP_motion_info(np.clip(array, *bounds), "arr2dic")
        scene = scene_geometry(stitch, options, face, convert(origin_motion), len(teacher))
        actual = np.concatenate([stitch(face, convert(d))[1] for d in teacher[:10]])
        calculated = driving_points(torch.from_numpy(teacher[:10]),
                                   {k: torch.from_numpy(v) for k, v in scene.items()}, slice(0, 10)).numpy()
        np.testing.assert_allclose(calculated, actual, rtol=1e-4, atol=5e-6, err_msg=name)
        image = source["img_rgb_lst"][0]
        matrix = cv2.invertAffineTransform(source["M_c2o_lst"][0][:2]) * 0.5
        scene["real_motion"] = real_motion(item, image.shape, matrix, extractor)
        assert all(np.isfinite(v).all() for v in scene.values())
        pending = target.with_suffix(".pending.npz")
        np.savez(pending, **scene)
        pending.replace(target)
        print(name, len(teacher), flush=True)


def load_scenes(base, data, output, items):
    records = []
    for item in items:
        name = item["id"] + ".npz"
        geometry = output / "geometry" / name
        if not geometry.is_file():
            continue
        with np.load(geometry) as geo, np.load(data / "cache" / name) as audio, np.load(base / "pairs" / name) as pair:
            values = dict(geo)
            values.update({key: audio[key] for key in ("appearance", "source", "box", "mel")})
            values.update({key: pair[key] for key in ("windows", "target")})
        records.append({key: torch.from_numpy(value).cuda() for key, value in values.items()})
    return records


def rollout(model, windows, start):
    hop = model.hop_frames
    state = None
    active = []
    last = (start + 4) // hop
    first = start // hop
    for index, window in enumerate(windows[:last + 1]):
        with torch.set_grad_enabled(torch.is_grad_enabled() and index >= first):
            prediction, state = model(window[None], state)
        if index >= first:
            active.append(prediction[0])
    offset = start % hop
    return torch.cat(active)[offset:offset + 5]


def scene_loss(model, expert, scene, start, scale, coordinates):
    frames = slice(start, start + 5)
    prediction = rollout(model, scene["windows"], start)
    target = scene["target"][frames]
    predicted_points = driving_points(prediction, scene, frames)
    images = expert.render_sequence(scene, predicted_points)
    sync, cosine, margin = sync_loss(expert, scene, start, expert.vision_embedding(images, scene["box"]))
    with torch.no_grad():
        target_points = driving_points(target, scene, frames)
        target_images = expert.render_sequence(scene, target_points)
    x1, y1, x2, y2 = scene["box"]
    x = (x1 + coordinates * (x2 - x1)) / 256 - 1
    y = (y1 + coordinates * (y2 - y1)) / 256 - 1
    grid_x, grid_y = torch.meshgrid(x, y, indexing="xy")
    grid = torch.stack((grid_x, grid_y), -1)[None].expand(5, -1, -1, -1)
    rendered = F.grid_sample(images, grid, align_corners=False)
    reference = F.grid_sample(target_images, grid, align_corners=False)
    visual_error = (rendered - reference).abs()
    visual_velocity = (rendered.diff(dim=0) - reference.diff(dim=0)).abs()
    visual = visual_error.mean() + visual_velocity.mean()

    error = (prediction - target) / scale
    mouth = torch.as_tensor(LIPS, device=error.device)
    motion = F.smooth_l1_loss(error, torch.zeros_like(error))
    seam = (torch.arange(start + 1, start + 5, device=error.device) % model.hop_frames) == 0
    lip_error = (prediction - target).index_select(-1, mouth) * 100
    lip_position = F.smooth_l1_loss(lip_error, torch.zeros_like(lip_error))
    lip_velocity = (lip_error.diff(dim=0).square().mean(-1) * (1 + 3 * seam.float())).mean()
    temporal = (error.diff(dim=0).square().mean(-1) * (1 + 2 * seam.float())).mean()
    pose_error = degrees(prediction[:, 1:199]) - degrees(target[:, 1:199])
    pose_acceleration = (pose_error.diff(n=2, dim=0) / 2).square().mean()

    # Compare dynamics to the original HDTF video in the frozen extractor's motion space.
    real = scene["real_motion"][frames]
    pose_velocity_error = (degrees(prediction[:, 1:199]).diff(dim=0) - real[:, :3].diff(dim=0)) / 3
    expression_velocity_error = (prediction[:, 202:].diff(dim=0) - real[:, 3:].diff(dim=0)) * 50
    real_dynamics = F.smooth_l1_loss(pose_velocity_error, torch.zeros_like(pose_velocity_error))
    real_dynamics += F.smooth_l1_loss(expression_velocity_error, torch.zeros_like(expression_velocity_error))
    total = (sync + 0.30 * visual + 0.35 * motion + 0.25 * temporal + 0.12 * pose_acceleration
             + (0.18 * lip_position + 0.12 * lip_velocity) + 0.06 * real_dynamics)
    return torch.stack((total, cosine, margin, visual, motion, real_dynamics))


def train(base, data, output, manifest, steps, init_checkpoint=None, *, geometry=None):
    model = CausalMotionGRU.load_checkpoint(init_checkpoint or base / "causal_motion_gru.pt", 265)
    if model.readout.mouth is not None or model.readout.linear_mouth:
        raise ValueError("Full-motion training requires the 265-dimensional GRU readout")
    model = model.cuda()
    expert = RenderExpert(data / "external")
    training = load_scenes(base, data, geometry or output, manifest["train"])
    validation = load_scenes(base, data, geometry or output, manifest["valid"])
    if len(training) < 24 or len(validation) < 4:
        raise RuntimeError(f"Insufficient render scenes: {len(training)} train / {len(validation)} validation")
    scale = torch.cat([record["target"] for record in training]).std(0).clamp_min(0.005)
    coordinates = (torch.arange(96, device="cuda") + .5) / 96
    optimizer = torch.optim.AdamW(model.parameters(), lr=8e-5)
    rng = np.random.default_rng(302)

    def choose_offsets(record):
        offsets = np.arange(10, len(record["target"]) - 12)
        crossing = offsets % model.hop_frames >= model.hop_frames - 4
        return offsets, offsets[crossing], offsets[~crossing]

    schedules = [choose_offsets(record) for record in training]

    @torch.no_grad()
    def evaluate():
        model.eval()
        scores = torch.stack([scene_loss(model, expert, record, offset, scale, coordinates)
                              for record in validation for offset in (39, 72)]).mean(0).tolist()
        model.train()
        return scores

    fields = ["loss", "audio_cosine", "audio_margin", "face_visual", "motion", "real_dynamics"]
    report = dict(train_clips=len(training), validation_clips=len(validation), fields=fields,
                  from_scratch=False,
                  initial=evaluate(), validation=[])
    print("initial", report["initial"], flush=True)
    best = float("inf")
    best_step = 0
    for step in range(1, steps + 1):
        if step == steps * 3 // 4 + 1:
            optimizer.param_groups[0]["lr"] *= 0.25
        scene_index = int(rng.integers(len(training)))
        scene = training[scene_index]
        offsets, first, second = schedules[scene_index]
        eligible = first if step % 2 else second
        start = int(rng.choice(eligible if len(eligible) else offsets))
        scores = scene_loss(model, expert, scene, start, scale, coordinates)
        optimizer.zero_grad()
        scores[0].backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), .5, error_if_nonfinite=True)
        if step == 1:
            for name, parameter in model.named_parameters():
                if parameter.grad is None or not torch.count_nonzero(parameter.grad):
                    raise RuntimeError(f"Full-motion loss did not reach {name}")
            print("gradient_probe", norm.item(), flush=True)
        optimizer.step()
        if step % 25 and step != steps:
            continue
        values = evaluate()
        report["validation"].append(dict(step=step, values=values))
        if values[0] < best:
            best, best_step = values[0], step
            state = dict(window_frames=model.window_frames, hop_frames=model.hop_frames,
                         hidden_size=model.gru.hidden_size,
                         model={name: value.detach().cpu() for name, value in model.state_dict().items()})
            torch.save(state, output / "checkpoint.pending.pt")
            (output / "checkpoint.pending.pt").replace(output / "causal_motion_gru.pt")
        report["best_step"] = best_step
        (output / "training.json").write_text(json.dumps(report, indent=2) + "\n")
        print(step, values, "best", best_step, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "train"))
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--init-checkpoint", type=Path)
    parser.add_argument("--geometry", type=Path, help="Existing full-motion geometry run directory")
    args = parser.parse_args()
    if not 0 <= args.shard < args.shards or args.steps < 1:
        parser.error("Invalid training schedule or shard")
    manifest = json.loads((args.base / "manifest.json").read_text())
    args.output.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.manual_seed(302)
    if args.phase == "prepare":
        prepare(args.base, args.output, (manifest["train"] + manifest["valid"])[args.shard::args.shards])
    else:
        train(args.base, args.data, args.output, manifest, args.steps, args.init_checkpoint,
              geometry=args.geometry)


if __name__ == "__main__":
    main()
