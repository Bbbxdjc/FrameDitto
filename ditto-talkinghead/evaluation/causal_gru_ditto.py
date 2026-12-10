"""Collect paired GRU targets from the stock Ditto online TensorRT profile."""
import argparse
import copy
from functools import partial
import hashlib
from pathlib import Path

import cv2
import numpy as np
import torch

from core.atomic_components.audio2motion import Audio2Motion
from core.atomic_components.avatar_registrar import AvatarRegistrar
from core.atomic_components.cfg import parse_cfg
from core.atomic_components.condition_handler import ConditionHandler
from core.atomic_components.wav2feat import Wav2Feat
from evaluation.benchmark import PROFILES, SAMPLES_PER_FRAME
from evaluation.causal_gru_hdtf import audio_for, portrait, split_data, train_model


CFG = "checkpoints/ditto_cfg/v0.4_hubert_cfg_trt_online.pkl"
DATA_ROOT = "checkpoints/ditto_trt_Ampere_Plus"


def streamed_features(wav, audio, count, profile):
    left, new, _ = profile.chunks
    samples = SAMPLES_PER_FRAME
    size = sum(profile.chunks) * samples + 80
    lead = left * samples
    tail = max(0, (count - new) * samples + size - lead - len(audio))
    audio = np.pad(audio, (lead, tail))
    return np.concatenate([
        wav(audio[index:index + size], chunksize=profile.chunks)
        for index in range(0, count * samples, new * samples)
    ])


class MotionPairs:
    def __init__(self, profile=PROFILES["ditto"]):
        self.profile = profile
        registrar_cfg, condition_cfg, motion_cfg, *_, wav_cfg, self.options = parse_cfg(CFG, DATA_ROOT)
        registrar = AvatarRegistrar(**registrar_cfg)
        registrar.source2info._get_f3d = lambda _: None
        crop_keys = ("crop_scale", "crop_vx_ratio", "crop_vy_ratio", "crop_flag_do_rot")
        self.registrar = partial(registrar, **{key: self.options[key] for key in crop_keys})
        self.current = Audio2Motion(motion_cfg)
        self.fused = copy.copy(self.current)
        self.condition = ConditionHandler(**condition_cfg)
        self.wav = Wav2Feat(**wav_cfg)
        self.padding = self.wav.wav2feat(np.zeros(profile.overlap * SAMPLES_PER_FRAME, dtype=np.float32))
        self.hop = self.current.lmdm.seq_frames - profile.overlap
        assert self.hop % profile.chunks[1] == 0

    def collect(self, item, directory, *, fused_input=False):
        output = directory / (item["id"] + ".npz")
        if output.is_file():
            with np.load(output) as pair:
                if "windows" in pair:
                    return "cached"
        audio = audio_for(item)
        source = portrait(item, output.with_suffix(".png"), self.registrar)
        options = self.options
        self.condition.setup(source, options.get("emo", 4),
                             eye_f0_mode=options.get("eye_f0_mode", False),
                             ch_info=options.get("ch_info"))
        seed = int.from_bytes(hashlib.sha256(item["id"].encode()).digest()[:4], "little")
        np.random.seed(seed)
        self.current.lmdm.sampling_timesteps = None
        for engine, blend in ((self.current, False), (self.fused, True)):
            engine.setup(
                self.condition.x_s_info_0, overlap_v2=self.profile.overlap, sampling_timesteps=self.profile.steps,
                online_mode=True, blend_overlap=blend, fix_kp_cond=options.get("fix_kp_cond", 0),
                fix_kp_cond_dim=options.get("fix_kp_cond_dim"),
                smo_k_d=options.get("smo_k_d", 3),
                v_min_max_for_clip=options.get("v_min_max_for_clip"),
            )
        hop = self.hop
        frames = item["frames"]
        padded_frames = (frames + hop - 1) // hop * hop
        features = np.concatenate((self.padding, streamed_features(self.wav, audio, padded_frames + hop, self.profile)))
        raw_motion = None
        fused_motion = None
        fused_tail = []
        windows = []
        for start in range(0, padded_frames + hop, hop):
            end = start + self.current.seq_frames
            cond = self.condition(features[start:end], start - self.profile.overlap)[None]
            if not fused_input and start < padded_frames:
                state = np.random.get_state()
                raw_motion, window = self.current(cond, raw_motion, return_window=True)
                windows.append(window[0].copy())
                np.random.set_state(state)
            fused_motion = self.fused(cond, fused_motion)
            if start:
                fused_tail.append(fused_motion[0, -2 * hop:-hop].copy())
                if fused_input:
                    start_frame = fused_motion.shape[1] - 2 * hop
                    windows.append(self.fused.finalized_window(fused_motion, start_frame)[0].copy())
        raw = np.concatenate([window[-hop:] for window in windows])[:frames]
        target = np.concatenate(fused_tail)[:frames]
        if raw.shape != (frames, 265) or target.shape != raw.shape or not (
            np.isfinite(raw).all() and np.isfinite(target).all()
        ):
            raise RuntimeError(f"Invalid motion pair for {item['id']}")
        pending = output.with_suffix(".pending.npz")
        windows = np.stack(windows)
        if not np.isfinite(windows).all():
            raise RuntimeError(f"Invalid DiT windows for {item['id']}")
        np.savez(pending, raw=raw, target=target, windows=windows)
        pending.replace(output)
        return f"{frames} frames"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("split", "collect", "train"))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--profile", choices=("ditto", "frame80"), default="ditto")
    parser.add_argument("--fused-input", action="store_true",
                        help="Use finalized fused motion windows as GRU inputs")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = split_data(args.output, 64, 10, 6)
    profile = PROFILES[args.profile]
    if args.phase == "split":
        return
    if args.phase == "train":
        train_model(args.output, manifest, args.threads, overlap_frames=profile.overlap, device=args.device)
        return
    cv2.setNumThreads(1)
    torch.set_num_threads(args.threads)
    sampler = MotionPairs(profile)
    directory = args.output / "pairs"
    directory.mkdir(exist_ok=True)
    items = manifest["train"] + manifest["valid"]
    items = items[args.shard::args.shards]
    for index, item in enumerate(items, 1):
        try:
            result = sampler.collect(item, directory, fused_input=args.fused_input)
        except ValueError as error:
            result = f"skipped: {error}"
        print(f"{index}/{len(items)} {item['id']} {result}", flush=True)


if __name__ == "__main__":
    main()
