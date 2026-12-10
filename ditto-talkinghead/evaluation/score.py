"""Score matched reference and generated clips with local evaluation weights."""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np
from scipy.linalg import svdvals
from scipy.ndimage import median_filter
import torch

from evaluation.benchmark import FFMPEG, FPS, PROFILES, SAMPLE_RATE, SAMPLES_PER_FRAME
from evaluation.setup_metrics import METRICS_ROOT

ARCFACE_POINTS = np.float32([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
                           [41.5493, 92.3655], [70.7299, 92.2041]])


def read_video(path):
    capture = cv2.VideoCapture(str(path))
    frames = []
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            frames.append(frame)
    finally:
        capture.release()
    if abs(fps - FPS) > 0.01 or len(frames) < 16:
        raise ValueError(f"Expected at least 16 frames at 25 fps: {path}")
    return np.stack(frames)


class ClipScorer:
    def __init__(self, device):
        import onnxruntime as ort

        for name in ("syncnet", "speech_features", "torch_fidelity"):
            sys.path.insert(0, str(METRICS_ROOT / "vendor" / name))
        from SyncNetInstance import calc_pdist
        from SyncNetModel import S
        from python_speech_features import mfcc
        from torch_fidelity.feature_extractor_inceptionv3 import FeatureExtractorInceptionV3
        from core.aux_models.insightface_det import InsightFaceDet

        self.device = device
        self.calc_pdist = calc_pdist
        self.mfcc = mfcc
        self.syncnet = S().to(device).eval()
        sync_state = torch.load(METRICS_ROOT / "syncnet_v2.model", map_location="cpu", weights_only=True)
        self.syncnet.load_state_dict(sync_state)
        self.inception = FeatureExtractorInceptionV3(
            "inception-v3-compat", ["2048"], str(METRICS_ROOT / "inception.pth")).to(device).eval()
        self.i3d = torch.jit.load(str(METRICS_ROOT / "i3d_torchscript.pt"), map_location=device).eval()
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        options.log_severity_level = 3
        self.arcface = ort.InferenceSession(str(METRICS_ROOT / "w600k_mbf.onnx"),
                                            sess_options=options, providers=["CPUExecutionProvider"])
        self.face_detect = InsightFaceDet("checkpoints/ditto_pytorch/aux_models/det_10g.onnx",
                                           device="cpu", sess_options=options)

    def face_track(self, frames):
        positions = sorted(set(range(0, len(frames), 4)) | {len(frames) - 1})
        found, boxes, points = [], [], []
        for index in positions:
            det, landmarks = self.face_detect(frames[index], max_num=1)
            if len(det) and landmarks is not None:
                found.append(index)
                boxes.append(det[0, :4])
                points.append(landmarks[0].reshape(10))
        if 2 * len(found) < len(positions):
            raise ValueError(f"Detected a primary face at only {len(found)}/{len(positions)} keyframes")
        full = np.arange(len(frames))
        coords = np.column_stack([np.interp(full, found, axis) for axis in np.asarray(boxes).T])
        landmarks = np.column_stack([np.interp(full, found, axis) for axis in np.asarray(points).T])
        return coords, landmarks.reshape(-1, 5, 2).astype(np.float32)

    def identity_features(self, frames, landmarks):
        blobs = []
        for frame, points in zip(frames, landmarks):
            affine, _ = cv2.estimateAffinePartial2D(points, ARCFACE_POINTS, method=cv2.LMEDS)
            if affine is None:
                raise ValueError("Could not align the five-point ArcFace crop")
            blobs.append(cv2.warpAffine(frame, affine, (112, 112)))
        inputs = cv2.dnn.blobFromImages(blobs, 1 / 127.5, (112, 112), (127.5,) * 3, swapRB=True)
        model_input = self.arcface.get_inputs()[0]
        batch_size = model_input.shape[0]
        if isinstance(batch_size, int):
            if batch_size != 1:
                raise ValueError(f"Unexpected fixed ArcFace batch size {batch_size}")
            embeddings = np.concatenate([self.arcface.run(None, {model_input.name: sample[None]})[0]
                                         for sample in inputs])
        else:
            embeddings = self.arcface.run(None, {model_input.name: inputs})[0]
        return embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)

    def sync_scores(self, frames, boxes, path):
        raw_audio = subprocess.run(
            [FFMPEG, "-v", "error", "-i", str(path), "-map", "0:a:0", "-ac", "1", "-ar",
             str(SAMPLE_RATE), "-f", "s16le", "-"],
            check=True, stdout=subprocess.PIPE,
        ).stdout
        audio = np.frombuffer(raw_audio, dtype="<i2")
        count = min(len(frames), len(audio) // SAMPLES_PER_FRAME) - 5
        if count < 11:
            raise ValueError(f"Too few synchronized windows to score {path}")
        features = self.mfcc(audio, samplerate=SAMPLE_RATE).T
        centers = (boxes[:, :2] + boxes[:, 2:]) / 2
        radii = (boxes[:, 2:] - boxes[:, :2]).max(axis=1) / 2
        center_size = median_filter(np.column_stack([centers, radii]), size=(13, 1), mode="nearest")
        crops = []
        corners = np.float32([[0, 0], [224, 0], [0, 224]])
        for frame, (x, y, radius) in zip(frames, center_size):
            left, top = x - 1.4 * radius, y - radius
            side = 2.8 * radius
            region = np.float32([[left, top], [left + side, top], [left, top + side]])
            affine = cv2.getAffineTransform(region, corners)
            crops.append(cv2.warpAffine(frame, affine, (224, 224), borderValue=(110, 110, 110)))
        images = np.asarray(crops)
        vision, speech = [], []
        for start in range(0, count, 16):
            indices = range(start, min(start + 16, count))
            windows = np.stack([images[i:i + 5] for i in indices])
            lip = torch.from_numpy(windows).permute(0, 4, 1, 2, 3).float().to(self.device)
            audio_windows = np.stack([features[:, i * 4:i * 4 + 20] for i in indices])
            sound = torch.from_numpy(audio_windows[:, None]).float().to(self.device)
            vision.append(self.syncnet.forward_lip(lip).cpu())
            speech.append(self.syncnet.forward_aud(sound).cpu())
        distances = self.calc_pdist(torch.cat(vision), torch.cat(speech), vshift=10)
        mean = torch.stack(distances).mean(dim=0)
        distance, offset = mean.min(dim=0)
        return np.array([float(mean.median() - distance), float(distance), 10 - offset.item()])

    @torch.inference_mode()
    def features(self, path):
        frames = read_video(path)
        boxes, landmarks = self.face_track(frames)
        indices = np.linspace(0, len(frames) - 1, 8, dtype=int)
        chosen = frames[indices]
        identities = self.identity_features(chosen, landmarks[indices])
        rgb_frames = np.ascontiguousarray(chosen[..., ::-1])
        image_input = torch.from_numpy(rgb_frames).permute(0, 3, 1, 2).to(self.device)
        fid, = self.inception(image_input)

        starts = np.linspace(0, len(frames) - 16, 4, dtype=int)
        sequences = np.stack([frames[start:start + 16, :, :, ::-1] for start in starts])
        video_input = torch.from_numpy(sequences).permute(0, 4, 1, 2, 3).to(self.device)
        fvd = self.i3d(video_input.contiguous(), rescale=True, resize=True, return_features=True)
        return dict(fid=fid.cpu().numpy(), fvd=fvd.cpu().numpy(), identity=identities,
                    sync=self.sync_scores(frames, boxes, path))


def frechet(first, second, unbiased):
    # The singular values of the cross-Gram matrix are the square roots of the
    # nonzero eigenvalues of the product of the two feature covariances.
    first, second = first.astype(np.float64), second.astype(np.float64)
    center_first, center_second = first.mean(axis=0), second.mean(axis=0)
    norm_first = (first - center_first) / np.sqrt(len(first) - int(unbiased))
    norm_second = (second - center_second) / np.sqrt(len(second) - int(unbiased))
    cross = norm_first @ norm_second.T
    distance = (np.sum((center_first - center_second)**2) + np.sum(norm_first**2)
                + np.sum(norm_second**2) - 2 * np.sum(svdvals(cross)))
    return max(0.0, float(distance))


def load_features(scorer, path, cache, overwrite):
    if not overwrite and cache.is_file() and cache.stat().st_mtime >= path.stat().st_mtime:
        with np.load(cache) as stored:
            return dict(stored)
    values = scorer.features(path)
    cache.parent.mkdir(parents=True, exist_ok=True)
    temporary = cache.with_suffix(".pending.npz")
    np.savez(temporary, **values)
    temporary.replace(cache)
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("tmp/frameditto/hdtf/manifest.json"))
    parser.add_argument("--results", type=Path, default=Path("tmp/frameditto/results"))
    parser.add_argument("--profiles", choices=PROFILES, nargs="+", default=["ditto"])
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("limit must be positive")

    cv2.setNumThreads(2)
    torch.set_num_threads(2)
    clips = json.loads(args.manifest.read_text())["clips"][:args.limit]
    for clip in clips:
        for profile in args.profiles:
            directory = args.results / profile / clip["id"]
            for filename in ("video.mp4", "timing.json"):
                path = directory / filename
                if not path.is_file():
                    raise FileNotFoundError(f"Missing generated result {path}; run the benchmark first")

    scorer = ClipScorer(args.device)
    all_features = {name: {"fid": [], "fvd": []} for name in ["reference", *args.profiles]}
    rows = []
    for index, clip in enumerate(clips, 1):
        clip_id = clip["id"]
        original = args.manifest.parent / clip["video"]
        for name in all_features:
            directory = args.results / name / clip_id
            path = original if name == "reference" else directory / "video.mp4"
            values = load_features(scorer, path, directory / "features.npz", args.overwrite)
            for metric, features in all_features[name].items():
                features.append(values[metric])
            sync_c, sync_d, offset = values["sync"].tolist()
            row = dict(clip_id=clip_id, profile=name, sync_c=sync_c, sync_d=sync_d, sync_offset_frames=offset)
            if name == "reference":
                reference_identity = values["identity"][0]
            else:
                row["csim"] = float(np.mean(values["identity"] @ reference_identity))
                row.update(json.loads((directory / "timing.json").read_text()))
            rows.append(row)
        if index == 1 or index % 10 == 0 or index == len(clips):
            print(f"Scored matched clips {index}/{len(clips)}", flush=True)

    summary = {}
    for name in all_features:
        subset = [row for row in rows if row["profile"] == name]
        keys = set().union(*(row.keys() for row in subset)) - {"profile", "clip_id"}
        summary[name] = {key: float(np.mean([row[key] for row in subset if key in row]))
                         for key in sorted(keys)}
        summary[name]["n_clips"] = len(subset)
        summary[name]["n_timed_clips"] = sum("sdk_ffd_ms" in row for row in subset)
        if name != "reference":
            for metric in ("fid", "fvd"):
                summary[name][metric] = frechet(np.concatenate(all_features["reference"][metric]),
                                                np.concatenate(all_features[name][metric]),
                                                unbiased=(metric == "fid"))

    fields = ["clip_id", "profile"] + sorted(set().union(*(row.keys() for row in rows)) - {"clip_id", "profile"})
    suffix = "" if args.limit is None else f"_{len(clips)}"
    with (args.results / f"metrics_per_clip{suffix}.csv").open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    (args.results / f"metrics_summary{suffix}.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
