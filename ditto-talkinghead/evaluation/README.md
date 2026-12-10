# FrameDitto evaluation

Run these commands from the Ditto repository in the Ditto Python environment. The dataset and run outputs are stored under `tmp/frameditto/`. Evaluator implementations and model weights are stored under `checkpoints/frameditto/`.

## Data and evaluator setup

```bash
.conda-env/bin/python -m evaluation.prepare_hdtf
.conda-env/bin/python -m evaluation.download_hdtf_full
.conda-env/bin/python -m evaluation.setup_metrics
```

The checked-in evaluation manifest contains 100 clips sampled with seed 302 from the redistribution's test list, then checked for a usable first-frame portrait. The manifest records the quality-control substitution. There is one clip per speaker identifier inferred from the filename. Each sample contains 81 frames at 25 fps with its original audio. The manifest records the source revision, video name, and inclusive frame boundaries. This is the **FrameDitto HDTF subset**. Paper score comparisons require the same clips and preprocessing.

The full-data command downloads and verifies the 400-video, 5.24 GB archive and extracts the videos under `tmp/frameditto/hdtf/full/videos/`. It also saves the redistribution's three clip lists and the dataset authors' original timestamps, crop metadata, and video URLs. Downloaded ranges and extracted files can be reused after an interruption. The full archive and extracted videos together use roughly 10.5 GB of file contents. The mirror groups its 400 files under 337 distinct identifiers from the authors' 370-entry source URL list. The downloaded `source_coverage.json` records the missing source identifiers.

Sources are listed in the [HDTF author repository](https://github.com/MRzzm/HDTF) and the [pinned HDTF redistribution](https://huggingface.co/datasets/global-optima-research/HDTF/tree/6f9ed465f761b8378c690be4f86f090634281584).

## Run the comparison

```bash
.conda-env/bin/python -m evaluation.benchmark
.conda-env/bin/python -m evaluation.score

run=tmp/frameditto/ditto_overlap_gru_hdtf100
.conda-env/bin/python -m evaluation.benchmark --profiles ditto_gru --output "$run" \
  --motion-gru-checkpoint "$run/causal_motion_gru.pt"
.conda-env/bin/python -m evaluation.score --profiles ditto_gru --results "$run"
```

Run inference on a GPU allocation with the TensorRT 8.6 runtime and cuDNN 8 library available on `LD_LIBRARY_PATH`. Use the same GPU, model checkpoint, and resolutions for all compared profiles. The benchmark defaults to the local TensorRT checkpoint and online config. For a short run, pass `--limit 1 --paced-count 1` to the benchmark and `--limit 1` to the scorer. Existing complete results are reused. Pass `--overwrite` to rerun a result, for example after editing the pipeline.

| Profile | HuBERT blocks | MotionDiT hop | DDIM steps |
| --- | --- | ---: | ---: |
| `ditto` | `(3,5,2)` | 10 frames | 10 |
| `ditto_gru` | `(3,5,2)` | 10 frames | 10 |

The `ditto` profile uses next-window fusion. The `ditto_gru` profile reads the current 80-frame motion window, aligns the overlapping predictions with emitted motion, and applies a causal residual to the 10 new frames. The first ground-truth frame provides the reference portrait and the original audio drives both profiles. The renderer is capped at 512 pixels on its longest side. The benchmark saves aligned MP4s and measures pitch, yaw, and roll before stitching.

## Metric protocol

| Metric | Measurement |
| --- | --- |
| SDK FFD | Real-time audio replay start to first rendered frame callback. Portrait registration and history initialization are recorded as setup time. The model is already loaded. |
| SDK RTF | Replay without input pacing, elapsed time to the last scored frame divided by the clip duration. |
| SDK delay P50/P90 | Difference between each rendered callback and that frame's audio timestamp during paced replay. By default the first 10 clips get paced timing. |
| Pose acceleration and velocity | RMS over pitch, yaw, and roll. Acceleration measures frame-to-frame instability. Velocity helps identify excessive suppression of head motion. |
| Sync-C, Sync-D and offset | Original SyncNet v2 weights and distance calculation. Ditto's face detector supplies the face track using a detection every four frames, with interpolation and median filtering. |
| CSIM | Cosine similarity of ArcFace embeddings of eight generated frames to the first reference frame. |
| FID | TensorFlow-compatible Inception features from eight evenly sampled RGB frames per clip. |
| FVD | Kinetics I3D features from four 16-frame RGB windows per clip. |

SDK timing covers audio arrival at the local SDK through rendered output. WebSocket transfer, browser decoding and presentation, and MP4 encoding are outside this measurement. Aggregate timing values are averages over the clips measured for each timing field. The scorer writes matched per-clip rows to `metrics_per_clip.csv` and aggregate values to `metrics_summary.json`. Limited runs add a count suffix. FID and FVD depend on sample count and preprocessing, so use the same manifest and sampling protocol for each comparison.

[Ditto metrics](https://arxiv.org/html/2411.19509#S4) · [SyncNet](https://github.com/joonson/syncnet_python) · [torch-fidelity](https://github.com/toshas/torch-fidelity/tree/v0.3.0) · [I3D detector](https://github.com/universome/stylegan-v/blob/master/src/metrics/frechet_video_distance.py) · [InsightFace](https://github.com/deepinsight/insightface)
