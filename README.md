# FrameDitto

FrameDitto compares a CPU mouth-animation baseline (C0) with GPU-based Ditto and Frame80. The live preview drives both views with the same portrait and microphone.

## Install

On Linux x86-64 with Conda, a C compiler, and a compatible NVIDIA GPU, run from the repository root:

```bash
bash install.sh --demo-only
```

This installs the runtime and official TensorRT weights. For training, run `bash install.sh` to also download the full HDTF dataset and official PyTorch and ONNX weights.

## Inference

For the CPU browser demo, run `python3 -m http.server 8000 --bind 127.0.0.1` from the repository root and open `http://localhost:8000/web/classical/`.

For the GPU comparison, start the service and open `http://localhost:7860/integration/`:

```bash
cd ditto-talkinghead
source tmp/frameditto/runtime/activate.sh
.conda-env/bin/python realtime_web.py --profile ditto
```

### Frame80 + GRU with TensorRT

Use a matching prebuilt engine or build one on the target GPU with TensorRT 8.6.1. The prebuilt files use build 8.6.1.6.

| Tested GPU | Engine |
| --- | --- |
| NVIDIA L20 (SM 8.9) | `frame80_mixed_distilled_trt8.6.1.6_sm89_l20.engine` |
| NVIDIA TITAN RTX (SM 7.5) | `frame80_mixed_distilled_trt8.6.1.6_sm75_titan_rtx.engine` |

**Build.** Put the project GRU checkpoint at `checkpoints/frameditto/frame80_gru_mixed_distilled.pt`. Download [the official MotionDiT weights](https://huggingface.co/digital-avatar/ditto-talkinghead/blob/e4a2f60328ee7c32af585ac4b3cce299e4c8e254/ditto_pytorch/models/lmdm_v0.4_hubert.pth) to the path below if you used `--demo-only`. Run from `ditto-talkinghead/` with the runtime loaded:

```bash
.conda-env/bin/python -m scripts.export_frame80_motion \
  --dit checkpoints/ditto_pytorch/models/lmdm_v0.4_hubert.pth \
  --gru checkpoints/frameditto/frame80_gru_mixed_distilled.pt \
  --engine checkpoints/frameditto/frame80_local.engine
```

If your GPU cannot use the official base engines, as on TITAN RTX, get [Ditto's ONNX files and plugin](https://huggingface.co/digital-avatar/ditto-talkinghead/tree/e4a2f60328ee7c32af585ac4b3cce299e4c8e254/ditto_onnx) in `checkpoints/ditto_onnx/` and build the base engines:

```bash
PATH="$PWD/.conda-env/bin:$PATH" .conda-env/bin/python -m scripts.cvt_onnx_to_trt \
  --onnx_dir checkpoints/ditto_onnx --trt_dir checkpoints/ditto_trt_local
```

**Run.** Point `--frame80-motion-engine` at your chosen file and `--data-root` at the base engines for your GPU.

```bash
.conda-env/bin/python realtime_web.py --profile frame80_gru \
  --frame80-motion-engine checkpoints/frameditto/frame80_local.engine \
  --data-root checkpoints/ditto_trt_Ampere_Plus --gpu-render --fixed-motion-reference
```

Use `checkpoints/ditto_trt_local` if you built the base engines. Omit `--fixed-motion-reference` to run without Anchor using the same engine.

## Train

The checked-in training pipeline collects Ditto motion targets and trains a Frame80 GRU on HDTF. After the full install, run from `ditto-talkinghead/` with the runtime loaded on a GPU that can use the official base engines:

```bash
run=tmp/frameditto/frame80_gru_hdtf
.conda-env/bin/python -m evaluation.causal_gru_ditto collect --profile frame80 --output "$run"
.conda-env/bin/python -m evaluation.causal_gru_ditto train --profile frame80 --output "$run"
```

The output is `$run/causal_motion_gru.pt`. Use it as `--gru` in the export command. The release checkpoint was trained on HDTF and TalkVid. The mixed-data recipe is outside this repository.

## Test

Run `bash install.sh --no-full-hdtf` from the repository root to get the HDTF100 clips and evaluation weights. From `ditto-talkinghead/`, run a one-clip GPU smoke test:

```bash
source tmp/frameditto/runtime/activate.sh
.conda-env/bin/python -m evaluation.benchmark --profiles ditto \
  --limit 1 --paced-count 1 --output tmp/frameditto/smoke
```

For all 100 clips, run inference and scoring:

```bash
results=tmp/frameditto/hdtf100_results
.conda-env/bin/python -m evaluation.benchmark --profiles ditto --output "$results"
.conda-env/bin/python -m evaluation.score --profiles ditto --results "$results"
```

The scorer writes `metrics_summary.json` and `metrics_per_clip.csv` under `$results`. See the [evaluation guide](ditto-talkinghead/evaluation/README.md) for profile options and metric definitions.

## License

FrameDitto source code is licensed under [Apache 2.0](LICENSE). The bundled Ditto code retains its [upstream license](ditto-talkinghead/LICENSE). Model weights and datasets follow the terms of their respective distributions.
