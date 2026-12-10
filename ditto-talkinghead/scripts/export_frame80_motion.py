"""Build the local 1-step DiT and 2-frame causal GRU as one TensorRT engine."""
import argparse
import importlib.util
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn
from torch.onnx._internal import onnx_proto_utils

from core.models.causal_motion_gru import CausalMotionGRU
from core.models.modules.LMDM import LMDM
from core.atomic_components.cfg import load_pkl
from core.utils.tensorrt_utils import trt


class Frame80Motion(nn.Module):
    def __init__(self, dit, gru):
        super().__init__()
        self.dit = dit
        self.gru = gru
        self.register_buffer("time", torch.tensor([999], dtype=torch.long))

    def forward(self, noise, source, audio, hidden, history, mask):
        _, raw = self.dit(noise, source, audio, self.time)
        prefix = raw[:, :78]
        diff = history - prefix
        history_pose = history[:, :, 1:199].reshape(1, 78, 3, 66).softmax(-1)
        prefix_pose = prefix[:, :, 1:199].reshape(1, 78, 3, 66).softmax(-1)
        angles = ((history_pose - prefix_pose) * self.gru.angle_bins).sum(-1) / 10
        count = mask.sum(1).clamp_min(1)
        recent = mask[:, -2:]
        recent_count = recent.sum(1).clamp_min(1)
        context = self.gru.overlap_projection(torch.cat((
            (diff * mask).sum(1) / count, (diff[:, -2:] * recent).sum(1) / recent_count,
            (angles * mask).sum(1) / count, (angles[:, -2:] * recent).sum(1) / recent_count,
        ), -1)) * mask[:, -1]
        new = raw[:, -2:]
        encoded, next_hidden = self.gru.gru(torch.cat((new, context[:, None].expand(-1, 2, -1)), -1), hidden)
        output, _ = self.gru.readout(new, encoded)
        next_history = torch.cat((history[:, 2:], output), 1)
        next_mask = torch.cat((mask[:, 2:], torch.ones_like(mask[:, :2])), 1)
        return raw, output, next_hidden, next_history, next_mask


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dit", type=Path, required=True)
    parser.add_argument("--gru", type=Path, required=True)
    parser.add_argument("--engine", type=Path, required=True)
    parser.add_argument("--cfg-pkl", type=Path, default=Path("checkpoints/ditto_cfg/v0.4_hubert_cfg_trt_online.pkl"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.backends.mha.set_fastpath_enabled(False)
    audio_dim = load_pkl(args.cfg_pkl)["audio2motion_cfg"]["audio_feat_dim"]
    dit = LMDM(device="cpu", audio_feat_dim=audio_dim).load_model(args.dit)
    gru = CausalMotionGRU.load_checkpoint(args.gru, 265)
    if (gru.window_frames, gru.hop_frames, gru.gru.hidden_size) != (80, 2, 128):
        parser.error("Expected an 80-frame, 2-frame-hop GRU with hidden size 128")
    if gru.readout.mouth is not None or gru.readout.linear_mouth:
        parser.error("Expected a full-motion readout")
    model = Frame80Motion(dit, gru).eval()
    names = ("noise", "source", "audio", "hidden", "history", "mask")
    shapes = ((1, 80, 265), (1, 265), (1, 80, audio_dim), (1, 1, 128), (1, 78, 265), (1, 78, 1))
    options = dict(input_names=names, output_names=("raw", "motion", "next_hidden", "next_history", "next_mask"),
                   opset_version=17, dynamo=False)
    onnx_path = args.engine.with_suffix(".onnx")
    export_args = (model, tuple(torch.zeros(shape) for shape in shapes), str(onnx_path))
    with torch.inference_mode():
        if importlib.util.find_spec("onnx") is None:
            # This export contains standard operators and no ONNX Script functions.
            with patch.object(onnx_proto_utils, "_add_onnxscript_fn", lambda graph, _: graph):
                torch.onnx.export(*export_args, **options)
        else:
            torch.onnx.export(*export_args, **options)
    print("ONNX exported", flush=True)

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser_trt = trt.OnnxParser(network, logger)
    if not parser_trt.parse(onnx_path.read_bytes()):
        raise RuntimeError("\n".join(str(parser_trt.get_error(i)) for i in range(parser_trt.num_errors)))
    config = builder.create_builder_config()
    config.clear_flag(trt.BuilderFlag.TF32)
    config.builder_optimization_level = 3
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1024 << 20)
    engine = builder.build_serialized_network(network, config)
    if engine is None:
        raise RuntimeError("TensorRT build failed")
    temporary = args.engine.with_suffix(".pending")
    temporary.write_bytes(bytes(engine))
    temporary.replace(args.engine)
    print(f"Built {args.engine}", flush=True)


if __name__ == "__main__":
    main()
