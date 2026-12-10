"""Stateful TensorRT runner for the 1-step DiT and causal 2-frame GRU."""

import numpy as np

from core.utils.tensorrt_utils import TRTWrapper, checkCudaErrors, cudart


class Frame80MotionEngine:
    seq_frames = 80
    motion_feat_dim = 265
    STATE = {
        "hidden": (1, 1, 128),
        "history": (1, 78, 265),
        "mask": (1, 78, 1),
    }

    def __init__(self, path):
        self.model = TRTWrapper(str(path))
        self.state_pointers = {}
        self.reset_pending = True

    def setup(self, sampling_timesteps):
        if sampling_timesteps != 1:
            raise ValueError("The combined motion engine requires one DiT step")
        self.reset_pending = True

    def __call__(self, source, audio):
        inputs = {
            "noise": np.random.randn(1, 80, 265).astype(np.float32),
            "source": np.ascontiguousarray(source, dtype=np.float32),
            "audio": np.ascontiguousarray(audio, dtype=np.float32),
        }
        model = self.model
        if not self.state_pointers:
            model.setup({**inputs, **{name: np.zeros(shape, dtype=np.float32) for name, shape in self.STATE.items()}})
            self.state_pointers = {
                name: (model.buffer[name][1], model.buffer[f"next_{name}"][1])
                for name in self.STATE
            }
        for name, (old, new) in self.state_pointers.items():
            if self.reset_pending:
                checkCudaErrors(cudart.cudaMemset(old, 0, model.buffer[name][2]))
            if not model.context.set_tensor_address(name, old):
                raise RuntimeError(f"Could not bind motion state {name}")
            if not model.context.set_tensor_address(f"next_{name}", new):
                raise RuntimeError(f"Could not bind next motion state {name}")

        for name, value in inputs.items():
            _, pointer, size = model.buffer[name]
            if value.nbytes != size:
                raise ValueError(f"Unexpected input size for {name}: {value.shape}")
            checkCudaErrors(cudart.cudaMemcpy(pointer, value.ctypes.data, size,
                                             cudart.cudaMemcpyKind.cudaMemcpyHostToDevice))
        if not model.context.execute_async_v3(0):
            raise RuntimeError("Combined motion inference failed")
        for name in ("raw", "motion"):
            host, pointer, size = model.buffer[name]
            checkCudaErrors(cudart.cudaMemcpy(host.ctypes.data, pointer, size,
                                             cudart.cudaMemcpyKind.cudaMemcpyDeviceToHost))
        self.state_pointers = {name: (new, old) for name, (old, new) in self.state_pointers.items()}
        self.reset_pending = False
        return model.buffer["raw"][0].copy(), model.buffer["motion"][0].copy()
