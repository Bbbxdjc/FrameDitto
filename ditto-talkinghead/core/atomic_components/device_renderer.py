"""TensorRT warp and decoder with device-resident portrait compositing."""

import cv2
import numpy as np
import torch
from torch.nn.functional import grid_sample

from core.utils.tensorrt_utils import checkCudaErrors, cudart


class DeviceRenderer:
    def __init__(self, warp, decoder, mask):
        if warp.model_type != "tensorrt" or decoder.model_type != "tensorrt":
            raise ValueError("Device rendering requires TensorRT warp and decoder")
        self.warp = warp.model
        self.decoder = decoder.model
        self.mask_template = mask
        self.decoded = None

    def _upload(self, name, value):
        host, pointer, size = self.warp.buffer[name]
        value = np.ascontiguousarray(value, dtype=host.dtype)
        if value.nbytes != size:
            raise ValueError(f"Unexpected warp input shape for {name}: {value.shape}")
        checkCudaErrors(cudart.cudaMemcpy(pointer, value.ctypes.data, size,
                                          cudart.cudaMemcpyKind.cudaMemcpyHostToDevice))

    @torch.inference_mode()
    def setup(self, source_info):
        self.source_info = source_info
        self.source_index = None
        points = np.zeros((1, 21, 3), dtype=np.float32)
        if self.decoded is None:
            self.warp.setup({"feature_3d": source_info["f_s_lst"][0], "kp_source": points, "kp_driving": points})
            feature, pointer, _ = self.warp.buffer["out"]
            self.decoder.setup({"feature": feature})
            decoder_input = self.decoder.buffer["feature"][0]
            if feature.shape != decoder_input.shape or feature.dtype != decoder_input.dtype:
                raise ValueError("Warp output does not match the decoder input")
            if not self.decoder.context.set_tensor_address("feature", pointer):
                raise RuntimeError("Could not link the warp output to the decoder")
            output = self.decoder.buffer["output"][0]
            if output.dtype != np.float32 or output.shape[:2] != (1, 3):
                raise ValueError("Expected FP32 NCHW decoder output")
            self.decoded = torch.empty(output.shape, dtype=torch.float32, device="cuda")
            if not self.decoder.context.set_tensor_address("output", self.decoded.data_ptr()):
                raise RuntimeError("Could not bind the decoder output")
        self(0, points, points)

    def _prepare_source(self, index):
        source = self.source_info
        image = source["img_rgb_lst"][index]
        affine = cv2.invertAffineTransform(source["M_c2o_lst"][index][:2])
        height, width = image.shape[:2]
        x, y = np.arange(width)[None], np.arange(height)[:, None]
        coordinates = []
        for scale, cross, shift in affine:
            # Match OpenCV's affine and bilinear interpolation rounding.
            row = np.rint((cross * y + shift) * 1024).astype(np.int64) + 16
            column = np.rint(scale * x * 1024).astype(np.int64)
            coordinates.append(((row + column) >> 5).astype(np.float32) / 32)
        crop_height, crop_width = self.mask_template.shape
        if self.decoded.shape[-2:] != (crop_height, crop_width):
            raise ValueError("Decoder output does not match the pasteback mask")
        dims = np.asarray((crop_width, crop_height), dtype=np.float32)
        grid = ((np.stack(coordinates, -1) + .5) / dims) * 2 - 1
        self.grid = torch.from_numpy(grid[None]).cuda()
        image = torch.from_numpy(np.ascontiguousarray(image)).cuda()
        mask = torch.from_numpy(np.ascontiguousarray(self.mask_template[None, None])).cuda()
        self.mask = grid_sample(mask, self.grid, align_corners=False)[0, 0, :, :, None].clamp_(0, 1)
        self.background = (1 - self.mask) * image
        self.warped = torch.empty((1, 3, height, width), dtype=torch.float32, device="cuda")
        self.rgb = torch.empty((height, width, 3), dtype=torch.uint8, device="cuda")
        self._upload("feature_3d", source["f_s_lst"][index])
        self.source_index = index

    @torch.inference_mode()
    def __call__(self, index, keypoints, driven):
        with torch.cuda.stream(torch.cuda.default_stream()):
            if self.source_index != index:
                self._prepare_source(index)
            self._upload("kp_source", keypoints)
            self._upload("kp_driving", driven)
            if not self.warp.context.execute_async_v3(0) or not self.decoder.context.execute_async_v3(0):
                raise RuntimeError("Device rendering failed")
            self.decoded.clamp_(0, 1).mul_(255)
            torch.ops.aten.grid_sampler_2d.out(self.decoded, self.grid, 0, 0, False, out=self.warped)
            pixels = self.warped[0].permute(1, 2, 0)
            pixels.mul_(self.mask).add_(self.background).clamp_(0, 255)
            self.rgb.copy_(pixels)
            return self.rgb.cpu().numpy()
