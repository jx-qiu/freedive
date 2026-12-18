"""Compare CUDA image preparation with vLLM's CPU reference without loading weights."""
import argparse
import json
import os
from pathlib import Path
from statistics import median
from time import perf_counter

from PIL import Image
import torch

from vllm.models.deepseek_v4.common.vision import get_vision_cos_sin
from vllm.models.deepseek_v41.common.mm_preprocess import (
    DeepseekV4VLImageProcessor, image_token_types,
)
from vllm.models.deepseek_v41.common.vl_cudagraph import DeepseekV4VLEncoderCudaGraphMixin
from vllm.transformers_utils.configs.deepseek_v41 import DeepseekV41Config

from gateway.preprocess import ImageProcessor
from gateway.tower import Tower, _positions


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="local DeepSeek checkpoint directory")
    args = parser.parse_args()
    cfg = DeepseekV41Config(**json.loads((args.model / "config.json").read_text()))
    device = torch.device("cuda", int(os.getenv("FREEDIVE_VISION_DEVICE", "0")))
    torch.cuda.set_device(device)
    torch.manual_seed(0)
    reference = DeepseekV4VLImageProcessor(cfg)
    processor = ImageProcessor(cfg, device)
    # Synthetic weights suffice to verify exact delimiter positions.
    tower = Tower.__new__(Tower)
    delimiters = torch.randn(3, 64, dtype=torch.bfloat16, device=device)
    tower.image_start, tower.image_newline, tower.image_end = delimiters
    dim = cfg.vision_dim // cfg.vision_n_heads // 2

    for width, height in [(37, 29), (163, 100), (800, 600), (1536, 998), (928, 1650),
                          (1650, 928), (2560, 1600), (2304, 53)]:
        # Feed a strided view as a decoder could provide a pitched surface.
        rgb = torch.randint(256, (height, width + 3, 3), dtype=torch.uint8, device="cpu")
        image = Image.fromarray(rgb[:, :width].numpy())
        view = rgb.to(device)[:, :width]
        expected, *geometry = reference(image)
        actual, h, w, rows, cols = processor(view)
        if geometry != [h, w, rows, cols] or actual.device != device:
            raise RuntimeError(f"Unexpected CUDA grid or device for {width}x{height}")
        torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0,
                                   msg=lambda msg: f"{width}x{height} patches: {msg}")

        positions = _positions(h, w, dim, cfg.vision_rope_theta, device)
        baseline = get_vision_cos_sin(h, w, dim, cfg.vision_rope_theta)
        for gpu, cpu in zip(positions, baseline, strict=True):
            if gpu.device != device:
                raise RuntimeError("Rotary positions left the GPU")
            torch.testing.assert_close(gpu.cpu(), cpu, rtol=0, atol=1e-4)

        projected = torch.randn(rows * cols, 64, dtype=torch.bfloat16, device=device)
        expected_span = DeepseekV4VLEncoderCudaGraphMixin._build_image_span(
            tower, projected, image_token_types(rows, cols))
        torch.testing.assert_close(tower._span(projected, rows, cols), expected_span,
                                   rtol=0, atol=0)
        torch.cuda.synchronize()
        times = []
        for _ in range(5):
            start = perf_counter()
            processor(view)
            torch.cuda.synchronize()
            times.append((perf_counter() - start) * 1000)
        print(f"{width}x{height} → {h}x{w} patches → {rows}x{cols} tokens · "
              f"exact BF16 patches and span · {median(times):.3f} ms warm", flush=True)


if __name__ == "__main__":
    main()
