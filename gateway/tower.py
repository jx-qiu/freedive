"""Independent single-GPU DeepSeek V4.1 vision encoder for vLLM 0.35.

The language workers own the tensor-parallel process group. This encoder
uses full vision weights and local GEMMs so it can run concurrently without
entering any of their collectives. Selected spans stay on the GPU.
"""
from functools import lru_cache
import json
from pathlib import Path

from safetensors import safe_open
import torch
from torch.nn import functional as F

from vllm.models.deepseek_v4.common.ops.vision import vision_qk_rotary, vision_rms_norm
from vllm.models.deepseek_v4.common.vision import _compute_vision_cos_sin
from vllm.transformers_utils.configs.deepseek_v41 import DeepseekV41Config

from .pool import Embedding
from .preprocess import ImageProcessor


@lru_cache(maxsize=64)
def _positions(height, width, dim, theta, device):
    # vLLM's public cache lacks a device key. Build all positions on this GPU.
    with device:
        return _compute_vision_cos_sin(height, width, dim, theta)


class Tower:
    def __init__(self, model_path: str, device: int, hub: int):
        torch.cuda.set_device(device)
        root = Path(model_path)
        config = DeepseekV41Config(**json.loads((root / "config.json").read_text()))
        self.config = config
        self.device = torch.device("cuda", device)
        self.stream = torch.cuda.Stream(device=device)
        # Give each replica its own peer-copy stream on the decode/IPC GPU.
        self.transfer = self.stream if device == hub else torch.cuda.Stream(device=hub)
        self.processor = ImageProcessor(config, self.device)
        self.weights = {}

        # Select only the vision entries in each mmap'd safetensors shard.
        index = json.loads((root / "model.safetensors.index.json").read_text())
        shards = {}
        for name, shard in index["weight_map"].items():
            if name.startswith(("vision.", "aligner.", "image_")):
                shards.setdefault(shard, []).append(name)
        for shard, names in shards.items():
            with safe_open(root / shard, framework="pt", device="cpu") as tensors:
                for name in names:
                    self.weights[name] = tensors.get_tensor(name).to(self.device, torch.bfloat16)
        self.image_start = self.weights["image_start"]
        self.image_newline = self.weights["image_newline"]
        self.image_end = self.weights["image_end"]
        self.stream.wait_stream(torch.cuda.current_stream(self.device))

    def _linear(self, name, x):
        return F.linear(x, self.weights[name + ".weight"], self.weights.get(name + ".bias"))

    def _vision(self, patches, height, width):
        cfg = self.config
        heads = cfg.vision_n_heads
        dim = cfg.vision_dim // heads
        cos, sin = _positions(height, width, dim // 2, cfg.vision_rope_theta, self.device)
        x = self._linear("vision.patch_embed.proj", patches.flatten(1))
        for i in range(cfg.vision_n_layers):
            block = f"vision.blocks.{i}."
            h = vision_rms_norm(x, self.weights[block + "norm1.weight"], 1e-6)
            qkv = self._linear(block + "attn.wqkv", h)
            q, k = vision_qk_rotary(qkv, cos, sin, heads, dim)
            v = qkv.chunk(3, -1)[2].view(-1, heads, dim)
            # sdpa_kernel changes process-wide flags. Select cuDNN directly
            # so overlapping forwards never restore each other's backends.
            q, k, v = (t.transpose(0, 1).unsqueeze(0) for t in (q, k, v))
            attn = torch.ops.aten._scaled_dot_product_cudnn_attention(
                q, k, v, None, False)[0]
            x = x + self._linear(block + "attn.wo", attn.squeeze(0).transpose(0, 1).flatten(1))
            h = vision_rms_norm(x, self.weights[block + "norm2.weight"], 1e-6)
            gate = self._linear(block + "mlp.w1", h)
            hidden = gate.new_empty((gate.shape[0], cfg.vision_inter_dim))
            torch.ops._C.silu_and_mul(hidden, gate)
            x = x + self._linear(block + "mlp.w2", hidden)
        return vision_rms_norm(x, self.weights["vision.norm.weight"], 1e-6)

    def _align(self, features, height, width):
        # Merge r x r patches per visual token, with channel-major zero padding.
        r = self.config.vision_downsample_ratio
        grid = features.view(height, width, -1).permute(2, 0, 1)
        grid = F.pad(grid, (0, -width % r, 0, -height % r))
        merged = F.unfold(grid.unsqueeze(0), r, stride=r).squeeze(0).T
        return self._linear("aligner.w2", F.gelu(self._linear("aligner.w1", merged)))

    def _span(self, projected, rows, cols):
        # Delimiters occupy fixed slots. Avoid constructing per-token host indices.
        span = projected.new_empty((rows * (cols + 1) + 2, projected.shape[1]))
        span[0] = self.image_start
        grid = span[1:-1].view(rows, cols + 1, -1)
        grid[:, :cols] = projected.view(rows, cols, -1)
        grid[:, -1] = self.image_newline
        span[-1] = self.image_end
        return span

    @torch.inference_mode()
    def encode(self, image: torch.Tensor) -> Embedding:
        with torch.cuda.stream(self.transfer), torch.cuda.stream(self.stream):
            pixels = image.to(self.device, non_blocking=True)
            patches, h, w, rows, cols = self.processor(pixels)
            features = self._vision(patches, h, w)
            projected = self._align(features, h, w)
            span = self._span(projected, rows, cols).to(image.device, non_blocking=True)
            # Peer copies order both streams. Publish completed storage on
            # the input GPU so the IPC writer can consume it immediately.
            self.transfer.synchronize()
            return Embedding(span, rows, cols, self.device.index)
