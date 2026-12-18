"""Sequence-parallel DeepSeek V4.1 vision encoder for vLLM 0.35."""
from functools import lru_cache
import json
from pathlib import Path

from safetensors import safe_open
import torch
import torch.distributed as dist
from torch.nn import functional as F

from vllm.models.deepseek_v4.common.ops.vision import vision_qk_rotary, vision_rms_norm
from vllm.models.deepseek_v4.common.vision import _compute_vision_cos_sin
from vllm.transformers_utils.configs.deepseek_v41 import DeepseekV41Config

from .preprocess import ImageProcessor


@lru_cache(maxsize=64)
def _positions(height, width, dim, theta, device):
    # vLLM's public cache lacks a device key. Build all positions on this GPU.
    with device:
        return _compute_vision_cos_sin(height, width, dim, theta)


def _gather(local, group, size, count):
    """Concatenate equal-sized shards in grid order and discard trailing padding."""
    result = local.new_empty((size * len(local), *local.shape[1:]))
    dist.all_gather_into_tensor(result, local, group=group)
    return result[:count]


class Tower:
    def __init__(self, model_path: str, device: int):
        root = Path(model_path)
        config = DeepseekV41Config(**json.loads((root / "config.json").read_text()))
        self.config = config
        self.device = torch.device("cuda", device)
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

    def _linear(self, name, x):
        return F.linear(x, self.weights[name + ".weight"], self.weights.get(name + ".bias"))

    def _vision(self, patches, height, width, group):
        cfg = self.config
        heads = cfg.vision_n_heads
        dim = cfg.vision_dim // heads
        rank = dist.get_rank(group) if group is not None else 0
        size = dist.get_world_size(group) if group is not None else 1
        count = height * width
        chunk = (count + size - 1) // size
        shard = slice(rank * chunk, (rank + 1) * chunk)
        # Keep the original projection shape for BF16 rounding and use global
        # rotary positions even when a shard begins partway through a row.
        x = self._linear("vision.patch_embed.proj", patches.flatten(1))[shard]
        cos, sin = _positions(height, width, dim // 2, cfg.vision_rope_theta, self.device)
        cos, sin = cos[shard], sin[shard]
        for i in range(cfg.vision_n_layers):
            block = f"vision.blocks.{i}."
            h = vision_rms_norm(x, self.weights[block + "norm1.weight"], 1e-6)
            qkv = self._linear(block + "attn.wqkv", h)
            q, k = vision_qk_rotary(qkv, cos, sin, heads, dim)
            v = qkv.chunk(3, -1)[2].view(-1, heads, dim)
            if size > 1:
                # Local queries attend to the whole image in every block.
                local = k.new_empty((chunk, 2, heads, dim))
                local[:len(k), 0] = k
                local[:len(v), 1] = v
                k, v = _gather(local, group, size, count).unbind(1)
            q, k, v = (t.transpose(0, 1).unsqueeze(0) for t in (q, k, v))
            attn = torch.ops.aten._scaled_dot_product_cudnn_attention(
                q, k, v, None, False)[0]
            x = x + self._linear(block + "attn.wo", attn.squeeze(0).transpose(0, 1).flatten(1))
            h = vision_rms_norm(x, self.weights[block + "norm2.weight"], 1e-6)
            gate = self._linear(block + "mlp.w1", h)
            hidden = gate.new_empty((gate.shape[0], cfg.vision_inter_dim))
            torch.ops._C.silu_and_mul(hidden, gate)
            x = x + self._linear(block + "mlp.w2", hidden)
        x = vision_rms_norm(x, self.weights["vision.norm.weight"], 1e-6)
        if size > 1:
            if len(x) < chunk:
                x = F.pad(x, (0, 0, 0, chunk - len(x)))
            x = _gather(x, group, size, count)
        return x if rank == 0 else None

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
    def encode(self, image: torch.Tensor, group) -> tuple[torch.Tensor, int, int] | None:
        """All ranks consume local RGB. Only the group leader assembles the span."""
        patches, h, w, rows, cols = self.processor(image)
        features = self._vision(patches, h, w, group)
        if features is None:
            return None
        projected = self._align(features, h, w)
        return self._span(projected, rows, cols), rows, cols
