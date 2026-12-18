"""Independent single-GPU DeepSeek V4.1 vision encoder for vLLM 0.35.

The language workers own the tensor-parallel process group. This encoder
uses full vision weights and local GEMMs so it can run concurrently without
entering any of their collectives. Selected spans stay on the GPU.
"""
import json
from pathlib import Path

from PIL import Image
from safetensors import safe_open
import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from vllm.models.deepseek_v4.common.ops.vision import vision_qk_rotary, vision_rms_norm
from vllm.models.deepseek_v4.common.vision import get_vision_cos_sin
from vllm.models.deepseek_v41.common.mm_preprocess import (
    DeepseekV4VLImageProcessor, image_token_types,
)
from vllm.models.deepseek_v41.common.vl_cudagraph import DeepseekV4VLEncoderCudaGraphMixin
from vllm.transformers_utils.configs.deepseek_v41 import DeepseekV41Config

from .pool import Embedding


class Tower:
    def __init__(self, model_path: str, device: int = 0):
        root = Path(model_path)
        config = DeepseekV41Config(**json.loads((root / "config.json").read_text()))
        self.config = config
        self.processor = DeepseekV4VLImageProcessor(config)
        self.device = torch.device("cuda", device)
        # Match the vLLM processor's CPU rounding (notably pixel value 127).
        values = torch.arange(256, dtype=torch.float32, device="cpu")
        self.normalized = ((values / 255 - 0.5) / 0.5).to(self.device, torch.bfloat16)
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

    def _vision(self, patches, height, width):
        cfg = self.config
        heads = cfg.vision_n_heads
        dim = cfg.vision_dim // heads
        cos, sin = get_vision_cos_sin(height, width, dim // 2, cfg.vision_rope_theta)
        cos, sin = cos.to(self.device), sin.to(self.device)
        # Keep H2D at one byte per channel. Match the processor's BF16 normalization.
        pixels = patches.flatten(1).to(self.device).int()
        x = self._linear("vision.patch_embed.proj", self.normalized[pixels])
        for i in range(cfg.vision_n_layers):
            block = f"vision.blocks.{i}."
            h = vision_rms_norm(x, self.weights[block + "norm1.weight"], 1e-6)
            qkv = self._linear(block + "attn.wqkv", h)
            q, k = vision_qk_rotary(qkv, cos, sin, heads, dim)
            v = qkv.chunk(3, -1)[2].view(-1, heads, dim)
            attn = F.scaled_dot_product_attention(
                *(t.transpose(0, 1).unsqueeze(0) for t in (q, k, v))
            )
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

    @torch.inference_mode()
    def encode(self, image: Image.Image) -> Embedding:
        patches, h, w, rows, cols = self.processor(image, do_rescale=False, do_normalize=False)
        with torch.cuda.device(self.device), sdpa_kernel(SDPBackend.CUDNN_ATTENTION):
            features = self._vision(patches, h, w)
            projected = self._align(features, h, w)
            span = DeepseekV4VLEncoderCudaGraphMixin._build_image_span(
                self, projected, image_token_types(rows, cols))
            span = span.contiguous()
            # Publish only completed work to the preparation cache.
            torch.cuda.current_stream().synchronize()
            return Embedding(span, rows, cols)
