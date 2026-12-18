"""Build DeepSeek V4.1 BF16 vision patches from a CUDA HWC RGB view."""
from functools import lru_cache
import math

import torch
import triton
import triton.language as tl

from vllm.models.deepseek_v41.common.mm_preprocess import safe_resize


@lru_cache(maxsize=256)
def _bicubic(source, target, device):
    """Pillow's antialiased cubic filter, including edge renormalization."""
    scale = source / target
    support = max(1., scale)
    center = (torch.arange(target, dtype=torch.float64, device=device) + .5) * scale
    left = (center - 2 * support + .5).floor().int()
    taps = torch.arange(math.ceil(4 * support), device=device)[:, None]
    indices = left + taps
    x = ((indices.double() + .5 - center) / support).abs()
    weights = torch.where(x < 1, ((1.5 * x - 2.5) * x) * x + 1,
                          -.5 * (((x - 5) * x + 8) * x - 4))
    weights.masked_fill_((indices < 0) | (indices >= source) | (x >= 2), 0)
    # Pillow rounds each coefficient to signed fixed point before each pass.
    weights = weights / weights.sum(0) * (1 << 22)
    coeff = (weights + .5 * weights.sign()).int()
    # The camera and encoder threads can hit this cache on different streams.
    torch.cuda.current_stream(device).synchronize()
    return left, coeff


@triton.jit
def _filter_axis(pixels, result, first, weights, count, source, target, stride,
                 taps, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = i < count
    position = i // stride % target
    start = tl.load(first + position, valid, 0)
    base = (i // stride // target) * source * stride + i % stride
    total = tl.full((BLOCK,), 1 << 21, tl.int32)
    for k in range(taps):
        j = start + k
        sample = tl.load(pixels + base + j * stride, valid & (j >= 0) & (j < source), 0)
        coeff = tl.load(weights + k * target + position, valid, 0)
        total += sample.to(tl.int32) * coeff
    # Clamping and rounding between passes matters on high-contrast text.
    tl.store(result + i, tl.minimum(255, tl.maximum(0, total >> 22)), valid)


def resize(image, height, width):
    image = image.contiguous()
    for axis, target in ((1, width), (0, height)):
        source = image.shape[axis]
        if source == target:
            continue
        first, weights = _bicubic(source, target, image.device)
        # An eviction on another thread can precede this stream's last read.
        stream = torch.cuda.current_stream(image.device)
        first.record_stream(stream)
        weights.record_stream(stream)
        shape = list(image.shape)
        shape[axis] = target
        result = image.new_empty(shape)
        _filter_axis[(triton.cdiv(result.numel(), 256),)](
            image, result, first, weights, result.numel(), source, target,
            image.stride(axis), weights.shape[0], BLOCK=256)
        image = result
    return image


def _dimensions(height, width, cfg):
    """Use vLLM's exact patch budget, including its minimum and wide-image rules."""
    p = cfg.vision_patch_size
    if cfg.vision_max_wh_ratio is not None:
        width = min(width, height * cfg.vision_max_wh_ratio)
    if width * height < cfg.vision_min_pixels:
        ratio = (cfg.vision_min_pixels / (width * height)) ** .5
        width, height = int(width * ratio), int(height * ratio)
    return safe_resize(height, width, math.ceil(height / p) * p, math.ceil(width / p) * p,
                       p, cfg.vision_downsample_ratio, cfg.vision_max_n_token)


class ImageProcessor:
    def __init__(self, config, device):
        self.config = config
        self.device = device
        # Match the reference FP32 division before BF16 conversion, including gray 127.
        levels = torch.arange(256, dtype=torch.float64, device=device)
        self.normalized = (((levels / 255).float() - .5) / .5).bfloat16()

    def __call__(self, image):
        if (image.device != self.device or image.dtype != torch.uint8
                or image.ndim != 3 or image.shape[2] != 3):
            raise ValueError("Expected HWC uint8 RGB on the vision GPU")
        cfg = self.config
        height, width, _ = image.shape
        rows, cols, h, w = _dimensions(height, width, cfg)
        # ImageOps.pad fits one axis and centers the other with ties-to-even rounding.
        rh, rw = h, w
        if cfg.vision_max_wh_ratio is None or width < cfg.vision_max_wh_ratio * height:
            if width / height > w / h:
                rh = round(height / width * w)
            elif width / height < w / h:
                rw = round(width / height * h)
        if (rh, rw) == (h, w):
            pixels = resize(image, rh, rw)
        else:
            top, left = round((h - rh) / 2), round((w - rw) / 2)
            pixels = image.new_full((h, w, 3), 127)
            if rh and rw:
                pixels[top:top + rh, left:left + rw] = resize(image, rh, rw)
        p = cfg.vision_patch_size
        patches = pixels.view(h // p, p, w // p, p, 3).permute(0, 2, 4, 1, 3)
        indices = patches.reshape(-1, 3, p, p).int()
        return self.normalized[indices], h // p, w // p, rows, cols
