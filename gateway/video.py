"""Decode the Mac's low-latency Annex B access units into GPU display views."""
from dataclasses import dataclass, field
from functools import cached_property
import os
from time import monotonic
from uuid import uuid4

import numpy as np
from PIL import Image
import PyNvVideoCodec as nvc
import torch
from torch.nn import functional as F
import triton
import triton.language as tl

from agent.vision import DISPLAY_TILES, Frame, THUMBNAIL_SIZE, View, _jpeg, fit
from .preprocess import resize


@triton.jit
def _nv12(pixels, rgb, width, height, pitch, BLOCK: tl.constexpr):
    """Video-range BT.601, matching the untagged VideoToolbox and x264 inputs."""
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = i < width * height
    x, y = i % width, i // width
    luma = tl.load(pixels + y * pitch + x, valid, 0).to(tl.int32)
    chroma = pixels + (height + y // 2) * pitch + x // 2 * 2
    u = tl.load(chroma, valid, 0).to(tl.int32) - 128
    v = tl.load(chroma + 1, valid, 0).to(tl.int32) - 128
    base = 298 * (luma - 16) + 128
    r = (base + 409 * v) >> 8
    g = (base - 100 * u - 208 * v) >> 8
    b = (base + 516 * u) >> 8
    tl.store(rgb + 3 * i, tl.minimum(255, tl.maximum(0, r)), valid)
    tl.store(rgb + 3 * i + 1, tl.minimum(255, tl.maximum(0, g)), valid)
    tl.store(rgb + 3 * i + 2, tl.minimum(255, tl.maximum(0, b)), valid)


@dataclass(frozen=True)
class DeviceRGB:
    native: torch.Tensor = field(compare=False, repr=False)
    # Never use a packet hash as an image identity. P-frames depend on history.
    digest: str = field(default_factory=lambda: uuid4().hex)

    @property
    def size(self):
        return self.native.shape[1], self.native.shape[0]

    @property
    def nbytes(self):
        return self.native.nbytes

    @cached_property
    def jpeg(self):
        """Only the optional diagnostic trace requests a host preview."""
        return _jpeg(Image.fromarray(self.native.cpu().numpy()))


class DeviceThumbnail:
    def __init__(self, pixels):
        self.stream = torch.cuda.current_stream(pixels.device)
        channels = pixels.permute(2, 0, 1)[None].float()
        r, g, b = F.interpolate(channels, THUMBNAIL_SIZE[::-1], mode="bilinear",
                                align_corners=False, antialias=True)[0]
        self.gray = (.299 * r + .587 * g + .114 * b).round().short()

    def difference(self, other):
        with torch.cuda.stream(self.stream):
            changed = (self.gray - other.gray).abs() >= 32
            return changed.count_nonzero().item() / changed.numel()


class Picture:
    """Own RGB storage independent of the decoder, including after layout changes."""

    def __init__(self, pixels, prepare_stream):
        self.pixels = pixels
        self.prepare_stream = prepare_stream
        self.height, self.width, _ = pixels.shape

    @torch.inference_mode()
    def view(self, box, size):
        left, top, right, bottom = box
        with torch.cuda.stream(self.prepare_stream):
            region = self.pixels[top:bottom, left:right]
            pixels = resize(region, size[1], size[0])
            if pixels is region and size != (self.width, self.height):
                pixels = region.clone()
            self.prepare_stream.synchronize()
            return DeviceRGB(pixels)

    @torch.inference_mode()
    def prepare(self, seq, captured, local, display, previous):
        start = monotonic()
        with torch.cuda.stream(self.prepare_stream):
            size = self.width, self.height
            width, height = fit(*size, DISPLAY_TILES)
            current = DeviceRGB(resize(self.pixels, height, width))
            old = View(previous).image if previous and previous.size == size else None
            if old and torch.equal(current.native, old.native):
                # Preserve identity for unchanged pixels without a host digest.
                current, thumbnail = old, previous.thumbnail
            else:
                thumbnail = DeviceThumbnail(current.native)
                # Publish completed pixels and thumbnail to readers on other streams.
                self.prepare_stream.synchronize()
            frame = Frame(seq, size, None, thumbnail, captured, local, display, device_view=self.view)
            frame.cache_view(current)
            frame.encoding_ms = round((monotonic() - start) * 1000, 2)
            return frame


class Decoder:
    """One NVDEC session per display. VideoToolbox disables frame reordering."""

    def __init__(self):
        device = int(os.getenv("FREEDIVE_VISION_DEVICE", "0"))
        torch.cuda.set_device(device)
        self.stream = torch.cuda.Stream(device=device)
        # A display's resize and crop work must not queue behind encoder kernels.
        self.prepare_stream = torch.cuda.Stream(device=device)
        self.codec = nvc.CreateDecoder(
            gpuid=device, codec=nvc.cudaVideoCodec.H264, cudastream=self.stream.cuda_stream,
            usedevicememory=True, outputColorType=nvc.OutputColorType.NATIVE,
            latency=nvc.DisplayDecodeLatencyType.ZERO)
        self.seq = 0

    @torch.inference_mode()
    def decode(self, data):
        # A zero-copy host view keeps the compressed WebSocket payload alive.
        payload = np.frombuffer(data, dtype=np.uint8)
        packet = nvc.PacketData()
        packet.bsl_data = payload.ctypes.data
        packet.bsl = payload.nbytes
        self.seq += 1
        packet.pts = self.seq
        packet.decode_flag = nvc.VideoPacketFlag.ENDOFPICTURE.value | nvc.VideoPacketFlag.TIMESTAMP.value
        with torch.cuda.stream(self.stream):
            decoded, = self.codec.Decode(packet)
            source = torch.from_dlpack(decoded)
            height, width = self.codec.GetHeight(), self.codec.GetWidth()
            if (not source.is_cuda or source.dtype != torch.uint8 or source.stride(1) != 1
                    or source.shape != (height + height // 2, width) or width % 2 or height % 2):
                raise ValueError("Expected 8-bit NV12 on the vision GPU")
            rgb = source.new_empty((height, width, 3))
            _nv12[(triton.cdiv(width * height, 256),)](
                source, rgb, width, height, source.stride(0), BLOCK=256)
            # Release the DLPack surface only after our stream has read it.
            self.stream.synchronize()
            return Picture(rgb, self.prepare_stream)
