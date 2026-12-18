"""Verify NVDEC colors, frame ownership, derived views and warm preparation time."""
from fractions import Fraction
from statistics import median
from time import perf_counter
from unittest.mock import patch

import av
from PIL import Image
import torch

from agent.vision import View
from gateway.video import Decoder
from server.screen import Sample
from server.service import SoftwareDecoder


def packets(size):
    codec = av.CodecContext.create("libx264", "w")
    codec.width, codec.height = size
    codec.pix_fmt = "yuv420p"
    codec.time_base = Fraction(1, 30)
    codec.options = dict(tune="zerolatency", preset="ultrafast", profile="baseline",
                         **{"x264-params": "scenecut=0"})
    for index in range(12):
        image = Image.new("RGB", size, "red" if index % 2 == 0 else "blue")
        image.paste("white", (24, 32, 92, 88))
        frame = av.VideoFrame.from_image(image)
        frame.pts = index
        packet, = codec.encode(frame)
        if packet.is_keyframe != (index == 0):
            raise AssertionError("Expected one IDR followed by P-frames")
        yield memoryview(bytes(packet))


def check(size):
    cpu, gpu = SoftwareDecoder(), Decoder()
    previous = None
    times = {cpu: [], gpu: []}
    fail = AssertionError("Decoded pixels left the GPU")
    for index, data in enumerate(packets(size)):
        meta = dict(seq=index, display=11, captured=index)
        for decoder in (cpu, gpu):
            with patch.object(torch.Tensor, "cpu", side_effect=fail), \
                    patch.object(torch.Tensor, "numpy", side_effect=fail):
                start = perf_counter()
                sample = Sample(meta, decoder.decode(data), index)
                frame = sample.prepare(previous if decoder is gpu else None)
                elapsed_ms = (perf_counter() - start) * 1000
            if index > 1:
                times[decoder].append(elapsed_ms)
            view = View(frame)
            if decoder is cpu:
                expected = view.image.image.getpixel((100, 100))
                continue
            if not (view.image.native.is_cuda and frame.thumbnail.gray.is_cuda):
                raise AssertionError("Expected a device-resident view and thumbnail")
            actual = view.image.native[100, 100].tolist()
            if max(abs(a - b) for a, b in zip(actual, expected)) > 4:
                raise AssertionError(f"Unexpected decoded color {actual} vs {expected}")
            detail = View(frame, box=(24, 32, 92, 88))
            if (detail.point(0, 0) != (24, 32) or not detail.image.native.is_cuda
                    or detail.image.native[20, 20].min().item() < 240):
                raise AssertionError("Incorrect inspection crop")
            if index == 0:
                first = view.image
            elif frame.thumbnail.difference(previous.thumbnail) < .90:
                raise AssertionError("Changed display went undetected")
            if sample.prepare(frame).thumbnail is not frame.thumbnail:
                raise AssertionError("Identical capture prepared twice")
            previous = frame

    if first.native[100, 100, 0].item() < 245:
        raise AssertionError("A later packet overwrote the historical view")
    if not first.jpeg.startswith(b"\xff\xd8"):
        raise AssertionError("Optional diagnostic preview is invalid")
    print(f"{size[0]}×{size[1]} IDR + 11 P-frames verified · median decode + view "
          f"CPU {median(times[cpu]):.2f} ms · GPU {median(times[gpu]):.2f} ms")


if __name__ == "__main__":
    check((800, 600))
    check((2560, 1600))
