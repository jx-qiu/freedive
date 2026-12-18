"""Verify sequence-parallel embeddings and measure warm GPU group switching."""
import argparse
import asyncio
import os
from statistics import median
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from gateway.tower import Tower
from gateway.video import DeviceRGB
from gateway.visual import encoder_pool, pipeline


def serial_reference(model, hub, images):
    tower = Tower(model, hub)

    # Check against PyTorch's serial cuDNN dispatcher outside the worker pool.
    def attention(q, k, v, bias, logsumexp):
        return (F.scaled_dot_product_attention(q, k, v),)

    with sdpa_kernel(SDPBackend.CUDNN_ATTENTION), patch.object(
            torch.ops.aten, "_scaled_dot_product_cudnn_attention", attention):
        return [tower.encode(image.native, None) for image in images]


def width(count, size):
    return 1 << (max(1, count // size).bit_length() - 1)


def verify(actual, expected, count, hub):
    size = len(expected)
    for start in range(0, size, count):
        used = set()
        for item in actual[start:start + count]:
            devices = set(item.devices)
            if (len(devices) != len(item.devices) or len(devices) != width(count, size)
                    or used & devices or not devices.issubset(range(count))):
                raise AssertionError(f"Unexpected group {item.devices} for {size} images, busy {used}")
            used.update(devices)
    for i, ((span, rows, cols), result) in enumerate(zip(expected, actual, strict=True)):
        if ((result.rows, result.cols) != (rows, cols)
                or result.span.device.index != hub or result.span.dtype != torch.bfloat16
                or not torch.equal(span, result.span)):
            raise AssertionError(f"Image {i} of {size} on GPUs {result.devices} differs from serial BF16")


async def main(model, repeats):
    hub = int(os.getenv("FREEDIVE_VISION_DEVICE", "0"))
    count = torch.cuda.device_count()
    torch.cuda.set_device(hub)
    torch.manual_seed(42)
    # The fourth case has an odd 73 x 61 patch grid, requiring tail padding.
    sizes = [(1536, 997), (1650, 928), (928, 1650), (1022, 854)]
    images = []
    for i in range(max(2 * count, len(sizes))):
        w, h = sizes[i % 3]
        images.append(DeviceRGB(torch.randint(256, (h, w, 3), dtype=torch.uint8, device=f"cuda:{hub}")))
    w, h = sizes[-1]
    images.append(DeviceRGB(torch.randint(256, (h, w, 3), dtype=torch.uint8, device=f"cuda:{hub}")))
    expected = serial_reference(model, hub, images)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    print(f"Serial reference ready for {len(images)} distinct images", flush=True)

    state = SimpleNamespace(
        engine_client=SimpleNamespace(model_config=SimpleNamespace(model=model)),
        vllm_config=SimpleNamespace(parallel_config=SimpleNamespace(world_size=count)),
        freedive_pool=SimpleNamespace(width=expected[0][0].shape[1]))

    async def run(size, offset=0):
        # Fresh sessions bypass prediction caches. Multiple sessions share a dispatch wave.
        selected = images[offset:] + images[:offset]
        reference = expected[offset:] + expected[:offset]
        sessions = [pipeline(state, "overlap").select(selected[i:min(i + 3, size)], {})
                    for i in range(0, size, 3)]
        start = perf_counter()
        groups = await asyncio.gather(*sessions)
        elapsed = (perf_counter() - start) * 1000
        verify([item for group in groups for item in group], reference[:size], count, hub)
        return elapsed

    # Adjacent batches use different group widths, including across repetitions.
    order = [size for size in (1, 3, 2, 8, 4) if size <= count]
    samples = {size: [] for size in order}
    start = perf_counter()
    async with encoder_pool(state):
        print(f"Pool startup {(perf_counter() - start) * 1000:.1f} ms", flush=True)
        print(f"First two saturated waves {await run(2 * count):.2f} ms", flush=True)
        for size in order:
            for offset in (-1, 1, 2, 0):
                ms = await run(size, offset)
                if offset == -1:
                    print(f"First {size}-image batch {ms:.2f} ms", flush=True)
        print("All warm-up batches and two full waves matched serial BF16", flush=True)

        # Time the same batch twice after each width change. Comparisons run
        # between calls, outside the timed interval, and the pool stays warm.
        for _ in range(repeats):
            for size in order:
                changed = await run(size)
                held = await run(size)
                samples[size].append((changed, held))
        for size in sorted(samples):
            pairs = samples[size]
            fixed = median(b for _, b in pairs)
            detail = ""
            if count > 1:
                switched = median(a for a, _ in pairs)
                delta = median(a - b for a, b in pairs)
                detail = f" · switched {switched:.2f} ms · paired delta {delta:+.2f} ms"
            print(f"Images {size} · GPUs/image {width(count, size)} · fixed {fixed:.2f} ms"
                  f"{detail} · exact serial BF16 match", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", help="local DeepSeek checkpoint directory")
    parser.add_argument("--repeats", type=int, default=5, help="warm timing pairs per batch size")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    asyncio.run(main(args.model, args.repeats))
