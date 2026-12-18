"""Compare the shared encoder pool to serial cuDNN on the same full-size RGB views."""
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
    # Use the original PyTorch dispatcher while no parallel work is running.
    tower = Tower(model, hub, hub)

    def attention(q, k, v, bias, logsumexp):
        return (F.scaled_dot_product_attention(q, k, v),)

    with sdpa_kernel(SDPBackend.CUDNN_ATTENTION), patch.object(
            torch.ops.aten, "_scaled_dot_product_cudnn_attention", attention):
        return [tower.encode(image.native) for image in images]


async def main(model):
    hub = int(os.getenv("FREEDIVE_VISION_DEVICE", "0"))
    count = torch.cuda.device_count()
    state = SimpleNamespace(
        engine_client=SimpleNamespace(model_config=SimpleNamespace(model=model)),
        vllm_config=SimpleNamespace(parallel_config=SimpleNamespace(world_size=count)),
        freedive_pool=object())

    torch.cuda.set_device(hub)
    torch.manual_seed(42)
    sizes = [(1536, 997), (1650, 928), (928, 1650)]
    images = []
    for i in range(2 * count):
        w, h = sizes[i % len(sizes)]
        images.append(DeviceRGB(torch.randint(256, (h, w, 3), dtype=torch.uint8, device=f"cuda:{hub}")))
    torch.cuda.synchronize()
    expected = serial_reference(model, hub, images)
    torch.cuda.empty_cache()
    print(f"Serial reference ready for {len(images)} distinct images", flush=True)

    async def session(start, size):
        client = pipeline(state, "overlap")
        return await client.select(images[start:start + size], {})

    async def run(size):
        start = perf_counter()
        groups = await asyncio.gather(*(session(i, min(3, size - i)) for i in range(0, size, 3)))
        elapsed = (perf_counter() - start) * 1000
        actual = [item for group in groups for item in group]
        devices = {out.device for out in actual}
        if len(actual) != size or len(devices) != min(size, count):
            raise AssertionError(f"Expected {size} images distributed across the pool, got {devices}")
        for reference, result in zip(expected, actual):
            if ((result.rows, result.cols) != (reference.rows, reference.cols)
                    or result.span.device.index != hub or result.span.dtype != torch.bfloat16
                    or not torch.equal(reference.span, result.span)):
                raise AssertionError(f"Embedding mismatch on GPU {result.device}")
        return elapsed

    async with encoder_pool(state):
        await run(len(images))
        for size in sorted({1, min(3, count), count, len(images)}):
            times = [await run(size) for _ in range(5)]
            print(f"Images {size} · GPUs {min(size, count)} · {median(times):.2f} ms median · "
                  "exact serial BF16 match", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", help="local DeepSeek checkpoint directory")
    asyncio.run(main(parser.parse_args().model))
