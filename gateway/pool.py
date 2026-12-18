"""Keep selected visual spans alive for the lifetime of a resumable request."""
import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import dataclass
import logging
import os
import secrets

from .cuda_ipc import ExportedBuffer


@dataclass(frozen=True)
class Embedding:
    span: object
    rows: int
    cols: int
    devices: tuple[int, ...]

    @property
    def nbytes(self):
        return self.span.nbytes


class Pool:
    """The API event loop owns allocation. Only the copy thread touches CUDA."""

    def __init__(self, client, buffer, executor):
        self.client = client
        self.buffer = buffer
        self.executor = executor
        self.pool_id = secrets.randbits(62)
        self.width = client.model_config.get_inputs_embeds_size()
        self.free = [(0, buffer.capacity)]

    def reserve(self, sizes):
        # Try the entire observation on a copy so a miss costs no space.
        free = self.free.copy()
        offsets = []
        for size in sizes:
            for i, (offset, available) in enumerate(free):
                if size <= available:
                    offsets.append(offset)
                    free[i:i + 1] = ([(offset + size, available - size)]
                                     if size < available else [])
                    break
            else:
                return None
        self.free = free
        return offsets

    def write(self, spans):
        try:
            for offset, span in spans:
                self.buffer.write(offset, span)
        finally:
            self.buffer.fence()

    async def release(self, ranges):
        # An abort is queued before this RPC. No reader can still be copying
        # when we recycle these offsets. On RPC failure keep them quarantined.
        counts = await self.client.collective_rpc("freedive_fence")
        logging.getLogger("vllm.freedive").info("CUDA IPC bytes read per rank (cumulative) %s", counts)
        merged = []
        for offset, size in sorted([*self.free, *ranges]):
            if merged and sum(merged[-1]) == offset:
                start, length = merged[-1]
                merged[-1] = (start, length + size)
            else:
                merged.append((offset, size))
        self.free = merged


class Lease:
    """One window may replay old inputs even after the preparation cache evicts them."""

    def __init__(self, pool):
        self.pool = pool
        self.entries = {}
        self.writing = None

    @property
    def pool_id(self):
        return self.pool.pool_id

    async def publish(self, keys, items):
        new = {}
        for key, item in zip(keys, items, strict=True):
            if key not in self.entries:
                if (item.rows <= 0 or item.cols <= 0 or
                        item.span.shape != (item.rows * (item.cols + 1) + 2, self.pool.width)):
                    raise ValueError("Invalid projected image shape")
                new[key] = item
        if new:
            offsets = self.pool.reserve(item.nbytes for item in new.values())
            if offsets is None:
                return None
            spans = []
            for offset, (key, item) in zip(offsets, new.items(), strict=True):
                self.entries[key] = (offset, item.nbytes)
                spans.append((offset, item.span))
            self.writing = asyncio.get_running_loop().run_in_executor(
                self.pool.executor, self.pool.write, spans)
            await asyncio.shield(self.writing)
            self.writing = None
        return [self.entries[key][0] for key in keys]

    async def aclose(self):
        if self.writing is not None:
            # Cancelling render() does not stop a running CUDA copy.
            await asyncio.shield(self.writing)
        if self.entries:
            await self.pool.release(self.entries.values())
            self.entries.clear()


@asynccontextmanager
async def gpu_pool(state):
    parallel = state.vllm_config.parallel_config
    if parallel.worker_extension_cls != "gateway.worker.VisionWorker":
        state.freedive_pool = None
        yield
        return

    client = state.engine_client
    device = int(os.getenv("FREEDIVE_VISION_DEVICE", "0"))
    size = int(os.getenv("FREEDIVE_GPU_BUFFER_MIB", "1024")) << 20
    loop = asyncio.get_running_loop()
    with ThreadPoolExecutor(1, thread_name_prefix="freedive-ipc") as executor:
        buffer = await loop.run_in_executor(executor, ExportedBuffer, device, size)
        pool = Pool(client, buffer, executor)
        try:
            ranks = await client.collective_rpc(
                "freedive_attach", args=(buffer.handle.hex(), size, pool.pool_id))
            if sorted(ranks) != list(range(parallel.world_size)):
                raise RuntimeError("Incomplete CUDA IPC worker group")
            state.freedive_pool = pool
            yield
        finally:
            state.freedive_pool = None
            await client.collective_rpc("freedive_detach")
            await loop.run_in_executor(executor, buffer.close)
