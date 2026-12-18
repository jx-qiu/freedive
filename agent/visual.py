"""Schedule one speculative image at a time while the agent receives a reply."""
import asyncio
from collections import OrderedDict
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
import logging
from time import monotonic

from .persistent import GatewayError
from .vision import ModelImage


@dataclass(frozen=True)
class Prepared:
    value: object
    start: float
    end: float
    encode_ms: float

    @property
    def prepare_ms(self):
        return (self.end - self.start) * 1000


class VisualPipeline:
    """Share completed and in-flight work within one session."""

    capacity = 16

    def __init__(self, mode: str, prepare: Callable[[ModelImage], Awaitable[tuple[object, float]]]):
        self.mode = mode
        self.prepare = prepare
        self.prepared: OrderedDict[str, Prepared] = OrderedDict()
        self.pending: OrderedDict[int, ModelImage] = OrderedDict()
        self.task = None
        self.inflight: dict[str, asyncio.Task[Prepared]] = {}
        self.generating = False
        self.visible = set()
        self.last_decode = None
        self.superseded = 0
        self.failed = 0
        self.background_bytes = 0

    def begin(self, images):
        self.visible = {image.digest for image in images}
        self.generating = True

    def finish(self, first_token):
        self.generating = False
        self.last_decode = (first_token, monotonic()) if first_token is not None else None
        self.pending.clear()

    def offer(self, display, image):
        if not self.generating or self.mode == "pixels":
            return
        key = image.digest
        if key in self.visible or key in self.inflight or key in self.prepared:
            self.pending.pop(display, None)
            return
        if display in self.pending:
            self.superseded += 1
        self.pending[display] = image
        if self.task is None or self.task.done():
            self.task = asyncio.create_task(self._encode())

    async def _prepare(self, image):
        start = monotonic()
        value, encode_ms = await self.prepare(image)
        entry = Prepared(value, start, monotonic(), encode_ms)
        self.prepared[image.digest] = entry
        if len(self.prepared) > self.capacity:
            self.prepared.popitem(last=False)
        return entry

    async def _resolve(self, image):
        key = image.digest
        if key in self.prepared:
            return self.prepared[key]
        if key in self.inflight:
            # Cancelling a selection must leave a shared prediction alive.
            return await asyncio.shield(self.inflight[key])
        task = self.inflight[key] = asyncio.create_task(self._prepare(image))
        try:
            return await task
        finally:
            del self.inflight[key]

    async def _encode(self):
        while self.pending and self.generating:
            _, image = self.pending.popitem(last=False)
            if image.digest in self.prepared or image.digest in self.inflight:
                continue
            try:
                await self._resolve(image)
            except Exception as error:
                self.failed += 1
                logging.warning("Background visual encoding failed (%s)", type(error).__name__)
                continue
            self.background_bytes += image.nbytes

    async def select(self, images, stats):
        start = monotonic()
        selected = [image for image in images if image is not None]
        keys = [image.digest for image in selected]
        records = {}
        ready = 0
        path = "pixels" if selected else "unchanged"
        if keys and self.mode == "overlap":
            # Pin hits and requested predictions before any cold encode can
            # evict them. The returned slots still follow the prompt order.
            records = {key: self.prepared[key] for key in keys if key in self.prepared}
            ready = sum(key in records for key in keys)
            running = {key: self.inflight[key] for key in keys if key in self.inflight}
            try:
                for key, task in running.items():
                    records[key] = await asyncio.shield(task)
                for image in selected:
                    if image.digest not in records:
                        records[image.digest] = await self._resolve(image)
            except Exception as error:
                raise GatewayError(f"Visual encoding failed ({type(error).__name__})") from None
            path = "embed"
        elif keys and self.mode == "prepare" and all(key in self.prepared for key in keys):
            records = {key: self.prepared[key] for key in keys}
            ready = len(keys)
            path = "patch"
        overlap = 0
        if self.last_decode:
            lo, hi = self.last_decode
            for entry in records.values():
                # Count only work guaranteed to fit inside the previous text stream.
                outside_ms = (max(0, lo - entry.start) + max(0, entry.end - hi)) * 1000
                duration = entry.prepare_ms if path == "patch" else entry.encode_ms
                overlap += max(0, min(duration, entry.prepare_ms) - outside_ms)
        stats.update(vision_path=path, speculative_bytes=self.background_bytes,
                     vision_wait_ms=round((monotonic() - start) * 1000, 2),
                     vision_encode_ms=round(sum(r.encode_ms for r in records.values()), 2),
                     vision_prepare_ms=round(sum(r.prepare_ms for r in records.values()), 2),
                     vision_ready=ready,
                     vision_overlap_ms=round(overlap, 2),
                     vision_superseded=self.superseded, vision_errors=self.failed)
        self.superseded = self.failed = self.background_bytes = 0
        return [records[key].value for key in keys] if records else selected

    async def clear(self):
        self.finish(None)
        self.visible.clear()
        tasks = list(self.inflight.values())
        if self.task:
            tasks.append(self.task)
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        self.task = None
        self.prepared.clear()
        self.superseded = self.failed = self.background_bytes = 0
