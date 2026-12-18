"""Schedule one speculative image at a time while the agent receives a reply."""
import asyncio
from collections import OrderedDict
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
import logging
from time import monotonic

from .vision import RGB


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
    """Hold prepared results within one session. Selection never waits for work."""

    capacity = 16

    def __init__(self, mode: str, prepare: Callable[[RGB], Awaitable[tuple[object, float]]]):
        self.mode = mode
        self.prepare = prepare
        self.prepared: OrderedDict[str, Prepared] = OrderedDict()
        self.pending: OrderedDict[int, RGB] = OrderedDict()
        self.task = None
        self.encoding = None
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
        if key in self.visible or key == self.encoding or key in self.prepared:
            self.pending.pop(display, None)
            return
        if display in self.pending:
            self.superseded += 1
        self.pending[display] = image
        if self.task is None or self.task.done():
            self.task = asyncio.create_task(self._encode())

    async def _encode(self):
        while self.pending and self.generating:
            _, image = self.pending.popitem(last=False)
            key = image.digest
            if key in self.prepared:  # The same image was queued by another display.
                continue
            self.encoding = key
            start = monotonic()
            try:
                value, encode_ms = await self.prepare(image)
            except Exception as error:
                # Discard the prediction. The next observation can always use pixels.
                self.failed += 1
                logging.warning("Background visual encoding failed (%s)", type(error).__name__)
                continue
            finally:
                self.encoding = None
            self.prepared[key] = Prepared(value, start, monotonic(), encode_ms)
            self.background_bytes += image.nbytes
            if len(self.prepared) > self.capacity:
                self.prepared.popitem(last=False)

    def select(self, images, stats):
        start = monotonic()
        selected = [image for image in images if image is not None]
        keys = [image.digest for image in selected]
        # One prompt consumes a single representation. Take strong references
        # now so a later eviction cannot invalidate an in-flight observation.
        records = {}
        path = "pixels" if selected else "unchanged"
        if keys and all(key in self.prepared for key in keys):
            records = {key: self.prepared[key] for key in keys}
            selected = [records[key].value for key in keys]
            path = "patch" if self.mode == "prepare" else "embed"
        overlap = 0
        if self.last_decode:
            lo, hi = self.last_decode
            for entry in records.values():
                # Count only work guaranteed to fit inside the previous text stream.
                outside_ms = (max(0, lo - entry.start) + max(0, entry.end - hi)) * 1000
                duration = entry.prepare_ms if path == "patch" else entry.encode_ms
                overlap += max(0, duration - outside_ms)
        stats.update(vision_path=path, rgb_bytes_sent=0, speculative_bytes=self.background_bytes,
                     vision_wait_ms=round((monotonic() - start) * 1000, 2),
                     vision_encode_ms=round(sum(r.encode_ms for r in records.values()), 2),
                     vision_prepare_ms=round(sum(r.prepare_ms for r in records.values()), 2),
                     vision_ready=len(keys) if records else 0,
                     vision_overlap_ms=round(overlap, 2),
                     vision_superseded=self.superseded, vision_errors=self.failed)
        self.superseded = self.failed = self.background_bytes = 0
        return selected

    async def clear(self):
        self.finish(None)
        self.visible.clear()
        if self.task:
            self.task.cancel()
            await asyncio.gather(self.task, return_exceptions=True)
            self.task = None
        self.prepared.clear()
        self.superseded = self.failed = self.background_bytes = 0
