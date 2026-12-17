"""Direct loopback RGB transport and speculative vision during language generation."""
import asyncio
from collections import OrderedDict
import json
import logging
import struct
from time import monotonic

from websockets.asyncio.client import connect
from websockets.exceptions import WebSocketException


class Images:
    """A connection owns the gateway's ring of immutable, content-addressed images."""

    def __init__(self, model, mode):
        self.model = model
        self.mode = mode
        self.ws = None
        self.owner = None
        self.capacity = 0
        self.entries = OrderedDict()

    async def close(self):
        self.entries.clear()
        self.owner = None
        if self.ws:
            ws, self.ws = self.ws, None
            await ws.close()

    async def upload(self, image):
        if self.ws is not None and self.ws.close_code is not None:
            await self.close()
        if image.digest in self.entries:
            return 0
        try:
            async with asyncio.timeout(self.model.timeout):
                if not self.ws:
                    url = self.model.url.geturl() + "/vision?mode=" + self.mode
                    self.ws = await connect(url, proxy=None, compression=None,
                                            additional_headers=self.model.headers,
                                            open_timeout=6, close_timeout=1)
                    info = json.loads(await self.ws.recv())
                    self.owner, self.capacity = info["owner"], info["capacity"]
                start = monotonic()
                await self.ws.send([struct.pack("!II", *image.size), image.data])
                result = json.loads(await self.ws.recv())
                if result["key"] != image.digest:
                    raise ValueError("RGB digest mismatch")
                result.update(start=start, end=monotonic())
                self.entries[image.digest] = result
                if len(self.entries) > self.capacity:
                    self.entries.popitem(last=False)
                return len(image.data)
        except (Exception, asyncio.CancelledError):
            # A partial write or unread receipt invalidates the entire ring.
            await self.close()
            raise


class VisualPipeline:
    """A slow prediction can never stall fresh pixels on the demand connection."""

    def __init__(self, model, mode):
        self.mode = mode
        self.pixels = Images(model, "pixels")
        self.prepared = Images(model, "patch" if mode == "prepare" else "embed")
        self.pending = OrderedDict()
        self.task = None
        self.encoding = None
        self.generating = False
        self.pinned = False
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
        self.pinned = False
        self.last_decode = (first_token, monotonic()) if first_token else None
        self.pending.clear()

    def offer(self, display, image):
        if not self.generating or self.mode not in ("overlap", "prepare"):
            return
        key = image.digest
        if key in self.visible or key == self.encoding or key in self.prepared.entries:
            self.pending.pop(display, None)
            return
        if display in self.pending:
            self.superseded += 1
        self.pending[display] = image
        self._schedule()

    def consumed(self):
        # The first token proves the gateway resolved every image reference.
        self.pinned = False
        self._schedule()

    def _schedule(self):
        if self.pending and not self.pinned and (self.task is None or self.task.done()):
            self.task = asyncio.create_task(self._encode())

    async def _encode(self):
        try:
            while self.pending and self.generating and not self.pinned:
                _, image = self.pending.popitem(last=False)
                self.encoding = image.digest
                self.background_bytes += await self.prepared.upload(image)
        except (WebSocketException, OSError, ValueError, KeyError) as error:
            # Speculation is disposable. The normal foreground request will
            # independently send fresh pixels, never retry a generation.
            self.failed += 1
            logging.warning("Background visual encoding failed (%s)", type(error).__name__)
        finally:
            self.encoding = None

    async def select(self, images, stats):
        start = monotonic()
        selected = [image for image in images if image is not None]
        keys = [image.digest for image in selected]
        # vLLM processes one modality as either pixels or embeddings per prompt.
        # A partial or stale prediction must never replace a newer observation.
        # An upload from the previous turn may still evict the oldest key.
        protected = self.prepared.entries.copy()
        if self.encoding and protected and len(protected) == self.prepared.capacity:
            protected.popitem(last=False)
        ready = (self.prepared.ws is not None and self.prepared.ws.close_code is None
                 and all(key in protected for key in keys))
        # Control and image messages travel on different sockets. Prevent a new
        # upload overtaking the prompt and evicting an image before rendering.
        self.pinned = ready
        channel = self.prepared if ready else self.pixels
        sent = 0
        # Inserting a second display can evict a previously cached first
        # display. At most one upload of each distinct image fills the ring.
        required = {image.digest: image for image in selected}
        for _ in required:
            if channel.ws and channel.ws.close_code is not None:
                await channel.close()
            missing = next((image for k, image in required.items() if k not in channel.entries), None)
            if missing is None:
                break
            sent += await channel.upload(missing)
            if len(required) > channel.capacity:
                raise ValueError("Observation exceeds the gateway image cache")
        if not all(key in channel.entries for key in keys):
            raise ValueError("Observation exceeds the gateway image cache")
        records = [channel.entries[key] for key in dict.fromkeys(keys)]
        overlap = 0
        if self.last_decode and ready:
            lo, hi = self.last_decode
            for entry in records:
                # Conservative lower bound. Remove all time outside the observed
                # token stream, including possible queueing and transport.
                outside_ms = (max(0, lo - entry["start"]) + max(0, entry["end"] - hi)) * 1000
                duration = entry["prepare_ms"] if channel.mode == "patch" else entry["encode_ms"]
                overlap += max(0, duration - outside_ms)
        stats.update(vision_path=channel.mode, rgb_bytes_sent=sent,
                     vision_wait_ms=round((monotonic() - start) * 1000, 2),
                     vision_encode_ms=round(sum(r["encode_ms"] for r in records), 2),
                     vision_prepare_ms=round(sum(r.get("prepare_ms", 0) for r in records), 2),
                     vision_ready=len(keys) if ready else 0,
                     vision_overlap_ms=round(overlap, 2),
                     vision_superseded=self.superseded, vision_errors=self.failed,
                     speculative_bytes=self.background_bytes)
        self.superseded = self.failed = self.background_bytes = 0
        return channel.owner

    async def clear(self):
        self.finish(None)
        self.visible.clear()
        if self.task:
            self.task.cancel()
            await asyncio.gather(self.task, return_exceptions=True)
            self.task = None
        await asyncio.gather(self.pixels.close(), self.prepared.close())
        self.superseded = self.failed = self.background_bytes = 0
