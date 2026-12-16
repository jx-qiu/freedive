"""Keep the latest display frame and map model coordinates to desktop pixels."""

import asyncio
from dataclasses import dataclass, field, replace
from io import BytesIO
from math import ceil
from time import monotonic

from PIL import Image, ImageChops


def fit(width: int, height: int, budget: int) -> tuple[int, int]:
    """Largest aspect-preserving fit on the logical 32 px tile grid."""
    if budget < 1:
        raise ValueError("Tile budget must be positive")
    if ceil(width / 32) * ceil(height / 32) <= budget:
        return width, height
    lo, hi = 0., 1.
    for _ in range(20):
        mid = (lo + hi) / 2
        if ceil(width * mid / 32) * ceil(height * mid / 32) > budget:
            hi = mid
        else:
            lo = mid
    return max(1, round(width * lo)), max(1, round(height * lo))


@dataclass
class Frame:
    seq: int
    pixels: Image.Image
    thumbnail: Image.Image
    captured: float | None  # Native session clock shared with command results.
    local_time: float  # Local receipt time minus native encoding time.
    source: bytes = field(repr=False)
    window_id: int | None = None
    controls: tuple = field(default=(), repr=False)
    # Keep only the normal view and the most recent inspection for this image.
    views: dict[str, tuple[tuple[int, ...], bytes]] = field(default_factory=dict, repr=False)

    @classmethod
    def decode(cls, seq, jpeg, *, window_id=None, captured=None, encoding_s=0):
        received = monotonic() - encoding_s
        with Image.open(BytesIO(jpeg)) as image:
            if image.format != "JPEG" or image.width * image.height > 16_000_000:
                raise ValueError("Bad source frame")
            rgb = image.convert("RGB")
        thumb = rgb.resize((128, 80), Image.Resampling.BILINEAR).convert("L")
        return cls(seq, rgb, thumb, captured, received, jpeg, window_id)

    @property
    def age_ms(self) -> int:
        return round((monotonic() - self.local_time) * 1000)

    def changed_region(self, newer: "Frame"):
        """Locate small UI updates, including checks and text edits, on a window."""
        if self.window_id != newer.window_id or self.pixels.size != newer.pixels.size:
            return (0, 0, *newer.pixels.size)
        if self.source == newer.source:
            return None
        delta = ImageChops.difference(self.pixels.convert("L"), newer.pixels.convert("L"))
        mask = delta.point([0] * 40 + [255] * 216)
        return mask.getbbox() if mask.histogram()[255] >= 16 else None

    def stale(self, newer, command):
        return self.changed(newer, command.point) or (
            command.destination is not None and self.changed(newer, command.destination))

    def changed(self, newer: "Frame", point: tuple[int, int] | None = None) -> bool:
        if self.window_id != newer.window_id:
            return True
        if self.pixels is newer.pixels:
            return False
        if self.pixels.size != newer.pixels.size:
            return True
        diff = ImageChops.difference(self.thumbnail, newer.thumbnail)
        if sum(diff.histogram()[32:]) > diff.width * diff.height * .08:
            return True
        if point:
            x, y = point
            patch = (max(0, x - 24), max(0, y - 24),
                     min(x + 24, self.pixels.width), min(y + 24, self.pixels.height))
            a = self.pixels.crop(patch).convert("L")
            b = newer.pixels.crop(patch).convert("L")
            return sum(ImageChops.difference(a, b).histogram()[40:]) > a.width * a.height * .12
        return False


class Screen:
    def __init__(self):
        self.current: Frame | None = None
        self.keyboard_window: Frame | None = None
        self.updated = asyncio.Event()
        self.stopped = asyncio.Event()
        self.reason = "User interrupted"
        self.posted_at = None
        self.ack_seq = -1

    def stop(self, reason: str):
        if not self.stopped.is_set():
            self.reason = reason
        self.stopped.set()
        self.updated.set()

    def push(self, seq: int, jpeg: bytes, *, captured: float | None = None, encoding_s: float = 0):
        if self.current and seq <= self.current.seq:
            return
        if self.current and jpeg == self.current.source:
            # An identical heartbeat still satisfies a post-action capture barrier.
            self.current = replace(self.current, seq=seq, captured=captured, local_time=monotonic() - encoding_s)
            self.updated.set()
            return
        self.current = Frame.decode(seq, jpeg, captured=captured, encoding_s=encoding_s)
        self.updated.set()

    async def act(self, command, observed: Frame):
        if self.stopped.is_set():
            raise RuntimeError(self.reason)
        latest = self.current
        targets_window = command.window_id is not None or (
            self.keyboard_window is not None and command.verb in {"type", "press"})
        if not targets_window and observed.stale(latest, command):
            return "Stale target. Observe again."
        error = await self.dispatch(command, latest)
        if not error:
            self.ack_seq = self.current.seq
        return error

    def after_action(self, frame: Frame) -> bool:
        # A frame can arrive before its action's ACK or be in flight when input is posted.
        if self.posted_at is not None and frame.captured is not None:
            return frame.captured > self.posted_at
        return frame.seq > self.ack_seq

    async def latest(self, timeout: float = 8, *, after_seq: int = -1) -> Frame:
        async with asyncio.timeout(timeout):
            while not self.stopped.is_set():
                if self.current and self.current.seq > after_seq and self.after_action(self.current):
                    return self.current
                self.updated.clear()
                await self.updated.wait()
        raise RuntimeError(self.reason)

    async def observe(self, *, after_seq: int = -1) -> tuple[Frame, dict | None]:
        """Synthetic screens have no macOS app state."""
        return await self.latest(after_seq=after_seq), None


class View:
    def __init__(self, frame: Frame, budget: int, box: tuple[int, int, int, int] | None = None):
        self.frame = frame
        self.box = box or (0, 0, *frame.pixels.size)
        self.is_crop = self.box != (0, 0, *frame.pixels.size)
        l, t, r, b = self.box
        self.size = fit(r - l, b - t, budget)
        if not self.is_crop and self.size == frame.pixels.size:
            self.jpeg = frame.source
            return
        slot = "inspection" if box else "full"
        key = (*self.box, *self.size)
        cached = frame.views.get(slot)
        if cached and cached[0] == key:
            self.jpeg = cached[1]
            return
        src = frame.pixels
        if self.is_crop:
            src = src.crop(self.box)
        if self.size != src.size:
            src = src.resize(self.size, Image.Resampling.LANCZOS)
        buf = BytesIO()
        src.save(buf, format="JPEG", quality=90)
        self.jpeg = buf.getvalue()
        frame.views[slot] = key, self.jpeg

    def point(self, x: int, y: int):
        w, h = self.size
        if not (0 <= x < w and 0 <= y < h):
            raise ValueError("Point outside current image")
        l, t, r, b = self.box
        return l + int((x + .5) * (r - l) / w), t + int((y + .5) * (b - t) / h)

    def controls(self):
        """Express accessible control centers in this image's pixel grid."""
        l, t, r, b = self.box
        width, height = self.size
        for control in self.frame.controls:
            x, y = control["center"]
            if l <= x < r and t <= y < b:
                yield (x - l) * width // (r - l), (y - t) * height // (b - t), control

    def crop(self, x: int, y: int, w: int, h: int):
        if w <= 0 or h <= 0:
            raise ValueError("Empty inspection rectangle")
        width, height = self.size
        if x < 0 or y < 0 or x + w > width or y + h > height:
            raise ValueError("Inspection rectangle outside current image")
        l, t, r, b = self.box
        return (l + x * (r - l) // width, t + y * (b - t) // height,
                l + ceil((x + w) * (r - l) / width), t + ceil((y + h) * (b - t) / height))

