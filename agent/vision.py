"""Keep the latest display frame and map model coordinates to desktop pixels."""

import asyncio
from collections import deque
from dataclasses import dataclass, field, replace
from io import BytesIO
from math import ceil
from time import monotonic

from PIL import Image, ImageChops


def _jpeg(image):
    buf = BytesIO()
    image.save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def _different(a, b):
    diff = ImageChops.difference(a, b)
    return sum(diff.histogram()[32:]) > diff.width * diff.height * .08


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
    detail: Image.Image | None = field(default=None, repr=False)
    capture_ms: float | None = None
    encoding_ms: float = 0
    controls: tuple = field(default=(), repr=False)
    # Keep only the normal view and the most recent inspection for this image.
    views: dict[str, tuple[tuple[int, ...], bytes]] = field(default_factory=dict, repr=False)

    @classmethod
    def decode(cls, seq, jpeg, *, window_id=None, captured=None, encoding_s=0, grid=None):
        received = monotonic() - encoding_s
        with Image.open(BytesIO(jpeg)) as image:
            if image.format != "JPEG" or image.width * image.height > 16_000_000:
                raise ValueError("Bad source frame")
            rgb = image.convert("RGB")
        detail = None
        if grid and tuple(grid) != rgb.size:
            # An inspection can carry extra samples on the same native input grid.
            if not (0 < grid[0] <= rgb.width and 0 < grid[1] <= rgb.height):
                raise ValueError("Bad window grid")
            detail = rgb
            rgb = rgb.resize(tuple(grid), Image.Resampling.LANCZOS)
            jpeg = _jpeg(rgb)
        thumb = rgb.resize((128, 80), Image.Resampling.BILINEAR).convert("L")
        return cls(seq, rgb, thumb, captured, received, jpeg, window_id, detail,
                   encoding_ms=round(encoding_s * 1000, 2))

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
        if _different(self.thumbnail, newer.thumbnail):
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
        self.detail_window = None
        self.observation_metrics = {}
        self.dispatch_metrics = {}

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
            self.current = replace(self.current, seq=seq, captured=captured, local_time=monotonic() - encoding_s,
                                   encoding_ms=round(encoding_s * 1000, 2))
            self.updated.set()
            return
        self.current = Frame.decode(seq, jpeg, captured=captured, encoding_s=encoding_s)
        self.updated.set()

    async def act(self, command, observed: Frame):
        self.dispatch_metrics = {}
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
        src = frame.detail if box and frame.detail is not None else frame.pixels
        sx, sy = src.width / frame.pixels.width, src.height / frame.pixels.height
        region = round(l * sx), round(t * sy), round(r * sx), round(b * sy)
        self.size = fit(region[2] - region[0], region[3] - region[1], budget)
        if src is frame.pixels and not self.is_crop and self.size == frame.pixels.size:
            self.jpeg = frame.source
            return
        slot = "inspection" if box else "full"
        key = (*self.box, *self.size)
        cached = frame.views.get(slot)
        if cached and cached[0] == key:
            self.jpeg = cached[1]
            return
        if self.is_crop:
            src = src.crop(region)
        if self.size != src.size:
            src = src.resize(self.size, Image.Resampling.LANCZOS)
        self.jpeg = _jpeg(src)
        frame.views[slot] = key, self.jpeg

    def project(self, region):
        """Project a change rectangle from the input grid onto a whole view."""
        x, y, right, bottom = region
        w, h = self.size
        width, height = self.frame.pixels.size
        return x * w // width, y * h // height, ceil(right * w / width), ceil(bottom * h / height)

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


def action_views(frame, window, desktop):
    """Spend more pixels on the only view of a covered or off-display target."""
    if window is None:
        return View(frame, 768), None
    visible = desktop.get("target_visibility") == "visible"
    return View(frame, 384), View(window, 768 if visible else 1024)


class Keyframes:
    """One instruction's visual history. Store JPEGs, never actionable views."""

    def __init__(self):
        self.frames = deque(maxlen=4)
        self.last = None

    def observe(self, turn, view):
        frame = view.frame
        if self.last:
            previous, target, thumbnail, jpeg = self.last
            if target != frame.window_id or _different(thumbnail, frame.thumbnail):
                self.frames.append((previous, target, jpeg))
        self.last = turn, frame.window_id, frame.thumbnail, view.jpeg

    def describe(self):
        if not self.frames:
            return ""
        choices = [f"{turn} {'window' if target is not None else 'display'}" for turn, target, _ in self.frames]
        return "Past views available via recall: " + ", ".join(choices) + ".\n"

    def get(self, turn):
        for past, _, jpeg in self.frames:
            if past == turn:
                return jpeg
        raise ValueError("No saved view for that turn. Choose a listed turn.")

