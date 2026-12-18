"""Keep the latest frame of each display and map image coordinates to its pixels."""

import asyncio
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from functools import cached_property
from hashlib import sha256
from io import BytesIO
from math import ceil
from struct import pack
from threading import Lock
from time import monotonic

from PIL import Image, ImageChops

CHANGE_THRESHOLD = .08
THUMBNAIL_SIZE = (128, 80)
DISPLAY_TILES = 1536


def _jpeg(image):
    buf = BytesIO()
    image.save(buf, format="JPEG", quality=90)
    return buf.getvalue()


@dataclass(frozen=True, init=False)
class RGB:
    """A model-sized view. Consumers share the native image as read-only."""

    size: tuple[int, int] = field(compare=False)
    native: Image.Image = field(repr=False, compare=False)
    digest: str

    def __init__(self, image: Image.Image, *, take_ownership=False):
        if image.mode != "RGB":
            raise ValueError("Expected RGB pixels")
        if not take_ownership:
            image = image.copy()
        digest = sha256(pack(">II", *image.size))
        digest.update(image.tobytes())
        object.__setattr__(self, "size", image.size)
        object.__setattr__(self, "native", image)
        object.__setattr__(self, "digest", digest.hexdigest())

    @property
    def nbytes(self):
        return self.size[0] * self.size[1] * 3

    @property
    def image(self) -> Image.Image:
        return self.native.copy()

    @cached_property
    def jpeg(self) -> bytes:
        """Produce a diagnostic preview only on request."""
        return _jpeg(self.native)


def _difference(a, b):
    diff = ImageChops.difference(a, b)
    return sum(diff.histogram()[32:]) / (diff.width * diff.height)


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


class NativePixels:
    """Defer full-size RGB conversion until an inspection needs it."""

    def __init__(self, load: Callable[[], Image.Image]):
        self._load = load
        self._lock = Lock()

    def get(self):
        # Heartbeats share this loader. A cancelled inspection may still
        # be running in a worker when the next one starts.
        with self._lock:
            if self._load is not None:
                self._image = self._load()
                self._load = None  # Release the decoded video frame.
            return self._image


@dataclass
class Frame:
    seq: int
    size: tuple[int, int]  # Native input grid, independent of the model view.
    pixels: Image.Image | None  # Decoded video, local fixtures and masked benchmarks.
    thumbnail: Image.Image
    captured: float | None  # Native session clock shared with command results.
    local_time: float  # Local receipt time minus native encoding time.
    source: bytes = field(repr=False)
    display_id: int = 0
    encoding_ms: float = 0
    view_size: tuple[int, int] | None = None
    detail: bytes | None = field(default=None, repr=False)
    # Keep only the normal view and the most recent inspection for this image.
    views: dict[str, tuple[tuple[int, ...], bytes | RGB]] = field(default_factory=dict, repr=False)
    native: NativePixels | None = field(default=None, repr=False)

    def cache_rgb(self, preview: Image.Image):
        self.views["full"] = ((0, 0, *self.size, *preview.size), RGB(preview, take_ownership=True))

    @classmethod
    def decode(cls, seq, jpeg, *, display_id=0, captured=None, encoding_s=0,
               previous=None, received=None):
        local_time = (monotonic() if received is None else received) - encoding_s
        # Reuse identical frames without repeating image processing.
        if previous and previous.display_id == display_id and previous.source == jpeg:
            return replace(previous, seq=seq, captured=captured, local_time=local_time,
                           encoding_ms=round(encoding_s * 1000, 2))
        with Image.open(BytesIO(jpeg)) as image:
            if image.format != "JPEG" or image.width * image.height > 16_000_000:
                raise ValueError("Bad source frame")
            rgb = image.convert("RGB")
        thumb = rgb.resize(THUMBNAIL_SIZE, Image.Resampling.BILINEAR).convert("L")
        return cls(seq, rgb.size, rgb, thumb, captured, local_time, jpeg, display_id,
                   encoding_ms=round(encoding_s * 1000, 2))

    @property
    def age_ms(self) -> int:
        return round((monotonic() - self.local_time) * 1000)

    def same_grid(self, newer: "Frame") -> bool:
        return self.display_id == newer.display_id and self.size == newer.size


class Screen:
    def __init__(self):
        self.frames: dict[int, Frame] = {}
        self.updated = asyncio.Event()
        self.stopped = asyncio.Event()
        self.paused = asyncio.Event()
        self.manual_pause = asyncio.Event()
        self.pause_reason = ""
        self._locked = False
        self._ready = asyncio.Event()
        self.reason = "User interrupted"
        self.observation_metrics = {}
        self.dispatch_metrics = {}

    @property
    def current(self) -> Frame | None:
        return next(iter(self.frames.values()), None)

    @current.setter
    def current(self, frame: Frame | None):
        if frame is None:
            self.frames.clear()
            self.updated.clear()
        else:
            self.frames = {frame.display_id: frame}
            self.updated.set()

    def stop(self, reason: str):
        if not self.stopped.is_set():
            self.reason = reason
        self.stopped.set()
        self.updated.set()
        self._ready.set()

    def suspend(self, reason=None):
        """Lock and user takeover can overlap. Both must clear before resuming."""
        self._ready.clear()
        if reason is None:
            self._locked = True
            if not self.manual_pause.is_set():
                self.pause_reason = "Desktop locked."
        else:
            self.pause_reason = reason
            self.manual_pause.set()
        self.paused.set()

    def unlock(self):
        self._locked = False
        if not self.manual_pause.is_set():
            self._ready.set()

    def allow_resume(self):
        self.manual_pause.clear()
        if not self._locked:
            self._ready.set()

    async def resume(self):
        while not self._ready.is_set():
            await self._ready.wait()
        if self.stopped.is_set():
            raise RuntimeError(self.reason)
        self.paused.clear()

    async def drain_inputs(self):
        """Finish submitted inputs before handing control back to the user."""

    async def cancel_inputs(self):
        """Release held input and discard any commands still waiting to run."""

    def push(self, seq: int, jpeg: bytes, *, display_id=0, captured: float | None = None, encoding_s: float = 0):
        previous = self.frames.get(display_id)
        if previous and seq <= previous.seq:
            return
        self.frames[display_id] = Frame.decode(seq, jpeg, display_id=display_id, previous=previous,
                                               captured=captured, encoding_s=encoding_s)
        self.updated.set()

    async def act(self, command, observed: Frame):
        self.dispatch_metrics = {}
        if self.stopped.is_set():
            raise RuntimeError(self.reason)
        if command.point:
            latest = self.frames.get(command.display_id)
            if not latest or not observed.same_grid(latest):
                return "Display changed or disconnected"
        return await self.dispatch(command, observed)

    async def latest(self, timeout: float = 8) -> Frame:
        try:
            async with asyncio.timeout(timeout):
                while not self.stopped.is_set():
                    if self.current:
                        return self.current
                    self.updated.clear()
                    await self.updated.wait()
        except TimeoutError:
            raise TimeoutError(f"Timed out after {timeout:g}s waiting for the first display frame") from None
        raise RuntimeError(self.reason)

    async def observe(self, inspection=None) -> tuple[tuple[Frame, ...], dict | None]:
        await self.latest()
        return tuple(self.frames.values()), None


class UnavailableTarget(ValueError):
    """An action needs coordinates or a cursor unavailable in this observation."""


class View:
    def __init__(self, frame: Frame, budget: int = DISPLAY_TILES, box: tuple[int, int, int, int] | None = None):
        self.frame = frame
        self.box = box or (0, 0, *frame.size)
        self.is_detail = box is not None
        l, t, r, b = self.box
        if frame.source and frame.view_size is not None and not self.is_detail:
            self.size = frame.view_size
            self.image = frame.source
            return
        self.size = fit(r - l, b - t, budget)
        if frame.pixels is None and frame.native is None:
            if frame.detail is None:
                raise UnavailableTarget("Inspection unavailable")
            self.image = frame.detail
            return
        if self.size == frame.size and frame.source:
            self.image = frame.source
            return
        slot = "inspection" if self.is_detail else "full"
        key = (*self.box, *self.size)
        cached = frame.views.get(slot)
        if cached and cached[0] == key:
            self.image = cached[1]
            return
        src = frame.native.get() if frame.native else frame.pixels
        if self.is_detail:
            src = src.crop(self.box)
        if self.size != src.size:
            src = src.resize(self.size, Image.Resampling.LANCZOS)
        self.image = _jpeg(src) if frame.source else RGB(src, take_ownership=True)
        frame.views[slot] = key, self.image

    @property
    def jpeg(self) -> bytes:
        return self.image.jpeg if isinstance(self.image, RGB) else self.image

    def point(self, x: int, y: int):
        w, h = self.size
        if not (0 <= x < w and 0 <= y < h):
            raise UnavailableTarget("Point outside current image")
        l, t, r, b = self.box
        return l + int((x + .5) * (r - l) / w), t + int((y + .5) * (b - t) / h)

    def crop(self, x: int, y: int, w: int, h: int):
        if w <= 0 or h <= 0:
            raise ValueError("Empty inspection rectangle")
        width, height = self.size
        if x < 0 or y < 0 or x + w > width or y + h > height:
            raise UnavailableTarget("Inspection rectangle outside current image")
        l, t, r, b = self.box
        return (l + x * (r - l) // width, t + y * (b - t) // height,
                l + ceil((x + w) * (r - l) / width), t + ceil((y + h) * (b - t) / height))


def action_views(frames):
    """Keep each display at the same resolution regardless of monitor count."""
    return tuple(View(frame) for frame in frames)


@dataclass(frozen=True)
class PastView:
    turn: int
    number: int
    thumbnail: Image.Image
    image: bytes | RGB

    @property
    def jpeg(self) -> bytes:
        return self.image.jpeg if isinstance(self.image, RGB) else self.image


class Keyframes:
    """Keep up to four past images without retaining full decoded displays."""

    def __init__(self):
        self.frames: deque[PastView] = deque(maxlen=4)
        self.last: dict[int, PastView] = {}

    def observe(self, turn, views) -> bool:
        # recall TURN identifies one image. Favor the largest visual change
        # when more than one display changed on the same turn.
        current = {}
        best = None
        threshold = CHANGE_THRESHOLD
        for number, view in enumerate(views, 1):
            frame = view.frame
            previous = self.last.get(frame.display_id)
            current[frame.display_id] = PastView(turn, number, frame.thumbnail, view.image)
            if previous and previous.thumbnail is not frame.thumbnail:
                change = _difference(previous.thumbnail, frame.thumbnail)
                if change > threshold:
                    best, threshold = previous, change
        self.last = current
        if best:
            self.frames.append(best)
        return best is not None

    def describe(self):
        if not self.frames:
            return ""
        choices = [f"{item.turn} display {item.number}" for item in self.frames]
        return "Past views available via recall: " + ", ".join(choices) + ".\n"

    def get(self, turn):
        for item in self.frames:
            if item.turn == turn:
                return item
        raise ValueError("No saved view for that turn. Choose a listed turn.")
