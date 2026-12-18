"""The agent's desktop, backed by a WebSocket carrying video and control messages."""

import asyncio
from collections.abc import Callable
from dataclasses import dataclass, replace
from time import monotonic
from typing import Protocol, runtime_checkable

from av import VideoFrame
from PIL import Image

from agent.actions import native_line
from agent.vision import DISPLAY_TILES, RGB, ModelImage, THUMBNAIL_SIZE, Frame, NativePixels, Screen, View, fit


INPUT_ERRORS = {"invalidCommand", "application", "unknownKey", "eventCreation", "keyHeld", "mouseHeld"}


@runtime_checkable
class DevicePicture(Protocol):
    width: int
    height: int

    def prepare(self, seq, captured, local, display, previous) -> Frame: ...


@dataclass
class PendingInput:
    verb: str
    receipt: asyncio.Future
    # Shared with the originating turn. Results can arrive many turns later.
    outcome: dict

    def finish(self, status, error=None):
        self.outcome["status"] = status
        if error and status == "failed":
            self.outcome["error"] = error
        if not self.receipt.done():
            self.receipt.set_result(error)


@dataclass
class Sample:
    meta: dict
    video: VideoFrame | DevicePicture
    received: float
    ready: asyncio.Future[Frame] | None = None

    @property
    def confirmed(self):
        return self.meta.get("confirmed", self.meta["captured"])

    def prepare(self, previous):
        m = self.meta
        # The server's clock starts at media arrival. Only compare Mac timestamps
        # with each other, including the idle interval of an unchanged frame.
        local = self.received - (self.confirmed - m["captured"])
        if previous and previous.captured == m["captured"]:
            return replace(previous, seq=m["seq"], local_time=local, encoding_ms=0)
        if isinstance(self.video, DevicePicture):
            return self.video.prepare(m["seq"], m["captured"], local, m["display"], previous)
        start = monotonic()
        # Fuse YUV conversion and scaling. Keep the decoded video for precise
        # inspection crops, without allocating a full-size RGB image up front.
        size = self.video.width, self.video.height
        w, h = fit(*size, DISPLAY_TILES)
        preview = self.video.to_image(width=w, height=h, interpolation="LANCZOS")
        thumb = preview.resize(THUMBNAIL_SIZE, Image.Resampling.BILINEAR).convert("L")
        pixels = preview if size == preview.size else None
        frame = Frame(m["seq"], size, pixels, thumb, m["captured"], local, m["display"],
                      native=NativePixels(self.video.to_image) if pixels is None else None)
        frame.cache_view(RGB(preview, take_ownership=True))
        frame.encoding_ms = round((monotonic() - start) * 1000, 2)
        return frame


class RemoteScreen(Screen):
    video_timeout = 8

    def __init__(self, send, *, execute: bool, fixture=False, on_frame: Callable[[int, ModelImage], None] | None = None):
        super().__init__()
        self.send = send
        self.dry_run = not execute
        self.simulated = self.dry_run or fixture
        self.epoch = 0
        self.displays = {}
        self.samples: dict[int, Sample] = {}
        self.on_frame = on_frame
        self._workers: dict[int, asyncio.Task] = {}
        self._prepared_digest: dict[int, str] = {}
        self._selected: dict[int, Sample] = {}
        self._observing = asyncio.Lock()
        self._watchdog = None
        self._serial = 0
        self._pending: dict[int, PendingInput] = {}
        self._last_pointer = 0
        self._observed_at = None
        self._last_input = None
        # Per-target alignment is diagnostic. A receipt cannot tell us when the app redraws.
        self._completed: dict[int, tuple[int, float]] = {}
        self.failures = []

    def layout(self, epoch, displays):
        if epoch <= self.epoch or self.stopped.is_set():
            return
        if self.displays:
            raise ValueError("Pause before changing display layout")
        sizes = {d["id"]: (d["shotWidth"], d["shotHeight"]) for d in displays}
        if not sizes or len(sizes) != len(displays):
            raise ValueError("Expected a nonempty layout with unique display IDs")
        self.epoch = epoch
        self.displays = sizes
        self._watchdog = asyncio.get_running_loop().call_later(self.video_timeout, self._check_video)
        self.updated.set()

    def _check_video(self):
        # A healthy control channel does not imply a healthy media stream.
        oldest = min((s.received for s in self.samples.values()), default=0)
        remaining = self.video_timeout - (monotonic() - oldest)
        if len(self.samples) < len(self.displays) or remaining <= 0:
            self.stop("Display video interrupted")
        else:
            self._watchdog = asyncio.get_running_loop().call_later(remaining, self._check_video)

    def video(self, meta, frame):
        display = meta["display"]
        if meta["epoch"] != self.epoch or display not in self.displays:
            return
        previous = self.samples.get(display)
        if previous and meta["seq"] <= previous.meta["seq"]:
            return
        if (frame.width, frame.height) != self.displays[display]:
            self.stop("Video dimensions disagree with the capture grid")
            return
        # All confirmations of the same capture share one conversion.
        if previous and previous.meta["captured"] == meta["captured"]:
            ready = previous.ready
        else:
            ready = asyncio.get_running_loop().create_future()
        self.samples[display] = Sample(meta, frame, monotonic(), ready)
        if not ready.done() and display not in self._workers:
            self._workers[display] = asyncio.create_task(self._prepare(display, self.epoch))
        self.updated.set()

    async def _prepare(self, display, epoch):
        # No frame FIFO. While converting one picture, keep only the newest
        # arrival plus any snapshot already selected by the agent.
        try:
            while display in self.displays and self.epoch == epoch:
                sample = self._selected.get(display)
                if sample is None or sample.ready.done():
                    sample = self.samples[display]
                if sample.ready.done():
                    break
                previous = self.frames.get(display)
                frame = await asyncio.to_thread(sample.prepare, previous)
                if display not in self.displays or self.epoch != epoch:
                    return
                image = View(frame).image
                self._prepared_digest[display] = image.digest
                sample.ready.set_result(frame)
                self.updated.set()
                if self.on_frame:
                    self.on_frame(display, image)
        except Exception as error:
            self.stop(f"Display preparation failed ({type(error).__name__})")
        finally:
            if self._workers.get(display) is asyncio.current_task():
                del self._workers[display]

    def _clear(self, status):
        if self._watchdog:
            self._watchdog.cancel()
            self._watchdog = None
        for task in self._workers.values():
            task.cancel()
        self._workers.clear()
        self._prepared_digest.clear()
        for sample in self._selected.values():
            sample.ready.cancel()
        self._selected.clear()
        self.displays.clear()
        self.samples.clear()
        self.frames.clear()
        self._completed.clear()
        self._observed_at = self._last_input = None
        self._last_pointer = 0
        self.failures.clear()
        for item in self._pending.values():
            item.finish(status)
        self._pending.clear()
        self.updated.set()

    def stop(self, reason):
        super().stop(reason)
        self._clear("unconfirmed")

    def suspend(self, reason=None):
        super().suspend(reason)
        self._clear("interrupted")

    async def pause(self, reason, *, status="paused"):
        if not self.paused.is_set() and not self.stopped.is_set():
            self.send(dict(op="pause", epoch=self.epoch, message=reason, status=status))
            await self.paused.wait()

    async def resume(self):
        # Only a new Mac layout and local permission can rearm execution.
        while not self.stopped.is_set() and not (self.displays and self._ready.is_set()):
            await self._ready.wait()
            if not self.displays and not self.stopped.is_set():
                self.updated.clear()
                await self.updated.wait()
        await super().resume()

    def changed(self):
        # A newer sample may already be converting when a changed view is
        # ready. Keep its identity without retaining an extra video frame.
        return bool(self.failures) or any(
            self._prepared_digest[display] != View(previous).image.digest
            for display, previous in self.frames.items())

    async def observe(self, *, passive=False):
        async with self._observing:
            return await self._observe(passive)

    async def _observe(self, passive):
        start = monotonic()
        if passive and self.frames:
            await self.wait_for_change()
        # Only startup and resume need the first sample from each display.
        # Action turns use whatever video has arrived, even during an input.
        try:
            async with asyncio.timeout(self.video_timeout):
                while not self.displays or len(self.samples) < len(self.displays):
                    if self.stopped.is_set() or self.paused.is_set():
                        break
                    self.updated.clear()
                    await self.updated.wait()
        except TimeoutError:
            raise TimeoutError("Timed out waiting for desktop video") from None
        if self.stopped.is_set():
            raise RuntimeError(self.reason)
        if self.paused.is_set():
            raise asyncio.CancelledError

        epoch = self.epoch
        selected_at = monotonic()
        samples = [self.samples[d] for d in self.displays]
        latest = max(samples, key=lambda s: s.confirmed).meta
        state = dict(held=latest["held"], cursor=latest.get("cursor"))
        if self._observed_at is not None:
            state["elapsed_ms"] = round((selected_at - self._observed_at) * 1000)
        self._observed_at = selected_at
        if self._last_input is not None:
            sent_at, outcome = self._last_input
            state["input_age_ms"] = round((selected_at - sent_at) * 1000)
            # The Mac stamps through at sample confirmation time. Video can
            # cover the input before its separate receipt reaches the server.
            state["after_input"] = tuple(
                sample.meta["through"] >= outcome["id"] and sample.confirmed >= outcome.get("finished", 0)
                for sample in samples)
        if latest["through"] < self._last_pointer:
            state["cursor_behind"] = True
        if self.failures:
            state["input_failed"], self.failures = self.failures, []
        self.observation_metrics = dict(
            epoch=self.epoch, passive=passive, pending=len(self._pending),
            aligned=not self._pending and all(
                self.samples[d].meta["through"] >= serial and self.samples[d].confirmed >= finished
                for d, (serial, finished) in self._completed.items()),
            frame_wait_ms=round((monotonic() - start) * 1000, 2),
            confirmed={d: s.confirmed for d, s in self.samples.items()},
            through={d: s.meta["through"] for d, s in self.samples.items()},
            native_encode_ms={d: s.meta.get("encodeMS") for d, s in self.samples.items()})
        prepare_start = monotonic()
        waiting = [sample.ready for sample in samples if not sample.ready.done()]
        self.observation_metrics["prepared_displays"] = len(samples) - len(waiting)
        if waiting:
            self._selected = dict(zip(self.displays, samples))
            try:
                # Cancelling an observation must not cancel a shared conversion.
                await asyncio.wait(waiting)
            finally:
                self._selected.clear()
        if self.stopped.is_set():
            raise RuntimeError(self.reason)
        if self.paused.is_set() or self.epoch != epoch:
            raise asyncio.CancelledError
        frames = []
        for sample in samples:
            frame = sample.ready.result()
            if frame.seq != sample.meta["seq"]:
                frame = sample.prepare(frame)  # Update heartbeat timing and sequence only.
            frames.append(frame)
        self.observation_metrics["gpu_displays"] = sum(f.device_view is not None for f in frames)
        self.observation_metrics["prepare_ms"] = round((monotonic() - prepare_start) * 1000, 2)
        self.frames = {f.display_id: f for f in frames}
        self.observation_metrics["snapshot_ms"] = round((monotonic() - start) * 1000, 2)
        return tuple(frames), state

    async def dispatch(self, cmd, frame):
        if len(self._pending) >= 12:
            await asyncio.wait([item.receipt for item in self._pending.values()],
                               return_when=asyncio.FIRST_COMPLETED)
        if self.stopped.is_set():
            raise RuntimeError(self.reason)
        if self.paused.is_set():
            raise asyncio.CancelledError
        if self.frames.get(frame.display_id) is not frame:
            return "Observation no longer active"
        self._serial += 1
        confirmed = self.observation_metrics["confirmed"][frame.display_id]
        outcome = dict(id=self._serial, status="queued", epoch=self.epoch, seq=frame.seq,
                       display=cmd.display_id, source_display=frame.display_id,
                       captured=frame.captured, confirmed=confirmed)
        if self.simulated and cmd.point:
            outcome["point"] = cmd.point
        self.dispatch_metrics["native"] = outcome
        receipt = asyncio.get_running_loop().create_future()
        self._pending[self._serial] = PendingInput(cmd.action_name, receipt, outcome)
        start = monotonic()
        try:
            self.send(dict(op="input", id=self._serial, epoch=self.epoch, display=cmd.display_id,
                           seq=frame.seq, sourceDisplay=frame.display_id, line=native_line(cmd)))
        except ConnectionError as error:
            self.stop(str(error))
            raise
        self._last_input = start, outcome
        if cmd.point:
            self._last_pointer = self._serial
        self.dispatch_metrics["send_ms"] = round((monotonic() - start) * 1000, 2)

    def result(self, event):
        if event["epoch"] != self.epoch:
            return
        item = self._pending.pop(event["id"], None)
        if not item:
            return
        started, finished = event["started"], event["finished"]
        # macOS chooses where keys and app launches land. The source image
        # alone cannot tell us which display should show their effects.
        display = item.outcome["display"]
        targets = self.displays if display is None else (display,)
        for target in targets:
            self._completed[target] = event["id"], finished
        item.outcome.update(started=started, finished=finished,
                            queue_ms=round((started - event["received"]) * 1000, 2),
                            execution_ms=round((finished - started) * 1000, 2),
                            capture_to_input_ms=round((started - item.outcome["captured"]) * 1000, 2),
                            confirmed_to_input_ms=round((started - item.outcome["confirmed"]) * 1000, 2))
        if error := event.get("error"):
            code = error if error in INPUT_ERRORS else "execution"
            self.failures.append([item.verb, code])
            self.updated.set()
            item.finish("failed", code)
        else:
            item.finish("simulated" if self.simulated else "completed")

    async def drain_inputs(self):
        if self._pending:
            await asyncio.wait([item.receipt for item in self._pending.values()])

    async def cancel_inputs(self):
        if self.displays:
            try:
                self.send(dict(op="cancel", epoch=self.epoch, id=self._serial))
            except ConnectionError:
                pass  # The Mac releases held input locally on disconnect.
            finally:
                self._clear("unconfirmed")
