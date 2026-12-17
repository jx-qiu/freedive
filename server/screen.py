"""The agent's desktop, backed by WebRTC media and an ordered control channel."""

import asyncio
from dataclasses import dataclass, replace
from time import monotonic

from av import VideoFrame
from PIL import Image

from agent.actions import native_line
from agent.desktop import INPUT_ERRORS, PendingInput
from agent.vision import Frame, Screen, THUMBNAIL_SIZE, View


@dataclass
class Sample:
    meta: dict
    video: VideoFrame
    received: float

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
        start = monotonic()
        pixels = self.video.to_image()
        thumb = pixels.resize(THUMBNAIL_SIZE, Image.Resampling.BILINEAR).convert("L")
        frame = Frame(m["seq"], pixels.size, pixels, thumb, m["captured"], local, b"", m["display"])
        View(frame)  # Cache the model-sized JPEG. Keep pixels for inspection.
        frame.encoding_ms = round((monotonic() - start) * 1000, 2)
        return frame


class RemoteScreen(Screen):
    post_input_timeout = .2
    video_timeout = 8

    def __init__(self, send, *, execute: bool, fixture=False):
        super().__init__()
        self.send = send
        self.dry_run = not execute
        self.simulated = self.dry_run or fixture
        self.epoch = 0
        self.displays = {}
        self.samples: dict[int, Sample] = {}
        self._watchdog = None
        self._serial = 0
        self._pending: dict[int, PendingInput] = {}
        # Last completed action per targeted display. None covers keyboard
        # events and app launches whose destination is chosen by macOS.
        self._completed = {}
        self._sync_until = 0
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
        self.samples[display] = Sample(meta, frame, monotonic())
        self.updated.set()

    def _clear(self, status):
        if self._watchdog:
            self._watchdog.cancel()
            self._watchdog = None
        self.displays.clear()
        self.samples.clear()
        self.frames.clear()
        self._completed.clear()
        self._sync_until = 0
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

    async def pause(self, reason):
        if not self.paused.is_set() and not self.stopped.is_set():
            self.send(dict(op="pause", epoch=self.epoch, message=reason))
            await self.paused.wait()

    async def resume(self):
        # Only a new Mac layout and local permission can rearm execution.
        while not self.stopped.is_set() and not (self.displays and self._ready.is_set()):
            await self._ready.wait()
            if not self.displays and not self.stopped.is_set():
                self.updated.clear()
                await self.updated.wait()
        await super().resume()

    def _aligned(self):
        # Inputs in transit cannot be cleared by an empty native queue in an
        # older frame. Require both the receipt and a post-input sample.
        if self._pending:
            return False
        for display, (serial, finished) in self._completed.items():
            targets = self.samples.values() if display is None else (self.samples[display],)
            if not any(s.meta["through"] >= serial and s.confirmed >= finished for s in targets):
                return False
        return True

    async def observe(self, inspection=None):
        start = monotonic()
        while not self.stopped.is_set() and not self.paused.is_set():
            if self.displays and len(self.samples) == len(self.displays):
                if self._aligned() or any(
                    item.verb in ("hold", "drag") for item in self._pending.values()
                ):
                    break
                remaining = min(self._sync_until, start + self.post_input_timeout) - monotonic()
                if remaining <= 0:
                    break
            else:
                remaining = self.video_timeout
            self.updated.clear()
            try:
                async with asyncio.timeout(remaining):
                    await self.updated.wait()
            except TimeoutError:
                if not self.displays or len(self.samples) < len(self.displays):
                    raise TimeoutError("Timed out waiting for desktop video") from None
        if self.stopped.is_set():
            raise RuntimeError(self.reason)
        if self.paused.is_set():
            raise asyncio.CancelledError

        samples = [self.samples[d] for d in self.displays]
        pending = len(self._pending)
        latest = max(samples, key=lambda s: s.confirmed).meta
        state = dict(pending=pending, held=latest["held"], cursor=latest.get("cursor"))
        if self.failures:
            state["input_failed"], self.failures = self.failures, []
        self.observation_metrics = dict(
            epoch=self.epoch, pending=pending, aligned=self._aligned(),
            frame_wait_ms=round((monotonic() - start) * 1000, 2),
            confirmed={d: s.confirmed for d, s in self.samples.items()},
            through={d: s.meta["through"] for d, s in self.samples.items()},
            native_encode_ms={d: s.meta.get("encodeMS") for d, s in self.samples.items()})
        frames = await asyncio.gather(*(asyncio.to_thread(s.prepare, self.frames.get(d))
                                        for d, s in zip(self.displays, samples)))
        if self.stopped.is_set():
            raise RuntimeError(self.reason)
        if self.paused.is_set():
            raise asyncio.CancelledError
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
        self._sync_until = start + self.post_input_timeout
        try:
            self.send(dict(op="input", id=self._serial, epoch=self.epoch, display=cmd.display_id,
                           seq=frame.seq, sourceDisplay=frame.display_id, line=native_line(cmd)))
        except ConnectionError as error:
            self.stop(str(error))
            raise
        self.dispatch_metrics["send_ms"] = round((monotonic() - start) * 1000, 2)

    def result(self, event):
        if event["epoch"] != self.epoch:
            return
        item = self._pending.pop(event["id"], None)
        if not item:
            return
        started, finished = event["started"], event["finished"]
        self._completed[item.outcome["display"]] = event["id"], finished
        self._sync_until = monotonic() + self.post_input_timeout
        item.outcome.update(started=started, finished=finished,
                            queue_ms=round((started - event["received"]) * 1000, 2),
                            execution_ms=round((finished - started) * 1000, 2),
                            capture_to_input_ms=round((started - item.outcome["captured"]) * 1000, 2),
                            confirmed_to_input_ms=round((started - item.outcome["confirmed"]) * 1000, 2))
        if error := event.get("error"):
            code = error if error in INPUT_ERRORS else "execution"
            self.failures.append([item.verb, code])
            item.finish("failed", code)
        else:
            item.finish("simulated" if self.simulated else "completed")
        self.updated.set()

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
