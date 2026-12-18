"""Native H.264 bridge for the guarded Safari benchmark."""

import asyncio
from dataclasses import dataclass
import json
from types import SimpleNamespace

import av

from agent.actions import native_line
from agent.vision import Frame, Screen
from transport.client import header, native


@dataclass(frozen=True)
class VideoRef:
    """The input grid and sequence are sufficient to target a native action."""

    display_id: int
    size: tuple[int, int]
    seq: int

    def same_grid(self, newer):
        return self.display_id == newer.display_id and self.size == newer.size


class Desktop(Screen):
    # Masked benchmarks decode locally and supply their own sanitized stream.
    decode = False

    def __init__(self, execute, *, fixture=False):
        super().__init__()
        if not fixture and not execute:
            raise ValueError("Native benchmarks require --execute")
        self.simulated = fixture
        self._args = SimpleNamespace(execute=execute, fixture=fixture)
        self.displays = {}
        self._images = {}
        self._forward = None
        self._serial = 0
        self._receipt = None
        self._lock = asyncio.Lock()

    async def __aenter__(self):
        self._session = native(self._args, overlay=False)
        self.proc = await self._session.__aenter__()
        self._reader = asyncio.create_task(self._read())
        try:
            async with asyncio.timeout(8):
                await self.updated.wait()
                if self.stopped.is_set():
                    raise RuntimeError(self.reason)
        except BaseException:
            await self.__aexit__(None, None, None)
            raise
        return self

    async def __aexit__(self, *args):
        self._reader.cancel()
        await asyncio.gather(self._reader, return_exceptions=True)
        await self._session.__aexit__(*args)

    async def _read(self):
        try:
            layout = await header(self.proc)
            if layout["event"] != "layout":
                raise RuntimeError(layout.get("reason", "Desktop unavailable"))
            self.displays = {d["id"]: d for d in layout["displays"]}
            if self.decode:
                self._decoders = {d: av.CodecContext.create("h264", "r") for d in self.displays}
            waiting_for_up = None
            while True:
                event = await header(self.proc)
                kind = event.pop("event")
                if kind == "video":
                    data = await self.proc.stdout.readexactly(event.pop("bytes"))
                    self._video(event, data)
                    if (waiting_for_up == self._serial == event["through"] and "mouse1" not in event["held"]
                            and self._receipt and not self._receipt.done()):
                        self._receipt.set_result(None)
                        waiting_for_up = None
                elif kind == "result":
                    if event["id"] == self._serial and self._receipt and not self._receipt.done():
                        # The fixture guard approves whole gestures. A move
                        # while the button is down would be an unchecked drag.
                        if not event.get("error") and "mouse1" in event.get("held", ()):
                            waiting_for_up = self._serial
                        else:
                            self._receipt.set_result(event.get("error"))
                elif kind == "cancelled":
                    if event["through"] == self._serial and self._receipt and not self._receipt.done():
                        self._receipt.set_result("Input interrupted")
                elif kind == "paused":
                    raise RuntimeError(event.get("reason", "Desktop locked"))
                else:
                    raise RuntimeError("Unexpected native event")
        except Exception as error:
            self.stop(str(error))
        finally:
            self.stop("Desktop closed")
            self.proc.stdin.close()  # EOF releases any held inputs.
            if self._receipt and not self._receipt.done():
                self._receipt.set_exception(RuntimeError(self.reason))

    def _video(self, meta, data):
        display = meta["display"]
        d = self.displays[display]
        size = d["shotWidth"], d["shotHeight"]
        if self.decode:
            # Keep each decoder in sync between observations, converting only
            # the latest decoded images to RGB when the harness needs them.
            picture, = self._decoders[display].decode(av.Packet(data))
            if (picture.width, picture.height) != size:
                raise RuntimeError("Native display dimensions changed")
            self._images[display] = picture, meta
        elif self._forward:
            link, progress = self._forward
            # A sample can finish encoding after an action it predates.
            through = progress.through if meta["confirmed"] >= progress.finished else 0
            link.push(dict(meta, epoch=1, through=through), data)
        self.frames[display] = VideoRef(display, size, meta["seq"])
        if len(self.frames) == len(self.displays):
            self.updated.set()

    async def stream(self, link, progress):
        if self.decode:
            raise RuntimeError("Decoded benchmarks must provide their own masked stream")
        self._forward = link, progress
        try:
            await self.stopped.wait()
            raise RuntimeError(self.reason)
        finally:
            self._forward = None
            await self.cancel_inputs()

    async def observe(self):
        if not self.decode:
            raise RuntimeError("Raw benchmarks forward video without local decoding")
        await self.latest()
        images = [self._images[d] for d in self.displays]
        newest = max((meta for _, meta in images), key=lambda m: m["confirmed"])
        state = {key: newest[key] for key in ("held", "pending", "cursor") if key in newest}
        fields = ("seq", "captured", "confirmed", "cursor", "held", "pending")
        state["video"] = {meta["display"]: {key: meta[key] for key in fields if key in meta}
                          for _, meta in images}

        def convert():
            return tuple(Frame.from_image(meta["seq"], picture.to_image(), display_id=meta["display"],
                                          captured=meta["captured"], encoding_s=meta["encodeMS"] / 1000)
                         for picture, meta in images)

        return await asyncio.to_thread(convert), state

    def _send(self, **request):
        self.proc.stdin.write(json.dumps(request).encode() + b"\n")

    async def cancel_inputs(self):
        if not self.stopped.is_set():
            self._send(op="cancel", id=self._serial)
            await self.proc.stdin.drain()

    async def dispatch_and_wait(self, cmd, frame):
        async with self._lock:
            if self.stopped.is_set():
                raise RuntimeError(self.reason)
            source = self.frames.get(frame.display_id)
            if not source or not frame.same_grid(source) or (cmd.point and cmd.display_id != source.display_id):
                return "Display changed or disconnected"
            self._serial += 1
            self._receipt = asyncio.get_running_loop().create_future()
            try:
                self._send(op="input", id=self._serial, line=native_line(cmd), display=cmd.display_id,
                           sourceDisplay=source.display_id, seq=source.seq)
                return await self._receipt
            except asyncio.CancelledError:
                await self.cancel_inputs()
                raise
            finally:
                self._receipt = None
