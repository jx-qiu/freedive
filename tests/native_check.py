"""Exercise the real Swift stream and input FIFO on two synthetic displays."""

import asyncio
import json
from types import SimpleNamespace

import av

from transport.client import header, native


class Fixture:
    def __init__(self, proc):
        self.proc = proc
        self.seq = {}
        self.serial = 0

    def send(self, **request):
        self.proc.stdin.write(json.dumps(request).encode() + b"\n")

    async def receive(self, kind):
        while True:
            event = await header(self.proc)
            if event["event"] == "video":
                data = await self.proc.stdout.readexactly(event["bytes"])
                display = event["display"]
                assert event["seq"] == self.seq.get(display, 0) + 1
                if display not in self.seq:
                    assert event["key"] and event["held"] == [] and not event["pending"]
                    assert event["through"] == 0
                    frame, = av.CodecContext.create("h264", "r").decode(av.Packet(data))
                    assert (frame.width, frame.height) == self.sizes[display]
                    r, g, b = frame.to_image().getpixel((frame.width // 2, frame.height // 2))
                    assert g < 30 and (r - b > 200 if display == 11 else b - r > 200)
                self.seq[display] = event["seq"]
                if kind != "video":
                    continue
            assert event["event"] == kind, event
            return event

    async def begin(self):
        displays = (await self.receive("layout"))["displays"]
        assert [(d["id"], d["x"], d["y"], d["width"], d["height"]) for d in displays] == [
            (11, 0, 0, 640, 400), (22, -800, -60, 800, 600)]
        self.sizes = {d["id"]: (d["shotWidth"], d["shotHeight"]) for d in displays}
        assert self.sizes == {11: (1280, 800), 22: (800, 600)}
        self.seq.clear()
        while len(self.seq) < len(displays):
            await self.receive("video")

    def submit(self, line, display=None):
        self.serial += 1
        source = display or 11
        request = dict(op="input", line=line, id=self.serial, display=display,
                       sourceDisplay=source, seq=self.seq[source])
        self.send(**request)
        return request

    async def result(self, request, error=None):
        receipt = await self.receive("result")
        assert all(receipt[k] == request[k] for k in ("id", "sourceDisplay", "seq")), receipt
        assert receipt["received"] <= receipt["started"] <= receipt["finished"]
        assert receipt.get("error") == error, (request, receipt)
        return receipt

    async def interruptible_batch(self):
        await self.result(self.submit("hold shift"))
        held = await self.result(self.submit("hold w 5000"))
        assert held["held"] == ["shift", "w"]
        # A drag still occupies the worker. Queue the interruption immediately
        # behind it and a tap, without racing a video heartbeat.
        self.submit("drag 40 70 90 95", 22)
        self.submit("press b")


async def check():
    async with native(SimpleNamespace(fixture=True, execute=False)) as proc:
        screen = Fixture(proc)
        await screen.begin()
        for line, display in (
            ("open TextEdit", None), ("press cmd+n", None), ("type Hello 世界", None),
            ("press cmd+tab", None), ("click 40 70", 11), ("double 40 70", 22),
            ("click 40 70 right", 11), ("drag 40 70 90 95", 22), ("hold w", None),
            ("hold mouse 10 30 left", 11), ("delta 5 45 -5 15", 11),
            ("release mouse left", None), ("release w", None),
            ("move 10 10", 22), ("scroll 10 10 0 -100", 22),
        ):
            receipt = await screen.result(screen.submit(line, display))
            if line.startswith("delta"):
                assert receipt["held"] == ["w", "mouse1"]

        # Submit the entire batch before reading receipts. Movement and taps
        # must finish in FIFO order while both timed inputs are still down.
        queued = [screen.submit("hold w 5000"), screen.submit("hold mouse 40 70 right 5000", 22),
                  screen.submit("delta 50 80 10 10", 22), screen.submit("press a")]
        results = [await screen.result(request) for request in queued]
        assert [r["held"] for r in results] == [["w"]] + [["w", "mouse2"]] * 3
        assert all(a["finished"] <= b["started"] for a, b in zip(results, results[1:]))
        while (video := await screen.receive("video"))["through"] != screen.serial:
            pass
        assert video["held"] == ["w", "mouse2"] and video["pending"] == 0
        assert (await screen.result(screen.submit("release w")))["held"] == ["mouse2"]
        assert not (await screen.result(screen.submit("release mouse right")))["held"]

        # Timer expiry updates the video state without another command or receipt.
        for line, display, held in (("hold mouse 40 70 left 150", 11, ["mouse1"]),
                                    ("hold shift+a+space 150", None, ["shift", "a", "space"])):
            assert (await screen.result(screen.submit(line, display)))["held"] == held
            while (video := await screen.receive("video"))["through"] != screen.serial or video["held"]:
                pass
            assert video["pending"] == 0

        await screen.result(screen.submit("hold w"))
        await screen.result(screen.submit("press w"), error="keyHeld")
        await screen.result(screen.submit("release w"))
        while (video := await screen.receive("video"))["through"] != screen.serial:
            pass
        assert not video["held"] and video["pending"] == 0

        await screen.interruptible_batch()
        screen.send(op="cancel", id=screen.serial)
        assert (await screen.receive("cancelled"))["through"] == screen.serial
        assert not (await screen.result(screen.submit("press w")))["held"]

        await screen.interruptible_batch()
        screen.send(op="pause", message="Paused by test.")
        assert (await screen.receive("paused"))["reason"] == "Paused by test."
        screen.send(op="resume")
        await screen.begin()

        # Reject a pointer command addressed to a different display than its source.
        screen.send(op="input", id=screen.serial + 1, line="click 1 1",
                    sourceDisplay=11, display=22, seq=screen.seq[11])
        assert (await screen.receive("paused"))["reason"] == "Invalid input observation."
        screen.send(op="resume")
        await screen.begin()
        await screen.interruptible_batch()
    # EOF must release the hold and exit cleanly before _reap needs to intervene.
    assert proc.returncode == 0


async def main():
    async with asyncio.timeout(15):
        await check()
    print("Native check passed · two synthetic displays, simulated input, FIFO and interruption")


if __name__ == "__main__":
    asyncio.run(main())
