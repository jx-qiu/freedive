"""One ordered WebRTC data channel, independent of the video tracks."""
import asyncio
import json
from time import monotonic

from aiortc import (RTCBundlePolicy, RTCConfiguration, RTCIceServer,
                    RTCIceTransportPolicy, RTCPeerConnection, RTCSessionDescription)

from .media import prepare_receivers


class Link:
    def __init__(self, relay=None):
        self.pc = RTCPeerConnection(RTCConfiguration(
            iceServers=[RTCIceServer(**relay)] if relay else [],
            iceTransportPolicy=RTCIceTransportPolicy.RELAY if relay else RTCIceTransportPolicy.ALL,
            bundlePolicy=RTCBundlePolicy.MAX_BUNDLE))
        self.channel = self.pc.createDataChannel("freedive", negotiated=True, id=0, ordered=True)
        self.opened = asyncio.Event()
        self.closed = asyncio.Event()
        self.messages = asyncio.Queue(maxsize=128)
        self.last_seen = 0
        self.channel.on("open", self.opened.set)
        self.channel.on("close", self.closed.set)
        self.channel.on("message", self._receive)

        @self.pc.on("connectionstatechange")
        def state():
            if self.pc.connectionState in ("failed", "closed"):
                self.closed.set()

    async def signal(self, ws, *, offer):
        """Exchange a single offer and answer via authenticated signaling."""
        if offer:
            await self._describe(ws, await self.pc.createOffer())
        desc = await ws.receive_json()
        await self.pc.setRemoteDescription(RTCSessionDescription(
            sdp=desc["sdp"], type="answer" if offer else "offer"))
        if not offer:
            prepare_receivers(self.pc)
            await self._describe(ws, await self.pc.createAnswer())

    async def _describe(self, ws, desc):
        await self.pc.setLocalDescription(desc)
        await ws.send_json({"sdp": self.pc.localDescription.sdp})

    def _receive(self, raw):
        self.last_seen = monotonic()
        if raw != "ping":
            if self.messages.full() or not isinstance(raw, str):
                self.closed.set()
            else:
                self.messages.put_nowait(raw)

    async def read(self):
        return json.loads(await self.messages.get())

    def send(self, fields):
        if self.closed.is_set() or self.channel.readyState != "open":
            raise ConnectionError("WebRTC control channel closed")
        self.channel.send(json.dumps(fields, ensure_ascii=False, allow_nan=False))

    async def monitor(self):
        try:
            async with asyncio.timeout(18):
                await self.opened.wait()
        except TimeoutError:
            raise ConnectionError("WebRTC failed to connect. Check ICE or TURN connectivity.") from None
        self.last_seen = monotonic()
        while not self.closed.is_set():
            if monotonic() - self.last_seen > 4:
                raise ConnectionError("WebRTC heartbeat lost")
            self.channel.send("ping")
            await asyncio.sleep(.75)
        raise ConnectionError("WebRTC peer disconnected")

    async def run(self, ws, *jobs):
        """Losing signaling, media, or control ends this session, even if the others survive."""
        tasks = [asyncio.create_task(coro) for coro in (*jobs, self.monitor(), ws.receive())]
        try:
            done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            for task in tasks:
                if task in done:
                    value = task.result()
                    if task is tasks[-1]:
                        raise ConnectionError("Signaling connection closed")
                    return value
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    async def aclose(self):
        self.closed.set()
        # DTLS may already be closing this peer. Cancelling aiortc's shared
        # close future also cancels the transport's own cleanup.
        closing = asyncio.create_task(self.pc.close())
        try:
            await asyncio.shield(closing)
        except asyncio.CancelledError:
            await closing
            raise
