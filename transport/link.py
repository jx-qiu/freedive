"""One full-duplex WebSocket. Controls precede queued video in both directions."""
import asyncio
from collections import OrderedDict, deque
import json

from aiohttp import WSMsgType

from .media import Frames, pack

# Bump only when the client/server wire protocol changes.
PROTOCOL_VERSION = 1
WS_PROTOCOL = f"freedive.v{PROTOCOL_VERSION}"


async def receive(ws):
    message = await ws.receive()
    if message.type == WSMsgType.TEXT:
        return json.loads(message.data)
    if message.type == WSMsgType.BINARY:
        return message.data
    raise ConnectionError("WebSocket disconnected") from ws.exception()


async def run(*jobs):
    """The first exit or failure stops the entire session."""
    tasks = [asyncio.create_task(job) for job in jobs]
    try:
        done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        return next(task for task in tasks if task in done).result()
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


class Link:
    def __init__(self, ws):
        self.ws = ws
        self.controls = deque()
        self.video = OrderedDict()
        self.ready = asyncio.Event()

    def send(self, fields):
        if self.ws.closed or len(self.controls) >= 128:
            raise ConnectionError("WebSocket unavailable or control queue full")
        # Snapshot mutable metrics before returning to the agent loop.
        self.controls.append(json.dumps(fields, ensure_ascii=False, allow_nan=False))
        self.ready.set()

    def push(self, meta, data):
        display = meta["display"]
        if display not in self.video:
            self.video[display] = Frames()
        self.video[display].push(meta, data)
        self.ready.set()

    async def write(self):
        while True:
            await self.ready.wait()
            self.ready.clear()
            while self.controls:
                await self.ws.send_str(self.controls.popleft())
            # Rotate displays after each frame, rechecking controls in between.
            display = next((d for d, feed in self.video.items() if not feed.queue.empty()), None)
            if display is not None:
                meta, data = self.video[display].queue.get_nowait()
                self.video.move_to_end(display)
                self.ready.set()
                await self.ws.send_bytes(pack(meta, data))
