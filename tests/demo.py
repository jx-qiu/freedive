"""Offline end-to-end exercise of the streaming planner against AppKit."""
import asyncio
import base64
from contextlib import closing
from io import BytesIO
import json

from PIL import Image

from agent.actions import Command, native_line
from agent.loop import Agent
from agent.memory import Memory
from agent.native import ROOT, _launch, _reap
from agent.vision import Frame, Screen
from .demo_model import DemoModel

FIXTURE = ROOT / ".build/fixture"
GOAL = 'Search the team directory for "Jev". Verify the filtered search result heading before finishing.'


class Fixture(Screen):
    """Render the actual AppKit controls locally, independent of screen permissions."""
    dry_run = False
    result = ""

    def __init__(self):
        super().__init__()
        self.lock = asyncio.Lock()

    async def __aenter__(self):
        self.proc = await _launch(FIXTURE, stdin=asyncio.subprocess.PIPE,
                                  stdout=asyncio.subprocess.PIPE, limit=4 << 20)
        try:
            ready = await asyncio.wait_for(self.proc.stdout.readline(), 8)
            if not ready or not json.loads(ready).get("ready"):
                raise RuntimeError("AppKit window failed to open")
        except BaseException:
            self.proc.stdin.close()
            await _reap(self.proc)
            raise
        self.pump = asyncio.create_task(self._capture())
        return self

    async def __aexit__(self, *args):
        self.pump.cancel()
        await asyncio.gather(self.pump, return_exceptions=True)
        self.proc.stdin.close()
        await _reap(self.proc)

    async def _rpc(self, **payload):
        async with self.lock:
            self.proc.stdin.write(json.dumps(payload).encode() + b"\n")
            await self.proc.stdin.drain()
            line = await asyncio.wait_for(self.proc.stdout.readline(), 4)
            if not line:
                raise RuntimeError("Test window closed")
            return json.loads(line)

    async def _capture(self):
        seq = 0
        try:
            while True:
                data = await self._rpc(op="frame")
                self.result = data["result"]
                seq += 1
                with Image.open(BytesIO(base64.b64decode(data["png"])), formats=["PNG"]) as image:
                    self.push(seq, image.convert("RGB"))
                await asyncio.sleep(.1)
        except Exception:
            self.stop("Test window closed or capture unavailable")

    async def dispatch(self, cmd: Command, frame: Frame):
        line = native_line(cmd, 720 / frame.pixels.width, 440 / frame.pixels.height)
        ack = await self._rpc(op="act", line=line)
        return None if ack["ok"] else ack["error"]


async def main():
    print("Offline · scripted inference · only the test window")
    async with Fixture() as screen:
        model = DemoModel()
        with closing(Memory(":memory:", "demo", GOAL, budget=160)) as memory:
            async with asyncio.timeout(30):
                await Agent(screen, model, memory).run()
            if screen.result != "Results for Jev" or memory.window_index == 0:
                raise RuntimeError("Directory search or compaction failed")
            print(f"Directory readback · {screen.result!r}")
            await asyncio.sleep(1)


if __name__ == "__main__":
    asyncio.run(main())
