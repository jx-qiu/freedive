"""Scripted loopback gateway for the AppKit directory demo. No model."""

import asyncio
import base64
import io
import json
import secrets
from contextlib import asynccontextmanager

from websockets.asyncio.server import serve

from PIL import Image, ImageChops

from agent.loop import PLAN, REVIEW


class _Search:
    def __init__(self):
        self.step = 0
        self.before = None

    def commands(self, request):
        prompt = request["prefix"] + request["prompt"]
        if request["system"] == PLAN:
            return ["Search the directory, then check the filtered results."]
        if request["system"] == REVIEW:
            return ["The directory results changed after submission.", "OK"]
        if not request["images"]:
            return ["Query saved. Check the heading after submitting."]

        encoded, = request["images"]
        if encoded is not None:
            self.frame = base64.b64decode(encoded, validate=True)
        data = self.frame
        with Image.open(io.BytesIO(data), formats=["JPEG"]) as image:
            w, h = image.size
            if not (1 <= w <= 4096 and 1 <= h <= 4096):
                raise ValueError("Invalid frame size")
            frame = image.convert("L")
        if self.step == 0:
            self.step = 1
            return [
                'note "Check the result heading after using the Search button. The text field alone cannot confirm a successful search."',
                'write "query" "Jev"',
                f"inspect 1 0 0 {w} {h}",
            ]
        if self.step == 1:
            self.step = 2
            return [f"click 1 {round(298*w/720)} {round(150*h/440)}"]
        if self.step == 2:
            self.step = 3
            return ['read "query"']

        # Compare only the heading and records, never the caret or button.
        results = frame.crop((0, round(h * 190 / 440), w, h)).resize((240, 84))
        if self.step == 3:
            if "retrieved: Jev" not in prompt:
                raise ValueError("Expected the query from task memory")
            self.before = results
            self.step = 4
            return ['type "Jev"', f"click 1 {round(623*w/720)} {round(150*h/440)}"]
        if ImageChops.difference(results, self.before).getextrema()[1] < 24:
            return ["wait 250"]
        return ['done "Results for Jev"']


@asynccontextmanager
async def demo_server():
    """Use a small synthetic context to exercise a rollover mid-search."""
    path = f"/{secrets.token_hex(16)}/v1"
    search = _Search()

    async def handler(socket):
        if socket.request.path != path + "/skydive":
            await socket.close(code=1008)
            return
        await socket.send(json.dumps(dict(type="ready", version=1, limit=100, slots=1)))
        used = 0
        async for message in socket:
            commands = search.commands(json.loads(message))
            for line in commands:
                cut = len(line) // 2
                for part in (line[:cut], line[cut:] + "\n"):
                    await socket.send(json.dumps(dict(type="delta", text=part)))
                    await asyncio.sleep(.05)
            used += 44
            await socket.send(json.dumps(dict(type="end", context_tokens=used, input_tokens=40,
                                              output_tokens=5, render_ms=0)))

    async with serve(handler, "127.0.0.1", 0, max_size=8 << 20) as server:
        port = server.sockets[0].getsockname()[1]
        yield f"ws://127.0.0.1:{port}{path}/skydive"
