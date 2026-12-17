"""Scripted loopback Responses endpoint for the AppKit directory demo. No model."""

import asyncio
import base64
import io
import json
import secrets
from contextlib import asynccontextmanager, suppress

from PIL import Image, ImageChops

from agent.loop import PLAN, REVIEW


class _Search:
    def __init__(self):
        self.step = 0
        self.before = None

    def commands(self, request):
        message, = request["input"]
        images = [part for part in message["content"] if part["type"] == "input_image"]
        prompt = "".join(part["text"] for part in message["content"] if part["type"] == "input_text")
        if request["instructions"] == PLAN:
            return ["Search the directory, then check the filtered results."]
        if request["instructions"] == REVIEW:
            return ["The directory results changed after submission.", "OK"]
        if not images:
            return ["Query saved. Check the heading after submitting."]

        part, = images
        url = part["image_url"]
        if part["type"] != "input_image" or not url.startswith("data:image/jpeg;base64,"):
            raise ValueError("Expected an inline JPEG")
        data = base64.b64decode(url.split(",", 1)[1], validate=True)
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


async def _stream(writer, commands):
    writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n")

    async def emit(kind, **fields):
        data = json.dumps({"type": kind, **fields})
        writer.write(f"event: {kind}\ndata: {data}\n\n".encode())
        await writer.drain()

    for i, line in enumerate(commands):
        if i:
            await asyncio.sleep(0.15)
        cut = len(line) // 2
        await emit("response.output_text.delta", delta=line[:cut])
        await asyncio.sleep(0.05)
        await emit("response.output_text.delta", delta=line[cut:] + "\n")
    await asyncio.sleep(0.25)
    await emit("response.completed", response={"status": "completed", "usage": {}})


@asynccontextmanager
async def demo_server():
    """Serve one scripted search on a private, ephemeral loopback URL."""
    path = f"/{secrets.token_hex(16)}/v1"
    search = _Search()

    async def serve(reader, writer):
        try:
            async with asyncio.timeout(10):
                headers = (await reader.readuntil(b"\r\n\r\n")).decode("latin1").splitlines()
                if headers[0] != f"POST {path}/responses HTTP/1.1":
                    writer.write(b"HTTP/1.1 404 Not Found\r\nConnection: close\r\n\r\n")
                    return
                size = next(int(s.split(":", 1)[1]) for s in headers if s.lower().startswith("content-length:"))
                if not 0 < size <= 8 * 1024 * 1024:
                    raise ValueError("Invalid body size")
                commands = search.commands(json.loads(await reader.readexactly(size)))
        except (ValueError, KeyError, IndexError, TypeError, StopIteration, OSError, EOFError, asyncio.LimitOverrunError):
            writer.write(b"HTTP/1.1 400 Bad Request\r\nConnection: close\r\n\r\nInvalid fixture request")
        else:
            with suppress(ConnectionError):
                await _stream(writer, commands)
        finally:
            writer.close()
            with suppress(ConnectionError):
                await writer.wait_closed()

    async with await asyncio.start_server(serve, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        yield f"http://127.0.0.1:{port}{path}"
