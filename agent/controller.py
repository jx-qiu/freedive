"""Idle-only, nonactivating UI for interactive live sessions."""
import asyncio
from contextlib import asynccontextmanager
import json

from .native import CLIENT, _launch, _reap


@asynccontextmanager
async def controller():
    proc = await _launch(CLIENT, "--controller", stdin=asyncio.subprocess.PIPE,
                         stdout=asyncio.subprocess.PIPE)
    try:
        # Wait until the launcher has been put away, even with an initial --task.
        if await proc.stdout.readline() != b'"ready"\n':
            raise RuntimeError("Could not start the instruction panel")
        yield proc
    finally:
        proc.stdin.close()
        await _reap(proc)


async def instruction(panel, task_id, message, *, initial, can_resume):
    request = dict(session=task_id, message=message, initial=initial, canResume=can_resume)
    panel.stdin.write(json.dumps(request).encode() + b"\n")
    await panel.stdin.drain()
    # The panel orders itself out before writing this reply.
    line = await panel.stdout.readline()
    return json.loads(line) if line else "/quit"


async def read_line(reader):
    """A terminal paste can span several lines, including a final newline."""
    buffer = bytearray()
    pasting = False
    while data := await reader.readline():
        while data:
            chunk, marker, data = data.partition(b"\x1b[201~" if pasting else b"\x1b[200~")
            buffer.extend(chunk)
            if marker:
                pasting = not pasting
        if pasting:
            continue
        text = buffer.decode().replace("\r\n", "\n").replace("\r", "\n").strip()
        if text:
            return text
        buffer.clear()
    return "/quit"
