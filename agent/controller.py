"""Idle-only, nonactivating UI for interactive live sessions."""
import asyncio
from contextlib import asynccontextmanager
import json

from .desktop import CLIENT, _launch, _reap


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
