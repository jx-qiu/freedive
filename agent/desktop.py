"""Connect the planner either to our test window or the pinned Freefall client."""
import asyncio
import base64
import json
import os
from pathlib import Path
import secrets
import struct
import sys
from time import monotonic

from websockets.asyncio.server import serve

from .actions import Command, native_line
from .vision import Frame, Screen

ROOT = Path(__file__).resolve().parents[1]
CLIENT = ROOT / ".build/freefall/app/.build/debug/freefall-client"
FIXTURE = ROOT / ".build/fixture"


async def _launch(binary, *args, **kwargs):
    if not binary.is_file():
        raise RuntimeError(f"Build {binary.name} first (see Makefile)")
    # No model credentials go to either client.
    env = {k: os.environ[k] for k in ("HOME", "TMPDIR", "PATH", "LANG", "USER") if k in os.environ}
    return await asyncio.create_subprocess_exec(binary, *args, env=env, **kwargs)


async def _reap(proc):
    if not proc:
        return
    try:
        await asyncio.wait_for(proc.wait(), 1)
    except TimeoutError:
        if proc.returncode is None:
            proc.terminate()
        await proc.wait()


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
                self.push(seq, base64.b64decode(data["jpeg"]))
                await asyncio.sleep(.1)
        except Exception:
            self.stop("Test window closed or capture unavailable")

    async def act(self, cmd: Command, frame: Frame):
        line = native_line(cmd, 720 / frame.pixels.width, 440 / frame.pixels.height)
        ack = await self._rpc(op="act", line=line)
        return None if ack["ok"] else ack["error"]


async def _approve(message):
    if not sys.stdin.isatty():
        return False
    loop = asyncio.get_running_loop()
    future = loop.create_future()
    print(f"Approve {message!r}? [y/N] ", end="", flush=True)

    def answer():
        if not future.done():
            future.set_result(sys.stdin.readline().strip().lower() in {"yes", "y"})

    loop.add_reader(sys.stdin, answer)
    try:
        return await future
    finally:
        loop.remove_reader(sys.stdin)


class Desktop(Screen):
    """Single local client, command/ACK sequencing, and takeover cancellation."""
    def __init__(self, app: str, execute: bool):
        super().__init__()
        if not app or not app.strip() or not app.isprintable():
            raise ValueError("Select a named Mac app")
        self.app = app
        self.dry_run = not execute
        self.mode = "background" if execute else "dry-run"
        self.session = secrets.token_hex(16)
        self.path = "/v1/session/" + self.session
        self.proc = self.ws = None
        self.pending = {}
        self.start = monotonic()

    async def __aenter__(self):
        self.server = await serve(self._handle, "127.0.0.1", 0, max_size=16 << 20, close_timeout=1)
        port = self.server.sockets[0].getsockname()[1]
        args = ["connect", "--brain", f"ws://127.0.0.1:{port}{self.path}",
                "--fps", "10", "--mode", self.mode, "--interrupt-on-input", "yes",
                "--target-app", self.app, "--capture", "app"]
        try:
            self.proc = await _launch(CLIENT, *args, stdout=asyncio.subprocess.PIPE)
            self.logs = asyncio.create_task(self._monitor())
            return self
        except BaseException:
            self.server.close()
            await self.server.wait_closed()
            raise

    async def _monitor(self):
        async for line in self.proc.stdout:
            if b"input tap unavailable" in line and not self.dry_run:
                self.stop("Grant Input Monitoring to the client before executing")
        self.stop("Mac client exited. Check macOS permissions and the target app")

    async def __aexit__(self, *args):
        self.server.close()
        await self.server.wait_closed()
        await _reap(self.proc)
        await self.logs

    async def _send(self, kind, **data):
        await self.ws.send(json.dumps({"type": kind, "id": secrets.token_hex(8),
                                       "session": self.session, "ts": monotonic() - self.start,
                                       "data": data}))

    async def _handle(self, ws):
        if ws.request.path != self.path or self.ws or ws.request.headers.get("Origin"):
            await ws.close(1008)
            return
        self.ws = ws
        try:
            hello = json.loads(await asyncio.wait_for(ws.recv(), 5))
            data = hello["data"]
            if (hello["type"] != "session.create" or data["mode"] != self.mode or
                    data.get("target_app") != self.app or
                    data["capture"] != "app"):
                raise ValueError("Unexpected Mac client configuration")
            await self._send("session.created", session=self.session, brain="skydive-local")
            await self._send("computer.label.updated", label="Thinking")
            pending_frames = {}
            async for msg in ws:
                if isinstance(msg, bytes):
                    kind, _, seq = struct.unpack_from(">BdI", msg)
                    if kind == 1:
                        pending_frames[seq] = msg[13:]
                        if len(pending_frames) > 8:
                            pending_frames.pop(next(iter(pending_frames)))
                    continue
                env = json.loads(msg)
                data = env["data"]
                match env["type"]:
                    case "media.frame.meta":
                        jpeg = pending_frames.pop(data["seq"], None)
                        if jpeg:
                            self.push(data["seq"], jpeg, data.get("region") or (), data.get("windows"))
                    case "computer.input.nack":
                        self.stop("Stopped by the Mac client (" + data["scope"] + ")")
                        break
                    case "computer.command.results":
                        for ack in data["results"]:
                            fut = self.pending.get(ack["cmd_id"])
                            if fut and not fut.done():
                                fut.set_result(None if ack["ok"] else ack.get("error") or "command failed")
                    case "error":
                        self.stop("Client error: " + str(data.get("code", "capture")))
        except Exception as error:
            self.stop(f"Mac client protocol failed ({type(error).__name__})")
        finally:
            self.stop("Mac client disconnected")

    async def act(self, cmd: Command, frame: Frame):
        if not self.dry_run:
            await self._send("computer.label.updated", label="Waiting for you")
            if not await _approve(cmd.line):
                raise RuntimeError("Command declined")
            await self._send("computer.label.updated", label="Working")
        if self.stopped.is_set():
            raise RuntimeError(self.reason)
        # Recheck after approval, which can take arbitrarily long. Use the
        # current sequence only if the view is still equivalent at the target.
        latest = self.frames[-1]
        if frame.changed(latest, cmd.point):
            return "screen changed before dispatch"
        key = secrets.token_hex(12)
        fut = self.pending[key] = asyncio.get_running_loop().create_future()
        try:
            await self._send("computer.commands", cmds=[{"cmd_id": key, "mode": self.mode,
                              "frame_seq": latest.seq, "line": native_line(cmd)}])
            return await asyncio.wait_for(fut, 6)
        finally:
            del self.pending[key]

