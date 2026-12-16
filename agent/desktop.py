"""Observe a full display and send input to apps through the local Freefall client."""
import asyncio
from contextlib import suppress
import json
import os
from pathlib import Path
import secrets
import struct
import sys
from time import monotonic

from websockets.asyncio.server import serve
from websockets.exceptions import ConnectionClosed

from .actions import Command, native_line
from .vision import Frame, Screen

ROOT = Path(__file__).resolve().parents[1]
CLIENT = ROOT / ".build/freefall/app/.build/debug/freefall-client"


async def _launch(binary, *args, **kwargs):
    if not binary.is_file():
        raise RuntimeError(f"Build {binary.name} first (see Makefile)")
    # Never pass the model credential to the capture process.
    env = {k: os.environ[k] for k in ("HOME", "TMPDIR", "PATH", "LANG", "USER") if k in os.environ}
    return await asyncio.create_subprocess_exec(binary, *args, env=env, **kwargs)


async def _reap(proc):
    try:
        await asyncio.wait_for(proc.wait(), 1)
    except TimeoutError:
        if proc.returncode is None:
            proc.terminate()
        await proc.wait()


class Desktop(Screen):
    """Single local client with process-directed input and a separate cursor."""
    def __init__(self, execute: bool):
        super().__init__()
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
                "--fps", "10", "--mode", self.mode, "--interrupt-on-input", "no",
                "--capture", "screen", "--full-display"]
        if not self.dry_run:
            args.append("--overlay")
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
                print("Double Escape unavailable without Input Monitoring. Use /stop in the terminal.",
                      file=sys.stderr)
            if b"error capture_start" in line:
                self.stop("Screen capture failed. Check Screen Recording in make doctor.")
        self.stop("Mac client exited. Check permissions with make doctor.")

    async def __aexit__(self, *args):
        if self.ws:
            with suppress(ConnectionClosed):
                await self._send("computer.label.updated", label="Paused")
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
                    data["capture"] != "screen" or data.get("target_app") or
                    data.get("drive_consent")):
                raise ValueError("Unexpected Mac client configuration")
            await self._send("session.created", session=self.session, brain="skydive-local")
            await self._send("computer.label.updated", label="Working")
            pending_frames = {}
            async for msg in ws:
                if isinstance(msg, bytes):
                    kind, sent, seq = struct.unpack_from(">BdI", msg)
                    if kind == 1:
                        pending_frames[seq] = sent, msg[13:]
                        if len(pending_frames) > 8:
                            pending_frames.pop(next(iter(pending_frames)))
                    continue
                env = json.loads(msg)
                data = env["data"]
                match env["type"]:
                    case "media.frame.meta":
                        item = pending_frames.pop(data["seq"], None)
                        if item:
                            sent, jpeg = item
                            captured = data.get("captured")
                            self.push(data["seq"], jpeg, captured=captured,
                                      encoding_s=sent - captured if captured is not None else 0)
                    case "computer.input.nack":
                        self.stop("Stopped by the Mac client (" + data["scope"] + ")")
                        break
                    case "computer.command.results":
                        for ack in data["results"]:
                            fut = self.pending.get(ack["cmd_id"])
                            if fut and not fut.done():
                                if ack["ok"]:
                                    self.posted_at = ack["at"]
                                fut.set_result(None if ack["ok"] else ack.get("error") or "command failed")
                    case "error":
                        self.stop("Client error: " + str(data.get("code", "capture")))
        except Exception as error:
            self.stop(f"Mac client protocol failed ({type(error).__name__})")
        finally:
            self.stop("Mac client disconnected")

    async def dispatch(self, cmd: Command, frame: Frame):
        key = secrets.token_hex(12)
        fut = self.pending[key] = asyncio.get_running_loop().create_future()
        try:
            await self._send("computer.commands", cmds=[{"cmd_id": key, "mode": self.mode,
                              "frame_seq": frame.seq, "line": native_line(cmd)}])
            return await asyncio.wait_for(fut, 6)
        finally:
            del self.pending[key]

