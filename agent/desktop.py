"""Drive the current display through the local Freefall client."""
import asyncio
from contextlib import suppress
import json
import os
from pathlib import Path
import secrets
import struct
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
    if not proc:
        return
    try:
        await asyncio.wait_for(proc.wait(), 1)
    except TimeoutError:
        if proc.returncode is None:
            proc.terminate()
        await proc.wait()


class Desktop(Screen):
    """Single local client, command/ACK sequencing, and takeover cancellation."""
    def __init__(self, execute: bool):
        super().__init__()
        self.dry_run = not execute
        self.mode = "drive" if execute else "dry-run"
        self.takeover = None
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
                "--capture", "screen", "--full-display"]
        if not self.dry_run:
            args.append("--drive-consent")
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
            if b"Drive requires Input Monitoring" in line:
                self.stop("Drive requires Input Monitoring. Run make doctor.")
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
                    data.get("drive_consent") != (not self.dry_run)):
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
                            self.push(data["seq"], jpeg)
                    case "computer.input.nack":
                        self.takeover = data["scope"]
                        self.stop(f"Stopped by the Mac client ({self.takeover})")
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
        if self.stopped.is_set():
            raise RuntimeError(self.reason)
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

