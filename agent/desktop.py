"""Observe a full display and send input to apps through the local Freefall client."""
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
MEDIA_HEADER = struct.Struct(">BdI")  # kind, native timestamp, sequence number


async def _launch(binary, *args, **kwargs):
    if not binary.is_file():
        raise RuntimeError(f"Build {binary.name} first (see Makefile)")
    # Never pass the model credential to the capture process.
    env = {k: os.environ[k] for k in ("HOME", "TMPDIR", "PATH", "LANG", "USER") if k in os.environ}
    if binary == CLIENT and os.getenv("SKYDIVE_FOREGROUND") == "1":
        env["SKYDIVE_FOREGROUND"] = "1"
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
        self.ws = None
        self.pending = {}
        self.observations = asyncio.Queue()
        self.locked = asyncio.Event()
        self._unlocked = asyncio.Event()
        self.window_seq = 0
        self.settle = False
        self.start = monotonic()

    async def __aenter__(self):
        # The local client can be suspended along with the computer for hours.
        self.server = await serve(self._handle, "127.0.0.1", 0, max_size=16 << 20,
                                  ping_interval=None, close_timeout=1)
        port = self.server.sockets[0].getsockname()[1]
        args = ["connect", "--brain", f"ws://127.0.0.1:{port}{self.path}",
                "--fps", "30", "--mode", self.mode, "--interrupt-on-input", "no",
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
                print("Double Escape unavailable without Input Monitoring. Use the overlay Stop button.",
                      file=sys.stderr)
            if b"error capture_start" in line:
                self.stop("Screen capture failed. Check Screen Recording in make doctor.")
        self.stop("Mac client exited. Check permissions with make doctor.")

    async def __aexit__(self, *args):
        self.server.close()
        await self.server.wait_closed()
        await _reap(self.proc)
        await self.logs

    async def _send(self, kind, **data):
        await self.ws.send(json.dumps({"type": kind, "id": secrets.token_hex(8),
                                       "session": self.session, "ts": monotonic() - self.start,
                                       "data": data}))

    def stop(self, reason):
        super().stop(reason)
        self._unlocked.set()

    async def resume(self):
        """Start a new capture only after the old agent and pending inputs are gone."""
        while not self.stopped.is_set() and not self._unlocked.is_set():
            await self._unlocked.wait()
        if self.stopped.is_set():
            raise RuntimeError(self.reason)
        self.current = self.keyboard_window = self.detail_window = None
        self.observations = asyncio.Queue()
        self.updated.clear()
        self.ack_seq = -1
        self.posted_at = None
        self.settle = False
        self.locked.clear()
        await self._send("desktop.resume")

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
            # Freefall sends each JPEG immediately followed by its metadata.
            pending_frame = None
            async for msg in ws:
                if isinstance(msg, bytes):
                    if not self.locked.is_set() and msg[0] == 1:
                        pending_frame = msg
                    continue
                env = json.loads(msg)
                data = env["data"]
                match env["type"]:
                    case "desktop.locked":
                        pending_frame = None
                        self._unlocked.clear()
                        self.locked.set()
                    case "desktop.unlocked" if self.locked.is_set():
                        self._unlocked.set()
                    case "media.frame.meta" if pending_frame:
                        _, sent, seq = MEDIA_HEADER.unpack_from(pending_frame)
                        if seq == data["seq"]:
                            captured = data.get("captured")
                            self.push(seq, pending_frame[MEDIA_HEADER.size:], captured=captured,
                                      encoding_s=sent - captured if captured is not None else 0)
                            pending_frame = None
                    case "desktop.observation" if not self.locked.is_set():
                        if data.get("window_captured") is not None:
                            data["window_age"] = env["ts"] - data["window_captured"]
                        self.observations.put_nowait(data)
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

    async def _snapshot(self):
        options = {"detail_window": self.detail_window} if self.detail_window is not None else {}
        await self._send("desktop.observe", **options)
        state = await asyncio.wait_for(self.observations.get(), 2)
        window = None
        if data := state.get("keyboard_window"):
            self.window_seq += 1
            window = Frame.decode(self.window_seq, base64.b64decode(data, validate=True),
                                  window_id=state["window_id"], captured=state.get("window_captured"),
                                  encoding_s=state.get("window_age", 0), grid=state.get("window_grid"))
            if "window_capture_ms" in state:
                window.capture_ms = round(state["window_capture_ms"], 2)
        fields = ("keyboard_target", "target_visibility", "frontmost_app", "visible_apps")
        desktop = {key: state.get(key) for key in fields} if state else None
        return window, desktop

    async def observe(self, *, after_seq: int = -1):
        start = monotonic()
        await self.latest(after_seq=after_seq)
        ready = monotonic()
        self.observation_metrics = {"display_wait_ms": round((ready - start) * 1000)}
        window, desktop = await self._snapshot()
        sampled = monotonic()
        self.observation_metrics["snapshot_ms"] = round((sampled - ready) * 1000)
        # Any input can trigger a transition. Sample the same window until two
        # successive views agree, with a hard bound for continuous animation.
        if self.settle and self.keyboard_window and window and window.window_id == self.keyboard_window.window_id:
            deadline = monotonic() + .65
            while monotonic() < deadline:
                await asyncio.sleep(.08)
                newer, desktop = await self._snapshot()
                stable = not newer or newer.window_id != window.window_id or not window.changed_region(newer)
                window = newer
                if stable:
                    break
        self.observation_metrics["settle_ms"] = round((monotonic() - sampled) * 1000)
        self.settle = False
        self.keyboard_window = window
        return self.current, desktop

    async def dispatch(self, cmd: Command, frame: Frame):
        start = monotonic()
        if cmd.window_id is not None:
            # The display stream can't tell us whether a covered window changed.
            fresh, _ = await self._snapshot()
            self.dispatch_metrics["validation_ms"] = round((monotonic() - start) * 1000)
            if (not fresh or fresh.window_id != cmd.window_id or not self.keyboard_window
                    or self.keyboard_window.stale(fresh, cmd)):
                return "Stale window target. Observe again."
        if self.locked.is_set():
            return "Desktop locked"
        key = secrets.token_hex(12)
        fut = self.pending[key] = asyncio.get_running_loop().create_future()
        try:
            sending = monotonic()
            await self._send("computer.commands", cmds=[{"cmd_id": key, "mode": self.mode,
                              "frame_seq": frame.seq, "line": native_line(cmd)}])
            sent = monotonic()
            self.dispatch_metrics["send_ms"] = round((sent - sending) * 1000, 2)
            duration = cmd.args[-1] / 1000 if cmd.verb == "hold" or (
                cmd.verb == "press" and len(cmd.args) == 2) else 0
            error = await asyncio.wait_for(fut, 6 + duration)
            self.dispatch_metrics["ack_wait_ms"] = round((monotonic() - sent) * 1000, 2)
            if not error:
                self.settle = True
            return error
        finally:
            del self.pending[key]

