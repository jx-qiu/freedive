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
from websockets.exceptions import ConnectionClosed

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
        self.input_failed = False
        self.observations = asyncio.Queue()
        self.reported = asyncio.Event()
        self.locked = asyncio.Event()
        self._unlocked = asyncio.Event()
        self.window_seq = 0
        self.received_seq = -1
        self.queued = None
        self.decoder = None
        self.dropped = 0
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

    async def report(self, task_id, message, *, paused, incoming):
        """Leave only the result card up until dismissal or the next instruction."""
        try:
            await self._send("task.updated", task_id=task_id, state="paused" if paused else "done",
                             title=message)
            await asyncio.wait_for(self.reported.wait(), 2)
        except (ConnectionClosed, TimeoutError):
            print("Overlay unavailable. The message is in the terminal.", file=sys.stderr)
            return
        if incoming:
            await asyncio.wait((self.logs, incoming), return_when=asyncio.FIRST_COMPLETED)
        else:
            await asyncio.wait((self.logs,), timeout=8)
        await self.ws.close()

    async def resume(self):
        """Start a new capture only after the old agent and pending inputs are gone."""
        while not self.stopped.is_set() and not self._unlocked.is_set():
            await self._unlocked.wait()
        if self.stopped.is_set():
            raise RuntimeError(self.reason)
        self.current = self.keyboard_window = self.detail_window = None
        self.observations = asyncio.Queue()
        self.updated.clear()
        self.input_failed = False
        self.received_seq = -1
        self.dropped = 0
        self.locked.clear()
        await self._send("desktop.resume")

    def _offer(self, seq, jpeg, captured, sent):
        # Never queue a backlog of screenshots behind a slow decode. The WebSocket
        # reader must remain free to deliver failures and stop signals.
        if seq <= self.received_seq:
            return
        self.received_seq = seq
        if self.queued is not None:
            self.dropped += 1
        self.queued = (seq, jpeg, captured, sent, monotonic())
        if not self.decoder or self.decoder.done():
            self.decoder = asyncio.create_task(self._decode_display())

    async def _decode_display(self):
        try:
            while self.queued:
                seq, jpeg, captured, sent, received = self.queued
                self.queued = None
                self.current = await asyncio.to_thread(
                    Frame.decode, seq, jpeg, previous=self.current, received=received, captured=captured,
                    encoding_s=sent - captured if captured is not None else 0)
                self.updated.set()
        except Exception as error:
            self.stop(f"Display decode failed ({type(error).__name__})")

    async def _clear_display(self):
        self.queued = None
        if self.decoder:
            self.decoder.cancel()
            await asyncio.gather(self.decoder, return_exceptions=True)
            self.decoder = None

    async def _handle(self, ws):
        if ws.request.path != self.path or self.ws or ws.request.headers.get("Origin"):
            await ws.close(1008)
            return
        self.ws = ws
        try:
            try:
                hello = json.loads(await asyncio.wait_for(ws.recv(), 5))
            except TimeoutError:
                self.stop("Mac client handshake timed out after 5s")
                return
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
                    case "desktop.reported":
                        await self._clear_display()
                        self.current = self.keyboard_window = None
                        self.reported.set()
                    case "desktop.locked":
                        pending_frame = None
                        self._unlocked.clear()
                        self.locked.set()
                        await self._clear_display()
                    case "desktop.unlocked" if self.locked.is_set():
                        self._unlocked.set()
                    case "media.frame.meta" if pending_frame:
                        _, sent, seq = MEDIA_HEADER.unpack_from(pending_frame)
                        if seq == data["seq"]:
                            captured = data.get("captured")
                            self._offer(seq, pending_frame[MEDIA_HEADER.size:], captured, sent)
                            pending_frame = None
                    case "desktop.observation" if not self.locked.is_set():
                        if data.get("keyboard_window"):
                            data["received"] = monotonic()
                        if data.get("window_captured") is not None:
                            data["window_age"] = env["ts"] - data["window_captured"]
                        self.observations.put_nowait(data)
                    case "computer.input.nack":
                        self.stop("Stopped by the Mac client (" + data["scope"] + ")")
                        break
                    case "computer.command.results" if not self.locked.is_set():
                        self._results(data["results"])
                    case "error":
                        self.stop("Client error: " + str(data.get("code", "capture")))
        except Exception as error:
            self.stop(f"Mac client protocol failed ({type(error).__name__})")
        finally:
            self.stop("Mac client disconnected")
            await self._clear_display()

    def _results(self, results):
        # A failure drops the rest of the batch. Report it once, without native details.
        if any(not result["ok"] for result in results):
            self.input_failed = True

    async def _snapshot(self, *, validation=False):
        options = {"detail_window": self.detail_window} if self.detail_window is not None else {}
        if validation:
            options["validation"] = True
        await self._send("desktop.observe", **options)
        try:
            state = await asyncio.wait_for(self.observations.get(), 2)
        except TimeoutError:
            phase = "Window validation" if validation else "Desktop observation"
            raise TimeoutError(f"{phase} timed out after 2s waiting for the Mac client") from None
        window = None
        if data := state.get("keyboard_window"):
            self.window_seq += 1
            captured = state.get("window_captured")
            window = await asyncio.to_thread(
                Frame.decode, self.window_seq, base64.b64decode(data, validate=True),
                previous=self.keyboard_window, window_id=state["window_id"], captured=captured,
                received=state["received"], encoding_s=state.get("window_age", 0), grid=state.get("window_grid"))
            window.window_source = state.get("window_source")
            if "window_capture_ms" in state:
                window.capture_ms = round(state["window_capture_ms"], 2)
        fields = ("keyboard_target", "target_visibility", "frontmost_app")
        desktop = {key: state.get(key) for key in fields} if state else None
        if desktop is not None:
            for field in ("held", "pending"):
                if field in state:
                    desktop[field] = state[field]
        return window, desktop

    async def observe(self, *, after_seq: int = -1):
        start = monotonic()
        # Only startup and explicit empty-response retries require a new frame.
        await self.latest(after_seq=after_seq)
        ready = monotonic()
        window, desktop = await self._snapshot()
        self.observation_metrics = dict(display_wait_ms=round((ready - start) * 1000),
                                        snapshot_ms=round((monotonic() - ready) * 1000), display_dropped=self.dropped)
        if self.input_failed:
            desktop = dict(desktop or {}, input_failed=True)
            self.input_failed = False
        self.dropped = 0
        if window:
            self.observation_metrics["window_source"] = window.window_source
        self.keyboard_window = window
        return self.current, desktop

    async def dispatch(self, cmd: Command, frame: Frame):
        start = monotonic()
        if cmd.window_id is not None:
            # The display stream can't tell us whether a covered window changed.
            fresh, _ = await self._snapshot(validation=True)
            self.dispatch_metrics["validation_ms"] = round((monotonic() - start) * 1000)
            if (not fresh or fresh.window_id != cmd.window_id or not self.keyboard_window
                    or self.keyboard_window.stale(fresh, cmd)):
                return "Stale window target. Observe again."
        if self.locked.is_set():
            return "Desktop locked"
        sending = monotonic()
        await self._send("computer.commands", cmds=[{"cmd_id": secrets.token_hex(12), "mode": self.mode,
                          "frame_seq": frame.seq, "line": native_line(cmd)}])
        self.dispatch_metrics["send_ms"] = round((monotonic() - sending) * 1000, 2)
