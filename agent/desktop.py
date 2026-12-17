"""Private stdin/stdout transport to the foreground macOS client."""

import asyncio
from dataclasses import dataclass
import json
import os
from pathlib import Path
import secrets
from time import monotonic

from .actions import Command, native_line
from .vision import Frame, Screen

ROOT = Path(__file__).resolve().parents[1]
CLIENT = ROOT / ".build/native/debug/SkydiveClient"
INPUT_ERRORS = {"invalidCommand", "application", "unknownKey", "eventCreation", "keyHeld", "mouseHeld"}


@dataclass
class PendingInput:
    verb: str
    receipt: asyncio.Future
    # Shared with the originating turn. Results can arrive many turns later.
    outcome: dict

    def finish(self, status, error=None):
        self.outcome["status"] = status
        if error and status == "failed":
            self.outcome["error"] = error
        if not self.receipt.done():
            self.receipt.set_result(error)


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
    def __init__(self, execute: bool, *, overlay=True):
        super().__init__()
        self.dry_run = not execute
        self.overlay = execute and overlay
        self.session = secrets.token_hex(16)
        self.displays = {}
        self.observations = asyncio.Queue()
        self.reported = asyncio.Event()
        self._unlocked = asyncio.Event()
        self._serial = 0
        self._pending = {}
        self.failures = []

    async def __aenter__(self):
        args = ["--preview" if self.dry_run else "--execute"]
        if self.overlay:
            args.append("--overlay")
        self.proc = await _launch(CLIENT, *args, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE)
        self.reader = asyncio.create_task(self._read())
        return self

    async def __aexit__(self, *args):
        self.proc.stdin.close()
        await _reap(self.proc)
        await self.reader

    async def _send(self, op, **fields):
        if self.stopped.is_set():
            raise RuntimeError(self.reason)
        self.proc.stdin.write(json.dumps(dict(op=op, **fields)).encode() + b"\n")
        await self.proc.stdin.drain()

    async def cancel_inputs(self):
        if not self.stopped.is_set() and not self.locked.is_set():
            through = self._serial
            await self._send("cancel", id=through)
            # Only on teardown. Drain results that were already in the pipe before
            # writing metrics. Never wait for a receipt during model generation.
            pending = [item.receipt for key, item in self._pending.items() if key <= through]
            if pending:
                await asyncio.wait(pending, timeout=1)
                self._cancel_through(through, "unconfirmed")

    def _cancel_through(self, serial, status="interrupted"):
        for key in [key for key in self._pending if key <= serial]:
            self._pending.pop(key).finish(status, "Input interrupted")

    def _clear(self, status="interrupted"):
        self.displays.clear()
        self.frames.clear()
        self._cancel_through(self._serial, status)

    def stop(self, reason, status="interrupted"):
        super().stop(reason)
        self._unlocked.set()
        self._clear(status)
        self.observations.put_nowait(None)

    def _result(self, data):
        received, started, finished = data["received"], data["started"], data["finished"]
        item = self._pending.pop(data["id"])
        item.outcome.update(started=started, finished=finished,
                            queue_ms=round((started - received) * 1000, 2),
                            execution_ms=round((finished - started) * 1000, 2))
        if error := data.get("error"):
            code = error if error in INPUT_ERRORS else "execution"
            self.failures.append([item.verb, code])
            item.finish("failed", code)
        else:
            item.finish("simulated" if self.dry_run else "completed")

    async def _read(self):
        """Each JSON observation header is followed by its exact JPEG byte ranges."""
        stream = self.proc.stdout
        try:
            while line := await stream.readline():
                data = json.loads(line)
                match data["event"]:
                    case "observation":
                        received = monotonic()
                        jpegs = [await stream.readexactly(d["bytes"]) for d in data["displays"]]
                        self.observations.put_nowait((data, jpegs, received))
                    case "result":
                        self._result(data)
                    case "locked":
                        self._unlocked.clear()
                        self.locked.set()
                        self._clear()
                    case "cancelled":
                        self._cancel_through(data["through"])
                    case "unlocked":
                        self._unlocked.set()
                    case "reported":
                        self._clear()
                        self.reported.set()
                    case "stopped":
                        self.stop(data["reason"])
                        return
        except (ValueError, KeyError, asyncio.IncompleteReadError) as error:
            self.stop(f"Mac client protocol failed ({type(error).__name__})", "unconfirmed")
        finally:
            if not self.stopped.is_set():
                self.stop("Mac client disconnected", "unconfirmed")

    async def report(self, task_id, message, *, paused, incoming):
        if not self.overlay:
            return
        await self._send("report", message=("Paused · " if paused else "Done · ") + message)
        try:
            await asyncio.wait_for(self.reported.wait(), 2)
        except TimeoutError:
            return  # The full result is also available in the terminal.
        if incoming:
            await asyncio.wait((self.reader, incoming), return_when=asyncio.FIRST_COMPLETED)
        else:
            await asyncio.wait((self.reader,), timeout=8)

    async def resume(self):
        await self._unlocked.wait()
        if self.stopped.is_set():
            raise RuntimeError(self.reason)
        self.observations = asyncio.Queue()
        self.failures.clear()
        self.locked.clear()
        await self._send("resume")

    async def latest(self, timeout=8):
        if not self.frames:
            async with asyncio.timeout(timeout):
                await Desktop.observe(self)
        return self.current

    async def observe(self):
        start = monotonic()
        await self._send("observe")
        try:
            batch = await asyncio.wait_for(self.observations.get(), 8 if not self.displays else 2)
        except TimeoutError:
            raise TimeoutError("Timed out waiting for the Mac display streams") from None
        if batch is None:
            raise RuntimeError(self.reason)
        data, jpegs, received = batch
        displays = {d["id"]: d for d in data["displays"]}
        frames = await asyncio.gather(*(
            asyncio.to_thread(Frame.decode, d["seq"], jpeg, display_id=d["id"], previous=self.frames.get(d["id"]),
                              captured=d["captured"], received=received, encoding_s=data["sent"] - d["captured"])
            for d, jpeg in zip(displays.values(), jpegs, strict=True)))
        if self.stopped.is_set():
            raise RuntimeError(self.reason)
        if not frames or any(f.pixels.size != (d["shotWidth"], d["shotHeight"])
                             for f, d in zip(frames, displays.values())):
            raise RuntimeError("Unexpected display dimensions")
        self.displays = displays
        self.frames = {f.display_id: f for f in frames}
        self.observation_metrics = dict(snapshot_ms=round((monotonic() - start) * 1000),
                                        pending=data["pending"])
        state = {k: data[k] for k in ("held", "pending", "cursor") if k in data}
        if self.failures:
            state["input_failed"], self.failures = self.failures, []
        return tuple(frames), state

    async def _submit(self, cmd: Command):
        # Leave room for the native worker. Only a full FIFO slows the producer.
        if len(self._pending) >= 12:
            await asyncio.wait([item.receipt for item in self._pending.values()],
                               return_when=asyncio.FIRST_COMPLETED)
        if self.stopped.is_set():
            raise RuntimeError(self.reason)
        if self.locked.is_set():
            raise asyncio.CancelledError
        self._serial += 1
        outcome = dict(id=self._serial, status="queued")
        self.dispatch_metrics["native"] = outcome
        receipt = asyncio.get_running_loop().create_future()
        self._pending[self._serial] = PendingInput(cmd.action_name, receipt, outcome)
        start = monotonic()
        await self._send("input", id=self._serial, display=cmd.display_id, line=native_line(cmd))
        self.dispatch_metrics["send_ms"] = round((monotonic() - start) * 1000, 2)
        return receipt

    async def dispatch(self, cmd: Command, frame: Frame):
        await self._submit(cmd)

    async def dispatch_and_wait(self, cmd: Command, frame: Frame):
        """Guarded benchmarks validate the fixture between completed inputs."""
        receipt = await self._submit(cmd)
        return await receipt
