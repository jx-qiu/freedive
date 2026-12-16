"""Exercise the real loopback protocol without starting a Mac process."""

import asyncio
from contextlib import asynccontextmanager, closing
from io import BytesIO
import json
import struct
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch

from PIL import Image
from websockets.asyncio.client import connect

from agent.actions import Command
from agent.desktop import Desktop
from agent.loop import Agent
from agent.memory import Memory


CLICK = Command("click", (12, 20), "click 12 20")
OPEN = Command("open", ("TextEdit",), 'open "TextEdit"')


async def send(ws, kind, **data):
    await ws.send(json.dumps({"type": kind, "data": data}))


async def receive(ws, kind):
    msg = json.loads(await asyncio.wait_for(ws.recv(), 2))
    if msg["type"] != kind:
        raise AssertionError(f"Expected {kind}, received {msg['type']}")
    return msg["data"]


async def frame(ws, seq, color="white"):
    jpeg = BytesIO()
    Image.new("RGB", (120, 80), color).save(jpeg, format="JPEG")
    await ws.send(struct.pack(">BdI", 1, 0.1, seq) + jpeg.getvalue())
    await send(ws, "media.frame.meta", seq=seq, width=120, height=80, display=1)


def hello(execute):
    return {"mode": "drive" if execute else "dry-run", "capture": "screen", "drive_consent": execute}


@asynccontextmanager
async def desktop(execute=False):
    stdout = asyncio.StreamReader()
    proc = SimpleNamespace(stdout=stdout, wait=AsyncMock(return_value=0))
    with patch("agent.desktop._launch", return_value=proc) as launch:
        async with Desktop(execute=execute) as screen:
            args = launch.call_args.args
            url = args[args.index("--brain") + 1]
            if not url.startswith("ws://127.0.0.1:"):
                raise AssertionError("Expected a loopback-only socket")
            try:
                yield screen, url, args
            finally:
                stdout.feed_eof()
    proc.wait.assert_awaited()


@asynccontextmanager
async def connected(execute=False):
    async with desktop(execute=execute) as (screen, url, _):
        async with connect(url, proxy=None, open_timeout=2) as ws:
            await send(ws, "session.create", **hello(execute))
            created = await receive(ws, "session.created")
            if created["session"] != screen.session:
                raise AssertionError("Session ID mismatch")
            label = await receive(ws, "computer.label.updated")
            if label["label"] != "Thinking":
                raise AssertionError("Native takeover must cover planning")
            await frame(ws, 7)
            yield screen, ws, await screen.latest(timeout=2)


class Planner:
    usage = {}

    def __init__(self, block=False):
        self.block = block
        self.started = asyncio.Event()
        self.closed = asyncio.Event()

    async def stream(self, *args, **kwargs):
        self.started.set()
        try:
            if self.block:
                await asyncio.Event().wait()
            yield CLICK.line + "\n"
        finally:
            self.closed.set()


class DesktopTests(unittest.IsolatedAsyncioTestCase):
    async def test_full_display_and_drive_consent(self):
        for execute in (False, True):
            with self.subTest(execute=execute):
                async with desktop(execute) as (_, _, args):
                    self.assertEqual(args[args.index("--mode") + 1], hello(execute)["mode"])
                    self.assertEqual("--drive-consent" in args, execute)
                    self.assertEqual(args[args.index("--capture") + 1], "screen")
                    self.assertIn("--full-display", args)
                    self.assertNotIn("--target-app", args)
                    self.assertEqual(args[args.index("--interrupt-on-input") + 1], "yes")

    async def test_reject_mismatched_handshake_before_accepting_images(self):
        for execute, wrong in ((True, {"capture": "app"}), (True, {"target_app": "TextEdit"}),
                               (True, {"mode": "dry-run"}), (True, {"drive_consent": False}),
                               (False, {"drive_consent": True})):
            with self.subTest(mismatch=wrong):
                async with desktop(execute) as (screen, url, _):
                    async with connect(url, proxy=None) as ws:
                        await send(ws, "session.create", **(hello(execute) | wrong))
                        await asyncio.wait_for(screen.stopped.wait(), 2)
                        self.assertFalse(screen.frames)
                        self.assertFalse(screen.pending)

    async def test_session_rejects_wrong_path_origin_and_second_client(self):
        async with desktop(execute=True) as (screen, url, _):
            for path, origin in ((url + "/wrong", None), (url, "https://test.invalid")):
                async with connect(path, origin=origin, proxy=None) as rejected:
                    await asyncio.wait_for(rejected.wait_closed(), 2)
                    self.assertEqual(rejected.close_code, 1008)
            async with connect(url, proxy=None) as first:
                await send(first, "session.create", **hello(True))
                await receive(first, "session.created")
                async with connect(url, proxy=None) as second:
                    await asyncio.wait_for(second.wait_closed(), 2)
                    self.assertEqual(second.close_code, 1008)
                self.assertFalse(screen.stopped.is_set())

    async def test_native_startup_errors_surface_before_any_frame(self):
        for line, permission in ((b"disconnected: Drive requires Input Monitoring", "Input Monitoring"),
                                 (b"error capture_start: Check Screen Recording permission", "Screen Recording")):
            with self.subTest(permission=permission):
                async with desktop(execute=True) as (screen, _, _):
                    screen.proc.stdout.feed_data(line + b"\n")
                    with self.assertRaisesRegex(RuntimeError, permission):
                        await screen.latest(timeout=2)
                    self.assertFalse(screen.frames)

    async def test_dry_run_uses_latest_equivalent_frame_and_matching_ack(self):
        async with connected() as (screen, ws, old):
            await frame(ws, 8)
            await screen.latest(after=7, timeout=2)
            action = asyncio.create_task(screen.act(CLICK, old))
            cmd, = (await receive(ws, "computer.commands"))["cmds"]
            self.assertEqual(cmd["mode"], "dry-run")
            self.assertEqual(cmd["frame_seq"], 8)
            self.assertEqual(cmd["line"], CLICK.line)
            await send(ws, "computer.command.results", results=[
                {"cmd_id": "unrelated", "ok": False},
                {"cmd_id": cmd["cmd_id"], "ok": True},
            ])
            self.assertIsNone(await asyncio.wait_for(action, 2))
            self.assertFalse(screen.pending)

    async def test_drive_dispatches_app_open_and_propagates_errors(self):
        async with connected(execute=True) as (screen, ws, observed):
            action = asyncio.create_task(screen.act(OPEN, observed))
            cmd, = (await receive(ws, "computer.commands"))["cmds"]
            self.assertEqual((cmd["mode"], cmd["frame_seq"], cmd["line"]), ("drive", 7, OPEN.line))
            await send(ws, "computer.command.results", results=[
                {"cmd_id": cmd["cmd_id"], "ok": False, "error": "open_failed"},
            ])
            self.assertEqual(await asyncio.wait_for(action, 2), "open_failed")
            self.assertFalse(screen.pending)

    async def test_screen_change_invalidates_click_and_typing(self):
        async with connected(execute=True) as (screen, ws, old):
            await frame(ws, 8, "black")
            await screen.latest(after=7, timeout=2)
            with patch.object(screen, "_send", wraps=screen._send) as output:
                for command in (CLICK, Command("type", ("Test",), 'type "Test"')):
                    self.assertIn("changed", await screen.act(command, old))
                output.assert_not_awaited()
                self.assertFalse(screen.pending)

    async def test_nack_cancels_pending_ack_and_open_stream(self):
        async with connected(execute=True) as (screen, ws, _):
            model = Planner()
            with closing(Memory(":memory:", "test", "Click")) as memory:
                agent = Agent(screen, model, memory, log=lambda _: None)
                run = asyncio.create_task(agent.run())
                cmd, = (await receive(ws, "computer.commands"))["cmds"]
                await send(ws, "computer.input.nack", scope="user-input",
                           cmd_ids=[cmd["cmd_id"]], released=[])
                with self.assertRaisesRegex(RuntimeError, "user-input"):
                    await asyncio.wait_for(run, 2)
                self.assertFalse(screen.pending)
                self.assertTrue(model.closed.is_set())
                self.assertNotIn("acked", memory.history(5))

    async def test_takeover_cancels_model_before_first_token(self):
        for scope in ("escape", "user-input", "permission"):
            with self.subTest(scope=scope), closing(Memory(":memory:", "test", "Click")) as memory:
                async with connected(execute=True) as (screen, ws, _):
                    model = Planner(block=True)
                    run = asyncio.create_task(Agent(screen, model, memory, log=lambda _: None).run())
                    await asyncio.wait_for(model.started.wait(), 2)
                    await send(ws, "computer.input.nack", scope=scope, cmd_ids=[], released=[])
                    with self.assertRaisesRegex(RuntimeError, scope):
                        await asyncio.wait_for(run, 2)
                    self.assertEqual(screen.takeover, scope)
                    self.assertTrue(model.closed.is_set())
                    self.assertFalse(screen.pending)
