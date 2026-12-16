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


TARGET = "TestWindow"
CLICK = Command("click", (12, 20), "click 12 20")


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
    await send(ws, "media.frame.meta", seq=seq, width=120, height=80, region=[10, 20, 120, 80])


@asynccontextmanager
async def desktop(app=TARGET, execute=False):
    stdout = asyncio.StreamReader()
    proc = SimpleNamespace(stdout=stdout, wait=AsyncMock(return_value=0))
    with patch("agent.desktop._launch", return_value=proc) as launch:
        async with Desktop(app, execute) as screen:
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
            await send(ws, "session.create", mode="background" if execute else "dry-run",
                       capture="app", target_app=TARGET)
            created = await receive(ws, "session.created")
            if created["session"] != screen.session:
                raise AssertionError("Session ID mismatch")
            await receive(ws, "computer.label.updated")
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
    async def test_target_capture_and_mode_are_enforced(self):
        for wrong in ({"capture": "screen"}, {"target_app": "Other"}, {"mode": "drive"}):
            with self.subTest(mismatch=wrong):
                async with desktop(execute=True) as (screen, url, args):
                    self.assertEqual(args[args.index("--target-app") + 1], TARGET)
                    self.assertEqual(args[args.index("--capture") + 1], "app")
                    self.assertEqual(args[args.index("--interrupt-on-input") + 1], "yes")
                    self.assertNotIn("--drive-consent", args)
                    hello = {"capture": "app", "target_app": TARGET, "mode": "background"}
                    async with connect(url, proxy=None) as ws:
                        await send(ws, "session.create", **(hello | wrong))
                        await asyncio.wait_for(screen.stopped.wait(), 2)
                        self.assertFalse(screen.frames)
                        self.assertFalse(screen.pending)

    def test_never_fall_back_to_the_whole_screen(self):
        for app in (None, "", "  "):
            with self.assertRaises(ValueError):
                Desktop(app, execute=True)

    async def test_session_rejects_wrong_path_origin_and_second_client(self):
        async with desktop(execute=True) as (screen, url, args):
            self.assertNotIn("--drive-consent", args)
            for path, origin in ((url + "/wrong", None), (url, "https://test.invalid")):
                async with connect(path, origin=origin, proxy=None) as rejected:
                    await asyncio.wait_for(rejected.wait_closed(), 2)
                    self.assertEqual(rejected.close_code, 1008)
            async with connect(url, proxy=None) as first:
                await send(first, "session.create", mode="background", capture="app", target_app=TARGET)
                await receive(first, "session.created")
                async with connect(url, proxy=None) as second:
                    await asyncio.wait_for(second.wait_closed(), 2)
                    self.assertEqual(second.close_code, 1008)
                self.assertFalse(screen.stopped.is_set())

    async def test_dry_run_uses_latest_equivalent_frame_and_matching_ack(self):
        async with connected() as (screen, ws, old):
            self.assertEqual(old.region, (10, 20, 120, 80))
            await frame(ws, 8)
            await screen.latest(after=7, timeout=2)
            with patch("agent.desktop._approve") as approve:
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
                approve.assert_not_awaited()

    async def test_client_denial_reaches_planner(self):
        async with connected(execute=True) as (screen, ws, observed):
            with patch("agent.desktop._approve", return_value=True):
                action = asyncio.create_task(screen.act(CLICK, observed))
                for label in ("Waiting for you", "Working"):
                    self.assertEqual((await receive(ws, "computer.label.updated"))["label"], label)
                cmd, = (await receive(ws, "computer.commands"))["cmds"]
                self.assertEqual((cmd["mode"], cmd["frame_seq"]), ("background", 7))
                await send(ws, "computer.command.results", results=[
                    {"cmd_id": cmd["cmd_id"], "ok": False, "error": "off_target_app"},
                ])
                self.assertEqual(await asyncio.wait_for(action, 2), "off_target_app")
                self.assertFalse(screen.pending)

    async def test_declined_and_stale_actions_never_dispatched(self):
        async with connected(execute=True) as (screen, ws, old):
            async def changed(_):
                await frame(ws, 8, "black")
                await screen.latest(after=7, timeout=2)
                return True

            with patch.object(screen, "_send", wraps=screen._send) as output:
                with patch("agent.desktop._approve", return_value=False):
                    with self.assertRaisesRegex(RuntimeError, "declined"):
                        await screen.act(CLICK, old)
                with patch("agent.desktop._approve", side_effect=changed):
                    self.assertIn("changed", await screen.act(CLICK, old))
                self.assertNotIn("computer.commands", [call.args[0] for call in output.await_args_list])
                self.assertFalse(screen.pending)

    async def test_nack_cancels_pending_ack_and_open_stream(self):
        async with connected(execute=True) as (screen, ws, _):
            model = Planner()
            with closing(Memory(":memory:", "test", "Click")) as memory:
                agent = Agent(screen, model, memory, log=lambda _: None)
                with patch("agent.desktop._approve", return_value=True):
                    run = asyncio.create_task(agent.run())
                    await receive(ws, "computer.label.updated")
                    await receive(ws, "computer.label.updated")
                    cmd, = (await receive(ws, "computer.commands"))["cmds"]
                    await send(ws, "computer.input.nack", scope="user-input",
                               cmd_ids=[cmd["cmd_id"]], released=[])
                    with self.assertRaisesRegex(RuntimeError, "user-input"):
                        await asyncio.wait_for(run, 2)
                self.assertFalse(screen.pending)
                self.assertTrue(model.closed.is_set())
                self.assertNotIn("acked", memory.history(5))

    async def test_escape_cancels_model_before_first_token(self):
        async with connected() as (screen, ws, _):
            model = Planner(block=True)
            with closing(Memory(":memory:", "test", "Click")) as memory:
                run = asyncio.create_task(Agent(screen, model, memory, log=lambda _: None).run())
                await asyncio.wait_for(model.started.wait(), 2)
                await send(ws, "computer.input.nack", scope="escape", cmd_ids=[], released=[])
                with self.assertRaisesRegex(RuntimeError, "escape"):
                    await asyncio.wait_for(run, 2)
                self.assertTrue(model.closed.is_set())
                self.assertFalse(screen.pending)
