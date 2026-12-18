"""Exercise native benchmark video and receipts with synthetic displays only."""

import asyncio
from contextlib import asynccontextmanager
from dataclasses import replace
import json
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch

from aiohttp.test_utils import TestServer

from agent.actions import Command, parse
from agent.native import CLIENT
from transport.link import Link
from server.screen import RemoteScreen
from server.service import app_for
from tests.benchmark_desktop import Desktop
from tests.test_loop import Model
from tests.test_ws_media import encode, sample


class Pipe:
    def __init__(self):
        self.stdout = asyncio.StreamReader()
        self.sent = asyncio.Queue()
        self.stdin = self
        self.wait = AsyncMock(return_value=0)

    def close(self):
        self.stdout.feed_eof()

    def write(self, data):
        self.sent.put_nowait(json.loads(data))

    async def drain(self):
        pass

    async def receive(self):
        return await asyncio.wait_for(self.sent.get(), 1)

    def event(self, event, **data):
        self.stdout.feed_data(json.dumps(dict(event=event, **data)).encode() + b"\n")

    def video(self, display, seq, packet, **fields):
        meta = sample(display, seq=seq, key=packet.is_keyframe)
        del meta["epoch"]
        meta.update(through=23, confirmed=meta["captured"], encodeMS=3, bytes=packet.size)
        meta.update(fields)
        if meta["cursor"] is None:
            del meta["cursor"]
        self.event("video", **meta)
        self.stdout.feed_data(bytes(packet))


class Decoded(Desktop):
    decode = True


@asynccontextmanager
async def connected(cls=Desktop, *, fixture=True):
    pipe = Pipe()
    pipe.event("layout", displays=[dict(id=d, x=x, y=0, width=96, height=64,
                                        shotWidth=192, shotHeight=128) for d, x in [(11, 0), (22, -96)]])
    # The secondary display happens to finish encoding first.
    pipe.video(22, 4, next(encode([220])))
    pipe.video(11, 3, next(encode([50])))
    with patch("transport.client._launch", return_value=pipe) as launch:
        async with cls(execute=not fixture, fixture=fixture) as screen:
            assert launch.call_args.args[1:] == ("--stream-fixture" if fixture else "--stream",)
            yield screen, pipe
    pipe.wait.assert_awaited_once()


class DesktopTests(unittest.IsolatedAsyncioTestCase):
    @unittest.skipUnless(CLIENT.is_file(), "Build the Mac fixture with make client")
    async def test_benchmark_trial_uses_native_video_and_simulated_receipts(self):
        from tests.live_workspace import options
        from tests.ws_bench import benchmark_runner

        receipts = []

        class Fixture(Desktop):
            async def dispatch(self, cmd, frame):
                if not self._args.fixture or not self.simulated:
                    raise AssertionError("Expected a simulated desktop")
                error = await self.dispatch_and_wait(cmd, frame)
                receipts.append((cmd.verb, frame.display_id, cmd.point, error))
                return error

        model = Model(["click 2 400 300"], ["done Checked both displays"])
        model.model = "scripted"
        server = TestServer(app_for(lambda mode: model))
        self.addAsyncCleanup(server.close)
        await server.start_server()
        url = str(server.make_url("/").with_scheme("ws"))
        args = options(["--url", url, "--timeout", "15"], headless=True)
        with patch.object(RemoteScreen, "post_input_timeout", 2):
            async with asyncio.timeout(20), Fixture(execute=False, fixture=True) as screen:
                # Setup consumes native serial 1 before the benchmark starts.
                self.assertIsNone(await screen.dispatch_and_wait(parse("press a", []), await screen.latest()))
                async with benchmark_runner(args) as run:
                    result = await run(screen, "cards", "Check both displays.", args)
        self.assertEqual(result, ("finished", 2, True, "Checked both displays"))
        self.assertEqual(receipts, [("click", 22, (400, 300), None)])
        for _, _, images in model.requests:
            self.assertEqual([image.size for image in images], [(1280, 800), (800, 600)])
            self.assertGreater(images[0].native.getpixel((50, 50))[0], 200)
            self.assertGreater(images[1].native.getpixel((50, 50))[2], 200)

    async def test_raw_trial_starts_at_keyframe_and_forwards_original_video(self):
        with self.assertRaises(ValueError):
            Desktop(execute=False)
        async with connected(fixture=False) as (screen, pipe):
            self.assertEqual(screen.displays[22]["x"], -96)
            self.assertEqual(screen.frames[22].size, (192, 128))
            link = Link(None)
            progress = SimpleNamespace(through=0, finished=0)
            stream = asyncio.create_task(screen.stream(link, progress))
            await asyncio.sleep(0)
            initial, dependent, idle = encode([30, 60, 60])
            pipe.video(22, 5, dependent)
            pipe.video(22, 6, initial)
            await asyncio.wait_for(link.ready.wait(), 1)
            feed = link.video[22].queue
            meta, packet = await asyncio.wait_for(feed.get(), 1)
            self.assertEqual(packet, bytes(initial))
            self.assertEqual((meta["display"], meta["epoch"], meta["seq"], meta["through"]), (22, 1, 6, 0))
            progress.through = 1
            progress.finished = meta["captured"] + .2
            # Both samples retain the original capture time. Only the idle
            # confirmation at the action boundary can acknowledge the action.
            pipe.video(22, 7, dependent, captured=meta["captured"], confirmed=progress.finished - .01)
            pipe.video(22, 8, idle, captured=meta["captured"], confirmed=progress.finished)
            for expected in (0, 1):
                meta, _ = await asyncio.wait_for(feed.get(), 1)
                self.assertEqual(meta["through"], expected)
            stream.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await stream
            screen.updated.clear()
            pipe.video(11, 4, initial)
            await asyncio.wait_for(screen.updated.wait(), 1)
            self.assertNotIn(11, link.video)

    async def test_decoding_preserves_native_pixels_and_disables_raw_stream(self):
        async with connected(Decoded) as (screen, pipe):
            frames, state = await screen.observe()
            self.assertEqual([f.display_id for f in frames], [11, 22])
            self.assertEqual([f.seq for f in frames], [3, 4])
            self.assertEqual(frames[0].pixels.size, (192, 128))
            self.assertLess(frames[0].pixels.getpixel((1, 1))[0], 60)
            self.assertGreater(frames[1].pixels.getpixel((1, 1))[0], 220)
            for frame in frames:
                self.assertEqual(state["video"][frame.display_id], dict(
                    seq=frame.seq, captured=frame.captured, confirmed=frame.captured, held=["shift"],
                    pending=0, cursor=[frame.display_id, 42, 17]))
            screen.updated.clear()
            pipe.video(11, 4, next(encode([50])), captured=frames[0].captured,
                       confirmed=frames[0].captured + .5, cursor=None, held=[], pending=1)
            await asyncio.wait_for(screen.updated.wait(), 1)
            _, fresh = await screen.observe()
            self.assertEqual(fresh["video"][11], dict(seq=4, captured=frames[0].captured,
                                                       confirmed=frames[0].captured + .5, held=[], pending=1))
            self.assertEqual(fresh["video"][22], state["video"][22])
            with self.assertRaisesRegex(RuntimeError, "masked"):
                await screen.stream({}, None)

    async def test_dispatch_uses_checked_coordinates_and_serial_receipts(self):
        async with connected() as (screen, pipe):
            frame = screen.frames[22]
            cmd = Command("click", (42, 17), "open Other", 22)
            for invalid in (screen.frames[11], replace(frame, size=(96, 64))):
                self.assertIn("disconnected", await screen.dispatch_and_wait(cmd, invalid))
            first = asyncio.create_task(screen.dispatch_and_wait(cmd, frame))
            second = asyncio.create_task(screen.dispatch_and_wait(parse("press a", []), screen.frames[11]))
            self.assertEqual(await pipe.receive(),
                             dict(op="input", id=1, display=22, sourceDisplay=22, seq=4, line="click 42 17"))
            self.assertTrue(pipe.sent.empty())
            pipe.event("result", id=1)
            self.assertIsNone(await first)
            self.assertEqual(await pipe.receive(),
                             dict(op="input", id=2, display=None, sourceDisplay=11, seq=3, line="press a"))
            pipe.event("result", id=2, error="keyHeld")
            self.assertEqual(await second, "keyHeld")

    async def test_fixture_waits_for_button_up_before_the_next_guarded_gesture(self):
        async with connected() as (screen, pipe):
            frame = screen.frames[22]
            hold = Command("hold", (10, 20, "left", 300), "", 22)
            action = asyncio.create_task(screen.dispatch_and_wait(hold, frame))
            await pipe.receive()
            following = asyncio.create_task(screen.dispatch_and_wait(Command("move", (30, 40), "", 22), frame))
            pipe.event("result", id=1, held=["mouse1"])
            picture, = encode([220])
            pipe.video(22, 5, picture, through=0, held=[])
            pipe.video(22, 6, picture, through=1, held=["mouse1"])
            with self.assertRaises(TimeoutError):
                await asyncio.wait_for(pipe.sent.get(), .05)
            pipe.video(22, 7, picture, through=1, held=[])
            self.assertIsNone(await asyncio.wait_for(action, 1))
            self.assertEqual((await pipe.receive())["line"], "move 30 40")
            pipe.event("result", id=2)
            self.assertIsNone(await following)

    async def test_cancellation_drops_late_receipt(self):
        async with connected() as (screen, pipe):
            async def press():
                return await screen.dispatch_and_wait(parse("press a", []), await screen.latest())
            first = asyncio.create_task(press())
            self.assertEqual((await pipe.receive())["id"], 1)
            first.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await first
            self.assertEqual(await pipe.receive(), dict(op="cancel", id=1))
            next_action = asyncio.create_task(press())
            self.assertEqual((await pipe.receive())["id"], 2)
            pipe.event("result", id=1, error="keyHeld")
            pipe.event("cancelled", through=1)
            pipe.event("result", id=2)
            self.assertIsNone(await next_action)

    async def test_takeover_lock_and_disconnect_abort_trial_and_input(self):
        for reason in ("Physical input detected", "Desktop locked", "Mac client exited"):
            async with connected() as (screen, pipe):
                stream = asyncio.create_task(screen.stream({}, None))
                cmd = parse("hold a 200", [])
                action = asyncio.create_task(screen.dispatch_and_wait(cmd, await screen.latest()))
                await pipe.receive()
                if reason == "Mac client exited":
                    pipe.close()
                elif reason == "Desktop locked":
                    pipe.event("paused")
                else:
                    pipe.event("paused", reason=reason)
                for task in (stream, action):
                    with self.assertRaisesRegex(RuntimeError, reason):
                        await asyncio.wait_for(task, 1)
                with self.assertRaisesRegex(RuntimeError, reason):
                    await screen.dispatch_and_wait(cmd, screen.current)
                self.assertTrue(pipe.sent.empty())
