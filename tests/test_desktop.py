"""Drive the private pipe protocol with in-memory streams and synthetic JPEGs."""

import asyncio
from contextlib import asynccontextmanager, closing
import json
import unittest
from unittest.mock import AsyncMock, patch

from agent.actions import parse
from agent.desktop import Desktop
from agent.loop import Agent
from agent.memory import Memory
from agent.vision import action_views
from tests.test_loop import Model, jpeg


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

    async def receive(self, op):
        request = await asyncio.wait_for(self.sent.get(), 1)
        assert request["op"] == op
        return request

    def event(self, event, **data):
        self.stdout.feed_data(json.dumps(dict(event=event, **data)).encode() + b"\n")

    def snapshot(self, colors=("white", "red"), **state):
        frames = [jpeg(color) for color in colors]
        displays = [dict(id=100+j, x=-320*j, y=0, width=320, height=200,
                         shotWidth=320, shotHeight=200, seq=3+j, captured=1.45 + .01*j,
                         bytes=len(frame)) for j, frame in enumerate(frames)]
        self.event("observation", sent=1.5, displays=displays, **dict(held=[], pending=0) | state)
        for frame in frames:
            self.stdout.feed_data(frame)


@asynccontextmanager
async def connected(execute=True, overlay=True):
    pipe = Pipe()
    with patch("agent.desktop._launch", return_value=pipe) as launch:
        async with Desktop(execute, overlay=overlay) as screen:
            yield screen, pipe, launch.call_args.args[1:]
    pipe.wait.assert_awaited_once()


async def observe(screen, pipe, **kwargs):
    task = asyncio.create_task(screen.observe())
    await pipe.receive("observe")
    pipe.snapshot(**kwargs)
    return await asyncio.wait_for(task, 1)


class DesktopTests(unittest.IsolatedAsyncioTestCase):
    async def test_explicit_live_mode_only(self):
        for live, overlay, expected in [(True, True, ("--execute", "--overlay")),
                                        (True, False, ("--execute",)), (False, True, ("--preview",))]:
            async with connected(live, overlay) as (_, _, flags):
                self.assertEqual(flags, expected)

    async def test_all_displays_keep_identity_and_capture_time(self):
        async with connected() as (screen, pipe, _):
            frames, state = await observe(screen, pipe, cursor=[101, 56, 66], held=["w"], pending=2)
            self.assertEqual(state, dict(cursor=[101, 56, 66], held=["w"], pending=2))
            self.assertEqual([f.display_id for f in frames], [100, 101])
            self.assertEqual([f.encoding_ms for f in frames], [50, 40])
            self.assertEqual(screen.displays[101]["x"], -320)
            self.assertEqual(frames[1].source, jpeg("red"))
            updated, _ = await observe(screen, pipe, colors=("white", "black"))
            self.assertIs(updated[0].pixels, frames[0].pixels)
            self.assertIsNot(updated[1].pixels, frames[1].pixels)
            self.assertIs(await screen.latest(), updated[0])

    async def test_secondary_pointer_and_foreground_typing(self):
        async with connected() as (screen, pipe, _):
            frames, _ = await observe(screen, pipe)
            views = action_views(frames)
            click = parse("click 2 120 30", views)
            self.assertIsNone(await screen.act(click, frames[1]))
            self.assertEqual(await pipe.receive("input"),
                             dict(op="input", id=1, display=101, line="click 120 30"))
            await screen.act(parse("type  test", views), frames[0])
            self.assertEqual(await pipe.receive("input"),
                             dict(op="input", id=2, display=None, line="type  test"))
            pipe.event("result", id=1, error="private details")
            pipe.event("result", id=2)
            _, state = await observe(screen, pipe)
            self.assertEqual(state, dict(held=[], pending=0, input_failed=True))
            _, state = await observe(screen, pipe, colors=("white",))
            self.assertNotIn("input_failed", state)
            self.assertIn("disconnected", await screen.act(click, frames[1]))
            self.assertTrue(pipe.sent.empty())

    async def test_backpressure_waits_for_a_slot_and_takeover_cancels_input(self):
        async with connected() as (screen, pipe, _):
            frames, _ = await observe(screen, pipe)
            command = parse("wait 100", action_views(frames))
            for _ in range(12):
                await screen.act(command, frames[0])
                await pipe.receive("input")
            blocked = asyncio.create_task(screen.act(command, frames[0]))
            await asyncio.sleep(0)
            self.assertFalse(blocked.done())
            pipe.event("result", id=1)
            self.assertEqual((await pipe.receive("input"))["id"], 13)
            await blocked
            blocked = asyncio.create_task(screen.act(command, frames[0]))
            await asyncio.sleep(0)
            pipe.event("stopped", reason="Physical input detected")
            with self.assertRaisesRegex(RuntimeError, "Physical input"):
                await asyncio.wait_for(blocked, 1)
            self.assertTrue(pipe.sent.empty())

    async def test_native_stop_cancels_stream_before_first_token(self):
        started, canceled = asyncio.Event(), asyncio.Event()

        async def stream(*args, **kwargs):
            try:
                started.set()
                await asyncio.Event().wait()
                yield "type should not run"
            finally:
                canceled.set()

        async with connected() as (screen, pipe, _):
            model = Model()
            model.stream = stream
            with closing(Memory(":memory:", "task", "Check the screen")) as memory:
                task = asyncio.create_task(Agent(screen, model, memory, log=lambda _: None).run())
                await pipe.receive("observe")
                pipe.snapshot()
                await asyncio.wait_for(started.wait(), 2)
                pipe.event("stopped", reason="Physical input detected")
                with self.assertRaisesRegex(RuntimeError, "Physical input"):
                    await asyncio.wait_for(task, 2)
                self.assertTrue(canceled.is_set())
                self.assertTrue(pipe.sent.empty())

    async def test_lock_clears_receipts_and_resume_uses_fresh_displays(self):
        async with connected() as (screen, pipe, _):
            frames, _ = await observe(screen, pipe)
            cmd = parse("wait 250", action_views(frames))
            task = asyncio.create_task(screen.dispatch_and_wait(cmd, frames[0]))
            await pipe.receive("input")
            pipe.event("locked")
            await asyncio.wait_for(screen.locked.wait(), 1)
            self.assertEqual(await task, "Input interrupted")
            self.assertFalse(screen.frames)
            resume = asyncio.create_task(screen.resume())
            pipe.event("unlocked")
            await pipe.receive("resume")
            await resume
            new, _ = await observe(screen, pipe, colors=("blue",))
            self.assertFalse(screen.locked.is_set())
            self.assertEqual([frame.source for frame in new], [jpeg("blue")])

    async def test_stop_remains_final_during_lock(self):
        async with connected() as (screen, pipe, _):
            pipe.event("locked")
            await screen.locked.wait()
            task = asyncio.create_task(screen.resume())
            pipe.event("stopped", reason="Stopped")
            with self.assertRaisesRegex(RuntimeError, "Stopped"):
                await asyncio.wait_for(task, 1)
            self.assertTrue(pipe.sent.empty())

    async def test_capture_failure_before_first_frame(self):
        async with connected() as (screen, pipe, _):
            task = asyncio.create_task(screen.observe())
            await pipe.receive("observe")
            pipe.event("stopped", reason="Display capture failed")
            with self.assertRaisesRegex(RuntimeError, "Display capture failed"):
                await asyncio.wait_for(task, 1)

    async def test_report_keeps_followup_for_next_instruction(self):
        async with connected() as (screen, pipe, _):
            await observe(screen, pipe)
            incoming = asyncio.get_running_loop().create_future()
            task = asyncio.create_task(screen.report("task", "Done", paused=False, incoming=incoming))
            self.assertIn("Done", (await pipe.receive("report"))["message"])
            pipe.event("reported")
            await screen.reported.wait()
            self.assertFalse(screen.frames)
            self.assertFalse(task.done())
            incoming.set_result("Next")
            await task
            self.assertEqual(incoming.result(), "Next")
