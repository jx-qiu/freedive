"""Drive the private pipe protocol with in-memory streams and synthetic JPEGs."""

import asyncio
from contextlib import asynccontextmanager, closing
import json
import unittest
from unittest.mock import AsyncMock, patch

from agent.actions import parse
from agent.desktop import Desktop
from agent.loop import Agent, Assistance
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

    def result(self, serial, **data):
        self.event("result", id=serial, received=1.0, started=1.25, finished=1.375, **data)

    def snapshot(self, colors=("white", "red"), **state):
        frames = [jpeg(color) for color in colors]
        displays = [dict(id=100+j, x=-320*j, y=0, width=320, height=200,
                         shotWidth=320, shotHeight=200, seq=3+j, captured=1.45 + .01*j,
                         viewWidth=320, viewHeight=200, encodeMS=3+j, bytes=len(frame), detailBytes=0)
                    for j, frame in enumerate(frames)]
        self.event("observation", sent=1.5, displays=displays, **dict(held=[], pending=0) | state)
        for frame in frames:
            self.stdout.feed_data(frame)
            self.stdout.feed_data(bytes(128 * 80))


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
            self.assertEqual([f.encoding_ms for f in frames], [3, 4])
            self.assertGreaterEqual(frames[0].age_ms, 50)
            self.assertEqual(screen.displays[101]["x"], -320)
            self.assertEqual(frames[1].source, jpeg("red"))
            updated, _ = await observe(screen, pipe, colors=("white", "black"))
            self.assertEqual(updated[0].source, frames[0].source)
            self.assertNotEqual(updated[1].source, frames[1].source)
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
            pipe.result(1, error="private details")
            pipe.result(2)
            _, state = await observe(screen, pipe)
            self.assertEqual(state, dict(held=[], pending=0, input_failed=[["click", "execution"]]))
            _, state = await observe(screen, pipe, colors=("white",))
            self.assertNotIn("input_failed", state)
            self.assertIn("disconnected", await screen.act(click, frames[1]))
            self.assertTrue(pipe.sent.empty())

    async def test_backpressure_waits_for_a_slot_and_takeover_cancels_input(self):
        async with connected() as (screen, pipe, _):
            frames, _ = await observe(screen, pipe)
            command = parse("hold right 100", action_views(frames))
            for _ in range(12):
                await screen.act(command, frames[0])
                await pipe.receive("input")
            blocked = asyncio.create_task(screen.act(command, frames[0]))
            await asyncio.sleep(0)
            self.assertFalse(blocked.done())
            pipe.result(1)
            self.assertEqual((await pipe.receive("input"))["id"], 13)
            await blocked
            blocked = asyncio.create_task(screen.act(command, frames[0]))
            await asyncio.sleep(0)
            pipe.event("paused", reason="Physical input detected")
            with self.assertRaises(asyncio.CancelledError):
                await asyncio.wait_for(blocked, 1)
            self.assertTrue(screen.manual_pause.is_set())
            self.assertTrue(pipe.sent.empty())

    async def test_late_receipts_update_originating_turn_and_redact_input(self):
        async with connected() as (screen, pipe, _):
            model = Model(["click 1 20 15\ntype private payload"], ["press e"], ["stop Blocked"])
            with closing(Memory(":memory:", "task", "check")) as memory:
                agent = Agent(screen, model, memory, log=lambda _: None)
                task = asyncio.create_task(agent.run())
                await pipe.receive("observe")
                pipe.snapshot()
                for i in (1, 2):
                    self.assertEqual((await pipe.receive("input"))["id"], i)
                await pipe.receive("observe")
                pipe.snapshot(pending=2)
                self.assertEqual((await pipe.receive("input"))["id"], 3)
                await pipe.receive("observe")
                pipe.result(1)
                pipe.result(2, error="keyHeld")
                pipe.snapshot(pending=1)
                self.assertEqual((await pipe.receive("cancel"))["id"], 3)
                pipe.event("cancelled", through=3)
                await asyncio.wait_for(task, 2)
                a, b, c = agent.metrics
                click, typing = (item["native"] for item in a["actions"])
                self.assertEqual(click, dict(id=1, status="completed", started=1.25, finished=1.375,
                                             execution_ms=125, queue_ms=250))
                self.assertEqual((typing["status"], typing["error"]), ("failed", "keyHeld"))
                self.assertEqual(b["capture"]["pending"], 2)
                self.assertEqual(b["actions"][0]["native"], dict(id=3, status="interrupted"))
                self.assertEqual(c["capture"]["pending"], 1)
                self.assertIn("input_failed type keyHeld", model.requests[2][1])
                self.assertNotIn("private", json.dumps(agent.metrics))

    async def test_done_preserves_submitted_input_and_allows_takeover(self):
        for takeover in (False, True):
            async with connected() as (screen, pipe, _):
                emitted = asyncio.Event()
                model = Model(["press a\npress b"], ["done Typed\n", emitted.set])
                with closing(Memory(":memory:", "task", "Type ab")) as memory:
                    agent = Agent(screen, model, memory, max_turns=2, log=lambda _: None)
                    task = asyncio.create_task(agent.run())
                    await pipe.receive("observe")
                    pipe.snapshot()
                    await pipe.receive("input")
                    await pipe.receive("input")
                    await pipe.receive("observe")
                    pipe.snapshot(pending=2)
                    await asyncio.wait_for(emitted.wait(), 1)
                    pipe.result(1)
                    await asyncio.wait_for(screen._pending[1].receipt, 1)
                    self.assertTrue(pipe.sent.empty())
                    self.assertNotIn("reported:", memory.history(5))
                    if takeover:
                        pipe.event("paused", reason="Physical input detected.")
                        self.assertEqual(await asyncio.wait_for(task, 1), Assistance("Physical input detected."))
                        self.assertNotIn("reported:", memory.history(5))
                        self.assertEqual(agent.metrics[-1]["status"], "interrupted")
                    else:
                        pipe.result(2)
                        self.assertEqual(await asyncio.wait_for(task, 1), "Typed")
                        self.assertIn("reported: Typed", memory.history(5))
                        await pipe.receive("cancel")
                    self.assertEqual(len(model.requests), 2)
                    self.assertTrue(pipe.sent.empty())

    async def test_missing_receipt_is_unconfirmed_on_disconnect(self):
        async with connected() as (screen, pipe, _):
            frames, _ = await observe(screen, pipe)
            await screen.act(parse("hold e 200", action_views(frames)), frames[0])
            await pipe.receive("input")
            pipe.close()
            await screen.reader
            self.assertEqual(screen.dispatch_metrics["native"]["status"], "unconfirmed")

    async def test_timed_key_reports_its_dsl_action(self):
        async with connected() as (screen, pipe, _):
            frames, _ = await observe(screen, pipe)
            await screen.act(parse("hold e 200", action_views(frames)), frames[0])
            await pipe.receive("input")
            pipe.result(1, error="unknownKey")
            _, state = await observe(screen, pipe)
            self.assertEqual(state["input_failed"], [["hold", "unknownKey"]])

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
                pipe.event("stopped", reason="Client disconnected")
                with self.assertRaisesRegex(RuntimeError, "Client disconnected"):
                    await asyncio.wait_for(task, 2)
                self.assertTrue(canceled.is_set())
                self.assertTrue(pipe.sent.empty())

    async def test_lock_clears_receipts_and_resume_uses_fresh_displays(self):
        async with connected() as (screen, pipe, _):
            frames, _ = await observe(screen, pipe)
            cmd = parse("hold space 250", action_views(frames))
            task = asyncio.create_task(screen.dispatch_and_wait(cmd, frames[0]))
            await pipe.receive("input")
            pipe.event("paused")
            await asyncio.wait_for(screen.paused.wait(), 1)
            self.assertEqual(await task, "Input interrupted")
            self.assertFalse(screen.frames)
            resume = asyncio.create_task(screen.resume())
            pipe.event("unlocked")
            await pipe.receive("resume")
            await resume
            new, _ = await observe(screen, pipe, colors=("blue",))
            self.assertFalse(screen.paused.is_set())
            self.assertEqual([frame.source for frame in new], [jpeg("blue")])

    async def test_stop_remains_final_during_lock(self):
        async with connected() as (screen, pipe, _):
            pipe.event("paused")
            await screen.paused.wait()
            task = asyncio.create_task(screen.resume())
            pipe.event("stopped", reason="Stopped")
            with self.assertRaisesRegex(RuntimeError, "Stopped"):
                await asyncio.wait_for(task, 1)
            self.assertTrue(pipe.sent.empty())

    async def test_resume_requires_both_unlock_and_explicit_user_consent(self):
        for unlock_first in (True, False):
            async with connected() as (screen, pipe, _):
                await observe(screen, pipe)
                pipe.event("paused", reason="Physical input detected.")
                pipe.event("paused")
                await screen.manual_pause.wait()
                self.assertFalse(screen.frames)
                task = asyncio.create_task(screen.resume())
                if unlock_first:
                    pipe.event("unlocked")
                else:
                    screen.allow_resume()
                await asyncio.sleep(0)
                self.assertFalse(task.done())
                self.assertTrue(pipe.sent.empty())
                if unlock_first:
                    screen.allow_resume()
                else:
                    pipe.event("unlocked")
                await pipe.receive("resume")
                await task
                self.assertFalse(screen.paused.is_set())
                self.assertFalse(screen.manual_pause.is_set())

    async def test_capture_failure_before_first_frame(self):
        async with connected() as (screen, pipe, _):
            task = asyncio.create_task(screen.observe())
            await pipe.receive("observe")
            pipe.event("stopped", reason="Display capture failed")
            with self.assertRaisesRegex(RuntimeError, "Display capture failed"):
                await asyncio.wait_for(task, 1)

    async def test_noninteractive_report_waits_for_dismissal(self):
        async with connected() as (screen, pipe, _):
            await observe(screen, pipe)
            task = asyncio.create_task(screen.report("Done", paused=False))
            self.assertIn("Done", (await pipe.receive("report"))["message"])
            pipe.event("reported")
            await screen.reported.wait()
            self.assertFalse(screen.frames)
            self.assertFalse(task.done())
            pipe.close()
            await task
