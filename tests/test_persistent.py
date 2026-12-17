"""Drive real WebSockets with synthetic JPEGs and an in-memory engine."""
import asyncio
import base64
from contextlib import aclosing, closing
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from websockets.asyncio.server import serve

from agent.loop import Agent, REVIEW
from agent.memory import Memory
from agent.persistent import ActionSession, SessionModel
from agent.responses import ResponseError
from agent.vision import Frame, Screen
from gateway.skydive_gateway import Engine, serve_session
from tests.test_loop import jpeg


class FakeEngine:
    params = SimpleNamespace(max_tokens=10)
    slots = 2
    limit = 100

    def __init__(self, script):
        self.pending = asyncio.Queue()
        self.script = iter(script)
        self.updates = []
        self.closed = asyncio.Event()

    async def render(self, message, first):
        self.updates.append(message)
        return dict(prompt_token_ids=[0] * message.get("size", 20))

    async def generate(self):
        try:
            while True:
                await self.pending.get()
                answer = next(self.script)
                for text, reason in ((answer[:3], None), (answer[3:], "stop")):
                    part = SimpleNamespace(text=text, token_ids=[5, 1], finish_reason=reason)
                    yield SimpleNamespace(outputs=[part], finished=False)
        finally:
            self.closed.set()


class SessionTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.memory = self.enterContext(closing(Memory(":memory:", "test", "Inspect the mark")))
        self.connections = []
        self.script = iter([])

        async def handler(ws):
            self.assertEqual(ws.request.path, "/v1/skydive")
            self.assertEqual(ws.request.headers["Authorization"], "Bearer synthetic")
            engine = next(self.script)
            self.connections.append(engine)
            incoming = asyncio.Queue()

            async def send(event):
                await ws.send(json.dumps(event))

            job = asyncio.create_task(serve_session(engine, incoming, send))
            try:
                async for msg in ws:
                    incoming.put_nowait(json.loads(msg))
            finally:
                job.cancel()
                await asyncio.gather(job, return_exceptions=True)

        server = await self.enterAsyncContext(serve(handler, "127.0.0.1", 0))
        port = server.sockets[0].getsockname()[1]
        self.model = await self.enterAsyncContext(aclosing(SessionModel(
            f"http://127.0.0.1:{port}/v1/responses", "test", "synthetic", timeout=2)))
        self.session = await self.enterAsyncContext(aclosing(ActionSession(self.model, self.memory, "summary")))

    async def ask(self, images, identities):
        return "".join([p async for p in self.session.stream("rules", "observation", images, identities)])

    async def test_streaming_actions_reuse_live_slots_only_and_review_is_independent(self):
        engine = FakeEngine(["click 2 10 10", "wait 1", 'done "Ready"'])
        self.script = iter([engine])
        screen = Screen()
        screen.dry_run = False
        screen.push(1, jpeg())
        screen.keyboard_window = Frame.decode(8, jpeg("blue"), window_id=73)
        actions = []

        async def observe(**kwargs):
            return await screen.latest(**kwargs), {"keyboard_target": "Pad"}

        async def act(cmd, frame):
            actions.append(cmd)
            screen.keyboard_window = Frame.decode(9, jpeg("black"), window_id=73)
            asyncio.get_running_loop().call_soon(screen.push, 2, jpeg())

        screen.observe, screen.dispatch = observe, act

        async def review(system, prompt, images, **kwargs):
            self.assertEqual(system, REVIEW)
            self.assertEqual(images[:2], (jpeg(), jpeg("black")))
            await asyncio.wait_for(engine.closed.wait(), 1)
            yield "Current evidence is visible.\nOK"

        agent = Agent(screen, self.model, self.memory, log=lambda _: None)
        with patch.object(self.model, "stream", review):
            self.assertEqual(await agent.run(), "Ready")
        first, second, third = engine.updates
        self.assertEqual(len(actions), 1)
        self.assertEqual(actions[0].window_id, 73)
        self.assertIn("Inspect the mark", first["prefix"])
        self.assertIsNone(second["system"])
        self.assertNotIn("Inspect the mark", second["prefix"])
        self.assertIn("acked: click 2 10 10", second["prefix"])
        self.assertEqual(second["images"], [None, base64.b64encode(jpeg("black")).decode()])
        self.assertEqual(third["images"], [None, None])
        self.assertEqual([m["images_sent"] for m in agent.metrics], [2, 1, 0])
        self.assertEqual([m["context_tokens"] for m in agent.metrics], [23, 46, 69])
        self.assertNotIn("Inspect the mark", json.dumps(agent.metrics))

    async def test_identical_pixels_on_a_new_target_and_recalled_images_are_resent(self):
        engine = FakeEngine(["wait 1"] * 3)
        self.script = iter([engine])
        for target in (21, 21, 22):
            await self.ask([jpeg(), jpeg(), jpeg()], [(None, 1), (target, 2)])
        self.assertEqual(engine.updates[1]["images"][:2], [None, None])
        self.assertTrue(engine.updates[1]["images"][2])
        self.assertTrue(engine.updates[2]["images"][1])

    async def test_rollover_does_not_block_input_and_keeps_intervening_receipts(self):
        self.model.watermark = .20
        old, new = FakeEngine(["wait 1", "wait 2"]), FakeEngine(["wait 3"])
        self.script = iter([old, new])
        started, release = asyncio.Event(), asyncio.Event()

        async def summary(system, prompt, **kwargs):
            self.assertIn("earlier", prompt)
            self.assertNotIn("later", prompt)
            started.set()
            await release.wait()
            yield "Progress checkpoint"

        self.memory.record("seen", "earlier")
        await self.ask([jpeg()], [1])
        summaries = []
        with patch.object(self.model, "stream", summary):
            self.assertFalse(await self.session.boundary(summaries))
            await asyncio.wait_for(started.wait(), 1)
            self.memory.record("acked", "later")
            self.assertEqual(await self.ask([jpeg()], [1]), "wait 2")
            self.assertEqual(self.memory.window_index, 0)
            release.set()
            await asyncio.wait_for(asyncio.shield(self.session.rollover), 1)
            self.assertEqual(self.memory.window_index, 0)
            self.assertTrue(await self.session.boundary(summaries))
        self.assertEqual(self.memory.window_index, 1)
        await self.ask([jpeg()], [1])
        self.assertIn("Progress checkpoint", new.updates[0]["prefix"])
        self.assertIn("acked: later", new.updates[0]["prefix"])
        self.assertTrue(new.updates[0]["images"][0])
        self.assertTrue(new.updates[0]["system"])
        self.assertEqual(len(summaries), 1)

    async def test_single_slot_releases_waiting_request_before_summary(self):
        self.model.watermark = .2
        engine = FakeEngine(["wait 1"])
        engine.slots = 1
        self.script = iter([engine])
        self.memory.record("seen", "progress")
        await self.ask([jpeg()], [1])

        async def summary(*args, **kwargs):
            await asyncio.wait_for(engine.closed.wait(), 1)
            yield "progress"

        with patch.object(self.model, "stream", summary):
            self.assertTrue(await self.session.boundary([]))
        self.assertEqual(self.memory.window_index, 1)

    async def test_capacity_rejection_never_generates_or_replays_an_action(self):
        engine = FakeEngine(["wait 1"])
        engine.limit = 50
        self.model.watermark = .99
        fresh = FakeEngine(['done "ok"'])
        self.script = iter([engine, fresh])
        screen = Screen()
        screen.push(1, jpeg())
        screen.dry_run = False

        async def review(*args, **kwargs):
            yield "Confirmed.\nOK"

        with patch.object(self.model, "stream", review):
            agent = Agent(screen, self.model, self.memory, log=lambda _: None)
            self.assertEqual(await agent.run(), "ok")
        self.assertEqual([m["status"] for m in agent.metrics], ["ok", "rotate", "ok"])
        self.assertTrue(engine.pending.empty())
        self.assertEqual(self.memory.window_index, 1)
        self.assertTrue(fresh.updates[0]["images"][0])

    async def test_oversize_first_observation_fails_without_loop(self):
        engine = FakeEngine([])
        engine.limit = 20
        self.script = iter([engine])
        with self.assertRaisesRegex(ResponseError, "Initial observation"):
            await self.ask([jpeg()], [1])
        self.assertTrue(engine.pending.empty())

    async def test_interrupt_while_waiting_for_first_action_closes_engine(self):
        engine = FakeEngine([])
        waiting = asyncio.Event()

        async def slow():
            try:
                await engine.pending.get()
                waiting.set()
                await asyncio.Event().wait()
                yield
            finally:
                engine.closed.set()

        engine.generate = slow
        self.script = iter([engine])
        screen = Screen()
        screen.push(1, jpeg())
        agent = Agent(screen, self.model, self.memory, log=lambda _: None)
        job = asyncio.create_task(agent.run())
        await asyncio.wait_for(waiting.wait(), 1)
        screen.stop("interrupted")
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            await asyncio.wait_for(job, 1)
        await asyncio.wait_for(engine.closed.wait(), 1)
        self.assertFalse(self.memory.history(1))

    async def test_cancel_summary_never_publishes_stale_history(self):
        self.model.watermark = .2
        engine = FakeEngine(["wait 1"])
        self.script = iter([engine])
        cancelled = asyncio.Event()

        async def slow(*args, **kwargs):
            try:
                await asyncio.Event().wait()
                yield "missed correction"
            finally:
                cancelled.set()

        self.memory.record("seen", "old")
        await self.ask([jpeg()], [1])
        with patch.object(self.model, "stream", slow):
            await self.session.boundary([])
            self.memory.instruct("New goal")
            await self.session.aclose()
        self.assertTrue(cancelled.is_set())
        self.assertEqual(self.memory.window_index, 0)
        self.assertEqual(self.memory.goal, "New goal")

    async def test_concurrent_goal_change_invalidates_completed_summary(self):
        async def changed_goal(history):
            self.memory.instruct("Revised")
            return "out of date"

        self.memory.record("seen", "first")
        checkpoint = await self.memory.prepare_rollover(changed_goal)
        self.assertFalse(self.memory.publish(*checkpoint))
        self.assertNotIn("out of date", self.memory.context())


class BoundaryTests(unittest.IsolatedAsyncioTestCase):
    async def test_replace_bos_without_moving_visual_placeholders(self):
        original = {"prompt_token_ids": [0, 8, 5, 7], "mm_placeholders": {"image": [2]}}
        engine = Engine.__new__(Engine)
        engine.models = SimpleNamespace(is_base_model=lambda name: name == "test")
        engine.tokenizer = SimpleNamespace(bos_token_id=0, eos_token_id=1, convert_tokens_to_ids=lambda s: 8)
        engine.request = dict

        async def render(request, previous):
            parts = request["input"][0]["content"]
            self.assertIn("Image 1 unchanged", parts[0]["text"])
            self.assertEqual(parts[2]["type"], "input_image")
            return SimpleNamespace(engine_input=original)

        engine.renderer = SimpleNamespace(_render_resolved_response_inputs=render)
        prompt = await engine.render(dict(model="test", prefix="", prompt="now", images=[None, "JPEG"]), False)
        self.assertEqual(prompt["prompt_token_ids"], [1, 8, 5, 7])
        self.assertEqual(prompt["mm_placeholders"], original["mm_placeholders"])
        self.assertEqual(original["prompt_token_ids"][0], 0)
