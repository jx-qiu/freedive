"""Drive real WebSockets with synthetic JPEGs and an in-memory engine."""
import asyncio
import base64
from contextlib import aclosing, closing
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch

from websockets.asyncio.server import serve

from agent.loop import Agent, PLAN, REVIEW, SUMMARY, SYSTEM
from agent.memory import Memory
from agent.persistent import ActionSession, GatewayError, SessionModel
from agent.trace import RunTrace
from agent.vision import Screen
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
                if not answer:
                    eos = SimpleNamespace(text="", token_ids=[1], finish_reason="stop")
                    yield SimpleNamespace(outputs=[eos], finished=False)
                    continue
                for text, reason in ((answer[:3], None), (answer[3:], "stop")):
                    part = SimpleNamespace(text=text, token_ids=[5, 1], finish_reason=reason)
                    yield SimpleNamespace(outputs=[part], finished=False)
        finally:
            self.closed.set()


class SessionTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.memory = self.enterContext(closing(Memory(":memory:", "test", "Inspect the mark")))
        self.connections = []
        self.sockets = []
        self.script = iter([])

        async def handler(ws):
            self.assertEqual(ws.request.path, "/v1/skydive")
            self.assertEqual(ws.request.headers["Authorization"], "Bearer synthetic")
            engine = next(self.script)
            self.connections.append(engine)
            self.sockets.append(ws)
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
        self.model = SessionModel(f"http://127.0.0.1:{port}/v1", "test", "synthetic", timeout=2)
        self.session = await self.enterAsyncContext(aclosing(ActionSession(self.model, self.memory, "summary")))

    async def ask(self, images, identities):
        return "".join([p async for p in self.session.stream("rules", "observation", images, identities)])

    async def test_trace_reconstructs_each_model_update_and_its_exact_images(self):
        state = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.model.trace = RunTrace(state, "session", self.memory.task_id)
        plan = FakeEngine(["Compare both images."])
        actions = FakeEngine(["inspect 2 10 20 80 50", "recall 1", "", "done Ready"])
        actions.limit = 1000
        review = FakeEngine(["I checked both.\nOK"])
        summary = FakeEngine(["Combined results."])
        self.script = iter((plan, actions, review, summary))
        screen = Screen()
        screen.dry_run = False
        screen.push(1, jpeg())
        screen.push(1, jpeg("red"), display_id=73)

        async def observe(inspection=None):
            if inspection:
                screen.push(2, jpeg("black"), display_id=73)
            return tuple(screen.frames.values()), dict(pending=0, cursor=[73, 15, 27])

        screen.observe = observe
        agent = Agent(screen, self.model, self.memory, plan=True, log=lambda _: None)
        self.assertEqual(await agent.run(), "Ready")
        summaries = []
        await self.model.complete(SUMMARY, "earlier observations", metrics=summaries)
        directory = state / "runs" / "session"
        paths = sorted(directory.glob("*.json"))
        metrics = [*agent.metrics[0]["planning"], *agent.metrics, *agent.metrics[-1]["review"], *summaries]
        self.assertEqual([state / m["trace"] for m in metrics], paths)
        records = [json.loads(p.read_text()) for p in paths]
        self.assertEqual([r["kind"] for r in records], ["plan"] + ["action"] * 4 + ["review", "summary"])
        self.assertEqual([r["output"] for r in records], ["Compare both images.", "inspect 2 10 20 80 50",
                         "recall 1", "", "done Ready", "I checked both.\nOK", "Combined results."])
        self.assertEqual([r["previous"] for r in records], [None, None, paths[1].name, paths[2].name,
                                                          paths[3].name, None, None])
        self.assertEqual([len(r["images"]) for r in records], [0, 2, 3, 3, 2, 3, 0])
        self.assertEqual(records[2]["image_labels"], ["\nImage 1 unchanged since last turn.\n",
                                                     "\nImage 2:\n", "\nImage 3:\n"])
        self.assertIn("Displays 1=320x200 2=320x200\n", records[1]["prompt"])
        self.assertNotIn("Displays ", records[2]["prompt"])
        self.assertEqual(records[4]["prompt"], "cursor 2 15 27\nCommands only.")
        requests = [request for engine in self.connections for request in engine.updates]
        for record, message in zip(records, requests, strict=True):
            files = [directory / name for name in record["images"]]
            for key in ("model", "system", "prefix", "prompt"):
                self.assertEqual(record[key], message[key])
            for slot, (path, encoded) in enumerate(zip(files, message["images"], strict=True), 1):
                if encoded is None:
                    self.assertIn(slot, record["reused_slots"])
                    previous = json.loads((directory / record["previous"]).read_text())
                    self.assertTrue(path.samefile(directory / previous["images"][slot - 1]))
                else:
                    self.assertNotIn(slot, record["reused_slots"])
                    self.assertEqual(path.read_bytes(), base64.b64decode(encoded))
        self.assertEqual((directory / records[3]["images"][2]).read_bytes(), jpeg("red"))
        self.assertFalse(list(directory.glob("*.tmp")))

    async def test_trace_retains_partial_generation_when_stopped_before_any_action(self):
        state = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.model.trace = RunTrace(state, "session", self.memory.task_id)
        engine = FakeEngine([])
        self.script = iter([engine])

        async def generate():
            await engine.pending.get()
            part = SimpleNamespace(text="click 1 ", token_ids=[7], finish_reason=None)
            yield SimpleNamespace(outputs=[part], finished=False)
            await asyncio.Event().wait()

        engine.generate = generate
        async with aclosing(self.session.stream("rules", "observe", [jpeg()], [1])) as stream:
            self.assertEqual(await anext(stream), "click 1 ")
        await self.session.aclose()
        path = state / self.session.window.diagnostics["trace"]
        record = json.loads(path.read_text())
        self.assertEqual((record["status"], record["output"]), ("interrupted", "click 1 "))
        self.assertEqual((path.parent / record["images"][0]).read_bytes(), jpeg())

    async def test_streaming_actions_reuse_live_slots_only_and_review_is_independent(self):
        engine = FakeEngine(["note Compare colors\nclick 2 10 10", "", "done Ready"])
        verification = FakeEngine(["Current evidence is visible.\nOK"])
        self.script = iter([engine, verification])
        screen = Screen()
        screen.dry_run = False
        screen.push(1, jpeg())
        screen.push(8, jpeg("red"), display_id=73)
        actions = []

        async def observe(inspection=None):
            return tuple(screen.frames.values()), dict(held=[], pending=0, unexpected="Private detail")

        async def act(cmd, frame):
            actions.append(cmd)
            screen.push(9, jpeg("black"), display_id=73)
            asyncio.get_running_loop().call_soon(screen.push, 2, jpeg())

        screen.observe, screen.dispatch = observe, act

        agent = Agent(screen, self.model, self.memory, log=lambda _: None)
        self.assertEqual(await agent.run(), "Ready")
        await asyncio.wait_for(engine.closed.wait(), 1)
        await asyncio.wait_for(verification.closed.wait(), 1)
        check, = verification.updates
        self.assertEqual(check["system"], REVIEW)
        self.assertEqual(tuple(map(base64.b64decode, check["images"][:2])), (jpeg(), jpeg("black")))
        self.assertEqual(agent.metrics[-1]["review"][0]["context_before"], 0)
        first, second, third = engine.updates
        self.assertEqual(len(actions), 1)
        self.assertEqual(actions[0].display_id, 73)
        self.assertIn("Inspect the mark", first["prefix"])
        self.assertEqual(first["prompt"], "Displays 1=320x200 2=320x200\nCommands only.")
        self.assertIsNone(second["system"])
        self.assertEqual(second["prefix"], "")
        self.assertIn("Past views available", second["prompt"])
        self.assertNotIn("Displays ", second["prompt"])
        self.assertEqual(third["prompt"], "Commands only.")
        self.assertIn("Displays 1=320x200 2=320x200\n", check["prompt"])
        self.assertIn("note Compare colors", check["prefix"])
        self.assertIn("click 2 10 10", check["prefix"])
        for update in (first, second, third, check):
            text = (update["system"] or "") + update["prefix"] + update["prompt"]
            self.assertNotIn("Desktop state", text)
            for hidden in ("Private detail", "keyboard_target", "target_visibility", "frontmost_app",
                           "changed in box", "No visible change", "Turn ", "Memory segment"):
                self.assertNotIn(hidden, text)
        self.assertEqual(second["images"], [None, base64.b64encode(jpeg("black")).decode()])
        self.assertEqual(third["images"], [None, None])
        self.assertEqual([m["images_sent"] for m in agent.metrics], [2, 1, 0])
        # Immediate EOS closes the middle turn while retaining the session and both live images.
        self.assertEqual(agent.metrics[1]["event_types"], {"end": 1})
        self.assertEqual(agent.metrics[1]["usage"]["output_tokens"], 1)
        self.assertEqual([m["context_tokens"] for m in agent.metrics], [23, 43, 66])
        self.assertNotIn("Inspect the mark", json.dumps(agent.metrics))

    async def test_plan_and_rejected_review_each_get_a_fresh_stream(self):
        plan = FakeEngine(["Check the marker."])
        actions = FakeEngine(["done First", "done Second"])
        reject = FakeEngine(["Needs more evidence."])
        approve = FakeEngine(["The marker is visible.\nOK"])
        self.script = iter([plan, actions, reject, approve])
        screen = Screen()
        screen.dry_run = False
        screen.push(1, jpeg())
        agent = Agent(screen, self.model, self.memory, plan=True, log=lambda _: None)
        self.assertEqual(await agent.run(), "Second")
        self.assertEqual([e.updates[0]["system"] for e in self.connections],
                         [PLAN, SYSTEM, REVIEW, REVIEW])
        self.assertEqual(plan.updates[0]["images"], [])
        self.assertIn("Check the marker.", actions.updates[0]["prompt"])
        self.assertNotIn("Check the marker.", reject.updates[0]["prompt"])
        self.assertIsNone(actions.updates[1]["system"])
        self.assertIn("Needs more evidence.", actions.updates[1]["prompt"])
        self.assertNotIn("Needs more evidence.", approve.updates[0]["prompt"])
        for engine in (actions, reject, approve):
            self.assertTrue(engine.updates[0]["images"][0])
            await asyncio.wait_for(engine.closed.wait(), 1)

    async def test_lock_drains_response_and_appends_fresh_images_to_the_same_request(self):
        engine = FakeEngine([])
        self.script = iter([engine])
        release = asyncio.Event()

        def output(text, reason=None):
            part = SimpleNamespace(text=text, token_ids=[7, 1], finish_reason=reason)
            return SimpleNamespace(outputs=[part], finished=False)

        async def generate():
            await engine.pending.get()
            yield output("move 1 20 30\ntype partial")
            await release.wait()
            yield output(" line\npress enter\n", "stop")
            await engine.pending.get()
            yield output("stop Please confirm the result", "stop")

        engine.generate = generate
        screen = Screen()
        screen.dry_run = False
        screen.push(1, jpeg())
        paused, unlock = asyncio.Event(), asyncio.Event()
        actions = []

        async def dispatch(command, frame):
            actions.append(command.line)
            screen.suspend()

        async def resume():
            paused.set()
            await unlock.wait()
            screen.unlock()
            await Screen.resume(screen)
            screen.push(2, jpeg())  # Even identical pixels must travel after unlock.

        screen.dispatch, screen.resume = dispatch, resume
        agent = Agent(screen, self.model, self.memory, log=lambda _: None)
        job = asyncio.create_task(agent.run())
        try:
            await asyncio.wait_for(paused.wait(), 1)
            self.assertEqual(len(engine.updates), 1)
            unlock.set()
            await asyncio.sleep(.02)
            self.assertEqual(len(engine.updates), 1)  # Cannot append until EOS.
            release.set()
            result = await asyncio.wait_for(job, 2)
        finally:
            job.cancel()
            await asyncio.gather(job, return_exceptions=True)
        self.assertEqual(result.message, "Please confirm the result")
        self.assertEqual(actions, ["move 1 20 30"])
        self.assertEqual(self.connections, [engine])
        first, resumed = engine.updates
        self.assertIsNone(resumed["system"])
        self.assertEqual(resumed["images"], first["images"])
        self.assertIn("move 1 20 30", resumed["prefix"])
        self.assertIn("interrupted: Desktop locked", resumed["prefix"])
        self.assertNotIn("partial", self.memory.context())
        self.assertNotIn("press enter", self.memory.context())
        self.assertNotIn("cursor ", resumed["prompt"])  # No measurement after unlock.
        self.assertEqual([item["turn"] for item in agent.metrics], [1, 2])
        self.assertEqual(agent.metrics[-1]["context_before"], 23)

    async def test_closing_dispatch_with_a_full_output_queue_can_still_resume(self):
        engine = FakeEngine([])
        engine.limit = 1000
        self.script = iter([engine])

        async def generate():
            await engine.pending.get()
            for index in range(100):
                chunk = SimpleNamespace(text="press a\n", token_ids=[7],
                                        finish_reason="stop" if index == 99 else None)
                yield SimpleNamespace(outputs=[chunk], finished=False)
            await engine.pending.get()
            yield SimpleNamespace(outputs=[SimpleNamespace(text="press b", token_ids=[5, 1], finish_reason="stop")],
                                  finished=False)

        engine.generate = generate
        async with aclosing(self.session.stream("rules", "first", [jpeg()], [1])) as stream:
            self.assertEqual(await anext(stream), "press a\n")
            async with asyncio.timeout(1):
                while self.session.window.diagnostics["event_types"].get("delta", 0) < 66:
                    await asyncio.sleep(.001)
        self.assertTrue(await asyncio.wait_for(self.session.resume(), 1))
        self.assertEqual(await self.ask([jpeg()], [1]), "press b")
        self.assertEqual(self.connections, [engine])
        self.assertEqual(self.session.window.diagnostics["context_before"], 119)

    async def test_resume_rebuilds_from_memory_only_when_socket_was_lost(self):
        old, new = FakeEngine(["press a"]), FakeEngine(["press b"])
        self.script = iter([old, new])
        await self.ask([jpeg()], [1])
        self.memory.record("sent", "press a")
        self.memory.record("interrupted", "Desktop locked")
        await self.sockets[0].close()
        self.assertFalse(await self.session.resume())
        self.assertEqual(await self.ask([jpeg()], [1]), "press b")
        self.assertEqual(self.connections, [old, new])
        update, = new.updates
        self.assertEqual(update["system"], "rules")
        self.assertIn("Goal: Inspect the mark", update["prefix"])
        self.assertIn("press a", update["prefix"])
        self.assertTrue(update["images"][0])
        self.assertEqual(self.session.window.diagnostics["context_before"], 0)

    async def test_reader_collects_usage_before_consumer_finishes_dispatch(self):
        engine = FakeEngine(["press left\npress right"])
        self.script = iter([engine])
        async with aclosing(self.session.stream("rules", "observe", [jpeg()], [1])) as stream:
            first = await anext(stream)
            async with asyncio.timeout(1):
                while not self.session.window.usage:
                    await asyncio.sleep(.001)
            self.assertEqual(len(engine.updates), 1)
            self.assertEqual(first + "".join([part async for part in stream]), "press left\npress right")

    async def test_identical_pixels_on_a_new_target_and_recalled_images_are_resent(self):
        engine = FakeEngine(["press tab"] * 3)
        self.script = iter([engine])
        for target in (21, 21, 22):
            await self.ask([jpeg(), jpeg(), jpeg()], [(None, 1), (target, 2)])
        self.assertEqual(engine.updates[1]["images"][:2], [None, None])
        self.assertTrue(engine.updates[1]["images"][2])
        self.assertTrue(engine.updates[2]["images"][1])

    async def test_rollover_does_not_block_input_and_keeps_intervening_receipts(self):
        self.model.watermark = .20
        old, new = FakeEngine(["press a", "press b"]), FakeEngine(["press c"])
        summary = FakeEngine(["Progress checkpoint"])
        self.script = iter([old, summary, new])
        started, release = asyncio.Event(), asyncio.Event()
        render = summary.render

        async def pause(message, first):
            started.set()
            await release.wait()
            return await render(message, first)

        summary.render = pause
        self.memory.note("earlier")
        await self.ask([jpeg()], [1])
        summaries = []
        self.assertFalse(await self.session.boundary(summaries))
        await asyncio.wait_for(started.wait(), 1)
        self.memory.record("sent", "type later")
        self.assertEqual(await self.ask([jpeg()], [1]), "press b")
        self.assertEqual(self.memory.window_index, 0)
        release.set()
        await asyncio.wait_for(asyncio.shield(self.session.rollover), 1)
        self.assertEqual(self.memory.window_index, 0)
        request, = summary.updates
        self.assertEqual(request["images"], [])
        self.assertEqual(request["system"], "summary")
        self.assertIn("earlier", request["prompt"])
        self.assertNotIn("later", request["prompt"])
        self.assertEqual(summaries[0]["context_before"], 0)
        self.assertEqual(self.session.window.diagnostics["context_before"], 23)
        self.assertTrue(await self.session.boundary(summaries))
        self.assertEqual(self.memory.window_index, 1)
        await self.ask([jpeg()], [1])
        self.assertIn("Progress checkpoint", new.updates[0]["prefix"])
        self.assertIn("later", new.updates[0]["prefix"])
        self.assertTrue(new.updates[0]["images"][0])
        self.assertTrue(new.updates[0]["system"])
        self.assertEqual(len(summaries), 1)

    async def test_new_goal_during_and_after_compaction(self):
        self.model.watermark = .2
        old, new = FakeEngine(["press a", "press b"]), FakeEngine(["press c"])
        self.script = iter([old, new])
        self.memory.note("first note")
        await self.ask([jpeg()], [1])
        pending = asyncio.Event()

        async def summarize(system, prompt, *, metrics):
            if "Goal: Inspect the mark" in prompt:
                pending.set()
                await asyncio.Future()
            return "Progress through the second goal"

        with patch.object(self.model, "complete", summarize):
            self.assertFalse(await self.session.boundary([]))
            await asyncio.wait_for(pending.wait(), 1)
            stale = self.session.rollover
            await self.session.instruct("Read the label")
            self.assertTrue(stale.cancelled())
            await self.ask([jpeg()], [1])
            self.assertIsNone(old.updates[1]["system"])
            self.assertIn("Goal: Read the label", old.updates[1]["prefix"])
            self.assertTrue(await self.session.boundary([], full=True))
        await self.session.instruct("Compare the results")
        await self.ask([jpeg()], [1])
        self.assertEqual(self.memory.window_index, 1)
        update, = new.updates
        self.assertEqual(update["system"], "rules")
        self.assertEqual(update["prefix"].count("Goal: Compare the results"), 1)
        self.assertIn("Progress through the second goal", update["prefix"])
        self.assertIn("previous request: Read the label", update["prefix"])

    async def test_single_slot_review_releases_the_window_and_keeps_history(self):
        old, new = FakeEngine(["done Ready"]), FakeEngine(["press c"])
        old.slots = new.slots = 1
        self.script = iter([old, new])
        await self.ask([jpeg()], [1])

        async def verify(*args, **kwargs):
            await asyncio.wait_for(old.closed.wait(), 1)
            return "Confirmed.\nOK"

        with patch.object(self.model, "complete", verify):
            await self.session.complete(REVIEW, "Check", metrics=[])
        self.memory.record("reported", "Ready")
        await self.session.instruct("Continue")
        await self.ask([jpeg()], [1])
        update, = new.updates
        self.assertEqual(update["system"], "rules")
        self.assertIn("Goal: Continue", update["prefix"])
        self.assertIn("reported: Ready", update["prefix"])

    async def test_single_slot_releases_waiting_request_before_summary(self):
        self.model.watermark = .2
        engine = FakeEngine(["press tab"])
        engine.slots = 1
        self.script = iter([engine])
        self.memory.note("progress")
        await self.ask([jpeg()], [1])

        async def summary(*args, **kwargs):
            await asyncio.wait_for(engine.closed.wait(), 1)
            return "progress"

        with patch.object(self.model, "complete", summary):
            self.assertTrue(await self.session.boundary([]))
        self.assertEqual(self.memory.window_index, 1)

    async def test_capacity_rejection_never_generates_or_replays_an_action(self):
        engine = FakeEngine(["hold space 5000"])
        engine.limit = 50
        self.model.watermark = .99
        fresh = FakeEngine(["done ok"])
        self.script = iter([engine, fresh])
        screen = Screen()
        screen.push(1, jpeg())
        screen.dry_run = False

        async def review(system, prompt, *args, **kwargs):
            if system != REVIEW:
                self.assertIn("hold space 5000", prompt)
                return "Queued a spacebar hold."
            return "Confirmed.\nOK"

        screen.dispatch = AsyncMock(return_value=None)
        with patch.object(self.model, "complete", review):
            agent = Agent(screen, self.model, self.memory, log=lambda _: None)
            self.assertEqual(await agent.run(), "ok")
        screen.dispatch.assert_awaited_once()
        self.assertIn("Queued a spacebar hold.", fresh.updates[0]["prefix"])
        self.assertEqual(fresh.updates[0]["prompt"], "Displays 1=320x200\nCommands only.")
        self.assertEqual(self.memory.history(10).count("hold space 5000"), 1)
        self.assertEqual([m["status"] for m in agent.metrics], ["ok", "rotate", "ok"])
        self.assertTrue(engine.pending.empty())
        self.assertEqual(self.memory.window_index, 1)
        self.assertTrue(fresh.updates[0]["images"][0])

    async def test_oversize_first_observation_fails_without_loop(self):
        engine = FakeEngine([])
        engine.limit = 20
        self.script = iter([engine])
        with self.assertRaisesRegex(GatewayError, "Initial observation"):
            await self.ask([jpeg()], [1])
        self.assertTrue(engine.pending.empty())

    async def test_model_deadlines_identify_the_phase_without_resending(self):
        with (patch("agent.persistent.connect", side_effect=TimeoutError) as connect,
              self.assertRaisesRegex(GatewayError, "Model gateway connection timed out")):
            await self.ask([], [])
        connect.assert_called_once()

        engine = FakeEngine([])
        engine.render = lambda *args, **kwargs: asyncio.Event().wait()
        self.script = iter([engine])
        await self.session.window._open()
        self.model.timeout = .05
        with self.assertRaisesRegex(GatewayError, "Model response timed out"):
            await self.ask([], [])
        self.assertEqual(self.connections, [engine])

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
        engine = FakeEngine(["press tab"])
        self.script = iter([engine])
        cancelled = asyncio.Event()

        async def slow(*args, **kwargs):
            try:
                await asyncio.Event().wait()
                return "missed correction"
            finally:
                cancelled.set()

        self.memory.note("old")
        await self.ask([jpeg()], [1])
        with patch.object(self.model, "complete", slow):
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

        self.memory.note("first")
        checkpoint = await self.memory.prepare_rollover(changed_goal)
        self.assertFalse(self.memory.publish(*checkpoint))
        self.assertNotIn("out of date", self.memory.context())


class BoundaryTests(unittest.IsolatedAsyncioTestCase):
    async def test_gateway_idle_timeout_releases_the_request(self):
        engine = FakeEngine(["press a"])
        incoming = asyncio.Queue()
        incoming.put_nowait({})
        events = []

        async def send(event):
            events.append(event["type"])

        with patch.dict("os.environ", SKYDIVE_GATEWAY_IDLE_SECONDS="1"):
            await asyncio.wait_for(serve_session(engine, incoming, send), 3)
        self.assertEqual(events, ["ready", "delta", "delta", "end"])
        self.assertTrue(engine.closed.is_set())

    def test_only_loopback_gateway_connections_are_supported(self):
        for url in ("http://localhost:8000/v1", "http://localhost:8000/v1/responses",
                    "ws://localhost:8000/v1/skydive/"):
            self.assertEqual(SessionModel(url, "test").url.geturl(), "ws://localhost:8000/v1/skydive")
        self.assertEqual(SessionModel("https://[::1]/v1", "test").url.geturl(), "wss://[::1]/v1/skydive")
        for url in ("http://192.0.2.1/v1", "https://provider.invalid/v1", "http://user@localhost/v1",
                    "ws://localhost/v1?token=secret", "ws://localhost/v1#auth", "file:///v1", "http://localhost:0/v1"):
            with self.subTest(url=url), self.assertRaises(ValueError):
                SessionModel(url, "test")
        for key in ("a b", "a\nb", "x" * 4097):
            with self.assertRaises(ValueError):
                SessionModel("http://localhost/v1", "test", key)
        for value in (0, 1, float("nan")):
            with self.assertRaises(ValueError):
                SessionModel("http://localhost/v1", "test", watermark=value)

    async def test_replace_bos_without_moving_visual_placeholders(self):
        original = {"prompt_token_ids": [0, 8, 5, 7], "mm_placeholders": {"image": [2]}}
        engine = Engine.__new__(Engine)
        engine.models = SimpleNamespace(is_base_model=lambda name: name == "test")
        engine.tokenizer = SimpleNamespace(bos_token_id=0, eos_token_id=1, convert_tokens_to_ids=lambda s: 8)
        engine.request = dict

        async def render(request, previous):
            parts = request["input"][0]["content"]
            self.assertIn("Image 1 unchanged", parts[0]["text"])
            self.assertEqual([part["type"] for part in parts].count("input_image"), 4)
            self.assertIn("Image 5:", parts[-3]["text"])
            return SimpleNamespace(engine_input=original)

        engine.renderer = SimpleNamespace(_render_resolved_response_inputs=render)
        # Three displays (one unchanged), a detail and a historical image.
        request = dict(model="test", prefix="", prompt="now", images=[None, "JPEG", "JPEG", "JPEG", "JPEG"])
        prompt = await engine.render(request, False)
        self.assertEqual(prompt["prompt_token_ids"], [1, 8, 5, 7])
        self.assertEqual(prompt["mm_placeholders"], original["mm_placeholders"])
        self.assertEqual(original["prompt_token_ids"][0], 0)
