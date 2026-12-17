"""Continuous instruction handling using synthetic desktops and local streams."""
import asyncio
import base64
from contextlib import closing
import json
import os
from pathlib import Path
import pty
import tempfile
import unittest
from unittest.mock import AsyncMock, Mock, patch

from websockets.asyncio.server import serve

from agent import __main__ as cli
from agent.loop import PLAN, REVIEW
from agent.memory import Memory
from agent.vision import Screen
from tests.test_loop import Model, jpeg


class VirtualDesktop(Screen):
    dry_run = False

    def __init__(self):
        super().__init__()
        self.actions = []
        self.reports = []
        self.closed = asyncio.Event()
        self.waiting_for_resume = asyncio.Event()

    async def __aenter__(self):
        self.push(1, jpeg())
        return self

    async def __aexit__(self, *exc):
        self.closed.set()

    async def dispatch(self, cmd, frame):
        self.actions.append(cmd.line)
        self.push(frame.seq + 1, jpeg("black"))

    async def report(self, message, *, paused):
        self.reports.append((message, paused))

    async def pause(self, reason):
        self.suspend(reason)

    async def resume(self):
        self.waiting_for_resume.set()
        await super().resume()
        self.waiting_for_resume.clear()
        self.current = None
        self.push(1, jpeg("blue"))


class SessionTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.state = Path(tmp.name)
        self.model = Model()
        self.model.stream = self.stream
        self.reader = asyncio.StreamReader()
        self.desktops = []
        self.pending = asyncio.Queue()
        self.logs = asyncio.Queue()
        self.enterContext(patch.dict(os.environ, SKYDIVE_API_KEY_ENV="", SKYDIVE_TIMEOUT=""))
        self.args = cli.options(["--base-url", "http://127.0.0.1:1/v1", "--model", "test",
                                 "--execute", "--task-id", "job"])
        self.enterContext(patch.object(cli, "Desktop", self.desktop))

    def desktop(self, execute):
        self.assertTrue(execute)
        self.desktops.append(VirtualDesktop())
        return self.desktops[-1]

    async def stream(self, system, prompt, images=(), **kwargs):
        if system in (PLAN, REVIEW):
            yield "The result is visible.\nOK" if system == REVIEW else "Inspect the window."
            return
        self.assertEqual(len(images), 1)
        self.latest_image = images[0]
        tokens = asyncio.Queue()
        closed = asyncio.Event()
        self.pending.put_nowait((kwargs["prefix"] + prompt, tokens, closed))
        try:
            while (delta := await tokens.get()) is not None:
                yield delta
        finally:
            closed.set()

    def enter(self, line):
        self.reader.feed_data((line + "\n").encode())

    def test_instruction_limits_and_overrides(self):
        self.assertEqual(self.args.turns, 10_000)
        self.assertIsNone(self.args.timeout)
        self.assertFalse(self.args.plan)
        base = ["--base-url", "http://localhost:8000/v1", "--model", "test"]
        with patch.dict(os.environ, SKYDIVE_TIMEOUT="900"):
            self.assertEqual(cli.options(base).timeout, 900)
            args = cli.options([*base, "--turns", "7", "--timeout", "5.5", "--plan"])
        self.assertEqual(args.timeout, 5.5)
        self.assertTrue(args.plan)
        self.assertEqual(args.turns, 7)

    async def request(self):
        return await asyncio.wait_for(self.pending.get(), 3)

    async def start(self):
        self.task = asyncio.create_task(cli.session(
            self.args, self.model, self.state, self.reader, self.logs.put_nowait))

        async def cleanup():
            self.task.cancel()
            await asyncio.gather(self.task, return_exceptions=True)

        self.addAsyncCleanup(cleanup)
        await asyncio.sleep(0)

    async def lock_desktop(self):
        screen = self.desktops[-1]
        screen.suspend()
        await asyncio.wait_for(screen.waiting_for_resume.wait(), 2)
        return screen

    async def test_explicit_deadline_cancels_the_stream_without_replaying_input(self):
        self.args.task = "Fill a field"
        self.args.timeout = .3
        await self.start()
        _, tokens, closed = await self.request()
        tokens.put_nowait("type draft\npress ent")
        screen = self.desktops[0]
        await asyncio.wait_for(screen.waiting_for_resume.wait(), 2)
        self.assertFalse(screen.closed.is_set())
        self.assertTrue(closed.is_set())
        self.assertEqual(screen.actions, ["type draft"])
        self.enter("Check what was entered")
        prompt, tokens, _ = await self.request()
        self.assertIn("Goal: Check what was entered", prompt)
        self.assertIn("type draft", prompt)
        tokens.put_nowait("done Checked")
        tokens.put_nowait(None)
        await asyncio.wait_for(screen.waiting_for_resume.wait(), 2)
        self.assertEqual(screen.actions, ["type draft"])
        self.enter("/quit")
        await asyncio.wait_for(self.task, 2)
        logs = []
        while not self.logs.empty():
            logs.append(self.logs.get_nowait())
        self.assertIn("Stopped · Instruction time limit reached (0.3 active seconds)", logs)
        self.assertIn("Finished · Checked", logs)
        self.assertEqual(len(self.desktops), 1)

    async def test_lock_suspends_deadline_and_resumes_from_fresh_pixels_and_receipts(self):
        self.args.task = "Check the result"
        self.args.timeout = .3
        self.args.turns = 3
        await self.start()
        _, tokens, _ = await self.request()
        tokens.put_nowait("click 1 20 30\nhold space 500\n")
        tokens.put_nowait(None)
        _, partial, closed = await self.request()
        self.model.used = 10
        partial.put_nowait("type unfinished")
        await asyncio.sleep(0)
        screen = await self.lock_desktop()
        self.assertTrue(closed.is_set())
        self.assertEqual(self.model.used, 10)
        partial.put_nowait("\n")
        await asyncio.sleep(self.args.timeout + .05)
        self.assertFalse(screen.closed.is_set())
        self.assertTrue(self.pending.empty())
        screen.unlock()
        prompt, tokens, _ = await self.request()
        self.assertEqual(self.desktops, [screen])
        self.assertEqual(self.latest_image, jpeg("blue"))
        self.assertNotIn("Goal: Check the result", prompt)
        self.assertIn("interrupted: Desktop locked", prompt)
        self.assertNotIn("Turn ", prompt)
        self.assertNotIn("click 1 20 30", prompt)  # Already in the preceding completed turn.
        self.assertNotIn("cursor ", prompt)
        self.assertNotIn("unfinished", prompt)
        tokens.put_nowait("done Verified")
        tokens.put_nowait(None)
        await asyncio.wait_for(screen.waiting_for_resume.wait(), 2)
        self.assertFalse(screen.closed.is_set())
        self.assertEqual(screen.actions, ["click 1 20 30", "hold space 500"])
        self.enter("/quit")
        await asyncio.wait_for(self.task, 2)
        metrics = (self.state / "metrics.jsonl").read_text().splitlines()
        self.assertEqual([json.loads(line)["turn"] for line in metrics], [1, 2, 3])
        self.assertEqual(json.loads(metrics[1])["status"], "interrupted")
        with closing(Memory(self.state / "tasks.sqlite", "job", self.args.task)) as memory:
            self.assertIn("reported: Verified", memory.history(10))

    async def test_lock_mid_batch_counts_the_dispatched_turn(self):
        self.args.task = "Fill the field"
        self.args.turns = 2
        await self.start()
        _, tokens, _ = await self.request()
        self.desktops[0].updated.clear()
        tokens.put_nowait("type draft\npress ent")
        await asyncio.wait_for(self.desktops[0].updated.wait(), 2)
        screen = await self.lock_desktop()
        screen.unlock()
        prompt, tokens, _ = await self.request()
        self.assertNotIn("Turn ", prompt)
        self.assertIn("type draft", prompt)
        self.assertEqual(screen.actions, ["type draft"])
        tokens.put_nowait(None)
        await asyncio.wait_for(screen.waiting_for_resume.wait(), 2)
        self.assertFalse(screen.closed.is_set())
        self.enter("/quit")
        await asyncio.wait_for(self.task, 2)
        metrics = (self.state / "metrics.jsonl").read_text().splitlines()
        self.assertEqual([json.loads(line)["turn"] for line in metrics], [1, 2])

    async def test_new_instruction_while_locked_still_waits_for_unlock_and_manual_resume(self):
        self.args.task = "Check a window"
        await self.start()
        await self.request()
        screen = await self.lock_desktop()
        self.enter("Check another window")
        self.enter("/stop")
        await asyncio.wait_for(screen.manual_pause.wait(), 2)
        screen.unlock()
        await asyncio.sleep(0)
        self.assertTrue(screen.paused.is_set())
        self.assertTrue(self.pending.empty())
        self.enter("/resume")
        prompt, _, _ = await self.request()
        self.assertIn("Goal: Check another window", prompt)
        self.assertEqual(self.desktops, [screen])
        self.enter("/quit")
        await asyncio.wait_for(self.task, 2)
        self.assertTrue(screen.closed.is_set())
        self.assertFalse(screen.actions)

    async def test_steer_mid_generation_then_follow_up_after_completion(self):
        await self.start()
        self.assertFalse(self.desktops)
        self.enter("Open Safari")
        first, tokens, closed = await self.request()
        self.assertIn("Goal: Open Safari", first)
        tokens.put_nowait("note remember this\nopen Safari")
        await asyncio.sleep(0)
        self.enter("改用 TextEdit。")
        second, tokens, _ = await self.request()
        self.assertTrue(closed.is_set())
        screen = self.desktops[0]
        self.assertFalse(screen.closed.is_set())
        self.assertEqual(screen.actions, [])
        self.assertTrue(second.startswith("Goal: 改用 TextEdit。"))
        self.assertIn("previous request: Open Safari", second)
        self.assertIn("remember this", second)
        tokens.put_nowait("open TextEdit\npress enter\n")
        tokens.put_nowait(None)
        third, tokens, _ = await self.request()
        self.assertIn("open TextEdit", third)
        self.assertEqual(screen.actions, ["open TextEdit", "press enter"])
        tokens.put_nowait("done TextEdit ready")
        tokens.put_nowait(None)
        await asyncio.wait_for(screen.waiting_for_resume.wait(), 2)
        self.assertFalse(screen.closed.is_set())
        self.enter("Now switch back")
        fourth, _, _ = await self.request()
        self.assertIn("reported: TextEdit ready", fourth)
        self.enter("/quit")
        await asyncio.wait_for(self.task, 2)
        self.assertEqual(self.desktops, [screen])
        self.assertTrue(screen.closed.is_set())
        with closing(Memory(self.state / "tasks.sqlite", "job", "Now switch back")) as m:
            self.assertIn("previous request: 改用 TextEdit。", m.history(10))
        metrics = (self.state / "metrics.jsonl").read_text().splitlines()
        self.assertEqual([json.loads(line)["turn"] for line in metrics], [1, 2, 3, 4])
        self.assertEqual({json.loads(line)["reasoning_effort"] for line in metrics}, {"none"})

    async def test_terminal_paste_is_one_instruction_after_return(self):
        await self.start()
        self.reader.feed_data(b"Start: \x1b[200~first\r\n\n/stop\n")
        self.reader.feed_data("第二行\n\x1b[201~".encode())
        await asyncio.sleep(0)
        self.assertFalse(self.desktops)
        self.reader.feed_data(b"\n")
        prompt, tokens, _ = await self.request()
        self.assertIn("Goal: Start: first\n\n/stop\n第二行\n", prompt)
        tokens.put_nowait("press tab")
        tokens.put_nowait(None)
        await self.request()
        self.assertEqual(len(self.desktops), 1)
        self.assertEqual(self.desktops[0].actions, ["press tab"])
        self.enter("/quit")
        await asyncio.wait_for(self.task, 2)

    async def test_paste_with_only_a_trailing_newline_waits_for_return(self):
        self.reader.feed_data(b"\x1b[200~Read the title\n\x1b[201~")
        read = asyncio.create_task(cli.read_line(self.reader))
        await asyncio.sleep(0)
        self.assertFalse(read.done())
        self.reader.feed_data(b"\n/stop\n")
        self.assertEqual(await asyncio.wait_for(read, 1), "Read the title")
        self.assertEqual(await cli.read_line(self.reader), "/stop")

    async def test_assistance_pauses_until_resume_then_reports_verified_success(self):
        self.args.task = "Check the document"
        await self.start()
        _, tokens, _ = await self.request()
        tokens.put_nowait("stop The document is locked. Please unlock it.")
        tokens.put_nowait(None)
        screen = self.desktops[0]
        await asyncio.wait_for(screen.waiting_for_resume.wait(), 2)
        self.assertFalse(screen.closed.is_set())
        self.assertEqual(screen.pause_reason, "The document is locked. Please unlock it.")
        self.assertTrue(self.pending.empty())
        self.enter("/resume")
        prompt, tokens, _ = await self.request()
        self.assertIn("Goal: Check the document", prompt)
        self.assertIn("blocked: The document is locked.", prompt)
        tokens.put_nowait("done The title is Résumé.")
        tokens.put_nowait(None)
        await asyncio.wait_for(screen.waiting_for_resume.wait(), 2)
        self.assertFalse(screen.closed.is_set())
        self.assertEqual(self.desktops, [screen])
        self.assertFalse(screen.reports)
        self.enter("/quit")
        await asyncio.wait_for(self.task, 2)
        logs = []
        while not self.logs.empty():
            logs.append(self.logs.get_nowait())
        self.assertIn("Paused · The document is locked. Please unlock it.", logs)
        self.assertIn("Finished · The title is Résumé.", logs)
        self.assertFalse(any(line.startswith("Stopped") for line in logs))
        raw = (self.state / "metrics.jsonl").read_text()
        self.assertNotIn("document is locked", raw)
        self.assertEqual([json.loads(line)["status"] for line in raw.splitlines()], ["paused", "ok"])
        self.assertEqual([json.loads(line)["turn"] for line in raw.splitlines()], [1, 2])
        self.assertEqual({json.loads(line)["session"] for line in raw.splitlines()}, {self.model.trace.session})

    async def test_noninteractive_assistance_returns_a_distinct_exit_status(self):
        self.args.task = "Check the document"
        result = await cli.session(self.args, Model(["stop Please unlock the document."]),
                                   self.state, log=self.logs.put_nowait)
        self.assertEqual(result, 2)
        self.assertEqual(self.desktops[0].reports, [("Please unlock the document.", True)])

    async def test_native_escape_and_stop_require_explicit_new_input(self):
        self.args.task = "Review the window"
        await self.start()
        _, _, closed = await self.request()
        screen = self.desktops[-1]
        screen.suspend("Physical input detected.")
        await asyncio.wait_for(screen.waiting_for_resume.wait(), 2)
        self.assertTrue(closed.is_set())
        self.assertEqual(len(self.desktops), 1)
        self.enter("/resume")
        prompt, _, _ = await self.request()
        self.assertIn("Goal: Review the window", prompt)
        self.enter("/stop")
        await asyncio.wait_for(screen.waiting_for_resume.wait(), 2)
        self.assertFalse(screen.closed.is_set())
        self.enter("/resume")
        _, _, closed = await self.request()
        self.assertEqual(self.desktops, [screen])
        self.reader.feed_eof()
        await asyncio.wait_for(self.task, 2)
        self.assertTrue(closed.is_set())

    async def test_manual_pauses_keep_one_gateway_and_one_continuous_trace(self):
        self.args.task = "Check the result"
        requests, finish_first = asyncio.Queue(), asyncio.Event()
        connections = []

        async def handler(ws):
            connections.append(ws)
            await ws.send(json.dumps(dict(type="ready", version=1, limit=10000, slots=2)))
            for index, text in enumerate(("plete\npress enter", "stop Waiting for confirmation", "press b")):
                requests.put_nowait(json.loads(await ws.recv()))
                if index == 0:
                    await ws.send(json.dumps(dict(type="delta", text="press a\ntype incom")))
                    await finish_first.wait()
                await ws.send(json.dumps(dict(type="delta", text=text)))
                await ws.send(json.dumps(dict(type="end", input_tokens=10, output_tokens=3,
                                              context_tokens=13 * (index + 1), render_ms=0)))
            requests.put_nowait(json.loads(await ws.recv()))
            await ws.wait_closed()

        server = await self.enterAsyncContext(serve(handler, "127.0.0.1", 0))
        self.model = cli.SessionModel(f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}/v1", "test")
        await self.start()
        async with asyncio.timeout(3):
            first = await requests.get()
            screen = self.desktops[0]
            while not screen.actions:
                await asyncio.sleep(.001)
            screen.suspend("Physical input detected.")
            await screen.waiting_for_resume.wait()
            paused = json.loads((self.state / "metrics.jsonl").read_text())
            self.assertEqual((paused["turn"], paused["status"]), (1, "interrupted"))
            screen.suspend()
            screen.unlock()
            self.assertTrue(screen.manual_pause.is_set())
            self.enter("/resume")
            while screen.paused.is_set():
                await asyncio.sleep(.001)
            self.assertTrue(requests.empty())
            finish_first.set()
            resumed = await requests.get()
            await screen.waiting_for_resume.wait()
            self.assertEqual(screen.actions, ["press a"])
            self.enter("/resume")
            again = await requests.get()
            await requests.get()
            self.enter("/quit")
            await self.task
        self.assertEqual(self.desktops, [screen])
        self.assertEqual(len(connections), 1)
        self.assertEqual(screen.actions, ["press a", "press b"])
        self.assertIn("Goal: Check the result", first["prefix"])
        for update in resumed, again:
            self.assertIsNone(update["system"])
            self.assertEqual(base64.b64decode(update["images"][0]), jpeg("blue"))
            self.assertIn("interrupted:", update["prefix"])
        logs = [json.loads(line) for line in (self.state / "metrics.jsonl").read_text().splitlines()]
        self.assertEqual([row["turn"] for row in logs], [1, 2, 3, 4])
        self.assertEqual([row["status"] for row in logs], ["interrupted", "paused", "ok", "interrupted"])
        self.assertEqual({row["session"] for row in logs}, {self.model.trace.session})
        paths = [self.state / row["trace"] for row in logs]
        self.assertEqual([json.loads(p.read_text())["previous"] for p in paths],
                         [None, paths[0].name, paths[1].name, paths[2].name])

    async def test_steering_and_follow_up_keep_one_action_stream_across_review(self):
        self.args.task = "Check the title"
        self.args.task_id = None
        self.args.turns = 1
        actions, reviews = [], []
        release = asyncio.Event()
        first_input = asyncio.Event()

        async def handler(ws):
            await ws.send(json.dumps(dict(type="ready", version=1, limit=10000, slots=2)))
            async for packet in ws:
                request = json.loads(packet)
                if request["system"] == REVIEW:
                    reviews.append((ws, request))
                    text = "The evidence is visible.\nOK"
                else:
                    actions.append((ws, request))
                    if len(actions) == 1:
                        await ws.send(json.dumps(dict(type="delta", text="press a\npress ")))
                        first_input.set()
                        await release.wait()
                        text = "b"
                    else:
                        text = "done Verified"
                await ws.send(json.dumps(dict(type="delta", text=text)))
                await ws.send(json.dumps(dict(type="end", input_tokens=10, output_tokens=3,
                                              context_tokens=13 * len(actions), render_ms=0)))

        server = await self.enterAsyncContext(serve(handler, "127.0.0.1", 0))
        self.model = cli.SessionModel(f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}/v1", "test")
        await self.start()
        async with asyncio.timeout(4):
            await first_input.wait()
            screen = self.desktops[0]
            while not screen.actions:
                await asyncio.sleep(.001)
            self.enter("Check the date instead")
            while not (self.state / "metrics.jsonl").exists():
                await asyncio.sleep(.001)
            release.set()
            for index in range(2):
                while (await self.logs.get()) != "Finished · Verified":
                    pass
                self.assertFalse(screen.closed.is_set())
                if index == 0:
                    self.enter("/resume")  # Finished work cannot resume without a prompt.
                    self.enter("Check the date instead")  # Repeating the same goal still sends it.
            self.enter("/quit")
            await self.task

        self.assertEqual(self.desktops, [screen])
        self.assertEqual(screen.actions, ["press a"])
        self.assertEqual(len(actions), 3)
        self.assertEqual(len({ws for ws, _ in actions}), 1)
        self.assertEqual(len({ws for ws, _ in reviews}), 2)
        for _, request in actions[1:]:
            self.assertIsNone(request["system"])
            self.assertEqual(request["prefix"].count("Goal: Check the date instead"), 1)
            self.assertEqual(base64.b64decode(request["images"][0]), jpeg("blue"))
        self.assertIn("interrupted:", actions[1][1]["prefix"])
        self.assertNotIn("interrupted:", actions[2][1]["prefix"])
        for _, request in reviews:
            self.assertIn("Goal: Check the date instead", request["prefix"])
        metrics = [json.loads(row) for row in (self.state / "metrics.jsonl").read_text().splitlines()]
        self.assertEqual([row["turn"] for row in metrics], [1, 2, 3])
        folder, = (self.state / "runs").iterdir()
        self.assertEqual({row["session"] for row in metrics}, {folder.name})
        self.assertEqual({row["task"] for row in metrics}, {folder.name})
        files = sorted(folder.glob("*.json"))
        records = [json.loads(file.read_text()) for file in files]
        self.assertEqual([row["kind"] for row in records], ["action", "action", "review", "action", "review"])
        self.assertEqual([row["previous"] for row in records], [None, files[0].name, None, files[1].name, None])

    async def test_failed_turn_diagnostics_are_persisted_without_response_content(self):
        self.enterContext(patch.object(cli, "ROOT", self.state))
        self.enterContext(patch.object(cli.sys.stdin, "isatty", return_value=False))
        self.enterContext(patch.dict(os.environ, SKYDIVE_API_KEY="test-key"))
        self.args.task = "private goal"

        async def handler(ws):
            self.assertEqual(ws.request.path, "/v1/skydive")
            await ws.send(json.dumps(dict(type="ready", version=1, limit=10000, slots=2)))
            await ws.recv()
            self.desktops[-1].push(2, jpeg("black"))
            await ws.send(json.dumps(dict(type="end", input_tokens=50, output_tokens=1,
                                          context_tokens=50, render_ms=0)))
            await ws.recv()
            await ws.send(json.dumps(dict(type="delta", text="type private text")))
            await ws.close(code=1011, reason="private server details")

        server = await self.enterAsyncContext(serve(handler, "127.0.0.1", 0))
        self.args.base_url = f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}/v1/responses"
        with self.assertRaisesRegex(RuntimeError, "Persistent inference failed"):
            await cli.main(self.args)
        self.assertEqual(self.desktops[0].actions, [])
        raw = (self.state / ".state" / "metrics.jsonl").read_text()
        self.assertNotIn("private", raw)
        self.assertNotIn("test-key", raw)
        observed, failed = map(json.loads, raw.splitlines())
        self.assertEqual((observed["frame"], observed["status"], observed["usage"]["output_tokens"]), (1, "ok", 1))
        self.assertEqual(observed["event_types"], {"end": 1})
        self.assertEqual(observed["actions"], [])
        self.assertIsNone(observed["first_action_ms"])
        self.assertNotIn("error", observed)
        self.assertEqual((failed["frame"], failed["status"], failed["usage"]), (2, "failed", {}))
        self.assertEqual(failed["event_types"], {"delta": 1})
        run = self.state / ".state"
        first, last = (run / m["trace"] for m in (observed, failed))
        self.assertEqual(first.parent, run / "runs" / observed["session"])
        before, after = (json.loads(p.read_text()) for p in (first, last))
        self.assertIn("private goal", before["prefix"])
        self.assertEqual((before["turn"], before["output"], before["status"]), (1, "", "ok"))
        self.assertEqual((after["turn"], after["previous"]), (2, first.name))
        self.assertEqual((after["output"], after["status"]), ("type private text", "failed"))
        for event, expected in ((before, jpeg()), (after, jpeg("black"))):
            self.assertEqual((first.parent / event["images"][0]).read_bytes(), expected)
            self.assertNotIn("private server details", json.dumps(event))
            self.assertNotIn("test-key", json.dumps(event))

    async def test_missing_or_empty_key_starts_session_without_authorization(self):
        self.args.base_url = "http://localhost:8000/v1"
        self.args.task = "Read title"
        self.enterContext(patch.object(cli, "ROOT", self.state))
        self.enterContext(patch.object(cli.sys.stdin, "isatty", return_value=False))
        for env in ({}, {"SKYDIVE_API_KEY": ""}):
            with (self.subTest(env=env), patch.object(cli, "session") as session,
                  patch.dict(os.environ, env, clear=True, OPENAI_API_KEY="unrelated")):
                await cli.main(self.args)
                session.assert_awaited_once()
                model = session.await_args.args[1]
                self.assertNotIn("Authorization", model.headers)

    async def test_select_existing_key_variable_for_noninteractive_preview(self):
        self.enterContext(patch.object(cli, "ROOT", self.state))
        self.enterContext(patch.object(cli.sys.stdin, "isatty", return_value=False))
        self.enterContext(patch.dict(os.environ, SKYDIVE_API_KEY="unused",
                                     SKYDIVE_API_KEY_ENV="TOKENLINK_API_KEY", TOKENLINK_API_KEY="local-test"))
        options = ["--base-url", "http://localhost:8000/v1", "--model", "test", "--task", "Read title"]
        with patch.object(cli, "session"), patch.object(cli, "SessionModel", wraps=cli.SessionModel) as create:
            await cli.main(cli.options(options))
            self.assertEqual(create.call_args.args[2], "local-test")
        self.assertEqual(cli.options(options + ["--api-key-env", "OTHER_KEY"]).api_key_env, "OTHER_KEY")

    async def test_live_panel_is_hidden_before_execution_and_never_reads_terminal(self):
        master, slave = pty.openpty()
        self.addCleanup(os.close, master)
        terminal = self.enterContext(os.fdopen(slave))
        self.enterContext(patch.object(cli.sys, "stdin", terminal))
        self.enterContext(patch.object(cli, "ROOT", self.state))
        self.enterContext(patch.dict(os.environ, SKYDIVE_API_KEY=""))
        self.enterContext(patch.object(cli.SessionModel, "window", return_value=self.model))
        output = asyncio.StreamReader()
        panels, closed = asyncio.Queue(), asyncio.Event()
        def present(data):
            self.assertTrue(all(d.closed.is_set() or d.manual_pause.is_set() for d in self.desktops))
            panels.put_nowait(json.loads(data))

        panel = Mock(stdout=output, wait=closed.wait)
        panel.stdin.write = present
        panel.stdin.drain = AsyncMock()
        panel.stdin.close = closed.set
        launch = self.enterContext(patch("agent.controller._launch", return_value=panel))
        output.feed_data(b'"ready"\n')
        async def receive():
            return await asyncio.wait_for(panels.get(), 2)

        runner = asyncio.create_task(cli.main(self.args))
        try:
            initial = await receive()
            self.assertTrue(initial["initial"])
            self.assertFalse(initial["canResume"])
            self.assertEqual(launch.call_args.args[1], "--controller")
            os.write(master, b"Unintended keyboard input\n")
            goal = "Read the title\n/stop\nCheck the date"
            output.feed_data((json.dumps(goal) + "\n").encode())
            prompt, tokens, _ = await self.request()
            self.assertIn(f"Goal: {goal}\n", prompt)
            self.assertTrue(panels.empty())
            screen = self.desktops[-1]
            screen.suspend("Physical input detected")
            stopped = await receive()
            self.assertTrue(stopped["canResume"])
            self.assertFalse(stopped["initial"])
            self.assertIn("Physical input", stopped["message"])
            self.assertFalse(screen.closed.is_set())
            output.feed_data(b'"/resume"\n')
            prompt, tokens, _ = await self.request()
            self.assertIn(f"Goal: {goal}\n", prompt)
            self.assertNotIn("Unintended", prompt)
            self.assertEqual(self.desktops, [screen])
            self.assertEqual(self.latest_image, jpeg("blue"))
            tokens.put_nowait("done A test")
            tokens.put_nowait(None)
            result = await receive()
            self.assertIn("Finished · A test", result["message"])
            self.assertFalse(result["canResume"])
            self.assertEqual(result["session"], initial["session"])
            self.assertFalse(screen.reports)
            self.assertFalse(screen.closed.is_set())
            output.feed_data(b'"Check one more thing"\n')
            prompt, _, _ = await self.request()
            self.assertIn("Goal: Check one more thing", prompt)
            self.assertIn("reported: A test", prompt)
            self.assertEqual(self.desktops, [screen])
            screen.suspend("Physical input detected")
            self.assertTrue((await receive())["canResume"])
            output.feed_data(b'"/quit"\n')
            await asyncio.wait_for(runner, 2)
            self.assertTrue(closed.is_set())
            os.set_blocking(slave, False)
            with self.assertRaises(BlockingIOError):
                os.read(slave, 100)
        finally:
            runner.cancel()
            await asyncio.gather(runner, return_exceptions=True)
