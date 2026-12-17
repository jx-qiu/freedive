"""Continuous instruction handling using synthetic desktops and local streams."""
import asyncio
from contextlib import closing
import json
import os
from pathlib import Path
import pty
import tempfile
import unittest
from unittest.mock import patch

from agent import __main__ as cli
from agent.loop import PLAN, REVIEW
from agent.memory import Memory
from agent.vision import Screen
from tests.test_loop import jpeg


class VirtualDesktop(Screen):
    dry_run = False

    def __init__(self, number):
        super().__init__()
        self.session = str(number)
        self.actions = []
        self.closed = asyncio.Event()

    async def __aenter__(self):
        self.push(1, jpeg())
        return self

    async def __aexit__(self, *exc):
        self.closed.set()

    async def dispatch(self, cmd, frame):
        self.actions.append(cmd.line)
        asyncio.get_running_loop().call_later(.01, self.push, frame.seq + 1, jpeg("black"))


class SessionTests(unittest.IsolatedAsyncioTestCase):
    usage = {}

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.state = Path(tmp.name)
        self.reader = asyncio.StreamReader()
        self.desktops = []
        self.pending = asyncio.Queue()
        self.logs = asyncio.Queue()
        self.enterContext(patch.dict(os.environ, SKYDIVE_API_KEY_ENV=""))
        self.args = cli.options(["--base-url", "http://127.0.0.1:1/v1", "--model", "test",
                                 "--execute", "--task-id", "job"])
        self.enterContext(patch.object(cli, "Desktop", self.desktop))

    def desktop(self, execute):
        self.assertTrue(execute)
        self.desktops.append(VirtualDesktop(len(self.desktops)))
        return self.desktops[-1]

    async def stream(self, system, prompt, images=(), **kwargs):
        if system in (PLAN, REVIEW):
            yield "The result is visible.\nOK" if system == REVIEW else "Inspect the window."
            return
        self.assertEqual(len(images), 1)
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

    def test_turn_limit_and_override(self):
        self.assertEqual(self.args.turns, 1000)
        self.assertFalse(self.args.plan)
        args = cli.options(["--base-url", "https://gateway.invalid/v1", "--model", "test", "--turns", "7", "--plan"])
        self.assertTrue(args.plan)
        self.assertEqual(args.turns, 7)

    async def request(self):
        return await asyncio.wait_for(self.pending.get(), 3)

    async def start(self):
        self.task = asyncio.create_task(cli.session(
            self.args, self, self.state, self.reader, self.logs.put_nowait))

        async def cleanup():
            self.task.cancel()
            await asyncio.gather(self.task, return_exceptions=True)

        self.addAsyncCleanup(cleanup)
        await asyncio.sleep(0)

    async def test_steer_mid_generation_then_follow_up_after_completion(self):
        await self.start()
        self.assertFalse(self.desktops)
        self.enter("Open Safari")
        first, tokens, closed = await self.request()
        self.assertIn("Goal: Open Safari", first)
        tokens.put_nowait('note "remember this"\nopen "Safari"')
        await asyncio.sleep(0)
        self.enter("改用 TextEdit。")
        second, tokens, _ = await self.request()
        self.assertTrue(closed.is_set())
        self.assertTrue(self.desktops[0].closed.is_set())
        self.assertEqual(self.desktops[0].actions, [])
        self.assertTrue(second.startswith("Goal: 改用 TextEdit。"))
        self.assertIn("previous request: Open Safari", second)
        self.assertIn("remember this", second)
        tokens.put_nowait('open "TextEdit"\npress enter\n')
        tokens.put_nowait(None)
        third, tokens, _ = await self.request()
        self.assertIn('acked: open "TextEdit"', third)
        self.assertEqual(self.desktops[1].actions, ['open "TextEdit"'])
        tokens.put_nowait('done "TextEdit ready"')
        tokens.put_nowait(None)
        await asyncio.wait_for(self.desktops[1].closed.wait(), 2)
        self.enter("Now switch back")
        fourth, _, _ = await self.request()
        self.assertIn("reported: TextEdit ready", fourth)
        self.enter("/quit")
        await asyncio.wait_for(self.task, 2)
        self.assertTrue(all(d.closed.is_set() for d in self.desktops))
        with closing(Memory(self.state / "tasks.sqlite", "job", "Now switch back")) as m:
            self.assertIn("previous request: 改用 TextEdit。", m.history(10))
        metrics = (self.state / "metrics.jsonl").read_text().splitlines()
        self.assertEqual([json.loads(line)["turn"] for line in metrics], [1, 2])
        self.assertEqual({json.loads(line)["reasoning_effort"] for line in metrics}, {self.args.reasoning})

    async def test_native_escape_and_stop_require_explicit_new_input(self):
        self.args.task = "Review the window"
        await self.start()
        _, _, closed = await self.request()
        screen = self.desktops[-1]
        screen.stop("Stopped by the Mac client (escape)")
        await asyncio.wait_for(screen.closed.wait(), 2)
        self.assertTrue(closed.is_set())
        self.assertEqual(len(self.desktops), 1)
        self.enter("/resume")
        prompt, _, _ = await self.request()
        self.assertIn("Goal: Review the window", prompt)
        self.enter("/stop")
        await asyncio.wait_for(self.desktops[-1].closed.wait(), 2)
        self.enter("/resume")
        _, _, closed = await self.request()
        self.reader.feed_eof()
        await asyncio.wait_for(self.task, 2)
        self.assertTrue(closed.is_set())

    async def test_failed_turn_diagnostics_are_persisted_without_response_content(self):
        self.enterContext(patch.object(cli, "ROOT", self.state))
        self.enterContext(patch.object(cli.sys.stdin, "isatty", return_value=False))
        self.enterContext(patch.dict(os.environ, SKYDIVE_API_KEY="test-key"))
        self.args.task = "private goal"

        async def events(client, url, body, diagnostics):
            if body["instructions"] == PLAN:
                yield {"type": "response.completed", "response": {}}
                return
            screen = self.desktops[-1]
            yield {"type": "response.created"}
            if screen.current.seq == 1:
                screen.push(2, jpeg("black"))
                yield {"type": "response.completed", "response": {"usage": {"output_tokens": 0}}}
            else:
                yield {"type": "response.output_text.done", "text": 'type "private text"'}
                yield {"type": "response.incomplete", "response": {
                    "usage": {"output_tokens": 7}, "incomplete_details": {"reason": "max_output_tokens"}}}

        with patch("agent.responses._events", events), self.assertRaisesRegex(RuntimeError, "output token limit"):
            await cli.main(self.args)
        self.assertEqual(self.desktops[0].actions, [])
        raw = (self.state / ".state" / "metrics.jsonl").read_text()
        self.assertNotIn("private", raw)
        self.assertNotIn("test-key", raw)
        empty, failed = map(json.loads, raw.splitlines())
        self.assertEqual((empty["frame"], empty["status"], empty["usage"]["output_tokens"]), (1, "empty", 0))
        self.assertEqual(empty["event_types"], {"response.created": 1, "response.completed": 1})
        self.assertEqual((failed["frame"], failed["status"], failed["usage"]["output_tokens"]), (2, "failed", 7))
        self.assertEqual(failed["event_types"], {"response.created": 1, "response.output_text.done": 1,
                                                 "response.incomplete": 1})

    async def test_missing_or_empty_key_starts_session_without_authorization(self):
        self.args.base_url = "https://gateway.invalid/v1"
        self.args.task = "Read title"
        self.enterContext(patch.object(cli, "ROOT", self.state))
        self.enterContext(patch.object(cli.sys.stdin, "isatty", return_value=False))
        for env in ({}, {"SKYDIVE_API_KEY": ""}):
            with (self.subTest(env=env), patch.object(cli, "session") as session,
                  patch.dict(os.environ, env, clear=True, OPENAI_API_KEY="unrelated")):
                await cli.main(self.args)
                session.assert_awaited_once()
                model = session.await_args.args[1]
                self.assertNotIn("Authorization", model._http.headers)

    async def test_select_existing_key_variable_for_noninteractive_preview(self):
        self.enterContext(patch.object(cli, "ROOT", self.state))
        self.enterContext(patch.object(cli.sys.stdin, "isatty", return_value=False))
        self.enterContext(patch.dict(os.environ, SKYDIVE_API_KEY="unused",
                                     SKYDIVE_API_KEY_ENV="TOKENLINK_API_KEY", TOKENLINK_API_KEY="local-test"))
        options = ["--base-url", "https://gateway.invalid/v1", "--model", "test", "--task", "Read title"]
        with patch.object(cli, "session"), patch.object(cli, "Responses", wraps=cli.Responses) as create:
            await cli.main(cli.options(options))
            self.assertEqual(create.call_args.args[2], "local-test")
        self.assertEqual(cli.options(options + ["--api-key-env", "OTHER_KEY"]).api_key_env, "OTHER_KEY")

    async def test_terminal_from_start_to_quit_with_no_real_capture_or_network(self):
        master, slave = pty.openpty()
        self.addCleanup(os.close, master)
        terminal = self.enterContext(os.fdopen(slave))
        self.enterContext(patch.object(cli.sys, "stdin", terminal))
        self.enterContext(patch.object(cli, "ROOT", self.state))
        self.enterContext(patch.dict(os.environ, SKYDIVE_API_KEY=""))
        self.enterContext(patch.object(cli.Responses, "stream", self.stream))
        runner = asyncio.create_task(cli.main(self.args))
        try:
            os.write(master, b"Read the title\n")
            prompt, tokens, _ = await self.request()
            self.assertIn("Goal: Read the title", prompt)
            tokens.put_nowait('done "A test"')
            tokens.put_nowait(None)
            await asyncio.wait_for(self.desktops[0].closed.wait(), 2)
            os.write(master, b"/quit\n")
            await asyncio.wait_for(runner, 2)
        finally:
            runner.cancel()
            await asyncio.gather(runner, return_exceptions=True)
