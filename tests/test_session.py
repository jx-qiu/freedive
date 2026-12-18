"""Local frontend controls and active instruction deadlines without a desktop."""
import asyncio
from contextlib import closing
import json
import os
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, Mock, patch

from agent.controller import read_line
from agent.loop import Agent
from agent.memory import Memory
from agent.vision import RGB, Screen
from rtc.client import Frontend, options, pace_relay
from tests.test_loop import Model, pixels


class FrontendTests(unittest.IsolatedAsyncioTestCase):
    def test_instruction_limits_and_overrides(self):
        base = ["--task", "Check the cards."]
        with patch.dict(os.environ, clear=True):
            args = options(base)
            self.assertEqual(args.turns, 10_000)
            self.assertIsNone(args.timeout)
            self.assertFalse(args.plan)
            os.environ["SKYDIVE_TIMEOUT"] = "900"
            self.assertEqual(options(base).timeout, 900)
            args = options([*base, "--turns", "7", "--timeout", "5.5", "--plan"])
        self.assertEqual(args.timeout, 5.5)
        self.assertTrue(args.plan)
        self.assertEqual(args.turns, 7)

    async def test_relay_paces_large_video_bursts_and_replenishes_after_idle(self):
        send = AsyncMock()
        transport = SimpleNamespace(_send_rtp=send)
        with (patch("rtc.client.monotonic", side_effect=[1, 1, 1, 1, 2]),
              patch("rtc.client.asyncio.sleep") as sleep):
            pace_relay(transport)
            for _ in range(4):
                await transport._send_rtp(bytes(16_000))
        self.assertEqual(send.await_count, 4)
        sleep.assert_awaited_once()
        self.assertAlmostEqual(sleep.await_args.args[0], .002)

    async def test_terminal_paste_is_one_instruction_after_return(self):
        reader = asyncio.StreamReader()
        reader.feed_data(b"Start: \x1b[200~first\r\n\n/stop\n")
        reader.feed_data("第二行\n\x1b[201~".encode())
        read = asyncio.create_task(read_line(reader))
        await asyncio.sleep(0)
        self.assertFalse(read.done())
        reader.feed_data(b"\n/resume\n")
        self.assertEqual(await asyncio.wait_for(read, 1), "Start: first\n\n/stop\n第二行")
        self.assertEqual(await read_line(reader), "/resume")

    async def test_lock_auto_resumes_but_takeover_also_requires_user_consent(self):
        proc = SimpleNamespace(stdin=Mock(), stdout=asyncio.StreamReader())
        link = Mock()
        args = options(["--fixture", "--task", "Check the cards."])
        client = Frontend(args, "task", link, proc, panel=object())
        client.tracks = [Mock(id="track1")]

        def display(number):
            return dict(id=number, shotWidth=320, shotHeight=200)

        # Group native headers in one buffer so the consumer reaches the next read.
        def feed(*events):
            for event in events:
                proc.stdout.feed_data(json.dumps(event).encode() + b"\n")

        client.start([display(1)], args.task)
        task = asyncio.create_task(client.events())
        try:
            feed(dict(event="paused"), dict(event="unlocked"))
            await asyncio.sleep(0)
            self.assertFalse(client.active)
            client.tracks[0].clear.assert_called_once()
            self.assertEqual(link.send.call_args.args[0], dict(op="paused", epoch=1, reason=None))
            self.assertEqual(json.loads(proc.stdin.write.call_args.args[0]), {"op": "resume"})
            proc.stdin.write.reset_mock()
            feed(dict(event="layout", displays=[display(2)]),
                 dict(event="paused", reason="Physical input detected."),
                 dict(event="paused"), dict(event="unlocked"))
            await asyncio.wait_for(client.paused.wait(), 1)
            self.assertFalse(client.locked)
            self.assertTrue(client.manual)
            proc.stdin.write.assert_not_called()
            client.resume("Read the new display.")
            proc.stdin.write.assert_called_once()
            feed(dict(event="layout", displays=[display(3)]))
            await asyncio.sleep(0)
            sent = link.send.call_args.args[0]
            self.assertEqual((sent["epoch"], sent["goal"]), (3, "Read the new display."))
            self.assertEqual(sent["displays"], [dict(display(3), track="track1")])
        finally:
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task


class DeadlineTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.memory = self.enterContext(closing(Memory(":memory:", "job", "Fill the field")))
        self.screen = Screen()
        self.screen.dry_run = False
        self.screen.push(1, pixels())
        self.screen.dispatch = AsyncMock(return_value=None)
        self.closed = asyncio.Event()
        self.model = Model()
        self.model.stream = self.stream
        self.agent = Agent(self.screen, self.model, self.memory, max_turns=2, log=lambda _: None)

    async def stream(self, system, prompt, images, *, prefix, identities):
        self.model.requests.append((prefix + prompt, images))
        if len(self.model.requests) == 1:
            try:
                yield "type draft\npress ent"
                await asyncio.Future()
            finally:
                self.closed.set()
        else:
            yield "done Verified"

    async def test_deadline_cancels_partial_command_without_replaying_input(self):
        with self.assertRaisesRegex(TimeoutError, "Instruction time limit reached"):
            await self.agent.run(timeout=.3)
        self.assertTrue(self.closed.is_set())
        self.screen.dispatch.assert_awaited_once()
        self.assertEqual(self.screen.dispatch.await_args.args[0].line, "type draft")
        self.assertEqual(len(self.model.requests), 1)
        self.assertEqual(self.agent.metrics[0]["status"], "interrupted")

    async def test_lock_suspends_deadline_and_resumes_from_fresh_pixels_and_receipts(self):
        self.screen.dispatch.side_effect = lambda *_: self.screen.suspend()
        task = asyncio.create_task(self.agent.run(timeout=.3))
        try:
            await asyncio.wait_for(self.closed.wait(), 1)
            await asyncio.sleep(.35)
            self.assertFalse(task.done())
            self.screen.push(2, pixels("blue"))
            self.screen.unlock()
            self.assertEqual(await asyncio.wait_for(task, 1), "Verified")
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        self.screen.dispatch.assert_awaited_once()
        prompt, images = self.model.requests[1]
        self.assertEqual(images[0], RGB(pixels("blue")))
        self.assertIn("interrupted: Desktop locked", prompt)
        self.assertIn("type draft", prompt)
        self.assertNotIn("press ent", prompt)
        self.assertEqual([m["turn"] for m in self.agent.metrics], [1, 2])
