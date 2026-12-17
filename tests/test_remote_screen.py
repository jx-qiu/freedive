"""Exercise the WebRTC desktop adapter with decoded video, without desktop access."""

import asyncio
from contextlib import closing
from io import BytesIO
import unittest

from av import VideoFrame
from PIL import Image

from agent.actions import parse
from agent.loop import Agent
from agent.memory import Memory
from agent.vision import View
from server.screen import RemoteScreen
from tests.test_loop import Model


class RemoteTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.out = asyncio.Queue()
        self.screen = RemoteScreen(self.out.put_nowait, execute=True)
        self.addCleanup(self.screen.stop, "end")
        self.layout = [dict(id=22, shotWidth=320, shotHeight=200)]
        self.red = VideoFrame.from_image(Image.new("RGB", (320, 200), "red"))

    def push(self, seq, captured, *, display=22, epoch=1, video=None, **kwargs):
        meta = dict(display=display, seq=seq, captured=captured, epoch=epoch,
                    through=0, held=[], pending=0) | kwargs
        self.screen.video(meta, video if video is not None else self.red)

    async def start(self):
        self.screen.layout(1, self.layout)
        self.push(1, 1)
        frames, _ = await self.screen.observe()
        return frames[0]

    async def issue(self, frame, text="press a"):
        self.assertIsNone(await self.screen.act(parse(text, (View(frame),)), frame))
        return self.out.get_nowait()

    def result(self, serial, **kwargs):
        self.screen.result(dict(id=serial, epoch=1, received=1.1, started=1.125,
                                finished=1.25, held=[]) | kwargs)

    async def test_preprocess_latest_per_display_and_map_crop_to_capture_grid(self):
        self.screen.layout(1, self.layout + [dict(id=11, shotWidth=2400, shotHeight=1200)])
        blue = VideoFrame.from_image(Image.new("RGB", (2400, 1200), "blue"))
        self.push(1, 1.5, display=11, video=blue, cursor=[11, 10, 15], held=["shift"])
        pending = asyncio.create_task(self.screen.observe())
        await asyncio.sleep(0)
        self.assertFalse(pending.done())
        for seq in (1, 3, 2):
            self.push(seq, 1 + seq / 10)
        frames, state = await asyncio.wait_for(pending, 2)
        self.assertEqual([(f.display_id, f.seq) for f in frames], [(22, 3), (11, 1)])
        self.assertEqual(state, dict(pending=0, held=["shift"], cursor=[11, 10, 15]))
        primary, secondary = map(View, frames)
        self.assertEqual(Image.open(BytesIO(primary.jpeg)).size, (320, 200))
        self.assertLess(secondary.size[0], 2400)
        detail = View(frames[1], 2048, (1000, 200, 1100, 300))
        self.assertEqual(Image.open(BytesIO(detail.jpeg)).size, (100, 100))
        click = parse("click 3 12 20", (primary, secondary, detail))
        await self.screen.act(click, frames[1])
        self.assertEqual(self.out.get_nowait(), dict(
            op="input", epoch=1, id=1, display=11, seq=1, sourceDisplay=11, line="click 1012 220"))

    async def test_receipt_does_not_make_earlier_pixels_post_input(self):
        frame = await self.start()
        await self.issue(frame)
        self.result(1)
        self.push(2, 1.1, through=1)
        next_frame = asyncio.create_task(self.screen.observe())
        await asyncio.sleep(0)
        self.assertFalse(next_frame.done())
        self.push(3, 1.4, through=1)
        (after,), state = await next_frame
        self.assertEqual((after.seq, state["pending"]), (3, 0))
        self.assertTrue(self.screen.observation_metrics["aligned"])
        outcome = self.screen.dispatch_metrics["native"]
        self.assertEqual(outcome["capture_to_input_ms"], 125)
        self.assertEqual(outcome["queue_ms"], 25)
        self.assertEqual(outcome["execution_ms"], 125)

    async def test_idle_displays_do_not_block_other_targets(self):
        self.screen.layout(1, self.layout + [dict(id=11, shotWidth=320, shotHeight=200)])
        self.screen.post_input_timeout = 5
        self.push(1, 1, display=11)
        self.push(1, 1)
        frames, _ = await self.screen.observe()
        await self.issue(frames[1], "click 1 12 20")
        self.result(1)
        self.push(2, 1.5, through=1, display=11)
        frames, _ = await asyncio.wait_for(self.screen.observe(), .5)
        self.assertEqual(self.screen.observation_metrics["through"], {11: 1, 22: 0})
        self.assertTrue(self.screen.observation_metrics["aligned"])
        await self.issue(frames[0])
        self.result(2)
        self.push(3, 1.8, through=2, display=11)
        await asyncio.wait_for(self.screen.observe(), .5)
        self.assertTrue(self.screen.observation_metrics["aligned"])

    async def test_complete_but_unseen_input_has_an_explicit_alignment_timeout(self):
        frame = await self.start()
        self.screen.post_input_timeout = .01
        await self.issue(frame)
        self.result(1)
        (old,), state = await asyncio.wait_for(self.screen.observe(), .5)
        self.assertEqual((old.seq, state["pending"]), (1, 0))
        self.assertFalse(self.screen.observation_metrics["aligned"])
        self.push(2, 1, confirmed=2, through=1)
        await self.screen.observe()
        self.assertTrue(self.screen.observation_metrics["aligned"])

    async def test_idle_heartbeat_reuses_pixels_and_keeps_distinct_timestamp(self):
        frame = await self.start()
        await self.issue(frame)
        self.result(1)
        self.push(2, 1, confirmed=1.5, through=1)
        (idle,), state = await self.screen.observe()
        self.assertEqual((idle.seq, idle.captured, state["pending"]), (2, 1, 0))
        self.assertIs(idle.pixels, frame.pixels)
        self.assertIs(View(idle).jpeg, View(frame).jpeg)
        self.assertEqual((await self.issue(idle))["seq"], 2)
        self.result(2, received=1.55, started=1.6, finished=1.7)
        outcome = self.screen.dispatch_metrics["native"]
        self.assertEqual(outcome["capture_to_input_ms"], 600)
        self.assertEqual(outcome["confirmed_to_input_ms"], 100)

    async def test_bounded_alignment_and_unacknowledged_actions(self):
        frame = await self.start()
        self.screen.post_input_timeout = .01
        await self.issue(frame)
        _, state = await asyncio.wait_for(self.screen.observe(), .5)
        self.assertEqual(state["pending"], 1)
        self.push(2, 1.5, through=1)
        _, state = await self.screen.observe()
        self.assertEqual(state["pending"], 1)
        self.result(1, error="private error")
        _, state = await self.screen.observe()
        self.assertEqual(state["pending"], 0)
        self.assertEqual(state["input_failed"], [["press", "execution"]])
        _, state = await self.screen.observe()
        self.assertNotIn("input_failed", state)

    async def test_hold_does_not_block_observation(self):
        frame = await self.start()
        self.screen.post_input_timeout = 5
        await self.issue(frame, "hold space 2000")
        self.push(2, 1.5, held=["space"], pending=1)
        _, state = await asyncio.wait_for(self.screen.observe(), .5)
        self.assertEqual((state["held"], state["pending"]), (["space"], 1))

    async def test_pause_discards_pending_and_resume_needs_fresh_epoch(self):
        frame = await self.start()
        await self.issue(frame)
        outcome = self.screen.dispatch_metrics["native"]
        pause = asyncio.create_task(self.screen.pause("Help"))
        self.assertEqual(await self.out.get(), dict(op="pause", epoch=1, message="Help"))
        self.screen.suspend("Help")
        await pause
        self.assertEqual(outcome["status"], "interrupted")
        self.screen.allow_resume()
        resuming = asyncio.create_task(self.screen.resume())
        self.screen.layout(1, self.layout)
        await asyncio.sleep(0)
        self.assertFalse(resuming.done())
        self.screen.layout(2, self.layout)
        self.push(2, 2, epoch=2)
        self.push(3, 3)
        await asyncio.wait_for(resuming, .5)
        (new,), state = await self.screen.observe()
        self.assertEqual((new.seq, state["pending"]), (2, 0))
        self.assertTrue(await self.screen.act(parse("press a", (View(frame),)), frame))
        action = await self.issue(new)
        self.assertEqual((action["epoch"], action["id"]), (2, 2))
        self.result(2, error="execution")
        self.assertEqual(self.screen.dispatch_metrics["native"]["status"], "queued")
        self.result(2, epoch=2)
        self.assertEqual(self.screen.dispatch_metrics["native"]["status"], "completed")

    async def test_takeover_unblocks_full_fifo_and_late_results_are_ignored(self):
        frame = await self.start()
        for _ in range(12):
            await self.issue(frame)
        act = parse("press b", (View(frame),))
        blocked = asyncio.create_task(self.screen.act(act, frame))
        await asyncio.sleep(0)
        self.assertFalse(blocked.done())
        self.result(1)
        self.assertEqual((await self.out.get())["id"], 13)
        await blocked
        blocked = asyncio.create_task(self.screen.act(act, frame))
        await asyncio.sleep(0)
        self.screen.suspend()
        with self.assertRaises(asyncio.CancelledError):
            await asyncio.wait_for(blocked, 1)
        self.result(2)
        self.assertTrue(self.out.empty())

    async def test_media_stall_ends_control_even_while_model_is_busy(self):
        self.screen.video_timeout = .05
        frame = await self.start()
        await self.issue(frame)
        await asyncio.wait_for(self.screen.stopped.wait(), 1)
        self.assertEqual(self.screen.dispatch_metrics["native"]["status"], "unconfirmed")
        self.assertFalse(self.screen.frames)
        await self.screen.cancel_inputs()
        self.assertTrue(self.out.empty())

    @staticmethod
    def disconnected(message):
        raise ConnectionError("WebRTC control channel closed")

    async def test_disconnect_during_cleanup_resolves_receipts(self):
        frame = await self.start()
        await self.issue(frame)
        self.screen.send = self.disconnected
        await self.screen.cancel_inputs()
        self.assertEqual(self.screen.dispatch_metrics["native"]["status"], "unconfirmed")
        await asyncio.wait_for(self.screen.drain_inputs(), .5)

    async def test_disconnect_while_sending_ends_control(self):
        frame = await self.start()
        self.screen.send = self.disconnected
        with self.assertRaises(ConnectionError):
            await self.issue(frame)
        self.assertTrue(self.screen.stopped.is_set())
        self.assertEqual(self.screen.dispatch_metrics["native"]["status"], "unconfirmed")
        await self.screen.cancel_inputs()

    async def test_receipts_stream_while_newer_commands_are_outstanding(self):
        self.screen.layout(1, self.layout)
        self.push(1, 1)
        metrics = asyncio.Queue()
        with closing(Memory(":memory:", "task", "Check")) as memory:
            model = Model(["press a"], ["press b"], ["done Checked"])
            agent = Agent(self.screen, model, memory, log=lambda _: None, on_metrics=metrics.put_nowait)
            run = asyncio.create_task(agent.run())
            try:
                async with asyncio.timeout(3):
                    self.assertEqual((await self.out.get())["line"], "press a")
                    self.result(1)
                    self.push(2, 1.4, through=1)
                    self.assertEqual((await self.out.get())["line"], "press b")
                    self.assertEqual((await metrics.get())["turn"], 1)
                    self.assertTrue(metrics.empty())
                    self.result(2)
                    self.push(3, 1.6, through=2)
                    self.assertEqual(await run, "Checked")
                    self.assertEqual([(await metrics.get())["turn"] for _ in range(2)], [2, 3])
                    self.assertEqual(agent.metrics, [])
            finally:
                run.cancel()
                await asyncio.gather(run, return_exceptions=True)

    async def test_real_agent_retains_input_metrics_and_checks_new_observation(self):
        self.screen.layout(1, self.layout)
        self.push(1, 1)
        model = Model(["click 1 100 10\npress a"], ["done Checked"])
        with closing(Memory(":memory:", "task", "Check")) as memory:
            agent = Agent(self.screen, model, memory, log=lambda _: None)
            run = asyncio.create_task(agent.run())
            self.assertEqual((await self.out.get())["line"], "click 100 10")
            self.assertEqual((await self.out.get())["line"], "press a")
            self.result(1)
            self.result(2)
            self.push(2, 1.4, through=2)
            self.assertEqual(await asyncio.wait_for(run, 1), "Checked")
            self.assertEqual((await self.out.get())["op"], "cancel")
            self.assertEqual([row["frame"] for row in agent.metrics], [1, 2])
            self.assertEqual(agent.metrics[0]["actions"][1]["native"]["status"], "completed")
