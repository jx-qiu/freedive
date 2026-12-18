"""Exercise the WebSocket desktop adapter with decoded video, without desktop access."""

import asyncio
from contextlib import closing
import threading
import unittest
from unittest.mock import patch

from av import VideoFrame
from PIL import Image

from agent.actions import parse
from agent.loop import Agent
from agent.memory import Memory
from agent.vision import RGB, View
from server.screen import RemoteScreen, Sample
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

    async def test_device_view_reuses_heartbeat_and_crops_without_host_pixels(self):
        full, detail = object(), object()
        calls = []

        def view(box, size):
            calls.append((box, size))
            return full if size == (320, 200) else detail

        class Picture:
            width, height = 320, 200

            def prepare(self, seq, captured, local, display, previous):
                from agent.vision import Frame
                frame = Frame(seq, (320, 200), None, object(), captured, local, display,
                              device_view=view)
                View(frame)
                return frame

        self.screen.layout(1, self.layout)
        self.push(1, 1, video=Picture())
        (first,), _ = await self.screen.observe()
        self.assertIs(View(first).image, full)
        self.assertEqual(self.screen.observation_metrics["gpu_displays"], 1)
        self.push(2, 1, video=Picture(), confirmed=1.5)
        (idle,), _ = await self.screen.observe()
        self.assertIs(View(idle).image, full)
        self.assertIs(View(idle, box=(5, 7, 15, 19)).image, detail)
        self.assertEqual(calls, [((0, 0, 320, 200), (320, 200)), ((5, 7, 15, 19), (10, 12))])

    async def issue(self, frame, text="press a"):
        self.assertIsNone(await self.screen.act(parse(text, (View(frame),)), frame))
        return self.out.get_nowait()

    def result(self, serial, **kwargs):
        self.screen.result(dict(id=serial, epoch=1, received=1.1, started=1.125,
                                finished=1.25, held=[]) | kwargs)

    async def test_preprocess_latest_per_display_and_map_crop_to_capture_grid(self):
        prepared = asyncio.Queue()
        self.screen.on_frame = lambda d, image: prepared.put_nowait((d, image))
        self.screen.layout(1, self.layout + [dict(id=11, shotWidth=2400, shotHeight=1200)])
        blue = VideoFrame.from_image(Image.new("RGB", (2400, 1200), "blue"))
        self.push(1, 1.5, display=11, video=blue, cursor=[11, 10, 15], held=["shift"])
        display, image = await asyncio.wait_for(prepared.get(), 2)
        self.assertIsInstance(image, RGB)
        self.assertEqual(display, 11)
        pending = asyncio.create_task(self.screen.observe())
        await asyncio.sleep(0)
        self.assertFalse(pending.done())
        for seq in (1, 3, 2):
            self.push(seq, 1 + seq / 10)
        frames, state = await asyncio.wait_for(pending, 2)
        self.assertEqual([(f.display_id, f.seq) for f in frames], [(22, 3), (11, 1)])
        self.assertEqual(state, dict(pending=0, held=["shift"], cursor=[11, 10, 15]))
        primary, secondary = map(View, frames)
        self.assertEqual(primary.image.size, (320, 200))
        self.assertIs(secondary.image, image)
        self.assertEqual(self.screen.observation_metrics["prepared_displays"], 1)
        self.assertLess(secondary.size[0], 2400)
        detail = View(frames[1], 2048, (1000, 200, 1100, 300))
        self.assertEqual(detail.image.size, (100, 100))
        click = parse("click 3 12 20", (primary, secondary, detail))
        await self.screen.act(click, frames[1])
        self.assertEqual(self.out.get_nowait(), dict(
            op="input", epoch=1, id=1, display=11, seq=1, sourceDisplay=11, line="click 1012 220"))

    async def block_first_conversion(self):
        started = asyncio.Event()
        release = threading.Event()
        loop = asyncio.get_running_loop()
        calls = []
        prepare = Sample.prepare

        def blocked(sample, previous):
            if previous is None:
                calls.append(sample.meta["seq"])
                if len(calls) == 1:
                    loop.call_soon_threadsafe(started.set)
                    if not release.wait(3):
                        raise TimeoutError("Test did not release first frame")
            return prepare(sample, previous)

        self.enterContext(patch.object(Sample, "prepare", blocked))
        self.addCleanup(release.set)
        self.screen.layout(1, self.layout)
        self.push(1, 1)
        await asyncio.wait_for(started.wait(), 2)
        return release, calls

    async def test_prepare_coalesces_backlog_but_pins_observation(self):
        ready = asyncio.Queue()
        self.screen.on_frame = lambda d, image: ready.put_nowait(image)
        release, calls = await self.block_first_conversion()
        for seq in range(2, 6):
            self.push(seq, seq, through=seq)
        observe = asyncio.create_task(self.screen.observe())
        await asyncio.sleep(0)
        for seq in range(6, 101):
            self.push(seq, seq, through=seq)
        self.assertEqual(calls, [1])
        release.set()
        (selected,), _ = await asyncio.wait_for(observe, 2)
        self.assertEqual(selected.seq, 5)
        self.assertEqual(self.screen.observation_metrics["through"], {22: 5})
        self.assertEqual(self.screen.observation_metrics["prepared_displays"], 0)
        images = [await asyncio.wait_for(ready.get(), 2) for _ in range(3)]
        self.assertIs(View(selected).image, images[1])
        (latest,), _ = await self.screen.observe()
        self.assertIs(View(latest).image, images[2])
        self.assertEqual(latest.seq, 100)
        self.assertEqual(calls, [1, 5, 100])
        self.assertEqual(self.screen.observation_metrics["prepared_displays"], 1)
        self.assertGreaterEqual(self.screen.observation_metrics["prepare_ms"], 0)

    async def test_inflight_heartbeat_and_cancelled_observation_share_conversion(self):
        ready = []
        self.screen.on_frame = lambda d, image: ready.append(image)
        release, calls = await self.block_first_conversion()
        observe = asyncio.create_task(self.screen.observe())
        await asyncio.sleep(0)
        observe.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await observe
        self.push(2, 1, confirmed=2, through=1)
        release.set()
        (idle,), _ = await asyncio.wait_for(self.screen.observe(), 2)
        self.assertEqual((idle.seq, idle.captured, idle.encoding_ms), (2, 1, 0))
        self.assertEqual(self.screen.observation_metrics["confirmed"], {22: 2})
        self.assertEqual(calls, [1])
        self.assertEqual(ready, [View(idle).image])

    async def test_suspend_discards_preparation_from_previous_epoch(self):
        ready = []
        self.screen.on_frame = lambda d, image: ready.append(image)
        release, calls = await self.block_first_conversion()
        observe = asyncio.create_task(self.screen.observe())
        await asyncio.sleep(0)
        self.screen.suspend()
        with self.assertRaises(asyncio.CancelledError):
            await asyncio.wait_for(observe, 1)
        self.screen.layout(2, self.layout)
        self.screen.unlock()
        await self.screen.resume()
        self.push(2, 1, epoch=2, video=VideoFrame.from_image(Image.new("RGB", (320, 200), "blue")))
        (current,), _ = await asyncio.wait_for(self.screen.observe(), 2)
        release.set()
        self.assertEqual(calls, [1, 2])
        self.assertEqual(ready, [View(current).image])
        self.assertEqual(ready[0].image.getpixel((0, 0)), (0, 0, 255))

    async def test_conversion_failure_ends_session_and_releases_observer(self):
        self.screen.layout(1, self.layout)
        with patch.object(Sample, "prepare", side_effect=ValueError("private details")):
            self.push(1, 1)
            with self.assertRaisesRegex(RuntimeError, r"^Display preparation failed \(ValueError\)$"):
                await asyncio.wait_for(self.screen.observe(), 2)
        self.assertTrue(self.screen.stopped.is_set())
        self.assertFalse(self.screen.frames)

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

    async def test_click_waits_for_its_display_but_keyboard_waits_for_all(self):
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
        await self.issue(frames[0], "press a")
        self.result(2, finished=1.7)
        self.push(3, 1.8, through=2, display=11)
        self.push(2, 1, confirmed=1.8, through=1)
        pending = asyncio.create_task(self.screen.observe())
        await asyncio.sleep(0)
        self.assertFalse(pending.done())
        self.push(3, 1, confirmed=1.9, through=2)
        await asyncio.wait_for(pending, .5)
        self.assertEqual(self.screen.observation_metrics["through"], {11: 2, 22: 2})
        self.assertTrue(self.screen.observation_metrics["aligned"])

    async def test_launch_times_out_unaligned_if_one_display_predates_completion(self):
        self.screen.layout(1, self.layout + [dict(id=11, shotWidth=320, shotHeight=200)])
        self.screen.post_input_timeout = .01
        self.push(1, 1)
        self.push(1, 1, display=11)
        frames, _ = await self.screen.observe()
        await self.issue(frames[0], "open Finder")
        self.result(1)
        self.push(2, 1.5, through=1)
        self.push(2, 1, confirmed=1.2, through=1, display=11)
        frames, state = await asyncio.wait_for(self.screen.observe(), .5)
        self.assertEqual(state["pending"], 0)
        self.assertFalse(self.screen.observation_metrics["aligned"])
        # A later click must not restart the expired wait on display 11.
        self.screen.post_input_timeout = 5
        await self.issue(frames[0], "click 1 12 20")
        self.result(2, finished=1.6)
        self.push(3, 1.7, through=2)
        await asyncio.wait_for(self.screen.observe(), .5)
        self.assertFalse(self.screen.observation_metrics["aligned"])
        self.push(3, 1, confirmed=1.5, through=1, display=11)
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
        self.assertIs(View(idle).image, View(frame).image)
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

    async def test_hold_receipt_confirms_press_while_key_stays_down(self):
        frame = await self.start()
        self.screen.post_input_timeout = 5
        await self.issue(frame, "hold space 2000")
        self.push(2, 1.5, held=["space"], pending=1)
        observation = asyncio.create_task(self.screen.observe())
        await asyncio.sleep(0)
        self.assertFalse(observation.done())
        self.result(1)
        self.push(3, 1.5, through=1, held=["space"])
        _, state = await asyncio.wait_for(observation, .5)
        self.assertEqual((state["held"], state["pending"]), (["space"], 0))
        self.assertTrue(self.screen.observation_metrics["aligned"])
        self.push(4, 1.5, confirmed=3.5, through=1, held=[])
        _, state = await self.screen.observe()
        self.assertEqual(state["held"], [])

    async def test_drag_does_not_block_observation(self):
        frame = await self.start()
        self.screen.post_input_timeout = 5
        await self.issue(frame, "drag 1 10 20 to 1 80 40")
        self.push(2, 1.5, held=["mouse1"], pending=1)
        _, state = await asyncio.wait_for(self.screen.observe(), .5)
        self.assertEqual((state["held"], state["pending"]), (["mouse1"], 1))

    async def test_pause_discards_pending_and_resume_needs_fresh_epoch(self):
        frame = await self.start()
        await self.issue(frame)
        outcome = self.screen.dispatch_metrics["native"]
        pause = asyncio.create_task(self.screen.pause("Help"))
        self.assertEqual(await self.out.get(), dict(op="pause", epoch=1, message="Help", status="paused"))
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
        raise ConnectionError("WebSocket control channel closed")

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
