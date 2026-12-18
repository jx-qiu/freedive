"""Exercise the WebSocket desktop adapter with decoded video, without desktop access."""

import asyncio
from contextlib import closing
import threading
import unittest
from unittest.mock import patch

from av import VideoFrame
from PIL import Image

from agent.actions import parse
from agent.loop import Agent, observation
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
        full = RGB(Image.new("RGB", (320, 200)))
        detail = RGB(Image.new("RGB", (10, 12)))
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
        self.assertEqual(state, dict(held=["shift"], cursor=[11, 10, 15]))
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

    async def test_observation_never_waits_for_receipts_or_post_input_video(self):
        frame = await self.start()
        await self.issue(frame)
        with patch.object(self.screen.updated, "wait", side_effect=AssertionError("unexpected video barrier")):
            (same,), state = await self.screen.observe()
            self.assertIs(same, frame)
            self.assertNotIn("pending", state)
            self.assertEqual(self.screen.observation_metrics["pending"], 1)
            self.assertFalse(self.screen.observation_metrics["aligned"])

            self.result(1)
            self.push(2, 1.1, through=1)
            (before,), _ = await self.screen.observe()
            self.assertEqual(before.seq, 2)
            self.assertEqual(self.screen.observation_metrics["pending"], 0)
            self.assertFalse(self.screen.observation_metrics["aligned"])
            self.push(3, 1.4, through=1)
            (after,), _ = await self.screen.observe()
            self.assertEqual(after.seq, 3)
            self.assertTrue(self.screen.observation_metrics["aligned"])
        outcome = self.screen.dispatch_metrics["native"]
        self.assertEqual(outcome["capture_to_input_ms"], 125)
        self.assertEqual(outcome["queue_ms"], 25)
        self.assertEqual(outcome["execution_ms"], 125)

    async def test_elapsed_time_and_sample_order_use_separate_clocks(self):
        self.screen.layout(1, self.layout + [dict(id=11, shotWidth=320, shotHeight=200)])
        self.push(1, 1)
        self.push(1, 1, display=11)
        with patch("server.screen.monotonic", return_value=8000) as clock:
            frames, state = await self.screen.observe()
            self.assertNotIn("elapsed_ms", state)
            self.assertNotIn("input_age_ms", state)
            clock.return_value += .025
            await self.issue(frames[0], "click 1 10 10")
            clock.return_value += .050
            frames, state = await self.screen.observe()
            views = tuple(map(View, frames))
            self.assertEqual(observation(views, state)[1], (
                "75 ms since previous observation.\nLast input sent 50 ms ago.\n"
                "No display sample yet covers the last input.\n"))

            # The secondary display confirms the input before its receipt.
            self.push(2, 1, confirmed=1.5, display=11, through=1)
            clock.return_value += .075
            frames, state = await self.screen.observe()
            self.assertEqual(observation(views, state)[1], (
                "75 ms since previous observation.\nLast input sent 125 ms ago.\n"
                "Display 1 sampled before last input.\nDisplay 2 sampled after last input.\n"))

            self.result(1)
            self.push(2, 1, confirmed=1.2, through=1)
            _, state = await self.screen.observe()
            self.assertEqual(state["after_input"], (False, True))
            self.push(3, 1, confirmed=1.4, through=1)
            frames, state = await self.screen.observe()
            self.assertIn("All displays sampled after last input. App response unknown.",
                          observation(views, state)[1])
            await self.issue(frames[0], "press a")
            clock.return_value += .010
            _, state = await self.screen.observe()
            self.assertEqual(state["input_age_ms"], 10)
            self.assertEqual(state["after_input"], (False, False))

    async def test_passive_observation_wakes_on_changed_secondary_image_only(self):
        self.screen.layout(1, self.layout + [dict(id=11, shotWidth=320, shotHeight=200)])
        self.push(1, 1)
        self.push(1, 1, display=11)
        frames, _ = await self.screen.observe()
        await self.issue(frames[0])
        self.screen.passive_timeout = 5
        waiting = asyncio.create_task(self.screen.observe(passive=True))
        await asyncio.sleep(0)
        self.result(1)
        self.push(2, 1, confirmed=1.5, through=1)
        self.push(2, 1.6, display=11, through=1)  # New capture, identical pixels.
        await self.screen.samples[11].ready
        await asyncio.sleep(0)
        self.assertFalse(waiting.done())
        blue = VideoFrame.from_image(Image.new("RGB", (320, 200), "blue"))
        self.push(3, 1.7, display=11, video=blue, through=1)
        frames, _ = await asyncio.wait_for(waiting, 1)
        self.assertEqual([frame.seq for frame in frames], [2, 3])
        self.assertTrue(self.screen.observation_metrics["passive"])

        # A change prepared during generation should incur no further wait.
        self.push(4, 1.8, display=11)
        await self.screen.samples[11].ready
        self.push(5, 1.9, display=11)  # Newest conversion is still pending.
        with patch.object(self.screen.updated, "wait", side_effect=AssertionError("missed update")):
            frames, _ = await self.screen.observe(passive=True)
        self.assertEqual(frames[1].seq, 5)

    async def test_passive_observation_wakes_on_failure_and_pause(self):
        frame = await self.start()
        await self.issue(frame)
        self.screen.passive_timeout = 5
        waiting = asyncio.create_task(self.screen.observe(passive=True))
        await asyncio.sleep(0)
        self.result(1, error="keyHeld")
        _, state = await asyncio.wait_for(waiting, 1)
        self.assertEqual(state["input_failed"], [["press", "keyHeld"]])
        waiting = asyncio.create_task(self.screen.observe(passive=True))
        await asyncio.sleep(0)
        self.screen.suspend()
        with self.assertRaises(asyncio.CancelledError):
            await asyncio.wait_for(waiting, 1)

    async def test_passive_timeout_returns_latest_heartbeat_with_outstanding_input(self):
        frame = await self.start()
        await self.issue(frame)
        self.assertEqual(self.screen.passive_timeout, .25)
        waiting = asyncio.create_task(self.screen.observe(passive=True))
        await asyncio.sleep(0)
        self.push(2, 1, confirmed=1.4)
        (latest,), state = await asyncio.wait_for(waiting, 1)
        self.assertEqual(latest.seq, 2)
        self.assertGreaterEqual(state["elapsed_ms"], 240)
        self.assertEqual(self.screen.observation_metrics["pending"], 1)

    async def test_display_alignment_is_diagnostic_only(self):
        self.screen.layout(1, self.layout + [dict(id=11, shotWidth=320, shotHeight=200)])
        self.push(1, 1, display=11)
        self.push(1, 1)
        frames, _ = await self.screen.observe()
        with patch.object(self.screen.updated, "wait", side_effect=AssertionError("unexpected video barrier")):
            await self.issue(frames[1], "click 1 12 20")
            self.result(1)
            self.push(2, 1.5, through=1, display=11)
            frames, _ = await self.screen.observe()
            self.assertTrue(self.screen.observation_metrics["aligned"])
            for serial, line in enumerate(("press a", "open Finder"), 2):
                await self.issue(frames[0], line)
                self.result(serial, finished=serial)
                self.push(serial + 1, serial + .1, through=serial, display=11)
                frames, _ = await self.screen.observe()
                self.assertEqual([f.seq for f in frames], [serial - 1, serial + 1])
                self.assertFalse(self.screen.observation_metrics["aligned"])
                self.push(serial, 1, confirmed=serial + .2, through=serial)
                frames, _ = await self.screen.observe()
                self.assertTrue(self.screen.observation_metrics["aligned"])

    async def test_idle_heartbeat_reuses_pixels_and_keeps_distinct_timestamp(self):
        frame = await self.start()
        await self.issue(frame)
        self.result(1)
        self.push(2, 1, confirmed=1.5, through=1)
        (idle,), _ = await self.screen.observe()
        self.assertEqual((idle.seq, idle.captured), (2, 1))
        self.assertIs(idle.pixels, frame.pixels)
        self.assertIs(View(idle).image, View(frame).image)
        self.assertEqual((await self.issue(idle))["seq"], 2)
        self.result(2, received=1.55, started=1.6, finished=1.7)
        outcome = self.screen.dispatch_metrics["native"]
        self.assertEqual(outcome["capture_to_input_ms"], 600)
        self.assertEqual(outcome["confirmed_to_input_ms"], 100)

    async def test_late_failure_reported_once_even_if_video_arrives_first(self):
        frame = await self.start()
        await self.issue(frame)
        self.push(2, 1.5, through=1)
        (new,), state = await self.screen.observe()
        self.assertEqual(new.seq, 2)
        self.assertNotIn("input_failed", state)
        self.assertEqual(self.screen.observation_metrics["pending"], 1)
        self.result(1, error="private error")
        _, state = await self.screen.observe()
        self.assertEqual(state["input_failed"], [["press", "execution"]])
        _, state = await self.screen.observe()
        self.assertNotIn("input_failed", state)

    async def test_held_state_comes_from_video_independently_of_receipts(self):
        frame = await self.start()
        await self.issue(frame, "hold space 2000")
        self.push(2, 1.5, held=["space"], pending=1)
        _, state = await self.screen.observe()
        self.assertEqual(state["held"], ["space"])
        self.result(1)
        self.push(3, 1.5, through=1, held=["space"])
        _, state = await self.screen.observe()
        self.assertEqual(state["held"], ["space"])
        self.push(4, 1.5, confirmed=3.5, through=1, held=[])
        _, state = await self.screen.observe()
        self.assertEqual(state["held"], [])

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
        self.assertEqual(new.seq, 2)
        self.assertNotIn("elapsed_ms", state)
        self.assertNotIn("input_age_ms", state)
        self.assertNotIn("after_input", state)
        self.assertEqual(self.screen.observation_metrics["pending"], 0)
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

    async def test_agent_can_dispatch_across_turns_before_receipts_and_uses_sampled_cursor(self):
        self.screen.layout(1, self.layout)
        self.push(1, 1, cursor=[22, 5, 7])
        # The first receipt beats its pixels. The second cursor sample beats
        # its receipt. Both relative commands must use the FIFO destination.
        model = Model(["move 1 100 10\n", lambda: self.result(1)],
                      ["delta 2 3\n", lambda: self.push(2, 1.4, through=2, cursor=[22, 98, 11])],
                      ["scroll 0 40"], ["done Checked"])
        with closing(Memory(":memory:", "task", "Check")) as memory:
            agent = Agent(self.screen, model, memory, log=lambda _: None)
            async with asyncio.timeout(3):
                run = asyncio.create_task(agent.run())
                try:
                    for line in ("move 100 10", "delta 102 13 2 3", "scroll 98 11 0 40"):
                        self.assertEqual((await self.out.get())["line"], line)
                    self.result(2)
                    self.result(3)
                    self.assertEqual(await run, "Checked")
                finally:
                    run.cancel()
                    await asyncio.gather(run, return_exceptions=True)
            self.assertEqual((await self.out.get())["op"], "cancel")
            self.assertEqual([row["frame"] for row in agent.metrics], [1, 1, 2, 2])
            self.assertEqual(agent.metrics[2]["capture"]["pending"], 1)
            self.assertEqual(agent.metrics[1]["actions"][0]["native"]["status"], "completed")
            self.assertIn("cursor 1 5 7", model.requests[1][1])
            self.assertIn("No display sample yet covers the last input.", model.requests[1][1])
            self.assertIn("All displays sampled after last input.", model.requests[2][1])
            self.assertIn("cursor 1 98 11", model.requests[2][1])
            for _, prompt, _ in model.requests:
                self.assertNotIn("pending", prompt)
                self.assertNotIn("cursor_behind", prompt)
