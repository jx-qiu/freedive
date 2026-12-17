"""Exercise the real loopback protocol without starting a Mac process."""

import asyncio
import base64
from contextlib import asynccontextmanager, closing
from io import BytesIO
import json
from pathlib import Path
import struct
import threading
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch

from PIL import Image
from websockets.asyncio.client import connect

from agent.actions import Command, OUTPUT_RULES, parse
from agent.__main__ import operate
from agent.desktop import Desktop
from agent.vision import Frame, View
from agent.loop import Agent, PLAN
from agent.memory import Memory
from tests.test_loop import Model, jpeg


CLICK = Command("click", (12, 20), "click 1 12 20")
OPEN = Command("open", ("TextEdit",), "open TextEdit")


async def send(ws, kind, **data):
    await ws.send(json.dumps({"type": kind, "data": data}))


async def receive(ws, kind):
    msg = json.loads(await asyncio.wait_for(ws.recv(), 2))
    if msg["type"] != kind:
        raise AssertionError(f"Expected {kind}, received {msg['type']}")
    return msg["data"]


async def observe(ws, **state):
    await receive(ws, "desktop.observe")
    await send(ws, "desktop.observation", **state)


async def frame(ws, seq, color="white", *, captured=None, sent=0.1):
    jpeg = BytesIO()
    Image.new("RGB", (120, 80), color).save(jpeg, format="JPEG")
    await ws.send(struct.pack(">BdI", 1, sent, seq) + jpeg.getvalue())
    await send(ws, "media.frame.meta", seq=seq, width=120, height=80, display=1, captured=captured)


async def deliver_frame(screen, ws, seq, *args, **kwargs):
    screen.updated.clear()
    await frame(ws, seq, *args, **kwargs)
    await asyncio.wait_for(screen.updated.wait(), 1)
    assert screen.current.seq == seq


def hello(execute):
    return {"mode": "background" if execute else "dry-run", "capture": "screen", "drive_consent": False}


@asynccontextmanager
async def desktop(execute=False):
    stdout = asyncio.StreamReader()
    proc = SimpleNamespace(stdout=stdout, wait=AsyncMock(return_value=0))
    with patch("agent.desktop._launch", return_value=proc) as launch:
        async with Desktop(execute=execute) as screen:
            args = launch.call_args.args
            url = args[args.index("--brain") + 1]
            if not url.startswith("ws://127.0.0.1:"):
                raise AssertionError("Expected a loopback-only socket")
            try:
                yield screen, url, args
            finally:
                stdout.feed_eof()
    proc.wait.assert_awaited()


@asynccontextmanager
async def connected(execute=False):
    async with desktop(execute=execute) as (screen, url, _):
        async with connect(url, proxy=None, open_timeout=2) as ws:
            await send(ws, "session.create", **hello(execute))
            created = await receive(ws, "session.created")
            if created["session"] != screen.session:
                raise AssertionError("Session ID mismatch")
            label = await receive(ws, "computer.label.updated")
            if label["label"] != "Working":
                raise AssertionError("Expected active cursor status")
            await frame(ws, 7)
            yield screen, ws, await screen.latest(timeout=2)


class Planner(Model):

    def __init__(self, block=False):
        self.block = block
        self.started = asyncio.Event()
        self.closed = asyncio.Event()

    async def stream(self, *args, **kwargs):
        if args[0] == PLAN:
            return
        self.started.set()
        try:
            if self.block:
                await asyncio.Event().wait()
            yield CLICK.line + "\n"
        finally:
            self.closed.set()


class DesktopTests(unittest.IsolatedAsyncioTestCase):
    async def test_report_waits_for_dismissal_or_new_input_without_consuming_it(self):
        for paused in (True, False):
            async with connected(execute=True) as (screen, ws, _):
                incoming = asyncio.get_running_loop().create_future()
                task = asyncio.create_task(screen.report("job", "结果", paused=paused, incoming=incoming))
                self.assertEqual(await receive(ws, "task.updated"), {
                    "task_id": "job", "state": "paused" if paused else "done", "title": "结果"})
                await send(ws, "desktop.reported")
                await asyncio.wait_for(screen.reported.wait(), 1)
                self.assertIsNone(screen.current)
                self.assertFalse(task.done())
                if paused:
                    incoming.set_result("/resume")
                else:
                    screen.proc.stdout.feed_eof()
                await asyncio.wait_for(task, 1)
                self.assertEqual(incoming.done(), paused)
                if paused:
                    self.assertEqual(incoming.result(), "/resume")

    async def test_display_and_snapshot_timeouts_identify_the_pending_operation(self):
        screen = Desktop(execute=False)
        with self.assertRaisesRegex(TimeoutError, "first display frame"):
            await screen.latest(timeout=.01)
        for validation, phase in ((False, "Desktop observation"), (True, "Window validation")):
            with (self.subTest(phase=phase), patch.object(screen, "_send") as send_request,
                  patch.object(screen.observations, "get", side_effect=TimeoutError),
                  self.assertRaisesRegex(TimeoutError, phase)):
                await screen._snapshot(validation=validation)
            send_request.assert_awaited_once()

    async def test_lock_after_sending_a_click_restarts_on_a_new_capture(self):
        async with connected(execute=True) as (screen, ws, old):
            args = SimpleNamespace(timeout=5, turns=2, plan=False)
            model = Model([CLICK.line + "\n"], ["done Checked"])
            with (closing(Memory(":memory:", "test", "Check the window")) as memory,
                  TemporaryDirectory() as state):
                work = asyncio.create_task(operate(screen, args, model, memory, Path(state), lambda _: None))
                await observe(ws, keyboard_target="Editor")
                command, = (await receive(ws, "computer.commands"))["cmds"]
                await receive(ws, "desktop.observe")
                await send(ws, "desktop.locked")
                await asyncio.wait_for(screen.locked.wait(), 2)
                await frame(ws, 8, "black")
                await send(ws, "desktop.observation", keyboard_target="Old")
                await send(ws, "desktop.unlocked")
                self.assertEqual(await receive(ws, "desktop.resume"), {})
                self.assertIsNone(screen.current)
                await send(ws, "computer.command.results", results=[
                    dict(cmd_id=command["cmd_id"], ok=True, at=999)])
                await frame(ws, 1, "blue")
                await observe(ws, keyboard_target="Editor")
                self.assertEqual(await asyncio.wait_for(work, 2), "Checked")
                _, prompt, images = model.requests[-1]
                self.assertIn("sent: " + CLICK.line, prompt)
                self.assertNotIn("Old", prompt)
                self.assertEqual(images, (screen.current.source,))
                self.assertNotEqual(images[0], old.source)
                self.assertEqual(screen.current.seq, 1)

    async def test_native_stop_prevents_resuming_after_unlock(self):
        async with connected(execute=True) as (screen, ws, _):
            await send(ws, "desktop.locked")
            await asyncio.wait_for(screen.locked.wait(), 2)
            paused = asyncio.create_task(screen.resume())
            await send(ws, "computer.input.nack", scope="escape")
            with self.assertRaisesRegex(RuntimeError, "escape"):
                await asyncio.wait_for(paused, 2)

    async def test_full_display_independent_pointer(self):
        for execute in (False, True):
            with self.subTest(execute=execute):
                async with desktop(execute) as (_, _, args):
                    self.assertEqual(args[args.index("--mode") + 1], hello(execute)["mode"])
                    self.assertNotIn("--drive-consent", args)
                    self.assertEqual("--overlay" in args, execute)
                    self.assertEqual(args[args.index("--capture") + 1], "screen")
                    self.assertEqual(args[args.index("--fps") + 1], "30")
                    self.assertIn("--full-display", args)
                    self.assertNotIn("--target-app", args)
                    self.assertEqual(args[args.index("--interrupt-on-input") + 1], "no")

    async def test_reject_mismatched_handshake_before_accepting_images(self):
        for execute, wrong in ((True, {"capture": "app"}), (True, {"target_app": "TextEdit"}),
                               (True, {"mode": "drive"}), (True, {"drive_consent": True}),
                               (False, {"drive_consent": True})):
            with self.subTest(mismatch=wrong):
                async with desktop(execute) as (screen, url, _):
                    async with connect(url, proxy=None) as ws:
                        await send(ws, "session.create", **(hello(execute) | wrong))
                        await asyncio.wait_for(screen.stopped.wait(), 2)
                        self.assertIsNone(screen.current)

    async def test_session_rejects_wrong_path_origin_and_second_client(self):
        async with desktop(execute=True) as (screen, url, _):
            for path, origin in ((url + "/wrong", None), (url, "https://test.invalid")):
                async with connect(path, origin=origin, proxy=None) as rejected:
                    await asyncio.wait_for(rejected.wait_closed(), 2)
                    self.assertEqual(rejected.close_code, 1008)
            async with connect(url, proxy=None) as first:
                await send(first, "session.create", **hello(True))
                await receive(first, "session.created")
                async with connect(url, proxy=None) as second:
                    await asyncio.wait_for(second.wait_closed(), 2)
                    self.assertEqual(second.close_code, 1008)
                self.assertFalse(screen.stopped.is_set())

    async def test_capture_failure_surfaces_before_any_frame(self):
        async with desktop(execute=True) as (screen, _, _):
            screen.proc.stdout.feed_data(b"error capture_start: Check Screen Recording permission\n")
            with self.assertRaisesRegex(RuntimeError, "Screen Recording"):
                await screen.latest(timeout=2)
            self.assertIsNone(screen.current)

    async def test_dry_run_sends_latest_equivalent_frame_without_waiting(self):
        async with connected() as (screen, ws, old):
            screen.updated.clear()
            await frame(ws, 8)
            await asyncio.wait_for(screen.updated.wait(), 2)
            action = asyncio.create_task(screen.act(CLICK, old))
            cmd, = (await receive(ws, "computer.commands"))["cmds"]
            self.assertEqual(cmd["mode"], "dry-run")
            self.assertEqual(cmd["frame_seq"], 8)
            self.assertEqual(cmd["line"], "click 12 20")
            self.assertIsNone(await asyncio.wait_for(action, 2))

    async def test_generations_overlap_execution_without_results_or_post_input_frames(self):
        async with connected(execute=True) as (screen, ws, original):
            model = Model(["down w\nmove 1 12 20\ndown mouse1\nwait 10000"],
                          ["delta 3 1\nup mouse1\nup w"], ["done Early"], ["done Checked"])
            with closing(Memory(":memory:", "test", "Move")) as memory:
                agent = Agent(screen, model, memory, log=lambda _: None)
                run = asyncio.create_task(agent.run())
                await observe(ws, held=[], pending=0)
                for line in ("hold w", "move 12 20", "hold mouse 12 20 left", "wait 10000"):
                    cmd, = (await receive(ws, "computer.commands"))["cmds"]
                    self.assertEqual(cmd["line"], line)
                await observe(ws, held=["w", "mouse1"], pending=1)
                for line in ("delta 15 21 3 1", "release mouse left", "release w"):
                    cmd, = (await receive(ws, "computer.commands"))["cmds"]
                    self.assertEqual(cmd["line"], line)
                await observe(ws, held=["w", "mouse1"], pending=4)
                await observe(ws, held=[], pending=0)
                self.assertEqual(await asyncio.wait_for(run, 2), "Checked")
                self.assertEqual(len(model.checks), 1)
                self.assertIs(screen.current, original)
                self.assertEqual([turn["frame"] for turn in agent.metrics], [7, 7, 7, 7])
                prompt = model.requests[1][1]
                self.assertIn("cursor 1 12 20", prompt)
                self.assertIn('"held":["w","mouse1"]', prompt)
                self.assertIn('"pending":1', prompt)
                self.assertIn("Never send wait by itself", prompt)
                self.assertNotIn("Never send wait by itself", model.requests[-1][1])
                self.assertIn("cursor 1 15 21", model.requests[2][1])

    async def test_slow_decode_does_not_block_input_and_queue_keeps_only_latest(self):
        async with connected(execute=True) as (screen, ws, old):
            started = asyncio.Event()
            release = threading.Event()
            loop = asyncio.get_running_loop()
            decode = Frame.decode
            decoded = []

            def slow(seq, *args, **kwargs):
                decoded.append(seq)
                loop.call_soon_threadsafe(started.set)
                release.wait(2)
                return decode(seq, *args, **kwargs)

            with patch.object(Frame, "decode", side_effect=slow):
                await frame(ws, 8, "black")
                await asyncio.wait_for(started.wait(), 1)
                try:
                    for seq in range(9, 15):
                        await frame(ws, seq)
                    await screen.act(CLICK, old)
                    await receive(ws, "computer.commands")
                    task = asyncio.create_task(screen.observe())
                    await observe(ws)
                    self.assertIs((await asyncio.wait_for(task, 1))[0], old)
                    self.assertEqual(screen.observation_metrics["display_dropped"], 5)
                finally:
                    release.set()
                await screen.decoder
                self.assertEqual(decoded, [8, 14])
                self.assertEqual(screen.current.seq, 14)
            await deliver_frame(screen, ws, 15)

    async def test_observation_uses_latest_cached_window_and_display(self):
        async with connected(execute=True) as (screen, ws, original):
            await screen.act(CLICK, original)
            cmd, = (await receive(ws, "computer.commands"))["cmds"]
            await send(ws, "computer.command.results", results=[
                {"cmd_id": cmd["cmd_id"], "ok": True, "at": 0.20}])
            task = asyncio.create_task(screen.observe())
            self.assertEqual(await receive(ws, "desktop.observe"), {})
            state = dict(window_id=55, window_captured=0.19, window_source="stream",
                         keyboard_window=base64.b64encode(jpeg()).decode())
            await ws.send(json.dumps(dict(type="desktop.observation", ts=.24, data=state)))
            display, _ = await asyncio.wait_for(task, 1)
            self.assertIs(display, original)
            self.assertEqual(screen.keyboard_window.captured, .19)
            self.assertEqual(screen.observation_metrics["window_source"], "stream")

    async def test_only_latest_jpeg_is_paired_with_its_own_metadata(self):
        async with connected() as (screen, ws, old):
            screen.updated.clear()
            await ws.send(struct.pack(">BdI", 1, 0.2, 8) + b"superseded")
            image = BytesIO()
            Image.new("RGB", (120, 80), "black").save(image, format="JPEG")
            await ws.send(struct.pack(">BdI", 1, 0.3, 9) + image.getvalue())
            await send(ws, "media.frame.meta", seq=8, captured=0.18)
            await send(ws, "media.frame.meta", seq=9, captured=0.28)
            await asyncio.wait_for(screen.updated.wait(), 2)
            self.assertEqual(screen.current.seq, 9)
            self.assertEqual(screen.current.captured, 0.28)
            self.assertTrue(old.changed(screen.current))

    async def test_frame_in_flight_when_action_posted_is_available(self):
        async with connected(execute=True) as (screen, ws, old):
            action = asyncio.create_task(screen.act(CLICK, old))
            cmd, = (await receive(ws, "computer.commands"))["cmds"]
            await send(ws, "computer.command.results", results=[
                {"cmd_id": cmd["cmd_id"], "ok": True, "at": 0.20},
            ])
            self.assertIsNone(await asyncio.wait_for(action, 2))
            self.assertIs(await screen.latest(timeout=0.2), old)
            await deliver_frame(screen, ws, 8, captured=0.19, sent=0.22)

    async def test_background_failure_is_reported_once_without_native_details(self):
        async with connected(execute=True) as (screen, ws, _):
            model = Model(["move 1 20 30"], [], ["done Verified"])
            with closing(Memory(":memory:", "test", "Check the window")) as memory:
                agent = Agent(screen, model, memory, log=lambda _: None)
                run = asyncio.create_task(agent.run())
                await observe(ws, held=[], pending=0)
                cmd, = (await receive(ws, "computer.commands"))["cmds"]
                await send(ws, "computer.command.results", results=[
                    {"cmd_id": cmd["cmd_id"], "ok": False, "error": "private_native_error"},
                    {"cmd_id": "later", "ok": True},
                ])
                for _ in range(2):
                    await observe(ws, held=[], pending=0)
                self.assertEqual(await asyncio.wait_for(run, 2), "Verified")
                self.assertIn('"input_failed":true', model.requests[1][1])
                self.assertNotIn("input_failed", model.requests[2][1])
                self.assertIn("cursor 1 20 30", model.requests[1][1])
                self.assertNotIn("private_native_error", memory.context())
                for _, prompt, _ in model.requests + model.checks:
                    self.assertNotIn("private_native_error", prompt)

    async def test_screen_changes_allow_click_and_typing(self):
        async with connected(execute=True) as (screen, ws, old):
            await deliver_frame(screen, ws, 8, "black")
            for command in (CLICK, Command("type", ("Test",), "type Test")):
                self.assertIsNone(await screen.act(command, old))
                sent, = (await receive(ws, "computer.commands"))["cmds"]
                self.assertEqual(sent["frame_seq"], 8)
            screen.push(9, jpeg())
            self.assertEqual(await screen.act(CLICK, old), "Display resized")

    async def test_only_input_state_reaches_full_detail_and_review_prompts(self):
        async with connected(execute=True) as (screen, ws, _):
            model = Model([OPEN.line], [OPEN.line], ["inspect 1 5 5 60 40"], ["done checked"])
            with closing(Memory(":memory:", "test", "Check the editor")) as memory:
                agent = Agent(screen, model, memory, log=lambda _: None)
                run = asyncio.create_task(agent.run())
                initial = dict(frontmost_app="Finder", visible_apps=["Finder"])
                covered = dict(frontmost_app="Browser", visible_apps=["Browser"],
                               keyboard_target="TextEdit", target_visibility="covered")
                private = dict(window_title="Private title", keyboard_focus="AXTextArea",
                               window_edited=False, text_selection={"start": 12})
                visible = covered | dict(visible_apps=["Browser", "TextEdit"], target_visibility="visible")
                for seq, state in enumerate((initial, covered), start=7):
                    window = base64.b64encode(jpeg()).decode() if state is covered else None
                    await observe(ws, **state, **private, keyboard_window=window, window_id=12)
                    cmd, = (await receive(ws, "computer.commands"))["cmds"]
                    self.assertEqual((cmd["mode"], cmd["line"], cmd["frame_seq"]), ("background", OPEN.line, seq))
                    await deliver_frame(screen, ws, seq + 1, captured=seq + .1, sent=seq + .2)
                    await send(ws, "computer.command.results", results=[
                        {"cmd_id": cmd["cmd_id"], "ok": True, "at": seq},
                    ])
                await observe(ws, **visible)
                for _ in range(2):  # action and final review
                    await observe(ws, **covered, **private, window_id=13,
                                  keyboard_window=base64.b64encode(jpeg("blue")).decode())
                self.assertEqual(await asyncio.wait_for(run, 2), "checked")
                self.assertEqual([len(images) for _, _, images in model.requests], [1, 2, 1, 2])
                self.assertEqual(model.requests[1][2], (model.requests[0][2][0], jpeg()))
                full = "Image 1: full screen, 120x80 pixels.\n"
                window = "Image 2: keyboard window, 320x200 pixels.\n"
                detail = "Image 2: detail of display, 60x40 pixels.\n"
                for (_, prompt, _), second in zip(model.requests, ("", window, "", detail)):
                    self.assertTrue(prompt.endswith(full + second + OUTPUT_RULES))
                self.assertNotEqual(model.requests[3][2][1], jpeg("blue"))
                self.assertNotIn("keyboard_window", memory.history(10))
                targets = [None, "TextEdit", "TextEdit", "TextEdit", "TextEdit"]
                for (system, prompt, _), target in zip(model.requests + model.checks, targets, strict=True):
                    line, = [line for line in prompt.splitlines() if line.startswith("Desktop state ")]
                    self.assertEqual(json.loads(line.removeprefix("Desktop state ")), {"keyboard_target": target})
                    for private_value in ("Private title", "Browser", "Finder", "frontmost_app", "visible_apps",
                                          "target_visibility", "input_errors", "Turn ", "changed in box",
                                          "No visible change"):
                        self.assertNotIn(private_value, system + prompt)
                self.assertNotIn("Browser", memory.history(10))
                self.assertNotIn("feedback", memory.history(10))

    async def test_window_crop_uses_same_window_even_when_display_changes(self):
        async with connected(execute=True) as (screen, ws, _):
            model = Model(["inspect 2 40 50 80 60"], ["click 2 6 8"], ["done Selected"])
            # Even a native hint at the exact click point must stay out of the session.
            state = dict(keyboard_target="Editor", target_visibility="on another display",
                         window_id=27, keyboard_window=base64.b64encode(jpeg()).decode(),
                         controls=[dict(center=[43, 54], role="Button", name="Private label")])
            with closing(Memory(":memory:", "test", "Choose a color")) as memory:
                agent = Agent(screen, model, memory, log=lambda _: None)
                run = asyncio.create_task(agent.run())
                await observe(ws, **state)
                await deliver_frame(screen, ws, 8, "black", captured=.2, sent=.21)
                self.assertEqual(await receive(ws, "desktop.observe"), {"detail_window": 27})
                hd = BytesIO()
                Image.new("RGB", (640, 400), "white").save(hd, "JPEG")
                detail_state = state | dict(window_captured=.25, window_capture_ms=12.5,
                                            keyboard_window=base64.b64encode(hd.getvalue()).decode(),
                                            window_grid=[320, 200])
                await ws.send(json.dumps(dict(type="desktop.observation", ts=.29, data=detail_state)))
                # A fresh check of the original window precedes the actual click.
                await observe(ws, **state)
                cmd, = (await receive(ws, "computer.commands"))["cmds"]
                self.assertEqual(cmd["line"], "window 27 click 43 54")
                await send(ws, "computer.command.results", results=[
                    {"cmd_id": cmd["cmd_id"], "ok": True, "at": 1}])
                await frame(ws, 9, captured=2, sent=2.1)
                # The next action and its independent review each read one sample.
                for _ in range(2):
                    await observe(ws, **(state | dict(keyboard_window=base64.b64encode(jpeg("blue")).decode())))
                self.assertEqual(await asyncio.wait_for(run, 2), "Selected")
                detail = "Image 2: detail of keyboard window, 160x120 pixels.\n"
                self.assertTrue(model.requests[1][1].endswith(detail + OUTPUT_RULES))
                self.assertEqual(model.requests[2][2][1], jpeg("blue"))
                self.assertIn("sent: click 2 6 8\n", memory.history(10))
                self.assertNotIn("window 27", memory.history(10))
                self.assertNotIn("Private label", memory.history(10))
                for _, prompt, _ in model.requests + model.checks:
                    self.assertNotIn("Private label", prompt)
                self.assertEqual(agent.metrics[1]["target_visibility"], "on another display")
                capture = agent.metrics[1]["capture"]
                self.assertEqual(capture["window_seq"], 2)
                self.assertEqual(capture["window_minus_display_ms"], 50)
                self.assertEqual(capture["window_capture_ms"], 12.5)
                self.assertGreaterEqual(capture["window_age_ms"], 40)
                self.assertIn("Keyboard window age", model.requests[1][1])
                action, = agent.metrics[1]["actions"]
                for name in ("validation_ms", "send_ms"):
                    self.assertGreaterEqual(action[name], 0)
                self.assertNotIn("click 2 6 8", json.dumps(action))

    async def test_keyboard_input_does_not_request_an_extra_observation(self):
        screen = Desktop(execute=False)
        original = jpeg()
        update = jpeg(patch=(12, 12, 24, 24))
        screen.push(1, original)
        screen._snapshot = AsyncMock(side_effect=[
            (Frame.decode(1, image, window_id=27), None)
            for image in (original, update)
        ])

        screen._send = AsyncMock()
        frame, _ = await screen.observe()
        await screen.act(parse("press pagedown", View(frame, 768)), frame)
        screen.push(2, original)
        await screen.observe()
        self.assertEqual(screen.keyboard_window.source, update)
        self.assertEqual(screen._snapshot.await_count, 2)

    async def test_window_pointer_checks_identity_and_size_but_accepts_pixel_changes(self):
        async with connected(execute=True) as (screen, ws, _):
            state = dict(keyboard_target="Editor", target_visibility="covered",
                         window_id=55, keyboard_window=base64.b64encode(jpeg()).decode())
            task = asyncio.create_task(screen.observe())
            await observe(ws, **state)
            frame_seen, _ = await task
            click = Command("click", (60, 70), "click 2 60 70", window_id=55)
            drag = Command("drag", (230, 110, 60, 70), "drag 2 230 110 to 2 60 70", window_id=55)
            changed = state | dict(keyboard_window=base64.b64encode(jpeg(patch=(46, 55, 75, 84))).decode())
            resized = state | dict(window_grid=[160, 100])
            for cmd, fresh, reason in ((click, {}, "Window unavailable"),
                                       (click, state | dict(window_id=56), "Window replaced"),
                                       (click, resized, "Window resized"),
                                       (click, changed, None), (drag, changed, None)):
                task = asyncio.create_task(screen.act(cmd, frame_seen))
                await observe(ws, **fresh)
                self.assertEqual(await asyncio.wait_for(task, 1), reason)
                if reason is None:
                    sent, = (await receive(ws, "computer.commands"))["cmds"]
                    self.assertTrue(sent["line"].startswith(f"window 55 {cmd.verb} "))

    async def test_replaced_window_skips_only_the_individual_command(self):
        async with connected(execute=True) as (screen, ws, _):
            state = dict(keyboard_target="Editor", target_visibility="on another display",
                         window_id=55, keyboard_window=base64.b64encode(jpeg()).decode())
            changed = state | dict(window_id=56, keyboard_window=base64.b64encode(jpeg("black")).decode())
            model = Model(["press escape\nwait 1000\nclick 2 60 70\npress enter"],
                          ["click 2 90 80"], ["done Selected"])
            with closing(Memory(":memory:", "test", "Select an item")) as memory:
                agent = Agent(screen, model, memory, log=lambda _: None)
                run = asyncio.create_task(agent.run())
                await observe(ws, **state)
                key, = (await receive(ws, "computer.commands"))["cmds"]
                self.assertEqual(key["line"], "press escape")
                delay, = (await receive(ws, "computer.commands"))["cmds"]
                self.assertEqual(delay["line"], "wait 1000")
                await observe(ws, **changed)
                enter, = (await receive(ws, "computer.commands"))["cmds"]
                self.assertEqual(enter["line"], "press enter")
                await observe(ws, **changed)  # Next turn
                await observe(ws, **changed)  # Validate the new click
                click, = (await receive(ws, "computer.commands"))["cmds"]
                self.assertEqual(click["line"], "window 56 click 90 80")
                for _ in range(2):
                    await observe(ws, **changed)
                self.assertEqual(await asyncio.wait_for(run, 2), "Selected")
                self.assertIn("sent: press escape", memory.context())
                self.assertIn("sent: press enter", memory.context())
                self.assertIn("skipped: command 3 (click)\n", memory.since(0))
                self.assertIn("skipped: command 3 (click)", model.requests[1][1])
                self.assertEqual(model.requests[1][2][1], jpeg("black"))
                for _, prompt, _ in model.requests + model.checks:
                    self.assertNotIn("stale", prompt.lower())
                    self.assertNotIn("Window replaced", prompt)
                    self.assertNotIn("rest of the batch", prompt)
                    self.assertNotIn("input_failed", prompt)
                sent, delay, skipped, later = agent.metrics[0]["actions"]
                self.assertEqual(delay["wait_ms"], 1000)
                self.assertIn("send_ms", sent)
                self.assertIn("send_ms", later)
                self.assertNotIn("send_ms", skipped)
                self.assertEqual(skipped["skipped"], "Window replaced")

    async def test_nack_cancels_open_stream(self):
        async with connected(execute=True) as (screen, ws, _):
            model = Planner()
            with closing(Memory(":memory:", "test", "Click")) as memory:
                agent = Agent(screen, model, memory, log=lambda _: None)
                run = asyncio.create_task(agent.run())
                await observe(ws)
                cmd, = (await receive(ws, "computer.commands"))["cmds"]
                await send(ws, "computer.input.nack", scope="escape",
                           cmd_ids=[cmd["cmd_id"]], released=[])
                with self.assertRaisesRegex(RuntimeError, "escape"):
                    await asyncio.wait_for(run, 2)
                self.assertTrue(model.closed.is_set())
                self.assertIn("sent: " + CLICK.line, memory.history(5))

    async def test_native_stop_cancels_model_before_first_token(self):
        for scope in ("escape", "permission"):
            with self.subTest(scope=scope), closing(Memory(":memory:", "test", "Click")) as memory:
                async with connected(execute=True) as (screen, ws, _):
                    model = Planner(block=True)
                    run = asyncio.create_task(Agent(screen, model, memory, log=lambda _: None).run())
                    await observe(ws)
                    await asyncio.wait_for(model.started.wait(), 2)
                    await send(ws, "computer.input.nack", scope=scope, cmd_ids=[], released=[])
                    with self.assertRaisesRegex(RuntimeError, scope):
                        await asyncio.wait_for(run, 2)
                    self.assertTrue(model.closed.is_set())
