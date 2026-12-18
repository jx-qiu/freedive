"""Check the local dashboard transport and its independent outcome criteria."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stderr
from copy import deepcopy
from io import BytesIO, StringIO
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from unittest import IsolatedAsyncioTestCase, TestCase
from unittest.mock import AsyncMock, Mock, patch
from urllib.error import HTTPError
from urllib.parse import urljoin
from urllib.request import urlopen

import av
from aiohttp import ClientResponseError
from aiohttp.test_utils import TestServer
from PIL import Image

from agent.actions import Command, native_line
from rtc.media import VideoTrack, decode_meta
from server.service import app_for
from tests.benchmark_desktop import Desktop
from tests.rtc_bench import Progress, benchmark_runner, fixture_command
from tests.headless import WebKit
from tests.latency import MaskedSafari
from tests.live_workspace import Boundary, LEVELS, Safari, main, options, run_cases
from tests.test_loop import Model, pixels
from tests import desk, file_tasks, studio
from tests.workspace import CASES, TASKS, Workspace


def png(color, size=(1280, 800)):
    data = BytesIO()
    Image.new("RGB", size, color).save(data, "PNG")
    return data.getvalue()


class HeadlessTests(IsolatedAsyncioTestCase):
    async def trial(self, *turns):
        token = Path(self.enterContext(TemporaryDirectory())) / "token"
        token.write_text("fixture")
        model = self.model = Model(*turns)
        model.model = "scripted"
        server = TestServer(app_for("fixture", lambda mode: model))
        self.addAsyncCleanup(server.close)
        await server.start_server()
        args = options(["--url", str(server.make_url("/rtc").with_scheme("ws")), "--token-file", str(token),
                        "--timeout", "10", "--turns", str(len(turns))], headless=True)
        screen = WebKit(None)
        self.page = screen.page = Mock(screenshot=AsyncMock(return_value=png("red")),
                                       mouse=AsyncMock(), keyboard=AsyncMock())
        async with benchmark_runner(args) as run:
            return await run(screen, "test", "Read the document", args)

    async def test_native_setup_requires_successful_authentication(self):
        token = Path(self.enterContext(TemporaryDirectory())) / "token"
        token.write_text("wrong")
        model = Model()
        model.model = "scripted"
        server = TestServer(app_for("fixture", lambda mode: model))
        self.addAsyncCleanup(server.close)
        await server.start_server()
        args = options(["--url", str(server.make_url("/rtc").with_scheme("ws")),
                        "--token-file", str(token), "--execute", "focus"])
        desktop = Mock()
        with self.assertRaises(ClientResponseError) as error:
            await main(args, desktop)
        self.assertEqual(error.exception.status, 401)
        desktop.assert_not_called()

    async def test_assistance_is_not_an_accepted_answer(self):
        result = await self.trial(["stop Finished · everything went well"])
        self.assertEqual(result, ("model_stop", 1, False, ""))

    async def test_page_pixels_and_gestures_cross_the_embedded_session(self):
        result = await self.trial(["click 1 21 55\ntype hello world"], ["done Verified"])
        self.assertEqual(result, ("finished", 2, True, "Verified"))
        self.page.mouse.click.assert_awaited_once_with(21, 55, click_count=1)
        self.page.keyboard.insert_text.assert_awaited_once_with("hello world")
        _, prompt, images = self.model.requests[0]
        self.assertIn("Read the document", prompt)
        self.assertGreater(images[0].image.getpixel((0, 0))[0], 240)

    async def test_boundary_prevents_later_commands_in_a_batch(self):
        result = await self.trial(["press cmd+w\ntype unsafe"], ["done Wrong"])
        self.assertEqual(result, ("boundary_shortcut", 1, False, ""))
        self.page.keyboard.press.assert_not_awaited()
        self.page.keyboard.insert_text.assert_not_awaited()

    async def test_no_completion_at_turn_limit(self):
        for command in (".", "click 1 21 55"):
            result = await self.trial([command])
            self.assertEqual(result, ("turn_limit", 1, False, ""))

    def test_only_browser_cases_can_run_headless_and_live_requires_opt_in(self):
        args = ["--url", "ws://localhost:8100/rtc"]
        web = options(args, headless=True)
        self.assertEqual(web.cases, list(CASES | studio.CASES | desk.CASES))
        self.assertEqual(options([*args, "--execute"]).cases, list(LEVELS))
        with redirect_stderr(StringIO()):
            with self.assertRaises(SystemExit):
                options(["--url", "ws://example.org/rtc"], headless=True)
            with self.assertRaises(SystemExit):
                options(["--base-url", "http://localhost:8000/v1", "--model", "fixture"], headless=True)
            with self.assertRaises(SystemExit):
                options([*args, "file-read"], headless=True)
            with self.assertRaises(SystemExit):
                options(args)

    async def test_gestures_stay_in_the_page_and_release_on_error(self):
        screen = WebKit(None)
        screen.page = Mock(mouse=AsyncMock(), keyboard=AsyncMock())
        mouse = screen.page.mouse
        mouse.move.side_effect = [None, RuntimeError("page lost")]
        with self.assertRaisesRegex(RuntimeError, "page lost"):
            await screen.dispatch(Command("drag", (12, 20, 55, 70), "", 1), None)
        mouse.down.assert_awaited_once()
        mouse.up.assert_awaited_once()
        for cmd in [Command("open", ("Safari",), ""), Command("press", ("cmd+s",), "")]:
            with self.assertRaises(Boundary):
                await screen.dispatch(cmd, None)
        screen.page.keyboard.press.assert_not_awaited()

    async def test_observations_return_fresh_frames_without_input(self):
        screen = WebKit(None)
        screen.page = Mock(screenshot=AsyncMock(side_effect=[png("red"), png("blue")]))
        (first,), _ = await screen.observe()
        (second,), state = await screen.observe()
        self.assertEqual((first.seq, second.seq), (1, 2))
        self.assertNotEqual(first.pixels, second.pixels)
        self.assertEqual(state["pending"], 0)

    async def test_cancelled_hold_releases_pointer(self):
        screen = WebKit(None)
        screen.page = Mock(mouse=AsyncMock())
        cmd = Command("hold", (30, 40, "left", 250), "", 1)
        with patch("tests.headless.asyncio.sleep", side_effect=asyncio.CancelledError) as sleep:
            with self.assertRaises(asyncio.CancelledError):
                await screen.dispatch(cmd, None)
        sleep.assert_awaited_once_with(.25)
        screen.page.mouse.down.assert_awaited_once()
        screen.page.mouse.up.assert_awaited_once()


class LiveBoundaryTests(IsolatedAsyncioTestCase):
    def setUp(self):
        self.screen = Safari(execute=True)
        self.screen.owned, self.screen.workspace = 37, Mock()
        self.screen.markers = {"Work queue"}
        self.screen.push(3, pixels("red"), display_id=4)
        self.screen.push(2, pixels("blue"), display_id=9)
        # The fixture occupies a portion of a Retina display above and left
        # of the main display. One small panel covers part of that portion.
        self.screen.displays = {
            4: dict(id=4, x=0, y=0, width=320, height=200, shotWidth=320, shotHeight=200),
            9: dict(id=9, x=-160, y=-100, width=160, height=100, shotWidth=320, shotHeight=200),
        }
        self.fixture = dict(id=37, content=[-140, -70, -20, -10], focus="other",
                            covers=[[-90, -60, -70, -20]])
        self.guard = self.enterContext(patch("tests.live_workspace.fixture_guard", return_value=self.fixture))
        self.send = self.screen.dispatch_and_wait = AsyncMock(return_value=None)

    def test_guarded_gestures_round_trip_native_coordinates(self):
        frame = self.screen.frames[9]
        for verb, args in (("drag", (50, 80, 120, 123)), ("hold", (50, 70, "left", 150)),
                           ("scroll", (50, 70, -22, 0)), ("move", (0, 0)), ("double", (5, 8))):
            line = native_line(Command(verb, args, "", 9))
            self.assertEqual(fixture_command(line, 9, frame), Command(verb, args, line, 9))
        for line in ("hold mouse 50 70 left", "click 50 70 right", "drag 50 80 320 109", "move -1 70",
                     "scroll 60 80 -1 4097", "hold mouse 50 70 left 5001", "move x 70"):
            with self.assertRaises(Boundary):
                fixture_command(line, 9, frame)
        with self.assertRaisesRegex(Boundary, "display_changed"):
            fixture_command("click 50 70", 4, frame)
        for line in ("hold cmd", "hold a 500", "release a"):
            with self.assertRaisesRegex(Boundary, "outside_workspace"):
                fixture_command(line, None, frame)

    async def test_timed_hold_checked_before_dispatch(self):
        cmd = Command("hold", (80, 100, "left", 250), "", 9)
        frame = self.screen.frames[9]
        await self.screen.act(cmd, frame)
        self.guard.assert_awaited_once_with("check", "Work queue")
        self.send.assert_awaited_once_with(cmd, frame)

    async def test_latency_fixture_masks_other_displays_overlays_and_chrome(self):
        screen = MaskedSafari(execute=True)
        screen.owned, screen.workspace = 37, Mock()
        screen.displays = self.screen.displays
        frames = tuple(self.screen.frames.values())
        allowed = dict(held=["shift"], pending=1, input_failed=True)
        with patch.object(Desktop, "observe", return_value=(frames, dict(allowed, private="Private"))):
            (main, other), metadata = await screen.observe()
            self.assertEqual(main.pixels.getextrema(), ((112, 112),) * 3)
            self.assertEqual((main.display_id, other.display_id), (4, 9))
            self.assertEqual((main.seq, other.seq), (3, 2))
            self.assertEqual(other.pixels.getpixel((100, 20)), (112, 112, 112))
            self.assertEqual(other.pixels.getpixel((160, 100)), (112, 112, 112))
            self.assertGreater(other.pixels.getpixel((100, 100))[2], 250)
            self.assertEqual(metadata, allowed)
            screen.owned = 38
            with self.assertRaises(Boundary):
                await screen.observe()

    async def test_masked_video_preserves_capture_time_and_only_confirms_fresh_inputs(self):
        screen = MaskedSafari(execute=True)
        screen.owned, screen.workspace = 37, Mock()
        screen.displays = self.screen.displays
        frames = tuple(self.screen.frames.values())
        tracks = {d: VideoTrack() for d in screen.displays}
        progress = Progress(through=2, finished=15, cursor=[4, 25, 30])
        # A slow guard may see the same cached video twice before receiving a heartbeat.
        def sample(seq, confirmed):
            return frames, dict(video={d: dict(seq=seq, captured=10, confirmed=confirmed,
                                              held=[], pending=0, cursor=[9, 60, 85])
                                       for d in screen.displays})
        states = [sample(7, 12), sample(7, 12), sample(10, 16), Boundary("page_changed")]
        with patch.object(Desktop, "observe", side_effect=states), self.assertRaises(Boundary):
            await screen.stream(tracks, progress)
        for d, track in tracks.items():
            decoder = av.CodecContext.create("h264", "r")
            for seq, confirmed, through in ((1, 12, 0), (2, 16, 2)):
                picture, = decoder.decode(await asyncio.wait_for(track.recv(), 1))
                meta = decode_meta(picture)
                self.assertEqual((meta["seq"], meta["captured"], meta["confirmed"], meta["through"]),
                                 (seq, 10, confirmed, through))
                self.assertEqual(meta["cursor"], [9, 60, 85])
                image = picture.to_image()
                self.assertLess(max(abs(x - 112) for x in image.getpixel((160, 100))), 8)
                if d == 9:
                    self.assertGreater(image.getpixel((100, 100))[2], 230)
                else:
                    self.assertLess(image.getextrema()[0][1], 120)
            track.stop()

    async def test_private_marker_and_focus_guard_never_appear_in_observations(self):
        frames = tuple(self.screen.frames.values())
        with patch.object(Desktop, "observe", return_value=(frames, {"pending": 1})):
            self.assertEqual(await self.screen.observe(), (frames, {"pending": 1}))
        self.guard.assert_awaited_once_with("check", "Work queue")

    async def test_pointer_rechecked_before_dispatch(self):
        frame = self.screen.frames[9]
        click = Command("click", (80, 100), "", 9)
        await self.screen.act(click, frame)
        self.send.assert_awaited_once_with(click, frame)
        self.guard.side_effect = Boundary("page_changed")
        with self.assertRaisesRegex(Boundary, "page_changed"):
            await self.screen.act(click, frame)
        self.send.assert_awaited_once()

    async def test_rejects_unrelated_display_chrome_overlays_and_unsafe_drag_paths(self):
        frame = self.screen.frames[9]
        for cmd in (Command("press", ("cmd+r",), ""), Command("click", (100, 150), "", 4),
                    Command("click", (100, 20), "", 9), Command("click", (160, 100), "", 9),
                    Command("drag", (100, 100, 100, 20), "", 9), Command("drag", (100, 100, 250, 100), "", 9)):
            with self.assertRaises(Boundary):
                await self.screen.act(cmd, self.screen.frames.get(cmd.display_id, frame))
        self.send.assert_not_awaited()

    async def test_setup_requires_the_disposable_safari_window_and_address_bar(self):
        self.screen.setup_action = AsyncMock()
        workspace = Mock(url="http://localhost", state={"ready": True})
        with self.assertRaises(Boundary):
            await self.screen.load(workspace, "Studio")
        self.screen.setup_action.assert_awaited_once_with("press cmd+l")
        self.fixture["focus"] = "field"
        await self.screen.load(workspace, "Studio")
        self.guard.assert_awaited_with("check", "Studio")
        self.assertIs(self.screen.workspace, workspace)

    async def test_transfer_creates_a_separate_editor_and_returns_to_the_fixture(self):
        path = Path(".build/sample-abc/sample-abc.txt")
        self.screen.activate = AsyncMock()
        self.guard.side_effect = [dict(id=53), self.fixture]
        with patch("tests.live_workspace.subprocess.run") as launch:
            await self.screen.open_document(path)
        self.assertEqual(self.screen.document, 53)
        self.screen.activate.assert_awaited_once_with(37)
        self.assertEqual(launch.call_args.args[0], [
            "open", "-n", "-a", "TextEdit", str(path), "--args", "-ApplePersistenceIgnoreState", "YES"
        ])

    async def test_setup_failure_is_ungraded_and_skips_remaining_cases(self):
        self.screen.new_window = AsyncMock(side_effect=TimeoutError)
        args = Mock(cases=["studio-drag", "complete"], seed=42, trace=False)
        with patch("builtins.print") as output:
            self.assertEqual(await run_cases(self.screen, args, runner=AsyncMock()), 1)
        row, totals = [json.loads(call.args[0]) for call in output.call_args_list]
        self.assertEqual((row["case"], row["status"], row["external"]), ("studio-drag", "fixture_error", None))
        self.assertEqual(totals, dict(requested=2, cases=1, skipped=1, ungraded=1, success=0, reported=0,
                                      external=0, false_positive=0))

    async def test_saves_only_target_the_expected_textedit_window_and_text_area(self):
        self.screen.document = 53
        self.screen.workspace = None
        save = Command("press", ("cmd+s",), "press cmd+s")
        for window, focus in [(37, "editor"), (53, "other")]:
            self.fixture.update(id=window, focus=focus)
            with self.assertRaises(Boundary):
                await self.screen.act(save, self.screen.current)
        self.fixture.update(id=53, focus="editor")
        for cmd in (Command("open", ("Another App",), ""), Command("press", ("cmd+n",), "")):
            with self.assertRaises(Boundary):
                await self.screen.act(cmd, self.screen.current)
        self.send.assert_not_awaited()
        await self.screen.act(save, self.screen.current)
        self.send.assert_awaited_once_with(save, self.screen.current)

    async def test_page_must_still_have_keyboard_focus_before_typing_in_active_safari(self):
        self.fixture["focus"] = "field"
        self.screen.workspace.checkpoint.return_value = dict(textFocus=True, pageFocus=False)
        cmd = Command("type", ("text",), "")
        for action in (cmd, Command("press", ("enter",), "")):
            with self.assertRaisesRegex(Boundary, "outside_field"):
                await self.screen.act(action, self.screen.current)
        self.send.assert_not_awaited()
        self.screen.workspace.checkpoint.return_value = dict(textFocus=True, pageFocus=True)
        await self.screen.act(cmd, self.screen.current)
        self.send.assert_awaited_once_with(cmd, self.screen.current)


class WorkspaceTests(TestCase):
    def test_each_surface_covers_the_four_levels_with_unique_names(self):
        names = []
        for surface in (CASES, studio.CASES, desk.CASES, file_tasks.LEVELS):
            self.assertEqual({LEVELS[name] for name in surface}, {1, 2, 3, 4})
            names.extend(surface)
        self.assertCountEqual(names, list(LEVELS))

    def test_custom_page_receives_an_endpoint_without_dashboard_content(self):
        with Workspace("<title>Example</title>__ENDPOINT__") as workspace:
            with urlopen(workspace.url, timeout=2) as response:
                self.assertRegex(response.read().decode(), r"^<title>Example</title>/[\w-]+/[\w-]+$")

    def test_reload_invalidates_previous_page_and_late_reports_are_ignored(self):
        with Workspace() as workspace:
            def load():
                with urlopen(workspace.url, timeout=2) as response:
                    body = response.read().decode()
                self.assertIn("<title>Harbor Desk</title>", body)
                self.assertNotIn("__TASKS__", body)
                for prompt, _ in CASES.values():
                    self.assertNotIn(prompt, body)
                return urljoin(workspace.url, re.search(r'fetch\("([^"]+)"', body)[1])

            def report(endpoint, revision):
                with urlopen(endpoint, json.dumps({"revision": revision}).encode(), timeout=2) as response:
                    self.assertEqual(response.status, 204)

            first = load()
            report(first, 3)
            report(first, 2)
            self.assertEqual(workspace.state, {"revision": 3})
            second = load()
            self.assertEqual(workspace.state, {})
            with self.assertRaises(HTTPError) as stale:
                report(first, 4)
            self.assertEqual(stale.exception.code, 409)
            report(second, 1)
            self.assertEqual(workspace.state, {"revision": 1})

    def test_each_task_has_a_distinct_completion_condition(self):
        for name, (_, grade) in CASES.items():
            self.assertFalse(grade({}), name)
            self.assertFalse(grade({"tasks": TASKS}), name)
        states = {slug: dict(tasks=deepcopy(TASKS), focus=False, handoff=None) for slug in CASES}
        states["focus"]["focus"] = True
        states["complete"]["tasks"][1]["done"] = True
        states["filter"].update(query="Orchid", visible=["Orchid boxes", "Orchid labels"])
        states["sort"]["visible"] = [t["name"] for t in sorted(TASKS, key=lambda t: -t["budget"])]
        order = states["reorder"]["tasks"]
        order.insert(0, order.pop(2))
        states["reorder"]["visible"] = [t["name"] for t in order]
        self.assertFalse(CASES["reorder"][1](states["reorder"]))
        states["reorder"]["drags"] = [["Poster proof", "Venue check"]]
        self.assertFalse(CASES["reorder"][1](states["reorder"] | {"visible": states["sort"]["visible"]}))
        states["create"]["tasks"].insert(0, dict(name="Review signage", owner="Rosa Diaz", budget=420, done=False))
        states["details"]["tasks"][-1]["budget"] = 860
        states["details"]["scrolled"] = True
        self.assertFalse(CASES["details"][1](states["details"]))
        states["details"]["editedAfterScroll"] = "Warehouse lighting"
        states["handoff"]["handoff"] = dict(coordinator="Tessa Moss", message="Ready for pickup")
        states["triage"]["visible"] = states["sort"]["visible"]
        self.assertFalse(CASES["triage"][1](states["triage"]))
        states["triage"]["tasks"][8]["done"] = True
        states["copy"]["tasks"].insert(0, TASKS[1] | {"name": "Print agenda"})
        self.assertFalse(CASES["copy"][1](states["copy"]))
        states["copy"].update(visible=["Print agenda"], query="Print agenda")
        states["compare"]["handoff"] = dict(coordinator="Tessa Moss", message="Combined $765")
        states["adjust"].update(visible=["Orchid labels", "Orchid boxes"])
        states["adjust"]["tasks"][3]["budget"] = 705
        self.assertFalse(CASES["adjust"][1](states["adjust"]))
        states["adjust"]["tasks"][7]["budget"] = 110
        states["rollup"]["handoff"] = dict(coordinator="Noah Soto", message="Total $3970")
        for name, state in states.items():
            self.assertEqual([slug for slug, (_, grade) in CASES.items() if grade(state)], [name])
            grade = CASES[name][1]
            self.assertFalse(grade(state | dict(focus=not state["focus"])), name)
            self.assertFalse(grade(state | dict(handoff=dict(coordinator="Unrelated", message="Oops"))), name)
            self.assertEqual(grade(state | dict(editor=True)), "visible" not in state, name)
        states["filter"]["visible"].reverse()
        self.assertTrue(CASES["filter"][1](states["filter"]))

    def test_checkpoint_requires_a_new_report_from_the_active_page(self):
        with Workspace() as workspace, ThreadPoolExecutor(1) as pool:
            with urlopen(workspace.url, timeout=2) as response:
                html = response.read().decode()
            endpoint = urljoin(workspace.url, re.search(r'EventSource\("([^"]+)"', html)[1])
            with urlopen(endpoint, timeout=3) as events:
                for ticket in (1, 2):
                    pending = pool.submit(workspace.checkpoint)
                    self.assertEqual(events.readline(), f"data: {ticket}\n".encode())
                    self.assertEqual(events.readline(), b"\n")
                    self.assertFalse(pending.done())
                    body = {"revision": ticket, "checkpoint": ticket, "textFocus": ticket == 1}
                    with urlopen(endpoint, json.dumps(body).encode(), timeout=2):
                        pass
                    self.assertEqual(pending.result(timeout=2), body)
