"""Check the local dashboard transport and its independent outcome criteria."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stderr
from copy import deepcopy
from io import StringIO
import json
from pathlib import Path
import re
from unittest import IsolatedAsyncioTestCase, TestCase
from unittest.mock import AsyncMock, Mock, patch
from urllib.error import HTTPError
from urllib.parse import urljoin
from urllib.request import urlopen

from agent.actions import Command
from agent.desktop import Desktop
from agent.vision import Frame, Screen
from tests.headless import WebKit
from tests.latency import MaskedSafari
from tests.live_workspace import Boundary, LEVELS, Safari, options, run_cases, run_skydive
from tests.test_loop import Model, jpeg
from tests import desk, file_tasks, studio
from tests.workspace import CASES, TASKS, Workspace


class HeadlessTests(IsolatedAsyncioTestCase):
    async def test_assistance_is_not_an_accepted_answer(self):
        args = options(["--base-url", "http://localhost:8000/v1", "--model", "fixture"], headless=True)
        screen = Screen()
        screen.dry_run = False
        screen.push(1, jpeg())
        result = await run_skydive(screen, Model(["stop Please unlock the document."]),
                                   "test", "Read the document", args)
        self.assertEqual(result, ("model_stop", 1, False, ""))

    def test_only_browser_cases_can_run_headless_and_live_requires_opt_in(self):
        args = ["--base-url", "http://localhost:8000/v1/responses", "--model", "fixture"]
        web = options(args, headless=True)
        self.assertEqual(web.cases, list(CASES | studio.CASES | desk.CASES))
        self.assertEqual(options([*args, "--execute"]).cases, list(LEVELS))
        with redirect_stderr(StringIO()):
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

    async def test_wait_queues_input_but_observations_continue(self):
        screen = WebKit(None)
        screen.page = Mock(keyboard=AsyncMock(), screenshot=AsyncMock(return_value=jpeg()))
        started, release = asyncio.Event(), asyncio.Event()

        async def pause(seconds):
            if seconds == .25:
                started.set()
                await release.wait()

        with patch("tests.headless.asyncio.sleep", side_effect=pause):
            async with asyncio.timeout(1):
                await screen.dispatch(Command("type", ("first",), ""), None)
                await screen.dispatch(Command("wait", (250,), ""), None)
                await screen.dispatch(Command("type", ("second",), ""), None)
                await started.wait()
                _, state = await screen.observe()
                self.assertEqual(state["pending"], 2)
                screen.page.keyboard.insert_text.assert_awaited_once_with("first")
                with self.assertRaises(Boundary):
                    await screen.dispatch(Command("press", ("cmd+s",), ""), None)
                release.set()
                await screen.worker
                screen.page.keyboard.insert_text.assert_awaited_with("second")
                self.assertFalse(screen.pending)

    async def test_trial_cleanup_drops_pending_commands_and_surfaces_worker_errors(self):
        screen = WebKit(None)
        screen.page = Mock(keyboard=AsyncMock())
        await screen.dispatch(Command("wait", (1000,), ""), None)
        await screen.dispatch(Command("type", ("old",), ""), None)
        await screen.cancel_inputs()
        screen.page.keyboard.insert_text.assert_not_awaited()
        screen.page.keyboard.insert_text.side_effect = RuntimeError("page lost")
        await screen.dispatch(Command("wait", (1,), ""), None)
        await screen.dispatch(Command("type", ("new",), ""), None)
        await asyncio.wait_for(screen.stopped.wait(), 1)
        with self.assertRaisesRegex(RuntimeError, "page lost"):
            await screen.cancel_inputs()
        screen.page.keyboard.insert_text.assert_awaited_once_with("new")


class LiveBoundaryTests(IsolatedAsyncioTestCase):
    async def test_wait_reaches_native_queue_without_targeting_a_field(self):
        screen = Safari(execute=True)
        screen._send = AsyncMock()
        screen.push(1, jpeg())
        for document in (None, 37):
            screen.document = document
            await screen.act(Command("wait", (250,), "wait 250"), screen.current)
            self.assertEqual(screen._send.await_args.kwargs["cmds"][0]["line"], "wait 250")
        self.assertEqual(screen._send.await_count, 2)

    async def test_latency_fixture_masks_desktop_pixels_and_app_names(self):
        screen = MaskedSafari(execute=True)
        screen.owned, screen.workspace = 37, Mock()
        screen.keyboard_window = Frame.decode(4, jpeg("blue"), window_id=37)
        display = Frame.decode(8, jpeg("red"), captured=1.25)
        allowed = dict(keyboard_target="Safari", target_visibility="on another display",
                       held=["shift"], pending=1, input_failed=True)
        state = dict(allowed, visible_apps=["Private"], frontmost_app="Private")
        with patch.object(Desktop, "observe", return_value=(display, state)):
            masked, metadata = await screen.observe()
            self.assertEqual(masked.pixels.getextrema(), ((112, 112),) * 3)
            self.assertNotEqual(masked.source, display.source)
            self.assertEqual((masked.seq, masked.captured), (8, 1.25))
            self.assertEqual(metadata, allowed)
            screen.owned = 38
            with self.assertRaises(Boundary):
                await screen.observe()

    async def test_private_marker_and_focus_guard_never_appear_in_observations(self):
        screen = Safari(execute=True)
        screen.owned, screen.workspace, screen.markers = 37, Mock(), {"Work queue"}
        window = Mock(window_id=37)
        window.pixels.height = 600
        state = {"keyboard_target": "Safari"}
        with (patch.object(Desktop, "_snapshot", return_value=(window, state)),
              patch("tests.live_workspace.subprocess.check_output", return_value=b"90 field\n") as guard):
            self.assertEqual(await screen._snapshot(), (window, {"keyboard_target": "Safari"}))
            self.assertEqual(guard.call_args.args[0][1:], ["37", "600", "Work queue"])
            guard.return_value = b"-1 other\n"
            with self.assertRaisesRegex(Boundary, "page_changed"):
                await screen._snapshot()

    async def test_window_click_validation_still_checks_the_fixture(self):
        screen = Safari(execute=True)
        screen.owned, screen.workspace, screen.markers = 37, Mock(), {"Work queue"}
        screen.keyboard_window = Frame.decode(4, jpeg(), window_id=37)
        screen._send = AsyncMock()
        click = Command("click", (12, 100), "click 2 12 100", 37)
        snapshot = (screen.keyboard_window, {"keyboard_target": "Safari"})
        with (patch.object(Desktop, "_snapshot", return_value=snapshot) as observe,
              patch("tests.live_workspace.fixture_guard", return_value=(-1, "other")) as guard):
            with self.assertRaisesRegex(Boundary, "page_changed"):
                await screen.dispatch(click, screen.keyboard_window)
            observe.assert_awaited_once_with(validation=True)
            screen._send.assert_not_awaited()
            guard.return_value = (90, "other")
            await screen.dispatch(click, screen.keyboard_window)
            screen._send.assert_awaited_once()

    async def test_setup_calibrates_the_content_boundary_from_the_fixture_header(self):
        screen = Safari(execute=True)
        screen.keyboard_window = Mock()
        screen.keyboard_window.pixels.size = (960, 600)
        screen.setup_action, screen.observe = AsyncMock(), AsyncMock()
        workspace = Mock(url="http://localhost", state={"ready": True})
        with patch("tests.live_workspace.fixture_guard", return_value=(106, "other")) as guard:
            await screen.load(workspace, "Studio")
            guard.assert_awaited_once_with(screen.keyboard_window, ["Studio"])
        self.assertEqual((screen.size, screen.top), ((960, 600), 96))

    async def test_transfer_creates_a_separate_background_editor(self):
        screen = Safari(execute=True)
        screen.workspace = Mock()
        path = Path(".build/sample-abc/sample-abc.txt")
        with (patch("tests.live_workspace.subprocess.run") as launch,
              patch("tests.live_workspace.subprocess.check_output", return_value=b"53\n")):
            await screen.open_document(path)
        self.assertEqual(screen.document, 53)
        self.assertEqual(launch.call_args.args[0], [
            "open", "-n", "-g", "-a", "TextEdit", str(path), "--args", "-ApplePersistenceIgnoreState", "YES"
        ])

    async def test_setup_failure_is_ungraded_and_skips_remaining_cases(self):
        screen = Safari(execute=True)
        screen.new_window = AsyncMock(side_effect=TimeoutError)
        args = Mock(cases=["studio-drag", "complete"], seed=42, trace=False)
        with patch("builtins.print") as output:
            self.assertEqual(await run_cases(screen, None, args), 1)
        row, totals = [json.loads(call.args[0]) for call in output.call_args_list]
        self.assertEqual((row["case"], row["status"], row["external"]), ("studio-drag", "fixture_error", None))
        self.assertEqual(totals, dict(requested=2, cases=1, skipped=1, ungraded=1, success=0, review=0,
                                      external=0, false_positive=0))

    async def test_saves_only_target_the_expected_textedit_window_and_text_area(self):
        screen = Safari(execute=True)
        screen.document = 37
        screen.keyboard_window = Mock(window_id=37)
        save = Command("press", ("cmd+s",), "press cmd+s")
        with patch.object(Desktop, "act", new_callable=AsyncMock) as send:
            for window, focus in [(38, "editor"), (37, "other")]:
                screen._guarded_snapshot = AsyncMock(return_value=(Mock(window_id=window), {}, focus))
                with self.assertRaises(Boundary):
                    await screen.act(save, None)
            screen._guarded_snapshot = AsyncMock(return_value=(screen.keyboard_window, {}, "editor"))
            for cmd in (Command("open", ("Another App",), ""), Command("press", ("cmd+n",), ""),
                        Command("click", (80, 100), ""), Command("click", (80, 20), "", 37)):
                with self.assertRaises(Boundary):
                    await screen.act(cmd, None)
            send.assert_not_awaited()
            await screen.act(save, None)
            send.assert_awaited_once_with(save, None)

    async def test_rejects_shortcuts_display_clicks_and_drags_into_browser_chrome(self):
        screen = Safari(execute=True)
        screen.owned, screen.size, screen.top = 12, (800, 600), 75
        screen.keyboard_window = Mock()
        screen.keyboard_window.pixels.size = screen.size
        with patch.object(Desktop, "act", new_callable=AsyncMock) as send:
            for cmd in (Command("press", ("cmd+r",), ""), Command("click", (100, 150), ""),
                        Command("drag", (100, 150, 100, 20), "", 12)):
                with self.assertRaises(Boundary):
                    await screen.act(cmd, None)
            send.assert_not_awaited()

    async def test_page_must_still_have_keyboard_focus_before_typing_in_active_safari(self):
        screen = Safari(execute=True)
        screen._guarded_snapshot = AsyncMock(return_value=(None, {"frontmost_app": "Safari"}, "field"))
        screen.workspace = Mock()
        screen.workspace.checkpoint.return_value = dict(textFocus=True, pageFocus=False)
        cmd = Command("type", ("text",), "")
        with patch.object(Desktop, "act", new_callable=AsyncMock) as send:
            with self.assertRaisesRegex(Boundary, "outside_field"):
                await screen.act(cmd, None)
            with self.assertRaisesRegex(Boundary, "outside_field"):
                await screen.act(Command("press", ("enter",), ""), None)
            send.assert_not_awaited()
            screen.workspace.checkpoint.return_value = dict(textFocus=True, pageFocus=True)
            await screen.act(cmd, None)
            send.assert_awaited_once_with(cmd, None)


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
