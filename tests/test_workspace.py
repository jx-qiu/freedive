"""Check the local dashboard transport and its independent outcome criteria."""

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import json
import re
from unittest import IsolatedAsyncioTestCase, TestCase
from unittest.mock import AsyncMock, Mock, patch
from urllib.error import HTTPError
from urllib.parse import urljoin
from urllib.request import urlopen

from agent.actions import Command
from agent.desktop import Desktop
from tests.live_workspace import Boundary, Safari
from tests.workspace import CASES, TASKS, Workspace


class LiveBoundaryTests(IsolatedAsyncioTestCase):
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
        screen._snapshot = AsyncMock(return_value=(None, {"frontmost_app": "Safari"}))
        screen.workspace = Mock()
        screen.workspace.checkpoint.return_value = dict(textFocus=True, pageFocus=False)
        cmd = Command("type", ("text",), "")
        with patch.object(Desktop, "act", new_callable=AsyncMock) as send:
            with self.assertRaisesRegex(Boundary, "outside_field"):
                await screen.act(cmd, None)
            send.assert_not_awaited()
            screen.workspace.checkpoint.return_value = dict(textFocus=True, pageFocus=True)
            await screen.act(cmd, None)
            send.assert_awaited_once_with(cmd, None)


class WorkspaceTests(TestCase):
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
        states = {slug: {"tasks": deepcopy(TASKS)} for slug in CASES}
        states["focus"]["focus"] = True
        states["complete"]["tasks"][1]["done"] = True
        states["filter"].update(query="Orchid", visible=["Orchid boxes", "Orchid labels"])
        states["sort"]["visible"] = [t["name"] for t in sorted(TASKS, key=lambda t: -t["budget"])]
        order = states["reorder"]["tasks"]
        order.insert(0, order.pop(2))
        self.assertFalse(CASES["reorder"][1](dict(tasks=order, visible=states["sort"]["visible"])))
        states["reorder"]["visible"] = [t["name"] for t in order]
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
        states["adjust"].update(visible=["Orchid labels", "Orchid boxes"], focus=False, handoff=None)
        states["adjust"]["tasks"][3]["budget"] = 705
        self.assertFalse(CASES["adjust"][1](states["adjust"]))
        states["adjust"]["tasks"][7]["budget"] = 110
        for extra in (dict(focus=True), dict(handoff=states["handoff"]["handoff"])):
            self.assertFalse(CASES["adjust"][1](states["adjust"] | extra))
        states["rollup"]["handoff"] = dict(coordinator="Noah Soto", message="Total $3970")
        for name, state in states.items():
            self.assertEqual([slug for slug, (_, grade) in CASES.items() if grade(state)], [name])
        states["filter"]["visible"].reverse()
        self.assertTrue(CASES["filter"][1](states["filter"]))
        self.assertFalse(CASES["filter"][1](states["filter"] | {"editor": True}))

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
