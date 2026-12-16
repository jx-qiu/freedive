"""Opt-in Safari evaluation. Sends real screen and window images to the configured model.

Run make setup, then run python -m tests.live_workspace --execute [focus ...].
The runner leaves one disposable Safari window open. Do not interact with it
during the run. Model actions are restricted to that window's content area.
"""
import argparse
import asyncio
from contextlib import aclosing, closing
import json
import os
import subprocess
from time import monotonic

from agent.actions import parse
from agent.desktop import Desktop
from agent.loop import Agent
from agent.memory import Memory
from agent.responses import Responses
from agent.vision import View
from .workspace import CASES, TASKS, Workspace


_DASHBOARD_CONTROLS = {"Work queue", "Save task", "Save handoff"} | {
    f"Mark {task['name']} complete" for task in TASKS
}


def options(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true", required=True, help="authorize live Safari input")
    parser.add_argument("--base-url", default=os.getenv("SKYDIVE_BASE_URL"))
    parser.add_argument("--model", default=os.getenv("SKYDIVE_MODEL"))
    parser.add_argument("--api-key-env", default=os.getenv("SKYDIVE_API_KEY_ENV") or "SKYDIVE_API_KEY")
    parser.add_argument("--reasoning", choices=("none", "adaptive"), default=os.getenv("SKYDIVE_REASONING") or "none")
    parser.add_argument("--turns", type=int, default=24)
    parser.add_argument("--trace", action="store_true", help="show agent progress, actions and rejected attempts")
    parser.add_argument("--timeout", type=float, default=120, help="seconds per case")
    parser.add_argument("cases", nargs="*", help="default: " + " ".join(CASES))
    args = parser.parse_args(argv)
    if not args.model or not args.base_url:
        parser.error("provide --model and --base-url or set SKYDIVE_MODEL and SKYDIVE_BASE_URL")
    if args.turns < 1 or not args.timeout > 0:
        parser.error("--turns and --timeout must be positive")
    if set(args.cases) - CASES.keys():
        parser.error("available cases: " + " ".join(CASES))
    return args


class Boundary(RuntimeError):
    """An attempted model action exceeded the test's input boundary."""


class Safari(Desktop):
    owned = None
    workspace = None

    async def _snapshot(self):
        window, state = await super()._snapshot()
        if self.owned and (not window or window.window_id != self.owned
                           or not state or state["keyboard_target"] != "Safari"):
            raise Boundary("window_changed")
        # The same window can expose a different tab. Require dashboard
        # controls from the queue, its scrolled rows, an editor or Handoff.
        if self.workspace and not any(c["name"] in _DASHBOARD_CONTROLS for c in window.controls):
            raise Boundary("page_changed")
        return window, state

    async def setup_action(self, line):
        frame, _ = await self.observe()
        error = await super().act(parse(line, View(frame, 768)), frame)
        if error:
            raise RuntimeError("Safari setup command failed")
        await asyncio.sleep(.2)

    async def new_window(self):
        await self.setup_action('open "Safari"')
        _, state = await self.observe()
        if not state or state["keyboard_target"] != "Safari":
            raise RuntimeError("Safari not targeted")
        # Check all pre-existing windows, including other Spaces. Selecting a
        # different personal window must never be mistaken for creating one.
        old = subprocess.check_output(["swift", "-e", """
            import CoreGraphics
            import Foundation
            let rows = CGWindowListCopyWindowInfo(.optionAll, kCGNullWindowID) as! [[String: Any]]
            for row in rows { print(row[kCGWindowNumber as String] as! UInt32) }
        """], timeout=30)
        known = set(map(int, old.split()))
        if not known or (self.keyboard_window and self.keyboard_window.window_id not in known):
            raise RuntimeError("Could not inventory existing windows")
        await self.setup_action("press cmd+n")
        async with asyncio.timeout(8):
            while True:
                _, state = await self.observe()
                if state and state["keyboard_target"] == "Safari" and self.keyboard_window:
                    if self.keyboard_window.window_id not in known:
                        self.owned = self.keyboard_window.window_id
                        return
                await asyncio.sleep(.1)

    async def load(self, workspace):
        if self.workspace:
            await self.observe()
        self.workspace = None
        for line in ("press cmd+l", "type " + json.dumps(workspace.url), "press enter"):
            await self.setup_action(line)
        async with asyncio.timeout(10):
            while True:
                await self.observe()
                # Use the dashboard header as an inset from the browser chrome.
                # Its coordinates are only used to reject actions, never to aim.
                centers = [c["center"][1] for c in self.keyboard_window.controls if c["name"] == "Work queue"]
                if workspace.state.get("ready") and centers:
                    self.top = centers[0] - 10
                    self.size = self.keyboard_window.pixels.size
                    self.workspace = workspace
                    return
                await asyncio.sleep(.1)

    async def act(self, cmd, frame):
        if cmd.point:
            if cmd.window_id != self.owned:
                raise Boundary("display_action")
            if self.keyboard_window.pixels.size != self.size or any(
                p and p[1] < self.top for p in (cmd.point, cmd.destination)
            ):
                raise Boundary("outside_content")
            if cmd.verb not in {"click", "double", "drag", "scroll", "move"} and not (
                cmd.verb == "hold" and cmd.args[2] == "left"
            ):
                raise Boundary("pointer_action")
        elif cmd.verb == "press":
            if len(cmd.args) != 1 or cmd.args[0] not in {
                "tab", "shift+tab", "enter", "space", "escape", "backspace", "forwarddelete",
                "left", "right", "up", "down", "pageup", "pagedown", "home", "end",
                "cmd+a", "cmd+z", "cmd+left", "cmd+right", "shift+left", "shift+right",
                "cmd+up", "cmd+down", "cmd+home", "cmd+end",
            }:
                raise Boundary("shortcut")
        elif cmd.verb != "type":
            raise Boundary("outside_workspace")
        if not cmd.point:
            _, state = await self._snapshot()
            # Tab can move focus into the address bar. Confirm that a field
            # in the local fixture itself is active before entering text.
            if cmd.verb == "type" or state.get("keyboard_focus") in {"AXTextField", "AXSearchField"}:
                page = await asyncio.to_thread(self.workspace.checkpoint)
                if not page.get("textFocus") or (state["frontmost_app"] == "Safari" and not page["pageFocus"]):
                    raise Boundary("outside_field")
        return await super().act(cmd, frame)


async def trial(screen, model, name, args):
    prompt, check = CASES[name]
    with Workspace() as workspace, closing(Memory(":memory:", name, prompt)) as memory:
        await screen.load(workspace)
        agent = Agent(screen, model, memory, max_turns=args.turns, log=print if args.trace else lambda _: None)
        start = monotonic()
        review = False
        try:
            review = bool(await asyncio.wait_for(agent.run(), args.timeout))
            status = "finished"
        except Boundary as error:
            status = "boundary_" + str(error)
        except TimeoutError:
            status = "timeout"
        except RuntimeError:
            status = "stopped"
        try:
            external = check(await asyncio.to_thread(workspace.checkpoint))
        except TimeoutError:
            external = None  # Unconfirmed state is neither success nor a false positive.
        return dict(case=name, status=status, turns=len(agent.metrics), seconds=round(monotonic() - start, 2),
                    review=review, external=external, false_positive=review and external is False)


async def main(args):
    client = Responses(args.base_url, args.model, os.getenv(args.api_key_env), reasoning=args.reasoning)
    async with aclosing(client) as model:
        await model.detect_vllm()
        print("Live Safari evaluation. Sending desktop images to", model.url.hostname, flush=True)
        async with Safari(execute=args.execute) as screen:
            await screen.new_window()
            if args.trace:
                print("Test window", screen.owned, flush=True)
            results = []
            requested = args.cases or CASES
            for name in requested:
                result = await trial(screen, model, name, args)
                print(json.dumps(result), flush=True)
                results.append(result)
                if screen.stopped.is_set() or result["status"] in {"boundary_page_changed", "boundary_window_changed"}:
                    break
    totals = {k: sum(bool(r[k]) for r in results) for k in ("review", "external", "false_positive")}
    print(json.dumps(dict(requested=len(requested), cases=len(results),
                          ungraded=sum(r["external"] is None for r in results), **totals)))
    passed = len(results) == len(requested) and all(r["review"] and r["external"] for r in results)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main(options())))
