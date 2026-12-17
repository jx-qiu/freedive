"""Opt-in Safari and TextEdit evaluation. Sends screen and window images to the model.

Run make setup .build/fixture-guard, then python -m tests.live_workspace --execute [focus ...].
Leave the disposable windows alone during the run. File tasks use new plain
text documents under .build. The runner never selects existing user documents.
"""
import argparse
import asyncio
from contextlib import closing, nullcontext
import json
import os
from pathlib import Path
import subprocess
from tempfile import mkdtemp
from time import monotonic

from agent.actions import parse
from agent.desktop import Desktop
from agent.loop import Agent, Assistance
from agent.memory import Memory
from agent.persistent import SessionModel
from agent.vision import View
from . import desk, file_tasks, studio, workspace
from .workspace import TASKS, Workspace

CASES = workspace.CASES | studio.CASES | desk.CASES
LEVELS = dict(focus=1, complete=1, filter=1, sort=2, reorder=2, create=2,
              details=2, handoff=2, triage=3, copy=3, compare=3, adjust=3, rollup=4)
LEVELS.update(studio.LEVELS | desk.LEVELS | file_tasks.LEVELS)

FIXTURE_GUARD = Path(__file__).resolve().parents[1] / ".build/fixture-guard"
_DASHBOARD_CONTROLS = {"Work queue", "Save task", "Save handoff"} | {
    f"Mark {task['name']} complete" for task in TASKS
}


def options(argv=None, *, headless=False):
    cases = CASES if headless else LEVELS
    parser = argparse.ArgumentParser(description="Isolated WebKit page evaluation." if headless else __doc__)
    if not headless:
        parser.add_argument("--execute", action="store_true", required=True, help="authorize live Safari and TextEdit input")
    parser.add_argument("--base-url", default=os.getenv("SKYDIVE_BASE_URL"))
    parser.add_argument("--model", default=os.getenv("SKYDIVE_MODEL"))
    parser.add_argument("--api-key-env", default=os.getenv("SKYDIVE_API_KEY_ENV") or "SKYDIVE_API_KEY")
    parser.add_argument("--turns", type=int, default=24)
    parser.add_argument("--seed", type=int, default=17, help="layout and data seed for generated tasks")
    parser.add_argument("--trace", action="store_true", help="show agent progress, actions and rejected attempts")
    parser.add_argument("--timeout", type=float, default=120, help="seconds per case")
    parser.add_argument("cases", nargs="*", default=list(cases), help="default: " + " ".join(cases))
    args = parser.parse_args(argv)
    if not args.model or not args.base_url:
        parser.error("provide --model and --base-url or set SKYDIVE_MODEL and SKYDIVE_BASE_URL")
    if args.turns < 1 or not args.timeout > 0:
        parser.error("--turns and --timeout must be positive")
    if set(args.cases) - cases.keys():
        parser.error("available cases: " + " ".join(cases))
    return args


class Boundary(RuntimeError):
    """An attempted model action exceeded the test's input boundary."""


async def fixture_guard(window, markers=()):
    """Only the harness sees the page marker and focus category."""
    try:
        args = [FIXTURE_GUARD, str(window.window_id), str(window.pixels.height), *markers]
        output = await asyncio.to_thread(subprocess.check_output, args, timeout=2, env={})
    except subprocess.CalledProcessError:
        raise Boundary("window_changed") from None
    y, focus = output.decode().split()
    return int(y), focus


class Safari(Desktop):
    owned = None
    workspace = None
    document = None

    async def __aenter__(self):
        if not FIXTURE_GUARD.is_file():
            raise RuntimeError("Run make .build/fixture-guard before native benchmarks")
        return await super().__aenter__()

    async def _snapshot(self, *, validation=False):
        window, state, _ = await self._guarded_snapshot(validation=validation)
        return window, state

    async def _guarded_snapshot(self, *, validation=False):
        window, state = await super()._snapshot(validation=validation)
        if self.document and window and window.window_id == self.document and state["keyboard_target"] == "TextEdit":
            _, focus = await fixture_guard(window)
            return window, state, focus
        if self.document and (not self.owned or not self.workspace):
            raise Boundary("window_changed")
        if self.owned and (not window or window.window_id != self.owned
                           or not state or state["keyboard_target"] != "Safari"):
            raise Boundary("window_changed")
        # The same window can expose a different tab. Require dashboard
        # controls from the queue, its scrolled rows, an editor or Handoff.
        focus = None
        if self.workspace:
            marker, focus = await fixture_guard(window, self.markers)
            if marker < 0:
                raise Boundary("page_changed")
        return window, state, focus

    async def setup_action(self, line):
        frame, _ = await self.observe()
        error = await super().act(parse(line, View(frame, 768)), frame)
        if error:
            raise RuntimeError("Window setup command failed")
        await asyncio.sleep(.2)

    async def new_window(self):
        await self.setup_action("open Safari")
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

    async def load(self, workspace, header="Work queue"):
        if self.workspace:
            await self.observe()
        self.workspace = None
        self.markers = _DASHBOARD_CONTROLS if header == "Work queue" else {header}
        for line in ("press cmd+l", f"type {workspace.url}", "press enter"):
            await self.setup_action(line)
        async with asyncio.timeout(10):
            while True:
                await self.observe()
                # Use the dashboard header as an inset from the browser chrome.
                # Its coordinates are only used to reject actions, never to aim.
                if workspace.state.get("ready"):
                    center, _ = await fixture_guard(self.keyboard_window, [header])
                    if center > 10:
                        self.top = center - 10
                        self.size = self.keyboard_window.pixels.size
                        self.workspace = workspace
                        return
                await asyncio.sleep(.1)

    async def open_document(self, path):
        # Match the fresh random filename to a single window owned by TextEdit.
        # App selection alone could route a save to an unrelated document.
        # For transfers start on the source page, with the destination in the
        # background. A foreground destination can obscure the test page.
        # Isolate the document from the user's running editor and its pending saves.
        launch = ["open", "-n"]
        if self.workspace:
            launch.append("-g")
        subprocess.run([*launch, "-a", "TextEdit", str(path), "--args", "-ApplePersistenceIgnoreState", "YES"],
                       check=True, timeout=10)
        code = """
            import AppKit
            let file = CommandLine.arguments[1]
            let ids = NSRunningApplication.runningApplications(withBundleIdentifier: "com.apple.TextEdit")
                .map { $0.processIdentifier }
            for _ in 0..<40 {
                let rows = CGWindowListCopyWindowInfo(.optionOnScreenOnly, kCGNullWindowID) as! [[String: Any]]
                let hits = rows.filter { row in
                    guard let pid = row[kCGWindowOwnerPID as String] as? pid_t, ids.contains(pid),
                          let title = row[kCGWindowName as String] as? String else { return false }
                    return title == file || title == (file as NSString).deletingPathExtension
                }
                if hits.count == 1 { print(hits[0][kCGWindowNumber as String] as! UInt32); exit(0) }
                Thread.sleep(forTimeInterval: 0.1)
            }
            exit(1)
        """
        self.document = int(await asyncio.to_thread(subprocess.check_output,
                            ["swift", "-e", code, path.name], timeout=20))
        if not self.workspace:
            frame = await self.latest()
            if await super().act(parse("open TextEdit", View(frame, 768)), frame):
                raise RuntimeError("Cannot select the test document")
            await self.observe()

    async def act(self, cmd, frame):
        if cmd.verb == "wait":
            # Only the native queue consumes this line. It targets no app or field.
            return await super().act(cmd, frame)
        if self.document:
            if cmd.verb == "open":
                if cmd.args != ("TextEdit",) and not (self.workspace and cmd.args == ("Safari",)):
                    raise Boundary("wrong_app")
                return await super().act(cmd, frame)
            if self.keyboard_window.window_id == self.document:
                fresh, _, focus = await self._guarded_snapshot()
                if fresh.window_id != self.document or focus != "editor":
                    raise Boundary("outside_document")
                if cmd.point:
                    if cmd.window_id != self.document or cmd.verb not in {"click", "double", "move", "scroll", "drag"} or any(
                        p and p[1] < 75 for p in (cmd.point, cmd.destination)
                    ):
                        raise Boundary("outside_document")
                elif cmd.verb != "type" and not (cmd.verb == "press" and len(cmd.args) == 1 and cmd.args[0] in {
                    "cmd+a", "cmd+s", "cmd+z", "cmd+up", "cmd+down", "cmd+left", "cmd+right", "enter",
                    "cmd+shift+left", "cmd+shift+right", "shift+left", "shift+right", "shift+up", "shift+down",
                    "left", "right", "up", "down", "home", "end", "backspace", "forwarddelete", "space",
                }):
                    raise Boundary("shortcut")
                return await super().act(cmd, frame)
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
            fresh, state, focus = await self._guarded_snapshot()
            if self.document and fresh.window_id != self.owned:
                raise Boundary("window_changed")
            # Tab can move focus into the address bar. Confirm that a field
            # in the local fixture itself is active before entering text.
            if cmd.verb == "type" or focus == "field":
                page = await asyncio.to_thread(self.workspace.checkpoint)
                if not page.get("textFocus") or (state["frontmost_app"] == "Safari" and not page["pageFocus"]):
                    raise Boundary("outside_field")
        return await super().act(cmd, frame)


async def run_skydive(screen, model, name, prompt, args):
    with closing(Memory(":memory:", name, prompt)) as memory:
        agent = Agent(screen, model, memory, max_turns=args.turns, log=print if args.trace else lambda _: None)
        answer = ""
        try:
            result = await asyncio.wait_for(agent.run(), args.timeout)
            if isinstance(result, Assistance):
                status = "model_stop"
            else:
                answer = result
                status = "finished"
        except Boundary as error:
            status = "boundary_" + str(error)
        except TimeoutError:
            status = "timeout"
        except RuntimeError as error:
            status = "turn_limit" if str(error).startswith("Turn limit") else type(error).__name__
        if args.trace:
            for row in agent.metrics:
                print(json.dumps({"case": name, "metrics": row}), flush=True)
        return status, len(agent.metrics), bool(answer), answer


async def trial(screen, model, name, args, runner=run_skydive):
    path = None
    if name in file_tasks.LEVELS:
        folder = Path(mkdtemp(dir=".build", prefix="sample-"))
        path = folder / (folder.name + ".txt")
        prompt, initial, check = file_tasks.scenario(name, args.seed, path.name)
        path.write_text(initial)
    else:
        prompt, check = CASES[name]
    if name in studio.CASES:
        header, page = "Studio", studio.html(name, args.seed)
    elif name in desk.CASES:
        header, page = "Daybook", desk.html(name, args.seed)
    else:
        header, page = "Work queue", None
    surface = Workspace(page) if not path or name == "file-transfer" else nullcontext()
    with surface as workspace:
        if workspace:
            if screen.document:
                await screen.setup_action("open Safari")
                screen.document = None
                await screen.observe()
            await screen.load(workspace, header)
        else:
            screen.workspace = None
        if path:
            await screen.open_document(path)
            if args.trace:
                print("Test document", screen.document, path, flush=True)
        start = monotonic()
        status, turns, accepted, answer = await runner(screen, model, name, prompt, args)
        try:
            state = await asyncio.to_thread(workspace.checkpoint) if workspace else None
            if path:
                external = check(path.read_bytes(), answer, state)
            else:
                external = check(state) if page is None or state.get("seed") == args.seed else None
        except TimeoutError:
            external = None  # Unconfirmed state is neither success nor a false positive.
        return result_row(name, args.seed, status, turns, monotonic() - start, accepted, external)


def result_row(name, seed, status, turns=0, seconds=0, review=False, external=None):
    return dict(case=name, level=LEVELS[name], seed=None if name in workspace.CASES else seed,
                status=status, turns=turns, seconds=round(seconds, 2), success=review and external is True,
                review=review, external=external, false_positive=review and external is False)


async def run_cases(screen, model, args, *, browser_errors=(), runner=run_skydive):
    requested = args.cases
    results = []
    for name in requested:
        if args.trace:
            print("Starting", name, flush=True)
        try:
            if not results and any(case in CASES or case == "file-transfer" for case in requested):
                await screen.new_window()
                if args.trace:
                    print("Test window", screen.owned, flush=True)
            result = await trial(screen, model, name, args, runner)
        except (OSError, subprocess.SubprocessError, RuntimeError, *browser_errors) as error:
            # The runner could not establish a valid trial. Never continue
            # posting input when window ownership or setup is uncertain.
            result = result_row(name, args.seed, "fixture_error")
            result["error"] = type(error).__name__
        print(json.dumps(result), flush=True)
        results.append(result)
        if screen.stopped.is_set() or result["status"] in {
            "fixture_error", "boundary_page_changed", "boundary_window_changed"
        }:
            break
    totals = {k: sum(bool(r[k]) for r in results) for k in ("review", "external", "success", "false_positive")}
    print(json.dumps(dict(requested=len(requested), cases=len(results), skipped=len(requested)-len(results),
                          ungraded=sum(r["external"] is None for r in results), **totals)))
    return 0 if totals["success"] == len(requested) else 1


def inference_client(args):
    return SessionModel(args.base_url, args.model, os.getenv(args.api_key_env))


async def main(args):
    model = inference_client(args)
    print("Live desktop evaluation. Sending desktop images to", model.url.hostname, flush=True)
    async with Safari(execute=args.execute) as screen:
        return await run_cases(screen, model, args)


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main(options())))
