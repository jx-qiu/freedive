"""Opt-in Safari and TextEdit evaluation. Sends every display to the model.

Run make setup .build/fixture-guard, then python -m tests.live_workspace --execute [focus ...].
Leave the disposable windows alone during the run. File tasks use new plain
text documents under .build. The runner never selects existing user documents.
"""
import argparse
import asyncio
from contextlib import closing, nullcontext
import json
from math import ceil, floor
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


async def fixture_guard(*args):
    """Only the test harness sees fixture bounds, IDs and focus categories."""
    try:
        raw = await asyncio.to_thread(subprocess.check_output, [FIXTURE_GUARD, *map(str, args)], timeout=2, env={})
    except subprocess.CalledProcessError as error:
        raise Boundary("page_changed" if error.returncode == 2 else "window_changed") from None
    return json.loads(raw)


def pixel_box(display, rect, *, outward=False):
    """Map global Quartz edges to the pixel grid used by the input executor."""
    x, y, w, h = (display[key] for key in ("x", "y", "shotWidth", "shotHeight"))
    left, top, right, bottom = rect
    start, end = (floor, ceil) if outward else (ceil, floor)
    return (max(0, start((left - x) * w / display["width"])),
            max(0, start((top - y) * h / display["height"])),
            min(w, end((right - x) * w / display["width"])),
            min(h, end((bottom - y) * h / display["height"])))


def check_pointer(display, fixture, cmd):
    left, top, right, bottom = pixel_box(display, fixture["content"])
    x, y = cmd.point
    u, v = cmd.destination or cmd.point
    if not (left <= min(x, u) <= max(x, u) < right and top <= min(y, v) <= max(y, v) < bottom):
        raise Boundary("outside_content")
    for rect in fixture["covers"]:
        l, t, r, b = pixel_box(display, rect, outward=True)
        if min(x, u) < r and max(x, u) >= l and min(y, v) < b and max(y, v) >= t:
            raise Boundary("covered")


class Safari(Desktop):
    owned = None
    workspace = None
    document = None
    markers = ()

    def __init__(self, execute):
        super().__init__(execute=execute, overlay=False)

    async def __aenter__(self):
        if not FIXTURE_GUARD.is_file():
            raise RuntimeError("Run make .build/fixture-guard before native benchmarks")
        return await super().__aenter__()

    async def check(self):
        fixture = await fixture_guard("check", *self.markers)
        if self.document and fixture["id"] == self.document:
            if fixture["focus"] != "editor":
                raise Boundary("outside_document")
        elif not self.workspace or fixture["id"] != self.owned:
            raise Boundary("window_changed")
        return fixture

    async def observe(self, inspection=None):
        frames, state = await super().observe(inspection)
        self.fixture = await self.check()
        return frames, state

    async def setup_action(self, line):
        frame = await self.latest()
        error = await self.dispatch_and_wait(parse(line, [View(frame, 768)]), frame)
        if error:
            raise RuntimeError("Window setup command failed")
        await asyncio.sleep(.2)

    async def new_window(self):
        await self.setup_action("open Safari")
        # Inventory all windows (even on other Spaces) before creating a fresh one.
        known = await fixture_guard("inventory")
        if not known:
            raise Boundary("window_changed")
        await self.setup_action("press cmd+n")
        async with asyncio.timeout(8):
            while True:
                current = await fixture_guard("safari")
                if current["id"] not in known:
                    self.owned = current["id"]
                    return
                await asyncio.sleep(.1)

    async def activate(self, window):
        if self.dry_run or self.stopped.is_set() or self.paused.is_set():
            raise Boundary("window_changed")
        await fixture_guard("activate", window)
        await asyncio.sleep(.2)

    async def load(self, workspace, header="Work queue"):
        if self.document:
            await self.activate(self.owned)
            self.document = None
        self.workspace = None
        for line in ("press cmd+l", f"type {workspace.url}", "press enter"):
            window = await fixture_guard("safari")
            if window["id"] != self.owned or (line.startswith("type ") and window["focus"] != "field"):
                raise Boundary("window_changed")
            await self.setup_action(line)
        async with asyncio.timeout(10):
            while not workspace.state.get("ready"):
                await asyncio.sleep(.1)
        self.workspace = workspace
        self.markers = _DASHBOARD_CONTROLS if header == "Work queue" else {header}
        await self.check()

    async def open_document(self, path):
        # One new process per scratch file isolates saves from existing documents.
        await self.latest()
        if self.dry_run or self.stopped.is_set() or self.paused.is_set():
            raise Boundary("window_changed")
        subprocess.run(["open", "-n", "-a", "TextEdit", str(path), "--args", "-ApplePersistenceIgnoreState", "YES"],
                       check=True, timeout=10)
        async with asyncio.timeout(8):
            while True:
                try:
                    self.document = (await fixture_guard("document", path.name))["id"]
                    break
                except Boundary:
                    await asyncio.sleep(.1)
        if self.workspace:
            await self.activate(self.owned)  # Transfer starts on the source page.
        await self.check()

    async def dispatch(self, cmd, frame):
        # Serialize only this guarded harness. Each input must pass its own
        # foreground checks after all earlier gestures and waits have finished.
        if cmd.verb == "wait":
            return await self.dispatch_and_wait(cmd, frame)
        fixture = await self.check()
        if cmd.verb == "open":
            app, = cmd.args
            if app == "TextEdit" and self.document:
                target = self.document
            elif app == "Safari" and self.workspace:
                target = self.owned
            else:
                raise Boundary("wrong_app")
            await self.activate(target)
            if (await self.check())["id"] != target:
                raise Boundary("window_changed")
            return
        editor = fixture["id"] == self.document
        if cmd.point:
            if cmd.verb not in {"click", "double", "drag", "scroll", "move"} and not (
                not editor and cmd.verb == "hold" and cmd.args[2] == "left"
            ):
                raise Boundary("pointer_action")
            if frame.display_id not in self.displays or cmd.display_id != frame.display_id:
                raise Boundary("display_changed")
            check_pointer(self.displays[frame.display_id], fixture, cmd)
        elif cmd.verb == "press":
            keys = {
                "cmd+a", "cmd+s", "cmd+z", "cmd+up", "cmd+down", "cmd+left", "cmd+right", "enter",
                "cmd+shift+left", "cmd+shift+right", "shift+left", "shift+right", "shift+up", "shift+down",
                "left", "right", "up", "down", "home", "end", "backspace", "forwarddelete", "space",
            } if editor else {
                "tab", "shift+tab", "enter", "space", "escape", "backspace", "forwarddelete",
                "left", "right", "up", "down", "pageup", "pagedown", "home", "end",
                "cmd+a", "cmd+z", "cmd+left", "cmd+right", "shift+left", "shift+right",
                "cmd+up", "cmd+down", "cmd+home", "cmd+end",
            }
            if len(cmd.args) != 1 or cmd.args[0] not in keys:
                raise Boundary("shortcut")
        elif cmd.verb != "type":
            raise Boundary("outside_workspace")
        if not editor and not cmd.point:
            page = await asyncio.to_thread(self.workspace.checkpoint)
            if not page["pageFocus"] or ((cmd.verb == "type" or fixture["focus"] == "field")
                                        and not page.get("textFocus")):
                raise Boundary("outside_field")
        return await self.dispatch_and_wait(cmd, frame)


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
    print("Foreground evaluation. Sending all displays to", model.url.hostname, flush=True)
    async with Safari(execute=args.execute) as screen:
        return await run_cases(screen, model, args)


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main(options())))
