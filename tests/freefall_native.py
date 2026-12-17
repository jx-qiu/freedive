"""Opt-in Freefall evaluation through the suite's guarded Safari and TextEdit client."""
import asyncio

from freefall.act.events import release_all
from freefall.act.executor import ExecResult, Executor, INPUT_VERBS
from freefall.capture.ring import FrameRing

from agent.actions import Command
from .freefall_bench import Backend, KEY_NAMES, configuration, run_engine
from .live_workspace import Boundary, Safari, options, run_cases


class WindowExecutor(Executor):
    """The benchmark client accepts whole commands aimed at an owned window."""

    def release_all(self):
        # The client only receives complete gestures, never an unpaired down.
        return release_all(self.held)

    def translate(self, cmd, window_id):
        verb, a = cmd.verb, cmd.args
        if verb in {"type", "open"}:
            return Command(verb, (a["text"],), cmd.raw)
        if verb == "press":
            chord = "+".join(KEY_NAMES.get(k, k) for k in a["keys"])
            return Command(verb, (chord,), cmd.raw)
        if verb in {"hold", "release"}:
            if a["key"] not in {"mouse", "all"} or a.get("button", "left") != "left":
                raise Boundary("pointer_action")
            if verb == "hold":
                self.held.button = "left"
                self.pressed_at = self.backend.position
                self.down_window = window_id
                self.down_time = self.clock.now()
                return None
            if not self.held.button:
                return None
            self.held.button = None
            if self.down_window != window_id:
                raise Boundary("window_changed")
            if self.pressed_at != self.backend.position:
                return Command("drag", (*self.pressed_at, *self.backend.position), cmd.raw, window_id)
            ms = max(1, round((self.clock.now() - self.down_time) * 1000))
            if ms > 5000:
                raise Boundary("pointer_action")
            return Command("hold", (*self.pressed_at, "left", ms), cmd.raw, window_id)
        if verb == "drag":
            args = (a["x1"], a["y1"], a["x2"], a["y2"])
        else:
            args = (a["x"], a["y"])
            if verb == "scroll":
                args += (a["dx"], a["dy"])
            elif verb == "click":
                if a["button"] != "left" or a["count"] > 2:
                    raise Boundary("pointer_action")
                if a["count"] == 2:
                    verb = "double"
            elif verb == "move" and self.held.button:
                self.backend.position = args
                return None
        return Command(verb, args, cmd.raw, window_id)

    async def execute(self, cmd, frame):
        if cmd.verb == "wait" or cmd.verb not in INPUT_VERBS | {"open"}:
            return await super().execute(cmd, frame)
        result = ExecResult(cmd)
        try:
            window = frame.meta["window"]
            action = self.translate(cmd, window.window_id)
            if action:
                result.error = self.backend.call(self.backend.send(action, window))
                if not result.error and action.point:
                    self.backend.position = action.destination or action.point
                if not result.error and action.verb == "open":
                    result.opened_app = action.args[0]
            result.injected = not result.error
        except Boundary as error:
            self.backend.blocked = str(error)
            self.killswitch.trigger("outside benchmark window")
            result.error = str(error)
        result.posted_t = self.clock.now()
        return result


class WindowBackend(Backend):
    name = "macOS fixture window"
    app_client = True
    executor = WindowExecutor

    def __init__(self, screen):
        super().__init__()
        self.screen = screen
        self.size = screen.keyboard_window.pixels.size
        self.lock = asyncio.Lock()

    async def snapshot(self):
        async with self.lock:
            if self.screen.stopped.is_set():
                raise Boundary("window_changed")
            window, _ = await self.screen._snapshot()
            return window

    def grab(self, display, max_edge):
        self.window = self.call(self.snapshot())
        return self.window.pixels

    def ring(self, size):
        # Attach the observed window to its own frame before the planner can read it.
        class WindowRing(FrameRing):
            def push(ring, frame, *, seq=None):
                frame.meta["window"] = self.window
                return super().push(frame, seq=seq)
        return WindowRing(size)

    async def send(self, action, window):
        async with self.lock:
            current, _ = await self.screen._snapshot()
            self.screen.keyboard_window = current
            if action.point:
                if current.window_id != window.window_id or window.stale(current, action):
                    return "Stale window target. Observe again."
            return await self.screen.act(action, self.screen.current)


async def run_native(screen, cfg, name, prompt, args):
    return await run_engine(WindowBackend(screen), cfg, prompt, args.trace)


async def main(args):
    cfg = configuration(args)
    async with Safari(execute=args.execute) as screen:
        return await run_cases(screen, cfg, args, runner=run_native)


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main(options())))
