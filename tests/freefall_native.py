"""Opt-in Freefall evaluation through the suite's guarded Safari and TextEdit client."""
import asyncio
from functools import partial

from freefall.act.events import release_all
from freefall.act.executor import ExecResult, Executor, INPUT_VERBS
from freefall.capture.ring import FrameRing

from agent.actions import Command
from .freefall_bench import Backend, KEY_NAMES, configuration, run_engine
from .latency import MaskedSafari
from .live_workspace import Boundary, options, run_cases


class DisplayExecutor(Executor):
    """The benchmark client accepts whole gestures on the observed display."""

    def release_all(self):
        # The client only receives complete gestures, never an unpaired down.
        return release_all(self.held)

    def translate(self, cmd, display_id):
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
                self.down_display = display_id
                self.down_time = self.clock.now()
                return None
            if not self.held.button:
                return None
            self.held.button = None
            if self.down_display != display_id:
                raise Boundary("window_changed")
            if self.pressed_at != self.backend.position:
                return Command("drag", (*self.pressed_at, *self.backend.position), cmd.raw, display_id)
            ms = max(1, round((self.clock.now() - self.down_time) * 1000))
            if ms > 5000:
                raise Boundary("pointer_action")
            return Command("hold", (*self.pressed_at, "left", ms), cmd.raw, display_id)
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
        return Command(verb, args, cmd.raw, display_id)

    async def execute(self, cmd, frame):
        if cmd.verb == "wait" or cmd.verb not in INPUT_VERBS | {"open"}:
            return await super().execute(cmd, frame)
        result = ExecResult(cmd)
        try:
            observed = frame.meta["display"]
            action = self.translate(cmd, observed.display_id)
            if action:
                result.error = self.backend.call(self.backend.send(action, observed))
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


class DisplayBackend(Backend):
    name = "macOS fixture display"
    app_client = True
    executor = DisplayExecutor

    def __init__(self, screen, initial):
        super().__init__()
        self.screen = screen
        self.size = initial.pixels.size
        self.lock = asyncio.Lock()

    @staticmethod
    async def snapshot(screen):
        # Freefall consumes one display. Use the display with most of the
        # foreground fixture in view, preserving its full coordinate system.
        frames, _ = await screen.observe()
        def area(frame):
            left, top, right, bottom = screen.visible_box(frame)
            return max(0, right - left) * max(0, bottom - top)
        display = max(frames, key=area)
        if not area(display):
            raise Boundary("outside_content")
        return display

    async def capture(self):
        async with self.lock:
            return await self.snapshot(self.screen)

    def grab(self, display, max_edge):
        self.display = self.call(self.capture())
        return self.display.pixels

    def ring(self, size):
        # Each gesture follows its source display across asynchronous capture.
        class DisplayRing(FrameRing):
            def push(ring, frame, *, seq=None):
                frame.meta["display"] = self.display
                return super().push(frame, seq=seq)
        return DisplayRing(size)

    async def send(self, action, observed):
        async with self.lock:
            return await self.screen.act(action, observed)


async def run_native(cfg, screen, name, prompt, args):
    first = await DisplayBackend.snapshot(screen)
    return await run_engine(DisplayBackend(screen, first), cfg, prompt, args.trace)


async def main(args):
    cfg = configuration(args)
    async with MaskedSafari(execute=args.execute) as screen:
        return await run_cases(screen, args, runner=partial(run_native, cfg))


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main(options(freefall=True))))
