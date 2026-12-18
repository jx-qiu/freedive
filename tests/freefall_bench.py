"""Run the unmodified upstream Freefall planner against the local benchmark.

Set PYTHONPATH to the upstream src directory and install the optional
Playwright dependency. See docs/reports/freefall.md for the tested configuration.
"""
import asyncio
from contextlib import closing
from functools import partial
from io import BytesIO
import os
from urllib.parse import urlsplit

from PIL import Image

from freefall.act.events import SCROLL_PX_PER_LINE
from freefall.act.executor import Executor
from freefall.brain import Brain, BrainConfig
from freefall.capture.capturer import Capturer
from freefall.capture.gate import ChangeGate
from freefall.capture.ring import FrameRing
from freefall.clock import SessionClock
from freefall.config import Config
from freefall.decide import get_decider
from freefall.providers import get_provider
from freefall.providers._http import aclose_all
from freefall.safety import KillSwitch, SafetyGate
from freefall.tasks import TaskStore
from freefall.types import DisplayGeometry

from .headless import KEYS, run_webkit
from .live_workspace import Boundary, options


KEY_NAMES = {"return": "enter", "delete": "backspace"}
WEB_KEYS = {**KEYS, "cmd": "Meta", "shift": "Shift", "a": "a", "z": "z"}


class Backend:
    app_client = False
    ring = FrameRing
    executor = Executor

    def __init__(self):
        self.loop = asyncio.get_running_loop()
        self.position = (0, 0)
        self.blocked = None

    def call(self, coro):
        future = asyncio.run_coroutine_threadsafe(coro, self.loop)
        try:
            return future.result(timeout=15)
        except TimeoutError:
            future.cancel()
            raise
        except Boundary as error:
            self.blocked = str(error)
            raise


class PageBackend(Backend):
    """Bridge Freefall's synchronous capture and OS event interfaces to one isolated page."""
    name = "WebKit"

    def __init__(self, page):
        super().__init__()
        self.page = page
        self.modifiers = set()
        self.size = tuple(page.viewport_size[key] for key in ("width", "height"))

    def grab(self, display, max_edge):
        png = self.call(self.page.screenshot(type="png", timeout=5000))
        with Image.open(BytesIO(png)) as img:
            return img.convert("RGB")

    def post(self, event):
        self.call(self._post(event))

    async def _post(self, event):
        mouse, keyboard = self.page.mouse, self.page.keyboard
        match event.kind:
            case "mouse_move" | "mouse_drag":
                await mouse.move(event.x, event.y)
                self.position = (event.x, event.y)
            case "mouse_down" | "mouse_up":
                if event.button != "left":
                    raise Boundary("pointer_action")
                send = mouse.down if event.kind == "mouse_down" else mouse.up
                await send(click_count=event.click_state)
            case "scroll":
                await mouse.wheel(-event.dx * SCROLL_PX_PER_LINE, -event.dy * SCROLL_PX_PER_LINE)
            case "unicode":
                await keyboard.insert_text(event.text)
            case "key_down" | "key_up":
                key = KEY_NAMES.get(event.key, event.key)
                down = event.kind == "key_down"
                if key in {"cmd", "shift"}:
                    (self.modifiers.add if down else self.modifiers.discard)(key)
                else:
                    chord = "+".join([*sorted(self.modifiers), key])
                    if chord not in KEYS:
                        raise Boundary("shortcut")
                await (keyboard.down if down else keyboard.up)(WEB_KEYS[key])
            case _:
                raise Boundary("outside_workspace")


class Turns:
    count = 0

    def event(self, kind, **fields):
        if kind == "turn":
            self.count = fields["turn"]


async def drive(backend, cfg, provider, prompt, trace):
    """Run on a worker thread so synchronous input cannot block the page's event loop."""
    clock, stop, turns = SessionClock(), KillSwitch(), Turns()
    ring = backend.ring(cfg.ring_size)
    display = DisplayGeometry(1, 0, 0, *backend.size, 1)
    capturer = Capturer(backend, display, clock, ring, fps=cfg.fps, max_edge=cfg.max_edge,
                        jpeg_quality=cfg.jpeg_quality, gate=ChangeGate(cfg.change_threshold, cfg.heartbeat_s),
                        on_capture_lost=lambda: stop.trigger("screen capture failed"))
    executor = backend.executor(backend, clock, stop, live=True)
    decider = get_decider(cfg.decider, cfg)
    gate = SafetyGate(decider, threshold=cfg.risk_threshold, timeout_s=cfg.risk_timeout_s,
                      mode=cfg.risk_check, live=True, confirmations=cfg.confirmations,
                      fast_path=cfg.risk_fast_path)
    config = BrainConfig(max_turns=cfg.max_turns, max_seconds=cfg.max_seconds, max_tokens=cfg.max_tokens,
                         frames_per_turn=cfg.frames_per_turn, app_response_timeout_s=cfg.app_response_timeout_s,
                         coordinate_space=cfg.coordinate_space, language=cfg.stt_language, dry_run=False,
                         app_client=backend.app_client, show_events=trace)
    with closing(TaskStore()) as tasks:
        brain = Brain(provider=provider, decider=decider, ring=ring, executor=executor, gate=gate,
                      clock=clock, telemetry=turns, tasks=tasks, killswitch=stop, config=config,
                      cursor=lambda: backend.position, printer=None if trace else lambda _: None)
        capturer.start()
        try:
            result = await asyncio.wait_for(brain.run(prompt), cfg.max_seconds)
        except Boundary as error:
            return "boundary_" + str(error), turns.count, False, ""
        except TimeoutError:
            return "timeout", turns.count, False, ""
        finally:
            capturer.stop()
            await aclose_all()
        if trace:
            print("Freefall", result.status, result.error or result.summary, flush=True)
        if backend.blocked:
            return "boundary_" + backend.blocked, result.turns, False, ""
        if capturer.last_error:
            raise RuntimeError(f"Capture failed: {capturer.last_error}")
        # Freefall emits its reply separately from the task completion summary.
        reply = brain.said[-1] if brain.said else result.summary
        return result.status, result.turns, result.status == "done", reply


async def run_freefall(cfg, screen, name, prompt, args):
    return await run_engine(PageBackend(screen.page), cfg, prompt, args.trace)


async def run_engine(backend, cfg, prompt, trace):
    provider = get_provider(cfg.provider, cfg)
    return await asyncio.to_thread(asyncio.run, drive(backend, cfg, provider, prompt, trace))


def configuration(args):
    url = args.base_url.rstrip("/").removesuffix("/responses")
    if urlsplit(url).hostname not in {"localhost", "127.0.0.1", "::1"}:
        raise ValueError("This comparison uses a loopback vLLM endpoint")
    cfg = Config(provider="vllm:" + args.model, decider="local", reasoning_effort=os.getenv("SKYDIVE_REASONING") or "none",
                 max_turns=args.turns, max_seconds=args.timeout, dry_run=False)
    cfg.base_urls["vllm"] = url
    cfg.key_envs["vllm"] = [args.api_key_env]
    if cfg.base_url("vllm") != url:
        raise ValueError("Conflicting FREEFALL_VLLM_BASE_URL")
    return cfg


if __name__ == "__main__":
    args = options(headless=True, freefall=True)
    raise SystemExit(asyncio.run(run_webkit(args, runner=partial(run_freefall, configuration(args)))))
