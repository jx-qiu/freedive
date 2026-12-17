"""Optional pixel-only WebKit evaluation on the local browser fixtures.

Install playwright and its WebKit browser separately. Run with
python -m tests.headless --trace --seed 17 [focus studio-pick ...].
Only synthetic page pixels are sent to the configured vision model.
"""
import asyncio
from collections import deque
from contextlib import suppress
from dataclasses import replace

from agent.vision import Screen
from .live_workspace import Boundary, inference_client, options, run_cases, run_skydive


KEYS = dict(tab="Tab", enter="Enter", space="Space", escape="Escape", backspace="Backspace",
            forwarddelete="Delete", left="ArrowLeft", right="ArrowRight", up="ArrowUp", down="ArrowDown",
            pageup="PageUp", pagedown="PageDown", home="Home", end="End", **{"shift+tab": "Shift+Tab"})
for key in ("left", "right", "up", "down", "home", "end", "a", "z"):
    KEYS["cmd+" + key] = "ControlOrMeta+" + KEYS.get(key, key)
for key in ("left", "right"):
    KEYS["shift+" + key] = "Shift+" + KEYS[key]


class WebKit(Screen):
    """The display and focused window are two views of a single isolated page."""
    dry_run = False
    document = None
    owned = 1
    context = None

    def __init__(self, playwright):
        super().__init__()
        self.playwright = playwright
        self.pending = deque()
        self.worker = None

    async def new_window(self):
        self.browser = await self.playwright.webkit.launch(headless=True)

    async def load(self, workspace, header):
        if self.context:
            await self.context.close()
        self.context = await self.browser.new_context(viewport=dict(width=1280, height=800),
                                                     service_workers="block", accept_downloads=False)

        async def local_only(route):
            url = route.request.url
            if url == workspace.url or url.startswith(workspace.url + "/"):
                await route.continue_()
            else:
                await route.abort()

        await self.context.route("**/*", local_only)
        self.page = await self.context.new_page()
        await self.page.goto(workspace.url)
        self.current = self.keyboard_window = None

    async def observe(self):
        await asyncio.sleep(.08)
        jpeg = await self.page.screenshot(type="jpeg", quality=90)
        self.push(self.current.seq + 1 if self.current else 1, jpeg)
        self.keyboard_window = replace(self.current, window_id=self.owned, views={})
        return self.current, dict(keyboard_target="WebKit", target_visibility="visible", pending=len(self.pending))

    async def dispatch(self, cmd, frame):
        if cmd.verb == "press":
            if len(cmd.args) != 1 or cmd.args[0] not in KEYS:
                raise Boundary("shortcut")
        elif cmd.verb not in {"wait", "type", "click", "double", "move", "scroll", "drag"} and not (
            cmd.verb == "hold" and cmd.args[2] == "left"
        ):
            raise Boundary("outside_workspace")
        # WebKit has no native FIFO. Defer only a wait and the commands behind it.
        if not self.pending and cmd.verb != "wait":
            return await self._post(cmd)
        if len(self.pending) >= 13:  # One executing, twelve waiting.
            raise Boundary("queue_full")
        self.pending.append(cmd)
        if len(self.pending) == 1:
            self.worker = asyncio.create_task(self._drain())

    async def _drain(self):
        try:
            while self.pending:
                await self._post(self.pending[0])
                self.pending.popleft()
        except Exception:
            self.stop("WebKit input failed")
            raise

    async def cancel_inputs(self):
        if self.worker:
            worker, self.worker = self.worker, None
            worker.cancel()
            self.pending.clear()
            with suppress(asyncio.CancelledError):
                await worker  # Propagate any Playwright failure to the trial.

    async def _post(self, cmd):
        mouse, keyboard = self.page.mouse, self.page.keyboard
        verb, args = cmd.verb, cmd.args
        if verb == "wait":
            await asyncio.sleep(args[0] / 1000)
        elif verb == "type":
            await keyboard.insert_text(args[0])
        elif verb == "press":
            await keyboard.press(KEYS[args[0]])
        elif verb in {"click", "double"}:
            await mouse.click(*args, click_count=2 if verb == "double" else 1)
        elif verb == "move":
            await mouse.move(*args)
        elif verb == "scroll":
            await mouse.move(*cmd.point)
            await mouse.wheel(*args[2:])
        elif verb in {"drag", "hold"}:
            await mouse.move(*cmd.point)
            await mouse.down()
            try:
                if verb == "drag":
                    await mouse.move(*cmd.destination, steps=12)
                else:
                    await asyncio.sleep(args[3] / 1000)
            finally:
                await mouse.up()


async def run_webkit(model, args, runner=run_skydive):
    from playwright.async_api import Error, async_playwright

    async with async_playwright() as playwright:
        screen = WebKit(playwright)

        async def run_trial(*params):
            try:
                return await runner(*params)
            finally:
                await screen.cancel_inputs()

        try:
            return await run_cases(screen, model, args, browser_errors=(Error,), runner=run_trial)
        finally:
            if screen.context:
                await screen.context.close()
            if hasattr(screen, "browser"):
                await screen.browser.close()


async def main(args):
    model = inference_client(args)
    print("Headless WebKit fixture images to", model.url.hostname, flush=True)
    return await run_webkit(model, args)


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main(options(headless=True))))
