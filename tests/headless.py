"""Optional pixel-only WebKit evaluation on the local browser fixtures.

Install playwright and its WebKit browser separately. Run with
python -m tests.headless --trace --seed 17 [focus studio-pick ...].
Only synthetic page pixels are sent to the configured vision model.
"""
import asyncio
from contextlib import aclosing
from dataclasses import replace
import os

from agent.responses import Responses
from agent.vision import Screen
from .live_workspace import Boundary, options, run_cases, run_skydive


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
        self.ack_seq = -1

    async def observe(self, *, after_seq=-1):
        await asyncio.sleep(.08)
        jpeg = await self.page.screenshot(type="jpeg", quality=90)
        self.push(self.current.seq + 1 if self.current else 1, jpeg)
        self.keyboard_window = replace(self.current, window_id=self.owned, views={})
        return self.current, dict(keyboard_target="WebKit", frontmost_app="WebKit",
                                  target_visibility="visible", visible_apps=["WebKit"])

    async def dispatch(self, cmd, frame):
        mouse, keyboard = self.page.mouse, self.page.keyboard
        verb, args = cmd.verb, cmd.args
        if verb == "type":
            await keyboard.insert_text(args[0])
        elif verb == "press":
            if len(args) != 1 or args[0] not in KEYS:
                raise Boundary("shortcut")
            await keyboard.press(KEYS[args[0]])
        elif verb in {"click", "double"}:
            await mouse.click(*args, click_count=2 if verb == "double" else 1)
        elif verb == "move":
            await mouse.move(*args)
        elif verb == "scroll":
            await mouse.move(*cmd.point)
            await mouse.wheel(*args[2:])
        elif verb == "drag" or (verb == "hold" and args[2] == "left"):
            await mouse.move(*cmd.point)
            await mouse.down()
            try:
                if verb == "drag":
                    await mouse.move(*cmd.destination, steps=12)
                else:
                    await asyncio.sleep(args[3] / 1000)
            finally:
                await mouse.up()
        else:
            raise Boundary("outside_workspace")


async def run_webkit(model, args, runner=run_skydive):
    from playwright.async_api import Error, async_playwright

    async with async_playwright() as playwright:
        screen = WebKit(playwright)
        try:
            return await run_cases(screen, model, args, browser_errors=(Error,), runner=runner)
        finally:
            if screen.context:
                await screen.context.close()
            if hasattr(screen, "browser"):
                await screen.browser.close()


async def main(args):
    client = Responses(args.base_url, args.model, os.getenv(args.api_key_env), reasoning=args.reasoning)
    async with aclosing(client) as model:
        await model.detect_vllm()
        print("Headless WebKit fixture images to", model.url.hostname, flush=True)
        return await run_webkit(model, args)


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main(options(headless=True))))
