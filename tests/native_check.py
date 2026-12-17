"""Real Swift client, real WebSocket, gray frames, simulated input, no model."""

import argparse
import asyncio
from unittest.mock import patch

from agent.actions import Cursor, parse
from agent.desktop import Desktop, _launch
from agent.vision import View


class Probe(Desktop):
    """Collect dry-run results for assertions outside the agent loop."""

    def _results(self, results):
        for result in results:
            self.results.put_nowait(result)


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cursor", action="store_true", help="show the agent cursor on the main display")
    demo = parser.parse_args().cursor

    async def offline(binary, *args, **kwargs):
        if args[args.index("--mode") + 1] != "dry-run":
            raise AssertionError("This check requires a dry run")
        if demo:
            args += ("--overlay",)
        return await _launch(binary, *args, "--no-capture", **kwargs)

    with patch("agent.desktop._launch", offline):
        async with Probe(execute=False) as screen:
            screen.results = asyncio.Queue()
            frame, desktop = await screen.observe()
            if desktop["held"] or desktop["pending"] or any(desktop.get(k) for k in ("keyboard_target", "visible_apps", "frontmost_app")):
                raise AssertionError("Expected idle input and no app metadata with capture disabled")
            if any(low != high for low, high in frame.pixels.getextrema()):
                raise AssertionError("Expected a plain synthetic image")
            view = View(frame, 768)
            lines = ("open TextEdit", "press cmd+n", "press cmd+a", "press cmd+f",
                     "open Safari", "press cmd+l", "click 1 40 70", "double 1 40 70",
                     "right 1 40 70", "drag 1 40 70 to 1 90 95", "down w", "down mouse1",
                     "delta -5 15", "up mouse1", "up w",
                     "hold 1 40 70 left 25", "hold 1 40 70 right 25",
                     "press f2", "press 7", "press option+left", "hold shift+a+space 25",
                     "type Test", "press enter", "scroll 0 -100",
                     "open TextEdit", "press cmd+shift+t", "type print('Hello')", "press cmd+s",
                     "press cmd+shift+g", "open Terminal", "press cmd+n", "type nano hello.py", "press enter",
                     "type print('Hello')", "press ctrl+o", "press enter", "press ctrl+x", "press ctrl+c",
                     "type python3 -m py_compile hello.py && python3 hello.py", "press enter")
            if demo:
                print("Move your mouse while the agent cursor visits four points. No clicks are posted.",
                      flush=True)
                w, h = view.size
                lines = [f"move 1 {int(w*x)} {int(h*y)}" for x, y in
                         ((.25, .35), (.75, .35), (.75, .65), (.25, .65))]
            cursor = None
            for index, line in enumerate(lines, 1):
                cmd = parse(line, view, cursor=cursor)
                error = await screen.act(cmd, frame)
                if cmd.point:
                    cursor = Cursor(None, frame.pixels.size, cmd.destination or cmd.point)
                if error:
                    raise AssertionError(f"{line} rejected by client: {error}")
                if demo:
                    await asyncio.sleep(1.7)
                if index % 6 == 0 or index == len(lines):
                    for sent in lines[(index - 1) // 6 * 6:index]:
                        result = await asyncio.wait_for(screen.results.get(), 3)
                        if not result["ok"]:
                            raise AssertionError(f"{sent} failed: {result.get('error')}")
                    _, state = await screen.observe()
                    expected = ["w", "mouse1"] if line == "down mouse1" else []
                    if state["held"] != expected or state["pending"]:
                        raise AssertionError(f"Unexpected native input state after {line}: {state}")

    print(f"Native check passed · synthetic frame and {len(lines)} dry-run acknowledgments")


if __name__ == "__main__":
    asyncio.run(main())
