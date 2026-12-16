"""Real Swift client, real WebSocket, gray frames, simulated input, no model."""

import asyncio
from unittest.mock import patch

from agent.actions import parse
from agent.desktop import Desktop, _launch
from agent.vision import View


async def main():
    async def offline(binary, *args, **kwargs):
        if args[args.index("--mode") + 1] != "dry-run":
            raise AssertionError("This check requires a dry run")
        return await _launch(binary, *args, "--no-capture", **kwargs)

    with patch("agent.desktop._launch", offline):
        async with Desktop(execute=False) as screen:
            frame = await screen.latest()
            if any(low != high for low, high in frame.pixels.getextrema()):
                raise AssertionError("Expected a plain synthetic image")
            view = View(frame, 768)
            lines = ('open "TextEdit"', "press cmd+tab", "press cmd+space", "press cmd+backtick",
                     'open "Safari"', "press cmd+l", "click 40 70", "double 40 70",
                     'type "Test"', "press enter", "scroll 50 50 0 -100")
            for line in lines:
                error = await screen.act(parse(line, view), frame)
                if error:
                    raise AssertionError(f"{line} rejected by client: {error}")
            print(f"Native check passed · synthetic frame and {len(lines)} dry-run acknowledgments")


if __name__ == "__main__":
    asyncio.run(main())
