"""Real Swift client, real WebSocket, gray frames, simulated input, no model."""

import argparse
import asyncio
from io import BytesIO
from unittest.mock import patch

from PIL import Image, ImageDraw, ImageFont

from agent.actions import parse
from agent.desktop import Desktop, _launch, locate_text
from agent.vision import Frame, View


async def check_text_click(display):
    image = Image.new("RGB", (640, 320), "white")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=36)
    for x, y, text in [(390, 50, "Accept"), (70, 130, "Cancel"), (70, 220, "Cancel")]:
        draw.text((x, y), text, fill="black", font=font)
    jpeg = BytesIO()
    image.save(jpeg, "JPEG", quality=95)
    window = View(Frame.decode(1, jpeg.getvalue(), window_id=77), 768)
    click = await locate_text(parse('click 2 "Ac cept"', display, window))
    x, y = click.point
    if click.window_id != 77 or not (390 <= x <= 530 and 50 <= y <= 95):
        raise AssertionError(f"Text resolved outside the label or target window: {click}")
    try:
        await locate_text(parse('click 2 "Cancel"', display, window))
    except ValueError:
        return
    raise AssertionError("Duplicate labels must not resolve to a click")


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
        async with Desktop(execute=False) as screen:
            frame, desktop = await screen.observe()
            if desktop is not None:
                raise AssertionError("Capture disabled but received desktop metadata")
            if any(low != high for low, high in frame.pixels.getextrema()):
                raise AssertionError("Expected a plain synthetic image")
            view = View(frame, 768)
            lines = ('open "TextEdit"', "press cmd+n", "press cmd+a", "press cmd+f",
                     'open "Safari"', "press cmd+l", "click 1 40 70", "double 1 40 70",
                     "right 1 40 70", "drag 1 40 70 to 1 90 95", "delta 1 40 70 -5 15",
                     "hold 1 40 70 left 25", "hold 1 40 70 right 25",
                     "press f2", "press 7", "press option+left", "hold shift+a+space 25",
                     'type "Test"', "press enter", "scroll 1 up 50 50 100",
                     'open "TextEdit"', "press cmd+shift+t", 'type "print(\'Hello\')"', "press cmd+s",
                     "press cmd+shift+g", 'open "Terminal"', "press cmd+n", 'type "nano hello.py"', "press enter",
                     'type "print(\'Hello\')"', "press ctrl+o", "press enter", "press ctrl+x", "press ctrl+c",
                     'type "python3 -m py_compile hello.py && python3 hello.py"', "press enter")
            if demo:
                print("Move your mouse while the agent cursor visits four points. No clicks are posted.",
                      flush=True)
                w, h = view.size
                lines = [f"move 1 {int(w*x)} {int(h*y)}" for x, y in
                         ((.25, .35), (.75, .35), (.75, .65), (.25, .65))]
            for line in lines:
                error = await screen.act(parse(line, view), frame)
                if error:
                    raise AssertionError(f"{line} rejected by client: {error}")
                if demo:
                    await asyncio.sleep(1.7)

    if not demo:
        await check_text_click(view)
    print(f"Native check passed · synthetic frame and {len(lines)} dry-run acknowledgments")


if __name__ == "__main__":
    asyncio.run(main())
