"""Exercise the real Swift process and input FIFO on two synthetic displays."""

import asyncio
from dataclasses import replace
from io import BytesIO
from unittest.mock import patch

from PIL import Image

from agent.actions import Cursor, parse
from agent.desktop import Desktop, _launch
from agent.vision import DISPLAY_TILES, View, action_views, fit


async def fixture(binary, mode, **kwargs):
    assert mode == "--preview"
    return await _launch(binary, "--fixture", **kwargs)


async def main():
    with patch("agent.desktop._launch", fixture):
        async with Desktop(execute=False) as screen:
            frames, state = await screen.observe()
            assert [f.display_id for f in frames] == [11, 22] and screen.displays[22]["x"] < 0
            assert state == {"held": [], "pending": 0}
            assert all(f.pixels is None for f in frames)
            with patch("PIL.Image.open", side_effect=AssertionError("Decoded a native JPEG")):
                views = action_views(frames)
                region = parse("inspect 1 50 50 400 240", views)
                fresh, _ = await screen.observe((frames[0], region.args))
                detail = View(fresh[0], 2048, region.args)
            for view in views:
                assert view.size == fit(*view.frame.size, DISPLAY_TILES)
                assert view.jpeg is view.frame.source
                assert view.frame.thumbnail.size == (128, 80)
            assert detail.size[0] > 400 and detail.jpeg is fresh[0].detail
            assert detail.point(0, 0) == region.args[:2]
            for view in (*views, detail):
                with Image.open(BytesIO(view.jpeg)) as image:
                    assert image.size == view.size
                    assert all(low == high for low, high in image.getextrema())
            # A stale inspection after a resize must not invalidate the full display.
            resized = replace(frames[0], size=(1920, 1200))
            latest, _ = await screen.observe((resized, (1440, 0, 1920, 400)))
            assert latest[0].detail is None and latest[0].source == frames[0].source
            commands = (
                "open TextEdit", "press cmd+n", "press cmd+a", "press cmd+f",
                "open Safari", "press cmd+l", "click 1 40 70", "double 2 40 70",
                "right 1 40 70", "drag 2 40 70 to 2 90 95", "down w", "down mouse1",
                "delta -5 15", "up mouse1", "up w",
                "hold 1 40 70 left 25", "hold 2 40 70 right 25",
                "press f2", "press 7", "press option+left", "hold shift+a+space 25",
                "type Test", "press enter", "move 2 10 10", "scroll 0 -100",
                "open TextEdit", "press cmd+n", "type print('Hello')", "press cmd+s",
                "open Terminal", "press cmd+n", "type python3 hello.py", "press enter",
                "type Hello 世界", "press cmd+tab", "press cmd+space", "press escape",
            )
            cursor = None
            for line in commands:
                cmd = parse(line, views, cursor)
                frame = screen.frames[cmd.display_id] if cmd.point else frames[0]
                error = await screen.dispatch_and_wait(cmd, frame)
                assert not error, (line, error)
                if cmd.point:
                    cursor = Cursor(cmd.display_id, frame.size, cmd.destination or cmd.point)
                if line == "down mouse1":
                    _, state = await screen.observe()
                    assert state["held"] == ["w", "mouse1"]
            await screen.act(parse("hold w 250", views), frames[0])
            hold = screen.dispatch_metrics["native"]
            _, during = await screen.observe()
            assert during["pending"] == 1
            # Flood the FIFO during a timed hold. All commands must run in order.
            for _ in range(20):
                await screen.act(parse("press a", views), frames[0])
            assert not await screen.dispatch_and_wait(parse("press b", views), frames[0])
            assert hold["status"] == "simulated" and hold["execution_ms"] >= 250
            _, after = await screen.observe()
            assert after == {"held": [], "pending": 0}, after
            await screen.act(parse("down w", views), frames[0])
            first = screen.dispatch_metrics["native"]
            await screen.act(parse("press w", views), frames[0])
            rejected = screen.dispatch_metrics["native"]
            assert await screen.dispatch_and_wait(parse("up w", views), frames[0]) is None
            _, state = await screen.observe()
            assert first["status"] == "simulated" and first["execution_ms"] >= 0
            assert rejected["status"] == "failed" and rejected["error"] == "keyHeld"
            assert first["finished"] <= rejected["started"] <= rejected["finished"]
            assert state["input_failed"] == [["press", "keyHeld"]]
            await screen.dispatch_and_wait(parse("down shift", views), frames[0])
            for line in ("hold w 5000", "press a"):
                await screen.act(parse(line, views), frames[0])
            last = screen.dispatch_metrics["native"]
            await screen.cancel_inputs()
            assert last["status"] == "interrupted"
            _, after = await screen.observe()
            assert after == {"held": [], "pending": 0} and not screen._pending
            # Pause native capture and clear in-flight input without replacing the process.
            pid = screen.proc.pid
            for _ in range(2):
                await screen.dispatch_and_wait(parse("down shift", views), frames[0])
                for line in ("hold w 5000", "press b"):
                    await screen.act(parse(line, views), frames[0])
                queued = screen.dispatch_metrics["native"]
                async with asyncio.timeout(2):
                    await screen.pause("User requested a pause.")
                    assert screen.manual_pause.is_set() and not screen.frames
                    assert queued["status"] == "interrupted" and not screen._pending
                    screen.allow_resume()
                    await screen.resume()
                    frames, state = await screen.observe()
                assert screen.proc.pid == pid
                assert state == {"held": [], "pending": 0}
                assert [f.display_id for f in frames] == [11, 22]
        # A disconnect must preempt the native hold without waiting for its deadline.
        async with asyncio.timeout(3):
            async with Desktop(execute=False) as other:
                frames, _ = await other.observe()
                await other.act(parse("hold a 5000", views), frames[0])
                _, during = await other.observe()
                assert during["pending"] == 1

    print("Native check passed · two synthetic displays, simulated input, FIFO and interruption")


if __name__ == "__main__":
    asyncio.run(main())
