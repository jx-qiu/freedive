"""Exercise upstream Freefall's actual input path without a desktop or model."""

import asyncio
from importlib.util import find_spec
from unittest import IsolatedAsyncioTestCase, skipUnless
from unittest.mock import AsyncMock, Mock, call

if find_spec("freefall"):
    from freefall.act.executor import Executor
    from freefall.clock import SessionClock
    from freefall.commands import parse_line
    from freefall.types import DisplayGeometry, Frame
    from agent.vision import Frame as DisplayFrame
    from tests.freefall_bench import PageBackend
    from tests.freefall_native import DisplayBackend
    from tests.live_workspace import Boundary
    from PIL import Image


@skipUnless(find_spec("freefall"), "optional upstream Freefall checkout required")
class PageBackendTests(IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.mouse, self.keyboard = AsyncMock(), AsyncMock()
        page = Mock(viewport_size=dict(width=1280, height=800), mouse=self.mouse, keyboard=self.keyboard)
        self.backend = PageBackend(page)
        self.executor = Executor(self.backend, SessionClock(), live=True)
        display = DisplayGeometry(1, 0, 0, *self.backend.size, 1)
        self.frame = Frame(b"", 1280, 800, 0, display=display)

    async def send(self, line):
        cmd = parse_line(line, width=1280, height=800)
        result = await asyncio.to_thread(asyncio.run, self.executor.execute(cmd, self.frame))
        self.assertTrue(result.injected, result.error)

    async def test_click_count_and_scroll_direction(self):
        await self.send("double 20 30")
        await self.send("scroll 100 200 -80 160")
        self.assertEqual(self.mouse.mock_calls, [
            call.move(20.5, 30.5), call.down(click_count=1), call.up(click_count=1),
            call.down(click_count=2), call.up(click_count=2),
            call.move(100.5, 200.5), call.wheel(-80, 160),
        ])

    async def test_drag_moves_while_pressed_and_updates_cursor(self):
        await self.send("drag 10 20 90 100")
        moves = self.mouse.mock_calls
        self.assertEqual(moves[:2], [call.move(10.5, 20.5), call.down(click_count=1)])
        self.assertEqual(moves[-2:], [call.move(90.5, 100.5), call.up(click_count=1)])
        self.assertEqual(self.backend.position, (90.5, 100.5))

    async def test_chords_and_unicode(self):
        await self.send("press cmd+a")
        await self.send('type "café 北京"')
        await self.send("press return")
        self.assertEqual(self.keyboard.mock_calls, [
            call.down("Meta"), call.down("a"), call.up("a"), call.up("Meta"),
            call.insert_text("café 北京"), call.down("Enter"), call.up("Enter"),
        ])

    async def test_rejected_shortcut_releases_modifier(self):
        with self.assertRaisesRegex(Boundary, "shortcut"):
            await self.send("press cmd+w")
        self.assertEqual(self.backend.blocked, "shortcut")
        self.assertEqual(self.keyboard.mock_calls, [call.down("Meta"), call.up("Meta")])
        self.assertFalse(self.backend.modifiers)

    async def test_right_click_never_presses(self):
        with self.assertRaisesRegex(Boundary, "pointer_action"):
            await self.send("click 20 30 right")
        self.mouse.down.assert_not_awaited()


@skipUnless(find_spec("freefall"), "optional upstream Freefall checkout required")
class DisplayBackendTests(IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.display = DisplayFrame.from_image(1, Image.new("RGB", (800, 600)), display_id=3)
        self.screen = Mock(act=AsyncMock(return_value=None))
        backend = DisplayBackend(self.screen, self.display)
        self.executor = backend.executor(backend, SessionClock(), live=True)
        backend.display = self.display
        self.frame = backend.ring(2).push(Frame(b"", 800, 600, 0))

    async def send(self, line):
        cmd = parse_line(line, width=800, height=600)
        return await asyncio.to_thread(asyncio.run, self.executor.execute(cmd, self.frame))

    async def test_choose_display_covering_the_foreground_fixture(self):
        other = DisplayFrame.from_image(2, self.display.pixels, display_id=4)
        self.screen.observe = AsyncMock(return_value=((other, self.display), {}))
        self.screen.visible_box.side_effect = lambda frame: (0, 0, 100 if frame is other else 500, 100)
        self.assertIs(await DisplayBackend.snapshot(self.screen), self.display)
        self.screen.visible_box.side_effect = lambda frame: (0, 0, -50, 100)
        with self.assertRaises(Boundary):
            await DisplayBackend.snapshot(self.screen)

    async def test_pointer_uses_the_observed_display_after_new_frames_arrive(self):
        self.executor.backend.display = DisplayFrame.from_image(2, self.display.pixels, display_id=4)
        self.assertTrue((await self.send("click 15 87")).injected)
        cmd, frame = self.screen.act.await_args.args
        self.assertEqual(cmd.display_id, 3)
        self.assertIs(frame, self.display)

    async def test_drag_is_one_owned_gesture(self):
        for line in ("move 20 180", "hold mouse left", "move 50 200", "release mouse"):
            self.assertTrue((await self.send(line)).injected)
        actions = [c.args[0] for c in self.screen.act.await_args_list]
        self.assertEqual([(a.verb, a.args, a.display_id) for a in actions], [
            ("move", (20, 180), 3), ("drag", (20, 180, 50, 200), 3),
        ])

    async def test_denied_command_interrupts_input(self):
        self.screen.act.side_effect = Boundary("shortcut")
        result = await self.send("press cmd+w")
        self.assertFalse(result.injected)
        self.assertTrue(self.executor.killswitch.stopped)
        self.assertEqual(self.executor.backend.blocked, "shortcut")
