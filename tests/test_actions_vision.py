"""Pure command and image tests. All frames are generated in memory."""

import unittest
import weakref
from unittest.mock import patch
from io import BytesIO
from math import ceil

from PIL import Image

from agent.actions import native_line, parse
from agent.vision import Frame, Screen, View, fit


def jpeg(size=(512, 256), patch=None):
    image = Image.new("RGB", size, "white")
    if patch:
        image.paste("black", patch)
    buf = BytesIO()
    image.save(buf, "JPEG")
    return buf.getvalue()


class CommandTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        screen = Screen()
        screen.push(1, jpeg())
        cls.view = View(screen.current, 32)  # 256 x 128, 2x backing

    def test_full_image_coordinates_and_native_scaling(self):
        click = parse("click 1 85 105", self.view)
        self.assertEqual(click.point, (171, 211))
        self.assertEqual(native_line(click, .5, .5), "click 85 105")
        self.assertEqual(parse("move 1 255 127", self.view).point, (511, 255))
        scroll = parse("scroll 1 0 0 -40 480", self.view)
        self.assertEqual(native_line(scroll), "scroll 1 1 -40 480")
        self.assertEqual(native_line(parse("double 1 85 105", self.view)), "double 171 211")

    def test_window_commands_use_the_selected_image_and_native_window(self):
        window = View(Frame.decode(1, jpeg(), window_id=123), 128)
        self.assertEqual(window.size, (512, 256))
        for verb in ("click", "double", "move", "scroll"):
            with self.subTest(verb=verb):
                delta = " -30 180" if verb == "scroll" else ""
                display = parse(f"{verb} 1 85 105{delta}", self.view, window)
                target = parse(f"{verb} 2 85 105{delta}", self.view, window)
                self.assertEqual(native_line(display), f"{verb} 171 211{delta}")
                self.assertEqual(native_line(target), f"window 123 {verb} 85 105{delta}")
                self.assertEqual(target.ends_turn, display.ends_turn)
        self.assertEqual(parse("click 2 511 255", self.view, window).point, (511, 255))
        for line in ("click 1 511 255", "click 2 512 255", "inspect 2 511 255 1 2"):
            with self.subTest(line=line), self.assertRaises(ValueError):
                parse(line, self.view, window)

    def test_window_inspection_preserves_the_source_and_crop_offset(self):
        window = View(Frame.decode(1, jpeg(), window_id=42), 32)
        region = parse("inspect 2 64 32 128 64", self.view, window)
        self.assertEqual(region.window_id, 42)
        self.assertEqual(region.args, (128, 64, 384, 192))
        detail = View(window.frame, 8, region.args)
        click = parse("click 2 127 63", self.view, detail)
        self.assertEqual(native_line(click), "window 42 click 383 191")

    def test_missing_or_invalid_image_never_falls_back_to_the_display(self):
        for action, args in (("click", "5 6"), ("double", "5 6"), ("move", "5 6"),
                             ("scroll", "5 6 2 3"), ("inspect", "5 6 2 3")):
            for selector in ("", "0 ", "2 ", "3 ", "-1 "):
                line = f"{action} {selector}{args}"
                with self.subTest(line=line), self.assertRaises(ValueError):
                    parse(line, self.view)

    def test_cross_app_commands_require_a_new_observation(self):
        for line in (
            'open "TextEdit"', 'open "Google Chrome"', 'open "微信"',
            "press cmd+l", "press cmd+s", "press cmd+shift+t",
            "press cmd+f", "press cmd+n", "press cmd+t", "press enter", "press escape",
            "press tab", "press shift+tab", "press ctrl+o", "press ctrl+x", "press ctrl+c", "press cmd+shift+g",
        ):
            with self.subTest(line=line):
                cmd = parse(line, self.view)
                self.assertTrue(cmd.ends_turn)
                self.assertIsNone(cmd.point)
                self.assertEqual(native_line(cmd), line)
        for line in ("click 1 5 6", "double 1 5 6", "scroll 1 5 6 0 20"):
            self.assertTrue(parse(line, self.view).ends_turn)

    def test_editing_preserves_focus(self):
        for line in ("press cmd+a", "press cmd+c", "press cmd+v", "press up",
                     "press down", "press cmd+z", 'type "hello"'):
            with self.subTest(line=line):
                cmd = parse(line, self.view)
                self.assertFalse(cmd.ends_turn)
                self.assertEqual(native_line(cmd), line)
        self.assertFalse(parse("move 1 5 6", self.view).ends_turn)

    def test_open_accepts_a_single_app_name_only(self):
        for line in ('open Safari', 'open "  "', 'open "Safari" "other"', 'open "https://example.com"',
                     'open "mailto:test@example.org"', 'open "~/Desktop"', 'open "/Applications"',
                     'open "System\\nSettings"', 'open "' + "x" * 201 + '"'):
            with self.subTest(line=line), self.assertRaises(ValueError):
                parse(line, self.view)

    def test_inspection_maps_edges_and_crop_relative_points(self):
        full = parse("inspect 1 0 0 256 128", self.view)
        self.assertEqual(full.args, (0, 0, 512, 256))
        region = parse("inspect 1 64 32 128 64", self.view)
        self.assertEqual(region.args, (128, 64, 384, 192))
        detail = View(self.view.frame, 8, region.args)
        self.assertEqual(detail.size, (128, 64))
        self.assertEqual(native_line(parse("click 2 0 0", self.view, detail)), "click 129 65")
        self.assertEqual(parse("click 2 127 63", self.view, detail).point, (383, 191))
        self.assertEqual(parse("inspect 2 127 63 1 1", self.view, detail).args, (382, 190, 384, 192))
        with self.assertRaises(ValueError):
            parse("click 2 128 64", self.view, detail)

    def test_quoted_text_and_nonphysical_commands(self):
        typed = parse(r'type "Search \"Jev\" 中文 🚀"', self.view)
        self.assertEqual(typed.args, ('Search "Jev" 中文 🚀',))
        self.assertEqual(native_line(typed), typed.line)
        self.assertEqual(native_line(parse("press cmd+a", self.view)), "press cmd+a")
        for line, args in [
            ('write "notes" "a\\nb"', ("notes", "a\nb")),
            ('append "notes" "c"', ("notes", "c")),
            ('done "Finished"', ("Finished",)),
            ("history 30", (30,)),
            ("history 20 341", (20, 341)),
            ("wait 2000", (2000,)),
        ]:
            with self.subTest(line=line):
                action = parse(line, self.view)
                self.assertEqual(action.args, args)
                self.assertIsNone(action.point)
                with self.assertRaises(ValueError):
                    native_line(action)

    def test_rejection_explains_the_format_without_copying_free_text(self):
        for line, error in [
            ("press cmd+q", "Unsupported key cmd+q"),
            ('press "private text"', "Unsupported key"),
            ('launch "private text"', "Unknown action launch"),
            ("drag 4 5 6 7", "Unknown action drag"),
            ("```private text", "Markdown"),
            ("I will enter private text.", "Expected a command line"),
        ]:
            with self.subTest(line=line), self.assertRaises(ValueError) as caught:
                parse(line, self.view)
            self.assertIn(error, str(caught.exception))
            self.assertNotIn("private text", str(caught.exception))

    def test_invalid_arguments_or_actions_are_refused(self):
        for line in [
            "", "click 1", "click 1 1.5 2", "click 1 4 4 4", "click 1 -1 0", "click 1 0 128",
            "move 1 256 0", "double 1 256 0", "inspect 1 1 1 0 4", "inspect 1 0 0 2 -1",
            "inspect 1 255 127 2 1", "inspect 1 0 -1 1 1", "history 0", "history 31",
            "history 1 0", "history 1 1 1", "history -1 10",
            "press cmd+space", "press cmd+tab", "press cmd+backtick", 'search "Maya"', "follow 1",
            "wait -1", "wait 2001", "press cmd+q", "shell whoami", 'write "missing"',
            'type ""', 'type "unclosed', 'type "x" press enter', r'type "a\nb"',
            r'note "\u0000"', 'type "' + "x" * 2001 + '"', "click 1 0 0\npress enter",
        ]:
            with self.subTest(line=line), self.assertRaises(ValueError):
                parse(line, self.view)


class VisionTests(unittest.TestCase):
    def test_full_and_inspected_views_budget_pixels(self):
        screen = Screen()
        screen.push(1, jpeg((1440, 880), patch=(100, 100, 200, 200)))
        frame = screen.current
        normal = View(frame, 768)
        hd = View(frame, 2048, (0, 0, 1440, 880))
        crop = View(frame, 2048, (100, 100, 200, 200))
        self.assertLess(normal.size[0], hd.size[0])
        self.assertEqual(hd.size, (1440, 880))
        self.assertEqual(crop.size, (100, 100))
        for view, budget in [(normal, 768), (hd, 2048), (crop, 2048)]:
            w, h = view.size
            self.assertLessEqual(ceil(w / 32) * ceil(h / 32), budget)
            with Image.open(BytesIO(view.jpeg)) as decoded:
                self.assertEqual(decoded.format, "JPEG")
                self.assertEqual(decoded.size, view.size)
                if view is crop:
                    self.assertLess(max(decoded.getpixel((50, 50))), 8)

    def test_fit_preserves_small_frames_and_handles_unusual_shapes(self):
        self.assertEqual(fit(31, 29, 1), (31, 29))
        for w, h, budget in [(4096, 2160, 2048), (1025, 769, 768), (31, 900, 2), (900, 1, 1)]:
            with self.subTest(size=(w, h)):
                x, y = fit(w, h, budget)
                self.assertTrue(1 <= x <= w and 1 <= y <= h)
                self.assertLessEqual(ceil(x / 32) * ceil(y / 32), budget)
        with self.assertRaises(ValueError):
            fit(512, 256, 0)

    def test_window_identity_and_pixels_can_change_between_display_frames(self):
        source = jpeg()
        before = Frame.decode(7, source, window_id=12)
        other = Frame.decode(7, source, window_id=13)
        changed = Frame.decode(7, jpeg(patch=(148, 68, 172, 92)), window_id=12)
        self.assertTrue(before.changed(other))
        self.assertFalse(before.changed(changed, (450, 200)))
        self.assertTrue(before.changed(changed, (160, 80)))

    def test_stale_target_is_distinct_from_an_unrelated_small_update(self):
        screen = Screen()
        screen.push(1, jpeg())
        before = screen.current
        screen.push(2, jpeg())
        self.assertFalse(before.changed(screen.current, (160, 80)))
        screen.push(3, jpeg(patch=(148, 68, 172, 92)))
        changed = screen.current
        self.assertFalse(before.changed(changed))
        self.assertFalse(before.changed(changed, (450, 200)))
        self.assertTrue(before.changed(changed, (160, 80)))
        screen.push(4, jpeg(patch=(0, 0, 15, 15)))
        self.assertTrue(before.changed(screen.current, (0, 0)))
        screen.push(5, jpeg(patch=(0, 0, 256, 256)))
        self.assertTrue(before.changed(screen.current, (450, 200)))
        screen.push(6, jpeg((511, 256)))
        self.assertTrue(before.changed(screen.current))

    def test_identical_heartbeat_keeps_fresh_timing_and_reuses_views(self):
        screen = Screen()
        data = jpeg((1440, 880))
        screen.push(1, data, captured=1.0)
        first = screen.current
        normal = View(first, 768)
        region = (40, 40, 140, 130)
        detail = View(first, 2048, region)
        screen.posted_at = 1.5
        self.assertFalse(screen.after_action(first))
        with patch.object(Image, "open", side_effect=AssertionError("decoded twice")):
            screen.push(2, bytes(bytearray(data)), captured=2.0)
        second = screen.current
        self.assertIsNot(first, second)
        self.assertEqual((first.seq, first.captured), (1, 1.0))
        self.assertEqual((second.seq, second.captured), (2, 2.0))
        self.assertTrue(screen.after_action(second))
        self.assertIs(View(second, 768).jpeg, normal.jpeg)
        self.assertIs(View(second, 2048, region).jpeg, detail.jpeg)
        self.assertIs(View(second, 2048).jpeg, first.source)
        self.assertIsNot(View(second, 2048, (0, 0, 100, 90)).jpeg, detail.jpeg)
        self.assertEqual(len(second.views), 2)

    def test_tiny_change_invalidates_cached_jpeg_even_if_thumbnail_is_similar(self):
        screen = Screen()
        screen.push(1, jpeg((1440, 880)))
        first = screen.current
        old = View(first, 768)
        screen.push(2, jpeg((1440, 880), patch=(10, 10, 25, 25)))
        self.assertFalse(first.changed(screen.current))
        self.assertNotEqual(old.jpeg, View(screen.current, 768).jpeg)

    def test_non_jpeg_frames_are_refused(self):
        screen = Screen()
        buf = BytesIO()
        Image.new("L", (16, 16)).save(buf, format="PNG")
        with self.assertRaises(ValueError):
            screen.push(1, buf.getvalue())
        self.assertIsNone(screen.current)

    def test_newest_frame_replaces_old_and_ignores_late_arrivals(self):
        screen = Screen()
        data = jpeg((32, 32))
        screen.push(10, data)
        old = weakref.ref(screen.current)
        screen.push(11, data)
        self.assertIsNone(old())
        latest = screen.current
        screen.push(7, data)
        screen.push(11, data)
        self.assertIs(screen.current, latest)
